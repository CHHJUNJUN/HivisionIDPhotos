#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
人脸修复（GFPGAN ONNX）— HivisionIDPhotos

模糊 / 翻拍老证件照的人脸往往五官发糊、皮肤有噪点、发丝边缘发虚。
Real-ESRGAN 是「通用超分」，只把整张图锐化放大，不会「重建」五官；本模块用
GFPGANv1.4（人脸专属先验，知道脸应该长什么样）把对齐后的人脸修复清晰，再以
软掩膜融合回原图，达到「保留蓝底 + 清晰五官 + 自然发丝 + 衣物轮廓」的效果。

流程：
1. YuNet 检测人脸与 5 点关键点（右眼 / 左眼 / 鼻尖 / 右嘴角 / 左嘴角）；
2. 用 5 点相似变换把脸对齐到 512×512 标准模板（FFHQ 几何）；
3. GFPGAN ONNX 推理（输入 / 输出均为 [-1,1] 的 RGB 512）；
4. 反变换 + 羽化椭圆掩膜把修复后人脸融合回原图（只动脸，不动背景 / 衣服）。

模型缺失、无人脸、人脸过小时 available() 为 False / restore_faces 返回原图，
调用方（enhance 的 ai 分支）会优雅退回纯超分，不会报错。
"""
from typing import Dict, Optional

import cv2
import numpy as np

# FFHQ 512 标准 5 点模板（顺序必须与 YuNet 一致：右眼 / 左眼 / 鼻尖 / 右嘴角 / 左嘴角）
_FACE_TEMPLATE = np.array(
    [
        [192.98138, 239.94708],  # 右眼
        [318.90277, 240.19360],  # 左眼
        [256.63416, 314.01963],  # 鼻尖
        [221.60759, 371.40350],  # 右嘴角
        [291.43710, 371.79146],  # 左嘴角
    ],
    dtype=np.float32,
)

# 512 上的脸形软掩膜参数：椭圆中心 / 半轴，覆盖额头到下巴、两耳宽度
# 上缘从严（原始 296±168 会盖到发际线以上，GFPGAN 连带把头发重画成一片
# 合成发，接缝处出现一刀竖线，看起来像假发），下缘保到下巴略下。
_MASK_CENTER = (256, 312)
_MASK_AXES = (146, 132)
_MASK_BLUR = 81  # 高斯羽化核（奇数）

# 形状门禁：相似变换只能整体旋转缩放，改不了「眼距 / 眼-嘴中线距」这个比值。
# 比值离 FFHQ 模板太远的脸（宽脸、长下巴、侧脸），硬套模板会把五官拉成
# 另一张脸 —— 这是「修成妖怪」的主要来源。超出容差直接不重建这张脸。
EYE_MOUTH_RATIO_TOL: float = 0.16
# 5 点相似变换残差上限（512 模板像素）。超过说明 5 点与 FFHQ 几何对不上
# （关键点检测跑偏、低头、大侧脸），同样放弃。
ALIGN_RESIDUAL_TOL: float = 14.0
# 重建前后脸型自检容差：脸框宽高比 / 五官比值的变化超过它，说明重建换了张脸。
SHAPE_ASPECT_TOL: float = 0.08
SHAPE_RATIO_TOL: float = 0.08
# 单只眼的虹膜重心（512 对齐空间）允许偏移的像素数。超过就认为这只眼被
# 重画成了别的形状，整窗回贴原图 —— 成品「两眼不对称、像换了个人」多源于此。
EYE_SHIFT_TOL: float = 5.0

_SESSION = None
_SESSION_FAILED = False
# 缓存 512×512 的人脸软掩膜，避免每张重算（只把修复结果融合回人脸区）。
_MASK512: Optional[np.ndarray] = None


def _model_path() -> str:
    from tools.model_files import get_model_files

    return get_model_files("gfpgan", "GFPGANv1.4.onnx")[0]


def available() -> bool:
    """模型文件存在才返回 True。"""
    try:
        return __import__("os").path.isfile(_model_path())
    except Exception:  # noqa: BLE001
        return False


def _get_session():
    global _SESSION, _SESSION_FAILED
    if _SESSION is not None:
        return _SESSION
    if _SESSION_FAILED:
        return None
    try:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.log_severity_level = 3
        opts.enable_cpu_mem_arena = False
        _SESSION = onnxruntime.InferenceSession(
            _model_path(), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        return _SESSION
    except Exception as exc:  # noqa: BLE001
        _SESSION_FAILED = True
        print("[face_restore] GFPGAN 加载失败，退回超分：{}".format(exc))
        return None


def _face_mask_512() -> np.ndarray:
    """512 上的脸形软掩膜：椭圆 + 大核高斯羽化。"""
    mask = np.zeros((512, 512), np.uint8)
    cv2.ellipse(
        mask,
        _MASK_CENTER,
        _MASK_AXES,
        0,
        0,
        360,
        255,
        -1,
    )
    return cv2.GaussianBlur(mask, (_MASK_BLUR, _MASK_BLUR), 0).astype(np.float32) / 255.0


def _preprocess(face_bgr: np.ndarray) -> np.ndarray:
    img = cv2.resize(face_bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img / 255.0 - 0.5) / 0.5  # [0,1] -> [-1,1]
    return np.expand_dims(img, axis=0).transpose(0, 3, 1, 2)  # NCHW


def _postprocess(out: np.ndarray) -> np.ndarray:
    out = out[0]  # [3,512,512]
    out = np.clip(out, -1, 1)
    out = (out + 1) / 2
    out = out.transpose(1, 2, 0) * 255.0
    out = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2BGR)
    return out.astype(np.uint8)


def _template_eye_mouth_ratio() -> float:
    """FFHQ 模板的「眼距 / 眼-嘴中线距」比值，作为形状是否可套模板的基准。"""
    t = _FACE_TEMPLATE
    eye = float(np.linalg.norm(t[1] - t[0]))
    eye_mid = (t[0] + t[1]) * 0.5
    mouth_mid = (t[3] + t[4]) * 0.5
    return eye / max(1e-6, float(np.linalg.norm(mouth_mid - eye_mid)))


_TPL_EYE_MOUTH_RATIO = _template_eye_mouth_ratio()


def _shape_signature(bgr: np.ndarray) -> Optional[dict]:
    """取最大人脸的几何指纹（脸框宽高比 + 五官比值），用于重建前后自检。"""
    try:
        from creator.face.face_detector import detect_faces

        faces = detect_faces(bgr, "yunet")
    except Exception:  # noqa: BLE001
        return None
    if faces is None or len(faces) == 0:
        return None
    face = faces[0]
    rect = face.get("rectangle") if isinstance(face, dict) else None
    if rect is None:
        return None
    x, y, fw, fh = (float(v) for v in rect[:4])
    sig = {"aspect": fw / max(1.0, fh)}
    lm = face.get("landmarks")
    if lm is not None and len(lm) >= 5:
        lm = np.asarray(lm, dtype=np.float32)
        eye = float(np.linalg.norm(lm[1] - lm[0]))
        eye_mid = (lm[0] + lm[1]) * 0.5
        mouth_mid = (lm[3] + lm[4]) * 0.5
        sig["ratio"] = eye / max(1e-3, float(np.linalg.norm(mouth_mid - eye_mid)))
    return sig


def _eye_windows() -> list:
    """512 对齐空间里两只眼的保护窗（中心、半宽半高），按模板 5 点推出。"""
    t = _FACE_TEMPLATE
    wins = []
    for idx in (0, 1):  # 右眼 / 左眼
        cx, cy = float(t[idx][0]), float(t[idx][1])
        wins.append((cx, cy, 58.0, 40.0))
    return wins


def _dark_centroid(img: np.ndarray, win) -> Optional[tuple]:
    """窗内深色像素（虹膜/睫毛）的重心，用来判断重建有没有把眼睛挪位。"""
    cx, cy, hw, hh = win
    x0 = int(max(0, round(cx - hw)))
    x1 = int(min(img.shape[1], round(cx + hw)))
    y0 = int(max(0, round(cy - hh)))
    y1 = int(min(img.shape[0], round(cy + hh)))
    if x1 - x0 < 8 or y1 - y0 < 6:
        return None
    crop = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mask = gray < 85
    if int(mask.sum()) < 12:
        return None
    ys, xs = np.nonzero(mask)
    return (float(xs.mean() + x0), float(ys.mean() + y0))


def _protect_eyes(aligned: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """重建结果的眼睛如果相对原图挪位，就把那只眼换回原图。

    GFPGAN 会把五官重画一遍，遇到轻微不对称、发丝遮挡或低清时，常见一侧
    眼睛被画成另一个形状（眼白露得不对、瞳孔位置偏）——成品看着就是
    「这个人被换掉了」。这里以原图虹膜重心为锚：偏移超过阈值就整窗回贴原眼，
    边缘羽化，避免出现方形接缝。
    """
    out = fixed.copy()
    for win in _eye_windows():
        c_old = _dark_centroid(aligned, win)
        c_new = _dark_centroid(fixed, win)
        if c_old is None or c_new is None:
            continue
        shift = float(np.hypot(c_new[0] - c_old[0], c_new[1] - c_old[1]))
        if shift <= EYE_SHIFT_TOL:
            continue
        cx, cy, hw, hh = win
        x0 = int(max(0, round(cx - hw)))
        x1 = int(min(out.shape[1], round(cx + hw)))
        y0 = int(max(0, round(cy - hh)))
        y1 = int(min(out.shape[0], round(cy + hh)))
        if x1 - x0 < 8 or y1 - y0 < 6:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        m[:] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), 6.0)[:, :, None]
        out[y0:y1, x0:x1] = (
            out[y0:y1, x0:x1] * (1.0 - m) + aligned[y0:y1, x0:x1] * m
        ).astype(np.uint8)
        print("[face_restore] 单眼重建偏移 {:.1f}px，已回贴原眼".format(shift))
    return out


def restore_faces(image: np.ndarray, report: Optional[Dict] = None) -> np.ndarray:
    """对图中所有人脸做 GFPGAN 修复并融合回原图。

    Args:
        image: BGR ndarray（3 通道）。
        report: 可选字典，写入 ``face_restored``（修复成功的人脸数，0 表示未触发）。

    Returns:
        修复后 BGR；无人脸 / 无模型 / 失败时原样返回。
    """
    if report is not None:
        report["face_restored"] = 0
    if image is None or image.size == 0:
        return image
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] < 3:
        return image
    bgr = np.ascontiguousarray(image[:, :, :3])
    session = _get_session()
    if session is None:
        return bgr

    global _MASK512
    if _MASK512 is None:
        _MASK512 = _face_mask_512()

    try:
        from creator.face.face_detector import detect_faces

        faces = detect_faces(bgr, "yunet")
    except Exception as exc:  # noqa: BLE001
        print("[face_restore] 人脸检测失败，跳过：{}".format(exc))
        return bgr
    if faces is None or len(faces) == 0:
        return bgr

    h, w = bgr.shape[:2]
    result = bgr.copy()
    restored = 0
    for face in faces:
        lm = face["landmarks"]  # 5×2，顺序 右眼 / 左眼 / 鼻 / 右嘴 / 左嘴
        if lm is None or lm.shape[0] < 5:
            continue
        lm = lm.astype(np.float32)
        # 形状门禁①：本人「眼距 / 眼-嘴中线距」与 FFHQ 模板差太远时，相似变换
        # 只能整体缩放旋转，必然把脸拉成模板那种比例 —— 宽脸变窄长、窄脸变圆胖，
        # 出片就是「修成妖怪」。这种脸直接不重建，保留原五官。
        _eye_d = float(np.linalg.norm(lm[1] - lm[0]))
        _eye_mid = (lm[0] + lm[1]) * 0.5
        _mouth_mid = (lm[3] + lm[4]) * 0.5
        _src_ratio = _eye_d / max(1e-3, float(np.linalg.norm(_mouth_mid - _eye_mid)))
        _dev = abs(_src_ratio / _TPL_EYE_MOUTH_RATIO - 1.0)
        if _dev > EYE_MOUTH_RATIO_TOL:
            print(
                "[face_restore] 脸型比例偏离模板 {:.0%}（> {:.0%}），跳过重建，保留原五官"
                .format(_dev, EYE_MOUTH_RATIO_TOL)
            )
            if report is not None:
                report["face_restore_skipped"] = "shape"
            continue
        # 相似变换：原图人脸 -> 512 标准模板（顺便去掉 roll 倾斜）
        M, _ = cv2.estimateAffinePartial2D(lm, _FACE_TEMPLATE)
        if M is None:
            continue
        if np.linalg.det(M[:2, :2]) <= 0:  # 排除镜像退化
            continue
        # 形状门禁②：5 点对不上模板（关键点跑偏 / 低头 / 大侧脸）时残差会很大，
        # 硬对齐等于凭模板猜五官位置，同样放弃。
        _proj = cv2.transform(lm.reshape(1, -1, 2), M).reshape(-1, 2)
        _resid = float(np.mean(np.linalg.norm(_proj - _FACE_TEMPLATE, axis=1)))
        if _resid > ALIGN_RESIDUAL_TOL:
            print(
                "[face_restore] 关键点对齐残差 {:.1f}px（> {:.0f}px），跳过重建"
                .format(_resid, ALIGN_RESIDUAL_TOL)
            )
            if report is not None:
                report["face_restore_skipped"] = "align"
            continue
        aligned = cv2.warpAffine(
            bgr, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        inp = _preprocess(aligned)
        out = session.run(
            [session.get_outputs()[0].name],
            {session.get_inputs()[0].name: inp},
        )[0]
        fixed = _postprocess(out)
        fixed = _protect_eyes(aligned, fixed)
        # 反变换回原图坐标
        M_inv = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(
            fixed, M_inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        mask_back = cv2.warpAffine(
            _MASK512, M_inv, (w, h), flags=cv2.INTER_LINEAR
        )
        mask_back = np.clip(mask_back, 0, 1)[:, :, None]
        result = (result * (1 - mask_back) + back * mask_back).astype(np.uint8)
        restored += 1

    if restored:
        # 重建后的整体自检：拿修复图再检一次脸，脸框宽高比或五官比值明显变了，
        # 说明这一版重建把脸换成了另一个人（"妖怪"），整图回退，宁可不修。
        _before = _shape_signature(bgr)
        _after = _shape_signature(result)
        if _before and _after:
            _d_asp = abs(_after["aspect"] / max(1e-3, _before["aspect"]) - 1.0)
            _d_ratio = 0.0
            if "ratio" in _before and "ratio" in _after:
                _d_ratio = abs(_after["ratio"] / max(1e-3, _before["ratio"]) - 1.0)
            if _d_asp > SHAPE_ASPECT_TOL or _d_ratio > SHAPE_RATIO_TOL:
                print(
                    "[face_restore] 重建后脸型偏移过大（宽高比 {:.0%}、五官比 {:.0%}），"
                    "已回退原脸".format(_d_asp, _d_ratio)
                )
                if report is not None:
                    report["face_restored"] = 0
                    report["face_restore_skipped"] = "postcheck"
                return bgr

    if report is not None:
        report["face_restored"] = restored
    return result if restored else bgr

#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
低画质照片增强 — HivisionIDPhotos

老照片 / 扫描件 / 微信反复转发压缩后的证件照，往往分辨率低、整体发糊。
直接送去抠图与严格对齐，人脸边缘会发虚、五官对比不足。本模块在「抠图之前」
先做一道保守的增强，不改变人脸几何形状，只提升清晰度与层次：

1. 边缘保留去噪（bilateral）：压掉 JPG 块噪声，同时不吃掉五官边缘；
2. 亮度/对比自适应（CLAHE，只作用在 L 通道）：把发灰的照片拉回正常层次；
3. Unsharp Mask 轻度锐化：补偿模糊，参数刻意保守，避免出现「塑料感」白边；
4. 分辨率不足时（短边 < MIN_SHORT_SIDE）用 Lanczos 放大：让后续抠图与
   严格对齐有足够像素可用。

判定策略（mode）：
- "off"   关闭，原图直通；
- "auto"  只在**真的不够用**时才动手：清晰度 ≥ 45 且短边 ≥ 500 视为够用，
          原图直通；清晰度 < 25 才走 Real-ESRGAN + GFPGAN 重建，其间走传统
          增强。够用的照片不做任何重采样，避免 AI 重绘带来的毛边/锯齿。
- "force" 无条件走传统增强；
- "ai"    无条件走 Real-ESRGAN 超分修复（模型缺失时才回退传统）。

所有参数都是确定性的，不引入额外模型文件。
"""
from typing import Dict

import cv2
import numpy as np

from . import superres
from . import face_restore
from . import oversharpen_fix
from creator import unify_config as CFG

# 清晰度高于该值就判定「原片够用」，自动模式**不做任何增强**。
# 只有真正模糊（人脸方差低于 SHARPNESS_AI_MIN）才动，其余原样出片；
# 判定之后也只做轻度增强，不做重建。
SHARPNESS_MIN: float = 30.0
# 低于该值（真的糊）时，自动模式改用 Real-ESRGAN + GFPGAN 重建
SHARPNESS_AI_MIN: float = 25.0
# 短边低于该值视为分辨率不足
MIN_SHORT_SIDE: int = 500
# 放大目标短边
UPSCALE_SHORT_SIDE: int = 900

# 原片本来就锐时，再叠 CLAHE + 0.55 unsharp 会得到白镶边、砂砾感皮肤、塑料脸。
# 开启后出片前统一过一遍过锐光晕抑制；关闭则可能看到轮廓外一圈白亮镶边。
HALO_FIX: bool = True
SHARP_STRONG: float = 90.0                    # 人脸锐度高于此值，unsharp 量打折到 0.70
SHARP_VERY_STRONG: float = 140.0              # 高于此值只留 0.40，避免放大噪点
# CLAHE 的使用门槛：人脸锐度低到这个值（又糊又平）才允许提局部对比。
# 不设门槛会让清晰照片也吃到 CLAHE，把肤色本身的深浅差异放大成浊斑。
FLAT_CONTRAST_SHARPNESS: float = 18.0


def _face_sharpness(bgr: np.ndarray) -> float:
    """只量人脸区域的 Laplacian 方差。

    44.6，落到「画质偏低」的 45 门槛下方，被 CLAHE + unsharp 叠成了砂砾感
    皮肤和白镶边）。人脸区域的方差才代表「这张脸本身是否够清晰」。
    """
    try:
        from creator.face.face_detector import detect_faces_yunet
        faces = detect_faces_yunet(bgr)
    except Exception:  # noqa: BLE001
        return 0.0
    if faces is None or len(faces) == 0:
        return 0.0
    h, w = bgr.shape[:2]
    x, y, fw, fh = (float(v) for v in faces[0][:4])
    pad_w, pad_h = 0.15 * fw, 0.18 * fh
    x0 = int(max(0, x - pad_w))
    x1 = int(min(w, x + fw + pad_w))
    y0 = int(max(0, y - pad_h))
    y1 = int(min(h, y + fh + pad_h))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return 0.0
    crop = bgr[y0:y1, x0:x1, :3]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def assess(image: np.ndarray) -> Dict[str, float]:
    """评估图像清晰度与分辨率，供日志与自动判定使用。"""
    if image is None or image.size == 0:
        return {"sharpness": 0.0, "short_side": 0.0, "need_enhance": 1.0,
                "face_sharpness": 0.0, "sharp_eff": 0.0}
    gray = image
    if image.ndim == 3:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    face_sharp = _face_sharpness(image)
    # 有人脸就以脸部为准（脸部测不到才退回整幅）
    sharp_eff = face_sharp if face_sharp > 0 else sharpness
    short_side = float(min(image.shape[0], image.shape[1]))
    need = 1.0 if (sharp_eff < SHARPNESS_MIN or short_side < MIN_SHORT_SIDE) else 0.0
    return {
        "sharpness": round(sharpness, 1),
        "face_sharpness": round(face_sharp, 1),
        "sharp_eff": round(sharp_eff, 1),
        "short_side": short_side,
        "need_enhance": need,
    }


def _upscale(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    short = min(h, w)
    if short >= MIN_SHORT_SIDE:
        return image
    scale = min(2.0, UPSCALE_SHORT_SIDE / float(short))
    if scale <= 1.05:
        return image
    return cv2.resize(
        image,
        (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_LANCZOS4,
    )


def _denoise(image: np.ndarray) -> np.ndarray:
    """边缘保留的轻度去噪，只处理彩色三通道。"""
    if image.ndim != 3 or image.shape[2] < 3:
        return image
    return cv2.bilateralFilter(image[:, :, :3], d=5, sigmaColor=28, sigmaSpace=28)


def _local_contrast(image: np.ndarray) -> np.ndarray:
    """CLAHE 只作用在 LAB 的 L 通道，避免偏色。"""
    if image.ndim != 3 or image.shape[2] < 3:
        return image
    lab = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _unsharp(image: np.ndarray, amount: float = 0.55, sigma: float = 1.2) -> np.ndarray:
    """Unsharp Mask：image + amount * (image - blur)。"""
    blur = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1.0 + amount, blur, -amount, 0)


# 背景：清晰度判定按人脸口径，绝大多数成片的照片直接「跳过增强」，
# 原片自带的肤色不均、色噪、眼睛和下颌的浊斑就原样带到成片里 —— 看起来
# 就是「脏」。整幅锐化/CLAHE 会把这类浊斑放大成砂砾感，所以这里反过来：
# 只压噪声与色斑，不碰细节对比。
CLEAN_ENABLE: bool = True
# 亮度噪声：中度保边去噪（比 legacy 的 sigmaColor=28 更轻，不吃眼睫毛）
CLEAN_LUMA_SIGMA: int = 18
# 色度噪声：a/b 通道中值，专门清掉脸颊、眼下的黄绿浊斑（不影响明暗细节）
CLEAN_CHROMA_KERNEL: int = 5


def _chroma_clean(image: np.ndarray) -> np.ndarray:
    """只对 LAB 的 a/b（颜色）通道做中值，压掉皮肤上的浊斑与 JPG 色噪。

    明度 L 完全不动，所以眼眶、下颌、发际的高光阴影都在，不会变成磨皮脸；
    中值对边缘是保边的，肤色与背景交界也不会被晕开。4:4:4 出片保住了色度
    细节，这一步正好把色度里的脏点清掉。
    """
    if image.ndim != 3 or image.shape[2] < 3:
        return image
    lab = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    k = CLEAN_CHROMA_KERNEL
    if k >= 3:
        a = cv2.medianBlur(a, k)
        b = cv2.medianBlur(b, k)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _clean_only(image: np.ndarray) -> np.ndarray:
    """跳过增强时也做的一步轻量清理：去亮度噪 + 清色度斑。

    刻意不含任何锐化、不含 CLAHE —— 清晰度够的照片本来就不该再被加工，
    但仍值得把源片的噪声与色斑压一压，否则成片显脏。
    """
    if image.ndim != 3 or image.shape[2] < 3:
        return image
    out = cv2.bilateralFilter(
        image[:, :, :3], d=5, sigmaColor=CLEAN_LUMA_SIGMA, sigmaSpace=CLEAN_LUMA_SIGMA
    )
    return _chroma_clean(out)


def enhance(image: np.ndarray, mode: str = "auto", report: Dict | None = None) -> np.ndarray:
    """按 mode 增强画质。

    Args:
        image: BGR ndarray（原始上传照片）。
        mode: "off" / "auto" / "force" / "ai"。
        report: 可选的字典，函数会把本次**实际**走的路径写进去，供界面日志
            展示（"ai" 超分 / "legacy" 传统 / "skip" 判定不需要 / "off" 关闭）。
            默认 None 时不产生任何副作用。

    Returns:
        增强后的 BGR；不满足增强条件时原样返回同一对象。
    """

    def _mark(kind: str) -> None:
        if report is not None:
            report["kind"] = kind

    if image is None or image.size == 0:
        _mark("skip")
        return image
    mode = (mode or "auto").lower()
    if mode in ("off", "false", "0", "关闭"):
        _mark("off")
        return image
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3:
        _mark("skip")
        return image

    # 统一成 3 通道 BGR（去掉 alpha，后续抠图不需要）
    bgr = np.ascontiguousarray(image[:, :, :3])

    info = assess(bgr)
    if report is not None:
        # 让上层知道这张源图本来有多糊 —— 太糊的图超分也只能补边缘，
        # 五官细节已经不存在，值得在日志里提醒换原片。
        report["sharpness"] = float(info["sharpness"])
        report["face_sharpness"] = float(info.get("face_sharpness", 0.0))
    use_ai = False
    if mode in ("ai", "ai修复", "修复"):
        use_ai = True
    elif mode in ("auto", "自动", ""):
        if info["need_enhance"] < 0.5:
            # 够清晰：不锐化、不提对比 —— 但也不该原样放过去。源片自带的
            if CLEAN_ENABLE:
                _mark("clean")
                return _clean_only(bgr)
            _mark("skip")
            return image
        print(
            "[enhance] 画质偏低（人脸清晰度 {sharp_eff}, 整幅 {sharpness}, 短边 {short_side:.0f}），执行增强"
            .format(**info)
        )
        # 极糊的照片走 Real-ESRGAN（有模型才走），否则传统增强
        use_ai = info["sharp_eff"] < SHARPNESS_AI_MIN and superres.available()

    did_ai = False
    if use_ai:
        restored = superres.restore(bgr)
        if restored is not None:
            # 超分结果若远大于原图，缩回原尺寸即可：细节已由模型补出，
            # 保留巨大尺寸只会拖慢后续抠图与对齐
            if max(restored.shape[:2]) > max(bgr.shape[:2]) * 1.5:
                restored = cv2.resize(
                    restored, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA
                )
            print("[enhance] 已用 Real-ESRGAN 修复：{}x{} -> {}x{}"
                  .format(bgr.shape[1], bgr.shape[0], restored.shape[1], restored.shape[0]))
            bgr = restored
            did_ai = True
        else:
            # 无模型 / 加载失败：继续走传统增强
            print("[enhance] 超分模型不可用，回退传统增强")

    # 人脸专属重建：在超分之后再做人脸重建，效果最好；只在 AI 路径下做，
    # 避免把好照片也过度磨皮。无人脸 / 无模型 / 开关关闭时返回原 bgr。
    #
    # 人脸重建只修五官，不做整脸重绘：证件照是身份凭证，换脸即废片。
    #
    # 极糊图跑两遍 GFPGAN：第一遍修五官，第二遍以已修好的脸为输入再收敛一次。
    face_ok = False
    if use_ai and getattr(CFG, "FACE_RESTORE", True) and face_restore.available():
        # 注意：report 可能为 None（批量工具就直接不传）。不能用
        # ``(report or {}).get(...)`` 取计数 —— report 为 None 时永远取到 0，
        # 「极糊图跑两遍」和 ``did_ai`` 判断就全都不生效，这里用本地字典兜底。
        face_report = report if report is not None else {}
        bgr = face_restore.restore_faces(bgr, report=face_report)
        restored_n = int(face_report.get("face_restored", 0) or 0)
        face_ok = restored_n > 0
        if restored_n:
            print("[enhance] 已用 GFPGAN 重建人脸五官")
            heavy = info["sharpness"] < getattr(CFG, "FACE_RESTORE_HEAVY_SHARPNESS", 60.0)
            if heavy and getattr(CFG, "FACE_RESTORE_DOUBLE_PASS", True):
                bgr = face_restore.restore_faces(bgr, report=face_report)
                print("[enhance] 极糊图：GFPGAN 第二遍收敛（肤色更自然）")
            did_ai = True

    if did_ai:
        _mark("ai")
        # 人脸已被 GFPGAN 处理过时更克制，避免与重建细节叠加出塑料感
        res = np.clip(
            _unsharp(bgr, amount=0.22 if face_ok else 0.30, sigma=1.0), 0, 255
        ).astype(np.uint8)
        # GFPGAN 重建过的皮肤常带淡色斑，出片前清一遍色度
        if CLEAN_ENABLE:
            res = _chroma_clean(res)
        return oversharpen_fix.suppress_if_halo(res, report) if HALO_FIX else res

    out = _upscale(bgr)
    out = _denoise(out)
    # 原片本来就锐：CLAHE 和大剂量 unsharp 叠上去只会得到砂砾感和白镶边
    sh = float(info.get("sharp_eff", info.get("sharpness", 0.0)) or 0.0)
    if CLEAN_ENABLE:
        out = _chroma_clean(out)
    # CLAHE 只在「又糊又平」的图上用：clipLimit 从 1.6 降到 1.0，因为 1.6 会
    # 把肤色本身的深浅差异放大成一片片浊斑（成片显脏），代价远大于收益。
    if sh < FLAT_CONTRAST_SHARPNESS:
        out = _local_contrast(out)
    amount = 0.55 if out.shape[0] == bgr.shape[0] else 0.4
    if sh >= SHARP_VERY_STRONG:
        amount *= 0.40
    elif sh >= SHARP_STRONG:
        amount *= 0.70
    out = _unsharp(out, amount=amount)
    _mark("legacy")
    out = np.clip(out, 0, 255).astype(np.uint8)
    return oversharpen_fix.suppress_if_halo(out, report) if HALO_FIX else out


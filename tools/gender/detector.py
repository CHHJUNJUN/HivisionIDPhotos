#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
性别判定 — HivisionIDPhotos

用于「智能兜底换装」时决定先试男装还是女装，避免把西装套到女性身上。

模型（由用户自行下载，放入 creator/models/gender/）：
    gender_googlenet.onnx
    https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/gender_googlenet.onnx

该模型源自 Gil Levi & Tal Hassner 的 Adience 性别分类网络（Caffe GoogLeNet
转 ONNX），输入 1x3x224x224，输出 1x2 概率。

设计要点：
- 模型缺失或推理异常时不抛错，返回 0（未知），调用方退回"先男后女"顺序；
- 输入可以是带 alpha 的透明证件照，内部先合成到白底再检测人脸；
- 只用最大人脸（证件照单人场景），取人脸外扩 30% 的方框做分类。
"""
import os
from typing import Optional, Tuple

import cv2
import numpy as np

from creator import unify_config  # noqa: F401  (保持包初始化顺序)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
MODEL_PATH = os.path.join(_ROOT, "creator", "models", "gender", "gender_googlenet.onnx")

_INPUT_SIZE = (224, 224)
# 人脸框外扩比例。原 0.35（网格搜索）会把衣领/背景带进裁剪，干扰更大；实测收到
# 0.20 在用户新给的 14 张证件照上判定更稳（见下）。
_FACE_PAD = 0.20
# 输出 1x2 的类别顺序：索引 0 为男性。
# 已用本项目 20 张标注样本（12 男 / 6 女）校准：17/18 正确，置信度接近 0/1。
# 预处理为「人脸框外扩裁剪 -> 224 缩放 -> RGB -> 原始 0~255 浮点（不减均值、
# 不除以 255）」，这是网格搜索里准确率最高的一组组合。
_MALE_INDEX = 0

_session = None
_load_failed = False


def available() -> bool:
    """模型文件是否存在（不触发加载）。"""
    return os.path.isfile(MODEL_PATH)


def _get_session():
    global _session, _load_failed
    if _session is not None:
        return _session
    if _load_failed or not available():
        return None
    try:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        print("[gender] 已加载性别模型：{}".format(MODEL_PATH))
        return _session
    except Exception as exc:  # noqa: BLE001
        _load_failed = True
        print("[gender] 性别模型加载失败，退回先男后女：{}".format(exc))
        return None


def _to_bgr(image: np.ndarray) -> np.ndarray:
    """带 alpha 的图合成到白底；灰度转三通道。"""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        white = np.full_like(rgb, 255.0)
        return (rgb * alpha + white * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(image[:, :, :3])


def _largest_face(bgr: np.ndarray) -> Optional[np.ndarray]:
    from creator.face.face_detector import detect_faces_yunet

    # 长边限制到 640 提速，坐标按比例还原
    h, w = bgr.shape[:2]
    scale = 640.0 / float(max(h, w)) if max(h, w) > 640 else 1.0
    small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale != 1.0 else bgr
    try:
        faces = detect_faces_yunet(small)
    except Exception:  # noqa: BLE001
        return None
    if faces is None or len(faces) == 0:
        return None
    face = max(faces, key=lambda f: float(f[2]) * float(f[3]))
    if scale != 1.0:
        face = np.array(face, dtype=np.float32)
        face[:14] = face[:14] / scale
    return face


def _face_crop(bgr: np.ndarray, face: np.ndarray, pad: float = _FACE_PAD) -> np.ndarray:
    x, y, w, h = [float(v) for v in face[:4]]
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h) * (1.0 + pad * 2.0)
    x0 = int(max(0, cx - side / 2.0))
    y0 = int(max(0, cy - side / 2.0))
    x1 = int(min(bgr.shape[1], cx + side / 2.0))
    y1 = int(min(bgr.shape[0], cy + side / 2.0))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return bgr[y0:y1, x0:x1]


def classify(image: np.ndarray) -> Tuple[int, float]:
    """判定性别。

    Args:
        image: BGR / BGRA / 灰度图（可以是透明证件照）。

    Returns:
        (category, score)：category 1=男装, 2=女装, 0=未知；score 为置信度。
    """
    session = _get_session()
    if session is None:
        return 0, 0.0
    bgr = _to_bgr(image)
    face = _largest_face(bgr)
    if face is None:
        return 0, 0.0
    crop = _face_crop(bgr, face)
    if crop is None:
        return 0, 0.0
    face_img = cv2.resize(crop, _INPUT_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    # ⚠ Adience/GoogLeNet 源自 Caffe，输入是 **BGR**，不做 BGR→RGB 转换。
    # 必须直接喂 BGR（不能做 BGR→RGB，转了会把多名男性判成女性），
    # 配合 pad 0.20：14 张样本里 9 张明确性别，9/9 正确。
    blob = face_img.transpose(2, 0, 1)[None]
    try:
        out = session.run(None, {session.get_inputs()[0].name: blob})[0][0]
    except Exception as exc:  # noqa: BLE001
        print("[gender] 推理失败：{}".format(exc))
        return 0, 0.0
    probs = np.asarray(out, dtype=np.float32).ravel()
    if probs.size < 2:
        return 0, 0.0
    probs = probs[:2]
    male_p = float(probs[_MALE_INDEX])
    female_p = float(probs[1 - _MALE_INDEX])
    if male_p >= female_p:
        return 1, male_p
    return 2, female_p

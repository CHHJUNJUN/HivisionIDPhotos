#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Real-ESRGAN 超分修复 — HivisionIDPhotos

复用项目自带的 real_esrgan_general_x4v3 量化模型，把低分辨率 / 反复压缩后发糊的
老证件照先"修"一遍再进入后续流程。

实现要点：
- 模型固定 128×128 输入、四周 8 像素重叠，按 112 核心块滑动推理，任意宽高都
  能处理，且分块接缝通过重叠裁切消除；
- 推理前把长边压到 MAX_SIDE（默认 512），避免块数过多导致 CPU 上过慢；
- 输出为 RGB，本模块统一转回 BGR 交给调用方；
- 会话缓存复用，批量处理时只加载一次模型。

没有模型文件时 available() 为 False，调用方退回传统增强，不会报错。
"""
import os
from typing import Optional

import cv2
import numpy as np

MAX_SIDE = 512
CORE = 112
PAD = 8
SCALE = 4
# 量化模型输出还原参数
_ZERO_POINT = 25.0
_SCALE_FACTOR = 0.004972138907760382

_session = None
_session_failed = False


def _model_paths():
    from creator.choose_handler import choose_superres_model
    from tools.model_files import get_model_files

    directory = choose_superres_model("realEsrgan")
    return get_model_files(
        directory,
        "real_esrgan_general_x4v3.onnx",
        "real_esrgan_general_x4v3.data",
    )


def available() -> bool:
    try:
        path, _ = _model_paths()
        return os.path.isfile(path)
    except Exception:  # noqa: BLE001
        return False


def _get_session():
    global _session, _session_failed
    if _session is not None:
        return _session
    if _session_failed:
        return None
    try:
        import onnxruntime

        model_path, _ = _model_paths()
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        options.enable_cpu_mem_arena = False
        _session = onnxruntime.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        return _session
    except Exception as exc:  # noqa: BLE001
        _session_failed = True
        print("[superres] Real-ESRGAN 加载失败，退回传统增强：{}".format(exc))
        return None


def restore(image: np.ndarray, max_side: int = MAX_SIDE) -> Optional[np.ndarray]:
    """用 Real-ESRGAN 修复并放大，返回 BGR；不可用时返回 None。"""
    if image is None or image.size == 0:
        return None
    session = _get_session()
    if session is None:
        return None

    bgr = image[:, :, :3] if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = bgr.shape[:2]
    work = bgr
    if max(height, width) > max_side:
        ratio = max_side / float(max(height, width))
        work = cv2.resize(
            bgr,
            (max(1, int(round(width * ratio))), max(1, int(round(height * ratio)))),
            interpolation=cv2.INTER_AREA,
        )
    work_h, work_w = work.shape[:2]
    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)

    padded_h = ((work_h + CORE - 1) // CORE) * CORE
    padded_w = ((work_w + CORE - 1) // CORE) * CORE
    padded = cv2.copyMakeBorder(
        rgb, PAD, PAD + padded_h - work_h, PAD, PAD + padded_w - work_w,
        cv2.BORDER_REFLECT_101,
    )
    canvas = np.empty((padded_h * SCALE, padded_w * SCALE, 3), dtype=np.uint8)
    input_name = session.get_inputs()[0].name

    for top in range(0, padded_h, CORE):
        for left in range(0, padded_w, CORE):
            tile = padded[top:top + CORE + PAD * 2, left:left + CORE + PAD * 2]
            tensor = np.ascontiguousarray(np.transpose(tile, (2, 0, 1))[None], dtype=np.uint8)
            out = session.run(None, {input_name: tensor})[0][0]
            out = np.transpose(out, (1, 2, 0))
            out = (out.astype(np.float32) - _ZERO_POINT) * _SCALE_FACTOR
            out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
            out = out[PAD * SCALE:(PAD + CORE) * SCALE, PAD * SCALE:(PAD + CORE) * SCALE]
            canvas[
                top * SCALE:(top + CORE) * SCALE,
                left * SCALE:(left + CORE) * SCALE,
            ] = out

    restored = canvas[:work_h * SCALE, :work_w * SCALE]
    # 放大约 2 倍以内即可：再大对后续抠图/对齐没有额外收益，只是更慢更占内存
    target_scale = min(SCALE, 2.0 * max(1.0, max(height, width) / float(max(work_h, work_w))))
    target_w = max(1, int(round(work_w * target_scale)))
    target_h = max(1, int(round(work_h * target_scale)))
    restored = cv2.resize(restored, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(restored, cv2.COLOR_RGB2BGR)

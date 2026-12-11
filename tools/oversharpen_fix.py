#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""过度锐化收敛：去掉白色/深色镶边与皮肤「砂砾感」。

皮肤呈颗粒状、发际线像描了黑边，典型 Unsharp Mask 过冲（overshoot）。

成因：原片本身已经够锐（Laplacian 方差 > 140），enhance 里仍按固定
amount=0.55 做 unsharp + CLAHE 1.6，过冲叠在过冲上。

本模块两个能力：
    halo_score        量化「过冲/镶边」强度（0~1，越大越过度）
    suppress_halo     中值封顶：把偏离邻域中值超过 tol 的像素拉回来，
                      1~2px 的亮暗镶边被抹掉，纹理和轮廓不受影响
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# 偏离邻域中值多少算「过冲镶边」
TOL_DEFAULT = 10.0
# halo_score 判为「过度锐化」的阈值
HALO_BAD = 0.30


def halo_score(bgr: np.ndarray) -> float:
    """过冲强度：边缘两侧 1~2px 亮暗带的能量占强弱边梯度之比。"""
    if bgr is None or bgr.ndim != 3:
        return 0.0
    gray = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    med = cv2.medianBlur(gray.astype(np.uint8), 5).astype(np.float32)
    over = gray - med
    grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2
    grad += cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    grad = np.sqrt(grad)
    strong = grad > 25.0
    if int(strong.sum()) < 200:
        return 0.0
    # 强边附近的过冲量（绝对值），扣掉 6 的底噪
    halo = np.maximum(np.abs(over) - 6.0, 0.0)
    energy = float(halo[strong].mean())
    return float(np.clip(energy / 32.0, 0.0, 1.0))


def suppress_halo(bgr: np.ndarray, tol: float = TOL_DEFAULT,
                  blend: float = 0.75, report: Optional[dict] = None
                  ) -> np.ndarray:
    """中值封顶收敛过冲。blend 为「封顶结果」的混合比，1.0 表示完全替换。"""
    if bgr is None or bgr.ndim != 3:
        return bgr
    src = bgr[:, :, :3].astype(np.float32)
    med = cv2.medianBlur(bgr[:, :, :3], 5).astype(np.float32)
    diff = src - med
    clamped = med + np.clip(diff, -tol, tol)
    out = src * (1.0 - blend) + clamped * blend
    out = np.clip(out, 0, 255).astype(np.uint8)
    if bgr.shape[2] == 4:
        out = np.dstack([out, bgr[:, :, 3]])
    if report is not None:
        report["halo_suppressed"] = True
    return out


def suppress_if_halo(bgr: np.ndarray, report: Optional[dict] = None,
                     tol: float = TOL_DEFAULT) -> np.ndarray:
    """测到过度锐化才收敛，正常片子一律原样返回。"""
    score = halo_score(bgr)
    if report is not None:
        report["halo_score"] = round(score, 3)
    if score < HALO_BAD:
        return bgr
    amount = float(np.clip((score - HALO_BAD) / 0.5, 0.25, 1.0))
    res = suppress_halo(bgr, tol=tol, blend=0.55 + 0.35 * amount, report=report)
    print("[锐化收敛] halo={:.2f} → 中值封顶 tol={:.0f} 混合 {:.2f}"
          .format(score, tol, 0.55 + 0.35 * amount))
    return res

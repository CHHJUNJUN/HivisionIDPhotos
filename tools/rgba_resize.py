#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
带 alpha 的等比缩放 —— 必须按「预乘 alpha」重采样。

  「选择重建，左右两侧肩膀出现扭曲和黑雾」

抠图输出的 BGRA 里，alpha 通道之外的那片区域 RGB 并不是「无效数据」，
而是**原照片的颜色**：长发旁边是深色头发、外套旁边是深蓝衣服。直接对
BGRA 四通道做 `cv2.resize(..., INTER_LANCZOS4)` 有两个后果：

1. 插值会把 alpha=0 区域的深色 RGB 混进 alpha 过渡带 —— 合成到背景后
   就是边缘一圈发黑的雾状拖影（越深色的衣服越明显）；
2. LANCZOS4 有负比重振铃，在 alpha 0→255 的陡边上会过冲，半透明带被
   拉成一条条横向条纹，视觉上就是「肩膀扭曲」。

正确做法是标准 alpha 合成数学：先乘 alpha 再插值，插完再除回去。
这样 alpha=0 的像素权重恒为 0，边缘颜色完全由前景决定，不会渗黑。
"""
from typing import Sequence

import cv2
import numpy as np


def resize_rgba(
    image: np.ndarray,
    size: Sequence[int],
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """对 BGRA/BGRA-like 图做预乘 alpha 缩放。

    Args:
        image: HxWx4 的 BGRA（也接受 HxWx3，此时退化为普通 resize）。
        size: (宽, 高)，与 cv2.resize 一致。
        interpolation: 插值方式。默认 INTER_LINEAR —— 放大倍数通常只有
            1.0~1.2，LINEAR 足够，且不像 LANCZOS4 那样在 alpha 陡边上振铃。

    Returns:
        缩放后的 BGRA uint8。
    """
    if image is None or image.size == 0:
        return image
    new_w, new_h = int(size[0]), int(size[1])
    if new_w <= 0 or new_h <= 0:
        return image
    if image.ndim == 2:
        return cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    if image.shape[2] == 3:
        return cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    src = image[:, :, :4].astype(np.float32)
    alpha = src[:, :, 3:4] / 255.0
    premul = np.empty_like(src)
    premul[:, :, :3] = src[:, :, :3] * alpha
    premul[:, :, 3] = src[:, :, 3]

    out = cv2.resize(premul, (new_w, new_h), interpolation=interpolation)
    # alpha 通道在 premul 里仍是 0~255，除回去时要换回 0~1
    a = out[:, :, 3:4] / 255.0
    # 只在 alpha 真正有值的地方除回去，其余保持 0（避免除爆成噪点）
    safe = np.maximum(a, 1e-3)
    rgb = out[:, :, :3] / safe
    out[:, :, :3] = np.clip(rgb, 0.0, 255.0)
    out[:, :, 3] = np.clip(out[:, :, 3], 0.0, 255.0)
    return np.rint(out).astype(np.uint8)

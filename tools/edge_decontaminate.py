#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""抠图边缘去污（color decontamination）。

问题：
    抠图模型给出的 alpha 是软边，但 RGB 仍是**原图的混合像素** —— 边缘那一圈
    是「衣服色 × 背景色」的混合结果。合成到新底色后，这些半透明像素会把原
    背景色带进来：白色衬衫边缘发灰、深色西装的肩线糊出一圈浅灰光罩，用户
    直观感受就是「衣服明显掉色」。

    更麻烦的是「alpha 已经接近 255、颜色却还是脏的」那一圈：模型对轮廓的
    判断是硬的，颜色却还留着背景混色（深蓝西装肩线上方一条暗红/暗紫带），
    合成到蓝色背景上就是一条明显的「黑雾」。这类像素 alpha 很实，只按
    半透明带做去污永远碰不到它。

做法：
    1. 先把实心区**内缩 2px** 得到「可靠核心」，核心里的颜色才是真衣料色；
    2. 轮廓外圈（包括 alpha≈255 的脏边）一律用它最近的核心像素色替换 RGB；
    3. alpha 原样保留 —— 轮廓柔和度不变，只是颜色不再是混合色。

成本：一次腐蚀 + 一次距离变换 + 查表，920×752 约 10~15 ms，可忽略。
"""
from __future__ import annotations

import cv2
import numpy as np

# alpha 高于此值视为「不透明」，是内缩求核心的起点
_SOLID = 248
# alpha 低于此值视为完全背景，不改（改了也没意义）
_MIN_ALPHA = 2
# 核心内缩像素数。1 只处理最外 1px，脏边常常有 2~4px 宽，取 2 更干净
_CORE_PX = 2


def decontaminate_edges(bgra: np.ndarray, core_px: int = _CORE_PX) -> np.ndarray:
    """把轮廓边缘（含 alpha≈255 的脏边）的 RGB 换成内部真实衣料色。

    Args:
        bgra: BGRA 图像（抠图结果）。
        core_px: 可靠核心相对轮廓内缩的像素数。0 表示不做内缩（只处理
            半透明带）。细发丝/细带被腐蚀空时会自动退化为「全部实心都算核心」。

    Returns:
        处理后的 BGRA（原地修改并返回）。无软边或输入非法时原样返回。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    alpha = bgra[:, :, 3]
    solid = alpha >= _SOLID
    if not solid.any():
        return bgra

    core = solid
    if core_px > 0:
        k = core_px * 2 + 1
        eroded = cv2.erode(
            solid.astype(np.uint8), np.ones((k, k), np.uint8), iterations=1
        )
        core = eroded > 0
        if not core.any():
            # 前景全是细线（发丝、眼镜腿）：没有可靠核心，保留全实心为核心
            core = solid

    edge = (alpha > _MIN_ALPHA) & (~core)
    if not edge.any():
        return bgra

    # 最近核心像素的标签图：DIST_LABEL_PIXEL 会把零像素（核心）按光栅
    # 顺序编号 1..N，正好可以拿来做颜色查表
    src = np.where(core, 0, 1).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(core)
    if ys.size == 0:
        return bgra
    max_label = int(labels.max())
    lut = np.zeros((max_label + 1, 3), dtype=np.uint8)
    take = min(ys.size, max_label)
    lut[1:take + 1] = bgra[ys[:take], xs[:take], :3]

    colors = lut[labels]
    changed = edge & (labels > 0)
    bgra[:, :, :3][changed] = colors[changed]
    return bgra

#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""前景找回（alpha 补洞）。

    重抠均未改善）。这类缺失是**局部、贴边**的，左右半幅均值差被稀释，
    镜像补肩的检测口径抓不到。

做法（颜色驱动的前景找回）：
    1. 逐行估计背景色：alpha<8 的像素取中位数（行间插值补齐）；
    2. 颜色明显偏离该行背景色（默认欧氏距离 > 45）且 alpha<128 的像素
       记为候选；
    3. 只保留**与实心前景连通**的候选（4 连通），保证只补"长在身上"的
       衣料，不把背景里的深色物件/阴影整块捞回来；
    4. 候选区 alpha 置 255（RGB 不变，本就来自原片/增强图）。
    可选限制在图像下半幅（肩部丢失从不发生在头部区域），进一步降低风险。
"""
from __future__ import annotations

import cv2
import numpy as np

# 与"该行背景色"的欧氏距离阈值（BGR 三通道）
BG_DIST = 45.0
# 该行至少多少个背景像素才可信
MIN_BG_SAMPLES = 30
# 找回区面积上限（占全图比例），超过说明是"整体判崩"，交给门禁换模型
MAX_GAIN_RATIO = 0.20
# 只在下半幅动手（比例起点）
START_RATIO = 0.35


def recover_foreground(
    bgra: np.ndarray,
    bg_dist: float = BG_DIST,
    start_ratio: float = START_RATIO,
    max_gain_ratio: float = MAX_GAIN_RATIO,
    report: dict | None = None,
) -> np.ndarray:
    """按颜色把被抠掉的低对比衣料恢复为前景（原地修改并返回）。

    Args:
        bgra: 抠图输出的 BGRA。
        bg_dist: 判定"非背景色"的颜色距离阈值。
        start_ratio: 从图像高度多少比例开始找回（避免动头发/额头区域）。
        max_gain_ratio: 单次找回面积上限，超过则放弃（防止过度补全）。
        report: 传入 dict 时写入 gained_px / gain_ratio。

    Returns:
        处理后的 BGRA；无收益或输入非法时原样返回。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    alpha = bgra[:, :, 3]
    solid = alpha >= 128
    if int(solid.sum()) < 100:
        return bgra

    h, w = alpha.shape
    y_start = int(h * start_ratio)
    color = bgra[:, :, :3].astype(np.float32)

    # 1. 逐行背景色（alpha<8 的像素中位数），行间线性插值
    bg_rows = np.full((h, 3), np.nan, dtype=np.float32)
    for y in range(h):
        bg_px = color[y][alpha[y] < 8]
        if bg_px.shape[0] >= MIN_BG_SAMPLES:
            bg_rows[y] = np.median(bg_px, axis=0)
    known = ~np.isnan(bg_rows[:, 0])
    if known.sum() < 2:
        return bgra
    ys = np.arange(h)
    for c in range(3):
        bg_rows[:, c] = np.interp(ys, ys[known], bg_rows[known, c])

    # 2. 颜色偏离该行背景色的像素
    diff = color - bg_rows[:, None, :]
    dist = np.sqrt((diff * diff).sum(axis=2))
    cand = (alpha < 128) & (dist > bg_dist)
    cand[:y_start] = False
    if not cand.any():
        if report is not None:
            report["gained_px"] = 0
        return bgra

    # 3. 只保留与实心前景连通的候选区
    n, labels = cv2.connectedComponents(
        np.uint8(cand | solid), connectivity=4
    )
    solid_labels = np.unique(labels[solid])
    solid_labels = solid_labels[solid_labels > 0]
    if solid_labels.size == 0:
        return bgra
    connected = cand & np.isin(labels, solid_labels)

    # 4. 只回收「比背景更暗」的内容：被吃掉的衣料（深色西装/格纹/深红
    #    外套）总比浅色背景暗；而颈部高光发丝、边缘毛刺虽然颜色也不同，
    #    亮度差阈值 25 为兜底，正常光照下衣料远大于此。
    row_lum = bg_rows.mean(axis=1)                       # 每行背景灰度
    px_lum = color.mean(axis=2)                          # 每像素灰度
    darker = px_lum < (row_lum[:, None] - 25.0)
    connected &= darker
    # 形态学轻开运算（5px）去掉零星 1~2px 毛刺，大块衣料完全不受影响
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thick = cv2.morphologyEx(np.uint8(connected), cv2.MORPH_OPEN, kernel)
    thick = cv2.dilate(thick, np.ones((3, 3), np.uint8))
    connected &= thick > 0

    gain = int(connected.sum())
    if report is not None:
        report["gained_px"] = gain
        report["gain_ratio"] = round(gain / float(h * w), 4)
    if gain == 0 or gain > max_gain_ratio * h * w:
        return bgra
    alpha[connected] = 255
    return bgra


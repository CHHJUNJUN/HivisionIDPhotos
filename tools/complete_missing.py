#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""换装 / 合成后躯干贴边（等比放大）。

本模块只做一步几何收口：

    stretch_torso   换装 / 合成后躯干两侧留背景竖条 → 等比放大到满幅（不变形）
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# 前景阈值：低于它算背景（与其它模块保持一致的 160）
FG_MIN = 160
# 躯干等比放大上限（比例不变，只放大）
TORSO_MAX_STRETCH = 1.18
# 超过这个倍数说明头身比例本身不达标，贴边靠放大解决不了 → 直接放过
TORSO_SKIP_OVER = 1.18
# 躯干起始行必须位于画面下半部（低于此比例就认为「只有头」，绝不放大）
BODY_TOP_MIN = 0.55


def _fg(bgra: np.ndarray) -> np.ndarray:
    return (bgra[:, :, 3] >= FG_MIN)


def _row_extents(mask: np.ndarray):
    """逐行前景左右边界（无前景的行返回 -1/-1）。"""
    h, w = mask.shape
    left = np.full(h, -1, dtype=np.int32)
    right = np.full(h, -1, dtype=np.int32)
    for y in range(h):
        xs = np.flatnonzero(mask[y])
        if xs.size:
            left[y] = int(xs[0])
            right[y] = int(xs[-1])
    return left, right


def stretch_torso(bgra: np.ndarray, report: Optional[dict] = None,
                  max_stretch: float = TORSO_MAX_STRETCH) -> np.ndarray:
    """换装/合成后躯干没贴左右边 → **等比**放大到贴边（不改变形状比例）。

    绕「头顶 + 人像中轴」整体放大，横向刚好铺满画幅；顶部位置不动，纵向多
    出来的部分在画面下方被裁掉。等比缩放不改变任何形状比例。

    最宽行就是脑袋，放大等于把头撑大，一律不动。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    mask = _fg(bgra)
    h, w = mask.shape
    left, right = _row_extents(mask)
    widths = np.where(left >= 0, right - left + 1, 0)
    wmax = int(widths.max())
    if wmax <= 0:
        return bgra
    # 躯干带：下半幅里「宽度 ≥ 最宽行 70%」的那些行，按整带统计；
    # 孤立细行进不了带，避免把单像素行误判成躯干而过度放大。
    thr = 0.70 * wmax
    lo = int(BODY_TOP_MIN * h)
    wide = np.zeros(h, dtype=bool)
    wide[lo:] = widths[lo:] >= thr
    ys = np.flatnonzero(wide)
    if ys.size == 0:
        return bgra
    body_top, body_bottom = int(ys[0]), int(ys[-1])
    seg_l = left[body_top:body_bottom + 1]
    seg_r = right[body_top:body_bottom + 1]
    valid_l = seg_l[seg_l >= 0]
    valid_r = seg_r[seg_r >= 0]
    if valid_l.size == 0 or valid_r.size == 0:
        return bgra
    l_body = int(valid_l.min())
    r_body = int(valid_r.max())
    # 左右留白取「躯干带实际到达的最左/最右」：只有**两侧都留白**才说明躯干
    # 整体偏窄（换装/合成后常见的左右竖条）；若一侧已经顶到画幅，剩下的只是
    # 人像没居中，放大只会把头部撑大、把底部裁掉，不处理。
    lg = l_body
    rg = w - 1 - r_body
    if lg <= 2 or rg <= 2:
        return bgra
    span = max(1, r_body - l_body + 1)
    need = (w - 1) / span
    if need > TORSO_SKIP_OVER:
        if report is not None:
            report.update(torso_stretch=0, body_top=int(body_top), body_span=int(span),
                          gap_left=int(lg), gap_right=int(rg),
                          reason="贴边需放大 {:.2f}x，超过上限不改（保头部规格）".format(need))
            print("[躯干贴边] 留白 {}px/{}px 需放大 {:.2f}x，"
                  "超过 {:.2f} 不贴边（保头部规格）".format(lg, rg, need, TORSO_SKIP_OVER))
        return bgra
    k = min(max_stretch, need)
    if k <= 1.005:
        return bgra

    rows = np.flatnonzero(mask.any(axis=1))
    y_top = float(rows[0]) if rows.size else 0.0
    y_bottom = float(rows[-1]) if rows.size else float(h - 1)
    # 缩放锚点横向取「躯干中心」而不是画幅中心：人像本身若偏一侧，绕画幅
    # 中心放大会把它推得更偏
    cx = (l_body + r_body) / 2.0
    ty = (1.0 - k) * y_top
    # 底边已铺满（实心占比过半）时绕底边放大：头顶略微上移但仍在画布内，
    # 躯干完整保留；底边尚未铺满的图绕头顶放大，衣料被拉到底边。
    alpha_ch = bgra[:, :, 3]
    bottom_cover = float((alpha_ch[-1] >= 250).mean()) if h else 0.0
    if bottom_cover >= 0.5:
        ty_bottom = (h - 1) - k * y_bottom
        min_top = 0.02 * h
        if ty_bottom >= min_top - k * y_top:
            ty = min(ty, ty_bottom)
    M = np.float32([[k, 0, (1.0 - k) * cx], [0, k, ty]])
    # 与 tools/rgba_resize.py 同一套「预乘 alpha」数学：BGRA 的透明区 RGB
    # 并不是无效数据（而是原片里的深色头发/衣服），直接 warpAffine 会把
    # 这些颜色混进 alpha 过渡带，合成到白底后轮廓外就出现一圈黑雾。
    # 先乘 alpha 再插值、插完除回去，透明像素权重恒为 0，边缘只由前景决定。
    premul = bgra.astype(np.float32)
    alpha = premul[:, :, 3:4] / 255.0
    premul[:, :, :3] *= alpha
    out = cv2.warpAffine(
        premul, M, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    alpha_out = out[:, :, 3:4] / 255.0
    out[:, :, :3] /= np.maximum(alpha_out, 1e-3)
    np.clip(out, 0.0, 255.0, out=out)
    out = np.rint(out).astype(np.uint8)
    if report is not None:
        report.update(torso_stretch=round(float(k), 3), body_top=int(body_top),
                      body_span=int(span), gaps=int(max(lg, rg)),
                      gap_left=int(lg), gap_right=int(rg))
        print("[躯干贴边] 躯干等比放大 {:.3f}x（躯干 {}px → 满幅 {}px，左右留白 {}px/{}px）"
              .format(k, span, w, lg, rg))
    return out.astype(np.uint8)


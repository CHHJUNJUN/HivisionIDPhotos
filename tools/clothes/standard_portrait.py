#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""头部归一化 + 贴边收口。

本模块包含头部归一化与贴边收口的通用能力：

    1) normalize_portrait：按 strict_adjuster 同一套确定性公式重新归一化头部
       大小与位置（人脸框面积占画布 ratio、头顶留白占画布高 top_margin），
       人脸检测失败时原样返回。
    2) finalize_geometry：换装/合成之后把头的大小与位置回拉到统一规格。
    3) fit_to_edges：底部悬空 / 左右只差一点时等比放大贴边，头顶位置不动。
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from creator import unify_config as CFG
from creator.face.face_detector import detect_faces_yunet
from ..image_utils import add_background
from ..rgba_resize import resize_rgba


def normalize_portrait(
    image: np.ndarray,
    out_h: int,
    out_w: int,
    ratio: float = 0.20,
    top_margin: float = 0.10,
) -> np.ndarray:
    """按 strict_adjuster._compose 的确定性公式重新归一化头部大小/位置。

    人脸检测失败时原样返回，绝不破坏主流程。
    """
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return image
    bgr = add_background(image, bgr=(255, 255, 255), mode="pure_color").astype("uint8")
    faces = detect_faces_yunet(bgr)
    if faces is None or len(faces) == 0:
        return image
    x, y, fw, fh = (float(v) for v in faces[0][:4])
    if fw <= 0 or fh <= 0:
        return image
    mh, mw = image.shape[:2]
    scale = math.sqrt(ratio * out_w * out_h / (fw * fh))
    new_w = max(1, int(round(mw * scale)))
    new_h = max(1, int(round(mh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    # 必须预乘 alpha：直接对 BGRA 缩放会把透明区的原图颜色混进边缘，
    # 合成后成为「肩侧黑雾」（见 tools/rgba_resize.py）
    resized = resize_rgba(image, (new_w, new_h), interpolation=interp)
    rows = np.flatnonzero((resized[:, :, 3] > 128).any(axis=1))
    head_top = int(rows[0]) if rows.size else int(round((y - 0.3 * fh) * scale))
    paste_y = int(round(top_margin * out_h)) - head_top
    paste_x = int(round(out_w * 0.5 - (x + fw * 0.5) * scale))
    canvas = np.zeros((out_h, out_w, 4), np.uint8)
    x0, y0 = max(0, paste_x), max(0, paste_y)
    x1, y1 = min(out_w, paste_x + new_w), min(out_h, paste_y + new_h)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = resized[y0 - paste_y:y1 - paste_y,
                                        x0 - paste_x:x1 - paste_x]
    return canvas


def finalize_geometry(
    image: np.ndarray,
    ratio: float = 0.20,
    top_margin: float = 0.10,
) -> np.ndarray:
    """换装/合成之后把头的大小与位置回拉到统一规格。"""
    if not getattr(CFG, "HEAD_RENORMALIZE_AFTER_DRESS", True):
        return image
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return image
    return normalize_portrait(image, image.shape[0], image.shape[1],
                              ratio=ratio, top_margin=top_margin)


def fit_to_edges(
    image: np.ndarray,
    max_scale: float = 1.15,
    max_side_scale: float = 1.08,
) -> Optional[np.ndarray]:
    """底部悬空 / 左右只差一点时：等比放大贴边，头顶位置不动。

    按「缺口大小」分档处理：
      * 左右缺口小（所需放大 ≤ max_scale）→ 放大贴边，消除窄条；
      * 左右缺口大（肩窄 / 远拍）→ 不强行贴边，只按底部悬空放大，
        两侧大面积背景属于正常构图，硬贴边反而把脸撑大、把衣服裁掉。

    Args:
        image: BGRA 透明人像。
        max_scale: 放大上限（底部贴底用）。所需倍数超过它说明人像严重
            偏小，硬放大必然裁掉脖子/衣服，此时返回 None 交上层决定。
            只需 1.00~1.075 倍（90% ≤ 1.052），超过 1.08 说明肩宽确实
            远窄于画幅（远拍），此时保留背景比硬撑脸更自然。

    Returns:
        处理后的 BGRA；已贴边或无需处理时原样返回；放大倍数超上限时
        返回 None。
    """
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return image
    h, w = image.shape[:2]
    solid = image[:, :, 3] >= 200
    rows = np.flatnonzero(solid.any(axis=1))
    cols = np.flatnonzero(solid.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return image
    top, bottom = int(rows[0]), int(rows[-1])
    left, right = int(cols[0]), int(cols[-1])
    cx = (left + right) / 2.0
    content_h = float(max(1, bottom - top))

    # ① 底部悬空所需倍数（围绕 top 放大，头顶不动）
    s_bottom = 1.0
    if bottom < h - 3:
        s_bottom = (h - 1 - top) / content_h

    # ② 左右各差多少（围绕 cx 放大，人像中轴不动）
    s_side = 1.0
    if left > 3:
        s_side = max(s_side, cx / max(1.0, cx - left))
    if right < w - 4:
        s_side = max(s_side, (w - 1 - cx) / max(1.0, right - cx))

    scale = max(s_bottom, s_side)
    if s_side > max_side_scale:
        # 肩宽远窄于画幅（远拍 / 小图），贴边会把脸放大得离谱，放弃左右
        scale = s_bottom
    if scale > max_scale:
        # 衣服铺不满画幅：放大贴边必然过分裁剪/放大，拒绝处理
        return None
    if scale <= 1.01:
        return image

    # 底部允许被裁掉一点（肩膀铺满画布时本来就该裁到衣摆），但不能吃掉
    # 脖子/大半件衣服 —— 超过就退回「只贴底」的倍数。
    overflow = (top + content_h * scale) - (h - 1)
    if overflow > CFG.PORTRAIT_BOTTOM_OVERFLOW * h and s_bottom <= max_scale:
        scale = s_bottom
        if scale <= 1.01:
            return image
    print(
        "[3.2] 贴边放大 {:.3f}x（底 {:.3f} / 左右 {:.3f}，边距 左{} 右{}）"
        .format(scale, s_bottom, s_side, left, w - 1 - right)
    )

    nw, nh = int(round(w * scale)), int(round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    # 必须预乘 alpha：直接对 BGRA 用 LANCZOS4 会把透明区的原衣服颜色混进
    # 边缘，合成后成为肩头两侧的黑雾 + 横向条纹（见 tools/rgba_resize.py）
    layer = resize_rgba(image, (nw, nh), interpolation=interp)
    dx = int(round(cx * (1.0 - scale)))
    dy = int(round(top * (1.0 - scale)))
    canvas = np.zeros((h, w, 4), np.uint8)
    sx0, sy0 = max(0, -dx), max(0, -dy)
    tx0, ty0 = max(0, dx), max(0, dy)
    tw = min(w - tx0, nw - sx0)
    th = min(h - ty0, nh - sy0)
    if tw > 0 and th > 0:
        canvas[ty0:ty0 + th, tx0:tx0 + tw] = \
            layer[sy0:sy0 + th, sx0:sx0 + tw]
    return canvas


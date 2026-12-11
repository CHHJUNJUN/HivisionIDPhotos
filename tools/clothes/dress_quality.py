#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""换装结果质量门控。

    自动换装能救「衣服融进背景」的照片，但换得不干净时比不换更糟：
      * 旧衣服（白衬衫领、原西装的领口）没删净，在下巴下方留一块白斑；
      * 新衣服领口与脖子之间是硬拼接，边缘呈阶梯锯齿；
      * 衣服长度不够，成品底部留一条白边。

做法：
    换装前后各取一次特征做「有参照」的比较，只认三类硬伤：
      1. bottom_gap   底部仍留空白（衣服没铺满画幅）；
      2. neck_residue 颈部带内「换装前后几乎没变、又不是肤色」的像素
                      —— 旧衣服残留（白衬衫领最常见）；
      3. neck_seam    颈部带内逐行平均色的突变 —— 领口与皮肤错位/硬接缝。
    任一超阈值即判定不合格，调用方放弃本次换装结果。

锯齿来自模板 alpha 的硬边放大，与「是否该换」无关，不纳入判据。
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# 底部空行超过画布高这个比例 -> 衣服没铺满（成品会有白边）
_MAX_BOTTOM_GAP = 0.010
# 颈部带内旧衣残留像素占比上限。
_MAX_NECK_RESIDUE = 0.32
# 颈部带内逐行色差突变上限（0~255 尺度）：领口与皮肤错位/硬接缝的主要信号
_MAX_NECK_SEAM = 30.0
# 「换装前后几乎没变」的判定阈值（通道平均绝对差）
_UNCHANGED_TOL = 12.0


def _skin_mask(bgr: np.ndarray) -> np.ndarray:
    """YCrCb 肤色掩膜。白衬衫/灰西装会被排除，皮肤与阴影保留。"""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    return (cr >= 130) & (cr <= 180) & (cb >= 70) & (cb <= 135) & (y > 55)


def _face_geometry(bgra: np.ndarray):
    """返回 (chin_y, cx, fw, fh)；检测失败返回 None。"""
    try:
        from creator.face.face_detector import detect_faces_yunet

        bgr = np.ascontiguousarray(bgra[:, :, :3])
        if bgra.shape[2] == 4:
            alpha = bgra[:, :, 3].astype(np.float32) / 255.0
            bgr = np.where(alpha[:, :, None] > 0.5, bgr, 255).astype(np.uint8)
        faces = detect_faces_yunet(bgr)
        if faces is None or len(faces) == 0:
            return None
        x, y, fw, fh = (float(v) for v in faces[0][:4])
        if fw <= 1 or fh <= 1:
            return None
        return y + fh, x + fw / 2.0, fw, fh
    except Exception:  # noqa: BLE001
        return None


def assess_dress(
    before: np.ndarray,
    after: np.ndarray,
    detail: Optional[dict] = None,
) -> dict:
    """评估一次换装是否可接受。

    Args:
        before: 换装前的 BGRA（原图，含原衣服）。
        after: change_clothes / compose 的输出 BGRA。
        detail: 传入 dict 时写入 metrics 与 issues。

    Returns:
        {"ok": bool, "issues": [...], "metrics": {...}}。
        输入不合法时返回 ok=True（不阻断主流程）。
    """
    result = {"ok": True, "issues": [], "metrics": {}}
    if (
        before is None or after is None
        or before.ndim != 3 or after.ndim != 3
        or before.shape[2] != 4 or after.shape[2] != 4
    ):
        return result

    h, w = after.shape[:2]

    # ---- 1. 底部留白 ----
    rows = np.flatnonzero((after[:, :, 3] > 128).any(axis=1))
    gap = (h - 1 - int(rows[-1])) / float(h) if rows.size else 1.0
    metrics = {"bottom_gap": round(gap, 4)}
    issues = []
    if gap > _MAX_BOTTOM_GAP:
        issues.append("底部留白 {:.1%}".format(gap))

    # ---- 2/3. 颈部带（旧衣残留 + 接缝）----
    geo = _face_geometry(after)
    if geo is not None:
        chin_y, cx, fw, fh = geo
        # 带到下巴下缘为止：从下巴上方一点点到脖子下段
        y0 = int(np.clip(round(chin_y - fh * 0.02), 0, h - 2))
        y1 = int(np.clip(round(chin_y + fh * 0.26), y0 + 2, h))
        x0 = int(np.clip(round(cx - fw * 0.42), 0, w - 2))
        x1 = int(np.clip(round(cx + fw * 0.42), x0 + 2, w))

        # before 与 after 尺寸可能不同（change_clothes 内部会缩放人像）
        b = before
        if b.shape[:2] != (h, w):
            b = cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA)

        band_after = after[y0:y1, x0:x1]
        band_before = b[y0:y1, x0:x1]
        alpha_band = band_after[:, :, 3] > 200
        rgb_a = band_after[:, :, :3].astype(np.float32)
        rgb_b = band_before[:, :, :3].astype(np.float32)

        unchanged = np.abs(rgb_a - rgb_b).mean(axis=2) < _UNCHANGED_TOL
        skin = _skin_mask(np.ascontiguousarray(band_after[:, :, :3]))
        # 旧衣服残留：没被换掉 + 不是皮肤 + 在人物不透明区
        residue = unchanged & (~skin) & alpha_band
        if alpha_band.sum() > 0:
            ratio = float(residue.sum()) / float(alpha_band.sum())
            metrics["neck_residue"] = round(ratio, 4)
            if ratio > _MAX_NECK_RESIDUE:
                issues.append("颈部旧衣残留 {:.0%}".format(ratio))

        # 接缝：带内逐行平均色的最大相邻跳变
        row_mean = rgb_a.mean(axis=1)
        valid_rows = alpha_band.mean(axis=1) > 0.55
        if valid_rows.sum() >= 4:
            diffs = np.abs(np.diff(row_mean, axis=0)).mean(axis=1)
            diffs = diffs[valid_rows[:-1]]
            if diffs.size:
                jump = float(diffs.max())
                metrics["neck_seam"] = round(jump, 1)
                if jump > _MAX_NECK_SEAM:
                    issues.append("领口接缝突变 {:.0f}".format(jump))

    result["ok"] = not issues
    result["issues"] = issues
    result["metrics"] = metrics
    if detail is not None:
        detail.update(quality_ok=result["ok"], quality_issues=issues,
                      quality_metrics=metrics)
    return result

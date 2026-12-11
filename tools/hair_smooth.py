"""发缘顺滑（抠图清理链第 1.07 步）

做法（只动发区，只动轮廓，不动五官/衣领）
----------------------------------------
1. 用 alpha>=128 取人像实心区，取最大连通域，去掉细小碎块；
2. 沿轮廓做**限幅**平滑：周期性滑动平均后用 max_shift 像素把每个点的位移
   钳死 —— 台阶被抹平，而细发廊/发丝不会被吃掉（无限制的模糊平滑会把
3. 用平滑后的掩膜重建 alpha：sigma≈1px 的高斯 + 线性压缩，得到 1.5px 左右
   的干净斜坡；
4. 交界处理：掩膜内部的旧 alpha 原样保留（发团里真正的发丝、鬓角细毛是
   有效数据），掩膜外部一律用新斜坡 —— 外圈那层"毛"就是被抹掉的部分；
5. 只在上方 HAIR_ZONE 行内生效，颈部/衣领/白衬衫不参与。

不改变轮廓位置（位移上限 1.6px），不会让脸变大变小。
"""

import cv2
import numpy as np

HAIR_ZONE = 0.58        # 只处理上方 58%（发区）
MIN_AREA = 500          # 小于该面积的连通域不参与重建（碎点交给 1.06）
ALPHA_ON = 128          # 实心判定阈值
RAMP_SIGMA = 1.0        # 发缘斜坡 sigma（像素）
RAMP_FLOOR = 0.15       # 斜坡线性压缩下界
RAMP_SPAN = 0.72        # 斜坡线性压缩跨度
WIN = 15                # 轮廓平滑窗口（轮廓点数）
MAX_SHIFT = 1.6         # 单个轮廓点最大位移（像素）
ITERS = 2


def _smooth_contour(pts, win=WIN, max_shift=MAX_SHIFT, iters=ITERS):
    """周期性滑动平均 + 位移限幅。"""
    p = pts.astype(np.float32)
    origin = p.copy()
    n = len(p)
    if n < win + 2:
        return pts
    ker = np.ones(win, np.float32) / win
    for _ in range(iters):
        pad = np.vstack([p[-win:], p, p[:win]])
        sx = np.convolve(pad[:, 0], ker, mode="same")[win:win + n]
        sy = np.convolve(pad[:, 1], ker, mode="same")[win:win + n]
        delta = np.stack([sx, sy], axis=1) - origin
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        p = origin + np.where(
            norm > max_shift, delta / np.maximum(norm, 1e-6) * max_shift, delta
        )
    return p


def smooth_hair_edge(bgra, report=None):
    """对 BGRA 的发缘做顺滑，返回新的 BGRA（原地不改入参）。"""
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    a = bgra[:, :, 3]
    h, w = a.shape
    cut = max(1, int(h * HAIR_ZONE))

    masked = np.uint8(a >= ALPHA_ON)
    masked[cut:] = 0                    # 发区以外不参与重建
    if int(masked.sum()) == 0:
        return bgra

    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(masked, 8)
    keep = [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]
    if not keep:
        return bgra
    counts = [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in keep]
    counts.sort(reverse=True)
    main = counts[0][1]

    contours, _ = cv2.findContours(
        np.uint8(labels == main), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    smoothed = np.zeros((h, w), np.uint8)
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA:
            continue
        pts = _smooth_contour(cnt.reshape(-1, 2))
        cv2.fillPoly(smoothed, [pts.astype(np.int32)], 1)

    # 附属小块（细突刺/珠串残片）原样并入，避免被主体轮廓"抹掉"
    others = np.uint8(np.isin(labels, [i for _, i in counts[1:]]) & (np.arange(h)[:, None] < cut))
    smoothed = np.maximum(smoothed, others)

    ramp = cv2.GaussianBlur(smoothed.astype(np.float32), (0, 0), RAMP_SIGMA)
    ramp = np.clip((ramp - RAMP_FLOOR) / RAMP_SPAN, 0, 1)

    old = a.astype(np.float32) / 255.0
    inside_keep = np.where(smoothed > 0, old, 0.0)   # 掩膜内部：保留原始（含真发丝）
    new = np.maximum(ramp, inside_keep)
    out = a.copy()
    out[:cut] = np.clip(new[:cut] * 255.0, 0, 255).astype(np.uint8)

    if report is not None:
        before = int((a[:cut] > 8).sum())
        after = int((out[:cut] > 8).sum())
        report["edge_before"] = before
        report["edge_after"] = after
        report["trimmed"] = max(0, before - after)
    result = bgra.copy()
    result[:, :, 3] = out
    return result

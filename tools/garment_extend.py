#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""衣物边缘镜像铺满（两侧贴边）。

背景：
    按「脸面积占比 20%」统一缩放后，肩宽偏窄的人像两侧会留一道背景竖条。
    等比放大能补，但会把头撑大、下巴顶到画幅底，所以放大部分有上限。
    剩下的一道窄缝可用「该行衣料镜像一段」补到画幅边。

四条硬约束：
  * 默认关闭（``CFG.GARMENT_EXTEND=False``）：侧边留白本来就是正常构图，
    这一模块的收益远小于人工痕迹的代价；确需补边才显式打开。
  * 起始行取「下半幅 (>=0.62h) 中前景持续 12 行
    达到 85% 最大行宽」的第一行 —— 只可能是躯干，绝不可能是脸/头发。
  * 单侧补宽上限收到 6% 画幅宽，且从起始行起按 28 行线性渐增，
    肩线处不会出现突然铺满的水平直线。
  * 镜像源必须几乎全是实心前景、颜色均匀、不是皮肤也不是背景色；
    任一不满足就跳过该行。
"""

import numpy as np
import cv2

from creator import unify_config as CFG

# 该行前景宽度下限（占画幅宽比例），低于此值视为脖子/下巴，不延展
ROW_MIN_WIDTH = 0.50
# 镜像源最多取该行前景宽度的比例
SRC_RATIO = 0.35
# 镜像源内缩：贴着轮廓的那几列常是深色描边 / 背景残渣
INSET = 10
# 补宽从 0 渐增到上限所用的行数（消掉肩线处的水平硬边）
RAMP_ROWS = 28
# 镜像源段允许的最大颜色标准差：发丝+皮肤+背景混在一起时会明显偏大
SRC_MAX_STD = 40.0
# 镜像源段里实心前景的最低占比
SRC_MIN_SOLID = 0.95
# 肩线判定：连续多少行都达到 85% 最大行宽
SHOULDER_STABLE_ROWS = 12
SHOULDER_WIDTH_RATIO = 0.85


def _fill_left(row: np.ndarray, l: int, src_w: int) -> None:
    """把 [l, l+src_w) 的像素镜像铺到 [0, l)。"""
    seg = row[l:l + src_w][::-1]
    gap = l
    if gap <= 0:
        return
    if gap <= src_w:
        row[0:l] = seg[src_w - gap:src_w]
    else:
        row[l - src_w:l] = seg
        row[0:l - src_w] = seg[src_w - 1]


def _fill_right(row: np.ndarray, r: int, src_w: int, w: int) -> None:
    """把 [r-src_w+1, r] 的像素镜像铺到 (r, w)。"""
    r0 = r - src_w + 1
    seg = row[r0:r + 1][::-1]
    gap = w - 1 - r
    if gap <= 0:
        return
    if gap <= src_w:
        row[r + 1:w] = seg[0:gap]
    else:
        row[r + 1:r + 1 + src_w] = seg
        row[r + 1 + src_w:w] = seg[0]


def _bg_color(bgra: np.ndarray) -> np.ndarray:
    """用四边中位色当背景色（渐变底下的兜底参考）。"""
    b = np.concatenate([bgra[0, :, :3], bgra[-1, :, :3],
                        bgra[:, 0, :3], bgra[:, -1, :3]]).astype(np.float32)
    return np.median(b, axis=0)


def _row_bg(bgra_row: np.ndarray, l: int, r: int, w: int,
            fallback: np.ndarray) -> np.ndarray:
    """该行左右留白区的真实背景色。

    上深下白的渐变底里，四边中位色和中间某一行的背景色能差几十个色阶；
    用该行自身两侧的背景像素才判得准「镜像源里有没有混进背景」。
    """
    parts = []
    if l >= 4:
        parts.append(bgra_row[:min(l, 12), :3])
    if w - 1 - r >= 4:
        parts.append(bgra_row[max(r + 1, w - 12):, :3])
    if parts:
        return np.median(np.concatenate(parts, axis=0), axis=0).astype(np.float32)
    return fallback


def _bg_ratio(seg_bgr: np.ndarray, bg_bgr: np.ndarray) -> float:
    """一段像素里「像背景色」的比例（防把背景残渣镜像出去）。"""
    if seg_bgr.size == 0:
        return 1.0
    lab = cv2.cvtColor(seg_bgr.reshape(-1, 1, 3).astype(np.uint8),
                       cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    ref = np.array(cv2.cvtColor(np.uint8([[bg_bgr]]), cv2.COLOR_BGR2LAB)[0, 0],
                   dtype=np.float32)
    dist = np.sqrt(((lab - ref) ** 2).sum(axis=1))
    return float((dist <= 25.0).mean())


def _skin_ratio(bgr: np.ndarray) -> float:
    """经典 RGB 肤色判据占比（OpenCV BGR 输入）。"""
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    m = (r > 95) & (g > 40) & (b > 20) & (r > g) & (g > b) & ((mx - mn) > 12)
    return float(m.mean()) if m.size else 0.0


def _src_quality(bgra_row: np.ndarray, x0: int, x1: int,
                 bg_bgr: np.ndarray) -> bool:
    """镜像源段是否是可安全复制的「纯衣料」。

    整块镜像出去 —— 这正是脸侧矩形方块的来源。这里加两道：
      * 源段必须几乎全是实心前景（alpha>=200），杜绝透明区的残留 RGB；
      * 源段颜色要均匀，发丝/皮肤/背景混色时标准差会明显放大。
    """
    if x1 <= x0:
        return False
    seg = bgra_row[x0:x1]
    if float((seg[:, 3] >= 200).mean()) < SRC_MIN_SOLID:
        return False
    s = seg[:, :3].reshape(-1, 3).astype(np.float32)
    if float(s.std()) > SRC_MAX_STD:
        return False
    if _skin_ratio(seg[:, :3].reshape(1, -1, 3)) > 0.25:
        return False
    if _bg_ratio(seg[:, :3].reshape(1, -1, 3), bg_bgr) > 0.20:
        return False
    return True


def _find_shoulder_start(widths: np.ndarray, h: int) -> int:
    """肩线：下半幅里「躯干已铺开且持续稳定」的第一行。

    取「连续 N 行都达到 85% 最大行宽」的第一行：只有衣服横贯的躯干带能
    满足；再加上 0.62h 的硬下限，头部/发区一律不可能成为起始行。
    """
    lo = max(int(h * float(getattr(CFG, "GARMENT_MIN_START_RATIO", 0.62))),
             int(h * 0.55))
    if lo >= h - SHOULDER_STABLE_ROWS:
        return -1
    thr = SHOULDER_WIDTH_RATIO * float(widths.max())
    band = (widths[lo:] >= thr).astype(np.int32)
    if band.size < SHOULDER_STABLE_ROWS:
        return -1
    conv = np.convolve(band, np.ones(SHOULDER_STABLE_ROWS, np.int32),
                       mode="valid")
    idx = np.flatnonzero(conv >= SHOULDER_STABLE_ROWS)
    if idx.size == 0:
        return -1
    return lo + int(idx[0])


def extend_garment_edges(bgra: np.ndarray, report: dict = None) -> np.ndarray:
    """把肩线以下的衣物向左右镜像延展一小段（未触发时原样返回）。

    :param bgra: 成品人像（BGRA）
    :param report: 回填 extended / rows / left_px / right_px
    """
    if not getattr(CFG, "GARMENT_EXTEND", False):
        if report is not None:
            report.update(extended=0, rows=0, reason="默认关闭（避免垫肩/方块）")
        return bgra
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra

    h, w = bgra.shape[:2]
    fg = bgra[:, :, 3] > 128
    if not fg.any():
        return bgra

    width_per_row = fg.sum(axis=1)
    shoulder_y = _find_shoulder_start(width_per_row, h)
    if shoulder_y < 0 or shoulder_y >= h - 8:
        if report is not None:
            report.update(extended=0, rows=0, reason="下半幅没有稳定的躯干带")
        return bgra

    limit = getattr(CFG, "GARMENT_MAX_EXTEND", 0.06)
    max_ext = max(4, int(float(limit) * w))
    out = bgra.copy()
    added = np.zeros((h, w), dtype=np.uint8)
    rows_n = 0
    max_left = 0
    max_right = 0
    skin_skip = 0
    bg_skip = 0
    bg_bgr = _bg_color(bgra)

    for y in range(shoulder_y, h):
        xs = np.flatnonzero(fg[y])
        if xs.size == 0:
            continue
        l, r = int(xs[0]), int(xs[-1])
        span = r - l + 1
        if span < ROW_MIN_WIDTH * w:
            continue
        # 补宽从 0 渐增到上限：肩线处不出现突然铺满的水平硬边
        ramp = min(1.0, (y - shoulder_y + 1) / float(RAMP_ROWS))
        row_limit = max(2, int(max_ext * ramp))
        src_w = max(4, min(int(span * SRC_RATIO), span - 2 - 2 * INSET))
        if src_w < 4:
            continue
        row = out[y]
        src_row = bgra[y]
        row_bg = _row_bg(src_row, l, r, w, bg_bgr)
        did = False

        if 1 < l <= row_limit and l + INSET + src_w <= w:
            x0 = l + INSET
            if _src_quality(src_row, x0, x0 + src_w, row_bg):
                _fill_left(row, l, src_w)
                added[y, 0:l] = 1
                max_left = max(max_left, l)
                did = True
            else:
                skin_skip += 1

        gap_r = w - 1 - r
        if 1 < gap_r <= row_limit and r - INSET - src_w >= 0:
            x0 = r - INSET - src_w
            if _src_quality(src_row, x0, x0 + src_w, row_bg):
                _fill_right(row, r - INSET, src_w, w)
                added[y, r + 1:w] = 1
                max_right = max(max_right, gap_r)
                did = True
            else:
                bg_skip += 1

        if did:
            rows_n += 1

    if rows_n == 0:
        if report is not None:
            report.update(extended=0, rows=0, reason="没有安全的镜像源")
        return bgra

    blurred = cv2.GaussianBlur(out[:, :, :3], (0, 0), 1.0)
    m3 = cv2.dilate(added, np.ones((3, 3), np.uint8))[:, :, None] > 0
    out[:, :, :3] = np.where(m3, blurred, out[:, :, :3])
    out[:, :, 3] = np.where(added > 0, 255, out[:, :, 3])

    if report is not None:
        report.update(extended=int(added.sum()), rows=int(rows_n),
                      left_px=int(max_left), right_px=int(max_right),
                      shoulder_y=int(shoulder_y), skin_skip=int(skin_skip),
                      bg_skip=int(bg_skip))
    print("[衣物铺满] 肩线 y={} 起，{} 行渐变延展（左最多 {}px / 右最多 {}px，"
          "不合格源段跳过 {}）".format(
              shoulder_y, rows_n, max_left, max_right, skin_skip + bg_skip))
    return out

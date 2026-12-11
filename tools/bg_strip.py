# -*- coding: utf-8 -*-
"""纯色背景残留清除（第 1.08 步）。

背景是整片纯色（红底 / 蓝底 / 白底）时，抠图模型偶发把整块背景当成前景：
红区 alpha=255，birefnet 也只把该区降到 81。换模型没用，成品上就是一块红。

做法：从**原片**四边取中位色当背景色，若四边颜色足够一致（纯色背景成立），
就把「与背景同色」的 alpha 清零 —— 只清颜色确实等于背景的像素（头发、皮肤、
西装、白衬衫都离背景色很远），清完再对 alpha 做 3px 羽化保留软边。

只在「前景里同色像素占比 ≥4%」时才动手，正常照片这个比例接近 0。
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# 与背景色的 Lab 距离阈值。ΔE≈22 时肉眼看仍是「同一片颜色」，
# 再放宽会开始吃深红/深蓝的衣料。
MAX_LAB_DIST = 22.0
# 前景里「背景同色」像素占比低于此值时不动手（正常照片远低于 1%）
MIN_RESIDUE_RATIO = 0.04
# 四边颜色波动上限：超过这条线说明背景不是纯色（渐变/杂乱），不适用本步
MAX_BORDER_SPREAD = 20.0
# 左右边缘「上段 vs 下段」中位色差上限。上下渐变底（证件照最常见的
# 上蓝下白）在四边取中位、再过滤离群后会被误判成「纯色蓝底」，于是
# 与蓝底相近的浅蓝衣料被当成背景残留整片清掉，成品衣服上出现大块
# 用它上下两段的色差能可靠区分渐变底与「纯色底 + 底边有西装」。
MAX_VERTICAL_DELTA = 60.0


def _vertical_edge_delta(bgr: np.ndarray) -> float:
    """左右边缘上 12% 与下 12% 的中位色差（BGR 欧氏距离）。"""
    h, w = bgr.shape[:2]
    band = max(3, int(w * 0.02))
    q = max(3, int(h * 0.12))
    parts_top = [bgr[:q, :band].reshape(-1, 3), bgr[:q, -band:].reshape(-1, 3)]
    parts_bot = [bgr[-q:, :band].reshape(-1, 3), bgr[-q:, -band:].reshape(-1, 3)]
    top = np.median(np.concatenate(parts_top).astype(np.float32), axis=0)
    bot = np.median(np.concatenate(parts_bot).astype(np.float32), axis=0)
    return float(np.linalg.norm(top - bot))


def _border_pixels(bgr: np.ndarray, width: int = 8) -> np.ndarray:
    w = max(1, min(width, min(bgr.shape[:2]) // 8))
    parts = [
        bgr[:w, :].reshape(-1, 3),
        bgr[-w:, :].reshape(-1, 3),
        bgr[:, :w].reshape(-1, 3),
        bgr[:, -w:].reshape(-1, 3),
    ]
    return np.concatenate(parts, axis=0).astype(np.float32)


def _estimate_bg(bgr: np.ndarray):
    """估「纯色背景」的颜色与一致性。

    波动 30.6 → 判成「非纯色」而跳过）。所以先取中位色，再只保留与它接近
    的那部分边缘像素重算一次：背景本来就占边缘绝大多数，衣料是少数派。
    """
    border = _border_pixels(bgr)
    med = np.median(border, axis=0)
    lab_b = cv2.cvtColor(border.reshape(-1, 1, 3).astype(np.uint8),
                        cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    ref = np.array(cv2.cvtColor(np.uint8([[med]]), cv2.COLOR_BGR2LAB)[0, 0], dtype=np.float32)
    dist = np.sqrt(((lab_b - ref) ** 2).sum(axis=1))
    keep = dist <= 45.0
    if keep.mean() < 0.30:
        return med, float("inf"), 0.0
    near = border[keep].astype(np.float32)
    med2 = np.median(near, axis=0)
    spread = float(np.mean(np.abs(near - med2)))
    return med2, spread, float(keep.mean())


def strip_solid_bg(bgra: np.ndarray, src_bgr: Optional[np.ndarray] = None,
                   report: Optional[dict] = None) -> np.ndarray:
    """把「与纯色背景同色」的前景像素清成背景（alpha=0）。

    :param bgra: 抠图结果（BGRA）
    :param src_bgr: 抠图用的原片（BGR）。为空时退回用 bgra 的 RGB 估色
    :param report: 回填 stripped / ratio / bg / reason
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra

    h, w = bgra.shape[:2]
    if src_bgr is None or src_bgr.ndim != 3:
        src = bgra[:, :, :3]
    else:
        src = src_bgr
        if src.shape[:2] != (h, w):
            src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)

    med, spread, near_ratio = _estimate_bg(src)
    # 渐变底前置拦截：必须在「过滤离群像素」之前判，否则上蓝下白的渐变
    # 会被这套过滤当成纯色蓝底，浅蓝衣料就要被误清。
    vdelta = _vertical_edge_delta(src)
    if vdelta > MAX_VERTICAL_DELTA:
        if report is not None:
            report.update(stripped=0, vertical_delta=round(vdelta, 1),
                          reason="上下渐变底（左右边缘上下色差 {:.0f}），跳过".format(vdelta))
        return bgra
    if spread > MAX_BORDER_SPREAD:
        if report is not None:
            report.update(stripped=0, reason="背景非纯色（波动 {:.0f}），跳过".format(spread))
        return bgra

    lab = cv2.cvtColor(src.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.array(cv2.cvtColor(np.uint8([[med]]), cv2.COLOR_BGR2LAB)[0, 0], dtype=np.float32)
    dist = np.sqrt(((lab - ref) ** 2).sum(axis=2))

    alpha = bgra[:, :, 3]
    fg = alpha > 40
    if not fg.any():
        return bgra
    same = dist <= MAX_LAB_DIST
    # 只清「贴着画幅边」的那一片同色前景：背景残留一定和边相连，
    # 而白底照里的白衬衫领子、浅色衣料是悬在中间的一小块 —— 不连边就不动，
    # 否则白底 + 白衬衫会被整块吃掉。
    cand = (fg & same).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    alpha_arr = bgra[:, :, 3]
    edge_cc = set()
    for i in range(1, num):
        x, y, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
            stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        touches = (x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1)
        big = stats[i, cv2.CC_STAT_AREA] >= 0.02 * w * h
        # 散碎飞溅：不贴边也不大面积，但周边主要是确认背景（alpha<8），
        # 说明整块浮在背景里。白衬衫/浅色衣料周边是人像实心前景，不触发。
        if not touches and not big:
            comp = labels == i
            grown = cv2.dilate(comp.astype(np.uint8), np.ones((19, 19), np.uint8)).astype(bool)
            ring = grown & ~comp
            if ring.sum() > 0:
                ring_bg = float((alpha_arr[ring] < 8).sum()) / float(ring.sum())
                if ring_bg > 0.50:
                    edge_cc.add(i)
                    continue
        if touches or big:
            edge_cc.add(i)
    if not edge_cc:
        if report is not None:
            report.update(stripped=0, reason="前景里的同色像素都不连着画幅边，跳过")
        return bgra
    residue_mask = np.isin(labels, list(edge_cc))
    # 边缘 7px 内的同色碎块一起清：发丝之间漏出的背景红/蓝常常被一根头发
    # 的那几像素，不会牵动远处的白衬衫。
    grow = cv2.dilate(residue_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    residue_mask |= (grow & same & fg)
    residue = int(residue_mask.sum())
    ratio = residue / float(fg.sum())
    if ratio < MIN_RESIDUE_RATIO:
        if report is not None:
            report.update(stripped=0, ratio=round(ratio, 4),
                          reason="前景里背景同色仅 {:.1%}，无需清理".format(ratio))
        return bgra

    # 只清「已经跟背景同色」的像素，再把 alpha 轻微羽化，避免硬边
    keep = (~residue_mask).astype(np.float32)
    new_alpha = (alpha.astype(np.float32) * keep)
    new_alpha = cv2.GaussianBlur(new_alpha, (0, 0), 1.2)
    out = bgra.copy()
    out[:, :, 3] = np.clip(new_alpha, 0, 255).astype(np.uint8)
    cleared = int(((alpha > 0) & (out[:, :, 3] == 0)).sum())
    if report is not None:
        report.update(stripped=cleared, ratio=round(ratio, 4), bg=[int(v) for v in med],
                      reason="纯色背景残留 {:.1%}，已清 {} 像素".format(ratio, cleared))
    return out

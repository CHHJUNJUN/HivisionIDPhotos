#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""内部镂空找回（人脸高光透明洞修复，清理链第 1.09 步）。

现象（真实批处理中复现）：
    AI 生成的人像皮肤过度平滑，额头/颧骨/鼻梁的高光区域会被抠图模型
    整块误判成背景，alpha 落到 0——成品合成到新底色后脸上透出底色，
    看起来像「脸被挖掉一块」。同一张图换两种抠图模型均复现。

判据（与镂空周边前景的颜色连续性）：
    1. 「内部」的认定：按实心前景剪影认定——
       alpha≥SOLID_ALPHA 构成实心前景，闭运算桥接细缝，填洞得实心
       剪影（底边不算洞的连通边界，证件照人物延伸到底边）。剪影外
       的背景飞溅/半透明发缘天然出局；剪影内的脸面高光/衣料镂空
       进候选。
    2. 候选分两种真伪：被误判的人脸/衣料高光（要找回），或身体环抱
       出的真背景缝隙（要保留）。取镂空边界带（深入洞内 3px 以内）
       像元，与 9px 滑窗的局部前景颜色（alpha≥128 像元的均值，RGB
       未清零）比距离：中位数 < 阈值 → 镂空与周边前景颜色连续，是
       误判前景，找回；中位数很大 → 镂空是另一块颜色（原背景透过来
       的缝隙），保留透明。实测分离度：人脸镂空 12~34，真缝隙 234~258
       （阈值 80 两侧余量充足）。透明眼镜片透过原片背景、颜色与镜框
       差异大，同样保留。
    3. 找回区 alpha 置 255，RGB 取自未清零的原始 BGR——matting_image
       里 alpha<8 的像素 RGB 已被清零，直接恢复会得到黑斑；
    4. 找回总面积超过上限（占全图比例）说明模型整体判崩，交给抠图
       质量门禁换模型，本步不动；
    5. 原始 BGR 缺失或与抠图结果尺寸不一致时整条跳过（参考色不可
       靠，宁可漏补也不能乱补）。
"""
from __future__ import annotations

import cv2
import numpy as np

# alpha 低于该值算候选镂空。取 220 而非 128：130~220 的半透明碎点合成
# 到新底色上同样显色（淡蓝斑）。真背景的软边（alpha 128~219 的一圈）
# 在人像剪影之外，会被剪影判定自动排除，不受影响。
HOLE_ALPHA = 220
# 实心前景阈值：人像剪影由 alpha≥SOLID_ALPHA 的像元构成。取 250：
# 255 是完全不透明，250~254 的量化毛边同样算实心。
SOLID_ALPHA = 250
# 局部前景参考池口径：只用实心前景（alpha≥SOLID_ALPHA）。半透明像元
# （128~249）不能进参考池——大面积内伤自身的半透明像元会混入参考池，
# 洞越大自参考越严重，颜色判定平凡通过，背景飞溅被误找回。实心前景
# 的 RGB 未清零、来自原片，是可靠的参考色。软边环仍用 REF_ALPHA。
REF_ALPHA = 128
# 镂空候选不再设面积下限：1~3px 的碎洞同样参与判定（门禁由边界带
# 颜色连续性承担），确保额头/鼻梁的细碎蓝斑也被找回。
MIN_HOLE_AREA = 1
# 边界带像元与局部前景色距离的中位数低于该值 → 判为误判前景
FILL_DIST = 80.0
# 局部参考窗口（9px）内前景像元占比下限，不足则回退全图前景中位数
REF_MIN_COUNT = 0.10
# 找回面积上限（占全图比例），超过说明模型整体判崩，交给门禁
MAX_FILL_RATIO = 0.25
# 边界带深度（像素）：深入洞内 3px 以内的像元参与判定
BAND_PX = 3


def fill_interior_holes(
    bgra: np.ndarray,
    src_bgr: np.ndarray | None = None,
    fill_dist: float = FILL_DIST,
    max_fill_ratio: float = MAX_FILL_RATIO,
    report: dict | None = None,
) -> np.ndarray:
    """把被误判成背景的人像内部镂空恢复为前景（原地修改并返回）。

    Args:
        bgra: 抠图输出的 BGRA。
        src_bgr: 抠图所依据的原始 BGR（透明区 RGB 未被清零的那份），
            与 bgra 尺寸一致；缺失或不一致时整条跳过。
        fill_dist: 边界带与局部前景距离中位数的找回阈值。
        max_fill_ratio: 单次找回面积上限，超过则放弃。
        report: 传入 dict 时写入 holes_total / holes_filled /
            holes_kept / filled_px / fill_ratio / skipped。

    Returns:
        处理后的 BGRA；无需处理或输入非法时原样返回。
    """
    if report is None:
        report = {}
    report.update(skipped="", holes_total=0, holes_filled=0,
                  holes_kept=0, filled_px=0, fill_ratio=0.0)
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        report["skipped"] = "invalid bgra"
        return bgra
    if src_bgr is None:
        report["skipped"] = "no src_bgr"
        return bgra
    s = np.asarray(src_bgr)
    if s.ndim != 3 or s.shape[2] < 3 or s.shape[:2] != bgra.shape[:2]:
        report["skipped"] = "src_bgr shape mismatch"
        return bgra

    alpha = bgra[:, :, 3]
    h, w = alpha.shape
    if int((alpha >= HOLE_ALPHA).sum()) < 100:
        report["skipped"] = "foreground too small"
        return bgra
    src = np.ascontiguousarray(s[:, :, :3]).astype(np.float32)

    # --- 1. 内部镂空候选：人像剪影内 alpha<HOLE_ALPHA 的区域 ---
    # 「内部」按实心前景剪影认定：alpha≥SOLID_ALPHA 构成实心前景，
    # 闭运算桥接细缝（发丝间隙/低对比窄道），填洞得实心剪影。底边不算
    # 洞的连通边界——证件照人物延伸到底边，底边 alpha<8 常是身体像素
    # 被误判（衣服/下巴大块镂空直接贴底）。剪影外的背景飞溅/半透明
    # 发缘天然出局；剪影内的脸面高光/衣料镂空进候选，再由步骤 3 的
    # 颜色连续性判定找回或保留。
    fg = np.uint8(alpha >= SOLID_ALPHA)
    K = 2 * BAND_PX + 9  # 15px 闭运算核：桥接宽达 14px 的窄缝
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((K, K), np.uint8))
    # 填洞：不连顶/左/右三边的 0 区域就是洞（底边不算边界）
    inv = (closed == 0).astype(np.uint8)
    n_inv, lbl_inv, _, _ = cv2.connectedComponentsWithStats(inv, 4)
    border_inv = (set(int(v) for v in lbl_inv[0, :])
                  | set(int(v) for v in lbl_inv[:, 0])
                  | set(int(v) for v in lbl_inv[:, -1])) - {0}
    outer = np.zeros((h, w), bool)
    for _i in border_inv:
        outer |= lbl_inv == _i
    silhouette = ~outer

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(silhouette & (alpha < HOLE_ALPHA)), connectivity=4
    )
    hole_ids = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_HOLE_AREA:
            continue
        hole_ids.append(i)
    report["holes_total"] = len(hole_ids)
    if not hole_ids:
        return bgra

    # --- 2. 局部前景参考：9px 滑窗内 alpha≥SOLID_ALPHA 像元的颜色均值 ---
    # 只用实心前景当参考，半透明像元（含大面积内伤自身的半透明像元）
    # 不进参考池，防止自参考让颜色判定平凡通过。
    ref_mask = alpha >= SOLID_ALPHA
    win = 2 * BAND_PX + 3
    cnt = cv2.boxFilter(np.uint8(ref_mask), -1, (win, win),
                        borderType=cv2.BORDER_REPLICATE,
                        normalize=False).astype(np.float32)
    local_ref = cv2.boxFilter(src * ref_mask[:, :, None], -1, (win, win),
                              borderType=cv2.BORDER_REPLICATE,
                              normalize=False) / np.maximum(cnt[:, :, None], 1.0)
    have_ref = cnt >= win * win * REF_MIN_COUNT
    global_ref = np.median(src[ref_mask], axis=0)
    local_ref[~have_ref] = global_ref

    # --- 3. 逐镂空判定：边界带颜色与周边前景连续 → 误判前景，找回 ---
    kernel_band = np.ones((2 * BAND_PX + 1, 2 * BAND_PX + 1), np.uint8)
    fill_ids = []
    for i in hole_ids:
        m = labels == i
        eroded = cv2.erode(np.uint8(m), kernel_band) > 0
        band = m & ~eroded
        if int(band.sum()) < 10:
            band = m
        dist = np.linalg.norm(src[band] - local_ref[band], axis=1)
        if float(np.median(dist)) < fill_dist:
            fill_ids.append(i)
    if not fill_ids:
        report["holes_kept"] = len(hole_ids)
        return bgra

    # --- 4. 找回区 = 镂空本体 + 周围一圈半透明软边（REF_ALPHA~249）---
    fill_mask = np.isin(labels, fill_ids)
    ring = cv2.dilate(np.uint8(fill_mask), np.ones((9, 9), np.uint8)).astype(bool)
    ring &= (alpha >= REF_ALPHA) & (alpha < 250)
    fill = fill_mask | ring

    gain = int(fill.sum())
    report["fill_ratio"] = round(gain / float(h * w), 4)
    if gain > max_fill_ratio * h * w:
        report["skipped"] = "fill too large"
        return bgra

    # --- 5. 恢复 alpha 与 RGB（RGB 必须取未清零的原始 BGR）---
    alpha[fill] = 255
    bgra[fill, :3] = src[fill].astype(bgra.dtype)
    report["filled_px"] = gain
    report["holes_filled"] = len(fill_ids)
    report["holes_kept"] = len(hole_ids) - len(fill_ids)
    return bgra

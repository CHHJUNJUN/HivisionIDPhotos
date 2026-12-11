#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""抠图软残影清理（alpha 去雾）。

    翻拍老照的背景常带人像投影/打光光晕。rmbg 的 mask 在 min-max 归一化后，
    这些区域会落在 20~140 的半透明区间 —— 离人像很远，合成到新底色后就是
    一片淡灰云；后续 fit_to_edges 放大重采样还会把它抬到近实色（p95→254），
    局部纹理 std≈2.3（投影是平滑渐变）。

    * 距离：真实软边（发丝、肩线）紧贴实心核心，残影在 12px 以外；
    * 纹理：头发软边局部 std≈23，投影/光晕残带 std≈2~17 —— 平滑是关键特征。

做法：
    只在「alpha ∈ [MIN_ALPHA, SOFT_MAX] 且 离实心核心 > far_px 且
    局部纹理 < texture_max」三个条件同时命中时清零 alpha，rgb 一并置 0。
    任一条件不满足（薄发丝、罩纱、真实半透明衣物）一律不动。
"""
from __future__ import annotations

import cv2
import numpy as np

# alpha 高于此值视为「实心核心」，距离变换的源头
SOLID = 248
# alpha 低于此值视为无效噪声，不参与判断
MIN_ALPHA = 8
# alpha 高于此值（实边）不归残影管，避免吃掉实边。
# 去污后再染成衣物色就是一块实色涂抹。上限提到 247（与实心阈值 248 只差 1），
# 真实软边都在核心 12px 内，不受影响。
SOFT_MAX = 247
# 距离梯度的阈值：核心之外多远开始算「远离人像」（按短边比例自适应）
FAR_RATIO = 0.012
FAR_MIN_PX = 12
# 局部纹理（7x7 邻域灰度 std）上限：低于它才算「平滑残影」
TEXTURE_MAX = 14.0


def clean_soft_residue(
    bgra: np.ndarray,
    far_ratio: float = FAR_RATIO,
    far_min_px: int = FAR_MIN_PX,
    texture_max: float = TEXTURE_MAX,
    report: dict | None = None,
) -> np.ndarray:
    """清除远离人像、低纹理的半透明抠图残影（原地修改并返回）。

    Args:
        bgra: 抠图输出的 BGRA。
        far_ratio / far_min_px: 距实心核心的最小距离（取短边比例与固定值的较大者）。
        texture_max: 局部灰度标准差上限。
        report: 传入 dict 时写入 cleaned_px / far_px 便于日志。

    Returns:
        处理后的 BGRA；无残影或输入非法时原样返回。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    alpha = bgra[:, :, 3]
    solid = alpha >= SOLID
    if int(solid.sum()) < 100:      # 没有可靠核心，无法判断距离
        return bgra

    h, w = alpha.shape
    far_px = max(int(far_min_px), int(round(min(h, w) * far_ratio)))
    dist = cv2.distanceTransform(np.uint8(~solid), cv2.DIST_L2, 5)
    cand = (alpha >= MIN_ALPHA) & (alpha <= SOFT_MAX) & (dist > far_px)
    if not cand.any():
        if report is not None:
            report["cleaned_px"] = 0
        return bgra

    # 局部纹理：7x7 窗口的灰度标准差。残影是平滑投影，发丝/衣纹有纹理。
    gray = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (7, 7), borderType=cv2.BORDER_REPLICATE)
    var = (
        cv2.boxFilter(gray * gray, -1, (7, 7), borderType=cv2.BORDER_REPLICATE)
        - mean * mean
    )
    std = np.sqrt(np.clip(var, 0.0, None))

    kill = cand & (std < texture_max)
    n = int(kill.sum())
    if report is not None:
        report["cleaned_px"] = n
        report["far_px"] = far_px
    if n == 0:
        return bgra
    alpha[kill] = 0
    bgra[:, :, :3][kill] = 0
    return bgra


def kill_bg_bleed(
    bgra: np.ndarray,
    far_px: int = 3,
    texture_max: float = 14.0,
    low_alpha: int = 40,
    report: dict | None = None,
) -> np.ndarray:
    """清除紧贴轮廓的低 alpha「背景透出」像素（原地修改并返回）。

    clean_soft_residue 要求离实心核心 >12px，发丝软边以内的透出像素
    （alpha 8~70、离核心 3px 以上）它管不到：合成到新底色后就是
    人像边缘一圈原底色/新底色斑块（典型：发际线、额头边缘的蓝色小点）。

    真实软边只有 1~3px 厚且贴着实心核心；离核心 3px 以外仍半透明的
    像素按 alpha 分两档处理：
    * alpha ≤ low_alpha：像素里前景占比不足 1/6，视觉上就是背景透出，
      直接清零（薄发丝若真被误杀，损失也只有 15% 的发色）；
    * alpha 在 low_alpha~70 之间：只有局部平滑（std 小，背景透出是
      平滑渐变）才清零，带纹理的细发丝（std 高）保留。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    alpha = bgra[:, :, 3]
    solid = alpha >= SOLID
    if int(solid.sum()) < 100:
        return bgra

    h, w = alpha.shape
    dist = cv2.distanceTransform(np.uint8(~solid), cv2.DIST_L2, 5)
    cand = (alpha >= 8) & (alpha <= 70) & (dist > far_px)
    if not cand.any():
        if report is not None:
            report["bleed_px"] = 0
        return bgra

    gray = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (7, 7), borderType=cv2.BORDER_REPLICATE)
    var = (
        cv2.boxFilter(gray * gray, -1, (7, 7), borderType=cv2.BORDER_REPLICATE)
        - mean * mean
    )
    std = np.sqrt(np.clip(var, 0.0, None))

    kill = cand & ((alpha <= low_alpha) | (std < texture_max))
    n = int(kill.sum())
    if report is not None:
        report["bleed_px"] = n
    if n == 0:
        return bgra
    alpha[kill] = 0
    bgra[:, :, :3][kill] = 0
    if report is not None and n:
        print("[alpha] 背景透出清理：{} px".format(n))
    return bgra


def clear_edge_haze(
    bgra: np.ndarray,
    speck_max_area: int = 40,
    report: dict | None = None,
) -> np.ndarray:
    """清除贴在人像旁的半透明白雾与孤立小碎块（原地修改并返回）。

    SD 生成身体时偶尔在头发/肩膀外侧留下一片 α≈150~200 的亮色半透明雾
    （合成后看就是一块白渍里夹几个黑点），以及重采样后与人像断开的孤立
    小色块。两类都与人像紧贴或极小，``clean_soft_residue`` 的"远离人像"
    条件管不到它们。

    * 白雾：α ∈ (8,200) 且亮（BGR 均值 ≥150），且腐蚀两轮后仍有核（即厚度
      ≥5px 的块，真实软边只有 1~3px 厚，腐蚀后消失，不会被误杀）；核再膨
      胀回原候选范围清零。
    * 碎块：α≥150 的连通域里，除最大域（人像本体）外面积 < speck_max_area
      的全部清零（断开发丝若已被断缝回填连上本体则不受影响）。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    alpha = bgra[:, :, 3]
    k3 = np.ones((3, 3), np.uint8)
    killed = 0

    bright = bgra[:, :, :3].mean(axis=2)
    cand = (alpha > 8) & (alpha < 200) & (bright >= 150.0)
    if cand.any():
        core = cv2.erode(cand.astype(np.uint8), k3, iterations=2)
        if core.any():
            haze = cv2.dilate(core, k3, iterations=3).astype(bool) & cand
            killed += int(haze.sum())
            alpha[haze] = 0
            bgra[:, :, :3][haze] = 0
        # 第二遍：雾核清掉后剩下的细残丝（腐蚀后无核、够不着膨胀范围）。
        # 真软边一定贴着实心像素；悬在透明区里的半透明丝（不论亮暗）都是
        # 残雾碎片。注意"实心"要先剔除孤立小碎块（碎块自己就是残渍，不能
        # 当靠山保护残丝）；碎块本身在这一遍之后统一清掉。
        speck = np.zeros(alpha.shape, bool)
        ns, labs, sts, _ = cv2.connectedComponentsWithStats(
            (alpha >= 150).astype(np.uint8), 8)
        if ns > 2:
            biggest = 1 + int(np.argmax(sts[1:, cv2.CC_STAT_AREA]))
            for i in range(1, ns):
                if i != biggest and int(sts[i, cv2.CC_STAT_AREA]) < speck_max_area:
                    speck |= labs == i
        solid = (alpha >= 200) & ~speck
        near_solid = cv2.dilate(solid.astype(np.uint8), k3, iterations=2).astype(bool)
        cand2 = (alpha > 8) & (alpha < 200)
        n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(
            cand2.astype(np.uint8), 8)
        for i in range(1, n2):
            m = lab2 == i
            if not (m & near_solid).any():
                killed += int(m.sum())
                alpha[m] = 0
                bgra[:, :, :3][m] = 0
        # 第三遍：贴着实心边的"淡鬼影"——整块 α 都 <110 的半透明连通域。
        # 真软边的 α 梯度必然穿过 110~199 区间；整块都淡的只有残雾描边。
        cand3 = (alpha > 8) & (alpha < 200)
        n3, lab3, stats3, _ = cv2.connectedComponentsWithStats(
            cand3.astype(np.uint8), 8)
        for i in range(1, n3):
            m = lab3 == i
            if int(alpha[m].max()) < 110:
                killed += int(m.sum())
                alpha[m] = 0
                bgra[:, :, :3][m] = 0
        if speck.any():
            killed += int(speck.sum())
            alpha[speck] = 0
            bgra[:, :, :3][speck] = 0
    if report is not None:
        report["haze_px"] = killed
    if killed:
        print("[alpha] 贴身白雾/碎块清理：{} px".format(killed))
    return bgra


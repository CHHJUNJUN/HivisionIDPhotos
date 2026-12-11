#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
贴边微缝填补 —— 人像已经贴到画布边缘、但还差几个像素时的收口。

  * 「底下有一些白色悬空」—— 人像底部缩放后压在画布最后 1~3 行上，双线性
    重采样把边缘 alpha 淡成了 36 / 184 这种半透明值；而 `add_background` 的
    上深下白渐变在最后一行的颜色正好是**纯白**，于是成品底边挂着一条白线。
  * 「两边有空白的能填补一下吗」—— 肩线之外的人像离画布左右边缘只差 5~10px，
    留下两条竖直的背景缝。

为什么不放大去补：这两处缝隙都只有几像素，为了补 2px 而把人像整体放大，
会把头顶留白、面部比例一起改掉（`strict_unify` 白算）。这里只做**边缘延展**
（clamp / 复制边界像素），等价于 PS 里把边界像素往外拉，不会动几何。

安全边界：
  * 只在缝隙 ≤ max_side_px / max_bottom_px 时才动手，大缺口不碰；
  * 左右延展只作用于"身体段"（该行实心宽度 > side_min_ratio × 画布宽），
    避免把发丝横向抹成一块；
  * 只复制紧邻的实心像素，不插值、不生成新纹理。
"""
from typing import Tuple

import numpy as np

ALPHA_THRESH = 127


def _fill_bottom(rgba: np.ndarray, max_px: int) -> int:
    """把每一列"最后一小截空隙"向下补齐。

    不能按行判断：贴底之后最后一行往往还有几十列是实心的（`any()` 为真），
    但其余几百列的空隙正是那条白线。所以按**列**算各列自己的最后实心行，
    只补到画布底，且各列独立 —— 补出来是一条水平实边，不会整体上色。

    取色用**实心行**（alpha≥200）的中位数而不是最后一行：最后一行的像素
    本身是重采样出来的半透明软边，直接复制会把"和底色混过的浅色"往下摊
    成一条亮带。实心行也没有时才退回 last-solid(>127) 行。

    参差（西装下摆/肩线呈锯齿状），各列底部缺口普遍有 4~13px——结果
    缺口 ≤3px 的列被补成深色条纹、>3px 的列露出上深下白渐变的纯白底，
    这个量级内的都属于重采样/抠图参差，向下延展衣服颜色是安全的；真正
    的「人像悬空」（缺口几十上百 px）依然不碰，交给上层放大贴底处理。
    """
    alpha = rgba[:, :, 3]
    height = alpha.shape[0]
    total = 0
    for x in range(alpha.shape[1]):
        col = alpha[:, x]
        solid = np.flatnonzero(col > ALPHA_THRESH)
        if solid.size == 0:
            continue
        y_b = int(solid[-1])
        gap = height - 1 - y_b
        if gap <= 0 or gap > max_px:
            continue
        # 优先用实心行取色，避免半透明软边的混色被摊开
        src = np.flatnonzero(col > 200)
        if src.size == 0:
            src = solid
        y_c = int(src[-1])
        y0 = max(0, y_c - 3)
        y1 = min(y_c, y_b)
        color = np.median(rgba[y0:y1 + 1, x, :3].astype(np.float32), axis=0)
        rgba[y_b + 1:, x, :3] = color.astype(np.uint8)
        rgba[y_b + 1:, x, 3] = 255
        total = gap if gap > total else total
    return total


def _fill_sides(rgba: np.ndarray, max_px: int, min_width_ratio: float) -> Tuple[int, int]:
    """肩线以下、人像离左右边缘只差几像素时，把边缘列向外延展。

    取色用内侧 4 列的中位数，不用最外那一列 —— 最外列是重采样出的软边，
    直接复制等于把"和底色混过一半"的浅色摊成一整条亮带。
    """
    alpha = rgba[:, :, 3]
    height, width = alpha.shape
    min_w = min_width_ratio * width
    left_cnt = 0
    right_cnt = 0
    for y in range(height):
        row = alpha[y]
        solid = np.flatnonzero(row > ALPHA_THRESH)
        if solid.size == 0:
            continue
        x_l, x_r = int(solid[0]), int(solid[-1])
        if (x_r - x_l + 1) < min_w:
            continue          # 头部/脖子段，不横向延展
        if 0 < x_l <= max_px:
            color = np.median(
                rgba[y, x_l:x_l + 4, :3].astype(np.float32), axis=0
            ).astype(np.uint8)
            rgba[y, :x_l, :3] = color
            rgba[y, :x_l, 3] = 255
            left_cnt = max(left_cnt, x_l)
        if 0 <= (width - 1 - x_r) <= max_px and x_r < width - 1:
            color = np.median(
                rgba[y, max(0, x_r - 3):x_r + 1, :3].astype(np.float32), axis=0
            ).astype(np.uint8)
            rgba[y, x_r + 1:, :3] = color
            rgba[y, x_r + 1:, 3] = 255
            right_cnt = max(right_cnt, width - 1 - x_r)
    return left_cnt, right_cnt


def fill_frame_edges(
    rgba: np.ndarray,
    max_side_px: int = 3,
    max_bottom_px: int = 16,
    side_min_ratio: float = 0.5,
) -> np.ndarray:
    """把贴边处的细小空隙延展填补（原地修改并返回）。

    左右默认只补 3px：补到 24px 会在人像两侧摊出一条与衣服同色的
    画布一半，于是把衣服颜色一路平涂到画布边）。人像离画布边十几像素
    属于正常构图，背景本来就该露出来，不该补。

    Args:
        rgba: BGRA 图（人像已贴到画布边缘附近）。
        max_side_px: 左右最多补多少像素（默认 3，只为消除重采样软边）。
        max_bottom_px: 底部最多补多少行（默认 16，覆盖贴底放大后的
            抠图参差缺口；再大的缺口属于悬空，不碰）。
        side_min_ratio: 该行实心宽度超过画布宽的这个比例才允许左右延展。

    Returns:
        处理后的 BGRA（与输入同一对象）。
    """
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return rgba
    b = _fill_bottom(rgba, max_bottom_px)
    l_cnt, r_cnt = _fill_sides(rgba, max_side_px, side_min_ratio) if max_side_px > 0 else (0, 0)
    if b or l_cnt or r_cnt:
        print("[1.3] 贴边补缝：底部 {}px，左 {}px，右 {}px".format(b, l_cnt, r_cnt))
    return rgba


def fill_edge_nicks(rgba: np.ndarray, band: int = 48, max_run: int = 12) -> np.ndarray:
    """回填人像两侧"断开发丝"之间的透明缝（原地修改并返回）。

    贴边放大 / 躯干满幅把边缘列重采样后，发丝会断成"悬空三角 + 下方主发"
    两段，中间夹一条几像素的透明缝，成品上看就是头发轮廓被咬出白缺口。
    规则（三条同时满足才填，避免误伤）：
      * 只在左右各 ``band`` 列内（V 领在画面中部，碰不到）；
      * 透明段上下都被实心像素夹住，且段长 ≤ ``max_run``（发梢与肩膀之间
        几十像素的正常背景留白不会命中）；
      * 上下两端都是偏暗的实心色（发/深色衣服），肤色-白衬衫这类亮端不填。
    填充为 RGBA 四通道竖直线性插值。
    """
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return rgba
    w = rgba.shape[1]
    band = max(1, min(band, w // 4))
    filled = 0
    for x in list(range(band)) + list(range(w - band, w)):
        col_a = rgba[:, x, 3]
        # 半透明白边（重采样软边）视觉上是白缝，必须算"空"而不是"实"；
        # 阈值取 200：断口两端往往还挂着 α130~190 的软边行，要把它们一
        # 并纳入待填段，插值端点才是真正的实心行（α≥200）。
        solid = col_a >= 200
        idx = np.flatnonzero(solid)
        if idx.size < 2:
            continue
        first, last = int(idx[0]), int(idx[-1])
        if last - first < 3:
            continue
        pos = first
        while pos <= last:
            if solid[pos]:
                pos += 1
                continue
            s = pos
            while pos <= last and not solid[pos]:
                pos += 1
            e = pos - 1
            run = e - s + 1
            if run > max_run or e >= last:
                continue
            # 端点颜色要取「附近确实有颜色」的实心行，不能直接拿 s-1/e+1：
            # 抠图和重采样会留下 alpha=255 但 BGR=(0,0,0) 的空壳像素，直接
            # 拿它当端点做插值，缝就被填成纯黑，成品上是两条黑色竖条
            # （实测 4px×42px，落在耳朵两侧）。这里要求在 ±6 行内挑 BGR
            # 均值 ≥12 的实心行，取中位数；找不到就不填。
            def _end(y_from: int, y_to: int):
                cand = []
                step = 1 if y_to >= y_from else -1
                for yy in range(y_from, y_to + step, step):
                    if yy < 0 or yy >= col_a.size or not solid[yy]:
                        continue
                    px = rgba[yy, x, :3].astype(np.float32)
                    if px.mean() >= 12.0:
                        cand.append(px)
                    if len(cand) >= 3:
                        break
                return np.median(np.array(cand), axis=0) if cand else None
            top = _end(s - 1, s - 7)
            bot = _end(e + 1, e + 7)
            if top is None or bot is None:
                continue
            # 两端都必须是暗色实心（发/深色衣服）。肤色-白衬衫这类亮端
            # 不填；两个暗色之间即使深浅不同（黑发-藏青）也照填，渐变
            # 看起来就是自然阴影。
            if top.mean() >= 140.0 or bot.mean() >= 140.0:
                continue
            t = np.linspace(0.0, 1.0, run + 2, dtype=np.float32)[1:-1][:, None]
            rgba[s:e + 1, x, :3] = (
                top[None, :] * (1.0 - t) + bot[None, :] * t
            ).astype(rgba.dtype)
            rgba[s:e + 1, x, 3] = 255
            filled += 1
    if filled:
        print("[1.3+] 断发缝隙回填：{} 处".format(filled))
    return rgba

#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""消除抠图 alpha/RGB 的整行台阶（成品深色衣服上的浅色横线）。

    1. 连续凹陷段检测：本行 alpha 均值比上下 BAND_K 行均值低超阈值 → 候选，
       连续候选合并成段；段末"半行"（参照行本身在凹陷里）用 _extend_segment
       向两侧各扩最多 2 行纳入。
    2. 轮廓稳定性护栏：段内每行的左右边界若与参照行相差超过
       BAND_EDGE_SHIFT 像素，说明是脖子→肩膀的真实轮廓变化，跳过不修
    3. alpha 修复：以原图灰度作**引导**做 guided filter（边缘感知平滑），
       在段行上替换 alpha；只在段行替换，头发/全身边缘零影响。
    4. RGB 修复：台阶行 RGB 也被背景污染偏亮，用向上下参照行的独立判据
       拉回（只在前景列、且比参照亮 > BAND_RGB_GAIN 时）。只修 alpha 会
    实心区（alpha=255）与纯背景（alpha=0）完全不动。
"""
import cv2
import numpy as np

# 凹陷检测时上下参照距离
BAND_K = 2
# 整行 alpha 均值凹陷阈值
BAND_MIN_DROP = 1.5
# 轮廓左右边界变化超过此值视为真实轮廓，跳过整段
BAND_EDGE_SHIFT = 24
# 修复强度（向参照插值的比例）
BAND_STRENGTH = 0.92
# RGB 污染判定：当前像素比上下参照插值偏亮超过此值（亮度）才算被背景污染
BAND_RGB_GAIN = 2.0
# 参与 RGB 修复的最小 alpha（排除纯背景）
BAND_RGB_MIN_ALPHA = 30
# 段扩展阈值：比核心检测更宽松，纳入台阶末尾"半行"（全宽 profile 被背景稀释）
BAND_EXTEND_DROP = 1.0
# 引导滤波参数（r 半径、eps 正则；boxFilter 版实现，无需 cv2.ximgproc）
BAND_GUIDED_RADIUS = 8
BAND_GUIDED_EPS = 1e-3


def _guided_filter(guide, src, radius, eps):
    """box-filter 版引导滤波：边缘感知平滑（等效 cv2.ximgproc.guidedFilter）。

    guide/src 均为 float32 [0,1] 的单通道。平坦区趋向 src 的局部均值，
    强边缘处跟随 guide，适合把 alpha 的行台阶抹平又不糊轮廓。
    """
    k = (2 * radius + 1, 2 * radius + 1)
    m_g = cv2.boxFilter(guide, -1, k)
    m_s = cv2.boxFilter(src, -1, k)
    c_gg = cv2.boxFilter(guide * guide, -1, k)
    c_gs = cv2.boxFilter(guide * src, -1, k)
    var_g = c_gg - m_g * m_g
    cov_gs = c_gs - m_g * m_s
    a = cov_gs / (var_g + eps)
    b = m_s - a * m_g
    return cv2.boxFilter(a, -1, k) * guide + cv2.boxFilter(b, -1, k)


def _bounds(a_row, thr=128):
    xs = np.flatnonzero(a_row > thr)
    return (int(xs[0]), int(xs[-1])) if xs.size else (-1, -1)


def _extend_segment(prof, s, e, min_drop):
    """把检测到的核心段向两侧各扩最多 2 行，纳入"半行台阶"。

    k=2 的二阶判据会把台阶的最后一行漏掉（它的参照行本身就在凹陷里），
    而漏掉的那行一旦被当成修复的参照行，插值目标就被拉低，修完仍留淡线。
    这里用段外一行做干净参照，判断紧邻行是否仍低于"线性趋势"，是则扩段。
    """
    h = len(prof)
    # 向后扩
    for _ in range(2):
        ru = s - 1
        ahead = e + 2
        cand = e + 1
        if ru < 0 or ahead >= h:
            break
        trend = float(prof[ru]) + (float(prof[ahead]) - float(prof[ru])) * (cand - ru) / (ahead - ru)
        if trend - float(prof[cand]) >= min_drop:
            e = cand
        else:
            break
    # 向前扩
    for _ in range(2):
        rd = e + 1
        behind = s - 2
        cand = s - 1
        if rd >= h or behind < 0:
            break
        trend = float(prof[behind]) + (float(prof[rd]) - float(prof[behind])) * (cand - behind) / (rd - behind)
        if trend - float(prof[cand]) >= min_drop:
            s = cand
        else:
            break
    return s, e


def fix_alpha_row_bands(bgra: np.ndarray, report: dict = None) -> np.ndarray:
    """把抠图 alpha/RGB 里的孤立整行台阶补回邻行水平；无台阶时返回原对象。

    Args:
        bgra: 抠图后的 4 通道图（H, W, 4）。
        report: 可选，回填 ``band_rows``（修复行数）、``band_segments``（段列表）。

    Returns:
        修复后的 BGRA；输入非法或无台阶时原样返回。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    a = bgra[:, :, 3]
    prof = a.astype(np.float32).mean(axis=1)
    h = int(prof.shape[0])
    k = BAND_K
    if h <= 2 * k + 3:
        return bgra

    # 1) 逐行候选
    dip = np.zeros(h, dtype=bool)
    for y in range(k, h - k):
        if prof[y] < 1.0:
            continue
        base = 0.5 * (float(prof[y - k]) + float(prof[y + k]))
        if base - float(prof[y]) >= BAND_MIN_DROP:
            dip[y] = True

    # 合并连续段
    segs = []
    y = 0
    while y < h:
        if dip[y]:
            s = y
            while y + 1 < h and dip[y + 1]:
                y += 1
            if y - s + 1 <= 8:      # 台阶最多几行，过长是真结构
                segs.append(_extend_segment(prof, s, y, BAND_EXTEND_DROP))
        y += 1

    # 谷底校验：真台阶必须是"低于左右两侧"的凹陷。k=2 中点判据在单调
    # 那种段若修反而造暗线。要求段内最低行同时低于段首上一行与段尾下一行。
    seen = []
    for (s, e) in segs:
        lo = float(prof[s:e + 1].min())
        up = float(prof[s - 1]) if s - 1 >= 0 else lo
        dn = float(prof[e + 1]) if e + 1 < h else lo
        if lo <= up - BAND_MIN_DROP and lo <= dn - BAND_MIN_DROP:
            seen.append((s, e))
    segs = seen

    # 预计算一次引导滤波 alpha（全图，以原图灰度为引导）；只在通过护栏的
    # 段行上取用，其它行不受影响。
    guided_a = None
    if segs:
        guide = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        a01 = a.astype(np.float32) / 255.0
        guided_a = np.clip(
            _guided_filter(guide, a01, BAND_GUIDED_RADIUS, BAND_GUIDED_EPS) * 255.0,
            0, 255).astype(np.float32)

    out = bgra.copy()
    fixed = 0
    done_segs = []
    for (s, e) in segs:
        ru, rd = s - 1, e + 1
        if ru < 0 or rd >= h:
            continue
        # 3) 轮廓稳定性护栏：段内左右边界相对参照行突变则跳过
        bl, br = _bounds(a[ru])
        dl, dr = _bounds(a[rd])
        if bl < 0 or dl < 0:
            continue
        skip = False
        for yy in range(s, e + 1):
            ll, rr = _bounds(a[yy])
            if ll < 0 or abs(ll - bl) > BAND_EDGE_SHIFT or abs(rr - br) > BAND_EDGE_SHIFT:
                skip = True
                break
        if skip:
            continue

        span = float(rd - ru)
        up_a = out[ru, :, 3].astype(np.float32)
        dn_a = out[rd, :, 3].astype(np.float32)
        up_rgb = out[ru, :, :3].astype(np.float32)
        dn_rgb = out[rd, :, :3].astype(np.float32)
        # --- alpha：段行（含上下各一行衔接）用引导滤波结果"只抬不压" ---
        # 横线的成因是台阶行 alpha 偏低（背景多透出 → 深色衣料上显浅色），
        # 所以只允许抬高 alpha，绝不压低：若盲目整体替换，肩部变宽前的真实
        # 取 max(当前, 引导) 保证只填凹陷、不新增暗线。
        for yy in range(max(0, s - 1), min(h, e + 2)):
            cur = out[yy, :, 3].astype(np.float32)
            out[yy, :, 3] = np.clip(np.maximum(cur, guided_a[yy]), 0, 255).astype(np.uint8)

        # --- RGB：台阶行 RGB 被背景污染偏亮，向上下参照插值拉回 ---
        seg_fixed = 0
        for yy in range(s, e + 1):
            cur_rgb = out[yy, :, :3].astype(np.float32)
            target_rgb = up_rgb * (1 - (yy - ru) / span) + dn_rgb * ((yy - ru) / span)
            ref_fg = ((up_a > BAND_RGB_MIN_ALPHA) & (dn_a > BAND_RGB_MIN_ALPHA))
            bright = (cur_rgb.mean(axis=1) - target_rgb.mean(axis=1)) > BAND_RGB_GAIN
            rgb_sel = ref_fg & bright
            if bool(rgb_sel.any()):
                delta = (target_rgb - cur_rgb) * BAND_STRENGTH
                corrected = np.clip(cur_rgb + delta, 0, 255)
                out[yy, :, :3] = np.where(rgb_sel[:, None], corrected, cur_rgb).astype(np.uint8)
            fixed += 1
            seg_fixed += 1
        if seg_fixed:
            done_segs.append((s, e))

    if report is not None:
        report["band_rows"] = fixed
        report["band_segments"] = done_segs
    return out if fixed else bgra

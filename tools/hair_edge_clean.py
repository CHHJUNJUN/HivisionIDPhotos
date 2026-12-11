#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""发缘清理（alpha 边界净化）。

      1. 浅色珠串 = 原片发际的浅色杂发/溢光，mask 给了 alpha 255（实心），
         背景 222），去污只处理非实心像素，所以原样保留；
      2. 深色划痕 = 抠图边界上的 1~2px 细突刺（JPG 块边 + 增强锐化的
         产物），实心 alpha，视觉上像划痕；
      3. 灰白亮斑 = 原片发缘自带的白色修图笔触（影楼涂背景留下的白道子），
         抠图把它们留成实心灰白块，换个背景色就是发边一圈白点。
    三者都不是"该有的头发"，需要清掉。

做法（四步，只作用于边界带）：
    1. 颜色判背景：逐行估计背景色（alpha<8 像素中位数）；对每个像素
       取「离最近实心核心的颜色距离」与「离该行背景色的距离」，更像背景
       的直接置透明（阈值 0.85 留余量，肤色/白衣离自己的核心更近，不受影响）。
       「发区」不再按固定高度切：只要局部实心参考是**深色**（头发/深衣）
       就参与，发尾垂到肩膀那一截的蓝残块也能清掉。
    2. 灰白亮斑：局部参考很暗（真头发）而像素明显更亮且低饱和的，判为
       白色笔触残留，直接置透明；浅发/白发（参考本身就亮）不参与。
    3. 孤立碎点：只删「与主体断开且面积 < 40px」的碎块。**不再对整幅 alpha
       做开/闭运算** —— 7px 椭圆核会把耳轮、耳垂这类凸起削出缺口（坑洼），
       闭运算补不回来。
    4. 抗锯齿重建：以 alpha 0.5 等值线为准，用内外距离场重建成 ramp_px
       宽的平滑斜坡，几何不变，台阶变亚像素斜边；模型原有的真实软边
       （发丝）按 0.75 系数保留，不会把细发丝一起切平。
"""
from __future__ import annotations

import cv2
import numpy as np

# 颜色判定：到背景色距离 < 到核心色距离 × 该系数 → 判为背景
BG_RATIO = 0.85
# 该行至少多少个背景像素才可信
MIN_BG_SAMPLES = 30
# 只在离背景一定距离内做颜色判定（避免误伤内部浅色衣料）
EDGE_BAND_PX = 14
# 低于该 alpha 的像素不参与（本来就是透明的）
MIN_ALPHA = 40
# 与主体断开的孤立碎块，面积小于该值才当作「珠串/碎点」删除
MIN_BLOB_PX = 40
# 局部参考色亮度低于此值才算「深色发区」：发区判定不再按固定高度切，
# 发尾垂到肩（y>0.58h）那一截的蓝残块也要能判成背景。
DARK_REF_MAX = 120.0
# 灰白亮斑：局部参考很暗时，比参考亮这么多（且低饱和）→ 判为白色笔触残留
BRIGHT_DELTA = 45.0
BRIGHT_SAT_MAX = 70.0
# 参考本身亮度上限：白发/浅棕发不参与亮斑判定（否则会把真头发当笔触）
BRIGHT_REF_MAX = 100.0
# 亮斑必须是**中性灰白**：通道最大差不超过此值。真发丝即使被灯打亮也带
# 棕/红色偏（实测 B-G、G-R 多在 12 以上），收窄到这里就不会啃掉发量。
BRIGHT_SPREAD_MAX = 10.0
# 亮斑的绝对亮度下限：只认明显发白的笔触。原片笔触 V≈150~242；发缘高光
# 通常 V≈110~145，留在发里不删。
BRIGHT_ABS_MIN = 150.0
# 删除量上限：亮斑像素超过头层面积的这个比例，说明判据又开始吃真头发，
# 整张跳过本步（宁可留白点，也不削发量）。
LIGHTS_MAX_RATIO = 0.01
# 重建 alpha 斜坡的半宽（像素）。1.1~1.4 接近光学成像的过渡带；
# 太小仍是硬边，太大人像就发虚（毛边）。
# 台阶问题改由「亚像素覆盖度」解决，而不是靠把斜坡加宽（加宽=毛边）。
RAMP_PX = 1.15
# 抗锯齿覆盖度的超采样倍率：在 ss 倍分辨率上铺斜坡再面积平均降回来，
# 轮廓位置因此连续到 1/ss 像素，斜边不再出现一段一段的台阶。
AA_SUPERSAMPLE = 2
# 模型自身软边（发丝/纱边）保留强度：它是真实数据，必须留下，不能按 0.75 削平
AA_MODEL_SOFT = 0.9
# 低于该 alpha 视为纯背景，不算「模型软边」
AA_MIN_SOFT = 12


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """把二值 mask 的封闭内部空洞填满（4 邻域；碰不到图像边界的背景算空洞）。"""
    inv = np.uint8(mask == 0)
    n, lab = cv2.connectedComponents(inv, 4)[:2]
    border = set(np.unique(np.concatenate([
        lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1],
    ])).tolist())
    holes = np.zeros_like(inv)
    for i in range(1, n):
        if i not in border:
            holes[lab == i] = 1
    return np.uint8((mask > 0) | (holes > 0))


def _antialias_coverage(
    mask: np.ndarray,
    ramp_px: float = RAMP_PX,
    supersample: int = AA_SUPERSAMPLE,
) -> np.ndarray:
    """由二值 mask 生成**亚像素平滑**的覆盖度（0~1），用于 alpha 抗锯齿。

    距离场保持 float，先在 `supersample` 倍分辨率上铺斜坡（双三次插值，几何
    位置连续），再按面积平均降回原尺寸。轮廓的 0.5 等值线落在亚像素位置，
    抗锯齿带宽度由 `ramp_px` 控制，既没有台阶，也不会把人像糊成一圈毛边。
    """
    m = np.uint8(mask > 0)
    d_in = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    sd = (d_in - d_out).astype(np.float32)
    ss = max(1, int(supersample))
    if ss > 1:
        sd = cv2.resize(
            sd, (sd.shape[1] * ss, sd.shape[0] * ss),
            interpolation=cv2.INTER_CUBIC,
        ) / float(ss)
    cov = np.clip(0.5 + sd / (2.0 * max(ramp_px, 0.4)), 0.0, 1.0)
    if ss > 1:
        cov = cv2.resize(
            cov, (mask.shape[1], mask.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    return cov


def clean_hair_edge(
    bgra: np.ndarray,
    src_bgr: np.ndarray | None = None,
    bg_ratio: float = BG_RATIO,
    edge_band_px: int = EDGE_BAND_PX,
    report: dict | None = None,
    hair_zone: float = 0.58,
    min_blob_px: int = MIN_BLOB_PX,
    ramp_px: float = RAMP_PX,
    aa_enabled: bool = True,
    sdf_med: int = 3,
    aa_ss: int = AA_SUPERSAMPLE,
    model_soft: float = AA_MODEL_SOFT,
) -> np.ndarray:
    """净化抠图边界：清浅色残晕 + 孤立碎点 + 抗锯齿重建（原地修改并返回）。

    Args:
        bgra: 抠图输出的 BGRA。
        src_bgr: 抠图所依据的**原始 BGR**（透明区 RGB 还没被清零的那份）。
            逐行背景色只能从这里取：bgra 里 alpha<8 的像素 RGB 是 0，取出来
            的「背景色」恒为纯黑，颜色判定会变成「比前景暗就删」，把深色
            头发成片挖成中空。传 None 时启用可靠性兜底分支。
        bg_ratio: 颜色判定阈值。
        edge_band_px: 颜色判定只在边界带内进行。
        report: 传入 dict 时写入 dropped / spikes。
        hair_zone: 颜色判背景只作用于该比例以上的「发区」。
        min_blob_px: 与主体断开的孤立碎块小于该面积才删除。
        ramp_px: 重建 alpha 斜坡的半宽（像素）。1.1~1.4 接近光学成像的
            过渡带；太小仍是硬边，太大人像就发虚（毛边）。
        aa_enabled: 关闭则不重建 alpha，退回「硬边 + 模型原软边」。
        sdf_med: 保留参数名；当前实现不对距离场做 8 位中值（避免量化出台阶）。
        aa_ss: 覆盖度超采样倍率（1 = 关闭超采样）。
        model_soft: 模型原软边的保留强度（1.0 = 原样保留）。

    Returns:
        处理后的 BGRA；输入非法或无可清理时原样返回。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    alpha = bgra[:, :, 3]
    solid = alpha >= 248
    if int(solid.sum()) < 100:
        return bgra

    h, w = alpha.shape
    color = bgra[:, :, :3].astype(np.float32)

    # --- 1. 逐行背景色（必须从未清零的原始 BGR 取）---
    # bgra 里 alpha<8 的 RGB 已被清零，拿它估背景，估出来的「背景色」恒为
    # 纯黑 (0,0,0)；于是下面
    # 「离背景色更近就删」实际变成「比局部前景暗就删」，深色头发只要落在
    src_for_bg = None
    if src_bgr is not None:
        s = np.asarray(src_bgr)
        if s.ndim == 3 and s.shape[2] >= 3 and s.shape[:2] == (h, w):
            src_for_bg = s[:, :, :3].astype(np.float32)
    bg_source = src_for_bg if src_for_bg is not None else color

    bg_rows = np.full((h, 3), np.nan, dtype=np.float32)
    for y in range(h):
        px = bg_source[y][alpha[y] < 8]
        if px.shape[0] >= MIN_BG_SAMPLES:
            bg_rows[y] = np.median(px, axis=0)
    known = ~np.isnan(bg_rows[:, 0])
    if known.sum() < 2:
        return bgra
    ys = np.arange(h)
    for c in range(3):
        bg_rows[:, c] = np.interp(ys, ys[known], bg_rows[known, c])

    # 拿到的是清零图（背景估成纯黑）就不可信：颜色判定整条跳过，
    # 只保留「孤立碎点清理 + 抗锯齿重建」，宁可不删也不能把头发啃空。
    bg_unreliable = float(bg_rows.mean()) < 24.0

    # --- 2. 局部实心前景颜色（滑动窗口 + 深度腐蚀）---
    #    参照物必须用「局部前景」而不是全图发团：白衬衫贴在浅色背景上时，
    #    用全图发团当核，衬衫白会被判成背景删掉，批量在衣料上挖洞
    #    的浅色珠串自己就是实心，会作为参考把自身颜色当前景，永远判不掉。
    #    腐蚀 9px 后珠串（8~10px）基本从参考中消失，参考回到深色发团。
    win = 21
    solid_mask = np.uint8(solid)
    ref_solid = cv2.erode(solid_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ref_solid = ref_solid > 0
    #    boxFilter 默认是**均值**不是求和，必须 normalize=False 才能拿到
    #    窗口内实心像素个数，否则 cnt 恒 ≤1，阈值判断形同虚设。
    cnt = cv2.boxFilter(np.uint8(ref_solid), -1, (win, win), borderType=cv2.BORDER_REPLICATE, normalize=False).astype(np.float32)
    color_filled = color * ref_solid[:, :, None]
    local_fg = cv2.boxFilter(color_filled, -1, (win, win), borderType=cv2.BORDER_REPLICATE, normalize=False)
    local_fg = local_fg / np.maximum(cnt[:, :, None], 1.0)
    # 孤立实心块（珠串）腐蚀后窗口内 cnt=0，拿不到局部参考 —— 用全图
    global_fg = np.median(color[ref_solid], axis=0) if int(ref_solid.sum()) else np.zeros(3, np.float32)
    have_local = cnt >= win * win * 0.05
    local_fg[~have_local] = global_fg

    # --- 3. 颜色判背景（只在边界带内，离背景的距离）---
    bg_dist = cv2.distanceTransform(
        np.uint8(alpha >= 8), cv2.DIST_L2, 5
    )  # 到 alpha<8（纯背景）像素的距离
    band = bg_dist <= edge_band_px
    #    只对「发区」做颜色判背景：上 58% 一律算发区；下面那截按**局部
    #    参考是否深色**判定 —— 发尾垂到肩膀时（本例 y≈0.63h）仍有蓝残块，
    #    按固定高度切会漏；而白衬衫/浅衣料处局部参考很亮，自然不参与。
    #    颈部/衣料的孤立碎点交给第 4 步的连通域清理（不依赖颜色）。
    y_grid = np.arange(h)[:, None]
    ref_v = local_fg.max(axis=2)
    hair_area = (y_grid < hair_zone * h) | (ref_v < DARK_REF_MAX)
    cand = band & (alpha >= MIN_ALPHA) & (cnt >= win * win * 0.05) & hair_area
    d_fg = np.linalg.norm(color - local_fg, axis=2)
    d_bg = np.linalg.norm(color - bg_rows[:, None, :], axis=2)
    drop = cand & (d_bg < d_fg * bg_ratio)
    if bg_unreliable:
        # 背景色不可信时颜色判定无意义（会把整片深色头发当背景），直接放弃
        drop = np.zeros_like(drop)
    dropped = 0
    if drop.any():
        # （耳廓软骨、额角皮肤、老年白发根）当成背景删掉，在耳朵/脸颊上
        # 只允许删「与外部背景连通、删了不会形成封闭空洞」的像素：
        # 把删完后的前景做一次孔洞填充，凡是本来前景、删后变成封闭空洞的
        # 像素全部恢复。
        before = np.uint8(alpha > 127)
        probe = np.uint8(before & ~drop)
        filled = _fill_holes(probe)
        hole = drop & (filled > 0)
        drop = drop & ~hole
        dropped = int(drop.sum())
        if dropped:
            alpha[drop] = 0

    # --- 3.5 灰白亮斑：原片发缘的白色修图笔触（影楼涂背景留下的白道子）---
    # 这类像素既不接近背景色也远离发色（实测 V≈120~160、S≈35），第 3 步的
    # 「离背景更近」判不掉；换到别的背景色上就是发边一圈白点/灰块。
    # 判据（全部同时成立才动手，避免误伤真头发）：
    #   a) 在边界带内（离纯背景 14px 以内）；
    #   b) 局部实心参考很暗（BRIGHT_REF_MAX 以下）—— 真黑发才做这步，
    #      白发/浅棕发参考本身就亮，不会进来；
    #   c) 像素比参考亮（BRIGHT_DELTA）且低饱和（BRIGHT_SAT_MAX）；
    #   d) **绝对亮度够白**（BRIGHT_ABS_MIN）—— 发缘高光只有 110~145，排除；
    #   e) **中性灰白**（通道最大差 ≤ BRIGHT_SPREAD_MAX）—— 真发丝带棕/红色偏；
    #   f) 候选总量不超过头层面积的 LIGHTS_MAX_RATIO，超了就整张跳过。
    lights = 0
    if not bg_unreliable:
        v = color.max(axis=2)
        s = np.where(v > 0,
                     (v - color.min(axis=2)) / np.maximum(v, 1.0) * 255.0, 0.0)
        # 笔触尾巴常是一条比腐蚀核还细的孤立条（发梢那截，21px 窗口里
        # cnt=0，拿不到局部参考）。这类改用**近邻最暗实心像素**当参照：
        # 只有附近确实压着深色发团（dark_v 够暗）才动手。
        dark_v = cv2.erode(
            np.where(solid, v, 255.0).astype(np.float32),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
        )
        b_c, g_c, r_c = color[:, :, 0], color[:, :, 1], color[:, :, 2]
        spread = np.maximum(np.maximum(np.abs(b_c - g_c), np.abs(g_c - r_c)),
                            np.abs(b_c - r_c))
        # 中性灰白门禁：只认通道几乎等量的白/灰笔触，带色偏的一律当发丝
        neutral = spread <= BRIGHT_SPREAD_MAX
        plain = (band & (alpha >= MIN_ALPHA) & neutral
                 & (v >= BRIGHT_ABS_MIN)
                 & (cnt >= win * win * 0.05)
                 & (ref_v < BRIGHT_REF_MAX)
                 & (v > ref_v + BRIGHT_DELTA)
                 & (s < BRIGHT_SAT_MAX))
        thin = (band & (alpha >= MIN_ALPHA) & neutral
                & (dark_v < 95.0)
                & (v >= BRIGHT_ABS_MIN)
                & (v > dark_v + BRIGHT_DELTA)
                & (s < BRIGHT_SAT_MAX))
        bright = plain | thin
        if bright.any():
            # 同样做孔洞保护：删成封闭空洞的（笔触压在发团中间）恢复
            before = np.uint8(alpha > 127)
            probe = np.uint8(before & ~bright)
            filled = _fill_holes(probe)
            bright = bright & ~(filled > 0)
            head_px = int((alpha > 127).sum())
            cand = int(bright.sum())
            if head_px and cand > head_px * LIGHTS_MAX_RATIO:
                # 超过上限 → 判据在吃真头发，整张跳过，只记录不删
                print("[1.06] 灰白亮斑候选 {} px 超过上限（头层 {} px 的 {:.1f}%），"
                      "跳过本步以免削发量".format(
                          cand, head_px, cand / max(head_px, 1) * 100.0))
                bright[:] = False
            lights = int(bright.sum())
            if lights:
                alpha[bright] = 0

    # --- 4. 孤立碎点清理（**只删碎片，不动轮廓**）---
    # 对整幅 alpha 做开运算，等于把耳轮、耳垂、鼻翼这类「宽度不足 7px 的
    # 同尺寸闭运算又只能补回封闭凹腔，啃掉的凸起再也回不来。
    # 现在只删「与主体断开的孤立碎块」（面积小于 min_blob_px 的珠串/碎点），
    # 主体轮廓一律不参与形态学运算。
    m = np.uint8(alpha > 127)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    spikes = 0
    if n_lab > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_idx = int(np.argmax(areas)) + 1        # 主体一定保留
        drop_ids = [
            i + 1 for i, a in enumerate(areas)
            if int(a) < min_blob_px and (i + 1) != keep_idx
        ]
        if drop_ids:
            drop_mask = np.isin(labels, drop_ids)
            spikes = int(drop_mask.sum())
            alpha[drop_mask] = 0
            m = np.uint8(alpha > 127)

    # --- 4.5 软边重新取色 ---
    # 1.05 步的边缘去污是「拿最近的实心核心色替换软边色」。在亮斑/蓝残块
    # 还没被删掉之前，它们自己就是「最近的实心核心」，于是紧贴它们的那圈
    # 半透明软边被染成白色/蓝色；删掉亮斑后这圈染色就成了一条 1px 白线
    # （远看是发边的白点）。这里再跑一次去污，核心只剩真正的发色。
    if dropped or spikes or lights:
        try:
            from .edge_decontaminate import decontaminate_edges
        except ImportError:                       # 以 tools 目录直接 import 的场景
            from edge_decontaminate import decontaminate_edges
        decontaminate_edges(bgra)

    # --- 4.6 透明区颜色外推（把「白点」焊死在源头）---
    # 删像素只把 alpha 置 0，RGB 还是原来的白色/蓝色；下一步抗锯齿重建会在
    # 轮廓外沿重新给出 0~255 的覆盖度，等于把这些白色又「点亮」成一条
    # 1~2px 的白色锯齿（换到深色背景/深色西装上就是发边一圈白点）。
    # 这里把每个透明像素的 RGB 换成**最近的实心像素颜色**：再被重建点亮，
    # 出来的也是发色，不会是白。
    opaque = alpha > 0
    if int(opaque.sum()) and not bool((~opaque).all()):
        probe = np.where(opaque, 0, 1).astype(np.uint8)
        _, lab = cv2.distanceTransformWithLabels(
            probe, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        oy, ox = np.nonzero(opaque)
        max_lab = int(lab.max())
        lut = np.zeros((max_lab + 1, 3), np.uint8)
        take = min(oy.size, max_lab)
        lut[1:take + 1] = bgra[oy[:take], ox[:take], :3]
        fill = (lab > 0) & (~opaque)
        if fill.any():
            bgra[:, :, :3][fill] = lut[lab[fill]]

    # --- 5. 抗锯齿重建：以 0.5 等值线为准重建 alpha 斜坡 ---
    # 仅 1~2px），直接合成 + 缩放就是一条硬边，扫描线上的台阶（锯齿）肉眼
    # 可见。这里做两件事：
    #   a) 用**亚像素**覆盖度（超采样 + 面积平均）重建抗锯齿带 —— 轮廓位置
    #      不变，台阶变成真正的斜边；
    #   b) 模型自己给出的软边（发丝、纱边）是真数据，原样保留。
    if aa_enabled:
        cov = _antialias_coverage(m, ramp_px=ramp_px, supersample=aa_ss)
        base = np.clip(cov * 255.0, 0, 255)
        soft = (alpha > AA_MIN_SOFT) & (alpha < 248)
        keep = np.where(soft, alpha.astype(np.float32) * float(model_soft), 0.0)
        alpha[:] = np.clip(np.maximum(base, keep), 0, 255).astype(np.uint8)

    if report is not None:
        report["dropped"] = dropped
        report["spikes"] = spikes
        report["lights"] = lights
        report["bg_unreliable"] = bool(bg_unreliable)
    return bgra

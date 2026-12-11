#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""证件照 BGRA 的**统一后处理入口**。

三个入口（批量工具 / app.py / 诊断脚本）各自拼这条「衣物审查 → 换装 →
放大贴底 → 左右贴边 → 微缝补边」的链，顺序和次数都不一样。其中批量工具
当年为了「避免重复」，在换装成功后直接跳过整段放大贴底（只留
fit_to_edges），而换装模板输出的人像本来就偏小、需要 1.05~1.15 倍才能
贴底，fit_to_edges 的上限又会拒收 —— 成品同时出现底部悬空和两侧空白条。

本模块把链路固定为**一次、且顺序唯一**：

    1. fix_clothes_issue   审查 → 换装（含头部规格回拉）；换装失败保留原衣
    2. auto_dress_image    等比放大贴底 + 左右贴边（换装成功后仍要做！
                           allow_dress=False 只禁二次换装，不禁几何）
    3. fit_to_edges        左右贴边收口（至此只调用一次）
    4. stretch_torso       躯干等比满幅（肩窄/远拍时的左右背景竖条）
    5. extend_garment_edges 衣物边缘镜像铺满
    6. fill_frame_edges    贴边微缝延展（至此只调用一次）
    7. clear_edge_haze / fill_edge_nicks  边缘白雾与发丝缺口回填

任何一步抛异常都回退到该步之前的结果，绝不打断出片。
上层（批量工具 / app.py / 诊断脚本）只调本函数，不再自己拼装。
"""

from typing import Optional

import numpy as np

from creator import unify_config as CFG
from .auto_dress import auto_dress_image
from .clothes_inspect import fix_clothes_issue
from .standard_portrait import fit_to_edges
from ..edge_fill import fill_frame_edges, fill_edge_nicks
from ..complete_missing import stretch_torso
from ..garment_extend import extend_garment_edges


def _seal_bottom_edge(bgra: np.ndarray, max_raise: float = 0.45):
    """把底边「被抬高的一侧」按列补齐，直到铺满画布底边。

    为什么需要：头部倾斜矫正 / 肩线拉平 / 贴边放大之后，人像底边可能变成
    一条斜线（一侧高、一侧低）。此后的镜像补边只会照着相邻像素复制，
    三角形缺口既补不满，也容易把浅色（衬衫、领口）镜像进深色西装，留下
    白色细缝或白块 —— 用户看到的就是「补了衣服，又没补完整」。

    这里的做法不再镜像：对每一列，顺着这一列往下填到画布底边。衣料因此
    在自己的列里自然延续。只填「最下面实心像素离底边不超过 max_raise 倍
    画高」的列 —— 超过这个高度的列说明那里本来就是背景（人像两侧的留白），
    不能拿衣服去盖。

    取色口径：列内最近几行实心像素取中位数，避免单根羽化混色像素被整列
    摊开；若列底是浅色而左右邻域是深色衣料（徽章 / 领章这类浅色岛落在
    深色衣料上，亮色并不向下延续），改用邻域深色衣料填补，避免把徽章亮
    色摊成底块或白缝。

    Returns:
        (处理后的图, 填充列数)
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra, 0
    h, w = bgra.shape[:2]
    alpha = bgra[:, :, 3]
    # 「贴到底」的要求是完全不透明（255），不是「大致实心」：
    # 贴边放大/remap 之后底边常留一行 alpha≈240 的半透明像素，叠白底就是
    # 一条浅色细线，肉眼看到的就是「衣角补得不干净」。用 250 作底线才拦得住。
    solid = alpha >= 250
    if not solid.any():
        return bgra, 0
    limit = int(h * max_raise)
    hit_bottom = solid[h - 1]
    hit_idx = np.flatnonzero(hit_bottom)
    if hit_idx.size == 0:
        return bgra, 0
    filled = 0
    nb_half = 20  # 邻域衣料参考的左右半宽（要盖过一枚徽章的宽度）
    for x in range(w):
        if hit_bottom[x]:
            continue
        # 只补「左右都有已贴底衣料」的凹槽。脸颊/耳朵外侧的肤色 peninsula
        # 一侧没有贴底列，按列向下补会把肤色拉成竖线；真正的底边缺口
        # 两侧都紧挨着贴底衣料，补出来才是同色衣料。
        j = int(np.searchsorted(hit_idx, x))
        if j == 0 or j >= hit_idx.size:
            continue
        if x - int(hit_idx[j - 1]) > nb_half or int(hit_idx[j]) - x > nb_half:
            continue
        col = np.flatnonzero(solid[:, x])
        if col.size == 0:
            continue
        low = int(col[-1])
        if (h - 1 - low) > limit:
            continue      # 这一列本来就是背景，别拿衣服盖上去

        # 列内最近实心行取中位数，去掉单根羽化混色的离群像素。
        # 只能在 alpha>=200 的行里取样：抠图结果把 alpha=0 的 RGB 清零，
        # 整段切片会把透明黑像素算进中位数，补边时就把纯黑摊成竖线。
        col_a = alpha[:, x]
        src = np.flatnonzero(col_a >= 200)
        if src.size == 0:
            src = col
        yc = int(src[-1])
        y0 = max(0, yc - 5)
        y1 = min(yc, low)
        pick = src[(src >= y0) & (src <= y1)]
        if pick.size == 0:
            pick = np.array([yc])
        c_col = np.median(bgra[pick, x, :3].astype(np.float32), axis=0)

        # 邻域衣料参考：左右邻列、同一段低带上的实心像素，取最暗的三成
        # 作为衣料色，避开窗内的浅色徽章本身
        xL, xR = max(0, x - nb_half), min(w, x + nb_half + 1)
        band = slice(max(0, low - 6), low + 1)
        nb_mask = solid[band, xL:xR]
        nb_px = bgra[band, xL:xR, :3][nb_mask]
        color = c_col
        if nb_px.size >= 8:
            nb_f = nb_px.astype(np.float32)
            nb_lum = nb_f.mean(axis=1)
            k = max(4, int(len(nb_f) * 0.30))
            dark_idx = np.argsort(nb_lum)[:k]
            c_nb = np.median(nb_f[dark_idx], axis=0)
            l_col = float(c_col.mean())
            l_nb = float(c_nb.mean())
            # 列底明显比邻域衣料浅、且邻域是深色衣料：浅色是徽章/领章岛，
            # 不向下延续，按邻域衣料色补
            if l_col - l_nb > 50 and l_nb < 90:
                color = c_nb

        bgra[low + 1:, x, :3] = color.astype(np.uint8)
        bgra[low + 1:, x, 3] = 255
        filled += 1
    return bgra, filled


def _bottom_gap_ratio(bgra: np.ndarray) -> float:
    """底边 2 行里「不是完全不透明」的列占比，用来判断底边是否已经铺满。"""
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return 0.0
    alpha = bgra[:, :, 3]
    return float((alpha[-2:] < 250).mean())


def finalize_portrait(
    image: np.ndarray,
    category_hint: int = 0,
    bg_bgr=(255, 255, 255),
    bg_mode: str = "updown_gradient",
    ratio: Optional[float] = None,
    top_margin: Optional[float] = None,
    auto_dress: bool = True,
    detail: Optional[dict] = None,
    shoulder_auto: Optional[bool] = None,
):
    """统一后处理。返回 (处理后的 BGRA, 报告 dict)。

    Args:
        image: 严格合成后的 BGRA 透明人像。
        category_hint: 服装类别提示（1 男装 / 2 女装 / 0 自动）。
        bg_bgr / bg_mode: 成品底色，供衣物审查判断「衣服与背景同色」。
        ratio / top_margin: 换装后的头部规格回拉目标，默认取 CFG。
        auto_dress: 是否允许智能兜底换装的总开关（界面「智能兜底换装」/「不换装」）。
        detail: 传入 dict 时写入 auto_dress 的判定明细。
        shoulder_auto: 肩线自动校正开关；None 表示沿用 CFG.SHOULDER_AUTO_LEVEL。
            显式传入可避免多个请求共用同一个模块级开关而互相串参。

    Returns:
        (bgra, report)。report 字段：
        ``clothes_method`` / ``clothes_reason`` / ``dressed`` /
        ``auto_dress_action`` / ``gap_before`` / ``gap_after`` / ``steps``。
    """
    report = {
        "clothes_method": "none",
        "clothes_reason": "",
        "dressed": False,
        "auto_dress_action": "none",
        "gap_before": -1.0,
        "gap_after": -1.0,
        "steps": [],
        "fill": {},
    }
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return image, report

    out = image
    ratio = float(CFG.FACE_AREA_RATIO if ratio is None else ratio)
    top_margin = float(CFG.TOP_MARGIN if top_margin is None else top_margin)


    # ── 0.5 肩线自动校正（随「头部倾斜矫正」一起生效） ──
    # 不设独立开关：勾了头部倾斜矫正，肩线问题就一并解决。
    # 分档处理（阈值见 creator.unify_config）：
    #   |倾角| < MIN_DEG   → 真人双肩本来就不完全水平，不动
    #   MIN ~ REDRESS_DEG  → 垂直 warp 拉平（底边保持水平、脖子不拉伸、中轴不动）
    #   > REDRESS_DEG      → 判为「肩线极其不平」，几何上救不回来（warp 会把领带
    #                        和领口一起带斜），改用模板换一套衣服，躯干天然对称
    _shoulder_on = (getattr(CFG, "SHOULDER_AUTO_LEVEL", True)
                    if shoulder_auto is None else bool(shoulder_auto))
    if _shoulder_on:
        try:
            from tools.rotation import measure_shoulder_line, level_shoulder_warp
            from creator.face.face_detector import detect_faces
            from ..image_utils import add_background
            _wb = add_background(out, bgr=(255, 255, 255), mode="pure_color")
            _fs = detect_faces(_wb, "yunet")
            _t = 0.0
            _ys = 0.0
            _si: dict = {}
            if _fs:
                _t, _ys, _gap = measure_shoulder_line(out, _fs[0]["rectangle"],
                                                      info=_si)
            _maxdeg = float(getattr(CFG, "SHOULDER_REDRESS_DEG", 6.0))
            _mindeg = float(getattr(CFG, "SHOULDER_AUTO_MIN_DEG", 2.5))
            _can_dress = bool(auto_dress) and not report["dressed"]
            if abs(_t) > _maxdeg and _can_dress:
                from tools.clothes.auto_dress import dress_by_template
                _d: dict = {}
                _redressed = None
                try:
                    _redressed = dress_by_template(out, category_hint, _d)
                except Exception as _exc:  # noqa: BLE001
                    print("[postprocess] 肩线换装跳过：{}".format(_exc))
                if _redressed is not None:
                    out = _redressed
                    report["dressed"] = True
                    report["clothes_method"] = "shoulder_dress"
                    report["clothes_reason"] = _d.get("dress_reason", "")
                    report["clothes_detail"] = _d
                    report["steps"].append("shoulder_redress:{:.1f}".format(_t))
                else:
                    # 换装没成功（衣服库没有能盖住这件身体、或者图里判不出人）：
                    # 退回「按阈值上限拉平」，宁可差一点也不要放任十几度的斜肩。
                    _lim = _maxdeg if _t < 0 else -_maxdeg
                    out = level_shoulder_warp(out, _fs[0]["rectangle"], _lim,
                                              y_shoulder=_ys or None)
                    report["steps"].append("shoulder_limited:{:+.1f}".format(_lim))
            elif abs(_t) > _maxdeg:
                # 不允许换装（没勾自动换装 / 前面已经换过一套）：不做「换衣服」
                # 这件事，按阈值上限拉平就收手。
                _lim = _maxdeg if _t < 0 else -_maxdeg
                out = level_shoulder_warp(out, _fs[0]["rectangle"], _lim,
                                          y_shoulder=_ys or None)
                report["steps"].append("shoulder_limited:{:+.1f}".format(_lim))
            elif _mindeg <= abs(_t) <= _maxdeg and _fs:
                out = level_shoulder_warp(out, _fs[0]["rectangle"], _t,
                                          y_shoulder=_ys or None)
                report["steps"].append("shoulder:{:+.1f}".format(_t))
                _si2: dict = {}
                _t2, _ys2, _ = measure_shoulder_line(out, _fs[0]["rectangle"],
                                                     info=_si2)
                if _mindeg <= abs(_t2) <= _maxdeg:
                    out = level_shoulder_warp(out, _fs[0]["rectangle"], _t2,
                                              y_shoulder=_ys2 or None)
                    report["steps"].append("shoulder2:{:+.1f}".format(_t2))
        except Exception as exc:  # noqa: BLE001
            report["steps"].append("shoulder:error({})".format(exc))
            print("[postprocess] 肩线校正跳过：{}".format(exc))

    # ── 1. 衣物审查 / 换装 ─────────────────────────────────────────
    # 0.5 步已经按肩线换过一套衣服的话，这套衣服是模板里挑出来的、双肩水平，
    # 再走一遍审查只会在它上面叠第二套，直接跳过。
    if getattr(CFG, "CLOTHES_INSPECT", True) and not report["dressed"]:
        try:
            d: dict = {}
            fixed, verdict, d = fix_clothes_issue(
                out, category_hint, bg_bgr, bg_mode,
                ratio=ratio, top_margin=top_margin, detail=d,
            )
            report["clothes_reason"] = verdict.get("reason", "")
            if verdict.get("bad") and fixed is not None:
                out = fixed
                method = d.get("method") or "none"
                report["clothes_method"] = method
                report["dressed"] = method == "dress"
                report["steps"].append("clothes:" + method)
                report["clothes_detail"] = d
            elif verdict.get("bad"):
                report["clothes_method"] = d.get("method") or "none"
        except Exception as exc:  # noqa: BLE001
            report["steps"].append("clothes:error({})".format(exc))
            print("[postprocess] 衣物审查跳过：{}".format(exc))

    # ── 2. 放大贴底 / 左右贴边 ─────────────────────────────────────
    # 换装成功后**不能跳过**这一步：模板输出的人像偏小，必须靠它放大贴边。
    # 但已换过装就不允许二次换装，用 allow_dress=False 关掉服装分支即可。
    # 「智能兜底换装」开关只关**换装分支**（allow_dress）：人像偏小放大、悬空贴底
    # 这些纯几何处理关掉开关也必须照跑 —— 否则规范合成本身会把人像缩离边线，
    # 开关一关就没人把它拉回来，成品两侧留宽背景（原片本来是贴边的）。
    try:
        d2 = detail if detail is not None else {}
        out2 = auto_dress_image(
            out, category_hint, enabled=True,
            allow_dress=auto_dress and not report["dressed"],
            fill_edges=False, detail=d2,
        )
        if out2 is not None:
            out = out2
        report["auto_dress_action"] = d2.get("action", "none")
        report["gap_before"] = d2.get("gap_before", -1.0)
        report["gap_after"] = d2.get("gap_after", -1.0)
        report["steps"].append("autodress:" + str(report["auto_dress_action"]))
    except Exception as exc:  # noqa: BLE001
        report["steps"].append("autodress:error({})".format(exc))
        print("[postprocess] 放大贴底跳过：{}".format(exc))

    # ── 3. 左右贴边收口（整体只此一次） ─────────────────────────────
    try:
        fitted = fit_to_edges(out)
        if fitted is not None:
            out = fitted
            report["steps"].append("fit")
    except Exception as exc:  # noqa: BLE001
        report["steps"].append("fit:error({})".format(exc))

    # ── 4. 躯干横向满幅（换装/合成后左右留背景竖条） ─────────────────
    # fit_to_edges 是等比放大、上限 1.08~1.15，肩窄 / 远拍时直接拒收，于是
    # 两侧留下背景竖条。stretch_torso 同样是等比（绕头顶 + 人像中轴），
    # 头顶位置一点不动，所以能拉到满幅而不会把头撑大。
    if getattr(CFG, "TORSO_STRETCH", True):
        try:
            out = stretch_torso(out, report["fill"])
            if report["fill"].get("torso_stretch"):
                report["steps"].append("torso_fit")
        except Exception as exc:  # noqa: BLE001
            report["steps"].append("torso:error({})".format(exc))
            print("[postprocess] 躯干贴边跳过：{}".format(exc))

    # ── 5. 衣物边缘镜像铺满（等比放大不敢放的那部分留白） ───────────────
    # 必须在「微缝延展」之前：fill_frame_edges 会把画幅边缘的**背景色**整
    # 列复制出去当成"补缝"（底部那几行就变成大片浅蓝），镜像再取到那块，
    # 铺出来就是浅蓝方块。先铺衣物，最后才补 1~3px 微缝。
    if getattr(CFG, "GARMENT_EXTEND", True):
        try:
            d3: dict = {}
            widened = extend_garment_edges(out, d3)
            if widened is not None and d3.get("rows"):
                out = widened
                report["steps"].append("garment_fill")
                report["garment_fill"] = d3
        except Exception as exc:  # noqa: BLE001
            report["steps"].append("garment:error({})".format(exc))
            print("[postprocess] 衣物铺满跳过：{}".format(exc))

    # ── 6. 微缝延展（收尾，只补 1~3px 的缝） ──────────────────────────
    try:
        out = fill_frame_edges(out)
        report["steps"].append("fill")
    except Exception as exc:  # noqa: BLE001
        report["steps"].append("fill:error({})".format(exc))

    # ── 7. 边缘发丝缺口回填 ────────────────────────────────────────
    # 贴边放大/躯干满幅把边缘列重采样后，发丝间的透明缝会在画布左右边变成
    # 白缺口（头发轮廓被咬掉一小块）。只回填边缘列里上下夹实的透明段。
    # 先清贴身白雾/孤立碎块（换装与合成残留的半透明雾会挡住断缝判断），
    # 再回填断缝。
    try:
        from ..alpha_clean import clear_edge_haze
        out = clear_edge_haze(out)
    except Exception as exc:  # noqa: BLE001
        report["steps"].append("haze:error({})".format(exc))
        print("[postprocess] 白雾清理跳过：{}".format(exc))
    try:
        out = fill_edge_nicks(out)
    except Exception as exc:  # noqa: BLE001
        report["steps"].append("nicks:error({})".format(exc))
        print("[postprocess] 边缘缺口回填跳过：{}".format(exc))


    # ── 8. 底边补平（抬斜的一侧按列补齐，避免半截缺口/白缝） ─────────
    # 前面的肩线拉平、贴边放大都可能把底边变成斜线。补边只做 1~3px 微缝，
    # 三角形缺口会剩下半截，且镜像容易把浅色衬衫铺进深色西服，留下白线。
    # 这一步按列把自己的衣料延伸到画布底边：颜色必然正确，且一定补满。
    try:
        gap_before = _bottom_gap_ratio(out)
        out, filled_cols = _seal_bottom_edge(out)
        gap_after = _bottom_gap_ratio(out)
        report["bottom_seal"] = {
            "gap_before": round(gap_before, 4),
            "gap_after": round(gap_after, 4),
            "cols": int(filled_cols),
        }
        if filled_cols:
            report["steps"].append("bottom_seal:{}".format(filled_cols))
            print("[postprocess] 底边补平：{:.1%} -> {:.1%}，补 {} 列".format(
                gap_before, gap_after, filled_cols))
    except Exception as exc:  # noqa: BLE001
        report["steps"].append("bottom_seal:error({})".format(exc))
        print("[postprocess] 底边补平跳过：{}".format(exc))

    return out, report

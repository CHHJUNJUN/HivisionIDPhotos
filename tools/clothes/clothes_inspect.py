#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""衣物审查 + 智能兜底换装触发判定。

背景：
    翻拍/现拍证件照里，白衬衫、浅色上衣在渐变白底（底部纯白）上会与背景
    「融」成一片 —— 抠图 alpha 完全正常，但成品里只看得到头和脖子，用户
    直观感受就是「衣服没了 / 只剩个头」。此外还有单侧衣服被抠掉、左右衣物
    颜色极端不一致（拼贴、拼接素材）、头部倾斜矫正后双肩不平衡、贴边后
    两侧底部仍有大片留白等情形。

做法：
    1. 在【加背景之前】对 BGRA 成品做审查（此时 alpha 干净、可区分前景）：
       - 衣物区取 y ∈ [0.60h, 0.95h]（脸在 0.1~0.5h，这里基本只有衣服）；
       - 按实际背景模式生成逐行底色，统计「前景像素与同行背景色接近」的比例；
       - 命中：衣物区前景过少（缺失）、与背景同色（消失，白衬衫除外）、
         左右色差过大（奇怪）、双肩不平衡、两侧没贴边。
    2. 命中时按「深色优先」逐件试穿服装模板（默认顺序 id=1 多为白衬衫，
       越换越看不出），并**在换装后重新审查**，只有异常真的消失才采用。
    3. 全失败则原样返回，交给原有几何贴底处理。

注意：渐变底色由用户选择的颜色线性过渡到白色，衣物区位于下半幅、底色
已接近纯白，所以判据必须按行取背景色，不能只用一个固定值。
白衬衫保护：前景亮度 > 200 的「白衬衫」在浅底上颜色接近属正常现象，
禁用 near_bg 判据（衣服还在就不换），只有前景真的过少/底宽不足才判缺失。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from creator import unify_config as CFG
from .processor import change_clothes
from .clothes_layers import CLOTHES_COUNTS
from .auto_dress import _preferred_categories
from .dress_quality import assess_dress
from .standard_portrait import finalize_geometry

# 目的：衣物与背景同色时优先换深色西装，避免默认 id=1 又是白衬衫。
_DARK_FIRST: Dict[int, list] = {
    # 深色西装排在前面：先试最稳的正装，浅色/无领带的往后放
    # 1~10 西装（1~5 带领带、6~10 不带领带），11~20 衬衣（11~15 带领带、16~20 不带领带）
    1: [1, 3, 2, 4, 5, 6, 8, 9, 7, 10, 11, 13, 12, 14, 15, 18, 19, 16, 17, 20],
    2: [1, 4, 2, 3, 5, 6, 9, 7, 8, 10, 11, 13, 12, 14, 15, 18, 19, 16, 17, 20],
}

_Y0, _Y1 = 0.60, 0.95
_SIDE_Y0, _SIDE_Y1 = 0.60, 0.85   # 左右留白采样带（避开肩线下方的悬空区）
_COLOR_Y = 0.70                   # 左右衣色对比采样行（避开头发/背景）
_NEAR_TOL = 35.0      # 与背景色的平均通道差小于此值视为「融进背景」（降低阈值以捕获更多相似情况）
# 立即收手，不必把 40 件全试一遍 —— 注意这不是「次数限制」，而是这张图
# 根本没有可换装的目标，继续试只会重复同一个错误。按「连续失败 N 件」
# 或「试穿件数上限」截断会让本可处理的图漏处理；只有命中
# _FATAL_KEYWORDS 才提前停，其它失败一律继续试下一件，直到 20+20 件全部试完。
_FATAL_KEYWORDS = ("未检测到脖子", "人脸识别失败", "未检测到人脸", "检测到多个人脸")

# 「换装受几何限制」类报错：换哪一件编号都是同一句，继续试只是白等。
# 实测一张深色高领制服照会把 40 件全试一遍（约 15 秒/张），整批几十张
# 就是几分钟的无谓等待，日志也被 40 行「不通过」刷满。
_STRUCTURAL_PATTERNS = (
    "服装领口超过可见皮肤范围",
    "服装结构与当前人物比例不匹配",
)
_REPEAT_STOP = 3          # 同一句结构性报错连续出现几次就收手
_repeat_state = {"msg": "", "count": 0}


def _is_structural_fail(msg: str) -> bool:
    return any(p in msg for p in _STRUCTURAL_PATTERNS)


def _repeat_streak(msg: str) -> int:
    """累计同一句报错的连续次数（跨图片重置：换了图不该沿用上一张的计数）。"""
    if _repeat_state.get("msg") == msg:
        _repeat_state["count"] += 1
    else:
        _repeat_state["msg"] = msg
        _repeat_state["count"] = 1
    return _repeat_state["count"]


def _bg_rows(bg_bgr, height: int, mode: str) -> np.ndarray:
    """生成逐行背景色 (height, 3)，BGR 顺序，与 BGRA 图像一致。"""
    start = np.asarray(bg_bgr if bg_bgr is not None else (255, 255, 255), dtype=float)
    if mode == "pure_color":
        return np.tile(start, (height, 1))
    # updown / center 渐变都以白色收尾，衣物区在下半幅，线性近似足够
    t = np.linspace(0.0, 1.0, height)[:, None]
    return t * 255.0 + (1.0 - t) * start[None, :]


def inspect_clothes(
    image: np.ndarray,
    bg_bgr=(255, 255, 255),
    bg_mode: str = "updown_gradient",
    detail: Optional[dict] = None,
) -> dict:
    """审查成品 BGRA 的衣物状况，返回判定字典（不修改图像）。

    返回字段：bad / reason / clothes_fg / near_bg / lr_diff。
    图像格式不符时返回 bad=False，绝不阻断主流程。
    """
    info = dict(bad=False, reason="", clothes_fg=-1.0, near_bg=-1.0, lr_diff=-1.0,
                side_gap_l=-1.0, side_gap_r=-1.0, side_gap_total=-1.0,
                missing_clothes=False)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return info
    h, w = image.shape[:2]
    alpha = image[:, :, 3]
    y0, y1 = int(h * _Y0), int(h * _Y1)
    if y1 <= y0:
        return info

    reg = image[y0:y1]
    m = reg[:, :, 3] > 128
    fg = float(m.mean())
    info["clothes_fg"] = round(fg, 3)

    # 全图无前景（全透明/空图）→ 不判异常，交由上层几何处理
    if not (alpha > 128).any():
        return info

    # 两侧留白：衣区每一行左右边缘到前景的距离（占画幅宽），取中位数。
    # 只统计有前景的行；完全空行跳过（那是底部悬空，由 auto_dress 处理）。
    lefts, rights = [], []
    for yy in range(int(h * _SIDE_Y0), int(h * _SIDE_Y1)):
        seg = np.flatnonzero(alpha[yy] > 128)
        if seg.size == 0:
            continue
        lefts.append(seg[0] / float(w))
        rights.append((w - 1 - seg[-1]) / float(w))
    if lefts:
        gl = float(np.median(lefts))
        gr = float(np.median(rights))
        info["side_gap_l"] = round(gl, 3)
        info["side_gap_r"] = round(gr, 3)
        info["side_gap_total"] = round(gl + gr, 3)

    # 悬空前置判定：人像底边还没贴到画布底（底部有大片空白）时，衣物区
    # y∈[0.60h,0.95h] 必然有大半是透明区 —— 这是「人像偏小/悬空」，不是
    # 「衣服被抠掉」。这类图若判成衣物缺失去补躯干，成品反而更糟。
    # 这里直接判为「无问题」，
    # 交给 auto_dress 的放大贴底处理。贴底之后再审查一次（见 auto_dress
    # 的 _dress_if_needed）：那时底部已贴满，此时判「衣服不完整/没贴边」
    # 才是准的。
    fg_rows = np.flatnonzero((alpha > 128).any(axis=1))
    bottom_gap = (h - 1 - int(fg_rows[-1])) / float(h) if fg_rows.size else 1.0
    info["bottom_gap"] = round(bottom_gap, 3)
    floating = bottom_gap > 0.03

    bg = _bg_rows(bg_bgr, h, bg_mode)[y0:y1][:, None, :]   # (rows,1,3)
    px = reg[:, :, :3].astype(float)
    diff = np.abs(px - bg).mean(axis=2)                    # (rows,w)
    if m.sum() > 0:
        near = float((diff[m] < _NEAR_TOL).mean())
        info["near_bg"] = round(near, 3)
    else:
        near = 1.0

    # 左右衣物颜色差：取 _COLOR_Y 行，避免被头发/背景干扰
    y = min(h - 1, int(h * _COLOR_Y))
    lm = alpha[y, : w // 2] > 128
    rm = alpha[y, w // 2:] > 128
    if lm.sum() and rm.sum():
        lc = image[y, : w // 2, :3][lm].mean(axis=0)
        rc = image[y, w // 2:, :3][rm].mean(axis=0)
        lr = float(np.abs(lc - rc).mean())
        info["lr_diff"] = round(lr, 1)
    else:
        lr = 0.0

    # 双肩不平衡：衣物区左右半区的底边高度差（占画布高）。头部倾斜矫正后
    # 双肩特别不平衡、或换装/贴边后左右没贴齐时，这个值会明显偏大。
    # 正常图左右底边差 < 画布高 5%。
    left_rows = [yy for yy in range(y0, y1) if (alpha[yy, : w // 2] > 128).any()]
    right_rows = [yy for yy in range(y0, y1) if (alpha[yy, w // 2:] > 128).any()]
    if left_rows and right_rows:
        info["shoulder_diff"] = round(
            abs(int(left_rows[-1]) - int(right_rows[-1])) / float(h), 3)
    else:
        info["shoulder_diff"] = -1.0

    # 底宽 / 头宽：底部 20% 区域最宽行 ÷ 头部（上 40%）最宽行。
    # 正常证件照底部是胸口/肩膀，宽度 1.4~2.1 倍头宽；只有脖子（衣服几乎
    # 全被抠掉）时底宽会接近头宽，比值掉到 0.3~0.8，据此判「缺衣服」。
    # 该指标不受「人像悬空」影响（都在人像内部测），所以不做 floating 豁免。
    head_w = 1
    fg_rows_all = np.flatnonzero((alpha > 128).any(axis=1))
    bw_ratio = -1.0
    if fg_rows_all.size:
        p_top, p_bot = int(fg_rows_all[0]), int(fg_rows_all[-1])
        p_h = max(1, p_bot - p_top + 1)
        for yy in range(p_top, p_top + int(p_h * 0.40), 2):
            seg = np.flatnonzero(alpha[yy] > 128)
            if seg.size:
                head_w = max(head_w, int(seg[-1]) - int(seg[0]) + 1)
        bottom_w = 1
        for yy in range(max(p_top, p_bot - int(p_h * 0.20)), p_bot + 1, 2):
            seg = np.flatnonzero(alpha[yy] > 128)
            if seg.size:
                bottom_w = max(bottom_w, int(seg[-1]) - int(seg[0]) + 1)
        bw_ratio = bottom_w / float(head_w)
        info["bottom_width_ratio"] = round(bw_ratio, 2)
    min_bw = float(getattr(CFG, "CLOTHES_BOTTOM_WIDTH_MIN", 1.20))

    min_fg = float(getattr(CFG, "CLOTHES_INSPECT_MIN_FG", 0.18))
    near_th = float(getattr(CFG, "CLOTHES_INSPECT_NEAR_BG", 0.60))  # 前景接近背景比例超此值触发
    lr_th = float(getattr(CFG, "CLOTHES_INSPECT_LR_DIFF", 120.0))

    # 额外检测：白衬衫保护 + 诊断指标。
    # 白衬衫（前景亮度 > 200）在浅色背景上「颜色接近」是正常现象 ——
    # 衣服还在，只是颜色与底色接近，不代表被抠掉；白衬衫直接禁用 near_bg
    # 判据，只有前景真的过少（fg < min_fg）或底宽不足（bw_ratio）才判缺失。
    is_white_shirt = False
    if m.sum() > 0:
        fg_pixels = px[m]
        fg_brightness = float(fg_pixels.mean())
        bg_brightness = float(bg.mean())
        info["fg_brightness"] = round(fg_brightness, 1)
        info["bg_brightness"] = round(bg_brightness, 1)
        is_white_shirt = fg_brightness > 200
        info["is_white_shirt"] = bool(is_white_shirt)
        if is_white_shirt:
            near_th = 1.01  # 白衬衫：near_bg 判据禁用（衣服没被抠掉就不换）
        avg_diff = float(diff[m].mean())
        info["avg_color_diff"] = round(avg_diff, 1)

    # 阈值 0.18 两边都有余量。换装失败（无脖子/领口
    # 不适配/质量门控不过）时 fix_clothes_issue 会自动回退原样，不会硬塞。
    if fg < min_fg:
        info.update(
            bad=True,
            missing_clothes=True,
            reason="衣物区域前景过少（{:.2f}<{:.2f}），疑似衣服被抠掉/截断或原图衣着过少".format(
                fg, min_fg
            ),
        )
    elif 0 < bw_ratio < min_bw:
        info.update(
            bad=True,
            missing_clothes=True,
            reason="底部没有肩宽衣物（底宽仅 {:.2f} 倍头宽 < {:.2f}），疑似只剩脖子".format(
                bw_ratio, min_bw
            ),
        )
    elif near > near_th and not floating and not is_white_shirt:
        info.update(bad=True, reason="衣物与背景同色，成品看不出衣服")
    elif lr > lr_th and not floating:
        info.update(bad=True, reason="左右衣物颜色差异异常")
    elif (info["shoulder_diff"] > 0.08
          and not floating):
        # 双肩特别不平衡：左右衣物底边高度差超过画布高 8%（头部倾斜矫正后
        # 尤其明显），几何贴边救不回轮廓，换装兜底用水平双肩的模板填满。
        info.update(
            bad=True,
            reason="双肩不平衡（左右底边差 {:.1%}），换装兜底拉平".format(
                info["shoulder_diff"]),
        )
    elif (info["side_gap_total"] > 0
          and info["side_gap_total"] >= float(getattr(CFG, "SIDE_GAP_MAX_TOTAL", 0.30))
          and info["side_gap_l"] >= float(getattr(CFG, "SIDE_GAP_MIN_EACH", 0.12))
          and info["side_gap_r"] >= float(getattr(CFG, "SIDE_GAP_MIN_EACH", 0.12))
          and not floating):
        # 两侧没贴边：人像过宽/过窄、或头部大小位置调整后衣服两侧没贴齐。
        # 不再要求「衣物指标处在灰度区」——两侧大片留白本身就是问题，
        # 换装模板天然满幅，能把两侧填满；换完复查 bad 消失才采用。
        info.update(
            bad=True,
            reason="两侧未贴边（左{:.2f}/右{:.2f}），换装兜底填满".format(
                info["side_gap_l"], info["side_gap_r"]),
        )
    if detail is not None:
        detail.update(info)
    return info


def dress_for_clothes_issue(
    image: np.ndarray,
    category_hint: int = 0,
    bg_bgr=(255, 255, 255),
    bg_mode: str = "updown_gradient",
    detail: Optional[dict] = None,
    prefer_shirt: bool = False,
) -> Optional[Tuple[np.ndarray, int, int]]:
    """衣物审查命中时按深色优先试穿；换装后重新审查，异常消失才采用。

    Args:
        prefer_shirt: 「衣服被整片抠掉」时为 True —— 这类图只剩头/脖子，
            先试衬衣（男/女装 11~20），衬衣全部不通过再回落到西装；
            不要一上来就用西装把原片补出整身正装。

    Returns: (换装后的 BGRA, category, clothes_id) 或 None（全部失败）。
    """
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return None
    ordered, _ = _preferred_categories(image, category_hint)
    # 默认不限件数（0）：按件数截断会因配额耗尽漏掉「试到 11 号衣服才成功」
    # 的图。两个配置开关：0=不限，>0 按该件数封顶。
    max_try = int(getattr(CFG, "CLOTHES_INSPECT_MAX_TRY", 0))
    max_attempts = int(getattr(CFG, "CLOTHES_INSPECT_MAX_ATTEMPTS", 0))
    tried = 0
    attempts = 0
    total = sum(CLOTHES_COUNTS.get(c, 0) for c in ordered)
    shirt_from = int(getattr(CFG, "CLOTHES_SHIRT_FROM", 11))
    if prefer_shirt:
        print("[clothes-inspect] 衣物整片缺失，优先试衬衣（{} 号起）".format(shirt_from))
        if detail is not None:
            detail["prefer_shirt"] = True
    for cat in ordered:
        ids = [i for i in _DARK_FIRST.get(cat, []) if i <= CLOTHES_COUNTS.get(cat, 0)]
        if prefer_shirt:
            # 衬衣在前、西装在后：这类图本来就没有身体，先用衬衣试，
            # 衬衣确实都不合身时才回落到西装，避免一上来就补成整身正装。
            ids = [i for i in ids if i >= shirt_from] + [i for i in ids if i < shirt_from]
        for cid in ids:
            if (0 < max_attempts <= attempts) or (0 < max_try <= tried):
                if detail is not None:
                    detail.update(dress_ok=False, tried=tried, attempts=attempts,
                                  reason="试穿件数已达上限")
                return None
            attempts += 1
            print("[clothes-inspect] 试穿 {}/{} 分类{} 编号{}".format(
                attempts, total, cat, cid))
            try:
                out = change_clothes(image, cat, cid, "yunet", "selfieMulticlass")
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                print("[clothes-inspect] 分类{} 编号{} 不通过：{}".format(cat, cid, msg))
                # 只有「这张图本身没有换装目标」才提前收手 —— 这不是次数限制。
                # 按「连续失败 N 件」截断会漏掉「试到后面某件衣服才成功」
                # 的情况，所以其它失败一律继续试下一件。
                if any(k in msg for k in _FATAL_KEYWORDS):
                    if detail is not None:
                        detail.update(dress_ok=False, tried=tried, attempts=attempts,
                                      reason="该图不具备换装条件（{}）".format(msg))
                    return None
                # 结构性失败（领口/比例这类跟衣服编号无关的几何限制）：
                # 换个编号结果完全一样，40 件全试一遍只是白等几十秒。同一句
                # 报错连续出现 _REPEAT_STOP 次就收手，并把原因带回去写日志。
                if _is_structural_fail(msg):
                    repeat = _repeat_streak(msg)
                    if repeat >= _REPEAT_STOP:
                        if detail is not None:
                            detail.update(
                                dress_ok=False, tried=tried, attempts=attempts,
                                reason="换装受几何限制（{}），已停止继续试穿".format(msg),
                                structural_fail=msg)
                        print("[clothes-inspect] 同一几何原因连续 {} 次，停止试穿".format(
                            repeat))
                        return None
                continue
            if out is None or out.shape != image.shape:
                continue
            tried += 1
            v2 = inspect_clothes(out, bg_bgr, bg_mode)
            print("[clothes-inspect] 分类{} 编号{} 换装后 near_bg={} fg={} lr={}".format(
                cat, cid, v2["near_bg"], v2["clothes_fg"], v2["lr_diff"]))
            if v2["bad"]:
                continue
            # 质量门控仍按件淘汰：异常虽"消除"但旧衣残留/硬接缝/底部白边
            # 这些硬伤会让成品比不换装更难看，所以这件不采用。但不再因为
            # 连续两件不达标就放弃 —— 继续试后面的衣服，换完为止。
            q = assess_dress(image, out)
            print("[clothes-inspect] 质量门控：ok={} {} {}".format(
                q["ok"], q["issues"], q["metrics"]))
            if not q["ok"]:
                if detail is not None:
                    detail.setdefault("rejected_dress", []).append(
                        (cat, cid, q["issues"]))
                continue
            # 微缝补边交给统一后处理入口（所有几何做完后只做一次），
            # 这里提前补会被后续放大/贴边覆盖，纯属重复劳动。
            if detail is not None:
                detail.update(dress_ok=True, tried=tried, attempts=attempts,
                              category=cat, clothes_id=cid, after=v2,
                              quality=q["metrics"])
            return out, cat, cid
    if detail is not None:
        detail.update(dress_ok=False, tried=tried, attempts=attempts,
                      reason="所有候选服装均未消除异常")
    return None


def fix_clothes_issue(
    image: np.ndarray,
    category_hint: int = 0,
    bg_bgr=(255, 255, 255),
    bg_mode: str = "updown_gradient",
    ratio: float = 0.20,
    top_margin: float = 0.10,
    detail: Optional[dict] = None,
) -> Tuple[Optional[np.ndarray], dict, dict]:
    """衣物异常统一处理入口：审查 -> 换装 -> 几何回拉。

    优化说明：
        - 减少重复的 inspect_clothes 调用（性能优化）
        - 只在必要时重新检查（几何变换后）

    Returns:
        (out, verdict, detail)。out 为 None 表示未命中或未处理成功。
        换装成功且复查通过时，把换装后的人像按 ratio / top_margin 回拉头部
        大小与位置，保证与未经处理的正常照片同批一致（change_clothes 内部
        会缩放人像，尺寸与位置会漂）。原「标准躯干合成」兜底已随补身体
        功能移除，换装失败就保留原衣，交上层做几何贴边。
    """
    if detail is None:
        detail = {}
    verdict = inspect_clothes(image, bg_bgr, bg_mode)
    detail["verdict"] = verdict
    if not verdict["bad"]:
        return None, verdict, detail

    d: dict = {}
    # 只剩头/脖子（衣服被整片抠掉）时先试衬衣：套西装等于把原片补成一整套
    # 正装，和「原图就没有身体」的事实对不上。
    fixed = dress_for_clothes_issue(
        image, category_hint, bg_bgr, bg_mode, detail=d,
        prefer_shirt=bool(verdict.get("missing_clothes")),
    )
    if fixed is not None:
        out, cat, cid = fixed
        # 几何回拉（改变人像大小/位置）
        out = finalize_geometry(out, ratio=ratio, top_margin=top_margin)

        # 几何变换后复查（必要检查，防止换装衣服被裁掉/变形）
        v2 = inspect_clothes(out, bg_bgr, bg_mode)
        if v2.get("bad", False):
            detail.update(dress_rejected=True, dress_after_finalize=v2)
            # 不用这个歪曲结果。按用户约定「还不如不换装」直接放弃，
            # 让上层做正常处理（保留原衣 + 放大贴底），绝不把变形/缺衣
            # 的结果硬塞给用户。
            detail.update(method="rejected", reason=verdict["reason"],
                          dress_detail=d)
            return None, verdict, detail

        # 贴边收口交给统一后处理入口（finalize_portrait）：那里会先做
        # 等比放大贴底、再左右贴边、最后补缝，顺序固定且每步只做一次。
        # 不在这里调 fit_to_edges：换装模板输出偏小时会被上限拒收，
        # 上层又误以为「已贴边」而跳过放大 —— 底部悬空 + 左右空白条
        detail.update(method="dress", category=cat, clothes_id=cid,
                      reason=verdict["reason"], dress_detail=d)
        return out, verdict, detail

    # 换装失败（多为只有头 / 没脖子 / 领口皮肤不足）：直接返回 None 让上层做
    # 正常处理（保留原衣 + 放大贴底）。
    detail.update(method="none", reason=verdict["reason"],
                  dress_fail=d.get("reason"))
    return None, verdict, detail

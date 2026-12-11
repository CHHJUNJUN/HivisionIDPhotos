#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
智能兜底换装 — HivisionIDPhotos

几何贴底（等比放大 / 下移贴底）照常执行；衣物审查发现衣服出问题
（被抠掉 / 不完整 / 两侧底部没贴边 / 双肩不平衡等）才兜底换装。
衣物齐全（含白衬衫在浅底上）则原样保留，绝不破坏原人像。

触发流程：
    1. 人像偏小 → 等比放大贴底（几何处理，不换装）
    2. 底部悬空较大时先做一轮前置审查：衣物齐全只做贴底，不白试 40 件
    3. 贴底后统一智能审查：bad 判定命中才逐件试穿 change_clothes
    4. 换装结果过质量门控（旧衣残留 / 硬接缝 / 底部白边），不合格保留贴底

全程每级都留有兜底，任何异常都不会破坏原人像。
"""
from typing import List, Optional, Tuple

import cv2
import numpy as np

from creator import unify_config as CFG
from .processor import change_clothes
from .clothes_layers import CLOTHES_COUNTS
from ..edge_fill import fill_frame_edges
from ..rgba_resize import resize_rgba

_FACE_DETECT_MODEL = "yunet"
_PARSING_MODEL = "selfieMulticlass"

# 二级兜底允许的最大下移量（占画布高），超过则说明人像实在太短，
# 强行下移会让头顶留白夸张，此时宁可不做。
_SHIFT_MAX_RATIO = 0.15


def gap_ratio(image: np.ndarray) -> float:
    """返回人像底边距画布底的比例；非透明图或无前景时返回 -1。"""
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return -1.0
    alpha = image[:, :, 3]
    rows = np.flatnonzero((alpha > CFG.ALPHA_THRESH).any(axis=1))
    if rows.size == 0:
        return -1.0
    height = image.shape[0]
    return (height - 1 - int(rows[-1])) / float(height)


def _preferred_categories(image: np.ndarray, category_hint: int) -> Tuple[List[int], str]:
    """决定服装分类的尝试顺序。

    全部试完，避免「本可处理但配额耗尽」的图漏处理。只有男装(1)、女装(2)两类，
    判不准性别时先男后女，另一类随后兜底。
    """
    if category_hint in CLOTHES_COUNTS:
        order = [category_hint, 1, 2]
        reason = "用户指定分类 {}".format(category_hint)
    else:
        guess, score = 0, 0.0
        if CFG.AUTO_DRESS_GENDER_ENABLED:
            try:
                from tools.gender.detector import classify

                guess, score = classify(image)
            except Exception as exc:  # noqa: BLE001
                print("[auto-dress] 性别判定失败，退回先男后女：{}".format(exc))
                guess = 0
        if guess == 2:
            order = [2, 1]
            reason = "性别判定为女装（置信度 {:.2f}）".format(score)
        elif guess == 1:
            order = [1, 2]
            reason = "性别判定为男装（置信度 {:.2f}）".format(score)
        else:
            order = [1, 2]
            reason = "性别未知，先男后女"

    seen: set = set()
    ordered: List[int] = []
    for cat in order:
        if cat in CLOTHES_COUNTS and cat not in seen:
            seen.add(cat)
            ordered.append(cat)
    return ordered, reason


def _shift_down_to_bottom(image: np.ndarray) -> np.ndarray:
    """整幅人像向下平移贴底（不缩放、不拉伸）。"""
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return image
    height = image.shape[0]
    alpha = image[:, :, 3]
    rows = np.flatnonzero((alpha > CFG.ALPHA_THRESH).any(axis=1))
    if rows.size == 0:
        return image
    gap_px = height - 1 - int(rows[-1])
    if gap_px <= 0:
        return image
    shift = min(gap_px, int(round(_SHIFT_MAX_RATIO * height)))
    if shift <= 0:
        return image
    canvas = np.zeros_like(image)
    canvas[shift:] = image[: height - shift]
    return canvas


def _content_rows(image: np.ndarray):
    """返回前景行范围 (top, bottom, 高度, 画布高)；无前景返回 None。"""
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return None
    alpha = image[:, :, 3]
    rows = np.flatnonzero((alpha > CFG.ALPHA_THRESH).any(axis=1))
    if rows.size == 0:
        return None
    return int(rows[0]), int(rows[-1]), int(rows[-1] - rows[0] + 1), image.shape[0]


def _resize_keep_bottom(image: np.ndarray, scale: float) -> Optional[np.ndarray]:
    """等比缩放并保持"人像底边-画布底"的对齐关系，画布尺寸不变。

    scale>1 时顶部溢出部分被裁掉，因此调用方必须先保证顶部有足够留白；
    这里再用 min_top_margin 兜底，超出就放弃（返回 None）。
    """
    info = _content_rows(image)
    if info is None:
        return None
    top, bottom, content_h, height = info
    width = image.shape[1]

    # 缩放后内容高度不能压到顶部留白线以下
    max_content = height * (1.0 - CFG.PORTRAIT_MIN_TOP_MARGIN)
    if content_h * scale > max_content:
        scale = max_content / float(content_h)
    if abs(scale - 1.0) < 0.005:
        return None

    new_w = max(width, int(round(width * scale)))
    new_h = max(height, int(round(height * scale)))
    # 预乘 alpha：直接对 BGRA 缩放会把透明区的深色衣服混进边缘，合成后
    # 在肩侧留下黑雾（见 tools/rgba_resize.py）
    scaled = resize_rgba(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 人像底边在缩放图中的位置
    scaled_bottom = int(round(bottom * scale))
    offset = (height - 1) - scaled_bottom          # 画布中的纵向偏移
    left_off = max(0, (new_w - width) // 2)
    canvas = np.zeros_like(image)
    src_x0 = left_off
    src_x1 = left_off + width
    if offset >= 0:
        visible = min(new_h, height - offset)
        if visible <= 0:
            return None
        canvas[offset:offset + visible] = scaled[:visible, src_x0:src_x1]
    else:
        crop_top = -offset
        if crop_top + height > new_h:
            return None
        canvas = scaled[crop_top:crop_top + height, src_x0:src_x1].copy()
    if canvas.shape[0] != height or canvas.shape[1] != width:
        return None
    return canvas


def _scale_fill_bottom(image: np.ndarray) -> Optional[np.ndarray]:
    """等比放大到底边贴底（整体缩放，不产生局部形变）。

    需要倍率 = 1/(1-gap)（底边缺口 gap 占画布高的比例）；实际取它与
    CFG.PORTRAIT_GROW_MAX 的较小值，避免人像被撑得过大。
    """
    info = _content_rows(image)
    if info is None:
        return None
    _, bottom, content_h, height = info
    gap = (height - 1 - bottom) / float(height)
    if gap <= 0:
        return None
    wanted = 1.0 / max(1e-6, 1.0 - gap) - 1.0
    return _resize_keep_bottom(image, 1.0 + min(wanted, CFG.PORTRAIT_GROW_MAX))


def _grow_portrait(image: np.ndarray) -> Optional[np.ndarray]:
    """人像整体偏小时等比放大到目标高度（贴底、不裁头顶）。"""
    info = _content_rows(image)
    if info is None:
        return None
    _, _, content_h, height = info
    ratio = content_h / float(height)
    if ratio >= CFG.PORTRAIT_MIN_HEIGHT:
        return None
    target = CFG.PORTRAIT_TARGET_HEIGHT
    scale = min(target / ratio, 1.0 + CFG.PORTRAIT_GROW_MAX)
    scaled = _resize_keep_bottom(image, scale)
    if scaled is None:
        return None
    after = _content_rows(scaled)
    if after is None or after[2] / float(height) <= ratio + 0.01:
        return None
    return scaled


def _attach_bottom(image: np.ndarray, detail: Optional[dict] = None) -> np.ndarray:
    """把底部空白彻底补掉：先等比放大（补大头脸），再整体下移，最后再放大。

    处理规则：
      * 剩余空白 1px 以上即处理；
      * 放大量由顶部留白动态决定，人物偏小时可放到 35%。
    """
    height = image.shape[0]
    tolerance = CFG.BOTTOM_ATTACH_PX / float(height)
    result = image

    for _ in range(3):
        gap = gap_ratio(result)
        if gap <= tolerance:
            break

        scaled = _scale_fill_bottom(result) if CFG.PORTRAIT_GROW_ENABLED else None
        if scaled is not None and gap_ratio(scaled) < gap - 1e-6:
            result = scaled
            gap = gap_ratio(result)
            if detail is not None:
                detail["scaled"] = float(round(gap, 4))
            if gap <= tolerance:
                break

        shifted = _shift_down_to_bottom(result)
        if shifted is not None and gap_ratio(shifted) < gap - 1e-6:
            result = shifted
            gap = gap_ratio(result)
            if detail is not None:
                detail["shifted"] = float(round(gap, 4))
            continue
        break

    return result


# 命中这些错误说明「这张图根本没有换装目标」（没脖子 / 没人脸），继续把
# 30 多件衣服全试一遍只是白跑，直接跳出换装流程走几何贴底兜底。
_FATAL_KEYWORDS = ("未检测到脖子", "人脸识别失败", "未检测到人脸", "检测到多个人脸")


def _try_dress(
    image: np.ndarray,
    ordered: List[int],
) -> Optional[Tuple[np.ndarray, int, int]]:
    """按顺序逐件试穿，返回第一件通过的结果；全失败返回 None。

    委托给 dress_for_clothes_issue（统一试穿逻辑：深色优先排序 + 换装后
    重新审查 + 质量门控），避免与 dress_for_clothes_issue 重复 40 件试穿
    循环。category_hint=0 让 dress_for_clothes_issue 自行判定顺序。
    """
    from .clothes_inspect import dress_for_clothes_issue

    result = dress_for_clothes_issue(image, 0, detail=None)
    return result


def _dress_if_needed(
    image: np.ndarray,
    category_hint: int,
    detail: Optional[dict] = None,
) -> np.ndarray:
    """贴底之后的智能审查：衣物出问题才兜底换装。

    为什么放到贴底之后：人像悬空时，衣物区（画布 60%~95% 高）有一大半是
    空白，前景占比天然很低，任何审查都会判成「衣服被抠掉」。贴底之后
    衣服才真正铺满下半幅，此时判「衣服缺失/不完整/没贴边/双肩不平衡」
    才准。

    换装结果还要过质量门控（旧衣残留/硬接缝/底部白边），不合格就保留
    贴底结果 —— 用户约定「还不如不换装，仅正常处理」。
    """
    try:
        from .clothes_inspect import inspect_clothes, dress_for_clothes_issue

        v = inspect_clothes(image)
        if not v.get("bad", False):
            return image
        fixed = dress_for_clothes_issue(image, category_hint, detail=detail)
        if fixed is None:
            if detail is not None:
                detail["dress_skipped_reason"] = v.get("reason")
            return image
        out, cat, cid = fixed
        if out is None or out.shape != image.shape:
            return image
        if detail is not None:
            detail.update(dressed_after_attach=True, category=cat, clothes_id=cid,
                          dress_reason=v.get("reason"))
        return out
    except Exception as exc:  # noqa: BLE001
        print("[auto-dress] 贴底后智能审查跳过：{}".format(exc))
        return image


def _auto_dress_impl(
    image: np.ndarray,
    category_hint: int = 0,
    enabled: bool = True,
    detail: Optional[dict] = None,
    allow_dress: bool = True,
) -> np.ndarray:
    """智能兜底换装：几何贴底照常执行，衣物审查发现问题才兜底换装。

    触发器不再是「悬空比例」单一指标，而是衣物审查的 bad 判定：
    衣服整体被抠掉 / 被抠掉后不完整 / 两侧及底部没贴边 / 双肩不平衡等
    都算「衣服出问题」。审查在【几何贴底之后】做——那时底部已贴满，
    判定才准（悬空时衣物区大半是透明区，任何审查都会误判）。

    Args:
        image: BGRA ndarray（透明证件照）。
        category_hint: 1 男装 / 2 女装 优先使用该分类；0/其它表示自动（按性别判定）。
        enabled: 智能兜底换装总开关。False 时只做几何处理（放大/贴底/贴边），
            绝不换装 —— 供界面「不换装」选项使用。
        allow_dress: False 时只做几何贴底，跳过所有换装分支。供统一后处理
            入口在「已经换过装」时关闭。
        detail: 传入 dict 时写入本次判定与处理结果，供接口回报给界面。

    Returns:
        处理后的 BGRA；关闭 / 无法处理时返回原图。
    """

    def _report(**kwargs) -> None:
        if detail is not None:
            detail.update(kwargs)

    gap = gap_ratio(image)
    if not enabled or not CFG.AUTO_DRESS_ENABLED:
        _report(gap_before=gap, gap_after=gap, action="disabled",
                reason="智能兜底换装已关闭，只做几何处理", category=0, clothes_id=0)
        return image

    if gap < 0:
        _report(gap_before=gap, gap_after=gap, action="skipped",
                reason="图片没有透明通道", category=0, clothes_id=0)
        return image

    # 第一步：人像整体偏小（原片人物站得远、合成后头顶到底只占画布一小截）
    # 时先等比放大。必须在换装之前做，否则衣服会按小人像的长度去贴，比例不对。
    portrait_ratio = -1.0
    info = _content_rows(image)
    if info is not None:
        portrait_ratio = info[2] / float(info[3])
    grown = _grow_portrait(image) if CFG.PORTRAIT_GROW_ENABLED else None
    if grown is not None:
        new_ratio = _content_rows(grown)[2] / float(grown.shape[0])
        print("[auto-dress] 人像偏小 {:.1%} -> 已放大到 {:.1%}".format(portrait_ratio, new_ratio))
        image = grown
        portrait_ratio = new_ratio

    gap = gap_ratio(image)

    # ── 智能兜底换装主流程 ──
    # 几何贴底（grow 已做，这里 attach）是几何处理不是换装，照常执行；
    # 贴底后统一做衣物审查，审查 bad（衣服出问题）才兜底换装。
    result = image
    action = "attach"
    used_category = 0
    used_clothes_id = 0
    reason = ""

    if gap >= CFG.AUTO_DRESS_GAP_RATIO and allow_dress:
        # 底部悬空较大时先审查一次：衣物齐全就只做贴底（不再白试 40 件）；
        # 衣物有问题（缺失/不完整/没贴边/双肩不平衡）才进入试穿。
        try:
            from .clothes_inspect import inspect_clothes

            _v = inspect_clothes(result)
            if not _v.get("bad", False):
                print("[auto-dress] 悬空 {:.3f}，但衣物齐全（fg={:.3f}），"
                      "只做贴底不换装".format(gap, _v.get("clothes_fg", -1)))
            else:
                ordered, reason = _preferred_categories(result, category_hint)
                print("[auto-dress] 悬空比例 {:.3f}，{}，尝试顺序 {}".format(
                    gap, _v.get("reason", ""), ordered))
                dressed = _try_dress(result, ordered)
                if dressed is not None:
                    result, used_category, used_clothes_id = dressed
                    action = "dress"
                    reason = _v.get("reason", "")
        except Exception as exc:  # noqa: BLE001 —— 审查异常不阻断，走贴底
            print("[auto-dress] 前置审查跳过：{}".format(exc))

    # 几何贴底：底部空白补满（等比放大 / 下移），这是几何处理不是换装
    result = _attach_bottom(result)

    # 贴底后统一智能审查：衣物审查发现问题（衣服被抠掉/不完整/没贴边/双肩
    # 不平衡）才兜底换装。衣物齐全（含白衬衫在浅底上）直接返回，不动衣服。
    if allow_dress:
        result = _dress_if_needed(result, category_hint, detail)
        # 贴底后审查触发的换装要如实上报 action=dress（否则界面显示「已贴边」
        # 而实际换了装，前后端判定对不上账）
        if detail is not None and detail.get("dressed_after_attach"):
            action = "dress"
            reason = detail.get("dress_reason") or reason

    _report(
        gap_before=gap, gap_after=gap_ratio(result),
        action=action,
        reason=reason or "几何贴底完成",
        category=used_category,
        clothes_id=used_clothes_id,
        portrait_ratio=portrait_ratio,
    )
    return result


def _clean_stale_shoulder(out: np.ndarray, face_rect) -> int:
    """擦掉旧身体在下颌以下留下的「半透明深色残边」。

    正常软边是 1~3px 宽、而且一定紧贴着实心像素（头发贴着发丝、衣服贴着衣料）。
    旧肩线露在模板外面时是整片 α≈100 的深色，贴着白底就成了灰渍。这里只擦
    「深色 + 半透明 + 离头发/衣服实心像素还有一点距离」的像素，头发丝、衣料
    边缘都动不到。
    """
    if out is None or out.ndim != 3 or out.shape[2] != 4:
        return 0
    try:
        _x, _y, _fw, _fh = (float(v) for v in face_rect[:4])
    except Exception:  # noqa: BLE001
        return 0
    top = max(0, int(_y + _fh * 0.95) - 2)
    alpha = out[:, :, 3]
    bgr = out[:, :, :3]
    lum = bgr.mean(axis=2)
    dark_partial = (alpha > 0) & (alpha < 200) & (lum < 110)
    dark_partial[:top, :] = False
    if not dark_partial.any():
        return 0
    solid = (alpha >= 220) & (lum < 130)
    near_solid = cv2.dilate(solid.astype(np.uint8), np.ones((3, 3), np.uint8),
                            iterations=1).astype(bool)
    # 只擦「没有实心靠山」的孤片；整片 α≈100 的旧身体残边自然落在这一类里。
    gone = dark_partial & ~near_solid
    n = int(gone.sum())
    if n:
        alpha[gone] = 0
        bgr[gone] = 0
    return n


def _orphan_edge_px(out: np.ndarray, face_rect) -> int:
    """数「下颌以下、半透明、又暗」的像素 —— 换装后旧身体留下的残边。

    正常软边一定贴着实心像素，而且是一两像素宽的过渡；旧身体露在模板外面的
    那圈是整片 α≈100 的深色（合成到白底上就是一块灰渍）。这个数越小说明
    衣服盖得越干净，用它来挑模板：黑西装那种肩线高、幅面宽的衣服数值最低，
    而短袖、v 领这种盖不住的会留一大片。
    """
    if out is None or out.ndim != 3 or out.shape[2] != 4:
        return 0
    try:
        _x, _y, _fw, _fh = (float(v) for v in face_rect[:4])
    except Exception:  # noqa: BLE001
        return 0
    top = max(0, int(_y + _fh * 0.95) - 2)
    alpha = out[:, :, 3]
    lum = out[:, :, :3].mean(axis=2)
    m = np.zeros(alpha.shape, dtype=bool)
    m[top:, :] = True
    m &= (alpha > 20) & (alpha < 200)
    m &= lum < 110
    return int(m.sum())


def dress_by_template(image: np.ndarray, category_hint: int = 0,
                      detail: Optional[dict] = None):
    """强制按模板换一套衣服，不看悬空比例、不做「衣物齐全就不换」的审查。

    用途只有一条：肩线歪到没法救（实测左右肩顶行差几十像素、倾角十几度）。
    那种身体的轮廓本身就是错的，几何 warp 只会把领带和领口一起带斜，换一套
    模板衣服才是干净的解法 —— 模板躯干是正面、双肩水平、衣料满幅。

    挑衣服不看「先后」，看「露馅多少」：每件都试，用 ``_orphan_edge_px``
    量旧肩线残边，残边小于阈值就直接用；都不达标时用残边最少的那件。

    Returns:
        换装后的 BGRA；所有模板都没通过时返回 None（调用方保留原图）。
    """
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return None
    from .dress_quality import assess_dress
    from creator.face.face_detector import detect_faces
    from tools.image_utils import add_background

    try:
        ordered, _ = _preferred_categories(image, category_hint)
        _wb = add_background(image, bgr=(255, 255, 255), mode="pure_color")
        _fs = detect_faces(_wb, "yunet")
        _rect = _fs[0]["rectangle"] if _fs else None
    except Exception as exc:  # noqa: BLE001
        print("[auto-dress] 强制换装准备失败：{}".format(exc))
        return None
    if _rect is None:
        return None

    best = None  # (residue, out, cat, cid, order_index)
    tried = 0
    for idx, cat in enumerate(ordered):
        for clothes_id in range(1, CLOTHES_COUNTS[cat] + 1):
            tried += 1
            try:
                dressed = change_clothes(image, cat, clothes_id,
                                         _FACE_DETECT_MODEL, _PARSING_MODEL)
            except Exception as exc:  # noqa: BLE001
                print("[auto-dress] 强制试穿 分类{} 编号{} 不通过：{}".format(
                    cat, clothes_id, exc))
                if any(k in str(exc) for k in _FATAL_KEYWORDS):
                    print("[auto-dress] 该图不具备换装条件，停止强制换装")
                    return None
                continue
            residue = _orphan_edge_px(dressed, _rect)
            q = assess_dress(image, dressed)
            print("[auto-dress] 强制试穿 {}/{} 分类{} 编号{} 残边={} 合格={}".format(
                tried, sum(CLOTHES_COUNTS[c] for c in ordered), cat, clothes_id,
                residue, q["ok"]))
            if not q["ok"]:
                continue
            if best is None or residue < best[0]:
                best = (residue, dressed, cat, clothes_id, idx)
            if residue <= 600:
                break
        # 性别/年龄判出来的首选分类只要盖得还行就不再往下翻：宁可残边多一点，
        # 也不能给女同志套一件男西装。
        if idx == 0 and best is not None and best[0] <= 900:
            break
        if best is not None and best[0] <= 600:
            break
    if best is None:
        return None
    residue, out, cat, cid = best[0], best[1], best[2], best[3]
    if detail is not None:
        detail.update(dressed_by_shoulder=True, category=cat, clothes_id=cid,
                      dress_reason="肩线过度不平，改换模板服装",
                      stale_shoulder_px=residue)
    try:
        out = _attach_bottom(out)
    except Exception as exc:  # noqa: BLE001
        print("[auto-dress] 肩线换装贴底跳过：{}".format(exc))
    # 选中的衣服也常留一小圈旧身体残边，这里做最后一次擦拭（不碰头发和衣料）。
    try:
        _n = _clean_stale_shoulder(out, _rect)
        if _n and detail is not None:
            detail["stale_cleaned_px"] = _n
    except Exception as exc:  # noqa: BLE001
        print("[auto-dress] 旧肩残边清理跳过：{}".format(exc))
    return out


def auto_dress_image(
    image: np.ndarray,
    category_hint: int = 0,
    enabled: bool = True,
    detail: Optional[dict] = None,
    allow_dress: bool = True,
    fill_edges: bool = True,
) -> np.ndarray:
    """对外入口：换装/贴底之后，再把贴边处的 1~10px 微缝延展填掉。

    贴底之后人像通常压在画布最后 1~3 行上，重采样会把那一带的 alpha 淡到
    半透明，而底色渐变在最后一行是纯白 —— 成品下缘就会挂着一条白线

    Args:
        image: BGRA ndarray（透明证件照）。
        category_hint: 1 男装 / 2 女装 优先使用该分类；0/其它自动判定。
        enabled: 显式开关，False 时原样返回（仍可补缝）。
        detail: 传入 dict 时写入判定结果。
        allow_dress: False 时只做几何贴底，不试穿（供统一后处理入口防二次换装）。
        fill_edges: False 时跳过末尾补缝，交给统一入口在所有几何之后做一次。
    """
    result = _auto_dress_impl(image, category_hint, enabled, detail, allow_dress)
    if result is None or result.ndim != 3 or result.shape[2] != 4:
        return result
    if fill_edges:
        try:
            result = fill_frame_edges(result)
        except Exception as exc:  # noqa: BLE001
            print("[1.3] 贴边补缝跳过：{}".format(exc))
    return result

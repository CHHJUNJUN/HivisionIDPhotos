#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
严格人像统一调整器（方案 D）— HivisionIDPhotos 版

绕开 photo_adjuster.adjust_photo 的二次裁剪与贴底修正，用确定性几何合成：

1. scale = sqrt(FACE_AREA_RATIO * W * H / (fw * fh))，
   使输出中「人脸框面积 / 画布面积」严格等于设定比例。
2. 按 scale 等比缩放整张抠图；取缩放后 alpha 外接框上边界为头顶，
   令其距画布顶 TOP_MARGIN * H 像素；人脸中心水平对齐画布中线。
3. 先在高清画布合成，再 INTER_AREA 降采样得到标准照，构图完全一致。

返回值签名与 photo_adjuster.adjust_photo 一致：
    (高清照, 标准照, 换装参数, 排版参数)
"""
import math
from typing import Tuple

import cv2
import numpy as np

from ..context import Context
from .layout_calculator import generate_layout_array
from .. import unify_config as CFG
from tools.rgba_resize import resize_rgba


def _as_rgba(image: np.ndarray) -> np.ndarray:
    """统一为 4 通道 uint8；3 通道输入补不透明 alpha。"""
    if image is None:
        raise ValueError("ctx.matting_image 为空，无法执行严格人像对齐。")
    if image.ndim == 2:
        image = image[:, :, None]
    if image.shape[2] == 3:
        alpha = np.full(image.shape[:2], 255, dtype=np.uint8)
        image = np.concatenate([image, alpha[:, :, None]], axis=2)
    elif image.shape[2] != 4:
        raise ValueError(
            "ctx.matting_image 必须为 3/4 通道，当前通道数: {}".format(image.shape[2])
        )
    return np.ascontiguousarray(image.astype(np.uint8))


def _top_anchor_y(
    resized: np.ndarray,
    face_rect: Tuple[float, float, float, float],
    scale: float,
) -> int:
    """返回缩放图坐标系中的「头顶」y。"""
    x, y, fw, fh = face_rect
    face_fallback = int(round((y - CFG.FACE_TOP_EXTEND * fh) * scale))
    if CFG.TOP_ANCHOR == "face":
        return face_fallback
    rows = np.flatnonzero((resized[:, :, 3] > CFG.ALPHA_THRESH).any(axis=1))
    if rows.size == 0:
        return face_fallback
    return int(rows[0])


def _paste_rgba(canvas: np.ndarray, src: np.ndarray, px: int, py: int) -> None:
    """贴到全透明画布，允许四周溢出（左右/下方按证件照习惯裁掉）。"""
    ch, cw = canvas.shape[:2]
    sh, sw = src.shape[:2]
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(cw, px + sw), min(ch, py + sh)
    if x1 <= x0 or y1 <= y0:
        return
    canvas[y0:y1, x0:x1] = src[y0 - py : y1 - py, x0 - px : x1 - px]


def _compose(ctx: Context, out_h: int, out_w: int):
    """按指定输出尺寸合成一张构图确定的 RGBA 证件照。"""
    matting = _as_rgba(ctx.matting_image)
    mh, mw = matting.shape[:2]
    x, y, fw, fh = (float(v) for v in ctx.face["rectangle"])
    if fw <= 0 or fh <= 0:
        raise ValueError("人脸检测框尺寸非法: {}".format(ctx.face["rectangle"]))

    ratio = float(ctx.params.head_measure_ratio)
    top_margin = float(ctx.params.head_top_range[0])
    if ratio <= 0 or ratio >= 1:
        raise ValueError("head_measure_ratio 必须落在 (0, 1)，当前: {}".format(ratio))
    if not 0 <= top_margin < 1:
        raise ValueError("top_margin 必须落在 [0, 1)，当前: {}".format(top_margin))

    scale = math.sqrt(ratio * out_w * out_h / (fw * fh))

    # 肩宽保护：scale 只由「脸面积占比」决定，肩宽/体型大的人按此缩放后
    # 人像横向会超出画布，_paste_rgba 直接把左右裁成直边 —— 成品表现为
    # 证件照里肩膀被切掉一条，衣服也不完整。对证件照来说，衣服完整比脸大
    # 几个百分点更重要，所以这里把 scale 收到「刚好不裁」。
    # 注意用**前景包围盒**宽度而不是整幅 matting 宽度：原图两侧常有大片
    # 透明区，按整幅算会把可用宽度估小，导致该收的时候收得过头。
    # 当人一歪 / 一侧手臂伸出 / 肩膀不对称时，前景包围盒会明显偏宽，所以
    # 直接和**画布宽度**比：允许前景横向略超画布（肩头被裁掉
    # 一两毫米本来就是证件照的正常裁切形态），只在真的铺不下时才收。
    fg_cols = np.flatnonzero((matting[:, :, 3] > CFG.ALPHA_THRESH).any(axis=0))
    if fg_cols.size:
        fg_w = int(fg_cols[-1]) - int(fg_cols[0]) + 1
        max_fg_w = out_w * float(getattr(CFG, "SHOULDER_MAX_OVERFLOW", 1.06))
        if fg_w * scale > max_fg_w:
            scale = max_fg_w / fg_w
            print(
                "[4]  Shoulder guard: 收到 {:.4f} "
                "(foreground {}px > {}px 上限)".format(scale, fg_w, int(max_fg_w))
            )

    new_w = max(1, int(round(mw * scale)))
    new_h = max(1, int(round(mh * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    # 预乘 alpha 缩放：抠图在透明区仍保留原照片颜色（深色头发/外套），
    # 直接缩放会把它们混进 alpha 过渡带，合成后就是肩侧黑雾与横向条纹。
    resized = resize_rgba(matting, (new_w, new_h), interpolation=interpolation)

    head_top = _top_anchor_y(resized, (x, y, fw, fh), scale)
    paste_y = int(round(top_margin * out_h)) - head_top
    # 纵向位置的另一种口径：直接用「人脸中心落在画布高度百分之几」定位。
    # 两种口径互为替代关系（同一个自由度），给了 center 就不再按头顶留白。
    # 反算是精确的：scale 只由 face_ratio 决定，与人像纵向位置无关，所以
    # 脸中心在画布上的 y = paste_y + (y + fh/2) * scale，移项即可。
    center_height = getattr(ctx.params, "head_center_height", None)
    if center_height is not None and 0 < float(center_height) < 1:
        paste_y = int(
            round(float(center_height) * out_h - (y + fh * 0.5) * scale)
        )
    paste_x = int(round(out_w * 0.5 - (x + fw * 0.5) * scale))

    # 底部贴边：BOTTOM_ALIGN 默认 False。
    # 关闭时人像按统一 scale 等比缩放后直接合成，素材较短时底部自然留白，
    # 不做任何几何变形，TOP_MARGIN 与 FACE_AREA_RATIO 两项规格严格保持。
    if CFG.BOTTOM_ALIGN:
        rows = np.flatnonzero((resized[:, :, 3] > CFG.ALPHA_THRESH).any(axis=1))
        if rows.size:
            y_bottom = int(rows[-1])
            gap = (out_h - 1) - (paste_y + y_bottom)
            if gap > 0:
                seg_h = max(8, int(round((y_bottom - head_top) * CFG.BOTTOM_SEGMENT_RATIO)))
                seg_start = max(0, y_bottom - seg_h)
                upper = resized[:seg_start]
                middle = resized[seg_start : y_bottom + 1]
                lower = resized[y_bottom + 1 :]
                middle = cv2.resize(
                    middle,
                    (new_w, middle.shape[0] + gap),
                    interpolation=cv2.INTER_LINEAR,
                )
                resized = np.vstack([upper, middle, lower])
                print(
                    "[4]  Bottom align: extended portrait by {} px "
                    "(top margin and face size unchanged)".format(gap)
                )

    canvas = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    _paste_rgba(canvas, resized, paste_x, paste_y)
    return canvas, paste_x, paste_y, scale, head_top


def strict_adjust_photo(ctx: Context):
    """严格人像统一入口，返回 (高清照, 标准照, 换装参数, 排版参数)。"""
    size_h, size_w = int(ctx.params.size[0]), int(ctx.params.size[1])
    hd_scale = max(1.0, max(CFG.HD_MIN_SIDE, size_w) / min(size_h, size_w))
    hd_h = max(size_h, int(round(size_h * hd_scale)))
    hd_w = max(size_w, int(round(size_w * hd_scale)))

    result_hd, paste_x, paste_y, scale, _ = _compose(ctx, hd_h, hd_w)
    if (hd_h, hd_w) == (size_h, size_w):
        result_standard = result_hd.copy()
    else:
        result_standard = resize_rgba(
            result_hd, (size_w, size_h), interpolation=cv2.INTER_AREA
        )

    # 抠图 alpha 上采样的整行台阶：INTER_AREA 缩回标准尺寸后会重新显现，
    # **最终出片尺寸**上修，修在 _compose 的高清画布上会被这次缩放抹掉。
    # 与清理链里的 1.03 幂等；只改半透明过渡带的 alpha，实心轮廓不动。
    if getattr(CFG, "ALPHA_BAND_FIX", True):
        try:
            from tools.alpha_band_fix import fix_alpha_row_bands

            result_standard = fix_alpha_row_bands(result_standard)
            result_hd = fix_alpha_row_bands(result_hd)
        except Exception as exc:  # noqa: BLE001
            print("[4]  alpha 行带修复跳过：{}".format(exc))

    x, y, fw, fh = (float(v) for v in ctx.face["rectangle"])
    clothing_params = {
        "relative_x": paste_x + x * scale,
        "relative_y": paste_y + y * scale,
        "w": fw * scale,
        "h": fh * scale,
    }
    typography_arr, typography_rotate = generate_layout_array(
        input_height=size_h, input_width=size_w
    )

    anchor = getattr(ctx.params, "head_center_height", None)
    print(
        "[4]  Strict unify: face_ratio={:.3f}, {}, "
        "scale={:.4f}, output={}x{}".format(
            ctx.params.head_measure_ratio,
            ("face_center={:.3f}".format(anchor) if anchor
             else "top_margin={:.3f}".format(ctx.params.head_top_range[0])),
            scale,
            size_h,
            size_w,
        )
    )
    return (
        result_hd,
        result_standard,
        clothing_params,
        {"arr": typography_arr, "rotate": typography_rotate},
    )

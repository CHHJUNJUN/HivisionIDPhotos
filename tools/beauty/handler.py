import cv2
from typing import TYPE_CHECKING
from .whitening import make_whitening
from .base_adjust import (
    adjust_brightness_contrast_sharpen_saturation,
)
from .extra import remove_red_eye, auto_white_balance

if TYPE_CHECKING:
    from creator.context import Context


def beauty_face(ctx: "Context"):
    """
    对人脸进行美颜处理
    1. 自动白平衡（可选，翻拍/扫描偏色时校正）
    2. 红眼消除（可选，闪光灯红眼）
    3. 美白
    4. 亮度/对比度/锐化/饱和度

    :param ctx: Context对象，包含处理参数和图像
    """
    middle_image = ctx.origin_image.copy()
    processed = False

    # 自动白平衡：在美白之前做，让美白基于校正后的颜色。
    # 只作用于人像区（alpha>0）：背景是选定的渐变色，全图灰度世界会被
    # 大面积底色拉偏（蓝底抬 R，皮肤又亮又橙），限定到人像才对主体生效。
    if ctx.params.auto_wb:
        _alpha = ctx.matting_image[:, :, 3] if ctx.matting_image is not None and ctx.matting_image.ndim == 3 else None
        # 只统计眼周皮肤像素：人像区混着头发/西装/半透明边缘会把均值拉偏，
        # 导致皮肤被过度校正（发灰发白）。与红眼消除共用同一双眼区域。
        _eyes = ctx.face.get("eyes") if ctx.face else None
        middle_image = auto_white_balance(middle_image, _alpha, _eyes)
        processed = True

    # 红眼消除：在美白之前做，避免美白把红眼区域也提亮
    # 用检测到的双眼区域限定搜索范围：红眼只可能出现在眼睛里，
    # 全图搜索会把脸颊/额头/颈部的红色皮肤误判成红眼（皮肤 HSV 落在
    # 红色检测区），成品留下一片片青蓝斑块。
    if ctx.params.red_eye:
        eye_regions = ctx.face.get("eyes") if ctx.face else None
        middle_image = remove_red_eye(middle_image, eye_regions)
        processed = True

    # 如果美白强度大于0，进行美白处理
    if ctx.params.whitening_strength > 0:
        middle_image = make_whitening(middle_image, ctx.params.whitening_strength)
        processed = True

    # 如果亮度、对比度、锐化强度不为0，进行亮度、对比度、锐化处理
    if (
        ctx.params.brightness_strength != 0
        or ctx.params.contrast_strength != 0
        or ctx.params.sharpen_strength != 0
        or ctx.params.saturation_strength != 0
    ):
        middle_image = adjust_brightness_contrast_sharpen_saturation(
            middle_image,
            ctx.params.brightness_strength,
            ctx.params.contrast_strength,
            ctx.params.sharpen_strength,
            ctx.params.saturation_strength,
        )
        processed = True

    # 如果进行了美颜处理，更新matting_image
    if processed:
        # matting_image 不可用（None / 非 4 通道）时无法保留 alpha，
        # 只更新 BGR 部分，跳过 alpha 合并
        if ctx.matting_image is None or ctx.matting_image.ndim != 3 or ctx.matting_image.shape[2] != 4:
            ctx.matting_image = middle_image
            return
        # 分离中间图像的BGR通道
        b, g, r = cv2.split(middle_image)
        # 从原始matting_image中获取alpha通道
        _, _, _, alpha = cv2.split(ctx.matting_image)
        # 合并处理后的BGR通道和原始alpha通道
        ctx.matting_image = cv2.merge((b, g, r, alpha))

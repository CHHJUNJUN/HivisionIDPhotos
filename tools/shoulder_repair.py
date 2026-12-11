#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""单侧肩部缺失修补（镜像补肩）。

背景：
    翻拍老证件照上，抠图模型（rmbg / modnet 系 / birefnet 全部）偶尔会把
    "内容性"的：翻转图重抠、2x 上采样、换模型都无法恢复——所有模型的
    alpha 在同一位置一致切掉。唯一可靠恢复手段是几何补全：人肩大体左右
    对称，把完好一侧的 alpha 沿头部中轴镜像、平移对齐后补到缺失侧。

流程：
    1. 检测：下半幅（y > 72%，避开头发的对称面积干扰）左/右两半前景
       占比，差值 < 0.15 不触发；
    2. 镜像轴：头部中轴（y < 40% 前景质心），头部完好且位置稳定；
    3. 肩线：沿完好侧轮廓找颈窝（0.45h~0.7h 内最窄行），其后再外扩
       0.25*头宽 处——肩线以下才开始修补，避免把对侧下颌/头发的镜像
       带到边缘上方（那里本该是背景）；
    4. 只替换缺失侧半幅：只并入镜像源 alpha≥220 的实心像素（软边混色
       不取，否则会把「衣料×原背景」的混合色当布块贴上去）；新增区
       RGB 直接取镜像色（不能逐通道取最大值，否则深色西装盖不过抠图
       残留的浅色背景）；接缝只在新增区内侧做 RGB 轻模糊，不触碰区外
       alpha——杜绝半透明毛边。
"""
import numpy as np
import cv2


def _detect(alpha: np.ndarray, band_top: float, diff_th: float = 0.12):
    """返回 (缺失侧, 左右占比, 镜像轴x, 肩线y, 头宽) 或 None（不触发）。

    直接跳过；真补不出内容时 added<50 自动放弃，正常构图不会被误填。
    """
    h, w = alpha.shape
    m = alpha > 128
    y0 = int(h * band_top)
    fg_l = m[y0:, : w // 2].mean()
    fg_r = m[y0:, w // 2:].mean()
    if abs(fg_r - fg_l) < diff_th:
        return None
    side = "L" if fg_l < fg_r else "R"

    # 保护：只有「缺失侧下半幅前景确实明显偏少」才认定为整块肩膀被抠掉。
    # 长发、坐姿偏斜、或 AI 增强后抠图变宽的图，两侧占比都可能 > 0.6，
    # 差值只是完整 matting 图上的构图差异；而成品只裁切其中一个窗口，
    # 该窗口里左右往往本就对称。此时镜像会把完好侧内容复制过来把一侧
    if min(fg_l, fg_r) >= 0.60:
        return None

    # 硬门槛：**完好侧的前景必须已经顶到画幅边**才算「这一侧被抠掉了」。
    # 只是人像本身窄（两侧都不贴边）的图，左右占比必然一大一小，但那是
    # 生成一块浅褐色「残影块」/一圈异色描边——用户直接看到的重影就是它。
    band = m[y0:]
    side_edge = band[:, :w // 2] if side == "L" else band[:, w // 2:]
    # 缺失侧：该半幅最外侧（远离中轴的一列）从未出现过前景
    missing_touch = bool((side_edge[:, : max(1, int(w * 0.02))].any(axis=0)).sum()) \
        if side == "L" else bool((side_edge[:, -max(1, int(w * 0.02)):].any(axis=0)).sum())
    good_edge = band[:, w // 2:] if side == "L" else band[:, : w // 2]
    good_touch = bool((good_edge[:, -max(1, int(w * 0.02)):].any(axis=0)).sum()) \
        if side == "L" else bool((good_edge[:, : max(1, int(w * 0.02))].any(axis=0)).sum())
    if missing_touch or not good_touch:
        return None

    # 头部中轴与头宽：优先用上半幅前景质心；若头顶留白多（上半幅无头，人位置
    # 偏低）则退而求其次用下半幅前景质心，仍可作对称镜像轴；都没有则用图像中线。
    head_rows = m[: int(h * 0.40)]
    head_fg = int(head_rows.sum())
    if head_fg >= 100:
        cx_axis = float((head_rows * np.arange(w)[None, :]).sum() / head_fg)
        head_w = max(
            (int(np.ptp(np.where(head_rows[r])[0])) + 1)
            for r in range(head_rows.shape[0]) if head_rows[r].any()
        )
    else:
        body = m[y0:]
        body_fg = int(body.sum())
        if body_fg >= 100:
            cx_axis = float((body * np.arange(w)[None, :]).sum() / body_fg)
            head_w = max(int(w * 0.15), 1)
        else:
            return None

    # 完好侧轮廓：颈窝 -> 外扩肩线
    good_right = side == "L"          # 缺左肩 => 完好侧是右轮廓
    r_ext = np.full(h, -1.0)
    for y in range(int(h * 0.45), h):
        xs = np.where(m[y])[0]
        if len(xs):
            # 完好侧的边缘到中轴的距离
            r_ext[y] = (xs[-1] if good_right else xs[0]) - cx_axis
    neck_win = np.arange(int(h * 0.45), int(h * 0.7))
    neck_win = neck_win[r_ext[neck_win] >= 0]
    shoulder_y = h
    if len(neck_win):
        neck_y = int(neck_win[np.argmin(r_ext[neck_win])])
        th = r_ext[neck_y] + head_w * 0.25
        for y in range(neck_y + 1, h):
            if r_ext[y] >= th:
                shoulder_y = y
                break
    # 肩线不应被推得过低：head_w 取的是头部/脸框宽度（常偏大），其 0.25 倍会让
    # 「外扩肩线」一路下探到 torso，导致镜像只补全了最底部、漏掉真正被吃掉的肩膀。
    # 这里把肩线上限压到 0.72h（颈部/肩交界处，脸框底通常 < 0.87h，不会误填脸部），
    # 下限压到 0.55h，保证肩膀/上躯干一定被覆盖且不会上探到脸部；对肩线本就正常的图无影响。
    return side, (fg_l, fg_r), cx_axis, max(int(h * 0.55), min(shoulder_y, int(h * 0.72))), head_w


def repair_one_side_shoulder(
    image: np.ndarray,
    band_top: float = 0.72,
    diff_th: float = 0.12,
    detail: dict = None,
) -> np.ndarray:
    """修补单侧肩部缺失。输入/输出均为 BGRA；未触发时原样返回。"""
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return image
    alpha = image[:, :, 3]
    det = _detect(alpha, band_top, diff_th)
    if det is None:
        if detail is not None:
            detail.update(triggered=False)
        return image
    side, (fg_l, fg_r), cx_axis, band, head_w = det
    h, w = alpha.shape

    # 镜像补全：alpha 只并入「实心」镜像像素，颜色仅在新增区取镜像色。
    #
    # 注意：抠图后的 BGRA 里，alpha=0 的背景区 RGB 仍残留原图
    # 颜色（常为白/浅色渐变背景）。逐通道取最大值会让深色西装盖不过浅色
    # 背景 —— 轮廓补出来了颜色却是白的。RGB 必须按「新增区覆盖、原有
    # 前景保留」处理。
    #
    # 镜像源轮廓上的软边像素是「衣料×原背景」的混合色，不能当不透明前景
    # 整块贴进去，否则补丁外缘会出现半透明毛边：
    #   * 只从源 alpha≥220 的实心像素取色取形；
    #   * 新增区以外的 alpha 一律不动，不做外扩羽化；
    #   * 接缝只在新增区内侧 2px 做 RGB 轻度模糊，颜色过渡自然即可。
    flip = cv2.flip(image, 1)  # 完整镜像 BGRA
    s = int(round(2 * cx_axis - (w - 1)))

    # 与头部中轴对齐后的镜像参考图：shift[y, x] 即 x 处应参考的对侧像素
    shift = np.zeros_like(image)
    if s > 0:
        shift[:, s:] = flip[:, : w - s]
    elif s < 0:
        shift[:, : w + s] = flip[:, -s:]
    else:
        shift[:] = flip

    # 只在肩线以下、且原图该行确实有前景的区域做补全
    row_fg = (alpha > 128).sum(axis=1)
    active = np.zeros(h, dtype=bool)
    active[band:] = True
    active &= row_fg > 0

    src_a = np.where(active[:, None], shift[:, :, 3], 0).astype(np.uint8)

    # 只认镜像源的实心像素（软边混色一律不取）；且只在缺失侧生效
    src_solid = src_a >= 220
    side_ok = np.zeros((h, w), dtype=bool)
    if side == "L":
        side_ok[:, : w // 2] = True
    else:
        side_ok[:, w // 2:] = True
    added = src_solid & side_ok & (alpha <= 128)
    if added.sum() < 50:      # 镜像没有带来有效补充（如对侧同样缺失）
        if detail is not None:
            detail.update(triggered=False)
        return image

    # 一块肉色楔形，而原片该处本是背景。以「脸部中央实心区的中位色」为
    # 肤色基准，镜像源颜色接近肤色的像素一律不补（发丝/衣料不受影响）。
    hh, ww = alpha.shape
    face_reg = image[int(hh * 0.20):int(hh * 0.50), int(ww * 0.30):int(ww * 0.70)]
    face_solid = face_reg[:, :, 3] >= 240
    if int(face_solid.sum()) >= 200:
        skin = np.median(face_reg[:, :, :3][face_solid], axis=0).astype(np.float32)
        d_skin = np.linalg.norm(
            shift[:, :, :3].astype(np.float32) - skin, axis=2
        )
        added &= d_skin >= 30.0
        if added.sum() < 50:
            if detail is not None:
                detail.update(triggered=False)
            return image


    fused_a = alpha.copy()
    fused_a[added] = src_a[added]
    fused_rgb = image[:, :, :3].copy()
    fused_rgb[added] = shift[:, :, :3][added]

    # 接缝：只在新增区内侧一圈做 RGB 轻模糊（颜色自然过渡），
    # 不触碰新增区以外的任何 alpha/RGB —— 杜绝半透明毛边。
    eroded = cv2.erode(added.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    inner = added & ~eroded
    if inner.any():
        blur_rgb = cv2.GaussianBlur(fused_rgb, (5, 5), 0)
        fused_rgb[inner] = blur_rgb[inner]

    out = image.copy()
    out[:, :, :3] = fused_rgb
    out[:, :, 3] = fused_a
    if detail is not None:
        m2 = out[:, :, 3] > 128
        detail.update(
            triggered=True,
            side=side,
            diff=round(abs(fg_r - fg_l), 3),
            fg_before=(round(fg_l, 3), round(fg_r, 3)),
            fg_after=(round(m2[int(h * band_top):, : w // 2].mean(), 3),
                      round(m2[int(h * band_top):, w // 2:].mean(), 3)),
            added_px=int(added.sum()),
            shoulder_y=int(band),
        )
    return out



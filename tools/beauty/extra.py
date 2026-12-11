# -*- coding: utf-8 -*-
"""红眼消除与自动白平衡。

红眼消除：闪光灯拍照时眼底血管反射强光形成红色圆斑。算法检测眼睛
区域内的高红低绿低蓝像素簇，替换为深色（保留瞳孔细节）。

自动白平衡：翻拍/扫描照片常因光源色温偏色。采用灰度世界假设——
把三通道均值拉平到同一灰度值，消除整体色偏。对证件照来说足够鲁棒，
不改变构图只校正色温。
"""

import cv2
import numpy as np


def remove_red_eye(image: np.ndarray, eye_regions=None) -> np.ndarray:
    """红眼消除。

    Args:
        image: BGR 图像。
        eye_regions: 双眼搜索区域列表 [(x, y, w, h), ...]；红眼只可能
            出现在眼睛里，限定区域能避免误伤脸颊/额头/颈部的红色皮肤。
            None 时退回全图搜索（仅靠真红判据 + 皮肤保护兜底）。

    Returns:
        处理后的 BGR 图像。
    """
    result = image.copy()
    h, w = image.shape[:2]

    # 搜索区域：两只眼睛的 ROI（越界裁剪），或全图
    regions = []
    for rect in eye_regions or []:
        x, y, rw, rh = rect[:4]
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(w, int(x + rw)), min(h, int(y + rh))
        if x1 > x0 and y1 > y0:
            regions.append((x0, y0, x1, y1, image[y0:y1, x0:x1]))
    if not regions:
        regions.append((0, 0, w, h, image))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for (x0, y0, x1, y1, roi) in regions:
        if roi.size == 0:
            continue

        # 转 HSV 检测红色区域
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        # cv2.split 返回 (B, G, R)：注意变量名别写反，判据要用真正的 R 通道
        b_ch, g_ch, r_ch = cv2.split(roi)

        # 红色判据（两重过滤，缺一不可）：
        # ① HSV：色相红（H<12 或 H>168）、够饱和、够亮；
        # ② BGR「真红」：R-G>50 且 R-B>50。闪光灯红眼是「鲜红」——R 通道
        #    爆表而 G/B 很低；晒红/泛红的皮肤只是「粉红」（R 略高于 G/B），
        #    只靠 ① 会把脸颊、额头、鼻翼、颈部皮肤整片当成红眼消除掉，
        #    成品上留下一片片青蓝斑块（皮肤被降红 85% + 提绿蓝）。
        red_mask = ((h < 12) | (h > 168)) & (s > 80) & (v > 60)
        red_mask &= (r_ch - g_ch > 50) & (r_ch - b_ch > 50)

        # 皮肤保护：YCbCr 判据（Cb 77~127、Cr 133~173）排除肤色像素。
        # 红眼的 Cr 在 200 以上（接近纯红），不会落在皮肤区间，不会误杀。
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
        red_mask &= ~((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127))

        red_mask = red_mask.astype(np.uint8) * 255

        # 形态学闭运算连接断裂的红色区域
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        # 连通域分析：只保留面积在 10~400 px 的（红眼斑很小）
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            red_mask, connectivity=8
        )
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if not (10 <= area <= 400):
                continue
            # 宽高比接近 1（圆形），排除拉长的红色衣服/嘴唇
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            if bw == 0 or bh == 0:
                continue
            aspect = min(bw, bh) / max(bw, bh)
            if aspect < 0.4:
                continue

            # 取该区域的 mask 并做高斯模糊柔化边缘
            mask_i = (labels == i).astype(np.uint8) * 255
            mask_i = cv2.GaussianBlur(mask_i, (3, 3), 0)

            # 将红色像素替换为深色（保留亮度信息，只降红通道）
            roi_f = roi.astype(np.float32)
            roi_f[:, :, 2] = roi_f[:, :, 2] * (1 - mask_i / 255.0 * 0.85)  # R 通道降 85%
            # 同时略提绿蓝，让瞳孔看起来自然
            roi_f[:, :, 1] = roi_f[:, :, 1] + (mask_i / 255.0 * 10).astype(np.float32)
            roi_f[:, :, 0] = roi_f[:, :, 0] + (mask_i / 255.0 * 10).astype(np.float32)
            roi = np.clip(roi_f, 0, 255).astype(np.uint8)

        result[y0:y1, x0:x1] = roi

    return result


def auto_white_balance(
    image: np.ndarray,
    alpha=None,
    eye_regions=None,
    strength: float = 0.15,
) -> np.ndarray:
    """自动白平衡（中性参考法，温和版）。

    用「本该是白色」的像素（眼白、白衬衫/领口）作为中性参考估计色偏：
    无偏色时这些像素 R≈G≈B，系数≈1，皮肤暖色完全保留；有色偏时它们
    偏离中性，按偏差校正全局通道，皮肤随全局一起回到正常色温。

    灰度世界假设会把「皮肤均值」拉平到灰度，但皮肤天生暖色（R>G>B），
    即使照片没有色偏也会被强行洗成中性灰（脸发白发灰），
    因此采用中性参考法。

    Args:
        image: BGR 图像。
        alpha: 人像 alpha 通道。给定时只统计/施加于人像像素，避免被
            用户选定的大面积渐变背景拉偏。
        eye_regions: 双眼区域 [(x,y,w,h), ...]。给定时优先在眼周找眼白
            作为中性参考（眼白是最可靠的白色基准）。
        strength: 系数温和化幅度，限制在 1±strength 内，避免过度校正。

    Returns:
        白平衡后的 BGR 图像。
    """
    result = image.astype(np.float32)
    h, w = image.shape[:2]

    # ① 变换范围：人像区（alpha>0）或全图
    if alpha is not None:
        mask = alpha > 0
        if int(mask.sum()) < 100:
            return image.copy()
    else:
        mask = None

    # ② 中性参考：低饱和+高亮度的「白色」像素（眼白/白衬衫）。
    #    优先眼周（眼白），不足时扩到人像区（白衬衫/领口）。
    #    判据用「近中性 RGB」而非 HSV 低饱和：亮皮肤饱和度低但 R-B 通道差大，
    #    用 HSV 会误抓皮肤当白色参考，皮肤被过度校正发白。近中性（max-min
    #    通道差 < 30 且够亮）才真正是眼白/白衬衫，皮肤天然暖色被排除。
    _rgb = result
    _mx = _rgb.max(axis=2)
    _mn = _rgb.min(axis=2)
    neutral = (_mx - _mn < 30) & (_mx > 150)
    if mask is not None:
        neutral &= mask

    ref_mask = None
    if eye_regions:
        eye_zone = np.zeros((h, w), bool)
        for rect in eye_regions:
            x, y, rw, rh = rect[:4]
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + rw)), min(h, int(y + rh))
            if x1 > x0 and y1 > y0:
                eye_zone[y0:y1, x0:x1] = True
        cand = neutral & eye_zone
        if int(cand.sum()) >= 100:
            ref_mask = cand
    if ref_mask is None and int(neutral.sum()) >= 100:
        ref_mask = neutral

    # ③ 找不到足够白色参考时退回极温和的人像灰度世界（仅兜底，幅度更小）
    if ref_mask is None:
        stats_mask = mask if mask is not None else np.ones((h, w), bool)
        fallback_strength = strength * 0.5
    else:
        stats_mask = ref_mask
        fallback_strength = strength

    b_mean = result[:, :, 0][stats_mask].mean()
    g_mean = result[:, :, 1][stats_mask].mean()
    r_mean = result[:, :, 2][stats_mask].mean()
    gray_mean = (b_mean + g_mean + r_mean) / 3.0
    if gray_mean < 1:
        return image.copy()

    b_scale = gray_mean / max(b_mean, 1)
    g_scale = gray_mean / max(g_mean, 1)
    r_scale = gray_mean / max(r_mean, 1)
    b_scale = np.clip(b_scale, 1 - fallback_strength, 1 + fallback_strength)
    g_scale = np.clip(g_scale, 1 - fallback_strength, 1 + fallback_strength)
    r_scale = np.clip(r_scale, 1 - fallback_strength, 1 + fallback_strength)

    if mask is not None:
        result[:, :, 0][mask] *= b_scale
        result[:, :, 1][mask] *= g_scale
        result[:, :, 2][mask] *= r_scale
    else:
        result[:, :, 0] *= b_scale
        result[:, :, 1] *= g_scale
        result[:, :, 2] *= r_scale

    return np.clip(result, 0, 255).astype(np.uint8)

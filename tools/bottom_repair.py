#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
底边斜切裁齐（旋转矫正留下的斜底）— HivisionIDPhotos

问题：原片的底边就是照片边缘（一条水平线）。做头部倾斜矫正时整张图旋转
alpha 角度，那条水平底边跟着转成斜线，斜线下方是"照片之外"的空白。合成后
"修正了头部倾斜的下面有空白，很奇怪"。

为什么不往下"补"：一开始试过逐列镜像/拉伸补到画布底，冯文俊那样的深色西装
还凑合，龚茂奎那种浅色衬衫就会在领口下方留下一片拉长的条纹和明暗带 —— 补
出来的都是假像素，迟早被看出来。

现在的做法：**裁**。取各列最低实心行的低分位数，从那里把下面整条切掉。
  * 人像轮廓在"自己的最低行"之上是整行连续的，所以切完底边一定是水平的，
    而且这一行 alpha 全是不透明，合成后不会透背景；
  * 切掉的只是西装下摆那一截，证件照本来也会被画布裁掉，视觉上无损；
  * 人像变矮了几十像素，auto_dress 的"人像偏小"逻辑会自动放大到规格，
    不需要额外处理。

只处理"底边明显不是水平线"的情况（各列落差的极差 > MIN_SPREAD_PX）。
底边本来就水平、只是人像偏短留白的情况不动 —— 那属于"悬空"，交给
auto_dress 的放大/下移处理。
"""
from typing import Tuple

import numpy as np

ALPHA_THRESH = 127
# 各列最低点极差小于这个值 -> 底边算水平，不处理
MIN_SPREAD_PX = 6
# 最多裁掉画布高的这个比例；超过说明不是"斜切"而是别的问题，不动
MAX_TRIM_RATIO = 0.15
# 旋转角度有限，横跨整幅宽度的落差不可能超过这个比例；超了就不是旋转造成的
MAX_SPREAD_VS_WIDTH = 0.12
# 底边剖面必须能被一条直线解释：残差 P90 相对落差的占比上限。
# 旋转后的底边是**一条直线**，残差接近 0；抠图边界参差不齐时残差会很大，
# 后者绝对不能拿低分位数去裁 —— 那是把"缺掉的身体"当成"斜边"齐齐切掉。
MAX_RESID_VS_SPREAD = 0.30
# 秩相关下限：直线斜边的底边剖面随 x 单调变化
MIN_RANK_CORR = 0.80


def _is_straight_edge(bottoms: np.ndarray) -> bool:
    """判断底边剖面是不是一条"旋转产生的直斜线"。

    Args:
        bottoms: 每列最低实心行号（已按 x 递增、已去掉空列）。

    Returns:
        True 表示可以用裁切的方式把底边找平。
    """
    v = bottoms.astype(np.float64)
    if v.size < 20:
        return False
    xs = np.arange(v.size, dtype=np.float64)
    spread = float(np.percentile(v, 98) - np.percentile(v, 2))
    if spread < MIN_SPREAD_PX:
        return False
    # 直线拟合残差
    slope, intercept = np.polyfit(xs, v, 1)
    resid = v - (slope * xs + intercept)
    r90 = float(np.percentile(np.abs(resid), 90))
    if r90 > max(3.0, MAX_RESID_VS_SPREAD * spread):
        return False
    # 单调性（秩相关，对离群列不敏感）
    rank = np.argsort(np.argsort(v)).astype(np.float64)
    rho = float(np.corrcoef(xs, rank)[0, 1])
    if not np.isfinite(rho) or abs(rho) < MIN_RANK_CORR:
        return False
    return True


def _column_bottoms(alpha: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """返回 (每列最低实心行号, 左边界, 右边界)；无内容的列为 -1。"""
    solid = alpha > ALPHA_THRESH
    cols = np.flatnonzero(solid.any(axis=0))
    if cols.size < 10:
        return np.empty(0, np.int32), 0, 0
    x0, x1 = int(cols[0]), int(cols[-1])
    sub = solid[:, x0:x1 + 1]
    rev = sub[::-1]  # 从下往上找第一个 True
    idx = np.argmax(rev, axis=0)
    has = rev.any(axis=0)
    bottoms = np.where(has, alpha.shape[0] - 1 - idx, -1).astype(np.int32)
    return bottoms, x0, x1


def trim_cut_bottom(rgba: np.ndarray, max_trim_ratio: float = MAX_TRIM_RATIO):
    """把斜切的底边裁成水平。

    Args:
        rgba: 抠图后的 4 通道图（uint8）。

    Returns:
        (裁好的图, 裁掉的像素数)。未处理时原样返回且为 0。
    """
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return rgba, 0

    height = rgba.shape[0]
    width = rgba.shape[1]
    bottoms, _, _ = _column_bottoms(rgba[:, :, 3])
    if bottoms.size == 0:
        return rgba, 0

    valid = bottoms >= 0
    if int(valid.sum()) < 10:
        return rgba, 0
    bottom_v = bottoms[valid]

    # 用分位数而不是极值：旋转后最边上常留 1~2 列的孤立碎边，它的"最低点"
    # 可能比别处高上百像素，用极值会一次裁掉一大截。
    low = int(np.percentile(bottom_v, 2))
    high = int(np.percentile(bottom_v, 98))
    spread = high - low

    if spread < MIN_SPREAD_PX:
        return rgba, 0

    # 只有"旋转造成的直斜边"才裁。抠图在浅色衣服上失败时，底边也会参差，
    # 随后 auto_dress 又整体放大 1.24 倍，成品糊成一片）。
    if spread > MAX_SPREAD_VS_WIDTH * width:
        print("[1.2] 底边落差 {}px 超过旋转可解释范围，判定为抠图缺口，不裁".format(spread))
        return rgba, 0
    if not _is_straight_edge(bottom_v):
        print("[1.2] 底边不是直线（抠图边界参差），不裁")
        return rgba, 0

    y_cut = low + 1
    if y_cut < 0.5 * height:
        return rgba, 0
    trimmed = height - y_cut
    if trimmed > max_trim_ratio * height:
        return rgba, 0

    out = np.ascontiguousarray(rgba[:y_cut])
    print("[1.2] 底边斜切裁齐：各列落差 {}px，裁掉下缘 {}px".format(spread, trimmed))
    return out, trimmed

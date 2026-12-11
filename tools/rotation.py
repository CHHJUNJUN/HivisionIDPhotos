"""
人脸旋转矫正模块

本模块提供了用于旋转图像的函数，主要用于人脸旋转矫正。
包含了处理3通道和4通道图像的旋转函数。
"""

import cv2
import numpy as np
from typing import Optional



def rotate_head_tilt(
    image: np.ndarray,
    angle: float,
    face_rect,
    fade_bottom: float = 0.35,
    body_shear_deg: float = 0.0,
) -> np.ndarray:
    """只把头转正，肩线和身体保持不动（非刚性旋转）。

    按行做「角度随高度衰减」的形变：

        y ≤ 下巴              : 旋转满角度（整头转，脸恢复水平）
        下巴 ~ 下巴+fade      : 角度平滑衰减到 0
        y ≥ 下巴+fade         : 角度 0（肩膀及以下原样不动）

    因为每行的旋转角是连续变化的，脖子过渡带不会出现断裂；头部区域仍是
    绕「脖子与下巴交汇点」的刚体旋转，符合人体运动学。画布会先按旋转量
    向外扩展，转完再裁回原尺寸，避免头顶/耳朵被切掉。

    Args:
        image: 3 或 4 通道图像（BGR / BGRA）。
        angle: 需要施加的反向旋转角（度）。与 rotate_bound 口径一致：
            传 -roll_angle 即可把倾头转正。
        face_rect: (x, y, w, h) 人脸框，用于定位旋转轴与衰减范围。
        fade_bottom: 衰减带长度，单位为脸高（fh）的倍数。默认 0.35 —— 大致
            就是「下巴到肩线」的距离，既能盖住脖子过渡，又能保证肩膀以下
            的旋转量，等于半歪）。

    Returns:
        与输入同尺寸、同通道数的图像（超出画布的部分被裁掉）。
    """
    if image is None or (abs(angle) < 0.01 and abs(body_shear_deg) < 0.2):
        return image
    h, w = image.shape[:2]
    x, y, fw, fh = (float(v) for v in face_rect[:4])
    if fw <= 1 or fh <= 1:
        return image

    cx = x + fw * 0.5
    # 旋转轴放在下巴：往下就是脖子/肩膀，衰减从这里开始
    cy = y + fh * 0.98
    fade = max(fh * 0.35, fh * fade_bottom)

    # 画布外扩：保证旋转后头顶/耳侧不被切掉
    rad = np.radians(abs(angle))
    reach = max(abs(cy), abs(h - cy)) + w * 0.5
    pad = int(np.ceil(np.sin(rad) * reach)) + 6
    four_ch = image.ndim == 3 and image.shape[2] == 4
    if pad > 0:
        if four_ch:
            # BGRA：画布外必须是全透明，不能把边缘颜色复制出去，否则人像
            # 外侧会多出一圈半透明的"鬼影"
            padded = cv2.copyMakeBorder(
                image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0)
            )
        else:
            # 实心照片：用边缘复制，避免旋转后四角出现黑三角
            padded = cv2.copyMakeBorder(
                image, pad, pad, pad, pad, cv2.BORDER_REPLICATE
            )
    else:
        padded = image.copy()

    ph, pw = padded.shape[:2]
    cx_p, cy_p = cx + pad, cy + pad

    rows = np.arange(ph, dtype=np.float32)[:, None] - cy_p
    # 逐行权重：1（头部）→ 0（肩膀）；用 smoothstep 让过渡带没有折角
    t = np.clip(rows / fade, 0.0, 1.0)                     # 轴上方恒 0，轴下渐增
    weight = 1.0 - (t * t * (3.0 - 2.0 * t))
    weight = np.broadcast_to(weight, (ph, pw)).astype(np.float32)

    # 符号约定：remap 的 map 是「目标像素 -> 源像素」，把 A = R(θ) 代进去，
    # 画面内容实际转的是 A⁻¹ = R(−θ)。所以真正要画面转 −angle 时，这里必须
    # roll 2.93° 转完变 6.86°）。
    angle_row = np.radians(-angle) * weight                # 每行实际旋转角（弧度）
    cos_a, sin_a = np.cos(angle_row), np.sin(angle_row)

    xs = np.arange(pw, dtype=np.float32)[None, :] - cx_p
    ys = rows.astype(np.float32)
    map_x = (cx_p + xs * cos_a - ys * sin_a).astype(np.float32)
    map_y = (cy_p + xs * sin_a + ys * cos_a).astype(np.float32)

    # 肩线拉平：原片身体本身就歪时（人没站直），只转头会留下「头正身歪」。
    # 在颈部以下做垂直剪切（不是旋转，不改变左右宽度、不移动中轴），把
    # 左右肩的高度差抹平 —— 这正是证件照修图里"拉平双肩"的手法，对构图的
    # 破坏远小于再转半张图。
    if abs(body_shear_deg) > 0.2:
        # shear 必须显式转 float，否则 numpy 标量会把 float32 的 map_y 提升成
        # float64；cv2.remap 要求 map 与源同为 CV_32F，类型不符会直接输出
        # 整幅黑图（只剩零星噪点），且不报错。
        shear = float(np.tan(np.radians(body_shear_deg)))
        body_w = 1.0 - weight                       # 颈部以上 0，肩膀以下 1
        map_y = map_y + body_w * xs * shear

    # remap 的地图必须和源图像同精度（CV_32FC1），否则 OpenCV 不报错但输出
    # 垃圾；这里统一收口，避免上面任何一步运算把 dtype 提升成 float64。
    map_x = np.ascontiguousarray(map_x, dtype=np.float32)
    map_y = np.ascontiguousarray(map_y, dtype=np.float32)

    # 颜色按预乘 alpha 重采样，避免透明边缘混出黑边
    if padded.ndim == 3 and padded.shape[2] == 4:
        norm = padded.astype(np.float32) / 255.0
        alpha = norm[:, :, 3:4]
        premul = np.concatenate([norm[:, :, :3] * alpha, alpha], axis=2)
        out = cv2.remap(premul, map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = out[:, :, 3:4]
        out[:, :, :3] = np.divide(out[:, :, :3], a, out=np.zeros_like(out[:, :, :3]),
                                 where=a > 1e-4)
        out = np.uint8(np.clip(np.rint(out * 255.0), 0, 255))
    else:
        if padded.ndim == 2:
            src = padded[:, :, None]
        else:
            src = padded
        # 照片是实心的，越界像素用「复制边缘」而不是黑色：剪切会让身体左右
        # 两侧略微探出补齐边界，填黑就会在肩侧留下一条黑边。
        out = cv2.remap(src.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        out = np.uint8(np.clip(np.rint(out), 0, 255))

    return out[pad:pad + h, pad:pad + w]


def measure_shoulder_line(bgra: np.ndarray, face_rect,
                          info: Optional[dict] = None):
    """量肩线倾角，返回 (tilt_deg, y_shoulder, gap_px)。

    tilt_deg 正=画面右肩偏低（右顶行更大），负=右肩偏高；gap_px 是左右顶行
    的高度差（负数表示右肩更高）。

    不设「带内起伏过大就判失败」：肩线本来就斜的照片，带内起伏大正是
    「歪」本身。

    返回 (0.0, 0.0, 0.0) 表示确实量不到（人像太小 / 单侧没有肩）。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return 0.0, 0.0, 0.0
    h, w = bgra.shape[:2]
    x, y, fw, fh = (float(v) for v in face_rect[:4])
    if fw <= 1 or fh <= 1:
        return 0.0, 0.0, 0.0
    chin = y + fh * 0.95
    alpha = bgra[:, :, 3] > 127
    tops = np.full(w, -1, dtype=np.int32)
    for xx in range(w):
        col = np.flatnonzero(alpha[:, xx])
        if col.size:
            tops[xx] = int(col[0])
    lo = chin + fh * 0.02
    hi = min(float(h - 1), chin + fh * 0.95)
    valid = (tops >= lo) & (tops <= hi)
    xs = np.flatnonzero(valid)
    if xs.size < 10:
        return 0.0, 0.0, 0.0
    cx = x + fw * 0.5
    left = xs[xs < cx - fw * 0.12]
    right = xs[xs > cx + fw * 0.12]
    if left.size < 4 or right.size < 4:
        return 0.0, 0.0, 0.0
    lx, ly = float(np.median(left)), float(np.median(tops[left]))
    rx, ry = float(np.median(right)), float(np.median(tops[right]))
    dx = rx - lx
    if dx < fw * 0.5:
        return 0.0, 0.0, 0.0
    tilt = float(np.degrees(np.arctan((ry - ly) / max(1.0, dx))))
    if info is not None:
        info.update(y_shoulder=(ly + ry) / 2.0, left_top=ly, right_top=ry,
                    n_cols=int(xs.size), gap_px=ry - ly)
    return tilt, (ly + ry) / 2.0, ry - ly



def level_shoulder_warp(image: np.ndarray, face_rect, tilt_deg: float,
                        y_shoulder: Optional[float] = None,
                        ramp_fh: float = 0.60) -> np.ndarray:
    """把肩线拉平的垂直 warp：底边保持水平、中轴不移动、脖子不拉伸。

    位移 d(y,x) = w(y)·(x−cx)·tan(tilt)：只改每行的取样高度，越靠两侧位移
    越大，正好抹平肩线高度差。w(y) 在肩线行（y_shoulder，由
    estimate_shoulder_tilt_v2 实测给出）升到 1、在画幅底部前衰减回 0 ——
    底边因此保持水平（整体剪切会把底边剪斜，留下楔形空隙），中段躯干
    只有肉眼难辨的平缓弯曲。

    Args:
        image: BGR 或 BGRA。
        face_rect: (x, y, w, h)。
        tilt_deg: estimate_shoulder_tilt_v2 的返回值，按同符号传入即拉平。
        y_shoulder: 肩线行；缺省时退化为下巴之下 ramp_fh 个脸高。
        ramp_fh: 无 y_shoulder 时的权重满值位置（下巴之下几个脸高）。
    """
    if image is None or abs(tilt_deg) < 0.2:
        return image
    h, w = image.shape[:2]
    x, y, fw, fh = (float(v) for v in face_rect[:4])
    if fw <= 1 or fh <= 1:
        return image
    chin = y + fh * 0.98
    if y_shoulder is None:
        # 手动微调（肩膀调整）走这条：权重在下巴下方 ramp_fh 个脸高内就拉满，
        # 否则默认 0.60 会把满值放到接近画幅底部，肩线那一带只拿到三成位移，
        # 界面上给 6° 看起来几乎没动。
        y1 = chin + fh * ramp_fh
    else:
        y1 = float(np.clip(y_shoulder, chin + fh * 0.10, h - 2.0))
    y0 = chin - fh * 0.05
    y2 = y1 + 0.45 * max(1.0, (h - 1) - y1)

    def _smooth(t):
        t = np.clip(t, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    rows = np.arange(h, dtype=np.float32)
    w_up = _smooth((rows - y0) / max(1.0, y1 - y0))
    w_dn = 1.0 - _smooth((rows - y2) / max(1.0, (h - 1) - y2))
    wrow = (w_up * w_dn)[:, None].astype(np.float32)
    xs = np.arange(w, dtype=np.float32)[None, :] - (x + fw * 0.5)
    map_y = rows[:, None] + wrow * xs * float(np.tan(np.radians(tilt_deg)))
    map_x = np.broadcast_to(
        np.arange(w, dtype=np.float32)[None, :], (h, w)).copy()
    map_x = np.ascontiguousarray(map_x, dtype=np.float32)
    map_y = np.ascontiguousarray(map_y, dtype=np.float32)
    if image.ndim == 3 and image.shape[2] == 4:
        norm = image.astype(np.float32) / 255.0
        a = norm[:, :, 3:4]
        premul = np.concatenate([norm[:, :, :3] * a, a], axis=2)
        # 边缘不能填透明黑：位移在左右两端最大，取样会越界，越界处若给
        # (0,0,0,0)，负角度那一侧底部就会缺一块（实测左下角一个黑方块）。
        # 用 REPLICATE 沿边缘延一段衣料，视觉上就是衣服继续铺到边线。
        out = cv2.remap(premul, map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        al = out[:, :, 3:4]
        out[:, :, :3] = np.divide(out[:, :, :3], al,
                                  out=np.zeros_like(out[:, :, :3]),
                                  where=al > 1e-4)
        return np.uint8(np.clip(np.rint(out * 255.0), 0, 255))
    src = image if image.ndim == 3 else image[:, :, None]
    out = cv2.remap(src.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    out = np.uint8(np.clip(np.rint(out), 0, 255))
    return out if image.ndim == 3 else out[:, :, 0]
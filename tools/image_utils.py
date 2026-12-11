#!/usr/bin/env python
# -*- coding: utf-8 -*-
from PIL import Image
import io
import numpy as np
import cv2


def save_image_dpi_to_bytes(image: np.ndarray, dpi: int = 300):
    """
    设置图像的DPI（每英寸点数）并返回字节流

    :param image: numpy.ndarray, 输入的图像数组
    :param dpi: int, 要设置的DPI值，默认为300
    """
    image = Image.fromarray(image)
    # 创建一个字节流对象
    byte_stream = io.BytesIO()
    # 将图像保存到字节流
    image.save(byte_stream, format="PNG", dpi=(dpi, dpi))
    # 获取字节流的内容
    image_bytes = byte_stream.getvalue()

    return image_bytes


def resize_image_to_kb(
    input_image, target_size_kb: int, dpi: int = 300, format: str = "jpg"
):
    """把图片编码成指定格式并压缩到目标 KB，不足时在文件末尾补零。

    三种格式用不同压缩策略：
      - JPG：有损质量从 95 递减到 1，4:4:4（与常规输出同口径）；
      - WEBP：有损质量从 95 递减到 1（method=6），无 DPI 元字段；
      - PNG：无损格式没有 quality 参数，先试真彩色，超限则用调色板
        从 256 色逐级降到 4 色；证件照底色单一，降色几乎不影响观感。

    :param format: 输出格式 jpg/jpeg/webp/png（大小写不敏感），默认 jpg
    :raises ValueError: 目标 KB 小于该图在所选格式下的压缩下限
    """
    if isinstance(input_image, np.ndarray):
        image = Image.fromarray(input_image)
    else:
        image = input_image

    if image.mode not in ("RGB", "P"):
        image = image.convert("RGB")

    fmt = (format or "jpg").lower()
    pil_format = {"jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP",
                  "png": "PNG"}.get(fmt)
    if pil_format is None:
        raise ValueError(f"不支持的输出格式：{format}")

    target_size = target_size_kb * 1024
    quality = 95
    colors = 256
    last_bytes = b""

    while True:
        byte_stream = io.BytesIO()
        if pil_format == "JPEG":
            # 不用 optimize=True：PIL 在高画质+复杂图像时会抛
            # "broken data stream"，导致还没走到质量下限就异常退出；
            # subsampling=0（4:4:4）保留，避免蓝底与肤色轮廓出现色边。
            image.save(byte_stream, format="JPEG", quality=quality,
                       subsampling=0, dpi=(dpi, dpi))
        elif pil_format == "WEBP":
            # WebP 没有通用 DPI 元数据字段，dpi 不写入文件
            image.save(byte_stream, format="WEBP", quality=quality, method=6)
        else:
            # PNG：真彩色先行（无质量参数），超限后逐级量化降色数
            out = image.quantize(colors=colors, method=Image.FASTOCTREE) \
                if colors < 256 else image
            out.save(byte_stream, format="PNG", dpi=(dpi, dpi), optimize=True)
        image_bytes = byte_stream.getvalue()
        last_bytes = image_bytes

        if len(image_bytes) <= target_size:
            if len(image_bytes) < target_size:
                image_bytes += b"\x00" * (target_size - len(image_bytes))
            return image_bytes

        # 当前格式已压到极限：JPG/WEBP 质量 1，PNG 色数 4
        exhausted = (quality == 1) if pil_format != "PNG" else (colors <= 4)
        if exhausted:
            minimum_kb = int(np.ceil(len(image_bytes) / 1024))
            raise ValueError(
                f"目标KB过小，当前图片用{fmt.upper()}格式只能最低{minimum_kb}KB"
            )

        if pil_format == "PNG":
            colors = colors // 2 if colors > 8 else 4
        else:
            quality = quality - 5 if quality > 5 else 1


def hex_to_rgb(value):
    if not isinstance(value, str) or len(value) != 7 or value[0] != "#":
        raise ValueError("颜色格式无效")
    try:
        return tuple(int(value[index : index + 2], 16) for index in (1, 3, 5))
    except ValueError:
        raise ValueError("颜色格式无效")


def generate_gradient(start_color, width, height, mode="updown"):
    # 定义背景颜色
    end_color = (255, 255, 255)  # 白色

    # 创建一个空白图像（start_color 是 BGR：start_color[0]=B, [1]=G, [2]=R）
    b_grad = np.zeros((height, width), dtype=int)
    g_grad = np.zeros((height, width), dtype=int)
    r_grad = np.zeros((height, width), dtype=int)

    if mode == "updown":
        # 生成上下渐变色
        for y in range(height):
            b_ch = int(
                (y / height) * end_color[0] + ((height - y) / height) * start_color[0]
            )
            g_ch = int(
                (y / height) * end_color[1] + ((height - y) / height) * start_color[1]
            )
            r_ch = int(
                (y / height) * end_color[2] + ((height - y) / height) * start_color[2]
            )
            b_grad[y, :] = b_ch
            g_grad[y, :] = g_ch
            r_grad[y, :] = r_ch

    else:
        # 生成中心渐变色
        img = np.zeros((height, width, 3))
        # 定义椭圆中心和半径
        center = (width // 2, height // 2)
        end_axies = max(height, width)
        # 定义渐变色
        end_color = (255, 255, 255)
        # 绘制椭圆
        for y in range(end_axies):
            axes = (end_axies - y, end_axies - y)
            b_ch = int(
                (y / end_axies) * end_color[0]
                + ((end_axies - y) / end_axies) * start_color[0]
            )
            g_ch = int(
                (y / end_axies) * end_color[1]
                + ((end_axies - y) / end_axies) * start_color[1]
            )
            r_ch = int(
                (y / end_axies) * end_color[2]
                + ((end_axies - y) / end_axies) * start_color[2]
            )

            cv2.ellipse(img, center, axes, 0, 0, 360, (b_ch, g_ch, r_ch), -1)
        b_grad, g_grad, r_grad = cv2.split(np.uint8(img))

    # 返回 (B, G, R) —— 调用方按 b2, g2, r2 解包
    return b_grad, g_grad, r_grad


def add_background(input_image, bgr=(0, 0, 0), mode="pure_color"):
    """
    本函数的功能为为透明图像加上背景。
    :param input_image: numpy.array(4 channels), 透明图像
    :param bgr: tuple, 合成纯色底时的 BGR 值
    :param new_background: numpy.array(3 channels)，合成自定义图像底时的背景图
    :return: output: 合成好的输出图像
    """
    height, width = input_image.shape[0], input_image.shape[1]
    try:
        b, g, r, a = cv2.split(input_image)
    except ValueError:
        raise ValueError(
            "The input image must have 4 channels. 输入图像必须有4个通道，即透明图像。"
        )

    a_cal = a / 255
    # 前景通道统一转 int：中心渐变分支的 b2/g2/r2 是 uint8，若前景也保持
    # uint8，(b - b2) 在前景比背景暗时会回绕溢出（负数 wraps 成大数），
    # 半透明边缘就出现红/彩边。转 int 后减法不溢出，三种模式口径一致。
    b = b.astype(int)
    g = g.astype(int)
    r = r.astype(int)
    # 显式把 "solid" 认成纯色填充。
    if mode in ("pure_color", "solid"):
        # 纯色填充
        b2 = np.full([height, width], bgr[0], dtype=int)
        g2 = np.full([height, width], bgr[1], dtype=int)
        r2 = np.full([height, width], bgr[2], dtype=int)
    elif mode == "updown_gradient":
        b2, g2, r2 = generate_gradient(bgr, width, height, mode="updown")
    else:
        b2, g2, r2 = generate_gradient(bgr, width, height, mode="center")

    output = cv2.merge(
        ((b - b2) * a_cal + b2, (g - g2) * a_cal + g2, (r - r2) * a_cal + r2)
    )

    return output


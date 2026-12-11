#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_save.py — 图片保存工具

功能
----
  · 按扩展名选择格式（.jpg/.jpeg → JPG，.webp → WEBP，其他 → PNG）
  · 正确转换通道：cv2 是 BGR，PIL 是 RGB
  · JPG 无 alpha，透明区用指定底色合成（默认白），否则会变黑

用法
----
    from batch_save import save_image_format_aware

    # 输入为 cv2 风格的 BGRA/BGR（本工程所有图像均来自 cv2）
    save_image_format_aware(rgba_image_bgra, r"输出\照片.jpg", dpi=300)
    save_image_format_aware(bgr_image,     r"输出\照片.png", dpi=300)

通道约定
--------
    3 通道输入一律按 **cv2 BGR** 解释（内部统一翻转到 PIL 的 RGB）。
    本模块不接受 PIL 风格的 RGB 三通道数组：若误传 RGB，红蓝会互换。
    本工程内所有图像都来自 cv2/main pipeline，均满足该约定。
"""

from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image


def _bg_to_rgb(
    img_bgra: np.ndarray, background: tuple = (255, 255, 255)
) -> "Image.Image":
    """
    将 OpenCV 风格 BGRA/BGR 转为 PIL 的 RGB Image。

    如果输入是 4 通道 BGRA，需要先把 alpha 通道与背景合成，
    因为 PIL 的 RGB 模式不接受 alpha；JPG 也不支持 alpha。
    """
    # 处理 alpha：把透明区域按指定背景色合成
    if img_bgra.shape[2] == 4:
        alpha = img_bgra[:, :, 3:4].astype(np.float32) / 255.0
        bgr_3 = img_bgra[:, :, :3].astype(np.float32)
        # 背景色按 BGR 拆（因为输入是 cv2 风格）
        bg_bgr = np.array(
            [background[2], background[1], background[0]], dtype=np.float32
        ).reshape(1, 1, 3)
        # 标准 alpha 合成
        composited = bgr_3 * alpha + bg_bgr * (1.0 - alpha)
        composited = np.clip(composited, 0, 255).astype(np.uint8)
    else:
        composited = img_bgra[:, :, :3].astype(np.uint8)

    # cv2 是 BGR 顺序，PIL 需要 RGB
    rgb = cv2_bgr_to_rgb(composited)
    return Image.fromarray(rgb, mode="RGB")


def cv2_bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    """安全地把 BGR 转成 RGB，避免直接修改原数组。"""
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return rgb


def save_image_format_aware(
    image: np.ndarray,
    output_image_path: str,
    dpi: int = 300,
    jpeg_quality: int = 95,
    jpeg_background: tuple = (255, 255, 255),
) -> bytes:
    """
    保存图像，自动根据扩展名选择格式。

    :param image: numpy.ndarray，cv2 风格
        - 4 通道 BGRA（含 alpha）：与背景合成后转 RGB
        - 3 通道 BGR：直接翻转通道到 RGB
        **不支持 PIL 风格 RGB 输入**（会红蓝反色），本工程内不存在这种输入。
    :param output_image_path: 输出路径，扩展名决定格式
    :param dpi: 目标 DPI
    :param jpeg_quality: JPG 质量 (1-100)
    :param jpeg_background: JPG 无 alpha 时使用的合成背景色（RGB）
    :return: 保存的字节流
    """
    if image is None:
        raise ValueError("image 不能为空")

    # 判定格式
    ext = os.path.splitext(output_image_path)[1].lower()
    is_jpeg = ext in (".jpg", ".jpeg")
    is_webp = ext == ".webp"

    # 4 通道：需要 alpha 合成
    if image.ndim == 3 and image.shape[2] == 4:
        pil_img = _bg_to_rgb(image, background=jpeg_background)
    else:
        # 3 通道：一律按 cv2 的 BGR 解释（本工程所有图像都来自 cv2）。
        # 不接受 PIL 风格的 RGB 数组——那样会被当成 BGR 再翻一次，红蓝互换。
        rgb = cv2_bgr_to_rgb(image[:, :, :3])
        pil_img = Image.fromarray(rgb, mode="RGB")

    if is_jpeg:
        pil_img = pil_img.convert("RGB")
        stream = io.BytesIO()
        # 全分辨率、色度只有一半），而证件照正好是「高饱和蓝底 + 肤色轮廓」
        # 这种色度剧烈跳变的内容 —— 色度被降采样后，轮廓外会多出 1~2px 的
        # 偏色镶边（放大看就是毛边）。这里强制 4:4:4（subsampling=0），
        # 体积约 +20%，换来干净的轮廓。
        pil_img.save(
            stream,
            format="JPEG",
            quality=jpeg_quality,
            subsampling=0,
            optimize=True,
            dpi=(dpi, dpi),
        )
    elif is_webp:
        stream = io.BytesIO()
        # WEBP 用高质量有损 + method=6：体积明显小于 PNG，轮廓质量足够。
        # WebP 没有通用 DPI 元数据字段，「像素密度」选项对其不写入文件。
        pil_img.save(
            stream,
            format="WEBP",
            quality=jpeg_quality,
            method=6,
        )
    else:
        stream = io.BytesIO()
        pil_img.save(stream, format="PNG", dpi=(dpi, dpi))

    data = stream.getvalue()

    # 写入文件
    out_dir = os.path.dirname(os.path.abspath(output_image_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(output_image_path, "wb") as f:
        f.write(data)

    return data


def save_image_to_kb(
    image: np.ndarray,
    output_image_path: str,
    target_size_kb: int,
    dpi: int = 300,
    format: str = None,
) -> bytes:
    """按 Web 端同口径把图片压到指定 KB，写入指定格式文件。

    压缩算法直接复用 ``tools.image_utils.resize_image_to_kb``，因此与 Web 端
    「目标KB」输出完全同口径。区别在于本函数接受 cv2 的 BGRA/BGR 输入：先用
    ``_bg_to_rgb`` 合成白底并转成正确的 RGB，避免 BGRA 直接交给 PIL 造成
    红蓝通道对调。

    :param image: cv2 风格的 BGRA 或 BGR ndarray
    :param output_image_path: 输出路径
    :param target_size_kb: 目标大小，单位 KB（1 KB = 1024 字节）
    :param dpi: JPG/PNG 元数据 DPI（WEBP 不写入）
    :param format: 输出格式 jpg/jpeg/webp/png；缺省时按输出路径后缀推断
    :return: 写入文件的字节流
    :raises ValueError: 目标 KB 低于该图压缩下限，由 resize_image_to_kb 抛出
    """
    from tools.image_utils import resize_image_to_kb

    if image is None:
        raise ValueError("image 不能为空")
    if format is None:
        ext = os.path.splitext(output_image_path)[1].lower().lstrip(".")
        format = ext or "jpg"
    if image.ndim == 3 and image.shape[2] == 4:
        pil_rgb = _bg_to_rgb(image, background=(255, 255, 255))
    else:
        pil_rgb = Image.fromarray(cv2_bgr_to_rgb(image[:, :, :3]), mode="RGB")

    data = resize_image_to_kb(pil_rgb, target_size_kb, dpi=dpi, format=format)
    out_dir = os.path.dirname(os.path.abspath(output_image_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(output_image_path, "wb") as f:
        f.write(data)
    return data
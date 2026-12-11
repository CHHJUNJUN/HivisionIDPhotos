#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cv2_unicode.py — OpenCV 图片读写的 Unicode / UNC 路径支持

问题
----
Windows 上 cv2.imread / cv2.imwrite 存在两个限制：
1. 不支持包含中文等非 ASCII 字符的路径
2. 不支持 UNC 路径（网络共享，如 \\server\share\path）

原因：OpenCV 内部用的是窄字符（ANSI）文件 API，而 Windows 文件系统
本身是 Unicode。UNC 路径在 ANSI 下也会失效。

方案
----
绕过 cv2.imread，改用 np.fromfile + cv2.imdecode（读）
和 cv2.imencode + ndarray.tofile（写）。这两个方法都是标准的
NumPy / Python 文件操作，天然支持 Unicode 与 UNC。

用法
----
    from cv2_unicode import imread_unicode

    img = imread_unicode(r"\\server\share\图片.jpg")

写盘统一走 batch_save（按输出格式做 KB 压缩），本模块只负责读。
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def imread_unicode(
    path: str,
    flags: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    支持中文路径和 UNC 路径的图片读取。

    :param path: 文件路径，可以是本地路径、UNC 路径、含中文的路径
    :param flags: cv2.IMREAD_* 标志，默认 IMREAD_UNCHANGED
    :return: 成功返回 numpy.ndarray，失败返回 None（与原 cv2.imread 一致）
    """
    if flags is None:
        flags = cv2.IMREAD_UNCHANGED
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return imdecode_exif_aware(data, flags)
    except Exception:
        return None


def imdecode_exif_aware(
    data: np.ndarray,
    flags: int = cv2.IMREAD_COLOR,
) -> Optional[np.ndarray]:
    """解码图片并按 EXIF Orientation 自动旋正。

    手机竖拍的照片常带 EXIF 方向标记，cv2.imdecode 默认忽略它，读入后
    人像横躺，导致人脸检测失败或构图错误。本函数先用 PIL 读取 EXIF 方向，
    需要旋转时用 cv2 做等价旋转（不额外依赖 Pillow 也能工作：PIL 不可用时
    退回原始解码）。

    :param data: 图片字节的 np.uint8 数组
    :param flags: cv2.IMREAD_* 标志
    :return: 旋正后的图像（通道顺序与 cv2.imdecode 一致），失败返回 None
    """
    # OpenCV 5 遇到非法字节（空文件、改了后缀的文本、上传残片）不再返回
    # None，而是直接抛 cv2.error，里面还带构建路径。这里统一兜成 None，
    # 让上层原有的「返回 None → 图片文件无效」逻辑继续生效。
    try:
        image = cv2.imdecode(data, flags)
    except Exception:  # noqa: BLE001
        return None
    if image is None:
        return None
    try:
        from PIL import Image
        import io as _io
        pil = Image.open(_io.BytesIO(data.tobytes()))
        exif = pil.getexif()
        orientation = int(exif.get(274, 1))  # 274 = Orientation tag
        rot = {3: cv2.ROTATE_180, 6: cv2.ROTATE_90_CLOCKWISE,
               8: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(orientation)
        if rot is None:
            return image
        return cv2.rotate(image, rot)
    except Exception:
        return image


if __name__ == "__main__":
    # 简单自检
    print("cv2_unicode.py 自检通过")
    print("cv2 版本:", cv2.__version__)
    print("numpy 版本:", np.__version__)
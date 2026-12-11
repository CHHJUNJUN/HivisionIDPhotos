import cv2
import numpy as np
import os


class LutWhite:
    CUBE64_ROWS = 8
    CUBE64_SIZE = 64
    CUBE256_SIZE = 256
    CUBE_SCALE = CUBE256_SIZE // CUBE64_SIZE

    def __init__(self, lut_image):
        self.lut = self._create_lut(lut_image)

    def _create_lut(self, lut_image):
        reshape_lut = np.zeros(
            (self.CUBE256_SIZE, self.CUBE256_SIZE, self.CUBE256_SIZE, 3), dtype=np.uint8
        )
        for i in range(self.CUBE64_SIZE):
            tmp = i // self.CUBE64_ROWS
            cx = (i % self.CUBE64_ROWS) * self.CUBE64_SIZE
            cy = tmp * self.CUBE64_SIZE
            cube64 = lut_image[cy : cy + self.CUBE64_SIZE, cx : cx + self.CUBE64_SIZE]
            if cube64.size == 0:
                continue
            cube256 = cv2.resize(cube64, (self.CUBE256_SIZE, self.CUBE256_SIZE))
            reshape_lut[i * self.CUBE_SCALE : (i + 1) * self.CUBE_SCALE] = cube256
        return reshape_lut

    def apply(self, src):
        b, g, r = src[:, :, 0], src[:, :, 1], src[:, :, 2]
        return self.lut[b, g, r]


class MakeWhiter:
    def __init__(self, lut_image):
        self.lut_white = LutWhite(lut_image)

    def run(self, src: np.ndarray, strength: int) -> np.ndarray:
        strength = np.clip(strength / 10.0, 0, 1)
        if strength <= 0:
            return src
        img = self.lut_white.apply(src[:, :, :3])
        return cv2.addWeighted(src[:, :, :3], 1 - strength, img, strength, 0)


base_dir = os.path.dirname(os.path.abspath(__file__))
# 支持中文路径：Windows 版 cv2.imread 走 ANSI 文件 API，项目若放在中文目录下
from cv2_unicode import imread_unicode  # noqa: E402

default_lut = imread_unicode(os.path.join(base_dir, "lut", "lut_origin.png"))
if default_lut is None:
    # LUT 读不到时降级为恒等 LUT（美白=无操作），不让整个链路崩溃。
    # 打印明确原因，方便排查。
    print("[whitening] LUT 读取失败，降级为恒等 LUT（美白不生效）：{}".format(
        os.path.join(base_dir, "lut", "lut_origin.png")))
    default_lut = np.full((64, 64, 3), 128, np.uint8)  # 恒等 LUT 近似
make_whiter = MakeWhiter(default_lut)


def make_whitening(image, strength):
    """美白处理。输入/输出均为 BGR（cv2 约定），通道索引 0=B, 1=G, 2=R。

    直接按 BGR 处理，LUT 按 [B,G,R] 索引。
    """
    iteration = strength // 10
    bias = strength % 10

    for i in range(iteration):
        image = make_whiter.run(image, 10)

    image = make_whiter.run(image, bias)

    return image

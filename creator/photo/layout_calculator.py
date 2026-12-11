#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
@File: layout_calculator.py
@IDE: pycharm
@Description:
    布局计算器
"""

import numpy as np
import cv2  # generate_layout_image 的缩放/旋转/裁切线分支用到


def _fit_grid(cell_w, cell_h, interval_w, interval_h, limit_w, limit_h,
              max_rows=3, max_cols=8):
    """固定间距下把 cell_w×cell_h 的照片塞进 limit_w×limit_h 的最大行列数。

    返回 (cols, rows, block_w, block_h)。行列数在各自上限内取「放得下」的
    最多张数；一张也放不下时 rows/cols 为 0、block 退回单图尺寸（与原
    judge_layout 的初值语义一致）。判据为严格小于，沿用原实现。
    """
    rows = 0
    for i in range(1, max_rows + 1):
        if cell_h * i + interval_h * (i - 1) < limit_h:
            rows = i
        else:
            break
    cols = 0
    for j in range(1, max_cols + 1):
        if cell_w * j + interval_w * (j - 1) < limit_w:
            cols = j
        else:
            break
    block_w = cell_w * cols + interval_w * (cols - 1) if cols else cell_w
    block_h = cell_h * rows + interval_h * (rows - 1) if rows else cell_h
    return cols, rows, block_w, block_h


def judge_layout(
    input_width,
    input_height,
    PHOTO_INTERVAL_W,
    PHOTO_INTERVAL_H,
    LIMIT_BLOCK_W,
    LIMIT_BLOCK_H,
):
    # 1.不转置排列（1 代表不转置排列）：
    layout_col_no_transpose, layout_row_no_transpose, centerBlockWidth_1, centerBlockHeight_1 = (
        _fit_grid(input_width, input_height,
                  PHOTO_INTERVAL_W, PHOTO_INTERVAL_H, LIMIT_BLOCK_W, LIMIT_BLOCK_H)
    )

    # 2.转置排列（2 代表转置排列）：单图转 90°，横纵尺寸互换后计数。
    layout_col_transpose, layout_row_transpose, centerBlockWidth_2, centerBlockHeight_2 = (
        _fit_grid(input_height, input_width,
                  PHOTO_INTERVAL_W, PHOTO_INTERVAL_H, LIMIT_BLOCK_W, LIMIT_BLOCK_H)
    )

    if layout_row_transpose * layout_col_transpose > layout_row_no_transpose * layout_col_no_transpose:
        layout_mode = (layout_col_transpose, layout_row_transpose, 2)
        return layout_mode, centerBlockWidth_2, centerBlockHeight_2
    else:
        layout_mode = (layout_col_no_transpose, layout_row_no_transpose, 1)
        return layout_mode, centerBlockWidth_1, centerBlockHeight_1


def generate_layout_array_grid(input_width, input_height, grid_rows, grid_cols,
                               LAYOUT_WIDTH=1795, LAYOUT_HEIGHT=1205):
    """按指定「行×列」居中排布，不转置、不自动增减张数。

    用于排版格式「无 / 2×2 / 3×3 / 4×4 / 自定义」中的网格精确出片，
    按「横向个数 × 纵向个数」依据照片尺寸等比缩放，整体在相纸横纵双向居中。
    网格放不下时等比缩小单图以适配画布。返回 (坐标数组, cell_w, cell_h)；
    cell 尺寸供 generate_layout_image 使用（需把单图缩放到该尺寸）。

    ⚠ 参数顺序与同文件的 generate_layout_array 相反：本函数先 input_width
    后 input_height，那个函数先 input_height 后 input_width。调用务必用关键字
    参数，避免横纵颠倒。
    """
    PHOTO_INTERVAL_H = 30
    PHOTO_INTERVAL_W = 30
    SIDES_INTERVAL_H = 50
    SIDES_INTERVAL_W = 70
    avail_w = LAYOUT_WIDTH - 2 * SIDES_INTERVAL_W - (grid_cols - 1) * PHOTO_INTERVAL_W
    avail_h = LAYOUT_HEIGHT - 2 * SIDES_INTERVAL_H - (grid_rows - 1) * PHOTO_INTERVAL_H
    # 每格可用空间 = 总可用空间 / 网格数，再除以单图尺寸得到缩放比。
    scale = min(avail_w / grid_cols / input_width, avail_h / grid_rows / input_height)
    cell_w = max(1, int(input_width * scale))
    cell_h = max(1, int(input_height * scale))
    block_w = grid_cols * cell_w + (grid_cols - 1) * PHOTO_INTERVAL_W
    block_h = grid_rows * cell_h + (grid_rows - 1) * PHOTO_INTERVAL_H
    # 整数取整后仍可能因浮点误差超出 1~2px，做一次收缩校正，确保落笔不越界。
    while (block_w > LAYOUT_WIDTH or block_h > LAYOUT_HEIGHT) and cell_w > 1 and cell_h > 1:
        cell_w -= 1
        cell_h -= 1
        block_w = grid_cols * cell_w + (grid_cols - 1) * PHOTO_INTERVAL_W
        block_h = grid_rows * cell_h + (grid_rows - 1) * PHOTO_INTERVAL_H
    x11 = (LAYOUT_WIDTH - block_w) // 2
    y11 = (LAYOUT_HEIGHT - block_h) // 2
    arr = []
    for j in range(grid_rows):
        for i in range(grid_cols):
            arr.append([x11 + i * (cell_w + PHOTO_INTERVAL_W),
                        y11 + j * (cell_h + PHOTO_INTERVAL_H)])
    return arr, cell_w, cell_h


def generate_layout_array(input_height, input_width, LAYOUT_WIDTH=1795, LAYOUT_HEIGHT=1205):
    """自动排版（无网格尺寸指定时使用）。

    ⚠ 参数顺序是 (高, 宽)，与同文件 generate_layout_array_grid 的 (宽, 高) 相反。
    现有 4 个调用点均用关键字参数，务必保持，不要改成位置传参以免横纵颠倒。

    照片一律正立，不为塞下更多张而把照片旋转 90°；
    张数仍取「转置计数 / 直排计数」中的多者，正立放不下则退回直排网格。
    """
    # 1.基础参数表
    PHOTO_INTERVAL_H = 30  # 证件照与证件照之间的垂直距离
    PHOTO_INTERVAL_W = 30  # 证件照与证件照之间的水平距离
    SIDES_INTERVAL_H = 50  # 证件照与画布边缘的垂直距离
    SIDES_INTERVAL_W = 70  # 证件照与画布边缘的水平距离
    LIMIT_BLOCK_W = LAYOUT_WIDTH - 2 * SIDES_INTERVAL_W
    LIMIT_BLOCK_H = LAYOUT_HEIGHT - 2 * SIDES_INTERVAL_H

    # 3.计算照片的 layout（列、行、横竖朝向）,证件照组成的中心区块的分辨率
    layout_mode, centerBlockWidth, centerBlockHeight = judge_layout(
        input_width,
        input_height,
        PHOTO_INTERVAL_W,
        PHOTO_INTERVAL_H,
        LIMIT_BLOCK_W,
        LIMIT_BLOCK_H,
    )
    # 4.转置网格能装下更多张时，张数取多者，但照片一律正立，不把照片
    #    旋转 90° 横躺排入（两寸照排六寸纸会整版横躺）；
    #    正立在画布上放不下则退回不转置网格。正立网格的
    #    间隙按均分放置（与 PIL 自排参考版一致：剩余空间均分到 n+1 个间隙）。
    if layout_mode[2] == 2:
        cols, rows = layout_mode[0], layout_mode[1]
        if rows * input_height <= LAYOUT_HEIGHT and cols * input_width <= LAYOUT_WIDTH:
            gap_x = (LAYOUT_WIDTH - cols * input_width) // (cols + 1)
            gap_y = (LAYOUT_HEIGHT - rows * input_height) // (rows + 1)
            typography_arr = [
                [gap_x + i * (input_width + gap_x),
                 gap_y + j * (input_height + gap_y)]
                for j in range(rows)
                for i in range(cols)
            ]
            return typography_arr, False
        # 正立放不下：退回不转置网格（该网格按固定间距必然放得下）
        cols, rows, centerBlockWidth, centerBlockHeight = _fit_grid(
            input_width, input_height,
            PHOTO_INTERVAL_W, PHOTO_INTERVAL_H, LIMIT_BLOCK_W, LIMIT_BLOCK_H,
        )
        layout_mode = (cols, rows, 1)

    # 5.开始排列组合（直排：居中区块 + 固定间距，既有排版行为不变）
    x11 = (LAYOUT_WIDTH - centerBlockWidth) // 2
    y11 = (LAYOUT_HEIGHT - centerBlockHeight) // 2
    typography_arr = []
    typography_rotate = False

    for j in range(layout_mode[1]):
        for i in range(layout_mode[0]):
            xi = x11 + i * input_width + i * PHOTO_INTERVAL_W
            yi = y11 + j * input_height + j * PHOTO_INTERVAL_H
            typography_arr.append([xi, yi])

    return typography_arr, typography_rotate


def generate_layout_image(
    input_image, typography_arr, typography_rotate, width=295, height=413, 
    crop_line:bool=False,
    LAYOUT_WIDTH=1795, 
    LAYOUT_HEIGHT=1205,
):
  
    # 创建一个白色背景的空白画布
    white_background = np.zeros([LAYOUT_HEIGHT, LAYOUT_WIDTH, 3], np.uint8)
    white_background.fill(255)
    
    # 如果输入图像的高度不等于指定高度，则调整图像大小
    if input_image.shape[0] != height:
        input_image = cv2.resize(input_image, (width, height))
    
    # 如果需要旋转排版，则对图像进行转置和垂直镜像
    if typography_rotate:
        input_image = cv2.transpose(input_image)
        input_image = cv2.flip(input_image, 0)  # 0 表示垂直镜像

        # 交换高度和宽度
        height, width = width, height
    
    # 将图像按照排版数组中的位置放置到白色背景上
    for arr in typography_arr:
        locate_x, locate_y = arr[0], arr[1]
        white_background[locate_y : locate_y + height, locate_x : locate_x + width] = (
            input_image
        )

    if crop_line:
        # 添加裁剪线
        line_color = (200, 200, 200)  # 浅灰色
        line_thickness = 1

        # 初始化裁剪线位置列表
        vertical_lines = []
        horizontal_lines = []

        # 根据排版数组添加裁剪线
        for arr in typography_arr:
            x, y = arr[0], arr[1]
            if x not in vertical_lines:
                vertical_lines.append(x)
            if x + width not in vertical_lines:
                vertical_lines.append(x + width)
            if y not in horizontal_lines:
                horizontal_lines.append(y)
            if y + height not in horizontal_lines:
                horizontal_lines.append(y + height)

        # 绘制垂直裁剪线
        for x in vertical_lines:
            cv2.line(white_background, (x, 0), (x, LAYOUT_HEIGHT), line_color, line_thickness)

        # 绘制水平裁剪线
        for y in horizontal_lines:
            cv2.line(white_background, (0, y), (LAYOUT_WIDTH, y), line_color, line_thickness)

    # 返回排版后的图像
    return white_background

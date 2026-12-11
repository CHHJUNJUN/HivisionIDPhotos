#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
@File: context.py
@IDE: pycharm
@Description:
    证件照创建上下文类，用于同步信息
"""
from typing import Optional, Callable, Tuple
import numpy as np

from .unify_config import STRICT_UNIFY, top_range, FACE_AREA_RATIO, HEAD_HEIGHT_RATIO


class Params:
    def __init__(
        self,
        size: Tuple[int, int] = (413, 295),
        change_bg_only: bool = False,
        crop_only: bool = False,
        head_measure_ratio: float = FACE_AREA_RATIO,
        head_height_ratio: float = HEAD_HEIGHT_RATIO,
        head_top_range: Tuple[float, float] = None,
        face: Tuple[int, int, int, int] = None,
        whitening_strength: int = 0,
        brightness_strength: int = 0,
        contrast_strength: int = 0,
        sharpen_strength: int = 0,
        saturation_strength: int = 0,
        face_alignment: bool = False,
        strict_unify: bool = STRICT_UNIFY,
        head_center_height: Optional[float] = None,
        red_eye: bool = False,
        auto_wb: bool = False,
    ):
        self.__strict_unify = strict_unify
        self.__head_center_height = head_center_height
        self.__size = size
        self.__change_bg_only = change_bg_only
        self.__crop_only = crop_only
        self.__head_measure_ratio = head_measure_ratio
        self.__head_height_ratio = head_height_ratio
        self.__head_top_range = head_top_range if head_top_range is not None else top_range()
        self.__face = face
        self.__whitening_strength = whitening_strength
        self.__brightness_strength = brightness_strength
        self.__contrast_strength = contrast_strength
        self.__sharpen_strength = sharpen_strength
        self.__saturation_strength = saturation_strength
        self.__face_alignment = face_alignment
        self.__red_eye = red_eye
        self.__auto_wb = auto_wb

    @property
    def size(self):
        return self.__size

    @property
    def change_bg_only(self):
        return self.__change_bg_only

    @property
    def head_measure_ratio(self):
        return self.__head_measure_ratio

    @property
    def head_height_ratio(self):
        return self.__head_height_ratio

    @property
    def head_top_range(self):
        return self.__head_top_range

    @property
    def crop_only(self):
        return self.__crop_only

    @property
    def face(self):
        return self.__face

    @property
    def whitening_strength(self):
        return self.__whitening_strength

    @property
    def brightness_strength(self):
        return self.__brightness_strength

    @property
    def contrast_strength(self):
        return self.__contrast_strength

    @property
    def sharpen_strength(self):
        return self.__sharpen_strength

    @property
    def saturation_strength(self):
        return self.__saturation_strength

    @property
    def face_alignment(self):
        return self.__face_alignment

    @property
    def red_eye(self):
        """红眼消除开关。"""
        return self.__red_eye

    @property
    def auto_wb(self):
        """自动白平衡开关。"""
        return self.__auto_wb

    @property
    def strict_unify(self):
        """是否启用严格像素级人像统一（见 photo.strict_adjuster）。"""
        return self.__strict_unify

    @property
    def head_center_height(self):
        """人脸中心在画布高度上的比例；None 表示纵向位置改由 head_top_range 决定。

        两个参数占的是同一个自由度（人像纵向位置），只能二选一：给了本参数就
        按脸中心定位，忽略头顶留白；留 None 就按头顶留白定位。
        """
        return self.__head_center_height


class Result:
    def __init__(
        self,
        standard: np.ndarray,
        hd: np.ndarray,
        matting: np.ndarray,
        clothing_params: Optional[dict],
        typography_params: Optional[dict],
        face: Optional[Tuple[int, int, int, int, float]],
    ):
        self.standard = standard
        self.hd = hd
        self.matting = matting
        self.clothing_params = clothing_params
        """
        服装参数，仅换底时为 None
        """
        self.typography_params = typography_params
        """
        排版参数，仅换底时为 None
        """
        self.face = face

    def __iter__(self):
        return iter(
            [
                self.standard,
                self.hd,
                self.matting,
                self.clothing_params,
                self.typography_params,
                self.face,
            ]
        )


class Context:
    def __init__(self, params: Params):
        self.params: Params = params
        """
        证件照处理参数
        """
        self.origin_image: Optional[np.ndarray] = None
        """
        输入的原始图像，处理时会进行resize，长宽不一定等于输入图像
        """
        self.processing_image: Optional[np.ndarray] = None
        """
        当前正在处理的图像
        """
        self.matting_image: Optional[np.ndarray] = None
        """
        人像抠图结果
        """
        self.matting_guard_note: str = ""
        self.residue_clean_note: str = ""
        self.kill_bg_bleed: bool = True
        """
        本次处理是否清理轮廓内背景透出（Web 端「背景透出清理」开关，
        由 IDCreator.__call__ 的 kill_bg_bleed 参数写入，默认跟随全局配置）
        """
        self.foreground_recover_note: str = ""
        self.hair_clean_note: str = ""
        self.shoulder_repair_note: str = ""
        """
        抠图质量门禁的处理说明（空串表示没有触发兜底），供上层写日志用
        """
        self.face: dict = dict(rectangle=None, roll_angle=None)
        """
        人脸检测结果，大于一个人脸时已在上层抛出异常
        rectangle: 人脸矩形框，包含 x1, y1, width, height 的坐标, x1, y1 为左上角坐标, width, height 为矩形框的宽度和高度
        roll_angle: 人脸偏转角度，以眼睛为标准，计算的人脸偏转角度，用于人脸矫正
        """
        self.result: Optional[Result] = None
        """
        证件照处理结果
        """
        self.align_info: Optional[dict] = None
        """
        人脸矫正信息，仅当 align_face 为 True 时存在
        """
        self.birefnet_tried: bool = False
        """
        本张图是否已经尝试过 birefnet 重抠（质量门禁 / 对称重抠共用）。
        birefnet 一次加载+推理 15~20s，同一张图里两个分支不该各试一次；
        门禁试过并被拒绝的，对称重抠分支直接跳过。
        """


ContextHandler = Optional[Callable[[Context], None]]

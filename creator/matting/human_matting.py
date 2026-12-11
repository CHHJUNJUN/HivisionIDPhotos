#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
@File: human_matting.py
@IDE: pycharm
@Description:
    人像抠图
"""
from threading import Lock
import numpy as np
from PIL import Image
import onnxruntime
from .tensor_utils import NNormalize, NTo_Tensor, NUnsqueeze
from ..context import Context
from tools.exceptions import FaceError
from tools.model_files import get_model_files
import cv2
import os
from time import time


CREATOR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(CREATOR_DIR, "models")

MODEL_PATHS = {
    "hivisionModnet": os.path.join(
        MODEL_DIR, "hivisionModnet", "hivision_modnet.onnx"
    ),
    "modnetPhotographic": os.path.join(
        MODEL_DIR,
        "modnetPhotographic",
        "modnet_photographic_portrait_matting.onnx",
    ),
    "rmbg": os.path.join(MODEL_DIR, "rmbg", "rmbg-1.4.onnx"),
    "silueta": os.path.join(MODEL_DIR, "silueta", "silueta.onnx"),
    "birefnet": os.path.join(
        MODEL_DIR, "birefnet", "birefnet-v1-lite.onnx"
    ),
    "ppMattingV2": os.path.join(
        MODEL_DIR, "ppMattingV2", "ppmattingv2-stdc1-human_512.onnx"
    ),
}

ONNX_DEVICE = onnxruntime.get_device()
ONNX_PROVIDER = (
    "CUDAExecutionProvider" if ONNX_DEVICE == "GPU" else "CPUExecutionProvider"
)

HIVISION_MODNET_SESS = None
MODNET_PHOTOGRAPHIC_PORTRAIT_MATTING_SESS = None
RMBG_SESS = None
SILUETA_SESS = None
PP_MATTING_V2_SESS = None
BIREFNET_SESS = None  # 仅 BIREFINET_KEEP_SESSION=True 时缓存
_SESSION_LOCK = Lock()  # 保护所有 *_SESS 的懒加载，避免多线程竞态


def load_onnx_model(checkpoint_path, set_cpu=False):
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if ONNX_PROVIDER == "CUDAExecutionProvider"
        else ["CPUExecutionProvider"]
    )

    if set_cpu:
        sess = onnxruntime.InferenceSession(
            checkpoint_path, providers=["CPUExecutionProvider"]
        )
    else:
        try:
            sess = onnxruntime.InferenceSession(checkpoint_path, providers=providers)
        except Exception as e:
            if ONNX_PROVIDER == "CUDAExecutionProvider":
                print(f"Failed to load model with CUDAExecutionProvider: {e}")
                print("Falling back to CPUExecutionProvider")
                # 尝试使用CPU加载模型
                sess = onnxruntime.InferenceSession(
                    checkpoint_path, providers=["CPUExecutionProvider"]
                )
            else:
                raise e  # 如果是CPU执行失败，重新抛出异常

    return sess


def extract_human(ctx: Context):
    """
    人像抠图
    :param ctx: 上下文
    """
    # 抠图
    matting_image = get_modnet_matting(ctx.processing_image, MODEL_PATHS["hivisionModnet"])
    # 修复抠图
    ctx.processing_image = hollow_out_fix(matting_image)
    ctx.matting_image = ctx.processing_image.copy()


def extract_human_modnet_photographic_portrait_matting(ctx: Context):
    """
    人像抠图
    :param ctx: 上下文
    """
    # 抠图
    matting_image = get_modnet_matting_photographic_portrait_matting(
        ctx.processing_image, MODEL_PATHS["modnetPhotographic"]
    )
    # 修复抠图
    ctx.processing_image = matting_image
    ctx.matting_image = ctx.processing_image.copy()


def extract_human_rmbg(ctx: Context):
    matting_image = get_rmbg_matting(ctx.processing_image, MODEL_PATHS["rmbg"])
    ctx.processing_image = matting_image
    ctx.matting_image = ctx.processing_image.copy()


def extract_human_silueta(ctx: Context):
    """使用Silueta模型抠出通用主体并保留透明背景。"""
    matting_image = get_silueta_matting(ctx.processing_image, MODEL_PATHS["silueta"])
    ctx.processing_image = matting_image
    ctx.matting_image = ctx.processing_image.copy()


def extract_human_birefnet_lite(ctx: Context):
    matting_image = get_birefnet_portrait_matting(
        ctx.processing_image, MODEL_PATHS["birefnet"]
    )
    ctx.processing_image = matting_image
    ctx.matting_image = ctx.processing_image.copy()


def extract_human_ppmattingv2(ctx: Context):
    """使用PP-MattingV2 STDC1人像模型生成透明背景。"""
    matting_image = get_ppmattingv2_matting(
        ctx.processing_image, MODEL_PATHS["ppMattingV2"]
    )
    ctx.processing_image = matting_image
    ctx.matting_image = ctx.processing_image.copy()


def hollow_out_fix(src: np.ndarray) -> np.ndarray:
    """
    修补抠图区域，作为抠图模型精度不够的补充
    :param src:
    :return:
    """
    b, g, r, a = cv2.split(src)
    src_bgr = cv2.merge((b, g, r))
    # -----------padding---------- #
    add_area = np.zeros((10, a.shape[1]), np.uint8)
    a = np.vstack((add_area, a, add_area))
    add_area = np.zeros((a.shape[0], 10), np.uint8)
    a = np.hstack((add_area, a, add_area))
    # -------------end------------ #
    _, a_threshold = cv2.threshold(a, 127, 255, 0)
    a_erode = cv2.erode(
        a_threshold,
        kernel=cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=3,
    )
    contours, hierarchy = cv2.findContours(
        a_erode, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    contours = [x for x in contours]
    if len(contours) == 0:
        raise FaceError("未识别到有效人像", 0)
    # contours = np.squeeze(contours)
    contours.sort(key=lambda c: cv2.contourArea(c), reverse=True)
    a_contour = cv2.drawContours(np.zeros(a.shape, np.uint8), contours[0], -1, 255, 2)
    # a_base = a_contour[1:-1, 1:-1]
    h, w = a.shape[:2]
    mask = np.zeros(
        [h + 2, w + 2], np.uint8
    )  # mask 必须行和列都加 2，且必须为 uint8 单通道阵列
    cv2.floodFill(a_contour, mask=mask, seedPoint=(0, 0), newVal=255)
    a = cv2.add(a, 255 - a_contour)
    return cv2.merge((src_bgr, a[10:-10, 10:-10]))


def _bgra_unpremultiplied(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """把「原图 + mask」拼成标准 BGRA（颜色是真实前景色，**不预乘** alpha）。

    RGB 用原片真实颜色，透明区置 0，与 modnet / ppMatting 的输出约定保持一致。
    """
    mask = np.asarray(mask, dtype=np.uint8)
    h, w = mask.shape[:2]
    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    bgra[:, :, :3] = np.uint8(bgr)[:h, :w, :3]
    bgra[:, :, 3] = mask
    bgra[:, :, :3][mask == 0] = 0
    return bgra


def image2bgr(input_image):
    if len(input_image.shape) == 2:
        input_image = input_image[:, :, None]
    if input_image.shape[2] == 1:
        result_image = np.repeat(input_image, 3, axis=2)
    elif input_image.shape[2] == 4:
        result_image = input_image[:, :, 0:3]
    else:
        result_image = input_image

    return result_image


def read_modnet_image(input_image, ref_size=512):
    im = Image.fromarray(np.uint8(input_image))
    width, length = im.size[0], im.size[1]
    im = np.asarray(im)
    im = image2bgr(im)
    im = cv2.resize(im, (ref_size, ref_size), interpolation=cv2.INTER_AREA)
    im = NNormalize(im, mean=np.array([0.5, 0.5, 0.5]), std=np.array([0.5, 0.5, 0.5]))
    im = NUnsqueeze(NTo_Tensor(im))

    return im, width, length


def get_modnet_matting(input_image, checkpoint_path, ref_size=512):
    global HIVISION_MODNET_SESS

    get_model_files("hivisionModnet", "hivision_modnet.onnx")

    # 首次请求会把模型加载到内存，执行完不释放，方便下次请求进来处理更快
    if HIVISION_MODNET_SESS is None:
        with _SESSION_LOCK:
            if HIVISION_MODNET_SESS is None:
                HIVISION_MODNET_SESS = load_onnx_model(checkpoint_path, set_cpu=True)

    input_name = HIVISION_MODNET_SESS.get_inputs()[0].name
    output_name = HIVISION_MODNET_SESS.get_outputs()[0].name

    im, width, length = read_modnet_image(input_image=input_image, ref_size=ref_size)

    matte = HIVISION_MODNET_SESS.run([output_name], {input_name: im})
    matte = (matte[0] * 255).astype("uint8")
    matte = np.squeeze(matte)
    mask = cv2.resize(matte, (width, length), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(np.uint8(input_image))

    output_image = cv2.merge((b, g, r, mask))
    
    return output_image


def get_modnet_matting_photographic_portrait_matting(
    input_image, checkpoint_path, ref_size=512
):
    global MODNET_PHOTOGRAPHIC_PORTRAIT_MATTING_SESS

    get_model_files(
        "modnetPhotographic", "modnet_photographic_portrait_matting.onnx"
    )

    # 首次请求会把模型加载到内存，执行完不释放，方便下次请求进来处理更快
    if MODNET_PHOTOGRAPHIC_PORTRAIT_MATTING_SESS is None:
        with _SESSION_LOCK:
            if MODNET_PHOTOGRAPHIC_PORTRAIT_MATTING_SESS is None:
                MODNET_PHOTOGRAPHIC_PORTRAIT_MATTING_SESS = load_onnx_model(
                    checkpoint_path, set_cpu=True
                )

    input_name = MODNET_PHOTOGRAPHIC_PORTRAIT_MATTING_SESS.get_inputs()[0].name
    output_name = MODNET_PHOTOGRAPHIC_PORTRAIT_MATTING_SESS.get_outputs()[0].name

    im, width, length = read_modnet_image(input_image=input_image, ref_size=ref_size)

    matte = MODNET_PHOTOGRAPHIC_PORTRAIT_MATTING_SESS.run(
        [output_name], {input_name: im}
    )
    matte = (matte[0] * 255).astype("uint8")
    matte = np.squeeze(matte)
    mask = cv2.resize(matte, (width, length), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(np.uint8(input_image))

    output_image = cv2.merge((b, g, r, mask))
    
    return output_image


def get_rmbg_matting(input_image: np.ndarray, checkpoint_path, ref_size=1024):
    global RMBG_SESS

    get_model_files("rmbg", "rmbg-1.4.onnx")

    def resize_rmbg_image(image):
        image = image.convert("RGB")
        model_input_size = (ref_size, ref_size)
        image = image.resize(model_input_size, Image.BILINEAR)
        return image

    if RMBG_SESS is None:
        with _SESSION_LOCK:
            if RMBG_SESS is None:
                RMBG_SESS = load_onnx_model(checkpoint_path, set_cpu=True)

    # 项目内部统一 BGR/BGRA（cv2 数组），但 rmbg-1.4 是按 RGB 训练的：
    # 只在模型输入这一层做 BGR→RGB；orig_image 保持原始字节用于最终 paste，
    # 输出仍是 BGRA（BGR 顺序），下游零感知。
    bgr = np.uint8(input_image)
    orig_image = Image.fromarray(bgr)
    image = resize_rmbg_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    im_np = np.array(image).astype(np.float32)
    im_np = im_np.transpose(2, 0, 1)  # Change to CxHxW format
    im_np = np.expand_dims(im_np, axis=0)  # Add batch dimension
    im_np = im_np / 255.0  # Normalize to [0, 1]
    im_np = (im_np - 0.5) / 0.5  # Normalize to [-1, 1]

    # Inference
    result = RMBG_SESS.run(None, {RMBG_SESS.get_inputs()[0].name: im_np})[0]

    # Post process
    result = np.squeeze(result)
    ma = np.max(result)
    mi = np.min(result)
    result = (result - mi) / (ma - mi)  # Normalize to [0, 1]

    # Convert to PIL image
    im_array = (result * 255).astype(np.uint8)
    pil_im = Image.fromarray(
        im_array, mode="L"
    )  # Ensure mask is single channel (L mode)

    # Resize the mask to match the original image size
    pil_im = pil_im.resize(orig_image.size, Image.BILINEAR)

    # 拼成「未预乘」BGRA（见 _bgra_unpremultiplied 的说明）
    return _bgra_unpremultiplied(np.array(bgr), np.array(pil_im))


def get_silueta_matting(input_image, checkpoint_path):
    """按照Silueta官方处理方式生成蒙版，并返回项目内部使用的BGRA图片。"""
    global SILUETA_SESS

    get_model_files("silueta", "silueta.onnx")

    original_image = np.uint8(input_image)
    model_image = Image.fromarray(
        cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    ).resize((320, 320), Image.LANCZOS)
    model_image = np.asarray(model_image, dtype=np.float32)
    model_image = model_image / max(np.max(model_image), 1e-6)
    model_image = (
        model_image - np.array([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    model_image = np.expand_dims(
        np.transpose(model_image, (2, 0, 1)), axis=0
    ).astype(np.float32)

    # 首次请求会把Silueta模型加载到内存，执行完不释放，方便下次请求进来处理更快
    if SILUETA_SESS is None:
        with _SESSION_LOCK:
            if SILUETA_SESS is None:
                SILUETA_SESS = load_onnx_model(checkpoint_path)

    result = SILUETA_SESS.run(
        [SILUETA_SESS.get_outputs()[0].name],
        {SILUETA_SESS.get_inputs()[0].name: model_image},
    )[0][:, 0, :, :]

    result = np.squeeze(result)
    result = (result - np.min(result)) / (np.max(result) - np.min(result))
    mask = Image.fromarray((result * 255).astype(np.uint8), mode="L").resize(
        (original_image.shape[1], original_image.shape[0]),
        Image.LANCZOS,
    )
    b, g, r = cv2.split(original_image)

    return cv2.merge((b, g, r, np.asarray(mask, dtype=np.uint8)))


def get_ppmattingv2_matting(input_image, checkpoint_path):
    """使用512×512 PP-MattingV2 ONNX模型生成BGRA人像图。"""
    global PP_MATTING_V2_SESS

    get_model_files("ppMattingV2", "ppmattingv2-stdc1-human_512.onnx")

    original_image = np.uint8(input_image)
    original_height, original_width = original_image.shape[:2]
    model_image = cv2.resize(
        cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB),
        (512, 512),
        interpolation=cv2.INTER_LINEAR,
    )

    model_image = model_image.astype(np.float32) / 255.0
    model_image = (model_image - 0.5) / 0.5
    model_image = np.expand_dims(
        np.transpose(model_image, (2, 0, 1)), axis=0
    ).astype(np.float32)

    # 首次请求会把PP-MattingV2模型加载到内存，执行完不释放，方便下次请求进来处理更快
    if PP_MATTING_V2_SESS is None:
        with _SESSION_LOCK:
            if PP_MATTING_V2_SESS is None:
                PP_MATTING_V2_SESS = load_onnx_model(checkpoint_path, set_cpu=True)

    result = PP_MATTING_V2_SESS.run(
        [PP_MATTING_V2_SESS.get_outputs()[0].name],
        {PP_MATTING_V2_SESS.get_inputs()[0].name: model_image},
    )[0]
    result = np.squeeze(result)
    mask = cv2.resize(
        np.clip(result, 0.0, 1.0),
        (original_width, original_height),
        interpolation=cv2.INTER_LINEAR,
    )
    mask = (mask * 255).astype(np.uint8)
    b, g, r = cv2.split(original_image)
    return cv2.merge((b, g, r, mask))


def get_birefnet_portrait_matting(input_image, checkpoint_path, ref_size=512):
    get_model_files("birefnet", "birefnet-v1-lite.onnx")

    def transform_image(image):
        image = image.resize((1024, 1024))  # Resize to 1024x1024
        image = (
            np.array(image, dtype=np.float32) / 255.0
        )  # Convert to numpy array and normalize to [0, 1]
        image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]  # Normalize
        image = np.transpose(image, (2, 0, 1))  # Change from (H, W, C) to (C, H, W)
        image = np.expand_dims(image, axis=0)  # Add batch dimension
        return image.astype(np.float32)  # Ensure the output is float32

    # birefnet 按 RGB + ImageNet 均值归一化训练：只转模型输入，paste 仍用
    # 原始 BGR 字节，输出保持 BGRA（BGR 顺序）约定。
    bgr = np.uint8(input_image)
    orig_image = Image.fromarray(bgr)
    input_images = transform_image(
        Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    )  # This will already have the correct shape

    # 首次请求会把BiRefNet模型加载到内存；默认执行完释放（模型太吃内存），
    # 但一批图里缺肩图多时，每张重加载 5~6s 会变成主要耗时 —— 由
    # CFG.BIREFINET_KEEP_SESSION 决定常驻还是用完即弃。
    global BIREFNET_SESS
    from .. import unify_config as _CFG
    keep = bool(getattr(_CFG, "BIREFINET_KEEP_SESSION", False))
    load_start_time = time()
    if keep and BIREFNET_SESS is not None:
        birefnet_session = BIREFNET_SESS
        print("birefnet 会话复用（BIREFINET_KEEP_SESSION=True）")
    elif ONNX_DEVICE == "GPU":
        print("onnxruntime-gpu已安装，使用CUDA加载birefnet-v1-lite模型")
        birefnet_session = load_onnx_model(checkpoint_path)
        if keep:
            BIREFNET_SESS = birefnet_session
    else:
        birefnet_session = load_onnx_model(checkpoint_path, set_cpu=True)
        if keep:
            BIREFNET_SESS = birefnet_session

    # 记录加载onnx模型的结束时间
    load_end_time = time()

    # 打印加载onnx模型所花的时间
    print(f"Loading ONNX model took {load_end_time - load_start_time:.4f} seconds")

    input_name = birefnet_session.get_inputs()[0].name
    print(onnxruntime.get_device(), birefnet_session.get_providers())

    time_st = time()
    pred_onnx = birefnet_session.run(None, {input_name: input_images})[
        -1
    ]  # Use float32 input
    if not keep:
        del birefnet_session
    pred_onnx = np.squeeze(pred_onnx)  # Use numpy to squeeze
    result = 1 / (1 + np.exp(-pred_onnx))  # Sigmoid function using numpy
    print(f"Inference time: {time() - time_st:.4f} seconds")

    # Convert to PIL image
    im_array = (result * 255).astype(np.uint8)
    pil_im = Image.fromarray(
        im_array, mode="L"
    )  # Ensure mask is single channel (L mode)

    # Resize the mask to match the original image size
    pil_im = pil_im.resize(orig_image.size, Image.BILINEAR)

    # 拼成「未预乘」BGRA（见 _bgra_unpremultiplied 的说明）
    return _bgra_unpremultiplied(np.array(bgr), np.array(pil_im))

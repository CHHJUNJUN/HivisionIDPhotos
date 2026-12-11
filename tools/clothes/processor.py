from threading import Lock

import cv2
import numpy as np
import onnxruntime

from creator.face.face_detector import detect_faces_yunet
from tools.exceptions import ModelNotFoundError
from tools.model_files import get_model_files


# 换装使用YuNet的人脸框和关键点坐标
CLOTHES_FACE_DETECTORS = {
    "yunet": detect_faces_yunet,
}
CLOTHES_PARSING_MODELS = {
    "selfieMulticlass",
}
CLOTHES_PARSING_SESSION = None
CLOTHES_PARSING_MODEL_OPTION = None
CLOTHES_PARSING_LOCK = Lock()
MIN_PERSON_SCALE = 0.88
MAX_PERSON_SCALE = 1.15

from .clothes_layers import (
    _measure_neck_geometry,
    _load_clothes_asset,
    _create_head_layer,
    _create_face_protection_layer,
    _create_clothes_layer,
    _create_neck_mask,
    _create_neck_layer,
    _create_back_head_layer,
    _create_back_hair_fill,
    _extend_back_hair_tail,
    _alpha_composite,
)


def _scale_person_to_target(
    input_image: np.ndarray,
    face: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """根据证件照规格统一双眼距离和眼线位置"""
    image_height, image_width = input_image.shape[:2]
    aspect_ratio = image_height / image_width
    tall_ratio = float(np.clip((aspect_ratio - 1.30) / 0.08, 0.0, 1.0))
    tall_ratio = tall_ratio * tall_ratio * (3.0 - 2.0 * tall_ratio)
    target_eye_distance_ratio = 0.21 + tall_ratio * 0.022

    target_eye_y_ratio = 0.43521107080196353

    right_eye_x, right_eye_y = float(face[4]), float(face[5])
    left_eye_x, left_eye_y = float(face[6]), float(face[7])
    eye_center_x = (right_eye_x + left_eye_x) / 2.0
    eye_center_y = (right_eye_y + left_eye_y) / 2.0
    current_eye_distance = abs(left_eye_x - right_eye_x)
    scale = float(
        np.clip(
            image_width * target_eye_distance_ratio / current_eye_distance,
            MIN_PERSON_SCALE,
            MAX_PERSON_SCALE,
        )
    )

    # 根据主体头顶位置保留留白
    _, _, components, _ = cv2.connectedComponentsWithStats(
        np.uint8(input_image[:, :, 3] > 127),
        connectivity=8,
    )
    person_component = 1 + np.argmax(components[1:, cv2.CC_STAT_AREA])
    head_top = float(components[person_component, cv2.CC_STAT_TOP])
    head_margin = min(head_top, image_height * 0.10)
    scale = min(
        scale,
        (image_height * target_eye_y_ratio - head_margin) / (eye_center_y - head_top),
    )
    offset_x = image_width / 2.0 - eye_center_x * scale
    offset_y = image_height * target_eye_y_ratio - eye_center_y * scale
    if (
        abs(scale - 1.0) < 0.005
        and abs(offset_x) < 0.5
        and abs(offset_y) < 0.5
    ):
        return input_image, face

    transform = np.array(
        [
            [scale, 0.0, offset_x],
            [0.0, scale, offset_y],
        ],
        dtype=np.float32,
    )

    normalized = input_image.astype(np.float32) / 255.0
    alpha = normalized[:, :, 3:4]
    premultiplied = np.concatenate((normalized[:, :, :3] * alpha, alpha), axis=2)
    scaled = cv2.warpAffine(
        premultiplied,
        transform,
        (image_width, image_height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    scaled_alpha = scaled[:, :, 3:4]
    scaled_color = np.divide(
        scaled[:, :, :3],
        scaled_alpha,
        out=np.zeros_like(scaled[:, :, :3]),
        where=scaled_alpha > 0,
    )
    scaled_image = np.uint8(
        np.clip(np.concatenate((scaled_color, scaled_alpha), axis=2) * 255.0, 0, 255)
    )

    scaled_face = face.copy().astype(np.float32)
    scaled_face[0] = scaled_face[0] * scale + offset_x
    scaled_face[1] = scaled_face[1] * scale + offset_y
    scaled_face[2] *= scale
    scaled_face[3] *= scale
    for index in range(4, 14, 2):
        scaled_face[index] = scaled_face[index] * scale + offset_x
        scaled_face[index + 1] = scaled_face[index + 1] * scale + offset_y
    return scaled_image, scaled_face


def _get_parsing_session(parsing_model: str):
    """加载纯CPU服装人体解析模型并复用推理会话"""
    global CLOTHES_PARSING_SESSION, CLOTHES_PARSING_MODEL_OPTION

    with CLOTHES_PARSING_LOCK:
        if (
            CLOTHES_PARSING_SESSION is None
            or CLOTHES_PARSING_MODEL_OPTION != parsing_model
        ):
            model_path, = get_model_files(parsing_model, "selfie_multiclass.onnx")
            session_options = onnxruntime.SessionOptions()
            session_options.log_severity_level = 3
            CLOTHES_PARSING_SESSION = onnxruntime.InferenceSession(
                model_path,
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            CLOTHES_PARSING_MODEL_OPTION = parsing_model
    return CLOTHES_PARSING_SESSION


def _create_parsing_probabilities(
    input_image: np.ndarray,
    parsing_model: str,
) -> np.ndarray:
    """返回与输入图片同尺寸的六分类人体解析概率"""
    session = _get_parsing_session(parsing_model)
    rgb_image = cv2.cvtColor(input_image, cv2.COLOR_BGRA2RGB)
    model_image = cv2.resize(rgb_image, (256, 256), interpolation=cv2.INTER_AREA)
    model_input = model_image.astype(np.float32)[None, :, :, :] / 255.0
    logits = session.run(
        None,
        {session.get_inputs()[0].name: model_input},
    )[0][0]
    logits = logits - np.max(logits, axis=2, keepdims=True)
    probabilities = np.exp(logits)
    probabilities = probabilities / np.sum(probabilities, axis=2, keepdims=True)

    image_height, image_width = input_image.shape[:2]
    return cv2.resize(
        probabilities,
        (image_width, image_height),
        interpolation=cv2.INTER_LINEAR,
    )
def change_clothes(
    input_image: np.ndarray,
    category: int,
    clothes_id: int,
    face_detect_model: str,
    parsing_model: str,
) -> np.ndarray:
    """统一人物比例并按真实下巴和服装开口完成换装"""
    if input_image.ndim != 3 or input_image.shape[2] != 4:
        raise ValueError("换装图片必须是透明证件照")
    face_detector = CLOTHES_FACE_DETECTORS.get(face_detect_model)
    if face_detector is None or parsing_model not in CLOTHES_PARSING_MODELS:
        raise ModelNotFoundError()

    clothes_image, clothes_geometry = _load_clothes_asset(category, clothes_id)

    faces = face_detector(input_image[:, :, :3])
    faces_num = 0 if faces is None else len(faces)
    if faces_num != 1:
        raise ValueError("换装图片人脸识别失败")
    input_image, face = _scale_person_to_target(input_image, faces[0])
    parsing_probabilities = _create_parsing_probabilities(input_image, parsing_model)
    neck_geometry = _measure_neck_geometry(
        input_image,
        face,
        parsing_probabilities,
    )
    if (
        neck_geometry["neck_left"] is None
        or neck_geometry["neck_length"] < float(face[3]) * 0.04
        or neck_geometry["skin_bottom"] - neck_geometry["chin_y"] < float(face[3]) * 0.12
    ):
        raise ValueError("未检测到脖子，请露出脖子")
    head_layer = _create_head_layer(
        input_image,
        face,
        parsing_probabilities,
        neck_geometry["chin_y"],
    )
    neck_geometry["skin_mask"] = _create_neck_mask(input_image, neck_geometry)
    neck_geometry["head_alpha"] = head_layer[:, :, 3].astype(np.float32) / 255.0
    # 用皮肤和头发类别概率确定开口支撑范围
    retained_class = np.maximum(
        neck_geometry["skin_probability"], neck_geometry["hair_probability"],
    ) > neck_geometry["clothes_probability"]
    neck_geometry["opening_support"] = np.uint8(retained_class & (input_image[:, :, 3] > 240))
    clothes_layer, garment_geometry = _create_clothes_layer(
        input_image,
        clothes_image,
        clothes_geometry,
        face,
        neck_geometry,
    )
    neck_layer = _create_neck_layer(
        input_image,
        neck_geometry,
        clothes_layer,
    )
    face_layer = _create_face_protection_layer(
        input_image,
        face,
        parsing_probabilities,
        neck_geometry["chin_y"],
    )

    back_head = _create_back_head_layer(
        head_layer, parsing_probabilities, clothes_layer, float(face[3]),
    )
    # 按肩线和领口轮廓将长发置于服装后方
    back_fill = _create_back_hair_fill(
        input_image, head_layer, parsing_probabilities, face, neck_geometry, clothes_layer,
    )
    # 平滑补发覆盖处的原发末端边界
    tail_region = (
        (back_fill[:, :, 3] > 240)
        & (np.arange(input_image.shape[0])[:, None] > neck_geometry["chin_y"] + float(face[3]) * 0.10)
        & (neck_layer[:, :, 3] < 8) & (face_layer[:, :, 3] < 8) & (clothes_layer[:, :, 3] < 8)
    )
    tail_alpha = cv2.boxFilter(back_head[:, :, 3], -1, (1, 4), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    back_head[:, :, 3][tail_region] = np.minimum(back_head[:, :, 3], tail_alpha)[tail_region]
    back_head, back_fill = _extend_back_hair_tail(
        back_head, back_fill, input_image, parsing_probabilities,
        neck_layer, face_layer, clothes_layer, neck_geometry["chin_y"], float(face[3]),
    )
    dressed_image = _alpha_composite(back_fill, neck_layer)
    dressed_image = _alpha_composite(dressed_image, back_head)
    dressed_image = _alpha_composite(dressed_image, clothes_layer)
    dressed_image = _alpha_composite(dressed_image, face_layer)
    # 用最终合成Alpha复验整个领口开口
    opening_interior = cv2.erode(
        np.uint8(garment_geometry["opening_mask"] > 0.99),
        np.ones((3, 3), dtype=np.uint8),
    )
    if np.any((opening_interior > 0) & (dressed_image[:, :, 3] < 240)):
        raise ValueError("服装领口超过可见皮肤范围，请选择其它服装")
    return dressed_image

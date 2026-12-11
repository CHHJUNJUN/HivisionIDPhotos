#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
@File: face_detector.py
@IDE: pycharm
@Description:
    人脸检测器
"""
try:
    from mtcnnruntime import MTCNN
except ImportError:
    raise ImportError(
        "Please install mtcnn-runtime by running `pip install mtcnn-runtime`"
    )
from ..context import Context
from tools.exceptions import FaceError, ModelNotFoundError
from tools.model_files import get_model_files
from .retinaface.inference import retinaface_detect_faces
import cv2
import numpy as np
import os
import shutil
import tempfile
from threading import Lock


mtcnn = None
RETINAFACE_SESS = None
YUNET_DETECTOR = None
YUNET_LOCK = Lock()
_MTCNN_LOCK = Lock()
RETINAFACE_LOCK = Lock()


def _create_yunet_detector(model_path, input_size):
    """创建 YuNet 检测器，兼容含中文的安装路径。

    OpenCV 5 的 ``FaceDetectorYN.create`` 内部用 C 风格 fopen 读取 ONNX，
    UTF-8 中文路径会报 ``Can't read ONNX file``。把文件读成 bytes 直接传入

    模型在 create() 内已完整解析进内存，创建成功后临时文件可立即删除
    """
    model_path = os.fspath(model_path)
    if model_path.isascii():
        return cv2.FaceDetectorYN.create(model_path, "", input_size, 0.8, 0.3, 5000)

    base = tempfile.gettempdir()
    if not str(base).isascii():
        # 系统临时目录含中文时换到系统盘的 ASCII 临时目录，盘符取自环境变量，
        # 不写死系统盘 —— 换机器、改系统盘都能用
        sysroot = os.environ.get("SystemRoot") or os.environ.get("windir") or ""
        fallback = os.path.join(sysroot, "Temp") if sysroot else ""
        if fallback and str(fallback).isascii() and os.path.isdir(fallback):
            base = fallback
    tmp_dir = tempfile.mkdtemp(prefix="hivision_yunet_", dir=base)
    try:
        tmp_model = os.path.join(tmp_dir, "model.onnx")
        shutil.copyfile(model_path, tmp_model)
        return cv2.FaceDetectorYN.create(tmp_model, "", input_size, 0.8, 0.3, 5000)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _face_result(rectangle, landmarks, score):
    """把不同人脸检测模型的输出统一为矩形、五点坐标和置信度"""
    return {
        "rectangle": tuple(float(value) for value in rectangle),
        "landmarks": np.asarray(landmarks, dtype=np.float32).reshape(-1, 2),
        "score": float(score),
    }


def _unique_face_indices(boxes):
    """从多个检测框里挑出「唯一可信人脸」的索引；真多人时返回 None。

    证件照是单人照，但检测器偶发会：
         主脸 191x249（score 1.0），误检框只有 30x38（score 0.8），
         位于白衬衫领口附近；
      ② 把同一张脸在两种尺度下各检一次（YuNet 的 640 尺度 + 原尺寸合并）。
    这里只合并「与主脸高度重叠」和「面积远小于主脸」的框；彼此独立且
    面积接近的多个框仍返回 None，继续按多人照片报错，不掩盖真问题。

    :param boxes: N x 4，格式 [x1, y1, x2, y2]
    :return: 保留索引列表（唯一人脸），或 None（确有多张独立人脸）
    """
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    b = np.asarray(boxes, dtype=np.float64)
    area = np.maximum(0.0, b[:, 2] - b[:, 0]) * \
        np.maximum(0.0, b[:, 3] - b[:, 1])
    ref = int(np.argmax(area))
    if area[ref] <= 0:
        return None
    others = []
    for i in range(n):
        if i == ref:
            continue
        ix1, iy1 = max(b[i, 0], b[ref, 0]), max(b[i, 1], b[ref, 1])
        ix2, iy2 = min(b[i, 2], b[ref, 2]), min(b[i, 3], b[ref, 3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        iou = inter / max(1e-6, area[i] + area[ref] - inter)
        if iou >= 0.45 or area[i] < 0.20 * area[ref]:
            continue          # 重复检测 / 明显误检
        others.append(i)
    return None if others else [ref]


def _keep_unique(faces, landmarks, to_box):
    """按 _unique_face_indices 结果裁剪 (faces, landmarks)。

    :param to_box: 把单个检测结果转成 [x1,y1,x2,y2] 的函数
    :return: (faces, 是否确有多张独立人脸)
    """
    if faces is None or len(faces) <= 1:
        return faces, False
    keep = _unique_face_indices([to_box(f) for f in faces])
    if keep is None:
        return faces, True
    if landmarks is not None and len(landmarks) == len(faces):
        landmarks = [landmarks[i] for i in keep]
    return [faces[i] for i in keep], False


def _mtcnn_detect(image, **kwargs):
    """包一层 mtcnn.detect，把「零人脸」从异常改成正常返回。

    mtcnnruntime 在候选框全被阈值过滤掉时，会在内部对空列表做
    ``np.vstack``，直接抛 ``ValueError: need at least one array to
    concatenate``，而不是返回 ``([], [])``。局部转头后（rotate_head_tilt）
    常出现这种「这一帧就是没检到」的情况，如果不接住，整张图就会处理失败；
    接住后交给上层按「未检测到人脸」处理即可。
    """
    try:
        faces, landmarks = mtcnn.detect(image, **kwargs)
    except ValueError:
        return None, None
    if faces is None or len(faces) == 0:
        return None, None
    return faces, landmarks


def detect_faces_mtcnn(image: np.ndarray):
    """使用MTCNN检测图片中的全部人脸"""
    global mtcnn

    if mtcnn is None:
        with _MTCNN_LOCK:
            if mtcnn is None:
                mtcnn = MTCNN()
    faces, landmarks = _mtcnn_detect(image, thresholds=[0.8, 0.8, 0.8])
    # mtcnn 有时返回 list、有时返回 ndarray（单张脸时是形状 (1,5) 的数组）。
    # 不能用 ``enumerate(faces or [])``：ndarray 进布尔判断会直接抛
    # ``ValueError: The truth value of an array with more than one element
    # is ambiguous``，所以显式判 None。
    if faces is None:
        return []
    results = []
    landmarks = [] if landmarks is None else landmarks
    for index, face in enumerate(faces):
        left, top, right, bottom = face[:4]
        if index >= len(landmarks):
            # 人脸框有、五点没跟上：只回矩形，别让整张图因为取不到 landmark 崩掉
            results.append(_face_result(
                (left, top, right - left + 1, bottom - top + 1),
                np.zeros((5, 2), dtype=np.float32),
                face[4] if len(face) > 4 else 1,
            ))
            continue
        face_landmarks = landmarks[index]
        points = np.column_stack((face_landmarks[:5], face_landmarks[5:]))
        results.append(_face_result(
            (left, top, right - left + 1, bottom - top + 1),
            points,
            face[4] if len(face) > 4 else 1,
        ))
    return results


def detect_faces_retinaface(image: np.ndarray):
    """使用RetinaFace检测图片中的全部人脸"""
    global RETINAFACE_SESS

    model_path, = get_model_files("retinaface", "retinaface-resnet50.onnx")
    faces, session = retinaface_detect_faces(
        image,
        model_path,
        sess=RETINAFACE_SESS,
    )
    RETINAFACE_SESS = session
    results = []
    for face in faces:
        left, top, right, bottom = face[:4]
        results.append(_face_result(
            (left, top, right - left + 1, bottom - top + 1),
            np.asarray(face[5:15]).reshape(5, 2),
            face[4],
        ))
    return results


def detect_face_mtcnn(ctx: Context, scale: int = 2):
    """
    基于MTCNN模型的人脸检测处理器，只进行人脸数量的检测
    :param ctx: 上下文，此时已获取到原始图和抠图结果，但是我们只需要原始图
    :param scale: 最大边长缩放比例，原图:缩放图 = 1:scale
    :raise FaceError: 人脸检测错误，多个人脸或者没有人脸
    """
    global mtcnn
    if mtcnn is None:
        with _MTCNN_LOCK:
            if mtcnn is None:
                mtcnn = MTCNN()
    image = cv2.resize(
        ctx.origin_image,
        (ctx.origin_image.shape[1] // scale, ctx.origin_image.shape[0] // scale),
        interpolation=cv2.INTER_AREA,
    )
    # landmarks 是 5 个关键点，分别是左眼、右眼、鼻子、左嘴角、右嘴角，
    faces, landmarks = _mtcnn_detect(image, thresholds=[0.8, 0.8, 0.8])

    # 半图检测后先去重：衣领/发梢误检出的小框、同一张脸的重复框都剔掉。
    # 过滤放在最终判定前只做一次；回退全图、坐标放大的行为不变，
    # 正常照片的脸框位置不受影响。
    box_of = lambda f: [f[0], f[1], f[2], f[3]]  # noqa: E731
    if faces is None or len(faces) != 1:
        # 保险措施，如果检测到多个人脸或者没有人脸，用原图再检测一次
        faces, landmarks = _mtcnn_detect(ctx.origin_image)
    else:
        # 如果只有一个人脸，将人脸坐标放大
        for item, param in enumerate(faces[0]):
            faces[0][item] = param * 2
    faces, _ = _keep_unique(faces, landmarks, box_of)
    if faces is None or len(faces) != 1:
        raise FaceError(
            "证件照需要且只需要 1 张人脸，实际检测到 {} 张，请更换单人正脸照片".format(
                0 if faces is None else len(faces)),
            0 if faces is None else len(faces),
        )

    # 计算人脸坐标
    left = faces[0][0]
    top = faces[0][1]
    width = faces[0][2] - left + 1
    height = faces[0][3] - top + 1
    ctx.face["rectangle"] = (left, top, width, height)

    # 根据landmarks计算人脸偏转角度，以眼睛为标准，计算的人脸偏转角度，用于人脸矫正
    # 示例landmarks [106.37181  150.77415  127.21012  108.369156 144.61522  105.24723 107.45625  133.62355  151.24269  153.34407 ]
    landmarks = landmarks[0]
    left_eye = np.array([landmarks[0], landmarks[5]])
    right_eye = np.array([landmarks[1], landmarks[6]])
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    roll_angle = np.degrees(np.arctan2(dy, dx))

    ctx.face["roll_angle"] = roll_angle
    # 眼睛区域（红眼消除限定搜索用）：以眼睛关键点为中心，
    # 宽取人脸宽 40%、高取人脸高 25%，覆盖眼周
    ew, eh = width * 0.40, height * 0.25
    ctx.face["eyes"] = [
        (left_eye[0] - ew / 2, left_eye[1] - eh / 2, ew, eh),
        (right_eye[0] - ew / 2, right_eye[1] - eh / 2, ew, eh),
    ]


def detect_face_retinaface(ctx: Context):
    """
    基于RetinaFace模型的人脸检测处理器，只进行人脸数量的检测
    :param ctx: 上下文，此时已获取到原始图和抠图结果，但是我们只需要原始图
    :raise FaceError: 人脸检测错误，多个人脸或者没有人脸
    """
    global RETINAFACE_SESS
    model_path, = get_model_files("retinaface", "retinaface-resnet50.onnx")

    if RETINAFACE_SESS is None:
        with RETINAFACE_LOCK:
            if RETINAFACE_SESS is None:
                faces_dets, sess = retinaface_detect_faces(
                    ctx.origin_image,
                    model_path,
                    sess=None,
                )
                RETINAFACE_SESS = sess
    else:
        faces_dets, _ = retinaface_detect_faces(
            ctx.origin_image,
            model_path,
            sess=RETINAFACE_SESS,
        )

    faces_dets, _ = _keep_unique(
        faces_dets, None, lambda f: [f[0], f[1], f[2], f[3]])
    faces_num = 0 if faces_dets is None else len(faces_dets)
    faces_landmarks = []
    for face_det in faces_dets or []:
        faces_landmarks.append(face_det[5:])

    if faces_num != 1:
        raise FaceError(
            "证件照需要且只需要 1 张人脸，实际检测到 {} 张，请更换单人正脸照片".format(faces_num),
            faces_num,
        )
    face_det = faces_dets[0]
    ctx.face["rectangle"] = (
        face_det[0],
        face_det[1],
        face_det[2] - face_det[0] + 1,
        face_det[3] - face_det[1] + 1,
    )

    # 计算roll_angle
    face_landmarks = faces_landmarks[0]
    # print("face_landmarks", face_landmarks)
    left_eye = np.array([face_landmarks[0], face_landmarks[1]])
    right_eye = np.array([face_landmarks[2], face_landmarks[3]])
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    roll_angle = np.degrees(np.arctan2(dy, dx))
    ctx.face["roll_angle"] = roll_angle
    fw = face_det[2] - face_det[0] + 1
    fh = face_det[3] - face_det[1] + 1
    ew, eh = fw * 0.40, fh * 0.25
    ctx.face["eyes"] = [
        (left_eye[0] - ew / 2, left_eye[1] - eh / 2, ew, eh),
        (right_eye[0] - ew / 2, right_eye[1] - eh / 2, ew, eh),
    ]


def detect_faces_yunet(image: np.ndarray):
    """在大小两种尺度检测人脸，并统一返回输入图片上的坐标"""
    global YUNET_DETECTOR

    model_path, = get_model_files("yunet", "face_detection_yunet_2026may.onnx")
    image_height, image_width = image.shape[:2]
    scale = min(1.0, 640.0 / max(image_height, image_width))
    detect_image = image
    if scale < 1.0:
        detect_image = cv2.resize(
            image,
            (max(1, round(image_width * scale)), max(1, round(image_height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    detect_height, detect_width = detect_image.shape[:2]

    # FaceDetectorYN会保存输入尺寸，首次加载及每次修改尺寸都需要串行处理
    with YUNET_LOCK:
        if YUNET_DETECTOR is None:
            YUNET_DETECTOR = _create_yunet_detector(
                model_path, (detect_width, detect_height))
        else:
            YUNET_DETECTOR.setInputSize((detect_width, detect_height))
        _, faces = YUNET_DETECTOR.detect(detect_image)
        faces = None if faces is None else faces.copy()
        if scale < 1.0:
            # 人脸框和五点坐标按实际缩放尺寸还原，置信度保持原值
            if faces is not None:
                faces[:, [0, 2, 4, 6, 8, 10, 12]] *= image_width / detect_width
                faces[:, [1, 3, 5, 7, 9, 11, 13]] *= image_height / detect_height

            # 原尺寸保留远处小脸，合并两种尺度的检测结果
            YUNET_DETECTOR.setInputSize((image_width, image_height))
            _, original_faces = YUNET_DETECTOR.detect(image)
            if original_faces is not None:
                if faces is None:
                    faces = original_faces.copy()
                else:
                    faces = np.concatenate((faces, original_faces), axis=0)
                    indices = cv2.dnn.NMSBoxes(
                        faces[:, :4].tolist(),
                        faces[:, 14].tolist(),
                        0.8,
                        0.3,
                        top_k=5000,
                    )
                    faces = faces[np.asarray(indices, dtype=np.intp).reshape(-1)]
    return faces


def detect_faces(image: np.ndarray, model: str):
    """按照模型配置检测全部人脸并返回统一结果"""
    if model == "yunet":
        faces = detect_faces_yunet(image)
        if faces is None:
            return []
        return [
            _face_result(
                (face[0], face[1], face[2], face[3]),
                np.asarray(face[4:14]).reshape(5, 2),
                face[14],
            )
            for face in faces
        ]
    if model == "mtcnn":
        return detect_faces_mtcnn(image)
    if model == "retinaface":
        return detect_faces_retinaface(image)
    raise ModelNotFoundError()


def detect_face_yunet(ctx: Context):
    """使用YuNet检测唯一人脸，并根据双眼关键点计算头部倾斜角度。"""
    faces = detect_faces_yunet(ctx.origin_image)
    # YuNet 会把 640 尺度与原尺寸两次检测结果合并，同一张脸偶尔留下
    # 两个框；先按「重叠 / 明显偏小」去掉重复与误检，再判唯一性。
    faces, _ = _keep_unique(
        faces, None,
        lambda f: [f[0], f[1], f[0] + f[2], f[1] + f[3]])

    faces_num = 0 if faces is None else len(faces)
    if faces_num != 1:
        raise FaceError(
            "证件照需要且只需要 1 张人脸，实际检测到 {} 张，请更换单人正脸照片".format(faces_num),
            faces_num,
        )

    face = faces[0]
    ctx.face["rectangle"] = (
        float(face[0]),
        float(face[1]),
        float(face[2]),
        float(face[3]),
    )

    # YuNet关键点顺序为右眼、左眼、鼻尖、右嘴角、左嘴角
    right_eye = np.array([face[4], face[5]])
    left_eye = np.array([face[6], face[7]])
    dy = left_eye[1] - right_eye[1]
    dx = left_eye[0] - right_eye[0]
    ctx.face["roll_angle"] = float(np.degrees(np.arctan2(dy, dx)))
    fw = face[2] - face[0]
    fh = face[3] - face[1]
    ew, eh = fw * 0.40, fh * 0.25
    ctx.face["eyes"] = [
        (left_eye[0] - ew / 2, left_eye[1] - eh / 2, ew, eh),
        (right_eye[0] - ew / 2, right_eye[1] - eh / 2, ew, eh),
    ]


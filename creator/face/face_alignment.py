import cv2
import numpy as np
from ..context import Context, ContextHandler
from tools.exceptions import FaceError
from tools.rotation import rotate_head_tilt


def align_face(ctx: Context, detection_handler: ContextHandler):
    """使用当前检测器复测人脸角度，只对稳定的倾斜执行旋转"""
    if abs(ctx.face["roll_angle"]) <= 2:
        return False

    angles = [ctx.face["roll_angle"]]
    height, width = ctx.origin_image.shape[:2]
    x, y, face_width, face_height = ctx.face["rectangle"]
    x1 = max(0, int(x - face_width * 0.5))
    y1 = max(0, int(y - face_height * 0.5))
    x2 = min(width, int(x + face_width * 1.5))
    y2 = min(height, int(y + face_height * 1.5))
    face_image = ctx.origin_image[y1:y2, x1:x2]

    # 按人脸大小复测，避免整图缩小后小脸丢失细节
    for target_width in (192, 256):
        scale = target_width / face_width
        probe = Context(ctx.params)
        probe.origin_image = cv2.resize(
            face_image,
            (round(face_image.shape[1] * scale), round(face_image.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
        try:
            detection_handler(probe)
        except FaceError:
            return False
        except Exception:  # noqa: BLE001  检测器内部异常一律视为「测不准」
            return False
        angles.append(probe.face["roll_angle"])

    angle = float(np.median(angles))
    if min(abs(value) for value in angles) <= 2:
        return False
    if max(angles) - min(angles) > min(5, abs(angle) * 0.5):
        return False

    # 复检始终使用原图，确认候选后再更新处理上下文（避免拿「已经转过的图」
    # 反复转向，越转越歪）。这里只转头部，不叠加肩线剪切角（否则会出现
    # 「头正了身体却明显歪」）。rotate_head_tilt 以脖子为轴，旋转量
    # 在肩线处衰减到 0，躯干与背景保持不动。
    rotated = Context(ctx.params)
    rect = ctx.face["rectangle"]
    rect_m = rect
    # 肩线剪切（body_shear_deg）在这里一律传 0，原因有两条：
    #   1) estimate_shoulder_tilt 依赖「两侧上边界」，长发垂肩、手臂贴边、
    #      衣服颜色接近背景时量不准，剪出来的肩线反而更歪；
    #   2) 转头与剪切叠加后，脖子会被拉开成一条斜缝，收不到预期效果。
    # 结论：这一步只做「转头」，身体保持原样（原片怎么站就怎么站）。肩线
    # 放到后处理统一处理（小角度垂直 warp / 大角度换装），见
    # tools/clothes/postprocess.py 与 CFG.SHOULDER_AUTO_LEVEL。
    rotated.origin_image = rotate_head_tilt(ctx.origin_image, -angle, rect)
    try:
        detection_handler(rotated)
    except FaceError:
        # 转头后这一帧检不到脸（mtcnn 在零人脸时会抛 ValueError，已在检测器
        # 里转成 FaceError）：放弃矫正，保留原图，绝不把半成品往下游送
        print("[3.1] 转头后无法复测人脸，跳过矫正")
        return False
    except Exception:  # noqa: BLE001
        print("[3.1] 转头后复测异常，跳过矫正")
        return False
    if abs(rotated.face["roll_angle"]) >= abs(angle):
        print("[3.1] 矫正后残差反而变大，放弃")
        return False
    # matting 与 origin 用同一套参数
    rotated.matting_image = rotate_head_tilt(ctx.matting_image, -angle, rect_m)

    ctx.origin_image = rotated.origin_image
    ctx.matting_image = rotated.matting_image
    ctx.face = rotated.face
    # 局部旋转不改变画布尺寸
    return True

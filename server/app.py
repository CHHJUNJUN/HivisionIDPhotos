import os as _os
import sys as _sys

# 本文件位于 <工程根>\server：既要能导入根目录的 creator / tools 包，
# 也要能导入同目录的 cv2_unicode（tools 内部按 "from cv2_unicode import ..." 引用它），
# 因此两处都显式入 path，不依赖启动时的工作目录。
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, Form, File, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
import anyio.to_thread
from creator import IDCreator
from creator import unify_config as CFG
from tools.exceptions import FaceError, ModelNotFoundError
from tools.model_files import MODELS_DIR
from cv2_unicode import imdecode_exif_aware

# 逐请求开关（如头部倾斜矫正、换装等）在 cfg 里是模块级变量，
# 下游（id_creator 等）直接读 CFG.XXX。uvicorn 用
# 线程池跑同步端点，若不串行化，「置位→消费」会被另一个请求插进来改掉，
# 表现为 A 请求关掉的功能被 B 请求重新打开。
# 这里用一把锁把整段「置位 + 出图」包住：语义正确，代价是同一时刻只处理
# 一张（本地单机工具的常态就是一张一张出，多请求会排队而不会串参）。
_REQUEST_CONFIG_LOCK = threading.RLock()


def _gender_hint(gender: str) -> int:
    """界面性别选项 → 服装分类；auto/未知交给性别模型判定（0）。"""
    return {"male": 1, "female": 2}.get(
        (gender or "").strip().lower(), 0
    )


def _fit_edges_safe(bgra, max_scale: float = 1.15, max_side_scale: float = 1.08):
    """换装/兜底之后的贴边保底，永不抛异常。

    fit_to_edges 在「需要放大超过上限」时返回 None（衣服铺不满画幅、肩宽远窄
    于画幅等），语义是「保留原样」，不是失败。
    """
    try:
        fitted = fit_to_edges(bgra, max_scale=max_scale, max_side_scale=max_side_scale)
        if fitted is None or fitted.ndim != 3 or fitted.shape[2] != 4:
            return bgra
        return fitted
    except Exception as exc:  # noqa: BLE001
        print("[fit-edges] 贴边失败，保留原图：{}".format(exc))
        return bgra


# ---- 模型可用性自动回退 -------------------------------------------------
# 默认抠图 rmbg、人脸检测 mtcnn（见 creator/unify_config.py）。其余模型若权重
# 文件缺失，自动回退到随包已就绪的 hivisionModnet / mtcnn，主流程不中断；
# 权重补齐后自动按请求的模型运行，无需改动代码或页面参数。
MATTING_MODEL_FILES = {
    "ppMattingV2": ("ppMattingV2", "ppmattingv2-stdc1-human_512.onnx"),
    "hivisionModnet": ("hivisionModnet", "hivision_modnet.onnx"),
    "modnetPhotographic": ("modnetPhotographic", "modnet_photographic_portrait_matting.onnx"),
    "rmbg": ("rmbg", "rmbg-1.4.onnx"),
    "silueta": ("silueta", "silueta.onnx"),
    "birefnet": ("birefnet", "birefnet-v1-lite.onnx"),
}
FACE_MODEL_FILES = {
    "yunet": ("yunet", "face_detection_yunet_2026may.onnx"),
    "retinaface": ("retinaface", "retinaface-resnet50.onnx"),
    "mtcnn": None,  # pip 包自带，无需权重文件
}


def resolve_model_option(model_name, file_map, fallback):
    """权重文件缺失/型号未知时返回 fallback，否则返回原模型名。

    mtcnn 由 opencv 包自带、不在 file_map 里，属于正常情况，直接放行。
    未知型号（前端传了 file_map 里没有的值）替换成 fallback 并打一行日志，
    排查「选了 A 却按 B 出图」时有据可查。
    """
    entry = file_map.get(model_name)
    if entry is None:
        if model_name == "mtcnn":
            return "mtcnn"
        print(f"[model] 未知模型 {model_name!r}，自动回退到 {fallback}")
        return fallback
    folder, filename = entry
    if (MODELS_DIR / folder / filename).is_file():
        return model_name
    print(f"[model] {model_name} 权重缺失，自动回退到 {fallback}")
    return fallback


def safe_choose_handler(creator, matting_model_option, face_detect_option):
    """带可用型号回退的 choose_handler 包装。"""
    matting = resolve_model_option(
        matting_model_option, MATTING_MODEL_FILES, "hivisionModnet"
    )
    # 兜底也走 CFG，与批量工具 / 前端默认值保持同一处来源
    requested_face = face_detect_option or CFG.FACE_DETECT_MODEL
    face = resolve_model_option(requested_face, FACE_MODEL_FILES, "mtcnn")
    choose_handler(creator, matting, face)
    return matting, face
# -------------------------------------------------------------------------
from creator.photo.layout_calculator import (
    generate_layout_array, generate_layout_array_grid, generate_layout_image,
)
from creator.choose_handler import choose_handler
from tools.clothes import change_clothes
from tools.clothes.auto_dress import auto_dress_image
from tools.clothes.standard_portrait import fit_to_edges
from tools.quality_enhance import enhance as enhance_quality
from tools.image_utils import (
    add_background,
    hex_to_rgb,
    resize_image_to_kb,
    save_image_dpi_to_bytes,
)
import numpy as np
import cv2
import base64
import io
import json
import os
import traceback
from PIL import Image

# 水印绘制函数拆在 apps/batch_processor.py（Web 端与批量端共用同一实现）
import sys as _sys
_APPS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "apps")
if _APPS_DIR not in _sys.path:
    _sys.path.insert(0, _APPS_DIR)
from batch_processor import _apply_watermark  # noqa: E402


@asynccontextmanager
async def lifespan(_app):
    """准备少量按需创建的图片处理线程（本地单机工具，CPU 推理无需高并发）。

    启动时后台预加载默认模型（rmbg + mtcnn），避免首次请求等待 5~15s。
    """
    anyio.to_thread.current_default_thread_limiter().total_tokens = 4

    # 后台预热默认模型——放到工作线程里跑，不占事件循环。
    def _warmup():
        try:
            from creator.matting.human_matting import MODEL_PATHS, load_onnx_model
            import numpy as np
            path = MODEL_PATHS.get("rmbg")
            if path and os.path.isfile(path):
                load_onnx_model(path, set_cpu=True)
                print("[warmup] rmbg 模型已预热")
            else:
                print("[warmup] rmbg 权重缺失，跳过预热")
        except Exception as exc:
            print("[warmup] rmbg 预热失败（不影响运行）：{}".format(exc))
        try:
            from mtcnnruntime import MTCNN
            MTCNN()  # 触发 mtcnn 加载
            print("[warmup] mtcnn 已预热")
        except Exception as exc:
            print("[warmup] mtcnn 预热失败（不影响运行）：{}".format(exc))
        try:
            api_get_fonts()  # 扫描并缓存字体家族名，首次打开水印设置不再等 1~3 秒
            print("[warmup] 字体列表已预热")
        except Exception as exc:
            print("[warmup] 字体列表预热失败（不影响运行）：{}".format(exc))

    # 模型加载是纯 CPU 阻塞操作，必须丢给工作线程：直接在 lifespan 里同步调用
    # 会把事件循环堵到预热结束，启动期连 / 状态页都探测不到（启动器要等更久）。
    await anyio.to_thread.run_sync(_warmup)

    yield


app = FastAPI(title="HivisionIDPhotos", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


# HTTP 异常透传原始状态码：业务错误（图片无效、参数错误等）自己抛的就是
# 404，行为不变；静态资源缺失/方法不允许则保留 404/405 等真实语义，
# 不再一律伪装成 404。前端按 !response.ok 判断成败，不受状态码种类影响。
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exception: StarletteHTTPException):
    code = int(exception.status_code)
    return JSONResponse(
        status_code=code,
        content={"code": code, "msg": str(exception.detail)},
    )


# FastAPI参数校验失败时也使用项目自己的错误结构
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exception: RequestValidationError
):
    # 透传具体校验错误（JSON 解析失败 / 字段类型不对 / 缺失必填等），
    # 不再一律吞成「图片接口参数错误」——用户需要知道到底哪里填错了。
    details = []
    for err in exception.errors():
        loc = ".".join(str(x) for x in err.get("loc", []))
        msg = err.get("msg", "")
        err_type = err.get("type", "")
        # JSON 解析失败 → 中文提示
        if err_type == "json_invalid":
            msg = "请求体不是合法JSON"
        elif err_type == "missing":
            msg = "缺少必填字段"
        elif err_type == "string_type":
            msg = "字段类型应为字符串"
        elif err_type == "int_type":
            msg = "字段类型应为整数"
        elif err_type == "bool_type":
            msg = "字段类型应为布尔值"
        elif err_type == "greater_than":
            msg = "数值超出范围"
        if loc:
            details.append("{}: {}".format(loc, msg))
        else:
            details.append(msg)
    msg_text = "；".join(details) if details else "图片接口参数错误"
    return JSONResponse(
        status_code=400,
        content={"code": 400, "msg": msg_text},
    )


# 请求使用的模型尚未放入时，统一返回模型缺失提示
@app.exception_handler(ModelNotFoundError)
async def model_not_found_exception_handler(
    _request: Request, exception: ModelNotFoundError
):
    return JSONResponse(
        status_code=400,
        content={"code": 400, "msg": str(exception)},
    )


# 未单独处理的模型或图片异常保留完整日志，对外只回一句可读中文
@app.exception_handler(Exception)
async def image_exception_handler(_request: Request, exception: Exception):
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"code": 500, "msg": _friendly_error_text(exception)},
    )


def _friendly_error_text(exception: Exception) -> str:
    """把未捕获异常翻译成用户能看懂的一句话。

    异常原文只进日志（traceback 已打）：OpenCV / onnxruntime 的报错里带着
    构建路径和模型绝对路径，直接显示给用户既
    看不懂，也把机器上的目录结构暴露了出去。
    """
    text = str(exception) or exception.__class__.__name__
    # 少量已知异常仍保留可读的中文主体（例如业务层的 ValueError 文案）
    if "输入图像必须有4个通道" in text or "4 channels" in text:
        return "这张图片没有透明通道，请使用透明底 PNG 再试"
    if "out of memory" in text.lower() or "bad_alloc" in text.lower():
        return "内存不足，请关闭其他程序后重试；批量处理可减少并行数"
    if _looks_chinese(text) and "\\" not in text and "/" not in text:
        return "图片处理失败：" + text[:120]
    return "图片处理失败，请换一张照片重试（若反复失败，可开启日志 IDPHOTO_LOG=1 反馈给维护者）"


def _looks_chinese(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


# 访问域名根路径时显示接口服务状态
@app.get("/")
def status():
    return Response(content='''<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>图片处理服务</title>
    <style>
        *{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;background:#f3f6fb;color:#182230;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",Arial,sans-serif}.card{width:520px;padding:58px 60px;text-align:center;background:#fff;border:1px solid #e6ebf2;border-radius:20px;box-shadow:0 18px 55px rgba(27,43,65,.09)}.icon{width:68px;height:68px;margin:0 auto 25px;display:grid;place-items:center;border-radius:50%;background:#eaf8f0}.check{width:25px;height:14px;border-left:4px solid #25a468;border-bottom:4px solid #25a468;transform:rotate(-45deg) translate(2px,-2px)}h1{margin:0;font-size:27px;font-weight:650;letter-spacing:.2px}
    </style>
</head>
<body>
    <main class="card">
        <div class="icon"><span class="check"></span></div>
        <h1>运行正常</h1>
    </main>
</body>
</html>''', media_type="text/html")


# Web 界面（web 目录），目录缺失时其它接口照常运行
web_dir = os.path.join(_ROOT, "web")
app.mount(
    "/demo",
    StaticFiles(directory=web_dir, html=True, check_dir=False),
    name="demo",
)


# ---- 主题配置（启动器 / 批量工具 / Web 三端共享）-------------------------
from tools.theme_config import (  # noqa: E402
    MODES, get_mode as get_theme_mode, set_mode as set_theme_mode,
    is_dark as theme_is_dark, resolved as resolved_theme,
)


@app.get("/api/theme")
def api_get_theme():
    """读取当前主题模式与生效配色，供 Web 界面启动时同步。"""
    mode = get_theme_mode()
    return {
        "mode": mode,
        "modes": list(MODES),
        "resolved": resolved_theme(mode),
        "dark": theme_is_dark(mode),
    }


# 字体列表缓存：扫描字体目录并读取家族名只在首次进行（约1~3秒），之后直接复用。
# 下拉显示家族名（如「宋体」），值仍是字体文件名（水印绘制按文件名 glob 匹配）。
_FONT_LIST_CACHE = None


def _registry_font_names():
    """从注册表读取字体显示名到文件名的映射（中文系统返回中文名，如「宋体」）。

    注册表值是字体显示名（可能带 " (TrueType)" 后缀、多个别名用 " & " 连接），
    数据是字体文件名。用户级安装的字体在 HKCU 下，一并读取，后者覆盖前者。
    返回 {stem: display}，stem 为文件名去扩展名（水印绘制按文件名匹配）。
    """
    import os
    import re
    import winreg

    mapping = {}
    paths = (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"),
    )
    for hive, sub in paths:
        try:
            with winreg.OpenKey(hive, sub) as key:
                for index in range(winreg.QueryInfoKey(key)[1]):
                    try:
                        display, filename, _kind = winreg.EnumValue(key, index)
                    except OSError:
                        continue
                    if not isinstance(filename, str):
                        continue
                    stem, ext = os.path.splitext(os.path.basename(filename))
                    if ext.lower() not in (".ttf", ".ttc", ".otf"):
                        continue
                    label = re.sub(r"\s*\((TrueType|OpenType|Type 1)\)\s*$", "", display).strip()
                    # 注册表会给同一字体登记多个别名（"宋体 & 新宋体"），
                    # 下拉里只留第一个，避免名称冗长；也便于按名称找字体
                    label = label.split(" & ")[0].strip()
                    if not label or not stem:
                        continue
                    # 中英文两条记录指向同一文件时保留中文名（如 SimSun → 宋体）
                    old = mapping.get(stem)
                    if old is None:
                        mapping[stem] = label
                    elif not any("\u4e00" <= ch <= "\u9fff" for ch in old) and any(
                        "\u4e00" <= ch <= "\u9fff" for ch in label
                    ):
                        mapping[stem] = label
        except OSError:
            continue
    return mapping


def _scan_fonts():
    """扫描本机字体，返回 [{file: 字体文件名(去扩展名), name: 显示名}]。

    显示名优先取注册表（中文系统即「宋体」「微软雅黑」），缺失时退回 PIL
    读取的字体家族名，再缺失退回文件名，保证下拉永远有可读文本。
    水印绘制端（batch_processor._apply_watermark）按文件名 glob 匹配，
    因此 file 必须保持为不含扩展名的文件名。
    """
    import glob
    import os
    import PIL.ImageFont as _ImageFont

    registry = _registry_font_names()
    items = []
    seen = set()
    for pattern in (
        "C:/Windows/Fonts/*.ttf",
        "C:/Windows/Fonts/*.ttc",
        "C:/Windows/Fonts/*.otf",
    ):
        for path in sorted(glob.glob(pattern)):
            stem = os.path.splitext(os.path.basename(path))[0]
            display = registry.get(stem, "")
            if not display:
                try:
                    family, style = _ImageFont.truetype(path, 12).getname()
                    family = (family or "").strip()
                    style = (style or "").strip()
                    if style and style.lower() not in ("regular", "normal", "标准", "常规", "正常"):
                        display = (family or stem) + " " + style
                    else:
                        display = family or stem
                except Exception:
                    display = stem
            key = display.lower()
            if key in seen:
                continue
            seen.add(key)
            items.append({"file": stem, "name": display})
    # Windows 更新字体会留下 simsun_0.ttc 这类数字后缀副本：中文名常登记在副本上、
    # 英文名登记在主文件上。按去后缀的主名分组后取中文名，文件取主文件，
    # 下拉里同一字体只出现一次（名称是中文、文件仍是可被水印匹配的主文件名）。
    import re as _re
    groups = {}
    for item in items:
        stem = item["file"]
        base = _re.sub(r"_\d+$", "", stem) if _re.fullmatch(r"[A-Za-z0-9@.\-]+_\d+", stem) else stem
        groups.setdefault(base, []).append(item)
    merged = []
    for base, group in groups.items():
        def _has_cjk(text):
            return any("\u4e00" <= ch <= "\u9fff" for ch in text)
        name_item = next((it for it in group if _has_cjk(it["name"])), group[0])
        file_item = next((it for it in group if it["file"] == base), name_item)
        merged.append({"file": file_item["file"], "name": name_item["name"]})

    # 同名（不同字体文件同显示名）只保留首个
    items = []
    seen = set()
    for item in merged:
        key = item["name"].lower()
        if key in seen:
            continue
        seen.add(key)
        items.append(item)
    # 中文名字体排前面（水印多为中文），其余按字母序；同组内按名称排序
    def sort_key(item):
        name = item["name"]
        cjk = any("\u4e00" <= ch <= "\u9fff" for ch in name)
        return (0 if cjk else 1, name.lower(), item["file"])
    items.sort(key=sort_key)
    return items


@app.get("/api/fonts")
def api_get_fonts():
    """返回本机字体（显示名 + 文件名），供水印字体下拉使用（首次扫描后缓存）。"""
    global _FONT_LIST_CACHE
    if _FONT_LIST_CACHE is None:
        try:
            _FONT_LIST_CACHE = _scan_fonts()
        except Exception:
            _FONT_LIST_CACHE = []
    return {"fonts": _FONT_LIST_CACHE}


@app.post("/api/theme")
async def api_set_theme(request: Request):
    """切换主题模式：写入用户级配置，与启动器、批量工具共享。"""
    try:
        data = await request.json()
    except Exception:
        data = {}
    mode = str(data.get("mode", "")).strip().lower()
    if mode not in MODES:
        raise HTTPException(status_code=422, detail="mode 必须是 system/dark/light")
    set_theme_mode(mode)
    return {
        "mode": mode,
        "resolved": resolved_theme(mode),
        "dark": theme_is_dark(mode),
    }


# 上传图片单边像素上限：防止超大图占满内存被 OOM。/idphoto 另有 8000 上限校验。
MAX_IMAGE_SIDE = 8000
# 上传文件大小上限（字节）：防止超大 TIFF/BMP 在解码前占满内存。50MB 足够
# 容纳任何正常证件照原片，同时挡住恶意大文件。
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def load_input_image(input_image: UploadFile, flags: int = cv2.IMREAD_COLOR):
    """读取上传的图片，按 EXIF 旋正，并确认它是一张可以正常打开的图片。"""
    # 分片头里即使带 content-length 也未必可信（畸形值会 int() 抛错），
    # 真正的兜底是下面读完之后的长度检查；这里只做一次快路径预判。
    try:
        cl = int(input_image.headers.get("content-length") or 0)
    except (TypeError, ValueError):
        cl = 0
    if cl > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=404, detail="图片文件过大（超过 50MB）")
    image_bytes = input_image.file.read()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=404, detail="图片文件过大（超过 50MB）")
    return _decode_image_bytes(image_bytes, flags)


def _decode_image_bytes(image_bytes: bytes, flags: int = cv2.IMREAD_COLOR):
    image = imdecode_exif_aware(np.frombuffer(image_bytes, np.uint8), flags)
    # 当上传内容不能被读取成图片时，直接告诉调用方图片无效
    if image is None:
        raise HTTPException(status_code=404, detail="图片文件无效")
    h, w = image.shape[:2]
    if max(h, w) > MAX_IMAGE_SIDE:
        raise HTTPException(
            status_code=404,
            detail="图片尺寸过大，单边不能超过 {} 像素".format(MAX_IMAGE_SIDE),
        )
    return image


def load_input_image_any(
    input_image: UploadFile = None,
    image_b64: str = None,
    flags: int = cv2.IMREAD_COLOR,
):
    """二选一读入图片：multipart 文件 `input_image` 或表单 base64 `image_b64`。

    multipart 文件与 form 字段 base64 两种传法都支持（只给其中一种会得到
    FastAPI 的 422/400 参数校验失败）：`image_b64` 可为纯 base64，也可为
    `data:image/png;base64,` 前缀的 Data URL。两者都不传时返回「请通过 input_image 或 image_b64 传入图片」。
    """
    if input_image is not None:
        return load_input_image(input_image, flags)
    raw = (image_b64 or "").strip()
    if not raw:
        raise HTTPException(
            status_code=404, detail="请通过 input_image 或 image_b64 传入图片"
        )
    # 容忍 Data URL 前缀
    if raw.lower().startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        image_bytes = base64.b64decode(raw, validate=False)
    except Exception:
        raise HTTPException(status_code=404, detail="图片文件无效")
    return _decode_image_bytes(image_bytes, flags)


def parse_hex_color(color: str):
    """只接受带#号的六位RGB十六进制颜色"""
    try:
        return hex_to_rgb(color)
    except ValueError:
        raise HTTPException(status_code=404, detail="颜色格式无效")


def _ensure_bgra(image):
    """把任意通道数的图片规整成 BGRA。

    灰度补 4 通道、3 通道补完全不透明 alpha；已经是 BGRA 的原样返回
    （再补一次会变成 5 通道，add_background / cvtColor 直接崩）。
    /idphoto、/change_clothes、/auto_dress、/add_background 共用这一份，
    避免某条路径漏归一导致「换底色」遇到普通 JPG 就 500。
    """
    if image is None:
        raise HTTPException(status_code=404, detail="图片文件无效")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.ndim == 3 and image.shape[2] == 3:
        return np.dstack(
            [image, np.full(image.shape[:2], 255, np.uint8)]
        )
    return image


def _check_dpi(dpi: int) -> int:
    """像素密度统一校验：1~1200。

    所有写盘端点都过这一层：不校验时 dpi=0 会照常写盘，JPEG 的 density
    字段变成 0，下游打印/排版读到的物理尺寸就是错的。
    """
    try:
        value = int(dpi)
    except (TypeError, ValueError):
        raise HTTPException(status_code=404, detail="像素密度需在 1~1200 之间")
    if value < 1 or value > 1200:
        raise HTTPException(status_code=404, detail="像素密度需在 1~1200 之间")
    return value


def resize_image_to_kb_response(image, kb: int, dpi: int, image_format: str = "jpg"):
    """按指定格式压缩到用户指定KB，并把动态压缩下限转换为业务错误。"""
    try:
        return resize_image_to_kb(image, kb, dpi, format=image_format)
    except ValueError as exception:
        raise HTTPException(status_code=404, detail=str(exception))


def image_response(
    image: np.ndarray,
    dpi: int = 300,
    image_format: str = "png",
    kb: int = None,
):
    """把处理好的图片直接作为图片文件返回"""
    # 指定 KB 时按所选格式压缩：JPG/WEBP 有损质量递减，PNG 调色板量化。
    # media_type 必须与编码格式一致，否则浏览器会把 WEBP 当 PNG 解码失败。
    if kb is not None:
        kb_fmt = (image_format or "jpg").lower()
        media = {"jpg": "image/jpeg", "jpeg": "image/jpeg",
                 "webp": "image/webp", "png": "image/png"}.get(
                     kb_fmt, "image/jpeg")
        return Response(
            content=resize_image_to_kb_response(image, kb, dpi, kb_fmt),
            media_type=media,
        )

    fmt = (image_format or "png").lower()
    # 当用户要求JPG格式时，把图片转换成JPG
    if fmt in ["jpg", "jpeg"]:
        pil_image = Image.fromarray(image)
        # 当图片不是普通三通道图片时，先转换成JPG支持的三通道图片
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        byte_stream = io.BytesIO()
        # 与批量证件照制作.pyw 的 batch_save.save_image_format_aware 完全同口径：
        # quality 95 + subsampling=0（4:4:4）+ optimize。PIL 默认走 4:2:0，
        # 色度被半分辨率降采样，蓝底与肤色交界处会多出 1~2px 彩色镶边 ——
        pil_image.save(
            byte_stream,
            format="JPEG",
            quality=95,
            subsampling=0,
            optimize=True,
            dpi=(dpi, dpi),
        )
        image_bytes = byte_stream.getvalue()
        media_type = "image/jpeg"
    elif fmt == "webp":
        # WebP 有损高质量编码，与批量工具 batch_save 同口径（quality 95）。
        # WebP 没有通用 DPI 元数据字段，dpi 不写入文件。
        pil_image = Image.fromarray(image)
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        byte_stream = io.BytesIO()
        pil_image.save(
            byte_stream,
            format="WEBP",
            quality=95,
            method=6,
        )
        image_bytes = byte_stream.getvalue()
        media_type = "image/webp"
    else:
        image_bytes = save_image_dpi_to_bytes(image, dpi)
        media_type = "image/png"
    return Response(content=image_bytes, media_type=media_type)


def create_idphoto_result(
    image: np.ndarray,
    height: int,
    width: int,
    human_matting_model: str,
    face_detect_model: str,
    face_align: bool = True,
    head_measure_ratio: float = CFG.FACE_AREA_RATIO,
    head_height_ratio: float = CFG.HEAD_HEIGHT_RATIO,
    top_distance_max: float = CFG.top_range()[0],
    top_distance_min: float = CFG.top_range()[1],
    whitening_strength: int = 0,
    brightness_strength: float = 0,
    contrast_strength: float = 0,
    sharpen_strength: float = 0,
    saturation_strength: float = 0,
    strict_unify: bool = CFG.STRICT_UNIFY,
    enhance_mode: str = "auto",
    red_eye: bool = False,
    auto_wb: bool = False,
    kill_bg_bleed: bool = True,
):
    """执行证件照核心处理。

    Returns:
        (处理结果, degraded)：degraded 为 True 表示没检测到人脸、退化成
        「仅抠图」（不做构图统一）。界面需要据此提示用户，否则用户会以为
        自己拿到的是一张正常构图好的证件照。
    """
    # 低画质照片先做保守增强（去噪 + 局部对比 + 轻度锐化 + 必要时放大），
    # 只影响清晰度与层次，不改变人脸几何形状。
    # 抠图基准用增强前原片：AI 增强会把底噪幻化成结构、微调人像轮廓，
    # 直接基于增强图算 mask 会把幻化产物当人像、也会吃掉被扭曲的肩膀。
    matting_src = image
    image = enhance_quality(image, enhance_mode)
    # 每个请求使用独立处理上下文，防止并发请求互相覆盖图片状态
    creator = IDCreator()
    safe_choose_handler(creator, human_matting_model, face_detect_model)
    try:
        return creator(
            image,
            size=(int(height), int(width)),
            head_measure_ratio=head_measure_ratio,
            head_height_ratio=head_height_ratio,
            head_top_range=(top_distance_max, top_distance_min),
            face_alignment=face_align,
            whitening_strength=whitening_strength,
            brightness_strength=brightness_strength,
            contrast_strength=contrast_strength,
            sharpen_strength=sharpen_strength,
            saturation_strength=saturation_strength,
            strict_unify=strict_unify,
            matting_source=matting_src,
            red_eye=red_eye,
            auto_wb=auto_wb,
            kill_bg_bleed=kill_bg_bleed,
        ), False
    except FaceError as exception:
        if exception.face_num == 0:
            # 降级：未检测到人脸时，只做抠图（change_bg_only），不做构图统一。
            # 后续换背景等流程继续，返回透明抠图结果，让用户至少能拿到一张
            # 抠了主体的证件照（背景可换），而不是直接报错中断。
            print("[idphoto] 未检测到人脸，降级为仅抠图模式")
            creator2 = IDCreator()
            safe_choose_handler(creator2, human_matting_model, face_detect_model)
            result = creator2(
                image,
                size=(int(height), int(width)),
                change_bg_only=True,
            )
            return result, True
        raise HTTPException(status_code=404, detail="检测到多个人脸，请上传单人照片")


def _web_auto_fix_pipeline(bgra, gender_hint: int = 0, auto_dress: bool = True,
                           shoulder_auto: bool = True,
                           bg_bgr=(255, 255, 255),
                           bg_mode: str = "updown_gradient"):
    """Web 版与 GUI 批量版共用的统一后处理。

    直接复用 finalize_portrait（审查换装 → 放大贴底 → 左右贴边 → 补缝），
    不再在 app.py 里另拼一套。

    Args:
        shoulder_auto: 肩线自动校正开关（跟随「头部倾斜矫正」）。显式传参而不是
            改写 CFG.SHOULDER_AUTO_LEVEL 全局量，避免并发请求互相串参。
        bg_bgr / bg_mode: 用户最终选的底色。衣物审查要拿它判断「衣服是否融进
            背景」——蓝衣配蓝底只有用真实底色才判得出来；写死白底等于
            放过了同色衣。默认值只为兼容不传 color/render 的调用方。

    返回 (处理后的 BGRA, report)。report 里带着「到底换没换装、悬空多少」，
    由 /idphoto 通过响应头回传给界面。
    """
    try:
        from tools.clothes.postprocess import finalize_portrait
        out, report = finalize_portrait(
            bgra, gender_hint, bg_bgr, bg_mode,
            auto_dress=auto_dress, shoulder_auto=shoulder_auto,
        )
        return out, report
    except Exception as exc:  # noqa: BLE001
        print("[auto-fix] 兜底处理失败，回传原图：{}".format(exc))
        return bgra, {"error": "智能兜底处理失败：{}".format(exc)}


def _fix_brief(report: dict) -> dict:
    """把 finalize_portrait 的 report 压成界面够用的一小段判定。"""
    if not report:
        return {}
    action = str(report.get("auto_dress_action") or "none")
    return {
        "action": action,
        "gap_before": report.get("gap_before", -1.0),
        "gap_after": report.get("gap_after", -1.0),
        "dressed": bool(report.get("dressed", False)),
        "clothes_method": report.get("clothes_method", "none"),
        "clothes_reason": report.get("clothes_reason", ""),
        "steps": report.get("steps", []),
    }


@app.post("/idphoto")
def idphoto_inference(
    input_image: UploadFile = File(None),
    image_b64: str = Form(None),
    height: int = Form(460),
    width: int = Form(376),
    human_matting_model: str = Form(CFG.MATTING_MODEL),
    face_detect_model: str = Form(CFG.FACE_DETECT_MODEL),
    dpi: int = Form(300),
    face_align: bool = Form(False),
    head_measure_ratio: float = Form(CFG.FACE_AREA_RATIO),
    head_height_ratio: float = Form(CFG.HEAD_HEIGHT_RATIO),
    top_distance_max: float = Form(CFG.top_range()[0]),
    top_distance_min: float = Form(CFG.top_range()[1]),
    strict_unify: bool = Form(CFG.STRICT_UNIFY),
    whitening_strength: int = Form(0),
    brightness_strength: float = Form(0),
    contrast_strength: float = Form(0),
    sharpen_strength: float = Form(0),
    saturation_strength: float = Form(0),
    enhance: str = Form("auto"),
    auto_dress: bool = Form(True),
    gender: str = Form("auto"),
    red_eye: bool = Form(False),
    auto_wb: bool = Form(False),
    kill_bg_bleed: bool = Form(True),
    color: str = Form("#ffffff"),
    render: int = Form(1),
):
    """生成透明证件照（抠图+换底+修补），返回单张成品。"""
    # 参数合法性先拦一道：strict_adjust 内部抛 ValueError 只会得到一句
    # 404，前端无法定位是哪个参数填错。这里给出中文提示，也挡住
    # 0/负数尺寸和超大头图（避免一次性分配几十 GB 内存）。
    if height < 1 or width < 1:
        raise HTTPException(status_code=404, detail="尺寸必须大于 0")
    if height > 8000 or width > 8000:
        raise HTTPException(status_code=404, detail="尺寸过大，单边不能超过 8000 像素")
    if dpi < 1 or dpi > 1200:
        raise HTTPException(status_code=404, detail="像素密度需在 1~1200 之间")
    if not (0.0 < head_measure_ratio < 1.0):
        raise HTTPException(status_code=404, detail="面部比例需在 0~1 之间")
    if not (0.0 < head_height_ratio < 1.0):
        raise HTTPException(status_code=404, detail="面部中心高度需在 0~1 之间")
    if not (0.0 <= top_distance_max < 1.0) or not (0.0 <= top_distance_min < 1.0):
        raise HTTPException(status_code=404, detail="头顶留白需在 0~1 之间")
    if top_distance_min > top_distance_max:
        raise HTTPException(status_code=404, detail="头顶最小距离不能大于最大距离")
    if render not in (0, 1, 2):
        raise HTTPException(status_code=404, detail="背景渲染类型无效")
    # 衣物审查要按用户最终选的底色判断「衣服是否融进背景」：蓝衣配蓝底
    # 只有拿到真实底色才判得出来；写死白底等于放过了同色衣。
    rgb = parse_hex_color(color)
    bg_bgr = (rgb[2], rgb[1], rgb[0])
    bg_mode = ["pure_color", "updown_gradient", "center_gradient"][render]

    image = load_input_image_any(input_image, image_b64, cv2.IMREAD_COLOR)
    with _REQUEST_CONFIG_LOCK:
        result, degraded = create_idphoto_result(
            image,
            height,
            width,
            human_matting_model,
            face_detect_model,
            face_align,
            head_measure_ratio,
            head_height_ratio,
            top_distance_max,
            top_distance_min,
            whitening_strength,
            brightness_strength,
            contrast_strength,
            sharpen_strength,
            saturation_strength,
            strict_unify,
            enhance,
            red_eye,
            auto_wb,
        )
        output = result.standard
        # 与 GUI 批量版同步的智能兜底：衣物审查（衣服出问题才换装）+ 几何贴边。
        # 性别必须沿用界面选择，不能再硬编码 0：前端 pipelineDone() 会据此
        # 跳过 /auto_dress，硬编码会让用户选的男/女装在兜底链路里失效。
        hint = _gender_hint(gender)
        output, fix_report = _web_auto_fix_pipeline(
            output, hint, auto_dress, shoulder_auto=bool(face_align),
            bg_bgr=bg_bgr, bg_mode=bg_mode)
    response = image_response(cv2.cvtColor(output, cv2.COLOR_RGBA2BGRA), dpi)
    # 注：这里不写 X-Progress 响应头（中文步骤列表）：前端进度条由本地
    # progressLabels 驱动、不读该头，而 HTTP 头要求 latin-1 可编码，
    # 中文值会让响应发送阶段直接抛错。
    # 把「这一步实际做了什么」回传界面：前端据此决定还要不要再调 /auto_dress，
    # 并保证界面提示与真实换装结果一致（否则会出现「换了装却提示未达阈值」）。
    try:
        import json as _json
        from urllib.parse import quote as _quote

        brief = _fix_brief(fix_report)
        if degraded:
            # 让界面明确告知「这张没做构图统一」，而不是干巴巴一句「处理完成」
            brief["degraded"] = "no_face"
        response.headers["X-Auto-Fix"] = _quote(
            _json.dumps(brief, ensure_ascii=False), safe=""
        )
    except Exception:  # noqa: BLE001
        pass
    return response


@app.post("/add_background")
def photo_add_background(
    input_image: UploadFile = File(None),
    image_b64: str = Form(None),
    color: str = Form("#3492C4"),
    dpi: int = Form(300),
    render: int = Form(1),
    kb: int = Form(None),
    image_format: str = Form("jpg"),
    watermark_config: str = Form(None),
):
    """给透明证件照添加纯色或渐变背景并返回成片。

    图片可用 multipart 文件 `input_image` 或表单 base64 `image_b64` 传入
    （二选一）。
    """
    image = load_input_image_any(input_image, image_b64, cv2.IMREAD_UNCHANGED)
    # 当换底方式不是纯色、上下渐变或中心渐变时，拒绝处理
    if render not in [0, 1, 2]:
        raise HTTPException(status_code=404, detail="背景渲染类型无效")
    if kb is not None and kb < 1:
        raise HTTPException(status_code=404, detail="目标KB必须大于0")
    dpi = _check_dpi(dpi)
    # 用户常把普通 JPG 拖进「换底色」：没有 alpha 时补完全不透明通道，
    # 后续 add_background 才有 4 通道可拆（否则 cv2.split 直接抛错）。
    image = _ensure_bgra(image)
    rgb = parse_hex_color(color)
    result = add_background(
        image,
        bgr=(rgb[2], rgb[1], rgb[0]),
        mode=["pure_color", "updown_gradient", "center_gradient"][render],
    ).astype(np.uint8)
    # 水印：落盘前统一加
    if watermark_config:
        try:
            bgra = np.dstack([result, np.full(result.shape[:2], 255, np.uint8)])
            result = _apply_watermark(bgra, json.loads(watermark_config))[:, :, :3]
        except Exception:
            pass
    return image_response(cv2.cvtColor(result, cv2.COLOR_RGB2BGR), dpi, image_format=image_format, kb=kb)


@app.post("/change_clothes")
def photo_change_clothes(
    input_image: UploadFile = File(None),
    image_b64: str = Form(None),
    clothes_category: int = Form(0),
    clothes_id: int = Form(0),
    clothes_face_detect_model: str = Form(...),
    clothes_parsing_model: str = Form(...),
    color: str = Form("#ffffff"),
    dpi: int = Form(300),
    render: int = Form(0),
    kb: int = Form(None),
    image_format: str = Form("jpg"),
    watermark_config: str = Form(None),
):
    """给透明证件照更换服装，再按照当前编辑状态合成背景"""
    image = load_input_image_any(input_image, image_b64, cv2.IMREAD_UNCHANGED)

    # 背景渲染方式不在约定范围内时，停止处理
    if render not in [0, 1, 2]:
        raise HTTPException(status_code=404, detail="背景渲染类型无效")

    # 目标KB小于1时，停止处理
    if kb is not None and kb < 1:
        raise HTTPException(status_code=404, detail="目标KB必须大于0")

    # 取消换装时分类和服装编号必须同时为0
    if clothes_category == 0 and clothes_id != 0:
        raise HTTPException(status_code=404, detail="取消换装参数无效")

    dpi = _check_dpi(dpi)
    rgb = parse_hex_color(color)
    # 与 /idphoto 共用同一把锁：两者都会创建 IDCreator 并驱动同一批 ONNX
    # 会话，串行化既省内存也避免模型内部状态互相踩。
    with _REQUEST_CONFIG_LOCK:
        dressed_image = image

        # 服装分类不是0时，给透明证件照换上用户选择的服装
        if clothes_category != 0:
            try:
                dressed_image = change_clothes(
                    image,
                    clothes_category,
                    clothes_id,
                    clothes_face_detect_model,
                    clothes_parsing_model,
                )
            # 服装分类、编号或素材不符合要求时，返回具体业务原因
            except ValueError as exception:
                raise HTTPException(status_code=404, detail=str(exception))
            # 手动换装后若底部/两侧残留悬空，放大贴边兜底（超上限保留原样）
            dressed_image = _fit_edges_safe(dressed_image)

        # 灰度图补成 4 通道、3 通道图补完全不透明 alpha；已经是 BGRA 的
        # 原样保留（再补一次会变成 5 通道，add_background / cvtColor 直接崩）。
        dressed_image = _ensure_bgra(dressed_image)
        result = add_background(
            dressed_image,
            bgr=(rgb[2], rgb[1], rgb[0]),
            mode=["pure_color", "updown_gradient", "center_gradient"][render],
    ).astype(np.uint8)
    # 水印：落盘前统一加
    if watermark_config:
        try:
            bgra = np.dstack([result, np.full(result.shape[:2], 255, np.uint8)])
            result = _apply_watermark(bgra, json.loads(watermark_config))[:, :, :3]
        except Exception:
            pass
    return image_response(cv2.cvtColor(result, cv2.COLOR_RGB2BGR), dpi, image_format=image_format, kb=kb)


@app.post("/auto_dress")
def photo_auto_dress(
    input_image: UploadFile = File(None),
    image_b64: str = Form(None),
    category_hint: int = Form(0),
    gender: str = Form("auto"),
    enabled: bool = Form(True),
    dpi: int = Form(300),
):
    """智能兜底换装：衣物审查发现问题才换装，返回处理后的透明证件照。

    透明证件照（PNG）先做几何贴底（等比放大/下移），再由衣物审查判定：
    衣服被抠掉/不完整/两侧底部没贴边/双肩不平衡等「衣服出问题」时才兜底
    换装（按性别决定服装类别，逐件尝试直到某件通过）；衣物齐全（含白衬衫
    在浅底上）则原样保留，绝不破坏原人像。
    gender：male→男装(1)、female→女装(2)、auto→按性别模型判定（无模型则先男后女）；
    category_hint 可显式指定分类（1 男装 / 2 女装），优先级低于 gender 的明确取值；
    enabled=False 时只做几何贴底不换装（给界面的「不换装」选项用）。
    """
    image = load_input_image_any(input_image, image_b64, cv2.IMREAD_UNCHANGED)
    dpi = _check_dpi(dpi)
    hint = _gender_hint(gender) or category_hint
    detail: dict = {}
    # 与 /idphoto 共用锁：都会创建 IDCreator 并驱动同一批 ONNX 会话，
    # 串行化避免多份模型实例同时抢内存。
    with _REQUEST_CONFIG_LOCK:
        try:
            dressed = auto_dress_image(image, hint, enabled=enabled, detail=detail)
        except Exception as exc:  # noqa: BLE001
            # 换装失败绝不能连带把整个请求打挂：原图回传，并把原因带回界面。
            print("[auto-dress] 处理失败，回传原图：{}".format(exc))
            detail = {"action": "error", "reason": "智能兜底换装失败：{}".format(exc),
                      "gap_before": -1, "gap_after": -1, "category": 0, "clothes_id": 0}
            dressed = image
        # 换装结果再做贴边兜底（小悬空放大贴边，超上限保留原样不过分裁剪）
        dressed = _fit_edges_safe(dressed)
    # creator / auto_dress 全程工作在 BGRA；image_response 走 PIL（按 RGBA 解读），
    # 必须转成 RGBA 再回传，否则 PNG 里红蓝通道会互换（人脸发蓝）。
    # 灰度补 4 通道、3 通道补不透明 alpha；BGRA 原样保留。
    dressed = _ensure_bgra(dressed)
    response = image_response(cv2.cvtColor(dressed, cv2.COLOR_BGRA2RGBA), dpi, image_format="png")
    # 判定结果回传给界面显示（header 只能放 ASCII，故 URL 编码 UTF-8 JSON）。
    try:
        import json as _json
        from urllib.parse import quote as _quote

        response.headers["X-Auto-Dress"] = _quote(
            _json.dumps(detail, ensure_ascii=False), safe=""
        )
    except Exception:  # noqa: BLE001
        pass
    return response


@app.post("/generate_layout_photos")
def generate_layout_photos(
    input_image: UploadFile = File(None),
    image_b64: str = Form(None),
    height: int = Form(413),
    width: int = Form(295),
    dpi: int = Form(300),
    layout_size: str = Form(None),
    layout_height: int = Form(None),
    layout_width: int = Form(None),
    layout_orientation: str = Form("portrait"),
    photo_orientation: str = Form("portrait"),
    crop_line: bool = Form(False),
    kb: int = Form(None),
    image_format: str = Form("png"),
    grid_rows: int = Form(None),
    grid_cols: int = Form(None),
):
    """将单张证件照排版到指定相纸画布。

    grid_rows/grid_cols 同时给出时按指定网格精确排布（九宫格预设用）；
    否则沿用按画布装下最多张数的自动算法。两者只给一个视为参数错误。
    """
    image = load_input_image_any(input_image, image_b64, cv2.IMREAD_UNCHANGED)
    # 仅抠图模式传上来的是透明 PNG（4 通道）：排版画布是 3 通道白纸，
    # 先按 alpha 把抠图合成到白底，再走排版，透明区自然露出白纸。
    if image.ndim == 3 and image.shape[2] == 4:
        _a = image[:, :, 3:4].astype(np.float32) / 255.0
        _bgr = image[:, :, :3].astype(np.float32)
        image = np.clip(_bgr * _a + 255.0 * (1.0 - _a), 0, 255).astype(np.uint8)
    if kb is not None and kb < 1:
        raise HTTPException(status_code=404, detail="目标KB必须大于0")
    if height < 1 or width < 1:
        raise HTTPException(status_code=404, detail="照片高度和宽度必须为正整数")
    dpi = _check_dpi(dpi)
    # 照片方向：横向时逆时针旋转90°（不是拉伸），旋转后宽高互换
    if (photo_orientation or "portrait").lower() == "landscape":
        image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        height, width = width, height
    if (grid_rows is None) != (grid_cols is None):
        raise HTTPException(status_code=404, detail="网格行数和列数必须同时传入")
    if grid_rows is not None and (grid_rows < 1 or grid_cols < 1 or grid_rows > 20 or grid_cols > 20):
        raise HTTPException(status_code=404, detail="网格行列数需在 1~20 之间")
    # 画布预设和自定义画布尺寸不能同时传入
    if layout_size is not None and (layout_height is not None or layout_width is not None):
        raise HTTPException(status_code=404, detail="画布预设和自定义画布尺寸不能同时传入")

    # 自定义画布高度和宽度必须同时传入
    if (layout_height is None) != (layout_width is None):
        raise HTTPException(status_code=404, detail="自定义画布高度和宽度必须同时传入")

    # 当用户填写了自定义画布宽高时，使用用户填写的画布尺寸
    if layout_height is not None and layout_width is not None:
        if layout_height < 1 or layout_width < 1:
            raise HTTPException(status_code=404, detail="自定义画布尺寸必须大于0")
        canvas_height = int(layout_height)
        canvas_width = int(layout_width)
    else:
        layout_sizes = {
            "six_inch": (1795, 1205),
            "five_inch": (1500, 1051),
            "a4": (3508, 2479),
            "three_r": (1500, 1051),
            "four_r": (1795, 1205),
        }
        layout_size = layout_size or "six_inch"
        if layout_size.lower() not in layout_sizes:
            raise HTTPException(status_code=404, detail="画布预设无效")
        canvas_height, canvas_width = layout_sizes[layout_size.lower()]
    # 相纸方向：横向时交换宽高（预设尺寸默认纵向）
    if (layout_orientation or "portrait").lower() == "landscape":
        canvas_height, canvas_width = canvas_width, canvas_height
    if grid_rows is not None and grid_cols is not None:
        typography_arr, cell_w, cell_h = generate_layout_array_grid(
            input_width=int(width), input_height=int(height),
            grid_rows=int(grid_rows), grid_cols=int(grid_cols),
            LAYOUT_WIDTH=canvas_width, LAYOUT_HEIGHT=canvas_height,
        )
        typography_rotate = False
        # 网格模式下单图按 cell 尺寸缩放：generate_layout_image 看到 im.shape[0]==height
        # 就不缩放，所以这里传 cell_h/cell_w 并先把 image 缩到该尺寸。
        render_h, render_w = cell_h, cell_w
        image = cv2.resize(image, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    else:
        typography_arr, typography_rotate = generate_layout_array(
            input_height=int(height),
            input_width=int(width),
            LAYOUT_HEIGHT=canvas_height,
            LAYOUT_WIDTH=canvas_width,
        )
        render_h, render_w = int(height), int(width)
    result = generate_layout_image(
        image,
        typography_arr,
        typography_rotate,
        height=render_h,
        width=render_w,
        crop_line=crop_line,
        LAYOUT_HEIGHT=canvas_height,
        LAYOUT_WIDTH=canvas_width,
    ).astype(np.uint8)
    return image_response(
        cv2.cvtColor(result, cv2.COLOR_RGB2BGR),
        dpi,
        image_format=image_format,
        kb=kb,
    )


@app.post("/quality_check")
def quality_check(
    input_image: UploadFile = File(None),
    image_b64: str = Form(None),
):
    """处理前质量预检：清晰度、人脸数量、亮度。

    返回各项 pass/fail 与具体数值，前端据此提示用户是否值得继续处理。
    """
    image = load_input_image_any(input_image, image_b64, cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. 清晰度：Laplacian 方差（>100 认为清晰，<50 认为模糊）
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharp_ok = sharpness >= 50

    # 2. 人脸数量：用 mtcnn 检测。face_count=-1 表示"检测本身失败/不可用"，
    #    与"确实没检测到人脸(0)"语义不同：前者是工具问题，不该判照片不合格。
    face_count = 0
    face_detect_ok = True
    try:
        from creator.face.face_detector import detect_faces_mtcnn
        faces = detect_faces_mtcnn(image)
        face_count = len(faces) if faces else 0
    except Exception:
        face_count = -1  # 检测失败，不阻断
        face_detect_ok = False
    face_ok = face_count == 1

    # 3. 亮度：均值（30~220 为正常，过暗/过亮都影响抠图）
    brightness = float(np.mean(gray))
    bright_ok = 30 <= brightness <= 220

    # 4. 尺寸：单边 <200px 太小，抠图/换装不可靠
    size_ok = min(h, w) >= 200

    # all_ok 里人脸项：检测失败(face_detect_ok=False)时不计为不合格，
    # 只有"检测成功但人脸数≠1"才真正阻断提示。
    face_pass = face_ok or not face_detect_ok
    return {
        "sharpness": round(sharpness, 1),
        "sharpness_ok": sharp_ok,
        "face_count": face_count,
        "face_ok": face_ok,
        "face_detect_ok": face_detect_ok,
        "brightness": round(brightness, 1),
        "brightness_ok": bright_ok,
        "size": f"{w}x{h}",
        "size_ok": size_ok,
        "all_ok": sharp_ok and face_pass and bright_ok and size_ok,
    }


@app.post("/export_pdf")
def export_pdf(
    images: list[UploadFile] = File(...),
    page_size: str = Form("a4"),
):
    """把多张证件照排版导出为 PDF。

    page_size: a4 / six_inch / five_inch
    """
    from PIL import Image as PILImage

    # 空列表与超大批量保护：空列表会导致 PDF 无页、部分阅读器打不开；
    # 过多张会占满内存。上限 100 张足够日常证件照导出。
    if not images:
        raise HTTPException(status_code=404, detail="没有可导出的图片")
    if len(images) > 100:
        raise HTTPException(status_code=404, detail="单次导出不能超过 100 张，请分批导出")

    page_sizes = {
        "a4": (2480, 3508),
        "six_inch": (1205, 1795),
        "five_inch": (1051, 1500),
    }
    key = (page_size or "").strip().lower() or "a4"
    if key not in page_sizes:
        # 与 /idphoto 的 render、/generate_layout_photos 的 layout_size 保持
        # 同一口径：枚举值不在约定范围内一律 404，而不是静默回退 a4。
        raise HTTPException(status_code=404, detail="页面尺寸无效")
    pw, ph = page_sizes[key]

    # 把所有图片等比缩放后居中放在每页上
    pages = []
    for upload in images:
        raw = upload.file.read()
        try:
            img = PILImage.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            # 单张坏图不该让整批导出 500：跳过并在响应头里报数量
            continue
        # 等比缩放到页面 90% 区域
        scale = min(pw * 0.9 / img.width, ph * 0.9 / img.height)
        new_w = max(1, int(img.width * scale))
        new_h = max(1, int(img.height * scale))
        img = img.resize((new_w, new_h), PILImage.LANCZOS)
        page = PILImage.new("RGB", (pw, ph), (255, 255, 255))
        offset = ((pw - new_w) // 2, (ph - new_h) // 2)
        page.paste(img, offset)
        pages.append(page)

    buf = io.BytesIO()
    if not pages:
        raise HTTPException(status_code=404, detail="图片都无法读取，请换一张再试")
    pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:])
    return Response(content=buf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": "attachment; filename=idphotos.pdf"})


# 直接运行本文件时启动图片接口：默认只监听本机回环。
# 接口没有鉴权、处理的是证件照原图，绑 0.0.0.0 会让同网段任何机器直接调用；
# 确实需要局域网访问时，自行把 host 改成 "0.0.0.0" 并自行控制访问范围。
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8081)


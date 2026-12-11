# -*- coding: utf-8 -*-
"""批量处理核心逻辑。

从 apps/batch_gui.py 的 _run 方法拆出：图片收集、逐张处理、失败归档、日志落盘。
通过 msg_queue 通知 UI，cancel_event 控制中断，与 GUI 类解耦。
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import os
import re
import shutil
import threading
import time

import numpy as np

from tools.model_files import MODELS_DIR as _MODELS_DIR

# 模型权重缺失回退：映射与 server/app.py 保持一致。所选模型权重文件不存在时，
# 启动阶段自动降到随包已就绪的后备模型，不在出图阶段才抛 ModelNotFoundError。
_MATTING_MODEL_FILES = {
    "ppMattingV2": ("ppMattingV2", "ppmattingv2-stdc1-human_512.onnx"),
    "hivisionModnet": ("hivisionModnet", "hivision_modnet.onnx"),
    "modnetPhotographic": ("modnetPhotographic", "modnet_photographic_portrait_matting.onnx"),
    "rmbg": ("rmbg", "rmbg-1.4.onnx"),
    "silueta": ("silueta", "silueta.onnx"),
    "birefnet": ("birefnet", "birefnet-v1-lite.onnx"),
}
_FACE_MODEL_FILES = {
    "yunet": ("yunet", "face_detection_yunet_2026may.onnx"),
    "retinaface": ("retinaface", "retinaface-resnet50.onnx"),
    "mtcnn": None,  # pip 包自带，无需权重文件
}


def _resolve_model_option(model_name, file_map, fallback):
    """权重缺失或型号未知时返回 fallback；mtcnn 由 pip 包自带，直接放行。"""
    entry = file_map.get(model_name)
    if entry is None:
        return "mtcnn" if model_name == "mtcnn" else fallback
    folder, filename = entry
    if not (_MODELS_DIR / folder / filename).is_file():
        return fallback
    return model_name


class _BlockSink:
    """线程局部的「按图成组」日志缓冲。

    多线程时每张图的日志如果直接往界面里塞，几张图的行会交错在一起
    （A 的「悬空已贴边」夹在 B 的「发缘顺滑」中间），用户根本看不出哪行
    属于哪张照片。这里把单张图产生的 logfile 先攒起来，等这张图做完再
    一次性投递成一整块，界面按块显示，天然按图片分组。
    """

    def __init__(self):
        self._tls = threading.local()

    def _current(self):
        lines = getattr(self._tls, "lines", None)
        if lines is None:
            lines = self._tls.lines = []
        return lines

    def append(self, text):
        self._current().append(text)

    def drain(self):
        lines = self._current()
        out = list(lines)
        lines.clear()
        return out


class _NoteSink:
    """线程局部日志收集器。

    失败时要把「这张图一路上打过的 logfile」打包进失败记录。串行时一份就够，
    并行时多个线程同时在跑，共用一个 list 会把 A 的日志记到 B 头上，所以按
    线程各存一份（threading.local）。
    """

    def __init__(self):
        self._tls = threading.local()

    def _current(self):
        notes = getattr(self._tls, "notes", None)
        if notes is None:
            notes = self._tls.notes = []
        return notes

    def append(self, text):
        self._current().append(text)

    def clear(self):
        self._current().clear()

    def snapshot(self):
        return list(self._current())


def _clean_bottom_edge(bgra, rows=3):
    """清理成品最底部几行的半透明混合残留（换装模板底缘羽化 × 新底色）。

    换装路径合成后，模板衣料的底缘是羽化的半透明带，与新底色合成就是一条
    「衣料×背景」的混合色带；最终按固定尺寸裁切时这几行留在成品底部，
    表现为一条白边（没换装的图衣服自身实心，不出现）。处理：底部 rows
    行里「半透明且上一行是实心衣物」的像素，用上一行的实心颜色延伸并
    置为不透明；上一行也不是实心的（本来就该是背景）不动。
    """
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return bgra
    alpha = bgra[:, :, 3]
    h, w = alpha.shape
    solid = alpha >= 250
    # 多趟延伸：羽化带可能连续 2~3 行半透明，一趟只修到紧邻实心的
    # 那一行；每修好一行它就变成实心，下一趟继续向下延伸。
    for _ in range(rows):
        changed = False
        for y in range(h - 1, max(0, h - 1 - rows), -1):
            above = solid[y - 1] if y - 1 >= 0 else np.zeros(w, dtype=bool)
            semi = (alpha[y] > 0) & (alpha[y] < 250) & above
            if semi.any():
                bgra[y][semi, :3] = bgra[y - 1][semi, :3]
                alpha[y][semi] = 255
                solid[y] = True
                changed = True
        if not changed:
            break
    return bgra


# 每个并行线程的内存估算：一套「抠图 + 人脸 + 增强」模型常驻约 0.45 GB
# （rmbg 168MB / birefnet 214MB / gfpgan 325MB 三选一，加上 onnxruntime
# 的推理 arena 与中继缓冲）。取 480MB 偏保守，宁可少开线程也别换页。
_PER_WORKER_MEM = 480 * 1024 * 1024
# 系统与主线程余量：可用内存低于这个量时，再开线程就开始吃页面文件
_MEM_RESERVE = 1400 * 1024 * 1024


def available_memory_bytes():
    """当前可用物理内存（字节）。Windows 走 GlobalMemoryStatusEx，取不到返回 None。"""
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullAvailPhys)
    except Exception:
        return None
    return None


def memory_capped_workers(requested):
    """按可用物理内存给并行线程数封顶。

    界面允许把线程数勾到 CPU 核数，但每个线程都要各加载一套模型，内存不够时
    系统开始换页，吞吐反而下降，极端情况直接 MemoryError。这里按
    「(可用内存 - 预留) / 每线程估算」算出上限并返回说明文字，由调用方写进日志。

    Returns:
        (实际线程数, 提示文字)。未触发限制时提示文字为空串。
    """
    try:
        requested = int(requested)
    except Exception:
        return 1, ""
    if requested <= 1:
        return 1, ""
    avail = available_memory_bytes()
    if not avail:
        return requested, (
            "无法读取可用内存，保持 {} 线程（每线程约占 0.45 GB，请留意内存占用）"
            .format(requested)
        )
    budget = max(avail - _MEM_RESERVE, 0)
    cap = max(1, int(budget // _PER_WORKER_MEM))
    if requested <= cap:
        return requested, ""
    return cap, (
        "可用内存 {:.1f} GB，并行线程 {} → {}（每线程一套模型约 {:.2f} GB，"
        "另预留 {:.1f} GB 给系统）"
    ).format(
        avail / float(1024 ** 3),
        requested,
        cap,
        _PER_WORKER_MEM / float(1024 ** 3),
        _MEM_RESERVE / float(1024 ** 3),
    )


def _md5_of_file(path, chunk=1 << 20):
    """计算文件 MD5（分块读取，避免大文件一次性载入内存）。"""
    h = hashlib.md5()
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(chunk), b""):
                h.update(block)
        return h.hexdigest()
    except Exception:
        return None


def _maybe_rotate_landscape(image, face_model, msg_queue, fname):
    """横图兜底：原图检测不到人脸时尝试旋转 90° 再检一次。

    imread_unicode 已按 EXIF 旋正，这里只在「明显横图（宽 > 高×1.2）」
    且原图检不到脸时旋转 90° 重检；旋转版能检到脸就采用旋转版。
    返回 (image, rotated_bool)。
    """
    if image is None or image.ndim != 3 or image.shape[2] < 3:
        return image, False
    h, w = image.shape[:2]
    if w <= h * 1.2:  # 非明显横图，不动
        return image, False
    try:
        import cv2
        from creator.face.face_detector import detect_faces
    except Exception:
        return image, False
    model = face_model or "mtcnn"
    try:
        faces = detect_faces(image, model)
    except Exception:
        faces = []
    if faces:  # 原图已检到脸，无需旋转
        return image, False
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    try:
        faces_r = detect_faces(rotated, model)
    except Exception:
        faces_r = []
    if faces_r:
        msg_queue.put((
            "logfile",
            "{}：横图原图未检到人脸，旋转 90° 后检到，已采用旋转版".format(fname),
            "",
        ))
        return rotated, True
    return image, False


def _apply_watermark(bgra, config):
    """在成品 BGRA 图上绘制文字水印；config 为 None 或未启用时原样返回。

    config 支持的键（全部可选，缺省取默认值）：
      enabled     bool    是否启用水印（False/None = 不加）
      text        str     水印文字；自带换行按多行渲染
      rows        int     行数（text 无换行且 rows>1 时重复该文本 rows 行）
      angle       float   旋转角度（度，顺时针为正；0 = 不旋转）
      font_size   int     字号（像素）
      position    str     位置："top-left" / "center" / "bottom-right" 等
      color       str     十六进制颜色 "#RRGGBB"
    """
    if not config or not config.get("enabled"):
        return bgra
    text = str(config.get("text") or "").strip()
    if not text:
        return bgra
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return bgra
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] not in (3, 4):
        return bgra
    has_alpha = bgra.shape[2] == 4

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return bgra
    rows = int(config.get("rows") or 1)
    if rows > 1 and len(lines) == 1:
        lines = [lines[0]] * rows

    h, w = bgra.shape[:2]

    font = None
    font_name = str(config.get("font") or "").strip()
    if font_name:
        # 用户选定的字体：优先按名称匹配本机已安装字体。
        # 注意必须精确匹配文件名（stem 相等），不能用 simsun* 前缀模糊匹配：
        # simsunb.ttf（SimSun-ExtB，扩展 B 区字形）会排在 simsun.ttc 前面，
        # 常用汉字（如「啦」）不在其字表中，画出来全是方框豆腐块。
        import glob
        import os as _os
        hits = []
        for ext in ("*.ttf", "*.ttc", "*.otf"):
            hits.extend(glob.glob("C:/Windows/Fonts/" + font_name + "*" + ext))
        # 精确 stem 命中优先（simsun.ttc）；都没有才退回前缀命中的首个
        exact = [p for p in hits if _os.path.splitext(_os.path.basename(p))[0] == font_name]
        for path in (exact or hits):
            try:
                font = ImageFont.truetype(path, int(config.get("font_size") or 24))
                break
            except Exception:
                continue
    if font is None:
        for path in (
            "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
        ):
            try:
                if os.path.isfile(path):
                    font = ImageFont.truetype(path, int(config.get("font_size") or 24))
                    break
            except Exception:
                continue
    if font is None:
        try:
            font = ImageFont.load_default(size=int(config.get("font_size") or 24))
        except TypeError:
            font = ImageFont.load_default()

    try:
        hexstr = str(config.get("color") or "#808080").lstrip("#")
        fill = tuple(int(hexstr[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        fill = (128, 128, 128)

    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    line_h = font.size + 6
    blocks = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        blocks.append((line, bbox[2] - bbox[0], bbox[3] - bbox[1]))
    widest = max(b[1] for b in blocks) if blocks else 0

    pos = str(config.get("position") or "center").lower()
    parts = pos.split("-")
    v_pos = parts[0] if parts and parts[0] in ("top", "center", "bottom") else "center"
    h_pos = parts[1] if len(parts) > 1 and parts[1] in ("left", "center", "right") else "center"

    margin = 24
    total_h = line_h * len(lines)
    y = {"top": margin, "center": max(margin, (h - total_h) // 2),
         "bottom": max(margin, h - total_h - margin)}.get(v_pos, margin)
    for line, tw, th in blocks:
        x = {"left": margin, "center": max(margin, (w - widest) // 2),
             "right": max(margin, w - widest - margin)}.get(h_pos, margin)
        draw.text((x, y), line, font=font, fill=fill + (255,))
        y += line_h

    angle = float(config.get("angle") or 0)
    if abs(angle) > 0.1:
        canvas = canvas.rotate(-angle, resample=Image.BICUBIC)

    overlay = np.asarray(canvas)[:, :, :3]
    mask = np.asarray(canvas)[:, :, 3:4].astype("float32") / 255.0
    rgb = bgra[:, :, :3].astype("float32")[:, :, ::-1]
    out_rgb = rgb * (1 - mask) + overlay.astype("float32") * mask
    out_bgr = out_rgb[:, :, ::-1].astype("uint8")
    if has_alpha:
        alpha = np.full((h, w, 1), 255, dtype=np.uint8)
        return np.concatenate([out_bgr, alpha], axis=2)
    return out_bgr


def run_batch(
    in_dir, out_dir, height, width, color, fmt,
    face_ratio, top_margin, top_min, face_center, strict_unify,
    face_align, gender="auto", auto_dress=True, enhance_mode="ai",
    bg_mode="updown_gradient", matting_model=None, target_kb=None,
    dpi=300, shoulder_auto=None, red_eye=False, auto_wb=False,
    sizes=None, skip_existing=False, subdir_by_size=False,
    name_template="",
    *,
    msg_queue, cancel_event, matting_models, cfg,
    skip_files=None, watermark=None, max_workers=1, degraded_no_face=False,
    gen_report=False,
):
    """后台处理线程，只通过队列通知 UI。"""
    if shoulder_auto is None:  # 默认启用自动肩部处理
        shoulder_auto = True
    # 延迟导入，避免 GUI 打开时卡住。
    try:
        from batch_save import save_image_format_aware, save_image_to_kb
        from cv2_unicode import imread_unicode
        from creator import IDCreator
        from creator.choose_handler import choose_handler
        from tools.exceptions import FaceError
        # 肩线/换装等开关必须改「creator 实际使用的那个」unify_config 模块，
        # 不能用界面顶层按文件路径加载的 CFG 副本（_unify_config_local），
        # 二者不是同一对象，改副本不会影响 id_creator.py 里的判断。
        from creator import unify_config as creator_cfg
        from tools.image_utils import hex_to_rgb, add_background
        from tools.clothes.postprocess import finalize_portrait
        from tools.quality_enhance import enhance as enhance_quality
    except Exception as e:
        msg_queue.put(("fatal", f"依赖导入失败：{e}"))
        return

    # 肩线自动校正：没有独立开关，勾了「头部倾斜矫正」就跟着做
    # （小角度 warp 拉平 / 超大角度换一套模板衣服）。
    creator_cfg.SHOULDER_AUTO_LEVEL = bool(shoulder_auto)

    # 按可用内存给并行线程封顶：每线程各加载一套模型，内存不够会换页甚至
    # MemoryError。限制放在这里而不是界面，是为了让 API / 命令行调用也受约束。
    if max_workers > 1:
        max_workers, _cap_note = memory_capped_workers(max_workers)
        if _cap_note:
            msg_queue.put(("log", _cap_note))

    model = matting_model or cfg.MATTING_MODEL
    face_model = cfg.FACE_DETECT_MODEL

    model_before, face_before = model, face_model
    model = _resolve_model_option(model, _MATTING_MODEL_FILES, "hivisionModnet")
    face_model = _resolve_model_option(face_model, _FACE_MODEL_FILES, "mtcnn")
    if model != model_before:
        msg_queue.put(("log", f"[model] {model_before} 权重缺失，自动回退到 {model}"))
    if face_model != face_before:
        msg_queue.put(("log", f"[model] {face_before} 权重缺失，自动回退到 {face_model}"))

    # 并行安全：每个工作线程惰性创建自己的 IDCreator（实例状态不共享，
    # 模型推理内部已有锁）；串行路径沿用下方一次性创建的 creator，行为不变。
    _tls = threading.local()

    def _worker_creator():
        c = getattr(_tls, "creator", None)
        if c is None:
            c = IDCreator()
            choose_handler(c, model, face_model)
            _tls.creator = c
        return c

    creator = None
    if max_workers <= 1:
        try:
            creator = IDCreator()
            choose_handler(creator, model, face_model)
        except Exception as e:
            msg_queue.put(("fatal", f"初始化模型失败：{e}"))
            return

    # 收集图片文件（递归），支持中文
    # 入口收集全部常见图片格式（含 BMP）；输出格式只由界面选择（jpg/png/webp）
    # 决定、不跟随输入后缀，因此 BMP 等输入也能按所选格式输出。
    IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = []
    for root, dirs, names in os.walk(in_dir):
        # 跳过隐藏/系统目录（可选）
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for n in names:
            ext = os.path.splitext(n)[1].lower()
            if ext in IMG_EXT:
                fpath = os.path.join(root, n)
                # 问题文件预扫描结果（GUI 传入的 abspath 集合）
                if skip_files and os.path.normcase(os.path.abspath(fpath)) in skip_files:
                    msg_queue.put(("log", "问题文件跳过：{}".format(n)))
                    continue
                files.append(fpath)
    files.sort()
    # 重复文件去重用的 MD5：**按需计算**（第一次处理到这张图时才算），
    # 不在开跑前把整个目录扫一遍 —— 上千张图时那一步会让用户盯着
    # 「正在处理」干等几十秒，而绝大多数批次的目录里根本没有重复文件。
    file_hashes: dict = {}
    _hash_lock = threading.Lock()

    def _hash_of(path):
        with _hash_lock:
            if path in file_hashes:
                return file_hashes[path]
        digest = _md5_of_file(path)
        with _hash_lock:
            file_hashes[path] = digest
        return digest

    if not files:
        msg_queue.put(("fatal", "输入文件夹中未找到任何图片。"))
        return

    # 尺寸列表：sizes 为 None 时用单尺寸 (height, width)；为列表时逐个解析 "WxH"
    if sizes is None:
        size_list = [(height, width)]
        size_labels = [f"{width}x{height}"]
    else:
        size_list = []
        size_labels = []
        for s in sizes:
            try:
                w_str, h_str = str(s).strip().lower().split("x")
                size_list.append((int(h_str), int(w_str)))
                size_labels.append(f"{w_str}x{h_str}")
            except Exception:
                size_list.append((height, width))
                size_labels.append(f"{width}x{height}")
    # 扁平化任务：每张图 × 每个尺寸一条
    tasks = [
        (fpath, sz, lab)
        for fpath in files
        for sz, lab in zip(size_list, size_labels)
    ]
    total = len(tasks)
    msg_queue.put(("progress", 0, total))
    if len(size_list) > 1:
        msg_queue.put(("log", f"共发现 {len(files)} 个图片文件，"
                            f"按 {len(size_list)} 种尺寸处理，合计 {total} 项…"))
    else:
        msg_queue.put(("log", f"共发现 {len(files)} 个图片文件，开始处理…"))
    # 明确告知覆盖策略：同名成品会被本轮覆盖（仅本批次内重名自动加序号）。
    msg_queue.put(("log", "说明：输出目录中与源文件同名的旧成品会被本轮覆盖；如需保留请先移走。"))
    # 反查显示名：后台线程不能直接读 StringVar（tkinter 非线程安全），
    # 拿传入的内部名反查既可，也避免界面在跑的时候被改掉造成日志与实物不符。
    model_label = next(
        (k for k, v in matting_models.items() if v == model), model
    )
    msg_queue.put(
        ("log", f"抠图模型：{model_label}【质量门禁异常时自动换 birefnet 重抠】")
    )
    msg_queue.put((
        "log",
        "统一规格：面部比例={:.3f}，头顶最大距离={:.3f}，头顶最小距离={:.3f}，"
        "面部中心高度={:.3f}，纵向按{}".format(
            face_ratio, top_margin, top_min, face_center,
            "头顶距离区间" if strict_unify
            else "头顶距离区间【未严格统一，旧流程再校正一次】",
        ),
    ))

    # 解析颜色为 RGB，再转 BGR
    try:
        # 本工程的 hex_to_rgb 要求 "#RRGGBB"，原稳定版只要求 "RRGGBB"
        rgb = hex_to_rgb(color if color.startswith("#") else "#" + color)
        bgr = (rgb[2], rgb[1], rgb[0])
    except Exception as exc:
        print("[batch] 颜色解析失败，回退默认红：{}".format(exc))
        bgr = (196, 30, 46)  # 默认红

    # ── 失败日志收集 ────────────────────────────────────────────────
    # 用队列代理拦截 logfile 消息，按图片归集处理过程日志。只有真的出现
    # 失败时才把它们连同错误一起写进「处理失败/处理失败日志.txt」；全部
    # 成功时不产生任何日志文件，也不创建「处理失败」目录。
    note_sink = _NoteSink()   # 每个线程一份，见 _NoteSink
    block_sink = _BlockSink()  # 同上的「按图成组」日志缓冲，见 _BlockSink
    failed_records: list = []
    real_queue = msg_queue

    class _CaptureQueue:
        """只拦截 put，其余队列方法一律委托给真实队列。

        ⚠ 主线程的 ``_poll_queue`` 每 100ms 调 ``get_nowait()`` 消费消息。
        代理若只实现 put，消息泵会持续抛 AttributeError，表现为「处理中
        日志窗体和进度条完全不动、结束后才刷出来」。__getattr__ 保证
        get_nowait / get / empty / qsize 等全部原样可用。

        单张图的细节行全部收进 _BlockSink，等这张图结束时整块投递，
        多线程下也不会互相插队。
        """

        def __init__(self, q, sink, block):
            self._q = q
            self._sink = sink
            self._block = block

        def put(self, item, *args, **kwargs):
            if isinstance(item, tuple) and item and item[0] == "logfile":
                text = str(item[1]) if len(item) > 1 else ""
                self._sink.append(text)
                self._block.append(text)
                return None
            return self._q.put(item, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._q, name)

    msg_queue = _CaptureQueue(real_queue, note_sink, block_sink)
    bg_mode_zh = {"updown_gradient": "上下渐变", "center": "中心渐变",
                  "pure_color": "纯色"}.get(bg_mode, bg_mode)
    gender_zh = {"auto": "自动", "male": "男装", "female": "女装"}.get(
        gender, gender)
    enhance_zh = {"auto": "自动", "ai": "重建", "force": "传统",
                  "off": "关闭"}.get(enhance_mode, enhance_mode)
    # 人脸模型名取实际配置，改 CFG 默认值时日志依旧准确
    face_model_label = face_model
    # 输出格式显示名（KB 模式与常规模式同口径：所选格式即为实际格式）
    actual_fmt = {
        "webp": "WEBP", "png": "PNG", "jpg": "JPG", "jpeg": "JPG",
    }.get(fmt, fmt.upper())
    settings_line = (
        "尺寸 {}x{} · 底色 {} · {} · 抠图 {} · 人脸 {} · "
        "面部比例 {:.3f} · 头顶最大/最小 {:.3f}/{:.3f} · 面部中心 {:.3f} · "
        "严格统一 {} · 头部倾斜矫正 {} · 智能兜底换装 {} · 换装性别 {} · "
        "画质处理 {} · 输出格式 {} · 输出大小 {} · 像素密度 {}DPI"
    ).format(height, width, color, bg_mode_zh, model_label, face_model_label,
             face_ratio, top_margin, top_min, face_center,
             "开" if strict_unify else "关", "开" if face_align else "关",
             "开" if auto_dress else "关", gender_zh, enhance_zh,
             actual_fmt,
             "{}KB".format(target_kb) if target_kb else "不限", dpi)
    err_kind_zh = {
        "FaceError": "人脸检测错误", "ValueError": "数据或参数错误",
        "RuntimeError": "运行时错误", "FileNotFoundError": "文件不存在",
        "OSError": "文件读写错误", "IndexError": "数组越界",
        "TypeError": "类型错误", "AttributeError": "对象属性错误",
        "KeyError": "键不存在", "error": "图像处理错误",
    }

    ok = 0
    fail = 0
    stopped = 0   # 因取消而跳过的张数
    dedup_skip = 0   # 重复文件跳过
    resume_skip = 0   # 断点续传跳过
    success_records: list = []   # 成功清单（汇总报告用）
    batch_start = time.time()    # 整批计时起点
    # 递归收集时不同子目录可能有同名文件（a\1.jpg 与 b\1.jpg），直接按
    # 文件名落盘后一张会覆盖前一张。这里记录本批次已用过的输出路径，
    # 重名时追加 _2/_3 后缀（上一轮遗留的成品仍按原约定覆盖）。
    used_outputs = set()
    used_outputs_lock = threading.Lock()

    def _unique_output(path):
        # 并行时多线程同时落盘，查重与登记必须原子，否则两个线程会拿到同一路径
        with used_outputs_lock:
            key = os.path.normcase(os.path.abspath(path))
            if key not in used_outputs:
                used_outputs.add(key)
                return path
            stem, suffix = os.path.splitext(path)
            seq = 2
            while True:
                cand = "{}_{}{}".format(stem, seq, suffix)
                cand_key = os.path.normcase(os.path.abspath(cand))
                if cand_key not in used_outputs:
                    used_outputs.add(cand_key)
                    return cand
                seq += 1

    # ---- 单张任务：串行与并行共用同一份实现 --------------------------
    # 并行时每个线程用自己的 IDCreator（ONNX 会话不共享），计数器与队列
    # 消费只在主线程做；本函数只往队列 put，不改任何跨任务累计量。
    seen_hashes = set()   # (MD5, 尺寸标签)：同一张图的不同尺寸不是重复
    seen_lock = threading.Lock()     # 去重登记
    archive_lock = threading.Lock()  # 「处理失败」目录里同名文件的编号

    def _output_layout(fpath, size_label):
        """算出这张图的输出目录与目标文件名（不含同名去重后缀）。

        只依赖文件名模板、尺寸标签、底色和输出格式，全是字符串运算，
        所以可以在跑模型之前就调用——断点续跑要靠它提前判定「已处理过」。
        """
        base = os.path.splitext(os.path.basename(fpath))[0]
        if name_template:
            try:
                base = (
                    name_template
                    .replace("{name}", base)
                    .replace("{size}", size_label)
                    .replace("{color}", color)
                )
                base = re.sub(r'[\\/:*?"<>|]', "_", base).strip() or base
            except Exception:
                pass
        # 后缀一律按界面选择的输出格式决定，与是否指定 KB 无关——
        # 三种格式（JPG/PNG/WEBP）都支持 KB 压缩；也不沿用输入后缀，
        # BMP 等输入同样转成所选格式。
        if fmt == "webp":
            ext = ".webp"
        elif fmt in ("jpg", "jpeg"):
            ext = ".jpg"
        else:
            ext = ".png"

        # 多尺寸但未分子目录时，把尺寸拼进文件名，避免不同尺寸互相覆盖
        if len(size_list) > 1 and not subdir_by_size:
            base = f"{base}_{size_label}"

        # 按尺寸分子目录：进入以尺寸命名的子目录（如 295x413/）
        out_root = (
            os.path.join(out_dir, size_label)
            if subdir_by_size else out_dir
        )
        return out_root, os.path.join(out_root, f"{base}{ext}")

    def _task_impl(idx, fpath, size, size_label):
        """处理单张。返回 (状态, 载荷)，状态：

        ok / fail  → 载荷是记录 dict
        dup / resume / cancel → 载荷是文件名或 None
        """
        note_sink.clear()
        # 检查点 0：线程池里已排队但被取消，直接放弃，不必再跑模型
        if cancel_event.is_set():
            return "cancel", None
        fname = os.path.basename(fpath)
        # 重复文件去重：内容相同且输出尺寸相同才跳过（同一张图的各档尺寸
        # 是不同成品，不能当成重复）
        fhash = _hash_of(fpath)
        if fhash is not None:
            dedup_key = (fhash, size_label)
            with seen_lock:
                if dedup_key in seen_hashes:
                    return "dup", fname
                seen_hashes.add(dedup_key)
        # 断点续跑：输出已存在就直接返回，**不进模型**。判定放在落盘之前、
        # 推理之前，重跑几百张才真的省下整条处理链的时间，而不是只省写文件。
        out_root, out_target = _output_layout(fpath, size_label)
        if skip_existing and os.path.exists(out_target):
            msg_queue.put((
                "logfile",
                f"[{idx}/{total}] 跳过已处理：{fname}（{size_label}）", "",
            ))
            return "resume", fname
        # 串行沿用外部建好的 creator；并行时每个线程惰性各建一套
        cr = _worker_creator() if max_workers > 1 else creator
        img_start = time.time()
        try:
            # 读图（用 Unicode 安全方式，支持中文路径）
            input_image = imread_unicode(fpath)
            if input_image is None:
                raise RuntimeError("无法读取图像")

            # 横图兜底：原图检不到人脸时旋转 90° 重检（EXIF 已由 imread_unicode 处理）
            input_image, _rotated = _maybe_rotate_landscape(
                input_image, face_model, msg_queue, fname
            )

            # 低画质增强（去噪 + 局部对比 + 轻度锐化，必要时放大/超分）。
            # enh_rep 回报本次实际走的路径：默认 AI 修复每张要多 2s 左右，
            # 日志里标一下，免得用户以为卡住。
            enh_rep: dict = {}
            # 抠图基准：增强前原片。Real-ESRGAN 会把底噪幻化成结构、微调
            # 人像轮廓，直接基于增强图算 mask 会把幻化产物当人像、也会吃掉
            # 被扭曲的肩膀，所以 mask 一律取自增强前的原片。
            matting_src = input_image
            input_image = enhance_quality(input_image, enhance_mode, report=enh_rep)
            # 源图本来就只剩色块时，提醒一句：超分补不回已经消失的五官，
            # 否则用户会以为是工具把脸做糊了。
            # 阈值与 quality_enhance.SHARPNESS_AI_MIN 保持一致（25）：定得太高
            # 会把大量正常照片误报成「细节丢失」，也会让本不该增强的照片
            # 白跑一遍增强。
            src_sharp = enh_rep.get("sharpness")
            if src_sharp is not None and src_sharp < 25:
                msg_queue.put((
                    "logfile",
                    f"源图清晰度仅 {src_sharp:.0f}【细节基本丢失】，"
                    f"成品只能尽量锐化，建议换原片重扫", "",
                ))
            # 人脸专属修复提示：让处理框明确告知走了 GFPGAN 重建
            if enh_rep.get("face_restored", 0) > 0:
                msg_queue.put((
                    "logfile",
                    f"AI 人脸修复：已用 GFPGAN 重建五官清晰度"
                    f"（{enh_rep.get('face_restored')} 张脸）", "",
                ))

            # 证件照生成
            try:
                result = cr(
                    input_image,
                    size=size,
                    head_measure_ratio=face_ratio,
                    head_height_ratio=face_center,
                    # 纵向定位与 Web 端同口径：头顶留白由最大/最小距离区间给出
                    head_top_range=(top_margin, top_min),
                    strict_unify=strict_unify,
                    face_alignment=face_align,
                    red_eye=red_eye,
                    auto_wb=auto_wb,
                    # 与 Web 端一致：不单独用「面部中心高度」定位，
                    # 纵向位置统一交给头顶距离区间
                    head_center_height=None,
                matting_source=matting_src,
            )
            except FaceError as e:
                # 无人脸降级：0 张脸不整张失败，退化为「仅抠图换底」
                if degraded_no_face and getattr(e, "face_num", None) == 0:
                    msg_queue.put((
                        "logfile",
                        f"未检测到人脸，启用降级模式【仅抠图换底】",
                        "",
                    ))
                    result = cr(
                        input_image,
                        size=size,
                        head_measure_ratio=None,
                        strict_unify=False,
                        head_center_height=None,
                        change_bg_only=True,
                        matting_source=matting_src,
                    )
                else:
                    raise

            # 检查点 2：推理做完但还没落盘，取消时丢掉当前这张直接收尾
            if cancel_event.is_set():
                return "cancel", None

            # 抠图门禁若触发过（前景异常 → 换了兜底模型），把结论摊到日志里
            note = getattr(getattr(cr, "ctx", None), "matting_guard_note", "")
            if note:
                msg_queue.put(("logfile", f"{note}", ""))
            # 软残影清理（原片投影/光晕）同理
            rn = getattr(getattr(cr, "ctx", None), "residue_clean_note", "")
            if rn:
                msg_queue.put(("logfile", f"{rn}", ""))
            # 单侧肩部修补（镜像补肩）同理
            sr_note = getattr(getattr(cr, "ctx", None), "shoulder_repair_note", "")
            if sr_note:
                msg_queue.put(("logfile", f"{sr_note}", ""))
            # 发缘顺滑（第 1.07 步）结论同理
            hs_note = getattr(getattr(cr, "ctx", None), "hair_smooth_note", "")
            if hs_note:
                msg_queue.put(("logfile", f"{hs_note}", ""))

            # 加背景色
            def _process_bg(rgba_bgra):
                bg = add_background(rgba_bgra, bgr=bgr, mode=bg_mode)
                bg = bg.astype("uint8")
                # 加上 alpha 通道（全不透明）
                a = np.full((bg.shape[0], bg.shape[1], 1), 255, dtype=np.uint8)
                return np.concatenate([bg, a], axis=2)

            # 统一后处理：审查换装 → 等比放大贴底 → 左右贴边 → 微缝补边。
            # ⚠ 这里曾为「避免重复」在换装成功后跳过整段放大贴底，结果
            # 换装模板输出的人像偏小（底空约 13%），只剩 fit_to_edges 又
            # 被放大上限拒收，成品同时出现底部悬空和两侧空白条。
            # 现在交给 finalize_portrait：每步只做一次，换装后照常放大贴边，
            # 但 allow_dress=False 保证不会二次换装。
            # result.standard 是 BGRA；add_background 与
            # change_clothes 也按 BGRA 处理，不要转通道否则衣服红蓝反色。
            gender_hint = {"male": 1, "female": 2}.get(gender, 0)

            # 第二轮归一化的单值留白取区间中点（max=min 时与原行为完全一致）
            mid_top = (float(top_margin) + float(top_min)) / 2.0
            def _postprocess(bgra):
                if bgra is None:
                    return None
                out, rep = finalize_portrait(
                    bgra, gender_hint, bgr, bg_mode,
                    ratio=face_ratio, top_margin=mid_top,
                    auto_dress=auto_dress,
                )
                method = rep["clothes_method"]
                if method == "shoulder_dress":
                    msg_queue.put((
                        "logfile",
                        "肩线过度不平，已换用模板服装（{}）".format(
                            "·".join(rep["steps"])), "",
                    ))
                elif method == "dress":
                    msg_queue.put((
                        "logfile",
                        "衣物审查【{}】，已自动换装并统一头部规格".format(
                            rep["clothes_reason"]), "",
                    ))
                elif rep["clothes_reason"]:
                    # 说清「为什么没换成」：多数是换装模板的领口与这张图的
                    # 可见皮肤区对不上（几何限制，换哪件都一样），不是漏做。
                    _dd = rep.get("clothes_detail") or {}
                    _why = _dd.get("dress_fail") or _dd.get("reason") or ""
                    _tail = _why if _why else "仅做几何补齐（底边/两侧）"
                    msg_queue.put((
                        "logfile",
                        "衣物审查【{}】，未换装：{}".format(
                            rep["clothes_reason"], _tail), "",
                    ))
                if rep["auto_dress_action"] not in ("none", "disabled", "skipped"):
                    msg_queue.put((
                        "logfile",
                        "悬空 {:.1%} -> {:.1%}，已放大贴边（{}）".format(
                            rep["gap_before"], rep["gap_after"],
                            "·".join(rep["steps"])), "",
                    ))
                return out

            std_post = _postprocess(result.standard)
            std_bgra = _clean_bottom_edge(_process_bg(std_post))

            # 水印：落盘前统一加
            if watermark:
                std_bgra = _apply_watermark(std_bgra, watermark)

            # 命名与输出路径已在任务开头算好（out_root / out_target），这里直接用
            os.makedirs(out_root, exist_ok=True)
            out_path = _unique_output(out_target)

            # 保存成品
            if target_kb:
                save_image_to_kb(std_bgra, out_path, target_kb, dpi=dpi)
            else:
                save_image_format_aware(std_bgra, out_path, dpi=dpi)
            try:
                out_bytes = os.path.getsize(out_path)
            except OSError:
                out_bytes = 0

            enh_tag = {
                "ai": "重建", "legacy": "传统", "clean": "清噪",
                "skip": "无需增强", "off": "未增强",
            }.get(enh_rep.get("kind", ""), "")
            suffix = f" 【{enh_tag}】" if enh_tag else ""
            msg_queue.put(
                ("logfile", f"[{idx}/{total}] 成功（{size_label}）{suffix}", "")
            )
            # 计数与成功清单由主线程汇总，这里只回传单条记录
            return "ok", {
                "idx": idx, "total": total, "name": fname,
                "elapsed": time.time() - img_start,
                "path": out_path, "bytes": out_bytes,
            }
        except Exception as e:
            # 失败照片把**原图**复制一份到输出目录的「处理失败」子文件夹，
            # 方便用户直接挑出来重拍/换设置重试。子目录只在真有失败时才
            # 创建（全部成功时输出目录保持干净）；复制而非移动，输入目录
            # 原片不动。输入是递归收集的，不同子目录可能同名，故加序号避免覆盖。
            note = ""
            archived_name = ""
            try:
                failed_dir = os.path.join(out_dir, "处理失败")
                # 并行时两个线程可能同时给同名原图挑序号，必须在锁里挑+复制
                with archive_lock:
                    os.makedirs(failed_dir, exist_ok=True)
                    src_name = os.path.basename(fpath)
                    dst = os.path.join(failed_dir, src_name)
                    if os.path.exists(dst):
                        stem, name_ext = os.path.splitext(src_name)
                        seq = 2
                        while os.path.exists(
                            os.path.join(failed_dir, f"{stem}_{seq}{name_ext}")
                        ):
                            seq += 1
                        dst = os.path.join(failed_dir, f"{stem}_{seq}{name_ext}")
                    shutil.copy2(fpath, dst)
                    archived_name = os.path.basename(dst)
                note = "；原图已存「处理失败」"
            except Exception as copy_exc:  # noqa: BLE001
                note = "；原图归档失败：{}".format(copy_exc)
            fail_line = (
                f"[{idx}/{total}] 失败：{os.path.basename(fpath)} — {e}{note}"
            )
            # 先取快照再投递：投递会把 fail_line 本身收进 note_sink，
            # 顺序反了日志里这一行会出现两次。
            record = {
                "idx": idx, "total": total,
                "name": os.path.basename(fpath),
                "error": str(e),
                "kind": err_kind_zh.get(type(e).__name__, "其它错误"),
                "archived": archived_name,
                "elapsed": time.time() - img_start,
                "notes": note_sink.snapshot() + [fail_line],
            }
            msg_queue.put(("logfile", fail_line, ""))
            return "fail", record

    # ---- 任务调度 ------------------------------------------------------
    def _task(idx, fpath, size, size_label):
        """包一层：单张图处理完，把它这一路的日志整块投递出去。

        块内顺序就是处理顺序，块与块之间按完成先后排列 —— 并行时也不会
        再出现「两张图的日志搅在一起」。
        """
        block_sink.drain()   # 丢掉上一个任务在本线程残留（理论上不会有）
        try:
            return _task_impl(idx, fpath, size, size_label)
        finally:
            lines = block_sink.drain()
            if lines:
                real_queue.put((
                    "logblock", idx, total, os.path.basename(fpath), lines,
                ))

    def _consume(status, payload, idx):
        """主线程汇总：只在这里改计数、写记录、推进度。"""
        nonlocal ok, fail, dedup_skip, resume_skip
        if status == "ok":
            ok += 1
            success_records.append(payload)
        elif status == "fail":
            fail += 1
            failed_records.append(payload)
        elif status == "dup":
            dedup_skip += 1
            msg_queue.put(("log", "重复文件跳过：{}".format(payload)))
        elif status == "resume":
            resume_skip += 1

    if max_workers <= 1:
        for idx, (fpath, size, size_label) in enumerate(tasks, 1):
            # 检查点 1：上一张已经存完，可以安全停
            if cancel_event.is_set():
                stopped = total - idx + 1
                msg_queue.put(("log", f"已取消：跳过剩余 {stopped} 张。"))
                break
            status, payload = _task(idx, fpath, size, size_label)
            if status == "cancel":
                stopped = total - idx + 1
                msg_queue.put(("log", f"已取消：跳过剩余 {stopped} 张【含当前这张】。"))
                break
            _consume(status, payload, idx)
            msg_queue.put(("progress", idx, total))
    else:
        # 并行：每线程一套模型，内存约为单线程的 N 倍，启动前说清楚
        msg_queue.put((
            "log",
            f"并行处理：{max_workers} 线程（每线程各自加载一套模型，"
            f"内存占用约为单线程的 {max_workers} 倍）",
        ))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {}
            for idx, (fpath, size, size_label) in enumerate(tasks, 1):
                if cancel_event.is_set():
                    stopped = total - idx + 1
                    msg_queue.put(("log", f"已取消：跳过剩余 {stopped} 张。"))
                    break
                futures[pool.submit(_task, idx, fpath, size, size_label)] = idx
            done = 0
            cancelled = 0
            for fut in concurrent.futures.as_completed(futures):
                idx = futures[fut]
                try:
                    status, payload = fut.result()
                except Exception as e:  # noqa: BLE001  线程内未捕获的意外
                    status, payload = "fail", {
                        "idx": idx, "total": total,
                        "name": os.path.basename(tasks[idx - 1][0]),
                        "error": str(e),
                        "kind": err_kind_zh.get(type(e).__name__, "其它错误"),
                        "archived": "",
                        "elapsed": 0.0,
                        "notes": [f"[{idx}/{total}] 线程异常：{e}"],
                    }
                if status == "cancel":
                    cancelled += 1
                    continue
                done += 1
                _consume(status, payload, idx)
                msg_queue.put(("progress", done, total))
            # 取消跳过 = 没来得及提交的 + 已提交但主动放弃的
            stopped = (total - len(futures)) + cancelled
            if stopped:
                msg_queue.put((
                    "log",
                    f"已取消：{stopped} 张被跳过，已完成的 {done} 张成品保留。",
                ))

    # 恢复原队列；只有真的出现过失败才把错误相关日志落盘。
    # 全部成功时 failed_records 为空 —— 不写日志文件、不建目录。
    msg_queue = real_queue
    if failed_records:
        try:
            failed_dir = os.path.join(out_dir, "处理失败")
            os.makedirs(failed_dir, exist_ok=True)
            log_path = os.path.join(failed_dir, "处理失败日志.txt")
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write("HivisionIDPhotos 批量处理 · 失败记录\n")
                fh.write("生成时间：{}\n".format(
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                fh.write("输入目录：{}\n".format(in_dir))
                fh.write("输出目录：{}\n".format(out_dir))
                fh.write("处理设置：{}\n".format(settings_line))
                fh.write("合计：成功 {}，失败 {}，跳过 {}\n".format(
                    ok, fail, stopped))
                for rec in failed_records:
                    fh.write("\n" + "=" * 56 + "\n")
                    fh.write("[{}/{}] {}\n".format(
                        rec["idx"], rec["total"], rec["name"]))
                    fh.write("错误信息：{}\n".format(rec["error"]))
                    fh.write("错误类型：{}\n".format(rec["kind"]))
                    if rec["archived"]:
                        fh.write("原图归档：处理失败/{}\n".format(
                            rec["archived"]))
                    if rec["notes"]:
                        fh.write("相关日志：\n")
                        for line in rec["notes"]:
                            fh.write("    {}\n".format(line))
            msg_queue.put(
                ("logfile", "失败日志已写入：{}".format(log_path), "")
            )
        except Exception as log_exc:  # noqa: BLE001
            msg_queue.put(
                ("logfile", "失败日志写入失败：{}".format(log_exc), "")
            )

    # ── 处理报告（勾了「生成处理报告」才写） ───────────────────────
    # 默认不勾选：成品目录只留成品。勾选后写一份便于归档/交接的文本报告，
    # 内容是本批统计 + 逐张成功清单（输出文件名/体积/耗时）+ 失败清单。
    if gen_report:
        report_path = os.path.join(out_dir, "处理报告.txt")
        try:
            with open(report_path, "w", encoding="utf-8-sig") as fh:
                fh.write("证件照批量处理报告\n")
                fh.write("=" * 56 + "\n")
                fh.write("生成时间：{}\n".format(
                    time.strftime("%Y-%m-%d %H:%M:%S")))
                fh.write("输入目录：{}\n".format(in_dir))
                fh.write("输出目录：{}\n".format(out_dir))
                fh.write("处理设置：{}\n".format(settings_line))
                fh.write("并行线程：{}\n".format(max_workers))
                fh.write("合计：总计 {}，成功 {}，失败 {}，重复跳过 {}，"
                         "已存在跳过 {}，取消跳过 {}\n".format(
                             total, ok, fail, dedup_skip, resume_skip,
                             stopped))
                fh.write("耗时：{:.1f} 秒".format(time.time() - batch_start))
                if ok + fail:
                    fh.write("（平均 {:.2f} 秒/张）".format(
                        (time.time() - batch_start) / (ok + fail)))
                fh.write("\n")
                fh.write("\n成功清单（{} 张）\n".format(len(success_records)))
                fh.write("-" * 56 + "\n")
                for rec in sorted(success_records, key=lambda r: r["idx"]):
                    fh.write("[{}/{}] {}\n".format(
                        rec["idx"], rec["total"], rec["name"]))
                    fh.write("    输出：{}\n".format(
                        os.path.basename(rec.get("path") or "")))
                    fh.write("    体积：{:.0f} KB · 耗时 {:.2f} 秒\n".format(
                        (rec.get("bytes") or 0) / 1024.0,
                        rec.get("elapsed") or 0.0))
                if failed_records:
                    fh.write("\n失败清单（{} 张）\n".format(len(failed_records)))
                    fh.write("-" * 56 + "\n")
                    for rec in sorted(failed_records, key=lambda r: r["idx"]):
                        fh.write("[{}/{}] {}\n".format(
                            rec["idx"], rec["total"], rec["name"]))
                        fh.write("    原因：{}\n".format(rec["error"]))
                        fh.write("    类型：{}\n".format(rec["kind"]))
            msg_queue.put(
                ("logfile", "处理报告已写入：{}".format(report_path), "")
            )
        except Exception as rep_exc:  # noqa: BLE001
            msg_queue.put(
                ("logfile", "处理报告写入失败：{}".format(rep_exc), "")
            )

    # ── 收尾统计（只进日志） ───────────────────────────────────────
    total_elapsed = time.time() - batch_start
    processed = ok + fail
    avg_elapsed = (total_elapsed / processed) if processed else 0.0
    msg_queue.put((
        "logfile",
        "本批完成：总 {} · 成功 {} · 失败 {} · 取消跳过 {} · 耗时 {:.1f}s"
        "（平均 {:.2f}s/张）".format(
            total, ok, fail, stopped, total_elapsed, avg_elapsed), "",
    ))

    msg_queue.put(
        ("done", ok, fail, out_dir, stopped)
    )

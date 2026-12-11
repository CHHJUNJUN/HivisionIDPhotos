#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
apps\silent_web.py — HivisionIDPhotos 桌面启动器（由 证件照工具.exe 拉起）

由 证件照工具.exe 拉起（pythonw.exe 运行，不弹控制台）：
1. 自举到包内 python\pythonw.exe，使用自带的便携解释器
2. 用包内 python\python.exe 启动 uvicorn（隐藏窗口），加载 app:app
3. 轮询服务就绪后打开预览页：优先 pywebview 桌面窗口，回退默认浏览器；
   窗口宽 1400、高按 1920:1080 比例取 788，居中于屏幕工作区，屏幕不足时等比缩小
4. 默认不写任何日志文件（启动日志进内存环形缓冲）；排查问题时设 IDPHOTO_LOG=1，
   日志与 uvicorn 输出追加到 %LOCALAPPDATA%\HivisionIDPhotos\service.log
5. 关闭桌面窗口时自动停止服务

可选参数: --browser 强制用默认浏览器而非桌面窗口

默认设置同步
------------
    本启动器只拉起服务并打开 web/index.html，自身不定义处理参数；界面默认值
    在 web/index.html 的表单里，并与「批量处理」
    的 GUI 默认值保持一致。任何一侧改默认值或选项说明，都要同步另一侧以及
    server/app.py 各端点的 Form 默认值（后端兜底）。完整清单见批量工具顶部注释。
    抠图模型下拉的显示名与排列顺序也以批量工具 MATTING_MODELS 为准，对应
    web/index.html 里的 humanModels 数组（label 和顺序都要一致，BiRefNet 保留官方大小写）。
    人脸检测模型下拉为 Web 端专有，同样按「首字母大写、保留原有大写、去版本号、
    默认最前、其余按容错能力排」命名排序，见 faceModels 数组；BiRefNet、YuNet
    属官方专有名词例外，保留内部大写（BiRefNet / YuNet / RetinaFace）。
    输出大小：批量工具为「输出大小」勾选框 + 下拉（256KB/512KB/1024KB/2048KB），
    放在输出格式行；对应 Web 端「目标KB」输入框留空不限制，两侧语义必须一致。
    勾选后按所选输出格式压缩（JPG/PNG/WEBP 均支持；batch_save.save_image_to_kb
    与 Web 端 resize_image_to_kb 同一算法），输出后缀与所选格式一致：
    JPG/WEBP 走质量递减，PNG 走调色板逐级量化（无损格式无 quality 参数）。
    标准照与高清照都受限制：批量版两处保存都调用 save_image_to_kb；
    Web 版 finishPhotoForm 对高清照同样 append kb。
    像素密度：批量工具为「像素密度」勾选框 + 下拉（300DPI/350DPI/600DPI），
    不勾选即用默认 300DPI；解析时剥掉 DPI 后缀，对应 Web 端 dpi 字段。
    背景色下拉用括号备注颜色名（淡蓝(3492C4) 等），解析时只取括号内色值，
    与 KB/DPI 带单位同口径；含深蓝 1F5C99 / 浅蓝 87CEEB 预设。
    「智能兜底换装」（两端同名）：
    触发器是衣物审查的 bad 判定：衣服整体被抠掉 /
    被抠掉后不完整 / 两侧及底部没贴边 / 双肩不平衡等都算「衣服出问题」。
    判据在 tools/clothes/clothes_inspect.py：前景过少、底宽不足、与背景同色
    （白衬衫在浅底上除外）、左右色差大、两侧留白合计 >SIDE_GAP_MAX_TOTAL(0.30)
    且两侧各 >SIDE_GAP_MIN_EACH(0.12)、双肩底边差 >8% 画布高；审查在
    tools/clothes/auto_dress.py 的几何贴底之后做，判定才准。两端共用
    finalize_portrait，后端改一处即同时生效，界面只改显示名。

    处理链只覆盖换装 / 贴边 / 画质 / 规格，不含生成式补全类步骤。
    「换装人脸检测模型」「换装人体解析模型」只有唯一选项，已 hidden 隐藏（控件仍在
    DOM 里、值照旧随表单提交；后端 Form 默认值同为 yunet / selfieMulticlass）。
    换装按件尝试不设次数上限：max_try / max_attempts 取 0 即不限，质量门控
    逐件淘汰（有硬伤的件不采用），但不会因为试到一定件数就放弃整张图。配置
    CLOTHES_INSPECT_MAX_TRY / MAX_ATTEMPTS 设为正数时按该件数封顶。
    唯一的提前收手是 _FATAL_KEYWORDS（未检测到脖子/人脸等）—— 那是这张图
    本身没有换装目标，继续试只会重复同一错误，不属于次数限制。
    内置服装只有男装(1)、女装(2)两类，均为西装/衬衣（含与不含领带），
    自动尝试时先按性别判定的分类试，另一类随后兜底。
    Web 端「修补选项」分组的换装类型为三选一：换装 /
    不换装 / 智能兜底换装（clothes_mode）。换装显示性别(男装/女装)+编号，
    映射 clothes_category=1/2；不换装不显示其它项、auto_dress=false（此时
    完全不换装：几何贴底/贴边照跑，但衣物审查不触发任何兜底换装）；
    智能兜底换装显示性别(自动/男装/女装)+编号、auto_dress=true，category=0
    交给后端按衣物审查判定兜底。性别识别模型只有男/女二分类，判不出时先男后女依次试。
"""
import os
import sys
import time
import socket
import threading
import subprocess
import urllib.request
import webbrowser
import base64
import collections

# 启动日志默认只留内存（用户要求根目录零残留）。排查问题时设环境变量
# IDPHOTO_LOG=1，日志同时追加到 %LOCALAPPDATA%\HivisionIDPhotos\service.log，
# uvicorn 子进程的 stdout/stderr 也重定向到同一文件 —— 这是唯一的落盘入口，
# 平时不产生任何文件。
_LOG_RING = collections.deque(maxlen=200)
_LOG_TO_FILE = str(os.environ.get("IDPHOTO_LOG", "")).strip().lower() not in (
    "", "0", "false", "no", "off")
_LOG_LOCK = threading.Lock()
_LOG_HANDLE = None          # 子进程 stdout/stderr 的目标文件句柄，进程存活期间保持打开


def log_dir() -> str:
    """日志目录（仅 IDPHOTO_LOG=1 时才会真正创建）。"""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "HivisionIDPhotos", "HivisionIDPhotos")


def log_path() -> str:
    return os.path.join(log_dir(), "service.log")

HERE = os.path.dirname(os.path.abspath(__file__))   # apps\
BASE = os.path.dirname(HERE)                        # 工程根目录（python 运行时、creator、tools 都在这里）
SERVER = os.path.join(BASE, "server")               # 服务代码目录（app.py 在这里）
PY_RUNTIME = os.path.join(BASE, "python")
PYW = os.path.join(PY_RUNTIME, "pythonw.exe")
ICON_PATH = os.path.join(BASE, "web", "hivision-logo.ico")


def _set_app_identity() -> None:
    """给进程一个独立的 AppUserModelID，任务栏才会用我们设的窗口图标。

    不设的话 Windows 按 pythonw.exe 身份归组任务栏按钮，显示的仍是 Python 图标。
    """
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "HivisionIDPhotos.Desktop"
        )
    except Exception:
        pass


HOST = "127.0.0.1"
PORT = 8081
PAGE_URL = "http://{}:{}/demo/index.html".format(HOST, PORT)
ROOT_URL = "http://{}:{}/".format(HOST, PORT)


class Api:
    """暴露给前端（pywebview）的桥接接口：下载按钮在桌面窗口中无法使用
    浏览器原生 <a download>，这里把图片数据落盘到用户选择的路径。"""

    def __init__(self):
        self._window = None      # pywebview 窗口引用，唤起系统「另存为」对话框需要它
        self._last_dir = ""      # 记住上次保存目录，下次弹窗直接定位到这里

    def attach_window(self, window):
        """绑定 pywebview 窗口句柄（窗口创建后才能拿到）。"""
        self._window = window

    def save_image(self, data_url: str, filename: str):
        """弹出系统「另存为」对话框，由用户自选路径并保存。

        Args:
            data_url: base64 data URL。
            filename: 默认文件名（与源文件同名；高清版由前端追加 _hd）。

        Returns:
            {"ok": True, "path": 实际路径} 或 {"ok": False, "msg": 失败原因}。
            用户点击取消时返回 ok=False / "已取消保存"，不写任何文件。
        """
        try:
            if not isinstance(data_url, str) or "," not in data_url:
                return {"ok": False, "msg": "数据格式无效"}
            encoded = data_url.split(",", 1)[1]
            data = base64.b64decode(encoded)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "msg": "数据解析失败：{}".format(exc)}

        name = os.path.basename(filename or "image.png") or "image.png"
        target = self._ask_save_path(name)
        if target is None:
            return {"ok": False, "msg": "已取消保存"}
        try:
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(target, "wb") as handle:
                handle.write(data)
            self._last_dir = parent or self._last_dir
            return {"ok": True, "path": target}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "msg": "保存失败：{}".format(exc)}

    def _ask_save_path(self, default_name: str):
        """弹出系统「另存为」对话框，返回完整路径；用户取消返回 None。

        三级策略：
        1. pywebview 原生对话框（桌面窗口首选，外观与系统一致）；
        2. 原生对话框不可用时退回 tkinter 对话框（同样是用户自选路径）；
        3. 两者都不可用时静默写入「下载」文件夹并自动避让重名。
        """
        start_dir = self._last_dir or os.path.join(os.path.expanduser("~"), "Downloads")
        if self._window is not None:
            try:
                import webview

                dialog_type = getattr(
                    getattr(webview, "FileDialog", None), "SAVE", None
                ) or webview.SAVE_DIALOG
                picked = self._window.create_file_dialog(
                    dialog_type, directory=start_dir, save_filename=default_name
                )
                if picked is None:
                    return None                      # 用户取消
                if isinstance(picked, (list, tuple)):
                    return picked[0] if picked else None
                return picked
            except Exception as exc:  # noqa: BLE001
                log("pywebview 保存对话框不可用，改用 tkinter：{}".format(exc))
                picked = self._tk_save_dialog(default_name, start_dir)
                if picked is not None:
                    return picked or None            # "" 表示用户取消
        else:
            # 没有窗口句柄（浏览器模式，或 attach_window 失败）：不能悄悄写进
            # 下载文件夹让用户找不到，先试 tkinter 让用户自选路径；tkinter
            # 也不可用时才退回静默下载，并在日志里留一句。
            picked = self._tk_save_dialog(default_name, start_dir)
            if picked is not None:
                return picked or None
            log("pywebview / tkinter 保存对话框均不可用，改存下载文件夹")
        # 兜底：写入下载文件夹，同名时追加 _1/_2
        try:
            os.makedirs(start_dir, exist_ok=True)
        except Exception:  # noqa: BLE001
            start_dir = os.getcwd()
        base, ext = os.path.splitext(default_name)
        path = os.path.join(start_dir, default_name)
        n = 1
        while os.path.exists(path):
            path = os.path.join(start_dir, "{}_{}{}".format(base, n, ext))
            n += 1
        return path

    def _tk_save_dialog(self, default_name: str, start_dir: str):
        """tkinter 兜底「另存为」对话框。

        Returns:
            选中路径；用户取消返回 ""；tkinter 不可用返回 None。
        """
        try:
            import tkinter as tk
            from tkinter import filedialog
        except Exception as exc:  # noqa: BLE001
            log("tkinter 不可用：{}".format(exc))
            return None
        root = None
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.asksaveasfilename(
                parent=root,
                title="保存图片",
                initialdir=start_dir,
                initialfile=default_name,
                defaultextension=os.path.splitext(default_name)[1] or ".jpg",
            )
            return path or ""
        except Exception as exc:  # noqa: BLE001
            log("tkinter 保存对话框不可用：{}".format(exc))
            return None
        finally:
            try:
                if root is not None:
                    root.destroy()
            except Exception:  # noqa: BLE001
                pass


def log(message: str) -> None:
    """记录一行启动日志。

    默认只写内存环形缓冲（最近 200 条，根目录/用户目录都不产生文件）；
    IDPHOTO_LOG=1 时同时追加到 service.log，方便用户把文件发回来定位启动失败。
    """
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), message)
    _LOG_RING.append(line)
    if not _LOG_TO_FILE:
        return
    try:
        with _LOG_LOCK:
            os.makedirs(log_dir(), exist_ok=True)
            with open(log_path(), "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:  # noqa: BLE001  日志失败不能影响启动
        pass


def dump_log() -> str:
    """返回内存环形缓冲全文（排查用，也可在交互式环境里直接调）。"""
    return "\n".join(_LOG_RING)


# 探测本机服务时绕过系统代理：若系统开着 127.0.0.1 代理（Clash 等），
# urllib 会把 localhost 请求也交给代理，端口未监听时要等满超时才失败。
_PROBE_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def port_open(timeout: float = 0.25) -> bool:
    """端口是否已在监听（只做 TCP 连接，不请求应用层）。"""
    try:
        with socket.create_connection((HOST, PORT), timeout=timeout):
            return True
    except OSError:
        return False


def service_ready(timeout: float = 0.25) -> bool:
    """探测服务是否已可接受请求。

    先做 TCP 端口探测（未监听时用短超时快速返回，避免拖慢启动轮询），
    端口通了再发一次 HTTP 请求确认应用层已就绪。

    Args:
        timeout: 单次探测超时（秒）。

    Returns:
        True 表示根路由返回本工具的「运行正常」状态页（仅 status<500 会把
        占用 8081 的任意其它服务误当成自己，进而复用后 Send 全部报错）。
    """
    if not port_open(timeout):
        return False
    try:
        with _PROBE_OPENER.open(ROOT_URL, timeout=max(timeout * 4, 1.0)) as resp:
            if resp.status >= 500:
                return False
            body = resp.read(4096).decode("utf-8", "ignore")
            return "运行正常" in body or "HivisionIDPhotos" in body
    except Exception:  # noqa: BLE001
        return False


def _hidden_startup():
    """子进程启动信息：窗口显示方式设为「隐藏」（SW_HIDE）。"""
    cls = getattr(subprocess, "STARTUPINFO", None)
    if cls is None:
        return None
    info = cls()
    info.dwFlags |= 0x00000001                   # STARTF_USESHOWWINDOW
    info.wShowWindow = 0                         # SW_HIDE
    return info


def start_service():
    """启动 uvicorn 子进程并等待就绪。

    Returns:
        子进程对象；若服务已在运行则返回 None。
    """
    if service_ready():
        log("检测到服务已在运行，直接复用")
        return None

    # 端口通但不是本服务 → 8081 被别的程序占了。这种情况若照常起
    # uvicorn，绑定失败后只留一句「服务进程提前退出」，用户完全看不出原因。
    global _LAST_FAIL_HINT
    if port_open():
        _LAST_FAIL_HINT = _FAIL_HINT_PORT_BUSY.format(port=PORT)
        log("端口 %s 已被其它程序占用（不是本工具的服务）" % PORT)
    else:
        _LAST_FAIL_HINT = _FAIL_HINT_DEFAULT

    # 用 pythonw.exe 起服务：控制台子系统的 python.exe 即使带 CREATE_NO_WINDOW，
    cmd = [
        PYW, "-m", "uvicorn", "app:app",
        "--host", HOST, "--port", str(PORT),
        "--workers", "1",
        "--limit-concurrency", "9999",
        "--backlog", "1024",
    ]
    log("启动服务: " + " ".join(cmd))
    # 默认丢弃子进程输出（根目录不生成日志文件）；IDPHOTO_LOG=1 时重定向到
    # service.log，uvicorn 的 traceback 才有地方落，否则崩了只剩「服务进程提前退出」。
    global _LOG_HANDLE
    if _LOG_TO_FILE:
        try:
            os.makedirs(log_dir(), exist_ok=True)
            _LOG_HANDLE = open(log_path(), "a", encoding="utf-8", buffering=1)
            out_stream = _LOG_HANDLE
        except Exception as exc:  # noqa: BLE001
            log("打开服务日志失败，退回丢弃输出：%r" % (exc,))
            out_stream = subprocess.DEVNULL
    else:
        out_stream = subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        cwd=SERVER,
        stdout=out_stream,
        stderr=subprocess.STDOUT if out_stream is not subprocess.DEVNULL
        else subprocess.DEVNULL,
        env=dict(os.environ, PYTHONUNBUFFERED="1"),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        startupinfo=_hidden_startup(),
    )
    # 0.1 秒粒度轮询：uvicorn 冷启动约 2 秒，粗粒度 sleep 会让等待凭空多出几秒
    t_begin = time.monotonic()
    deadline = t_begin + 90
    while time.monotonic() < deadline:
        if service_ready():
            log("服务已就绪（用时 %.1f 秒）" % (time.monotonic() - t_begin))
            return proc
        if proc.poll() is not None:
            log("服务进程提前退出")
            return None
        time.sleep(0.1)
    log("等待服务超时（90 秒）")
    return proc


_WATCH_STOP = threading.Event()


def watch_service(state):
    """后台守护：服务进程意外退出时自动重新拉起。

    桌面窗口打开期间主线程阻塞在 pywebview 里，无法轮询子进程；而换装等
    重任务在极端情况下可能让 uvicorn 进程退出，一旦退出整个工具就会"点不动"。
    这里用守护线程每 5 秒检查一次，进程没了就重新启动，失败则继续等待重试。

    state 必须是由调用方持有的 dict：重启后的新进程句柄要写回 state["proc"]，
    否则关窗时 terminate 的还是那个已经死掉的旧进程，新服务变成孤儿占着端口。
    """
    if not state or state.get("proc") is None:
        return

    def _loop():
        while not _WATCH_STOP.wait(5):
            current = state.get("proc")
            if current is not None and current.poll() is None:
                continue
            # 只判断端口：预热模型等重任务会短时间占满 GIL，HTTP 探测可能
            # 超时，若据此判定"服务不可用"会重复拉起进程造成端口冲突。
            if port_open():
                if current is not None:
                    log("服务进程已退出，但端口上仍有可用服务，继续复用")
                    state["proc"] = None
                continue
            log("服务不可用，尝试自动重启")
            try:
                # 新句柄必须写回共享 state：关窗时按它 terminate，
                # 只改局部变量会让重启后的 uvicorn 变成孤儿进程。
                state["proc"] = start_service()
            except Exception as exc:  # noqa: BLE001
                log("自动重启失败：{}".format(exc))
                state["proc"] = None
            _WATCH_STOP.wait(10)

    threading.Thread(target=_loop, daemon=True).start()


# 默认窗口宽 1400，高度按 1920:1080 比例取整（1400 × 1080/1920 = 788）
RATIO_W, RATIO_H = 1920, 1080
DEFAULT_WINDOW_W = 1400
DEFAULT_WINDOW_H = int(round(DEFAULT_WINDOW_W * RATIO_H / RATIO_W))
WORKAREA_MARGIN = 8          # 窗口与工作区边缘的最小留白
MIN_WINDOW_W, MIN_WINDOW_H = 640, 420


def work_area():
    """返回屏幕可用工作区 (left, top, width, height)，已排除任务栏。

    实现收在 tools/win_ui.py（与启动器、批量工具共用一份），这里只做
    sys.path 兜底与降级，保证窗口一定能显示。
    """
    try:
        if BASE not in sys.path:
            sys.path.insert(0, BASE)
        from tools.win_ui import work_area as _shared_work_area
        return _shared_work_area()
    except Exception:  # noqa: BLE001
        try:
            import ctypes
            u = ctypes.windll.user32
            return (0, 0, u.GetSystemMetrics(0), u.GetSystemMetrics(1))
        except Exception:  # noqa: BLE001
            return (0, 0, 1920, 1080)


def centered_position(work, width, height):
    """计算让 width×height 窗口位于工作区正中的左上角坐标。"""
    left, top, avail_w, avail_h = work
    return (
        int(left + max((avail_w - width) // 2, 0)),
        int(top + max((avail_h - height) // 2, 0)),
    )


def resolve_window_geometry():
    """按 1920×1080 比例计算窗口尺寸并居中。

    宽度固定 1400，高度按 16:9 比例得出（788）；屏幕装不下时整体等比缩小，
    始终保持 16:9，不改变宽高比。

    Returns:
        (x, y, width, height)，坐标为窗口左上角在屏幕上的位置。
    """
    work = work_area()
    max_w = max(work[2] - 2 * WORKAREA_MARGIN, MIN_WINDOW_W)
    max_h = max(work[3] - 2 * WORKAREA_MARGIN, MIN_WINDOW_H)

    width, height = DEFAULT_WINDOW_W, DEFAULT_WINDOW_H
    scale = min(1.0, max_w / float(width), max_h / float(height))
    if scale < 1.0:
        width = max(int(width * scale), MIN_WINDOW_W)
        height = max(int(round(width * RATIO_H / float(RATIO_W))), MIN_WINDOW_H)
    if height > max_h:                       # 极窄屏兜底：仍按比例回算宽度
        height = max_h
        width = max(int(round(height * RATIO_W / float(RATIO_H))), MIN_WINDOW_W)

    x, y = centered_position(work, width, height)
    return x, y, width, height


_LOADING_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>HivisionIDPhotos</title>
<style>
html,body{margin:0;height:100%;}
body{display:flex;align-items:center;justify-content:center;
     font-family:"Microsoft YaHei UI","Microsoft YaHei",sans-serif;
     background:#f6f8fa;color:#4a5568;}
.box{text-align:center;}
.t{font-size:22px;font-weight:600;letter-spacing:.5px;color:#1a202c;}
.s{margin-top:12px;font-size:13px;color:#718096;}
.bar{margin:22px auto 0;width:220px;height:4px;border-radius:2px;
     background:#e2e8f0;overflow:hidden;}
.bar i{display:block;height:100%;width:38%;border-radius:2px;background:#3492c4;
       animation:run 1.1s ease-in-out infinite;}
@keyframes run{0%{transform:translateX(-110%)}100%{transform:translateX(280%)}}
</style></head>
<body><div class="box">
<div class="t">HivisionIDPhotos</div>
<div class="s">正在准备证件照处理界面，请稍候…</div>
<div class="bar"><i></i></div>
</div></body></html>"""

_ERROR_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>HivisionIDPhotos</title>
<style>
html,body{margin:0;height:100%;}
body{display:flex;align-items:center;justify-content:center;
     font-family:"Microsoft YaHei UI","Microsoft YaHei",sans-serif;
     background:#f6f8fa;color:#1a202c;}
.box{text-align:center;max-width:560px;}
.t{font-size:20px;font-weight:600;}
.s{margin-top:14px;font-size:13px;line-height:1.9;color:#718096;}
.s b{color:#c0392b;font-weight:600;}
</style></head>
<body><div class="box">
<div class="t">服务启动失败</div>
<div class="s">__HINT__<br>
请关闭本窗口后重新打开「个别处理」；<br>
若仍失败，检查工程目录里的 python\\pythonw.exe 是否完整。</div>
</div></body></html>"""

# 启动失败时给用户的第一个提示：默认是通用说法，端口被别的程序占住时换成
# 指名道姓的那一句——否则用户只会反复「关了重开」，现象一模一样。
_FAIL_HINT_DEFAULT = "本地处理服务没能启动。"
_FAIL_HINT_PORT_BUSY = (
    "<b>端口 {port} 已被其它程序占用。</b>请先关闭占用该端口的程序"
    "（常见于上一次未正常退出的旧实例），再重新打开。"
)
_LAST_FAIL_HINT = _FAIL_HINT_DEFAULT


def _error_html() -> str:
    return _ERROR_HTML.replace("__HINT__", _LAST_FAIL_HINT)


def _show_fatal(text: str) -> None:
    """没有窗口时（浏览器回退 / 无 pywebview）至少弹一个系统提示框。

    pythonw 下没有控制台，只 log 一句再 return 1，用户双击
    「个别处理」会看到「什么都没发生」，所以要弹框。ctypes 拿不到 user32 时静默跳过。
    """
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(
            None, text, "HivisionIDPhotos", 0x00000010  # MB_ICONERROR
        )
    except Exception:  # noqa: BLE001
        pass


def _boot_after_show(window, state) -> None:
    """窗口显示之后：后台拉起服务，就绪再把页面换成真正的界面。

    这样点「个别处理」后窗口一两秒就能出现（先显示加载页），不必干等
    服务启动完才出窗口。
    """
    # 标题栏跟随用户级主题配置，而非 pywebview 默认读取的系统主题：
    # 用户显式选「深色模式」但系统为浅色时，pywebview 自带逻辑仍画浅色标题栏。
    try:
        from tools.theme_config import apply_titlebar_theme, is_dark as theme_is_dark
        apply_titlebar_theme(window, theme_is_dark())
    except Exception as exc:  # noqa: BLE001
        log("设置标题栏主题失败：%r" % (exc,))
    try:
        proc = start_service()
    except Exception as exc:  # noqa: BLE001
        log("服务启动异常：%r" % (exc,))
        proc = None
    if proc is None and not service_ready():
        log("服务不可用")
        try:
            window.load_html(_error_html())
        except Exception:  # noqa: BLE001
            pass
        return
    state["proc"] = proc
    watch_service(state)
    try:
        window.load_url(PAGE_URL)
        log("加载页已切换到证件照界面")
    except Exception as exc:  # noqa: BLE001
        log("切换界面失败：%r" % (exc,))
        try:
            window.load_html(_error_html())
        except Exception:  # noqa: BLE001
            pass


def open_window(state=None) -> bool:
    """打开桌面窗口：先把窗口显示出来，服务在窗口线程里随后启动。

    Args:
        state: 调用方传入的字典，用于把 uvicorn 子进程回传给 main()，
               窗口关闭时据此结束服务。

    Returns:
        True 表示用的是 pywebview 桌面窗口（窗口关闭后返回）；
        False 表示 pywebview 不可用，调用方改走默认浏览器。
    """
    state = state if state is not None else {}
    try:
        import webview  # pywebview
    except ImportError:
        log("未安装 pywebview，回退到默认浏览器")
        return False

    # 用包里自带的 WebView2 固定版运行时（tools\WebView2\Runtime）：
    # 显式指定后 pywebview 直接加载这一份，目标机有没有装运行时、有没有
    # 权限上下文都不影响，也永远不会退回到 IE11 内核（那会白屏）。
    runtime_dir = os.path.join(BASE, "tools", "WebView2", "Runtime")
    if os.path.isdir(runtime_dir):
        os.environ["WEBVIEW2_BROWSER_EXECUTABLE_FOLDER"] = runtime_dir
        try:
            webview.settings["WEBVIEW2_RUNTIME_PATH"] = runtime_dir
            log("使用包内 WebView2 运行时：%s" % runtime_dir)
        except Exception as exc:  # noqa: BLE001
            log("指定包内 WebView2 运行时失败：%r" % (exc,))
    else:
        log("包内未找到 WebView2 运行时，改用系统运行时")
    api = Api()  # 暴露下载桥接，使桌面窗口内下载按钮可弹窗自选保存路径
    x, y, width, height = resolve_window_geometry()
    # 窗口底色跟随主题：加载页与 Web 页面之间不会闪出一条浅色带
    if BASE not in sys.path:
        sys.path.insert(0, BASE)
    from tools.theme_config import is_dark as theme_is_dark
    win_bg = "#1e1e1e" if theme_is_dark() else "#F6F8FA"
    window = webview.create_window(
        "HivisionIDPhotos",
        html=_LOADING_HTML.replace("background:#f6f8fa;", "background:%s;" % win_bg),
        width=width,
        height=height,
        x=x,
        y=y,
        min_size=(MIN_WINDOW_W, MIN_WINDOW_H),
        js_api=api,
        background_color=win_bg,
    )
    api.attach_window(window)  # 保存对话框需要窗口句柄
    log("桌面窗口 %sx%s 已打开并居中于 (%s,%s)" % (width, height, x, y))
    # 尺寸/位置在创建时已给定，无需测量页面，主循环直接进入事件处理
    # icon 是 start() 的参数（不是 create_window 的）：Windows 后端会把
    # 它塞进 WinForms 的 self.Icon，标题栏和任务栏图标一起换；不传则退回
    # pythonw 的图标（winforms.py 里 ExtractIconW(sys.executable) 那段）。
    webview.start(
        _boot_after_show,
        (window, state),
        icon=ICON_PATH if os.path.isfile(ICON_PATH) else None,
    )
    return True


def _run_browser(proc) -> int:
    """浏览器模式：服务常驻，直到用户结束本进程。"""
    watch_service({"proc": proc})
    webbrowser.open(PAGE_URL)
    log("已用默认浏览器打开预览页")
    log("浏览器模式下服务保持运行；关闭服务请结束 pythonw.exe 进程")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    return 0


def _abort_startup() -> int:
    """服务没起来时收尾：记日志 + 弹框（pythonw 下没有控制台）。"""
    log("服务不可用，启动中止")
    _show_fatal(
        "本地处理服务没能启动。\n\n"
        + _LAST_FAIL_HINT.replace("<b>", "").replace("</b>", "")
        + "\n\n若反复出现，请把工程目录下 service.log（设置 IDPHOTO_LOG=1 后重启生成）"
          "反馈给维护者。"
    )
    return 1


def main() -> int:
    """启动入口。"""
    log("=" * 50)
    log("HivisionIDPhotos 启动")
    _set_app_identity()
    force_browser = "--browser" in sys.argv[1:]

    if force_browser:
        proc = start_service()
        if proc is None and not service_ready():
            return _abort_startup()
        return _run_browser(proc)

    state = {"proc": None}
    if not open_window(state):
        proc = start_service()
        if proc is None and not service_ready():
            return _abort_startup()
        return _run_browser(proc)

    # 桌面窗口关闭 -> 结束服务，避免后台残留进程（先停守护线程，否则它会把服务重新拉起）
    _WATCH_STOP.set()
    proc = state.get("proc")
    if proc is not None and proc.poll() is None:
        proc.terminate()
        log("窗口关闭，服务已停止")
    return 0


# ---- 自举到包内便携解释器 ----------------------------------------------
# 必须放在任何第三方 import 之前；双击 .pyw 时 Windows 默认调用系统 pythonw。
# 包内 python 不依赖 venv 或绝对路径，整个目录可移动到任意盘符。
if os.path.isfile(PYW) and os.path.abspath(sys.executable).lower() != os.path.abspath(PYW).lower():
    subprocess.Popen(
        [PYW, os.path.abspath(__file__)] + sys.argv[1:],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    sys.exit(0)
# -------------------------------------------------------------------------

if __name__ == "__main__":
    sys.exit(main())

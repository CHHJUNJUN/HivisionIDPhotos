#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
apps\batch_gui.py — 独立窗口批量处理工具（由 证件照工具.exe 拉起）

界面
----
· 输入路径 / 输出路径（必填，可含中文）
· 抠图模型独占一行；人像规格、尺寸设置、背景参数、输出格式、修补选项、
  批量选项、输出名称依次向下排；修补选项行四个勾选框依次为
  自动消红眼 / 自动白平衡 / 头部倾斜矫正 / 智能兜底换装，批量选项行四个
  勾选框依次为 跳过已处理 / 按尺寸归类 / 生成处理报告 / 显示输出预览，
  两行都等距铺开且最后一个右缘与「扫描问题文件」右缘同一条竖线；
  「并行线程」勾选框+下拉与「画质处理」对齐，下拉按本机 CPU 核数生成、
  可手写、超核数提示；「扫描问题文件」在「输出格式」行，
  右缘同一条竖线、宽度取自然宽度（不遮住 WEBP 单选），
  操作行：保存配置=进度条左缘、加载配置=进度条右缘、开始批量处理居中
· 一键开始，进度显示在窗口内

用法
----
    由 证件照工具.exe 的「批量处理」按钮拉起（pythonw.exe 运行，无控制台）

默认设置（须与「个别处理」打开的 Web 界面保持一致）
------------------------------------------------------------------
    尺寸 任免表 376x460 · 底色 #3492C4 上下渐变 · 人像分割 rmbg · 人脸检测 mtcnn
    面部比例 0.20 · 头顶最大距离 0.10 / 头顶最小距离 0.10 · 面部中心高度 0.45
    · 严格人像统一 开
    头部倾斜矫正 关 · 智能兜底换装 关（性别自动）· 画质处理 关（下拉自动）
    对齐规则见 _apply_layout（像素级 place 定位）：
    输入/输出路径的「文本框 + 选择…」整组、抠图模型下拉右缘 = 上下渐变下拉右缘；
    「渐变模式 / 画质处理 / 像素密度 / 输出大小」勾选框左缘 = 无人脸时仅抠图换底左缘，
    各自下拉紧贴勾选框且四行右缘同一条线；
    修补选项行：自动消红眼/自动白平衡/头部倾斜矫正/智能兜底换装等间距，
    最后一个（智能兜底换装）右缘 = 白色按钮右缘 = 「扫描问题文件」右缘；说明走悬停提示，行内不放【】备注；
    输出格式行：JPG/PNG/WEBP 等间距，JPG 左缘 = 输出尺寸下拉左缘、
    WEBP 右缘 = 输出尺寸下拉右缘；
    开始按钮水平居中；窗口两侧留白对称。
    输出大小 不勾选即不限（Web 端「目标KB」留空同义）· 档位 256KB/512KB/1024KB/2048KB
    像素密度 不勾选即默认 300DPI（档位 300DPI/350DPI/600DPI）
    背景色下拉带括号备注（蓝色(3492C4) 等），解析时只取括号内色值，与 KB/DPI 同口径
    ⚠ 任何一侧调整默认值或选项说明，都必须同步另一侧，共三处：
      1. 本文件的界面变量默认值与悬停提示（_tip 文案）；
      2. web/index.html 的表单 value / label / help；
      3. server/app.py 各端点的 Form 默认值（后端兜底，取自 creator/unify_config.py）。
    抠图模型下拉共用同一套显示名与顺序：本文件 MATTING_MODELS 的键顺序
    （Rmbg / BiRefNet / Silueta / ModnetPhotographic / HivisionModnet / PpMatting）
    必须等于 web/index.html 里 humanModels 数组的 label 与排列顺序。
    人脸检测模型下拉为 Web 端专有（本工具固定 mtcnn），同样按上面规则命名与
    排序（Mtcnn / YuNet / RetinaFace），web/index.html 的 faceModels 要保持一致。
    YuNet、RetinaFace 与 BiRefNet 同属官方专有名词例外，保留内部大写，
    勿压成 Yunet / Retinaface。
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# ---- 自举到包内便携解释器 ---------------------------------------------
# 双击 .pyw 时 Windows 默认调用系统 pythonw，而本工具依赖在包内 python；
# 若当前解释器不是包内 pythonw，用它重新拉起本脚本后立即退出。
HERE = os.path.dirname(os.path.abspath(__file__))   # apps\
BASE = os.path.dirname(HERE)                        # 工程根目录（apps 的上一级）
_PORTABLE_PYW = os.path.join(BASE, "python", "pythonw.exe")
if (os.path.isfile(_PORTABLE_PYW)
        and os.path.abspath(sys.executable).lower() != os.path.abspath(_PORTABLE_PYW).lower()):
    import subprocess

    def _spawn_child(cmd):
        """重启到包内 pythonw：不留下控制台窗口。

        只加 CREATE_NO_WINDOW；不能再用 STARTUPINFO + SW_HIDE，否则本窗口的
        首次 ShowWindow 也会被继承成隐藏，界面就打不开了。
        """
        return subprocess.Popen(
            cmd,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    _spawn_child([_PORTABLE_PYW, os.path.abspath(__file__)] + sys.argv[1:])
    sys.exit(0)
# ------------------------------------------------------------------------

# 允许导入工程根目录与 server 目录的模块（creator / tools 在根目录，
# batch_save / cv2_unicode / app 在 server）
SERVER = os.path.join(BASE, "server")
for _p in (SERVER, BASE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cv2_unicode import imread_unicode  # noqa: E402  (支持中文/UNC 路径)
from tools import win_ui  # noqa: E402  (工作区测算 / 多尺寸窗口图标)
from tools.theme_config import (  # noqa: E402
    apply_tk_theme, apply_titlebar_theme, is_dark, palette,
)


def _tooltip_palette() -> dict:
    """悬停提示配色：每次弹出时读当前主题，启动器切换后无需重启本工具。"""
    return palette(is_dark())

# ---- 窗口图标（标题栏左上角 / 任务栏那个图标）--------------------------
ICON_PATH = os.path.join(BASE, "web", "hivision-logo.ico")


class _ToolTip:
    """悬停提示：鼠标停在控件上约 0.5 秒后弹一个淡黄小条，移开即消失。

    ttk 本身没有 tooltip，所以开关说明不写成控件后的灰色 Label：
    一行放两三个开关时，说明会把后面的控件挤到窗口外；改用悬停显示后，
    界面上只留控件本身，说明按需出现。同一时刻只保留一个提示窗。
    """

    _delay = 500
    _tip = None

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self._id = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._cancel()
        self._id = self.widget.after(self._delay, self._show)

    def _cancel(self):
        if self._id is not None:
            try:
                self.widget.after_cancel(self._id)
            except Exception:
                pass
            self._id = None

    def _show(self):
        if _ToolTip._tip is not None or not self.text:
            return
        try:
            top = tk.Toplevel(self.widget)
            # 先隐藏：无边框窗口一旦映射就会停在 (0,0)，量完尺寸摆好再显示，
            # 否则屏幕左上角会闪一下提示。
            top.withdraw()
            top.wm_overrideredirect(True)
            tip_colors = _tooltip_palette()
            tk.Label(
                top, text=self.text, justify="left",
                background=tip_colors["tip_bg"], foreground=tip_colors["tip_fg"],
                relief="solid", borderwidth=1, padx=6, pady=3,
                font=("Microsoft YaHei UI", 9), wraplength=340,
            ).pack()
            # 先让 Label 量出真实尺寸，再按屏幕边界摆位：这行控件贴着窗口右缘，
            # 提示框默认挂在控件下方会直接被屏幕右边裁掉半截。
            top.update_idletasks()
            tw = top.winfo_reqwidth()
            th = top.winfo_reqheight()
            sw = top.winfo_screenwidth()
            sh = top.winfo_screenheight()
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            x = max(4, min(x, sw - tw - 8))
            if y + th > sh - 8:                      # 屏幕下方放不下 → 翻到控件上方
                y = self.widget.winfo_rooty() - th - 4
            y = max(4, min(y, sh - th - 8))
            top.wm_geometry("+%d+%d" % (x, y))
            # 置顶属性会让 Windows 重新摆放这个无边框窗口，位置被打回 (0,0)；
            # 显示之后再把坐标确认一次，提示才会停在控件旁边而不是屏幕左上角。
            try:
                top.attributes("-topmost", True)
            except Exception:
                pass
            top.deiconify()
            top.wm_geometry("+%d+%d" % (x, y))
            top.update_idletasks()
            _ToolTip._tip = top
        except Exception:
            _ToolTip._tip = None

    def _hide(self, _e=None):
        self._cancel()
        if _ToolTip._tip is not None:
            try:
                _ToolTip._tip.destroy()
            except Exception:
                pass
            _ToolTip._tip = None


def _tip(widget, text):
    """给控件挂悬停提示；写一行就够，不用保留引用。"""
    return _ToolTip(widget, text)



def _set_app_identity() -> None:
    """给进程一个独立的 AppUserModelID。

    不设的话 Windows 按 pythonw.exe 的身份给任务栏按钮归组，显示的仍是
    Python 图标；设了之后任务栏才认我们自己设置的窗口图标。
    """
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "HivisionIDPhotos.Batch"
        )
    except Exception:
        pass


def _set_window_icon(window) -> None:
    """把窗口图标换成 web 下的 logo（标题栏 + 任务栏多尺寸）。

    实现见 tools/win_ui.py，与启动器、Web 桌面窗口共用一份 Win32 代码。
    """
    win_ui.set_window_icon(window, ICON_PATH)



def _load_unify_config():
    """按文件路径加载统一规格，避免触发 hivision 包初始化（不加载模型，GUI 秒开）。"""
    import importlib.util

    path = os.path.join(BASE, "creator", "unify_config.py")
    spec = importlib.util.spec_from_file_location("_unify_config_local", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CFG = _load_unify_config()

# 模型目录（单一源 creator/model_catalog.py）：界面显示名 -> 内部名。
# 用 importlib 按文件路径加载，避免触发 creator 包初始化（GUI 秒开，与
# _load_unify_config 同口径）。改模型列表只改 catalog，三端自动一致。
def _load_model_catalog():
    import importlib.util

    path = os.path.join(BASE, "creator", "model_catalog.py")
    spec = importlib.util.spec_from_file_location("_model_catalog_local", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODEL_CATALOG = _load_model_catalog()
MATTING_MODELS: dict = {m["label"]: m["value"] for m in _MODEL_CATALOG.MATTING_MODELS}
MATTING_MODEL_DEFAULT_LABEL = _MODEL_CATALOG.MATTING_MODEL_DEFAULT_LABEL
FACE_MODELS: dict = {m["label"]: m["value"] for m in _MODEL_CATALOG.FACE_MODELS}
FACE_MODEL_DEFAULT_LABEL = _MODEL_CATALOG.FACE_MODEL_DEFAULT_LABEL

# 并行线程候选：按本机 CPU 核数过滤后填入下拉（1/2/4/6/8/12/16…），
# 也可手写；超过核数在开始时提示「当前设备最多支持×线程」。
WORKER_THREAD_CANDIDATES = (1, 2, 4, 6, 8, 12, 16, 24, 32)

# Win10/11 默认主题下外框比客户区多 16x39（边框 + 标题栏）。
FRAME_W, FRAME_H = 16, 39


def _work_area():
    """返回屏幕工作区 (left, top, width, height)，已排除任务栏（实现见 tools/win_ui.py）。"""
    return win_ui.work_area()


class BatchApp(tk.Tk):
    """批量证件照制作主窗口。"""

    def __init__(self):
        super().__init__()
        # 主题：与启动器共用用户级配置；须在控件创建前应用，ttk 样式才能生效
        self._dark = is_dark()
        self._palette = apply_tk_theme(self, self._dark)
        # 必须最先隐藏：_set_window_icon 里的 iconbitmap/update_idletasks 会把窗口
        # 按默认位置（屏幕左上角）先映射出来，随后居中又跳走 -> 左上角闪一下。
        self.withdraw()
        self.title("批量证件照制作 · HivisionIDPhotos")
        _set_window_icon(self)
        # 先设置大小，再居中（先隐藏，避免左上角闪现）
        # 说明行较长（「仅适配男装 / 仅适配女装」「最清晰但最慢」），
        # 620px 会裁掉行尾，窗口取 660px 保证整行可见。
        win_w, win_h = 660, 600
        self.geometry(f"{win_w}x{win_h}")
        # 固定窗口尺寸：最大化按钮随之置灰不可用
        self.resizable(False, False)

        # 进度消息队列（避免线程直接操作 GUI）
        self.msg_queue: queue.Queue = queue.Queue()
        self.is_processing = False
        # 深色勾选框样式与指示器图片的引用缓存：PhotoImage 不留引用会被
        # GC 回收，指示器变成空白
        self._check_styles = set()
        self._check_images = []
        self._poll_job = None   # after() 句柄，关闭窗口时要取消
        self._closing = False   # 窗口是否已进入销毁流程
        self._total = 0         # 本轮总张数（进度条 maximum）
        # 日志块按 idx 排序缓冲：并行时块按「完成先后」到达（序号会跳，
        # 如 8→7→5），界面按序攒着、连续段才刷出，视觉上恢复 1,2,3… 顺序。
        self._pending_logblocks = {}  # idx -> (fname, lines)
        self._next_log_idx = 1        # 下一个应当输出的块序号
        # 取消信号：跨线程用 Event 而不是 bool，后台循环每个检查点都能看到变化
        self.cancel_event = threading.Event()
        self._cancelled = False  # 本轮是否被用户取消（用于结尾文案）
        self._skip_problems = set()  # 预扫描后需跳过的问题文件 abspath 集合
        # 预扫描走后台线程：上千张的目录 os.walk + 逐个开文件头要好几秒，
        # 放在 UI 线程里同步跑，点「开始」后窗口毫无反应，像卡死一样。
        self._scan_queue = None      # 扫描线程 -> UI 的消息队列
        self._scan_job = None        # 轮询扫描结果的 after() 句柄
        self._scanning = False
        self._scan_cancel = threading.Event()
        self._scan_only = False      # True=只扫描不处理（「扫描问题文件」按钮）
        self._pending = None         # 扫描期间暂存的本轮参数

        self._build_ui()
        self._poll_queue()

        # 关闭窗口时如果正在处理，提示
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # 居中后显示（避免左上角闪现）
        self.after(10, self._center_window)

    # -------------------------------------------------- 文本框
    def _entry(self, parent, textvariable=None, width=None):
        """创建文本框；浅色沿用 vista 原生外观，深色改用无角点的 tk.Entry。

        clam 的 ttk.Entry 四角会留近白色亮点（border/light/dark 三色交汇），
        用户要求与 Web 端一致的中灰实线边框。原生 tk.Entry 用
        highlightthickness=1 + highlightbackground 可画出连续边框且无角点。
        """
        if not self._dark:
            if width is None:
                return ttk.Entry(parent, textvariable=textvariable)
            return ttk.Entry(parent, textvariable=textvariable, width=width)
        p = self._palette
        kw = dict(
            bd=0, highlightthickness=1, relief="flat",
            highlightbackground=p["field_line"], highlightcolor=p["field_line"],
            background=p["field"], foreground=p["fg"],
            insertbackground=p["fg"],
            # 禁用态必须显式给色：tk.Entry 默认 disabledbackground 是系统
            # 浅灰，运行锁定后深色界面会冒出白底文本框
            disabledbackground=p["field"], disabledforeground=p["muted"],
            readonlybackground=p["field"],
            selectbackground=p["select_bg"], selectforeground=p["select_fg"],
        )
        if textvariable is not None:
            kw["textvariable"] = textvariable
        if width is not None:
            kw["width"] = width
        return tk.Entry(parent, **kw)

    # -------------------------------------------------- 勾选框
    def _checkbutton(self, parent, **kw):
        """深色用 clam + PIL 自绘指示器图片；浅色沿用 vista 原生外观。

        clam 的选中态把勾号画成叉，因此深色皮肤改用 ttk 自定义 image 指示器：
        保留原生 -variable 切换逻辑与真实指示器尺寸，只替换绘制内容。
        （文字替代方案不可用：textvariable 会与 -variable 冲突，勾选状态被绑到
        文字变量上导致点击不切换；□ 这类字形又远小于真实指示器尺寸。）
        """
        if not self._dark:
            return ttk.Checkbutton(parent, **kw)
        style_name = "DarkCheck.TCheckbutton"
        if style_name not in self._check_styles:
            self._build_dark_check_style(style_name)
            self._check_styles.add(style_name)
        kw["style"] = style_name
        return ttk.Checkbutton(parent, **kw)

    def _build_dark_check_style(self, style_name):
        """注册深色勾选框样式：PIL 生成各状态指示器图片并挂到 clam 布局。"""
        from PIL import Image, ImageDraw, ImageTk

        p = self._palette
        style = ttk.Style(self)

        # 指示器物理尺寸 = 13 逻辑 px × 实际 DPI 倍率；进程不具备 DPI
        # 感知时 fpixels 返回 96，倍率恒为 1，与其它控件口径一致
        try:
            dpi = float(self.winfo_fpixels("1i"))
        except Exception:
            dpi = 96.0
        size = max(13, int(round(13 * dpi / 96.0)))
        ss = 4  # 超采样倍数，用于抗锯齿
        n = size * ss

        border = "#767679"        # 中灰边框，深色底上清晰可见
        border_active = "#9a9a9e"
        border_disabled = "#4a4a4f"
        box_fill = p["field"]
        box_fill_disabled = p["surface"]
        check_fg = p["fg"]
        check_fg_disabled = "#6e6e6e"

        def render(checked, bcol, fcol, ccol):
            img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            lw = max(ss // 2, int(round(1 * ss * dpi / 96.0)))  # 边框线宽
            half = lw // 2
            d.rectangle([half, half, n - half - 1, n - half - 1],
                        fill=fcol, outline=bcol, width=lw)
            if checked:
                w = max(ss, int(round(2 * ss * dpi / 96.0)))
                d.line([(0.24 * n, 0.54 * n), (0.42 * n, 0.72 * n),
                        (0.78 * n, 0.30 * n)], fill=ccol, width=w,
                       joint="curve")
            return img.resize((size, size), Image.LANCZOS)

        photo = {}
        for key, im in (
            ("normal", render(False, border, box_fill, None)),
            ("active", render(False, border_active, box_fill, None)),
            ("selected", render(True, border, box_fill, check_fg)),
            ("sel_active", render(True, border_active, box_fill, check_fg)),
            ("disabled", render(False, border_disabled,
                                box_fill_disabled, None)),
            ("sel_dis", render(True, border_disabled,
                               box_fill_disabled, check_fg_disabled)),
        ):
            ph = ImageTk.PhotoImage(im, master=self)
            photo[key] = ph
            self._check_images.append(ph)

        element = "DarkCheck.indicator"
        # 传参语法：element_create 的 image 变体必须逐个扁平传——
        # ("selected", img) 作为独立参数会被展开成 {selected img}；
        # 整体嵌套成一个元组传参 tkinter 不递归展开，会报图片名不存在
        style.element_create(
            element, "image", str(photo["normal"]),
            ("selected disabled", str(photo["sel_dis"])),
            ("disabled", str(photo["disabled"])),
            ("selected active", str(photo["sel_active"])),
            ("selected", str(photo["selected"])),
            ("active", str(photo["active"])),
            width=size + 4, height=size, sticky="w",
        )

        def _swap(node):
            """把 clam 布局里的 Checkbutton.indicator 换成自绘元素。"""
            elem, cfg = node
            if elem == "Checkbutton.indicator":
                elem = element
            children = cfg.get("children")
            if children:
                cfg = dict(cfg)
                cfg["children"] = [_swap(c) for c in children]
            return (elem, cfg)

        style.layout(style_name, [_swap(e) for e in style.layout("TCheckbutton")])
        style.configure(style_name, background=p["bg"], foreground=p["fg"])
        style.map(style_name,
                  background=[("active", p["bg"])],
                  foreground=[("disabled", "#6e6e6e")])

    # -------------------------------------------------- 窗口居中
    def _center_window(self):
        """按内容实际尺寸确定窗口大小，并居中显示于屏幕工作区。

        屏幕足够大时窗口恰好容纳全部控件（不出现滚动条）；屏幕较小时
        窗口取可用区域最大值并居中，内容区滚动条保证所有控件仍可达。
        """
        try:
            self.update_idletasks()
            # 宽度不另加 8px：内容宽度已含左右对称 padding，额外加宽会
            # 只把空白堆到右侧，破坏「两侧边缘空白一致」。
            need_w = max(self._main_frame.winfo_reqwidth(), 600)
            need_h = max(self._main_frame.winfo_reqheight(), 520) + 8
            left, top, avail_w, avail_h = _work_area()
            # 客户区上限 = 工作区 - 四周留白 - 外框
            max_w = max(avail_w - 16 - FRAME_W, 480)
            max_h = max(avail_h - 16 - FRAME_H, 360)
            w = int(min(max(need_w, 480), max_w))
            h = int(min(max(need_h, 360), max_h))
            # 居中按外框尺寸算，否则窗口会偏右/偏下约半个外框
            frame_w, frame_h = w + FRAME_W, h + FRAME_H
            x = int(left + max((avail_w - frame_w) // 2, 0))
            y = int(top + max((avail_h - frame_h) // 2, 0))
            self.geometry(f"{w}x{h}+{x}+{y}")
            self.deiconify()  # 居中后显示窗口
            # 标题栏是 DWM 绘制的非客户区，ttk 样式改不到；须在映射后设置
            apply_titlebar_theme(self, self._dark)
        except Exception:
            try:
                self.deiconify()
                apply_titlebar_theme(self, self._dark)
            except Exception:
                pass

    # -------------------------------------------------- 可滚动内容区
    def _on_content_configure(self, _event):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        # 宽度跟随画布；高度取「画布可视高度」与「内容自然高度」的较大者：
        # 大屏下内容撑满窗口不露空白，小屏下超出部分由滚动条访问。
        self._canvas.itemconfig(
            self._content_win,
            width=event.width,
            height=max(event.height, self._content_req_h),
        )
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))
        # 画布尺寸稳定后补一次像素级对齐：首次 _apply_layout 在窗口映射前
        # 执行、读数未就绪，这里用实测尺寸重摆（幂等）
        if getattr(self, "_align", None):
            self._apply_layout()

    def _on_scroll_range(self, first, last):
        """只在内容超出可视区时显示垂直滚动条。"""
        self._vscroll.set(first, last)
        try:
            need = float(first) > 0.001 or float(last) < 0.999
        except (TypeError, ValueError):
            need = False
        mapped = self._vscroll.winfo_ismapped()
        if need and not mapped:
            self._vscroll.pack(side="right", fill="y")
        elif not need and mapped:
            self._vscroll.pack_forget()

    def _on_mousewheel(self, event):
        """滚轮滚动内容区；指针在日志框上时交给日志框自己滚动。"""
        if isinstance(event.widget, tk.Text):
            return
        if self._vscroll.winfo_ismapped():
            delta = event.delta
            step = int(-delta / 120) or (-1 if delta < 0 else 1)
            self._canvas.yview_scroll(step, "units")

    def _bind_wheel(self, widget):
        widget.bind("<MouseWheel>", self._on_mousewheel)
        for child in widget.winfo_children():
            self._bind_wheel(child)

    # -------------------------------------------------- UI 构建
    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}
        self._content_req_h = 520  # 先给初值，Canvas 的 Configure 可能提前触发

        # 可滚动外层：屏幕较小时窗口被压缩，滚动条保证所有控件可达
        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True)
        self._canvas = tk.Canvas(
            outer, highlightthickness=0, borderwidth=0,
            background=self._palette["bg"],
        )
        self._vscroll = ttk.Scrollbar(
            outer, orient="vertical", command=self._canvas.yview
        )
        self._canvas.configure(yscrollcommand=self._on_scroll_range)
        self._canvas.pack(side="left", fill="both", expand=True)

        main = ttk.Frame(self._canvas, padding=12)
        self._main_frame = main
        self._content_win = self._canvas.create_window(
            (0, 0), window=main, anchor="nw"
        )
        main.bind("<Configure>", self._on_content_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)

        # 事后精确对齐要用的控件引用（见 _apply_layout）
        self._align = {"cells": {}}

        def _keep(name, widget):
            self._align[name] = widget
            return widget

        # --- 表单：标签列 + 控件列，两列网格 ---
        # 标签字宽不一（「尺寸」3 字 vs「输入路径」4 字），用 grid 铺两列：
        # 列宽自动取最宽标签，控件左边缘严格对齐，不用手工补空格。
        form = ttk.Frame(main)
        form.pack(fill="x", **pad)
        form.columnconfigure(1, weight=1)
        self._align["form"] = form

        # 行高统一：每行固定 32px，控件在该行内垂直居中。
        # 各控件自身高度不同（Entry 24px、Checkbutton 26px、Radiobutton 28px），
        # 逐行加 padding 会让行高变成 30/32/34 三种值，看起来高低不齐。
        ROW_H = 32

        def _lab(text, r):
            form.grid_rowconfigure(r, minsize=ROW_H, uniform="formrow")
            ttk.Label(form, text=text).grid(row=r, column=0, sticky="w")

        def _cell(r):
            form.grid_rowconfigure(r, minsize=ROW_H, uniform="formrow")
            f = ttk.Frame(form)
            f.grid(row=r, column=1, sticky="we")
            self._align["cells"][r] = f
            return f

        # --- 输入路径 ---
        self.in_var = tk.StringVar()
        _lab("输入路径：", 0)
        c = _cell(0)
        _keep("in_entry", self._entry(c, textvariable=self.in_var)).pack(
            side="left", fill="x", expand=True, padx=(0, 6)
        )
        _keep("btn_in", ttk.Button(
            c, text="选择…", command=self._pick_input
        )).pack(side="right")

        # --- 输出路径 ---
        self.out_var = tk.StringVar()
        _lab("输出路径：", 1)
        c = _cell(1)
        _keep("out_entry", self._entry(c, textvariable=self.out_var)).pack(
            side="left", fill="x", expand=True, padx=(0, 6)
        )
        _keep("btn_out", ttk.Button(
            c, text="选择…", command=self._pick_output
        )).pack(side="right")

        # 尺寸/颜色两个「框」统一宽度：宽度取 24 字符，对齐参考排版里
        # 「颜色下拉 + 四个色块」这一左段占面板约 3/4（首行标签后至 68% 处）。
        # 注意 ttk.Combobox 的箭头按钮要吃 ~17px，同样写 width=24 时它比
        # Entry 宽一截，所以不能靠 width 字符数对齐 —— 两处都套一个定宽容器，
        # 内部 fill="x" 拉伸，量出最大需求宽度后统一，像素级等宽。
        # 抠图模型框独占整行（填到窗口右内边距），只靠容器拉伸，不写死像素。
        BOX_W = 21
        BTN_W = 6   # 「任免表」3 个汉字 ≈ 6 字符宽，小于 6 会显示不全

        # --- 抠图模型（独占一行，左右缘与整行控件列对齐） ---
        _lab("抠图模型：", 2)
        c = _cell(2)
        self.model_var = tk.StringVar(value=MATTING_MODEL_DEFAULT_LABEL)
        box_model = _keep("box_model", ttk.Frame(c))
        box_model.pack(side="left", fill="x", expand=True)
        self.model_combo = ttk.Combobox(
            box_model, textvariable=self.model_var, state="readonly",
            width=BOX_W, values=list(MATTING_MODELS),
        )
        self.model_combo.pack(fill="x", expand=True)
        _keep("model_combo", self.model_combo)

        # --- 尺寸设置（下拉 + 常用规格快捷按钮，与背景色按钮同一手感） ---
        # UI 上统一用"宽x高"表达，避免和 creator 内部的 (高, 宽) 混淆
        _lab("尺寸设置：", 4)
        c = _cell(4)
        self.size_var = tk.StringVar(value="376x460")
        box_size = _keep("box_size", ttk.Frame(c))
        box_size.pack(side="left", padx=(0, 8))
        self.size_combo = ttk.Combobox(
            box_size,
            textvariable=self.size_var,
            values=[
                "295x413",   # 一寸
                "376x460",   # 任免表（默认）
                "413x579",   # 两寸
                "413x626",   # 大一寸
                "1269x1024", # 大两寸
            ],
            width=BOX_W,
        )
        self.size_combo.pack(fill="x", expand=True)
        _keep("size_combo", self.size_combo)
        for _txt, _wh in (
            ("任免表", "376x460"),
            ("公考", "295x413"),
            ("一寸", "295x413"),
            ("两寸", "413x579"),
        ):
            _btn = ttk.Button(
                c, text=_txt, width=BTN_W,
                command=lambda v=_wh: self.size_var.set(v),
            )
            _btn.pack(side="left", padx=2)
            if _txt == "任免表":
                self._btn_renmian = _btn
                _keep("renmian", _btn)

        # --- 像素密度（DPI）：不勾选即用默认 DPI ---
        # 档位带 DPI 单位，解析时剥掉后缀；下拉贴单元格右缘，与上下渐变
        # 下拉等宽同列（右侧四行下拉共用同一条左、右边界）。
        self.dpi_on_var = tk.BooleanVar(value=False)
        self._dpi_chk = self._checkbutton(
            c, text="像素密度", variable=self.dpi_on_var,
            command=self._toggle_dpi,
        )
        self.dpi_var = tk.StringVar(value="300DPI")
        self.dpi_combo = ttk.Combobox(
            c, textvariable=self.dpi_var, state="disabled",
            values=["300DPI", "350DPI", "600DPI"], width=11,
        )
        self.dpi_combo.pack(side="right")
        self._dpi_chk.pack(side="right", padx=(4, 4))
        _keep("dpi_chk", self._dpi_chk)
        _keep("dpi_combo", self.dpi_combo)

        # --- 背景参数（底色 + 渐变开关 + 渐变方式） ---
        _lab("背景参数：", 5)
        c = _cell(5)
        # 颜色框与色块按钮先装进同一个容器，稍后再统一这个容器的宽度，
        # 好让后面的「渐变模式」与上方「人像规格」行的「无人脸时仅抠图换底」
        # 落在同一条竖线上。
        self._bg_seg = seg_bg = ttk.Frame(c)
        _keep("seg_bg", seg_bg)
        seg_bg.pack(side="left")
        box_color = ttk.Frame(seg_bg)
        box_color.pack(side="left", padx=(0, 8))
        self.color_var = tk.StringVar(value="蓝色(3492C4)")
        # 可编辑下拉：选项用括号备注颜色名，选中后由 _parse_color 剥掉备注
        # 只取 6 位色值（与 KB/DPI 带单位同口径）；手输纯色值也认。
        ttk.Combobox(
            box_color, textvariable=self.color_var, width=BOX_W,
            values=["蓝色(3492C4)", "红色(C8102E)", "灰色(D3D3D3)",
                    "白色(FFFFFF)", "深蓝(1F5C99)", "浅蓝(87CEEB)"],
        ).pack(fill="x", expand=True)
        for _txt, _hex in (
            ("蓝色", "蓝色(3492C4)"),
            ("红色", "红色(C8102E)"),
            ("灰色", "灰色(D3D3D3)"),
            ("白色", "白色(FFFFFF)"),
        ):
            _btn = ttk.Button(
                seg_bg, text=_txt, width=BTN_W,
                command=lambda v=_hex: self.color_var.set(v),
            )
            _btn.pack(side="left", padx=2)
            if _txt == "白色":
                _keep("btn_white", _btn)
            if _txt == "蓝色":
                # 「扫描问题文件」左缘要对齐蓝色按钮左缘，先把控件存下来
                _keep("btn_blue", _btn)
        # 渐变开关：不勾选即纯色，所以下拉里只放渐变方向、不设「纯色」档，
        # 免得"勾选框说纯色 / 下拉说渐变"两处语义打架。
        # 渐变方向下拉贴单元格右缘：与像素密度/画质档位/输出大小下拉
        # 等宽同列（右侧四行下拉共用同一条左、右边界）。
        self.gradient_on_var = tk.BooleanVar(value=True)
        self.gradient_chk = self._checkbutton(
            c, text="渐变模式", variable=self.gradient_on_var,
            command=self._on_gradient_toggle,
        )
        self.bg_mode_var = tk.StringVar(value="上下渐变")
        self.bg_mode_combo = ttk.Combobox(
            c, textvariable=self.bg_mode_var, state="readonly",
            width=11, values=["上下渐变", "中心渐变"],
        )
        self.bg_mode_combo.pack(side="right")
        self.gradient_chk.pack(side="right", padx=(4, 4))
        _keep("gradient_chk", self.gradient_chk)
        _keep("bg_mode_combo", self.bg_mode_combo)

        # --- 修补选项（自动消红眼 + 自动白平衡 + 头部倾斜矫正 + 智能兜底换装 + 画质处理） ---
        # 顺序按用户口径：自动消红眼 → 自动白平衡 → 头部倾斜矫正 → 智能兜底换装；
        # 四个开关在左半边等距铺开，右缘与「扫描问题文件」「显示输出预览」同一条竖线。
        _lab("修补选项：", 7)
        c_enh = _cell(7)
        # ① 自动消红眼
        self.red_eye_var = tk.BooleanVar(value=False)
        _chk_red = self._checkbutton(
            c_enh, text="自动消红眼", variable=self.red_eye_var
        )
        _chk_red.pack(side="left", padx=(0, 12))
        _keep("chk_red", _chk_red)
        _tip(_chk_red, "闪光灯拍照时眼底血管反射强光形成红色圆斑，\n"
                      "自动检测并替换为深色，保留瞳孔细节。")
        # ② 自动白平衡
        self.auto_wb_var = tk.BooleanVar(value=False)
        _chk_wb = self._checkbutton(
            c_enh, text="自动白平衡", variable=self.auto_wb_var
        )
        _chk_wb.pack(side="left", padx=(0, 12))
        _keep("chk_wb", _chk_wb)
        _tip(_chk_wb, "翻拍/扫描照片常因光源色温偏色，\n"
                      "按灰度世界假设校正三通道，消除整体色偏。")
        # ③ 头部倾斜矫正
        self.face_align_var = tk.BooleanVar(value=False)
        _chk_face = self._checkbutton(
            c_enh, text="头部倾斜矫正", variable=self.face_align_var
        )
        _chk_face.pack(side="left", padx=(0, 12))
        _keep("chk_face", _chk_face)
        _tip(_chk_face, "按两眼中点连线把歪头摆正。正常照片一般不用勾——\n"
                        "勾了反而可能把本来端正的人像带偏。\n"
                        "勾上时肩线也一起管：小角度自动拉平，\n"
                        "歪到没法救（超过 6°）就换一套模板衣服。")
        # ④ 智能兜底换装
        self.auto_dress_var = tk.BooleanVar(value=False)
        _chk_dress = self._checkbutton(
            c_enh, text="智能兜底换装", variable=self.auto_dress_var
        )
        _chk_dress.pack(side="left", padx=(0, 12))
        _keep("chk_dress", _chk_dress)
        _tip(_chk_dress, "衣物出问题才兜底换装（衣服被抠掉/不完整/两侧底部没贴边/\n"
                         "双肩不平衡等），由衣物审查智能判定，性别自动判断。\n"
                         "不勾选时完全不换装，等比放大贴底、左右贴边等几何处理照常执行。")
        self.gender_var = tk.StringVar(value="自动")
        # ⑤ 画质处理（开关 + 档位）
        self.enhance_on_var = tk.BooleanVar(value=False)
        self._chk_enh = self._checkbutton(
            c_enh, text="画质处理", variable=self.enhance_on_var,
            command=self._on_enhance_toggle,
        )
        self._chk_enh.pack(side="left", padx=(12, 0))
        _keep("chk_enh", self._chk_enh)
        _tip(self._chk_enh, "对发糊、压缩痕迹重的原图做修复；\n"
                       "原图清晰时自动档会跳过，不耗时。")
        # 档位下拉贴单元格右缘（与上下渐变/DPI/输出大小同一条右边界），
        # 左缘自然落在约 84% 处，和输入框右缘大致同线。
        self.enhance_var = tk.StringVar(value="自动")
        self.enhance_combo = ttk.Combobox(
            c_enh, textvariable=self.enhance_var, state="disabled",
            width=11, values=["自动", "重建", "传统"],
        )
        self.enhance_combo.pack(side="right")
        _keep("enhance_combo", self.enhance_combo)
        _tip(self.enhance_combo, "自动=仅发糊才修（最快）；\n"
                                 "重建=超分重建，最清晰但最慢；\n"
                                 "传统=去噪锐化，速度快但细节少。")

        # --- 统一人像规格（默认值来自 creator/unify_config.py） ---
        _lab("人像规格：", 3)
        c = _cell(3)
        self._spec_seg = seg_spec = ttk.Frame(c)
        _keep("seg_spec", seg_spec)
        seg_spec.pack(side="left")
        # 一行四组「标签 + 数值框」，与 Web 端参数面板一致：
        # 头顶最大距离 → 头顶最小距离 → 面部比例 → 面部中心高度。
        # 组间插弹性列（weight=1）平均分配余量；最后一组 sticky="e"，
        # 让「面部中心高度」的框右缘贴容器右端（与背景参数白色按钮右缘齐平）。
        # 四组自然宽度必须小于背景参数行内容宽度，弹性列才拿得到余量，
        # 否则四组会紧贴成一排（文本框 6→5→4 字符、组内间距 4→2 就是为此）。
        for _col in (1, 3, 5):
            seg_spec.columnconfigure(_col, weight=1)

        def _spec(label, var, col, sticky="w", padx=(0, 0)):
            box = ttk.Frame(seg_spec)
            box.grid(row=0, column=col, sticky=sticky, padx=padx)
            ttk.Label(box, text=label).pack(side="left")
            # 文本框宽 4 字符：够显示 0.15 / 0.45，四组并排才不挤
            entry = self._entry(box, textvariable=var, width=4)
            # 框窄，数字靠左会显得偏；口径统一为框内水平居中
            entry.configure(justify="center")
            entry.pack(side="left", padx=(2, 0))
            return entry

        # 纵向定位与 Web 端同口径：头顶留白由「最大/最小距离」区间给出
        _top_max, _top_min = CFG.top_range()
        self.top_max_var = tk.StringVar(value=str(_top_max))
        self.top_max_entry = _spec("头顶最大距离", self.top_max_var, 0)
        self.top_min_var = tk.StringVar(value=str(_top_min))
        self.top_min_entry = _spec("头顶最小距离", self.top_min_var, 2)
        self.ratio_var = tk.StringVar(value=str(CFG.FACE_AREA_RATIO))
        _spec("面部比例", self.ratio_var, 4)
        self.center_var = tk.StringVar(value=str(CFG.HEAD_HEIGHT_RATIO))
        # 右缘留 2px：正好吃掉背景参数行末尾的 2px 内边距，
        # 让框右端与白色按钮右缘落在同一条竖线上
        self.center_entry = _spec(
            "面部中心高度", self.center_var, 6, sticky="e", padx=(0, 2)
        )
        self.strict_var = tk.BooleanVar(value=CFG.STRICT_UNIFY)
        # 「严格统一」恒为开启（CFG.STRICT_UNIFY），不设界面开关；
        # 参数仍由 strict_var 传给处理链，配置模板可覆盖。
        # 「无人脸时仅抠图换底」顶替它的位置：padx 12，右侧四个开关
        # （渐变模式/画质处理/像素密度/输出大小）在 _apply_layout 里按这个左缘对齐
        self.no_face_var = tk.BooleanVar(value=False)
        self._no_face_chk = self._checkbutton(
            c, text="无人脸时仅抠图换底", variable=self.no_face_var)
        self._no_face_chk.pack(side="left", padx=(12, 0))
        _keep("no_face_chk", self._no_face_chk)
        _tip(self._no_face_chk, "检测不到人脸时退化为仅抠图+换底色，不做面部规格定位。")
        # 纵向定位统一由「头顶最大/最小距离」区间决定（与 Web 端一致），
        # 不设「头顶留白 / 面部中心高度 二选一」的锚点切换。

        # --- 批量选项（跳过已处理 / 按尺寸归类 / 生成处理报告 / 显示输出预览 / 并行线程） ---
        # 四个开关平均分布，最后「显示输出预览」右缘与「头部倾斜矫正右缘」「扫描问题文件右缘」
        # 同一条竖线；「并行线程」勾选框+下拉贴行右端，与「画质处理」行对齐
        _lab("批量选项：", 8)
        c8 = _cell(8)
        self.skip_existing_var = tk.BooleanVar(value=False)
        self._skip_chk = self._checkbutton(
            c8, text="跳过已处理", variable=self.skip_existing_var)
        _keep("skip_chk", self._skip_chk)
        _tip(self._skip_chk, "输出文件已存在同名成品时跳过，适合中断后续跑。")
        self.subdir_var = tk.BooleanVar(value=False)
        self._subdir_chk = self._checkbutton(
            c8, text="按尺寸归类", variable=self.subdir_var)
        _keep("subdir_chk", self._subdir_chk)
        _tip(self._subdir_chk, "输出到以尺寸命名的子目录（如 295x413/）。")
        # 生成处理报告：默认不勾选（正常批处理只出成品，不留报告文件）
        self.report_var = tk.BooleanVar(value=False)
        self._report_chk = self._checkbutton(
            c8, text="生成处理报告", variable=self.report_var)
        _keep("report_chk", self._report_chk)
        _tip(self._report_chk, "勾选后处理结束在输出目录写一份「处理报告.txt」\n"
                              "（本批统计 + 成功/失败清单）；不勾选则只出成品。")
        self.grid_preview_var = tk.BooleanVar(value=True)
        self._chk_preview = self._checkbutton(
            c8, text="显示输出预览", variable=self.grid_preview_var)
        _keep("chk_preview", self._chk_preview)
        _tip(self._chk_preview, "批次处理结束后弹出全部成品的缩略图网格。")
        # 并行线程（不勾选即默认串行 1；勾选后启用张数下拉）
        self.parallel_var = tk.BooleanVar(value=False)
        self._parallel_chk = self._checkbutton(
            c8, text="并行线程", variable=self.parallel_var,
            command=self._toggle_parallel,
        )
        _keep("parallel_chk", self._parallel_chk)
        _tip(self._parallel_chk, "不勾选=默认串行（1 线程）；\n"
                               "勾选后从右侧下拉选线程数多核提速，\n"
                               "也可手写；超过本机 CPU 核数会提示。")
        self.workers_var = tk.StringVar(value="1")
        self.workers_combo = ttk.Combobox(
            c8, textvariable=self.workers_var, state="disabled",
            values=[str(v) for v in WORKER_THREAD_CANDIDATES
                    if v <= (os.cpu_count() or 1)],
            width=11,  # 与「画质处理」下拉同宽
        )
        _keep("workers_combo", self.workers_combo)
        _tip(self.workers_combo, "并行处理张数：1=串行；>1 时多核提速。\n"
                                "选项按本机 CPU 核数生成，也可手写。")

        # --- 输出格式（JPG/PNG/WEBP + 输出大小） ---
        _lab("输出格式：", 6)
        c = _cell(6)
        _fmt_seg = _keep("fmt_seg", ttk.Frame(c))
        _fmt_seg.pack(side="left")
        self.format_var = tk.StringVar(value="jpg")
        for _txt, _val in (
            ("JPG", "jpg"),
            ("PNG", "png"),
            ("WEBP", "webp"),
        ):
            _rb = ttk.Radiobutton(
                _fmt_seg, text=_txt, variable=self.format_var, value=_val
            )
            _rb.pack(side="left", padx=(20 if _txt == "JPG" else 8, 0))
            _keep("radio_" + _val, _rb)

        self.kb_on_var = tk.BooleanVar(value=False)
        _kb_chk = self._checkbutton(
            c, text="输出大小", variable=self.kb_on_var,
            command=self._toggle_kb,
        )
        self.kb_var = tk.StringVar(value="512KB")
        self.kb_combo = ttk.Combobox(
            c, textvariable=self.kb_var, state="disabled",
            values=["256KB", "512KB", "1024KB", "2048KB"], width=11,
        )
        self.kb_combo.pack(side="right")
        _kb_chk.pack(side="right", padx=(12, 4))
        _keep("kb_chk", _kb_chk)
        _keep("kb_combo", self.kb_combo)

        # --- 输出名称（{name}/{size}/{color}，留空沿用源文件名） ---
        _lab("输出名称：", 10)
        c10 = _cell(10)
        self.name_tpl_var = tk.StringVar(value="")
        _keep("name_tpl_entry", self._entry(
            c10, textvariable=self.name_tpl_var
        )).pack(side="left", fill="x", expand=True)
        _tip(self._align["name_tpl_entry"],
             "输出文件名模板，支持占位符：\n"
             "{name} = 源文件名（不含扩展名）\n"
             "{size} = 输出尺寸，如 376x460\n"
             "{color} = 背景色色值\n"
             "留空则沿用源文件名。")

        # ---- 事后定宽：先把尺寸/颜色两框拉成等宽，再把两行的「左段」拉成等宽 ----
        # 两件事有先后依赖（左段宽度里含颜色框），所以分两次 update_idletasks。
        self.update_idletasks()
        _box_w = max(f.winfo_reqwidth() for f in (box_size, box_color))
        for _f in (box_size, box_color):
            _f.pack_propagate(False)
            _f.configure(width=_box_w, height=_f.winfo_reqheight())
        # 格式按钮容器：JPG 左缘与下拉框左缘自然对齐，不限制宽度避免 WEBP 被截断
        _fmt_seg.pack(side="left")

        # 尺寸/颜色下拉与「人像规格」三组的起点对齐：两行左段长度天然不同
        # （颜色框 + 4 个色块 vs 三组数值），各自 pack/grid 起点就会错开。
        # 量一次两截的自然宽度，取大者把两个容器都定宽，「无人脸时仅抠图换底」勾选框
        # 便落在固定位置（约面板 72% 处），与参考排版一致。
        # seg_bg 内部是 pack、seg_spec 内部是 grid，两个容器要分别关掉各自的
        # 「跟随内容自适应」，否则定下的宽度会被内部布局重新撑开。
        self.update_idletasks()
        _seg_w = max(
            seg_bg.winfo_reqwidth(),
            seg_spec.winfo_reqwidth(),
        )
        seg_bg.pack_propagate(False)
        seg_bg.configure(width=_seg_w, height=seg_bg.winfo_reqheight())
        seg_spec.grid_propagate(False)
        seg_spec.configure(width=_seg_w, height=seg_spec.winfo_reqheight())

        # 最后按参考图做像素级对齐（跨行的开关、下拉、输入框统一竖线）
        self._apply_layout()
        # 首次调用时窗口尚未映射，个别控件 winfo 宽度读数为 1（未布局），
        # 映射完成后补一次重摆，像素级对齐才落到实测宽度上（幂等）。
        # 画布 Configure 可能在按钮创建前触发且之后不再复现，再绑 <Map>：
        # 窗口映射时必然执行一次，保证操作行按钮一定被摆上
        self.after(50, self._apply_layout)
        self.bind("<Map>", lambda _e: self._apply_layout())

        # 肩膀校正不单独给开关：勾了「头部倾斜矫正」就自动一起做
        # （见 _run 里写 creator_cfg.SHOULDER_AUTO_LEVEL）。

        # --- 操作行：保存配置、加载配置、开始批量处理 ---
        # 三个按钮不 pack，由 _apply_layout 按「进度条左缘/右缘/居中」摆放
        row_ops = ttk.Frame(main)
        row_ops.pack(fill="x", pady=(0, 4))
        # 按钮全部走 place，框架没有 packed 子控件、高度会塌成 1px，
        # 显式给 32px，避免按钮画到进度条位置被进度条遮住
        row_ops.configure(height=32)
        self.row_ops = row_ops
        _keep("save_btn", ttk.Button(
            row_ops, text="保存配置", command=self._save_config))
        _keep("load_btn", ttk.Button(
            row_ops, text="加载配置", command=self._load_config))
        # 宽度固定 20 字符：空闲「开始批量处理」/处理中「取消」两种文案都不抖
        self.action_btn = ttk.Button(
            row_ops, text="开始批量处理", command=self._start, width=20
        )
        _keep("action_btn", self.action_btn)
        # 「扫描问题文件」移到「输出格式」行中部（见 _apply_layout）
        _keep("scan_btn", ttk.Button(
            self._align["cells"][6], text="扫描问题文件",
            command=self._manual_scan))

        # --- 进度条 ---
        self.progress = ttk.Progressbar(main, mode="determinate")
        self.progress.pack(fill="x", padx=10, pady=4)

        # --- 日志文本框（12 行偏矮，日志一多就得滚，放到 20 行） ---
        # 日志正文、强调标签、块首图名统一用雅黑 9 号：不显式设字体时 Text 走
        # TkFixedFont（Courier New），中文靠系统字体链接回退成宋体，加粗时又换成
        # 雅黑 10 号加粗，同一行里字族、字号都不一致，看起来又黑又跳。
        self._log_font = ("Microsoft YaHei UI", 9)
        self.log = tk.Text(
            main, height=20, state="disabled", wrap="word",
            font=self._log_font,
            background=self._palette["field"], foreground=self._palette["fg"],
            insertbackground=self._palette["fg"],
            selectbackground=self._palette["select_bg"],
            selectforeground=self._palette["select_fg"],
            highlightbackground=self._palette["line"],
        )
        # 每张图的日志块首（▍文件名）用强调色加粗，只换字重与颜色、不换字族字号，
        # 块边界一眼可辨且逐行等高
        self.log.tag_config(
            "block_head",
            font=(self._log_font[0], self._log_font[1], "bold"),
            foreground=self._palette["accent"],
        )
        self.log.pack(fill="both", expand=True, padx=10, pady=6)
        self._log("请选择输入/输出路径，设置参数后点击“开始批量处理”。")
        self._log("提示：输入/输出路径支持中文，文件名也可含中文。")

        # 记录内容自然高度，供窗口居中与滚动区域计算使用；滚轮对整个内容区生效
        self.update_idletasks()
        self._content_req_h = max(main.winfo_reqheight(), 520)
        self._bind_wheel(outer)

    # -------------------------------------------------- 事后精确对齐
    def _apply_layout(self):
        """按参考图统一跨行竖线，像素级摆放控件。

        上游先用 pack/grid 把控件建出来（自然宽度可测），这里读实测宽度后
        用 place 落到统一坐标；控件列本身定宽，窗口随内容自然缩短，两侧
        留白仍由外层的 padding 对称给出。

        竖线定义（相对控件列左缘）：
          x_chk   = 无人脸时仅抠图换底勾选框左缘（渐变模式/画质处理/像素密度/输出大小同线）
          x_combo = x_chk + 勾选框宽 + 4（各下拉紧贴勾选框，右缘同一条线）
          right   = x_combo + 下拉宽（输入/输出框、选择按钮、抠图模型右缘同线）
        """
        a = self._align
        self.update_idletasks()
        chk_w = max(a[k].winfo_width() for k in (
            "gradient_chk", "chk_enh", "dpi_chk", "kb_chk"
        ))  # 只取四行开关，不含「无人脸时仅抠图换底」（它更长，会把 x_combo 推远）
        combo_w = a["bg_mode_combo"].winfo_width()
        gap = 4
        x_chk = a["seg_bg"].winfo_width() + 12  # 无人脸时仅抠图换底的 pack padx
        x_combo = x_chk + chk_w + gap
        right = x_combo + combo_w
        row_h = 32

        cells = set(a["cells"].values())
        for cell in a["cells"].values():
            cell.pack_propagate(False)
            cell.configure(width=right, height=row_h)

        def parent_offset(widget):
            """嵌套控件（模型下拉在 box_model 里、单选在 _fmt_seg 里）
            相对所在行单元格的父容器纵向偏移。"""
            y = 0
            p = widget.master
            while p is not None and p not in cells:
                y += p.winfo_y()
                p = p.master
            return y

        def put(key, x, width=None):
            """横向按统一竖线摆放；纵向一律在行内居中，使相邻控件的
            垂直间距恒为 row_h，与控件自身高度无关。"""
            w = a[key]
            y = (row_h - w.winfo_reqheight()) // 2 - parent_offset(w)
            kw = {"x": x, "y": max(0, y)}
            if width is not None:
                kw["width"] = width
            w.place(**kw)

        # 输入/输出：文本框 + 选择按钮作为一组，整组右缘贴 right
        btn_w = a["btn_in"].winfo_width()
        entry_w = max(1, right - btn_w - 6)
        for key in ("in_entry", "out_entry"):
            put(key, 0, entry_w)
        for key in ("btn_in", "btn_out"):
            put(key, right - btn_w)

        # 抠图模型：整行下拉右缘贴 right
        put("model_combo", 0, right)

        # 右侧四行：勾选框统一左缘，下拉紧贴且等宽
        for chk, combo in (
            ("gradient_chk", "bg_mode_combo"),
            ("chk_enh", "enhance_combo"),
            ("dpi_chk", "dpi_combo"),
            ("kb_chk", "kb_combo"),
        ):
            put(chk, x_chk)
            put(combo, x_combo, combo_w)

        # 输出尺寸下拉左缘 = JPG 左缘，右缘 = WEBP 右缘；三者等间距
        size_right = a["size_combo"].winfo_width()
        radios = [a[k] for k in ("radio_jpg", "radio_png", "radio_webp")]
        gap_r = (size_right - sum(r.winfo_width() for r in radios)) / 2
        x = 0
        for key, r in zip(("radio_jpg", "radio_png", "radio_webp"), radios):
            put(key, x)
            x += r.winfo_width() + gap_r
        radios_right = x - gap_r   # WEBP 单选右缘，扫描按钮不能越过去

        # 跨三行共用的右侧竖线：白色按钮右缘。
        # 「智能兜底换装」「显示输出预览」「扫描问题文件」三个右缘都落在这一条上。
        line_right = a["btn_white"].winfo_x() + a["btn_white"].winfo_width()

        # 修补选项行：自动消红眼 / 自动白平衡 / 头部倾斜矫正 / 智能兜底换装
        # 从左缘 0 起等距铺开，最后一个（智能兜底换装）右缘 = line_right
        keys7 = ("chk_red", "chk_wb", "chk_face", "chk_dress")
        widths7 = [a[k].winfo_width() for k in keys7]
        gap7 = (line_right - sum(widths7)) / (len(widths7) - 1)
        x = 0
        for key, wd in zip(keys7, widths7):
            put(key, x)
            x += wd + gap7

        # 批量选项行：跳过已处理 / 按尺寸归类 / 生成处理报告 / 显示输出预览
        # 同样等距，最后一个（显示输出预览）右缘 = line_right
        keys8 = ("skip_chk", "subdir_chk", "report_chk", "chk_preview")
        widths8 = [a[k].winfo_width() for k in keys8]
        gap8 = (line_right - sum(widths8)) / (len(widths8) - 1)
        x = 0
        for key, wd in zip(keys8, widths8):
            put(key, x)
            x += wd + gap8

        # 并行线程（并入批量选项行）：勾选框、下拉分别与「画质处理」行
        # 对齐（同一组竖线）
        put("parallel_chk", x_chk)
        put("workers_combo", x_combo)

        # 「扫描问题文件」在「输出格式」行：左缘 = 蓝色按钮左缘，右缘 = 白色按钮右缘
        # （与上一行四个色块按钮同宽同位，视觉上成一块，不会看着被拉长），
        # 同时右缘与下面「智能兜底换装」「显示输出预览」同一条竖线。
        # 若左边压到 WEBP 单选（窄窗口），退化为右对齐 + 自然宽度。
        if "scan_btn" in a:
            blue_x = a["btn_blue"].winfo_x()
            if blue_x >= radios_right + 6:
                put("scan_btn", blue_x, max(80, line_right - blue_x))
            else:
                scan_x = radios_right + 8
                put("scan_btn", scan_x, max(60, line_right - scan_x))

        # 操作行：保存配置左缘 = 进度条左缘；加载配置右缘 = 进度条右缘；
        # 开始批量处理水平居中（进度条 padx=10，row_ops 与进度条同宽）
        ops = getattr(self, "row_ops", None)
        if ops is not None:
            self.update_idletasks()
            ow = ops.winfo_width()
            if ow > 1:
                pad = 10
                for key, mode in (
                    ("save_btn", "left"),
                    ("load_btn", "right"),
                    ("action_btn", "center"),
                ):
                    w = a[key]
                    if mode == "left":
                        x = pad
                    elif mode == "right":
                        x = ow - pad - w.winfo_width()
                    else:
                        x = (ow - w.winfo_width()) // 2
                    w.place(x=x, y=(32 - w.winfo_reqheight()) // 2)

        # 二次校正纵向：嵌套容器里的控件（模型下拉、格式单选）其父容器
        # 在 pack 布局稳定后才拿到真实 y。以同行标签的中线为基准，把每个
        # 控件居中到行内，保证相邻行的垂直间距恒为 32px，同一行底部齐平。
        # 行号与 _build_ui 的行序一致（行序已按用户要求重排）。
        self.update_idletasks()
        row_map = {
            0: ("in_entry", "btn_in"),
            1: ("out_entry", "btn_out"),
            2: ("model_combo",),
            3: ("no_face_chk",),
            4: ("dpi_chk", "dpi_combo"),
            5: ("gradient_chk", "bg_mode_combo"),
            6: ("radio_jpg", "radio_png", "radio_webp",
                "kb_chk", "kb_combo", "scan_btn"),
            7: ("chk_dress", "chk_red", "chk_wb", "chk_face",
                "chk_enh", "enhance_combo"),
            8: ("subdir_chk", "skip_chk", "chk_preview",
                "parallel_chk", "workers_combo"),
        }
        for row, keys_in_row in row_map.items():
            label = a["form"].grid_slaves(row=row, column=0)[0]
            label_mid = label.winfo_rooty() + label.winfo_height() / 2
            for key in keys_in_row:
                if key not in a:
                    continue  # 按钮尚未创建（画布事件可能早于 _build_ui 收尾）
                w = a[key]
                target = round(label_mid - w.winfo_height() / 2)
                delta = target - w.winfo_rooty()
                if delta:
                    info = w.place_info()
                    w.place(y=int(info["y"]) + delta)

    # -------------------------------------------------- 事件处理
    def _pick_input(self):
        d = filedialog.askdirectory(title="选择输入路径")
        if d:
            self.in_var.set(d)

    # ---- 输入目录预扫描（后台线程，界面全程有反馈） ----
    # os.walk + 逐个 open 取文件头若放在 UI 线程上跑，照片一多窗口就没响应，
    # 看起来像「点了没反应」。因此拆成：扫描线程只负责遍历并回报进度，
    # 弹窗与后续启动都留在 UI 线程。
    _IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def _scan_worker(self, in_dir: str, q: queue.Queue):
        """扫描线程：遍历输入目录，找出尺寸过小/过大/无法读取的文件。"""
        # 只读文件头取尺寸（PIL 的 open/size 不解码像素）：几千张照片的目录
        # 全图解码会把界面卡住几十秒，还会一次性吃满内存。
        try:
            from PIL import Image
        except Exception:  # noqa: BLE001
            Image = None
        problems = {}
        seen = 0
        try:
            for root, dirs, names in os.walk(in_dir):
                if self._scan_cancel.is_set():
                    q.put(("cancelled", seen, problems))
                    return
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for n in names:
                    ext = os.path.splitext(n)[1].lower()
                    if ext not in self._IMG_EXT:
                        continue
                    fpath = os.path.join(root, n)
                    abspath = os.path.normcase(os.path.abspath(fpath))
                    if Image is not None:
                        try:
                            with Image.open(fpath) as im:
                                w, h = im.size
                        except Exception:  # noqa: BLE001
                            problems[abspath] = "无法读取"
                            continue
                    else:
                        img = imread_unicode(fpath)   # 无 PIL 时退回整图解码
                        if img is None:
                            problems[abspath] = "无法读取"
                            continue
                        h, w = img.shape[:2]
                    if w < 200 or h < 200:
                        problems[abspath] = "尺寸过小（{}x{}）".format(w, h)
                    elif w > 8000 or h > 8000:
                        problems[abspath] = "尺寸过大（{}x{}）".format(w, h)
                    seen += 1
                    # 每 20 个报一次，既让界面动起来，又不至于刷爆队列
                    if seen % 20 == 0:
                        q.put(("progress", seen))
        except Exception as exc:  # noqa: BLE001
            q.put(("error", str(exc)))
            return
        q.put(("done", seen, problems))

    def _poll_scan(self):
        """UI 线程：把扫描进度搬到按钮文案上，扫完接回启动流程。"""
        if not self._scanning:
            return
        seen_now = None
        try:
            while True:
                msg = self._scan_queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    seen_now = msg[1]
                elif kind == "done":
                    self._finish_scan(msg[2], msg[1], cancelled=False)
                    return
                elif kind == "cancelled":
                    self._finish_scan(msg[2], msg[1], cancelled=True)
                    return
                elif kind == "error":
                    self._finish_scan({}, 0, cancelled=False, error=msg[1])
                    return
        except queue.Empty:
            pass
        if seen_now is not None:
            try:
                self.action_btn.config(text="正在扫描… {} 个".format(seen_now))
            except tk.TclError:
                pass
        try:
            self._scan_job = self.after(120, self._poll_scan)
        except tk.TclError:
            self._scan_job = None

    def _finish_scan(self, problems: dict, total: int, cancelled: bool,
                     error: str = ""):
        """扫描结束：复位按钮/进度条，必要时问「是否跳过问题文件」，再启动。"""
        self._scanning = False
        if self._scan_job is not None:
            try:
                self.after_cancel(self._scan_job)
            except Exception:  # noqa: BLE001
                pass
            self._scan_job = None
        try:
            self.progress.stop()
            self.progress.config(mode="determinate", value=0, maximum=1)
            self.action_btn.config(text="开始批量处理", command=self._start,
                                   state="normal")
        except tk.TclError:
            return

        if error:
            messagebox.showerror("错误", "扫描输入目录失败：{}".format(error))
            self._pending = None
            return
        if cancelled:
            self._log("已取消本次扫描，未开始处理。")
            self._pending = None
            return

        self._log("扫描完成：共 {} 个图片文件，问题文件 {} 个。".format(
            total, len(problems)))
        note = "扫描完成：共 {} 个图片文件，问题文件 {} 个。".format(
            total, len(problems))
        skip = set()
        if problems:
            lines = ["· {}：{}".format(os.path.basename(p), r)
                     for p, r in problems.items()]
            msg = "发现 {} 个问题文件：\n\n{}\n\n是否跳过这些文件？".format(
                len(problems), "\n".join(lines))
            if messagebox.askyesno("扫描问题文件", msg):
                skip = set(problems.keys())
                self._log("已标记 {} 个问题文件将被跳过。".format(len(skip)))
            else:
                self._log("用户选择包含所有问题文件。")
        if getattr(self, "_scan_only", False):
            # 单独点「扫描问题文件」：只记录结论，不启动处理
            self._scan_only = False
            self._skip_problems = skip
            self._log("扫描结束（未开始处理）。")
            return
        self._begin_run(skip, note)

    def _manual_scan(self):
        """「扫描问题文件」按钮：只扫描并报告，不启动处理。"""
        if self.is_processing or self._scanning:
            return
        in_dir = self.in_var.get().strip()
        if not in_dir or not os.path.isdir(in_dir):
            messagebox.showerror("错误", "请选择有效的输入路径。")
            return
        self._scan_only = True
        self._scan_cancel.clear()
        self._scanning = True
        self._scan_queue = queue.Queue()
        self._scan_hint()
        self._log("正在扫描输入目录：{}".format(in_dir))
        threading.Thread(
            target=self._scan_worker, args=(in_dir, self._scan_queue),
            daemon=True,
        ).start()
        if self._scan_job is None:
            self._scan_job = self.after(120, self._poll_scan)

    def _scan_hint(self):
        """点「开始」/「扫描」后立刻给出可见反馈（不依赖扫描很快结束）。"""
        try:
            self.progress.config(mode="indeterminate")
            self.progress.start(12)
            self.action_btn.config(text="正在扫描…", command=self._cancel_scan,
                                   state="normal")
        except tk.TclError:
            pass

    def _cancel_scan(self):
        if not self._scanning:
            return
        self._scan_cancel.set()
        try:
            self.action_btn.config(text="正在取消扫描…", state="disabled")
        except tk.TclError:
            pass
        lines = ["· {}：{}".format(os.path.basename(p), r)
                 for p, r in problems.items()]
        msg = "发现 {} 个问题文件：\n\n{}\n\n是否跳过这些文件？".format(
            len(problems), "\n".join(lines))
        if messagebox.askyesno("扫描问题文件", msg):
            self._log("已标记 {} 个问题文件将被跳过。".format(len(problems)))
        else:
            self._skip_problems = set()
            self._log("用户选择包含所有问题文件。")
        return self._skip_problems

    def _pick_output(self):
        d = filedialog.askdirectory(title="选择输出路径")
        if d:
            self.out_var.set(d)

    def _on_enhance_toggle(self):
        """取消勾选时把档位下拉框灰掉，勾回来再恢复可选。"""
        try:
            self.enhance_combo.config(
                state="readonly" if self.enhance_on_var.get() else "disabled"
            )
        except tk.TclError:
            pass

    def _on_gradient_toggle(self):
        """取消勾选时把渐变下拉框灰掉——此时输出就是纯色底。"""
        try:
            self.bg_mode_combo.config(
                state="readonly" if self.gradient_on_var.get() else "disabled"
            )
        except tk.TclError:
            pass

    def _toggle_kb(self):
        """输出大小开关：勾选后才允许选择 KB 档位。

        JPG/PNG/WEBP 三种格式都支持 KB 压缩，勾选输出大小不影响格式选择。
        """
        try:
            self.kb_combo.configure(
                state="normal" if self.kb_on_var.get() else "disabled"
            )
        except tk.TclError:
            pass

    def _toggle_dpi(self):
        """像素密度开关：不勾选就用后端默认 DPI（300）。"""
        try:
            self.dpi_combo.configure(
                state="normal" if self.dpi_on_var.get() else "disabled"
            )
        except tk.TclError:
            pass

    def _toggle_parallel(self):
        """并行线程开关：不勾选即默认串行（1 线程），下拉禁用并复位为 1。"""
        try:
            on = self.parallel_var.get()
            self.workers_combo.configure(
                state="readonly" if on else "disabled"
            )
            if not on:
                self.workers_var.set("1")
        except tk.TclError:
            pass

    @staticmethod
    def _parse_color(raw):
        """颜色下拉带括号备注，解析时只取 6 位色值（与 KB/DPI 带单位同口径）。

        支持 "蓝色(3492C4)"、"3492C4"、"#3492C4" 三种写法。
        """
        import re
        text = (raw or "").strip()
        m = re.search(r"\(([0-9A-Fa-f]{6})\)", text)
        if m:
            return m.group(1).upper()
        return text.lstrip("#").strip().upper()

    def _start(self):
        if self.is_processing or self._scanning:
            return

        in_dir = self.in_var.get().strip()
        out_dir = self.out_var.get().strip()

        if not in_dir or not os.path.isdir(in_dir):
            messagebox.showerror("错误", "请选择有效的输入路径。")
            return
        if not out_dir:
            messagebox.showerror("错误", "请选择有效的输出路径。")
            return

        # 输出目录不能等于/位于输入目录：同名文件会被"处理结果"直接覆盖，
        # 原片不可恢复；输出子目录里的成品还会在下一轮被当成输入重新处理。
        in_abs = os.path.normcase(os.path.abspath(in_dir))
        out_abs = os.path.normcase(os.path.abspath(out_dir))
        if out_abs == in_abs or out_abs.startswith(in_abs + os.sep):
            messagebox.showerror(
                "错误",
                "输出路径不能与输入路径相同，也不能放在输入路径里面。\n"
                "请另选一个输出路径，避免覆盖原片。",
            )
            return

        # 解析尺寸：UI 上是"宽x高"，但 creator 内部 size=(高, 宽)
        try:
            w_str, h_str = self.size_var.get().lower().split("x")
            width, height = int(w_str), int(h_str)
        except Exception:
            messagebox.showerror("错误", "尺寸格式应为 宽x高，如 376x460。")
            return

        color = self._parse_color(self.color_var.get())
        if not color:
            color = "3492C4"

        fmt = self.format_var.get().lower()
        # 输出大小：不勾选就是 None（不限大小，与 Web 端留空同义）
        target_kb = None
        if self.kb_on_var.get():
            try:
                # 下拉档位写作「512KB」，解析时剥掉单位；用户手输纯数字也认。
                raw = self.kb_var.get().strip().upper().replace("KB", "").strip()
                target_kb = int(raw)
                if target_kb < 1:
                    raise ValueError
            except Exception:
                messagebox.showerror("错误", "输出大小需填正整数，可写 512 或 512KB。")
                return
        # 像素密度：不勾选就用后端默认 300DPI；勾选后解析掉 DPI 后缀。
        if self.dpi_on_var.get():
            try:
                raw = self.dpi_var.get().strip().upper().replace("DPI", "").strip()
                dpi = int(raw)
                if dpi < 1:
                    raise ValueError
            except Exception:
                messagebox.showerror("错误", "像素密度需填正整数，可写 300 或 300DPI。")
                return
        else:
            dpi = 300
        # 文件名模板：留空沿用源文件名（{name}/{size}/{color} 占位符）
        name_template = self.name_tpl_var.get().strip()
        # 批量选项
        skip_existing = bool(self.skip_existing_var.get())
        subdir_by_size = bool(self.subdir_var.get())
        no_face_degrade = bool(self.no_face_var.get())
        # 多尺寸输出
        sizes = None
        if getattr(self, "multi_size_var", None) and self.multi_size_var.get():
            try:
                chosen = [
                    self._multi_size_listbox.get(i)
                    for i in self._multi_size_listbox.curselection()
                ]
                sizes = chosen or [self.size_var.get()]
            except Exception:
                sizes = None
        # 水印（批量端暂不开放 UI，watermark 默认 None）
        watermark = None
        cpu_count = os.cpu_count() or 1
        try:
            if self.parallel_var.get():
                max_workers = int(self.workers_var.get())
                if max_workers < 1:
                    raise ValueError
                if max_workers > cpu_count:
                    messagebox.showerror(
                        "错误",
                        "当前设备最多支持{}线程。".format(cpu_count),
                    )
                    return
            else:
                max_workers = 1  # 不勾选「并行线程」即默认串行
        except Exception:
            messagebox.showerror("错误", "并行数需为正整数。")
            return
        face_align = bool(self.face_align_var.get())
        red_eye = bool(self.red_eye_var.get())
        auto_wb = bool(self.auto_wb_var.get())
        gender = {"自动": "auto", "男装": "male", "女装": "female"}.get(
            self.gender_var.get(), "auto"
        )
        auto_dress = bool(self.auto_dress_var.get())
        # 肩线校正随「头部倾斜矫正」一起生效，不单独给开关
        shoulder_auto = bool(face_align)
        # 开关在勾选框上，下拉框只负责选档位（没有「关闭」档）
        if not self.enhance_on_var.get():
            enhance_mode = "off"
        else:
            enhance_mode = {
                "自动": "auto", "重建": "ai", "传统": "force",
            }.get(self.enhance_var.get(), "ai")
        # 渐变开关关掉就是纯色底，下拉框此时灰着、值不可信，所以先判开关
        if not self.gradient_on_var.get():
            bg_mode = "pure_color"
        else:
            bg_mode = {
                "上下渐变": "updown_gradient",
                "中心渐变": "center",
            }.get(self.bg_mode_var.get(), "updown_gradient")

        # 界面显示名 → choose_handler 的内部名；未知值退回默认模型
        matting_model = MATTING_MODELS.get(self.model_var.get(), CFG.MATTING_MODEL)

        # 统一人像规格（0~1 之间的比例）
        try:
            face_ratio = float(self.ratio_var.get())
            top_max = float(self.top_max_var.get())
            top_min = float(self.top_min_var.get())
            face_center = float(self.center_var.get())
            if not (0 < face_ratio < 1) or not (0 <= top_max < 1) \
                    or not (0 <= top_min < 1) or not (0 < face_center < 1):
                raise ValueError("out of range")
            if top_min > top_max:
                raise ValueError("min greater than max")
        except Exception:
            messagebox.showerror(
                "错误",
                "人像规格需为 0~1 之间的小数，例如 0.2、0.1、0.45；"
                "且头顶最小距离不能大于最大距离。",
            )
            return
        strict_unify = bool(self.strict_var.get())

        # 先把本轮参数攒起来：扫描在后台线程跑，真正启动要等扫描结束再做。
        self._pending = dict(
            in_dir=in_dir, out_dir=out_dir, height=height, width=width,
            color=color, fmt=fmt, face_ratio=face_ratio, top_max=top_max,
            top_min=top_min, face_center=face_center,
            strict_unify=strict_unify, face_align=face_align, gender=gender,
            auto_dress=auto_dress, enhance_mode=enhance_mode,
            bg_mode=bg_mode, matting_model=matting_model,
            target_kb=target_kb, dpi=dpi, shoulder_auto=shoulder_auto,
            red_eye=red_eye, auto_wb=auto_wb, name_template=name_template,
            skip_existing=skip_existing, subdir_by_size=subdir_by_size,
            max_workers=max_workers, no_face_degrade=no_face_degrade,
            sizes=sizes, watermark=watermark,
            gen_report=bool(self.report_var.get()),
        )
        # 预扫描放后台：目录里照片多时，先让按钮和进度条动起来，
        # 用户不会再把「正在扫描」误当成「点了没反应」。
        self._scan_cancel.clear()
        self._scanning = True
        self._scan_queue = queue.Queue()
        self._scan_hint()
        self._log("正在扫描输入目录：{}（照片较多时需要几秒）".format(in_dir))
        threading.Thread(
            target=self._scan_worker, args=(in_dir, self._scan_queue),
            daemon=True,
        ).start()
        if self._scan_job is None:
            self._scan_job = self.after(120, self._poll_scan)

    def _begin_run(self, skip_files, scan_note: str = ""):
        """扫描完（用户已决定跳过哪些）后，真正启动处理线程。"""
        cfg = dict(self._pending or {})
        self._pending = None
        if not cfg:
            return
        self._skip_problems = set(skip_files or ())

        out_dir = cfg["out_dir"]
        # 创建输出目录
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            messagebox.showerror("错误", f"无法创建输出路径：{e}")
            return

        self.is_processing = True
        self._cancelled = False
        self.cancel_event.clear()
        self._btn_running()
        # 用户约定：开始处理后除「取消」外的所有选项一律锁定，防止中途改参
        # 导致本批前后不一致
        self._lock_controls()
        self.progress.config(value=0, maximum=1)

        # 清空上一轮残留的消息与日志，避免第二次点击看起来"没反应"
        while True:
            try:
                self.msg_queue.get_nowait()
            except queue.Empty:
                break
        self._clear_log()
        if scan_note:
            # 扫描结论要留在日志里：日志在这里被清空，不先写一句，
            # 就看不出「扫了多少张、有没有问题文件」，处理阶段会从 1/13 突然开始。
            self._log(scan_note)
        if self._poll_job is None and not self._closing:
            self._poll_job = self.after(100, self._poll_queue)

        # 后台线程处理
        t = threading.Thread(
            target=self._worker,
            args=(
                cfg["in_dir"], out_dir, cfg["height"], cfg["width"],
                cfg["color"], cfg["fmt"], cfg["face_ratio"], cfg["top_max"],
                cfg["top_min"], cfg["face_center"], cfg["strict_unify"],
                cfg["face_align"], cfg["gender"], cfg["auto_dress"],
                cfg["enhance_mode"], cfg["bg_mode"], cfg["matting_model"],
                cfg["target_kb"], cfg["dpi"], cfg["shoulder_auto"],
                cfg["red_eye"], cfg["auto_wb"], self._skip_problems,
                cfg["name_template"], cfg["skip_existing"],
                cfg["subdir_by_size"], cfg["max_workers"],
                cfg["no_face_degrade"], cfg["sizes"], cfg["watermark"],
                cfg.get("gen_report", False),
            ),
            daemon=True,
        )
        t.start()

    def _cancel(self):
        """请求中断。只置标志，真正停机由后台线程在下一个检查点完成。

        不在 UI 线程里 join 后台线程 —— 处理单张图时线程会卡在推理里几秒，
        join 会让窗口假死。所以按钮立刻变成"正在取消…"，等后台把当前这张
        做完再收尾。
        """
        if not self.is_processing or self.cancel_event.is_set():
            return
        self.cancel_event.set()
        self._btn_cancelling()
        self._cancelled = True
        self._log("已请求取消，正在停止【当前这张处理完就停】…")

    def _worker(self, *args, **kwargs):
        """线程入口：任何未捕获异常都要落成 fatal，否则按钮会一直禁用。"""
        try:
            self._run(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            self.msg_queue.put(("fatal", f"处理中断：{e}"))
    def _run(
        self, in_dir, out_dir, height, width, color, fmt,
        face_ratio, top_max, top_min, face_center, strict_unify,
        face_align, gender="auto", auto_dress=True, enhance_mode="ai",
        bg_mode="updown_gradient", matting_model=None, target_kb=None,
        dpi=300, shoulder_auto=None, red_eye=False, auto_wb=False,
        skip_files=None, name_template="", skip_existing=False,
        subdir_by_size=False, max_workers=1, no_face_degrade=False,
        sizes=None, watermark=None, gen_report=False,
    ):
        """委托 batch_processor.run_batch 执行实际处理。"""
        from batch_processor import run_batch

        run_batch(
            in_dir, out_dir, height, width, color, fmt,
            face_ratio, top_max, top_min, face_center, strict_unify,
            face_align, gender, auto_dress, enhance_mode, bg_mode,
            matting_model, target_kb, dpi, shoulder_auto,
            red_eye, auto_wb, skip_files=skip_files,
            name_template=name_template, skip_existing=skip_existing,
            subdir_by_size=subdir_by_size,
            msg_queue=self.msg_queue, cancel_event=self.cancel_event,
            matting_models=MATTING_MODELS, cfg=CFG,
            max_workers=max_workers, degraded_no_face=no_face_degrade,
            sizes=sizes, watermark=watermark, gen_report=gen_report,
        )

    # -------------------------------------------------- 配置模板
    _CONFIG_DIR = os.path.join(BASE, "configs")

    def _collect_settings(self):
        return {
            "in_dir": self.in_var.get().strip(),
            "out_dir": self.out_var.get().strip(),
            "model": self.model_var.get(),
            "size": self.size_var.get(),
            "color": self.color_var.get(),
            "gradient_on": bool(self.gradient_on_var.get()),
            "bg_mode": self.bg_mode_var.get(),
            "auto_dress": bool(self.auto_dress_var.get()),
            "gender": self.gender_var.get(),
            "red_eye": bool(self.red_eye_var.get()),
            "auto_wb": bool(self.auto_wb_var.get()),
            "face_align": bool(self.face_align_var.get()),
            "enhance_on": bool(self.enhance_on_var.get()),
            "enhance": self.enhance_var.get(),
            "top_max": self.top_max_var.get(),
            "top_min": self.top_min_var.get(),
            "ratio": self.ratio_var.get(),
            "center": self.center_var.get(),
            "strict": bool(self.strict_var.get()),
            "format": self.format_var.get(),
            "skip_existing": bool(self.skip_existing_var.get()),
            "subdir_by_size": bool(self.subdir_var.get()),
            "gen_report": bool(self.report_var.get()),
            "grid_preview": bool(self.grid_preview_var.get()),
            "no_face_degrade": bool(self.no_face_var.get()),
            "max_workers": self.workers_var.get(),
            "parallel_on": bool(self.parallel_var.get()),
        }

    def _apply_settings(self, data):
        if not isinstance(data, dict):
            return
        # 配置文件兼容：单一头顶留白键 "top" 同时填到最大/最小距离
        if "top" in data and "top_max" not in data:
            data = dict(data, top_max=data["top"], top_min=data["top"])
        for key, var_name in (
            ("in_dir", "in_var"), ("out_dir", "out_var"),
            ("model", "model_var"), ("size", "size_var"),
            ("color", "color_var"), ("bg_mode", "bg_mode_var"),
            ("gender", "gender_var"), ("enhance", "enhance_var"),
            ("top_max", "top_max_var"), ("top_min", "top_min_var"),
            ("ratio", "ratio_var"),
            ("center", "center_var"), ("format", "format_var"),
            ("kb", "kb_var"), ("dpi", "dpi_var"),
            ("name_template", "name_tpl_var"),
            ("max_workers", "workers_var"),
        ):
            if key in data:
                var = getattr(self, var_name, None)
                if var is not None:
                    try:
                        var.set(data[key])
                    except Exception:
                        pass
        for key, var_name in (
            ("gradient_on", "gradient_on_var"),
            ("auto_dress", "auto_dress_var"),
            ("red_eye", "red_eye_var"),
            ("auto_wb", "auto_wb_var"),
            ("face_align", "face_align_var"),
            ("enhance_on", "enhance_on_var"),
            ("strict", "strict_var"),
            ("kb_on", "kb_on_var"),
            ("dpi_on", "dpi_on_var"),
            ("skip_existing", "skip_existing_var"),
            ("subdir_by_size", "subdir_var"),
            ("gen_report", "report_var"),
            ("grid_preview", "grid_preview_var"),
            ("no_face_degrade", "no_face_var"),
        ):
            if key in data:
                var = getattr(self, var_name, None)
                if var is not None:
                    try:
                        var.set(bool(data[key]))
                    except Exception:
                        pass
        # 联动开关：加载配置后同步下拉启用态
        for chk_attr, combo_attr in (
            ("gradient_on_var", "bg_mode_combo"),
            ("enhance_on_var", "enhance_combo"),
            ("dpi_on_var", "dpi_combo"),
            ("kb_on_var", "kb_combo"),
            ("parallel_var", "workers_combo"),
        ):
            try:
                getattr(self, combo_attr).configure(
                    state="normal" if getattr(self, chk_attr).get() else "disabled"
                )
            except Exception:
                pass

    def _save_config(self):
        try:
            os.makedirs(self._CONFIG_DIR, exist_ok=True)
        except Exception as e:
            messagebox.showerror("错误", f"无法创建配置目录：{e}")
            return
        path = filedialog.asksaveasfilename(
            title="保存配置", defaultextension=".json",
            initialdir=self._CONFIG_DIR,
            filetypes=[("JSON 配置", "*.json")],
            initialfile="batch-settings.json",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self._collect_settings(), fh, ensure_ascii=False, indent=2)
            self._log(f"配置已保存：{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("错误", f"保存配置失败：{e}")

    def _load_config(self):
        path = filedialog.askopenfilename(
            title="加载配置",
            initialdir=self._CONFIG_DIR,
            filetypes=[("JSON 配置", "*.json")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as e:
            messagebox.showerror("错误", f"读取配置失败：{e}")
            return
        self._apply_settings(data)
        self._log(f"配置已加载：{os.path.basename(path)}")

    # -------------------------------------------------- 缩略图网格
    def _show_output_grid(self, out_dir):
        try:
            from PIL import Image, ImageTk
        except Exception as e:
            self._log(f"缩略图网格不可用（PIL 导入失败：{e}）")
            return
        exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        try:
            names = []
            for root, _dirs, fnames in os.walk(out_dir):
                for n in fnames:
                    if os.path.splitext(n)[1].lower() in exts:
                        names.append(os.path.join(root, n))
        except Exception as e:
            self._log(f"缩略图网格读取输出目录失败：{e}")
            return
        if not names:
            return
        names.sort()
        paths = [os.path.join(out_dir, n) for n in names]
        THUMB_W, THUMB_H, PAD, COLS = 120, 150, 10, 5
        top = tk.Toplevel(self)
        top.title(f"输出预览 · {len(paths)} 张")
        top.transient(self)
        # 原生 tk.Canvas/Label 不继承 ttk 主题配色：浅色下画布白底与
        # ttk.Frame 深色垫层形成粗框，深色下 Label 默认 highlight 形成亮边。
        # 显式统一背景并关闭高亮边框，去掉缩略图四周的"阴影"。
        canvas = tk.Canvas(top, highlightthickness=0, borderwidth=0,
                           background=self._palette["bg"])
        vsb = ttk.Scrollbar(top, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        inner = ttk.Frame(canvas)
        inner.configure(width=COLS * (THUMB_W + 2 * PAD))
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>",
                   lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        def _on_wheel(event):
            step = int(-event.delta / 120) or (-1 if event.delta < 0 else 1)
            canvas.yview_scroll(step, "units")

        def _bind_wheel(widget):
            widget.bind("<MouseWheel>", _on_wheel)
            for child in widget.winfo_children():
                _bind_wheel(child)

        photos = []
        for i, path in enumerate(paths):
            try:
                with Image.open(path) as im:
                    im.thumbnail((THUMB_W, THUMB_H))
                    photo = ImageTk.PhotoImage(im, master=top)
            except Exception:
                continue
            r, c = divmod(i, COLS)
            cell = ttk.Frame(inner)
            cell.grid(row=r, column=c, padx=PAD, pady=PAD)
            lbl = tk.Label(cell, image=photo, cursor="hand2",
                           highlightthickness=0, borderwidth=0,
                           background=self._palette["bg"])
            lbl.pack()
            tk.Label(
                cell, text=os.path.basename(path),
                foreground=self._palette["muted"],
                background=self._palette["bg"],
                highlightthickness=0, borderwidth=0,
                font=("Microsoft YaHei UI", 8), wraplength=THUMB_W,
            ).pack()
            lbl.bind("<Button-1>",
                     lambda e, p=path: self._open_output_file(p))
            photos.append(photo)
        # PhotoImage 引用缓存：photos 若只是局部变量，函数返回即被 GC，
        # Tk 图像随之销毁，缩略图 Label 显示空白（文件名 Label 则正常）。
        # 绑定到 top，让引用与预览窗口同生命周期；窗口销毁时一并释放。
        top._photos = photos
        _bind_wheel(inner)
        canvas.bind("<MouseWheel>", _on_wheel)
        rows = (len(paths) + COLS - 1) // COLS
        ROW_H = THUMB_H + 2 * PAD + 26  # 缩略图 + 文件名行 + 上下间距
        MAX_WIN_H = 620
        content_h = rows * ROW_H + 60
        win_h = min(content_h, MAX_WIN_H, top.winfo_screenheight() - 100)
        top.geometry("{}x{}+{}+{}".format(
            COLS * (THUMB_W + 2 * PAD) + 30,
            win_h,
            max(0, (self.winfo_screenwidth() - COLS * (THUMB_W + 2 * PAD)) // 2),
            80,
        ))
        # 标题栏是 DWM 绘制的非客户区，ttk 样式改不到：Toplevel 不会自动
        # 继承主窗口的深色标题栏，须在映射后显式切换，否则深色模式下预览
        # 窗口顶部仍是一条白色横条（与主窗口深色标题栏不一致）。
        top.update_idletasks()
        apply_titlebar_theme(top, self._dark)
        top.protocol("WM_DELETE_WINDOW", top.destroy)

    def _open_output_file(self, path):
        try:
            os.startfile(path)
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片：{e}\n路径：{path}")


    # -------------------------------------------------- UI 轮询
    def _poll_queue(self):
        """后台消息泵：只由主线程执行。

        每轮把队列取空后重新挂 after(100)；窗口销毁（TclError）时停止。
        done 分支用 finally 收口：任何 return 都要走到末尾的 self.after(...)，
        否则轮询循环就此停掉，表现为「第一次点开始正常，第二次点开始
        进度条和日志都不动」。
        """
        self._poll_job = None
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self._log(msg[1])
                elif kind == "logfile":
                    # 文件名段用黑体加粗显示
                    self._log(msg[1], msg[2] if len(msg) > 2 else "")
                elif kind == "logblock":
                    # 单张图的日志整块到达（块内行不会交错），但并行下块按
                    # 「完成先后」到达，序号会跳（如 8→7→5）。先按 idx 攒着，
                    # 只把连续段刷出，界面上恢复 1,2,3… 的自然顺序。
                    self._pending_logblocks[int(msg[1])] = (msg[3], msg[4])
                    self._flush_logblocks()
                elif kind == "progress":
                    done, total = msg[1], msg[2]
                    self._total = int(total)
                    self.progress.config(maximum=max(1, total), value=done)
                elif kind == "fatal":
                    self._flush_logblocks(force=True)
                    self._log("！ " + str(msg[1]))
                    messagebox.showerror("错误", msg[1])
                    self._reset_btn()
                elif kind == "done":
                    # 收尾强制冲刷：取消/跳过的张没有 logblock，序号有缺口，
                    # 缺口后的块不会自动连续输出，须在此一次性按序倒出。
                    self._flush_logblocks(force=True)
                    ok, fail, out_dir = msg[1], msg[2], msg[3]
                    stopped = msg[4] if len(msg) > 4 else 0
                    if self._total:
                        # 取消时不要把进度条拉满 —— 满格等于谎报"全做完了"
                        done_val = self._total if not stopped else max(0, self._total - stopped)
                        self.progress.config(maximum=self._total, value=done_val)
                    self._log("=" * 50)
                    if stopped:
                        self._log(
                            f"已取消：成功 {ok} 个，失败 {fail} 个，跳过 {stopped} 个。"
                            f"输出目录：{out_dir}"
                        )
                    else:
                        self._log(f"处理完成：成功 {ok} 个，失败 {fail} 个。输出目录：{out_dir}")
                    if fail:
                        self._log("失败照片原图目录：" + os.path.join(out_dir, "处理失败"))
                    self._reset_btn()
                    if stopped:
                        return   # 取消不弹"是否打开路径"的完成提示，省得二次打扰
                    # 提示是否打开输出路径
                    if messagebox.askyesno(
                        "处理完成",
                        f"成功 {ok} 个，失败 {fail} 个。\n\n是否打开输出路径？\n{out_dir}",
                    ):
                        try:
                            os.startfile(out_dir)
                        except Exception as e:
                            messagebox.showerror("错误", f"无法打开输出路径：{e}")
                    # 输出预览网格
                    if self.grid_preview_var.get():
                        try:
                            self._show_output_grid(out_dir)
                        except Exception as e:
                            self._log(f"缩略图网格打开失败：{e}")
        except queue.Empty:
            pass
        except tk.TclError:
            # 窗口已销毁
            return
        finally:
            try:
                if not self._closing and self.winfo_exists():
                    self._poll_job = self.after(100, self._poll_queue)
            except tk.TclError:
                self._poll_job = None

    # ---- 单按钮三态：同一个控件原地换文案与回调，不重建、不挪位 ----
    def _btn_idle(self):
        self.action_btn.config(
            text="开始批量处理", command=self._start, state="normal"
        )

    def _btn_running(self):
        self.action_btn.config(text="取消", command=self._cancel, state="normal")

    def _btn_cancelling(self):
        # 已点过一次取消，禁用避免连点；后台把当前这张做完后 _reset_btn 复原
        self.action_btn.config(
            text="正在取消…", command=self._cancel, state="disabled"
        )

    # ---- 处理期间锁定全部参数控件（用户约定：只留「取消」可点） ----
    def _iter_lockable(self):
        """递归收集需要锁定的控件（排除动作按钮/日志框/进度条）。"""
        found = []

        def walk(widget):
            for child in widget.winfo_children():
                if child is self.action_btn:
                    continue
                cls = child.winfo_class()
                # 深色模式下 Entry 为原生 tk 控件（cls="Entry"），
                # 与 ttk 控件一并纳入锁定；勾选框为 ttk（"TCheckbutton"）。
                if cls in ("TButton", "TEntry", "TCombobox",
                           "TCheckbutton", "TRadiobutton",
                           "TSpinbox", "Entry"):
                    found.append(child)
                walk(child)

        walk(self)
        return found

    def _lock_controls(self):
        """开始处理后锁死所有参数控件，取消按钮（动作按钮）保持可用。"""
        if getattr(self, "_locked_states", None):
            return
        self._locked_states = {}
        for w in self._iter_lockable():
            try:
                state = str(w.cget("state"))
            except Exception:
                state = "normal"
            self._locked_states[str(w)] = (w, state)
            try:
                w.configure(state="disabled")
            except Exception:
                pass

    def _unlock_controls(self):
        """恢复处理前的控件状态（逐控件还原，保留原本就禁用的下拉框）。"""
        for w, state in getattr(self, "_locked_states", {}).values():
            try:
                w.configure(state=state)
            except Exception:
                pass
        self._locked_states = {}

    def _reset_btn(self):
        self.is_processing = False
        self.cancel_event.clear()
        try:
            self._btn_idle()
            self._unlock_controls()
        except tk.TclError:
            pass  # 窗口正在销毁，控件已不存在

    def _log(self, text: str, name: str = ""):
        """写一行普通日志（不加粗）；图片结果走 _log_block 的块首样式。"""
        self.log.config(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _log_block(self, fname: str, lines):
        """整块写一张图的日志：块前空一行、块首是图名，块内缩进对齐。

        多线程时每张图的日志按块到达，块内顺序即处理顺序，块首图名 + 缩进
        让每张照片的几行自成一段，几张图交替刷新也不会串行。
        """
        self.log.config(state="normal")
        self.log.insert("end", "\n")
        self.log.insert("end", "▍{}\n".format(fname), "block_head")
        for line in lines:
            text = str(line)
            # 成功/失败等结果行同样加 ▍ 块标，与块首图名同款前缀：多线程
            # 扫一眼就知道这一行结果属于哪张图；其它细节行缩进两格区分层级。
            if text.startswith("["):
                self.log.insert("end", "▍" + text + "\n")
            else:
                self.log.insert("end", "  " + text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _flush_logblocks(self, force: bool = False):
        """按 idx 连续段输出日志块；force=True 把剩余块全按序倒出。

        并行下块按「完成先后」到达，序号会跳（8→7→5…）。只输出从
        _next_log_idx 起的连续块，界面顺序恢复为 1,2,3…。缺口来自取消/
        跳过/失败的张，永远不会补齐，故批次收尾（done / fatal）必须
        force 冲刷，否则缺口后面的块会永久卡在缓冲里不显示。
        """
        if force:
            ready = sorted(self._pending_logblocks)
        else:
            ready = []
            while self._next_log_idx in self._pending_logblocks:
                ready.append(self._next_log_idx)
                self._next_log_idx += 1
        for idx in ready:
            fname, lines = self._pending_logblocks.pop(idx, (None, None))
            if fname is not None:
                self._log_block(fname, lines)

    def _clear_log(self):
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")
        # 新批次重置日志块缓冲，否则上一轮滞留的块会串到本轮显示
        self._pending_logblocks.clear()
        self._next_log_idx = 1
        self._log("开始新的批次…")

    def _on_close(self):
        if self.is_processing:
            if not messagebox.askyesno("确认", "正在处理中，确定要关闭窗口吗？"):
                return
        self._closing = True
        # 关窗即取消：否则后台线程会把剩下的图全跑完（白占 CPU，也写不出日志）
        try:
            self.cancel_event.set()
            self._scan_cancel.set()
        except Exception:
            pass
        if self._scan_job is not None:
            try:
                self.after_cancel(self._scan_job)
            except Exception:
                pass
            self._scan_job = None
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        self.destroy()


def main():
    _set_app_identity()
    app = BatchApp()
    app.mainloop()


if __name__ == "__main__":
    main()


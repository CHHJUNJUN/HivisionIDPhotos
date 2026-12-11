# -*- coding: utf-8 -*-
"""主题配置（启动器 / 批量工具 / Web 端三端共用）。

配置文件放在用户级目录，而不是工程目录：

    %LOCALAPPDATA%\\HivisionIDPhotos\\theme.json

重新解包或升级安装包不会覆盖用户已选的模式。

取值三选一：

    system  跟随系统（默认）
    dark    深色模式
    light   浅色模式

「跟随系统」在 Windows 上读注册表
HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize
的 AppsUseLightTheme（0 = 深色，1 = 浅色）。
"""
from __future__ import annotations

import json
import os

MODES = ("system", "dark", "light")
MODE_LABELS = {
    "system": "跟随系统",
    "dark": "深色模式",
    "light": "浅色模式",
}
DEFAULT_MODE = "system"


def config_path() -> str:
    """配置文件绝对路径（用户级目录）。"""
    local = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local"
    )
    return os.path.join(local, "HivisionIDPhotos", "theme.json")


def get_mode() -> str:
    """读取当前模式；文件缺失、损坏或取值非法时回落到「跟随系统」。"""
    try:
        with open(config_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        mode = str(data.get("mode", DEFAULT_MODE)).strip().lower()
        return mode if mode in MODES else DEFAULT_MODE
    except Exception:
        return DEFAULT_MODE


def set_mode(mode: str) -> str:
    """写入模式并返回规范化后的值。原子写，避免半截文件。"""
    mode = str(mode).strip().lower()
    if mode not in MODES:
        raise ValueError("未知主题模式：{}".format(mode))
    path = config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"mode": mode}, fh, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)
    return mode


def system_is_dark() -> bool:
    """Windows 系统应用主题是否为深色；读取失败按浅色处理。"""
    try:
        import winreg
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        )
        try:
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        finally:
            winreg.CloseKey(key)
        return int(value) == 0
    except Exception:
        return False


def is_dark(mode: str | None = None) -> bool:
    """按给定模式（缺省读配置）判断是否应使用深色配色。"""
    m = mode if mode is not None else get_mode()
    if m == "dark":
        return True
    if m == "light":
        return False
    return system_is_dark()


def resolved(mode: str | None = None) -> str:
    """返回生效的具体配色名：dark / light。

    服务端 /api/theme 与前端初始化都要这个值（"system" 只是模式，不是配色），
    不能删——审查报告曾把它当死代码，实际 app.py 以 resolved_theme 导入。
    """
    return "dark" if is_dark(mode) else "light"


# ---- Tk 配色 -------------------------------------------------------------
# 深色用 clam 主题：Windows 的 vista 主题用系统视觉样式绘制，背景色覆盖常被
# 忽略；clam 全部由 Tk 绘制，颜色可控。浅色维持 vista，保持原有外观与布局。

_DARK_PALETTE = {
    "bg": "#1e1e1e",
    "surface": "#252526",
    "surface_alt": "#2d2d30",
    "fg": "#d4d4d4",
    "muted": "#9d9d9d",
    "line": "#3e3e42",
    "field": "#2d2d30",
    # Web 端深色 --line-strong：输入框/下拉框边框用同一档中灰，避免 clam
    # 默认的近白色边框在深色底上过亮；底色仍保持 field #2d2d30。
    "field_line": "#4a4a4f",
    "accent": "#4a90d9",
    "accent_fg": "#ffffff",
    "tip_bg": "#2d2d30",
    "tip_fg": "#d4d4d4",
    "select_bg": "#094771",
    "select_fg": "#ffffff",
}

_LIGHT_PALETTE = {
    "bg": "#f0f0f0",
    "surface": "#ffffff",
    "surface_alt": "#fafafa",
    "fg": "#1f2937",
    "muted": "#666666",
    "line": "#d9dde5",
    "field": "#ffffff",
    "field_line": "#cfd4dc",  # Web 端浅色 --line-strong，当前 vista 内建样式不使用
    "accent": "#5b8db8",
    "accent_fg": "#ffffff",
    "tip_bg": "#FFFFE1",
    "tip_fg": "#1f2937",
    "select_bg": "#cde6f7",
    "select_fg": "#1f2937",
}


def palette(dark: bool) -> dict:
    """取配色字典（深色 / 浅色）。"""
    return dict(_DARK_PALETTE if dark else _LIGHT_PALETTE)


def _titlebar_hwnd(target) -> int:
    """取目标窗口的顶层 Win32 句柄；取不到返回 0。

    Tk 的 winfo_id() 是子窗口，DWM 属性必须作用于其子窗口的父句柄
    （否则 DwmSetWindowAttribute 返回 0x80070006 无效句柄）。pywebview
    的 Window.native 是 WinForms 窗体，其 Handle 即顶层句柄。
    """
    if not isinstance(target, int) and os.name != "nt":
        return 0
    try:
        native = getattr(target, "native", None)
        handle = getattr(native, "Handle", None) if native is not None else None
        if handle is not None:
            return int(handle.ToInt32())
    except Exception:
        pass
    try:
        winfo_id = getattr(target, "winfo_id", None)
        if callable(winfo_id):
            child = int(winfo_id())
            if child:
                import ctypes
                parent = int(ctypes.windll.user32.GetParent(child))
                return parent or child
    except Exception:
        pass
    return int(target) if isinstance(target, int) else 0


def apply_titlebar_theme(target, dark: bool) -> bool:
    """把原生标题栏切成深色 / 浅色，供三个窗口共用。

    标题栏由 DWM 绘制，ttk 样式改不到；用 DWMWA_USE_IMMERSIVE_DARK_MODE(20)
    切换系统标题栏配色。target 可传 Tk 窗口、pywebview Window 或顶层 hwnd。
    非 Windows、句柄未就绪或系统不支持时静默失败并返回 False，不影响主流程。

    必须在窗口映射（deiconify / shown）之后调用；窗口尚未创建原生句柄时
    DwmSetWindowAttribute 会返回无效句柄错误。
    """
    if os.name != "nt":
        return False
    hwnd = _titlebar_hwnd(target)
    if not hwnd:
        return False
    try:
        import ctypes
        from ctypes import byref, c_int

        value = c_int(1 if dark else 0)
        hr = ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, byref(value), 4)
        if hr != 0:
            return False
        # 标题栏已显示时需要强制重绘，否则部分 Windows 版本要等焦点变化才刷新
        ctypes.windll.user32.RedrawWindow(hwnd, None, None, 0x0085)
        return True
    except Exception:
        return False


def apply_tk_theme(root, dark: bool) -> dict:
    """给 Tk 根窗口应用配色，返回所用配色字典。

    只负责全局 ttk 样式与根窗口背景；原生 tk.Canvas / tk.Text / Tooltip 等
    由调用方按返回的 palette 自行配置。深色下 clam 的按钮比 vista 高约 6px，
    这里用 padding 补偿，保证像素级布局不因主题切换而错位。
    """
    from tkinter import ttk

    p = palette(dark)
    style = ttk.Style(root)
    try:
        style.theme_use("clam" if dark else "vista")
    except Exception:
        pass

    if dark:
        # padding 纵向 1px：clam 默认 5px 会把按钮撑到 33px（vista 为 27px）
        common = {"padding": (8, 1)}
        style.configure("TButton", **common, background=p["surface_alt"],
                        foreground=p["fg"], borderwidth=1,
                        relief="flat", focuscolor=p["surface_alt"])
        style.map("TButton",
                  background=[("active", "#3a3a3d"), ("disabled", p["surface"])],
                  foreground=[("disabled", "#6e6e6e")])
        style.configure("TEntry", fieldbackground=p["field"], foreground=p["fg"],
                        insertcolor=p["fg"], borderwidth=1,
                        bordercolor=p["field_line"], lightcolor=p["field_line"],
                        darkcolor=p["field_line"], focuscolor=p["field_line"])
        style.configure("TCombobox", fieldbackground=p["field"],
                        foreground=p["fg"], background=p["surface_alt"],
                        arrowcolor=p["fg"], borderwidth=1,
                        bordercolor=p["field_line"], lightcolor=p["field_line"],
                        darkcolor=p["field_line"], focuscolor=p["field_line"])
        style.map("TCombobox",
                  fieldbackground=[("readonly", p["field"]),
                                  ("focus", p["field"]),
                                  ("readonly focus", p["field"])],
                  background=[("active", p["surface_alt"]),
                              ("pressed", p["surface_alt"])],
                  foreground=[("readonly", p["fg"])])
        # 下拉弹层是 Tcl 创建的 Listbox，默认 option add *TCombobox*Listbox.background
        # white（combobox.tcl 第 99 行），ttk 样式管不到它。用 option 数据库覆盖，
        # 否则深色下打开下拉仍是白底列表，与界面割裂
        try:
            root.option_add("*TCombobox*Listbox.background", p["field"])
            root.option_add("*TCombobox*Listbox.foreground", p["fg"])
            root.option_add("*TCombobox*Listbox.selectBackground", p["select_bg"])
            root.option_add("*TCombobox*Listbox.selectForeground", p["select_fg"])
        except Exception:
            pass
        style.configure("TCheckbutton", background=p["bg"], foreground=p["fg"])
        style.map("TCheckbutton", background=[("active", p["bg"])])
        # 注：clam 的选中态把勾号画成叉，批量工具深色模式由
        # batch_gui._checkbutton 注册 PIL 自绘 image 指示器替代
        # （DarkCheck.TCheckbutton），此处保持基础配色即可。
        style.configure("TRadiobutton", background=p["bg"], foreground=p["fg"])
        style.map("TRadiobutton", background=[("active", p["bg"])])
        style.configure("TFrame", background=p["bg"])
        style.configure("TLabel", background=p["bg"], foreground=p["fg"])
        style.configure("TLabelframe", background=p["bg"], foreground=p["fg"])
        style.configure("TLabelframe.Label", background=p["bg"], foreground=p["fg"])
        # 滚动条：基础三色之外还要覆盖 active/pressed 状态。clam 主题下
        # 未映射的状态会用内建近白高亮，鼠标划过滑块/按箭头时突然变亮，
        # 与深色界面割裂（输出预览窗口的滚动条同样受益于此全局样式）。
        for _sb in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
            style.configure(_sb, background=p["surface_alt"],
                            troughcolor=p["bg"], arrowcolor=p["fg"],
                            bordercolor=p["line"], lightcolor=p["line"],
                            darkcolor=p["line"])
            style.map(_sb,
                      background=[("active", p["field_line"]),
                                  ("pressed", p["accent"])],
                      arrowcolor=[("active", p["fg"]),
                                  ("pressed", p["fg"])])
        style.configure("TProgressbar", background=p["accent"],
                        troughcolor=p["surface_alt"])
    # 浅色不需要额外配置：theme_use("vista") 会自动恢复该主题的内建样式
    # （含 padding），与改造前完全一致。手动 configure(...) = "" 反而会
    # 把 padding 清空，把按钮压成 10px，务必不要这样做。

    try:
        root.configure(bg=p["bg"])
    except Exception:
        pass
    return p

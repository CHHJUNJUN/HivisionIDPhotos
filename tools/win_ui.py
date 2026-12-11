# -*- coding: utf-8 -*-
"""Windows 窗口层公共helper：工作区测算、多尺寸窗口图标。

apps\\launcher.py、apps\\batch_gui.py、apps\\silent_web.py 共用这一份 Win32
实现（工作区测算、多尺寸窗口图标），这里是单一实现，三端按需调用：

    from tools.win_ui import work_area, set_window_icon
    work_area()                              # (left, top, width, height)
    set_window_icon(tk_window, icon_path)    # iconbitmap + WM_SETICON 多尺寸

全部函数在非 Windows 或缺少 ctypes 时静默降级，不抛异常。
"""

from __future__ import annotations

import os

__all__ = ["work_area", "send_wm_seticon", "set_window_icon"]


def work_area() -> tuple:
    """返回屏幕可用工作区 (left, top, width, height)，已排除任务栏。

    tkinter / pywebview 使用逻辑像素；进程具备 DPI 感知且系统缩放不为
    100% 时，Win32 返回物理像素，需按系统 DPI 换算回逻辑像素。
    """
    try:
        import ctypes

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long),
            ]

        rect = _RECT()
        user32 = ctypes.windll.user32
        if not user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
            raise OSError("SPI_GETWORKAREA failed")
        try:
            dpi = user32.GetDpiForSystem()
        except Exception:
            hdc = user32.GetDC(0)
            try:
                dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
            finally:
                user32.ReleaseDC(0, hdc)
        aware = 0
        try:
            ctx = user32.GetThreadDpiAwarenessContext()
            aware = user32.GetAwarenessFromDpiAwarenessContext(ctx)
        except Exception:
            pass
        scale = (dpi or 96) / 96.0 if aware >= 1 else 1.0
        return (
            int(rect.left / scale), int(rect.top / scale),
            int((rect.right - rect.left) / scale),
            int((rect.bottom - rect.top) / scale),
        )
    except Exception:
        try:
            import ctypes
            u = ctypes.windll.user32
            return (0, 0, u.GetSystemMetrics(0), u.GetSystemMetrics(1))
        except Exception:
            return (0, 0, 1920, 1080)


def send_wm_seticon(window, icon_path: str) -> None:
    """给顶层窗口塞多尺寸图标（ICON_SMALL=16/32，ICON_BIG=48/256）。

    只调 iconbitmap 时 Tk 走 LoadImage 的默认尺寸，多尺寸 .ico 里它拿的是
    最小几张，任务栏按 32~48px 显示时就等于放大，看着发虚；这里按尺寸
    逐档 LoadImageW 再 WM_SETICON，任务栏/Alt-Tab 直接用对应的清晰帧。
    """
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                    wintypes.WPARAM, wintypes.LPARAM]
    user32.SendMessageW.restype = wintypes.LPARAM
    user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR,
                                  wintypes.UINT, ctypes.c_int, ctypes.c_int,
                                  wintypes.UINT]
    user32.LoadImageW.restype = wintypes.HANDLE
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND

    IMAGE_ICON = 1
    LR_LOADFROMFILE = 0x0010
    WM_SETICON = 0x0080
    ICON_SMALL = 0
    ICON_BIG = 1
    GA_ROOT = 2

    hwnd = user32.GetAncestor(int(window.winfo_id()), GA_ROOT)
    if not hwnd:
        hwnd = int(window.winfo_id())

    for size, which in ((16, ICON_SMALL), (32, ICON_SMALL),
                        (48, ICON_BIG), (256, ICON_BIG)):
        handle = user32.LoadImageW(None, icon_path, IMAGE_ICON,
                                   size, size, LR_LOADFROMFILE)
        if handle:
            user32.SendMessageW(hwnd, WM_SETICON, which, handle)


def set_window_icon(window, icon_path: str) -> None:
    """先 iconbitmap 打底，再补 WM_SETICON；窗口可见后再补一发。

    文件缺失或 Tk 不支持时静默跳过（图标只是外观，不能影响启动）。
    """
    if not icon_path or not os.path.isfile(icon_path):
        return
    try:
        window.iconbitmap(default=icon_path)
    except Exception:
        try:
            window.iconbitmap(icon_path)
        except Exception:
            pass
    try:
        window.update_idletasks()
        send_wm_seticon(window, icon_path)
    except Exception:
        pass
    # 窗口在 withdraw 状态下创建，显示后 Tk 可能按 class icon 重设一次，
    # 所以真正可见之后再补一发（幂等，失败静默）
    try:
        window.after(400, lambda: send_wm_seticon(window, icon_path))
    except Exception:
        pass

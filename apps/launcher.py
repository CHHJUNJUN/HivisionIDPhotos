#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""launcher.py — 证件照工具 启动选择器（唯一入口）

界面只有两个按钮：
    批量处理      → 打开「批量证件照制作」窗口（选文件夹、整批跑）
    个别处理      → 打开「静默/Web」单张处理界面（上传一张、在线调整）

两个工具的真实实现留在包内，本启动器只负责选择 + 拉起，不参与任何图像处理：
    apps\batch_gui.py    批量处理（tkinter 独立窗口）
    apps\silent_web.py   个别处理（起 uvicorn + 桌面窗口 pywebview）

因此以后再改两个工具的逻辑，直接改 apps 下的 .py 即可，**不用重新打包 exe**。

拉起后启动器立即关闭（不占任务栏、不驻留后台）；工具进程用 DETACHED_PROCESS + CREATE_NO_WINDOW
脱离父进程，关闭启动器不会把它带走。
"""
import ctypes
import os
import subprocess
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk

IS_WIN = sys.platform == "win32"


def _base_dir() -> str:
    """工程根目录（exe 与 python/、apps/、web/ 所在的那一层）。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


BASE = _base_dir()
if IS_WIN:
    PYW = os.path.join(BASE, "python", "pythonw.exe")
else:
    PYW = sys.executable
ICON_PATH = os.path.join(BASE, "web", "hivision-logo.ico")

# 主题配置模块在 tools/ 下（工程根目录），脚本方式运行时需显式加入搜索路径
if BASE not in sys.path:
    sys.path.insert(0, BASE)
from tools.theme_config import (  # noqa: E402
    MODES, MODE_LABELS, get_mode, set_mode as save_theme_mode,
    is_dark, apply_tk_theme, apply_titlebar_theme,
)
from tools import win_ui  # noqa: E402  (工作区测算 / 多尺寸窗口图标)

_LABEL_TO_MODE = {label: mode for mode, label in MODE_LABELS.items()}

DETACHED = 0x00000008          # DETACHED_PROCESS：子进程不随启动器退出
CREATE_NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW：不创建控制台，杜绝一闪而过的黑窗
                               # 注意：这里不能再用 STARTUPINFO/SW_HIDE——GUI 子进程会把
                               # 首次 ShowWindow 的显示方式也继承过去，工具窗口会被藏起来

TITLE = "证件照工具"
FONT_UI = "Microsoft YaHei UI"

# 两个入口：按钮主标题 / 副标题（一行说明）/ 脚本相对路径
ENTRIES = [
    ("批量处理", "一次选整个文件夹，整批出图，进度在窗口里看",
     r"apps\batch_gui.py"),
    ("个别处理", "打开证件照细节处理界面，单张上传、逐项调整后再保存",
     r"apps\silent_web.py"),
]


# 调试日志放用户级目录（与 theme.json 同一层）：工程根目录永不生成 log 文件，
# ZZB_LOG=1 排查时也不会污染包内目录
if IS_WIN:
    _log_root = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local")
else:
    _log_root = os.path.join(os.path.expanduser("~"), ".local", "share")
LOG_PATH = os.path.join(_log_root, "ZZBSystem", "HivisionIDPhotos", "launcher.log")


def _debug_on() -> bool:
    """默认不落盘；需要排查时设环境变量 ZZB_LOG=1 才会写 launcher.log。"""
    return os.environ.get("ZZB_LOG", "").strip() == "1"


def _log(msg: str) -> None:
    """仅在调试开关打开时记录到用户级目录，工程根目录永不生成日志文件。"""
    if not _debug_on():
        return
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except Exception:
        pass


def _child_env() -> dict:
    """给子进程一份干净的环境：去掉打包器注入的变量与临时目录 PATH。"""
    env = os.environ.copy()
    mei = env.get("_MEIPASS")
    for key in list(env):
        if key.startswith("_PYI") or key.startswith("_MEI") or key in (
                "PYTHONHOME", "PYTHONPATH",
                # 打包器会把 Tcl/Tk 数据目录指到自己临时目录，子进程必须用自己的
                "TCL_LIBRARY", "TK_LIBRARY"):
            env.pop(key, None)
    if mei and env.get("PATH"):
        keep = [p for p in env["PATH"].split(os.pathsep)
                if p and os.path.normcase(p) != os.path.normcase(mei)]
        env["PATH"] = os.pathsep.join(keep)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def launch(script: str, interactive: bool = True) -> int:
    """用包内 pythonw 拉起指定脚本；成功返回子进程 pid，失败返回 0。"""
    target = os.path.join(BASE, script)
    if not os.path.isfile(PYW):
        _log("FAIL missing interpreter: " + PYW)
        if interactive:
            messagebox.showerror(TITLE, "找不到包内解释器：\n" + PYW)
        return 0
    if not os.path.isfile(target):
        _log("FAIL missing script: " + target)
        if interactive:
            messagebox.showerror(TITLE, "找不到程序文件：\n" + target)
        return 0
    _log("launch %s" % target)
    try:
        if _debug_on():
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            fh = open(LOG_PATH, "a", encoding="utf-8", errors="replace")
        else:
            fh = subprocess.DEVNULL
    except Exception:
        fh = subprocess.DEVNULL
    try:
        popen_kwargs = dict(
            cwd=BASE,
            env=_child_env(),
            close_fds=True,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=fh,
        )
        if IS_WIN:
            popen_kwargs["creationflags"] = DETACHED | CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen([PYW, target], **popen_kwargs)
        _log("spawned pid=%s" % proc.pid)
    except OSError as exc:
        _log("FAIL Popen: %r" % (exc,))
        if interactive:
            messagebox.showerror(TITLE, "启动失败：\n" + str(exc))
        return 0
    finally:
        if fh is not subprocess.DEVNULL:
            try:
                fh.close()
            except Exception:
                pass
    return proc.pid


# ---- 让子工具窗口回到前台（仅 Windows；非 Windows 不加载 Win32） -----------
if IS_WIN:
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    SW_RESTORE = 9
    HWND_TOPMOST = -1
    HWND_NOTOPMOST = -2
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    SWP_NOACTIVATE = 0x0010
    SWP_SHOWWINDOW = 0x0040

    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND,
                                                 ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    _user32.AttachThreadInput.restype = wintypes.BOOL
    _user32.SetFocus.argtypes = [wintypes.HWND]
    _user32.SetActiveWindow.argtypes = [wintypes.HWND]
    _user32.BringWindowToTop.argtypes = [wintypes.HWND]
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     wintypes.UINT]
    _kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    _user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                   wintypes.WPARAM, wintypes.LPARAM]
    _user32.SendMessageW.restype = wintypes.LPARAM
    _user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR,
                                   wintypes.UINT, ctypes.c_int, ctypes.c_int,
                                   wintypes.UINT]
    _user32.LoadImageW.restype = wintypes.HANDLE
    _user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetAncestor.restype = wintypes.HWND

    _WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
else:
    _user32 = None
    _kernel32 = None
    _WNDENUMPROC = None


def _window_thread(hwnd: int) -> int:
    pid = wintypes.DWORD()
    return _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))


def _set_window_icon(window) -> None:
    """先 iconbitmap 打底，再补 WM_SETICON；窗口可见后再补一发。"""
    win_ui.set_window_icon(window, ICON_PATH)


def _titled_windows(pid: int) -> list:
    """列出某进程下所有「可见且带标题」的顶层窗口。"""
    hits = []

    def _cb(hwnd, _lparam):
        owner = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and _user32.IsWindowVisible(hwnd):
            if _user32.GetWindowTextLengthW(hwnd) > 0:
                hits.append(int(hwnd))
        return True

    _user32.EnumWindows(_WNDENUMPROC(_cb), 0)
    return hits


def _alt_nudge() -> None:
    """模拟一次 Alt 键抬起：解除 Windows 的前台锁，让下一次 SetForegroundWindow 生效。"""
    VK_MENU = 0x12
    KEYEVENTF_KEYUP = 0x0002
    _user32.keybd_event(VK_MENU, 0, 0, 0)
    _user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)


def _force_foreground(hwnd: int, nudge: bool = False) -> bool:
    """把窗口顶到最前并抢焦点。

    单靠 SetForegroundWindow 会被前台锁挡掉（调用方不是前台进程时无效），
    所以先把本线程与「当前前台线程 + 目标窗口线程」的输入队列临时并用，
    再 SetForegroundWindow / SetFocus，完成后解除并用；
    仍不成功时用 _alt_nudge 解除前台锁再试一次。
    """
    cur = _kernel32.GetCurrentThreadId()
    fg = _user32.GetForegroundWindow()
    fg_tid = _window_thread(fg) if fg else 0
    tgt_tid = _window_thread(hwnd)

    attached = []
    ok = False       # 提前初始化：try 里任一步抛异常时，下面的 _log/return 也不会 NameError
    for tid in (fg_tid, tgt_tid):
        if tid and tid != cur:
            if _user32.AttachThreadInput(cur, tid, True):
                attached.append(tid)
    try:
        _user32.ShowWindow(hwnd, SW_RESTORE)
        _user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW)
        _user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0,
                             SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)
        _user32.SetActiveWindow(hwnd)
        _user32.SetFocus(hwnd)
        ok = _user32.GetForegroundWindow() == hwnd
        if not ok and nudge:
            _alt_nudge()
            _user32.SetForegroundWindow(hwnd)
            _user32.SetFocus(hwnd)
            ok = _user32.GetForegroundWindow() == hwnd
    finally:
        for tid in attached:
            _user32.AttachThreadInput(cur, tid, False)

    _log("focus hwnd=%s ok=%s nudge=%s (fg_thread=%s tgt_thread=%s attached=%s)"
         % (hwnd, ok, nudge, fg_tid, tgt_tid, attached))
    return ok


def _wait_foreground(pid: int, root: tk.Tk, timeout: float = 40.0) -> None:
    """轮询子进程窗口：一出现就拉到前台，然后关掉启动器。

    子工具启动慢（个别处理要等 uvicorn + 内嵌浏览器）也不会漏掉。
    非 Windows 无 Win32 前台抢占，启动器延迟短暂关闭即可。
    """
    if not IS_WIN:
        root.after(400, root.destroy)
        return
    state = {"ticks": 0, "tries": 0}

    def tick():
        try:
            step()
        except Exception as exc:          # 任何异常都不能让启动器卡住不关
            _log("ERR focus tick: %r" % (exc,))
            root.destroy()

    def step():
        hits = _titled_windows(pid)
        if hits:
            # 先把自己藏起来，避免销毁窗口时把前台焦点一起带走
            if root.state() != "withdrawn":
                root.withdraw()
                root.after(200, tick)
                return
            if _force_foreground(hits[0], nudge=state["tries"] >= 1) or state["tries"] >= 4:
                root.after(500, root.destroy)
                return
            state["tries"] += 1
            root.after(500, tick)
            return
        state["ticks"] += 1
        if state["ticks"] * 0.25 >= timeout:
            _log("timeout waiting window of pid=%s" % pid)
            root.destroy()
            return
        root.after(250, tick)

    tick()


def center(window: tk.Tk, width: int, height: int) -> None:
    """把窗口摆到屏幕工作区正中（逻辑像素，已考虑任务栏）。"""
    window.update_idletasks()
    sw = window.winfo_screenwidth()
    sh = window.winfo_screenheight()
    x = max((sw - width) // 2, 0)
    y = max((sh - height) // 3, 0)
    window.geometry("%dx%d+%d+%d" % (width, height, x, y))


def main() -> int:
    # 自测开关：ZZB_AUTOLAUNCH=batch / single，不弹界面直接拉起对应工具
    auto = os.environ.get("ZZB_AUTOLAUNCH", "").strip().lower()
    if auto in ("batch", "single"):
        script = ENTRIES[0][2] if auto == "batch" else ENTRIES[1][2]
        return 0 if launch(script, interactive=False) else 1
    root = tk.Tk()
    # 先隐藏再设图标/尺寸：Windows 下 iconbitmap + update_idletasks 会提前把窗口
    # 按默认位置（屏幕左上角）映射出来，等居中生效后再跳走，看着就是左上角闪一下。
    root.withdraw()
    root.title(TITLE)
    _set_window_icon(root)
    # 高度收紧：Esc 提示行移除后底部空白由内容自然决定（222px 上下留白平衡）
    W, H = 420, 222
    root.resizable(False, False)
    center(root, W, H)

    style = ttk.Style(root)

    # 主题：默认跟随系统；切换后写用户级配置，两个子工具下次启动自动生效
    theme_state = {"palette": None}

    def _apply_theme(mode: str):
        dark = is_dark(mode)
        p = apply_tk_theme(root, dark)
        theme_state["palette"] = p
        # 标题栏由 DWM 绘制，需在主题切换时一并更新（窗口映射后才生效）
        apply_titlebar_theme(root, dark)
        # 自定义样式在 theme_use 切换后会被重置，必须在 apply 之后重配
        style.configure("Ent.TButton", font=(FONT_UI, 12), padding=(10, 8))
        style.configure("EntSub.TLabel", font=(FONT_UI, 9),
                        foreground=p["muted"])

    _apply_theme(get_mode())

    # 按钮下移后底部留白相应收紧（padding 8→10，缓冲下移后的下沉感）
    body = ttk.Frame(root, padding=(18, 14, 18, 10))
    body.pack(fill="both", expand=True)
    buttons = []

    # 标题行右侧放主题切换（截图红框位置）：三个选项，默认跟随系统
    # 标题行下方留白适度加大（8→12），两个工具按钮整体往下移一点
    header = ttk.Frame(body)
    header.pack(fill="x", pady=(0, 12))
    ttk.Label(header, text="请选择要打开的工具",
              font=(FONT_UI, 11, "bold")).pack(side="left")
    theme_combo = ttk.Combobox(
        header,
        values=[MODE_LABELS[m] for m in MODES],
        state="readonly", width=10, font=(FONT_UI, 9),
    )
    theme_combo.set(MODE_LABELS[get_mode()])
    theme_combo.pack(side="right")

    def _on_theme_change(_event=None):
        mode = _LABEL_TO_MODE.get(theme_combo.get(), "system")
        save_theme_mode(mode)
        _apply_theme(mode)

    theme_combo.bind("<<ComboboxSelected>>", _on_theme_change)

    def make_row(index: int) -> None:
        name, desc, script = ENTRIES[index]
        card = ttk.Frame(body)
        card.pack(fill="x", pady=(0, 10))

        def go(_e=None, s=script):
            pid = launch(s)
            if not pid:
                return
            for other in buttons:
                other.state(["disabled"])
            root.title(TITLE + " — 正在打开…")
            _wait_foreground(pid, root)

        btn = ttk.Button(card, text=name, style="Ent.TButton", command=go)
        buttons.append(btn)
        btn.pack(fill="x")
        ttk.Label(card, text=desc, style="EntSub.TLabel", wraplength=370).pack(
            anchor="w", pady=(3, 0))
        btn.bind("<Return>", go)

    for i in range(len(ENTRIES)):
        make_row(i)

    # Esc 关闭本窗口（只绑在 root 上，按一次触发一次）
    root.bind("<Escape>", lambda _e: root.destroy())

    # Esc 提示文案不占版面（快捷键照旧可用），底部不留空行

    # 布局完成、位置已居中后才显示，避免未定位的窗口在左上角闪一下
    root.update_idletasks()
    root.deiconify()
    # 初始 _apply_theme 在窗口 withdraw 状态下调用，标题栏句柄尚未就绪，
    # 这里映射后补一次，保证首次显示就是深色/浅色标题栏。
    apply_titlebar_theme(root, is_dark())

    # 自测开关：ZZB_AUTOCLICK=batch / single，界面起来后自动点对应按钮
    click = os.environ.get("ZZB_AUTOCLICK", "").strip().lower()
    if click in ("batch", "single"):
        root.after(400, buttons[0 if click == "batch" else 1].invoke)

    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

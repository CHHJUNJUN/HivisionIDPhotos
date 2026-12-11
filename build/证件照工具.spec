# -*- mode: python ; coding: utf-8 -*-
import os

# 路径全部按规格文件所在目录推算，不写死盘符：工程整体搬到任何位置、
# 换任何机器都能直接打包。
_SPEC_DIR = os.path.abspath(globals().get("SPECPATH") or os.getcwd())
_ROOT = os.path.dirname(_SPEC_DIR)                       # 工程根目录
_ENTRY = os.path.join(_ROOT, "apps", "launcher.py")
_ICON = os.path.join(_ROOT, "web", "hivision-logo.ico")


a = Analysis(
    [_ENTRY],
    pathex=[_ROOT],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='证件照工具',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[_ICON],
)

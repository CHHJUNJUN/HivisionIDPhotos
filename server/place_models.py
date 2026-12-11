#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
HivisionIDPhotos — 手动下载模型的自动归位 / 完整性检查工具

用法
----
    # 归位（默认扫描工程目录下的 _models_download）
    python place_models.py

    # 直接指定下载目录（填本机实际路径，如浏览器的下载文件夹）
    python place_models.py --source "<下载目录>"

    # 只检查完整性，不复制
    python place_models.py --check

设计
----
* 不依赖 zip 包名或内部目录层级，只按「目标文件名」识别。
* zip 内文件**流式直接写入目标路径**，不解压到临时目录——
  单个权重可达 GB 级，解压再复制会白白占用等量磁盘与时间。
* 先用 namelist 预筛选：包内没有目标文件名的 zip（例如项目源码包）直接跳过。
* 只读取源目录，绝不移动、重命名或删除用户下载的原文件。
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# 本文件位于 <工程根>\server，模型目录在工程根的 creator\models 下
BASE = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = BASE / "_models_download"
# 单层目录：模型直接位于本包的 creator/models 下
MODELS_ROOT = BASE / "creator" / "models"

# 目标文件名 -> 目标子目录
TARGETS: Dict[str, str] = {
    "ppmattingv2-stdc1-human_512.onnx": "ppMattingV2",
    "hivision_modnet.onnx": "hivisionModnet",
    "modnet_photographic_portrait_matting.onnx": "modnetPhotographic",
    "rmbg-1.4.onnx": "rmbg",
    "face_detection_yunet_2026may.onnx": "yunet",
    "selfie_multiclass.onnx": "selfieMulticlass",
    "retinaface-resnet50.onnx": "retinaface",
    "silueta.onnx": "silueta",
    "real_esrgan_general_x4v3.onnx": "realEsrgan",
    "real_esrgan_general_x4v3.data": "realEsrgan",
    "birefnet-v1-lite.onnx": "birefnet",
}


@dataclass(frozen=True)
class Source:
    """一个待归位文件的来源描述。

    Attributes:
        kind: "file" 表示散文件，"zip" 表示压缩包内条目。
        path: 散文件路径或 zip 文件路径。
        member: zip 内条目名，kind="file" 时为 None。
        size: 未压缩字节数，用于跳过已存在文件和写后校验。
    """

    kind: str
    path: Path
    member: Optional[str]
    size: int


def collect(source_dir: Path) -> Dict[str, Source]:
    """扫描源目录下的散文件与 zip，返回 {目标文件名: Source}。

    Args:
        source_dir: 下载文件所在目录，只读。

    Returns:
        目标文件名到来源的映射；同名文件以先发现者为准。
    """
    found: Dict[str, Source] = {}
    if not source_dir.is_dir():
        print(f"[warn] 源目录不存在: {source_dir}")
        return found

    for path in source_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() != ".zip" and path.name in TARGETS and path.name not in found:
            found[path.name] = Source("file", path, None, path.stat().st_size)

    for archive in sorted(source_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(archive) as zf:
                members = [i for i in zf.infolist() if not i.is_dir()]
                # 预筛选：包内没有任何目标文件就直接跳过（例如项目源码包）
                candidates = [i for i in members if Path(i.filename).name in TARGETS]
                if not candidates:
                    continue
                unsafe = [i for i in candidates
                          if i.filename.startswith("/") or ".." in i.filename.split("/")]
                if unsafe:
                    print(f"[warn] {archive.name} 含不安全路径条目，已跳过")
                    continue
                for info in candidates:
                    name = Path(info.filename).name
                    if name not in found:
                        found[name] = Source("zip", archive, info.filename, info.file_size)
        except (zipfile.BadZipFile, OSError) as exc:
            print(f"[warn] 无法读取 {archive.name}: {exc}")
    return found


def place(name: str, src: Source, dest: Path) -> str:
    """把一个来源文件写入目标路径。

    Args:
        name: 目标文件名。
        src: 来源描述。
        dest: 目标绝对路径。

    Returns:
        "skip" / "copy" / "extract"，供日志输出。

    Raises:
        OSError: 写入失败或写后大小校验不一致。
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == src.size:
        return "skip"

    if src.kind == "file":
        shutil.copy2(src.path, dest)
        action = "copy"
    else:
        # 流式提取，避免 GB 级临时文件
        with zipfile.ZipFile(src.path) as zf, zf.open(src.member) as reader, open(dest, "wb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
        action = "extract"

    if dest.stat().st_size != src.size:
        raise OSError(f"{name} 写入后大小不符: {dest.stat().st_size} != {src.size}")
    return action


def report() -> None:
    """打印每个目标模型的就位状态与大小。"""
    print("\n===== 模型完整性报告 =====")
    ok = 0
    for name, folder in TARGETS.items():
        target = MODELS_ROOT / folder / name
        if target.is_file():
            size = round(target.stat().st_size / 1024 / 1024, 1)
            print(f"  [OK]      {folder:20s} {name:45s} {size} MB")
            ok += 1
        else:
            print(f"  [MISSING] {folder:20s} {name}")
    print(f"\n已就位 {ok}/{len(TARGETS)} 个文件。")
    missing_groups = sorted(
        {folder for name, folder in TARGETS.items()
         if not (MODELS_ROOT / folder / name).is_file()}
    )
    if missing_groups:
        print("仍缺模型的目录:", ", ".join(missing_groups))
        print("对应下载链接见 MODELS.md 第二节。")
    else:
        print("全部模型已就位。")


def main() -> int:
    """入口。

    Returns:
        进程退出码，0 表示成功。
    """
    parser = argparse.ArgumentParser(description="HivisionIDPhotos 模型归位工具")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE),
                        help="下载文件所在目录（默认 _models_download）")
    parser.add_argument("--check", action="store_true", help="只检查完整性，不复制")
    args = parser.parse_args()
    source_dir = Path(args.source).resolve()

    if not args.check:
        found = collect(source_dir)
        print(f"在 {source_dir} 中发现 {len(found)} 个目标文件")
        for name, src in sorted(found.items()):
            dest = MODELS_ROOT / TARGETS[name] / name
            action = place(name, src, dest)
            print(f"  [{action:7s}] {name} -> {TARGETS[name]}/  ({src.size/1024/1024:.1f} MB)")
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())

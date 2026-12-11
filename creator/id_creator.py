#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
@File: id_creator.py
@IDE: pycharm
@Description:
    创建证件照
"""
import numpy as np
from typing import Optional, Tuple
from .photo import photo_utils as U
from .context import Context, ContextHandler, Params, Result
from .matting.human_matting import extract_human_ppmattingv2
from .face.face_detector import detect_face_yunet
from .face.face_alignment import align_face
from tools.beauty.handler import beauty_face
from .photo.photo_adjuster import adjust_photo
from .photo.strict_adjuster import strict_adjust_photo
from . import unify_config as CFG
import cv2
import time

# 肩部不对称检测带：只统计下半幅 y>72% 的左右前景占比。
# 取 72% 可避开头发/颈部：头身对称的构图会把「一侧肩膀被吃掉」稀释掉。
# 该常量同时供补肩与对称重抠使用。
DETECT_BAND = float(getattr(CFG, "SHOULDER_DETECT_BAND", 0.72))


class IDCreator:
    """
    证件照创建类，包含完整的证件照流程
    """

    def __init__(self):
        # 回调时机
        self.before_all: ContextHandler = None
        """
        在所有处理之前，此时图像已经被 resize 到最大边长为 2000
        """
        self.after_matting: ContextHandler = None
        """
        在抠图之后，ctx.matting_image 被赋值
        """
        self.after_detect: ContextHandler = None
        """
        在人脸检测之后，ctx.face 被赋值，如果为仅换底，则不会执行此回调
        """
        self.after_all: ContextHandler = None
        """
        在所有处理之后，此时 ctx.result 被赋值
        """
        # 处理者
        self.matting_handler: ContextHandler = extract_human_ppmattingv2
        self.detection_handler: ContextHandler = detect_face_yunet
        self.beauty_handler: ContextHandler = beauty_face
        # 上下文
        self.ctx = None

    @staticmethod
    def _matting_stats(img) -> tuple:
        """返回 (前景占比, 服装带半透明占比)。

        服装带取画面下部 56%~97%（下巴以下到画布底），"半透明"定义为
        20 < alpha < 225。这个比值高说明抠图在这一带没判准：合成到新底色
        时背景色会顺着半透明像素透上来，成品就是「衣服掉色」。
        """
        a = img[:, :, 3].astype(np.float32)
        fg = float((a > 127).mean())
        h = a.shape[0]
        band = a[int(h * 0.56):int(h * 0.97)]
        vis = band >= 20
        soft = float(((band > 20) & (band < 225)).sum() / max(int(vis.sum()), 1))
        return fg, soft

    def _remat_with(self, ctx: Context, name: str) -> bool:
        """用指定模型重抠一次，成功返回 True（不校验质量）。"""
        from .matting import human_matting as HM

        table = {
            "rmbg": "extract_human_rmbg",
            "birefnet": "extract_human_birefnet_lite",
            "ppMattingV2": "extract_human_ppmattingv2",
            "silueta": "extract_human_silueta",
            "modnetPhotographic": "extract_human_modnet_photographic_portrait_matting",
        }
        attr = table.get(name)
        if not attr or not hasattr(HM, attr):
            return False
        handler = getattr(HM, attr)
        if self.matting_handler is handler:
            return False  # 本来就用它跑的，重抠也一样
        # 同一张图里 birefnet 只许试一次（加载+推理 15~20s/次）：
        # 门禁和对称重抠两个分支共用这张「已试过」凭证。
        if name == "birefnet":
            if getattr(ctx, "birefnet_tried", False):
                return False
            ctx.birefnet_tried = True
        try:
            # processing_image 已被上一个 handler 改写成 BGRA，必须回到原始 BGR。
            # 基准要与首次一致：上层传了原片（matting_source_image）就用原片，
            # 否则门禁重抠一次就把「增强图会把底噪幻化成结构、扭曲轮廓」的
            # 问题原样带回来，前面 1.05 的原片 mask 白做。
            base = getattr(ctx, "matting_source_image", None)
            if base is None:
                base = ctx.origin_image
            bak_proc = ctx.processing_image
            ctx.processing_image = base.copy()
            ctx.matting_source_bgr = np.ascontiguousarray(base[:, :, :3])
            handler(ctx)
            # 新 mask 必须重跑 1.04~1.06 清理，否则被清掉的灰云/珠串/细刺复活
            self._clean_matting(ctx)
            return True
        except Exception:  # noqa: BLE001
            # 重抠失败：恢复 processing_image，避免下游美颜/检测拿到
            # 3 通道 BGR 而 matting_image 还是 4 通道 BGRA 的不一致状态
            ctx.processing_image = bak_proc
            return False

    @staticmethod
    def _matting_source_bgr(ctx: Context):
        """抠图所依据的原始 BGR（透明区还没被清零），供发缘清理估背景色。

        clean_hair_edge 需要「每行的真实背景色」；而 matting_image 里 alpha<8
        的像素 RGB 已被清零，从那里估出来的背景色恒为纯黑，颜色判定就退化成
        「比局部前景暗就删」—— 深色头发落在边界带内会被整片挖掉，成品在
        取值优先级：matting_source_bgr（本次抠图实际输入）> matting_source_image
        （增强前原片）> origin_image；尺寸与 matting_image 不一致就返回 None
        （由 clean_hair_edge 走可靠性兜底）。
        """
        alpha = getattr(ctx, "matting_image", None)
        if alpha is None or alpha.ndim != 3:
            return None
        h, w = alpha.shape[:2]
        for attr in ("matting_source_bgr", "matting_source_image", "origin_image"):
            cand = getattr(ctx, attr, None)
            if cand is None:
                continue
            cand = np.asarray(cand)
            if cand.ndim != 3 or cand.shape[2] < 3:
                continue
            if cand.shape[:2] == (h, w):
                return np.ascontiguousarray(cand[:, :, :3])
        return None

    def _clean_matting(self, ctx: Context) -> None:
        """抠图结果清理链：1.03 行带 → 1.04 软残影 → 1.05 前景找回 → 1.06 发缘清理。

        首次抠图和门禁/对称重抠之后**共用**：重抠会生成全新 mask，若不重跑
        这套清理，先前清掉的灰云残带、浅色珠串、细划痕会随着重抠全部复活
        """
        # 1.03 alpha 整行凹陷：模型上采样的水平台阶会让成品在深色衣服上
        # 否则后续的前景找回/发缘顺滑会把这个台阶当成真实轮廓继续加工。
        if getattr(CFG, "ALPHA_BAND_FIX", True):
            try:
                from tools.alpha_band_fix import fix_alpha_row_bands

                band_rep: dict = {}
                fixed = fix_alpha_row_bands(ctx.matting_image, report=band_rep)
                if fixed is not None:
                    ctx.matting_image = fixed
                    ctx.processing_image = fixed
                if band_rep.get("band_rows", 0):
                    print("[1.03] 已修复 {} 行 alpha 台阶（最大凹陷 {:.1f}）".format(
                        band_rep["band_rows"], band_rep.get("band_max_drop", 0.0)))
            except Exception as exc:  # noqa: BLE001
                print("[1.03] alpha 行带修复跳过：{}".format(exc))
        # 1.04 软残影清理：背景投影/打光光晕会被 mask 成 20~140 的半透明
        # 否则残带会干扰左右前景占比（一测就是 79%/70% 的假不对称）。
        if getattr(CFG, "CLEAN_SOFT_RESIDUE", True):
            try:
                from tools.alpha_clean import clean_soft_residue

                rep: dict = {}
                cleaned = clean_soft_residue(ctx.matting_image, report=rep)
                if cleaned is not None:
                    ctx.matting_image = cleaned
                    ctx.processing_image = cleaned
                ctx.residue_clean_note = (
                    "已清除 {} 像素远离人像的半透明残影（原片投影/光晕）".format(
                        rep.get("cleaned_px", 0))
                    if rep.get("cleaned_px", 0) > 0 else ""
                )
                if ctx.residue_clean_note:
                    print("[1.04] " + ctx.residue_clean_note)
            except Exception as exc:  # noqa: BLE001
                print("[1.04] 软残影清理跳过：{}".format(exc))
        # 1.045 背景透出清理：发际线/额头边缘 alpha 8~70 的平滑半透明像素
        # （离实心核心 3px 以上）合成后就是一圈底色斑块。真实软边 1~3px
        # 贴核心，带纹理的细发丝不受影响。
        if getattr(ctx, "kill_bg_bleed", getattr(CFG, "KILL_BG_BLEED", True)):
            try:
                from tools.alpha_clean import kill_bg_bleed

                rep: dict = {}
                cleaned = kill_bg_bleed(ctx.matting_image, report=rep)
                if cleaned is not None:
                    ctx.matting_image = cleaned
                    ctx.processing_image = cleaned
                if rep.get("bleed_px", 0):
                    print("[1.045] 已清除 {} px 轮廓内背景透出".format(
                        rep["bleed_px"]))
            except Exception as exc:  # noqa: BLE001
                print("[1.045] 背景透出清理跳过：{}".format(exc))
        # 1.05 前景找回：浅灰格纹/深色低对比衣料的上半肩部会被判成
        # 仅 0.30，换模型均无改善）。按「颜色明显不是该行背景 + 与实心
        # 前景连通」把被吃掉的衣料 alpha 恢复回来。
        if getattr(CFG, "RECOVER_FOREGROUND", True):
            try:
                from tools.alpha_recover import recover_foreground

                rep: dict = {}
                recovered = recover_foreground(ctx.matting_image, report=rep)
                if recovered is not None:
                    ctx.matting_image = recovered
                    ctx.processing_image = recovered
                gained = int(rep.get("gained_px", 0) or 0)
                if gained > 0:
                    ctx.foreground_recover_note = (
                        "已找回 {} 像素被判成背景的衣料（低对比肩部）".format(gained)
                    )
                    print("[1.05] " + ctx.foreground_recover_note)
            except Exception as exc:  # noqa: BLE001
                print("[1.05] 前景找回跳过：{}".format(exc))
        # 1.06 发缘清理：发际的浅色杂发/溢光会被抠成 alpha=255 的「珠串」，
        # 400 多像素可清、珠串全留下）。副作用是前景 bbox 变窄会让「肩宽
        if getattr(CFG, "HAIR_EDGE_CLEAN", True):
            try:
                from tools.hair_edge_clean import clean_hair_edge

                hair_rep: dict = {}
                cleaned = clean_hair_edge(
                    ctx.matting_image,
                    src_bgr=self._matting_source_bgr(ctx),
                    report=hair_rep,
                )
                if cleaned is not None:
                    ctx.matting_image = cleaned
                    ctx.processing_image = cleaned
                hair_changed = (
                    int(hair_rep.get("dropped", 0))
                    + int(hair_rep.get("spikes", 0))
                    + int(hair_rep.get("lights", 0))
                )
                if hair_changed > 200:
                    ctx.hair_clean_note = (
                        "发缘清理：去掉 {} 像素背景色残晕 / {} 像素细突刺 / {} 像素灰白亮斑".format(
                            hair_rep.get("dropped", 0), hair_rep.get("spikes", 0),
                            hair_rep.get("lights", 0))
                    )
                    print("[1.06] " + ctx.hair_clean_note)
            except Exception as exc:  # noqa: BLE001
                print("[1.06] 发缘清理跳过：{}".format(exc))

        # 1.07 发缘顺滑：1.06 之后轮廓仍带 1~3px 块状台阶，边界外还有一圈
        # 半透明"毛"（模型软边 + 边界色残晕），放大看就是「头发毛毛躁躁」。
        # 这里沿轮廓做**限幅**平滑（位移上限 1.6px，细发廊不会被抹掉）重建
        # 1.5px 干净斜坡；掩膜内部的原始 alpha 保留（真发丝不动），只削外圈毛边。
        # 只作用于上方发区，颈部/衣领/白衬衫不参与，脸的大小位置都不变。
        if getattr(CFG, "HAIR_EDGE_SMOOTH", True):
            try:
                from tools.hair_smooth import smooth_hair_edge

                smooth_rep: dict = {}
                smoothed = smooth_hair_edge(ctx.matting_image, report=smooth_rep)
                if smoothed is not None:
                    ctx.matting_image = smoothed
                    ctx.processing_image = smoothed
                trimmed = int(smooth_rep.get("trimmed", 0))
                if trimmed > 200:
                    ctx.hair_smooth_note = (
                        "发缘顺滑：平滑轮廓并削掉 {} 像素边缘毛絮".format(trimmed)
                    )
                    print("[1.07] " + ctx.hair_smooth_note)
                else:
                    print("[1.07] 发缘顺滑：轮廓已足够干净，无需削边")
            except Exception as exc:  # noqa: BLE001
                print("[1.07] 发缘顺滑跳过：{}".format(exc))

        # 439px 小图红底，rmbg 给出 84.5% 前景、左上整块 alpha=255），成品
        # 上就是一块背景色。只清「颜色确实等于原片四边背景色」的像素。
        if getattr(CFG, "BG_STRIP", True):
            try:
                from tools.bg_strip import strip_solid_bg

                strip_rep: dict = {}
                stripped = strip_solid_bg(
                    ctx.matting_image, src_bgr=self._matting_source_bgr(ctx),
                    report=strip_rep,
                )
                if stripped is not None:
                    ctx.matting_image = stripped
                    ctx.processing_image = stripped
                if strip_rep.get("stripped", 0) > 2000:
                    ctx.bg_strip_note = "背景残留：" + strip_rep.get("reason", "")
                    print("[1.08] " + ctx.bg_strip_note)
            except Exception as exc:  # noqa: BLE001
                print("[1.08] 背景残留清除跳过：{}".format(exc))

        # 1.09 内部镂空找回：AI 过度平滑人像的额头/颧骨高光会被抠图模型
        # 整块误判成背景，成品脸上透出新底色（换源图、换抠图模型都会复现）。与画布四边不连通的 alpha<128 连通域属于内部
        # 镂空：颜色接近该行背景色的真缝隙保留，明显是前景的找回 alpha，
        # RGB 取未清零的原始 BGR 防止黑斑。
        if getattr(CFG, "FILL_INTERIOR_HOLES", True):
            try:
                from tools.alpha_holes import fill_interior_holes

                hole_rep: dict = {}
                hole_filled = fill_interior_holes(
                    ctx.matting_image,
                    src_bgr=self._matting_source_bgr(ctx),
                    report=hole_rep,
                )
                if hole_filled is not None:
                    ctx.matting_image = hole_filled
                    ctx.processing_image = hole_filled
                filled_px = int(hole_rep.get("filled_px", 0) or 0)
                if filled_px > 200:
                    ctx.hole_fill_note = (
                        "已找回 {} 像素被误判成背景的人像内部镂空".format(filled_px)
                    )
                    print("[1.09] " + ctx.hole_fill_note)
            except Exception as exc:  # noqa: BLE001
                print("[1.09] 内部镂空找回跳过：{}".format(exc))

    @staticmethod
    def _clothes_width_ratio(img) -> float:
        """底部 20% 的前景宽度 / 头部宽度，衡量肩膀和衣服有没有被整块抠掉。

        rmbg 遇到「白衬衫贴着浅色渐变背景」「深色外套贴着深色头发」时，会把
        一侧肩膀连同衣服判成背景，成品表现是「左边衣服被抠没了、只剩一侧
        约为头宽的 1.5~2.3 倍；被抠窄时只有 1.1~1.4 倍。
        """
        a = img[:, :, 3]
        solid = a >= 200
        rows = np.flatnonzero((a > CFG.ALPHA_THRESH).any(axis=1))
        if rows.size == 0:
            return 99.0
        top, bot = int(rows[0]), int(rows[-1])
        height = bot - top + 1
        head_w = 1
        # 头宽取上部 40% 区域里最宽的一行（含耳朵，避开尖头顶的窄行）
        for y in range(top, top + max(1, int(height * 0.40)), 3):
            cols = np.flatnonzero(solid[y])
            if cols.size:
                head_w = max(head_w, int(cols[-1]) - int(cols[0]) + 1)
        seg = solid[int(bot - height * 0.20): bot + 1]
        cols = np.flatnonzero(seg.any(axis=0))
        if cols.size == 0:
            return 99.0
        body_w = int(cols[-1]) - int(cols[0]) + 1
        return body_w / float(max(1, head_w))

    @staticmethod
    def _edge_bg_ratio(img) -> float:
        """左右边缘 6% 窄条里 alpha>20 的占比（取两侧较大者）。

        ≤0.28，肩部会稍稍靠近边缘）。rmbg 把渐变背景误判成半透明前景时，
        会残留一整块矩形灰区域（浅色制服/白衬衫贴蓝白渐变最常见），
        """
        a = img[:, :, 3]
        k = max(3, int(a.shape[1] * 0.06))
        return max(float((a[:, :k] > 20).mean()),
                   float((a[:, -k:] > 20).mean()))

    def _guard_matting(self, ctx: Context) -> None:
        """抠图质量门禁：抠崩了/糊边/吞背景时换更合适的模型重抠。

        1. 前景占比越界（<12% 或 >92%）→ 换 MATTING_FALLBACK_MODEL。
        2. 服装带半透明占比 > MATTING_SOFT_MAX(0.14) → 糊边、掉色。
        3. 底部服装宽度 / 头宽 < MATTING_CLOTHES_MIN(1.30) → 衣服被整块抠掉。
        4. 左右边缘背景残留 > MATTING_EDGE_BG_MAX(0.45) → 背景被吞成灰块。

        2~4 统一走 MATTING_SOFT_FALLBACKS（ppMattingV2 优先，0.1s/张），
        按「触发项确实改善 + 不引入新异常 + 前景占比合理」验收，任一模型
        通过即采用。结论写进 ctx.matting_guard_note，没触发时留空串。
        """
        img = ctx.matting_image
        if img is None or getattr(img, "ndim", 0) != 3 or img.shape[2] < 4:
            return
        fg, soft = self._matting_stats(img)

        # 触发线 1：前景占比越界
        if not (CFG.MATTING_FG_MIN <= fg <= CFG.MATTING_FG_MAX):
            fallback = CFG.MATTING_FALLBACK_MODEL
            if self._remat_with(ctx, fallback):
                fg2, _ = self._matting_stats(ctx.matting_image)
                ctx.matting_guard_note = (
                    f"抠图前景仅 {fg:.0%}（人物可能被判成背景），"
                    f"已换 {fallback} 重抠 → {fg2:.0%}"
                )
                print("[1.0] " + ctx.matting_guard_note)
            else:
                ctx.matting_guard_note = f"抠图兜底失败（{fallback} 不可用），沿用原结果"
                print("[1.0] " + ctx.matting_guard_note)
            return

        # 触发线 2/3/4 统一决策：糊边 / 衣服被抠掉 / 背景被吞成灰块
        max_soft = float(getattr(CFG, "MATTING_SOFT_MAX", 0.14))
        min_ratio = float(getattr(CFG, "MATTING_CLOTHES_MIN", 1.30))
        max_edge = float(getattr(CFG, "MATTING_EDGE_BG_MAX", 0.45))
        bw = self._clothes_width_ratio(img)
        edge = self._edge_bg_ratio(img)
        bad = []
        if soft > max_soft:
            bad.append("服装糊边 {:.0%}".format(soft))
        if bw < min_ratio:
            bad.append("底宽 {:.2f} 倍头宽".format(bw))
        if edge > max_edge:
            bad.append("边缘背景残留 {:.0%}".format(edge))
        if not bad:
            return

        keep = ctx.matting_image
        for name in tuple(getattr(CFG, "MATTING_SOFT_FALLBACKS", ())):
            if not self._remat_with(ctx, name):
                continue
            fg2, soft2 = self._matting_stats(ctx.matting_image)
            bw2 = self._clothes_width_ratio(ctx.matting_image)
            edge2 = self._edge_bg_ratio(ctx.matting_image)
            # ⚠ 验收不设 |Δfg| 这类前后对比门限：白衬衫被整件找回时 fg 会从
            # 0.28 跳到 0.52，对比反而被当成「人像跑偏」而丢弃修复结果
            # （只剩头 + 一条悬浮领带）。只看三项质量指标。
            ok_range = CFG.MATTING_FG_MIN <= fg2 <= CFG.MATTING_FG_MAX
            ok_clean = (soft2 <= max_soft * 1.2
                        and bw2 >= min_ratio * 0.95
                        and edge2 <= max_edge * 1.2)
            improved = True
            if soft > max_soft:
                improved = improved and soft2 <= soft * 0.6
            if bw < min_ratio:
                improved = improved and bw2 >= max(min_ratio + 0.10, bw + 0.15)
            if edge > max_edge:
                improved = improved and edge2 <= edge * 0.6
            if ok_range and ok_clean and improved:
                ctx.matting_guard_note = (
                    "{}，已换 {} 重抠 → 糊边 {:.0%} / 底宽 {:.2f} / 边缘 {:.0%}".format(
                        "、".join(bad), name, soft2, bw2, edge2)
                )
                print("[1.0] " + ctx.matting_guard_note)
                return
            ctx.matting_image = keep  # 不合格就回退，继续试下一个
        ctx.matting_image = keep
        ctx.matting_guard_note = "{}，重抠均未改善，沿用原结果".format("、".join(bad))
        print("[1.0] " + ctx.matting_guard_note)

    def _repair_shoulder(self, ctx: Context) -> None:
        """单侧肩部缺失修补：优先换装，镜像兜底。

        流程：
        1. 检测：下半幅（y > 55%）左/右前景占比差值≥0.15 触发；
        2. 优先换装：调用 auto_dress 用西装模板补全肩膀（最自然）；
        3. 兜底镜像：换装失败或无法换装时，用镜像补肩；
        4. 结论写进 ctx.shoulder_repair_note。
        """
        img = ctx.matting_image
        if img is None or getattr(img, "ndim", 0) != 3 or img.shape[2] != 4:
            return
        if not getattr(CFG, "SHOULDER_REPAIR", True):
            return
        
        # 1. 检测是否缺肩（_detect 内部会按 128 二值化，这里传原始 alpha 通道）
        try:
            from tools.shoulder_repair import _detect
        except Exception as exc:  # noqa: BLE001
            print("[shoulder] _detect 导入失败，跳过补肩：{}".format(exc))
            return
        det = _detect(img[:, :, 3], DETECT_BAND)
        if det is None:
            return
        side, (fg_l, fg_r), cx_axis, band, head_w = det

        # 2. 可选：换装（整体替换服装，最自然）。
        # 换装常因「服装领口超过可见皮肤范围」失败；而且每换一件都要跑一遍
        # 人体解析 + 合成（即使 parsing 会话已复用，40 件全试仍是批量处理里
        # 最耗时的一段）。默认关闭，直接用已修好颜色的镜像补肩。
        # 原片露脖子且想整体换西装时，把 CFG.SHOULDER_DRESS_FIRST 设为 True。
        dressed = False
        if getattr(CFG, "SHOULDER_DRESS_FIRST", False):
            try:
                from tools.clothes.processor import change_clothes
                dressed_img = change_clothes(
                    input_image=img,
                    category=1,
                    clothes_id=1,
                    # 换装模块只注册了 yunet（依赖其人脸框 + 关键点坐标），
                    # 不能用全局 CFG.FACE_DETECT_MODEL（常为 mtcnn），否则必抛
                    # ModelNotFoundError，换装分支会 100% 静默降级到镜像。
                    face_detect_model="yunet",
                    parsing_model="selfieMulticlass",
                )
                if dressed_img is not None and dressed_img.shape == img.shape:
                    ctx.matting_image = dressed_img
                    ctx.processing_image = dressed_img
                    ctx.shoulder_repair_note = (
                        "检测到{}侧肩部衣服被抠掉【左右前景 {:.0%}/{:.0%}】，"
                        "已自动换装补全".format(
                            "左" if side == "L" else "右", fg_l, fg_r,
                        )
                    )
                    print("[1.0.1] " + ctx.shoulder_repair_note)
                    dressed = True
            except Exception as exc:  # noqa: BLE001
                # 换装失败（领口皮肤不足 / 人脸不唯一），降级到镜像补肩
                ctx.shoulder_dress_note = "换装未采用（{}），改用镜像补肩".format(exc)
                print("[1.0.1d] " + ctx.shoulder_dress_note)
        else:
            ctx.shoulder_dress_note = "按配置跳过换装，直接用镜像补肩"
        
        # 3. 兜底：镜像补肩
        if not dressed:
            try:
                from tools.shoulder_repair import repair_one_side_shoulder
            except Exception as exc:  # noqa: BLE001
                print("[shoulder] repair_one_side_shoulder 导入失败，跳过补肩：{}".format(exc))
                return
            detail: dict = {}
            try:
                fixed = repair_one_side_shoulder(img, detail=detail)
            except Exception as exc:  # noqa: BLE001
                ctx.shoulder_repair_note = f"肩部修补跳过：{exc}"
                print("[1.0.1] " + ctx.shoulder_repair_note)
                return
            if not detail.get("triggered"):
                return
            ctx.matting_image = fixed
            ctx.processing_image = fixed
            ctx.shoulder_repair_note = (
                "检测到{}侧肩部衣服被抠掉【左右前景 {:.0%}/{:.0%}】，"
                "已按对称轮廓镜像补全".format(
                    "左" if detail.get("side") == "L" else "右",
                    detail["fg_before"][0], detail["fg_before"][1],
                )
            )
            print("[1.0.1] " + ctx.shoulder_repair_note)

    def _try_symmetry_matting(self, ctx: Context) -> None:
        """肩部不对称（单侧衣服被抠图模型判成背景）时，先尝试用 birefnet 重抠。

        rmbg / modnet 系对低对比、暗色或边缘发虚的肩膀会整块侵蚀，birefnet
        对这类肩膀保留更好：换模型能直接把被吃掉的一侧还原出来，比事后镜像
        更自然（颜色、轮廓都对）。若两侧被吃掉的程度相当，那是原片本身的问题，
        镜像才是正解，此时不换模型。

        仅当 birefnet 显著降低左右不对称、且整体前景占比变化 < 0.15 时才采用。
        """
        img = ctx.matting_image
        if img is None or getattr(img, "ndim", 0) != 3 or img.shape[2] != 4:
            return
        if not getattr(CFG, "SHOULDER_REPAIR", True):
            return
        if CFG.MATTING_MODEL == "birefnet":   # 本来就用 birefnet，无需再试
            return
        try:
            from tools.shoulder_repair import _detect
        except Exception as exc:  # noqa: BLE001
            print("[symmetry] _detect 导入失败，跳过对称重抠：{}".format(exc))
            return
        det = _detect(img[:, :, 3], DETECT_BAND)
        if det is None:
            return
        _, (fg_l, fg_r), *_ = det
        diff0 = abs(fg_r - fg_l)
        if diff0 < 0.12:
            return  # 不对称不明显，不必重抠
        # 「差距悬殊或缺失侧几乎没衣服」才值得赌它能找回肩膀。
        # 后照样不对称被拒收，纯烧 18s；这类图交给 0.03s 的镜像补肩。
        min_diff = float(getattr(CFG, "SYMMETRY_BIREFINET_MIN_DIFF", 0.30))
        max_fg = float(getattr(CFG, "SYMMETRY_BIREFINET_MAX_FG", 0.40))
        if diff0 < min_diff and min(fg_l, fg_r) > max_fg:
            print("[1.0.1a] 不对称程度未达 birefnet 门槛（差 {:.2f}，缺失侧 {:.0%}），"
                  "交给镜像补肩".format(diff0, min(fg_l, fg_r)))
            return
        # 质量门禁已经试过 birefnet 的（被拒绝才会走到这里），不再重复烧钱
        if getattr(ctx, "birefnet_tried", False):
            print("[1.0.1a] birefnet 本张已试过（质量门禁），跳过对称重抠")
            return
        ctx.birefnet_tried = True
        try:
            from creator.matting.human_matting import extract_human_birefnet_lite
        except Exception as exc:  # noqa: BLE001
            print("[symmetry] extract_human_birefnet_lite 导入失败，跳过对称重抠：{}".format(exc))
            return
        bak_proc = ctx.processing_image
        try:
            ctx.processing_image = ctx.origin_image.copy()
            extract_human_birefnet_lite(ctx)
            new = ctx.matting_image
            fg0 = float((img[:, :, 3] > 127).mean())
            d2 = _detect(new[:, :, 3], DETECT_BAND)
            if d2 is None:
                ctx.matting_image = img
                ctx.processing_image = bak_proc
                return
            _, (n_l, n_r), *_ = d2
            diff1 = abs(n_r - n_l)
            fg1 = float((new[:, :, 3] > 127).mean())
            if diff1 < diff0 * 0.6 and abs(fg1 - fg0) < 0.15:
                ctx.processing_image = new
                # birefnet 是另一套解码器，残影/珠串的形态与前面清理过的模型
                # 不同；采纳重抠结果后必须重跑同一条清理链，否则已修掉的
                # 残留会在成品里复活（main 流程第 1.04 步只跑在重抠之前）。
                self._clean_matting(ctx)
                ctx.shoulder_repair_note = (
                    "检测到{}侧肩部被抠掉【左右前景 {:.0%}/{:.0%}】，"
                    "已换 birefnet 重抠 → {:.0%}/{:.0%}".format(
                        "左" if fg_l < fg_r else "右", fg_l, fg_r, n_l, n_r
                    )
                )
                print("[1.0.1a] " + ctx.shoulder_repair_note)
            else:
                ctx.matting_image = img
                ctx.processing_image = bak_proc
        except Exception as exc:  # noqa: BLE001
            ctx.matting_image = img
            ctx.processing_image = bak_proc
            print("[1.0.1a] birefnet 对称重抠跳过：{}".format(exc))

    def __call__(
        self,
        image: np.ndarray,
        size: Tuple[int, int] = (413, 295),
        change_bg_only: bool = False,
        crop_only: bool = False,
        head_measure_ratio: float = CFG.FACE_AREA_RATIO,
        head_height_ratio: float = CFG.HEAD_HEIGHT_RATIO,
        head_top_range: Tuple[float, float] = CFG.top_range(),
        face: Tuple[int, int, int, int] = None,
        whitening_strength: int = 0,
        brightness_strength: int = 0,
        contrast_strength: int = 0,
        sharpen_strength: int = 0,
        saturation_strength: int = 0,
        face_alignment: bool = False,
        strict_unify: bool = CFG.STRICT_UNIFY,
        head_center_height: Optional[float] = None,
        matting_source: Optional[np.ndarray] = None,
        red_eye: bool = False,
        auto_wb: bool = False,
        kill_bg_bleed: Optional[bool] = None,
    ) -> Result:
        """
        证件照处理函数
        :param image: 输入图像
        :param change_bg_only: 是否只需要抠图
        :param crop_only: 是否只需要裁剪
        :param size: 输出的图像大小（h,w)
        :param head_measure_ratio: 人脸面积与全图面积的期望比值
        :param head_height_ratio: 人脸中心处在全图高度的比例期望值
        :param head_top_range: 头距离顶部的比例（max,min)
        :param face: 人脸坐标
        :param whitening_strength: 美白强度
        :param brightness_strength: 亮度强度
        :param contrast_strength: 对比度强度
        :param sharpen_strength: 锐化强度
        :param align_face: 是否需要人脸矫正
        :param strict_unify: 是否启用严格像素级人像统一（默认由 unify_config 全局开启）
        :param head_center_height: 人脸中心在画布高度上的比例；给值后严格流程按它
            定位纵向位置（忽略 head_top_range），None 则按头顶留白定位
        :param matting_source: 抠图基准图。上层做过低画质增强时传「增强前原片」：
            算、套到增强图上，两个问题同时消除。None 表示沿用 image 本身抠图。
        :param red_eye: 红眼消除开关（闪光灯拍照常见红眼）。
        :param auto_wb: 自动白平衡开关（翻拍/扫描照片偏色时校正）。
        :param kill_bg_bleed: 背景透出清理开关；None 表示跟随全局配置
            （unify_config.KILL_BG_BLEED，批量端默认 True）。

        :return: 返回处理后的证件照和一系列参数
        """
        # 输入通道规范化：本工程的抠图流程按 3 通道 BGR 编写；
        # 若调用方传入带 alpha 的 4 通道图，统一降为 3 通道避免 cv2.split 解包失败。
        # crop_only 需要保留 alpha，不处理。
        if not crop_only:
            if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.ndim == 3 and image.shape[2] == 4:
                image = np.ascontiguousarray(image[:, :, :3])

        # 0.初始化上下文
        self._step_init(
            image, size, change_bg_only, crop_only,
            head_measure_ratio, head_height_ratio, head_top_range,
            face, whitening_strength, brightness_strength,
            contrast_strength, sharpen_strength, saturation_strength,
            face_alignment, strict_unify, head_center_height,
            red_eye, auto_wb,
        )

        # 单次请求的背景透出清理开关：挂在 ctx 上而不是改 CFG 全局量，
        # 避免多线程并发时互相污染配置（批量端不传即为全局默认 True）。
        self.ctx.kill_bg_bleed = (
            bool(kill_bg_bleed) if kill_bg_bleed is not None
            else bool(getattr(CFG, "KILL_BG_BLEED", True))
        )

        # 1. ------------------人像抠图------------------
        self._step_matting(matting_source)

        # 如果仅换底，则直接返回抠图结果
        if self.ctx.params.change_bg_only:
            self._step_result_change_bg()
            return self.ctx.result

        # 2. ------------------人脸检测------------------
        # 美颜（红眼消除）要用眼睛坐标限定搜索区域，所以检测排在美颜之前；
        # 否则 ctx.face 为空，红眼消除只能全图搜索，会把脸颊/额头/颈部的
        # 红色皮肤误判成红眼，成品留下一片片青蓝斑块。
        self._step_detect()

        # 3. ------------------美颜------------------
        self._step_beauty()

        # 3.1 ------------------人脸对齐------------------
        if self.ctx.params.face_alignment:
            self._step_align()

        # 3.2 底边斜切裁齐：旋转矫正会把原片的水平底边转成斜线，斜线下方是
        # "照片之外"的空白，合成后就是人像下面缺一块。这里把下缘裁成水平。
        if CFG.BOTTOM_EDGE_REPAIR:
            try:
                from tools.bottom_repair import trim_cut_bottom
                fixed, trimmed = trim_cut_bottom(self.ctx.matting_image)
                if fixed is not None and trimmed > 0:
                    self.ctx.matting_image = fixed
            except Exception as exc:  # noqa: BLE001
                print("[1.2] 底边裁齐跳过：{}".format(exc))

        # 4. ------------------图像调整------------------
        adjust_result = self._step_adjust()

        # 5. ------------------返回结果------------------
        self._step_result(adjust_result)

        return self.ctx.result

    # -------------------------------------------------- 分步方法

    def _step_init(
        self,
        image, size, change_bg_only, crop_only,
        head_measure_ratio, head_height_ratio, head_top_range,
        face, whitening_strength, brightness_strength,
        contrast_strength, sharpen_strength, saturation_strength,
        face_alignment, strict_unify, head_center_height,
        red_eye=False, auto_wb=False,
    ):
        """初始化上下文：创建 Params/Context，缩放工作图，触发 before_all 回调。"""
        params = Params(
            size=size,
            change_bg_only=change_bg_only,
            head_measure_ratio=head_measure_ratio,
            head_height_ratio=head_height_ratio,
            head_top_range=head_top_range,
            crop_only=crop_only,
            face=face,
            whitening_strength=whitening_strength,
            brightness_strength=brightness_strength,
            contrast_strength=contrast_strength,
            sharpen_strength=sharpen_strength,
            saturation_strength=saturation_strength,
            face_alignment=face_alignment,
            strict_unify=strict_unify,
            head_center_height=head_center_height,
            red_eye=red_eye,
            auto_wb=auto_wb,
        )
        self._total_start_time = time.time()
        self.ctx = Context(params)
        ctx = self.ctx
        ctx.processing_image = image
        ctx.processing_image = U.resize_image_esp(
            ctx.processing_image, int(getattr(CFG, "WORK_MAX_SIDE", 2000))
        )  # 工作分辨率上限（只缩不放；成品为常规证件照尺寸时下调可省约 12%）
        ctx.origin_image = ctx.processing_image.copy()
        self.before_all and self.before_all(ctx)

    def _step_matting(self, matting_source: Optional[np.ndarray] = None):
        """人像抠图：调用抠图工作流 → 清理链 → 质量门禁 → 肩部修补 → 边缘去污。"""
        ctx = self.ctx
        if ctx.params.crop_only:
            ctx.matting_image = ctx.processing_image
            return

        print("[1]  Start Human Matting...")
        start_matting_time = time.time()
        # 低画质增强时传 matting_source=增强前原片 —— 增强会把翻拍底噪
        # 回到正确基准，增强只负责五官细节。
        matting_input = ctx.processing_image
        if matting_source is not None:
            try:
                src = np.asarray(matting_source)
                if src.ndim == 3 and src.shape[2] == 4:
                    src = np.ascontiguousarray(src[:, :, :3])
                if src.ndim == 2 or src.ndim != 3 or src.shape[2] != 3:
                    raise ValueError("抠图源图通道不支持")
                # 与处理图同尺寸：mask 分辨率必须跟上增强图，否则小原片
                # 抠出的低分辨率 mask 放大后就是 5~10px 的块状轮廓
                th, tw = ctx.processing_image.shape[:2]
                if src.shape[1] != tw or src.shape[0] != th:
                    src = cv2.resize(src, (tw, th), interpolation=cv2.INTER_LANCZOS4)
                matting_input = src
                ctx.matting_source_image = matting_input
            except Exception as exc:  # noqa: BLE001
                matting_input = ctx.processing_image
                print("[1]  抠图源图不可用，退回增强图：{}".format(exc))

        if matting_input is ctx.processing_image:
            ctx.matting_source_bgr = np.ascontiguousarray(matting_input[:, :, :3])
            self.matting_handler(ctx)
        else:
            from copy import copy as _copy

            mask_ctx = _copy(ctx)          # 浅拷贝：参数共享，只换处理图
            mask_ctx.processing_image = matting_input
            mask_ctx.matting_image = None
            mask_ctx.matting_source_bgr = np.ascontiguousarray(matting_input[:, :, :3])
            self.matting_handler(mask_ctx)
            # 1.04~1.06 清理链必须在**原片颜色**上跑：这条链是按「这个像
            # 不像背景色」判定的（去残晕、找回衣料都要拿 RGB 和该行背景
            # 色比距离）。GFPGAN/ESRGAN 会把下颌、脸颊这类低对比轮廓幻化
            # 成一片亮色，进一步贴近浅色背景 —— 结果脸颊被判成背景，
            # 干净平滑，增强图上跑完清理链就变成斑驳的锯齿）。
            # 原片颜色算出来的 alpha 才是模型+清理链的真实结论，套回增强
            # 图即可；增强只负责五官细节，不参与轮廓判定。
            if mask_ctx.matting_image is not None and mask_ctx.matting_image.ndim == 3 and mask_ctx.matting_image.shape[2] == 4:
                self._clean_matting(mask_ctx)
                for _attr in ("residue_clean_note", "foreground_recover_note",
                              "hair_clean_note", "hair_smooth_note"):
                    if getattr(mask_ctx, _attr, ""):
                        setattr(ctx, _attr, getattr(mask_ctx, _attr))
                self.matting_cleaned_on_source = True
            mask_alpha = mask_ctx.matting_image[:, :, 3]
            h, w = ctx.processing_image.shape[:2]
            if mask_alpha.shape[:2] != (h, w):
                mask_alpha = cv2.resize(
                    mask_alpha, (w, h), interpolation=cv2.INTER_LINEAR
                )
            # 跳变 p90=3）。增强图是锐的，直接套会显出「像素块边」，这里
            # 做 1px 高斯羽化把阶跃柔成渐变（不改变轮廓形态）。
            mask_alpha = cv2.GaussianBlur(mask_alpha, (3, 3), 0.8)
            ctx.matting_image = np.dstack(
                [ctx.processing_image, mask_alpha]
            ).astype(np.uint8)
            ctx.processing_image = ctx.matting_image
        end_matting_time = time.time()
        print(f"[1]  Human Matting Time: {end_matting_time - start_matting_time:.3f}s")
        # 1.04~1.06 抠图清理链：残影 → 前景找回 → 发缘。
        # 抽成方法是因为门禁重抠后必须重跑同一套清理。
        # 上面「mask 从原片算」的分支已经用原片颜色跑过同一套清理，
        # 这里再拿增强图跑一遍就会把干净的轮廓重新啃坏，故跳过。
        if not getattr(self, "matting_cleaned_on_source", False):
            self._clean_matting(ctx)
        self.matting_cleaned_on_source = False
        # 1.0 抠图质量门禁：低质翻拍图上任何模型都可能把人物判成背景，
        # 前景占比异常时自动换更精确的模型重抠一次。
        if CFG.MATTING_GUARD:
            self._guard_matting(ctx)
        # 1.0.1 单侧肩部不对称：先试 birefnet 重抠还原肩膀，失败再镜像兜底
        self._try_symmetry_matting(ctx)
        self._repair_shoulder(ctx)
        self.after_matting and self.after_matting(ctx)

        # 1.05 边缘去污：抠图边缘的 RGB 是「衣料×原背景」的混合色，合成到
        # 新底色后会把原背景带进来（白衬衫边缘发灰、深色西装肩线糊出一圈
        # 浅色）。这里按邻域实心像素的颜色替换半透明边缘的 RGB，alpha 不动，
        # 轮廓与柔边完全保留。
        if getattr(CFG, "EDGE_DECONTAMINATE", True):
            try:
                from tools.edge_decontaminate import decontaminate_edges

                ctx.matting_image = decontaminate_edges(ctx.matting_image)
                ctx.processing_image = ctx.matting_image
            except Exception as exc:  # noqa: BLE001
                print("[1.05] 边缘去污跳过：{}".format(exc))

    def _step_beauty(self):
        """美颜处理。"""
        ctx = self.ctx
        print("[2]  Start Beauty...")
        start_beauty_time = time.time()
        # 美颜在抠图之后执行：matting_image 必须存在且为 4 通道 BGRA，
        # 否则 cv2.split 解包会崩（抠图失败 / crop_only 路径）。
        if ctx.matting_image is None or ctx.matting_image.ndim != 3 or ctx.matting_image.shape[2] != 4:
            print("[2]  跳过美颜：matting_image 不可用")
            return
        self.beauty_handler(ctx)
        end_beauty_time = time.time()
        print(f"[2]  Beauty Time: {end_beauty_time - start_beauty_time:.3f}s")

    def _step_result_change_bg(self):
        """仅换底时直接返回抠图结果。"""
        ctx = self.ctx
        ctx.result = Result(
            standard=ctx.matting_image,
            hd=ctx.matting_image,
            matting=ctx.matting_image,
            clothing_params=None,
            typography_params=None,
            face=None,
        )
        self.after_all and self.after_all(ctx)

    def _step_detect(self):
        """人脸检测。"""
        ctx = self.ctx
        print("[3]  Start Face Detection...")
        start_detection_time = time.time()
        self.detection_handler(ctx)
        end_detection_time = time.time()
        print(f"[3]  Face Detection Time: {end_detection_time - start_detection_time:.3f}s")
        self.after_detect and self.after_detect(ctx)

    def _step_align(self):
        """人脸对齐（头部倾斜矫正）。"""
        ctx = self.ctx
        print("[3.1]  Start Face Alignment...")
        start_alignment_time = time.time()
        changed = False
        if align_face(ctx, self.detection_handler):
            changed = True
            self.after_detect and self.after_detect(ctx)
        # 肩线拉平统一放到后处理（tools/clothes/postprocess.py 第 0.5 步）：
        # 小角度垂直 warp，大角度换模板衣服，见 SHOULDER_AUTO_LEVEL。
        end_alignment_time = time.time()
        print("[3.1]  Face Alignment Time: {:.3f}s (changed={})".format(
            end_alignment_time - start_alignment_time, changed))

    def _step_adjust(self):
        """图像调整：严格统一构图或默认流程。返回 (hd, standard, clothing, typography)。"""
        ctx = self.ctx
        print("[4]  Start Image Post-Adjustment...")
        start_adjust_time = time.time()
        if ctx.params.strict_unify:
            result = strict_adjust_photo(ctx)
        else:
            result = adjust_photo(ctx)
        end_adjust_time = time.time()
        print(f"[4]  Image Post-Adjustment Time: {end_adjust_time - start_adjust_time:.3f}s")
        return result

    def _step_result(self, adjust_result):
        """封装最终 Result 并触发 after_all 回调。"""
        ctx = self.ctx
        result_image_hd, result_image_standard, clothing_params, typography_params = adjust_result
        ctx.result = Result(
            standard=result_image_standard,
            hd=result_image_hd,
            matting=ctx.matting_image,
            clothing_params=clothing_params,
            typography_params=typography_params,
            face=ctx.face,
        )
        self.after_all and self.after_all(ctx)
        total_end_time = time.time()
        print(f"[Total]  Total Time: {total_end_time - self._total_start_time:.3f}s")

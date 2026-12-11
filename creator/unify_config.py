#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
统一人像规格配置（单一事实来源）— HivisionIDPhotos 版

人像大小口径统一为：人脸检测框面积占画布 20%，头顶留白占画布高 10%。

所有入口（server\app.py、apps\batch_gui.py、apps\silent_web.py）都从本模块读取
默认值，禁止各自硬编码。
"""

# 人脸检测框面积 / 画布面积。0.20 表示脸在成片里占画布面积的 20%。
FACE_AREA_RATIO: float = 0.20
# 头顶留白占画布高的比例。0.10 表示头顶到画布上沿留出画布高的 10%。
TOP_MARGIN: float = 0.10

# 肩宽保护上限：缩放后前景（人像+衣服）宽度最多允许超出画布的倍数。
# 超出这个倍数才整体缩小人像。
SHOULDER_MAX_OVERFLOW: float = 1.06

# 头顶留白的浮动区间宽度。0 = 严格单点定位，避免区间宽度带来随机留白。
TOP_RANGE_WIDTH: float = 0.0

# 严格人像统一开关；False 走普通调整流程，规格不再有保证。
STRICT_UNIFY: bool = True

# alpha 二值化阈值：大于该值算前景。调高边缘变瘦，调低毛边被算成前景。
ALPHA_THRESH: int = 127
# 高清成品的最小短边（像素）。低于它只做放大下限保护，不跳过输出。
HD_MIN_SIDE: int = 600

# 底部贴边：True 走局部几何拉伸，必然产生形变，不建议开启。
# 默认 False——严格维持人脸 20% + 头顶留白 10%，底部留白交给下面的放大/换装处理。
BOTTOM_ALIGN: bool = False
BOTTOM_SEGMENT_RATIO: float = 0.10  # BOTTOM_ALIGN=True 时的局部拉伸段比例

# 智能兜底换装总开关：衣物审查发现衣服出问题（被抠掉/不完整/两侧底部没贴边/
# 双肩不平衡等）才兜底换装，衣物齐全（含白衬衫在浅底上）不动。审查在
# tools/clothes/auto_dress.py 的几何贴底之后做，判定才准。
# 空隙超过画布高的这个比例时先做一轮前置审查（衣物齐全只做贴底，不白试 40 件）。
AUTO_DRESS_ENABLED: bool = True
AUTO_DRESS_GAP_RATIO: float = 0.02

# 是否用性别模型决定「先试男装还是女装」。模型缺失时自动退回「先男后女」，
# 不影响使用，只是多试几件。
AUTO_DRESS_GENDER_ENABLED: bool = True

# 人像高度（顶到底）占画布不足 PORTRAIT_MIN_HEIGHT 时判为「偏小」，等比放大到
# PORTRAIT_TARGET_HEIGHT 附近并贴底。整体等比缩放，不产生形变。
PORTRAIT_GROW_ENABLED: bool = True
# 人像高度占比低于此值才判为偏小，进入等比放大。
PORTRAIT_MIN_HEIGHT: float = 0.75
# 放大后的目标高度占比。
PORTRAIT_TARGET_HEIGHT: float = 0.92
# 放大后头顶留白的下限；触到就停止放大，保护头发不被裁。
PORTRAIT_MIN_TOP_MARGIN: float = 0.05
# 单次允许的最大放大倍率增量（0.35 = 最多放大到 1.35 倍）。
PORTRAIT_GROW_MAX: float = 0.35

# 横向贴边（消除左右背景窄条）时允许底部被裁掉的比例（相对画布高）。
# 超过这个比例则退回「只贴底」。
PORTRAIT_BOTTOM_OVERFLOW: float = 0.08

# 底部必须贴边的容差像素：合成后即使只差这几个像素也补掉，避免成品留白边。
BOTTOM_ATTACH_PX: int = 1


# 修「某一行 alpha 整行凹陷」：会让背景多透出一点，成品在深色衣服上出现一条
# 浅色横线。在清理链最前面把孤立凹陷补回邻行水平，实心轮廓与透明区不动。
ALPHA_BAND_FIX: bool = True
# 抠图边缘去污：半透明边缘的 RGB 是「衣料 × 原背景」的混合色，直接合成到新
# 底色上会显出旧背景的色，看起来像衣服掉色。开启后用最近实心像素颜色替换
# 边缘 RGB，alpha 不变。
EDGE_DECONTAMINATE: bool = True
# 肩线自动校正：**没有独立开关**，由「头部倾斜矫正」带起来（勾了即生效）。
# 批量端与 Web 端都按 `face_align` 写这个值。
# 分档：|倾角| < SHOULDER_AUTO_MIN_DEG 认为正常（真人双肩本来就不完全水平），
#       不动；到 SHOULDER_REDRESS_DEG 之间做垂直 warp 拉平；
#       超过阈值判为「肩线极其不平」，几何救不回来，直接换一套模板衣服。
SHOULDER_AUTO_LEVEL: bool = True

# 判定「本来就正常」的下限（度）：低于它不碰，避免把自然的肩形修成塑料感。
SHOULDER_AUTO_MIN_DEG: float = 2.5

# 肩线换装阈值（度）：超过这个倾角就不做 warp，改换模板服装。
SHOULDER_REDRESS_DEG: float = 6.0

# 底边斜切补齐：头部倾斜矫正会把原片的水平底边转成斜线，斜线上方会出现
# 透明三角。这里取最低实心行、把上方等长的一段镜像下来，补成水平贴底。
BOTTOM_EDGE_REPAIR: bool = True

# 头顶基准："alpha" = 抠图 alpha 外接框的真实头顶；"face" = 由人脸框推算
# （原片头顶被裁、alpha 不可信时用）。
TOP_ANCHOR: str = "alpha"
# 由人脸框推算头顶时，向上延伸的量（人脸框高度的倍数）。
FACE_TOP_EXTEND: float = 0.60

# 三端 UI「面部中心高度」的默认值；严格模式下纵向位置由 TOP_MARGIN 决定。
HEAD_HEIGHT_RATIO: float = 0.45

# ---------------------- 抠图模型 -------------------------------------------------
# 抠图模型：决定主体完整性，比画质参数更靠前。
#   rmbg            人像专用，主体完整、边缘干净（默认）；
#   birefnet        精度相近，推理耗时明显更长，不适合作批量默认；
#   ppMattingV2     低质图可能输出全透明 alpha，只作兜底。
# 注意 rmbg(bria-rmbg-1.4) 是非商用许可，内部办公用途无碍，对外分发需替换。
MATTING_MODEL: str = "rmbg"
FACE_DETECT_MODEL: str = "mtcnn"

# 抠图质量门禁：前景（alpha>127）占比落在区间外就认为抠崩了，换最强模型重抠。
# 区间收窄 → 更容易触发重抠（慢但更稳）；放宽 → 抠崩的图会漏过去。
MATTING_FG_MIN: float = 0.12
MATTING_FG_MAX: float = 0.92
MATTING_FALLBACK_MODEL: str = "ppMattingV2"
# 服装区半透明像素占比上限：超过即认为肩部糊边（半透明白把衣料洗成「半白半黑」），
# 触发下面的补救重抠。
MATTING_SOFT_MAX: float = 0.14
# 命中异常时依次尝试的补救模型：ppMattingV2 → birefnet → modnetPhotographic，
# 前一个仍不合格才换下一个。
MATTING_SOFT_FALLBACKS: tuple = ("ppMattingV2", "birefnet", "modnetPhotographic")
# 底部服装宽度 / 头宽下限（底部衣料宽 ÷ 头宽）。低于此值说明肩部衣料被抠掉。
MATTING_CLOTHES_MIN: float = 1.30
# 左右边缘 6% 窄条里 alpha>20 的占比上限（背景被误判成前景的信号）。
MATTING_EDGE_BG_MAX: float = 0.45

# 衣区（0.60h~0.85h）左右边缘到前景的空白宽度（占画幅宽）中位数。
# 留白不能单独作为触发条件（正常窄肩图留白也很大），必须同时满足
# 「衣物指标处在灰度区」（fg < min_fg*1.6 或 bw < min_bw*1.35）才判异常、走换装兜底。
SIDE_GAP_MAX_TOTAL: float = 0.30
SIDE_GAP_MIN_EACH: float = 0.12
# 抠图门禁总开关。打开后每次抠完都验一次前景占比，异常才升级模型；
# 关闭后不再复查抠图结果，直接进入后续流程。
MATTING_GUARD: bool = True

# 单侧肩部修补：翻拍老照上所有模型都可能把单侧肩膀连衣服整块判成背景
# （前景占比正常，门禁拦不住；换模型/翻转重抠/上采样均无效），成品该侧只剩
# 斜切边。人肩大体左右对称——下半幅左右前景占比差 >= 0.15 判定单侧缺失，
# 用头部中轴镜像完好一侧的 alpha 补到缺失侧（颈窝肩线以下才补）。
# 两侧留白归 GARMENT_EXTEND 管，不归补肩。默认关闭，确有缺肩图时再开。
SHOULDER_REPAIR: bool = False

# 肩部不对称检测带的起始比例（占画幅高，往下取到 0.88h）。
SHOULDER_DETECT_BAND: float = 0.72

# 软残影清理：原片背景的投影 / 打光光晕会被抠图判成 20~140 的半透明残带，
# 合成到新底色后是一片淡灰云。清理条件：alpha 8~210、离实心核心 > 短边 1.2%
# （≥12px）、局部 std<14。头发软边（std≈23）不受影响；关掉则保留灰雾。
CLEAN_SOFT_RESIDUE: bool = True

# 背景透出清理（第 1.045 步）：发际线/额头边缘的 alpha 8~70 平滑半透明像素
# 合成后会变成一圈底色斑块（蓝底上最明显）。
KILL_BG_BLEED: bool = True

# 纯色背景残留清除：红底 / 蓝底 / 白底被整片判成前景时，成品上会出现一块背景色
# 方块。判据：原片四边颜色一致（波动 <20）+ 前景里与背景同色像素 ≥4% 才清。
BG_STRIP: bool = True

# 内部镂空找回（第 1.09 步）：AI 过度平滑人像的额头/颧骨高光会被抠图模型
# 整块误判成背景，成品脸上透出新底色。与画布四边不连通的 alpha<128 连通域
# 里，颜色明显不是该行背景色的判为误判前景、恢复 alpha（RGB 取未清零原片）；
# 接近背景色的真缝隙（身体环抱出的空隙、透明眼镜片）保留透明。
FILL_INTERIOR_HOLES: bool = True

# 按「颜色明显不是该行背景色 + 与实心前景连通」恢复 alpha，只补长在身上的衣料，
# 不捞背景里的深色物件。单次找回上限 20% 面积，超限视为整图判崩、放弃。
RECOVER_FOREGROUND: bool = True

# 发缘清理：发际的浅色杂发 / 溢光会被抠成 alpha=255 的「珠串」，轮廓上还会
# 伸出 1~2px 细刺。开启后只作用于边界带（离背景 14px 内），内部浅色衣料不动。
HAIR_EDGE_CLEAN: bool = True

# 发缘顺滑（第 1.07 步）：1.06 之后轮廓仍带 1~3px 块状台阶，边界外还有一圈
# 半透明「毛」。开启后沿轮廓做限幅平滑（位移 ≤1.6px），只削外圈毛边，
# 掩膜内部的真发丝不动。关掉则保留原始 alpha 边缘。
HAIR_EDGE_SMOOTH: bool = True

# 工作分辨率上限（长边）。链路会把原图缩到这个尺寸再做抠图 / 修补 / 合成。
WORK_MAX_SIDE: int = 2000

# 满足下面任一条件时改用 birefnet 重抠：左右差距 ≥ MIN_DIFF，或缺失侧前景占比
# ≤ MAX_FG；都不满足则直接走镜像补肩。
SYMMETRY_BIREFINET_MIN_DIFF: float = 0.30
SYMMETRY_BIREFINET_MAX_FG: float = 0.40

# birefnet 会话复用：True 则模型常驻内存（占用约 1~2GB），False 用完即释放。
BIREFINET_KEEP_SESSION: bool = False

# 缺肩时是否「优先换装」。换装要求原片露出脖子、领口有足够可见皮肤，且每次
# 尝试都要加载 parsing 模型。默认关闭，直接走镜像补肩。
SHOULDER_DRESS_FIRST: bool = False

# 衣物审查：加背景之前检查成品下半幅「衣服」是否缺失 / 与底色同色 / 左右颜色
# 异常（例如浅色衣服与浅色底融成一片，alpha 正常但看不出衣服）。
# 命中时按「深色优先」自动换装，并复查异常确实消失。
CLOTHES_INSPECT: bool = True
CLOTHES_INSPECT_MIN_FG: float = 0.18      # 衣物区前景占比低于此值 = 缺失
CLOTHES_BOTTOM_WIDTH_MIN: float = 1.20    # 底宽/头宽低于此值 = 底部没有肩膀（只剩脖子）
CLOTHES_INSPECT_NEAR_BG: float = 0.60     # 与底色接近的前景像素占比高于此值 = 融进背景
CLOTHES_INSPECT_LR_DIFF: float = 120.0    # 左右衣物色差高于此值 = 异常拼贴
# 兜底换装的试穿配额：0 = 不限（全部模板依次试穿）；设为 >0 即最多试 N 件。
CLOTHES_INSPECT_MAX_TRY: int = 0          # 「换上但没改善」的最多件数；0=不限
CLOTHES_INSPECT_MAX_ATTEMPTS: int = 0     # 总试穿次数硬上限；0=不限
# 「衣服被整片抠掉」（只剩头/脖子、底宽接近头宽）时的换装起点：
# 男装/女装的衬衣都从 11 号开始（11~15 带领带、16~20 不带领带）。
# 这类图优先试衬衣，避免直接套西装、把只有头的原片补成一整套正装。
CLOTHES_SHIRT_FROM: int = 11

# 换装 / 合成之后按 FACE_AREA_RATIO / TOP_MARGIN 再归一化一次，保证同批一致。
HEAD_RENORMALIZE_AFTER_DRESS: bool = True


# 换装 / 合成后躯干两侧留背景竖条 → 等比放大到满幅贴边。
TORSO_STRETCH: bool = True

# 侧边留白镜像铺满：把衣物边缘镜像过去，消掉左右背景窄条。
# 默认关闭：正常证件照两侧留白属于正常构图，且补边位置判错会在脸侧/肩部留下
# 拼接痕迹。确需补边才设 True；模块内已带肩线判定、渐变淡入、源段一致性等门槛。
GARMENT_EXTEND: bool = False
# 开启时的单侧最大补宽（占画幅宽比例），只补贴边窄缝。
GARMENT_MAX_EXTEND: float = 0.06
# 允许开始补边的最低行（占画幅高比例）。证件照下巴约在 0.65h，低于此值一律
# 视为头部 / 发区，不参与补边。
GARMENT_MIN_START_RATIO: float = 0.62

# 人脸专属修复（GFPGAN）：Real-ESRGAN 是通用超分，不会重建五官。开启后在 AI
# 增强路径里叠加 GFPGANv1.4，把对齐后的人脸修清晰，再以软掩膜只融合回人脸，
# 不动背景 / 衣服。模型缺失时自动跳过、退回纯超分。仅作用于 AI 增强路径。
FACE_RESTORE: bool = True

# 拉普拉斯方差低于此值视为「极糊」，走加强修复路径。
FACE_RESTORE_HEAVY_SHARPNESS: float = 60.0
# 极糊图上 GFPGAN 跑两遍：第一遍修五官，第二遍以已修复的脸为输入再收敛一次。
FACE_RESTORE_DOUBLE_PASS: bool = True


def top_range() -> tuple:
    """返回严格模式下的 head_top_range=(max, min)。"""
    return (TOP_MARGIN, TOP_MARGIN - TOP_RANGE_WIDTH)

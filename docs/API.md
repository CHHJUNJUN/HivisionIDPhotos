# API 文档

本地服务由 `server\app.py`（FastAPI）提供，桌面入口与直接运行 `python server/app.py` 都只绑定本机回环 `127.0.0.1:8081`。接口没有鉴权，处理的是证件照原图，因此默认不对外网卡开放；确有局域网调用需求时，自行修改文件末尾 `uvicorn.run` 的 `host` 并自行控制访问范围。服务关闭了自动文档（`/docs`、`/openapi.json`），接口说明以本文件为准。

## 必读

1. 业务接口均为 `POST`，通过 `multipart/form-data` 在同一次请求中上传 `input_image` 图片与其它参数
2. **图片传入方式二选一**：
   - `input_image`：multipart 文件字段（推荐，与既有调用方兼容）
   - `image_b64`：表单字段，内容为图片的 base64（可带 `data:image/png;base64,` 前缀的 Data URL）
   - 二者必须传其一；只传 `image_b64` 时**不要**把 base64 放进 URL query 或 JSON body，必须是 `multipart/form-data` 或 `application/x-www-form-urlencoded` 的表单字段；两种传法等价
3. 只按 HTTP 状态码判断成败：`200` 成功，`404` 失败
4. 成功时返回图片二进制（`image/png`、`image/jpeg` 或 `image/webp`）；失败时返回 JSON
5. 指定 `kb`（目标大小）时按 `image_format` 选定的格式压缩输出（JPG/PNG/WEBP 均可），响应 `Content-Type` 与之一致

### 状态码

| HTTP 状态码 | 含义 | 响应类型 |
| --- | --- | --- |
| `200` | 请求成功，返回图片 | `image/png`、`image/jpeg`、`image/webp` |
| `404` | 请求失败：参数错误、图片无效、未检测到人脸等 | `application/json` |

失败响应统一为：

```json
{"code": 404, "msg": "未检测到人脸，制作失败"}
```

`msg` 为可直接显示的中文原因，包括「图片文件无效」「未检测到人脸，制作失败」「检测到多个人脸，请上传单人照片」「图片接口参数错误」「图片处理失败：<具体原因>」等。

### 通用入参

| 参数 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `input_image` | `UploadFile` | 二选一 | 待处理图片（multipart 文件）；无法解码时返回「图片文件无效」 |
| `image_b64` | `str` | 二选一 | 待处理图片的 base64（表单字段，可为 Data URL）；与 `input_image` 等价 |

### 通用返回参数

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `dpi` | `int` | 写入图片的 DPI，默认 `300` |
| `kb` | `int` | 目标文件大小（KB），仅 `/add_background`、`/change_clothes`、`/generate_layout_photos` 支持；不传则不压缩，传 `<1` 返回「目标KB必须大于0」 |
| `image_format` | `str` | 仅 `/add_background`、`/change_clothes` 支持：`jpg`/`png`/`webp`，默认 `jpg`；指定 `kb` 时按此格式压缩，输出后缀与实际格式一致 |

---

## 1. 服务状态与界面

| 路径 | 方法 | 说明 |
| --- | --- | --- |
| `/` | GET | 返回 HTML 状态页（运行正常） |
| `/demo/index.html` | GET | Web 操作界面（页面文件位于 `web\`） |

---

## 2. 制作证件照

`POST http://127.0.0.1:8081/idphoto`

完成人脸检测、抠图、构图统一、增强、换装兜底，返回成品图。

### 入参

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `input_image` | `UploadFile` | 是 | - | 原始照片（与 `image_b64` 二选一） |
| `image_b64` | `str` | 否 | - | 原始照片的 base64（不含 data URL 前缀），`input_image` 为空时使用 |
| `height` | `int` | 否 | `460` | 输出高度（px，默认任免表 376×460） |
| `width` | `int` | 否 | `376` | 输出宽度（px） |
| `human_matting_model` | `str` | 否 | `rmbg` | `rmbg`、`birefnet`、`ppMattingV2`、`silueta`、`modnetPhotographic`、`hivisionModnet` |
| `face_detect_model` | `str` | 否 | `mtcnn` | `mtcnn`、`yunet`、`retinaface` |
| `dpi` | `int` | 否 | `300` | 输出 DPI |
| `face_align` | `bool` | 否 | `false` | 是否做人脸对齐 |
| `head_measure_ratio` | `float` | 否 | `0.20` | 人脸框占画面面积比例 |
| `head_height_ratio` | `float` | 否 | `0.45` | 面部中心高度占画面比例（0~1） |
| `top_distance_max` | `float` | 否 | `0.10` | 头顶留白上限 |
| `top_distance_min` | `float` | 否 | `0.10` | 头顶留白下限 |
| `strict_unify` | `bool` | 否 | `true` | 是否走严格统一构图 |
| `whitening_strength` | `int` | 否 | `0` | 美白强度 |
| `brightness_strength` | `float` | 否 | `0` | 亮度 |
| `contrast_strength` | `float` | 否 | `0` | 对比度 |
| `sharpen_strength` | `float` | 否 | `0` | 锐化 |
| `saturation_strength` | `float` | 否 | `0` | 饱和度 |
| `enhance` | `str` | 否 | `auto` | 画质增强：`auto` 仅发糊才修 / `ai` 强制超分重建 / `force` 传统去噪锐化 / `off` 关闭 |
| `auto_dress` | `bool` | 否 | `true` | 留空换装兜底：人像底部留空时逐件试装（两侧留白由几何贴边处理） |
| `gender` | `str` | 否 | `auto` | 兜底换装性别：`auto` 按模型判定 / `male` 男装 / `female` 女装；与 `clothes_gender` 选项一致 |
| `red_eye` | `bool` | 否 | `false` | 红眼消除 |
| `auto_wb` | `bool` | 否 | `false` | 自动白平衡 |
| `kill_bg_bleed` | `bool` | 否 | `true` | 背景透出清理：清除发际/轮廓内侧一圈半透明原底色残圈。只作用于本次请求（不修改全局配置），批量端固定默认开启 |
| `color` | `str` | 否 | `#ffffff` | 最终底色（`#RRGGBB`）。本接口只出透明底，此值仅用于**衣物审查判断「衣服是否融进背景」**——蓝衣配蓝底若不传就按白底判，会漏判同色衣 |
| `render` | `int` | 否 | `1` | 渲染方式，与 `/add_background` 同口径：`0` 纯色 / `1` 上下渐变 / `2` 中心渐变；同理只参与衣物审查 |

### 返回

| HTTP 状态 | Content-Type | 内容 |
| --- | --- | --- |
| `200` | `image/png` | 成品图（透明背景，供后续加背景或换装） |
| `404` | `application/json` | 未检测到人脸 / 检测到多个人脸 / 图片无效 / 尺寸或比例参数越界等 |

响应头 `X-Auto-Fix`：URL 编码的 JSON，说明兜底链路实际做了什么（是否换装、是否贴边、触发原因等），前端据此决定是否再调用 `/auto_dress`。

---

## 3. 添加背景

`POST http://127.0.0.1:8081/add_background`

给透明证件照合成纯色或渐变背景。

### 入参

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `input_image` | `UploadFile` | 二选一 | - | 透明背景 PNG（按 `IMREAD_UNCHANGED` 读取） |
| `image_b64` | `str` | 二选一 | - | 透明背景 PNG 的 base64（表单字段，可为 Data URL） |
| `color` | `str` | 否 | `#3492C4` | 六位十六进制颜色，必须带 `#` |
| `dpi` | `int` | 否 | `300` | 输出 DPI |
| `render` | `int` | 否 | `1` | `0` 纯色 / `1` 上下渐变 / `2` 中心渐变 |
| `kb` | `int` | 否 | 不限制 | 目标大小（KB） |
| `image_format` | `str` | 否 | `jpg` | `jpg` / `png` |

### 返回

| HTTP 状态 | 内容 |
| --- | --- |
| `200` | 合成后的图片 |
| `404` | 「背景渲染类型无效」/「颜色格式无效」/「目标KB必须大于0」/「图片文件无效」 |

---

## 4. 更换服装

`POST http://127.0.0.1:8081/change_clothes`

按分类与编号换装，随后按当前背景参数合成。

### 入参

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `input_image` | `UploadFile` | 是 | - | 透明证件照 |
| `clothes_category` | `int` | 否 | `0` | `0` 不换装 / `1` 男装（20 套）/ `2` 女装（20 套） |
| `clothes_id` | `int` | 否 | `0` | 服装编号，从 `1` 开始 |
| `clothes_face_detect_model` | `str` | 是 | - | 换装用的人脸检测模型，如 `yunet` |
| `clothes_parsing_model` | `str` | 是 | - | 人体解析模型，固定传 `selfieMulticlass` |
| `color` | `str` | 否 | `#ffffff` | 背景色 |
| `dpi` | `int` | 否 | `300` | 输出 DPI |
| `render` | `int` | 否 | `0` | `0` 纯色 / `1` 上下渐变 / `2` 中心渐变 |
| `kb` | `int` | 否 | 不限制 | 目标大小（KB） |
| `image_format` | `str` | 否 | `jpg` | `jpg` / `png` |

### 返回

| HTTP 状态 | 内容 |
| --- | --- |
| `200` | 换装并合成背景后的图片 |
| `404` | 「取消换装参数无效」（`clothes_category=0` 但 `clothes_id≠0`）、分类或编号无对应素材、背景渲染类型无效等 |

换装后会做悬空贴边兜底；`clothes_category=0` 时只合成背景、不做换装。

---

## 5. 留空自动换装

`POST http://127.0.0.1:8081/auto_dress`

透明证件照底部悬空或衣物整片缺失时逐件试装，返回透明背景 PNG（无需换装或全部不通过则原样返回）。

### 入参

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `input_image` | `UploadFile` | 是 | - | 透明证件照 |
| `category_hint` | `int` | 否 | `0` | 显式指定服装分类 `1`（男装）/`2`（女装）；优先级低于 `gender` |
| `gender` | `str` | 否 | `auto` | `male`→男装、`female`→女装、`auto`→按性别模型判定 |
| `enabled` | `bool` | 否 | `true` | `false` 时原样返回（对应界面「留空自动换装」未勾选） |
| `dpi` | `int` | 否 | `300` | 输出 DPI |

### 返回

| HTTP 状态 | Content-Type | 内容 |
| --- | --- | --- |
| `200` | `image/png` | 换装后的透明证件照 |
| `404` | `application/json` | 图片无效 |

响应头 `X-Auto-Dress`：URL 编码的 JSON，含 `action`、`reason`、`gap_before`、`gap_after`、`category`、`clothes_id`，用于界面提示实际结果。换装过程异常不返回错误码，原图回传并在该头里写明原因。

---

## 6. 生成排版照

`POST http://127.0.0.1:8081/generate_layout_photos`

把单张证件照排版到相纸画布。

### 入参

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `input_image` | `UploadFile` | 是 | - | 单张证件照 |
| `height` | `int` | 否 | `413` | 单张照片高度（px） |
| `width` | `int` | 否 | `295` | 单张照片宽度（px） |
| `dpi` | `int` | 否 | `300` | 输出 DPI |
| `layout_size` | `str` | 否 | `six_inch` | 画布预设：`six_inch` 1205×1795、`five_inch` 1051×1500、`a4` 2479×3508、`three_r` 1051×1500、`four_r` 1205×1795 |
| `layout_height` | `int` | 否 | - | 自定义画布高度，须与 `layout_width` 同时传入 |
| `layout_width` | `int` | 否 | - | 自定义画布宽度 |
| `crop_line` | `bool` | 否 | `false` | 是否绘制裁切辅助线 |
| `grid_rows` | `int` | 否 | - | 指定网格行数（九宫格预设），须与 `grid_cols` 同时传入；指定后按「行×列」居中精确排布，单图自动等比缩放适配画布 |
| `grid_cols` | `int` | 否 | - | 指定网格列数，须与 `grid_rows` 同时传入 |
| `kb` | `int` | 否 | 不限制 | 目标大小（KB），按 `image_format` 选定格式压缩 |
| `image_format` | `str` | 否 | `png` | 输出格式：`jpg`/`png`/`webp`；指定 `kb` 时按此格式压缩 |

说明：`grid_rows`/`grid_cols` 用于 Web 端「排版格式」的 2×2 / 3×3 / 4×4 / 自定义网格，按「横向个数 × 纵向个数」依据照片尺寸等比缩放并双向居中。两者必须同时传入且均在 1~20 之间，只传一个返回「网格行数和列数必须同时传入」；不传则沿用自动排版算法（按画布装下最多张数，允许转置）。

### 返回

| HTTP 状态 | Content-Type | 内容 |
| --- | --- | --- |
| `200` | `image/png`（默认）或按 `image_format` 返回的 `image/jpeg`/`image/webp` | 排版后的图片 |
| `404` | `application/json` | 「画布预设和自定义画布尺寸不能同时传入」/「自定义画布高度和宽度必须同时传入」/「自定义画布尺寸必须大于0」/「画布预设无效」/「目标KB必须大于0」 |

---

## 7. 质量预检

`POST http://127.0.0.1:8081/quality_check`

处理前的轻量检查（不建模型、不换装），前端据此提示「这张图值得处理吗」。

### 入参

| 参数 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `input_image` | `UploadFile` | 二选一 | 待检查照片 |
| `image_b64` | `str` | 二选一 | 图片 base64（可带 `data:` 前缀） |

### 返回（JSON）

| 字段 | 说明 |
| --- | --- |
| `sharpness` / `sharpness_ok` | Laplacian 方差；≥50 判为清晰 |
| `face_count` / `face_ok` | 人脸数；`-1` 表示检测不可用，不算不合格 |
| `face_detect_ok` | 人脸检测是否成功执行 |
| `brightness` / `brightness_ok` | 灰度均值；30~220 为正常 |
| `size` / `size_ok` | `宽x高`；单边 ≥200px 才算够用 |
| `all_ok` | 上述各项（人脸检测不可用时该项不计入）综合结果 |

---

## 8. 导出 PDF

`POST http://127.0.0.1:8081/export_pdf`

把多张已做好的证件照各占一页、居中排版导出为 PDF。

### 入参

| 参数 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `images` | `UploadFile[]` | 是 | - | 多张图片，重复传同名 `images` 字段；最多 100 张 |
| `page_size` | `str` | 否 | `a4` | 纸张：`a4` 2480×3508、`six_inch` 1205×1795、`five_inch` 1051×1500 |

### 返回

| HTTP 状态 | Content-Type | 内容 |
| --- | --- | --- |
| `200` | `application/pdf` | PDF 文件（`Content-Disposition: attachment`） |
| `404` | `application/json` | 「没有可导出的图片」/「单次导出不能超过 100 张，请分批导出」 |

---

## 9. 主题配置

### `GET /api/theme`

返回当前主题模式与生效配色，Web 界面启动时同步用。

```json
{"mode": "system", "modes": ["system", "dark", "light"], "resolved": "dark", "dark": true}
```

`mode` 是用户选择（`system` 表示跟随系统），`resolved` 是实际生效的配色
（只会是 `dark`/`light`），`dark` 为布尔形式。

### `POST /api/theme`

请求体 JSON：`{"mode": "system|dark|light"}`。写入用户级配置后返回同上结构；
`mode` 不在取值范围内时返回 422「mode 必须是 system/dark/light」。

---

## 10. 字体列表

`GET http://127.0.0.1:8081/api/fonts`

返回本机可用于水印的字体，首次调用扫描字体目录（约 1~3 秒）后缓存。

```json
{"fonts": [{"file": "msyh", "name": "微软雅黑"}, ...]}
```

`name` 是下拉显示的家族名（优先取注册表中文名），`file` 是不含扩展名的
字体文件名（水印绘制按文件名匹配，勿改）。

---

## 调用示例

示例中的 `<图片目录>` 换成你本机的照片所在目录。

```
curl -X POST "http://127.0.0.1:8081/idphoto" ^
  -F "input_image=@<图片目录>\input.jpg" ^
  -F "height=460" -F "width=376" ^
  -F "human_matting_model=rmbg" -F "face_detect_model=mtcnn" ^
  -F "enhance=auto" -F "auto_dress=true" ^
  -o "output.png"
```

```python
import requests

with open(r"<图片目录>\input.jpg", "rb") as f:
    r = requests.post(
        "http://127.0.0.1:8081/idphoto",
        files={"input_image": f},
        data={"height": 460, "width": 376, "dpi": 300, "auto_dress": "true"},
        timeout=300,
    )
if r.status_code == 200:
    open("output.png", "wb").write(r.content)
else:
    print(r.json().get("msg"))
```

用 base64 表单字段调用（无需 multipart 文件）：

```python
import base64, requests

b64 = base64.b64encode(open(r"<图片目录>\input.jpg", "rb").read()).decode("ascii")
r = requests.post(
    "http://127.0.0.1:8081/add_background",
    data={"image_b64": b64, "color": "#3492C4", "render": 1},
    timeout=300,
)
# 也可用 multipart 同时带 image_b64：files={"image_b64": (None, b64)}
```

批量场景建议串行调用或控制并发：推理在 CPU 上执行，多个请求同时处理会互相争抢算力。

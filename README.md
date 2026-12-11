# 证件照工具（HivisionIDPhotos Fork）

一个面向**证件照规范设计与排版**的本地工具：按标准尺寸与比例完成裁切、头肩位置与留白排版，配合换底、换装、人像美化修复，支持文件夹批量出片。

> **Fork 自** [Zeyi-Lin/HivisionIDPhotos](https://github.com/Zeyi-Lin/HivisionIDPhotos)（Apache-2.0）。本仓库在其抠图、人脸检测与裁切链路之上，侧重证件照的尺寸设计、版面排版与本地批量处理。

## 功能

- **规格排版**：常用证件照尺寸/比例、头肩位置与留白测算、竖版裁切与补边
- **换底换装**：底色替换、可选服装模板与兜底换装
- **人像优化**：美化、边缘修补、人脸重建与超分辨率
- **批量出片**：选择文件夹整批处理，进度可见，完成后可查看输出预览
- **本地单机**：离线运行，不依赖外部在线服务

## 界面预览

**批量工具**：选择输入/输出文件夹，整批出图，进度与输出预览在同一窗口查看。

浅色模式：

![批量工具·浅色](docs/screenshots/batch-light.png)

深色模式：

![批量工具·深色](docs/screenshots/batch-dark.png)

**个别工具**：单张上传，逐项调整底色、换装、美化与裁剪后保存。

浅色模式：

![个别工具·浅色](docs/screenshots/single-light.png)

深色模式：

![个别工具·深色](docs/screenshots/single-dark.png)

## 目录结构

| 目录 | 说明 |
|---|---|
| `apps/` | 桌面启动器、批量处理 GUI 与单张处理入口 |
| `creator/` | 证件照生成核心：人脸检测、抠图、排版调整、模型目录 |
| `server/` | FastAPI 单张处理服务 |
| `tools/` | 后处理、美化、换装、性别判定、质量增强等工具模块 |
| `web/` | 前端页面与图标资源 |
| `docs/` | 接口与模型说明 |
| `build/` | 打包配置与启动器清单 |

## 环境与运行

### Release 安装包（推荐）

在 [Releases](https://github.com/CHHJUNJUN/HivisionIDPhotos/releases) 下载完整安装包，按操作系统选用对应启动器：

- **Windows**：解压后双击 `证件照工具.exe`，自带 Python 运行时，无需另行安装 Python 或部署环境。
- **统信 UOS / 银河麒麟（Linux）**：在解压目录运行 `证件照工具.sh`；需本机已安装 Python 3.10+ 与 `requirements.txt` 所列依赖（包内便携运行时为 Windows 版，Linux 下使用系统 Python）。

两个启动器都随包附带，用不到的那个可以自行删除：Windows 不用保留 `证件照工具.sh`，Linux 不用保留 `证件照工具.exe`。

模型权重随完整包附带，但**不含**以下两个模型；如需请按 [NOTICE.md](./NOTICE.md) 来源另行下载，放入 `creator/models/` 对应目录：

- `rmbg/rmbg-1.4.onnx`：BRIA RMBG-1.4，非商业许可，不可随公开/商用包分发。
- `gender/gender_googlenet.onnx`：训练自 Adience 基准，仅限研究用途，随包分发前需复核。

### 从源码运行

要求 Python 3.10+。

```bash
# 0. 克隆仓库并进入目录
git clone https://github.com/CHHJUNJUN/HivisionIDPhotos.git
cd HivisionIDPhotos

# 1. 安装依赖
pip install -r requirements.txt

# 2. 按 NOTICE.md 下载模型权重，放到 creator/models/<对应目录>/

# 3a. 启动单张处理服务（http://127.0.0.1:8081）
python server/app.py

# 3b. 或启动桌面选择器（批量 / 个别处理）
python apps/launcher.py
```

## 模型清单与来源

本仓库**不随附模型权重**，需按下表下载直链或来源项目另行获取，放到 `creator/models/<对应目录>/`。许可分类与注意事项见 [`NOTICE.md`](./NOTICE.md)。

| 模型 | 用途 | 下载 | 来源 |
|---|---|---|---|
| hivision_modnet | 便携回退抠图 | [下载](https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/hivision_modnet.onnx) | [上游 Release](https://github.com/Zeyi-Lin/HivisionIDPhotos/releases) |
| MODNet | 摄影人像抠图 | [下载](https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/modnet_photographic_portrait_matting.onnx) | [ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet) |
| RMBG-1.4 | 人像抠图（默认；非商业许可，不可随公开/商用包分发） | [下载](https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx?download=true)（下载后重命名为 `rmbg-1.4.onnx`） | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) |
| BiRefNet-lite | 精细抠图 | [下载](https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx)（下载后重命名为 `birefnet-v1-lite.onnx`） | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) |
| PP-HumanMatting | 糊边修正备选 | 见来源 | [PaddlePaddle/PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg) |
| Silueta | 轻量抠图 | [下载](https://github.com/danielgatis/rembg/releases/download/v0.0.0/silueta.onnx) | [jellybox/silueta](https://huggingface.co/jellybox/silueta)（rembg） |
| YuNet | 人脸检测 | [下载](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx) | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) |
| RetinaFace | 复杂姿态人脸检测 | [下载](https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/retinaface-resnet50.onnx) | [biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface) |
| Selfie Multiclass | 换装人体解析 | 见来源 | [MediaPipe Selfie Multiclass](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter)（官方为 TFLite，本包为转 ONNX） |
| 性别 GoogLeNet | 兜底换装性别判定（训练自 Adience 基准，研究用途限制；不随包内置，分发前需复核） | [下载](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/gender_googlenet.onnx) | [onnx/models](https://github.com/onnx/models) |
| GFPGAN v1.4 | 人脸重建 | 见来源 | [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN) |
| Real-ESRGAN | 超分辨率 | 见来源 | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |

> 上游托管的模型权重另可在 SwanHub 镜像下载：[HivisionIDPhotos_models](https://swanhub.co/ZeYiLin/HivisionIDPhotos_models/tree/main)。无公开直链的模型（PP-HumanMatting、Selfie Multiclass、GFPGAN、Real-ESRGAN）请到对应来源项目获取并按本地目录名放置。

> 公开发布或商用前，请逐一对齐各模型的许可条款；`RMBG-1.4` 为非商业许可，商用需与 BRIA 另行签约；`gender_googlenet.onnx` 训练自 Adience 基准（仅限研究用途），随包分发前需复核。

## 许可证

本仓库源码按 Apache-2.0 协议发布，详见 [`LICENSE`](./LICENSE)；上游项目与第三方模型、界面资源的归属说明见 [`NOTICE.md`](./NOTICE.md)。

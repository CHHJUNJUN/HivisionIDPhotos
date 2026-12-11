# 第三方归属声明（NOTICE）

本项目是 [Zeyi-Lin/HivisionIDPhotos](https://github.com/Zeyi-Lin/HivisionIDPhotos) 的衍生（fork）版本。
上游仓库以 Apache-2.0 协议发布；本仓库源码同样按 Apache-2.0 提供，详见 `LICENSE`。

## 一、上游源码

- 上游项目：[Zeyi-Lin/HivisionIDPhotos](https://github.com/Zeyi-Lin/HivisionIDPhotos)
- 上游协议：Apache-2.0
- 本 fork 在其抠图、人脸检测、裁剪排版、换底等链路基础上，增加了批量桌面工具、后处理修补、兜底换装与本地配置默认值等定制改动。

## 二、模型权重（本源码仓库不随附）

以下 ONNX 权重**不包含在本源码仓库中**，需按上游说明另行下载，放到 `creator/models/<对应目录>/`。
「随包分发」列指能否随公开/商用发布的安装包再分发；标注「需复核」的模型在打包前应再核对其模型卡与训练数据条款。

| 本地目录 / 文件 | 用途 | 来源项目 | 许可 | 随包分发 |
|---|---|---|---|---|
| `hivisionModnet/hivision_modnet.onnx` | 便携回退抠图 | 上游 [HivisionIDPhotos](https://github.com/Zeyi-Lin/HivisionIDPhotos) Release | Apache-2.0 | 可 |
| `modnetPhotographic/modnet_photographic_portrait_matting.onnx` | 摄影人像抠图 | [MODNet](https://github.com/ZHKKKe/MODNet) | Apache-2.0 | 可 |
| `rmbg/rmbg-1.4.onnx` | 人像抠图（默认） | [BRIA RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | 非商业许可；商用需与 BRIA 签约 | **不可**，仅提供来源链接 |
| `birefnet/birefnet-v1-lite.onnx` | 精细抠图 | [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | MIT | 可 |
| `ppMattingV2/ppmattingv2-stdc1-human_512.onnx` | 糊边修正备选 | [PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg) PP-HumanMatting | Apache-2.0 | 可 |
| `silueta/silueta.onnx` | 轻量抠图 | [jellybox/silueta](https://huggingface.co/jellybox/silueta)（rembg） | Apache-2.0 | 可 |
| `yunet/face_detection_yunet_2026may.onnx` | 人脸检测 | OpenCV Zoo [YuNet](https://github.com/opencv/opencv_zoo) | MIT | 可 |
| `retinaface/retinaface-resnet50.onnx` | 复杂姿态人脸检测 | [RetinaFace](https://github.com/biubug6/Pytorch_Retinaface) | MIT | 可 |
| `selfieMulticlass/selfie_multiclass.onnx` | 换装人体解析 | MediaPipe Selfie Multiclass | Apache-2.0 | 可 |
| `gender/gender_googlenet.onnx` | 性别判定兜底换装 | [ONNX Models](https://github.com/onnx/models) 年龄性别分类（Levi & Hassner Adience GoogLeNet 转 ONNX） | onnx/models 模型卡标注 Apache-2.0；权重训练自 Adience 基准，该数据库仅限研究用途 | 公开发布/商用前需复核 |
| `gfpgan/GFPGANv1.4.onnx` | 人脸重建 | [GFPGAN](https://github.com/TencentARC/GFPGAN) | Apache-2.0（第三方组件另见上游 LICENSE） | 可 |
| `realEsrgan/real_esrgan_general_x4v3.onnx(.data)` | 超分辨率 | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | 可 |

> 说明：源码仓库与公开 release 包都不应内置 `rmbg-1.4.onnx` 与 `gender/gender_googlenet.onnx`；首次运行时按上表来源另行下载。其余可分发模型随包附带时，需保留对应许可与版权声明。
>
> `gender_googlenet.onnx` 训练自 Adience 基准（数据库许可仅限研究用途），随公开/商用包分发前需再核对其许可与训练数据条款；当前 v1.0.0 完整包未内置该权重，由使用者自行下载部署。

## 三、界面资源

- `web/brand-logo.png`、`web/hivision-logo.ico` 的来源与使用范围请在公开发布前再次核对；如含上游或第三方商标，按商标许可要求使用。
- `tools/beauty/lut/lut_origin.png`、`tools/clothes/assets/` 为本项目界面与换装素材。

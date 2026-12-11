# 模型清单

权重统一放在 `creator/models/<目录>/`，服务按需加载，只在对应接口被调用时校验文件是否存在。
**本仓库不随附权重**；各模型的来源链接与许可注意事项见根目录 [`NOTICE.md`](../NOTICE.md)。

## 一、模型清单

| 目录 | 文件 | 用途 | 下载 |
|---|---|---|---|
| `rmbg` | `rmbg-1.4.onnx` | 人像抠图（默认；非商业许可，不随包分发） | [直链](https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx?download=true)（重命名 `rmbg-1.4.onnx`） |
| `birefnet` | `birefnet-v1-lite.onnx` | 人像抠图（精细） | [直链](https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx)（重命名 `birefnet-v1-lite.onnx`） |
| `ppMattingV2` | `ppmattingv2-stdc1-human_512.onnx` | 人像抠图（糊边修正备选） | [PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg) |
| `silueta` | `silueta.onnx` | 人像抠图（轻量） | [直链](https://github.com/danielgatis/rembg/releases/download/v0.0.0/silueta.onnx) |
| `modnetPhotographic` | `modnet_photographic_portrait_matting.onnx` | 人像抠图（摄影人像） | [直链](https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/modnet_photographic_portrait_matting.onnx) |
| `hivisionModnet` | `hivision_modnet.onnx` | 人像抠图（便携回退） | [直链](https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/hivision_modnet.onnx) |
| `yunet` | `face_detection_yunet_2026may.onnx` | 人脸检测（YuNet） | [直链](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx) |
| `retinaface` | `retinaface-resnet50.onnx` | 人脸检测（复杂姿态） | [直链](https://github.com/Zeyi-Lin/HivisionIDPhotos/releases/download/pretrained-model/retinaface-resnet50.onnx) |
| `selfieMulticlass` | `selfie_multiclass.onnx` | 换装用人体解析 | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter)（官方 TFLite，本包为转 ONNX） |
| `gender` | `gender_googlenet.onnx` | 性别判定（兜底换装选男/女装；研究用途限制，不随包内置） | [直链](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/gender_googlenet.onnx) |
| `gfpgan` | `GFPGANv1.4.onnx` | 人脸重建 | [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN) |
| `realEsrgan` | `real_esrgan_general_x4v3.onnx` + `.data` | 超分辨率 | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |

上游托管权重另可在 SwanHub 镜像下载：[HivisionIDPhotos_models](https://swanhub.co/ZeYiLin/HivisionIDPhotos_models/tree/main)。

`mtcnn`（默认人脸检测）由 `creator/face/face_detector.py` 纯代码实现，不依赖 ONNX 权重；`yunet` / `retinaface` 缺失时自动回退到 `mtcnn`。

## 二、模型与接口对应

| 接口 | 使用的模型 |
|---|---|
| `/idphoto` | 抠图：`rmbg`（失败按序回退 `ppMattingV2` → `birefnet`）；人脸：`mtcnn` / `yunet` / `retinaface`；增强：`realEsrgan` + `gfpgan` |
| `/add_background` | 无（纯合成） |
| `/change_clothes` | `selfieMulticlass`（人体解析）+ 所选人脸检测模型 |
| `/auto_dress` | `selfieMulticlass` + `gender` |
| `/generate_layout_photos` | 无（纯排版） |

默认值在 `creator/unify_config.py`。某个权重文件缺失时，对应模型会自动切回回退方案，主流程不中断。

## 三、注意事项

- 不要随意用同名模型替代：这里使用的是特定导出的 ONNX（`realEsrgan` 为 `.onnx` + `.data` 外部权重），替换易因输入名、尺寸或输出格式不符而失败。
- 抠图与增强在 CPU 上推理，建议 8 核 8 GB 以上机器。
- 完整安装包随包附带宽松许可权重，但**不含** `rmbg/rmbg-1.4.onnx` 与 `gender/gender_googlenet.onnx`；二者需按 [`NOTICE.md`](../NOTICE.md) 来源另行下载部署。
- 公开发布或商用前，请按 [`NOTICE.md`](../NOTICE.md) 逐个核对各模型许可条款。

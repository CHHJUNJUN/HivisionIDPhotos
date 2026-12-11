# -*- coding: utf-8 -*-
"""模型目录（单一配置源）。

批量工具（apps/batch_gui.py）、Web 服务（server/app.py）、Web 界面
（web/index.html）三处的人像分割 / 人脸检测模型下拉选项，统一以此文件为准：

- 顺序即下拉顺序；
- label 是界面显示名：首字母大写、原有大写字母保持不动、去掉版本号
  （ppMattingV2 -> PpMatting，rmbg -> Rmbg）；
- value 是 choose_handler 接受的内部名；
- 例外：BiRefNet、YuNet、RetinaFace 是官方专有名词写法，保留内部大写，
  不按通用规则压成 Birefnet / Yunet / Retinaface。

web/index.html 目前仍内联了一份 humanModels / faceModels（前端无法直接
import Python），改模型列表时请同步本文件与那份数组（顺序、label 都要一致；
服务端没有提供 /api/models 之类的核对端点，只能人工对照）。
"""

# 人像分割模型：显示名 -> 内部名（顺序即下拉顺序）
MATTING_MODELS = [
    {"label": "Rmbg", "value": "rmbg"},
    {"label": "BiRefNet", "value": "birefnet"},   # 官方大小写，专有名词例外
    {"label": "Silueta", "value": "silueta"},
    {"label": "ModnetPhotographic", "value": "modnetPhotographic"},
    {"label": "HivisionModnet", "value": "hivisionModnet"},
    {"label": "PpMatting", "value": "ppMattingV2"},
]
MATTING_MODEL_DEFAULT_LABEL = "Rmbg"

# 人脸检测模型：显示名 -> 内部名（顺序即下拉顺序，Web 端专有）
FACE_MODELS = [
    {"label": "Mtcnn", "value": "mtcnn"},
    {"label": "YuNet", "value": "yunet"},
    {"label": "RetinaFace", "value": "retinaface"},
]
FACE_MODEL_DEFAULT_LABEL = "Mtcnn"

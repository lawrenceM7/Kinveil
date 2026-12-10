# Kinveil 模型清单

本文档记录 Kinveil 当前代码会使用或已经预留支持的模型。它是一份模型清单，**不代表这些模型已经全部安装**。

## 下载方式总览

| 模型 | 用途 | 获取方式 | 模型文件约占用 |
| --- | --- | --- | ---: |
| InsightFace `buffalo_l` | 人脸检测与人脸向量 | 首次运行人脸功能时自动下载 | 约 326 MB |
| 3D-Speaker CAMPPlus | 声纹向量与说话人识别 | `kinveil voices setup-models` | 28.3 MB |
| Silero VAD | 判断何时有人说话 | `kinveil voices setup-models` | 约 0.6 MB |
| Pyannote Segmentation 3.0 | 重叠语音检测 | `kinveil voices setup-models` | 约 5.7 MB |
| SpeechBrain SepFormer WHAM | 双人重叠语音分离 | `download_models.sh`（需先安装 separation 依赖） | 约 113 MB |
| Whisper Small INT8 | 默认语音转文字，固定英文模式 | `kinveil voices setup-asr-models` | 约 375 MB |
| Paraformer Chinese/English INT8 | 中文语音转文字，兼容中英混说 | `kinveil voices setup-asr-models` | 约 217 MB |
| Zipformer English INT8 | 可选英文语音转文字，支持滚动预览 | 通过已有路径指定 | 约 71 MB |
| Kokoro Multi-Lang v1.0 | 本地文字转语音 | 当前需要手动下载，可选 | 约 350 MB |

全部可选模型都安装时，模型文件合计约 **1.2–1.4 GB**。这不包括 Python、ONNX Runtime、PyTorch、SpeechBrain 等运行库；启用 SepFormer 后，相关 Python 运行库还可能占用约 **0.5–1.5 GB**。

## 默认存放位置

Kinveil 自己管理的模型默认保存在：

```text
~/Library/Application Support/Kinveil/models/
├── voice/
│   ├── 3dspeaker-campplus-zh-cn-16k-common.onnx
│   ├── silero-vad.onnx
│   ├── pyannote-segmentation-3.0.onnx
│   ├── sepformer-wham/
│   └── sherpa-onnx-whisper-small/
└── tts/
    └── kokoro-multi-lang-v1_0/
```

设置 `KINVEIL_DATA_DIR` 或相关命令的 `--data-dir` 后，可以改变 Kinveil 数据目录。InsightFace 自行下载的人脸模型是例外，默认保存在：

```text
~/.insightface/models/buffalo_l/
```

模型和运行数据均不应提交到 Git 仓库。

## 1. InsightFace `buffalo_l`

- **状态：** 首次启动 `kinveil faces watch` 或 `kinveil start` 时，由 InsightFace 自动下载。
- **用途：** 检测摄像头画面中的人脸，并生成用于身份比对的人脸特征向量。
- **下载地址：** [InsightFace v0.7 `buffalo_l.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip)
- **默认目录：** `~/.insightface/models/buffalo_l/`
- **大小：** 解压后约 326 MB；压缩包大小会随发布版本有所不同。
- **Kinveil 实际使用：** 人脸检测和人脸识别是身份比对的核心；关键点用于嘴唇运动，人脸姿态可用于把正脸和侧脸向量分组保存。年龄和性别模型当前不参与 Kinveil 的身份流程。

常见文件包括：

| 文件 | 作用 |
| --- | --- |
| `det_10g.onnx` | SCRFD 人脸检测 |
| `w600k_r50.onnx` | ResNet-50 人脸识别与特征向量生成 |
| `1k3d68.onnx` | 3D 人脸关键点 |
| `2d106det.onnx` | 2D 人脸关键点 |
| `genderage.onnx` | 年龄与性别估计；Kinveil 当前不使用 |

> **许可证注意：** InsightFace 源代码采用 MIT License，但官方预训练模型权重通常仅允许非商业研究使用。公开仓库不应重新分发这些权重；商业使用前必须向 InsightFace 确认并取得相应授权。参见 [InsightFace Model Zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)。

## 2. 3D-Speaker CAMPPlus

- **状态：** 可由 Kinveil 自动下载并校验 SHA-256。
- **用途：** 从一段有效语音中生成声纹向量，用来注册和识别说话人。
- **输入：** 16 kHz 单声道音频。
- **文件名：** `3dspeaker-campplus-zh-cn-16k-common.onnx`
- **大小：** 约 28.3 MB。
- **SHA-256：** `f682b514c05d947ee3fa91cd6ec6c5c7543479a128373fa29b1faedccd21fd11`
- **来源：** [3D-Speaker](https://github.com/modelscope/3D-Speaker)
- **下载文件：** [Sherpa-ONNX CAMPPlus](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx)
- **许可证：** Apache-2.0。

## 3. Silero VAD

- **状态：** 可由 Kinveil 自动下载并校验 SHA-256。
- **用途：** Voice Activity Detection，只负责判断音频中何时存在语音、何时开始和结束，不负责识别说话内容或身份。
- **文件名：** `silero-vad.onnx`
- **大小：** 约 629 KB。
- **SHA-256：** `9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6`
- **来源：** [Silero VAD](https://github.com/snakers4/silero-vad)
- **下载文件：** [Sherpa-ONNX Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)
- **许可证：** MIT。

## 4. Pyannote Segmentation 3.0

- **状态：** 可由 Kinveil 自动下载、解压并校验 SHA-256。
- **用途：** 说话人分段和重叠语音检测。Kinveil 用它判断当前是否可能有两个人同时说话，以避免把混合语音强行绑定给某个人。
- **安装后的文件名：** `pyannote-segmentation-3.0.onnx`
- **模型大小：** 约 5.7 MB；下载压缩包约 7 MB。
- **模型 SHA-256：** `220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079`
- **压缩包 SHA-256：** `24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488`
- **来源：** [Pyannote Segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0)
- **下载文件：** [Sherpa-ONNX Pyannote Segmentation 3.0](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2)
- **许可证：** MIT。

一次安装上述三个音频模型和两套语音识别模型：

```bash
kinveil voices setup-models --accept-model-licenses
```

命令会下载 CAMPPlus、Silero VAD、Pyannote Segmentation 3.0、用于英文的 Whisper Small 和用于中文的 Paraformer，并通过固定的 SHA-256 检查文件是否完整。

## 5. SpeechBrain SepFormer WHAM（默认双人分离模型）

- **状态：** `download_models.sh` 会默认下载；需要先安装 `separation` 依赖。
- **用途：** 尝试把两个人同时说话的混合音频分离成两个音轨，分离后再分别提取声纹和转写。
- **模型仓库：** [`speechbrain/sepformer-wham`](https://huggingface.co/speechbrain/sepformer-wham)
- **Kinveil 固定版本：** `3f70635a1a640713e5af867b35de7929834bdeda`
- **默认目录：** `~/Library/Application Support/Kinveil/models/voice/sepformer-wham/`
- **运行所需模型：** 约 113 MB，主要是 `masknet.ckpt`。
- **模型仓库总量：** 约 319 MB，其中包括推理不需要的训练优化器状态。
- **许可证：** Apache-2.0。
- **限制：** 模型以 8 kHz 的 WHAM 英语混合语音训练；对中文和真实房间环境可能仍有作用，但分离质量需要实测，不能保证每次都能正确分开。

安装和下载：

```bash
python -m pip install -e '.[separation]'
./download_models.sh
```

只补装该模型时，也可继续使用
`kinveil voices setup-separation-model --accept-model-license`。下载完成后推理不需联网。

Hugging Face 缓存中可能会保留另一份下载文件，因此磁盘实际增加量可能高于模型目录本身。

## 6. 本地语音识别

`./download_models.sh` 和 `kinveil voices setup-models --accept-model-licenses` 都会安装两套识别模型。只补装两套 ASR 可运行：

```bash
kinveil voices setup-asr-models --accept-model-licenses
```

### Zipformer English INT8（可选）

- **用途：** 使用已有模型时，可传入 `--zipformer-model-dir PATH` 启用英文滚动预览。
- **模型来源：** [Sherpa-ONNX Zipformer en 2023-06-26](https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-en-2023-06-26)
- **Kinveil 固定版本：** `11a70a47ec5fd969c17b8d0818681d222a147781`
- **默认目录：** `~/Library/Application Support/Kinveil/models/voice/sherpa-onnx-zipformer-en-2023-06-26/`
- **运行文件：** INT8 编码器、FP32 解码器、INT8 Joiner 和 `tokens.txt`，合计约 71 MB。
- **许可证：** Apache-2.0。

### Paraformer Chinese/English INT8（手动切换）

- **用途：** 保留已测试的普通话及中英混说识别，下载完成后可离线运行。
- **模型来源：** [Sherpa-ONNX Paraformer zh 2024-03-09](https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-zh-2024-03-09)
- **Kinveil 固定版本：** `906992d326ebf0c5171cde675aa0902be9e5bc6c`
- **默认目录：** `~/Library/Application Support/Kinveil/models/voice/sherpa-onnx-paraformer-zh-2024-03-09/`
- **运行文件：** `model.int8.onnx`（约 217 MB）和 `tokens.txt`（约 74 KB）。
- **许可证：** Apache-2.0（FunASR Paraformer）。

```bash
kinveil start --debug --asr-language zh
```

## 7. Whisper Small INT8（默认英文）

- **状态：** 由模型安装脚本下载，已有文件通过校验后直接复用。
- **用途：** 复用 Kinveil 最初采用的多语言 Whisper Small 权重。`kinveil start` 固定英文转写，在一段语音结束后生成带标点的结果。
- **模型来源：** [Sherpa-ONNX Whisper Small](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-small)
- **Kinveil 固定版本：** `8f3c18b358db4d1f2fc1eae49d75cd20989e4309`
- **默认目录：** `~/Library/Application Support/Kinveil/models/voice/sherpa-onnx-whisper-small/`
- **许可证：** Whisper 模型为 MIT；使用和分发时也应保留下载包内的第三方声明。

Kinveil 运行时至少需要以下文件：

| 文件 | 约占用 |
| --- | ---: |
| `small-encoder.int8.onnx` | 112.4 MB |
| `small-decoder.int8.onnx` | 262.2 MB |
| `small-tokens.txt` | 0.8 MB |
| **合计** | **约 375 MB** |

Kinveil 直接下载并校验上面三个运行文件，不下载额外的 FP32 模型。

指定其他 Whisper 目录时，可同时固定语言。省略 `--transcription-language` 时，自定义 Whisper 路径使用语言自动检测。

```bash
kinveil start --debug --whisper-model-dir /path/to/sherpa-onnx-whisper-small --transcription-language en
```

普通的 `kinveil start` 会将最终转写交给对话模块。`--debug` 还会把识别诊断打印到控制台。

### 其他多语言版本

使用 Whisper 时推荐 Small。加载器也兼容 Sherpa-ONNX 导出的 Base 多语言
INT8 模型，可通过 `--whisper-model-dir` 指定，但准确率通常低于 Small。

| 版本 | 参数量 | INT8 运行文件约占用 | 相对速度 | 建议用途 |
| --- | ---: | ---: | ---: | --- |
| Base | 74M | 161 MB | 较快 | 资源受限设备 |
| Small | 244M | 375 MB | 较慢 | 对中文准确率要求较高 |

这里的速度比例来自 OpenAI 公布的跨型号相对速度，只能用于估算；实际
ONNX CPU 延迟需要在目标 Mac 上用相同录音测量。模型文件来源：
[Whisper Base](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-base) 和
[Whisper Small](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-small)。

## 8. Kokoro Multi-Lang v1.0

- **状态：** `kinveil start` 的默认本地语音输出模型，可由安装命令自动下载和校验。
- **用途：** 把 Kinveil 生成的文字回复转换成语音 WAV 文件，支持中文、英文和混合文本。
- **下载压缩包：** [kokoro-multi-lang-v1_0.tar.bz2](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2)
- **上游模型：** [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
- **默认目录：** `~/Library/Application Support/Kinveil/models/tts/kokoro-multi-lang-v1_0/`
- **解压后大小：** 约 350 MB。
- **许可证：** Apache-2.0；同时应保留模型包中的数据来源和第三方许可证声明。
- **压缩包 SHA-256：** `60703707bc05ccd48d60e1eb723f38b07d6e474795a0b6a588d7220400e0f7a4`

主要文件：

| 文件或目录 | 作用 | 约占用 |
| --- | --- | ---: |
| `model.onnx` | Kokoro 声学与合成模型 | 310 MB |
| `voices.bin` | 说话人风格数据 | 26 MB |
| `lexicon-*.txt` | 中英文发音词典 | 约 14 MB |
| `tokens.txt`、`espeak-ng-data/` 等 | 音素和文本规范化资源 | 少量 |

该模型包含 53 种声音风格。中文女声 ID 为 45–48，中文男声 ID 为 49–52；Kinveil 当前默认使用更自然的 `zf_xiaoxiao`（`voice-id 47`）。

示例：

```bash
kinveil tts setup-model --accept-model-license
kinveil tts synthesize "你好，我是 Kinveil。" \
  --model-dir "$HOME/Library/Application Support/Kinveil/models/tts/kokoro-multi-lang-v1_0" \
  --voice-id 47 \
  --output reply.wav
```

## 隐私与版本管理

- 模型文件本身不包含 Kinveil 保存的人脸或声纹身份数据。
- 用户的人脸向量、声纹向量和身份数据库位于 Kinveil 数据目录，而不是模型目录。
- 模型、数据库、录音、截图和生成音频都不应提交到公开仓库。
- 下载预训练权重不等于自动取得商业使用权；发布产品前应逐项复核模型许可证及训练数据限制。
- 自动下载的模型使用固定下载地址和 SHA-256，或固定模型版本。

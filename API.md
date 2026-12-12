# Qwen3-TTS API

This document defines the public FastAPI contract, request queue, and model lifecycle. The service processes Requests directly and does not introduce Task, Job, or Runtime domains.

## 1. Request flow

```text
HTTP Request
    ↓
FastAPI parsing and validation
    ↓
RequestQueue.submit(requestId, execute)
    ↓
TtsModelManager or AsrModel
    ↓
Final Result
    ↓
ApiResponse<Result>
```

Module responsibilities:

```text
main.py                              Startup configuration and server entry point
api/schemas.py                       Request, Result, and ApiResponse schemas
api/server.py                        HTTP routing and response construction
api/exceptions.py                    API and queue exception types
api/queue.py                         Serialized execution and cancellation
api/logging.py                       API and queue logging
asr/model.py                         ASR model loading, transcription, and release
qwen_tts/inference/model_manager.py  TTS loading, generation, training orchestration, and release
```

Python 启动入口先下载主模型、配套分词器和 ASR，全部准备完成后才启动 HTTP。模型权重在请求进入执行阶段后加载到计算设备，执行请求时只读取本地文件。

启动参数 `--output-dir` 指定产物目录，默认是项目根目录下的 `outputs`。训练产物直接保存在 `<output-dir>/train/<voiceId>/`；克隆、音色设计和配音只返回内存中的音频，不创建音频输出目录。

## 2. Common response contract

Successful response with data:

```json
{
  "success": true,
  "data": {}
}
```

Successful response without data:

```json
{
  "success": true
}
```

Failure response:

```json
{
  "success": false,
  "message": "Failure reason"
}
```

HTTP status codes:

| Status | Meaning |
| --- | --- |
| `200` | Request completed successfully |
| `400` | Invalid request content |
| `404` | Request, endpoint, model, or voice not found |
| `409` | Identifier conflict, cancellation, or invalid request state |
| `422` | Request field validation failed |
| `503` | The request queue cannot accept another request |
| `500` | Internal execution failure |

## 3. Common request rules

The following endpoints require a globally unique caller-generated `requestId` query parameter:

- `POST /api/transcribe`
- `POST /api/voiceDesign`
- `POST /api/clone`
- `POST /api/customVoice`
- `POST /api/trainVoice`

The query format is:

```text
?requestId={globally unique request identifier}
```

`requestId` is used only for queue identity and cancellation. It is never echoed in a response. A `requestId` cannot be reused during the lifetime of the server process.

All three audio generation endpoints require these generation fields:

| Field | Type | Constraint |
| --- | --- | --- |
| `seed` | integer | Greater than or equal to `0` |
| `maxNewTokens` | integer | Greater than `0` |
| `temperature` | number | Greater than `0` |
| `topP` | number | Greater than `0` and less than or equal to `1` |
| `repetitionPenalty` | number | Greater than `0` |

HTTP 请求使用下面这些完整模型 ID，并从启动配置的 `<model-dir>/<完整仓库 ID>/` 加载。未在启动时配置的模型不能通过请求临时下载：

- `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`
- `Qwen/Qwen3-TTS-12Hz-1.7B-Base`
- `Qwen/Qwen3-TTS-12Hz-0.6B-Base`
- `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
- `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`

## 4. Endpoints

### 4.1 `GET /api/healthz`

This endpoint has no query parameters or request body.

Successful response:

```json
{
  "success": true,
  "data": {
    "status": "healthy"
  }
}
```

### 4.2 `POST /api/voiceDesign`

Request:

```text
Content-Type: application/json
Query: requestId
```

```json
{
  "modelId": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
  "text": "Text to synthesize",
  "language": "English",
  "instruct": "A mature and composed voice",
  "seed": 0,
  "maxNewTokens": 2048,
  "temperature": 0.9,
  "topP": 1.0,
  "repetitionPenalty": 1.05
}
```

Successful response:

```json
{
  "success": true,
  "data": {
    "audioBase64": "Base64-encoded WAV content",
    "mimeType": "audio/wav",
    "sampleRate": 24000,
    "durationMs": 3560
  }
}
```

### 4.3 `POST /api/clone`

Request:

```text
Content-Type: multipart/form-data
Query: requestId
```

| Field | Type | Required | Constraint |
| --- | --- | --- | --- |
| `modelId` | string | Yes | Full official Base model ID |
| `text` | string | Yes | Non-empty |
| `language` | string | Yes | Non-empty |
| `refAudio` | file | Yes | Reference audio |
| `refText` | string | Conditional | Required when `xVectorOnlyMode` is `false` |
| `xVectorOnlyMode` | boolean | Yes | Whether to use only the speaker embedding |
| `seed` | integer | Yes | Greater than or equal to `0` |
| `maxNewTokens` | integer | Yes | Greater than `0` |
| `temperature` | number | Yes | Greater than `0` |
| `topP` | number | Yes | Greater than `0` and less than or equal to `1` |
| `repetitionPenalty` | number | Yes | Greater than `0` |

The successful response uses the same audio result structure as `voiceDesign`.

### 4.4 `POST /api/customVoice`

Request:

```text
Content-Type: application/json
Query: requestId
```

```json
{
  "modelId": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
  "speaker": "user_001_voice",
  "text": "Text to synthesize",
  "language": "English",
  "dialect": "beijing_dialect",
  "instruct": "Calm and natural",
  "seed": 0,
  "maxNewTokens": 2048,
  "temperature": 0.9,
  "topP": 1.0,
  "repetitionPenalty": 1.05
}
```

`dialect` and `instruct` are optional. The successful response uses the same audio result structure as `voiceDesign`.

### 4.5 `POST /api/trainVoice`

Request:

```text
Content-Type: multipart/form-data
Query: requestId
```

| Field | Type | Required | Constraint |
| --- | --- | --- | --- |
| `modelId` | string | Yes | Full official Base or CustomVoice model ID |
| `trainName` | string | 是 | 调用方提供；非空；同一配音模型下不得与内置音色或已训练音色重名，忽略大小写 |
| `refAudio` | file | Yes | Shared reference audio |
| `sampleAudios` | file[] | Yes | Non-empty training audio array |
| `sampleTexts` | string[] | Yes | Same order and length as `sampleAudios` |
| `batchSize` | integer | Yes | Greater than `0` |
| `learningRate` | number | Yes | Greater than `0` |
| `numEpochs` | integer | Yes | Greater than `0` |

服务使用 `Qwen/Qwen3-TTS-Tokenizer-12Hz`。训练直接写入 `<output-dir>/train/<voiceId>/model/speaker.safetensors`，随后写入 `meta.json`，最后登记 `train/index.json`。没有训练临时目录或复制发布步骤。失败或取消时清理本次未登记的产物。成功响应：

```json
{
  "success": true,
  "data": {
    "voiceId": "voice_20260412_113045_123456",
    "trainName": "user_001_voice",
    "modelId": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
  }
}
```

`modelId` 返回对应的公开 CustomVoice 模型标识。后续调用 `/api/customVoice` 时，将返回的 `trainName` 作为 `speaker` 传入；`/api/voices` 中训练音色的 `speaker` 也使用该名称。

### 4.6 `POST /api/transcribe`

Request:

```text
Content-Type: multipart/form-data
Query: requestId
```

| Field | Type | Required | Constraint |
| --- | --- | --- | --- |
| `language` | string | Yes | `Auto` or a supported language name |
| `modelId` | string | 是 | 完整 ASR 仓库 ID，必须与启动时的 `--asr-model-id` 一致 |
| `audios` | file[] | Yes | Non-empty audio array |

Successful response:

```json
{
  "success": true,
  "data": {
    "results": [
      {
        "text": "Transcribed text",
        "detectedLanguage": "en"
      }
    ]
  }
}
```

`results` 的数量和顺序与 `audios` 一致。音频处理或模型执行失败时返回错误，不以空文本掩盖失败。

ASR models are loaded from:

```text
<model-dir>/asr/<完整仓库 ID>/
```

默认仓库 ID 为 `keepitsimple/faster-whisper-large-v3`；使用 Hugging Face 下载源时默认为 `Systran/faster-whisper-large-v3`。语言只控制识别语言，不改变模型选择。

### 4.7 `GET /api/voices`

Request:

```text
Query: modelId
```

`modelId` must be a full official CustomVoice model ID.

Successful response:

```json
{
  "success": true,
  "data": {
    "voices": [
      {
        "voiceType": "builtin",
        "voiceId": "",
        "speaker": "Dylan",
        "supportedDialects": [
          "beijing_dialect",
          "sichuan_dialect"
        ],
        "createdAt": ""
      },
      {
        "voiceType": "trained",
        "voiceId": "voice_20260412_113045_123456",
        "speaker": "user_001_voice",
        "supportedDialects": [
          "beijing_dialect",
          "sichuan_dialect"
        ],
        "createdAt": "2026-04-12T11:30:45.123456"
      }
    ]
  }
}
```

Built-in and trained voices use the same object shape. Built-in voices use empty strings for `voiceId` and `createdAt`.

### 4.8 `DELETE /api/voices/{voiceId}`

Deletes a registered trained voice.

Successful response:

```json
{
  "success": true
}
```

### 4.9 `POST /api/cancel`

Request:

```text
Content-Type: application/json
```

```json
{
  "requestId": "globally unique request identifier"
}
```

Successful response:

```json
{
  "success": true
}
```

Cancellation semantics:

- A queued request is removed immediately.
- An active request receives a cooperative cancellation signal.
- Training checks cancellation between data encoding batches and training steps.
- ASR checks cancellation between audio items and transcription segments.
- 声音设计、声音克隆和自定义音色通过 Transformers 停止条件，在主生成循环和码本生成循环中检查取消信号；收到信号后退出推理，不再继续生成剩余音频。
- 取消接口等待请求实际退出后返回成功；正在执行的单次 GPU 运算在下一个取消检查点退出。
- The canceled original request returns `409` using the common failure response.
- 训练在索引提交前执行最后一次取消检查。开始提交后完成登记并返回成功，队列不会在收尾时将已经完成的结果改成取消。

## 5. Request queue

The queue exposes two operations:

```text
submit(requestId, execute) -> final result
cancel(requestId) -> no result
```

`execute` is a TTS or ASR call that has already been bound by the route. The queue only:

- indexes requests by `requestId`;
- runs requests serially on one worker thread;
- enforces the maximum waiting count;
- provides cooperative cancellation checks;
- returns the call result or propagates its exception.

The queue does not parse request DTOs, inspect request types, load models, or introduce another result envelope.

## 6. Model and memory lifecycle

Startup options:

```text
--clear-vram       Release after each request; enabled by default
--no-clear-vram    Retain the current model for reuse
```

With `--clear-vram`:

- TTS and ASR clear their model references in `finally` blocks.
- CUDA synchronizes execution, releases unused cached blocks, and collects IPC allocations.
- MPS synchronizes execution and releases unused cached blocks.
- CPU clears model references and runs Python garbage collection.
- The process, PyTorch device context, and system allocators remain alive, so process memory is not guaranteed to return to zero.

With `--no-clear-vram`:

- the current model is reused by compatible subsequent requests;
- switching models releases the previous model;
- server shutdown always releases both TTS and ASR models.

## 7. Startup

直接启动，无需传参数；脚本使用 uv 准备项目内的 `py312` 环境，并将全部参数原样传入 `main.py`：

```bash
./start_api_linux.sh
```

Windows 使用 `start_api_windows.bat`。全部默认参数定义在 Python 的 `build_arg_parser()` 中。

| 参数 | 默认值 |
| --- | --- |
| `--host` | `0.0.0.0` |
| `--port` | `8000` |
| `--device` | `auto` |
| `--model-dir` | 项目目录下的 `models` |
| `--output-dir` | 项目目录下的 `outputs` |
| `--download-source` | `modelscope`，也可选 `huggingface` |
| `--model-id` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base`、`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`、`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` |
| `--asr-model-id` | 随下载来源选择完整仓库 ID，也可显式指定 |
| `--flash-attn` | 默认关闭，显式开启需要 CUDA 和 FlashAttention 依赖 |
| `--dtype` | `bfloat16` |
| `--clear-vram` | 默认开启 |
| `--max-queue-size` | `2` |
| `--timeout-graceful-shutdown` | `5` 秒 |

`--model-id` 后可提供多个仓库 ID，传入的列表替换默认列表。`Qwen/Qwen3-TTS-Tokenizer-12Hz` 作为训练依赖同时准备。训练需要对应规模的 Base 和 CustomVoice 都在启动配置中。

模型按完整仓库 ID 存放；训练产物中的 `trainModelId`、`speakModelId` 也保留完整 ID，不保存机器上的模型绝对路径：

```text
models/
├── Qwen/
│   ├── Qwen3-TTS-12Hz-1.7B-Base/
│   ├── Qwen3-TTS-12Hz-1.7B-CustomVoice/
│   ├── Qwen3-TTS-12Hz-1.7B-VoiceDesign/
│   └── Qwen3-TTS-Tokenizer-12Hz/
└── asr/keepitsimple/faster-whisper-large-v3/
```

已有完整模型直接使用，缺少文件时使用所选平台的官方 SDK 下载，失败则停止启动。请求不下载模型，不搜索旧目录、不迁移权重、不自动切换下载源。

切换下载源或保留模型：

```bash
./start_api_linux.sh --download-source huggingface
./start_api_linux.sh --no-clear-vram
```

Select a device explicitly:

```bash
python main.py --device cuda:0
python main.py --device mps
python main.py --device cpu
```

Run `python main.py --help` for the complete startup options.

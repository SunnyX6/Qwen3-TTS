# Qwen3-TTS Custom Voice Bank Architecture

## 1. Goal

Custom voices use one closed execution path:

```text
TrainVoiceRequest
    ↓
RequestQueue
    ↓
Train one speaker package
    ↓
Register it with VoiceRegistry
    ↓
Return VoiceTrainingResult
    ↓
Use speaker directly with customVoice
```

Successful training means successful registration. There is no draft publication, separate deployment, or persisted preview-audio flow.

## 2. Directories

```text
outputs/
  train/
    index.json
    {voiceId}/
      meta.json
      model/
        speaker.safetensors
```

Responsibilities:

- HTTP 服务使用 `--output-dir` 指定根目录，默认是项目根目录下的 `outputs`。
- 训练产物直接保存在 `train/<voiceId>/`，不增加音色子目录，不使用训练临时目录或复制步骤。
- `train/index.json` 是已登记音色的唯一索引，只有登记完成的产物才能被列出和用于配音。
- 音频解码、重采样、编码和训练均在内存中处理；目录里不保存训练音频、试听音频或完整基础模型。

## 3. Voice package

A trained package stores only the parameters mounted onto a CustomVoice backbone:

- 可训练的说话人嵌入；
- Talker 的 LoRA 参数。

两者保存在同一个 `model/speaker.safetensors` 中。`slotId` 记录在元数据中，推理时用于挂载说话人嵌入；不另存完整 codec embedding 表、优化器状态或逐轮检查点。

A package cannot run inference without its matching CustomVoice backbone.

Current `meta.json` structure:

```json
{
  "schemaVersion": 1,
  "voiceId": "voice_20260412_113045_123456",
  "trainName": "user_001_voice",
  "trainModelId": "/local/training/model/directory",
  "speakModelId": "/local/speech/model/directory",
  "path": "/local/voice/package/directory",
  "enabled": true,
  "createdAt": "2026-04-12T11:30:45.123456",
  "tokenizerType": "12hz",
  "ttsModelType": "custom_voice",
  "slotId": 3000,
  "adapterType": "lora",
  "loraRank": 16
}
```

Local paths are private registry data and must never appear in the public API response.

## 4. Training

`POST /api/trainVoice` accepts:

- the `requestId` query parameter;
- `modelId`;
- `trainName`；
- `refAudio`;
- `sampleAudios`;
- `sampleTexts`;
- `batchSize`;
- `learningRate`;
- `numEpochs`.

Execution flow:

1. 校验本地训练模型、配音模型和音频编码器目录。
2. 检查调用方提供的 `trainName`，拒绝同一配音模型下与内置音色或已训练音色重名的请求。
3. 在内存中解码参考音频和训练音频，统一为 `24kHz`，再使用音频编码器生成训练记录。
4. 分配 `voiceId` 和最终的 `train/<voiceId>/` 目录，使用 Base 模型训练说话人嵌入和 LoRA 参数。
5. 直接导出到最终目录的 `model/speaker.safetensors`。
6. 写入 `meta.json`，确认请求未取消，再原子写入 `train/index.json`。
7. 返回训练结果；索引提交前失败或取消则清理本次产物，已经登记的其他音色不受影响。

Public training result:

```json
{
  "voiceId": "voice_20260412_113045_123456",
  "trainName": "user_001_voice",
  "modelId": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
}
```

`modelId` is a stable official model ID, never a local model directory.

## 5. VoiceRegistry

`VoiceRegistry` is responsible only for:

- initializing and reading `index.json`;
- finding a trained voice by `voiceId`;
- 按 `trainName + speakModelId` 查找训练音色；
- detecting conflicts with built-in and trained voices;
- 管理本次训练的最终目录，清理失败或取消时未登记的产物；
- 将已经写入最终目录的音色包登记到索引；
- deleting a voice package and updating the index.

`VoiceRegistry` does not construct HTTP responses, schedule requests, load models, or execute training.

## 6. Speech generation

Built-in and trained voices share one public entry point:

```text
POST /api/customVoice
    ↓
modelId + speaker
    ↓
Qwen3TTSModel.generate_custom_voice
```

The caller does not provide `voiceId`, a package path, or a model path. `speaker` is the only voice-selection field accepted by the generation endpoint.

训练名称统一存为 `trainName`；调用配音接口时，`speaker` 的值就是训练返回的 `trainName`。音色列表仍以 `speaker` 表示内置或训练音色的配音选择值。

Internal speaker routing:

- Built-in voice: use the speaker embedded in the backbone.
- Trained voice: resolve the package through `VoiceRegistry`, mount it for the current generation scope, and restore the backbone state afterward.

## 7. Voice listing and deletion

List voices:

```text
GET /api/voices?modelId={official CustomVoice model ID}
```

Every voice uses the same fields:

- `voiceType`;
- `voiceId`;
- `speaker`;
- `supportedDialects`;
- `createdAt`.

Delete a voice:

```text
DELETE /api/voices/{voiceId}
```

Successful deletion returns only:

```json
{
  "success": true
}
```

## 8. Cancellation and resource release

- A queued training request is removed immediately.
- Active training checks cooperative cancellation between data encoding batches and training steps.
- 索引提交前检查取消，取消时删除本次未登记的最终产物目录，不登记音色。
- 索引开始提交后完成登记并返回成功，队列收尾不会把已经完成的结果改成取消。
- With `clear_vram=true`, the request clears model references, Python objects, and the selected device cache.
- With `clear_vram=false`, server shutdown still releases model resources.

## 9. Module responsibilities

```text
api/schemas.py                              Training request and result schemas
api/server.py                               HTTP parsing, queue submission, and response construction
api/queue.py                                Serialized execution and cooperative cancellation
qwen_tts/inference/model_manager.py         Training orchestration and public result construction
qwen_tts/inference/voice_registry.py        Persistent voice index and directory management
qwen_tts/inference/voice_package.py         Voice package format, storage, and mounting
qwen_tts/inference/voice_router.py          Built-in and trained voice routing
qwen_tts/training/data_pipeline.py          Training data encoding
qwen_tts/training/speaker_package_train.py  Voice package training
```

No layer may introduce another state object, result envelope, or publication flow.

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs"
DEFAULT_MODELS_DIR = ROOT_DIR / "models"
DEFAULT_TIMEOUT_GRACEFUL_SHUTDOWN = 5
logger = logging.getLogger(__name__)

TOKENIZER_MODEL_ID = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
TOKENIZER_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
TTS_FILES = (
    "config.json", "generation_config.json", "preprocessor_config.json",
    "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors",
    *(f"speech_tokenizer/{name}" for name in TOKENIZER_FILES),
)
ASR_FILES = ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json", "vocabulary.json")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen3-TTS 本地语音服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--device", default="auto", help="计算设备：auto、cpu、mps、cuda:N")
    parser.add_argument("--dtype", default="bfloat16", help="模型计算精度")
    parser.add_argument("--flash-attn", action=argparse.BooleanOptionalAction, default=False, help="启用 FlashAttention，需要 CUDA 和对应依赖")
    parser.add_argument("--clear-vram", action=argparse.BooleanOptionalAction, default=True, help="执行后释放模型")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="训练产物根目录")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODELS_DIR, help="模型根目录")
    parser.add_argument("--model-id", nargs="+", default=[
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    ], help="启动时准备的主模型完整仓库 ID")
    parser.add_argument("--download-source", choices=["modelscope", "huggingface"], default="modelscope", help="模型下载来源")
    parser.add_argument("--asr-model-id", help="ASR 完整仓库 ID，默认使用下载来源对应的 Whisper large-v3 模型")
    parser.add_argument("--max-queue-size", type=int, default=2, help="最多等待请求数")
    parser.add_argument("--timeout-graceful-shutdown", type=int, default=DEFAULT_TIMEOUT_GRACEFUL_SHUTDOWN, help="关闭服务的等待秒数")
    return parser


def build_config(args: argparse.Namespace) -> SimpleNamespace:
    from qwen_tts.device import resolve_device, validate_flash_attn

    resolved = resolve_device(str(args.device), set_cuda_device=True)
    validate_flash_attn(
        bool(args.flash_attn),
        device=resolved.device,
        device_mode=resolved.device_mode,
    )
    output_dir = Path(args.output_dir).resolve()
    models_dir = args.model_dir.expanduser().resolve()
    default_asr_models = {
        "modelscope": "keepitsimple/faster-whisper-large-v3",
        "huggingface": "Systran/faster-whisper-large-v3",
    }
    asr_model_id = args.asr_model_id
    if asr_model_id is None:
        asr_model_id = default_asr_models[args.download_source]
    model_ids = list(dict.fromkeys([*args.model_id, TOKENIZER_MODEL_ID]))
    for model_id in [*model_ids, asr_model_id]:
        parts = model_id.split("/")
        if len(parts) != 2 or any(part in ("", ".", "..") or "\\" in part for part in parts):
            raise ValueError(f"模型必须使用完整仓库 ID：{model_id}")
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        host=args.host,
        port=int(args.port),
        device=resolved.device,
        device_mode=resolved.device_mode,
        device_name=resolved.device_name,
        dtype=str(args.dtype),
        flash_attn=bool(args.flash_attn),
        clear_vram=bool(args.clear_vram),
        output_dir=output_dir,
        models_dir=models_dir,
        model_paths={model_id: models_dir / model_id for model_id in model_ids},
        asr_model_id=asr_model_id,
        asr_model_path=models_dir / "asr" / asr_model_id,
        download_source=args.download_source,
        max_gpu_queue_size=int(args.max_queue_size),
    )


def download_model(model_id: str, directory: Path, files: tuple[str, ...], source: str) -> None:
    missing = [name for name in files if not (directory / name).is_file()]
    if not missing:
        logger.info("使用本地模型：%s", model_id)
        return
    logger.info("从 %s 下载模型：%s", source, model_id)
    if source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download

        snapshot_download(model_id=model_id, local_dir=str(directory), allow_patterns=missing)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=model_id, local_dir=str(directory), allow_patterns=missing)
    missing = [name for name in files if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"模型 {model_id} 缺少文件：{'、'.join(missing)}")


def prepare_models(config: SimpleNamespace) -> None:
    for model_id, directory in config.model_paths.items():
        files = TOKENIZER_FILES if model_id == TOKENIZER_MODEL_ID else TTS_FILES
        download_model(model_id, directory, files, config.download_source)
    download_model(config.asr_model_id, config.asr_model_path, ASR_FILES, config.download_source)
    logger.info("主模型、分词器和 ASR 已准备完成")


def main() -> int:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = build_config(args)
    prepare_models(config)
    pid_file = Path.cwd() / "pid"
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    import uvicorn
    from api.server import create_server

    try:
        uvicorn.run(
            create_server(config),
            host=config.host,
            port=config.port,
            access_log=False,
            timeout_graceful_shutdown=max(0, int(args.timeout_graceful_shutdown)),
        )
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink()
        except FileNotFoundError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

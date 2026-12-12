from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from transformers import StoppingCriteria, StoppingCriteriaList

from qwen_tts.device import parse_dtype, release_vram
from qwen_tts.inference.voice_registry import VoiceRegistry

BASE_MODEL_IDS = (
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
)
CUSTOM_VOICE_MODEL_IDS = (
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
)
VOICE_DESIGN_MODEL_IDS = ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",)
TRAIN_MODEL_IDS = BASE_MODEL_IDS + CUSTOM_VOICE_MODEL_IDS
TOKENIZER_MODEL_ID = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
TRAIN_SAMPLE_RATE = 24000


class CancellationCriteria(StoppingCriteria):
    def __init__(self, ensure_active: Callable[[], None]):
        self.ensure_active = ensure_active

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        self.ensure_active()
        return False


class TtsModelManager:
    def __init__(
        self,
        *,
        device: str,
        dtype: str,
        flash_attn: bool,
        models_dir: Path,
        model_paths: dict[str, Path],
        output_dir: Path,
        clear_vram: bool,
    ):
        self.device = device
        self.dtype = dtype
        self.flash_attn = flash_attn
        self.models_dir = models_dir
        self.model_paths = model_paths
        self.output_dir = output_dir
        self.clear_vram = clear_vram
        self.voice_registry = VoiceRegistry(output_dir / "train")
        self._model_ref: str | None = None
        self._model_instance: Any = None

    def voice_design(
        self,
        payload: dict[str, Any],
        ensure_active: Callable[[], None],
    ) -> dict[str, Any]:
        try:
            ensure_active()
            model_ref = self._resolve(payload["modelId"], VOICE_DESIGN_MODEL_IDS)
            self._seed(payload["seed"])
            model = self._model(payload["modelId"], model_ref)
            ensure_active()
            wavs, sample_rate = model.generate_voice_design(
                text=payload["text"],
                language=payload["language"],
                instruct=payload["instruct"],
                stopping_criteria=StoppingCriteriaList([CancellationCriteria(ensure_active)]),
                **self._options(payload),
            )
            ensure_active()
            return self._audio_result(wavs[0], sample_rate)
        finally:
            self._finish()

    def clone(
        self,
        payload: dict[str, Any],
        ensure_active: Callable[[], None],
    ) -> dict[str, Any]:
        try:
            ensure_active()
            model_ref = self._resolve(payload["modelId"], BASE_MODEL_IDS)
            self._seed(payload["seed"])
            model = self._model(payload["modelId"], model_ref)
            ensure_active()
            wavs, sample_rate = model.generate_voice_clone(
                text=payload["text"],
                language=payload["language"],
                ref_audio=self._audio(payload["refAudioBytes"]),
                ref_text=payload["refText"],
                x_vector_only_mode=payload["xVectorOnlyMode"],
                stopping_criteria=StoppingCriteriaList([CancellationCriteria(ensure_active)]),
                **self._options(payload),
            )
            ensure_active()
            return self._audio_result(wavs[0], sample_rate)
        finally:
            self._finish()

    def custom_voice(
        self,
        payload: dict[str, Any],
        ensure_active: Callable[[], None],
    ) -> dict[str, Any]:
        try:
            ensure_active()
            model_ref = self._resolve(payload["modelId"], CUSTOM_VOICE_MODEL_IDS)
            self._seed(payload["seed"])
            model = self._model(payload["modelId"], model_ref)
            ensure_active()
            wavs, sample_rate = model.generate_custom_voice(
                text=payload["text"],
                language=payload["language"],
                dialect=payload["dialect"],
                speaker=payload["speaker"],
                instruct=payload["instruct"],
                stopping_criteria=StoppingCriteriaList([CancellationCriteria(ensure_active)]),
                **self._options(payload),
            )
            ensure_active()
            return self._audio_result(wavs[0], sample_rate)
        finally:
            self._finish()

    def train_voice(
        self,
        payload: dict[str, Any],
        ensure_active: Callable[[], None],
    ) -> dict[str, str]:
        try:
            ensure_active()
            models = self._training_models(payload["modelId"])
            self.voice_registry.assert_train_name_available(
                payload["trainName"],
                speak_model_id=models["speakModelId"],
                builtin_speakers=self._speakers(str(self.model_paths[models["speakModelId"]])),
            )
            records = self._training_records(payload, ensure_active)
            record = self._train(payload, models, records, ensure_active)
            return {
                "voiceId": record.voice_id,
                "trainName": record.train_name,
                "modelId": models["speakModelId"],
            }
        finally:
            self._finish()

    def list_voices(self, model_id: str) -> list[dict[str, Any]]:
        model_ref = self._resolve(model_id, CUSTOM_VOICE_MODEL_IDS)
        config = self._config(model_ref)
        dialects = self._dialects(config)
        trained = [
            {
                "voiceType": "trained",
                "voiceId": record.voice_id,
                "speaker": record.train_name,
                "supportedDialects": dialects,
                "createdAt": record.created_at,
            }
            for record in self.voice_registry.list(speak_model_id=model_id)
        ]
        builtin = [
            {
                "voiceType": "builtin",
                "voiceId": "",
                "speaker": self._speaker_name(speaker),
                "supportedDialects": dialects,
                "createdAt": "",
            }
            for speaker in self._speakers(model_ref)
        ]
        trained.sort(key=lambda item: (item["createdAt"], item["speaker"].lower()), reverse=True)
        builtin.sort(key=lambda item: item["speaker"].lower())
        return trained + builtin

    def clear(self) -> None:
        self._model_instance = None
        self._model_ref = None
        release_vram(self.device)

    def _model(self, model_id: str, model_ref: str):
        if self._model_ref == model_ref and self._model_instance is not None:
            return self._model_instance
        if self._model_instance is not None:
            self.clear()
        from qwen_tts import Qwen3TTSModel

        self._model_instance = Qwen3TTSModel.from_pretrained(
            model_ref,
            device_map=self.device,
            dtype=parse_dtype(self.dtype),
            attn_implementation="flash_attention_2" if self.flash_attn else None,
            models_dir=self.models_dir,
            local_files_only=True,
        )
        self._model_instance.bind_voice_registry(self.voice_registry, base_model_id=model_id)
        self._model_ref = model_ref
        return self._model_instance

    def _resolve(self, model_id: str, supported: tuple[str, ...]) -> str:
        normalized = str(model_id).strip()
        if normalized not in supported:
            raise ValueError(f"Model is not supported by this endpoint: {model_id}")
        if normalized not in self.model_paths:
            raise ValueError(f"模型未在启动时配置：{normalized}")
        model_dir = self.model_paths[normalized]
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model is not installed: {normalized}")
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(f"Model installation is incomplete: {normalized}")
        return str(model_dir.resolve())

    def _options(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "max_new_tokens": payload["maxNewTokens"],
            "temperature": payload["temperature"],
            "top_p": payload["topP"],
            "repetition_penalty": payload["repetitionPenalty"],
        }

    def _seed(self, seed: int) -> None:
        import torch

        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _audio(self, audio_bytes: bytes) -> tuple[np.ndarray, int]:
        import librosa
        import soundfile as sf

        if not audio_bytes:
            raise ValueError("Audio file must not be empty")
        with io.BytesIO(audio_bytes) as file_obj:
            try:
                waveform, sample_rate = sf.read(file_obj, always_2d=False)
            except Exception:
                file_obj.seek(0)
                waveform, sample_rate = librosa.load(file_obj, sr=None, mono=False)
        return self._normalize(waveform), int(sample_rate)

    def _normalize(self, waveform: Any) -> np.ndarray:
        audio = np.asarray(waveform)
        if np.issubdtype(audio.dtype, np.integer):
            info = np.iinfo(audio.dtype)
            if info.min < 0:
                audio = audio.astype(np.float32) / max(abs(info.min), info.max)
            else:
                midpoint = (info.max + 1) / 2.0
                audio = (audio.astype(np.float32) - midpoint) / midpoint
        elif np.issubdtype(audio.dtype, np.floating):
            audio = audio.astype(np.float32)
            peak = np.max(np.abs(audio)) if audio.size else 0.0
            if peak > 1.0 + 1e-6:
                audio = audio / (peak + 1e-12)
        else:
            raise TypeError(f"Unsupported audio data type: {audio.dtype}")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1).astype(np.float32)
        return np.clip(audio, -1.0, 1.0)

    def _audio_result(self, waveform: Any, sample_rate: int) -> dict[str, Any]:
        import soundfile as sf

        audio = np.asarray(waveform)
        buffer = io.BytesIO()
        sf.write(buffer, audio, sample_rate, format="WAV")
        return {
            "audioBase64": base64.b64encode(buffer.getvalue()).decode("utf-8"),
            "mimeType": "audio/wav",
            "sampleRate": int(sample_rate),
            "durationMs": round(int(audio.shape[0]) / int(sample_rate) * 1000),
        }

    def _training_models(self, model_id: str) -> dict[str, str]:
        if model_id not in TRAIN_MODEL_IDS:
            raise ValueError(f"Model is not supported by this endpoint: {model_id}")
        index = BASE_MODEL_IDS.index(model_id) if model_id in BASE_MODEL_IDS else CUSTOM_VOICE_MODEL_IDS.index(model_id)
        self._resolve(BASE_MODEL_IDS[index], BASE_MODEL_IDS)
        self._resolve(CUSTOM_VOICE_MODEL_IDS[index], CUSTOM_VOICE_MODEL_IDS)
        self._resolve(TOKENIZER_MODEL_ID, (TOKENIZER_MODEL_ID,))
        return {
            "trainModelId": BASE_MODEL_IDS[index],
            "speakModelId": CUSTOM_VOICE_MODEL_IDS[index],
            "tokenizerModelId": TOKENIZER_MODEL_ID,
        }

    def _training_records(
        self,
        payload: dict[str, Any],
        ensure_active: Callable[[], None],
    ) -> list[dict[str, Any]]:
        import librosa

        ensure_active()
        reference, reference_rate = self._audio(payload["refAudioBytes"])
        if reference_rate != TRAIN_SAMPLE_RATE:
            reference = librosa.resample(
                y=reference,
                orig_sr=reference_rate,
                target_sr=TRAIN_SAMPLE_RATE,
            ).astype("float32")
        records = []
        for sample in payload["samples"]:
            ensure_active()
            audio, sample_rate = self._audio(sample["audioBytes"])
            if sample_rate != TRAIN_SAMPLE_RATE:
                audio = librosa.resample(
                    y=audio,
                    orig_sr=sample_rate,
                    target_sr=TRAIN_SAMPLE_RATE,
                ).astype("float32")
            records.append(
                {
                    "audio": audio,
                    "text": sample["text"],
                    "ref_audio": (reference, TRAIN_SAMPLE_RATE),
                }
            )
        return records

    def _train(
        self,
        payload: dict[str, Any],
        models: dict[str, str],
        records: list[dict[str, Any]],
        ensure_active: Callable[[], None],
    ):
        from qwen_tts.training import encode_training_records, train_speaker_package

        encoded = encode_training_records(
            records=records,
            tokenizer_model_path=str(self.model_paths[models["tokenizerModelId"]]),
            device=self.device,
            models_dir=self.models_dir,
            audio_sample_rate=TRAIN_SAMPLE_RATE,
            cancel_fn=ensure_active,
        )
        ensure_active()
        with self.voice_registry.training_directory() as package_dir:
            config = self._train_config(payload, models, encoded, package_dir)
            result = train_speaker_package(config, cancel_fn=ensure_active)
            return self._register(payload["trainName"], result, ensure_active)

    def _train_config(
        self,
        payload: dict[str, Any],
        models: dict[str, str],
        records: list[dict[str, Any]],
        output_dir: Path,
    ):
        from qwen_tts.training import SpeakerPackageTrainConfig

        return SpeakerPackageTrainConfig(
            train_model_id=models["trainModelId"],
            speak_model_id=models["speakModelId"],
            tokenizer_model_id=models["tokenizerModelId"],
            train_jsonl=None,
            train_records=records,
            output_dir=output_dir,
            train_name=payload["trainName"],
            device=self.device,
            dtype=self.dtype,
            flash_attn=self.flash_attn,
            batch_size=payload["batchSize"],
            lr=payload["learningRate"],
            num_epochs=payload["numEpochs"],
            models_dir=self.models_dir,
        )

    def _register(self, train_name: str, result: Any, ensure_active: Callable[[], None]):
        return self.voice_registry.register(
            package_dir=result.package_dir,
            train_name=train_name,
            train_model_id=result.train_model_id,
            speak_model_id=result.speak_model_id,
            tokenizer_type=result.tokenizer_type,
            tts_model_type=result.tts_model_type,
            slot_id=result.slot_id,
            adapter_type=result.adapter_type,
            lora_rank=result.lora_rank,
            ensure_active=ensure_active,
            builtin_speakers=self._speakers(str(self.model_paths[result.speak_model_id])),
        )

    def _config(self, model_ref: str) -> dict[str, Any]:
        with (Path(model_ref) / "config.json").open("r", encoding="utf-8") as file_obj:
            payload = json.load(file_obj)
        if not isinstance(payload, dict):
            raise ValueError("Model configuration must be a JSON object")
        return payload

    def _speakers(self, model_ref: str) -> list[str]:
        talker = self._config(model_ref).get("talker_config")
        speakers = talker.get("spk_id") if isinstance(talker, dict) else None
        if not isinstance(speakers, dict):
            raise ValueError("CustomVoice model configuration is missing talker_config.spk_id")
        return sorted((str(name).strip() for name in speakers if str(name).strip()), key=str.lower)

    def _dialects(self, config: dict[str, Any]) -> list[str]:
        talker = config.get("talker_config")
        languages = talker.get("codec_language_id") if isinstance(talker, dict) else None
        if not isinstance(languages, dict):
            raise ValueError("CustomVoice model configuration is missing talker_config.codec_language_id")
        return sorted(
            (str(name).strip() for name in languages if str(name).strip().lower().endswith("_dialect")),
            key=str.lower,
        )

    def _speaker_name(self, speaker: str) -> str:
        return "_".join(part[:1].upper() + part[1:] for part in speaker.split("_"))

    def _finish(self) -> None:
        if self.clear_vram:
            self.clear()

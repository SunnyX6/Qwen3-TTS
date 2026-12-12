from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable

import numpy as np

from qwen_tts.device import release_vram

_SAMPLE_RATE = 16000
_LANGUAGES = {
    "auto": "auto",
    "chinese": "zh",
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
    "german": "de",
    "french": "fr",
    "russian": "ru",
    "portuguese": "pt",
    "spanish": "es",
    "italian": "it",
    "beijing_dialect": "zh",
    "sichuan_dialect": "zh",
}


class AsrModel:
    def __init__(
        self,
        *,
        device: str,
        device_mode: str,
        model_id: str,
        model_path: Path,
        clear_vram: bool,
    ):
        self.device = device
        self.device_mode = device_mode
        self.model_id = model_id
        self.model_path = model_path
        self.clear_vram = clear_vram
        self._model_key: tuple[str, str, int, str] | None = None
        self._model_instance: Any = None

    def transcribe(
        self,
        payload: dict[str, Any],
        ensure_active: Callable[[], None],
    ) -> dict[str, list[dict[str, str]]]:
        try:
            ensure_active()
            language = self._language(payload["language"])
            self._model(payload["modelId"])
            results = [
                self._item(audio, language, payload["modelId"], ensure_active)
                for audio in payload["audios"]
            ]
            ensure_active()
            return {"results": results}
        finally:
            self._finish()

    def clear(self) -> None:
        self._model_instance = None
        self._model_key = None
        release_vram(self.device)

    def _item(
        self,
        audio: dict[str, Any],
        language: str,
        model_id: str,
        ensure_active: Callable[[], None],
    ) -> dict[str, str]:
        ensure_active()
        waveform = self._audio(audio["audioBytes"])
        result = self._transcribe(waveform, language, model_id, ensure_active)
        ensure_active()
        return result

    def _transcribe(
        self,
        waveform: np.ndarray,
        language: str,
        model_id: str,
        ensure_active: Callable[[], None],
    ) -> dict[str, str]:
        model = self._model(model_id)
        requested_language = None if language == "auto" else language
        segments, info = model.transcribe(
            waveform,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 700},
            language=requested_language,
        )
        texts = []
        for segment in segments:
            ensure_active()
            texts.append(segment.text)
        text = "".join(texts).strip()
        detected = str(getattr(info, "language", None) or requested_language or "").strip().lower()
        return {"text": text, "detectedLanguage": detected}

    def _model(self, model_id: str):
        if model_id != self.model_id:
            raise ValueError(f"ASR 模型未在启动时配置：{model_id}")
        device, index, compute_type = self._device()
        key = (model_id, device, index, compute_type)
        if self._model_key == key and self._model_instance is not None:
            return self._model_instance
        if self._model_instance is not None:
            self.clear()
        model_type = self._dependency()
        self._model_instance = model_type(
            str(self.model_path),
            device=device,
            device_index=index,
            compute_type=compute_type,
            local_files_only=True,
        )
        self._model_key = key
        return self._model_instance

    def _audio(self, audio_bytes: bytes) -> np.ndarray:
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
        audio = self._normalize(waveform)
        if int(sample_rate) != _SAMPLE_RATE:
            audio = librosa.resample(
                y=audio,
                orig_sr=int(sample_rate),
                target_sr=_SAMPLE_RATE,
            ).astype("float32")
        return self._normalize(audio)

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

    def _language(self, language: str) -> str:
        normalized = str(language).strip().lower()
        resolved = _LANGUAGES.get(normalized)
        if resolved is None:
            raise ValueError(f"Unsupported transcription language: {language}")
        return resolved

    def _device(self) -> tuple[str, int, str]:
        if self.device_mode == "CUDA":
            index = int(self.device.split(":", 1)[1]) if ":" in self.device else 0
            return "cuda", index, "float16"
        return "cpu", 0, "int8"

    def _dependency(self):
        try:
            from faster_whisper import WhisperModel
        except ModuleNotFoundError as exception:
            raise RuntimeError("faster-whisper is not installed") from exception
        return WhisperModel

    def _finish(self) -> None:
        if self.clear_vram:
            self.clear()

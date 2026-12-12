from __future__ import annotations

import json
import shutil
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def _write_json_atomic(path: Path, payload: Any) -> None:
    _ensure_dir(path.parent)
    tmp_file = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    tmp_path = Path(tmp_file.name)
    try:
        with tmp_file:
            json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink()
        raise


def _make_voice_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"voice_{stamp}_{datetime.now().microsecond:06d}"


@dataclass(frozen=True)
class VoiceRecord:
    voice_id: str
    train_name: str
    train_model_id: str
    speak_model_id: str
    path: str
    enabled: bool
    created_at: str
    tokenizer_type: str
    tts_model_type: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "VoiceRecord":
        expected_fields = {
            "voiceId",
            "trainName",
            "trainModelId",
            "speakModelId",
            "path",
            "enabled",
            "createdAt",
            "tokenizerType",
            "ttsModelType",
        }
        if set(payload) != expected_fields:
            raise ValueError("Voice registry entry has invalid fields")
        text_fields = expected_fields - {"enabled"}
        if any(not isinstance(payload[field], str) or not payload[field].strip() for field in text_fields):
            raise ValueError("Voice registry text fields must be non-empty strings")
        if type(payload["enabled"]) is not bool:
            raise ValueError("Voice registry enabled must be a boolean")
        return cls(
            voice_id=payload["voiceId"],
            train_name=payload["trainName"],
            train_model_id=payload["trainModelId"],
            speak_model_id=payload["speakModelId"],
            path=payload["path"],
            enabled=payload["enabled"],
            created_at=payload["createdAt"],
            tokenizer_type=payload["tokenizerType"],
            tts_model_type=payload["ttsModelType"],
        )

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        return {
            "voiceId": payload["voice_id"],
            "trainName": payload["train_name"],
            "trainModelId": payload["train_model_id"],
            "speakModelId": payload["speak_model_id"],
            "path": payload["path"],
            "enabled": payload["enabled"],
            "createdAt": payload["created_at"],
            "tokenizerType": payload["tokenizer_type"],
            "ttsModelType": payload["tts_model_type"],
        }


class VoiceRegistry:
    def __init__(self, train_dir: Path):
        self.train_dir = _ensure_dir(train_dir.resolve())
        self.index_path = self.train_dir / "index.json"
        self._lock = threading.Lock()
        if not self.index_path.exists():
            _write_json_atomic(self.index_path, {"schemaVersion": 1, "voices": []})

    def list(self, *, speak_model_id: Optional[str] = None, enabled_only: bool = True) -> list[VoiceRecord]:
        with self._lock:
            index = self._load_index_locked()
        out: list[VoiceRecord] = []
        for payload in index["voices"]:
            record = VoiceRecord.from_payload(payload)
            if enabled_only and not record.enabled:
                continue
            if speak_model_id is not None and record.speak_model_id != speak_model_id:
                continue
            out.append(record)
        return out

    def find_by_voice_id(self, voice_id: str) -> Optional[VoiceRecord]:
        voice_id = voice_id.strip()
        if not voice_id:
            return None
        with self._lock:
            return self._find_by_voice_id_locked(voice_id)

    def find_by_train_name(self, train_name: str, *, speak_model_id: Optional[str] = None) -> Optional[VoiceRecord]:
        normalized = train_name.strip().lower()
        if not normalized:
            return None
        with self._lock:
            return self._find_by_train_name_locked(normalized, speak_model_id=speak_model_id)

    def require_train_name(self, train_name: str, *, speak_model_id: Optional[str] = None) -> VoiceRecord:
        record = self.find_by_train_name(train_name, speak_model_id=speak_model_id)
        if record is None:
            raise ValueError(f"音色不存在：{train_name}")
        return record

    def assert_train_name_available(
        self,
        train_name: str,
        *,
        speak_model_id: Optional[str] = None,
        builtin_speakers: Optional[Iterable[str]] = None,
    ) -> None:
        normalized = train_name.strip().lower()
        with self._lock:
            self._assert_available_locked(normalized, train_name, speak_model_id, builtin_speakers)

    @contextmanager
    def training_directory(self) -> Iterator[Path]:
        package_dir = self.train_dir / _make_voice_id()
        package_dir.mkdir()
        try:
            yield package_dir
        except BaseException:
            shutil.rmtree(package_dir)
            raise

    def register(
        self,
        *,
        package_dir: Path,
        train_name: str,
        train_model_id: str,
        speak_model_id: str,
        tokenizer_type: str,
        tts_model_type: str,
        slot_id: int,
        adapter_type: str,
        lora_rank: int,
        ensure_active: Callable[[], None],
        builtin_speakers: Optional[Iterable[str]] = None,
    ) -> VoiceRecord:
        package_dir = package_dir.resolve()
        if package_dir.parent != self.train_dir:
            raise ValueError("音色包必须直接写入训练输出目录")

        with self._lock:
            ensure_active()
            normalized = train_name.strip().lower()
            self._assert_available_locked(normalized, train_name, speak_model_id, builtin_speakers)
            record = self._record(
                package_dir,
                train_name,
                train_model_id,
                speak_model_id,
                tokenizer_type,
                tts_model_type,
            )
            self._write_meta(record, slot_id, adapter_type, lora_rank)
            index = self._load_index_locked()
            index["voices"].append(record.to_payload())
            ensure_active()
            _write_json_atomic(self.index_path, index)
            return record

    def _assert_available_locked(
        self,
        normalized: str,
        train_name: str,
        speak_model_id: Optional[str],
        builtin_speakers: Optional[Iterable[str]],
    ) -> None:
        if not normalized:
            raise ValueError("训练名称不能为空")
        builtin = {str(item).strip().lower() for item in builtin_speakers or [] if str(item).strip()}
        if normalized in builtin:
            raise ValueError(f"训练名称与内置音色冲突：{train_name}")
        if self._find_by_train_name_locked(normalized, speak_model_id=speak_model_id) is not None:
            raise ValueError(f"训练名称已存在：{train_name}")

    def _record(
        self,
        target_dir: Path,
        train_name: str,
        train_model_id: str,
        speak_model_id: str,
        tokenizer_type: str,
        tts_model_type: str,
    ) -> VoiceRecord:
        return VoiceRecord(
            voice_id=target_dir.name,
            train_name=train_name,
            train_model_id=train_model_id,
            speak_model_id=speak_model_id,
            path=str(target_dir),
            enabled=True,
            created_at=datetime.now().isoformat(),
            tokenizer_type=tokenizer_type,
            tts_model_type=tts_model_type,
        )

    def _write_meta(self, record: VoiceRecord, slot_id: int, adapter_type: str, lora_rank: int) -> None:
        meta = {
            "schemaVersion": 1,
            "voiceId": record.voice_id,
            "trainName": record.train_name,
            "trainModelId": record.train_model_id,
            "speakModelId": record.speak_model_id,
            "path": record.path,
            "enabled": record.enabled,
            "createdAt": record.created_at,
            "tokenizerType": record.tokenizer_type,
            "ttsModelType": record.tts_model_type,
            "slotId": slot_id,
            "adapterType": adapter_type,
            "loraRank": lora_rank,
        }
        _write_json_atomic(Path(record.path) / "meta.json", meta)

    def delete(self, voice_id: str) -> VoiceRecord:
        voice_id = voice_id.strip()
        if not voice_id:
            raise ValueError("voiceId must not be empty")

        with self._lock:
            index = self._load_index_locked()
            remaining: list[dict[str, Any]] = []
            removed: Optional[VoiceRecord] = None
            for payload in index["voices"]:
                record = VoiceRecord.from_payload(payload)
                if record.voice_id == voice_id:
                    removed = record
                    continue
                remaining.append(payload)
            if removed is None:
                raise FileNotFoundError(f"Voice not found: {voice_id}")
            voice_dir = Path(removed.path).resolve()
            if voice_dir != self.train_dir / removed.voice_id:
                raise ValueError(f"Voice path does not match voiceId: {voice_id}")
            deleting_dir = self.train_dir / f".{voice_id}.deleting"
            if deleting_dir.exists():
                raise FileExistsError(f"Voice deletion is already in progress: {voice_id}")
            if not voice_dir.is_dir():
                raise FileNotFoundError(f"Voice package not found: {voice_id}")
            voice_dir.replace(deleting_dir)
            index["voices"] = remaining
            try:
                _write_json_atomic(self.index_path, index)
            except Exception:
                if deleting_dir.exists():
                    deleting_dir.replace(voice_dir)
                raise

        if deleting_dir.exists():
            shutil.rmtree(deleting_dir)
        return removed

    def _load_index_locked(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            raise FileNotFoundError("Voice registry not found")
        payload = _read_json(self.index_path)
        if not isinstance(payload, dict) or set(payload) != {"schemaVersion", "voices"}:
            raise ValueError("Voice registry has invalid fields")
        if payload["schemaVersion"] != 1:
            raise ValueError(f"Unsupported voice registry schema: {payload['schemaVersion']}")
        voices = payload["voices"]
        if not isinstance(voices, list):
            raise ValueError("Voice registry voices must be an array")
        for item in voices:
            if not isinstance(item, dict):
                raise ValueError("Voice registry entries must be objects")
            VoiceRecord.from_payload(item)
        return payload

    def _find_by_voice_id_locked(self, voice_id: str) -> Optional[VoiceRecord]:
        index = self._load_index_locked()
        for payload in index["voices"]:
            record = VoiceRecord.from_payload(payload)
            if record.voice_id == voice_id:
                return record
        return None

    def _find_by_train_name_locked(self, normalized_name: str, *, speak_model_id: Optional[str]) -> Optional[VoiceRecord]:
        index = self._load_index_locked()
        for payload in index["voices"]:
            record = VoiceRecord.from_payload(payload)
            if not record.enabled:
                continue
            if speak_model_id is not None and record.speak_model_id != speak_model_id:
                continue
            if record.train_name.strip().lower() == normalized_name:
                return record
        return None

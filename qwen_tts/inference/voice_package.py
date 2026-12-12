from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors.torch import load_file, save_file

from .lora_adapter import inject_lora_adapters, collect_lora_state_dict, load_lora_state_dict


VOICE_WEIGHTS_FILENAME = "speaker.safetensors"
SPEAKER_EMBEDDING_KEY = "speaker_embedding"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


@dataclass(frozen=True)
class VoicePackageConfig:
    schema_version: int
    train_name: str
    slot_id: int
    speak_model_id: str
    tokenizer_type: str
    tts_model_type: str
    adapter_type: str
    lora_rank: int

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "VoicePackageConfig":
        required_fields = {
            "schemaVersion",
            "trainName",
            "slotId",
            "speakModelId",
            "tokenizerType",
            "ttsModelType",
            "adapterType",
            "loraRank",
        }
        if not required_fields.issubset(payload):
            raise ValueError("Voice package metadata is incomplete")
        if payload["schemaVersion"] != 1:
            raise ValueError(f"Unsupported voice package schema: {payload['schemaVersion']}")
        if type(payload["slotId"]) is not int or type(payload["loraRank"]) is not int:
            raise ValueError("Voice package slotId and loraRank must be integers")
        text_fields = required_fields - {"schemaVersion", "slotId", "loraRank"}
        if any(not isinstance(payload[field], str) or not payload[field].strip() for field in text_fields):
            raise ValueError("Voice package text fields must be non-empty strings")
        return cls(
            schema_version=payload["schemaVersion"],
            train_name=payload["trainName"],
            slot_id=payload["slotId"],
            speak_model_id=payload["speakModelId"],
            tokenizer_type=payload["tokenizerType"],
            tts_model_type=payload["ttsModelType"],
            adapter_type=payload["adapterType"],
            lora_rank=payload["loraRank"],
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "trainName": self.train_name,
            "slotId": self.slot_id,
            "speakModelId": self.speak_model_id,
            "tokenizerType": self.tokenizer_type,
            "ttsModelType": self.tts_model_type,
            "adapterType": self.adapter_type,
            "loraRank": self.lora_rank,
        }


@dataclass(frozen=True)
class VoicePackage:
    root_dir: Path
    config: VoicePackageConfig

    @property
    def model_dir(self) -> Path:
        return self.root_dir / "model"

    @property
    def weights_path(self) -> Path:
        return self.model_dir / VOICE_WEIGHTS_FILENAME

    def load_tensors(self) -> dict[str, torch.Tensor]:
        return load_file(str(self.weights_path), device="cpu")

    @classmethod
    def load(cls, root_dir: Path) -> "VoicePackage":
        root_dir = root_dir.resolve()
        payload = _read_json(root_dir / "meta.json", default=None)
        if not isinstance(payload, dict):
            raise FileNotFoundError("Voice package metadata not found")
        return cls(root_dir=root_dir, config=VoicePackageConfig.from_payload(payload))


def save_voice_package(
    *,
    output_dir: Path,
    train_name: str,
    speak_model_id: str,
    tokenizer_type: str,
    tts_model_type: str,
    speaker_embedding: torch.Tensor,
    lora_state_dict: dict[str, torch.Tensor],
    slot_id: int = 3000,
    lora_rank: int = 16,
) -> VoicePackage:
    model_dir = _ensure_dir(output_dir.resolve() / "model")
    tensors = {
        SPEAKER_EMBEDDING_KEY: speaker_embedding.detach().cpu().clone(),
        **{key: value.detach().cpu().clone() for key, value in lora_state_dict.items()},
    }
    save_file(tensors, str(model_dir / VOICE_WEIGHTS_FILENAME))
    config = VoicePackageConfig(
        schema_version=1,
        train_name=train_name,
        slot_id=slot_id,
        speak_model_id=speak_model_id,
        tokenizer_type=tokenizer_type,
        tts_model_type=tts_model_type,
        adapter_type="lora",
        lora_rank=lora_rank,
    )
    return VoicePackage(root_dir=output_dir.resolve(), config=config)


@contextmanager
def activate_voice_package(model, package: VoicePackage) -> Iterator[None]:
    package_tensors = package.load_tensors()
    speaker_embedding = package_tensors.get(SPEAKER_EMBEDDING_KEY)
    if speaker_embedding is None:
        raise ValueError(f"Voice package is missing tensor: {SPEAKER_EMBEDDING_KEY}")

    inject_lora_adapters(model.talker, rank=package.config.lora_rank, alpha=package.config.lora_rank)
    previous_lora_state = collect_lora_state_dict(model.talker)
    package_lora_state = {
        key: value
        for key, value in package_tensors.items()
        if key != SPEAKER_EMBEDDING_KEY
    }

    input_embeddings = model.talker.get_input_embeddings()
    slot_id = int(package.config.slot_id)
    previous_slot = input_embeddings.weight[slot_id].detach().cpu().clone()
    previous_spk_id = dict(getattr(model.config.talker_config, "spk_id", {}) or {})
    previous_spk_is_dialect = dict(getattr(model.config.talker_config, "spk_is_dialect", {}) or {})
    previous_supported_speakers = getattr(model, "supported_speakers", None)

    with torch.no_grad():
        input_embeddings.weight[slot_id].copy_(
            speaker_embedding.to(
                device=input_embeddings.weight.device,
                dtype=input_embeddings.weight.dtype,
            )
        )
    load_lora_state_dict(model.talker, package_lora_state)
    model.config.talker_config.spk_id = dict(previous_spk_id)
    model.config.talker_config.spk_id[package.config.train_name.lower()] = slot_id
    model.config.talker_config.spk_is_dialect = dict(previous_spk_is_dialect)
    model.config.talker_config.spk_is_dialect[package.config.train_name.lower()] = False
    if previous_supported_speakers is not None:
        model.supported_speakers = model.config.talker_config.spk_id.keys()

    try:
        yield
    finally:
        with torch.no_grad():
            input_embeddings.weight[slot_id].copy_(
                previous_slot.to(
                    device=input_embeddings.weight.device,
                    dtype=input_embeddings.weight.dtype,
                )
            )
        load_lora_state_dict(model.talker, previous_lora_state)
        model.config.talker_config.spk_id = previous_spk_id
        model.config.talker_config.spk_is_dialect = previous_spk_is_dialect
        if previous_supported_speakers is not None:
            model.supported_speakers = previous_supported_speakers

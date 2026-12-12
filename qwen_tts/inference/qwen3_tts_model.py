# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import base64
import io
import urllib.request
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoConfig, AutoModel, AutoProcessor

from ..core.models import (
    Qwen3TTSConfig,
    Qwen3TTSForConditionalGeneration,
    Qwen3TTSProcessor,
    register_qwen3_tts_auto_classes,
)
from .lora_adapter import inject_lora_adapters
from .voice_package import VoicePackage, activate_voice_package
from .voice_registry import VoiceRegistry
from .voice_router import resolve_speaker_route
from ..path_utils import resolve_pretrained_model_ref

PYTORCH_INSTALL_URL = "https://pytorch.org/get-started/locally/"
FLASH_ATTN_DOC_URL = "https://github.com/Dao-AILab/flash-attention"
DEFAULT_GENERATION_MAX_NEW_TOKENS = 2048
DEFAULT_GENERATION_TEMPERATURE = 0.9
DEFAULT_GENERATION_TOP_P = 1.0
DEFAULT_GENERATION_REPETITION_PENALTY = 1.05
LEGACY_GENERATION_KWARGS = {
    "do_sample",
    "top_k",
    "subtalker_dosample",
    "subtalker_top_k",
    "subtalker_top_p",
    "subtalker_temperature",
}

LANGUAGE_ALIASES = {
    "auto": {"auto", "自动"},
    "chinese": {"chinese", "中文", "汉语", "普通话", "mandarin"},
    "english": {"english", "英文", "英语"},
    "japanese": {"japanese", "日语", "日文"},
    "korean": {"korean", "韩语", "韩文"},
    "german": {"german", "德语", "德文"},
    "french": {"french", "法语", "法文"},
    "russian": {"russian", "俄语", "俄文"},
    "portuguese": {"portuguese", "葡萄牙语", "葡语"},
    "spanish": {"spanish", "西班牙语", "西语"},
    "italian": {"italian", "意大利语", "意语"},
    "beijing_dialect": {
        "beijing_dialect",
        "beijing dialect",
        "北京话",
        "北京方言",
        "北京腔",
        "京片子",
    },
    "sichuan_dialect": {
        "sichuan_dialect",
        "sichuan dialect",
        "四川话",
        "四川方言",
        "川话",
        "成都话",
    },
}

CUSTOM_VOICE_DIALECT_ALIASES = {
    "beijing_dialect": {
        "beijing_dialect",
        "beijing dialect",
        "北京话",
        "北京方言",
        "北京腔",
        "京片子",
    },
    "sichuan_dialect": {
        "sichuan_dialect",
        "sichuan dialect",
        "四川话",
        "四川方言",
        "川话",
        "成都话",
    },
}

AudioLike = Union[
    str,                     # wav path, URL, base64
    np.ndarray,              # waveform (requires sr)
    Tuple[np.ndarray, int],  # (waveform, sr)
]

MaybeList = Union[Any, List[Any]]


@dataclass
class VoiceClonePromptItem:
    """
    Container for one sample's voice-clone prompt information that can be fed to the model.

    Fields are aligned with `Qwen3TTSForConditionalGeneration.generate(..., voice_clone_prompt=...)`.
    """
    ref_code: Optional[torch.Tensor]                 # (T, Q) or (T,) depending on tokenizer 25Hz/12Hz
    ref_spk_embedding: torch.Tensor                  # (D,)
    x_vector_only_mode: bool
    icl_mode: bool
    ref_text: Optional[str] = None


class Qwen3TTSModel:
    """
    A HuggingFace-style wrapper for Qwen3 TTS models (CustomVoice/VoiceDesign/Base) that provides:
      - from_pretrained() initialization via AutoModel/AutoProcessor
      - generation APIs for:
          * CustomVoice: generate_custom_voice()
          * VoiceDesign: generate_voice_design()
          * Base: generate_voice_clone() + create_voice_clone_prompt()
      - consistent output: (wavs: List[np.ndarray], sample_rate: int)

    Notes:
      - This wrapper expects the underlying model class to be `Qwen3TTSForConditionalGeneration`
      - Language / speaker validation is done via model methods:
          model.get_supported_languages(), model.get_supported_speakers()
    """

    def __init__(
        self,
        model: Qwen3TTSForConditionalGeneration,
        processor,
        *,
        base_model_id: Optional[str] = None,
    ):
        self.model = model
        self.processor = processor
        self.base_model_id = str(base_model_id) if base_model_id else None
        self.voice_registry: Optional[VoiceRegistry] = None
        builtin = getattr(model, "get_supported_speakers", None)
        raw_builtin = builtin() if callable(builtin) else None
        self._builtin_speakers = [str(item) for item in (raw_builtin or []) if str(item).strip()]

        self.device = getattr(model, "device", None)
        if self.device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        **kwargs,
    ) -> "Qwen3TTSModel":
        """
        Load a Qwen3 TTS model and its processor in HuggingFace `from_pretrained` style.

        This method:
          1) Loads config via AutoConfig (so your side can register model_type -> config/model).
          2) Loads the model via AutoModel.from_pretrained(...), forwarding `kwargs` unchanged.
          3) Loads the processor via AutoProcessor.from_pretrained(model_path).
        Args:
            pretrained_model_name_or_path (str):
                HuggingFace repo id or local directory of the model.
            **kwargs:
                Forwarded as-is into `AutoModel.from_pretrained(...)`.
                Typical examples: device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="flash_attention_2".

        Returns:
            Qwen3TTSModel:
                Wrapper instance containing `model` and `processor`.
        """
        models_dir = kwargs.pop("models_dir", None)
        resolved_model_ref = resolve_pretrained_model_ref(pretrained_model_name_or_path, models_dir=models_dir)
        requested_attn_implementation = kwargs.get("attn_implementation")
        if requested_attn_implementation == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "`flash_attention_2` was requested, but the `flash_attn` package is not installed. "
                    f"Please install `flash_attn` in the current environment. See: {FLASH_ATTN_DOC_URL}"
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    f"`flash_attn` is installed but failed to import: {type(exc).__name__}: {exc}. "
                    f"Please fix the installation in the current environment. See: {FLASH_ATTN_DOC_URL}"
                ) from exc
        if kwargs.get("device_map") is not None:
            try:
                import accelerate  # noqa: F401
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "Loading Qwen3-TTS with `device_map` requires `accelerate`, which is not installed by default. "
                    f"Install a PyTorch build that matches your machine from {PYTORCH_INSTALL_URL}, "
                    "then install the inference dependencies with: pip install -e \".[inference]\""
                ) from exc

        register_qwen3_tts_auto_classes()

        model = AutoModel.from_pretrained(resolved_model_ref, **kwargs)
        if not isinstance(model, Qwen3TTSForConditionalGeneration):
            raise TypeError(
                f"AutoModel returned {type(model)}, expected Qwen3TTSForConditionalGeneration. "
            )

        processor = AutoProcessor.from_pretrained(
            resolved_model_ref,
            fix_mistral_regex=True,
            local_files_only=kwargs.get("local_files_only", False),
        )

        return cls(
            model=model,
            processor=processor,
            base_model_id=pretrained_model_name_or_path,
        )

    def bind_voice_registry(
        self,
        voice_registry: Optional[VoiceRegistry],
        *,
        base_model_id: Optional[str] = None,
    ) -> None:
        inject_lora_adapters(self.model.talker, rank=16, alpha=16)
        self.voice_registry = voice_registry
        if base_model_id:
            self.base_model_id = str(base_model_id)

    def _supported_languages_set(self) -> Optional[set]:
        langs = getattr(self.model, "get_supported_languages", None)
        if callable(langs):
            v = langs()
            if v is None:
                return None
            return set([str(x).lower() for x in v])
        return None

    def _supported_speakers_set(self) -> Optional[set]:
        supported = {str(item).lower() for item in self._builtin_speakers}
        if self.voice_registry is not None and self.base_model_id:
            for record in self.voice_registry.list(speak_model_id=self.base_model_id):
                supported.add(record.train_name.lower())
        return supported or None

    def _builtin_speakers_set(self) -> set[str]:
        return {str(item).lower() for item in self._builtin_speakers}

    def _validate_languages(self, languages: List[str]) -> None:
        """
        Validate that requested languages are supported by the model.

        Args:
            languages (List[str]): Language names for each sample.

        Raises:
            ValueError: If any language is not supported.
        """
        supported = self._supported_languages_set()
        if supported is None:
            return

        bad = []
        for lang in languages:
            normalized_lang = self._normalize_language(lang)
            if lang is None:
                bad.append(lang)
                continue
            if str(normalized_lang).lower() not in supported:
                bad.append(lang)
        if bad:
            raise ValueError(f"Unsupported languages: {bad}. Supported: {sorted(supported)}")

    def _normalize_language(self, language: Optional[str]) -> Optional[str]:
        if language is None:
            return None
        key = str(language).strip().lower()
        if not key:
            return language
        for canonical, aliases in LANGUAGE_ALIASES.items():
            if key == canonical or key in aliases:
                return canonical
        return language

    def _normalize_custom_voice_dialect(self, dialect: Optional[str]) -> Optional[str]:
        if dialect is None:
            return None
        key = str(dialect).strip().lower()
        if not key:
            return None
        for canonical, aliases in CUSTOM_VOICE_DIALECT_ALIASES.items():
            if key == canonical or key in aliases:
                return canonical
        return str(dialect).strip()

    def _validate_custom_voice_dialects(self, dialects: List[Optional[str]]) -> None:
        bad = []
        for dialect in dialects:
            if dialect is None:
                continue
            normalized = self._normalize_custom_voice_dialect(dialect)
            if normalized not in CUSTOM_VOICE_DIALECT_ALIASES:
                bad.append(dialect)
        if bad:
            raise ValueError(
                "Unsupported custom voice dialects: "
                f"{bad}. Supported: {sorted(CUSTOM_VOICE_DIALECT_ALIASES)}"
            )

    def _validate_speakers(self, speakers: List[Optional[str]]) -> None:
        """
        Validate that requested speakers are supported by the Instruct model.

        Args:
            speakers (List[Optional[str]]): Speaker names for each sample.

        Raises:
            ValueError: If any speaker is not supported.
        """
        supported = self._supported_speakers_set()
        if supported is None:
            return

        bad = []
        for spk in speakers:
            if spk is None or spk == "":
                continue
            if str(spk).lower() not in supported:
                bad.append(spk)
        if bad:
            raise ValueError(f"Unsupported speakers: {bad}. Supported: {sorted(supported)}")

    def _is_probably_base64(self, s: str) -> bool:
        if s.startswith("data:audio"):
            return True
        if ("/" not in s and "\\" not in s) and len(s) > 256:
            return True
        return False

    def _is_url(self, s: str) -> bool:
        try:
            u = urlparse(s)
            return u.scheme in ("http", "https") and bool(u.netloc)
        except Exception:
            return False

    def _decode_base64_to_wav_bytes(self, b64: str) -> bytes:
        if "," in b64 and b64.strip().startswith("data:"):
            b64 = b64.split(",", 1)[1]
        return base64.b64decode(b64)

    def _load_audio_to_np(self, x: str) -> Tuple[np.ndarray, int]:
        if self._is_url(x):
            with urllib.request.urlopen(x) as resp:
                audio_bytes = resp.read()
            with io.BytesIO(audio_bytes) as f:
                audio, sr = sf.read(f, dtype="float32", always_2d=False)
        elif self._is_probably_base64(x):
            wav_bytes = self._decode_base64_to_wav_bytes(x)
            with io.BytesIO(wav_bytes) as f:
                audio, sr = sf.read(f, dtype="float32", always_2d=False)
        else:
            audio, sr = librosa.load(x, sr=None, mono=True)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)

        return audio.astype(np.float32), int(sr)

    def _normalize_audio_inputs(self, audios: Union[AudioLike, List[AudioLike]]) -> List[Tuple[np.ndarray, int]]:
        """
        Normalize audio inputs into a list of (waveform, sr).

        Supported forms:
          - str: wav path / URL / base64 audio string
          - (np.ndarray, sr): waveform + sampling rate
          - list of the above

        Args:
            audios:
                Audio input(s).

        Returns:
            List[Tuple[np.ndarray, int]]:
                List of (float32 waveform, original sr).

        Raises:
            ValueError: If a numpy waveform is provided without sr.
        """
        if isinstance(audios, list):
            items = audios
        else:
            items = [audios]

        out: List[Tuple[np.ndarray, int]] = []
        for a in items:
            if isinstance(a, str):
                out.append(self._load_audio_to_np(a))
            elif isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], np.ndarray):
                out.append((a[0].astype(np.float32), int(a[1])))
            elif isinstance(a, np.ndarray):
                raise ValueError("For numpy waveform input, pass a tuple (audio, sr).")
            else:
                raise TypeError(f"Unsupported audio input type: {type(a)}")
        for i, a in enumerate(out):
            if a[0].ndim > 1:
                a[0] = np.mean(a[0], axis=-1).astype(np.float32)
                out[i] = (a[0], a[1])
        return out

    def _ensure_list(self, x: MaybeList) -> List[Any]:
        return x if isinstance(x, list) else [x]

    def _build_assistant_text(self, text: str) -> str:
        return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def _build_ref_text(self, text: str) -> str:
        return f"<|im_start|>assistant\n{text}<|im_end|>\n"

    def _build_instruct_text(self, instruct: str) -> str:
        return f"<|im_start|>user\n{instruct}<|im_end|>\n"

    def _tokenize_texts(self, texts: List[str]) -> List[torch.Tensor]:
        input_ids = []
        for text in texts:
            input = self.processor(text=text, return_tensors="pt", padding=True)
            input_id = input["input_ids"].to(self.device)
            input_id = input_id.unsqueeze(0) if input_id.dim() == 1 else input_id
            input_ids.append(input_id)
        return input_ids

    def _merge_generate_kwargs(
        self,
        max_new_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        temperature: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Merge supported generation arguments with fixed defaults.

        Args:
            max_new_tokens, top_p, temperature, repetition_penalty:
                Supported advanced generation parameters.
            **kwargs:
                Other arguments forwarded to model.generate().

        Returns:
            Dict[str, Any]: Final kwargs to pass into model.generate().
        """
        legacy_kwargs = sorted(key for key in kwargs if key in LEGACY_GENERATION_KWARGS)
        if legacy_kwargs:
            raise TypeError(
                "Unsupported legacy generation kwargs: "
                + ", ".join(legacy_kwargs)
                + ". Only max_new_tokens, temperature, top_p, repetition_penalty are supported."
            )

        merged = dict(kwargs)
        merged.update(
            do_sample=True,
            max_new_tokens=(
                DEFAULT_GENERATION_MAX_NEW_TOKENS
                if max_new_tokens is None
                else max_new_tokens
            ),
            temperature=(
                DEFAULT_GENERATION_TEMPERATURE if temperature is None else temperature
            ),
            top_p=DEFAULT_GENERATION_TOP_P if top_p is None else top_p,
            repetition_penalty=(
                DEFAULT_GENERATION_REPETITION_PENALTY
                if repetition_penalty is None
                else repetition_penalty
            ),
        )
        return merged

    # voice clone model
    @torch.inference_mode()
    def create_voice_clone_prompt(
        self,
        ref_audio: Union[AudioLike, List[AudioLike]],
        ref_text: Optional[Union[str, List[Optional[str]]]] = None,
        x_vector_only_mode: Union[bool, List[bool]] = False,
    ) -> List[VoiceClonePromptItem]:
        """
        Build voice-clone prompt items from reference audio (and optionally reference text) using Base model.

        Modes:
          - x_vector_only_mode=True:
              Only speaker embedding is used to clone voice; ref_text/ref_code are ignored.
              This is mutually exclusive with ICL.
          - x_vector_only_mode=False:
              ICL mode is enabled automatically (icl_mode=True). In this case ref_text is required,
              because the model continues/conditions on the reference text + reference speech codes.

        Batch behavior:
          - ref_audio can be a single item or a list.
          - ref_text and x_vector_only_mode can be scalars or lists.
          - If any of them are lists with length > 1, lengths must match.

        Audio input:
          - str: local wav path / URL / base64
          - (np.ndarray, sr): waveform + sampling rate

        Args:
            ref_audio:
                Reference audio(s) used to extract:
                  - ref_code via `model.speech_tokenizer.encode(...)`
                  - ref_spk_embedding via `model.extract_speaker_embedding(...)` (resampled to 24k)
            ref_text:
                Reference transcript(s). Required when x_vector_only_mode=False (ICL mode).
            x_vector_only_mode:
                Whether to use speaker embedding only. If False, ICL mode will be used.

        Returns:
            List[VoiceClonePromptItem]:
                List of prompt items that can be converted into `voice_clone_prompt` dict.

        Raises:
            ValueError:
                - If x_vector_only_mode=False but ref_text is missing.
                - If batch lengths mismatch.
        """
        if self.model.tts_model_type != "base":
            raise ValueError(
                f"model with \ntokenizer_type: {self.model.tokenizer_type}\n"
                f"tts_model_size: {self.model.tts_model_size}\n"
                f"tts_model_type: {self.model.tts_model_type}\n"
                "does not support create_voice_clone_prompt, Please check Model Card or Readme for more details."
            )
        
        ref_audio_list = self._ensure_list(ref_audio)
        ref_text_list = self._ensure_list(ref_text) if isinstance(ref_text, list) else ([ref_text] * len(ref_audio_list))
        xvec_list = self._ensure_list(x_vector_only_mode) if isinstance(x_vector_only_mode, list) else ([x_vector_only_mode] * len(ref_audio_list))

        if len(ref_text_list) != len(ref_audio_list) or len(xvec_list) != len(ref_audio_list):
            raise ValueError(
                f"Batch size mismatch: ref_audio={len(ref_audio_list)}, ref_text={len(ref_text_list)}, x_vector_only_mode={len(xvec_list)}"
            )

        normalized = self._normalize_audio_inputs(ref_audio_list)

        ref_wavs_for_code: List[np.ndarray] = []
        ref_sr_for_code: List[int] = []
        for wav, sr in normalized:
            ref_wavs_for_code.append(wav)
            ref_sr_for_code.append(sr)

        if len(set(ref_sr_for_code)) == 1:
            enc = self.model.speech_tokenizer.encode(ref_wavs_for_code, sr=ref_sr_for_code[0])
            ref_codes = enc.audio_codes
        else:
            ref_codes = []
            for wav, sr in normalized:
                ref_codes.append(self.model.speech_tokenizer.encode(wav, sr=sr).audio_codes[0])

        items: List[VoiceClonePromptItem] = []
        for i, ((wav, sr), code, rtext, xvec_only) in enumerate(zip(normalized, ref_codes, ref_text_list, xvec_list)):
            if not xvec_only:
                if rtext is None or rtext == "":
                    raise ValueError(f"ref_text is required when x_vector_only_mode=False (ICL mode). Bad index={i}")

            wav_resample = wav
            if sr != self.model.speaker_encoder_sample_rate:
                wav_resample = librosa.resample(y=wav_resample.astype(np.float32), 
                                           orig_sr=int(sr), 
                                           target_sr=self.model.speaker_encoder_sample_rate)

            spk_emb = self.model.extract_speaker_embedding(audio=wav_resample,
                                                           sr=self.model.speaker_encoder_sample_rate)

            items.append(
                VoiceClonePromptItem(
                    ref_code=None if xvec_only else code,
                    ref_spk_embedding=spk_emb,
                    x_vector_only_mode=bool(xvec_only),
                    icl_mode=bool(not xvec_only),
                    ref_text=rtext,
                )
            )
        return items

    def _prompt_items_to_voice_clone_prompt(self, items: List[VoiceClonePromptItem]) -> Dict[str, Any]:
        return dict(
            ref_code=[it.ref_code for it in items],
            ref_spk_embedding=[it.ref_spk_embedding for it in items],
            x_vector_only_mode=[it.x_vector_only_mode for it in items],
            icl_mode=[it.icl_mode for it in items],
        )

    # voice clone model
    @torch.no_grad()
    def generate_voice_clone(
        self,
        text: Union[str, List[str]],
        language: Union[str, List[str]] = None,
        ref_audio: Optional[Union[AudioLike, List[AudioLike]]] = None,
        ref_text: Optional[Union[str, List[Optional[str]]]] = None,
        x_vector_only_mode: Union[bool, List[bool]] = False,
        voice_clone_prompt: Optional[Union[Dict[str, Any], List[VoiceClonePromptItem]]] = None,
        non_streaming_mode: bool = False,
        **kwargs,
    ) -> Tuple[List[np.ndarray], int]:
        """
        Voice clone speech using the Base model.

        You can provide either:
          - (ref_audio, ref_text, x_vector_only_mode) and let this method build the prompt, OR
          - `VoiceClonePromptItem` returned by `create_voice_clone_prompt`, OR
          - a list of `VoiceClonePromptItem` returned by `create_voice_clone_prompt`.
        
        `ref_audio` Supported forms:
        - str: wav path / URL / base64 audio string
        - (np.ndarray, sr): waveform + sampling rate
        - list of the above

        Input flexibility:
          - text/language can be scalar or list.
          - prompt can be single or batch.
          - If batch mode (len(text)>1), lengths must match.

        Args:
            text:
                Text(s) to synthesize.
            language:
                Language(s) for each sample.
            ref_audio:
                Reference audio(s) for prompt building. Required if voice_clone_prompt is not provided.
            ref_text:
                Reference text(s) used for ICL mode (required when x_vector_only_mode=False).
            x_vector_only_mode:
                If True, only speaker embedding is used (ignores ref_text/ref_code).
                If False, ICL mode is used automatically.
            voice_clone_prompt:
                list[VoiceClonePromptItem] from `create_voice_clone_prompt`.
            non_streaming_mode:
                Using non-streaming text input, this option currently only simulates streaming text input when set to `false`, 
                rather than enabling true streaming input or streaming generation.
            top_p:
                Top-p sampling parameter.
            temperature:
                Sampling temperature; higher => more random.
            repetition_penalty:
                Penalty to reduce repeated tokens/codes.
            max_new_tokens:
                Maximum number of new codec tokens to generate.
            **kwargs:
                Additional keyword arguments forwarded to the underlying
                `Qwen3TTSForConditionalGeneration.generate(...)`.
                Legacy sampling kwargs such as `top_k` and `subtalker_*` are rejected.

        Returns:
            Tuple[List[np.ndarray], int]:
                (wavs, sample_rate)

        Raises:
            ValueError:
                If batch sizes mismatch or required prompt inputs are missing.
        """
        if self.model.tts_model_type != "base":
            raise ValueError(
                f"model with \ntokenizer_type: {self.model.tokenizer_type}\n"
                f"tts_model_size: {self.model.tts_model_size}\n"
                f"tts_model_type: {self.model.tts_model_type}\n"
                "does not support generate_voice_clone, Please check Model Card or Readme for more details."
            )
        
        texts = self._ensure_list(text)
        languages = self._ensure_list(language) if isinstance(language, list) else ([language] * len(texts) if language is not None else ["Auto"] * len(texts))
        if len(languages) == 1 and len(texts) > 1:
            languages = languages * len(texts)
        if len(texts) != len(languages):
            raise ValueError(f"Batch size mismatch: text={len(texts)}, language={len(languages)}")
        languages = [self._normalize_language(lang) for lang in languages]

        self._validate_languages(languages)

        if voice_clone_prompt is None:
            if ref_audio is None:
                raise ValueError("Either `voice_clone_prompt` or `ref_audio` must be provided.")
            prompt_items = self.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text, x_vector_only_mode=x_vector_only_mode)
            if len(prompt_items) == 1 and len(texts) > 1:
                prompt_items = prompt_items * len(texts)
            if len(prompt_items) != len(texts):
                raise ValueError(f"Batch size mismatch: prompt={len(prompt_items)}, text={len(texts)}")
            voice_clone_prompt_dict = self._prompt_items_to_voice_clone_prompt(prompt_items)
            ref_texts_for_ids = [it.ref_text for it in prompt_items]
        else:
            if isinstance(voice_clone_prompt, list):
                prompt_items = voice_clone_prompt
                if len(prompt_items) == 1 and len(texts) > 1:
                    prompt_items = prompt_items * len(texts)
                if len(prompt_items) != len(texts):
                    raise ValueError(f"Batch size mismatch: prompt={len(prompt_items)}, text={len(texts)}")
                voice_clone_prompt_dict = self._prompt_items_to_voice_clone_prompt(prompt_items)
                ref_texts_for_ids = [it.ref_text for it in prompt_items]
            else:
                voice_clone_prompt_dict = voice_clone_prompt
                ref_texts_for_ids = None

        input_texts = [self._build_assistant_text(t) for t in texts]
        input_ids = self._tokenize_texts(input_texts)

        ref_ids = None
        if ref_texts_for_ids is not None:
            ref_ids = []
            for i, rt in enumerate(ref_texts_for_ids):
                if rt is None or rt == "":
                    ref_ids.append(None)
                else:
                    ref_tok = self._tokenize_texts([self._build_ref_text(rt)])[0]
                    ref_ids.append(ref_tok)

        gen_kwargs = self._merge_generate_kwargs(**kwargs)

        talker_codes_list, _ = self.model.generate(
            input_ids=input_ids,
            ref_ids=ref_ids,
            voice_clone_prompt=voice_clone_prompt_dict,
            languages=languages,
            non_streaming_mode=non_streaming_mode,
            **gen_kwargs,
        )

        codes_for_decode = []
        for i, codes in enumerate(talker_codes_list):
            ref_code_list = voice_clone_prompt_dict.get("ref_code", None)
            if ref_code_list is not None and ref_code_list[i] is not None:
                codes_for_decode.append(torch.cat([ref_code_list[i].to(codes.device), codes], dim=0))
            else:
                codes_for_decode.append(codes)

        wavs_all, fs = self.model.speech_tokenizer.decode([{"audio_codes": c} for c in codes_for_decode])

        wavs_out: List[np.ndarray] = []
        for i, wav in enumerate(wavs_all):
            ref_code_list = voice_clone_prompt_dict.get("ref_code", None)
            if ref_code_list is not None and ref_code_list[i] is not None:
                ref_len = int(ref_code_list[i].shape[0])
                total_len = int(codes_for_decode[i].shape[0])
                cut = int(ref_len / max(total_len, 1) * wav.shape[0])
                wavs_out.append(wav[cut:])
            else:
                wavs_out.append(wav)

        return wavs_out, fs

    # voice design model
    @torch.no_grad()
    def generate_voice_design(
        self,
        text: Union[str, List[str]],
        instruct: Union[str, List[str]],
        language: Union[str, List[str]] = None,
        non_streaming_mode: bool = True,
        **kwargs,
    ) -> Tuple[List[np.ndarray], int]:
        """
        Generate speech with the VoiceDesign model using natural-language style instructions.

        Args:
            text:
                Text(s) to synthesize.
            language:
                Language(s) for each sample.
            instruct:
                Instruction(s) describing desired voice/style. Empty string is allowed (treated as no instruction).
            non_streaming_mode:
                Using non-streaming text input, this option currently only simulates streaming text input when set to `false`, 
                rather than enabling true streaming input or streaming generation.
            top_p:
                Top-p sampling parameter.
            temperature:
                Sampling temperature; higher => more random.
            repetition_penalty:
                Penalty to reduce repeated tokens/codes.
            max_new_tokens:
                Maximum number of new codec tokens to generate.
            **kwargs:
                Additional keyword arguments forwarded to the underlying
                `Qwen3TTSForConditionalGeneration.generate(...)`.
                Legacy sampling kwargs such as `top_k` and `subtalker_*` are rejected.

        Returns:
            Tuple[List[np.ndarray], int]:
                (wavs, sample_rate)
        """
        if self.model.tts_model_type != "voice_design":
            raise ValueError(
                f"model with \ntokenizer_type: {self.model.tokenizer_type}\n"
                f"tts_model_size: {self.model.tts_model_size}\n"
                f"tts_model_type: {self.model.tts_model_type}\n"
                "does not support generate_voice_design, Please check Model Card or Readme for more details."
            )
        
        texts = self._ensure_list(text)
        languages = self._ensure_list(language) if isinstance(language, list) else ([language] * len(texts) if language is not None else ["Auto"] * len(texts))
        instructs = self._ensure_list(instruct)

        if len(languages) == 1 and len(texts) > 1:
            languages = languages * len(texts)
        if len(instructs) == 1 and len(texts) > 1:
            instructs = instructs * len(texts)

        if not (len(texts) == len(languages) == len(instructs)):
            raise ValueError(f"Batch size mismatch: text={len(texts)}, language={len(languages)}, instruct={len(instructs)}")
        languages = [self._normalize_language(lang) for lang in languages]

        self._validate_languages(languages)

        input_ids = self._tokenize_texts([self._build_assistant_text(t) for t in texts])

        instruct_ids: List[Optional[torch.Tensor]] = []
        for ins in instructs:
            if ins is None or ins == "":
                instruct_ids.append(None)
            else:
                instruct_ids.append(self._tokenize_texts([self._build_instruct_text(ins)])[0])

        gen_kwargs = self._merge_generate_kwargs(**kwargs)

        talker_codes_list, _ = self.model.generate(
            input_ids=input_ids,
            instruct_ids=instruct_ids,
            languages=languages,
            non_streaming_mode=non_streaming_mode,
            **gen_kwargs,
        )

        wavs, fs = self.model.speech_tokenizer.decode([{"audio_codes": c} for c in talker_codes_list])
        return wavs, fs

    # custom voice model
    @torch.no_grad()
    def generate_custom_voice(
        self,
        text: Union[str, List[str]],
        speaker: Union[str, List[str]],
        language: Union[str, List[str]] = None,
        dialect: Optional[Union[str, List[Optional[str]]]] = None,
        instruct: Optional[Union[str, List[str]]] = None,
        non_streaming_mode: bool = True,
        **kwargs,
    ) -> Tuple[List[np.ndarray], int]:
        """
        Generate speech with the CustomVoice model using a predefined speaker id, optionally controlled by instruction text.

        Args:
            text:
                Text(s) to synthesize.
            language:
                Language(s) for each sample.
            dialect:
                Optional dialect control(s) for CustomVoice. Currently supported:
                `beijing_dialect`, `sichuan_dialect`.
            speaker:
                Speaker name(s). Will be validated against `model.get_supported_speakers()` (case-insensitive).
            instruct:
                Optional instruction(s). If None, treated as empty (no instruction).
            non_streaming_mode:
                Using non-streaming text input, this option currently only simulates streaming text input when set to `false`, 
                rather than enabling true streaming input or streaming generation.
            top_p:
                Top-p sampling parameter.
            temperature:
                Sampling temperature; higher => more random.
            repetition_penalty:
                Penalty to reduce repeated tokens/codes.
            max_new_tokens:
                Maximum number of new codec tokens to generate.
            **kwargs:
                Additional keyword arguments forwarded to the underlying
                `Qwen3TTSForConditionalGeneration.generate(...)`.
                Legacy sampling kwargs such as `top_k` and `subtalker_*` are rejected.

        Returns:
            Tuple[List[np.ndarray], int]:
                (wavs, sample_rate)

        Raises:
            ValueError:
                If any speaker/language is unsupported or batch sizes mismatch.
        """
        if self.model.tts_model_type != "custom_voice":
            raise ValueError(
                f"model with \ntokenizer_type: {self.model.tokenizer_type}\n"
                f"tts_model_size: {self.model.tts_model_size}\n"
                f"tts_model_type: {self.model.tts_model_type}\n"
                "does not support generate_custom_voice, Please check Model Card or Readme for more details."
            )

        texts = self._ensure_list(text)
        languages = (
            self._ensure_list(language)
            if isinstance(language, list)
            else ([language] * len(texts) if language is not None else ["Auto"] * len(texts))
        )
        dialects = (
            self._ensure_list(dialect)
            if isinstance(dialect, list)
            else ([dialect] * len(texts) if dialect is not None else [None] * len(texts))
        )
        speakers = self._ensure_list(speaker)
        if self.model.tts_model_size in "0b6":
            instruct = None
        instructs = (
            self._ensure_list(instruct)
            if isinstance(instruct, list)
            else ([instruct] * len(texts) if instruct is not None else [""] * len(texts))
        )

        if len(languages) == 1 and len(texts) > 1:
            languages = languages * len(texts)
        if len(dialects) == 1 and len(texts) > 1:
            dialects = dialects * len(texts)
        if len(speakers) == 1 and len(texts) > 1:
            speakers = speakers * len(texts)
        if len(instructs) == 1 and len(texts) > 1:
            instructs = instructs * len(texts)

        if not (len(texts) == len(languages) == len(dialects) == len(speakers) == len(instructs)):
            raise ValueError(
                "Batch size mismatch: "
                f"text={len(texts)}, language={len(languages)}, dialect={len(dialects)}, "
                f"speaker={len(speakers)}, instruct={len(instructs)}"
            )

        normalized_languages = [self._normalize_language(lang) for lang in languages]
        normalized_dialects = [self._normalize_custom_voice_dialect(item) for item in dialects]
        self._validate_languages(normalized_languages)
        self._validate_custom_voice_dialects(normalized_dialects)
        for language_name, dialect_name in zip(normalized_languages, normalized_dialects):
            if dialect_name is None:
                continue
            if language_name is not None and str(language_name).lower() not in {"auto", "chinese"}:
                raise ValueError(
                    "Custom voice dialect requires `language` to be `Chinese` or `Auto`, "
                    f"got `{language_name}` with dialect `{dialect_name}`"
                )
        self._validate_speakers(speakers)
        effective_languages = [
            dialect_name if dialect_name is not None else language_name
            for language_name, dialect_name in zip(normalized_languages, normalized_dialects)
        ]

        routes = [
            resolve_speaker_route(
                speaker=str(item),
                builtin_speakers=self._builtin_speakers,
                voice_registry=self.voice_registry,
                speak_model_id=self.base_model_id,
            )
            for item in speakers
        ]

        grouped_indexes: dict[str, list[int]] = {}
        for index, route in enumerate(routes):
            key = f"{route.kind}:{route.speaker.lower()}"
            grouped_indexes.setdefault(key, []).append(index)

        wavs_by_index: List[Optional[np.ndarray]] = [None] * len(texts)
        sample_rate: Optional[int] = None
        gen_kwargs = self._merge_generate_kwargs(**kwargs)
        for indexes in grouped_indexes.values():
            route = routes[indexes[0]]
            group_texts = [texts[idx] for idx in indexes]
            group_languages = [effective_languages[idx] for idx in indexes]
            group_speakers = [route.speaker for _ in indexes]
            group_instructs = [instructs[idx] for idx in indexes]

            package_context = nullcontext()
            if route.kind == "custom":
                assert route.record is not None
                package = VoicePackage.load(Path(route.record.path))
                package_context = activate_voice_package(self.model, package)

            with package_context:
                group_wavs, group_sr = self._generate_custom_voice_core(
                    texts=group_texts,
                    languages=group_languages,
                    speakers=group_speakers,
                    instructs=group_instructs,
                    non_streaming_mode=non_streaming_mode,
                    gen_kwargs=gen_kwargs,
                )
            if sample_rate is None:
                sample_rate = group_sr
            elif sample_rate != group_sr:
                raise RuntimeError("Mismatched sample rate while generating mixed speaker batch")
            for offset, wav in zip(indexes, group_wavs):
                wavs_by_index[offset] = wav

        if sample_rate is None:
            raise RuntimeError("Custom voice generation returned no audio")
        if any(wav is None for wav in wavs_by_index):
            raise RuntimeError("Custom voice batch result is incomplete")
        return [wav for wav in wavs_by_index if wav is not None], sample_rate

    def _generate_custom_voice_core(
        self,
        *,
        texts: List[str],
        languages: List[str],
        speakers: List[str],
        instructs: List[Optional[str]],
        non_streaming_mode: bool,
        gen_kwargs: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int]:
        input_ids = self._tokenize_texts([self._build_assistant_text(t) for t in texts])

        instruct_ids: List[Optional[torch.Tensor]] = []
        for ins in instructs:
            if ins is None or ins == "":
                instruct_ids.append(None)
            else:
                instruct_ids.append(self._tokenize_texts([self._build_instruct_text(ins)])[0])

        talker_codes_list, _ = self.model.generate(
            input_ids=input_ids,
            instruct_ids=instruct_ids,
            languages=languages,
            speakers=speakers,
            non_streaming_mode=non_streaming_mode,
            **gen_kwargs,
        )

        wavs, fs = self.model.speech_tokenizer.decode([{"audio_codes": c} for c in talker_codes_list])
        return wavs, fs


    def get_supported_speakers(self) -> Optional[List[str]]:
        """
        List supported speaker names for the current model.

        This is a convenience wrapper around `model.get_supported_speakers()`.
        If the underlying model does not expose speaker constraints (returns None),
        this method also returns None.

        Returns:
            Optional[List[str]]:
                - A sorted list of supported speaker names (lowercased), if available.
                - None if the model does not provide supported speakers.
        """
        supported = self._supported_speakers_set()
        if supported is None:
            return None
        return sorted(supported)

    def get_builtin_speakers(self) -> List[str]:
        return sorted({str(item) for item in self._builtin_speakers if str(item).strip()})


    def get_supported_languages(self) -> Optional[List[str]]:
        """
        List supported language names for the current model.

        This is a convenience wrapper around `model.get_supported_languages()`.
        If the underlying model does not expose language constraints (returns None),
        this method also returns None.

        Returns:
            Optional[List[str]]:
                - A sorted list of supported language names (lowercased), if available.
                - None if the model does not provide supported languages.
        """
        supported = self._supported_languages_set()
        if supported is None:
            return None
        return sorted(supported)

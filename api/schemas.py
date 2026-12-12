from __future__ import annotations

from typing import Annotated, Generic, Literal, Optional, TypeVar

from fastapi import File, Form, UploadFile
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from api.exceptions import BadRequestException

ResultT = TypeVar("ResultT")
NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BaseRequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ApiResponse(BaseModel, Generic[ResultT]):
    model_config = ConfigDict(extra="forbid")

    success: bool
    data: Optional[ResultT] = None
    message: Optional[str] = None


class HealthResult(BaseModel):
    status: Literal["healthy"]


class AudioResult(BaseModel):
    audioBase64: str
    mimeType: Literal["audio/wav"]
    sampleRate: int
    durationMs: int


class VoiceTrainingResult(BaseModel):
    voiceId: str
    trainName: str
    modelId: str


class VoiceItem(BaseModel):
    voiceType: Literal["builtin", "trained"]
    voiceId: str
    speaker: str
    supportedDialects: list[str]
    createdAt: str


class VoiceListResult(BaseModel):
    voices: list[VoiceItem]


class TranscriptionItem(BaseModel):
    text: str
    detectedLanguage: str


class TranscriptionResult(BaseModel):
    results: list[TranscriptionItem]


class GenerationOptionsModel(BaseRequestModel):
    seed: Annotated[int, Field(ge=0)]
    maxNewTokens: Annotated[int, Field(gt=0)]
    temperature: Annotated[float, Field(gt=0)]
    topP: Annotated[float, Field(gt=0, le=1)]
    repetitionPenalty: Annotated[float, Field(gt=0)]


class AudioRequestModel(GenerationOptionsModel):
    text: NonEmptyString
    language: NonEmptyString


class ModelBoundAudioRequestModel(AudioRequestModel):
    modelId: NonEmptyString


class VoiceDesignRequest(ModelBoundAudioRequestModel):
    instruct: NonEmptyString


class CustomVoiceRequest(ModelBoundAudioRequestModel):
    speaker: NonEmptyString
    instruct: Optional[NonEmptyString] = None
    dialect: Optional[NonEmptyString] = None


class CloneRequest:
    def __init__(
        self,
        modelId: Annotated[str, Form(min_length=1, pattern=r".*\S.*")],
        text: Annotated[str, Form(min_length=1, pattern=r".*\S.*")],
        language: Annotated[str, Form(min_length=1, pattern=r".*\S.*")],
        xVectorOnlyMode: Annotated[bool, Form()],
        seed: Annotated[int, Form(ge=0)],
        maxNewTokens: Annotated[int, Form(gt=0)],
        temperature: Annotated[float, Form(gt=0)],
        topP: Annotated[float, Form(gt=0, le=1)],
        repetitionPenalty: Annotated[float, Form(gt=0)],
        refAudio: Annotated[UploadFile, File()],
        refText: Annotated[Optional[str], Form()] = None,
    ):
        self.modelId = modelId.strip()
        self.text = text.strip()
        self.language = language.strip()
        self.refText = (refText or "").strip() or None
        self.xVectorOnlyMode = xVectorOnlyMode
        self.seed = seed
        self.maxNewTokens = maxNewTokens
        self.temperature = temperature
        self.topP = topP
        self.repetitionPenalty = repetitionPenalty
        self.refAudio = refAudio

    async def to_payload(self) -> dict:
        if not self.xVectorOnlyMode and not self.refText:
            raise BadRequestException("refText is required when xVectorOnlyMode is false")
        audio_bytes = await self.refAudio.read()
        if not audio_bytes:
            raise BadRequestException("refAudio must not be empty")
        return {
            "modelId": self.modelId,
            "text": self.text,
            "language": self.language,
            "refText": self.refText,
            "xVectorOnlyMode": self.xVectorOnlyMode,
            "seed": self.seed,
            "maxNewTokens": self.maxNewTokens,
            "temperature": self.temperature,
            "topP": self.topP,
            "repetitionPenalty": self.repetitionPenalty,
            "refAudioBytes": audio_bytes,
            "refAudioFilename": self.refAudio.filename,
        }


class TrainVoiceRequest:
    def __init__(
        self,
        modelId: Annotated[str, Form(min_length=1, pattern=r".*\S.*")],
        trainName: Annotated[str, Form(min_length=1, pattern=r".*\S.*")],
        sampleTexts: Annotated[list[NonEmptyString], Form(min_length=1)],
        batchSize: Annotated[int, Form(gt=0)],
        learningRate: Annotated[float, Form(gt=0)],
        numEpochs: Annotated[int, Form(gt=0)],
        refAudio: Annotated[UploadFile, File()],
        sampleAudios: Annotated[list[UploadFile], File(min_length=1)],
    ):
        self.modelId = modelId.strip()
        self.trainName = trainName.strip()
        self.sampleTexts = sampleTexts
        self.batchSize = batchSize
        self.learningRate = learningRate
        self.numEpochs = numEpochs
        self.refAudio = refAudio
        self.sampleAudios = sampleAudios

    async def to_payload(self) -> dict:
        if len(self.sampleAudios) != len(self.sampleTexts):
            raise BadRequestException("训练音频与文本的数量必须一致")

        samples = []
        for upload_file, sample_text in zip(self.sampleAudios, self.sampleTexts):
            audio_bytes = await upload_file.read()
            if not audio_bytes:
                raise BadRequestException("训练音频不能为空文件")
            samples.append(
                {
                    "audioBytes": audio_bytes,
                    "audioFilename": upload_file.filename,
                    "text": sample_text,
                }
            )

        ref_audio_bytes = await self.refAudio.read()
        if not ref_audio_bytes:
            raise BadRequestException("参考音频不能为空文件")
        return {
            "modelId": self.modelId,
            "trainName": self.trainName,
            "batchSize": self.batchSize,
            "learningRate": self.learningRate,
            "numEpochs": self.numEpochs,
            "samples": samples,
            "refAudioBytes": ref_audio_bytes,
            "refAudioFilename": self.refAudio.filename,
        }


class TranscribeRequest:
    def __init__(
        self,
        language: Annotated[str, Form(min_length=1, pattern=r".*\S.*")],
        modelId: Annotated[str, Form(min_length=1, pattern=r".*\S.*")],
        audios: Annotated[list[UploadFile], File(min_length=1)],
    ):
        self.language = language.strip()
        self.modelId = modelId.strip()
        self.audios = audios

    async def to_payload(self) -> dict:
        payload = {
            "language": self.language,
            "modelId": self.modelId,
            "audios": [],
        }
        for upload_file in self.audios:
            audio_bytes = await upload_file.read()
            payload["audios"].append(
                {
                    "audioBytes": audio_bytes,
                    "audioFilename": upload_file.filename,
                }
            )
        return payload


class CancelRequest(BaseRequestModel):
    requestId: NonEmptyString

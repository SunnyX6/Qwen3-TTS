from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHttpException

from api.exceptions import QwenTtsException
from api.logging import emit_log
from api.queue import RequestQueue
from api.schemas import (
    ApiResponse,
    AudioResult,
    CancelRequest,
    CloneRequest,
    CustomVoiceRequest,
    HealthResult,
    TrainVoiceRequest,
    TranscribeRequest,
    TranscriptionResult,
    VoiceDesignRequest,
    VoiceListResult,
    VoiceTrainingResult,
)
from asr import AsrModel
from qwen_tts.inference.model_manager import TtsModelManager

router = APIRouter(prefix="/api")


def _failure(message: str, status_code: int) -> JSONResponse:
    payload = ApiResponse[None](success=False, message=message).model_dump(exclude_none=True)
    return JSONResponse(payload, status_code=status_code)


def _framework_error(_: Request, exception: Exception) -> JSONResponse:
    if isinstance(exception, RequestValidationError):
        return _failure("Request validation failed", 422)
    if isinstance(exception, StarletteHttpException):
        messages = {
            400: "Invalid request",
            401: "Authentication required",
            403: "Request forbidden",
            404: "Endpoint not found",
            405: "Method not allowed",
            413: "Request body too large",
        }
        return _failure(messages.get(exception.status_code, "Request failed"), exception.status_code)
    return _failure("Internal server error", 500)


async def _log(request: Request, call_next):
    started_at = time.monotonic()
    request_id = str(request.query_params.get("requestId") or "").strip() or None
    emit_log("api", "Request received", method=request.method, path=request.url.path, requestId=request_id)
    try:
        response = await call_next(request)
    except Exception as exception:
        emit_log(
            "api",
            "Request failed",
            level="ERROR",
            method=request.method,
            path=request.url.path,
            requestId=request_id,
            error=str(exception),
        )
        raise
    emit_log(
        "api",
        "Request completed",
        method=request.method,
        path=request.url.path,
        requestId=request_id,
        httpStatus=response.status_code,
        durationMs=int((time.monotonic() - started_at) * 1000),
    )
    return response


def create_server(config: Any) -> FastAPI:
    tts = TtsModelManager(
        device=config.device,
        dtype=config.dtype,
        flash_attn=config.flash_attn,
        models_dir=config.models_dir,
        model_paths=config.model_paths,
        output_dir=config.output_dir,
        clear_vram=config.clear_vram,
    )
    asr = AsrModel(
        device=config.device,
        device_mode=config.device_mode,
        model_id=config.asr_model_id,
        model_path=config.asr_model_path,
        clear_vram=config.clear_vram,
    )
    request_queue = RequestQueue(config.max_gpu_queue_size)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        request_queue.close()
        tts.clear()
        asr.clear()

    app = FastAPI(title="Qwen3-TTS API", version="0.1.0", lifespan=lifespan)
    app.state.request_queue = request_queue
    app.state.tts = tts
    app.state.asr = asr
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.middleware("http")(_log)
    app.add_exception_handler(RequestValidationError, _framework_error)
    app.add_exception_handler(StarletteHttpException, _framework_error)
    app.add_exception_handler(Exception, _framework_error)
    app.include_router(router)
    return app


@router.get(
    "/healthz",
    response_model=ApiResponse[HealthResult],
    response_model_exclude_none=True,
)
def healthz():
    return ApiResponse[HealthResult](success=True, data=HealthResult(status="healthy"))


@router.get(
    "/voices",
    response_model=ApiResponse[VoiceListResult],
    response_model_exclude_none=True,
)
def voices(
    request: Request,
    modelId: Annotated[str, Query(min_length=1, pattern=r".*\S.*")],
):
    try:
        result = request.app.state.tts.list_voices(modelId.strip())
        return ApiResponse[VoiceListResult](success=True, data=VoiceListResult(voices=result))
    except FileNotFoundError as exception:
        return _failure(str(exception), 404)
    except ValueError as exception:
        return _failure(str(exception), 400)
    except Exception:
        return _failure("Failed to load voices", 500)


@router.post(
    "/transcribe",
    response_model=ApiResponse[TranscriptionResult],
    response_model_exclude_none=True,
)
async def transcribe(
    request: Request,
    form: Annotated[TranscribeRequest, Depends()],
    requestId: Annotated[str, Query(min_length=1, pattern=r".*\S.*")],
):
    try:
        execute = partial(request.app.state.asr.transcribe, await form.to_payload())
        result = await asyncio.to_thread(request.app.state.request_queue.submit, requestId.strip(), execute)
        return ApiResponse[TranscriptionResult](
            success=True,
            data=TranscriptionResult.model_validate(result),
        )
    except QwenTtsException as exception:
        return _failure(str(exception), exception.status_code)
    except FileNotFoundError as exception:
        return _failure(str(exception), 404)
    except ValueError as exception:
        return _failure(str(exception), 400)
    except Exception:
        return _failure("Transcription failed", 500)


@router.post(
    "/voiceDesign",
    response_model=ApiResponse[AudioResult],
    response_model_exclude_none=True,
)
def voice_design(
    request: Request,
    body: VoiceDesignRequest,
    requestId: Annotated[str, Query(min_length=1, pattern=r".*\S.*")],
):
    try:
        execute = partial(request.app.state.tts.voice_design, body.model_dump())
        result = request.app.state.request_queue.submit(requestId.strip(), execute)
        return ApiResponse[AudioResult](success=True, data=AudioResult.model_validate(result))
    except QwenTtsException as exception:
        return _failure(str(exception), exception.status_code)
    except FileNotFoundError as exception:
        return _failure(str(exception), 404)
    except ValueError as exception:
        return _failure(str(exception), 400)
    except Exception:
        return _failure("Voice design failed", 500)


@router.post(
    "/clone",
    response_model=ApiResponse[AudioResult],
    response_model_exclude_none=True,
)
async def clone(
    request: Request,
    form: Annotated[CloneRequest, Depends()],
    requestId: Annotated[str, Query(min_length=1, pattern=r".*\S.*")],
):
    try:
        execute = partial(request.app.state.tts.clone, await form.to_payload())
        result = await asyncio.to_thread(request.app.state.request_queue.submit, requestId.strip(), execute)
        return ApiResponse[AudioResult](success=True, data=AudioResult.model_validate(result))
    except QwenTtsException as exception:
        return _failure(str(exception), exception.status_code)
    except FileNotFoundError as exception:
        return _failure(str(exception), 404)
    except ValueError as exception:
        return _failure(str(exception), 400)
    except Exception:
        return _failure("Voice cloning failed", 500)


@router.post(
    "/customVoice",
    response_model=ApiResponse[AudioResult],
    response_model_exclude_none=True,
)
def custom_voice(
    request: Request,
    body: CustomVoiceRequest,
    requestId: Annotated[str, Query(min_length=1, pattern=r".*\S.*")],
):
    try:
        execute = partial(request.app.state.tts.custom_voice, body.model_dump())
        result = request.app.state.request_queue.submit(requestId.strip(), execute)
        return ApiResponse[AudioResult](success=True, data=AudioResult.model_validate(result))
    except QwenTtsException as exception:
        return _failure(str(exception), exception.status_code)
    except FileNotFoundError as exception:
        return _failure(str(exception), 404)
    except ValueError as exception:
        return _failure(str(exception), 400)
    except Exception:
        return _failure("Custom voice generation failed", 500)


@router.post(
    "/trainVoice",
    response_model=ApiResponse[VoiceTrainingResult],
    response_model_exclude_none=True,
)
async def train_voice(
    request: Request,
    form: Annotated[TrainVoiceRequest, Depends()],
    requestId: Annotated[str, Query(min_length=1, pattern=r".*\S.*")],
):
    try:
        request_id = requestId.strip()
        execute = partial(request.app.state.tts.train_voice, await form.to_payload())
        result = await asyncio.to_thread(request.app.state.request_queue.submit, request_id, execute)
        return ApiResponse[VoiceTrainingResult](
            success=True,
            data=VoiceTrainingResult.model_validate(result),
        )
    except QwenTtsException as exception:
        return _failure(str(exception), exception.status_code)
    except FileNotFoundError as exception:
        return _failure(str(exception), 404)
    except ValueError as exception:
        return _failure(str(exception), 400)
    except Exception:
        return _failure("音色训练失败", 500)


@router.post(
    "/cancel",
    response_model=ApiResponse[None],
    response_model_exclude_none=True,
)
def cancel(request: Request, body: CancelRequest):
    try:
        request.app.state.request_queue.cancel(body.requestId)
        return ApiResponse[None](success=True)
    except QwenTtsException as exception:
        return _failure(str(exception), exception.status_code)
    except Exception:
        return _failure("Request cancellation failed", 500)


@router.delete(
    "/voices/{voiceId}",
    response_model=ApiResponse[None],
    response_model_exclude_none=True,
)
def delete_voice(request: Request, voiceId: str):
    try:
        request.app.state.tts.voice_registry.delete(voiceId)
        return ApiResponse[None](success=True)
    except FileNotFoundError as exception:
        return _failure(str(exception), 404)
    except ValueError as exception:
        return _failure(str(exception), 400)
    except Exception:
        return _failure("Failed to delete voice", 500)

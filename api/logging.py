from __future__ import annotations

import json
import logging
import os
import re
import sys
from typing import Any

from uvicorn.logging import DefaultFormatter

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:/@%+=,-]+$")
_LOGGER_NAME = "qwen3_tts_api"


def _logger() -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    if logger.handlers:
        return logger
    level_name = str(os.getenv("QWEN3_TTS_LOG_LEVEL") or "INFO").strip().upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(DefaultFormatter(fmt="%(levelprefix)s %(message)s", use_colors=None))
    logger.handlers = [handler]
    logger.propagate = False
    return logger


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        if not value:
            return '""'
        return value if _SAFE_TOKEN_RE.fullmatch(value) else json.dumps(value, ensure_ascii=False)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)


def emit_log(module: str, event: str, *, level: str = "INFO", **fields: Any) -> None:
    parts = [f"[{module}]", event]
    parts.extend(f"{key}={_value(value)}" for key, value in fields.items() if value is not None)
    level_value = getattr(logging, str(level or "INFO").strip().upper(), logging.INFO)
    _logger().log(level_value, " ".join(parts))

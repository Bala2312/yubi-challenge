"""Structured JSON logging with mandatory PII redaction.

Every log record passes through ``RedactingFilter`` which redacts the
formatted message and any string ``extra`` fields before any handler sees
them (INV-10: sensitive data must not leak into logs). Transcript text should
never be logged at all; redaction is the defense-in-depth layer.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from src.security.pii import redact

_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", (), None)).keys()) | {"message"}


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            msg = str(record.msg)
        record.msg = redact(msg)
        record.args = ()
        for k, v in list(vars(record).items()):
            if k not in _RESERVED and isinstance(v, str):
                setattr(record, k, redact(v))
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k, v in vars(record).items():
            if k not in _RESERVED and not k.startswith("_"):
                payload[k] = v
        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
        return json.dumps(payload, default=str)


def get_logger(name: str = "sentinel", level: int = logging.INFO, stream=None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not any(isinstance(f, RedactingFilter) for f in logger.filters):
        logger.addFilter(RedactingFilter())
    if not logger.handlers:
        h = logging.StreamHandler(stream or sys.stderr)
        h.setFormatter(JsonFormatter())
        logger.addHandler(h)
        logger.propagate = False
    logger.setLevel(level)
    return logger

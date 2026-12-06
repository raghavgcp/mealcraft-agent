# Copyright 2026 MealCraft Agent Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structured JSON logging with trace correlation and automatic PII redaction."""

from __future__ import annotations

import datetime
import json
import logging
import sys
from typing import Any

from app.observability.pii_redactor import DEFAULT_PII_REDACTOR, PiiRedactor
from app.observability.tracing import get_current_trace_context


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as Cloud Logging-compatible JSON with PII scrubbing."""

    def __init__(self, redactor: PiiRedactor = DEFAULT_PII_REDACTOR) -> None:
        super().__init__()
        self._redactor = redactor

    def format(self, record: logging.LogRecord) -> str:
        trace_ctx = get_current_trace_context()
        payload: dict[str, Any] = {
            "timestamp": datetime.datetime.fromtimestamp(
                record.created, tz=datetime.UTC
            ).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": self._redactor.redact_text(record.getMessage()),
            "trace_id": trace_ctx["trace_id"],
            "span_id": trace_ctx["span_id"],
        }
        structured_fields = getattr(record, "structured_fields", None)
        if isinstance(structured_fields, dict):
            payload.update(self._redactor.redact_value(structured_fields))

        if record.exc_info:
            payload["exception"] = self._redactor.redact_text(
                self.formatException(record.exc_info)
            )
        return json.dumps(payload, default=str)


def get_structured_logger(name: str = "mealcraft") -> logging.Logger:
    """Return a logger configured to emit redacted structured JSON lines."""
    logger = logging.getLogger(name)
    if not any(
        isinstance(handler.formatter, StructuredJsonFormatter)
        for handler in logger.handlers
    ):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_structured_event(
    logger: logging.Logger,
    event_type: str,
    message: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a single structured JSON log event with explicit event_type and metadata."""
    logger.log(
        level,
        message,
        extra={"structured_fields": {"event_type": event_type, **fields}},
    )

"""Observability package: structured JSON logging, OpenTelemetry tracing, and PII redaction."""

from app.observability.logging_config import (
    StructuredJsonFormatter,
    get_structured_logger,
    log_structured_event,
)
from app.observability.pii_redactor import DEFAULT_PII_REDACTOR, PiiRedactor
from app.observability.tracing import (
    configure_tracing,
    get_current_trace_context,
    get_tracer,
    traced_span,
)

__all__ = [
    "DEFAULT_PII_REDACTOR",
    "PiiRedactor",
    "StructuredJsonFormatter",
    "configure_tracing",
    "get_current_trace_context",
    "get_structured_logger",
    "get_tracer",
    "log_structured_event",
    "traced_span",
]

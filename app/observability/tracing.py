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

"""OpenTelemetry distributed tracing helpers for MealCraft Agent."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Span, Status, StatusCode, Tracer

SERVICE_NAME = "mealcraft-agent"
_TRACER_NAME = "mealcraft.agent"


def configure_tracing(service_name: str = SERVICE_NAME) -> Tracer:
    """Ensure an OpenTelemetry TracerProvider is configured and return the app tracer."""
    current = trace.get_tracer_provider()
    # Only install a default SDK TracerProvider if none (proxy/no-op) is set yet.
    if not isinstance(current, TracerProvider):
        provider = TracerProvider(
            resource=Resource.create({"service.name": service_name})
        )
        trace.set_tracer_provider(provider)
    return trace.get_tracer(_TRACER_NAME)


def get_tracer() -> Tracer:
    """Return the MealCraft OpenTelemetry tracer."""
    return trace.get_tracer(_TRACER_NAME)


def get_current_trace_context() -> dict[str, str]:
    """Extract active W3C trace_id and span_id hex strings for log correlation."""
    span = trace.get_current_span()
    span_ctx = span.get_span_context() if span else None
    if span_ctx and span_ctx.is_valid:
        return {
            "trace_id": format(span_ctx.trace_id, "032x"),
            "span_id": format(span_ctx.span_id, "016x"),
        }
    return {"trace_id": "", "span_id": ""}


@contextlib.contextmanager
def traced_span(
    name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Span]:
    """Context manager creating a linked OpenTelemetry child span with error recording."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, str(value) if not isinstance(value, (bool, int, float, str)) else value)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise

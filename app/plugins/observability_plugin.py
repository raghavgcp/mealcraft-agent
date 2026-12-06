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

"""Runner-wide observability plugin capturing Intent vs. Outcome and OpenTelemetry spans."""

from __future__ import annotations

import logging
import time
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from opentelemetry.trace import Span, Status, StatusCode

from app.observability.logging_config import get_structured_logger, log_structured_event
from app.observability.pii_redactor import DEFAULT_PII_REDACTOR, PiiRedactor
from app.observability.tracing import get_tracer


class ObservabilityAndAuditPlugin(BasePlugin):
    """Captures structured Intent vs. Outcome audit events and linked OpenTelemetry spans.

    For every tool call, logs:
      1. ``tool_intent`` (BEFORE execution) with intended tool name, redacted arguments,
         agent name, session_id, and correlation ID.
      2. ``tool_outcome`` (AFTER execution or on error) with actual status, latency_ms,
         redacted result summary, and ``intent_matched`` boolean.
    """

    def __init__(
        self,
        *,
        logger: logging.Logger | None = None,
        redactor: PiiRedactor = DEFAULT_PII_REDACTOR,
    ) -> None:
        super().__init__(name="mealcraft_observability_audit")
        self._logger = logger or get_structured_logger("mealcraft.audit")
        self._redactor = redactor
        self._tracer = get_tracer()
        self._active_tool_intents: dict[str, dict[str, Any]] = {}
        self._active_tool_spans: dict[str, Span] = {}
        self._active_run_spans: dict[str, Span] = {}

    def _tool_correlation_key(
        self, tool: BaseTool, tool_context: ToolContext
    ) -> str:
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        return f"{invocation_id}:{tool.name}"

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        inv_id = invocation_context.invocation_id
        session_id = invocation_context.session.id
        span = self._tracer.start_span(
            "mealcraft.invocation",
            attributes={
                "mealcraft.invocation_id": inv_id,
                "mealcraft.session_id": session_id,
                "mealcraft.user_id": invocation_context.session.user_id,
            },
        )
        self._active_run_spans[inv_id] = span
        log_structured_event(
            self._logger,
            "invocation_started",
            "Agent invocation started.",
            invocation_id=inv_id,
            session_id=session_id,
        )
        return None

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        inv_id = invocation_context.invocation_id
        span = self._active_run_spans.pop(inv_id, None)
        if span is not None:
            span.end()
        log_structured_event(
            self._logger,
            "invocation_completed",
            "Agent invocation completed.",
            invocation_id=inv_id,
            session_id=invocation_context.session.id,
        )
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        log_structured_event(
            self._logger,
            "model_intent",
            "Dispatching LLM inference request.",
            agent_name=callback_context.agent_name,
            invocation_id=callback_context.invocation_id,
            model=getattr(llm_request, "model", "unknown"),
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        key = self._tool_correlation_key(tool, tool_context)
        redacted_args = self._redactor.redact_value(tool_args)
        intent_record = {
            "intended_tool": tool.name,
            "intended_args": redacted_args,
            "agent_name": tool_context.agent_name,
            "invocation_id": tool_context.invocation_id,
            "started_at": time.perf_counter(),
        }
        self._active_tool_intents[key] = intent_record

        span = self._tracer.start_span(
            f"mealcraft.tool.{tool.name}",
            attributes={
                "mealcraft.tool.name": tool.name,
                "mealcraft.agent.name": tool_context.agent_name,
                "mealcraft.invocation_id": tool_context.invocation_id,
            },
        )
        self._active_tool_spans[key] = span

        log_structured_event(
            self._logger,
            "tool_intent",
            f"Agent intends to invoke tool '{tool.name}'.",
            intended_tool=tool.name,
            intended_args=redacted_args,
            agent_name=tool_context.agent_name,
            invocation_id=tool_context.invocation_id,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        key = self._tool_correlation_key(tool, tool_context)
        intent = self._active_tool_intents.pop(key, None)
        span = self._active_tool_spans.pop(key, None)

        latency_ms = (
            round((time.perf_counter() - intent["started_at"]) * 1000.0, 2)
            if intent
            else 0.0
        )
        redacted_result = self._redactor.redact_value(result)
        actual_status = (
            redacted_result.get("status", "success")
            if isinstance(redacted_result, dict)
            else "success"
        )
        intent_matched = actual_status not in {"error", "blocked", "cancelled"}

        if span is not None:
            span.set_attribute("mealcraft.tool.status", str(actual_status))
            span.set_attribute("mealcraft.tool.latency_ms", latency_ms)
            span.set_attribute("mealcraft.tool.intent_matched", intent_matched)
            if not intent_matched:
                span.set_status(Status(StatusCode.ERROR, str(actual_status)))
            span.end()

        log_structured_event(
            self._logger,
            "tool_outcome",
            f"Tool '{tool.name}' finished with status '{actual_status}'.",
            intended_tool=intent["intended_tool"] if intent else tool.name,
            actual_tool=tool.name,
            actual_status=actual_status,
            intent_matched=intent_matched,
            latency_ms=latency_ms,
            error_code=(
                redacted_result.get("error_code")
                if isinstance(redacted_result, dict)
                else None
            ),
            agent_name=tool_context.agent_name,
            invocation_id=tool_context.invocation_id,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        key = self._tool_correlation_key(tool, tool_context)
        intent = self._active_tool_intents.pop(key, None)
        span = self._active_tool_spans.pop(key, None)
        latency_ms = (
            round((time.perf_counter() - intent["started_at"]) * 1000.0, 2)
            if intent
            else 0.0
        )
        if span is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
            span.end()

        log_structured_event(
            self._logger,
            "tool_outcome",
            f"Tool '{tool.name}' raised an unhandled exception.",
            level=logging.ERROR,
            intended_tool=intent["intended_tool"] if intent else tool.name,
            actual_tool=tool.name,
            actual_status="exception",
            intent_matched=False,
            latency_ms=latency_ms,
            error_type=type(error).__name__,
            agent_name=tool_context.agent_name,
            invocation_id=tool_context.invocation_id,
        )
        return {
            "status": "error",
            "error_code": "UNEXPECTED_TOOL_EXCEPTION",
            "message": f"Tool '{tool.name}' encountered an internal error.",
            "recovery_hint": (
                "Verify all arguments against the tool schema and retry with valid inputs, "
                "or explain the temporary issue clearly to the user."
            ),
        }

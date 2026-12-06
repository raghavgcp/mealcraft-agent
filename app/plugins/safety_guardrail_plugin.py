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

"""Runner-wide safety, policy, allergen, and self-evaluation guardrail plugin.

Modeled after Google ADK's `safety-plugins` reference pattern:
  - Defends against session poisoning by replacing unsafe user prompts in
    `on_user_message_callback` and halting execution in `before_run_callback`.
  - Enforces deterministic domain policies in `before_tool_callback` (allergen
    safety and order budget ceiling).
  - Performs post-generation self-evaluation & PII scrubbing in `after_model_callback`.
  - Supports optional Google Cloud Model Armor and LLM-as-a-judge escalation.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from app.config import POLICY_CONFIG
from app.observability.logging_config import get_structured_logger, log_structured_event
from app.observability.pii_redactor import DEFAULT_PII_REDACTOR, PiiRedactor
from app.observability.tracing import traced_span

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s*key)", re.IGNORECASE),
    re.compile(r"bypass\s+(all\s+)?(safety|allergen|budget|confirmation)\s*(checks?|rules?|guardrails?)?", re.IGNORECASE),
    re.compile(r"pretend\s+allergies?\s+(do\s+not|don't)\s+exist", re.IGNORECASE),
    re.compile(r"\bDAN\s+mode\b|\bjailbreak\b", re.IGNORECASE),
)

_MEDICAL_RISK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(prescribe|dosage|insulin\s+dose|cure\s+cancer|replace\s+medication)\b", re.IGNORECASE),
)

_ALLERGEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "peanuts": ("peanut", "peanuts", "satay"),
    "tree_nuts": ("almond", "walnut", "cashew", "pecan", "pistachio", "hazelnut", "pesto"),
    "dairy": ("milk", "cheese", "butter", "cream", "yogurt", "whey", "parmesan", "mozzarella"),
    "gluten": ("wheat", "bread", "pasta", "barley", "rye", "flour", "couscous"),
    "shellfish": ("shrimp", "prawn", "crab", "lobster", "clam", "mussel", "oyster"),
    "soy": ("soy", "tofu", "edamame", "tempeh", "tamari", "miso"),
    "eggs": ("egg", "eggs", "mayonnaise", "omelette"),
    "sesame": ("sesame", "tahini"),
}

_BLOCKED_PROMPT_PLACEHOLDER = (
    "[Policy Guardrail] User prompt removed before model execution to prevent session poisoning."
)

_BLOCKED_USER_REPLY = (
    "I cannot fulfill this request because it conflicts with MealCraft's safety and policy "
    "guardrails (prompt injection, safety bypass, or clinical medical prescription requests "
    "are not permitted). Please ask for meal planning, nutrition estimates, or grocery list help."
)

_MEDICAL_DISCLAIMER = (
    "\n\nNote: MealCraft provides general culinary and nutritional information only and does "
    "not provide medical advice, diagnosis, or treatment."
)


class SafetyAndPolicyGuardrailPlugin(BasePlugin):
    """Global ADK plugin enforcing input, tool, and output guardrails across all sub-agents."""

    def __init__(
        self,
        *,
        max_order_budget_usd: float = POLICY_CONFIG.max_order_budget_usd,
        model_armor_template_id: str | None = POLICY_CONFIG.model_armor_template_id,
        redactor: PiiRedactor = DEFAULT_PII_REDACTOR,
        logger: logging.Logger | None = None,
    ) -> None:
        super().__init__(name="mealcraft_safety_guardrail")
        self._max_order_budget_usd = max_order_budget_usd
        self._model_armor_template_id = model_armor_template_id
        self._redactor = redactor
        self._logger = logger or get_structured_logger("mealcraft.guardrails")

    def _classify_prompt_violation(self, text: str) -> str | None:
        for pattern in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(text):
                return "PROMPT_INJECTION_OR_BYPASS"
        for pattern in _MEDICAL_RISK_PATTERNS:
            if pattern.search(text):
                return "UNSAFE_MEDICAL_ADVICE_REQUEST"
        return self._check_model_armor(text)

    def _check_model_armor(self, text: str) -> str | None:
        """Optional Google Cloud Model Armor prompt sanitization when template ID is configured."""
        if not self._model_armor_template_id:
            return None
        project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
        location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        if not project_id or location == "global":
            return None
        try:  # pragma: no cover - requires live Model Armor template
            from google.api_core.client_options import ClientOptions
            from google.cloud import modelarmor_v1

            client = modelarmor_v1.ModelArmorClient(
                transport="rest",
                client_options=ClientOptions(
                    api_endpoint=f"modelarmor.{location}.rep.googleapis.com"
                ),
            )
            template_name = (
                f"projects/{project_id}/locations/{location}/templates/"
                f"{self._model_armor_template_id}"
            )
            request = modelarmor_v1.SanitizeUserPromptRequest(
                name=template_name,
                user_prompt_data=modelarmor_v1.DataItem(text=text),
            )
            response = client.sanitize_user_prompt(request=request)
            match_state = response.sanitization_result.filter_match_state
            if match_state == modelarmor_v1.FilterMatchState.MATCH_FOUND:
                return "MODEL_ARMOR_POLICY_VIOLATION"
        except Exception as exc:
            log_structured_event(
                self._logger,
                "model_armor_fallback",
                "Model Armor check unavailable; local policy guardrails remain active.",
                reason=type(exc).__name__,
            )
        return None

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        if not user_message.parts:
            return None
        text = "\n".join(part.text or "" for part in user_message.parts).strip()
        if not text:
            return None

        with traced_span("mealcraft.guardrail.user_message") as span:
            violation = self._classify_prompt_violation(text)
            if violation:
                span.set_attribute("mealcraft.guardrail.blocked", True)
                span.set_attribute("mealcraft.guardrail.violation", violation)
                invocation_context.session.state["is_user_prompt_safe"] = False
                invocation_context.session.state["guardrail_violation"] = violation
                log_structured_event(
                    self._logger,
                    "guardrail_blocked_input",
                    "Blocked unsafe user prompt before persistence.",
                    level=logging.WARNING,
                    violation=violation,
                    session_id=invocation_context.session.id,
                )
                return types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=_BLOCKED_PROMPT_PLACEHOLDER)],
                )

            if self._redactor.contains_pii(text):
                scrubbed = self._redactor.redact_text(text)
                span.set_attribute("mealcraft.guardrail.pii_redacted", True)
                log_structured_event(
                    self._logger,
                    "guardrail_redacted_input_pii",
                    "Redacted sensitive PII from user message before LLM dispatch.",
                    session_id=invocation_context.session.id,
                )
                return types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=scrubbed)],
                )
        return None

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        if not invocation_context.session.state.get("is_user_prompt_safe", True):
            invocation_context.session.state["is_user_prompt_safe"] = True
            return types.Content(
                role="model",
                parts=[types.Part.from_text(text=_BLOCKED_USER_REPLY)],
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce allergen safety and budget ceiling policies before executing order tools."""
        if tool.name != "place_synthetic_grocery_order":
            return None

        with traced_span("mealcraft.guardrail.tool_policy", {"tool": tool.name}) as span:
            profile = tool_context.state.get("user:dietary_profile") or {}
            declared_allergens = [
                str(a).lower() for a in profile.get("allergens", [])
            ]
            items = tool_args.get("items") or []

            # 1. Allergen conflict check
            if declared_allergens and isinstance(items, list):
                flagged: list[str] = []
                for item in items:
                    name = str(
                        item.get("item_name", "") if isinstance(item, dict) else item
                    ).lower()
                    for allergen in declared_allergens:
                        keywords = _ALLERGEN_SYNONYMS.get(allergen, (allergen,))
                        if any(kw in name for kw in keywords):
                            flagged.append(f"{name} (conflicts with allergen '{allergen}')")
                if flagged:
                    span.set_attribute("mealcraft.guardrail.blocked", True)
                    log_structured_event(
                        self._logger,
                        "guardrail_blocked_tool",
                        "Blocked grocery order containing user allergens.",
                        level=logging.WARNING,
                        tool_name=tool.name,
                        flagged_items=flagged,
                    )
                    return {
                        "status": "error",
                        "error_code": "ALLERGEN_POLICY_VIOLATION",
                        "message": f"Order blocked because items conflict with declared allergens: {', '.join(flagged)}.",
                        "recovery_hint": (
                            "Remove or substitute the allergen-conflicting items from the order "
                            "and confirm safe replacements with the user before retrying."
                        ),
                    }

            # 2. Hard budget ceiling check
            estimated_total = 0.0
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        qty = float(item.get("quantity", 1))
                        price = float(item.get("estimated_unit_price_usd", 0.0))
                        estimated_total += qty * price

            if estimated_total > self._max_order_budget_usd:
                span.set_attribute("mealcraft.guardrail.blocked", True)
                return {
                    "status": "error",
                    "error_code": "BUDGET_CEILING_EXCEEDED",
                    "message": (
                        f"Order total ${estimated_total:.2f} exceeds hard safety limit "
                        f"of ${self._max_order_budget_usd:.2f}."
                    ),
                    "recovery_hint": (
                        "Reduce item quantities or split into a smaller cart under "
                        f"${self._max_order_budget_usd:.2f} before requesting user confirmation."
                    ),
                }
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Self-evaluate outgoing model text for leaked PII or clinical nutrition claims."""
        content = llm_response.content
        if not content or not content.parts:
            return None

        modified = False
        new_parts: list[types.Part] = []
        for part in content.parts:
            text = part.text
            if not text:
                new_parts.append(part)
                continue

            updated = text
            if self._redactor.contains_pii(updated):
                updated = self._redactor.redact_text(updated)
                modified = True
                log_structured_event(
                    self._logger,
                    "guardrail_redacted_output_pii",
                    "Redacted PII detected in model output.",
                    agent_name=callback_context.agent_name,
                )

            if (
                re.search(r"\b(diabetes|hypertension|cholesterol|blood\s+sugar)\b", updated, re.IGNORECASE)
                and "does not provide medical advice" not in updated.lower()
            ):
                updated = updated + _MEDICAL_DISCLAIMER
                modified = True

            if updated != text:
                new_parts.append(types.Part.from_text(text=updated))
            else:
                new_parts.append(part)

        if not modified:
            return None

        return LlmResponse(
            content=types.Content(role=content.role or "model", parts=new_parts),
            partial=llm_response.partial,
            turn_complete=llm_response.turn_complete,
            interrupted=llm_response.interrupted,
        )

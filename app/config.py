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

"""Centralized configuration and strategic model routing for MealCraft Agent."""

from __future__ import annotations

import enum
import os
from dataclasses import dataclass

from google.adk.models import Gemini
from google.genai import types


class ModelTier(enum.StrEnum):
    """Logical model tiers for strategic task-based routing."""

    FAST = "fast"
    PLANNING = "planning"
    SAFETY = "safety"


@dataclass(frozen=True)
class ModelRoutingConfig:
    """Routes tasks to Flash (fast/tool/safety) vs Pro (complex multi-constraint planning)."""

    fast_model: str = os.getenv("MEALCRAFT_FAST_MODEL", "gemini-3.8-flash")
    planning_model: str = os.getenv("MEALCRAFT_PRO_MODEL", "gemini-3.1-pro-preview")
    safety_model: str = os.getenv("MEALCRAFT_SAFETY_MODEL", "gemini-3.8-flash")
    retry_attempts: int = int(os.getenv("MEALCRAFT_RETRY_ATTEMPTS", "4"))
    retry_initial_delay: float = float(os.getenv("MEALCRAFT_RETRY_INITIAL_DELAY", "1.0"))

    def resolve_model_name(self, tier: ModelTier) -> str:
        """Return the concrete Gemini model ID for the requested capability tier."""
        if tier == ModelTier.PLANNING:
            return self.planning_model
        if tier == ModelTier.SAFETY:
            return self.safety_model
        return self.fast_model

    def build_model(self, tier: ModelTier) -> Gemini:
        """Instantiate an ADK Gemini model wrapper with retry policy for the given tier."""
        return Gemini(
            model=self.resolve_model_name(tier),
            retry_options=types.HttpRetryOptions(
                attempts=self.retry_attempts,
                initial_delay=self.retry_initial_delay,
            ),
        )


@dataclass(frozen=True)
class PolicyConfig:
    """Operational safety and human-in-the-loop thresholds."""

    max_order_budget_usd: float = float(os.getenv("MEALCRAFT_MAX_ORDER_USD", "300.0"))
    hitl_confirmation_threshold_usd: float = float(
        os.getenv("MEALCRAFT_HITL_THRESHOLD_USD", "0.0")
    )
    compaction_token_threshold: int = int(
        os.getenv("MEALCRAFT_COMPACTION_TOKENS", "24000")
    )
    compaction_retention_events: int = int(
        os.getenv("MEALCRAFT_COMPACTION_RETENTION", "6")
    )
    enable_llm_safety_judge: bool = (
        os.getenv("MEALCRAFT_ENABLE_LLM_JUDGE", "false").lower() == "true"
    )
    model_armor_template_id: str | None = os.getenv("MODEL_ARMOR_TEMPLATE_ID")
    enable_cloud_dlp: bool = (
        os.getenv("MEALCRAFT_ENABLE_CLOUD_DLP", "false").lower() == "true"
    )


MODEL_ROUTING = ModelRoutingConfig()
POLICY_CONFIG = PolicyConfig()

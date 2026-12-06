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

"""MealCraft multi-agent orchestration, strategic model routing, compaction, and plugins."""

from __future__ import annotations

import logging
import os

from google.adk.agents import Agent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.plugins.bigquery_agent_analytics_plugin import (
    BigQueryAgentAnalyticsPlugin,
    BigQueryLoggerConfig,
)
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.cloud import bigquery
from google.genai import types

from app.config import MODEL_ROUTING, POLICY_CONFIG, ModelTier
from app.memory import after_agent_memory_callback
from app.observability.logging_config import get_structured_logger, log_structured_event
from app.observability.tracing import configure_tracing
from app.plugins.observability_plugin import ObservabilityAndAuditPlugin
from app.plugins.safety_guardrail_plugin import SafetyAndPolicyGuardrailPlugin
from app.prompts import (
    COORDINATOR_CONSTITUTION,
    GROCERY_COMPILER_INSTRUCTION,
    NUTRITION_STRATEGIST_INSTRUCTION,
    ORDER_CONCIERGE_INSTRUCTION,
    PANTRY_SPECIALIST_INSTRUCTION,
)
from app.tools import (
    calculate_meal_nutrition_macros,
    cancel_pending_grocery_order_tool,
    generate_grocery_shopping_list,
    lookup_pantry_inventory,
    place_synthetic_grocery_order_tool,
    recall_user_dietary_memory,
    save_user_dietary_profile,
    search_dietary_recipes,
)

configure_tracing()
_logger = get_structured_logger("mealcraft.agent")


async def initialize_session_state(callback_context: CallbackContext) -> None:
    """Initialize required template state keys before agent execution to avoid KeyError."""
    state = callback_context.state
    profile = state.get("user:dietary_profile")
    if isinstance(profile, dict):
        state["user_dietary_profile_summary"] = (
            f"Preferences={profile.get('dietary_preferences', [])}, "
            f"Allergens={profile.get('allergens', [])}, "
            f"DailyCalories={profile.get('daily_calorie_target', 2000)}, "
            f"WeeklyBudgetUSD={profile.get('weekly_budget_usd', 120.0)}"
        )
    else:
        state["user_dietary_profile_summary"] = (
            "No saved profile yet (ask or call save_user_dietary_profile if user shares constraints)."
        )
    if "draft_meal_plan" not in state:
        state["draft_meal_plan"] = ""


def create_pantry_and_recipe_agent() -> Agent:
    """Factory: Flash-routed specialist for fast pantry, recipe, and macro lookups."""
    return Agent(
        name="pantry_and_recipe_agent",
        model=MODEL_ROUTING.build_model(ModelTier.FAST),
        description=(
            "Handles fast pantry inventory checks, expiring-item lookups, dietary recipe "
            "discovery, and meal nutrition macro calculations."
        ),
        instruction=PANTRY_SPECIALIST_INSTRUCTION,
        generate_content_config=types.GenerateContentConfig(temperature=0.2),
        tools=[
            lookup_pantry_inventory,
            search_dietary_recipes,
            calculate_meal_nutrition_macros,
        ],
        before_agent_callback=initialize_session_state,
    )


def create_nutrition_strategist_agent() -> Agent:
    """Factory: Pro-routed strategist for complex multi-constraint weekly meal planning."""
    return Agent(
        name="nutrition_strategist_agent",
        model=MODEL_ROUTING.build_model(ModelTier.PLANNING),
        description=(
            "Designs multi-day nutritional meal plans optimizing calories, macros, "
            "allergens, budget, and expiring pantry items."
        ),
        instruction=NUTRITION_STRATEGIST_INSTRUCTION,
        generate_content_config=types.GenerateContentConfig(temperature=0.2),
        tools=[
            lookup_pantry_inventory,
            search_dietary_recipes,
            calculate_meal_nutrition_macros,
        ],
        output_key="draft_meal_plan",
        before_agent_callback=initialize_session_state,
    )


def create_grocery_compiler_agent() -> Agent:
    """Factory: Flash-routed compiler turning draft meal plans into pantry-aware shopping lists."""
    return Agent(
        name="grocery_compiler_agent",
        model=MODEL_ROUTING.build_model(ModelTier.FAST),
        description=(
            "Compiles a deduplicated, pantry-subtracted grocery shopping list from "
            "the nutrition strategist's draft meal plan."
        ),
        instruction=GROCERY_COMPILER_INSTRUCTION,
        generate_content_config=types.GenerateContentConfig(temperature=0.1),
        tools=[generate_grocery_shopping_list],
        output_key="compiled_shopping_list",
        before_agent_callback=initialize_session_state,
    )


def create_meal_plan_pipeline() -> SequentialAgent:
    """Factory: Deterministic SequentialAgent chaining Pro planning -> Flash grocery compilation."""
    return SequentialAgent(
        name="meal_plan_pipeline",
        description=(
            "End-to-end sequential workflow that builds a multi-day nutrition plan "
            "(Pro model) and compiles a pantry-aware grocery shopping list (Flash model)."
        ),
        sub_agents=[
            create_nutrition_strategist_agent(),
            create_grocery_compiler_agent(),
        ],
    )


def create_order_concierge_agent() -> Agent:
    """Factory: HITL-gated concierge for synthetic grocery order placement and cancellation."""
    return Agent(
        name="order_concierge_agent",
        model=MODEL_ROUTING.build_model(ModelTier.FAST),
        description=(
            "Handles high-stakes synthetic grocery order placement and cancellation "
            "behind mandatory Human-in-the-Loop confirmation gates."
        ),
        instruction=ORDER_CONCIERGE_INSTRUCTION,
        generate_content_config=types.GenerateContentConfig(temperature=0.1),
        tools=[
            generate_grocery_shopping_list,
            place_synthetic_grocery_order_tool,
            cancel_pending_grocery_order_tool,
        ],
        before_agent_callback=initialize_session_state,
    )


def create_root_agent() -> Agent:
    """Factory: Root Coordinator routing across Flash specialists, Pro Sequential pipeline, and HITL orders."""
    return Agent(
        # Keep in sync with agents-cli-manifest.yaml for trace/eval discovery.
        name="mealcraft_agent",
        model=MODEL_ROUTING.build_model(ModelTier.FAST),
        description=(
            "MealCraft personal meal-planning and grocery concierge coordinating "
            "pantry lookup, Pro-tier weekly nutrition planning, and HITL-gated ordering."
        ),
        instruction=COORDINATOR_CONSTITUTION,
        generate_content_config=types.GenerateContentConfig(temperature=0.2),
        tools=[
            PreloadMemoryTool(),
            save_user_dietary_profile,
            recall_user_dietary_memory,
        ],
        sub_agents=[
            create_pantry_and_recipe_agent(),
            create_meal_plan_pipeline(),
            create_order_concierge_agent(),
        ],
        before_agent_callback=initialize_session_state,
        after_agent_callback=after_agent_memory_callback,
    )


def _build_plugins() -> list[BasePlugin]:
    """Assemble runner-wide guardrails, intent/outcome audit logging, and optional BQ Analytics."""
    plugins: list[BasePlugin] = [
        SafetyAndPolicyGuardrailPlugin(),
        ObservabilityAndAuditPlugin(),
    ]

    enable_bq = os.environ.get("MEALCRAFT_ENABLE_BQ_ANALYTICS", "false").lower() == "true"
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    dataset_id = os.environ.get("BQ_ANALYTICS_DATASET_ID", "adk_agent_analytics")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    if enable_bq and project_id:
        try:
            bq = bigquery.Client(project=project_id)
            bq.create_dataset(f"{project_id}.{dataset_id}", exists_ok=True)
            plugins.append(
                BigQueryAgentAnalyticsPlugin(
                    project_id=project_id,
                    dataset_id=dataset_id,
                    location=location,
                    config=BigQueryLoggerConfig(
                        gcs_bucket_name=os.environ.get("BQ_ANALYTICS_GCS_BUCKET"),
                        connection_id=os.environ.get("BQ_ANALYTICS_CONNECTION_ID"),
                    ),
                )
            )
        except Exception as exc:
            log_structured_event(
                _logger,
                "bq_analytics_init_skipped",
                "BigQuery Analytics plugin skipped in current environment.",
                level=logging.WARNING,
                reason=type(exc).__name__,
            )
    return plugins


root_agent = create_root_agent()

app = App(
    root_agent=root_agent,
    name="app",
    plugins=_build_plugins(),
    events_compaction_config=EventsCompactionConfig(
        token_threshold=POLICY_CONFIG.compaction_token_threshold,
        event_retention_size=POLICY_CONFIG.compaction_retention_events,
        summarizer=LlmEventSummarizer(
            llm=MODEL_ROUTING.build_model(ModelTier.FAST),
        ),
    ),
    context_cache_config=ContextCacheConfig(
        min_tokens=2048,
        ttl_seconds=1800,
        cache_intervals=10,
    ),
    resumability_config=ResumabilityConfig(is_resumable=True),
)

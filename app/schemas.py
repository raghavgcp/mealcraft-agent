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

"""Strict Pydantic v2 JSON schemas for tool inputs, outputs, and guided errors."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SUPPORTED_DIETARY_TAGS = (
    "vegetarian",
    "vegan",
    "gluten_free",
    "high_protein",
    "mediterranean",
    "dairy_free",
    "low_carb",
)

SUPPORTED_PANTRY_CATEGORIES = (
    "all",
    "produce",
    "protein",
    "grains",
    "dairy_alt",
    "pantry_staples",
)

SUPPORTED_ALLERGENS = (
    "peanuts",
    "tree_nuts",
    "dairy",
    "gluten",
    "shellfish",
    "soy",
    "eggs",
    "sesame",
)


class StrictSchema(BaseModel):
    """Base model forbidding unexpected fields for strict LLM argument validation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolErrorResponse(StrictSchema):
    """Structured error payload providing actionable recovery instructions to the LLM."""

    status: Literal["error"] = "error"
    error_code: str = Field(
        ...,
        description="Machine-readable error identifier (e.g., INVALID_DIETARY_TAG).",
    )
    message: str = Field(
        ...,
        description="Clear explanation of what failed.",
    )
    recovery_hint: str = Field(
        ...,
        description="Concrete step-by-step guidance telling the agent how to recover.",
    )
    valid_options: list[str] = Field(
        default_factory=list,
        description="Allowed parameter values when input validation fails.",
    )


class PantryItem(StrictSchema):
    """A single synthetic pantry inventory entry."""

    item_name: str = Field(..., description="Normalized grocery item name.")
    category: str = Field(..., description="Pantry storage category.")
    quantity: float = Field(..., ge=0, description="Available numeric quantity.")
    unit: str = Field(..., description="Unit of measurement (e.g., g, pcs, ml).")
    expires_in_days: int = Field(
        ..., ge=0, description="Estimated days until expiration."
    )


class PantryLookupRequest(StrictSchema):
    """Validated input schema for pantry inventory queries."""

    category: str = Field(
        default="all",
        description=f"Category filter. Must be one of: {', '.join(SUPPORTED_PANTRY_CATEGORIES)}.",
    )
    expiring_within_days: int | None = Field(
        default=None,
        ge=1,
        le=365,
        description="Optional filter returning only items expiring within N days.",
    )

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        normalized = value.lower()
        if normalized not in SUPPORTED_PANTRY_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{value}'. Allowed: {list(SUPPORTED_PANTRY_CATEGORIES)}"
            )
        return normalized


class PantryLookupResponse(StrictSchema):
    """Structured output returned by lookup_pantry_inventory."""

    status: Literal["success"] = "success"
    category: str
    item_count: int = Field(..., ge=0)
    items: list[PantryItem]


class RecipeSummary(StrictSchema):
    """Structured recipe metadata."""

    recipe_id: str
    title: str
    dietary_tags: list[str]
    allergens: list[str]
    prep_time_minutes: int = Field(..., ge=1)
    calories_per_serving: int = Field(..., ge=50)
    protein_grams: float = Field(..., ge=0)
    carbs_grams: float = Field(..., ge=0)
    fat_grams: float = Field(..., ge=0)
    estimated_cost_usd: float = Field(..., ge=0)
    ingredients: list[str]


class RecipeSearchRequest(StrictSchema):
    """Validated input schema for dietary recipe search."""

    dietary_tag: str = Field(
        ...,
        description=f"Target dietary filter. Allowed: {', '.join(SUPPORTED_DIETARY_TAGS)}.",
    )
    excluded_allergens: list[str] = Field(
        default_factory=list,
        description="Allergens that must be strictly excluded from matching recipes.",
    )
    max_prep_time_minutes: int = Field(
        default=60,
        ge=5,
        le=240,
        description="Maximum acceptable preparation time in minutes (5-240).",
    )

    @field_validator("dietary_tag")
    @classmethod
    def validate_dietary_tag(cls, value: str) -> str:
        normalized = value.lower().replace("-", "_").replace(" ", "_")
        if normalized not in SUPPORTED_DIETARY_TAGS:
            raise ValueError(
                f"Unsupported dietary_tag '{value}'. Allowed: {list(SUPPORTED_DIETARY_TAGS)}"
            )
        return normalized


class RecipeSearchResponse(StrictSchema):
    """Structured output returned by search_dietary_recipes."""

    status: Literal["success"] = "success"
    dietary_tag: str
    excluded_allergens: list[str]
    match_count: int = Field(..., ge=0)
    recipes: list[RecipeSummary]


class NutritionMacroRequest(StrictSchema):
    """Validated input schema for nutrition macro calculation."""

    recipe_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=21,
        description="List of valid recipe IDs (1 to 21) to aggregate macros for.",
    )
    servings_per_recipe: int = Field(
        default=1,
        ge=1,
        le=12,
        description="Number of servings per recipe (1 to 12).",
    )


class NutritionMacroResponse(StrictSchema):
    """Structured output returned by calculate_meal_nutrition_macros."""

    status: Literal["success"] = "success"
    recipe_count: int
    total_calories: int
    total_protein_grams: float
    total_carbs_grams: float
    total_fat_grams: float
    estimated_total_cost_usd: float
    per_meal_average_calories: float


class DietaryProfileInput(StrictSchema):
    """Validated input schema for persisting user dietary preferences."""

    dietary_preferences: list[str] = Field(
        ...,
        description="Preferred dietary styles (e.g., vegetarian, high_protein).",
    )
    allergens: list[str] = Field(
        default_factory=list,
        description="Strict allergens to exclude from all plans and orders.",
    )
    daily_calorie_target: int = Field(
        default=2000,
        ge=1200,
        le=4500,
        description="Target daily calorie intake (1200-4500 kcal).",
    )
    weekly_budget_usd: float = Field(
        default=120.0,
        ge=20.0,
        le=500.0,
        description="Target weekly grocery budget in USD ($20-$500).",
    )


class DietaryProfileResponse(StrictSchema):
    """Structured output confirming saved dietary profile."""

    status: Literal["success"] = "success"
    profile: DietaryProfileInput
    persisted_to_memory: bool


class GroceryLineItem(StrictSchema):
    """A single grocery item line in a shopping list or synthetic order."""

    item_name: str = Field(..., min_length=1, description="Name of the grocery item.")
    quantity: int = Field(..., ge=1, le=50, description="Quantity to order (1-50).")
    estimated_unit_price_usd: float = Field(
        ..., ge=0.25, le=200.0, description="Synthetic unit price in USD."
    )


class GroceryListRequest(StrictSchema):
    """Validated input schema for compiling a pantry-aware grocery list."""

    recipe_ids: list[str] = Field(
        ..., min_length=1, max_length=21, description="Recipe IDs to shop for."
    )
    subtract_pantry: bool = Field(
        default=True,
        description="If true, omit ingredients already stocked in the pantry.",
    )


class GroceryListResponse(StrictSchema):
    """Structured output returned by generate_grocery_shopping_list."""

    status: Literal["success"] = "success"
    items_to_buy: list[GroceryLineItem]
    pantry_items_reused: list[str]
    estimated_subtotal_usd: float


class GroceryOrderRequest(StrictSchema):
    """Validated input schema for high-stakes synthetic grocery order placement."""

    items: list[GroceryLineItem] = Field(
        ..., min_length=1, max_length=40, description="Line items to purchase."
    )
    delivery_window: Literal["morning", "afternoon", "evening"] = Field(
        default="evening",
        description="Preferred synthetic delivery slot.",
    )
    max_budget_usd: float = Field(
        default=150.0,
        ge=5.0,
        le=300.0,
        description="Maximum allowed order total in USD.",
    )


class GroceryOrderResponse(StrictSchema):
    """Structured output returned by place_synthetic_grocery_order."""

    status: Literal["confirmed", "pending_confirmation", "cancelled"]
    order_id: str | None = None
    total_cost_usd: float
    delivery_window: str
    item_count: int
    message: str


class PlannedMeal(StrictSchema):
    """Single planned meal entry inside a structured weekly meal plan."""

    day: str = Field(..., description="Day of week (e.g., Monday).")
    meal_slot: Literal["breakfast", "lunch", "dinner", "snack"]
    recipe_id: str
    recipe_title: str
    calories: int = Field(..., ge=50)
    protein_grams: float = Field(..., ge=0)


class WeeklyMealPlanOutput(StrictSchema):
    """Strict output schema for the Pro-routed nutrition strategist planner."""

    plan_summary: str = Field(
        ..., description="High-level rationale for the weekly plan."
    )
    daily_calorie_target: int = Field(..., ge=1200, le=4500)
    allergens_excluded: list[str] = Field(default_factory=list)
    meals: list[PlannedMeal] = Field(..., min_length=1)
    selected_recipe_ids: list[str] = Field(..., min_length=1)
    estimated_weekly_cost_usd: float = Field(..., ge=0)


def export_tool_json_schemas() -> dict[str, dict[str, Any]]:
    """Export JSON Schema definitions for all tool input/output models."""
    models: dict[str, type[BaseModel]] = {
        "PantryLookupRequest": PantryLookupRequest,
        "PantryLookupResponse": PantryLookupResponse,
        "RecipeSearchRequest": RecipeSearchRequest,
        "RecipeSearchResponse": RecipeSearchResponse,
        "NutritionMacroRequest": NutritionMacroRequest,
        "NutritionMacroResponse": NutritionMacroResponse,
        "DietaryProfileInput": DietaryProfileInput,
        "DietaryProfileResponse": DietaryProfileResponse,
        "GroceryListRequest": GroceryListRequest,
        "GroceryListResponse": GroceryListResponse,
        "GroceryOrderRequest": GroceryOrderRequest,
        "GroceryOrderResponse": GroceryOrderResponse,
        "WeeklyMealPlanOutput": WeeklyMealPlanOutput,
        "ToolErrorResponse": ToolErrorResponse,
    }
    return {name: model.model_json_schema() for name, model in models.items()}

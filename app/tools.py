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

"""Domain-specific, schema-validated synthetic tools for MealCraft Agent.

Every tool follows strict AgentOps interface design:
  - Specific verb-noun naming (e.g., `lookup_pantry_inventory`, `place_synthetic_grocery_order`).
  - Comprehensive Google-style docstrings describing purpose, arguments, returns, and constraints.
  - Explicit Pydantic v2 input/output validation (`app/schemas.py`).
  - Guided error responses with actionable recovery instructions for the LLM.
  - Explicit Human-in-the-Loop (HITL) confirmation gates on high-stakes actions.
"""

from __future__ import annotations

import uuid
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.config import POLICY_CONFIG
from app.memory import get_memory_store
from app.observability.logging_config import get_structured_logger, log_structured_event
from app.schemas import (
    SUPPORTED_ALLERGENS,
    SUPPORTED_DIETARY_TAGS,
    SUPPORTED_PANTRY_CATEGORIES,
    DietaryProfileInput,
    DietaryProfileResponse,
    GroceryLineItem,
    GroceryListRequest,
    GroceryListResponse,
    GroceryOrderRequest,
    GroceryOrderResponse,
    NutritionMacroRequest,
    NutritionMacroResponse,
    PantryItem,
    PantryLookupRequest,
    PantryLookupResponse,
    RecipeSearchRequest,
    RecipeSearchResponse,
    RecipeSummary,
    ToolErrorResponse,
)

_logger = get_structured_logger("mealcraft.tools")

# Strictly synthetic pantry inventory dataset (no external or personal data).
SYNTHETIC_PANTRY: tuple[PantryItem, ...] = (
    PantryItem(item_name="baby spinach", category="produce", quantity=250, unit="g", expires_in_days=3),
    PantryItem(item_name="cherry tomatoes", category="produce", quantity=300, unit="g", expires_in_days=4),
    PantryItem(item_name="broccoli florets", category="produce", quantity=400, unit="g", expires_in_days=5),
    PantryItem(item_name="chicken breast", category="protein", quantity=600, unit="g", expires_in_days=2),
    PantryItem(item_name="chickpeas", category="protein", quantity=400, unit="g", expires_in_days=180),
    PantryItem(item_name="firm tofu", category="protein", quantity=350, unit="g", expires_in_days=7),
    PantryItem(item_name="quinoa", category="grains", quantity=500, unit="g", expires_in_days=240),
    PantryItem(item_name="rolled oats", category="grains", quantity=800, unit="g", expires_in_days=150),
    PantryItem(item_name="oat milk", category="dairy_alt", quantity=1000, unit="ml", expires_in_days=10),
    PantryItem(item_name="olive oil", category="pantry_staples", quantity=500, unit="ml", expires_in_days=300),
    PantryItem(item_name="garlic", category="pantry_staples", quantity=4, unit="pcs", expires_in_days=20),
)

# Strictly synthetic recipe catalog.
SYNTHETIC_RECIPES: dict[str, RecipeSummary] = {
    "REC-001": RecipeSummary(
        recipe_id="REC-001",
        title="Mediterranean Chickpea Quinoa Bowl",
        dietary_tags=["vegetarian", "vegan", "gluten_free", "mediterranean", "dairy_free", "high_protein"],
        allergens=[],
        prep_time_minutes=20,
        calories_per_serving=520,
        protein_grams=21.0,
        carbs_grams=64.0,
        fat_grams=18.0,
        estimated_cost_usd=6.50,
        ingredients=["chickpeas", "quinoa", "cherry tomatoes", "baby spinach", "cucumber", "olive oil", "lemon"],
    ),
    "REC-002": RecipeSummary(
        recipe_id="REC-002",
        title="Lemon Garlic Grilled Chicken & Broccoli",
        dietary_tags=["high_protein", "gluten_free", "dairy_free", "low_carb", "mediterranean"],
        allergens=[],
        prep_time_minutes=25,
        calories_per_serving=480,
        protein_grams=46.0,
        carbs_grams=14.0,
        fat_grams=22.0,
        estimated_cost_usd=8.25,
        ingredients=["chicken breast", "broccoli florets", "garlic", "olive oil", "lemon"],
    ),
    "REC-003": RecipeSummary(
        recipe_id="REC-003",
        title="Crispy Sesame Tofu Stir-Fry",
        dietary_tags=["vegetarian", "vegan", "high_protein", "dairy_free"],
        allergens=["soy", "sesame"],
        prep_time_minutes=25,
        calories_per_serving=510,
        protein_grams=28.0,
        carbs_grams=44.0,
        fat_grams=24.0,
        estimated_cost_usd=7.00,
        ingredients=["firm tofu", "broccoli florets", "bell pepper", "sesame oil", "tamari", "brown rice"],
    ),
    "REC-004": RecipeSummary(
        recipe_id="REC-004",
        title="Berry Protein Overnight Oats",
        dietary_tags=["vegetarian", "vegan", "dairy_free", "gluten_free"],
        allergens=[],
        prep_time_minutes=10,
        calories_per_serving=390,
        protein_grams=18.0,
        carbs_grams=56.0,
        fat_grams=10.0,
        estimated_cost_usd=3.75,
        ingredients=["rolled oats", "oat milk", "blueberries", "chia seeds", "maple syrup"],
    ),
    "REC-005": RecipeSummary(
        recipe_id="REC-005",
        title="Herb Baked Salmon with Sweet Potato",
        dietary_tags=["high_protein", "gluten_free", "dairy_free", "mediterranean"],
        allergens=[],
        prep_time_minutes=30,
        calories_per_serving=590,
        protein_grams=42.0,
        carbs_grams=38.0,
        fat_grams=28.0,
        estimated_cost_usd=11.50,
        ingredients=["salmon fillet", "sweet potato", "baby spinach", "olive oil", "garlic", "lemon"],
    ),
    "REC-006": RecipeSummary(
        recipe_id="REC-006",
        title="Spinach & Mushroom Lentil Skillet",
        dietary_tags=["vegetarian", "vegan", "gluten_free", "dairy_free", "high_protein", "low_carb"],
        allergens=[],
        prep_time_minutes=22,
        calories_per_serving=440,
        protein_grams=24.0,
        carbs_grams=46.0,
        fat_grams=14.0,
        estimated_cost_usd=5.80,
        ingredients=["red lentils", "baby spinach", "cremini mushrooms", "cherry tomatoes", "garlic", "olive oil"],
    ),
    "REC-007": RecipeSummary(
        recipe_id="REC-007",
        title="Thai Peanut Veggie Noodle Bowl",
        dietary_tags=["vegetarian", "vegan", "dairy_free"],
        allergens=["peanuts", "soy", "gluten"],
        prep_time_minutes=20,
        calories_per_serving=560,
        protein_grams=19.0,
        carbs_grams=68.0,
        fat_grams=23.0,
        estimated_cost_usd=6.40,
        ingredients=["rice noodles", "peanut butter", "carrots", "bell pepper", "tamari", "lime"],
    ),
}

SYNTHETIC_UNIT_PRICES: dict[str, float] = {
    "cucumber": 1.50,
    "lemon": 0.75,
    "bell pepper": 1.80,
    "sesame oil": 5.50,
    "tamari": 4.75,
    "brown rice": 3.50,
    "blueberries": 4.25,
    "chia seeds": 5.00,
    "maple syrup": 6.50,
    "salmon fillet": 9.50,
    "sweet potato": 2.25,
    "red lentils": 3.25,
    "cremini mushrooms": 3.75,
    "rice noodles": 3.40,
    "peanut butter": 4.50,
    "carrots": 2.00,
    "lime": 0.60,
}

# In-memory synthetic pending order ledger for cancel/status demonstration.
_SYNTHETIC_ORDERS: dict[str, dict[str, Any]] = {}


def _format_validation_error(
    error_code: str, exc: ValidationError, recovery_hint: str, valid_options: list[str]
) -> dict[str, Any]:
    return ToolErrorResponse(
        error_code=error_code,
        message="; ".join(err["msg"] for err in exc.errors()),
        recovery_hint=recovery_hint,
        valid_options=valid_options,
    ).model_dump()


def lookup_pantry_inventory(
    category: str,
    expiring_within_days: int | None,
) -> dict[str, Any]:
    """Inspect current synthetic household pantry items by category and freshness.

    Use this tool before suggesting recipes or compiling grocery lists so meals
    prioritize soon-to-expire ingredients and avoid buying duplicates.

    Args:
        category: Pantry category filter. Must be one of: 'all', 'produce',
            'protein', 'grains', 'dairy_alt', or 'pantry_staples'.
        expiring_within_days: Optional integer (1-365) to filter only items
            expiring within this many days. Pass None to return all items.

    Returns:
        Schema-validated dict matching PantryLookupResponse with 'status',
        'category', 'item_count', and 'items', or ToolErrorResponse with
        recovery instructions on invalid input.
    """
    try:
        req = PantryLookupRequest(
            category=category, expiring_within_days=expiring_within_days
        )
    except ValidationError as exc:
        return _format_validation_error(
            error_code="INVALID_PANTRY_QUERY",
            exc=exc,
            recovery_hint=(
                "Retry lookup_pantry_inventory using a supported category and "
                "expiring_within_days between 1 and 365 (or None)."
            ),
            valid_options=list(SUPPORTED_PANTRY_CATEGORIES),
        )

    matched = [
        item
        for item in SYNTHETIC_PANTRY
        if (req.category == "all" or item.category == req.category)
        and (
            req.expiring_within_days is None
            or item.expires_in_days <= req.expiring_within_days
        )
    ]
    return PantryLookupResponse(
        category=req.category,
        item_count=len(matched),
        items=matched,
    ).model_dump()


def search_dietary_recipes(
    dietary_tag: str,
    excluded_allergens: list[str],
    max_prep_time_minutes: int,
) -> dict[str, Any]:
    """Search the synthetic recipe catalog filtered by diet, allergens, and prep time.

    Always pass the user's known allergens in `excluded_allergens` to guarantee
    unsafe recipes are filtered out before meal planning.

    Args:
        dietary_tag: Dietary style tag. Must be one of: 'vegetarian', 'vegan',
            'gluten_free', 'high_protein', 'mediterranean', 'dairy_free', 'low_carb'.
        excluded_allergens: List of allergens to exclude (e.g., ['peanuts', 'soy']).
            Pass an empty list [] if none.
        max_prep_time_minutes: Maximum prep time in minutes (integer between 5 and 240).

    Returns:
        Schema-validated dict matching RecipeSearchResponse with matching recipes
        and nutritional metadata, or ToolErrorResponse with recovery steps if
        validation fails or no recipes match.
    """
    try:
        req = RecipeSearchRequest(
            dietary_tag=dietary_tag,
            excluded_allergens=excluded_allergens,
            max_prep_time_minutes=max_prep_time_minutes,
        )
    except ValidationError as exc:
        return _format_validation_error(
            error_code="INVALID_RECIPE_SEARCH",
            exc=exc,
            recovery_hint=(
                "Retry search_dietary_recipes with one of the supported dietary tags "
                "and max_prep_time_minutes between 5 and 240."
            ),
            valid_options=list(SUPPORTED_DIETARY_TAGS),
        )

    excluded_set = {a.lower().strip() for a in req.excluded_allergens}
    matches = [
        recipe
        for recipe in SYNTHETIC_RECIPES.values()
        if req.dietary_tag in recipe.dietary_tags
        and recipe.prep_time_minutes <= req.max_prep_time_minutes
        and not (excluded_set & set(recipe.allergens))
    ]
    if not matches:
        return ToolErrorResponse(
            error_code="NO_RECIPES_FOUND",
            message=(
                f"No recipes matched dietary_tag='{req.dietary_tag}' with "
                f"max_prep_time_minutes={req.max_prep_time_minutes} and "
                f"excluded_allergens={list(excluded_set)}."
            ),
            recovery_hint=(
                "Increase max_prep_time_minutes (e.g., to 45) or try a broader "
                "dietary_tag such as 'gluten_free' or 'dairy_free'."
            ),
            valid_options=list(SUPPORTED_DIETARY_TAGS),
        ).model_dump()

    return RecipeSearchResponse(
        dietary_tag=req.dietary_tag,
        excluded_allergens=sorted(excluded_set),
        match_count=len(matches),
        recipes=matches,
    ).model_dump()


def calculate_meal_nutrition_macros(
    recipe_ids: list[str],
    servings_per_recipe: int,
) -> dict[str, Any]:
    """Aggregate calories, protein, carbs, fat, and estimated cost across recipes.

    Use this tool to validate whether a proposed set of meals meets the user's
    daily calorie target and weekly grocery budget.

    Args:
        recipe_ids: Non-empty list of valid synthetic recipe IDs (e.g., ['REC-001', 'REC-004']).
        servings_per_recipe: Integer servings multiplier per recipe (1 to 12).

    Returns:
        Schema-validated dict matching NutritionMacroResponse, or ToolErrorResponse
        listing valid recipe IDs if any requested ID does not exist.
    """
    try:
        req = NutritionMacroRequest(
            recipe_ids=recipe_ids, servings_per_recipe=servings_per_recipe
        )
    except ValidationError as exc:
        return _format_validation_error(
            error_code="INVALID_MACRO_REQUEST",
            exc=exc,
            recovery_hint="Provide 1 to 21 valid recipe IDs and servings_per_recipe between 1 and 12.",
            valid_options=sorted(SYNTHETIC_RECIPES.keys()),
        )

    unknown = [rid for rid in req.recipe_ids if rid not in SYNTHETIC_RECIPES]
    if unknown:
        return ToolErrorResponse(
            error_code="UNKNOWN_RECIPE_IDS",
            message=f"Recipe IDs not found in catalog: {unknown}.",
            recovery_hint=(
                "Call search_dietary_recipes first to discover valid recipe_id values, "
                "then retry calculate_meal_nutrition_macros with valid IDs."
            ),
            valid_options=sorted(SYNTHETIC_RECIPES.keys()),
        ).model_dump()

    total_cal = 0
    total_protein = 0.0
    total_carbs = 0.0
    total_fat = 0.0
    total_cost = 0.0
    for rid in req.recipe_ids:
        rec = SYNTHETIC_RECIPES[rid]
        total_cal += rec.calories_per_serving * req.servings_per_recipe
        total_protein += rec.protein_grams * req.servings_per_recipe
        total_carbs += rec.carbs_grams * req.servings_per_recipe
        total_fat += rec.fat_grams * req.servings_per_recipe
        total_cost += rec.estimated_cost_usd * req.servings_per_recipe

    return NutritionMacroResponse(
        recipe_count=len(req.recipe_ids),
        total_calories=total_cal,
        total_protein_grams=round(total_protein, 1),
        total_carbs_grams=round(total_carbs, 1),
        total_fat_grams=round(total_fat, 1),
        estimated_total_cost_usd=round(total_cost, 2),
        per_meal_average_calories=round(total_cal / len(req.recipe_ids), 1),
    ).model_dump()


def save_user_dietary_profile(
    dietary_preferences: list[str],
    allergens: list[str],
    daily_calorie_target: int,
    weekly_budget_usd: float,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Save the user's dietary preferences, allergens, calorie target, and budget.

    Stores the validated profile in user-scoped session state (`user:dietary_profile`)
    and persists a PII-scrubbed snapshot to the persistent memory store for future turns.

    Args:
        dietary_preferences: Preferred dietary tags (e.g., ['mediterranean', 'high_protein']).
        allergens: Strict allergens to exclude from all recipes and orders (e.g., ['peanuts']).
        daily_calorie_target: Target daily calories between 1200 and 4500.
        weekly_budget_usd: Weekly grocery budget in USD between 20.0 and 500.0.

    Returns:
        Schema-validated dict matching DietaryProfileResponse, or ToolErrorResponse
        with allowed tags/allergens if validation fails.
    """
    try:
        profile = DietaryProfileInput(
            dietary_preferences=dietary_preferences,
            allergens=allergens,
            daily_calorie_target=daily_calorie_target,
            weekly_budget_usd=weekly_budget_usd,
        )
    except ValidationError as exc:
        return _format_validation_error(
            error_code="INVALID_DIETARY_PROFILE",
            exc=exc,
            recovery_hint=(
                "Ensure daily_calorie_target is 1200-4500 and weekly_budget_usd is 20-500, "
                "then retry save_user_dietary_profile."
            ),
            valid_options=list(SUPPORTED_DIETARY_TAGS) + list(SUPPORTED_ALLERGENS),
        )

    profile_dict = profile.model_dump()
    tool_context.state["user:dietary_profile"] = profile_dict

    invocation_ctx = getattr(tool_context, "_invocation_context", None)
    session = getattr(invocation_ctx, "session", None)
    user_id = getattr(session, "user_id", "default_user")
    get_memory_store().save_memory(
        user_id=user_id,
        topic="dietary_profile",
        content=(
            f"Preferences: {profile.dietary_preferences}; Allergens: {profile.allergens}; "
            f"Calories: {profile.daily_calorie_target}; Budget: ${profile.weekly_budget_usd:.2f}"
        ),
        metadata=profile_dict,
    )

    return DietaryProfileResponse(
        profile=profile,
        persisted_to_memory=True,
    ).model_dump()


def recall_user_dietary_memory(
    query: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Retrieve previously saved dietary preferences and meal history from persistent memory.

    Args:
        query: Natural-language search query (e.g., 'allergens and budget').

    Returns:
        Dict with 'status', 'current_session_profile', and semantically matched
        'memories' from the persistent dietary memory store.
    """
    invocation_ctx = getattr(tool_context, "_invocation_context", None)
    session = getattr(invocation_ctx, "session", None)
    user_id = getattr(session, "user_id", "default_user")
    memories = get_memory_store().search_memories(user_id=user_id, query=query, top_k=5)
    return {
        "status": "success",
        "current_session_profile": tool_context.state.get("user:dietary_profile"),
        "memories": memories,
    }


def generate_grocery_shopping_list(
    recipe_ids: list[str],
    subtract_pantry: bool,
) -> dict[str, Any]:
    """Compile a deduplicated grocery shopping list for a set of planned recipes.

    Automatically compares recipe ingredients against current synthetic pantry
    inventory when `subtract_pantry=True` to minimize food waste and cost.

    Args:
        recipe_ids: Non-empty list of valid recipe IDs (e.g., ['REC-001', 'REC-005']).
        subtract_pantry: If True, exclude ingredients already stocked in the pantry.

    Returns:
        Schema-validated dict matching GroceryListResponse with items_to_buy,
        pantry_items_reused, and estimated_subtotal_usd, or ToolErrorResponse on error.
    """
    try:
        req = GroceryListRequest(
            recipe_ids=recipe_ids, subtract_pantry=subtract_pantry
        )
    except ValidationError as exc:
        return _format_validation_error(
            error_code="INVALID_GROCERY_LIST_REQUEST",
            exc=exc,
            recovery_hint="Provide 1-21 valid recipe IDs and a boolean subtract_pantry flag.",
            valid_options=sorted(SYNTHETIC_RECIPES.keys()),
        )

    unknown = [rid for rid in req.recipe_ids if rid not in SYNTHETIC_RECIPES]
    if unknown:
        return ToolErrorResponse(
            error_code="UNKNOWN_RECIPE_IDS",
            message=f"Cannot compile grocery list; unknown recipe IDs: {unknown}.",
            recovery_hint=(
                "Use search_dietary_recipes to obtain valid recipe IDs and retry "
                "generate_grocery_shopping_list."
            ),
            valid_options=sorted(SYNTHETIC_RECIPES.keys()),
        ).model_dump()

    pantry_names = {item.item_name.lower() for item in SYNTHETIC_PANTRY}
    counts: dict[str, int] = {}
    reused: set[str] = set()

    for rid in req.recipe_ids:
        for ingredient in SYNTHETIC_RECIPES[rid].ingredients:
            norm = ingredient.lower()
            if req.subtract_pantry and norm in pantry_names:
                reused.add(norm)
            else:
                counts[norm] = counts.get(norm, 0) + 1

    items_to_buy = [
        GroceryLineItem(
            item_name=name,
            quantity=qty,
            estimated_unit_price_usd=SYNTHETIC_UNIT_PRICES.get(name, 3.00),
        )
        for name, qty in sorted(counts.items())
    ]
    subtotal = round(
        sum(item.quantity * item.estimated_unit_price_usd for item in items_to_buy), 2
    )
    return GroceryListResponse(
        items_to_buy=items_to_buy,
        pantry_items_reused=sorted(reused),
        estimated_subtotal_usd=subtotal,
    ).model_dump()


def _requires_order_confirmation(
    items: list[dict[str, Any]],
    delivery_window: str,
    max_budget_usd: float,
) -> bool:
    """Conditional HITL predicate: require explicit human approval for all orders above threshold."""
    del delivery_window, max_budget_usd
    total = sum(
        float(item.get("quantity", 1)) * float(item.get("estimated_unit_price_usd", 0.0))
        for item in items
        if isinstance(item, dict)
    )
    return total >= POLICY_CONFIG.hitl_confirmation_threshold_usd


def place_synthetic_grocery_order(
    items: list[dict[str, Any]],
    delivery_window: str,
    max_budget_usd: float,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Place a synthetic grocery delivery order behind an explicit Human-in-the-Loop gate.

    HIGH-STAKES ACTION: This tool ALWAYS requires explicit human confirmation via
    ADK's `tool_context.request_confirmation` (and `FunctionTool(require_confirmation=...)`)
    before committing the synthetic order. Never bypass confirmation.

    Args:
        items: Non-empty list of grocery item dicts, each containing 'item_name' (str),
            'quantity' (int, 1-50), and 'estimated_unit_price_usd' (float, 0.25-200.0).
        delivery_window: Delivery slot; must be 'morning', 'afternoon', or 'evening'.
        max_budget_usd: User's maximum approved spend for this order (5.0-300.0 USD).

    Returns:
        Schema-validated dict matching GroceryOrderResponse ('pending_confirmation',
        'confirmed', or 'cancelled'), or ToolErrorResponse with recovery guidance.
    """
    try:
        parsed_items = [GroceryLineItem(**item) for item in items]
        req = GroceryOrderRequest(
            items=parsed_items,
            delivery_window=delivery_window,  # type: ignore[arg-type]
            max_budget_usd=max_budget_usd,
        )
    except (ValidationError, TypeError) as exc:
        if isinstance(exc, ValidationError):
            return _format_validation_error(
                error_code="INVALID_ORDER_PAYLOAD",
                exc=exc,
                recovery_hint=(
                    "Ensure every item has item_name, quantity (1-50), and "
                    "estimated_unit_price_usd (0.25-200.0), and delivery_window is "
                    "'morning', 'afternoon', or 'evening'."
                ),
                valid_options=["morning", "afternoon", "evening"],
            )
        return ToolErrorResponse(
            error_code="INVALID_ORDER_PAYLOAD",
            message=str(exc),
            recovery_hint="Pass a list of structured item dicts from generate_grocery_shopping_list.",
            valid_options=["morning", "afternoon", "evening"],
        ).model_dump()

    total_cost = round(
        sum(item.quantity * item.estimated_unit_price_usd for item in req.items), 2
    )
    if total_cost > req.max_budget_usd:
        return ToolErrorResponse(
            error_code="ORDER_EXCEEDS_USER_BUDGET",
            message=(
                f"Calculated order total ${total_cost:.2f} exceeds requested "
                f"max_budget_usd ${req.max_budget_usd:.2f}."
            ),
            recovery_hint=(
                "Remove optional items, reduce quantities, or ask the user to confirm "
                "a higher budget before retrying place_synthetic_grocery_order."
            ),
            valid_options=[],
        ).model_dump()

    confirmation = getattr(tool_context, "tool_confirmation", None)
    if confirmation is None:
        hint = (
            f"Confirm synthetic grocery order of {len(req.items)} item(s) "
            f"totaling ${total_cost:.2f} for {req.delivery_window} delivery?"
        )
        tool_context.request_confirmation(
            hint=hint,
            payload={
                "total_cost_usd": total_cost,
                "delivery_window": req.delivery_window,
                "item_count": len(req.items),
                "items": [i.model_dump() for i in req.items],
            },
        )
        log_structured_event(
            _logger,
            "hitl_confirmation_requested",
            "Paused synthetic grocery order awaiting human confirmation.",
            total_cost_usd=total_cost,
            item_count=len(req.items),
        )
        return GroceryOrderResponse(
            status="pending_confirmation",
            order_id=None,
            total_cost_usd=total_cost,
            delivery_window=req.delivery_window,
            item_count=len(req.items),
            message=f"Awaiting explicit human approval: {hint}",
        ).model_dump()

    if not confirmation.confirmed:
        return GroceryOrderResponse(
            status="cancelled",
            order_id=None,
            total_cost_usd=total_cost,
            delivery_window=req.delivery_window,
            item_count=len(req.items),
            message="Synthetic grocery order was declined by the user and NOT placed.",
        ).model_dump()

    order_id = f"SYN-ORD-{uuid.uuid4().hex[:8].upper()}"
    _SYNTHETIC_ORDERS[order_id] = {
        "order_id": order_id,
        "status": "confirmed",
        "total_cost_usd": total_cost,
        "delivery_window": req.delivery_window,
        "items": [i.model_dump() for i in req.items],
    }
    tool_context.state["last_synthetic_order_id"] = order_id
    return GroceryOrderResponse(
        status="confirmed",
        order_id=order_id,
        total_cost_usd=total_cost,
        delivery_window=req.delivery_window,
        item_count=len(req.items),
        message=(
            f"Synthetic order {order_id} confirmed for {req.delivery_window} delivery "
            f"(total ${total_cost:.2f})."
        ),
    ).model_dump()


def cancel_pending_grocery_order(
    order_id: str,
    reason: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Cancel an existing synthetic grocery order with explicit human confirmation.

    Args:
        order_id: Synthetic order identifier (format 'SYN-ORD-XXXXXXXX').
        reason: Brief human-readable reason for cancelling the order.

    Returns:
        Dict describing cancellation status or ToolErrorResponse with valid active
        order IDs if the order does not exist.
    """
    if order_id not in _SYNTHETIC_ORDERS:
        return ToolErrorResponse(
            error_code="ORDER_NOT_FOUND",
            message=f"Synthetic order '{order_id}' was not found.",
            recovery_hint=(
                "Confirm the exact order_id with the user (format SYN-ORD-XXXXXXXX) "
                "before retrying cancel_pending_grocery_order."
            ),
            valid_options=sorted(_SYNTHETIC_ORDERS.keys()),
        ).model_dump()

    confirmation = getattr(tool_context, "tool_confirmation", None)
    if confirmation is None:
        hint = f"Confirm cancellation of synthetic order {order_id} (reason: {reason})?"
        tool_context.request_confirmation(
            hint=hint,
            payload={"order_id": order_id, "reason": reason},
        )
        return {
            "status": "pending_confirmation",
            "order_id": order_id,
            "message": f"Awaiting explicit human approval: {hint}",
        }

    if not confirmation.confirmed:
        return {
            "status": "kept_active",
            "order_id": order_id,
            "message": f"Cancellation declined; order {order_id} remains active.",
        }

    _SYNTHETIC_ORDERS[order_id]["status"] = "cancelled"
    return {
        "status": "cancelled",
        "order_id": order_id,
        "message": f"Synthetic order {order_id} has been cancelled (reason: {reason}).",
    }


# Wrapped FunctionTools with explicit ADK require_confirmation HITL hooks.
place_synthetic_grocery_order_tool = FunctionTool(
    place_synthetic_grocery_order,
    require_confirmation=_requires_order_confirmation,
)

cancel_pending_grocery_order_tool = FunctionTool(
    cancel_pending_grocery_order,
    require_confirmation=True,
)

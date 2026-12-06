# MealCraft Agent — Personal Meal & Grocery Concierge (ADK Multi-Agent Reference)

> **Synthetic Toy Project Notice:** MealCraft is a strictly synthetic/toy Concierge Agent built for the **AI in 5 Days Assessment**. It contains zero proprietary data, internal endpoints, or hardcoded credentials; all pantry inventories, recipes, prices, and grocery orders are synthetic fixtures.

MealCraft is a production-styled multi-agent concierge built with **Google Agent Development Kit (ADK)**, **FastAPI**, **A2A Protocol**, **OpenTelemetry**, **Terraform IaC**, and **GitHub Actions CI/CD**, scaffolded and managed with **`agents-cli`**.

---

## Problem & Solution

- **Problem:** Planning balanced weekly meals while minimizing food waste, respecting strict allergies, and staying within a grocery budget is repetitive and error-prone.
- **Solution:** MealCraft coordinates specialized ADK agents with strategic Flash/Pro model routing, persistent SQLite/Cloud SQL session state, async PII-scrubbed memory consolidation, runner-wide safety/policy guardrails, and explicit Human-in-the-Loop (HITL) approval before placing or cancelling any synthetic grocery order.

---

## Architecture

```mermaid
flowchart TD
    User["User / ADK Web / A2A Client"] --> Guardrail["SafetyAndPolicyGuardrailPlugin\n(Input Injection, Allergen Policy, Output PII & Self-Eval)"]
    Guardrail --> Audit["ObservabilityAndAuditPlugin\n(Intent vs. Outcome JSON Logs + OTel Spans)"]
    Audit --> Root["mealcraft_agent (Coordinator — Gemini Flash)\nPreloadMemoryTool + Async Memory Callback"]

    Root --> Pantry["pantry_and_recipe_agent\n(Gemini Flash — Fast Lookups & Macros)"]
    Root --> Pipeline["meal_plan_pipeline (SequentialAgent)"]
    Root --> Order["order_concierge_agent\n(Gemini Flash — HITL Confirmation Gates)"]

    Pipeline --> Strategist["nutrition_strategist_agent\n(Gemini Pro — Multi-Constraint Planning)"]
    Strategist --> Compiler["grocery_compiler_agent\n(Gemini Flash — Pantry-Subtracted List)"]

    Root -.-> Compaction["EventsCompactionConfig + ContextCacheConfig"]
    Root -.-> Sessions["DatabaseSessionService (Cloud SQL / SQLite)"]
    Root -.-> Memory["PersistentDietaryMemoryStore / Vertex AI Memory Bank"]
```

---

## AgentOps Rubric Coverage Matrix

| Category | Criterion | Implementation Evidence |
| --- | --- | --- |
| **1. Tool & Interface Design** | Comprehensive Tool Docstrings | [`app/tools.py`](app/tools.py) — Google-style docstrings documenting purpose, args, constraints, returns, and recovery rules on all 7 tools. |
| | Descriptive Naming | [`app/tools.py`](app/tools.py) — `lookup_pantry_inventory`, `search_dietary_recipes`, `calculate_meal_nutrition_macros`, `save_user_dietary_profile`, `recall_user_dietary_memory`, `generate_grocery_shopping_list`, `place_synthetic_grocery_order`, `cancel_pending_grocery_order`. |
| | Explicit JSON Schemas | [`app/schemas.py`](app/schemas.py) — Strict Pydantic v2 input/output schemas (`extra="forbid"`, numeric bounds, literals) + `export_tool_json_schemas()`. |
| | Guided Error Handling | [`app/tools.py`](app/tools.py) & [`app/schemas.py`](app/schemas.py) — `ToolErrorResponse` with `error_code`, `message`, `recovery_hint`, and `valid_options` returned instead of raw exceptions. |
| **2. Context & Memory** | Robust System Instructions | [`app/prompts.py`](app/prompts.py) — Full constitutions for Coordinator, Pantry Specialist, Nutrition Strategist, Grocery Compiler, and Order Concierge. |
| | History Compaction | [`app/agent.py`](app/agent.py) — Native ADK `EventsCompactionConfig(token_threshold=24000, event_retention_size=6, summarizer=LlmEventSummarizer(...))` + `ContextCacheConfig`. |
| | Persistent Session State | [`app/app_utils/services.py`](app/app_utils/services.py) & [`app/memory.py`](app/memory.py) — `DatabaseSessionService` (Cloud SQL PostgreSQL in prod, SQLite locally) + SQLite semantic memory store & `VertexAiMemoryBankService`. |
| | Async Memory Operations | [`app/memory.py`](app/memory.py) — Non-blocking `schedule_async_memory_consolidation()` via `asyncio.create_task` + `asyncio.to_thread` in `after_agent_memory_callback`. |
| **3. Orchestration & Logic** | Multi-Agent Patterns | [`app/agent.py`](app/agent.py) — Coordinator (`mealcraft_agent`) delegating to specialist agents and a deterministic `SequentialAgent` (`meal_plan_pipeline`). |
| | Strategic Model Routing | [`app/config.py`](app/config.py) & [`app/agent.py`](app/agent.py) — `ModelRoutingConfig` routes fast lookups/compilation/routing to `gemini-3.8-flash` (`ModelTier.FAST`) and multi-constraint planning to `gemini-3.1-pro-preview` (`ModelTier.PLANNING`). |
| | Guardrails & Policy Plugins | [`app/plugins/safety_guardrail_plugin.py`](app/plugins/safety_guardrail_plugin.py) — Runner-wide `BasePlugin` preventing session poisoning, blocking prompt injections, enforcing allergen/budget policies, performing output self-eval, and supporting Google Cloud Model Armor. |
| | Human-in-the-Loop Hooks | [`app/tools.py`](app/tools.py) & [`app/agent.py`](app/agent.py) — `ResumabilityConfig(is_resumable=True)`, `FunctionTool(..., require_confirmation=...)`, and `tool_context.request_confirmation(...)` pausing high-stakes order placement and cancellation. |
| **4. Observability & Tracing** | Structured JSON Logging | [`app/observability/logging_config.py`](app/observability/logging_config.py) — `StructuredJsonFormatter` emitting Cloud Logging-compatible JSON with trace/span correlation and zero bare `print()` calls. |
| | Intent vs. Outcome Capture | [`app/plugins/observability_plugin.py`](app/plugins/observability_plugin.py) — Logs `tool_intent` before execution and `tool_outcome` (with `actual_status`, `intent_matched`, `latency_ms`) after execution or error. |
| | Distributed Tracing | [`app/observability/tracing.py`](app/observability/tracing.py) & [`app/fast_api_app.py`](app/fast_api_app.py) — OpenTelemetry spans (`mealcraft.invocation`, `mealcraft.tool.*`, `mealcraft.guardrail.*`, `mealcraft.memory.*`) + Cloud Trace via `otel_to_cloud=True`. |
| | PII Redaction | [`app/observability/pii_redactor.py`](app/observability/pii_redactor.py) — Active PII/secret scrubbing in logging, memory writes, and guardrail hooks, with optional Google Cloud DLP (`MEALCRAFT_ENABLE_CLOUD_DLP=true`). |
| **5. Infrastructure & CI/CD** | Automated Evaluation Suites | [`tests/eval/`](tests/eval/) & [`tests/unit/`](tests/unit/) — Golden dataset (`mealcraft_golden.json`), LLM-as-judge (`response_quality.py`), deterministic policy/PII regression metric (`policy_metrics.py`), and `pytest` suites. |
| | Infrastructure as Code | [`deployment/terraform/`](deployment/terraform/) & [`.github/workflows/`](.github/workflows/) — Full Terraform modules (Cloud Run, Cloud SQL, Secret Manager, GCS, BigQuery telemetry, WIF) + GitHub Actions CI/CD + `agents-cli` lifecycle commands. |
| | Secure Secret Management | [`app/app_utils/secrets.py`](app/app_utils/secrets.py) & [`deployment/terraform/single-project/service.tf`](deployment/terraform/single-project/service.tf) — Google Cloud Secret Manager (`SecretManagerServiceClient` + Terraform `secret_key_ref`); zero hardcoded keys. |

---

## Project Structure

```text
mealcraft-agent/
├── app/
│   ├── agent.py                          # Multi-agent orchestration, compaction, caching, plugins
│   ├── config.py                         # Strategic Flash/Pro model routing & policy config
│   ├── prompts.py                        # Agent constitutions & specialist instructions
│   ├── schemas.py                        # Strict Pydantic v2 input/output & error schemas
│   ├── tools.py                          # 7 domain-specific tools + HITL confirmation hooks
│   ├── memory.py                         # Persistent SQLite semantic memory + async consolidation
│   ├── fast_api_app.py                   # FastAPI + ADK Web + A2A + OpenTelemetry entrypoint
│   ├── app_utils/
│   │   ├── secrets.py                    # Google Cloud Secret Manager loader
│   │   ├── services.py                   # Cloud SQL / SQLite persistent sessions & memory services
│   │   └── a2a.py                        # A2A protocol routes
│   ├── observability/
│   │   ├── logging_config.py             # Structured JSON logging formatter
│   │   ├── tracing.py                    # OpenTelemetry span & W3C trace context helpers
│   │   └── pii_redactor.py               # Regex + optional Cloud DLP PII scrubber
│   └── plugins/
│       ├── safety_guardrail_plugin.py    # Input/tool/output safety & policy plugin
│       └── observability_plugin.py       # Intent vs. Outcome audit & tracing plugin
├── deployment/terraform/                 # Terraform IaC (single-project & multi-env CI/CD)
├── .github/workflows/                    # GitHub Actions PR checks, staging & prod deploy
├── tests/
│   ├── unit/test_mealcraft_agentops.py   # Deterministic unit tests for all AgentOps contracts
│   ├── integration/test_agent.py         # End-to-end streaming & guardrail integration tests
│   └── eval/                             # Golden dataset, LLM-judge & policy regression metrics
├── Dockerfile
├── agents-cli-manifest.yaml
├── .env.example
└── pyproject.toml
```

---

## Quick Start (`agents-cli` & `uv`)

### Prerequisites
- Python 3.11–3.13 & [`uv`](https://docs.astral.sh/uv/)
- [`agents-cli`](https://pypi.org/project/google-agents-cli/) (`uv tool install google-agents-cli`)
- [Terraform](https://developer.hashicorp.com/terraform/downloads) & [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) (for cloud deployment)

### 1. Configure Environment & Install
```bash
cp .env.example .env
# Edit .env with your GCP project ID (ADC) or GEMINI_API_KEY
uv sync --group dev --extra lint
```

### 2. Run Locally with `agents-cli`
```bash
# One-shot CLI smoke test
agents-cli run "What items in my pantry expire within 4 days?"

# Interactive ADK Web playground (auto-reloads on edit)
agents-cli playground
```

### 3. Run Unit Tests, Linting & Automated Evaluations
```bash
# Credential-free unit tests covering tools, schemas, HITL, PII, tracing, memory & guardrails
uv run pytest tests/unit

# Linting & static checks
uv run ruff check app tests

# End-to-end integration tests (requires ADC or GEMINI_API_KEY)
uv run pytest tests/integration

# Automated golden-dataset evaluation suite (LLM-as-judge + deterministic policy/PII metric)
agents-cli eval run --dataset tests/eval/datasets/mealcraft_golden.json
```

### 4. Provision Infrastructure & Deploy (Terraform + `agents-cli`)
```bash
# Provision Cloud Run, Cloud SQL, Secret Manager, GCS & BigQuery telemetry via Terraform
agents-cli infra single-project --project <your-gcp-project-id>

# Or set up full GitHub Actions CI/CD + staging/prod environments
agents-cli infra cicd

# Deploy container to Cloud Run
agents-cli deploy
```

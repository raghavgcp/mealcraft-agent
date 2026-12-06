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

"""Process-wide ADK session, memory, and artifact services shared by every serving surface.

Supports three persistent/dev backends seamlessly:
  1. Cloud SQL PostgreSQL (`postgresql+asyncpg://...`) in Cloud Run production when
     `INSTANCE_CONNECTION_NAME` and `DB_PASS` (from Secret Manager) are provided.
  2. Local persistent SQLite (`sqlite+aiosqlite:///...`) via `DatabaseSessionService`
     when `SESSION_DB_URL` is configured or persistent local mode is active.
  3. `InMemorySessionService` when `USE_IN_MEMORY_SESSION=true` (fast unit/CI tests).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from urllib.parse import quote

from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.adk.cli.service_registry import get_service_registry
from google.adk.cli.utils.service_factory import create_session_service_from_options
from google.adk.memory import InMemoryMemoryService, VertexAiMemoryBankService
from google.adk.sessions import DatabaseSessionService, InMemorySessionService

from app.app_utils.secrets import get_secret
from app.observability.logging_config import get_structured_logger, log_structured_event

SESSION_SERVICE_URI = "shared://session"
ARTIFACT_SERVICE_URI = "shared://artifact"

_AGENT_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_logger = get_structured_logger("mealcraft.services")


@functools.cache
def get_session_service():
    """Process-wide persistent session service shared across ADK web and A2A surfaces."""
    if os.environ.get("USE_IN_MEMORY_SESSION", "false").lower() == "true":
        return InMemorySessionService()

    db_user = os.environ.get("DB_USER", "postgres")
    db_name = os.environ.get("DB_NAME", "postgres")
    db_pass = get_secret(
        os.environ.get("DB_PASS_SECRET_NAME", "mealcraft-agent-db-password"),
        env_var="DB_PASS",
    )
    instance_connection_name = os.environ.get("INSTANCE_CONNECTION_NAME")

    if instance_connection_name and db_pass:
        encoded_user = quote(db_user, safe="")
        encoded_pass = quote(db_pass, safe="")
        encoded_instance = instance_connection_name.replace(":", "%3A")
        session_service_uri = (
            f"postgresql+asyncpg://{encoded_user}:{encoded_pass}@"
            f"/{db_name}?host=/cloudsql/{encoded_instance}"
        )
        log_structured_event(
            _logger,
            "session_service_initialized",
            "Initialized persistent Cloud SQL PostgreSQL session service.",
            backend="cloud_sql_postgres",
        )
        return create_session_service_from_options(
            base_dir=_AGENT_DIR, session_service_uri=session_service_uri
        )

    explicit_db_url = os.environ.get("SESSION_DB_URL")
    if explicit_db_url:
        log_structured_event(
            _logger,
            "session_service_initialized",
            "Initialized persistent SQLAlchemy DatabaseSessionService.",
            backend="database_url",
        )
        return DatabaseSessionService(db_url=explicit_db_url)

    data_dir = Path(_AGENT_DIR) / ".data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = data_dir / "mealcraft_sessions.db"
    sqlite_url = f"sqlite+aiosqlite:///{sqlite_path}"
    log_structured_event(
        _logger,
        "session_service_initialized",
        "Initialized persistent local SQLite DatabaseSessionService.",
        backend="sqlite_persistent",
        db_path=str(sqlite_path),
    )
    return DatabaseSessionService(db_url=sqlite_url)


@functools.cache
def get_memory_service():
    """Process-wide memory service: Vertex AI Memory Bank when configured, else InMemory."""
    agent_engine_id = os.environ.get("VERTEX_AGENT_ENGINE_ID")
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = os.environ.get("VERTEX_MEMORY_LOCATION", "us-central1")
    if agent_engine_id and project_id:
        log_structured_event(
            _logger,
            "memory_service_initialized",
            "Initialized Vertex AI Memory Bank service.",
            backend="vertex_ai_memory_bank",
            location=location,
        )
        return VertexAiMemoryBankService(
            project=project_id,
            location=location,
            agent_engine_id=agent_engine_id,
        )
    return InMemoryMemoryService()


@functools.cache
def get_artifact_service():
    """Process-wide artifact service: GCS when a bucket is set, else in-memory."""
    if bucket := os.environ.get("LOGS_BUCKET_NAME"):
        return GcsArtifactService(bucket_name=bucket)
    return InMemoryArtifactService()


_registry = get_service_registry()
_registry.register_session_service("shared", lambda uri, **kw: get_session_service())
_registry.register_artifact_service("shared", lambda uri, **kw: get_artifact_service())

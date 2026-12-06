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

"""Persistent dietary memory store and non-blocking async memory consolidation.

Combines:
  1. SQLite-backed persistent memory store with lightweight TF-IDF cosine vector
     retrieval so dietary facts survive restarts in local/container runs.
  2. Active PII redaction BEFORE any memory record is persisted.
  3. Non-blocking background consolidation (`asyncio.create_task`) hooked into
     ADK's `after_agent_callback` so memory summarization & Vertex AI Memory Bank
     sync never block the user response stream.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import math
import os
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from google.adk.agents.callback_context import CallbackContext

from app.observability.logging_config import get_structured_logger, log_structured_event
from app.observability.pii_redactor import DEFAULT_PII_REDACTOR, PiiRedactor
from app.observability.tracing import traced_span

_logger = get_structured_logger("mealcraft.memory")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _tokenize(text: str) -> Counter[str]:
    return Counter(_TOKEN_RE.findall(text.lower()))


def _cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a) & set(vec_b)
    dot = sum(vec_a[t] * vec_b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class PersistentDietaryMemoryStore:
    """SQLite-backed semantic memory store with mandatory PII redaction on write."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        redactor: PiiRedactor = DEFAULT_PII_REDACTOR,
    ) -> None:
        default_path = os.getenv(
            "MEALCRAFT_MEMORY_DB_PATH",
            str(Path(__file__).resolve().parent.parent / ".data" / "mealcraft_memory.db"),
        )
        self._db_path = Path(db_path or default_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._redactor = redactor
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dietary_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user ON dietary_memories(user_id)"
            )

    def save_memory(
        self,
        *,
        user_id: str,
        topic: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Persist a PII-scrubbed memory entry to SQLite."""
        scrubbed_content = self._redactor.redact_text(content)
        scrubbed_meta = self._redactor.redact_value(metadata or {})
        now = datetime.datetime.now(tz=datetime.UTC).isoformat()

        with traced_span("mealcraft.memory.save", {"topic": topic}):
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO dietary_memories (user_id, topic, content, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user_id, topic, scrubbed_content, json.dumps(scrubbed_meta), now),
                )
                row_id = int(cursor.lastrowid or 0)

        log_structured_event(
            _logger,
            "memory_persisted",
            "Persisted redacted dietary memory entry.",
            user_id=user_id,
            topic=topic,
            memory_id=row_id,
        )
        return row_id

    def search_memories(
        self, *, user_id: str, query: str, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve top-K semantically matching memories for a user using cosine similarity."""
        query_vec = _tokenize(query)
        with traced_span("mealcraft.memory.search", {"top_k": top_k}):
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, topic, content, metadata_json, created_at
                    FROM dietary_memories
                    WHERE user_id = ?
                    ORDER BY id DESC
                    LIMIT 200
                    """,
                    (user_id,),
                ).fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            score = _cosine_similarity(query_vec, _tokenize(f"{row['topic']} {row['content']}"))
            scored.append(
                (
                    score,
                    {
                        "id": row["id"],
                        "topic": row["topic"],
                        "content": row["content"],
                        "metadata": json.loads(row["metadata_json"]),
                        "created_at": row["created_at"],
                        "similarity_score": round(score, 4),
                    },
                )
            )
        scored.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)
        return [entry for _, entry in scored[:top_k]]

    async def save_memory_async(
        self,
        *,
        user_id: str,
        topic: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Execute memory persistence off the asyncio event loop thread."""
        return await asyncio.to_thread(
            self.save_memory,
            user_id=user_id,
            topic=topic,
            content=content,
            metadata=metadata,
        )


_DEFAULT_STORE: PersistentDietaryMemoryStore | None = None


def get_memory_store() -> PersistentDietaryMemoryStore:
    """Return the lazily initialized process-wide PersistentDietaryMemoryStore."""
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = PersistentDietaryMemoryStore()
    return _DEFAULT_STORE


async def _run_memory_consolidation(
    *,
    user_id: str,
    session_id: str,
    profile_snapshot: dict[str, Any] | None,
    add_session_fn: Any | None,
) -> None:
    """Background coroutine that consolidates session state into long-term memory."""
    with traced_span(
        "mealcraft.memory.consolidate_async",
        {"session_id": session_id, "user_id": user_id},
    ):
        try:
            store = get_memory_store()
            if profile_snapshot:
                summary = (
                    f"Dietary preferences: {profile_snapshot.get('dietary_preferences', [])}; "
                    f"Allergens: {profile_snapshot.get('allergens', [])}; "
                    f"Daily calories: {profile_snapshot.get('daily_calorie_target', 2000)}; "
                    f"Weekly budget USD: {profile_snapshot.get('weekly_budget_usd', 120.0)}"
                )
                await store.save_memory_async(
                    user_id=user_id,
                    topic="dietary_profile_consolidation",
                    content=summary,
                    metadata={"session_id": session_id},
                )

            if callable(add_session_fn):
                await add_session_fn()

            log_structured_event(
                _logger,
                "async_memory_consolidated",
                "Completed background async memory consolidation.",
                user_id=user_id,
                session_id=session_id,
            )
        except Exception as exc:
            log_structured_event(
                _logger,
                "async_memory_consolidation_skipped",
                "Background memory consolidation completed with fallback.",
                user_id=user_id,
                session_id=session_id,
                reason=type(exc).__name__,
            )


def schedule_async_memory_consolidation(
    callback_context: CallbackContext,
) -> asyncio.Task[Any] | None:
    """Schedule non-blocking memory consolidation as a background asyncio task."""
    invocation_ctx = getattr(callback_context, "_invocation_context", None)
    session = getattr(invocation_ctx, "session", None)
    user_id = getattr(session, "user_id", "default_user")
    session_id = getattr(session, "id", "default_session")
    profile_snapshot = callback_context.state.get("user:dietary_profile")

    add_session_fn = None
    if invocation_ctx is not None and getattr(invocation_ctx, "memory_service", None) is not None:
        add_session_fn = callback_context.add_session_to_memory

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    task = loop.create_task(
        _run_memory_consolidation(
            user_id=user_id,
            session_id=session_id,
            profile_snapshot=dict(profile_snapshot) if isinstance(profile_snapshot, dict) else None,
            add_session_fn=add_session_fn,
        ),
        name=f"mealcraft-memory-consolidate-{session_id}",
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


async def wait_for_background_memory_tasks(timeout_seconds: float = 5.0) -> None:
    """Await any in-flight background memory consolidation tasks (useful in tests/shutdown)."""
    if not _BACKGROUND_TASKS:
        return
    await asyncio.wait_for(
        asyncio.gather(*list(_BACKGROUND_TASKS), return_exceptions=True),
        timeout=timeout_seconds,
    )


async def after_agent_memory_callback(callback_context: CallbackContext) -> None:
    """ADK after_agent_callback firing non-blocking background memory consolidation."""
    schedule_async_memory_consolidation(callback_context)
    return None

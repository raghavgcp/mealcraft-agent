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

"""Active PII redaction pipeline for logging, memory persistence, and model outputs.

Combines deterministic local scrubbing (emails, phone numbers, SSNs, credit cards,
API keys/tokens, street addresses) with an optional Google Cloud Sensitive Data
Protection (Cloud DLP) backend when `MEALCRAFT_ENABLE_CLOUD_DLP=true`.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

_logger = logging.getLogger(__name__)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "[REDACTED_SECRET]",
        re.compile(
            r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9\-._~+/]+=*)\b"
        ),
    ),
    (
        "[REDACTED_EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "[REDACTED_SSN]",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "[REDACTED_CARD]",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
    ),
    (
        "[REDACTED_ADDRESS]",
        re.compile(
            r"\b\d{1,5}\s+[A-Za-z0-9.\s]{2,30}\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct)\.?\b",
            re.IGNORECASE,
        ),
    ),
)


class PiiRedactor:
    """Redacts sensitive PII and secrets from text and nested JSON-like payloads."""

    def __init__(
        self,
        *,
        use_cloud_dlp: bool | None = None,
        project_id: str | None = None,
    ) -> None:
        self._use_cloud_dlp = (
            use_cloud_dlp
            if use_cloud_dlp is not None
            else os.getenv("MEALCRAFT_ENABLE_CLOUD_DLP", "false").lower() == "true"
        )
        self._project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        self._dlp_client: Any | None = None

    def _get_dlp_client(self) -> Any | None:
        if not self._use_cloud_dlp or not self._project_id:
            return None
        if self._dlp_client is None:
            try:
                from google.cloud import dlp_v2  # type: ignore[import-untyped]

                self._dlp_client = dlp_v2.DlpServiceClient()
            except Exception as exc:  # pragma: no cover - optional GCP API
                _logger.warning("Cloud DLP unavailable, using local PII redactor: %s", exc)
                self._use_cloud_dlp = False
                return None
        return self._dlp_client

    def _redact_with_cloud_dlp(self, text: str) -> str:
        client = self._get_dlp_client()
        if client is None:
            return text
        try:
            parent = f"projects/{self._project_id}/locations/global"
            inspect_config = {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "US_SOCIAL_SECURITY_NUMBER"},
                    {"name": "STREET_ADDRESS"},
                ]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {"primitive_transformation": {"replace_with_info_type_config": {}}}
                    ]
                }
            }
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "inspect_config": inspect_config,
                    "deidentify_config": deidentify_config,
                    "item": {"value": text},
                }
            )
            return response.item.value
        except Exception as exc:  # pragma: no cover - fallback to local rules
            _logger.warning("Cloud DLP call failed, falling back to local redaction: %s", exc)
            return text

    def redact_text(self, text: str) -> str:
        """Scrub PII and secrets from a string, returning a safe version."""
        if not text:
            return text
        scrubbed = self._redact_with_cloud_dlp(text) if self._use_cloud_dlp else text
        for placeholder, pattern in _PII_PATTERNS:
            scrubbed = pattern.sub(placeholder, scrubbed)
        return scrubbed

    def redact_value(self, value: Any) -> Any:
        """Recursively scrub strings inside dicts, lists, and tuples."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return {str(k): self.redact_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        return value

    def contains_pii(self, text: str) -> bool:
        """Return True if any local PII/secret pattern matches the text."""
        return any(pattern.search(text) for _, pattern in _PII_PATTERNS)


DEFAULT_PII_REDACTOR = PiiRedactor()

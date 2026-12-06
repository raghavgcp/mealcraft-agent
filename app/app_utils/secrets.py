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

"""Secure secret retrieval via Google Cloud Secret Manager with env fallback."""

from __future__ import annotations

import functools
import os
from typing import Any

from app.observability.logging_config import get_structured_logger, log_structured_event

_logger = get_structured_logger("mealcraft.secrets")


class SecretResolutionError(RuntimeError):
    """Raised when a required secret cannot be resolved from Secret Manager or env."""


@functools.lru_cache(maxsize=32)
def get_secret(
    secret_name: str,
    *,
    env_var: str | None = None,
    project_id: str | None = None,
    version: str = "latest",
    required: bool = False,
) -> str | None:
    """Fetch a secret from GCP Secret Manager, falling back to an env variable.

    Never hardcode secrets in source code. In Cloud Run deployments, secrets are
    injected via Terraform `secret_key_ref` or fetched dynamically from Secret
    Manager using Application Default Credentials (ADC).

    Args:
        secret_name: Secret ID in Google Cloud Secret Manager.
        env_var: Optional environment variable checked first (e.g., Cloud Run secret mount).
        project_id: GCP project ID hosting the secret. Defaults to GOOGLE_CLOUD_PROJECT.
        version: Secret version identifier (defaults to "latest").
        required: If True, raise SecretResolutionError when secret cannot be found.

    Returns:
        The secret string value, or None if not found and required is False.
    """
    if env_var:
        env_value = os.getenv(env_var)
        if env_value:
            log_structured_event(
                _logger,
                "secret_resolved",
                "Resolved secret from injected environment variable.",
                secret_name=secret_name,
                source="env_injection",
            )
            return env_value

    resolved_project = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
    if resolved_project and os.getenv("MEALCRAFT_USE_SECRET_MANAGER", "true").lower() == "true":
        try:
            from google.cloud import secretmanager  # type: ignore[import-untyped]

            client: Any = secretmanager.SecretManagerServiceClient()
            resource_name = (
                f"projects/{resolved_project}/secrets/{secret_name}/versions/{version}"
            )
            response = client.access_secret_version(request={"name": resource_name})
            log_structured_event(
                _logger,
                "secret_resolved",
                "Resolved secret from Google Cloud Secret Manager.",
                secret_name=secret_name,
                source="gcp_secret_manager",
            )
            return response.payload.data.decode("utf-8")
        except Exception as exc:
            log_structured_event(
                _logger,
                "secret_resolution_fallback",
                "Secret Manager lookup unavailable; falling back cleanly.",
                secret_name=secret_name,
                reason=type(exc).__name__,
            )

    if required:
        raise SecretResolutionError(
            f"Required secret '{secret_name}' not found in environment ({env_var}) "
            f"or Google Cloud Secret Manager."
        )
    return None

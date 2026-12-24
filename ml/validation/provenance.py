"""Deterministic SHA-256 provenance & JSON serialization helpers for Phase 11.7."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ml.validation.exceptions import MLValidationPersistenceError

__all__ = [
    "canonical_ml_validation_json_dumps",
    "compute_ml_validation_sha256",
]


def _normalize(value: Any) -> Any:
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize(x) for x in value]
    return value


def compute_ml_validation_sha256(payload: object) -> str:
    """Compute canonical deterministic SHA-256 digest over validation artifacts & reports."""
    try:
        encoded = json.dumps(
            _normalize(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
    except (TypeError, ValueError) as exc:
        raise MLValidationPersistenceError(
            f"Unable to canonicalize ML validation payload for SHA-256 hashing: {exc}"
        ) from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def canonical_ml_validation_json_dumps(payload: object) -> str:
    """Serialize ML validation report cleanly to deterministic ASCII-safe JSON (no pickle)."""
    try:
        return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise MLValidationPersistenceError(f"Validation JSON serialization failed: {exc}") from exc

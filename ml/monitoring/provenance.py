"""Canonical JSON serialization & SHA-256 verification helpers for Phase 11.8 monitoring."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from datetime import datetime
from enum import Enum

from pydantic import BaseModel

from ml.monitoring.exceptions import MLMonitoringPersistenceError

__all__ = [
    "MONITORING_SCHEMA_VERSION",
    "canonical_monitoring_json_dumps",
    "compute_monitoring_sha256",
]

MONITORING_SCHEMA_VERSION: str = "1.0.0"


def _canon(value: object) -> object:
    if isinstance(value, BaseModel):
        return _canon(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        return {str(k): _canon(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canon(x) for x in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MLMonitoringPersistenceError("Cannot serialize non-finite float.")
        return value
    return value


def _hash_norm(value: object) -> object:
    if isinstance(value, BaseModel):
        return _hash_norm(value.model_dump(mode="python"))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MLMonitoringPersistenceError("Cannot hash non-finite float.")
        return repr(value)
    if isinstance(value, Mapping):
        return {str(k): _hash_norm(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_hash_norm(x) for x in value]
    return _canon(value)


def canonical_monitoring_json_dumps(payload: object) -> str:
    """Serialize monitoring baseline or report cleanly into sorted UTF-8 JSON (no pickle)."""
    try:
        return json.dumps(
            _canon(payload),
            sort_keys=True,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise MLMonitoringPersistenceError(f"Monitoring JSON serialization failed: {exc}") from exc


def compute_monitoring_sha256(payload: object) -> str:
    """Compute canonical deterministic SHA-256 digest over monitoring artifacts."""
    try:
        encoded = json.dumps(
            _hash_norm(payload),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise MLMonitoringPersistenceError(f"Monitoring SHA-256 hashing failed: {exc}") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

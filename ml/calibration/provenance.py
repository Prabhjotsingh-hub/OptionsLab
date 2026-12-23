"""Deterministic SHA-256 provenance & JSON serialization helpers for calibration artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ml.calibration.exceptions import CalibrationPersistenceError

__all__ = [
    "canonical_calibration_json_dumps",
    "compute_calibration_sha256",
]


def _normalize_for_hash(value: Any) -> Any:
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, dict):
        return {
            str(k): _normalize_for_hash(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_for_hash(x) for x in value]
    return value


def compute_calibration_sha256(payload: object) -> str:
    """Compute canonical deterministic SHA-256 digest over calibration parameters & metadata."""
    try:
        normalized = _normalize_for_hash(payload)
        encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise CalibrationPersistenceError(
            f"Unable to canonicalize calibration payload for SHA-256 hashing: {exc}"
        ) from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def canonical_calibration_json_dumps(payload: object) -> str:
    """Serialize calibration payload to canonical deterministic UTF-8 JSON."""
    try:
        return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise CalibrationPersistenceError(f"Calibration JSON serialization failed: {exc}") from exc

"""Deterministic SHA-256 lineage and artifact provenance helpers for Phase 11.4."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime

__all__ = [
    "compute_forecast_dataset_fingerprint",
    "compute_forecast_sha256",
]


def compute_forecast_sha256(payload: object) -> str:
    """Compute canonical lowercase SHA-256 hex digest of JSON-serializable payload."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_forecast_dataset_fingerprint(
    *,
    canonical_instrument_id: str,
    target_id: str,
    target_version: str,
    feature_ids: Sequence[str],
    feature_versions: Mapping[str, str],
    issue_timestamps_utc: Sequence[datetime],
    label_available_timestamps_utc: Sequence[datetime],
) -> str:
    """Compute immutable SHA-256 digest over aligned supervised dataset boundaries."""
    payload = {
        "instrument_id": canonical_instrument_id,
        "target_id": target_id,
        "target_version": target_version,
        "feature_ids": list(feature_ids),
        "feature_versions": dict(sorted(feature_versions.items())),
        "issue_ts": [dt.isoformat() for dt in issue_timestamps_utc],
        "label_avail_ts": [dt.isoformat() for dt in label_available_timestamps_utc],
    }
    return compute_forecast_sha256(payload)

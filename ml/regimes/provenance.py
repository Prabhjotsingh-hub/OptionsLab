"""Deterministic SHA-256 provenance and artifact checksum helpers for Phase 11.3 regimes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime

__all__ = [
    "build_training_data_fingerprint",
    "compute_regime_sha256",
]


def compute_regime_sha256(payload: object) -> str:
    """Compute canonical lowercase SHA-256 digest of JSON-serializable structured metadata."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_training_data_fingerprint(
    *,
    canonical_instrument_id: str,
    feature_ids: Sequence[str],
    feature_versions: Mapping[str, str],
    observation_timestamps_utc: Sequence[datetime],
    available_timestamps_utc: Sequence[datetime],
    input_checksums: Sequence[str],
) -> str:
    """Build deterministic SHA-256 digest over ordered training inputs and provenance hashes."""
    payload = {
        "instrument_id": canonical_instrument_id,
        "feature_ids": list(feature_ids),
        "feature_versions": dict(sorted(feature_versions.items())),
        "obs_ts": [dt.isoformat() for dt in observation_timestamps_utc],
        "avail_ts": [dt.isoformat() for dt in available_timestamps_utc],
        "input_checksums": list(input_checksums),
    }
    return compute_regime_sha256(payload)

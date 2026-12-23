"""Deterministic causal provenance and SHA-256 lineage helpers for ML features."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from market_data.historical.enums import DataOrigin
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import HistoricalPriceBar
from ml.features.models import FeatureObservation, FeaturePipelineConfig, FeatureProvenance

__all__ = [
    "build_feature_provenance",
    "compute_pipeline_checksum",
]


def _canonical_sha256(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_feature_provenance(
    bars: Sequence[HistoricalPriceBar],
    *,
    instrument_version: HistoricalInstrumentVersion | None = None,
    corporate_action_policy_checked: bool = False,
) -> FeatureProvenance:
    """Build deterministic SHA-256 provenance strictly from aligned causal source records."""
    ordered = sorted(bars, key=lambda b: (b.observation_timestamp_utc, b.available_at_utc))
    if not ordered:
        empty_digest = _canonical_sha256(
            {
                "bars": [],
                "instrument_version_id": (
                    instrument_version.canonical_instrument_id if instrument_version else None
                ),
            }
        )
        return FeatureProvenance(
            source_dataset_ids=(),
            source_names=(),
            source_data_origins=(),
            source_record_count=0,
            earliest_observation_utc=None,
            latest_observation_utc=None,
            max_available_at_utc=None,
            instrument_version_id=(
                instrument_version.canonical_instrument_id if instrument_version else None
            ),
            corporate_action_policy_checked=corporate_action_policy_checked,
            is_synthetic_source=False,
            input_checksum_sha256=empty_digest,
        )

    dataset_ids = sorted(
        {b.provenance.dataset_id for b in ordered if b.provenance.dataset_id is not None}
    )
    source_names = sorted({b.provenance.source for b in ordered})
    origins = sorted({b.provenance.data_origin for b in ordered}, key=lambda o: o.value)
    is_synth = any(
        o
        in (
            DataOrigin.SYNTHETIC,
            DataOrigin.RECONSTRUCTED,
            DataOrigin.INTERPOLATED,
            DataOrigin.ESTIMATED,
        )
        for o in origins
    )
    bar_fingerprints = [
        {
            "id": b.canonical_instrument_id,
            "interval": b.interval.value,
            "obs": b.observation_timestamp_utc.isoformat(),
            "avail": b.available_at_utc.isoformat(),
            "o": str(b.open),
            "h": str(b.high),
            "l": str(b.low),
            "c": str(b.close),
            "ac": str(b.adjusted_close) if b.adjusted_close is not None else None,
            "v": str(b.volume),
            "src": b.provenance.source,
            "origin": b.provenance.data_origin.value,
            "adj": b.provenance.is_adjusted,
            "qual": b.quality_status.value,
        }
        for b in ordered
    ]
    digest = _canonical_sha256(
        {
            "bars": bar_fingerprints,
            "instrument_version_id": (
                instrument_version.canonical_instrument_id if instrument_version else None
            ),
            "ca_checked": corporate_action_policy_checked,
        }
    )
    return FeatureProvenance(
        source_dataset_ids=tuple(dataset_ids),
        source_names=tuple(source_names),
        source_data_origins=tuple(origins),
        source_record_count=len(ordered),
        earliest_observation_utc=ordered[0].observation_timestamp_utc,
        latest_observation_utc=ordered[-1].observation_timestamp_utc,
        max_available_at_utc=max(b.available_at_utc for b in ordered),
        instrument_version_id=(
            instrument_version.canonical_instrument_id if instrument_version else None
        ),
        corporate_action_policy_checked=corporate_action_policy_checked,
        is_synthetic_source=is_synth,
        input_checksum_sha256=digest,
    )


def compute_pipeline_checksum(
    *,
    config: FeaturePipelineConfig,
    canonical_instrument_id: str,
    observations: Sequence[FeatureObservation],
) -> str:
    """Compute canonical SHA-256 checksum covering config, instrument, and emitted values."""
    payload = {
        "pipeline_id": config.pipeline_id,
        "pipeline_version": config.pipeline_version,
        "interval": config.sampling_interval.value,
        "price_basis": config.price_basis.value,
        "ann_factor": repr(config.annualization_factor),
        "instrument_id": canonical_instrument_id,
        "observations": [
            {
                "id": obs.feature_id,
                "ver": obs.version,
                "status": obs.status.value,
                "val": repr(obs.value) if obs.value is not None else None,
                "pred_ts": obs.prediction_timestamp_utc.isoformat(),
                "avail_ts": obs.available_at_utc.isoformat() if obs.available_at_utc else None,
                "prov": obs.provenance.input_checksum_sha256,
            }
            for obs in observations
        ],
    }
    return _canonical_sha256(payload)

"""Pre-evaluation data quality audit, exclusion accounting & benchmark sample equivalence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime

from market_data.historical.enums import DataOrigin
from ml.features.enums import FeatureObservationStatus
from ml.forecasting.enums import ForecastStatus
from ml.forecasting.models import (
    AlignedTrainingSample,
    ForecastDataset,
    ForecastModelConfig,
    ForecastOutput,
)
from ml.regimes.enums import RegimeInferenceStatus
from ml.regimes.features import extract_feature_vector_availability_utc
from ml.targets.enums import TargetObservationStatus
from ml.validation.enums import MLExclusionReason
from ml.validation.exceptions import (
    MLValidationCausalityError,
    MLValidationConfigError,
    MLValidationDataQualityError,
)
from ml.validation.models import DataEligibilitySummary, ExcludedSampleRecord
from ml.validation.provenance import compute_ml_validation_sha256

__all__ = [
    "validate_and_filter_dataset",
    "verify_benchmark_sample_equivalence",
]


def validate_and_filter_dataset(
    dataset: ForecastDataset,
    *,
    model_configs: Sequence[ForecastModelConfig],
    holdout_start_utc: datetime | None = None,
    expected_is_synthetic: bool | None = None,
) -> tuple[tuple[AlignedTrainingSample, ...], DataEligibilitySummary]:
    """Audit every sample for causality, missingness, provenance & holdout quarantine."""
    if not model_configs:
        raise MLValidationConfigError("model_configs cannot be empty.")

    for cfg in model_configs:
        if (
            cfg.target_spec.target_id != dataset.target_spec.target_id
            or cfg.target_spec.version != dataset.target_spec.version
        ):
            raise MLValidationConfigError(
                f"Model '{cfg.model_id}' target mismatches dataset target_spec."
            )
        if cfg.horizon_bars if hasattr(cfg, "horizon_bars") else False:
            pass
        if cfg.target_spec.horizon_bars != dataset.target_spec.horizon_bars:
            raise MLValidationConfigError(
                f"Model '{cfg.model_id}' horizon mismatches dataset horizon_bars."
            )
        missing_fids = set(cfg.feature_ids) - set(dataset.feature_ids)
        if missing_fids:
            raise MLValidationConfigError(
                f"Model '{cfg.model_id}' requests features absent from dataset: "
                f"{sorted(missing_fids)}."
            )

    eligible: list[AlignedTrainingSample] = []
    exclusions: list[ExcludedSampleRecord] = []
    counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    seen_ts: set[datetime] = set()
    dup_cnt = 0
    origins_set: set[DataOrigin] = set()
    detected_synth = False

    def _exclude(sid: str, ts: datetime | None, reason: MLExclusionReason, detail: str) -> None:
        counts[reason.value] = counts.get(reason.value, 0) + 1
        if len(exclusions) < 500:
            exclusions.append(
                ExcludedSampleRecord(
                    sample_id=sid, issue_timestamp_utc=ts, reason=reason, detail=detail
                )
            )

    for s in dataset.samples:
        fv = s.feature_vector
        tgt = s.target_observation
        ts = tgt.issue_timestamp_utc

        for fid in dataset.feature_ids:
            fobs = fv.get(fid)
            origins_set.update(fobs.provenance.source_data_origins)
            if fobs.provenance.is_synthetic_source:
                detected_synth = True

        origins_set.update(tgt.provenance.source_data_origins)
        if tgt.provenance.is_synthetic_source:
            detected_synth = True
        if s.regime_result is not None:
            origins_set.update(s.regime_result.provenance.source_data_origins)
            if s.regime_result.provenance.is_synthetic_source:
                detected_synth = True

        if s.sample_id in seen_ids or ts in seen_ts:
            dup_cnt += 1
            _exclude(
                s.sample_id,
                ts,
                MLExclusionReason.DUPLICATE_TIMESTAMP_OR_SAMPLE,
                "Duplicate sample_id or issue_timestamp_utc.",
            )
            continue
        seen_ids.add(s.sample_id)
        seen_ts.add(ts)

        if holdout_start_utc is not None and (
            tgt.observation_timestamp_utc >= holdout_start_utc
            or (
                tgt.label_available_at_utc is not None
                and tgt.label_available_at_utc > holdout_start_utc
            )
        ):
            _exclude(
                s.sample_id,
                ts,
                MLExclusionReason.HOLDOUT_QUARANTINED,
                "Observation or target interval reaches holdout_start_utc.",
            )
            continue

        if tgt.status != TargetObservationStatus.VALID or tgt.value is None:
            _exclude(
                s.sample_id,
                ts,
                MLExclusionReason.NON_VALID_TARGET,
                f"Target status {tgt.status.value} cannot enter evaluation.",
            )
            continue

        if tgt.label_available_at_utc is None or tgt.label_available_at_utc < ts:
            _exclude(
                s.sample_id,
                ts,
                MLExclusionReason.MISSING_LABEL_AVAILABILITY,
                "Target lacks valid causal label_available_at_utc.",
            )
            continue

        if not math.isfinite(float(tgt.value)):
            _exclude(
                s.sample_id,
                ts,
                MLExclusionReason.NON_FINITE_VALUE,
                "Target value is non-finite.",
            )
            continue

        feat_avail = extract_feature_vector_availability_utc(fv)
        if feat_avail > ts:
            raise MLValidationCausalityError(
                f"Sample '{s.sample_id}' feature availability exceeds issue_timestamp_utc."
            )

        feat_bad = False
        for fid in dataset.feature_ids:
            obs = fv.get(fid)
            if obs.status != FeatureObservationStatus.VALID or obs.value is None:
                _exclude(
                    s.sample_id,
                    ts,
                    MLExclusionReason.MISSING_FEATURE,
                    f"Feature '{fid}' non-VALID ({obs.status.value}).",
                )
                feat_bad = True
                break
            if not math.isfinite(float(obs.value)):
                _exclude(
                    s.sample_id,
                    ts,
                    MLExclusionReason.NON_FINITE_VALUE,
                    f"Feature '{fid}' non-finite.",
                )
                feat_bad = True
                break
        if feat_bad:
            continue

        if s.regime_result is not None:
            rr = s.regime_result
            if not rr.is_forward_filtered:
                raise MLValidationCausalityError(
                    "Backward-smoothed regime inputs strictly prohibited in validation dataset."
                )
            if rr.inference_timestamp_utc > ts:
                raise MLValidationCausalityError(
                    f"Sample '{s.sample_id}' regime timestamp exceeds issue_timestamp_utc."
                )
            if rr.status not in (
                RegimeInferenceStatus.VALID,
                RegimeInferenceStatus.VALID_BURN_IN,
            ):
                _exclude(
                    s.sample_id,
                    ts,
                    MLExclusionReason.INVALID_REGIME_ALIGNMENT,
                    f"Regime status {rr.status.value} unavailable at decision instant.",
                )
                continue

        eligible.append(s)

    if expected_is_synthetic is False and detected_synth:
        raise MLValidationDataQualityError(
            "Dataset provenance reports synthetic sources; cannot mark empirical evaluation "
            "non-synthetic."
        )

    eff_synth = detected_synth if expected_is_synthetic is None else expected_is_synthetic
    summary = DataEligibilitySummary(
        total_input_samples=len(dataset.samples),
        eligible_sample_count=len(eligible),
        excluded_count=len(dataset.samples) - len(eligible),
        counts_by_reason=counts,
        excluded_records_sample=tuple(exclusions),
        duplicate_samples_detected=dup_cnt,
        source_data_origins=tuple(sorted(origins_set, key=lambda o: o.value)),
        is_synthetic_source=eff_synth,
        eligibility_checksum_sha256=compute_ml_validation_sha256(
            {
                "ds": dataset.dataset_id,
                "elig": [s.sample_id for s in eligible],
                "counts": counts,
                "synth": eff_synth,
            }
        ),
    )
    return tuple(eligible), summary


def verify_benchmark_sample_equivalence(
    outputs_by_model: Mapping[str, Sequence[ForecastOutput]],
) -> tuple[datetime, ...]:
    """Enforce identical target, horizon, timestamps & valid mask across compared models."""
    if not outputs_by_model:
        raise MLValidationConfigError("outputs_by_model cannot be empty.")

    model_ids = sorted(outputs_by_model.keys())
    ref_id = model_ids[0]
    ref_outs = outputs_by_model[ref_id]
    if not ref_outs:
        raise MLValidationDataQualityError(f"Model '{ref_id}' emitted zero evaluation outputs.")

    ref_ts = tuple(o.issue_timestamp_utc for o in ref_outs)
    ref_mask = tuple(o.status == ForecastStatus.VALID for o in ref_outs)
    ref_tid = ref_outs[0].target_id
    ref_tver = ref_outs[0].target_version
    ref_hor = ref_outs[0].horizon_bars

    for mid in model_ids[1:]:
        outs = outputs_by_model[mid]
        if len(outs) != len(ref_outs):
            raise MLValidationConfigError(
                f"Model '{mid}' evaluated {len(outs)} observations vs reference "
                f"'{ref_id}' ({len(ref_outs)}); benchmark comparison requires identical samples."
            )
        if tuple(o.issue_timestamp_utc for o in outs) != ref_ts:
            raise MLValidationConfigError(
                f"Model '{mid}' evaluation timestamps differ from '{ref_id}'."
            )
        if tuple(o.status == ForecastStatus.VALID for o in outs) != ref_mask:
            raise MLValidationConfigError(
                f"Model '{mid}' abstention mask differs from '{ref_id}'; unfair sample mismatch."
            )
        if any(
            o.target_id != ref_tid or o.target_version != ref_tver or o.horizon_bars != ref_hor
            for o in outs
        ):
            raise MLValidationConfigError(
                f"Model '{mid}' target specification or horizon mismatches '{ref_id}'."
            )
    return ref_ts

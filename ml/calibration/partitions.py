"""Chronological 5-stage partition splitting, purging & label-availability enforcement."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from backtesting.validation.enums import EmbargoMode, OverlapBoundaryMode, WalkForwardMode
from backtesting.validation.models import (
    EmbargoConfig,
    FoldBoundary,
    InformationInterval,
    TemporalObservation,
)
from backtesting.validation.purging import (
    apply_purging_and_embargo,
    compute_embargo_excluded_ids,
)
from ml.calibration.enums import CalibrationPartitionRole
from ml.calibration.exceptions import (
    CalibrationCausalityError,
    CalibrationResourceLimitError,
    CalibrationSchemaMismatchError,
    CalibrationValidationError,
)
from ml.calibration.models import (
    MAX_CALIBRATION_SAMPLES,
    CalibrationPartitionMetadata,
)
from ml.calibration.provenance import compute_calibration_sha256
from ml.features.enums import FeatureObservationStatus
from ml.forecasting.models import (
    AlignedTrainingSample,
    FittedForecastModelMetadata,
    ForecastDataset,
)
from ml.targets.enums import TargetObservationStatus, TargetUnit

__all__ = [
    "ChronologicalCalibrationSplit",
    "build_calibration_partition_metadata",
    "split_chronological_calibration_windows",
    "validate_calibration_sample_role",
]


@dataclass(frozen=True, slots=True)
class ChronologicalCalibrationSplit:
    """Strictly disjoint chronological partitions across TRAIN, CAL_FIT, CAL_SELECT & EVAL."""

    train_samples: tuple[AlignedTrainingSample, ...]
    calibration_fit_samples: tuple[AlignedTrainingSample, ...]
    calibration_select_samples: tuple[AlignedTrainingSample, ...]
    final_eval_samples: tuple[AlignedTrainingSample, ...]
    holdout_quarantined_count: int
    purged_train_count: int
    purged_cal_fit_count: int
    purged_cal_select_count: int
    embargoed_count: int


def _to_temporal_observation(sample: AlignedTrainingSample) -> TemporalObservation:
    tgt = sample.target_observation
    if tgt.label_available_at_utc is None:
        raise CalibrationCausalityError(
            f"Sample '{sample.sample_id}' lacks label_available_at_utc."
        )
    return TemporalObservation(
        sample_id=sample.sample_id,
        observation_timestamp_utc=tgt.observation_timestamp_utc,
        signal_timestamp_utc=tgt.issue_timestamp_utc,
        decision_timestamp_utc=tgt.issue_timestamp_utc,
        label_available_at_utc=tgt.label_available_at_utc,
        information_interval=InformationInterval(
            start_utc=tgt.observation_timestamp_utc,
            end_utc=tgt.label_available_at_utc,
        ),
    )


def validate_calibration_sample_role(
    samples: Sequence[AlignedTrainingSample],
    *,
    role: CalibrationPartitionRole,
    model_metadata: FittedForecastModelMetadata,
    window_start_utc: datetime,
    window_end_utc: datetime,
    label_availability_cutoff_utc: datetime,
    holdout_start_utc: datetime | None = None,
) -> tuple[AlignedTrainingSample, ...]:
    """Validate that calibration/eval samples obey causal cutoffs & exact schema identity."""
    if role in (CalibrationPartitionRole.TRAIN, CalibrationPartitionRole.LOCKED_HOLDOUT):
        raise CalibrationCausalityError(
            f"Role {role.value} is prohibited inside calibration fitting/evaluation."
        )
    if window_end_utc < window_start_utc:
        raise CalibrationCausalityError("window_end_utc cannot precede window_start_utc.")
    if label_availability_cutoff_utc > window_end_utc:
        raise CalibrationCausalityError(
            "label_availability_cutoff_utc cannot exceed window_end_utc."
        )
    if len(samples) > MAX_CALIBRATION_SAMPLES:
        raise CalibrationResourceLimitError(
            f"Sample count ({len(samples)}) exceeds "
            f"MAX_CALIBRATION_SAMPLES ({MAX_CALIBRATION_SAMPLES})."
        )

    prev_ts: datetime | None = None
    for s in samples:
        fv = s.feature_vector
        tgt = s.target_observation
        if fv.canonical_instrument_id != model_metadata.canonical_instrument_id:
            raise CalibrationSchemaMismatchError(
                f"Sample instrument '{fv.canonical_instrument_id}' mismatches model "
                f"'{model_metadata.canonical_instrument_id}'."
            )
        if (
            tgt.target_id != model_metadata.target_id
            or tgt.version != model_metadata.target_version
        ):
            raise CalibrationSchemaMismatchError(
                f"Sample target '{tgt.target_id}@{tgt.version}' mismatches model "
                f"'{model_metadata.target_id}@{model_metadata.target_version}'."
            )
        if tgt.unit != model_metadata.target_unit:
            raise CalibrationSchemaMismatchError(
                f"Sample target unit '{tgt.unit.value}' mismatches "
                f"'{model_metadata.target_unit.value}'."
            )
        if tgt.status != TargetObservationStatus.VALID or tgt.value is None:
            raise CalibrationValidationError(f"Sample '{s.sample_id}' target status must be VALID.")
        if tgt.label_available_at_utc is None:
            raise CalibrationCausalityError(f"Sample '{s.sample_id}' lacks label_available_at_utc.")
        if tgt.issue_timestamp_utc <= model_metadata.training_cutoff_utc:
            raise CalibrationCausalityError(
                f"Sample '{s.sample_id}' issue time ({tgt.issue_timestamp_utc.isoformat()}) "
                "overlaps or precedes base training cutoff "
                f"({model_metadata.training_cutoff_utc.isoformat()})."
            )
        if tgt.issue_timestamp_utc < window_start_utc or tgt.issue_timestamp_utc > window_end_utc:
            raise CalibrationCausalityError(
                f"Sample '{s.sample_id}' issue time outside partition window."
            )
        if (
            role
            in (
                CalibrationPartitionRole.CALIBRATION_FIT,
                CalibrationPartitionRole.CALIBRATION_SELECT,
            )
            and tgt.label_available_at_utc > label_availability_cutoff_utc
        ):
            raise CalibrationCausalityError(
                f"Sample '{s.sample_id}' label ({tgt.label_available_at_utc.isoformat()}) "
                f"not yet available at cutoff ({label_availability_cutoff_utc.isoformat()})."
            )
        if holdout_start_utc is not None and (
            tgt.observation_timestamp_utc >= holdout_start_utc
            or tgt.label_available_at_utc > holdout_start_utc
        ):
            raise CalibrationCausalityError(
                f"Sample '{s.sample_id}' crosses locked holdout boundary "
                f"({holdout_start_utc.isoformat()})."
            )
        if s.regime_result is not None and not s.regime_result.is_forward_filtered:
            raise CalibrationCausalityError(
                "Backward-smoothed regime outputs forbidden in calibration partitions."
            )
        if prev_ts is not None and tgt.issue_timestamp_utc <= prev_ts:
            raise CalibrationCausalityError(
                "Calibration samples must strictly increase chronologically."
            )
        prev_ts = tgt.issue_timestamp_utc

    return tuple(samples)


def build_calibration_partition_metadata(
    *,
    partition_id: str,
    role: CalibrationPartitionRole,
    samples: Sequence[AlignedTrainingSample],
    model_metadata: FittedForecastModelMetadata,
    dataset_target_spec: object,
    calibration_start_utc: datetime | None = None,
    calibration_end_utc: datetime | None = None,
    label_availability_cutoff_utc: datetime | None = None,
    purged_sample_count: int = 0,
    embargoed_sample_count: int = 0,
) -> CalibrationPartitionMetadata:
    """Build immutable traceable `CalibrationPartitionMetadata` from validated partition."""
    from ml.targets.models import TargetSpecification

    if not isinstance(dataset_target_spec, TargetSpecification):
        raise CalibrationValidationError("dataset_target_spec must be TargetSpecification.")
    if dataset_target_spec.target_id != model_metadata.target_id:
        raise CalibrationSchemaMismatchError("target_spec.target_id mismatches model_metadata.")
    if dataset_target_spec.version != model_metadata.target_version:
        raise CalibrationSchemaMismatchError("target_spec.version mismatches model_metadata.")

    if samples:
        c_start = calibration_start_utc or samples[0].target_observation.issue_timestamp_utc
        c_end = calibration_end_utc or (
            max(
                s.target_observation.label_available_at_utc
                or s.target_observation.issue_timestamp_utc
                for s in samples
            )
        )
        lbl_cut = label_availability_cutoff_utc or max(
            s.target_observation.label_available_at_utc or s.target_observation.issue_timestamp_utc
            for s in samples
        )
        validate_calibration_sample_role(
            samples,
            role=role,
            model_metadata=model_metadata,
            window_start_utc=c_start,
            window_end_utc=c_end,
            label_availability_cutoff_utc=lbl_cut,
        )
    else:
        c_start = calibration_start_utc or (
            model_metadata.training_cutoff_utc + timedelta(seconds=1)
        )
        c_end = calibration_end_utc or c_start
        lbl_cut = label_availability_cutoff_utc or c_end

    pos_cnt: int | None = None
    neg_cnt: int | None = None
    if model_metadata.target_unit == TargetUnit.BINARY_CLASS:
        pos_cnt = sum(1 for s in samples if s.target_observation.value == 1.0)
        neg_cnt = len(samples) - pos_cnt

    origins = sorted(
        {
            orig
            for s in samples
            for fid in model_metadata.feature_ids
            for orig in s.feature_vector.get(fid).provenance.source_data_origins
        },
        key=lambda o: o.value,
    )
    is_synth = any(
        s.feature_vector.get(fid).provenance.is_synthetic_source
        for s in samples
        for fid in model_metadata.feature_ids
    )
    chk = compute_calibration_sha256(
        {
            "pid": partition_id,
            "role": role.value,
            "base": model_metadata.artifact_id,
            "sids": [s.sample_id for s in samples],
            "c_start": c_start.isoformat(),
            "c_end": c_end.isoformat(),
            "lbl_cut": lbl_cut.isoformat(),
        }
    )
    return CalibrationPartitionMetadata(
        partition_id=partition_id,
        role=role,
        canonical_instrument_id=model_metadata.canonical_instrument_id,
        target_spec=dataset_target_spec,
        horizon_bars=dataset_target_spec.horizon_bars,
        feature_ids=model_metadata.feature_ids,
        feature_versions=model_metadata.feature_versions,
        model_id=model_metadata.model_id,
        model_family=model_metadata.model_family,
        model_version=model_metadata.model_version,
        base_artifact_id=model_metadata.artifact_id,
        training_start_utc=model_metadata.training_start_utc,
        training_cutoff_utc=model_metadata.training_cutoff_utc,
        training_max_label_available_at_utc=model_metadata.training_max_label_available_at_utc,
        calibration_start_utc=c_start,
        calibration_end_utc=c_end,
        label_availability_cutoff_utc=lbl_cut,
        sample_count=len(samples),
        positive_count=pos_cnt,
        negative_count=neg_cnt,
        purged_sample_count=purged_sample_count,
        embargoed_sample_count=embargoed_sample_count,
        source_data_origins=tuple(origins),
        is_synthetic_source=is_synth if samples else True,
        partition_checksum_sha256=chk,
    )


def split_chronological_calibration_windows(
    dataset: ForecastDataset,
    *,
    train_fraction: float = 0.50,
    cal_fit_fraction: float = 0.20,
    cal_select_fraction: float = 0.10,
    holdout_start_utc: datetime | None = None,
    embargo: EmbargoConfig | None = None,
    pre_eval_purge_gap_seconds: int = 0,
) -> ChronologicalCalibrationSplit:
    """Split a causal `ForecastDataset` into purged & embargoed chronological roles:

    `TRAIN` -> `CALIBRATION_FIT` -> `CALIBRATION_SELECT` -> `FINAL_EVALUATION` (excluding holdout).
    """
    if train_fraction <= 0.1 or cal_fit_fraction <= 0.05 or cal_select_fraction < 0.0:
        raise CalibrationValidationError("Invalid chronological partition fractions.")
    if train_fraction + cal_fit_fraction + cal_select_fraction >= 0.95:
        raise CalibrationValidationError(
            "Partition fractions must leave room for FINAL_EVALUATION observations."
        )

    eligible: list[AlignedTrainingSample] = []
    by_id: dict[str, AlignedTrainingSample] = {}
    holdout_quarantined = 0

    for s in dataset.samples:
        tgt = s.target_observation
        if tgt.status != TargetObservationStatus.VALID or tgt.label_available_at_utc is None:
            continue
        if not all(
            s.feature_vector.get(fid).status == FeatureObservationStatus.VALID
            for fid in dataset.feature_ids
        ):
            continue
        if holdout_start_utc is not None and (
            tgt.observation_timestamp_utc >= holdout_start_utc
            or tgt.label_available_at_utc > holdout_start_utc
        ):
            holdout_quarantined += 1
            continue
        eligible.append(s)
        by_id[s.sample_id] = s

    n = len(eligible)
    if n < 24:
        raise CalibrationCausalityError(
            f"At least 24 eligible samples required for 4-way calibration split; got {n}."
        )

    idx_tr_end = max(8, math.floor(n * train_fraction))
    idx_cf_end = max(idx_tr_end + 4, math.floor(n * (train_fraction + cal_fit_fraction)))
    total_cal_frac = train_fraction + cal_fit_fraction + cal_select_fraction
    idx_cs_end = (
        max(idx_cf_end + 2, math.floor(n * total_cal_frac))
        if cal_select_fraction > 0.0
        else idx_cf_end
    )
    if idx_cs_end >= n - 2:
        raise CalibrationCausalityError(
            "Dataset too small to retain disjoint calibration and evaluation partitions."
        )

    emb_cfg = (
        embargo
        if embargo is not None
        else EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=1)
    )
    obs_all = tuple(_to_temporal_observation(s) for s in eligible)

    t0 = obs_all[0].observation_timestamp_utc
    tr_end = obs_all[idx_tr_end].observation_timestamp_utc
    cf_end = obs_all[idx_cf_end].observation_timestamp_utc
    cs_end = obs_all[idx_cs_end].observation_timestamp_utc
    ev_end = obs_all[-1].observation_timestamp_utc + timedelta(seconds=1)
    gap = timedelta(seconds=max(0, pre_eval_purge_gap_seconds))

    # Stage A: Purge TRAIN against union of downstream [tr_end, ev_end)
    b_train = FoldBoundary(
        fold_index=0,
        fold_id="cal_split_train_vs_downstream",
        mode=WalkForwardMode.EXPANDING,
        train_start_utc=t0,
        train_end_utc=tr_end,
        test_start_utc=tr_end + gap,
        test_end_utc=ev_end,
    )
    pf_train = apply_purging_and_embargo(
        boundary=b_train,
        observations=obs_all,
        boundary_mode=OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
        embargo_config=EmbargoConfig(mode=EmbargoMode.NONE),
        enforce_train_end_label_cutoff=True,
    )

    def _has_label_by(sample: AlignedTrainingSample, cutoff: datetime) -> bool:
        lbl_ts = sample.target_observation.label_available_at_utc
        return lbl_ts is not None and lbl_ts <= cutoff

    train_samples = tuple(
        by_id[sid] for sid in pf_train.train_sample_ids if _has_label_by(by_id[sid], tr_end)
    )

    # Stage B: Enforce post-TRAIN embargo onto downstream candidates, include tr_end cleanly
    downstream_all = [o for o in obs_all if o.observation_timestamp_utc >= tr_end]
    post_train_embargoed = compute_embargo_excluded_ids(
        protected_eval_end_utc=tr_end,
        candidate_observations=downstream_all,
        embargo_config=emb_cfg,
    )
    downstream_after_train_emb = [
        o for o in downstream_all if o.sample_id not in post_train_embargoed
    ]

    if cal_select_fraction > 0.0:
        b_cal = FoldBoundary(
            fold_index=1,
            fold_id="cal_split_fit_select_eval",
            mode=WalkForwardMode.EXPANDING,
            train_start_utc=tr_end,
            train_end_utc=cf_end,
            validation_start_utc=cf_end + gap,
            validation_end_utc=cs_end,
            test_start_utc=cs_end + gap,
            test_end_utc=ev_end,
        )
        pf_cal = apply_purging_and_embargo(
            boundary=b_cal,
            observations=downstream_after_train_emb,
            boundary_mode=OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
            embargo_config=emb_cfg,
            enforce_train_end_label_cutoff=True,
        )
        post_cf_embargoed = compute_embargo_excluded_ids(
            protected_eval_end_utc=cf_end,
            candidate_observations=[
                o for o in downstream_after_train_emb if o.observation_timestamp_utc >= cf_end
            ],
            embargo_config=emb_cfg,
        )
        post_cs_embargoed = compute_embargo_excluded_ids(
            protected_eval_end_utc=cs_end,
            candidate_observations=[
                o for o in downstream_after_train_emb if o.observation_timestamp_utc >= cs_end
            ],
            embargo_config=emb_cfg,
        )
        cal_fit_samples = tuple(
            by_id[sid] for sid in pf_cal.train_sample_ids if _has_label_by(by_id[sid], cf_end)
        )
        cal_select_samples = tuple(
            by_id[sid]
            for sid in pf_cal.validation_sample_ids
            if sid not in post_cf_embargoed and _has_label_by(by_id[sid], cs_end)
        )
        final_eval_samples = tuple(
            by_id[sid] for sid in pf_cal.test_sample_ids if sid not in post_cs_embargoed
        )
        purged_cf = len(pf_cal.purged_train_sample_ids)
        cs_excluded_set = post_cf_embargoed | {
            rec.sample_id
            for rec in pf_cal.exclusion_records
            if rec.partition_role.value == "EXCLUDED"
            and rec.sample_id not in set(pf_cal.purged_train_sample_ids)
            and rec.sample_id not in set(pf_cal.embargoed_sample_ids)
            and rec.sample_id not in set(pf_cal.future_label_excluded_sample_ids)
        }
        purged_cs = len(cs_excluded_set)
        emb_cnt = (
            len(post_train_embargoed)
            + len(post_cf_embargoed)
            + len(post_cs_embargoed)
            + len(pf_cal.embargoed_sample_ids)
        )
    else:
        b_cal = FoldBoundary(
            fold_index=1,
            fold_id="cal_split_fit_eval",
            mode=WalkForwardMode.EXPANDING,
            train_start_utc=tr_end,
            train_end_utc=cf_end,
            test_start_utc=cf_end + gap,
            test_end_utc=ev_end,
        )
        pf_cal = apply_purging_and_embargo(
            boundary=b_cal,
            observations=downstream_after_train_emb,
            boundary_mode=OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
            embargo_config=emb_cfg,
            enforce_train_end_label_cutoff=True,
        )
        post_cf_embargoed = compute_embargo_excluded_ids(
            protected_eval_end_utc=cf_end,
            candidate_observations=[
                o for o in downstream_after_train_emb if o.observation_timestamp_utc >= cf_end
            ],
            embargo_config=emb_cfg,
        )
        cal_fit_samples = tuple(
            by_id[sid] for sid in pf_cal.train_sample_ids if _has_label_by(by_id[sid], cf_end)
        )
        cal_select_samples = ()
        final_eval_samples = tuple(
            by_id[sid] for sid in pf_cal.test_sample_ids if sid not in post_cf_embargoed
        )
        purged_cf = len(pf_cal.purged_train_sample_ids)
        purged_cs = 0
        emb_cnt = (
            len(post_train_embargoed) + len(post_cf_embargoed) + len(pf_cal.embargoed_sample_ids)
        )

    return ChronologicalCalibrationSplit(
        train_samples=train_samples,
        calibration_fit_samples=cal_fit_samples,
        calibration_select_samples=cal_select_samples,
        final_eval_samples=final_eval_samples,
        holdout_quarantined_count=holdout_quarantined,
        purged_train_count=len(pf_train.purged_train_sample_ids),
        purged_cal_fit_count=purged_cf,
        purged_cal_select_count=purged_cs,
        embargoed_count=emb_cnt,
    )

"""Interval-aware purging and post-evaluation embargo engine for Phase 10.8."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from backtesting.validation._common import MAX_INFORMATION_INTERVALS, MAX_VALIDATION_OBSERVATIONS
from backtesting.validation.enums import (
    EmbargoMode,
    ExclusionReason,
    FoldPartitionRole,
    OverlapBoundaryMode,
    ValidationWarningCode,
)
from backtesting.validation.exceptions import PurgingEmbargoError, ValidationResourceLimitError
from backtesting.validation.models import (
    EmbargoConfig,
    FoldBoundary,
    FoldExclusionRecord,
    InformationInterval,
    PurgedFold,
    TemporalObservation,
)

__all__ = [
    "apply_purging_and_embargo",
    "compute_embargo_excluded_ids",
    "intervals_overlap",
    "validate_unique_chronological_observations",
]


def intervals_overlap(
    first: InformationInterval,
    second: InformationInterval,
    *,
    boundary_mode: OverlapBoundaryMode = OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
) -> bool:
    """Return True iff `first` and `second` intersect under explicit endpoint semantics.

    - `INCLUSIVE_ENDPOINTS`: `[a, b]` intersects `[c, d]` iff `a <= d and c <= b`
      (exact endpoint contact `b == c` or `d == a` is treated as overlap and purged).
    - `HALF_OPEN`: `[a, b)` intersects `[c, d)` iff `a < d and c < b`
      (adjacent intervals meeting at `b == c` are retained unless a sub-interval has length 0 at
      interior point `a == b` strictly inside `(c, d)`).
    """
    if boundary_mode == OverlapBoundaryMode.INCLUSIVE_ENDPOINTS:
        return first.start_utc <= second.end_utc and second.start_utc <= first.end_utc
    # Half-open `[start, end)` with explicit point-interval safety when start == end
    if first.start_utc == first.end_utc and second.start_utc == second.end_utc:
        return first.start_utc == second.start_utc
    if first.start_utc == first.end_utc:
        return second.start_utc <= first.start_utc < second.end_utc
    if second.start_utc == second.end_utc:
        return first.start_utc <= second.start_utc < first.end_utc
    return first.start_utc < second.end_utc and second.start_utc < first.end_utc


def validate_unique_chronological_observations(
    observations: Sequence[TemporalObservation],
) -> tuple[TemporalObservation, ...]:
    """Validate bounded unique sample_ids and sort observations chronologically."""
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise PurgingEmbargoError("observations must be a sequence of TemporalObservation.")
    if len(observations) > MAX_VALIDATION_OBSERVATIONS:
        raise ValidationResourceLimitError(
            f"observations ({len(observations)}) exceeds MAX_VALIDATION_OBSERVATIONS "
            f"({MAX_VALIDATION_OBSERVATIONS})."
        )
    seen_ids: set[str] = set()
    cleaned: list[TemporalObservation] = []
    total_intervals = 0
    for idx, obs in enumerate(observations):
        if not isinstance(obs, TemporalObservation):
            raise PurgingEmbargoError(f"observations[{idx}] must be TemporalObservation.")
        if obs.sample_id in seen_ids:
            raise PurgingEmbargoError(
                f"Duplicate sample_id '{obs.sample_id}' detected in observations."
            )
        seen_ids.add(obs.sample_id)
        total_intervals += 1 + len(obs.leg_intervals)
        if total_intervals > MAX_INFORMATION_INTERVALS:
            raise ValidationResourceLimitError(
                f"Information interval count exceeds MAX_INFORMATION_INTERVALS "
                f"({MAX_INFORMATION_INTERVALS})."
            )
        cleaned.append(obs)
    cleaned.sort(key=lambda o: (o.observation_timestamp_utc, o.decision_timestamp_utc, o.sample_id))
    return tuple(cleaned)


def compute_embargo_excluded_ids(
    *,
    protected_eval_end_utc: datetime,
    candidate_observations: Sequence[TemporalObservation],
    embargo_config: EmbargoConfig,
) -> set[str]:
    """Identify observations falling inside the post-evaluation embargo buffer.

    Any candidate observation at or after `protected_eval_end_utc` within the configured
    duration `[eval_end, eval_end + duration]` or first `K` chronological post-eval
    observations is embargoed to guard against post-evaluation serial autocorrelation.
    """
    if embargo_config.mode == EmbargoMode.NONE:
        return set()

    post_eval = sorted(
        (
            o
            for o in candidate_observations
            if o.observation_timestamp_utc >= protected_eval_end_utc
        ),
        key=lambda o: (o.observation_timestamp_utc, o.decision_timestamp_utc, o.sample_id),
    )
    if not post_eval:
        return set()

    if embargo_config.mode == EmbargoMode.FIXED_DURATION:
        cutoff = protected_eval_end_utc + timedelta(seconds=embargo_config.embargo_duration_seconds)
        return {o.sample_id for o in post_eval if o.observation_timestamp_utc <= cutoff}

    # EmbargoMode.OBSERVATION_COUNT
    return {o.sample_id for o in post_eval[: embargo_config.embargo_observation_count]}


def _sample_all_intervals(obs: TemporalObservation) -> tuple[InformationInterval, ...]:
    if not obs.leg_intervals:
        return (obs.information_interval,)
    return (obs.information_interval, *obs.leg_intervals)


def apply_purging_and_embargo(
    *,
    boundary: FoldBoundary,
    observations: Sequence[TemporalObservation],
    boundary_mode: OverlapBoundaryMode = OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
    embargo_config: EmbargoConfig | None = None,
    post_eval_embargo_anchor_ends: Sequence[datetime] = (),
    enforce_train_end_label_cutoff: bool = False,
) -> PurgedFold:
    """Apply explicit interval purging & embargo controls to a single walk-forward fold.

    Protects evaluation (`VALIDATION` and `TEST`) information intervals and evaluation windows
    so no training sample whose outcome/leg interval intersects an evaluation sample or
    protected evaluation window survives into `train_sample_ids`. Likewise, in 3-way folds,
    `VALIDATION` samples overlapping `TEST` are purged before selection.
    """
    if not isinstance(boundary, FoldBoundary):
        raise PurgingEmbargoError("boundary must be FoldBoundary.")
    emb_cfg = embargo_config if embargo_config is not None else EmbargoConfig()
    sorted_obs = validate_unique_chronological_observations(observations)

    # Initial chronological partition assignment based strictly on observation_timestamp_utc
    has_val = boundary.validation_start_utc is not None and boundary.validation_end_utc is not None
    raw_train: list[TemporalObservation] = []
    raw_val: list[TemporalObservation] = []
    test_obs: list[TemporalObservation] = []
    outside_obs: list[TemporalObservation] = []

    for obs in sorted_obs:
        t_obs = obs.observation_timestamp_utc
        if boundary.train_start_utc <= t_obs < boundary.train_end_utc:
            raw_train.append(obs)
        elif (
            has_val
            and boundary.validation_start_utc is not None
            and boundary.validation_end_utc is not None
            and boundary.validation_start_utc <= t_obs < boundary.validation_end_utc
        ):
            raw_val.append(obs)
        elif boundary.test_start_utc <= t_obs < boundary.test_end_utc:
            test_obs.append(obs)
        else:
            outside_obs.append(obs)

    test_window_iv = InformationInterval(
        start_utc=boundary.test_start_utc,
        end_utc=boundary.test_end_utc,
        interval_label=f"{boundary.fold_id}_test_window",
    )
    protected_for_val: list[tuple[str, InformationInterval]] = [("__test_window__", test_window_iv)]
    for te_item in test_obs:
        for iv in _sample_all_intervals(te_item):
            protected_for_val.append((te_item.sample_id, iv))

    # First protect TEST from any overlapping VALIDATION sample (in 3-way folds)
    records: list[FoldExclusionRecord] = []
    retained_val: list[TemporalObservation] = []
    for v_obs in raw_val:
        if v_obs.label_available_at_utc > boundary.test_start_utc:
            records.append(
                FoldExclusionRecord(
                    sample_id=v_obs.sample_id,
                    fold_id=boundary.fold_id,
                    partition_role=FoldPartitionRole.EXCLUDED,
                    reason=ExclusionReason.EXCLUDED_FUTURE_LABEL_AVAILABILITY,
                    detail=(
                        f"Validation label ({v_obs.label_available_at_utc.isoformat()}) "
                        f"exceeds test_start_utc ({boundary.test_start_utc.isoformat()})."
                    ),
                )
            )
            continue
        v_ivs = _sample_all_intervals(v_obs)
        overlaps: list[str] = []
        for target_id, p_iv in protected_for_val:
            if any(intervals_overlap(v_iv, p_iv, boundary_mode=boundary_mode) for v_iv in v_ivs):
                overlaps.append(target_id)
        if overlaps:
            records.append(
                FoldExclusionRecord(
                    sample_id=v_obs.sample_id,
                    fold_id=boundary.fold_id,
                    partition_role=FoldPartitionRole.EXCLUDED,
                    reason=ExclusionReason.PURGED_OVERLAPPING_INFO,
                    overlapping_sample_ids=tuple(sorted(set(overlaps))),
                    detail="Validation info interval overlaps protected TEST window/samples.",
                )
            )
        else:
            retained_val.append(v_obs)
            records.append(
                FoldExclusionRecord(
                    sample_id=v_obs.sample_id,
                    fold_id=boundary.fold_id,
                    partition_role=FoldPartitionRole.VALIDATION,
                    reason=ExclusionReason.RETAINED,
                    detail="Retained cleanly inside validation partition.",
                )
            )

    # Protected intervals against TRAIN = retained VALIDATION + TEST windows & all eval sample spans
    protected_for_train: list[tuple[str, InformationInterval]] = list(protected_for_val)
    if (
        has_val
        and boundary.validation_start_utc is not None
        and boundary.validation_end_utc is not None
    ):
        protected_for_train.append(
            (
                "__validation_window__",
                InformationInterval(
                    start_utc=boundary.validation_start_utc,
                    end_utc=boundary.validation_end_utc,
                    interval_label=f"{boundary.fold_id}_val_window",
                ),
            )
        )
    for v_obs in retained_val:
        for iv in _sample_all_intervals(v_obs):
            protected_for_train.append((v_obs.sample_id, iv))

    # Post-evaluation embargoed IDs across configured post-eval anchor ends
    embargo_anchors = list(post_eval_embargo_anchor_ends)
    if has_val and boundary.validation_end_utc is not None:
        embargo_anchors.append(boundary.validation_end_utc)
    embargo_anchors.append(boundary.test_end_utc)

    embargoed_set: set[str] = set()
    for anchor_end in embargo_anchors:
        embargoed_set |= compute_embargo_excluded_ids(
            protected_eval_end_utc=anchor_end,
            candidate_observations=raw_train,
            embargo_config=emb_cfg,
        )

    first_eval_start = (
        boundary.validation_start_utc
        if (has_val and boundary.validation_start_utc is not None)
        else boundary.test_start_utc
    )
    label_cutoff = boundary.train_end_utc if enforce_train_end_label_cutoff else first_eval_start

    retained_train: list[str] = []
    purged_train: list[str] = []
    embargoed_train: list[str] = []
    future_label_excluded: list[str] = []

    for tr_obs in raw_train:
        if tr_obs.sample_id in embargoed_set:
            embargoed_train.append(tr_obs.sample_id)
            records.append(
                FoldExclusionRecord(
                    sample_id=tr_obs.sample_id,
                    fold_id=boundary.fold_id,
                    partition_role=FoldPartitionRole.EXCLUDED,
                    reason=ExclusionReason.EMBARGOED_POST_EVALUATION,
                    detail="Observation falls inside post-evaluation embargo window.",
                )
            )
            continue

        tr_ivs = _sample_all_intervals(tr_obs)
        overlaps_tr: list[str] = []
        for target_id, p_iv in protected_for_train:
            if any(intervals_overlap(t_iv, p_iv, boundary_mode=boundary_mode) for t_iv in tr_ivs):
                overlaps_tr.append(target_id)

        if overlaps_tr:
            purged_train.append(tr_obs.sample_id)
            records.append(
                FoldExclusionRecord(
                    sample_id=tr_obs.sample_id,
                    fold_id=boundary.fold_id,
                    partition_role=FoldPartitionRole.EXCLUDED,
                    reason=ExclusionReason.PURGED_OVERLAPPING_INFO,
                    overlapping_sample_ids=tuple(sorted(set(overlaps_tr))),
                    detail="Training information interval intersects protected evaluation horizon.",
                )
            )
            continue

        if tr_obs.label_available_at_utc > label_cutoff:
            future_label_excluded.append(tr_obs.sample_id)
            records.append(
                FoldExclusionRecord(
                    sample_id=tr_obs.sample_id,
                    fold_id=boundary.fold_id,
                    partition_role=FoldPartitionRole.EXCLUDED,
                    reason=ExclusionReason.EXCLUDED_FUTURE_LABEL_AVAILABILITY,
                    detail=(
                        f"label_available_at_utc ({tr_obs.label_available_at_utc.isoformat()}) "
                        f"exceeds training cutoff ({label_cutoff.isoformat()})."
                    ),
                )
            )
        else:
            retained_train.append(tr_obs.sample_id)
            records.append(
                FoldExclusionRecord(
                    sample_id=tr_obs.sample_id,
                    fold_id=boundary.fold_id,
                    partition_role=FoldPartitionRole.TRAIN,
                    reason=ExclusionReason.RETAINED,
                    detail="Retained cleanly inside train partition after purging/embargo.",
                )
            )

    for te_obs in test_obs:
        records.append(
            FoldExclusionRecord(
                sample_id=te_obs.sample_id,
                fold_id=boundary.fold_id,
                partition_role=FoldPartitionRole.TEST,
                reason=ExclusionReason.RETAINED,
                detail="Retained cleanly inside protected evaluation TEST partition.",
            )
        )

    for out_obs in outside_obs:
        out_reason = (
            ExclusionReason.EMBARGOED_POST_EVALUATION
            if (
                boundary.embargo_start_utc is not None
                and boundary.embargo_end_utc is not None
                and boundary.embargo_start_utc
                <= out_obs.observation_timestamp_utc
                <= boundary.embargo_end_utc
            )
            else ExclusionReason.OUTSIDE_FOLD_WINDOW
        )
        records.append(
            FoldExclusionRecord(
                sample_id=out_obs.sample_id,
                fold_id=boundary.fold_id,
                partition_role=FoldPartitionRole.EXCLUDED,
                reason=out_reason,
                detail="Observation timestamp lies outside fold TRAIN/VALIDATION/TEST windows.",
            )
        )

    warns: list[ValidationWarningCode] = []
    if purged_train:
        warns.append(ValidationWarningCode.PURGING_APPLIED)
    if embargoed_train:
        warns.append(ValidationWarningCode.EMBARGO_APPLIED)
    if raw_train and len(purged_train) * 2 > len(raw_train):
        warns.append(ValidationWarningCode.HIGH_PURGE_ATTRITION)

    return PurgedFold(
        boundary=boundary,
        train_sample_ids=tuple(retained_train),
        validation_sample_ids=tuple(v.sample_id for v in retained_val),
        test_sample_ids=tuple(t.sample_id for t in test_obs),
        purged_train_sample_ids=tuple(purged_train),
        embargoed_sample_ids=tuple(embargoed_train),
        future_label_excluded_sample_ids=tuple(future_label_excluded),
        exclusion_records=tuple(records),
        is_valid_fold=True,
        warnings=tuple(warns),
    )

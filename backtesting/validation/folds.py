"""Deterministic chronological rolling & expanding purged walk-forward fold generator."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from backtesting.validation._common import compute_validation_sha256
from backtesting.validation.enums import EmbargoMode, ValidationWarningCode, WalkForwardMode
from backtesting.validation.exceptions import FoldConstructionError
from backtesting.validation.models import (
    FoldBoundary,
    PurgedFold,
    TemporalObservation,
    WalkForwardConfig,
    WalkForwardSchedule,
)
from backtesting.validation.purging import (
    apply_purging_and_embargo,
    validate_unique_chronological_observations,
)

__all__ = ["generate_walk_forward_folds"]


def generate_walk_forward_folds(
    *,
    observations: Sequence[TemporalObservation],
    config: WalkForwardConfig,
    enforce_train_end_label_cutoff: bool = False,
) -> WalkForwardSchedule:
    """Deterministically build chronological ROLLING or EXPANDING purged walk-forward folds.

    Respects `config.holdout_start_utc`: no development/validation/test fold window extends past
    `holdout_start_utc`, and samples with observation or outcome end past `holdout_start_utc`
    are quarantined from walk-forward development.
    """
    if not isinstance(config, WalkForwardConfig):
        raise FoldConstructionError("config must be WalkForwardConfig.")

    all_sorted = validate_unique_chronological_observations(observations)
    if not all_sorted:
        raise FoldConstructionError("Cannot construct walk-forward folds from empty observations.")

    dev_obs: list[TemporalObservation] = []
    holdout_ids: list[str] = []
    for obs in all_sorted:
        if config.holdout_start_utc is not None and (
            obs.observation_timestamp_utc >= config.holdout_start_utc
            or obs.information_interval.end_utc > config.holdout_start_utc
        ):
            holdout_ids.append(obs.sample_id)
        else:
            dev_obs.append(obs)

    if not dev_obs:
        raise FoldConstructionError(
            "Zero development observations remain after holdout quarantine."
        )

    anchor_utc = (
        config.dataset_anchor_utc
        if config.dataset_anchor_utc is not None
        else dev_obs[0].observation_timestamp_utc
    )
    max_dev_ts = (
        config.holdout_start_utc
        if config.holdout_start_utc is not None
        else dev_obs[-1].observation_timestamp_utc + timedelta(microseconds=1)
    )

    train_dur = timedelta(seconds=config.train_window_seconds)
    gap_dur = timedelta(seconds=config.pre_eval_purge_gap_seconds)
    val_dur = (
        timedelta(seconds=config.validation_window_seconds)
        if config.validation_window_seconds is not None
        else None
    )
    test_dur = timedelta(seconds=config.test_window_seconds)
    step_dur = timedelta(seconds=config.step_seconds)
    emb_dur = (
        timedelta(seconds=config.embargo.embargo_duration_seconds)
        if config.embargo.mode == EmbargoMode.FIXED_DURATION
        else timedelta(0)
    )

    folds: list[PurgedFold] = []
    skipped = 0
    prior_eval_ends: list[datetime] = []
    agg_warnings: list[ValidationWarningCode] = []

    for fold_idx in range(config.max_folds):
        if config.mode == WalkForwardMode.ROLLING:
            tr_start = anchor_utc + fold_idx * step_dur
            tr_end = tr_start + train_dur
        else:
            tr_start = anchor_utc
            tr_end = anchor_utc + train_dur + fold_idx * step_dur

        if val_dur is not None:
            val_start: datetime | None = tr_end + gap_dur
            assert val_start is not None
            val_end: datetime | None = val_start + val_dur
            assert val_end is not None
            te_start = val_end + gap_dur + emb_dur
        else:
            val_start = None
            val_end = None
            te_start = tr_end + gap_dur

        te_end = te_start + test_dur
        if te_end > max_dev_ts:
            break

        emb_start = te_end if emb_dur > timedelta(0) else None
        emb_end = (te_end + emb_dur) if emb_dur > timedelta(0) else None

        boundary = FoldBoundary(
            fold_index=fold_idx,
            fold_id=f"{config.validation_id}_fold_{fold_idx:03d}",
            mode=config.mode,
            train_start_utc=tr_start,
            train_end_utc=tr_end,
            validation_start_utc=val_start,
            validation_end_utc=val_end,
            test_start_utc=te_start,
            test_end_utc=te_end,
            embargo_start_utc=emb_start,
            embargo_end_utc=emb_end,
        )

        purged = apply_purging_and_embargo(
            boundary=boundary,
            observations=dev_obs,
            boundary_mode=config.overlap_boundary_mode,
            embargo_config=config.embargo,
            post_eval_embargo_anchor_ends=tuple(prior_eval_ends),
            enforce_train_end_label_cutoff=enforce_train_end_label_cutoff,
        )

        # Record completed evaluation ends so expanding/later training respects prior embargo
        if val_end is not None:
            prior_eval_ends.append(val_end)
        prior_eval_ends.append(te_end)

        insufficient = (
            len(purged.train_sample_ids) < config.min_train_observations
            or (
                val_dur is not None
                and len(purged.validation_sample_ids) < config.min_validation_observations
            )
            or len(purged.test_sample_ids) < config.min_test_observations
        )
        if insufficient:
            if not config.allow_empty_folds:
                raise FoldConstructionError(
                    f"Fold '{boundary.fold_id}' has insufficient samples after purging/embargo: "
                    f"train={len(purged.train_sample_ids)} (min {config.min_train_observations}), "
                    f"val={len(purged.validation_sample_ids)} "
                    f"(min {config.min_validation_observations}), "
                    f"test={len(purged.test_sample_ids)} (min {config.min_test_observations})."
                )
            skipped += 1
            if ValidationWarningCode.EMPTY_FOLD_SKIPPED not in agg_warnings:
                agg_warnings.append(ValidationWarningCode.EMPTY_FOLD_SKIPPED)
            continue

        folds.append(purged)
        for w in purged.warnings:
            if w not in agg_warnings:
                agg_warnings.append(w)

    if not folds:
        raise FoldConstructionError(
            "Zero valid walk-forward folds constructed within bounds and min sample thresholds."
        )

    dev_ids = tuple(o.sample_id for o in dev_obs)
    sched_sha = compute_validation_sha256(
        {
            "validation_id": config.validation_id,
            "config": config.model_dump(mode="json"),
            "dev_ids": dev_ids,
            "holdout_quarantined": holdout_ids,
            "folds": [f.model_dump(mode="json") for f in folds],
        }
    )

    return WalkForwardSchedule(
        validation_id=config.validation_id,
        config=config,
        total_input_observations=len(all_sorted),
        development_observation_ids=dev_ids,
        holdout_quarantined_sample_ids=tuple(holdout_ids),
        folds=tuple(folds),
        skipped_fold_count=skipped,
        warnings=tuple(agg_warnings),
        schedule_sha256=sched_sha,
    )

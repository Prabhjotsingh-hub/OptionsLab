"""Controlled development parameter selection & nested walk-forward validation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from decimal import Decimal

from backtesting.validation._common import (
    MAX_NESTED_OUTER_FOLDS,
    MAX_PARAMETER_CANDIDATES,
    compute_validation_sha256,
    isolated_validation_decimal_context,
    validate_validation_decimal,
    validate_validation_id,
)
from backtesting.validation.enums import (
    FoldPartitionRole,
    SelectionTieBreakPolicy,
    ValidationWarningCode,
)
from backtesting.validation.exceptions import (
    SelectionContaminationError,
    ValidationResourceLimitError,
)
from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.models import (
    NestedOuterFoldResult,
    NestedWalkForwardResult,
    ParameterCandidateSpec,
    ParameterSelectionHistory,
    PurgedFold,
    SelectionCriterionConfig,
    SelectionTrialRecord,
    TemporalObservation,
    WalkForwardConfig,
    WalkForwardSchedule,
)
from backtesting.validation.purging import validate_unique_chronological_observations

__all__ = ["run_controlled_parameter_selection", "run_nested_walk_forward_selection"]

CandidateEvaluator = Callable[[ParameterCandidateSpec, PurgedFold], Decimal]


def _pick_winning_candidate(
    *,
    candidates: Sequence[ParameterCandidateSpec],
    scores_by_cid: dict[str, Decimal],
    eval_obs_by_cid: dict[str, int],
    criterion: SelectionCriterionConfig,
) -> tuple[ParameterCandidateSpec, Decimal]:
    cand_map = {c.candidate_id: c for c in candidates}

    def _sort_key(cid: str) -> tuple[Decimal, int, str]:
        score = scores_by_cid[cid]
        norm_score = -score if criterion.higher_is_better else score
        spec = cand_map[cid]
        if criterion.tie_break_policy == SelectionTieBreakPolicy.PREFER_LOWER_PARAMETER_COMPLEXITY:
            return (norm_score, spec.complexity_score, cid)
        if criterion.tie_break_policy == SelectionTieBreakPolicy.PREFER_HIGHER_EVAL_OBSERVATIONS:
            return (norm_score, -eval_obs_by_cid[cid], cid)
        return (norm_score, 0, cid)

    winner_id = sorted(scores_by_cid, key=_sort_key)[0]
    return cand_map[winner_id], scores_by_cid[winner_id]


def run_controlled_parameter_selection(
    *,
    selection_id: str,
    candidates: Sequence[ParameterCandidateSpec],
    folds: Sequence[PurgedFold],
    evaluator: CandidateEvaluator,
    criterion: SelectionCriterionConfig,
    allowed_eval_role: FoldPartitionRole = FoldPartitionRole.VALIDATION,
    prior_validation_eval_counts: dict[str, int] | None = None,
) -> ParameterSelectionHistory:
    """Evaluate parameter candidates strictly inside development/validation folds.

    Prohibits evaluating `TEST` or `LOCKED_HOLDOUT` partitions and tracks repeated reuse of
    the same validation window against `criterion.max_evaluations_per_validation_window`.
    """
    clean_sid = validate_validation_id(selection_id, "selection_id")
    if allowed_eval_role in {FoldPartitionRole.TEST, FoldPartitionRole.LOCKED_HOLDOUT}:
        raise SelectionContaminationError(
            f"Parameter selection forbidden on protected partition '{allowed_eval_role.value}'."
        )
    if allowed_eval_role not in {FoldPartitionRole.VALIDATION, FoldPartitionRole.TRAIN}:
        raise SelectionContaminationError(
            f"Unsupported selection evaluation partition: '{allowed_eval_role.value}'."
        )
    if not isinstance(criterion, SelectionCriterionConfig):
        raise SelectionContaminationError("criterion must be SelectionCriterionConfig.")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise SelectionContaminationError("candidates must be a sequence.")
    if not candidates:
        raise SelectionContaminationError("At least 1 ParameterCandidateSpec is required.")
    if len(candidates) > MAX_PARAMETER_CANDIDATES:
        raise ValidationResourceLimitError(
            f"candidates ({len(candidates)}) exceeds MAX_PARAMETER_CANDIDATES "
            f"({MAX_PARAMETER_CANDIDATES})."
        )
    if not folds:
        raise SelectionContaminationError("At least 1 PurgedFold is required for selection.")

    seen_cids: set[str] = set()
    clean_cands: list[ParameterCandidateSpec] = []
    for idx, c in enumerate(candidates):
        if not isinstance(c, ParameterCandidateSpec):
            raise SelectionContaminationError(f"candidates[{idx}] must be ParameterCandidateSpec.")
        if c.candidate_id in seen_cids:
            raise SelectionContaminationError(f"Duplicate candidate_id '{c.candidate_id}'.")
        seen_cids.add(c.candidate_id)
        clean_cands.append(c)

    win_counts: dict[str, int] = (
        dict(prior_validation_eval_counts) if prior_validation_eval_counts is not None else {}
    )
    trials: list[SelectionTrialRecord] = []
    warnings: list[ValidationWarningCode] = []
    scores_accum: dict[str, list[Decimal]] = {c.candidate_id: [] for c in clean_cands}
    obs_accum: dict[str, int] = {c.candidate_id: 0 for c in clean_cands}

    trial_idx = 0
    for fold in folds:
        if not isinstance(fold, PurgedFold):
            raise SelectionContaminationError("folds items must be PurgedFold.")
        eval_ids = (
            fold.validation_sample_ids
            if allowed_eval_role == FoldPartitionRole.VALIDATION
            else fold.train_sample_ids
        )
        if not eval_ids:
            raise SelectionContaminationError(
                f"Fold '{fold.boundary.fold_id}' has 0 observations in {allowed_eval_role.value} "
                "for parameter selection."
            )
        if allowed_eval_role == FoldPartitionRole.VALIDATION:
            w_start = fold.boundary.validation_start_utc
            w_end = fold.boundary.validation_end_utc
        else:
            w_start = fold.boundary.train_start_utc
            w_end = fold.boundary.train_end_utc
        assert w_start is not None and w_end is not None
        win_key = f"{fold.boundary.fold_id}:{allowed_eval_role.value}:{w_start.isoformat()}"

        for cand in clean_cands:
            next_cnt = win_counts.get(win_key, 0) + 1
            win_counts[win_key] = next_cnt
            if next_cnt > criterion.max_evaluations_per_validation_window:
                if criterion.strict_reject_validation_reuse_overflow:
                    raise SelectionContaminationError(
                        f"Repeated validation reuse on '{win_key}' ({next_cnt}) exceeds "
                        f"limit ({criterion.max_evaluations_per_validation_window})."
                    )
                if ValidationWarningCode.VALIDATION_WINDOW_REUSED not in warnings:
                    warnings.append(ValidationWarningCode.VALIDATION_WINDOW_REUSED)

            raw_score = evaluator(cand, fold)
            dec_score = validate_validation_decimal(
                raw_score, f"score[{fold.boundary.fold_id},{cand.candidate_id}]"
            )
            scores_accum[cand.candidate_id].append(dec_score)
            obs_accum[cand.candidate_id] += len(eval_ids)
            trials.append(
                SelectionTrialRecord(
                    trial_index=trial_idx,
                    fold_id=fold.boundary.fold_id,
                    candidate_id=cand.candidate_id,
                    eval_partition_role=allowed_eval_role,
                    eval_window_key=win_key,
                    score=dec_score,
                    observation_count=len(eval_ids),
                    accepted=True,
                )
            )
            trial_idx += 1

    with isolated_validation_decimal_context():
        mean_scores = {
            cid: sum(vals, Decimal("0")) / Decimal(len(vals)) for cid, vals in scores_accum.items()
        }

    winner, win_score = _pick_winning_candidate(
        candidates=clean_cands,
        scores_by_cid=mean_scores,
        eval_obs_by_cid=obs_accum,
        criterion=criterion,
    )

    if len(clean_cands) > 1:
        warnings.append(ValidationWarningCode.MULTIPLE_TESTING_PENALTY_APPLIED)

    sel_sha = compute_validation_sha256(
        {
            "selection_id": clean_sid,
            "winner": winner.candidate_id,
            "win_score": win_score,
            "trials": [t.model_dump(mode="json") for t in trials],
        }
    )

    return ParameterSelectionHistory(
        selection_id=clean_sid,
        total_candidates_tested=len(clean_cands),
        validation_window_eval_counts=win_counts,
        trials=tuple(trials),
        winning_candidate_id=winner.candidate_id,
        winning_score=win_score,
        criterion=criterion,
        warnings=tuple(dict.fromkeys(warnings)),
        selection_sha256=sel_sha,
    )


def run_nested_walk_forward_selection(
    *,
    nested_id: str,
    outer_schedule: WalkForwardSchedule,
    observations: Sequence[TemporalObservation],
    candidates: Sequence[ParameterCandidateSpec],
    inner_train_window_seconds: int,
    inner_test_window_seconds: int,
    inner_step_seconds: int,
    evaluator: CandidateEvaluator,
    criterion: SelectionCriterionConfig,
    min_inner_train_observations: int = 1,
    min_inner_eval_observations: int = 1,
) -> NestedWalkForwardResult:
    """Execute strict chronological nested validation without touching outer test folds.

    For each outer fold `k`:
      1. Takes ONLY `outer_fold.train_sample_ids` (never `test_sample_ids` or holdout!).
      2. Builds an inner chronological purged `WalkForwardSchedule` strictly inside
         `[train_start_utc, train_end_utc)` (with inner test labeled internally for inner scoring).
      3. Evaluates every candidate on inner validation folds only and picks `best_k`.
      4. Evaluates ONLY `best_k` once on `outer_fold.test_sample_ids`.
    """
    clean_nid = validate_validation_id(nested_id, "nested_id")
    if not isinstance(outer_schedule, WalkForwardSchedule):
        raise SelectionContaminationError("outer_schedule must be WalkForwardSchedule.")
    if len(outer_schedule.folds) > MAX_NESTED_OUTER_FOLDS:
        raise ValidationResourceLimitError(
            f"Outer fold count ({len(outer_schedule.folds)}) exceeds MAX_NESTED_OUTER_FOLDS "
            f"({MAX_NESTED_OUTER_FOLDS})."
        )
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise SelectionContaminationError("candidates must be a sequence.")
    if not candidates:
        raise SelectionContaminationError("At least 1 ParameterCandidateSpec is required.")
    if len(candidates) > MAX_PARAMETER_CANDIDATES:
        raise ValidationResourceLimitError(
            f"candidates ({len(candidates)}) exceeds MAX_PARAMETER_CANDIDATES."
        )
    cand_map: dict[str, ParameterCandidateSpec] = {}
    for idx, c in enumerate(candidates):
        if not isinstance(c, ParameterCandidateSpec):
            raise SelectionContaminationError(f"candidates[{idx}] must be ParameterCandidateSpec.")
        if c.candidate_id in cand_map:
            raise SelectionContaminationError(f"Duplicate candidate_id '{c.candidate_id}'.")
        cand_map[c.candidate_id] = c

    sorted_obs = validate_unique_chronological_observations(observations)
    obs_by_id = {o.sample_id: o for o in sorted_obs}
    outer_results: list[NestedOuterFoldResult] = []
    total_trials = 0
    warnings: list[ValidationWarningCode] = [ValidationWarningCode.NESTED_SELECTION_USED]

    for outer_fold in outer_schedule.folds:
        outer_train_obs = [obs_by_id[sid] for sid in outer_fold.train_sample_ids]
        inner_cfg = WalkForwardConfig(
            validation_id=f"{clean_nid}_{outer_fold.boundary.fold_id}_inner",
            mode=outer_schedule.config.mode,
            train_window_seconds=inner_train_window_seconds,
            validation_window_seconds=None,
            test_window_seconds=inner_test_window_seconds,
            step_seconds=inner_step_seconds,
            pre_eval_purge_gap_seconds=outer_schedule.config.pre_eval_purge_gap_seconds,
            overlap_boundary_mode=outer_schedule.config.overlap_boundary_mode,
            embargo=outer_schedule.config.embargo,
            min_train_observations=min_inner_train_observations,
            min_validation_observations=0,
            min_test_observations=min_inner_eval_observations,
            allow_empty_folds=outer_schedule.config.allow_empty_folds,
            holdout_start_utc=outer_fold.boundary.train_end_utc,
            dataset_anchor_utc=outer_fold.boundary.train_start_utc,
        )
        inner_sched = generate_walk_forward_folds(observations=outer_train_obs, config=inner_cfg)

        # Wrap inner folds as VALIDATION role folds inside selection so outer TEST stays untouched
        inner_val_folds = tuple(
            PurgedFold(
                boundary=f.boundary.model_copy(
                    update={
                        "validation_start_utc": f.boundary.test_start_utc,
                        "validation_end_utc": f.boundary.test_end_utc,
                        "test_start_utc": f.boundary.test_end_utc,
                        "test_end_utc": f.boundary.test_end_utc
                        + (f.boundary.test_end_utc - f.boundary.test_start_utc),
                    }
                ),
                train_sample_ids=f.train_sample_ids,
                validation_sample_ids=f.test_sample_ids,
                test_sample_ids=(),
                purged_train_sample_ids=f.purged_train_sample_ids,
                embargoed_sample_ids=f.embargoed_sample_ids,
                future_label_excluded_sample_ids=f.future_label_excluded_sample_ids,
                exclusion_records=f.exclusion_records,
                is_valid_fold=f.is_valid_fold,
                warnings=f.warnings,
            )
            for f in inner_sched.folds
        )

        sel_hist = run_controlled_parameter_selection(
            selection_id=f"{clean_nid}_{outer_fold.boundary.fold_id}_sel",
            candidates=candidates,
            folds=inner_val_folds,
            evaluator=evaluator,
            criterion=criterion,
            allowed_eval_role=FoldPartitionRole.VALIDATION,
        )
        total_trials += len(sel_hist.trials)
        for w in sel_hist.warnings:
            if w not in warnings:
                warnings.append(w)

        chosen_spec = cand_map[sel_hist.winning_candidate_id]
        oos_score = validate_validation_decimal(
            evaluator(chosen_spec, outer_fold),
            f"outer_test_score[{outer_fold.boundary.fold_id}]",
        )
        outer_results.append(
            NestedOuterFoldResult(
                outer_fold_id=outer_fold.boundary.fold_id,
                selected_candidate_id=chosen_spec.candidate_id,
                inner_selection_history=sel_hist,
                inner_validation_score=sel_hist.winning_score,
                outer_test_score=oos_score,
                outer_test_observation_count=len(outer_fold.test_sample_ids),
            )
        )

    distinct_cands = tuple(sorted({r.selected_candidate_id for r in outer_results}))
    nested_sha = compute_validation_sha256(
        {
            "nested_id": clean_nid,
            "outer_results": [r.model_dump(mode="json") for r in outer_results],
        }
    )

    return NestedWalkForwardResult(
        nested_id=clean_nid,
        criterion=criterion,
        outer_fold_results=tuple(outer_results),
        distinct_selected_candidates=distinct_cands,
        total_inner_trials=total_trials,
        warnings=tuple(warnings),
        nested_sha256=nested_sha,
    )

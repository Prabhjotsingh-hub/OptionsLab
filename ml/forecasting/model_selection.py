"""Chronological purged inner-fold hyperparameter selection reusing Phase 10.8 validation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import Decimal

from backtesting.validation.enums import FoldPartitionRole, SelectionTieBreakPolicy, WalkForwardMode
from backtesting.validation.exceptions import FoldConstructionError
from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.models import (
    EmbargoConfig,
    InformationInterval,
    ParameterCandidateSpec,
    PurgedFold,
    SelectionCriterionConfig,
    TemporalObservation,
    WalkForwardConfig,
)
from backtesting.validation.selection import run_controlled_parameter_selection
from ml.features.enums import FeatureObservationStatus
from ml.features.models import FeatureVector
from ml.forecasting.enums import HyperparameterMetric, RegimeConditioningMode
from ml.forecasting.evaluation import evaluate_forecast_outputs
from ml.forecasting.exceptions import ForecastCausalityError, ForecastEvaluationError
from ml.forecasting.hyperparameters import (
    FoldModelSelectionResult,
    HyperparameterSearchGrid,
    HyperparameterTrialSummary,
    to_parameter_candidate_spec,
)
from ml.forecasting.models import (
    AlignedTrainingSample,
    ForecastMetricsSummary,
    ForecastModelConfig,
)
from ml.forecasting.pipeline import fit_forecast_model, predict_forecast_series
from ml.forecasting.provenance import compute_forecast_sha256
from ml.regimes.features import DEFAULT_REGIME_FEATURE_IDS
from ml.regimes.hmm import fit_hmm_regime_model, infer_hmm_series
from ml.regimes.models import HMMRegimeConfig, RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus

__all__ = [
    "extract_selection_metric_value",
    "select_hyperparameters_within_training_fold",
]


def extract_selection_metric_value(
    metrics: ForecastMetricsSummary,
    metric: HyperparameterMetric,
) -> float:
    """Extract numeric validation metric value from `ForecastMetricsSummary` cleanly."""
    mapping: dict[HyperparameterMetric, float | None] = {
        HyperparameterMetric.MAE: metrics.mae,
        HyperparameterMetric.RMSE: metrics.rmse,
        HyperparameterMetric.QLIKE: metrics.qlike,
        HyperparameterMetric.LOG_LOSS: metrics.log_loss,
        HyperparameterMetric.BRIER_SCORE: metrics.brier_score,
        HyperparameterMetric.OOS_R2_VS_ZERO: metrics.oos_r2_vs_zero,
    }
    raw = mapping[metric]
    if raw is None:
        raise ForecastEvaluationError(
            f"Validation metric {metric.value} is unavailable for target unit "
            f"{metrics.target_unit.value} (sample_count={metrics.sample_count})."
        )
    return float(raw)


def _metric_to_decimal(val: float) -> Decimal:
    return Decimal(f"{val:.8f}")


def select_hyperparameters_within_training_fold(
    train_samples: Sequence[AlignedTrainingSample],
    *,
    fold_index: int,
    train_start_utc: datetime,
    train_cutoff_utc: datetime,
    grid: HyperparameterSearchGrid,
    embargo: EmbargoConfig | None = None,
    pre_eval_purge_gap_seconds: int = 0,
    inner_train_fraction: float = 0.6,
    inner_val_fraction: float = 0.25,
    min_inner_train_samples: int = 20,
    min_inner_val_samples: int = 8,
    in_fold_hmm_config: HMMRegimeConfig | None = None,
    regime_feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
) -> FoldModelSelectionResult:
    """Run purged chronological inner-fold hyperparameter selection inside `D_train` ONLY."""
    if not train_samples:
        raise ForecastCausalityError("Cannot run hyperparameter selection on empty training data.")

    for s in train_samples:
        lbl = s.target_observation.label_available_at_utc
        if s.target_observation.issue_timestamp_utc < train_start_utc:
            raise ForecastCausalityError(
                f"Sample '{s.sample_id}' issue_timestamp_utc precedes training start window."
            )
        if s.target_observation.issue_timestamp_utc > train_cutoff_utc:
            raise ForecastCausalityError(
                f"Sample '{s.sample_id}' issue_timestamp_utc exceeds training cutoff."
            )
        if lbl is None or lbl > train_cutoff_utc:
            raise ForecastCausalityError(
                f"Sample '{s.sample_id}' label_available_at_utc missing or exceeds training cutoff."
            )

    base_cfg = grid.base_config
    sid = f"sel_{grid.search_id}_fold_{fold_index}"

    def _deferred(reason: str) -> FoldModelSelectionResult:
        chk = compute_forecast_sha256(
            {"sid": sid, "deferred": reason, "base": base_cfg.model_dump(mode="json")}
        )
        return FoldModelSelectionResult(
            fold_index=fold_index,
            model_id=base_cfg.model_id,
            model_family=base_cfg.model_family,
            selection_id=sid,
            selection_metric=grid.selection_metric,
            higher_is_better=(grid.selection_metric == HyperparameterMetric.OOS_R2_VS_ZERO),
            tuning_deferred=True,
            deferral_reason=reason,
            selected_candidate_id=f"{base_cfg.model_id}_default",
            selected_config=base_cfg,
            inner_fold_count=0,
            trials=(),
            selection_sha256=chk,
        )

    if len(train_samples) < grid.min_total_samples_for_tuning:
        return _deferred(
            f"Training fold count ({len(train_samples)}) < min_total_samples_for_tuning "
            f"({grid.min_total_samples_for_tuning}); using regularized default."
        )

    if len(grid.candidates) == 1:
        only = grid.candidates[0]
        spec_0 = to_parameter_candidate_spec(only, candidate_index=0)
        chk = compute_forecast_sha256({"sid": sid, "single": spec_0.candidate_id})
        return FoldModelSelectionResult(
            fold_index=fold_index,
            model_id=base_cfg.model_id,
            model_family=base_cfg.model_family,
            selection_id=sid,
            selection_metric=grid.selection_metric,
            higher_is_better=(grid.selection_metric == HyperparameterMetric.OOS_R2_VS_ZERO),
            tuning_deferred=False,
            selected_candidate_id=spec_0.candidate_id,
            selected_config=only,
            inner_fold_count=0,
            trials=(),
            selection_sha256=chk,
        )

    obs_list: list[TemporalObservation] = []
    sample_by_id: dict[str, AlignedTrainingSample] = {}
    for s in train_samples:
        tgt = s.target_observation
        if tgt.status != TargetObservationStatus.VALID or tgt.label_available_at_utc is None:
            continue
        if not all(
            s.feature_vector.get(fid).status == FeatureObservationStatus.VALID
            for fid in base_cfg.feature_ids
        ):
            continue
        sample_by_id[s.sample_id] = s
        obs_list.append(
            TemporalObservation(
                sample_id=s.sample_id,
                observation_timestamp_utc=tgt.observation_timestamp_utc,
                signal_timestamp_utc=tgt.issue_timestamp_utc,
                decision_timestamp_utc=tgt.issue_timestamp_utc,
                label_available_at_utc=tgt.label_available_at_utc,
                information_interval=InformationInterval(
                    start_utc=tgt.observation_timestamp_utc,
                    end_utc=tgt.label_available_at_utc,
                ),
            )
        )

    if len(obs_list) < max(min_inner_train_samples + min_inner_val_samples, 16):
        return _deferred("Insufficient valid chronological samples for inner purged validation.")

    span_sec = int(
        max(
            (
                obs_list[-1].observation_timestamp_utc - obs_list[0].observation_timestamp_utc
            ).total_seconds(),
            86_400.0,
        )
    )
    in_tr_sec = max(86_400, round(span_sec * inner_train_fraction))
    in_val_sec = max(86_400, round(span_sec * inner_val_fraction))
    inner_cfg = WalkForwardConfig(
        validation_id=f"{sid}_inner_wf",
        mode=WalkForwardMode.EXPANDING,
        train_window_seconds=in_tr_sec,
        test_window_seconds=in_val_sec,
        step_seconds=in_val_sec,
        pre_eval_purge_gap_seconds=pre_eval_purge_gap_seconds,
        embargo=embargo or EmbargoConfig(),
        min_train_observations=min_inner_train_samples,
        min_validation_observations=0,
        min_test_observations=min_inner_val_samples,
        allow_empty_folds=True,
        holdout_start_utc=train_cutoff_utc + timedelta(seconds=1),
        max_folds=4,
    )
    try:
        inner_sched = generate_walk_forward_folds(observations=obs_list, config=inner_cfg)
    except FoldConstructionError as exc:
        return _deferred(f"Inner chronological split failed cleanly: {exc}")
    if not inner_sched.folds:
        return _deferred("Inner chronological split generated zero valid validation folds.")

    # Map inner folds to VALIDATION role so Phase 10.8 run_controlled_parameter_selection approves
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
        if f.train_sample_ids and f.test_sample_ids
    )
    if not inner_val_folds:
        return _deferred("All inner chronological splits lacked non-empty train/validation pairs.")

    cand_specs: list[ParameterCandidateSpec] = []
    cand_cfg_by_id: dict[str, ForecastModelConfig] = {}
    for idx, cfg in enumerate(grid.candidates):
        cspec = to_parameter_candidate_spec(cfg, candidate_index=idx)
        cand_specs.append(cspec)
        cand_cfg_by_id[cspec.candidate_id] = cfg

    # Precompute fold-isolated inner regimes once per inner fold if needed
    fold_reg_cache: dict[
        str,
        tuple[
            Sequence[AlignedTrainingSample],
            Sequence[RegimeInferenceResult | None] | None,
            Sequence[FeatureVector],
        ],
    ] = {}
    usable_val_folds: list[PurgedFold] = []
    uses_reg = base_cfg.regime_conditioning_mode != RegimeConditioningMode.NONE
    for vf in inner_val_folds:
        valid_tr: list[AlignedTrainingSample] = []
        for x in vf.train_sample_ids:
            samp = sample_by_id[x]
            lbl_ts = samp.target_observation.label_available_at_utc
            if lbl_ts is not None and lbl_ts <= vf.boundary.train_end_utc:
                valid_tr.append(samp)
        tr_s = valid_tr
        val_s = [sample_by_id[x] for x in vf.validation_sample_ids]
        if len(tr_s) < max(4, min_inner_train_samples):
            continue
        if len(tr_s) < 4 or not val_s:
            continue
        if base_cfg.target_spec.unit.value == "BINARY_CLASS":
            tr_cls = {x.target_observation.value for x in tr_s}
            if tr_cls != {0.0, 1.0}:
                continue
        last_t = tr_s[-1].feature_vector.prediction_timestamp_utc
        first_v = val_s[0].feature_vector.prediction_timestamp_utc
        burn_fvs = [
            x.feature_vector
            for x in train_samples
            if last_t < x.feature_vector.prediction_timestamp_utc < first_v
        ]
        val_regs: Sequence[RegimeInferenceResult | None] | None = None
        if uses_reg:
            if (
                in_fold_hmm_config is not None
                and len(tr_s) >= in_fold_hmm_config.min_samples_required
            ):
                tr_fvs = [x.feature_vector for x in tr_s]
                val_fvs = [x.feature_vector for x in val_s]
                hmm_art = fit_hmm_regime_model(
                    tr_fvs,
                    feature_ids=regime_feature_ids,
                    config=in_fold_hmm_config,
                    training_start_utc=tr_fvs[0].prediction_timestamp_utc,
                    training_end_utc=last_t,
                )
                tr_reg_s = infer_hmm_series(hmm_art, tr_fvs, enforce_causal_training_boundary=False)
                val_reg_s = infer_hmm_series(
                    hmm_art,
                    val_fvs,
                    burn_in_vectors=burn_fvs,
                    enforce_causal_training_boundary=True,
                )
                tr_s = [
                    tr_s[i].model_copy(update={"regime_result": tr_reg_s.results[i]})
                    for i in range(len(tr_s))
                ]
                val_regs = val_reg_s.results
            else:
                val_regs = (
                    [x.regime_result for x in val_s]
                    if any(x.regime_result is not None for x in val_s)
                    else None
                )
        usable_val_folds.append(vf)
        fold_reg_cache[vf.boundary.fold_id] = (tr_s, val_regs, burn_fvs)

    if not usable_val_folds:
        return _deferred("Zero viable inner folds remained after label-cutoff & class checks.")

    higher_is_better = grid.selection_metric == HyperparameterMetric.OOS_R2_VS_ZERO
    criterion = SelectionCriterionConfig(
        metric_name=grid.selection_metric.value,
        higher_is_better=higher_is_better,
        tie_break_policy=SelectionTieBreakPolicy.PREFER_LOWER_PARAMETER_COMPLEXITY,
        max_evaluations_per_validation_window=grid.max_evaluations_per_validation_window,
    )

    def _eval_candidate(cspec: ParameterCandidateSpec, pf: PurgedFold) -> Decimal:
        cfg_k = cand_cfg_by_id[cspec.candidate_id]
        tr_s, val_regs, burn_fvs = fold_reg_cache[pf.boundary.fold_id]
        val_s = [sample_by_id[x] for x in pf.validation_sample_ids]
        val_fvs = [x.feature_vector for x in val_s]
        val_tgts = [x.target_observation for x in val_s]
        effective_min = min(cfg_k.min_training_samples, len(tr_s))
        fit_cfg = (
            cfg_k.model_copy(update={"min_training_samples": effective_min})
            if effective_min < cfg_k.min_training_samples
            else cfg_k
        )
        fit_cutoff_ts = max(
            (
                s.target_observation.label_available_at_utc
                or s.feature_vector.prediction_timestamp_utc
            )
            for s in tr_s
        )
        art = fit_forecast_model(
            tr_s,
            config=fit_cfg,
            training_cutoff_utc=fit_cutoff_ts,
        )
        ser = predict_forecast_series(
            art,
            val_fvs,
            regime_results=val_regs
            if cfg_k.regime_conditioning_mode != RegimeConditioningMode.NONE
            else None,
            ewma_burn_in_vectors=burn_fvs,
            enforce_causal_training_boundary=True,
        )
        ms = evaluate_forecast_outputs(ser.outputs, val_tgts)
        return _metric_to_decimal(extract_selection_metric_value(ms, grid.selection_metric))

    history = run_controlled_parameter_selection(
        selection_id=sid,
        candidates=cand_specs,
        folds=usable_val_folds,
        evaluator=_eval_candidate,
        criterion=criterion,
        allowed_eval_role=FoldPartitionRole.VALIDATION,
    )

    score_accum: dict[str, list[float]] = {c.candidate_id: [] for c in cand_specs}
    obs_accum: dict[str, int] = {c.candidate_id: 0 for c in cand_specs}
    for tr in history.trials:
        score_accum[tr.candidate_id].append(float(tr.score))
        obs_accum[tr.candidate_id] += tr.observation_count

    summaries = tuple(
        HyperparameterTrialSummary(
            candidate_id=c.candidate_id,
            complexity_score=c.complexity_score,
            mean_validation_score=float(
                sum(score_accum[c.candidate_id]) / len(score_accum[c.candidate_id])
            ),
            total_validation_observations=obs_accum[c.candidate_id],
            parameters=c.parameters,
        )
        for c in cand_specs
    )

    chosen_raw = cand_cfg_by_id[history.winning_candidate_id]
    return FoldModelSelectionResult(
        fold_index=fold_index,
        model_id=base_cfg.model_id,
        model_family=base_cfg.model_family,
        selection_id=sid,
        selection_metric=grid.selection_metric,
        higher_is_better=higher_is_better,
        tuning_deferred=False,
        selected_candidate_id=history.winning_candidate_id,
        selected_config=chosen_raw,
        inner_fold_count=len(usable_val_folds),
        trials=summaries,
        selection_sha256=history.selection_sha256,
    )

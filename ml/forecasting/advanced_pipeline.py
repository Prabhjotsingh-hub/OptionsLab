"""End-to-end nested hyperparameter selection & fair baseline comparison pipeline."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, field_serializer, field_validator, model_validator

from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.models import (
    InformationInterval,
    TemporalObservation,
    WalkForwardConfig,
)
from ml.features.enums import FeatureObservationStatus
from ml.forecasting.advanced_models import FeatureImportanceReport, ModelTimingSummary
from ml.forecasting.enums import (
    ForecastEvaluationStatus,
    ForecastModelFamily,
    HyperparameterMetric,
    RegimeConditioningMode,
)
from ml.forecasting.evaluation import evaluate_forecast_outputs
from ml.forecasting.exceptions import ForecastEvaluationError, ForecastValidationError
from ml.forecasting.feature_importance import (
    compute_permutation_feature_importance,
    compute_training_impurity_importance,
)
from ml.forecasting.hyperparameters import FoldModelSelectionResult, HyperparameterSearchGrid
from ml.forecasting.model_selection import (
    extract_selection_metric_value,
    select_hyperparameters_within_training_fold,
)
from ml.forecasting.models import (
    AlignedTrainingSample,
    BenchmarkComparisonResult,
    FittedForecastArtifact,
    FoldForecastEvaluation,
    ForecastDataset,
    ForecastMetricsSummary,
    ForecastModelConfig,
    ForecastOutput,
    ForecastSeries,
)
from ml.forecasting.pipeline import (
    fit_forecast_model,
    predict_forecast_series,
)
from ml.forecasting.provenance import compute_forecast_sha256
from ml.regimes.features import DEFAULT_REGIME_FEATURE_IDS
from ml.regimes.hmm import fit_hmm_regime_model, infer_hmm_series
from ml.regimes.models import HMMRegimeConfig, RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus
from ml.targets.models import TargetObservation

__all__ = [
    "AdvancedComparisonReport",
    "run_advanced_model_benchmark_comparison",
]

_TREE_FAMILIES = frozenset(
    {
        ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
        ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
        ForecastModelFamily.EXTRA_TREES_REGRESSOR,
        ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
        ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
        ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
    }
)


class AdvancedComparisonReport(BaseModel):
    """Comprehensive out-of-sample benchmark comparison across baselines & advanced ML models."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparison: BenchmarkComparisonResult
    selection_results_by_model: Mapping[str, tuple[FoldModelSelectionResult, ...]]
    timing_by_model: Mapping[str, ModelTimingSummary]
    impurity_importance_by_model: Mapping[str, tuple[FeatureImportanceReport, ...]]
    validation_permutation_importance_by_model: Mapping[str, tuple[FeatureImportanceReport, ...]]
    advanced_beats_benchmark_by_model: Mapping[str, bool]
    holdout_touched: bool = False
    report_checksum_sha256: str

    @field_serializer("selection_results_by_model")
    def _s_sel(
        self, value: Mapping[str, tuple[FoldModelSelectionResult, ...]]
    ) -> dict[str, list[dict[str, Any]]]:
        return {k: [x.model_dump(mode="json") for x in v] for k, v in value.items()}

    @field_serializer("timing_by_model")
    def _s_tim(self, value: Mapping[str, ModelTimingSummary]) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @field_serializer("impurity_importance_by_model")
    def _s_imp(
        self, value: Mapping[str, tuple[FeatureImportanceReport, ...]]
    ) -> dict[str, list[dict[str, Any]]]:
        return {k: [x.model_dump(mode="json") for x in v] for k, v in value.items()}

    @field_serializer("validation_permutation_importance_by_model")
    def _s_pimp(
        self, value: Mapping[str, tuple[FeatureImportanceReport, ...]]
    ) -> dict[str, list[dict[str, Any]]]:
        return {k: [x.model_dump(mode="json") for x in v] for k, v in value.items()}

    @field_serializer("advanced_beats_benchmark_by_model")
    def _s_beat(self, value: Mapping[str, bool]) -> dict[str, bool]:
        return dict(value)

    @field_validator("holdout_touched", mode="before")
    @classmethod
    def _v_ht(cls, value: object) -> bool:
        if value is not False:
            raise ForecastValidationError(
                "AdvancedComparisonReport must keep holdout_touched=False."
            )
        return False

    @model_validator(mode="after")
    def _v_freeze_maps(self) -> AdvancedComparisonReport:
        object.__setattr__(
            self,
            "selection_results_by_model",
            MappingProxyType(dict(self.selection_results_by_model)),
        )
        object.__setattr__(self, "timing_by_model", MappingProxyType(dict(self.timing_by_model)))
        object.__setattr__(
            self,
            "impurity_importance_by_model",
            MappingProxyType(dict(self.impurity_importance_by_model)),
        )
        object.__setattr__(
            self,
            "validation_permutation_importance_by_model",
            MappingProxyType(dict(self.validation_permutation_importance_by_model)),
        )
        object.__setattr__(
            self,
            "advanced_beats_benchmark_by_model",
            MappingProxyType(dict(self.advanced_beats_benchmark_by_model)),
        )
        return self


def _assess_consistent_improvement(
    fold_evals: Sequence[FoldForecastEvaluation],
    bench_fold_evals: Sequence[FoldForecastEvaluation],
    pooled_m: ForecastMetricsSummary,
    bench_pooled: ForecastMetricsSummary,
    *,
    metric: HyperparameterMetric | None = None,
) -> bool:
    if not fold_evals or len(fold_evals) != len(bench_fold_evals):
        return False
    chosen = metric
    if chosen is None:
        if pooled_m.log_loss is not None:
            chosen = HyperparameterMetric.LOG_LOSS
        elif pooled_m.qlike is not None:
            chosen = HyperparameterMetric.QLIKE
        else:
            chosen = HyperparameterMetric.RMSE
    higher_is_better = chosen == HyperparameterMetric.OOS_R2_VS_ZERO
    try:
        p_mod = extract_selection_metric_value(pooled_m, chosen)
        p_bnc = extract_selection_metric_value(bench_pooled, chosen)
    except ForecastEvaluationError:
        return False
    pooled_better = (p_mod > p_bnc + 1e-12) if higher_is_better else (p_mod < p_bnc - 1e-12)
    if not pooled_better:
        return False
    wins = 0
    for fe, bfe in zip(fold_evals, bench_fold_evals, strict=True):
        try:
            fm = extract_selection_metric_value(fe.metrics, chosen)
            fb = extract_selection_metric_value(bfe.metrics, chosen)
        except ForecastEvaluationError:
            continue
        if (fm > fb + 1e-12) if higher_is_better else (fm < fb - 1e-12):
            wins += 1
    # Require majority AND at least 60% of folds beating benchmark strictly
    return float(wins) / float(len(fold_evals)) >= 0.6


def run_advanced_model_benchmark_comparison(
    dataset: ForecastDataset,
    *,
    evaluation_id: str,
    walk_forward_config: WalkForwardConfig,
    model_configs: Sequence[ForecastModelConfig],
    benchmark_model_id: str,
    search_grids_by_model_id: Mapping[str, HyperparameterSearchGrid] | None = None,
    in_fold_hmm_config: HMMRegimeConfig | None = None,
    regime_feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    compute_feature_importance: bool = True,
    importance_repeats: int = 6,
    is_synthetic_data: bool = True,
) -> AdvancedComparisonReport:
    """Execute nested inner-tuned purged walk-forward comparison across baselines & advanced ML."""
    if not model_configs:
        raise ForecastEvaluationError("model_configs cannot be empty.")
    cfg_ids = [c.model_id for c in model_configs]
    if len(set(cfg_ids)) != len(cfg_ids):
        raise ForecastEvaluationError("Duplicate model_id in model_configs.")
    if benchmark_model_id not in cfg_ids:
        raise ForecastEvaluationError(
            f"benchmark_model_id '{benchmark_model_id}' must be present in model_configs."
        )

    for cfg in model_configs:
        if (
            cfg.target_spec.target_id != dataset.target_spec.target_id
            or cfg.target_spec.version != dataset.target_spec.version
        ):
            raise ForecastValidationError(
                f"Model '{cfg.model_id}' target mismatches dataset target_spec."
            )

    grids = dict(search_grids_by_model_id or {})
    for mid, grid in grids.items():
        if mid not in cfg_ids:
            raise ForecastValidationError(f"search_grids key '{mid}' missing from model_configs.")
        match_cfg = next(c for c in model_configs if c.model_id == mid)
        if grid.base_config.model_family != match_cfg.model_family:
            raise ForecastValidationError(
                f"Search grid for '{mid}' model_family mismatches base config."
            )

    eligible_samples: list[AlignedTrainingSample] = []
    sample_by_id: dict[str, AlignedTrainingSample] = {}
    temporal_obs: list[TemporalObservation] = []
    for s in dataset.samples:
        tgt = s.target_observation
        if tgt.status != TargetObservationStatus.VALID or tgt.label_available_at_utc is None:
            continue
        if not all(
            s.feature_vector.get(fid).status == FeatureObservationStatus.VALID
            for fid in dataset.feature_ids
        ):
            continue
        eligible_samples.append(s)
        sample_by_id[s.sample_id] = s
        temporal_obs.append(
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

    if not temporal_obs:
        raise ForecastEvaluationError("Zero eligible valid samples for walk-forward evaluation.")

    schedule = generate_walk_forward_folds(observations=temporal_obs, config=walk_forward_config)
    if not schedule.folds:
        raise ForecastEvaluationError("WalkForwardConfig generated zero usable folds.")

    uses_regime_cond = any(
        c.regime_conditioning_mode != RegimeConditioningMode.NONE for c in model_configs
    )

    fold_evals: dict[str, list[FoldForecastEvaluation]] = {mid: [] for mid in cfg_ids}
    pooled_outputs: dict[str, list[ForecastOutput]] = {mid: [] for mid in cfg_ids}
    sel_results: dict[str, list[FoldModelSelectionResult]] = {mid: [] for mid in cfg_ids}
    imp_reports: dict[str, list[FeatureImportanceReport]] = {mid: [] for mid in cfg_ids}
    perm_reports: dict[str, list[FeatureImportanceReport]] = {mid: [] for mid in cfg_ids}
    fit_secs: dict[str, float] = dict.fromkeys(cfg_ids, 0.0)
    pred_secs: dict[str, float] = dict.fromkeys(cfg_ids, 0.0)
    oos_counts: dict[str, int] = dict.fromkeys(cfg_ids, 0)
    pooled_targets: list[TargetObservation] = []
    pooled_regimes: list[RegimeInferenceResult] = []
    train_target_means: list[float] = []

    for fold in schedule.folds:
        valid_train: list[AlignedTrainingSample] = []
        for sid in fold.train_sample_ids:
            samp = sample_by_id[sid]
            lbl_ts = samp.target_observation.label_available_at_utc
            if lbl_ts is not None and lbl_ts <= fold.boundary.train_end_utc:
                valid_train.append(samp)
        train_samples = tuple(valid_train)
        test_samples = tuple(sample_by_id[sid] for sid in fold.test_sample_ids)
        if not train_samples or not test_samples:
            continue

        cutoff_ts = fold.boundary.train_end_utc
        train_fvs = [s.feature_vector for s in train_samples]
        test_fvs = [s.feature_vector for s in test_samples]
        test_tgts = [s.target_observation for s in test_samples]
        pooled_targets.extend(test_tgts)
        train_target_means.extend(
            float(s.target_observation.value)
            for s in train_samples
            if s.target_observation.value is not None
        )

        fold_train_samples = train_samples
        fold_test_regs: Sequence[RegimeInferenceResult | None] | None = None
        if (
            in_fold_hmm_config is not None
            and len(train_fvs) >= in_fold_hmm_config.min_samples_required
        ):
            last_tr_ts = train_fvs[-1].prediction_timestamp_utc
            first_te_ts = test_fvs[0].prediction_timestamp_utc
            burn_fvs = [
                s.feature_vector
                for s in eligible_samples
                if last_tr_ts < s.feature_vector.prediction_timestamp_utc < first_te_ts
            ]
            hmm_art = fit_hmm_regime_model(
                train_fvs,
                feature_ids=regime_feature_ids,
                config=in_fold_hmm_config,
                training_start_utc=train_fvs[0].prediction_timestamp_utc,
                training_end_utc=last_tr_ts,
            )
            tr_reg_ser = infer_hmm_series(
                hmm_art, train_fvs, enforce_causal_training_boundary=False
            )
            te_reg_ser = infer_hmm_series(
                hmm_art,
                test_fvs,
                burn_in_vectors=burn_fvs,
                enforce_causal_training_boundary=True,
            )
            fold_train_samples = tuple(
                s.model_copy(update={"regime_result": tr_reg_ser.results[i]})
                for i, s in enumerate(train_samples)
            )
            fold_test_regs = te_reg_ser.results
            pooled_regimes.extend(te_reg_ser.results)
        elif uses_regime_cond or any(s.regime_result is not None for s in test_samples):
            fold_test_regs = [s.regime_result for s in test_samples]
            eval_test_regs_init = (
                [r for r in fold_test_regs if r is not None]
                if all(r is not None for r in fold_test_regs)
                else None
            )
            if eval_test_regs_init is not None:
                pooled_regimes.extend(eval_test_regs_init)

        last_tr_ts = train_fvs[-1].prediction_timestamp_utc
        first_te_ts = test_fvs[0].prediction_timestamp_utc
        burn_ewma = [
            s.feature_vector
            for s in eligible_samples
            if last_tr_ts < s.feature_vector.prediction_timestamp_utc < first_te_ts
        ]

        fold_series_by_id: dict[str, ForecastSeries] = {}
        fold_artifacts: dict[str, FittedForecastArtifact] = {}

        # Strictly internal validation tail slice for permutation importance (never outer test!)
        val_perm_train: Sequence[AlignedTrainingSample] | None = None
        val_perm_eval: Sequence[AlignedTrainingSample] | None = None
        if compute_feature_importance and len(train_samples) >= 36:
            split_k = max(20, round(len(train_samples) * 0.72))
            first_v_ts = train_samples[split_k].target_observation.issue_timestamp_utc
            purged_tr_sub = [
                s
                for s in train_samples[:split_k]
                if s.target_observation.label_available_at_utc is not None
                and s.target_observation.label_available_at_utc <= first_v_ts
            ]
            if len(purged_tr_sub) >= 12 and (len(train_samples) - split_k) >= 6:
                val_perm_train = tuple(purged_tr_sub)
                val_perm_eval = train_samples[split_k:]

        for cfg in model_configs:
            mid = cfg.model_id
            chosen_cfg = cfg
            if mid in grids:
                sel_res = select_hyperparameters_within_training_fold(
                    fold_train_samples,
                    fold_index=fold.boundary.fold_index,
                    train_start_utc=fold.boundary.train_start_utc,
                    train_cutoff_utc=cutoff_ts,
                    grid=grids[mid],
                    embargo=walk_forward_config.embargo,
                    pre_eval_purge_gap_seconds=walk_forward_config.pre_eval_purge_gap_seconds,
                    in_fold_hmm_config=in_fold_hmm_config,
                    regime_feature_ids=regime_feature_ids,
                )
                sel_results[mid].append(sel_res)
                chosen_cfg = sel_res.selected_config

            tr_in = (
                fold_train_samples
                if chosen_cfg.regime_conditioning_mode != RegimeConditioningMode.NONE
                else train_samples
            )
            fit_cutoff_ts = max(
                (
                    s.target_observation.label_available_at_utc
                    or s.feature_vector.prediction_timestamp_utc
                )
                for s in tr_in
            )
            t0_fit = time.perf_counter()
            art = fit_forecast_model(tr_in, config=chosen_cfg, training_cutoff_utc=fit_cutoff_ts)
            fit_secs[mid] += max(0.0, time.perf_counter() - t0_fit)

            t0_pred = time.perf_counter()
            ser = predict_forecast_series(
                art,
                test_fvs,
                regime_results=(
                    fold_test_regs
                    if chosen_cfg.regime_conditioning_mode != RegimeConditioningMode.NONE
                    else None
                ),
                ewma_burn_in_vectors=burn_ewma,
                enforce_causal_training_boundary=True,
            )
            pred_secs[mid] += max(0.0, time.perf_counter() - t0_pred)
            oos_counts[mid] += len(ser.outputs)

            fold_artifacts[mid] = art
            fold_series_by_id[mid] = ser
            pooled_outputs[mid].extend(ser.outputs)

            if chosen_cfg.model_family in _TREE_FAMILIES:
                imp_reports[mid].append(
                    compute_training_impurity_importance(art, fold_index=fold.boundary.fold_index)
                )

            if (
                compute_feature_importance
                and val_perm_train is not None
                and val_perm_eval is not None
                and chosen_cfg.model_family
                not in (
                    ForecastModelFamily.NAIVE_ZERO,
                    ForecastModelFamily.NAIVE_HISTORICAL_MEAN,
                    ForecastModelFamily.NAIVE_HISTORICAL_MEDIAN,
                    ForecastModelFamily.CLASSIFICATION_BASE_RATE,
                )
                and chosen_cfg.regime_conditioning_mode == RegimeConditioningMode.NONE
            ):
                eff_min = min(chosen_cfg.min_training_samples, len(val_perm_train))
                sub_cfg = (
                    chosen_cfg.model_copy(update={"min_training_samples": eff_min})
                    if eff_min < chosen_cfg.min_training_samples
                    else chosen_cfg
                )
                val_cut = max(
                    (
                        s.target_observation.label_available_at_utc
                        or s.target_observation.issue_timestamp_utc
                    )
                    for s in val_perm_train
                )
                cls_diverse = True
                if sub_cfg.target_spec.unit.value == "BINARY_CLASS":
                    y_vals = {s.target_observation.value for s in val_perm_train}
                    cls_diverse = y_vals == {0.0, 1.0}
                if (
                    val_perm_eval[0].feature_vector.prediction_timestamp_utc > val_cut
                    and cls_diverse
                ):
                    val_art = fit_forecast_model(
                        val_perm_train,
                        config=sub_cfg,
                        training_cutoff_utc=val_cut,
                    )
                    perm_reports[mid].append(
                        compute_permutation_feature_importance(
                            val_art,
                            val_perm_eval,
                            evaluation_partition_role="VALIDATION",
                            metric=grids[mid].selection_metric if mid in grids else None,
                            n_repeats=importance_repeats,
                            random_seed=chosen_cfg.random_seed + fold.boundary.fold_index,
                            fold_index=fold.boundary.fold_index,
                        )
                    )

        bench_ser = fold_series_by_id[benchmark_model_id]
        eval_test_regs: Sequence[RegimeInferenceResult] | None = (
            [r for r in fold_test_regs if r is not None]
            if fold_test_regs is not None and all(r is not None for r in fold_test_regs)
            else None
        )
        for cfg in model_configs:
            m_ser = fold_series_by_id[cfg.model_id]
            tr_mean = fold_artifacts[cfg.model_id].metadata.training_diagnostics.get(
                "train_target_mean"
            )
            metrics = evaluate_forecast_outputs(
                m_ser.outputs,
                test_tgts,
                benchmark_outputs=bench_ser.outputs if cfg.model_id != benchmark_model_id else None,
                train_target_mean=tr_mean,
                regime_results=eval_test_regs,
            )
            fold_evals[cfg.model_id].append(
                FoldForecastEvaluation(
                    fold_index=fold.boundary.fold_index,
                    model_id=cfg.model_id,
                    model_family=cfg.model_family,
                    train_start_utc=fold.boundary.train_start_utc,
                    train_cutoff_utc=cutoff_ts,
                    test_start_utc=fold.boundary.test_start_utc,
                    test_end_utc=fold.boundary.test_end_utc,
                    train_sample_count=len(train_samples),
                    purged_train_count=len(fold.purged_train_sample_ids),
                    embargoed_count=len(fold.embargoed_sample_ids),
                    test_sample_count=len(test_samples),
                    artifact_id=fold_artifacts[cfg.model_id].metadata.artifact_id,
                    metrics=metrics,
                    predictions_series=m_ser,
                )
            )

    if not pooled_targets:
        raise ForecastEvaluationError("Zero valid fold evaluations completed.")

    bench_pooled = pooled_outputs[benchmark_model_id]
    pooled_metrics: dict[str, ForecastMetricsSummary] = {}
    pooled_r2_rel: dict[str, float | None] = {}
    overall_tr_mean = (
        float(sum(train_target_means) / len(train_target_means)) if train_target_means else None
    )

    for cfg in model_configs:
        mid = cfg.model_id
        ms = evaluate_forecast_outputs(
            pooled_outputs[mid],
            pooled_targets,
            benchmark_outputs=bench_pooled if mid != benchmark_model_id else None,
            train_target_mean=overall_tr_mean,
            regime_results=(
                pooled_regimes
                if (pooled_regimes and len(pooled_regimes) == len(pooled_targets))
                else None
            ),
        )
        pooled_metrics[mid] = ms
        pooled_r2_rel[mid] = ms.oos_r2_vs_benchmark

    eval_chk = compute_forecast_sha256(
        {
            "eval_id": evaluation_id,
            "bench": benchmark_model_id,
            "models": {mid: [fe.artifact_id for fe in fold_evals[mid]] for mid in sorted(cfg_ids)},
        }
    )
    comp = BenchmarkComparisonResult(
        evaluation_id=evaluation_id,
        canonical_instrument_id=dataset.canonical_instrument_id,
        target_id=dataset.target_spec.target_id,
        target_version=dataset.target_spec.version,
        benchmark_model_id=benchmark_model_id,
        status=ForecastEvaluationStatus.COMPLETE,
        fold_evaluations_by_model={k: tuple(v) for k, v in fold_evals.items()},
        pooled_metrics_by_model=pooled_metrics,
        pooled_oos_r2_vs_benchmark_by_model=pooled_r2_rel,
        holdout_touched=False,
        is_synthetic_data=is_synthetic_data,
        evaluation_checksum_sha256=eval_chk,
    )

    timings = {
        cfg.model_id: ModelTimingSummary(
            model_id=cfg.model_id,
            model_family=cfg.model_family,
            total_fit_seconds=fit_secs[cfg.model_id],
            total_predict_seconds=pred_secs[cfg.model_id],
            folds_evaluated=len(fold_evals[cfg.model_id]),
            total_oos_predictions=oos_counts[cfg.model_id],
        )
        for cfg in model_configs
    }
    bench_folds = fold_evals[benchmark_model_id]
    bench_pm = pooled_metrics[benchmark_model_id]
    beats_map = {
        cfg.model_id: (
            False
            if cfg.model_id == benchmark_model_id
            else _assess_consistent_improvement(
                fold_evals[cfg.model_id],
                bench_folds,
                pooled_metrics[cfg.model_id],
                bench_pm,
                metric=grids[cfg.model_id].selection_metric if cfg.model_id in grids else None,
            )
        )
        for cfg in model_configs
    }

    rep_chk = compute_forecast_sha256(
        {
            "comp_chk": eval_chk,
            "beats": beats_map,
            "sel": {k: [s.selection_sha256 for s in v] for k, v in sorted(sel_results.items())},
        }
    )
    return AdvancedComparisonReport(
        comparison=comp,
        selection_results_by_model={k: tuple(v) for k, v in sel_results.items()},
        timing_by_model=timings,
        impurity_importance_by_model={k: tuple(v) for k, v in imp_reports.items()},
        validation_permutation_importance_by_model={k: tuple(v) for k, v in perm_reports.items()},
        advanced_beats_benchmark_by_model=beats_map,
        holdout_touched=False,
        report_checksum_sha256=rep_chk,
    )

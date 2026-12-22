"""Multi-horizon/confidence evaluation, walk-forward risk OOS & model comparison."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from backtesting.analytics.enums import MetricAvailabilityStatus
from backtesting.analytics.models import MetricValue
from backtesting.events.causal_view import CausalDataView
from backtesting.risk_validation._common import (
    MAX_CONFIDENCE_LEVELS,
    MAX_MODEL_COMPARISONS,
    MAX_RISK_FOLDS,
    isolated_risk_backtest_decimal_context,
    validate_risk_confidence,
)
from backtesting.risk_validation.alignment import align_forecasts_and_realized_losses
from backtesting.risk_validation.enums import (
    BaselTrafficLightZone,
    CalibrationVerdict,
    OverlappingHorizonPolicy,
    RiskAlignmentFailurePolicy,
    RiskBacktestWarningCode,
)
from backtesting.risk_validation.es_tests import evaluate_es_calibration
from backtesting.risk_validation.exceptions import (
    RiskAlignmentError,
    RiskBacktestResourceLimitError,
    RiskBacktestValidationError,
)
from backtesting.risk_validation.models import (
    AlignedRiskSeries,
    ESCalibrationResult,
    FoldRiskValidationResult,
    ModelComparisonResult,
    ModelComparisonRow,
    RealizedLossRecord,
    RiskForecastRecord,
    RiskObservationPair,
    VaRBacktestResult,
    WalkForwardRiskEvaluationResult,
)
from backtesting.risk_validation.var_tests import evaluate_var_backtest
from backtesting.validation.enums import MultipleTestingDependenceMode
from backtesting.validation.models import FoldBoundary, WalkForwardSchedule
from backtesting.validation.statistics import compute_benjamini_hochberg_fdr
from core.models.risk import RiskHorizon

__all__ = [
    "compare_risk_models",
    "evaluate_multi_confidence_horizon_risk",
    "evaluate_walk_forward_risk_validation",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_DEFAULT_SIG = Decimal("0.05")
_DEFAULT_RESAMPLES = 1_000
_DEFAULT_SEED = 109_001


def _computed(name: str, val: Decimal, *, unit: str, formula: str) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=val,
        status=MetricAvailabilityStatus.COMPUTED,
        reason=None,
        unit=unit,
        formula=formula,
    )


def _undefined(
    name: str,
    status: MetricAvailabilityStatus,
    reason: str,
    *,
    unit: str,
    formula: str,
) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=None,
        status=status,
        reason=reason,
        unit=unit,
        formula=formula,
    )


def evaluate_multi_confidence_horizon_risk(
    *,
    forecasts: Sequence[RiskForecastRecord],
    outcomes: Sequence[RealizedLossRecord],
    overlapping_policy: OverlappingHorizonPolicy = (
        OverlappingHorizonPolicy.ALLOW_WITH_DEPENDENCE_WARNING
    ),
    failure_policy: RiskAlignmentFailurePolicy = RiskAlignmentFailurePolicy.FAIL_STRICT,
    causal_view: CausalDataView | None = None,
    allow_stale_or_indicative: bool = False,
    significance_level: Decimal = _DEFAULT_SIG,
    rolling_window_size: int = 60,
    min_exceedances: int = 3,
    bootstrap_resamples: int = _DEFAULT_RESAMPLES,
    seed: int = _DEFAULT_SEED,
    thin_overlapping_for_inference: bool = True,
) -> tuple[tuple[AlignedRiskSeries, VaRBacktestResult, ESCalibrationResult], ...]:
    """Evaluate forecasts partitioned deterministically by `(model_id, confidence, horizon)`."""
    if isinstance(forecasts, (str, bytes)) or not isinstance(forecasts, Sequence):
        raise RiskBacktestValidationError("forecasts must be a sequence of RiskForecastRecord.")
    if not forecasts:
        raise RiskBacktestValidationError("forecasts cannot be empty.")

    groups: dict[tuple[str, Decimal, RiskHorizon], list[RiskForecastRecord]] = {}
    for fc in forecasts:
        if not isinstance(fc, RiskForecastRecord):
            raise RiskBacktestValidationError("All items in forecasts must be RiskForecastRecord.")
        key = (fc.model_id, fc.confidence_level, fc.horizon)
        groups.setdefault(key, []).append(fc)

    if len(groups) > MAX_CONFIDENCE_LEVELS * MAX_MODEL_COMPARISONS:
        raise RiskBacktestResourceLimitError(
            "Too many (model, confidence_level, horizon) evaluation slices."
        )

    ordered_keys = sorted(
        groups.keys(),
        key=lambda k: (k[0], k[1], k[2].day_count.value, k[2].value),
    )
    results: list[tuple[AlignedRiskSeries, VaRBacktestResult, ESCalibrationResult]] = []
    for idx, key in enumerate(ordered_keys):
        aligned = align_forecasts_and_realized_losses(
            forecasts=groups[key],
            outcomes=outcomes,
            overlapping_policy=overlapping_policy,
            failure_policy=failure_policy,
            causal_view=causal_view,
            allow_stale_or_indicative=allow_stale_or_indicative,
        )
        var_res = evaluate_var_backtest(
            aligned_series=aligned,
            significance_level=significance_level,
            rolling_window_size=rolling_window_size,
            thin_overlapping_for_inference=thin_overlapping_for_inference,
        )
        es_res = evaluate_es_calibration(
            aligned_series=aligned,
            min_exceedances=min_exceedances,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed + idx * 1_000,
            significance_level=significance_level,
            thin_overlapping_for_inference=thin_overlapping_for_inference,
        )
        results.append((aligned, var_res, es_res))
    return tuple(results)


def evaluate_walk_forward_risk_validation(
    *,
    aligned_series: AlignedRiskSeries,
    folds: WalkForwardSchedule | Sequence[FoldBoundary],
    significance_level: Decimal = _DEFAULT_SIG,
    min_exceedances: int = 3,
    bootstrap_resamples: int = _DEFAULT_RESAMPLES,
    seed: int = _DEFAULT_SEED,
    dependence_mode: MultipleTestingDependenceMode = (
        MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE
    ),
) -> WalkForwardRiskEvaluationResult:
    """Evaluate VaR & ES strictly out-of-sample across Phase 10.8 walk-forward folds.

    Assigns observations solely to each fold's OOS test window `[test_start_utc, test_end_utc)`
    satisfying `outcome_available_at_utc <= test_end_utc`, pools deduplicated unique
    non-overlapping pairs across folds (never averaging p-values naively), and applies
    Benjamini-Hochberg/Yekutieli FDR across fold test hypotheses.
    """
    if not isinstance(aligned_series, AlignedRiskSeries):
        raise RiskBacktestValidationError("aligned_series must be AlignedRiskSeries.")
    sig = validate_risk_confidence(significance_level, "significance_level")

    if isinstance(folds, WalkForwardSchedule):
        boundaries = tuple(pf.boundary for pf in folds.folds)
    else:
        boundaries = tuple(folds)

    if not boundaries:
        raise RiskBacktestValidationError("At least one FoldBoundary is required.")
    if len(boundaries) > MAX_RISK_FOLDS:
        raise RiskBacktestResourceLimitError(
            f"Fold count ({len(boundaries)}) exceeds maximum ({MAX_RISK_FOLDS})."
        )

    fold_results: list[FoldRiskValidationResult] = []
    fold_pvals: list[tuple[str, Decimal]] = []
    seen_fold_ids: set[str] = set()
    unique_by_fc_id: dict[str, RiskObservationPair] = {}
    excluded_overlap = 0
    seen_test_windows: list[tuple[datetime, datetime]] = []

    for b_idx, bound in enumerate(boundaries):
        if not isinstance(bound, FoldBoundary):
            raise RiskBacktestValidationError("All folds must be FoldBoundary instances.")
        if bound.fold_id in seen_fold_ids:
            raise RiskAlignmentError(f"Duplicate fold_id '{bound.fold_id}' in walk-forward folds.")
        seen_fold_ids.add(bound.fold_id)
        # Strictly OOS observations whose entire target horizon and availability lie in test window
        fold_pairs = [
            p
            for p in aligned_series.retained_pairs
            if (
                p.forecast.target_start_utc >= bound.test_start_utc
                and p.forecast.target_end_utc <= bound.test_end_utc
                and p.outcome.outcome_available_at_utc <= bound.test_end_utc
            )
        ]
        if not fold_pairs:
            raise RiskAlignmentError(
                f"Zero aligned OOS observations fall inside fold '{bound.fold_id}' test window."
            )

        for prev_start, prev_end in seen_test_windows:
            if bound.test_start_utc < prev_end and prev_start < bound.test_end_utc:
                excluded_overlap += 1
        seen_test_windows.append((bound.test_start_utc, bound.test_end_utc))

        fold_overlap_count = 0
        fold_max_end: datetime | None = None
        for pair in fold_pairs:
            if fold_max_end is not None and pair.forecast.target_start_utc < fold_max_end:
                fold_overlap_count += 1
            fold_max_end = (
                pair.forecast.target_end_utc
                if fold_max_end is None
                else max(fold_max_end, pair.forecast.target_end_utc)
            )

        fold_series = AlignedRiskSeries(
            model_id=aligned_series.model_id,
            methodology=aligned_series.methodology,
            currency=aligned_series.currency,
            confidence_level=aligned_series.confidence_level,
            horizon=aligned_series.horizon,
            horizon_pnl_basis=aligned_series.horizon_pnl_basis,
            overlapping_policy=aligned_series.overlapping_policy,
            has_overlapping_horizons=fold_overlap_count > 0,
            overlap_pair_count=fold_overlap_count,
            retained_pairs=tuple(fold_pairs),
            excluded_records=(),
            warnings=(),
            series_sha256=aligned_series.series_sha256,
        )
        f_var = evaluate_var_backtest(
            aligned_series=fold_series,
            significance_level=sig,
            rolling_window_size=max(2, min(20, len(fold_pairs))),
            thin_overlapping_for_inference=True,
        )
        f_es = evaluate_es_calibration(
            aligned_series=fold_series,
            min_exceedances=min_exceedances,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed + b_idx * 500,
            significance_level=sig,
            thin_overlapping_for_inference=True,
        )
        active_p = f_var.conditional_coverage.active_p_value
        if active_p is not None:
            fold_pvals.append((bound.fold_id, active_p))
        else:
            fold_pvals.append((bound.fold_id, _ONE))

        fold_results.append(
            FoldRiskValidationResult(
                fold_index=bound.fold_index,
                fold_id=bound.fold_id,
                test_start_utc=bound.test_start_utc,
                test_end_utc=bound.test_end_utc,
                sample_count=f_var.non_overlapping_sample_count,
                breach_count=f_var.breach_count,
                empirical_breach_rate=f_var.kupiec.empirical_breach_rate,
                kupiec_pvalue=f_var.kupiec.p_value.value,
                cc_pvalue=f_var.conditional_coverage.active_p_value,
                es_z2_statistic=f_es.acerbi_szekely_z2.z2_statistic.value,
                var_verdict=f_var.verdict,
                es_verdict=f_es.verdict,
            )
        )
        for pair in fold_pairs:
            unique_by_fc_id.setdefault(pair.forecast.forecast_id, pair)

    # Sort deduplicated OOS pairs chronologically and thin overlapping windows
    dedup_pairs = sorted(
        unique_by_fc_id.values(),
        key=lambda p: (
            p.forecast.target_start_utc,
            p.forecast.target_end_utc,
            p.forecast.forecast_id,
        ),
    )
    pooled_non_overlapping: list[RiskObservationPair] = []
    last_end: datetime | None = None
    thinned_count = 0
    for pair in dedup_pairs:
        if last_end is not None and pair.forecast.target_start_utc < last_end:
            thinned_count += 1
            continue
        pooled_non_overlapping.append(pair)
        last_end = (
            max(last_end, pair.forecast.target_end_utc)
            if last_end
            else pair.forecast.target_end_utc
        )

    pooled_series = AlignedRiskSeries(
        model_id=aligned_series.model_id,
        methodology=aligned_series.methodology,
        currency=aligned_series.currency,
        confidence_level=aligned_series.confidence_level,
        horizon=aligned_series.horizon,
        horizon_pnl_basis=aligned_series.horizon_pnl_basis,
        overlapping_policy=OverlappingHorizonPolicy.DEDUPLICATE_NON_OVERLAPPING,
        has_overlapping_horizons=False,
        overlap_pair_count=0,
        retained_pairs=tuple(pooled_non_overlapping),
        excluded_records=(),
        warnings=(),
        series_sha256=aligned_series.series_sha256,
    )
    pooled_var = evaluate_var_backtest(
        aligned_series=pooled_series,
        significance_level=sig,
        rolling_window_size=max(2, min(60, len(pooled_non_overlapping))),
        thin_overlapping_for_inference=False,
    )
    pooled_es = evaluate_es_calibration(
        aligned_series=pooled_series,
        min_exceedances=min_exceedances,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed + 99_000,
        significance_level=sig,
        thin_overlapping_for_inference=False,
    )

    fdr = compute_benjamini_hochberg_fdr(
        p_values=fold_pvals,
        alpha=sig,
        dependence_mode=dependence_mode,
    )
    raw_rejected = sum(1 for _, pv in fold_pvals if pv < sig)
    warnings: list[RiskBacktestWarningCode] = list(pooled_var.warnings)
    warnings.append(RiskBacktestWarningCode.MULTIPLE_TESTING_PENALTY_APPLIED)
    if thinned_count > 0:
        warnings.append(RiskBacktestWarningCode.OVERLAPPING_HORIZON_DEPENDENCE)

    return WalkForwardRiskEvaluationResult(
        model_id=aligned_series.model_id,
        methodology=aligned_series.methodology,
        currency=aligned_series.currency,
        confidence_level=aligned_series.confidence_level,
        horizon=aligned_series.horizon,
        fold_results=tuple(fold_results),
        pooled_unique_sample_count=len(pooled_non_overlapping),
        pooled_unique_var_result=pooled_var,
        pooled_unique_es_result=pooled_es,
        fold_cc_fdr_summary=fdr,
        folds_rejected_raw=raw_rejected,
        folds_rejected_fdr=fdr.rejected_count,
        excluded_overlap_observations=thinned_count + excluded_overlap,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def compare_risk_models(
    *,
    aligned_models: Sequence[AlignedRiskSeries],
    significance_level: Decimal = _DEFAULT_SIG,
    min_exceedances: int = 3,
    bootstrap_resamples: int = _DEFAULT_RESAMPLES,
    seed: int = _DEFAULT_SEED,
    dependence_mode: MultipleTestingDependenceMode = (
        MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE
    ),
) -> ModelComparisonResult:
    """Compare competing VaR/ES methodologies fairly on an identical realized-loss calendar."""
    if isinstance(aligned_models, (str, bytes)) or not isinstance(aligned_models, Sequence):
        raise RiskBacktestValidationError("aligned_models must be a sequence of AlignedRiskSeries.")
    if len(aligned_models) < 2:
        raise RiskBacktestValidationError(
            "compare_risk_models requires at least 2 competing AlignedRiskSeries."
        )
    if len(aligned_models) > MAX_MODEL_COMPARISONS:
        raise RiskBacktestResourceLimitError(
            f"Candidate models ({len(aligned_models)}) exceeds max ({MAX_MODEL_COMPARISONS})."
        )
    sig = validate_risk_confidence(significance_level, "significance_level")

    ref = aligned_models[0]
    if not isinstance(ref, AlignedRiskSeries):
        raise RiskBacktestValidationError("All items in aligned_models must be AlignedRiskSeries.")
    ref_windows = [
        (p.outcome.target_start_utc, p.outcome.target_end_utc, p.outcome.realized_loss)
        for p in ref.retained_pairs
    ]
    seen_model_ids: set[str] = set()
    for series in aligned_models:
        if not isinstance(series, AlignedRiskSeries):
            raise RiskBacktestValidationError("All aligned_models must be AlignedRiskSeries.")
        if series.model_id in seen_model_ids:
            raise RiskAlignmentError(f"Duplicate model_id '{series.model_id}' in comparison.")
        seen_model_ids.add(series.model_id)
        if series.currency != ref.currency:
            raise RiskAlignmentError(
                f"Model '{series.model_id}' currency {series.currency} != {ref.currency}."
            )
        if series.confidence_level != ref.confidence_level:
            raise RiskAlignmentError(
                f"Model '{series.model_id}' confidence {series.confidence_level} != "
                f"{ref.confidence_level}."
            )
        if series.horizon != ref.horizon:
            raise RiskAlignmentError(
                f"Model '{series.model_id}' horizon conflicts with reference model."
            )
        if series.horizon_pnl_basis != ref.horizon_pnl_basis:
            raise RiskAlignmentError(
                f"Model '{series.model_id}' loss basis {series.horizon_pnl_basis.value} != "
                f"{ref.horizon_pnl_basis.value}."
            )
        win_sig = [
            (p.outcome.target_start_utc, p.outcome.target_end_utc, p.outcome.realized_loss)
            for p in series.retained_pairs
        ]
        if win_sig != ref_windows:
            raise RiskAlignmentError(
                f"Model '{series.model_id}' realized-loss calendar differs from '{ref.model_id}'; "
                "competing models must be evaluated on identical realized outcomes."
            )

    evals: list[tuple[AlignedRiskSeries, VaRBacktestResult, ESCalibrationResult]] = []
    fdr_inputs: list[tuple[str, Decimal]] = []
    for idx, series in enumerate(aligned_models):
        v_res = evaluate_var_backtest(
            aligned_series=series,
            significance_level=sig,
            rolling_window_size=max(2, min(60, len(series.retained_pairs))),
            thin_overlapping_for_inference=True,
        )
        e_res = evaluate_es_calibration(
            aligned_series=series,
            min_exceedances=min_exceedances,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed + idx * 1_000,
            significance_level=sig,
            thin_overlapping_for_inference=True,
        )
        evals.append((series, v_res, e_res))
        active_p = v_res.conditional_coverage.active_p_value
        fdr_inputs.append((series.model_id, active_p if active_p is not None else _ONE))

    fdr_summary = compute_benjamini_hochberg_fdr(
        p_values=fdr_inputs,
        alpha=sig,
        dependence_mode=dependence_mode,
    )
    adj_by_id = {r.hypothesis_id: r.adjusted_q_value for r in fdr_summary.results}

    raw_rows: list[ModelComparisonRow] = []
    agg_warnings: list[RiskBacktestWarningCode] = [
        RiskBacktestWarningCode.MULTIPLE_TESTING_PENALTY_APPLIED
    ]

    with isolated_risk_backtest_decimal_context():
        for series, v_res, e_res in evals:
            agg_warnings.extend(v_res.warnings)
            agg_warnings.extend(e_res.warnings)

            overcons_zero = v_res.breach_count == 0 and (
                v_res.verdict == CalibrationVerdict.MISCALIBRATED_OVERCONSERVATIVE
                or (
                    e_res.acerbi_szekely_z2.z2_statistic.value is not None
                    and e_res.acerbi_szekely_z2.z2_statistic.value > Decimal("0.5")
                    and v_res.kupiec.expected_breach_count >= Decimal("3")
                )
            )
            adj_p = adj_by_id.get(series.model_id)
            fdr_rejected = adj_p is not None and adj_p < sig
            es_rejected = (
                e_res.verdict == CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED
                or e_res.verdict == CalibrationVerdict.MISCALIBRATED_OVERCONSERVATIVE
            )
            is_cal = (
                v_res.verdict == CalibrationVerdict.CALIBRATED
                and not fdr_rejected
                and not es_rejected
                and v_res.traffic_light.zone != BaselTrafficLightZone.RED
                and not overcons_zero
            )
            # Excess capital ratio vs positive average tick/loss scale
            denom_val = abs(v_res.mean_realized_loss)
            cons_ratio = (
                _computed(
                    "conservatism_excess_ratio",
                    (v_res.mean_var_loss - v_res.mean_realized_loss) / denom_val,
                    unit="ratio",
                    formula="(mean_var - mean_loss) / |mean_loss|",
                )
                if denom_val > _ZERO
                else _undefined(
                    "conservatism_excess_ratio",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Mean realized loss is exactly zero.",
                    unit="ratio",
                    formula="(mean_var - mean_loss) / |mean_loss|",
                )
            )
            z2_val = e_res.acerbi_szekely_z2.z2_statistic.value
            es_penalty = abs(z2_val) if z2_val is not None else Decimal("1")
            coverage_penalty = abs(
                v_res.kupiec.empirical_breach_rate - v_res.kupiec.expected_breach_rate
            )
            cal_penalty = _ZERO if is_cal else Decimal("1000")
            # Lower composite_calibration_score is strictly better:
            # 1) calibrated models always rank ahead of uncalibrated or over-conservative models
            # 2) among calibrated models, strictly proper quantile tick loss dominates, breaking
            #    ties with |Z_2| ES error and |p_hat - p|
            score = cal_penalty + v_res.mean_quantile_tick_loss + es_penalty + coverage_penalty

            raw_rows.append(
                ModelComparisonRow(
                    rank=0,
                    model_id=series.model_id,
                    methodology=series.methodology,
                    confidence_level=series.confidence_level,
                    sample_count=v_res.non_overlapping_sample_count,
                    breach_count=v_res.breach_count,
                    empirical_breach_rate=v_res.kupiec.empirical_breach_rate,
                    expected_breach_rate=v_res.kupiec.expected_breach_rate,
                    mean_var_loss=v_res.mean_var_loss,
                    mean_es_loss=e_res.mean_es_loss,
                    mean_quantile_tick_loss=v_res.mean_quantile_tick_loss,
                    conservatism_excess_ratio=cons_ratio,
                    var_verdict=v_res.verdict,
                    es_verdict=e_res.verdict,
                    kupiec_pvalue=v_res.kupiec.p_value.value,
                    cc_pvalue=v_res.conditional_coverage.active_p_value,
                    fdr_adjusted_cc_pvalue=adj_p,
                    es_z2_statistic=z2_val,
                    traffic_light_zone=v_res.traffic_light.zone,
                    is_statistically_calibrated=is_cal,
                    is_overconservative_zero_breach=overcons_zero,
                    composite_calibration_score=score,
                )
            )

    sorted_rows = sorted(
        raw_rows,
        key=lambda r: (
            0 if r.is_statistically_calibrated else 1,
            1 if r.is_overconservative_zero_breach else 0,
            r.composite_calibration_score,
            r.mean_quantile_tick_loss,
            r.model_id,
        ),
    )
    ranked_rows = tuple(
        row.model_copy(update={"rank": idx + 1}) for idx, row in enumerate(sorted_rows)
    )
    top_calibrated = next((r.model_id for r in ranked_rows if r.is_statistically_calibrated), None)

    return ModelComparisonResult(
        currency=ref.currency,
        confidence_level=ref.confidence_level,
        horizon=ref.horizon,
        horizon_pnl_basis=ref.horizon_pnl_basis,
        aligned_observation_count=len(ref.retained_pairs),
        significance_level=sig,
        rows=ranked_rows,
        fdr_summary=fdr_summary,
        top_calibrated_model_id=top_calibrated,
        warnings=tuple(dict.fromkeys(agg_warnings)),
    )

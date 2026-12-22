"""Causal forecast-to-realized-loss alignment and Phase 8/9 result adapters."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from backtesting.events.causal_view import CausalDataView
from backtesting.risk_validation._common import (
    MAX_RISK_OBSERVATIONS,
    compute_risk_backtest_sha256,
    isolated_risk_backtest_decimal_context,
    validate_risk_bool,
    validate_risk_id,
)
from backtesting.risk_validation.enums import (
    OverlappingHorizonPolicy,
    RealizedLossBasis,
    RiskAlignmentFailurePolicy,
    RiskBacktestWarningCode,
    RiskExclusionReason,
)
from backtesting.risk_validation.exceptions import (
    RiskAlignmentError,
    RiskBacktestResourceLimitError,
    RiskBacktestValidationError,
)
from backtesting.risk_validation.models import (
    AlignedRiskSeries,
    ExcludedRiskObservation,
    RealizedLossRecord,
    RiskForecastRecord,
    RiskObservationPair,
)
from core.enums import DataQualityStatus
from core.models.portfolio_risk import PortfolioRiskRunResult
from core.models.risk import MonteCarloRiskResult, VarEsResult

__all__ = [
    "align_forecasts_and_realized_losses",
    "forecast_from_mc_result",
    "forecast_from_portfolio_risk_result",
    "forecast_from_var_es_result",
]

_ZERO = Decimal("0")


def forecast_from_var_es_result(
    *,
    result: VarEsResult,
    forecast_id: str,
    model_id: str,
    target_start_utc: datetime,
    target_end_utc: datetime,
    available_at_utc: datetime | None = None,
    predictive_std_dev: Decimal | None = None,
    horizon_pnl_basis: RealizedLossBasis = RealizedLossBasis.HYPOTHETICAL_CLEAN,
    source_artifact_id: str | None = None,
) -> RiskForecastRecord:
    """Adapt a Phase 8 `VarEsResult` cleanly into an auditable `RiskForecastRecord`."""
    if not isinstance(result, VarEsResult):
        raise RiskBacktestValidationError("result must be VarEsResult.")
    calc_ts = result.metadata.calculation.calculated_at
    avail_ts = available_at_utc if available_at_utc is not None else calc_ts
    return RiskForecastRecord(
        forecast_id=forecast_id,
        model_id=model_id,
        methodology=result.methodology,
        currency=result.currency,
        confidence_level=result.confidence_level,
        horizon=result.horizon,
        forecast_timestamp_utc=calc_ts,
        target_start_utc=target_start_utc,
        target_end_utc=target_end_utc,
        available_at_utc=avail_ts,
        var_loss=result.var_loss,
        expected_shortfall_loss=result.expected_shortfall_loss,
        baseline_portfolio_value=result.baseline_theoretical_value,
        predictive_std_dev=predictive_std_dev,
        horizon_pnl_basis=horizon_pnl_basis,
        source_artifact_id=source_artifact_id,
    )


def forecast_from_mc_result(
    *,
    result: MonteCarloRiskResult,
    confidence_level: Decimal,
    forecast_id: str,
    model_id: str,
    target_start_utc: datetime,
    target_end_utc: datetime,
    available_at_utc: datetime | None = None,
    horizon_pnl_basis: RealizedLossBasis = RealizedLossBasis.HYPOTHETICAL_CLEAN,
    source_artifact_id: str | None = None,
) -> RiskForecastRecord:
    """Adapt a Phase 8 `MonteCarloRiskResult` at a selected confidence level into a forecast."""
    if not isinstance(result, MonteCarloRiskResult):
        raise RiskBacktestValidationError("result must be MonteCarloRiskResult.")
    matched = [r for r in result.var_es_results if r.confidence_level == confidence_level]
    if not matched:
        raise RiskBacktestValidationError(
            f"MonteCarloRiskResult contains no slice for confidence_level={confidence_level}."
        )
    slice_res = matched[0]
    calc_ts = result.metadata.calculation.calculated_at
    avail_ts = available_at_utc if available_at_utc is not None else calc_ts
    std_proxy = result.pnl_std_dev if result.pnl_std_dev > _ZERO else None
    return RiskForecastRecord(
        forecast_id=forecast_id,
        model_id=model_id,
        methodology=result.methodology,
        currency=result.currency,
        confidence_level=slice_res.confidence_level,
        horizon=result.horizon,
        forecast_timestamp_utc=calc_ts,
        target_start_utc=target_start_utc,
        target_end_utc=target_end_utc,
        available_at_utc=avail_ts,
        var_loss=slice_res.var_loss,
        expected_shortfall_loss=slice_res.expected_shortfall_loss,
        baseline_portfolio_value=result.baseline_theoretical_value,
        predictive_std_dev=std_proxy,
        horizon_pnl_basis=horizon_pnl_basis,
        source_artifact_id=source_artifact_id,
    )


def forecast_from_portfolio_risk_result(
    *,
    result: PortfolioRiskRunResult,
    forecast_id: str,
    model_id: str,
    target_start_utc: datetime,
    target_end_utc: datetime,
    available_at_utc: datetime | None = None,
    predictive_std_dev: Decimal | None = None,
    horizon_pnl_basis: RealizedLossBasis = RealizedLossBasis.HYPOTHETICAL_CLEAN,
    source_artifact_id: str | None = None,
) -> RiskForecastRecord:
    """Adapt a Phase 9 `PortfolioRiskRunResult` cleanly into a `RiskForecastRecord`."""
    if not isinstance(result, PortfolioRiskRunResult):
        raise RiskBacktestValidationError("result must be PortfolioRiskRunResult.")
    summary = result.summary
    calc_ts = summary.metadata.calculation.calculated_at
    avail_ts = available_at_utc if available_at_utc is not None else calc_ts
    return RiskForecastRecord(
        forecast_id=forecast_id,
        model_id=model_id,
        methodology=summary.methodology,
        currency=summary.base_currency,
        confidence_level=summary.confidence_level,
        horizon=summary.horizon,
        forecast_timestamp_utc=calc_ts,
        target_start_utc=target_start_utc,
        target_end_utc=target_end_utc,
        available_at_utc=avail_ts,
        var_loss=summary.portfolio_var_loss,
        expected_shortfall_loss=summary.portfolio_es_loss,
        baseline_portfolio_value=result.baseline_theoretical_total_base,
        predictive_std_dev=predictive_std_dev,
        horizon_pnl_basis=horizon_pnl_basis,
        source_artifact_id=source_artifact_id,
    )


def _handle_failure(
    *,
    record_id: str,
    reason: RiskExclusionReason,
    detail: str,
    failure_policy: RiskAlignmentFailurePolicy,
    excluded: list[ExcludedRiskObservation],
) -> None:
    if failure_policy == RiskAlignmentFailurePolicy.FAIL_STRICT:
        raise RiskAlignmentError(f"[{reason.value}] {record_id}: {detail}")
    excluded.append(ExcludedRiskObservation(record_id=record_id, reason=reason, detail=detail))


def align_forecasts_and_realized_losses(
    *,
    forecasts: Sequence[RiskForecastRecord],
    outcomes: Sequence[RealizedLossRecord],
    overlapping_policy: OverlappingHorizonPolicy = (
        OverlappingHorizonPolicy.ALLOW_WITH_DEPENDENCE_WARNING
    ),
    failure_policy: RiskAlignmentFailurePolicy = RiskAlignmentFailurePolicy.FAIL_STRICT,
    causal_view: CausalDataView | None = None,
    allow_stale_or_indicative: bool = False,
) -> AlignedRiskSeries:
    """Align VaR/ES forecasts with realized horizon losses while enforcing strict causality."""
    if isinstance(forecasts, (str, bytes)) or not isinstance(forecasts, Sequence):
        raise RiskBacktestValidationError("forecasts must be a sequence of RiskForecastRecord.")
    if isinstance(outcomes, (str, bytes)) or not isinstance(outcomes, Sequence):
        raise RiskBacktestValidationError("outcomes must be a sequence of RealizedLossRecord.")
    if len(forecasts) == 0:
        raise RiskBacktestValidationError("forecasts cannot be empty.")
    if len(outcomes) == 0:
        raise RiskBacktestValidationError("outcomes cannot be empty.")
    if len(forecasts) > MAX_RISK_OBSERVATIONS:
        raise RiskBacktestResourceLimitError(
            f"forecasts count ({len(forecasts)}) exceeds max ({MAX_RISK_OBSERVATIONS})."
        )
    if len(outcomes) > MAX_RISK_OBSERVATIONS:
        raise RiskBacktestResourceLimitError(
            f"outcomes count ({len(outcomes)}) exceeds max ({MAX_RISK_OBSERVATIONS})."
        )
    allow_stale = validate_risk_bool(allow_stale_or_indicative, "allow_stale_or_indicative")

    first_fc = forecasts[0]
    if not isinstance(first_fc, RiskForecastRecord):
        raise RiskBacktestValidationError("All forecasts must be RiskForecastRecord instances.")
    ref_model = validate_risk_id(first_fc.model_id, "model_id")
    ref_method = first_fc.methodology
    ref_currency = first_fc.currency
    ref_alpha = first_fc.confidence_level
    ref_horizon = first_fc.horizon
    ref_basis = first_fc.horizon_pnl_basis

    seen_fc_ids: set[str] = set()
    seen_fc_windows: set[tuple[datetime, datetime]] = set()
    clean_forecasts: list[RiskForecastRecord] = []
    for fc in forecasts:
        if not isinstance(fc, RiskForecastRecord):
            raise RiskBacktestValidationError("All forecasts must be RiskForecastRecord.")
        if fc.forecast_id in seen_fc_ids:
            raise RiskAlignmentError(f"Duplicate forecast_id '{fc.forecast_id}'.")
        seen_fc_ids.add(fc.forecast_id)
        if fc.model_id != ref_model or fc.methodology != ref_method:
            raise RiskAlignmentError(
                f"Mixed model/methodology inside single series: '{fc.forecast_id}'."
            )
        if fc.confidence_level != ref_alpha:
            raise RiskAlignmentError(
                f"Mixed confidence_level in series: expected {ref_alpha}, "
                f"got {fc.confidence_level}."
            )
        if fc.horizon != ref_horizon:
            raise RiskAlignmentError("Mixed horizon specification inside single series.")
        win_key = (fc.target_start_utc, fc.target_end_utc)
        if win_key in seen_fc_windows:
            raise RiskAlignmentError(
                f"Ambiguous duplicate forecast window {win_key[0].isoformat()}.."
                f"{win_key[1].isoformat()}."
            )
        seen_fc_windows.add(win_key)
        clean_forecasts.append(fc)

    seen_out_ids: set[str] = set()
    outcome_by_window: dict[
        tuple[datetime, datetime, str, RealizedLossBasis], RealizedLossRecord
    ] = {}
    outcome_by_window_loose: dict[tuple[datetime, datetime], list[RealizedLossRecord]] = {}
    for out in outcomes:
        if not isinstance(out, RealizedLossRecord):
            raise RiskBacktestValidationError("All outcomes must be RealizedLossRecord.")
        if out.observation_id in seen_out_ids:
            raise RiskAlignmentError(f"Duplicate observation_id '{out.observation_id}'.")
        seen_out_ids.add(out.observation_id)
        exact_key = (out.target_start_utc, out.target_end_utc, out.currency, out.loss_basis)
        if exact_key in outcome_by_window:
            raise RiskAlignmentError(
                f"Ambiguous duplicate outcome window for currency={out.currency}, "
                f"basis={out.loss_basis.value}."
            )
        outcome_by_window[exact_key] = out
        outcome_by_window_loose.setdefault((out.target_start_utc, out.target_end_utc), []).append(
            out
        )

    excluded: list[ExcludedRiskObservation] = []
    candidate_pairs: list[RiskObservationPair] = []
    warnings: list[RiskBacktestWarningCode] = []

    clock_utc = causal_view.current_clock_utc if causal_view is not None else None
    stale_present = False

    sorted_forecasts = sorted(
        clean_forecasts,
        key=lambda f: (f.target_start_utc, f.target_end_utc, f.forecast_id),
    )

    for fc in sorted_forecasts:
        if not allow_stale and fc.quality_status != DataQualityStatus.VALID:
            _handle_failure(
                record_id=fc.forecast_id,
                reason=RiskExclusionReason.STALE_OR_CORRUPT_FORECAST,
                detail=f"Forecast quality_status is {fc.quality_status.value}.",
                failure_policy=failure_policy,
                excluded=excluded,
            )
            continue

        if clock_utc is not None and fc.available_at_utc > clock_utc:
            _handle_failure(
                record_id=fc.forecast_id,
                reason=RiskExclusionReason.CAUSAL_LEAKAGE_VIOLATION,
                detail="Forecast available_at_utc exceeds CausalDataView.clock_utc.",
                failure_policy=failure_policy,
                excluded=excluded,
            )
            continue

        if fc.currency != ref_currency:
            _handle_failure(
                record_id=fc.forecast_id,
                reason=RiskExclusionReason.CURRENCY_MISMATCH,
                detail=f"Expected currency {ref_currency}, got {fc.currency}.",
                failure_policy=failure_policy,
                excluded=excluded,
            )
            continue

        if fc.horizon_pnl_basis != ref_basis:
            _handle_failure(
                record_id=fc.forecast_id,
                reason=RiskExclusionReason.LOSS_BASIS_MISMATCH,
                detail=f"Expected basis {ref_basis.value}, got {fc.horizon_pnl_basis.value}.",
                failure_policy=failure_policy,
                excluded=excluded,
            )
            continue

        exact_key = (fc.target_start_utc, fc.target_end_utc, fc.currency, fc.horizon_pnl_basis)
        matched_out = outcome_by_window.get(exact_key)
        if matched_out is None:
            loose = outcome_by_window_loose.get((fc.target_start_utc, fc.target_end_utc), [])
            if loose:
                cand = loose[0]
                if cand.currency != fc.currency:
                    _handle_failure(
                        record_id=fc.forecast_id,
                        reason=RiskExclusionReason.CURRENCY_MISMATCH,
                        detail=f"Outcome currency {cand.currency} != forecast {fc.currency}.",
                        failure_policy=failure_policy,
                        excluded=excluded,
                    )
                    continue
                if cand.loss_basis != fc.horizon_pnl_basis:
                    _handle_failure(
                        record_id=fc.forecast_id,
                        reason=RiskExclusionReason.LOSS_BASIS_MISMATCH,
                        detail=(
                            f"Outcome basis {cand.loss_basis.value} != "
                            f"forecast {fc.horizon_pnl_basis.value}."
                        ),
                        failure_policy=failure_policy,
                        excluded=excluded,
                    )
                    continue
            _handle_failure(
                record_id=fc.forecast_id,
                reason=RiskExclusionReason.MISSING_MATCHING_OUTCOME,
                detail="No realized loss observation matched horizon window.",
                failure_policy=failure_policy,
                excluded=excluded,
            )
            continue

        resolved_out: RealizedLossRecord = matched_out

        if not allow_stale and resolved_out.quality_status != DataQualityStatus.VALID:
            _handle_failure(
                record_id=resolved_out.observation_id,
                reason=RiskExclusionReason.STALE_OR_CORRUPT_FORECAST,
                detail=f"Outcome quality_status is {resolved_out.quality_status.value}.",
                failure_policy=failure_policy,
                excluded=excluded,
            )
            continue

        if clock_utc is not None and resolved_out.outcome_available_at_utc > clock_utc:
            _handle_failure(
                record_id=resolved_out.observation_id,
                reason=RiskExclusionReason.CAUSAL_LEAKAGE_VIOLATION,
                detail="Outcome outcome_available_at_utc exceeds CausalDataView.current_clock_utc.",
                failure_policy=failure_policy,
                excluded=excluded,
            )
            continue

        if resolved_out.outcome_available_at_utc <= fc.forecast_timestamp_utc:
            _handle_failure(
                record_id=fc.forecast_id,
                reason=RiskExclusionReason.CAUSAL_LEAKAGE_VIOLATION,
                detail=(
                    "Outcome availability timestamp does not strictly follow forecast timestamp."
                ),
                failure_policy=failure_policy,
                excluded=excluded,
            )
            continue

        if (
            fc.quality_status != DataQualityStatus.VALID
            or resolved_out.quality_status != DataQualityStatus.VALID
        ):
            stale_present = True

        with isolated_risk_backtest_decimal_context():
            is_breach = resolved_out.realized_loss > fc.var_loss
            is_eq = resolved_out.realized_loss == fc.var_loss
            exc_var = (
                resolved_out.realized_loss - fc.var_loss
                if resolved_out.realized_loss > fc.var_loss
                else _ZERO
            )
            loss_minus_es = resolved_out.realized_loss - fc.expected_shortfall_loss
        candidate_pairs.append(
            RiskObservationPair(
                forecast=fc,
                outcome=resolved_out,
                is_breach=is_breach,
                is_boundary_equality=is_eq,
                exceedance_over_var=exc_var,
                loss_minus_es=loss_minus_es,
            )
        )

    if not candidate_pairs:
        raise RiskAlignmentError("Zero valid forecast-outcome pairs remain after causal alignment.")

    retained: list[RiskObservationPair] = []
    raw_overlap_count = 0
    candidate_max_end: datetime | None = None
    last_kept_end: datetime | None = None
    for pair in candidate_pairs:
        if candidate_max_end is not None and pair.forecast.target_start_utc < candidate_max_end:
            raw_overlap_count += 1
        candidate_max_end = (
            pair.forecast.target_end_utc
            if candidate_max_end is None
            else max(candidate_max_end, pair.forecast.target_end_utc)
        )
        if last_kept_end is not None and pair.forecast.target_start_utc < last_kept_end:
            if overlapping_policy == OverlappingHorizonPolicy.REJECT_OVERLAPPING:
                raise RiskAlignmentError(
                    f"Overlapping forecast horizon detected at '{pair.forecast.forecast_id}'."
                )
            if overlapping_policy == OverlappingHorizonPolicy.DEDUPLICATE_NON_OVERLAPPING:
                excluded.append(
                    ExcludedRiskObservation(
                        record_id=pair.forecast.forecast_id,
                        reason=RiskExclusionReason.OVERLAPPING_HORIZON_THINNED,
                        detail="Thinned overlapping horizon observation to restore independence.",
                    )
                )
                continue
        retained.append(pair)
        last_kept_end = (
            pair.forecast.target_end_utc
            if last_kept_end is None
            else max(last_kept_end, pair.forecast.target_end_utc)
        )

    retained_overlap_count = 0
    retained_max_end: datetime | None = None
    for pair in retained:
        if retained_max_end is not None and pair.forecast.target_start_utc < retained_max_end:
            retained_overlap_count += 1
        retained_max_end = (
            pair.forecast.target_end_utc
            if retained_max_end is None
            else max(retained_max_end, pair.forecast.target_end_utc)
        )

    has_overlap = retained_overlap_count > 0
    if has_overlap:
        warnings.append(RiskBacktestWarningCode.OVERLAPPING_HORIZON_DEPENDENCE)
    if excluded:
        warnings.append(RiskBacktestWarningCode.EXCLUDED_OBSERVATIONS_PRESENT)
    if stale_present:
        warnings.append(RiskBacktestWarningCode.STALE_OR_INDICATIVE_FORECASTS_PRESENT)

    sha = compute_risk_backtest_sha256(
        {
            "model_id": ref_model,
            "methodology": ref_method.value,
            "currency": ref_currency,
            "confidence_level": str(ref_alpha),
            "pair_ids": [(p.forecast.forecast_id, p.outcome.observation_id) for p in retained],
            "raw_overlap_count": raw_overlap_count,
        }
    )
    return AlignedRiskSeries(
        model_id=ref_model,
        methodology=ref_method,
        currency=ref_currency,
        confidence_level=ref_alpha,
        horizon=ref_horizon,
        horizon_pnl_basis=ref_basis,
        overlapping_policy=overlapping_policy,
        has_overlapping_horizons=has_overlap,
        overlap_pair_count=retained_overlap_count,
        retained_pairs=tuple(retained),
        excluded_records=tuple(excluded),
        warnings=tuple(dict.fromkeys(warnings)),
        series_sha256=sha,
    )

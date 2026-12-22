"""Fold-level & stitched OOS validation reporting integrating Phase 10.7 analytics."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError as PydanticValidationError

from backtesting.accounting.models import EquityCurvePoint
from backtesting.analytics.drawdown import compute_drawdown_summary
from backtesting.analytics.enums import MetricAvailabilityStatus
from backtesting.analytics.metrics import compute_risk_adjusted_metrics
from backtesting.analytics.models import (
    AnalyticsConfig,
    CashFlowAwarePeriodReturn,
    MetricValue,
    MoneyWeightedReturnResult,
    PerformanceAnalyticsReport,
    ReturnSeriesSummary,
)
from backtesting.analytics.returns import resolve_annualization_periods
from backtesting.validation._common import (
    MAX_SERIALIZED_VALIDATION_REPORT_BYTES,
    compute_validation_sha256,
    isolated_validation_decimal_context,
    validate_validation_id,
)
from backtesting.validation.enums import ValidationWarningCode
from backtesting.validation.exceptions import (
    ValidationError,
    ValidationPersistenceError,
    ValidationResourceLimitError,
)
from backtesting.validation.models import (
    BlockBootstrapSummary,
    DeflatedSharpeResult,
    FoldValidationSummary,
    LeakageDiagnosticReport,
    LockedHoldoutReceipt,
    MultipleTestingSummary,
    NestedWalkForwardResult,
    ParameterSelectionHistory,
    PurgedFold,
    WalkForwardSchedule,
    WalkForwardValidationReport,
)
from market_data.historical._common import validate_safe_file_path
from market_data.historical.exceptions import HistoricalDataError
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "VALIDATION_REPORT_SCHEMA_VERSION",
    "fold_summary_from_analytics_report",
    "generate_walk_forward_validation_report",
    "load_validation_report_json",
    "save_validation_report_json",
    "serialize_validation_report_json",
]

VALIDATION_REPORT_SCHEMA_VERSION: str = "1.0.0"

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_DAY_SECONDS = Decimal("86400")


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
    name: str, status: MetricAvailabilityStatus, reason: str, *, unit: str, formula: str
) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=None,
        status=status,
        reason=reason,
        unit=unit,
        formula=formula,
    )


def _compute_validation_report_sha256(report: WalkForwardValidationReport) -> str:
    payload = report.model_dump(mode="json")
    payload.pop("report_sha256", None)
    return compute_validation_sha256(payload)


def fold_summary_from_analytics_report(
    *,
    fold: PurgedFold,
    report: PerformanceAnalyticsReport,
    friction_assumption_summary: str,
    data_sources: Sequence[str] = (),
) -> FoldValidationSummary:
    """Convert a Phase 10.7 `PerformanceAnalyticsReport` into a `FoldValidationSummary`."""
    if not isinstance(fold, PurgedFold):
        raise ValidationError("fold must be PurgedFold.")
    if not isinstance(report, PerformanceAnalyticsReport):
        raise ValidationError("report must be PerformanceAnalyticsReport.")
    fric = validate_validation_id(
        friction_assumption_summary, "friction_assumption_summary", max_length=512
    )
    bm_active = (
        report.benchmark_comparison.cumulative_active_return
        if report.benchmark_comparison is not None
        else None
    )
    src_set: list[str] = list(data_sources)
    if report.benchmark_comparison is not None:
        for s in report.benchmark_comparison.data_sources:
            if s not in src_set:
                src_set.append(s)
    warn_strs = tuple(w.value for w in report.warnings)

    return FoldValidationSummary(
        fold_id=fold.boundary.fold_id,
        fold_index=fold.boundary.fold_index,
        test_start_utc=fold.boundary.test_start_utc,
        test_end_utc=fold.boundary.test_end_utc,
        observation_count=len(fold.test_sample_ids),
        cumulative_twr_return=report.return_summary.cumulative_twr_return,
        net_realized_pnl=report.trade_statistics.net_realized_pnl,
        total_pnl=report.trade_statistics.total_pnl,
        total_fees_and_taxes=report.trade_statistics.total_fees_and_taxes,
        max_drawdown_fraction=report.drawdown_summary.max_drawdown_fraction,
        sharpe_ratio=report.risk_adjusted.sharpe_ratio,
        sortino_ratio=report.risk_adjusted.sortino_ratio,
        total_closed_trades=report.trade_statistics.total_closed_trades,
        win_rate=report.trade_statistics.win_rate,
        benchmark_cumulative_active_return=bm_active,
        friction_assumption_summary=fric,
        data_quality_warnings=warn_strs,
        data_sources=tuple(src_set),
        source_report_sha256=report.report_sha256,
    )


def _median_decimal(sorted_vals: Sequence[Decimal]) -> Decimal:
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / _TWO


def generate_walk_forward_validation_report(
    *,
    report_id: str,
    schedule: WalkForwardSchedule,
    fold_inputs: Sequence[tuple[PurgedFold, PerformanceAnalyticsReport, str]],
    leakage_report: LeakageDiagnosticReport,
    analytics_config: AnalyticsConfig | None = None,
    selection_history: ParameterSelectionHistory | None = None,
    nested_result: NestedWalkForwardResult | None = None,
    deflated_sharpe: DeflatedSharpeResult | None = None,
    multiple_testing: MultipleTestingSummary | None = None,
    block_bootstrap: BlockBootstrapSummary | None = None,
    holdout_receipt: LockedHoldoutReceipt | None = None,
) -> WalkForwardValidationReport:
    """Aggregate per-fold Phase 10.7 analytics honestly alongside statistical & leakage audits.

    Preserves every individual `FoldValidationSummary`. Chains stitched out-of-sample periodic
    returns strictly across non-overlapping chronological test intervals (never averaging fold
    Sharpe ratios or CAGR); refuses to compound overlapping outer test windows.
    """
    clean_rid = validate_validation_id(report_id, "report_id")
    if not isinstance(schedule, WalkForwardSchedule):
        raise ValidationError("schedule must be WalkForwardSchedule.")
    if not isinstance(leakage_report, LeakageDiagnosticReport):
        raise ValidationError("leakage_report must be LeakageDiagnosticReport.")
    if not fold_inputs:
        raise ValidationError("At least 1 fold report tuple is required for validation reporting.")
    a_cfg = analytics_config if analytics_config is not None else AnalyticsConfig()

    sorted_inputs = sorted(fold_inputs, key=lambda item: item[0].boundary.test_start_utc)
    summaries: list[FoldValidationSummary] = []
    warnings: list[ValidationWarningCode] = list(schedule.warnings)
    limitations: list[str] = [
        "Past walk-forward or statistical validation results never guarantee future strategy "
        "profitability or execution capacity."
    ]
    if holdout_receipt is not None:
        warnings.append(ValidationWarningCode.HOLDOUT_PROCESS_LEVEL_LOCK_ONLY)
        limitations.append(holdout_receipt.security_boundary_disclosure)
    if not leakage_report.passed:
        limitations.append(
            "Data leakage findings detected in audit; walk-forward validation report cannot be "
            "accepted as out-of-sample proof without remediating contamination."
        )

    valid_fold_ids = {f.boundary.fold_id for f in schedule.folds}
    seen_fold_ids: set[str] = set()
    prev_test_end: datetime | None = None
    prev_period_end: datetime | None = None
    overlapping_test_windows = False
    for fold, rep, fric_label in sorted_inputs:
        fid = fold.boundary.fold_id
        if fid in seen_fold_ids:
            raise ValidationError(f"Duplicate fold_id '{fid}' supplied to validation report.")
        if fid not in valid_fold_ids:
            raise ValidationError(
                f"Fold '{fid}' does not belong to schedule '{schedule.validation_id}'."
            )
        seen_fold_ids.add(fid)
        summaries.append(
            fold_summary_from_analytics_report(
                fold=fold, report=rep, friction_assumption_summary=fric_label
            )
        )
        if prev_test_end is not None and fold.boundary.test_start_utc < prev_test_end:
            overlapping_test_windows = True
        prev_test_end = (
            max(prev_test_end, fold.boundary.test_end_utc)
            if prev_test_end is not None
            else fold.boundary.test_end_utc
        )
        rs_start = rep.return_summary.start_utc
        rs_end = rep.return_summary.end_utc
        if rs_start is not None and prev_period_end is not None and rs_start < prev_period_end:
            overlapping_test_windows = True
        if rs_end is not None:
            prev_period_end = (
                max(prev_period_end, rs_end) if prev_period_end is not None else rs_end
            )

    with isolated_validation_decimal_context():
        agg_pnl = sum((s.total_pnl for s in summaries), _ZERO)
        agg_net_real = sum((s.net_realized_pnl for s in summaries), _ZERO)
        agg_fees = sum((s.total_fees_and_taxes for s in summaries), _ZERO)
        agg_trades = sum((s.total_closed_trades for s in summaries), 0)

        fold_twrs = [
            s.cumulative_twr_return.value
            for s in summaries
            if s.cumulative_twr_return.value is not None
        ]
        if fold_twrs:
            s_twrs = sorted(fold_twrs)
            worst_twr_m = _computed(
                "worst_fold_twr_return", s_twrs[0], unit="ratio", formula="min(fold_twr)"
            )
            med_twr_m = _computed(
                "median_fold_twr_return",
                _median_decimal(s_twrs),
                unit="ratio",
                formula="median(fold_twr)",
            )
            best_twr_m = _computed(
                "best_fold_twr_return", s_twrs[-1], unit="ratio", formula="max(fold_twr)"
            )
        else:
            no_ret = "No valid computed fold TWR values available."
            worst_twr_m = _undefined(
                "worst_fold_twr_return",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                no_ret,
                unit="ratio",
                formula="min(fold_twr)",
            )
            med_twr_m = _undefined(
                "median_fold_twr_return",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                no_ret,
                unit="ratio",
                formula="median(fold_twr)",
            )
            best_twr_m = _undefined(
                "best_fold_twr_return",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                no_ret,
                unit="ratio",
                formula="max(fold_twr)",
            )

        fold_mdds = [
            s.max_drawdown_fraction.value
            for s in summaries
            if s.max_drawdown_fraction.value is not None
        ]
        if fold_mdds:
            worst_dd_m = _computed(
                "worst_fold_max_drawdown",
                max(fold_mdds),
                unit="ratio",
                formula="max(fold_mdd)",
            )
        else:
            worst_dd_m = _undefined(
                "worst_fold_max_drawdown",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No fold max drawdown values computed.",
                unit="ratio",
                formula="max(fold_mdd)",
            )

        # Stitch non-overlapping OOS periodic returns strictly through Phase 10.7 engines
        if overlapping_test_windows:
            ov_msg = (
                "Overlapping outer fold test windows prohibit compounding or pooling OOS returns."
            )
            limitations.append(ov_msg)
            stitched_twr_m = _undefined(
                "stitched_oos_cumulative_twr",
                MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE,
                ov_msg,
                unit="ratio",
                formula="prod(1 + r_oos) - 1",
            )
            stitched_mdd_m = _undefined(
                "stitched_oos_max_drawdown",
                MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE,
                ov_msg,
                unit="ratio",
                formula="max((H - W) / H)",
            )
            stitched_sharpe_m = _undefined(
                "stitched_oos_sharpe",
                MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE,
                ov_msg,
                unit="ratio",
                formula="Sharpe(r_oos)",
            )
            stitched_sortino_m = _undefined(
                "stitched_oos_sortino",
                MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE,
                ov_msg,
                unit="ratio",
                formula="Sortino(r_oos)",
            )
        else:
            stitched_periods: list[CashFlowAwarePeriodReturn] = []
            wealth = _ONE
            cum_inv = _ZERO
            stitched_ruin = False
            step_secs: list[Decimal] = []
            all_rets: list[Decimal] = []
            start_all: datetime | None = None
            end_all: datetime | None = None
            p_idx = 0

            for _, rep, _ in sorted_inputs:
                rs = rep.return_summary
                if start_all is None and rs.start_utc is not None:
                    start_all = rs.start_utc
                if rs.end_utc is not None:
                    end_all = rs.end_utc
                for per in rs.periods:
                    p_idx += 1
                    step_secs.append(per.elapsed_seconds)
                    cum_inv += per.investment_gain
                    r_val = per.period_return
                    if not stitched_ruin and r_val is not None:
                        if (_ONE + r_val) <= _ZERO:
                            stitched_ruin = True
                            wealth = _ZERO
                        else:
                            wealth = wealth * (_ONE + r_val)
                        all_rets.append(r_val)
                    stitched_periods.append(
                        per.model_copy(
                            update={
                                "period_index": p_idx,
                                "cumulative_wealth_index": wealth if not stitched_ruin else _ZERO,
                                "cumulative_investment_pnl": cum_inv,
                            }
                        )
                    )

            if not stitched_periods or start_all is None or end_all is None or not all_rets:
                ins_msg = "Insufficient stitched OOS periods across folds."
                stitched_twr_m = _undefined(
                    "stitched_oos_cumulative_twr",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_msg,
                    unit="ratio",
                    formula="prod(1 + r_oos) - 1",
                )
                stitched_mdd_m = _undefined(
                    "stitched_oos_max_drawdown",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_msg,
                    unit="ratio",
                    formula="max((H - W) / H)",
                )
                stitched_sharpe_m = _undefined(
                    "stitched_oos_sharpe",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_msg,
                    unit="ratio",
                    formula="Sharpe(r_oos)",
                )
                stitched_sortino_m = _undefined(
                    "stitched_oos_sortino",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_msg,
                    unit="ratio",
                    formula="Sortino(r_oos)",
                )
            else:
                cal_days = Decimal(int((end_all - start_all).total_seconds())) / _DAY_SECONDS
                min_dt = min(step_secs)
                max_dt = max(step_secs)
                spacing_ok = (
                    min_dt > _ZERO and (max_dt / min_dt) <= a_cfg.irregular_spacing_max_ratio
                )
                p_ann = resolve_annualization_periods(a_cfg)
                stitched_twr_m = _computed(
                    "stitched_oos_cumulative_twr",
                    wealth - _ONE,
                    unit="ratio",
                    formula="prod(1 + r_oos) - 1",
                )
                ann_sup = False
                supp_r: str | None = None
                if stitched_ruin:
                    ann_sup = True
                    supp_r = "Stitched OOS account ruin reached."
                    ann_m = _undefined(
                        "annualized_twr_return",
                        MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                        supp_r,
                        unit="ratio",
                        formula="(1 + R_TWR)^(P_ann / N) - 1",
                    )
                elif (
                    p_ann is None
                    or cal_days < Decimal(a_cfg.min_annualization_calendar_days)
                    or len(all_rets) < a_cfg.min_annualization_observations
                ):
                    ann_sup = True
                    supp_r = "Stitched OOS duration/observations below annualization threshold."
                    ann_m = _undefined(
                        "annualized_twr_return",
                        MetricAvailabilityStatus.UNDEFINED_SHORT_SAMPLE,
                        supp_r,
                        unit="ratio",
                        formula="(1 + R_TWR)^(P_ann / N) - 1",
                    )
                elif a_cfg.enforce_regular_cadence_for_annualization and not spacing_ok:
                    ann_sup = True
                    supp_r = "Stitched OOS observation cadence irregular across folds."
                    ann_m = _undefined(
                        "annualized_twr_return",
                        MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE,
                        supp_r,
                        unit="ratio",
                        formula="(1 + R_TWR)^(P_ann / N) - 1",
                    )
                else:
                    exp_p = p_ann / Decimal(len(all_rets))
                    from backtesting.analytics._common import decimal_pow

                    ann_m = _computed(
                        "annualized_twr_return",
                        decimal_pow(wealth, exp_p, field_name="stitched_wealth") - _ONE,
                        unit="ratio",
                        formula="(1 + R_TWR)^(P_ann / N) - 1",
                    )

                synth_ret_sum = ReturnSeriesSummary(
                    observation_count=len(stitched_periods) + 1,
                    period_count=len(stitched_periods),
                    start_utc=start_all,
                    end_utc=end_all,
                    calendar_days=cal_days,
                    initial_equity=sorted_inputs[0][1].return_summary.initial_equity,
                    final_equity=sorted_inputs[-1][1].return_summary.final_equity,
                    total_net_external_flows=_ZERO,
                    total_investment_pnl=cum_inv,
                    cumulative_twr_return=stitched_twr_m,
                    annualized_twr_return=ann_m,
                    mean_periodic_return=_computed(
                        "mean_periodic_return",
                        sum(all_rets, _ZERO) / Decimal(len(all_rets)),
                        unit="ratio",
                        formula="mean(r_oos)",
                    ),
                    best_period_return=_computed(
                        "best_period_return", max(all_rets), unit="ratio", formula="max(r_oos)"
                    ),
                    worst_period_return=_computed(
                        "worst_period_return", min(all_rets), unit="ratio", formula="min(r_oos)"
                    ),
                    money_weighted_return=MoneyWeightedReturnResult(
                        annualized_irr=_undefined(
                            "annualized_irr",
                            MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                            "IRR evaluated at single backtest level; stitched folds report TWR.",
                            unit="ratio",
                            formula="NPV(r) = 0",
                        ),
                        cash_flow_count=2,
                        net_external_flows=_ZERO,
                        total_investment_profit=cum_inv,
                    ),
                    periods=tuple(stitched_periods),
                    annualization_suppressed=ann_sup,
                    suppression_reason=supp_r,
                    spacing_regular=spacing_ok,
                    ruin_reached=stitched_ruin,
                    warnings=(),
                )
                synth_dd = compute_drawdown_summary(synth_ret_sum, config=a_cfg)
                stitched_mdd_m = synth_dd.max_drawdown_fraction
                synth_eq: list[EquityCurvePoint] = []
                synth_risk = compute_risk_adjusted_metrics(
                    return_summary=synth_ret_sum,
                    drawdown_summary=synth_dd,
                    equity_points=synth_eq,
                    config=a_cfg,
                )
                stitched_sharpe_m = synth_risk.sharpe_ratio
                stitched_sortino_m = synth_risk.sortino_ratio

    draft = WalkForwardValidationReport(
        report_id=clean_rid,
        schedule_sha256=schedule.schedule_sha256,
        fold_count=len(summaries),
        fold_summaries=tuple(summaries),
        stitched_oos_cumulative_twr=stitched_twr_m,
        stitched_oos_max_drawdown=stitched_mdd_m,
        stitched_oos_sharpe=stitched_sharpe_m,
        stitched_oos_sortino=stitched_sortino_m,
        worst_fold_twr_return=worst_twr_m,
        median_fold_twr_return=med_twr_m,
        best_fold_twr_return=best_twr_m,
        worst_fold_max_drawdown=worst_dd_m,
        aggregate_total_pnl=agg_pnl,
        aggregate_net_realized_pnl=agg_net_real,
        aggregate_total_fees_and_taxes=agg_fees,
        aggregate_closed_trades=agg_trades,
        selection_history=selection_history,
        nested_result=nested_result,
        leakage_report=leakage_report,
        deflated_sharpe=deflated_sharpe,
        multiple_testing=multiple_testing,
        block_bootstrap=block_bootstrap,
        holdout_receipt=holdout_receipt,
        warnings=tuple(dict.fromkeys(warnings)),
        limitations=tuple(limitations),
        report_sha256="0" * 64,
    )
    return draft.model_copy(update={"report_sha256": _compute_validation_report_sha256(draft)})


def serialize_validation_report_json(report: WalkForwardValidationReport) -> str:
    """Canonical deterministic JSON serialization enforcing byte bounds."""
    if not isinstance(report, WalkForwardValidationReport):
        raise ValidationError("report must be WalkForwardValidationReport.")
    text = canonical_json_dumps(
        {
            "schema_version": VALIDATION_REPORT_SCHEMA_VERSION,
            "report": report.model_dump(mode="json"),
        }
    )
    if len(text.encode("utf-8")) > MAX_SERIALIZED_VALIDATION_REPORT_BYTES:
        raise ValidationResourceLimitError(
            "Serialized validation report exceeds MAX_SERIALIZED_VALIDATION_REPORT_BYTES."
        )
    return text


def save_validation_report_json(
    report: WalkForwardValidationReport,
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Validate safe `.json` output path and persist canonical validation report."""
    try:
        resolved = Path(
            validate_safe_file_path(
                path, allowed_extensions=frozenset({".json"}), base_dir=base_dir
            )
        )
    except HistoricalDataError as exc:
        raise ValidationPersistenceError(str(exc)) from exc
    payload = serialize_validation_report_json(report)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(payload + "\n", encoding="utf-8")
    return resolved


def load_validation_report_json(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    verify_hash: bool = True,
) -> WalkForwardValidationReport:
    """Load, schema-validate, and SHA-256 verify a persisted `WalkForwardValidationReport`."""
    try:
        resolved = Path(
            validate_safe_file_path(
                path, allowed_extensions=frozenset({".json"}), base_dir=base_dir
            )
        )
    except HistoricalDataError as exc:
        raise ValidationPersistenceError(str(exc)) from exc
    if not resolved.exists():
        raise ValidationPersistenceError(f"Validation report '{resolved}' does not exist.")
    if resolved.stat().st_size > MAX_SERIALIZED_VALIDATION_REPORT_BYTES:
        raise ValidationResourceLimitError(
            "Validation report file exceeds MAX_SERIALIZED_VALIDATION_REPORT_BYTES."
        )
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        raise ValidationPersistenceError(f"Malformed validation report JSON: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != VALIDATION_REPORT_SCHEMA_VERSION:
        raise ValidationPersistenceError(
            f"Unsupported validation report schema_version: "
            f"{raw.get('schema_version') if isinstance(raw, dict) else None!r}."
        )
    if "report" not in raw:
        raise ValidationPersistenceError("Missing 'report' schema envelope.")
    try:
        report = WalkForwardValidationReport.model_validate(raw["report"])
    except PydanticValidationError as exc:
        raise ValidationPersistenceError(f"Validation report schema invalid: {exc}") from exc
    if verify_hash and _compute_validation_report_sha256(report) != report.report_sha256:
        raise ValidationPersistenceError(
            f"SHA-256 integrity verification failed on validation report '{report.report_id}'."
        )
    return report

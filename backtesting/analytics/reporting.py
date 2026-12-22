"""Reproducible performance analytics report generator, JSON persistence & hashing."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from backtesting.accounting.ledgers import FourLedgerAccountant
from backtesting.accounting.reconciliation import reconcile_four_ledgers
from backtesting.analytics._common import (
    MAX_REPORT_WARNINGS,
    MAX_SERIALIZED_REPORT_BYTES,
    compute_analytics_sha256,
    validate_analytics_id,
)
from backtesting.analytics.benchmark import compare_against_benchmark
from backtesting.analytics.drawdown import compute_drawdown_summary
from backtesting.analytics.enums import AnalyticsWarningCode, MetricAvailabilityStatus
from backtesting.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsPersistenceError,
    AnalyticsResourceLimitError,
    AnalyticsValidationError,
)
from backtesting.analytics.metrics import (
    compute_risk_adjusted_metrics,
    compute_trade_statistics,
)
from backtesting.analytics.models import (
    AnalyticsConfig,
    BenchmarkConfig,
    BenchmarkObservation,
    FrictionSweepComparisonResult,
    PerformanceAnalyticsReport,
)
from backtesting.analytics.returns import compute_cash_flow_aware_returns
from market_data.historical._common import validate_safe_file_path
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.exceptions import HistoricalDataError
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "ANALYTICS_REPORT_SCHEMA_VERSION",
    "generate_performance_report",
    "load_performance_report_json",
    "save_performance_report_json",
    "serialize_performance_report_json",
]

ANALYTICS_REPORT_SCHEMA_VERSION: str = "1.0.0"
_ALLOWED_REPORT_EXTS = frozenset({".json"})


def _compute_report_sha256(report: PerformanceAnalyticsReport) -> str:
    payload = report.model_dump(mode="json")
    payload.pop("report_sha256", None)
    return compute_analytics_sha256(payload)


def generate_performance_report(
    *,
    report_id: str,
    accountant: FourLedgerAccountant,
    config: AnalyticsConfig | None = None,
    benchmark_config: BenchmarkConfig | None = None,
    benchmark_observations: Sequence[BenchmarkObservation] = (),
    exchange_calendar: HistoricalExchangeCalendar | None = None,
    friction_sweep: FrictionSweepComparisonResult | None = None,
    additional_limitations: Sequence[str] = (),
) -> PerformanceAnalyticsReport:
    """Generate complete deterministic `PerformanceAnalyticsReport` from accountant state."""
    clean_rid = validate_analytics_id(report_id, "report_id")
    if not isinstance(accountant, FourLedgerAccountant):
        raise AnalyticsValidationError("accountant must be FourLedgerAccountant.")
    cfg = config if config is not None else AnalyticsConfig()

    if cfg.require_reconciled_accounting:
        try:
            reconcile_four_ledgers(accountant, strict=True)
        except Exception as exc:
            raise AnalyticsCalculationError(
                f"Cannot emit performance report on unreconciled accounting: {exc}"
            ) from exc

    snap = accountant.snapshot()
    eq_curve = accountant.equity_curve

    ret_summary = compute_cash_flow_aware_returns(
        eq_curve, config=cfg, cash_entries=snap.cash_entries
    )
    dd_summary = compute_drawdown_summary(ret_summary, config=cfg)
    trd_summary = compute_trade_statistics(snap, config=cfg)
    risk_summary = compute_risk_adjusted_metrics(
        return_summary=ret_summary,
        drawdown_summary=dd_summary,
        equity_points=eq_curve,
        config=cfg,
    )

    bench_res = None
    if benchmark_config is not None:
        bench_res = compare_against_benchmark(
            return_summary=ret_summary,
            benchmark_observations=benchmark_observations,
            benchmark_config=benchmark_config,
            analytics_config=cfg,
            portfolio_currency=snap.base_currency,
            exchange_calendar=exchange_calendar,
        )

    warnings: list[AnalyticsWarningCode] = []
    for src in (ret_summary.warnings, dd_summary.warnings, risk_summary.warnings):
        for w in src:
            if w not in warnings:
                warnings.append(w)
    if (
        trd_summary.unsettled_expiry_count > 0
        and AnalyticsWarningCode.UNSETTLED_EXPIRY_OBLIGATIONS not in warnings
    ):
        warnings.append(AnalyticsWarningCode.UNSETTLED_EXPIRY_OBLIGATIONS)
    if bench_res is not None:
        for w in bench_res.warnings:
            if w not in warnings:
                warnings.append(w)
    if friction_sweep is not None:
        for w in friction_sweep.warnings:
            if w not in warnings:
                warnings.append(w)

    if len(warnings) > MAX_REPORT_WARNINGS:
        raise AnalyticsResourceLimitError("Report warnings exceed MAX_REPORT_WARNINGS.")

    fee_sids = tuple(
        sorted(
            {e.fee_schedule_id for e in snap.order_fill_entries if e.fee_schedule_id is not None}
            | {s.fee_schedule_id for s in snap.settlement_records if s.fee_schedule_id is not None}
        )
    )
    margin_sid = snap.latest_margin.schedule_id if snap.latest_margin is not None else None

    limitations: list[str] = [
        "Historical backtest analytics reflect modeled execution/margin assumptions and do not "
        "guarantee future performance or live liquidity.",
    ]
    if snap.latest_margin is not None and snap.latest_margin.is_assumed_research_model:
        limitations.append(
            f"Margin model '{snap.latest_margin.schedule_id}' is an assumed research model, "
            "not official exchange SPAN margin."
        )
    if ret_summary.annualization_suppressed and ret_summary.suppression_reason:
        limitations.append(ret_summary.suppression_reason)
    if (
        risk_summary.sharpe_ratio.status == MetricAvailabilityStatus.COMPUTED
        and AnalyticsWarningCode.NON_GAUSSIAN_OPTIONS_SKEW in warnings
    ):
        limitations.append(
            "Options returns exhibit significant skewness/kurtosis; Sharpe ratio alone "
            "understates left-tail asymmetry."
        )
    for item in additional_limitations:
        limitations.append(validate_analytics_id(item, "additional_limitation", max_length=512))

    draft = PerformanceAnalyticsReport(
        report_id=clean_rid,
        strategy_or_account_id=snap.account_id,
        base_currency=snap.base_currency,
        config=cfg,
        accounting_snapshot_sha256=snap.snapshot_sha256,
        data_start_utc=ret_summary.start_utc,
        data_end_utc=ret_summary.end_utc,
        fee_schedule_ids=fee_sids,
        margin_schedule_id=margin_sid,
        return_summary=ret_summary,
        drawdown_summary=dd_summary,
        trade_statistics=trd_summary,
        risk_adjusted=risk_summary,
        benchmark_comparison=bench_res,
        friction_sweep=friction_sweep,
        warnings=tuple(warnings),
        limitations=tuple(limitations),
        report_sha256="0" * 64,
    )
    digest = _compute_report_sha256(draft)
    return draft.model_copy(update={"report_sha256": digest})


def serialize_performance_report_json(report: PerformanceAnalyticsReport) -> str:
    """Serialize `PerformanceAnalyticsReport` canonically enforcing byte-size limits."""
    if not isinstance(report, PerformanceAnalyticsReport):
        raise AnalyticsValidationError("report must be PerformanceAnalyticsReport.")
    envelope = {
        "schema_version": ANALYTICS_REPORT_SCHEMA_VERSION,
        "report": report.model_dump(mode="json"),
    }
    text = canonical_json_dumps(envelope)
    if len(text.encode("utf-8")) > MAX_SERIALIZED_REPORT_BYTES:
        raise AnalyticsResourceLimitError(
            f"Serialized report exceeds limit ({MAX_SERIALIZED_REPORT_BYTES} bytes)."
        )
    return text


def save_performance_report_json(
    report: PerformanceAnalyticsReport,
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Validate safe `.json` path and write verified canonical report JSON."""
    try:
        resolved = validate_safe_file_path(
            path, allowed_extensions=_ALLOWED_REPORT_EXTS, base_dir=base_dir
        )
    except HistoricalDataError as exc:
        raise AnalyticsPersistenceError(str(exc)) from exc
    payload = serialize_performance_report_json(report)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(payload + "\n", encoding="utf-8")
    return resolved


def load_performance_report_json(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    verify_hash: bool = True,
) -> PerformanceAnalyticsReport:
    """Load, schema-validate, and SHA-256 verify a persisted performance analytics report."""
    try:
        resolved = validate_safe_file_path(
            path, allowed_extensions=_ALLOWED_REPORT_EXTS, base_dir=base_dir
        )
    except HistoricalDataError as exc:
        raise AnalyticsPersistenceError(str(exc)) from exc
    if not resolved.exists():
        raise AnalyticsPersistenceError(f"Report file '{resolved}' does not exist.")
    if resolved.stat().st_size > MAX_SERIALIZED_REPORT_BYTES:
        raise AnalyticsResourceLimitError("Report file exceeds MAX_SERIALIZED_REPORT_BYTES.")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        raise AnalyticsPersistenceError(f"Malformed analytics report JSON: {exc}") from exc
    if not isinstance(raw, dict) or "report" not in raw:
        raise AnalyticsPersistenceError("Missing 'report' schema envelope.")
    if raw.get("schema_version") != ANALYTICS_REPORT_SCHEMA_VERSION:
        raise AnalyticsPersistenceError(
            f"Unsupported analytics report schema_version: {raw.get('schema_version')!r} "
            f"(expected {ANALYTICS_REPORT_SCHEMA_VERSION!r})."
        )
    try:
        report = PerformanceAnalyticsReport.model_validate(raw["report"])
    except ValidationError as exc:
        raise AnalyticsPersistenceError(f"Report schema validation failed: {exc}") from exc
    if verify_hash:
        expected = _compute_report_sha256(report)
        if expected != report.report_sha256:
            raise AnalyticsPersistenceError(
                f"SHA-256 integrity verification failed on report '{report.report_id}'."
            )
    return report

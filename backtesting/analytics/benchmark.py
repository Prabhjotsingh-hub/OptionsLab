"""Causal benchmark alignment, active return, tracking error, IR & relative drawdown."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import Decimal

from backtesting.analytics._common import (
    MAX_BENCHMARK_OBSERVATIONS,
    decimal_sqrt,
    isolated_analytics_decimal_context,
)
from backtesting.analytics.enums import (
    AnalyticsWarningCode,
    BenchmarkAlignmentPolicy,
    BenchmarkReturnKind,
    MetricAvailabilityStatus,
    SampleVarianceMethod,
)
from backtesting.analytics.exceptions import (
    AnalyticsResourceLimitError,
    BenchmarkAlignmentError,
)
from backtesting.analytics.models import (
    AnalyticsConfig,
    BenchmarkComparisonPoint,
    BenchmarkComparisonResult,
    BenchmarkConfig,
    BenchmarkObservation,
    MetricValue,
    ReturnSeriesSummary,
)
from backtesting.analytics.returns import resolve_annualization_periods
from core.enums import DataQualityStatus
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.quotes import HistoricalUnderlyingObservation

__all__ = ["benchmark_observations_from_underlying", "compare_against_benchmark"]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_DISALLOWED_QUALITY = frozenset(
    {
        DataQualityStatus.SUSPECT,
        DataQualityStatus.INDICATIVE,
        DataQualityStatus.PARTIAL,
    }
)


def _computed(
    name: str,
    value: Decimal,
    *,
    unit: str = "ratio",
    formula: str,
    annualization: str | None = None,
) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=value,
        status=MetricAvailabilityStatus.COMPUTED,
        reason=None,
        unit=unit,
        formula=formula,
        annualization=annualization,
    )


def _undefined(
    name: str,
    status: MetricAvailabilityStatus,
    reason: str,
    *,
    unit: str = "ratio",
    formula: str,
    annualization: str | None = None,
) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=None,
        status=status,
        reason=reason,
        unit=unit,
        formula=formula,
        annualization=annualization,
    )


def benchmark_observations_from_underlying(
    observations: Sequence[HistoricalUnderlyingObservation],
    *,
    return_kind: BenchmarkReturnKind = BenchmarkReturnKind.PRICE_RETURN,
) -> tuple[BenchmarkObservation, ...]:
    """Convert validated `HistoricalUnderlyingObservation` sequence into `BenchmarkObservation`s."""
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise BenchmarkAlignmentError(
            "observations must be a sequence of HistoricalUnderlyingObservation."
        )
    if len(observations) > MAX_BENCHMARK_OBSERVATIONS:
        raise AnalyticsResourceLimitError(
            "Benchmark observations exceed MAX_BENCHMARK_OBSERVATIONS."
        )
    out: list[BenchmarkObservation] = []
    for idx, obs in enumerate(observations):
        if not isinstance(obs, HistoricalUnderlyingObservation):
            raise BenchmarkAlignmentError(
                f"observations[{idx}] must be HistoricalUnderlyingObservation."
            )
        out.append(
            BenchmarkObservation(
                timestamp_utc=obs.observation_timestamp_utc,
                available_at_utc=obs.available_at_utc,
                level=obs.price,
                currency=obs.currency,
                return_kind=return_kind,
                source=obs.provenance.source,
                quality_status=obs.quality_status,
                data_origin=obs.provenance.data_origin,
            )
        )
    return tuple(out)


def _resolve_causal_benchmark_obs(
    target_ts: datetime,
    *,
    cutoff_utc: datetime,
    observations: Sequence[BenchmarkObservation],
    policy: BenchmarkAlignmentPolicy,
    tolerance_secs: int,
    calendar: HistoricalExchangeCalendar | None,
) -> BenchmarkObservation | None:
    """Resolve strictly causal benchmark observation matching `target_ts` without lookahead."""
    eligible = [o for o in observations if o.available_at_utc <= cutoff_utc]
    if policy == BenchmarkAlignmentPolicy.EXACT_TIMESTAMP:
        for o in eligible:
            if o.timestamp_utc == target_ts:
                return o
        return None
    if policy == BenchmarkAlignmentPolicy.EXACT_WITHIN_BACKWARD_TOLERANCE:
        floor_ts = target_ts - timedelta(seconds=tolerance_secs)
        candidates = [o for o in eligible if floor_ts <= o.timestamp_utc <= target_ts]
        return candidates[-1] if candidates else None
    # TRADING_DATE_END_OF_DAY: never silently mix without calendar
    if calendar is None:
        raise BenchmarkAlignmentError(
            "TRADING_DATE_END_OF_DAY alignment requires an explicit HistoricalExchangeCalendar."
        )
    target_date = calendar.local_date(target_ts)
    if not calendar.is_trading_day(target_date):
        return None
    day_matches = [o for o in eligible if calendar.local_date(o.timestamp_utc) == target_date]
    return day_matches[-1] if day_matches else None


def compare_against_benchmark(
    *,
    return_summary: ReturnSeriesSummary,
    benchmark_observations: Sequence[BenchmarkObservation],
    benchmark_config: BenchmarkConfig,
    analytics_config: AnalyticsConfig | None = None,
    portfolio_currency: str | None = None,
    exchange_calendar: HistoricalExchangeCalendar | None = None,
) -> BenchmarkComparisonResult:
    """Align strategy sub-periods causally to benchmark observations without forward-fill."""
    if not isinstance(return_summary, ReturnSeriesSummary):
        raise BenchmarkAlignmentError("return_summary must be ReturnSeriesSummary.")
    if not isinstance(benchmark_config, BenchmarkConfig):
        raise BenchmarkAlignmentError("benchmark_config must be BenchmarkConfig.")
    cfg = analytics_config if analytics_config is not None else AnalyticsConfig()

    if isinstance(benchmark_observations, (str, bytes)) or not isinstance(
        benchmark_observations, Sequence
    ):
        raise BenchmarkAlignmentError("benchmark_observations must be a sequence.")
    if len(benchmark_observations) > MAX_BENCHMARK_OBSERVATIONS:
        raise AnalyticsResourceLimitError(
            "benchmark_observations exceeds MAX_BENCHMARK_OBSERVATIONS."
        )

    if (
        benchmark_config.alignment_policy == BenchmarkAlignmentPolicy.TRADING_DATE_END_OF_DAY
        and exchange_calendar is None
    ):
        raise BenchmarkAlignmentError(
            "TRADING_DATE_END_OF_DAY alignment requires an explicit HistoricalExchangeCalendar."
        )
    if portfolio_currency is not None and portfolio_currency != benchmark_config.currency:
        raise BenchmarkAlignmentError(
            f"Currency mismatch: portfolio '{portfolio_currency}' != benchmark "
            f"'{benchmark_config.currency}'."
        )

    cleaned_obs: list[BenchmarkObservation] = []
    sources_seen: list[str] = []
    for idx, obs in enumerate(benchmark_observations):
        if not isinstance(obs, BenchmarkObservation):
            raise BenchmarkAlignmentError(
                f"benchmark_observations[{idx}] must be BenchmarkObservation."
            )
        if obs.currency != benchmark_config.currency:
            raise BenchmarkAlignmentError(
                f"benchmark_observations[{idx}] currency '{obs.currency}' != "
                f"'{benchmark_config.currency}'."
            )
        if obs.return_kind != benchmark_config.return_kind:
            raise BenchmarkAlignmentError(
                f"benchmark_observations[{idx}] return_kind '{obs.return_kind.value}' != "
                f"'{benchmark_config.return_kind.value}'."
            )
        if idx > 0 and obs.timestamp_utc <= benchmark_observations[idx - 1].timestamp_utc:
            raise BenchmarkAlignmentError(
                "benchmark_observations must be strictly increasing; "
                f"duplicate/out-of-order at [{idx}]."
            )
        if obs.quality_status in _DISALLOWED_QUALITY or (
            benchmark_config.reject_degraded_quality
            and obs.quality_status != DataQualityStatus.VALID
        ):
            # Exclude low-quality observations explicitly rather than fabricating replacements
            continue
        cleaned_obs.append(obs)
        if obs.source not in sources_seen:
            sources_seen.append(obs.source)

    periods = [p for p in return_summary.periods if p.period_return is not None]
    aligned_pts: list[BenchmarkComparisonPoint] = []
    unaligned_count = 0

    with isolated_analytics_decimal_context():
        w_strat = _ONE
        w_bench = _ONE

        for p in periods:
            start_obs = _resolve_causal_benchmark_obs(
                p.start_utc,
                cutoff_utc=p.start_utc,
                observations=cleaned_obs,
                policy=benchmark_config.alignment_policy,
                tolerance_secs=benchmark_config.max_backward_tolerance_seconds,
                calendar=exchange_calendar,
            )
            end_obs = _resolve_causal_benchmark_obs(
                p.end_utc,
                cutoff_utc=p.end_utc,
                observations=cleaned_obs,
                policy=benchmark_config.alignment_policy,
                tolerance_secs=benchmark_config.max_backward_tolerance_seconds,
                calendar=exchange_calendar,
            )
            if (
                start_obs is None
                or end_obs is None
                or end_obs.timestamp_utc <= start_obs.timestamp_utc
            ):
                unaligned_count += 1
                continue

            assert p.period_return is not None
            r_p = p.period_return
            r_b = (end_obs.level - start_obs.level) / start_obs.level
            r_a = r_p - r_b

            w_strat = w_strat * (_ONE + r_p)
            w_bench = w_bench * (_ONE + r_b)
            rel_w = w_strat / w_bench if w_bench > _ZERO else _ZERO

            aligned_pts.append(
                BenchmarkComparisonPoint(
                    start_utc=p.start_utc,
                    end_utc=p.end_utc,
                    benchmark_obs_timestamp_utc=end_obs.timestamp_utc,
                    strategy_return=r_p,
                    benchmark_return=r_b,
                    active_return=r_a,
                    strategy_wealth_index=w_strat,
                    benchmark_wealth_index=w_bench,
                    relative_wealth_index=rel_w,
                )
            )

        warnings: list[AnalyticsWarningCode] = []
        if unaligned_count > 0:
            warnings.append(AnalyticsWarningCode.BENCHMARK_PARTIAL_ALIGNMENT)

        n_al = len(aligned_pts)
        p_ann = resolve_annualization_periods(cfg)
        ann_label = cfg.annualization_convention.value

        if n_al == 0:
            miss_reason = (
                "No strategy periods aligned cleanly with valid causal benchmark observations."
            )
            return BenchmarkComparisonResult(
                benchmark_id=benchmark_config.benchmark_id,
                return_kind=benchmark_config.return_kind,
                currency=benchmark_config.currency,
                alignment_policy=benchmark_config.alignment_policy,
                aligned_period_count=0,
                unaligned_portfolio_period_count=unaligned_count,
                strategy_cumulative_aligned_return=_undefined(
                    "strategy_cumulative_aligned_return",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="prod(1 + r_p) - 1",
                ),
                benchmark_cumulative_return=_undefined(
                    "benchmark_cumulative_return",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="prod(1 + r_b) - 1",
                ),
                cumulative_active_return=_undefined(
                    "cumulative_active_return",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="R_strat_aligned - R_bench_aligned",
                ),
                tracking_error_annualized=_undefined(
                    "tracking_error_annualized",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="std(r_p - r_b) * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                information_ratio=_undefined(
                    "information_ratio",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="mean(r_p - r_b) * sqrt(P_ann) / TE",
                    annualization=ann_label,
                ),
                beta=_undefined(
                    "beta",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="cov(r_p, r_b) / var(r_b)",
                ),
                alpha_annualized=_undefined(
                    "alpha_annualized",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="mean(r_p - r_f - beta * (r_b - r_f)) * P_ann",
                    annualization=ann_label,
                ),
                benchmark_max_drawdown=_undefined(
                    "benchmark_max_drawdown",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="max((H_b - W_b) / H_b)",
                ),
                relative_max_drawdown=_undefined(
                    "relative_max_drawdown",
                    MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                    miss_reason,
                    formula="max((H_rel - Rel_t) / H_rel)",
                ),
                points=(),
                data_sources=tuple(sources_seen),
                warnings=tuple(dict.fromkeys(warnings)),
            )

        strat_cum = w_strat - _ONE
        bench_cum = w_bench - _ONE
        act_cum = strat_cum - bench_cum

        strat_cum_m = _computed(
            "strategy_cumulative_aligned_return",
            strat_cum,
            formula="prod(1 + r_p) - 1",
        )
        bench_cum_m = _computed(
            "benchmark_cumulative_return",
            bench_cum,
            formula="prod(1 + r_b) - 1",
        )
        act_cum_m = _computed(
            "cumulative_active_return",
            act_cum,
            formula="R_strat_aligned - R_bench_aligned",
        )

        # Benchmark drawdown & relative wealth drawdown
        hwm_b = _ONE
        max_b_dd = _ZERO
        hwm_rel = _ONE
        max_rel_dd = _ZERO
        for pt in aligned_pts:
            if pt.benchmark_wealth_index > hwm_b:
                hwm_b = pt.benchmark_wealth_index
            if hwm_b > _ZERO:
                dd_b = max(_ZERO, (hwm_b - pt.benchmark_wealth_index) / hwm_b)
                if dd_b > max_b_dd:
                    max_b_dd = dd_b
            if pt.relative_wealth_index > hwm_rel:
                hwm_rel = pt.relative_wealth_index
            if hwm_rel > _ZERO:
                dd_rel = max(_ZERO, (hwm_rel - pt.relative_wealth_index) / hwm_rel)
                if dd_rel > max_rel_dd:
                    max_rel_dd = dd_rel

        b_dd_m = _computed(
            "benchmark_max_drawdown",
            max_b_dd,
            formula="max((H_b - W_b) / H_b)",
        )
        rel_dd_m = _computed(
            "relative_max_drawdown",
            max_rel_dd,
            formula="max((H_rel - Rel_t) / H_rel)",
        )

        # Tracking Error, Information Ratio, Beta & Alpha
        if n_al < 2:
            ins = f"Tracking error requires >= 2 aligned periods; got {n_al}."
            te_m = _undefined(
                "tracking_error_annualized",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                ins,
                formula="std(r_p - r_b) * sqrt(P_ann)",
                annualization=ann_label,
            )
            ir_m = _undefined(
                "information_ratio",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                ins,
                formula="mean(r_p - r_b) * sqrt(P_ann) / TE",
                annualization=ann_label,
            )
        elif return_summary.annualization_suppressed or p_ann is None:
            sup_s = (
                MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE
                if not return_summary.spacing_regular
                and cfg.enforce_regular_cadence_for_annualization
                else MetricAvailabilityStatus.UNDEFINED_SHORT_SAMPLE
            )
            sup_r = return_summary.suppression_reason or "Annualization suppressed."
            te_m = _undefined(
                "tracking_error_annualized",
                sup_s,
                sup_r,
                formula="std(r_p - r_b) * sqrt(P_ann)",
                annualization=ann_label,
            )
            ir_m = _undefined(
                "information_ratio",
                sup_s,
                sup_r,
                formula="mean(r_p - r_b) * sqrt(P_ann) / TE",
                annualization=ann_label,
            )
        else:
            acts = [pt.active_return for pt in aligned_pts]
            mean_a = sum(acts, _ZERO) / Decimal(n_al)
            denom_v = (
                Decimal(n_al - 1)
                if cfg.variance_method == SampleVarianceMethod.SAMPLE_N_MINUS_1
                else Decimal(n_al)
            )
            var_a = sum(((a - mean_a) * (a - mean_a) for a in acts), _ZERO) / denom_v
            te_per = decimal_sqrt(var_a, field_name="active_var")
            sqrt_p = decimal_sqrt(p_ann, field_name="p_ann")
            te_ann = te_per * sqrt_p
            te_m = _computed(
                "tracking_error_annualized",
                te_ann,
                formula="std(r_p - r_b) * sqrt(P_ann)",
                annualization=ann_label,
            )
            if te_per == _ZERO:
                ir_m = _undefined(
                    "information_ratio",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Tracking error is zero; Information Ratio undefined.",
                    formula="mean(r_p - r_b) * sqrt(P_ann) / TE",
                    annualization=ann_label,
                )
            else:
                ir_m = _computed(
                    "information_ratio",
                    (mean_a / te_per) * sqrt_p,
                    formula="mean(r_p - r_b) * sqrt(P_ann) / TE",
                    annualization=ann_label,
                )

        # Beta & Alpha gated on sample size + non-zero benchmark variance + valid annualization
        if n_al < cfg.min_benchmark_observations_for_beta_alpha:
            beta_msg = (
                f"Beta/Alpha require >= {cfg.min_benchmark_observations_for_beta_alpha} aligned "
                f"observations; got {n_al}."
            )
            beta_m = _undefined(
                "beta",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                beta_msg,
                formula="cov(r_p, r_b) / var(r_b)",
            )
            alpha_m = _undefined(
                "alpha_annualized",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                beta_msg,
                formula="mean(r_p - r_f - beta * (r_b - r_f)) * P_ann",
                annualization=ann_label,
            )
        else:
            rps = [pt.strategy_return for pt in aligned_pts]
            rbs = [pt.benchmark_return for pt in aligned_pts]
            n_d = Decimal(n_al)
            denom_b = (
                Decimal(n_al - 1)
                if cfg.variance_method == SampleVarianceMethod.SAMPLE_N_MINUS_1
                else n_d
            )
            mean_rp = sum(rps, _ZERO) / n_d
            mean_rb = sum(rbs, _ZERO) / n_d
            cov_pb = (
                sum(
                    ((rp - mean_rp) * (rb - mean_rb) for rp, rb in zip(rps, rbs, strict=True)),
                    _ZERO,
                )
                / denom_b
            )
            var_b = sum(((rb - mean_rb) * (rb - mean_rb) for rb in rbs), _ZERO) / denom_b
            if var_b == _ZERO:
                beta_m = _undefined(
                    "beta",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Benchmark return variance is zero; beta undefined.",
                    formula="cov(r_p, r_b) / var(r_b)",
                )
                alpha_m = _undefined(
                    "alpha_annualized",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Benchmark return variance is zero; Jensen alpha undefined.",
                    formula="mean(r_p - r_f - beta * (r_b - r_f)) * P_ann",
                    annualization=ann_label,
                )
            else:
                beta_val = cov_pb / var_b
                beta_m = _computed(
                    "beta",
                    beta_val,
                    formula="cov(r_p, r_b) / var(r_b)",
                )
                if return_summary.annualization_suppressed or p_ann is None:
                    alpha_m = _undefined(
                        "alpha_annualized",
                        MetricAvailabilityStatus.UNDEFINED_SHORT_SAMPLE,
                        return_summary.suppression_reason or "Annualization suppressed for alpha.",
                        formula="mean(r_p - r_f - beta * (r_b - r_f)) * P_ann",
                        annualization=ann_label,
                    )
                else:
                    rf_per = cfg.risk_free_annual_rate / p_ann if p_ann > _ZERO else _ZERO
                    alpha_per = (mean_rp - rf_per) - beta_val * (mean_rb - rf_per)
                    alpha_m = _computed(
                        "alpha_annualized",
                        alpha_per * p_ann,
                        formula="(mean(r_p - r_f) - beta * mean(r_b - r_f)) * P_ann",
                        annualization=ann_label,
                    )

    return BenchmarkComparisonResult(
        benchmark_id=benchmark_config.benchmark_id,
        return_kind=benchmark_config.return_kind,
        currency=benchmark_config.currency,
        alignment_policy=benchmark_config.alignment_policy,
        aligned_period_count=n_al,
        unaligned_portfolio_period_count=unaligned_count,
        strategy_cumulative_aligned_return=strat_cum_m,
        benchmark_cumulative_return=bench_cum_m,
        cumulative_active_return=act_cum_m,
        tracking_error_annualized=te_m,
        information_ratio=ir_m,
        beta=beta_m,
        alpha_annualized=alpha_m,
        benchmark_max_drawdown=b_dd_m,
        relative_max_drawdown=rel_dd_m,
        points=tuple(aligned_pts),
        data_sources=tuple(sources_seen),
        warnings=tuple(dict.fromkeys(warnings)),
    )

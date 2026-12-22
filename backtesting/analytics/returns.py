"""Cash-flow-aware Time-Weighted Return (TWR), Modified Dietz & MWR (IRR) engine."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from backtesting.accounting.enums import CashEntryKind
from backtesting.accounting.models import CashLedgerEntry, EquityCurvePoint
from backtesting.analytics._common import (
    MAX_ANALYTICS_EQUITY_POINTS,
    decimal_pow,
    isolated_analytics_decimal_context,
    validate_analytics_utc,
)
from backtesting.analytics.enums import (
    AnalyticsWarningCode,
    AnnualizationConvention,
    FlowTimingAssumption,
    MetricAvailabilityStatus,
)
from backtesting.analytics.exceptions import (
    AnalyticsResourceLimitError,
    AnalyticsValidationError,
)
from backtesting.analytics.models import (
    AnalyticsConfig,
    CashFlowAwarePeriodReturn,
    MetricValue,
    MoneyWeightedReturnResult,
    ReturnSeriesSummary,
)

__all__ = ["compute_cash_flow_aware_returns", "resolve_annualization_periods"]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_DAY_SECONDS = Decimal("86400")
_ACT365_YEAR_SECONDS = Decimal(365 * 86_400)
_IRR_GRID: tuple[Decimal, ...] = (
    Decimal("-0.999"),
    Decimal("-0.99"),
    Decimal("-0.95"),
    Decimal("-0.90"),
    Decimal("-0.80"),
    Decimal("-0.60"),
    Decimal("-0.40"),
    Decimal("-0.20"),
    Decimal("-0.10"),
    Decimal("-0.05"),
    Decimal("0"),
    Decimal("0.05"),
    Decimal("0.10"),
    Decimal("0.25"),
    Decimal("0.50"),
    Decimal("1"),
    Decimal("2"),
    Decimal("5"),
    Decimal("10"),
    Decimal("25"),
    Decimal("100"),
    Decimal("500"),
    Decimal("999"),
)


def resolve_annualization_periods(config: AnalyticsConfig) -> Decimal | None:
    """Return configured periods-per-year multiplier, or None when annualization disabled."""
    conv = config.annualization_convention
    if conv == AnnualizationConvention.NONE:
        return None
    if conv == AnnualizationConvention.TRADING_252:
        return Decimal("252")
    if conv == AnnualizationConvention.ACT_365:
        return Decimal("365")
    if conv == AnnualizationConvention.CALENDAR_360:
        return Decimal("360")
    return config.custom_periods_per_year


def _undefined_metric(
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


def _computed_metric(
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


def _extract_external_flows(
    cash_entries: Sequence[CashLedgerEntry],
) -> tuple[tuple[datetime, Decimal], ...]:
    flows: list[tuple[datetime, Decimal]] = []
    for entry in cash_entries:
        if not isinstance(entry, CashLedgerEntry):
            raise AnalyticsValidationError("cash_entries items must be CashLedgerEntry.")
        if (
            entry.kind in {CashEntryKind.INITIAL_CAPITAL_DEPOSIT, CashEntryKind.CAPITAL_WITHDRAWAL}
            and entry.source_id != "account_initialization"
        ):
            flows.append((entry.event_timestamp_utc, entry.cash_delta))
    flows.sort(key=lambda p: p[0])
    return tuple(flows)


def _solve_money_weighted_irr(
    *,
    points: Sequence[EquityCurvePoint],
    external_flows: tuple[tuple[datetime, Decimal], ...],
) -> MoneyWeightedReturnResult:
    if len(points) < 2:
        return MoneyWeightedReturnResult(
            annualized_irr=_undefined_metric(
                "annualized_irr",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "At least 2 equity observations are required for Money-Weighted Return.",
                formula="sum(CF_i * (1 + r)^(-t_i)) = 0",
                annualization="ACT/365F",
            ),
            cash_flow_count=len(points),
            net_external_flows=_ZERO,
            total_investment_profit=_ZERO,
        )

    p0 = points[0]
    p_end = points[-1]
    span_sec = Decimal(int((p_end.as_of_utc - p0.as_of_utc).total_seconds()))
    net_ext = p_end.cumulative_net_external_flows - p0.cumulative_net_external_flows
    inv_profit = (p_end.total_equity - p0.total_equity) - net_ext

    if span_sec <= _ZERO:
        return MoneyWeightedReturnResult(
            annualized_irr=_undefined_metric(
                "annualized_irr",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "Zero elapsed time span prevents meaningful IRR annualization.",
                formula="sum(CF_i * (1 + r)^(-t_i)) = 0",
                annualization="ACT/365F",
            ),
            cash_flow_count=2 + len(external_flows),
            net_external_flows=net_ext,
            total_investment_profit=inv_profit,
        )

    if p0.total_equity <= _ZERO:
        return MoneyWeightedReturnResult(
            annualized_irr=_undefined_metric(
                "annualized_irr",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                "Initial equity <= 0 makes IRR investment outlay invalid.",
                formula="sum(CF_i * (1 + r)^(-t_i)) = 0",
                annualization="ACT/365F",
            ),
            cash_flow_count=2 + len(external_flows),
            net_external_flows=net_ext,
            total_investment_profit=inv_profit,
        )

    if p_end.total_equity <= _ZERO and net_ext <= _ZERO:
        return MoneyWeightedReturnResult(
            annualized_irr=_undefined_metric(
                "annualized_irr",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                "Total loss / non-positive terminal equity yields no finite real IRR > -100%.",
                formula="sum(CF_i * (1 + r)^(-t_i)) = 0",
                annualization="ACT/365F",
            ),
            cash_flow_count=2 + len(external_flows),
            net_external_flows=net_ext,
            total_investment_profit=inv_profit,
        )

    # Cash-flow signs from investor view: capital placed IN = negative, terminal OUT = positive
    with isolated_analytics_decimal_context():
        dated_cfs: list[tuple[Decimal, Decimal]] = [(_ZERO, -p0.total_equity)]
        post_start_count = 0
        for ts_f, delta in external_flows:
            if p0.as_of_utc < ts_f <= p_end.as_of_utc:
                tau = Decimal(int((ts_f - p0.as_of_utc).total_seconds())) / _ACT365_YEAR_SECONDS
                dated_cfs.append((tau, -delta))
                post_start_count += 1
        # Fallback synthesized aggregate external flow if caller omitted post-start cash flows
        if post_start_count == 0 and net_ext != _ZERO:
            tau_mid = (span_sec / Decimal("2")) / _ACT365_YEAR_SECONDS
            dated_cfs.append((tau_mid, -net_ext))
        dated_cfs.append((span_sec / _ACT365_YEAR_SECONDS, p_end.total_equity))

        # Fast analytical closed-form when exactly initial + terminal flows exist
        if len(dated_cfs) == 2 and p_end.total_equity > _ZERO:
            t_yrs = dated_cfs[1][0]
            irr_exact = (
                decimal_pow(
                    p_end.total_equity / p0.total_equity, _ONE / t_yrs, field_name="irr_ratio"
                )
                - _ONE
            )
            return MoneyWeightedReturnResult(
                annualized_irr=_computed_metric(
                    "annualized_irr",
                    irr_exact,
                    formula="(E_T / E_0)^(1 / T_years) - 1",
                    annualization="ACT/365F",
                ),
                cash_flow_count=2,
                net_external_flows=net_ext,
                total_investment_profit=inv_profit,
                solver_iterations=0,
                residual_at_root=_ZERO,
            )

        def _npv_and_deriv(rate: Decimal) -> tuple[Decimal, Decimal]:
            one_plus = _ONE + rate
            npv = _ZERO
            d_npv = _ZERO
            for tau, cf in dated_cfs:
                if tau == _ZERO:
                    npv += cf
                else:
                    disc = decimal_pow(one_plus, -tau, field_name="irr_disc")
                    term = cf * disc
                    npv += term
                    d_npv -= tau * term / one_plus
            return npv, d_npv

        brackets: list[tuple[Decimal, Decimal, Decimal, Decimal]] = []
        prev_r = _IRR_GRID[0]
        prev_v, _ = _npv_and_deriv(prev_r)
        if prev_v == _ZERO:
            return MoneyWeightedReturnResult(
                annualized_irr=_computed_metric(
                    "annualized_irr",
                    prev_r,
                    formula="NPV(r) = 0 across dated cash flows",
                    annualization="ACT/365F",
                ),
                cash_flow_count=len(dated_cfs),
                net_external_flows=net_ext,
                total_investment_profit=inv_profit,
                solver_iterations=1,
                residual_at_root=_ZERO,
            )
        for cur_r in _IRR_GRID[1:]:
            cur_v, _ = _npv_and_deriv(cur_r)
            if cur_v == _ZERO:
                return MoneyWeightedReturnResult(
                    annualized_irr=_computed_metric(
                        "annualized_irr",
                        cur_r,
                        formula="NPV(r) = 0 across dated cash flows",
                        annualization="ACT/365F",
                    ),
                    cash_flow_count=len(dated_cfs),
                    net_external_flows=net_ext,
                    total_investment_profit=inv_profit,
                    solver_iterations=1,
                    residual_at_root=_ZERO,
                )
            if (prev_v > _ZERO and cur_v < _ZERO) or (prev_v < _ZERO and cur_v > _ZERO):
                brackets.append((prev_r, cur_r, prev_v, cur_v))
            prev_r = cur_r
            prev_v = cur_v

        if len(brackets) != 1:
            msg = (
                "No IRR sign-change root found in (-99.9%, +99900%]."
                if len(brackets) == 0
                else f"Multiple IRR roots detected ({len(brackets)} sign changes); ambiguous MWR."
            )
            return MoneyWeightedReturnResult(
                annualized_irr=_undefined_metric(
                    "annualized_irr",
                    MetricAvailabilityStatus.UNDEFINED_CONVERGENCE_FAILURE,
                    msg,
                    formula="NPV(r) = 0 across dated cash flows",
                    annualization="ACT/365F",
                ),
                cash_flow_count=len(dated_cfs),
                net_external_flows=net_ext,
                total_investment_profit=inv_profit,
            )

        lo, hi, v_lo, _ = brackets[0]
        r_curr = (lo + hi) / Decimal("2")
        iters = 0
        res = _ZERO
        for _ in range(80):
            iters += 1
            res, deriv = _npv_and_deriv(r_curr)
            if abs(res) <= Decimal("1e-18") or (hi - lo) <= Decimal("1e-18"):
                break
            if (v_lo > _ZERO and res > _ZERO) or (v_lo < _ZERO and res < _ZERO):
                lo = r_curr
                v_lo = res
            else:
                hi = r_curr
            # Safeguarded Newton step inside [lo, hi]
            cand = r_curr - (res / deriv) if deriv != _ZERO else (lo + hi) / Decimal("2")
            r_curr = cand if lo < cand < hi else (lo + hi) / Decimal("2")

        final_res, _ = _npv_and_deriv(r_curr)
        scale = max(p0.total_equity, p_end.total_equity, Decimal("1"))
        if abs(final_res) > scale * Decimal("1e-8"):
            return MoneyWeightedReturnResult(
                annualized_irr=_undefined_metric(
                    "annualized_irr",
                    MetricAvailabilityStatus.UNDEFINED_CONVERGENCE_FAILURE,
                    f"IRR solver residual ({final_res}) exceeded convergence tolerance.",
                    formula="NPV(r) = 0 across dated cash flows",
                    annualization="ACT/365F",
                ),
                cash_flow_count=len(dated_cfs),
                net_external_flows=net_ext,
                total_investment_profit=inv_profit,
                solver_iterations=iters,
                residual_at_root=final_res,
            )

        return MoneyWeightedReturnResult(
            annualized_irr=_computed_metric(
                "annualized_irr",
                r_curr,
                formula="NPV(r) = 0 across dated cash flows",
                annualization="ACT/365F",
            ),
            cash_flow_count=len(dated_cfs),
            net_external_flows=net_ext,
            total_investment_profit=inv_profit,
            solver_iterations=iters,
            residual_at_root=final_res,
        )


def compute_cash_flow_aware_returns(
    equity_points: Sequence[EquityCurvePoint],
    *,
    config: AnalyticsConfig | None = None,
    cash_entries: Sequence[CashLedgerEntry] = (),
) -> ReturnSeriesSummary:
    """Compute cash-flow-neutral TWR, Modified Dietz sub-period returns, MWR & annualization."""
    cfg = config if config is not None else AnalyticsConfig()
    if isinstance(equity_points, (str, bytes)) or not isinstance(equity_points, Sequence):
        raise AnalyticsValidationError("equity_points must be a sequence of EquityCurvePoint.")
    if len(equity_points) > MAX_ANALYTICS_EQUITY_POINTS:
        raise AnalyticsResourceLimitError(
            f"equity_points ({len(equity_points)}) exceeds MAX_ANALYTICS_EQUITY_POINTS."
        )
    for idx, pt in enumerate(equity_points):
        if not isinstance(pt, EquityCurvePoint):
            raise AnalyticsValidationError(f"equity_points[{idx}] must be EquityCurvePoint.")
        validate_analytics_utc(pt.as_of_utc, f"equity_points[{idx}].as_of_utc")
        if idx > 0 and pt.as_of_utc <= equity_points[idx - 1].as_of_utc:
            raise AnalyticsValidationError(
                f"equity_points must be strictly chronological; duplicate/out-of-order at [{idx}] "
                f"({pt.as_of_utc.isoformat()} <= {equity_points[idx - 1].as_of_utc.isoformat()})."
            )

    ext_flows = _extract_external_flows(cash_entries)

    if len(equity_points) < 2:
        start_t = equity_points[0].as_of_utc if equity_points else None
        eq0 = equity_points[0].total_equity if equity_points else None
        mwr_empty = _solve_money_weighted_irr(points=equity_points, external_flows=ext_flows)
        reason = "At least 2 chronological equity marks are required to compute period returns."
        return ReturnSeriesSummary(
            observation_count=len(equity_points),
            period_count=0,
            start_utc=start_t,
            end_utc=start_t,
            calendar_days=_ZERO,
            initial_equity=eq0,
            final_equity=eq0,
            total_net_external_flows=(
                equity_points[0].cumulative_net_external_flows if equity_points else _ZERO
            ),
            total_investment_pnl=_ZERO,
            cumulative_twr_return=_undefined_metric(
                "cumulative_twr_return",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                formula="prod(1 + r_k) - 1",
            ),
            annualized_twr_return=_undefined_metric(
                "annualized_twr_return",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                formula="(1 + R_TWR)^(P_ann / N) - 1",
            ),
            mean_periodic_return=_undefined_metric(
                "mean_periodic_return",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                formula="sum(r_k) / N",
            ),
            best_period_return=_undefined_metric(
                "best_period_return",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                formula="max(r_k)",
            ),
            worst_period_return=_undefined_metric(
                "worst_period_return",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                formula="min(r_k)",
            ),
            money_weighted_return=mwr_empty,
            periods=(),
            annualization_suppressed=True,
            suppression_reason=reason,
            spacing_regular=True,
            ruin_reached=(eq0 is not None and eq0 <= _ZERO),
            warnings=(
                (AnalyticsWarningCode.ZERO_CASH_YIELD_ASSUMED,)
                if (not cfg.idle_cash_yield_included and cfg.risk_free_annual_rate == _ZERO)
                else ()
            ),
        )

    warnings: list[AnalyticsWarningCode] = []
    if not cfg.idle_cash_yield_included and cfg.risk_free_annual_rate == _ZERO:
        warnings.append(AnalyticsWarningCode.ZERO_CASH_YIELD_ASSUMED)

    p0 = equity_points[0]
    p_end = equity_points[-1]
    periods: list[CashFlowAwarePeriodReturn] = []
    valid_returns: list[Decimal] = []
    step_durations: list[Decimal] = []

    ruin_hit = p0.total_equity <= _ZERO
    wealth = _ONE if not ruin_hit else _ZERO
    cum_inv_pnl = _ZERO

    with isolated_analytics_decimal_context():
        for k in range(1, len(equity_points)):
            prev = equity_points[k - 1]
            curr = equity_points[k]
            el_sec = Decimal(int((curr.as_of_utc - prev.as_of_utc).total_seconds()))
            step_durations.append(el_sec)
            delta_f = curr.cumulative_net_external_flows - prev.cumulative_net_external_flows
            inv_gain = (curr.total_equity - prev.total_equity) - delta_f
            cum_inv_pnl += inv_gain

            # Compute Modified Dietz weighted capital base
            weighted_flow = _ZERO
            if delta_f != _ZERO:
                if cfg.flow_timing_assumption == FlowTimingAssumption.START_OF_PERIOD:
                    weighted_flow = delta_f
                elif cfg.flow_timing_assumption == FlowTimingAssumption.END_OF_PERIOD:
                    weighted_flow = _ZERO
                else:
                    matched_step_flows = [
                        (ts_f, df)
                        for ts_f, df in ext_flows
                        if prev.as_of_utc < ts_f <= curr.as_of_utc
                    ]
                    if matched_step_flows and el_sec > _ZERO:
                        for ts_f, df in matched_step_flows:
                            w_i = Decimal(int((curr.as_of_utc - ts_f).total_seconds())) / el_sec
                            weighted_flow += w_i * df
                    else:
                        # End-of-step flow default when timestamped entries are absent
                        weighted_flow = _ZERO

            cap_base = prev.total_equity + weighted_flow
            step_warns: list[str] = []
            if curr.unvalued_position_count > 0:
                step_warns.append(f"UNVALUED_POSITIONS_IN_MARK:{curr.unvalued_position_count}")
                if AnalyticsWarningCode.UNVALUED_POSITIONS_PRESENT not in warnings:
                    warnings.append(AnalyticsWarningCode.UNVALUED_POSITIONS_PRESENT)

            step_ret: Decimal | None = None
            step_ruin = False
            if not ruin_hit:
                if prev.total_equity <= _ZERO or cap_base <= _ZERO:
                    ruin_hit = True
                    step_ruin = True
                    wealth = _ZERO
                    step_warns.append("ACCOUNT_RUIN_NONPOSITIVE_CAPITAL_BASE")
                else:
                    raw_r = inv_gain / cap_base
                    if curr.total_equity <= _ZERO or (_ONE + raw_r) <= _ZERO:
                        step_ret = -_ONE
                        valid_returns.append(step_ret)
                        ruin_hit = True
                        step_ruin = True
                        wealth = _ZERO
                        step_warns.append("ACCOUNT_RUIN_REACHED_IN_PERIOD")
                    else:
                        step_ret = raw_r
                        valid_returns.append(step_ret)
                        wealth = wealth * (_ONE + step_ret)

            periods.append(
                CashFlowAwarePeriodReturn(
                    period_index=k,
                    start_utc=prev.as_of_utc,
                    end_utc=curr.as_of_utc,
                    elapsed_seconds=el_sec,
                    start_equity=prev.total_equity,
                    end_equity=curr.total_equity,
                    net_external_flow=delta_f,
                    dietz_capital_base=cap_base,
                    investment_gain=inv_gain,
                    period_return=step_ret,
                    cumulative_wealth_index=wealth if not ruin_hit else _ZERO,
                    cumulative_investment_pnl=cum_inv_pnl,
                    unvalued_position_count=curr.unvalued_position_count,
                    ruin_event=step_ruin,
                    warnings=tuple(step_warns),
                )
            )

        if ruin_hit and AnalyticsWarningCode.ACCOUNT_RUIN_REACHED not in warnings:
            warnings.append(AnalyticsWarningCode.ACCOUNT_RUIN_REACHED)

        total_span_sec = Decimal(int((p_end.as_of_utc - p0.as_of_utc).total_seconds()))
        cal_days = total_span_sec / _DAY_SECONDS
        total_net_ext = p_end.cumulative_net_external_flows - p0.cumulative_net_external_flows

        # Evaluate spacing regularity
        min_dt = min(step_durations)
        max_dt = max(step_durations)
        spacing_regular = min_dt > _ZERO and (max_dt / min_dt) <= cfg.irregular_spacing_max_ratio

        # Cumulative TWR & periodic summaries
        if not valid_returns and ruin_hit:
            cum_m = _undefined_metric(
                "cumulative_twr_return",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                "Initial or capital-base equity <= 0 precluded valid compounding.",
                formula="prod(1 + r_k) - 1",
            )
            mean_m = _undefined_metric(
                "mean_periodic_return",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                "No valid periodic returns due to non-positive equity.",
                formula="sum(r_k) / N",
            )
            best_m = _undefined_metric(
                "best_period_return",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                "No valid periodic returns due to non-positive equity.",
                formula="max(r_k)",
            )
            worst_m = _undefined_metric(
                "worst_period_return",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                "No valid periodic returns due to non-positive equity.",
                formula="min(r_k)",
            )
        else:
            cum_ret = wealth - _ONE
            cum_m = _computed_metric(
                "cumulative_twr_return",
                cum_ret,
                formula="prod(1 + r_k) - 1",
            )
            n_r = Decimal(len(valid_returns))
            mean_m = _computed_metric(
                "mean_periodic_return",
                sum(valid_returns, _ZERO) / n_r,
                formula="sum(r_k) / N",
            )
            best_m = _computed_metric(
                "best_period_return",
                max(valid_returns),
                formula="max(r_k)",
            )
            worst_m = _computed_metric(
                "worst_period_return",
                min(valid_returns),
                formula="min(r_k)",
            )

        # Annualized TWR with short-sample, irregularity, and ruin suppression guards
        p_ann = resolve_annualization_periods(cfg)
        ann_suppressed = False
        supp_reason: str | None = None
        ann_label = cfg.annualization_convention.value

        if ruin_hit:
            ann_suppressed = True
            supp_reason = "Annualized return suppressed after account ruin (equity <= 0)."
            ann_m = _undefined_metric(
                "annualized_twr_return",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                supp_reason,
                formula="(1 + R_TWR)^(P_ann / N) - 1",
                annualization=ann_label,
            )
        elif p_ann is None:
            ann_suppressed = True
            supp_reason = "Annualization disabled by AnnualizationConvention.NONE."
            ann_m = _undefined_metric(
                "annualized_twr_return",
                MetricAvailabilityStatus.UNDEFINED_SHORT_SAMPLE,
                supp_reason,
                formula="(1 + R_TWR)^(P_ann / N) - 1",
                annualization=ann_label,
            )
        elif (
            cal_days < Decimal(cfg.min_annualization_calendar_days)
            or len(valid_returns) < cfg.min_annualization_observations
        ):
            ann_suppressed = True
            supp_reason = (
                f"Sample span ({cal_days}d, {len(valid_returns)} periods) below minimum "
                f"({cfg.min_annualization_calendar_days}d, {cfg.min_annualization_observations})."
            )
            warnings.append(AnalyticsWarningCode.ANNUALIZATION_SUPPRESSED_SHORT_WINDOW)
            ann_m = _undefined_metric(
                "annualized_twr_return",
                MetricAvailabilityStatus.UNDEFINED_SHORT_SAMPLE,
                supp_reason,
                formula="(1 + R_TWR)^(P_ann / N) - 1",
                annualization=ann_label,
            )
        elif cfg.enforce_regular_cadence_for_annualization and not spacing_regular:
            ann_suppressed = True
            supp_reason = (
                f"Irregular observation spacing ratio ({max_dt}/{min_dt}) exceeds limit "
                f"({cfg.irregular_spacing_max_ratio})."
            )
            warnings.append(AnalyticsWarningCode.ANNUALIZATION_SUPPRESSED_IRREGULAR)
            ann_m = _undefined_metric(
                "annualized_twr_return",
                MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE,
                supp_reason,
                formula="(1 + R_TWR)^(P_ann / N) - 1",
                annualization=ann_label,
            )
        else:
            if cfg.annualization_convention in {
                AnnualizationConvention.ACT_365,
                AnnualizationConvention.CALENDAR_360,
            }:
                exp_pow = p_ann / cal_days
            else:
                exp_pow = p_ann / Decimal(len(valid_returns))
            ann_val = decimal_pow(wealth, exp_pow, field_name="twr_wealth") - _ONE
            ann_m = _computed_metric(
                "annualized_twr_return",
                ann_val,
                formula="(1 + R_TWR)^(P_ann / N) - 1",
                annualization=ann_label,
            )

    mwr = _solve_money_weighted_irr(points=equity_points, external_flows=ext_flows)

    return ReturnSeriesSummary(
        observation_count=len(equity_points),
        period_count=len(periods),
        start_utc=p0.as_of_utc,
        end_utc=p_end.as_of_utc,
        calendar_days=cal_days,
        initial_equity=p0.total_equity,
        final_equity=p_end.total_equity,
        total_net_external_flows=total_net_ext,
        total_investment_pnl=cum_inv_pnl,
        cumulative_twr_return=cum_m,
        annualized_twr_return=ann_m,
        mean_periodic_return=mean_m,
        best_period_return=best_m,
        worst_period_return=worst_m,
        money_weighted_return=mwr,
        periods=tuple(periods),
        annualization_suppressed=ann_suppressed,
        suppression_reason=supp_reason,
        spacing_regular=spacing_regular,
        ruin_reached=ruin_hit,
        warnings=tuple(dict.fromkeys(warnings)),
    )

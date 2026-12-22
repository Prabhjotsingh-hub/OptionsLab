"""Trade statistics, P&L attribution, volatility & risk-adjusted ratio engine."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from backtesting.accounting.enums import (
    MarginBreachState,
    SettlementOutcomeKind,
    TradeKind,
)
from backtesting.accounting.models import (
    AccountingSnapshot,
    EquityCurvePoint,
)
from backtesting.analytics._common import (
    MAX_ANALYTICS_TRADES,
    decimal_sqrt,
    isolated_analytics_decimal_context,
)
from backtesting.analytics.enums import (
    AnalyticsWarningCode,
    MetricAvailabilityStatus,
    SampleVarianceMethod,
    TradeAggregationLevel,
)
from backtesting.analytics.exceptions import (
    AnalyticsResourceLimitError,
    AnalyticsValidationError,
)
from backtesting.analytics.models import (
    AnalyticsConfig,
    DrawdownSummary,
    MetricValue,
    ReturnSeriesSummary,
    RiskAdjustedPerformanceSummary,
    TradeStatisticsSummary,
)
from backtesting.analytics.returns import resolve_annualization_periods
from core.risk import compute_empirical_var_es

__all__ = ["compute_risk_adjusted_metrics", "compute_trade_statistics"]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_THREE = Decimal("3")
_HALF = Decimal("0.5")

_BREACH_ORDER: dict[MarginBreachState, int] = {
    MarginBreachState.NORMAL: 0,
    MarginBreachState.WARNING: 1,
    MarginBreachState.BREACH: 2,
    MarginBreachState.RESTRICTED: 3,
    MarginBreachState.LIQUIDATION_REQUIRED: 4,
    MarginBreachState.BANKRUPT_STOP_OUT: 5,
}


def _computed(
    name: str,
    value: Decimal,
    *,
    unit: str,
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
    unit: str,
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


def compute_trade_statistics(
    snapshot: AccountingSnapshot,
    *,
    config: AnalyticsConfig | None = None,
) -> TradeStatisticsSummary:
    """Compute exact P&L attribution, transaction fees, expiry outcomes & trade stats."""
    if not isinstance(snapshot, AccountingSnapshot):
        raise AnalyticsValidationError("snapshot must be AccountingSnapshot.")
    cfg = config if config is not None else AnalyticsConfig()

    trades = snapshot.trade_entries
    if len(trades) > MAX_ANALYTICS_TRADES:
        raise AnalyticsResourceLimitError(
            f"trade_entries ({len(trades)}) exceeds MAX_ANALYTICS_TRADES ({MAX_ANALYTICS_TRADES})."
        )

    realized_entries = [
        t for t in trades if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
    ]

    with isolated_analytics_decimal_context():
        if cfg.trade_aggregation_level == TradeAggregationLevel.FILL_CLOSE_EVENT:
            grouped: dict[str, Decimal] = {}
            group_order: list[str] = []
            for idx, tr in enumerate(realized_entries):
                key = tr.close_fill_id or f"unlinked_{idx}_{tr.trade_id}"
                if key not in grouped:
                    grouped[key] = _ZERO
                    group_order.append(key)
                grouped[key] += tr.net_realized_pnl
            net_pnls = [grouped[k] for k in group_order]
        else:
            net_pnls = [tr.net_realized_pnl for tr in realized_entries]

        wins = [p for p in net_pnls if p > _ZERO]
        losses = [p for p in net_pnls if p < _ZERO]
        breakevens = [p for p in net_pnls if p == _ZERO]

        n_closed = len(net_pnls)
        n_win = len(wins)
        n_loss = len(losses)

        max_win_streak = 0
        max_loss_streak = 0
        cur_w = 0
        cur_l = 0
        for p in net_pnls:
            if p > _ZERO:
                cur_w += 1
                cur_l = 0
                if cur_w > max_win_streak:
                    max_win_streak = cur_w
            elif p < _ZERO:
                cur_l += 1
                cur_w = 0
                if cur_l > max_loss_streak:
                    max_loss_streak = cur_l
            else:
                cur_w = 0
                cur_l = 0

        if n_closed == 0:
            win_rate_m = _undefined(
                "win_rate",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No closed trades or settled expiries recorded.",
                unit="ratio",
                formula="winning_trades / total_closed_trades",
            )
            loss_rate_m = _undefined(
                "loss_rate",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No closed trades or settled expiries recorded.",
                unit="ratio",
                formula="losing_trades / total_closed_trades",
            )
            exp_m = _undefined(
                "expectancy_per_trade",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No closed trades or settled expiries recorded.",
                unit="currency",
                formula="sum(net_realized_pnl) / total_closed_trades",
            )
        else:
            n_dec = Decimal(n_closed)
            win_rate_m = _computed(
                "win_rate",
                Decimal(n_win) / n_dec,
                unit="ratio",
                formula="winning_trades / total_closed_trades",
            )
            loss_rate_m = _computed(
                "loss_rate",
                Decimal(n_loss) / n_dec,
                unit="ratio",
                formula="losing_trades / total_closed_trades",
            )
            exp_m = _computed(
                "expectancy_per_trade",
                sum(net_pnls, _ZERO) / n_dec,
                unit="currency",
                formula="sum(net_realized_pnl) / total_closed_trades",
            )

        if n_win == 0:
            avg_win_m = _undefined(
                "average_winner",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No winning closed trades.",
                unit="currency",
                formula="sum(winning_net_pnls) / winning_trades",
            )
        else:
            avg_win_val = sum(wins, _ZERO) / Decimal(n_win)
            avg_win_m = _computed(
                "average_winner",
                avg_win_val,
                unit="currency",
                formula="sum(winning_net_pnls) / winning_trades",
            )

        if n_loss == 0:
            avg_loss_m = _undefined(
                "average_loser",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No losing closed trades.",
                unit="currency",
                formula="sum(losing_net_pnls) / losing_trades",
            )
        else:
            avg_loss_val = sum(losses, _ZERO) / Decimal(n_loss)
            avg_loss_m = _computed(
                "average_loser",
                avg_loss_val,
                unit="currency",
                formula="sum(losing_net_pnls) / losing_trades",
            )

        if (
            n_win > 0
            and n_loss > 0
            and avg_loss_m.value is not None
            and avg_win_m.value is not None
        ):
            payoff_m = _computed(
                "payoff_ratio",
                avg_win_m.value / abs(avg_loss_m.value),
                unit="ratio",
                formula="average_winner / abs(average_loser)",
            )
        else:
            payoff_m = _undefined(
                "payoff_ratio",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
                if n_loss == 0 and n_closed > 0
                else MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "Payoff ratio requires both at least 1 winning and 1 losing closed trade.",
                unit="ratio",
                formula="average_winner / abs(average_loser)",
            )

        sum_wins = sum(wins, _ZERO)
        sum_losses_abs = abs(sum(losses, _ZERO))
        if n_closed == 0:
            pf_m = _undefined(
                "profit_factor",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No closed trades recorded.",
                unit="ratio",
                formula="sum(winning_net_pnls) / abs(sum(losing_net_pnls))",
            )
        elif sum_losses_abs == _ZERO:
            pf_m = _undefined(
                "profit_factor",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                "Zero gross losing trades; profit factor denominator is zero.",
                unit="ratio",
                formula="sum(winning_net_pnls) / abs(sum(losing_net_pnls))",
            )
        else:
            pf_m = _computed(
                "profit_factor",
                sum_wins / sum_losses_abs,
                unit="ratio",
                formula="sum(winning_net_pnls) / abs(sum(losing_net_pnls))",
            )

        realized_gross = snapshot.cumulative_realized_gross_pnl
        realized_net = snapshot.cumulative_realized_net_pnl
        unrealized_gross = snapshot.total_unrealized_gross_pnl
        open_lot_fees = sum(
            (lot.remaining_entry_fee_allocated for lot in snapshot.open_lots), _ZERO
        )
        total_pnl = (
            realized_gross
            + unrealized_gross
            + snapshot.cumulative_funding_net
            - snapshot.cumulative_fees_charged
        )

        if realized_gross == _ZERO:
            fee_drag_m = _undefined(
                "fee_drag_on_gross_realized_pnl",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                "Zero gross realized P&L prevents relative fee-drag ratio.",
                unit="ratio",
                formula="total_fees_and_taxes / abs(gross_realized_pnl)",
            )
        else:
            fee_drag_m = _computed(
                "fee_drag_on_gross_realized_pnl",
                snapshot.cumulative_fees_charged / abs(realized_gross),
                unit="ratio",
                formula="total_fees_and_taxes / abs(gross_realized_pnl)",
            )

        fill_entries = [e for e in snapshot.order_fill_entries if e.fill_id is not None]
        turnover = sum((e.gross_notional_value for e in fill_entries), _ZERO)
        expiry_net = sum((s.net_settlement_cash_flow for s in snapshot.settlement_records), _ZERO)

        s_counts = dict.fromkeys(SettlementOutcomeKind, 0)
        for srec in snapshot.settlement_records:
            s_counts[srec.outcome_kind] = s_counts.get(srec.outcome_kind, 0) + 1

    return TradeStatisticsSummary(
        aggregation_level=cfg.trade_aggregation_level,
        total_order_fill_events=len(fill_entries),
        total_closed_trades=n_closed,
        open_lot_count=len(snapshot.open_lots),
        winning_trades=n_win,
        losing_trades=n_loss,
        breakeven_trades=len(breakevens),
        gross_realized_pnl=realized_gross,
        net_realized_pnl=realized_net,
        unrealized_gross_pnl=unrealized_gross,
        total_pnl=total_pnl,
        total_fees_and_taxes=snapshot.cumulative_fees_charged,
        realized_fees_allocated=snapshot.cumulative_realized_fees,
        open_lot_fees_unallocated=open_lot_fees,
        cumulative_financing_net=snapshot.cumulative_funding_net,
        total_gross_turnover=turnover,
        expiry_cash_settlement_net=expiry_net,
        expired_worthless_count=s_counts[SettlementOutcomeKind.EXPIRED_WORTHLESS],
        cash_settled_exercised_count=s_counts[SettlementOutcomeKind.CASH_SETTLED_EXERCISED],
        cash_settled_assigned_count=s_counts[SettlementOutcomeKind.CASH_SETTLED_ASSIGNED],
        physical_delivery_liquidated_count=s_counts[
            SettlementOutcomeKind.PHYSICAL_DELIVERY_T1_LIQUIDATED
        ],
        auto_squared_off_count=s_counts[SettlementOutcomeKind.AUTO_SQUARED_OFF_PRE_EXPIRY],
        unsettled_expiry_count=s_counts[SettlementOutcomeKind.UNSETTLED_MISSING_PRICE],
        win_rate=win_rate_m,
        loss_rate=loss_rate_m,
        average_winner=avg_win_m,
        average_loser=avg_loss_m,
        payoff_ratio=payoff_m,
        expectancy_per_trade=exp_m,
        profit_factor=pf_m,
        largest_win=max(wins) if wins else None,
        largest_loss=min(losses) if losses else None,
        max_consecutive_wins=max_win_streak,
        max_consecutive_losses=max_loss_streak,
        fee_drag_on_gross_realized_pnl=fee_drag_m,
    )


def compute_risk_adjusted_metrics(
    *,
    return_summary: ReturnSeriesSummary,
    drawdown_summary: DrawdownSummary,
    equity_points: Sequence[EquityCurvePoint] = (),
    config: AnalyticsConfig | None = None,
) -> RiskAdjustedPerformanceSummary:
    """Compute volatility, downside risk, Sharpe, Sortino, Calmar, higher moments & VaR/ES."""
    cfg = config if config is not None else AnalyticsConfig()
    warnings: list[AnalyticsWarningCode] = list(return_summary.warnings)
    p_ann = resolve_annualization_periods(cfg)
    ann_label = cfg.annualization_convention.value

    rets = [p.period_return for p in return_summary.periods if p.period_return is not None]
    n = len(rets)

    with isolated_analytics_decimal_context():
        # Collateral utilization & worst breach state from equity curve
        util_samples: list[Decimal] = []
        worst_breach = MarginBreachState.NORMAL
        for pt in equity_points:
            if _BREACH_ORDER[pt.breach_state] > _BREACH_ORDER[worst_breach]:
                worst_breach = pt.breach_state
            if pt.total_equity > _ZERO:
                util_samples.append(pt.blocked_collateral / pt.total_equity)
        if util_samples:
            mean_util_m = _computed(
                "mean_collateral_utilization_ratio",
                sum(util_samples, _ZERO) / Decimal(len(util_samples)),
                unit="ratio",
                formula="mean(blocked_collateral_t / total_equity_t)",
            )
            max_util_m = _computed(
                "max_collateral_utilization_ratio",
                max(util_samples),
                unit="ratio",
                formula="max(blocked_collateral_t / total_equity_t)",
            )
        else:
            mean_util_m = _undefined(
                "mean_collateral_utilization_ratio",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No positive-equity MTM marks available for utilization calculation.",
                unit="ratio",
                formula="mean(blocked_collateral_t / total_equity_t)",
            )
            max_util_m = _undefined(
                "max_collateral_utilization_ratio",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "No positive-equity MTM marks available for utilization calculation.",
                unit="ratio",
                formula="max(blocked_collateral_t / total_equity_t)",
            )

        if return_summary.ruin_reached and n < 2:
            ruin_reason = "Metrics undefined following non-positive equity / account ruin."
            return RiskAdjustedPerformanceSummary(
                periodic_volatility=_undefined(
                    "periodic_volatility",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="sqrt(var(r_k))",
                ),
                annualized_volatility=_undefined(
                    "annualized_volatility",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="sigma_p * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                periodic_downside_deviation=_undefined(
                    "periodic_downside_deviation",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="sqrt(mean(min(0, r_k - MAR)^2))",
                ),
                annualized_downside_deviation=_undefined(
                    "annualized_downside_deviation",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="sigma_down * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                sharpe_ratio=_undefined(
                    "sharpe_ratio",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="(mean(r_ex) / sigma_ex) * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                sortino_ratio=_undefined(
                    "sortino_ratio",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="(mean(r_ex) / sigma_down) * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                calmar_ratio=_undefined(
                    "calmar_ratio",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="CAGR / max_drawdown_fraction",
                    annualization=ann_label,
                ),
                sample_skewness=_undefined(
                    "sample_skewness",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="Fisher-Pearson skewness",
                ),
                excess_kurtosis=_undefined(
                    "excess_kurtosis",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="Fisher sample excess kurtosis",
                ),
                empirical_var_95_loss=_undefined(
                    "empirical_var_95_loss",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="EmpiricalVaR(0.95, -r_k)",
                ),
                empirical_es_95_loss=_undefined(
                    "empirical_es_95_loss",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="EmpiricalES(0.95, -r_k)",
                ),
                empirical_var_99_loss=_undefined(
                    "empirical_var_99_loss",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="EmpiricalVaR(0.99, -r_k)",
                ),
                empirical_es_99_loss=_undefined(
                    "empirical_es_99_loss",
                    MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                    ruin_reason,
                    unit="ratio",
                    formula="EmpiricalES(0.99, -r_k)",
                ),
                mean_collateral_utilization_ratio=mean_util_m,
                max_collateral_utilization_ratio=max_util_m,
                worst_margin_breach_state=worst_breach,
                warnings=tuple(dict.fromkeys(warnings)),
            )

        if n < 2:
            ins_reason = f"Requires >= 2 periodic returns; received {n}."
            return RiskAdjustedPerformanceSummary(
                periodic_volatility=_undefined(
                    "periodic_volatility",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="sqrt(var(r_k))",
                ),
                annualized_volatility=_undefined(
                    "annualized_volatility",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="sigma_p * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                periodic_downside_deviation=_undefined(
                    "periodic_downside_deviation",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="sqrt(mean(min(0, r_k - MAR)^2))",
                ),
                annualized_downside_deviation=_undefined(
                    "annualized_downside_deviation",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="sigma_down * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                sharpe_ratio=_undefined(
                    "sharpe_ratio",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="(mean(r_ex) / sigma_ex) * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                sortino_ratio=_undefined(
                    "sortino_ratio",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="(mean(r_ex) / sigma_down) * sqrt(P_ann)",
                    annualization=ann_label,
                ),
                calmar_ratio=_undefined(
                    "calmar_ratio",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="CAGR / max_drawdown_fraction",
                    annualization=ann_label,
                ),
                sample_skewness=_undefined(
                    "sample_skewness",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="Fisher-Pearson skewness",
                ),
                excess_kurtosis=_undefined(
                    "excess_kurtosis",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="Fisher sample excess kurtosis",
                ),
                empirical_var_95_loss=_undefined(
                    "empirical_var_95_loss",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="EmpiricalVaR(0.95, -r_k)",
                ),
                empirical_es_95_loss=_undefined(
                    "empirical_es_95_loss",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="EmpiricalES(0.95, -r_k)",
                ),
                empirical_var_99_loss=_undefined(
                    "empirical_var_99_loss",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="EmpiricalVaR(0.99, -r_k)",
                ),
                empirical_es_99_loss=_undefined(
                    "empirical_es_99_loss",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    ins_reason,
                    unit="ratio",
                    formula="EmpiricalES(0.99, -r_k)",
                ),
                mean_collateral_utilization_ratio=mean_util_m,
                max_collateral_utilization_ratio=max_util_m,
                worst_margin_breach_state=worst_breach,
                warnings=tuple(dict.fromkeys(warnings)),
            )

        # Periodic volatility
        mean_r = sum(rets, _ZERO) / Decimal(n)
        denom_v = (
            Decimal(n - 1)
            if cfg.variance_method == SampleVarianceMethod.SAMPLE_N_MINUS_1
            else Decimal(n)
        )
        sq_devs = [((r - mean_r) * (r - mean_r)) for r in rets]
        var_p = sum(sq_devs, _ZERO) / denom_v
        vol_p = decimal_sqrt(var_p, field_name="periodic_variance")
        vol_p_m = _computed(
            "periodic_volatility",
            vol_p,
            unit="ratio",
            formula="sqrt(var(r_k))",
        )

        # Periodic downside deviation relative to MAR
        mar = cfg.downside_mar_periodic
        downside_sq: list[Decimal] = []
        neg_cnt = 0
        for r in rets:
            diff = r - mar
            if diff < _ZERO:
                neg_cnt += 1
                downside_sq.append(diff * diff)
            else:
                downside_sq.append(_ZERO)
        dd_dev = decimal_sqrt(sum(downside_sq, _ZERO) / Decimal(n), field_name="downside_var")

        if neg_cnt < cfg.min_downside_observations_for_sortino:
            down_p_m = _undefined(
                "periodic_downside_deviation",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                f"Negative-deviation observations ({neg_cnt}) < minimum "
                f"({cfg.min_downside_observations_for_sortino}).",
                unit="ratio",
                formula="sqrt(mean(min(0, r_k - MAR)^2))",
            )
        else:
            down_p_m = _computed(
                "periodic_downside_deviation",
                dd_dev,
                unit="ratio",
                formula="sqrt(mean(min(0, r_k - MAR)^2))",
            )

        # Excess return stream
        rf_per = (
            cfg.risk_free_annual_rate / p_ann if (p_ann is not None and p_ann > _ZERO) else _ZERO
        )
        mean_ex = mean_r - rf_per

        # Annualized Volatility, Sharpe & Sortino gating
        if return_summary.ruin_reached:
            ruin_msg = "Account ruin reached; risk-adjusted ratios undefined."
            ann_vol_m = _undefined(
                "annualized_volatility",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                ruin_msg,
                unit="ratio",
                formula="sigma_p * sqrt(P_ann)",
                annualization=ann_label,
            )
            ann_down_m = _undefined(
                "annualized_downside_deviation",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                ruin_msg,
                unit="ratio",
                formula="sigma_down * sqrt(P_ann)",
                annualization=ann_label,
            )
            sharpe_m = _undefined(
                "sharpe_ratio",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                ruin_msg,
                unit="ratio",
                formula="(mean(r_ex) / sigma_p) * sqrt(P_ann)",
                annualization=ann_label,
            )
            sortino_m = _undefined(
                "sortino_ratio",
                MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN,
                ruin_msg,
                unit="ratio",
                formula="(mean(r_ex) / sigma_down) * sqrt(P_ann)",
                annualization=ann_label,
            )
        elif return_summary.annualization_suppressed or p_ann is None:
            sup_status = (
                MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE
                if not return_summary.spacing_regular
                and cfg.enforce_regular_cadence_for_annualization
                else MetricAvailabilityStatus.UNDEFINED_SHORT_SAMPLE
            )
            sup_msg = return_summary.suppression_reason or "Annualization suppressed."
            ann_vol_m = _undefined(
                "annualized_volatility",
                sup_status,
                sup_msg,
                unit="ratio",
                formula="sigma_p * sqrt(P_ann)",
                annualization=ann_label,
            )
            ann_down_m = _undefined(
                "annualized_downside_deviation",
                sup_status,
                sup_msg,
                unit="ratio",
                formula="sigma_down * sqrt(P_ann)",
                annualization=ann_label,
            )
            sharpe_m = _undefined(
                "sharpe_ratio",
                sup_status,
                sup_msg,
                unit="ratio",
                formula="(mean(r_ex) / sigma_p) * sqrt(P_ann)",
                annualization=ann_label,
            )
            sortino_m = _undefined(
                "sortino_ratio",
                sup_status,
                sup_msg,
                unit="ratio",
                formula="(mean(r_ex) / sigma_down) * sqrt(P_ann)",
                annualization=ann_label,
            )
        else:
            sqrt_p = decimal_sqrt(p_ann, field_name="p_ann")
            ann_vol_m = _computed(
                "annualized_volatility",
                vol_p * sqrt_p,
                unit="ratio",
                formula="sigma_p * sqrt(P_ann)",
                annualization=ann_label,
            )
            if vol_p == _ZERO:
                sharpe_m = _undefined(
                    "sharpe_ratio",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Periodic return volatility is zero; Sharpe ratio undefined.",
                    unit="ratio",
                    formula="(mean(r_ex) / sigma_p) * sqrt(P_ann)",
                    annualization=ann_label,
                )
            else:
                sharpe_m = _computed(
                    "sharpe_ratio",
                    (mean_ex / vol_p) * sqrt_p,
                    unit="ratio",
                    formula="(mean(r_ex) / sigma_p) * sqrt(P_ann)",
                    annualization=ann_label,
                )

            if down_p_m.status != MetricAvailabilityStatus.COMPUTED or down_p_m.value is None:
                ann_down_m = _undefined(
                    "annualized_downside_deviation",
                    down_p_m.status,
                    down_p_m.reason or "Insufficient negative observations.",
                    unit="ratio",
                    formula="sigma_down * sqrt(P_ann)",
                    annualization=ann_label,
                )
                sortino_m = _undefined(
                    "sortino_ratio",
                    down_p_m.status,
                    down_p_m.reason or "Insufficient negative observations.",
                    unit="ratio",
                    formula="(mean(r_ex) / sigma_down) * sqrt(P_ann)",
                    annualization=ann_label,
                )
            else:
                ann_down_m = _computed(
                    "annualized_downside_deviation",
                    down_p_m.value * sqrt_p,
                    unit="ratio",
                    formula="sigma_down * sqrt(P_ann)",
                    annualization=ann_label,
                )
                if down_p_m.value == _ZERO:
                    sortino_m = _undefined(
                        "sortino_ratio",
                        MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                        "Downside deviation is zero; Sortino ratio undefined.",
                        unit="ratio",
                        formula="(mean(r_ex) / sigma_down) * sqrt(P_ann)",
                        annualization=ann_label,
                    )
                else:
                    sortino_m = _computed(
                        "sortino_ratio",
                        (mean_ex / down_p_m.value) * sqrt_p,
                        unit="ratio",
                        formula="(mean(r_ex) / sigma_down) * sqrt(P_ann)",
                        annualization=ann_label,
                    )

        # Calmar ratio (requires annualized return, sample >= min_calmar_calendar_days & MDD > 0)
        ann_ret = return_summary.annualized_twr_return
        mdd = drawdown_summary.max_drawdown_fraction
        if ann_ret.status != MetricAvailabilityStatus.COMPUTED or ann_ret.value is None:
            calmar_m = _undefined(
                "calmar_ratio",
                ann_ret.status,
                ann_ret.reason or "Annualized return unavailable.",
                unit="ratio",
                formula="CAGR / max_drawdown_fraction",
                annualization=ann_label,
            )
        elif return_summary.calendar_days < Decimal(cfg.min_calmar_calendar_days):
            calmar_m = _undefined(
                "calmar_ratio",
                MetricAvailabilityStatus.UNDEFINED_SHORT_SAMPLE,
                f"Calmar ratio requires >= {cfg.min_calmar_calendar_days} calendar days "
                f"(got {return_summary.calendar_days}).",
                unit="ratio",
                formula="CAGR / max_drawdown_fraction",
                annualization=ann_label,
            )
        elif mdd.value is None or mdd.value == _ZERO:
            calmar_m = _undefined(
                "calmar_ratio",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                "Maximum drawdown is zero; Calmar ratio undefined.",
                unit="ratio",
                formula="CAGR / max_drawdown_fraction",
                annualization=ann_label,
            )
        else:
            calmar_m = _computed(
                "calmar_ratio",
                ann_ret.value / mdd.value,
                unit="ratio",
                formula="CAGR / max_drawdown_fraction",
                annualization=ann_label,
            )

        # Higher moments: Skewness & Excess Kurtosis
        if n < 4:
            skew_m = _undefined(
                "sample_skewness",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                f"Adjusted sample skewness requires >= 4 periods; got {n}.",
                unit="ratio",
                formula="Fisher-Pearson G1 skewness",
            )
            kurt_m = _undefined(
                "excess_kurtosis",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                f"Adjusted sample excess kurtosis requires >= 4 periods; got {n}.",
                unit="ratio",
                formula="Fisher G2 excess kurtosis",
            )
        elif vol_p == _ZERO:
            skew_m = _undefined(
                "sample_skewness",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                "Return variance is zero; skewness undefined.",
                unit="ratio",
                formula="Fisher-Pearson G1 skewness",
            )
            kurt_m = _undefined(
                "excess_kurtosis",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                "Return variance is zero; excess kurtosis undefined.",
                unit="ratio",
                formula="Fisher G2 excess kurtosis",
            )
        else:
            n_d = Decimal(n)
            m2 = sum(((r - mean_r) ** 2 for r in rets), _ZERO) / n_d
            m3 = sum(((r - mean_r) ** 3 for r in rets), _ZERO) / n_d
            m4 = sum(((r - mean_r) ** 4 for r in rets), _ZERO) / n_d
            sigma_pop = decimal_sqrt(m2, field_name="pop_var")
            if sigma_pop == _ZERO or m2 == _ZERO:
                skew_m = _undefined(
                    "sample_skewness",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Population variance is zero.",
                    unit="ratio",
                    formula="Fisher-Pearson G1 skewness",
                )
                kurt_m = _undefined(
                    "excess_kurtosis",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Population variance is zero.",
                    unit="ratio",
                    formula="Fisher G2 excess kurtosis",
                )
            else:
                adj_skew = decimal_sqrt(n_d * (n_d - _ONE), field_name="skew_n") / (n_d - _TWO)
                skew_val = adj_skew * (m3 / (sigma_pop * sigma_pop * sigma_pop))
                raw_kurt = m4 / (m2 * m2)
                kurt_val = ((n_d - _ONE) / ((n_d - _TWO) * (n_d - _THREE))) * (
                    (n_d + _ONE) * (raw_kurt - _THREE) + Decimal("6")
                )
                skew_m = _computed(
                    "sample_skewness",
                    skew_val,
                    unit="ratio",
                    formula="Fisher-Pearson G1 skewness",
                )
                kurt_m = _computed(
                    "excess_kurtosis",
                    kurt_val,
                    unit="ratio",
                    formula="Fisher G2 excess kurtosis",
                )
                if abs(skew_val) > _HALF or kurt_val > _THREE:
                    warnings.append(AnalyticsWarningCode.NON_GAUSSIAN_OPTIONS_SKEW)

        # Empirical 95% & 99% VaR / ES via Phase 8 core engine (loss = -return)
        losses = [-r for r in rets]
        var95_res = compute_empirical_var_es(losses, Decimal("0.95"))
        var99_res = compute_empirical_var_es(losses, Decimal("0.99"))

        var95_m = _computed(
            "empirical_var_95_loss",
            var95_res.var_loss,
            unit="ratio",
            formula="EmpiricalVaR(0.95, -r_k)",
        )
        es95_m = _computed(
            "empirical_es_95_loss",
            var95_res.expected_shortfall_loss,
            unit="ratio",
            formula="EmpiricalES(0.95, -r_k)",
        )
        var99_m = _computed(
            "empirical_var_99_loss",
            var99_res.var_loss,
            unit="ratio",
            formula="EmpiricalVaR(0.99, -r_k)",
        )
        es99_m = _computed(
            "empirical_es_99_loss",
            var99_res.expected_shortfall_loss,
            unit="ratio",
            formula="EmpiricalES(0.99, -r_k)",
        )

    return RiskAdjustedPerformanceSummary(
        periodic_volatility=vol_p_m,
        annualized_volatility=ann_vol_m,
        periodic_downside_deviation=down_p_m,
        annualized_downside_deviation=ann_down_m,
        sharpe_ratio=sharpe_m,
        sortino_ratio=sortino_m,
        calmar_ratio=calmar_m,
        sample_skewness=skew_m,
        excess_kurtosis=kurt_m,
        empirical_var_95_loss=var95_m,
        empirical_es_95_loss=es95_m,
        empirical_var_99_loss=var99_m,
        empirical_es_99_loss=es99_m,
        mean_collateral_utilization_ratio=mean_util_m,
        max_collateral_utilization_ratio=max_util_m,
        worst_margin_breach_state=worst_breach,
        warnings=tuple(dict.fromkeys(warnings)),
    )

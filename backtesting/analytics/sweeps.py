"""Deterministic bounded execution-friction sweep and cost-stress engines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from backtesting.accounting.enums import MarginBreachPolicy, PhysicalExpirySettlementMode
from backtesting.accounting.ledgers import FourLedgerAccountant
from backtesting.accounting.models import AccountingSnapshot, MarginScheduleConfig
from backtesting.accounting.reconciliation import reconcile_four_ledgers
from backtesting.accounting.valuation import TheoreticalMarkInputs, ValuationPolicyConfig
from backtesting.analytics._common import (
    compute_analytics_sha256,
    isolated_analytics_decimal_context,
    validate_analytics_currency,
    validate_analytics_decimal,
    validate_analytics_positive_decimal,
    validate_analytics_utc,
)
from backtesting.analytics.drawdown import compute_drawdown_summary
from backtesting.analytics.enums import AnalyticsWarningCode, FrictionSweepMode
from backtesting.analytics.exceptions import FrictionSweepError
from backtesting.analytics.metrics import compute_trade_statistics
from backtesting.analytics.models import (
    AnalyticsConfig,
    DrawdownSummary,
    FrictionScenarioResult,
    FrictionScenarioSpec,
    FrictionSweepComparisonResult,
    FrictionSweepConfig,
    ReturnSeriesSummary,
    TradeStatisticsSummary,
)
from backtesting.analytics.returns import compute_cash_flow_aware_returns
from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.execution.enums import OrderStatus
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.models import (
    ExecutionPolicyConfig,
    ExecutionReport,
    LatencyModelConfig,
    OrderRequest,
    SlippageAndImpactConfig,
)
from backtesting.execution.simulator import HistoricalExecutionSimulator
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.storage import HistoricalRepository

__all__ = ["run_cost_stress_sweep_approximation", "run_execution_friction_sweep"]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_MAX_LATENCY_MS = 86_400_000


def _scale_fee_schedule(
    schedule: VersionedFeeSchedule, multiplier: Decimal
) -> VersionedFeeSchedule:
    if multiplier == _ONE:
        return schedule
    if multiplier < _ZERO:
        raise FrictionSweepError("fee_multiplier cannot be negative.")
    with isolated_analytics_decimal_context():
        updates: dict[str, object] = {
            "schedule_id": f"{schedule.schedule_id}_x{multiplier}"[:128],
            "brokerage_min_per_order": schedule.brokerage_min_per_order * multiplier,
        }
        if schedule.brokerage_value is not None:
            updates["brokerage_value"] = schedule.brokerage_value * multiplier
        if schedule.brokerage_max_per_order is not None:
            updates["brokerage_max_per_order"] = schedule.brokerage_max_per_order * multiplier
        for attr in (
            "exchange_txn_rate_on_premium",
            "clearing_charge_rate_on_premium",
            "stt_sell_rate_on_premium",
            "stt_exercise_rate_on_settlement",
            "sebi_turnover_rate",
            "ipft_rate_on_premium",
            "stamp_duty_buy_rate_on_premium",
            "gst_rate",
            "other_statutory_rate_on_premium",
        ):
            cur = getattr(schedule, attr)
            if cur is not None:
                updates[attr] = cur * multiplier
        try:
            return schedule.model_copy(update=updates)
        except Exception as exc:
            raise FrictionSweepError(
                f"Scaled fee schedule invalid for multiplier {multiplier}: {exc}"
            ) from exc


def _build_scenario_policy(
    base_policy: ExecutionPolicyConfig, spec: FrictionScenarioSpec
) -> ExecutionPolicyConfig:
    with isolated_analytics_decimal_context():
        sub_ms = int(Decimal(base_policy.latency.submission_latency_ms) * spec.latency_multiplier)
        acc_ms = int(Decimal(base_policy.latency.acceptance_latency_ms) * spec.latency_multiplier)
        exe_ms = int(Decimal(base_policy.latency.execution_delay_ms) * spec.latency_multiplier)
        if max(sub_ms, acc_ms, exe_ms) > _MAX_LATENCY_MS:
            raise FrictionSweepError(
                f"Scenario '{spec.scenario_id}' scaled latency exceeds max ({_MAX_LATENCY_MS}ms)."
            )
        new_latency = LatencyModelConfig(
            submission_latency_ms=sub_ms,
            acceptance_latency_ms=acc_ms,
            execution_delay_ms=exe_ms,
        )
        new_slip = base_policy.slippage.model_copy(
            update={
                "latency_slippage_bps": (
                    base_policy.slippage.latency_slippage_bps * spec.slippage_multiplier
                ),
                "base_overflow_slippage_bps": (
                    base_policy.slippage.base_overflow_slippage_bps * spec.slippage_multiplier
                ),
                "impact_coefficient": (
                    base_policy.slippage.impact_coefficient * spec.slippage_multiplier
                ),
                "missing_depth_slippage_bps": (
                    base_policy.slippage.missing_depth_slippage_bps * spec.slippage_multiplier
                ),
                "eod_fallback_half_spread_bps": (
                    spec.eod_half_spread_bps_override
                    if spec.eod_half_spread_bps_override is not None
                    else (
                        base_policy.slippage.eod_fallback_half_spread_bps * spec.slippage_multiplier
                    )
                ),
                "max_volume_participation_ratio": (
                    spec.max_volume_participation_ratio_override
                    if spec.max_volume_participation_ratio_override is not None
                    else base_policy.slippage.max_volume_participation_ratio
                ),
            }
        )
        if not isinstance(new_slip, SlippageAndImpactConfig):
            raise FrictionSweepError("Invalid SlippageAndImpactConfig override.")
        try:
            return base_policy.model_copy(
                update={
                    "latency": new_latency,
                    "slippage": new_slip,
                    "depth_overflow_policy": (
                        spec.depth_overflow_policy_override
                        if spec.depth_overflow_policy_override is not None
                        else base_policy.depth_overflow_policy
                    ),
                    "fallback_quote_mode": (
                        spec.fallback_quote_mode_override
                        if spec.fallback_quote_mode_override is not None
                        else base_policy.fallback_quote_mode
                    ),
                    "ohlcv_ambiguous_limit_policy": (
                        spec.ohlcv_ambiguous_limit_policy_override
                        if spec.ohlcv_ambiguous_limit_policy_override is not None
                        else base_policy.ohlcv_ambiguous_limit_policy
                    ),
                    "min_execution_grade": (
                        spec.min_execution_grade_override
                        if spec.min_execution_grade_override is not None
                        else base_policy.min_execution_grade
                    ),
                }
            )
        except Exception as exc:
            raise FrictionSweepError(
                f"Invalid ExecutionPolicyConfig in scenario '{spec.scenario_id}': {exc}"
            ) from exc


@dataclass(frozen=True, slots=True)
class _ScenarioRunData:
    spec: FrictionScenarioSpec
    filled: int
    unfilled: int
    slippage: Decimal
    snap: AccountingSnapshot
    ret: ReturnSeriesSummary
    dd: DrawdownSummary
    trd: TradeStatisticsSummary


@dataclass(frozen=True, slots=True)
class _TimelineEvent:
    ts: datetime
    tier: int
    sort_key: str
    order_pair: tuple[OrderRequest, HistoricalOptionContract] | None = None
    expiry_tuple: (
        tuple[str, datetime, Decimal | None, datetime | None, PhysicalExpirySettlementMode] | None
    ) = None


def run_execution_friction_sweep(
    *,
    sweep_config: FrictionSweepConfig,
    repository: HistoricalRepository,
    start_utc: datetime,
    initial_capital: Decimal,
    base_currency: str,
    orders: Sequence[tuple[OrderRequest, HistoricalOptionContract]],
    base_execution_policy: ExecutionPolicyConfig,
    base_fee_schedule: VersionedFeeSchedule | None = None,
    fee_registry: VersionedFeeScheduleRegistry | None = None,
    fee_schedules_by_id: Mapping[str, VersionedFeeSchedule] | None = None,
    exchange_calendar: HistoricalExchangeCalendar | None = None,
    evaluation_timestamps_by_order: Mapping[str, tuple[datetime, ...]] | None = None,
    mtm_timestamps_utc: Sequence[datetime] = (),
    underlying_spots_by_ts: Mapping[datetime, Mapping[str, Decimal]] | None = None,
    theoretical_inputs_by_ts: Mapping[datetime, Mapping[str, TheoreticalMarkInputs]] | None = None,
    expiry_settlements: Sequence[
        tuple[str, datetime, Decimal | None, datetime | None, PhysicalExpirySettlementMode]
    ] = (),
    valuation_policy: ValuationPolicyConfig | None = None,
    margin_schedule: MarginScheduleConfig | None = None,
    breach_policy: MarginBreachPolicy = MarginBreachPolicy.RESTRICT_NEW_POSITIONS,
    analytics_config: AnalyticsConfig | None = None,
) -> FrictionSweepComparisonResult:
    """Deterministically re-simulate all orders/accounting across friction stress scenarios.

    Never mutates `repository`, `base_execution_policy`, `base_fee_schedule`, or caller inputs.
    """
    if not isinstance(sweep_config, FrictionSweepConfig):
        raise FrictionSweepError("sweep_config must be FrictionSweepConfig.")
    if not isinstance(repository, HistoricalRepository):
        raise FrictionSweepError("repository must be HistoricalRepository.")
    if not isinstance(base_execution_policy, ExecutionPolicyConfig):
        raise FrictionSweepError("base_execution_policy must be ExecutionPolicyConfig.")
    ts0 = validate_analytics_utc(start_utc, "start_utc")
    cap0 = validate_analytics_positive_decimal(initial_capital, "initial_capital")
    ccy = validate_analytics_currency(base_currency, "base_currency")
    a_cfg = analytics_config if analytics_config is not None else AnalyticsConfig()

    sorted_orders = sorted(
        orders, key=lambda pair: (pair[0].decision_timestamp_utc, pair[0].order_id)
    )
    if not sorted_orders:
        raise FrictionSweepError("Friction sweep requires at least 1 order to re-simulate.")
    for ord_req, con in sorted_orders:
        if ord_req.decision_timestamp_utc < ts0:
            raise FrictionSweepError(
                f"Order '{ord_req.order_id}' decision timestamp precedes start_utc."
            )
        if con.currency != ccy:
            raise FrictionSweepError(
                f"Contract '{con.canonical_contract_id}' currency '{con.currency}' != '{ccy}'."
            )

    raw_outputs: dict[str, _ScenarioRunData] = {}

    for spec in sweep_config.scenarios:
        scen_policy = _build_scenario_policy(base_execution_policy, spec)

        # Resolve per-scenario fee schedule
        eff_fee_sched: VersionedFeeSchedule | None = base_fee_schedule
        if spec.fee_schedule_id_override is not None:
            if (
                fee_schedules_by_id is None
                or spec.fee_schedule_id_override not in fee_schedules_by_id
            ):
                raise FrictionSweepError(
                    f"fee_schedule_id_override '{spec.fee_schedule_id_override}' "
                    "not found in fee_schedules_by_id."
                )
            eff_fee_sched = fee_schedules_by_id[spec.fee_schedule_id_override]
        if eff_fee_sched is not None and spec.fee_multiplier != _ONE:
            eff_fee_sched = _scale_fee_schedule(eff_fee_sched, spec.fee_multiplier)

        scen_registry: VersionedFeeScheduleRegistry | None = fee_registry
        if fee_registry is not None and spec.fee_multiplier != _ONE:
            scaled_all = [
                _scale_fee_schedule(s, spec.fee_multiplier) for s in fee_registry.schedules
            ]
            scen_registry = VersionedFeeScheduleRegistry(scaled_all)

        clock = SimulationClock(ts0)
        view = CausalDataView(repository, clock)
        sim = HistoricalExecutionSimulator(
            policy=scen_policy,
            fee_registry=scen_registry,
            default_fee_schedule=eff_fee_sched,
            exchange_calendar=exchange_calendar,
        )
        acct = FourLedgerAccountant(
            account_id=f"sweep_{spec.scenario_id}"[:128],
            initial_capital=cap0,
            base_currency=ccy,
            opened_at_utc=ts0,
            valuation_policy=valuation_policy,
            default_margin_schedule=margin_schedule,
            breach_policy=breach_policy,
            exchange_calendar=exchange_calendar,
        )
        for _, con in sorted_orders:
            acct.register_contract(con)

        # Build chronological timeline merging orders (at eligible/eval timestamp), MTM, & expiries
        timeline: list[_TimelineEvent] = []
        for idx, (ord_req, con) in enumerate(sorted_orders):
            eval_ts = (
                evaluation_timestamps_by_order.get(ord_req.order_id)
                if evaluation_timestamps_by_order is not None
                else None
            )
            _, _, elig_exec = scen_policy.latency.compute_timeline(ord_req.decision_timestamp_utc)
            ord_clock_ts = max((elig_exec, *eval_ts)) if eval_ts else elig_exec
            timeline.append(
                _TimelineEvent(
                    ts=ord_clock_ts,
                    tier=0,
                    sort_key=f"ord_{idx}_{ord_req.order_id}",
                    order_pair=(ord_req, con),
                )
            )
        for idx, mtm_ts in enumerate(mtm_timestamps_utc):
            clean_mtm = validate_analytics_utc(mtm_ts, f"mtm_timestamps_utc[{idx}]")
            if clean_mtm < ts0:
                raise FrictionSweepError(
                    f"mtm_timestamps_utc[{idx}] ({clean_mtm.isoformat()}) precedes start_utc."
                )
            timeline.append(_TimelineEvent(ts=clean_mtm, tier=1, sort_key=f"mtm_{idx}"))
        for idx, exp_tuple in enumerate(expiry_settlements):
            clean_exp_ts = validate_analytics_utc(exp_tuple[1], f"expiry[{idx}]")
            if clean_exp_ts < ts0:
                raise FrictionSweepError(
                    f"expiry[{idx}] settlement timestamp ({clean_exp_ts.isoformat()}) "
                    "precedes start_utc."
                )
            timeline.append(
                _TimelineEvent(
                    ts=clean_exp_ts,
                    tier=2,
                    sort_key=f"exp_{idx}_{exp_tuple[0]}",
                    expiry_tuple=exp_tuple,
                )
            )
        timeline.sort(key=lambda item: (item.ts, item.tier, item.sort_key))

        # Record opening equity curve anchor before first event
        acct.mark_to_market(as_of_utc=ts0)

        filled_cnt = 0
        unfilled_cnt = 0
        slippage_total = _ZERO

        for ev in timeline:
            ev_ts = ev.ts
            if ev_ts > clock.current_utc:
                clock.advance_to(ev_ts)

            if ev.order_pair is not None:
                ord_req, con = ev.order_pair
                eval_ts = (
                    evaluation_timestamps_by_order.get(ord_req.order_id)
                    if evaluation_timestamps_by_order is not None
                    else None
                )
                try:
                    rep = sim.simulate_order(
                        order=ord_req,
                        causal_view=view,
                        eval_timestamps_utc=eval_ts,
                        fee_schedule=eff_fee_sched,
                    )
                except Exception as exc:
                    raise FrictionSweepError(
                        f"Scenario '{spec.scenario_id}' failed simulating order "
                        f"'{ord_req.order_id}': {exc}"
                    ) from exc

                slippage_total += rep.total_slippage_and_impact_cost
                if rep.order_state.status in {OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED}:
                    filled_cnt += 1
                else:
                    unfilled_cnt += 1

                spots_at_ts = (
                    underlying_spots_by_ts.get(ev_ts)
                    if underlying_spots_by_ts is not None
                    else None
                )
                acct.ingest_execution_report(
                    report=rep,
                    contract=con,
                    underlying_spots=spots_at_ts,
                    margin_schedule=margin_schedule,
                )
            elif ev.tier == 1:
                spots_at_ts = (
                    underlying_spots_by_ts.get(ev_ts)
                    if underlying_spots_by_ts is not None
                    else None
                )
                theo_at_ts = (
                    theoretical_inputs_by_ts.get(ev_ts)
                    if theoretical_inputs_by_ts is not None
                    else None
                )
                acct.mark_to_market(
                    as_of_utc=ev_ts,
                    causal_view=view,
                    theoretical_inputs_by_underlying=theo_at_ts,
                    underlying_spots=spots_at_ts,
                    margin_schedule=margin_schedule,
                )
            elif ev.expiry_tuple is not None:
                cid, exp_ts, spot_px, spot_avail, phys_mode = ev.expiry_tuple
                acct.settle_contract_expiry(
                    canonical_instrument_id=cid,
                    settle_utc=exp_ts,
                    settlement_spot_price=spot_px,
                    spot_available_at_utc=spot_avail,
                    physical_mode=phys_mode,
                    exercise_fee_schedule=eff_fee_sched,
                    execution_simulator=sim,
                    causal_view=view,
                    square_off_fee_schedule=eff_fee_sched,
                )

        reconcile_four_ledgers(acct, strict=True)
        snap = acct.snapshot()
        ret_sum = compute_cash_flow_aware_returns(
            acct.equity_curve,
            config=a_cfg,
            cash_entries=snap.cash_entries,
        )
        dd_sum = compute_drawdown_summary(ret_sum, config=a_cfg)
        trd_sum = compute_trade_statistics(snap, config=a_cfg)

        raw_outputs[spec.scenario_id] = _ScenarioRunData(
            spec=spec,
            filled=filled_cnt,
            unfilled=unfilled_cnt,
            slippage=slippage_total,
            snap=snap,
            ret=ret_sum,
            dd=dd_sum,
            trd=trd_sum,
        )

    base = raw_outputs[sweep_config.baseline_scenario_id]
    base_pnl = base.trd.total_pnl
    base_fees = base.trd.total_fees_and_taxes
    base_turnover = base.trd.total_gross_turnover

    results: list[FrictionScenarioResult] = []
    fragile = False
    agg_warnings: list[AnalyticsWarningCode] = []

    with isolated_analytics_decimal_context():
        for spec in sweep_config.scenarios:
            ro = raw_outputs[spec.scenario_id]
            trd = ro.trd
            ret = ro.ret
            dd = ro.dd
            snap = ro.snap
            spec_sha = compute_analytics_sha256(spec.model_dump(mode="json"))

            scen_pnl = trd.total_pnl
            scen_fees = trd.total_fees_and_taxes
            scen_turn = trd.total_gross_turnover
            net_real = trd.net_realized_pnl

            if (
                base_pnl > _ZERO
                and scen_pnl <= _ZERO
                and (
                    spec.slippage_multiplier >= _ONE
                    or spec.fee_multiplier >= _ONE
                    or spec.latency_multiplier > _ONE
                )
            ):
                fragile = True

            sc_warns = list(ret.warnings)
            results.append(
                FrictionScenarioResult(
                    scenario_id=spec.scenario_id,
                    spec_sha256=spec_sha,
                    sweep_mode=FrictionSweepMode.FULL_RESIMULATION,
                    filled_orders=ro.filled,
                    unfilled_or_rejected_orders=ro.unfilled,
                    total_gross_turnover=scen_turn,
                    total_fees_and_taxes=scen_fees,
                    total_slippage_and_impact_cost=ro.slippage,
                    net_realized_pnl=net_real,
                    total_pnl=scen_pnl,
                    cumulative_twr_return=ret.cumulative_twr_return,
                    max_drawdown_fraction=dd.max_drawdown_fraction,
                    delta_total_pnl_vs_baseline=scen_pnl - base_pnl,
                    delta_fees_vs_baseline=scen_fees - base_fees,
                    delta_turnover_vs_baseline=scen_turn - base_turnover,
                    account_sha256=snap.snapshot_sha256,
                    warnings=tuple(dict.fromkeys(sc_warns)),
                )
            )
            for w in sc_warns:
                if w not in agg_warnings:
                    agg_warnings.append(w)

    if fragile:
        agg_warnings.append(AnalyticsWarningCode.FRAGILE_TO_EXECUTION_COSTS)

    comp_sha = compute_analytics_sha256(
        {
            "sweep_id": sweep_config.sweep_id,
            "baseline": sweep_config.baseline_scenario_id,
            "results": [r.model_dump(mode="json") for r in results],
        }
    )
    return FrictionSweepComparisonResult(
        sweep_id=sweep_config.sweep_id,
        baseline_scenario_id=sweep_config.baseline_scenario_id,
        sweep_mode=FrictionSweepMode.FULL_RESIMULATION,
        scenario_results=tuple(results),
        fragile_to_execution_costs=fragile,
        warnings=tuple(dict.fromkeys(agg_warnings)),
        comparison_sha256=comp_sha,
    )


def run_cost_stress_sweep_approximation(
    *,
    sweep_config: FrictionSweepConfig,
    baseline_reports: Sequence[ExecutionReport],
    baseline_net_realized_pnl: Decimal,
    baseline_total_pnl: Decimal,
    initial_capital: Decimal,
) -> FrictionSweepComparisonResult:
    """Explicitly labeled approximation scaling existing report fees and slippage.

    Never claims to simulate order-book fill probability or partial depth changes.
    """
    if not isinstance(sweep_config, FrictionSweepConfig):
        raise FrictionSweepError("sweep_config must be FrictionSweepConfig.")
    cap0 = validate_analytics_positive_decimal(initial_capital, "initial_capital")
    net_real_0 = validate_analytics_decimal(baseline_net_realized_pnl, "baseline_net_realized_pnl")
    tot_pnl_0 = validate_analytics_decimal(baseline_total_pnl, "baseline_total_pnl")
    for idx, rep in enumerate(baseline_reports):
        if not isinstance(rep, ExecutionReport):
            raise FrictionSweepError(f"baseline_reports[{idx}] must be ExecutionReport.")
    for spec in sweep_config.scenarios:
        if (
            spec.depth_overflow_policy_override is not None
            or spec.fallback_quote_mode_override is not None
            or spec.ohlcv_ambiguous_limit_policy_override is not None
        ):
            raise FrictionSweepError(
                f"COST_STRESS_APPROXIMATION scenario '{spec.scenario_id}' cannot model "
                "order-book policy overrides; use run_execution_friction_sweep."
            )

    with isolated_analytics_decimal_context():
        base_filled = sum(
            1
            for r in baseline_reports
            if r.order_state.status in {OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED}
        )
        base_unfilled = len(baseline_reports) - base_filled
        base_turnover = sum((r.total_gross_notional for r in baseline_reports), _ZERO)
        base_fees = sum((r.total_fees for r in baseline_reports), _ZERO)
        base_slip = sum((r.total_slippage_and_impact_cost for r in baseline_reports), _ZERO)

        results: list[FrictionScenarioResult] = []
        fragile = False
        from backtesting.analytics.enums import MetricAvailabilityStatus
        from backtesting.analytics.models import MetricValue

        for spec in sweep_config.scenarios:
            extra_fee = base_fees * (spec.fee_multiplier - _ONE)
            extra_slip = base_slip * (spec.slippage_multiplier - _ONE)
            tot_fee = base_fees + extra_fee
            tot_slip = base_slip + extra_slip
            adj_pnl = tot_pnl_0 - extra_fee - extra_slip
            adj_net_real = net_real_0 - extra_fee - extra_slip

            if (
                tot_pnl_0 > _ZERO
                and adj_pnl <= _ZERO
                and (spec.fee_multiplier >= _ONE or spec.slippage_multiplier >= _ONE)
            ):
                fragile = True

            ret_ratio = adj_pnl / cap0
            results.append(
                FrictionScenarioResult(
                    scenario_id=spec.scenario_id,
                    spec_sha256=compute_analytics_sha256(spec.model_dump(mode="json")),
                    sweep_mode=FrictionSweepMode.COST_STRESS_APPROXIMATION,
                    filled_orders=base_filled,
                    unfilled_or_rejected_orders=base_unfilled,
                    total_gross_turnover=base_turnover,
                    total_fees_and_taxes=max(_ZERO, tot_fee),
                    total_slippage_and_impact_cost=max(_ZERO, tot_slip),
                    net_realized_pnl=adj_net_real,
                    total_pnl=adj_pnl,
                    cumulative_twr_return=MetricValue(
                        metric_name="cumulative_twr_return",
                        value=ret_ratio,
                        status=MetricAvailabilityStatus.COMPUTED,
                        reason=None,
                        unit="ratio",
                        formula="(baseline_total_pnl - extra_friction) / initial_capital",
                    ),
                    max_drawdown_fraction=MetricValue(
                        metric_name="max_drawdown_fraction",
                        value=None,
                        status=MetricAvailabilityStatus.UNDEFINED_MISSING_DATA,
                        reason="Drawdown path unavailable under cost-stress approximation.",
                        unit="ratio",
                        formula="max((H_t - W_t) / H_t)",
                    ),
                    delta_total_pnl_vs_baseline=adj_pnl - tot_pnl_0,
                    delta_fees_vs_baseline=tot_fee - base_fees,
                    delta_turnover_vs_baseline=_ZERO,
                    account_sha256=compute_analytics_sha256(
                        {"scenario_id": spec.scenario_id, "adj_pnl": adj_pnl}
                    ),
                    warnings=(AnalyticsWarningCode.APPROXIMATE_FRICTION_SCALING,),
                )
            )

    warns: list[AnalyticsWarningCode] = [AnalyticsWarningCode.APPROXIMATE_FRICTION_SCALING]
    if fragile:
        warns.append(AnalyticsWarningCode.FRAGILE_TO_EXECUTION_COSTS)

    comp_sha = compute_analytics_sha256(
        {
            "sweep_id": sweep_config.sweep_id,
            "baseline": sweep_config.baseline_scenario_id,
            "mode": FrictionSweepMode.COST_STRESS_APPROXIMATION.value,
            "results": [r.model_dump(mode="json") for r in results],
        }
    )
    return FrictionSweepComparisonResult(
        sweep_id=sweep_config.sweep_id,
        baseline_scenario_id=sweep_config.baseline_scenario_id,
        sweep_mode=FrictionSweepMode.COST_STRESS_APPROXIMATION,
        scenario_results=tuple(results),
        fragile_to_execution_costs=fragile,
        warnings=tuple(warns),
        comparison_sha256=comp_sha,
    )

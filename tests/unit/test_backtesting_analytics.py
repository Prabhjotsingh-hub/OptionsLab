"""Comprehensive unit, oracle, causality, sweep & persistence tests for Phase 10.7."""

from __future__ import annotations

import ast
import json
from datetime import UTC, date, datetime, timedelta
from decimal import (
    Decimal,
    FloatOperation,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path

import pytest
from pydantic import ValidationError

import backtesting
import backtesting.analytics as bt_ana
from backtesting import (
    MAX_ANALYTICS_EQUITY_POINTS,
    MAX_BENCHMARK_OBSERVATIONS,
    MAX_FRICTION_SCENARIOS,
    AnalyticsCalculationError,
    AnalyticsConfig,
    AnalyticsPersistenceError,
    AnalyticsResourceLimitError,
    AnalyticsValidationError,
    AnalyticsWarningCode,
    AnnualizationConvention,
    BenchmarkAlignmentError,
    BenchmarkAlignmentPolicy,
    BenchmarkConfig,
    BenchmarkObservation,
    BenchmarkReturnKind,
    BrokeragePricingKind,
    CashEntryKind,
    CashLedgerEntry,
    CausalDataView,
    ChargeRoundingRule,
    DepthOverflowPolicy,
    EquityCurvePoint,
    ExecutionPolicyConfig,
    ExecutionQuoteBasis,
    ExecutionReport,
    FeeChargeBasis,
    FlowTimingAssumption,
    FourLedgerAccountant,
    FrictionScenarioSpec,
    FrictionSweepConfig,
    FrictionSweepError,
    FrictionSweepMode,
    HistoricalExecutionSimulator,
    LatencyModelConfig,
    LiquiditySourceKind,
    MarginBreachPolicy,
    MarginBreachState,
    MarginModelKind,
    MarginScheduleConfig,
    MetricAvailabilityStatus,
    MetricValue,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    PerformanceAnalyticsReport,
    SampleVarianceMethod,
    SimulationClock,
    SlippageAndImpactConfig,
    TimeInForce,
    TradeAggregationLevel,
    TransactionCostBreakdown,
    ValuationPolicyConfig,
    VersionedFeeSchedule,
    benchmark_observations_from_underlying,
    compare_against_benchmark,
    compute_cash_flow_aware_returns,
    compute_drawdown_summary,
    compute_drawdowns_from_equity,
    compute_risk_adjusted_metrics,
    compute_trade_statistics,
    decimal_exp,
    decimal_ln,
    decimal_sqrt,
    generate_performance_report,
    isolated_analytics_decimal_context,
    load_performance_report_json,
    resolve_annualization_periods,
    run_cost_stress_sweep_approximation,
    run_execution_friction_sweep,
    save_performance_report_json,
    serialize_performance_report_json,
)
from backtesting.accounting.enums import LotMatchingMethod, LotStatus, TradeKind
from backtesting.accounting.models import (
    AccountingSnapshot,
    OpenTradeLot,
    OrderFillLedgerEntry,
    TradeLedgerEntry,
)
from backtesting.execution.models import (
    FillPricingBreakdown,
    FillRecord,
    OrderStateSnapshot,
)
from core.enums import (
    DataQualityStatus,
    EmpiricalQuantileMethod,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.risk import compute_empirical_var_es
from market_data.historical import (
    DataOrigin,
    ExpiryCadence,
    HistoricalDataProvenance,
    HistoricalInstrumentVersion,
    HistoricalOptionContract,
    HistoricalOptionQuote,
    HistoricalUnderlyingObservation,
    SQLiteHistoricalStore,
)
from market_data.historical.calendars import build_nse_default_session_calendar
from market_data.instruments import InstrumentKind, InstrumentStatus

_ROOT = Path(__file__).resolve().parents[2]


def _utc(
    year: int,
    month: int,
    day: int,
    hour: int = 5,
    minute: int = 0,
    second: int = 0,
    microsecond: int = 0,
) -> datetime:
    return datetime(year, month, day, hour, minute, second, microsecond, tzinfo=UTC)


def _prov(source: str = "nse_feed_l1") -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source=source,
        data_origin=DataOrigin.OBSERVED,
        dataset_id="ds_107",
        ingestion_batch_id="b1",
    )


def _contract(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250626:CE:22000:V1",
    underlying: str = "NIFTY",
    option_type: OptionType = OptionType.CALL,
    strike: str = "22000",
    exp: date = date(2025, 6, 26),
    eff_from: datetime | None = None,
    multiplier: str = "50",
    currency: str = "INR",
) -> HistoricalOptionContract:
    ef = eff_from or _utc(2025, 1, 1, 0, 0)
    inst = HistoricalInstrumentVersion(
        canonical_instrument_id=cid,
        underlying_id=underlying,
        exchange="NSE",
        segment="NFO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol=f"{underlying}25JUN{strike}CE",
        currency=currency,
        status=InstrumentStatus.ACTIVE,
        effective_from_utc=ef,
        available_at_utc=ef,
        multiplier=Decimal(multiplier),
        tick_size=Decimal("0.05"),
        freeze_quantity=Decimal("1800"),
        source_provider="nse_master",
    )
    return HistoricalOptionContract(
        instrument=inst,
        underlying_instrument_id=underlying,
        option_type=option_type,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        lot_size=Decimal("1"),
        contract_multiplier=Decimal(multiplier),
        currency=currency,
        expiry_cadence=ExpiryCadence.MONTHLY,
        listed_at_utc=ef,
    )


def _quote(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250626:CE:22000:V1",
    obs_ts: datetime,
    avail_ts: datetime | None = None,
    bid: str = "100.00",
    ask: str = "102.00",
    last_price: str = "101.00",
) -> HistoricalOptionQuote:
    return HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal(bid),
        ask=Decimal(ask),
        bid_size=Decimal("500"),
        ask_size=Decimal("500"),
        last_price=Decimal(last_price),
        closing_settlement_price=None,
        volume=Decimal("5000"),
        observed_implied_volatility=Decimal("0.18"),
        quote_timestamp_utc=obs_ts,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts or obs_ts,
        session_status=TradingSessionStatus.REGULAR,
        quality_status=DataQualityStatus.VALID,
        provenance=_prov(),
    )


def _fee_schedule(*, brokerage: str = "20.00") -> VersionedFeeSchedule:
    return VersionedFeeSchedule(
        schedule_id="TEST_FEE_107_V1",
        jurisdiction="IN",
        exchange="NSE",
        segment="NFO",
        currency="INR",
        effective_from_date=date(2024, 1, 1),
        effective_to_date=date(2026, 12, 31),
        authoritative_source_references=("TEST_SYNTHETIC_FEE",),
        brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
        brokerage_value=Decimal(brokerage),
        exchange_txn_rate_on_premium=Decimal("0.0005"),
        clearing_charge_rate_on_premium=Decimal("0.0001"),
        stt_sell_rate_on_premium=Decimal("0.001"),
        stt_exercise_rate_on_settlement=Decimal("0.00125"),
        sebi_turnover_rate=Decimal("0.000001"),
        ipft_rate_on_premium=Decimal("0.00005"),
        stamp_duty_buy_rate_on_premium=Decimal("0.00003"),
        gst_rate=Decimal("0.18"),
        other_statutory_rate_on_premium=Decimal("0"),
        rounding_rule=ChargeRoundingRule.HALF_EVEN_PAISE,
        stt_rounding_rule=ChargeRoundingRule.HALF_UP_RUPEE,
        strict_require_all_components=False,
    )


def _margin_schedule() -> MarginScheduleConfig:
    return MarginScheduleConfig(
        schedule_id="TEST_MARGIN_107",
        exchange="NSE",
        segment="NFO",
        currency="INR",
        effective_from_date=date(2024, 1, 1),
        effective_to_date=date(2026, 12, 31),
        authoritative_or_research_label="RESEARCH_TEST",
        is_assumed_research_model=True,
        model_kind=MarginModelKind.CONFIGURED_RESEARCH_SHORT_NOTIONAL,
        short_option_initial_spot_notional_pct=Decimal("0.15"),
        short_option_maintenance_pct=Decimal("0.10"),
        short_otm_floor_pct=Decimal("0.05"),
        long_option_margin_multiplier=Decimal("0"),
    )


def _eq_point(
    idx: int,
    ts: datetime,
    equity: Decimal | str,
    *,
    ext_flows: Decimal | str = "0",
    fees: Decimal | str = "0",
    blocked: Decimal | str = "0",
    breach: MarginBreachState = MarginBreachState.NORMAL,
    unvalued: int = 0,
) -> EquityCurvePoint:
    eq = Decimal(equity)
    ef = Decimal(ext_flows)
    fe = Decimal(fees)
    bc = Decimal(blocked)
    return EquityCurvePoint(
        point_id=f"pt_{idx}",
        as_of_utc=ts,
        currency="INR",
        cash_balance=eq,
        blocked_collateral=bc,
        available_cash=eq - bc,
        options_market_value=Decimal("0"),
        total_equity=eq,
        cumulative_realized_gross_pnl=Decimal("0"),
        total_unrealized_gross_pnl=Decimal("0"),
        cumulative_fees=fe,
        cumulative_net_external_flows=ef,
        cumulative_funding_net=Decimal("0"),
        breach_state=breach,
        open_position_count=0,
        unvalued_position_count=unvalued,
    )


def _cash_entry(
    idx: int,
    ts: datetime,
    delta: Decimal | str,
    running: Decimal | str,
    *,
    kind: CashEntryKind = CashEntryKind.INITIAL_CAPITAL_DEPOSIT,
) -> CashLedgerEntry:
    return CashLedgerEntry(
        cash_entry_id=f"ce_{idx}",
        entry_sequence=idx,
        kind=kind,
        currency="INR",
        cash_delta=Decimal(delta),
        running_cash_balance=Decimal(running),
        event_timestamp_utc=ts,
        source_id=f"src_{idx}",
        description="test cash flow",
    )


def _dummy_snapshot(
    *,
    trades: tuple[TradeLedgerEntry, ...] = (),
    fills: tuple[OrderFillLedgerEntry, ...] = (),
    cash_entries: tuple[CashLedgerEntry, ...] = (),
    open_lot_fees: str = "0",
    unrealized_gross: str = "0",
    fees_charged: str = "0",
    realized_fees: str = "0",
    realized_gross: str = "0",
    realized_net: str = "0",
    funding_net: str = "0",
) -> AccountingSnapshot:
    open_lots: tuple[OpenTradeLot, ...] = ()
    if Decimal(open_lot_fees) > Decimal("0"):
        open_lots = (
            OpenTradeLot(
                lot_id="lot_open_1",
                lot_sequence=0,
                canonical_instrument_id="NSE:NFO:NIFTY:OPT:20250626:CE:22000:V1",
                underlying_id="NIFTY",
                side_opened=OrderSide.BUY,
                status=LotStatus.OPEN,
                original_quantity=Decimal("1"),
                remaining_quantity=Decimal("1"),
                contract_multiplier=Decimal("50"),
                entry_price=Decimal("100"),
                entry_fee_allocated=Decimal(open_lot_fees),
                remaining_entry_fee_allocated=Decimal(open_lot_fees),
                currency="INR",
                opened_at_utc=_utc(2025, 1, 2),
                open_fill_id="fill_open_1",
            ),
        )
    return AccountingSnapshot(
        account_id="acct_test_1",
        as_of_utc=_utc(2025, 6, 1),
        base_currency="INR",
        initial_capital=Decimal("100000"),
        cash_balance=Decimal("100000"),
        blocked_collateral=Decimal("0"),
        available_cash=Decimal("100000"),
        options_market_value=Decimal("0"),
        total_equity=Decimal("100000") + Decimal(realized_net) + Decimal(unrealized_gross),
        cumulative_realized_gross_pnl=Decimal(realized_gross),
        cumulative_realized_fees=Decimal(realized_fees),
        cumulative_realized_net_pnl=Decimal(realized_net),
        total_unrealized_gross_pnl=Decimal(unrealized_gross),
        cumulative_fees_charged=Decimal(fees_charged),
        cumulative_net_external_flows=Decimal("0"),
        cumulative_funding_net=Decimal(funding_net),
        order_fill_entries=fills,
        open_lots=open_lots,
        trade_entries=trades,
        positions=(),
        cash_entries=cash_entries,
        collateral_movements=(),
        settlement_records=(),
        snapshot_sha256="a" * 64,
    )


def _trade_entry(
    idx: int,
    *,
    gross_pnl: str,
    open_fee: str = "5",
    close_fee: str = "5",
    kind: TradeKind = TradeKind.CLOSE,
    close_fill_id: str | None = None,
) -> TradeLedgerEntry:
    g = Decimal(gross_pnl)
    of = Decimal(open_fee)
    cf = Decimal(close_fee)
    entry_p = Decimal("100")
    mult = Decimal("50")
    exit_p = entry_p + (g / mult)
    return TradeLedgerEntry(
        trade_id=f"trd_{idx}",
        trade_sequence=idx,
        trade_kind=kind,
        matching_method=LotMatchingMethod.FIFO,
        canonical_instrument_id="NSE:NFO:NIFTY:OPT:20250626:CE:22000:V1",
        underlying_id="NIFTY",
        opened_side=OrderSide.BUY,
        closed_lot_id=f"lot_{idx}" if kind != TradeKind.OPEN else None,
        open_fill_id=f"ofill_{idx}",
        close_fill_id=close_fill_id or (f"cfill_{idx}" if kind != TradeKind.OPEN else None),
        matched_quantity=Decimal("1"),
        contract_multiplier=mult,
        entry_price=entry_p,
        exit_price=exit_p if kind != TradeKind.OPEN else None,
        gross_realized_pnl=g if kind != TradeKind.OPEN else Decimal("0"),
        open_fee_allocated=of,
        close_fee_allocated=cf if kind != TradeKind.OPEN else Decimal("0"),
        net_realized_pnl=(g - of - cf) if kind != TradeKind.OPEN else Decimal("0"),
        currency="INR",
        event_timestamp_utc=_utc(2025, 1, 2 + idx),
        provenance="test_trade",
    )


class TestAnalyticsPurityExportsAndBounds:
    """AST purity, sorted __all__ exports, dirty Decimal isolation & resource bounds."""

    def test_ast_purity_zero_floats_zero_wall_clock_and_sorted_exports(self) -> None:
        ana_dir = _ROOT / "backtesting" / "analytics"
        py_files = sorted(ana_dir.glob("*.py"))
        assert len(py_files) == 11
        forbidden = {
            "sqlite3",
            "numpy",
            "scipy",
            "pandas",
            "random",
            "httpx",
            "websockets",
            "sqlalchemy",
            "psycopg",
            "streamlit",
            "requests",
            "urllib3",
            "aiohttp",
        }
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    raise AssertionError(f"Binary float literal in {path.name}: {node.value}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden, f"Forbidden import {top} in {path.name}"
                if isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {top} in {path.name}"
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "now"
                ):
                    raise AssertionError(f"Wall-clock datetime.now() call in {path.name}")

        assert list(bt_ana.__all__) == sorted(
            bt_ana.__all__, key=lambda s: (0 if s.isupper() else 1 if s[0].isupper() else 2, s)
        )
        assert list(backtesting.__all__) == sorted(
            backtesting.__all__,
            key=lambda s: (0 if s.isupper() else 1 if s[0].isupper() else 2, s),
        )
        for sym in bt_ana.__all__:
            assert hasattr(bt_ana, sym)
            assert hasattr(backtesting, sym)

    def test_dirty_decimal_context_isolation_across_analytics(self) -> None:
        pts = [
            _eq_point(i, _utc(2025, 1, 1) + timedelta(days=i), Decimal("100000") + Decimal(i * 137))
            for i in range(40)
        ]
        bm_obs = [
            BenchmarkObservation(
                timestamp_utc=_utc(2025, 1, 1) + timedelta(days=i),
                available_at_utc=_utc(2025, 1, 1) + timedelta(days=i),
                level=Decimal("22000") + Decimal(i * 23),
                currency="INR",
                return_kind=BenchmarkReturnKind.PRICE_RETURN,
                source="nifty_idx",
            )
            for i in range(40)
        ]
        bm_cfg = BenchmarkConfig(
            benchmark_id="NIFTY50",
            return_kind=BenchmarkReturnKind.PRICE_RETURN,
            currency="INR",
        )
        cfg = AnalyticsConfig(min_annualization_calendar_days=10, min_annualization_observations=5)

        clean_ret = compute_cash_flow_aware_returns(pts, config=cfg)
        clean_dd = compute_drawdown_summary(clean_ret, config=cfg)
        clean_risk = compute_risk_adjusted_metrics(
            return_summary=clean_ret, drawdown_summary=clean_dd, equity_points=pts, config=cfg
        )
        clean_bm = compare_against_benchmark(
            return_summary=clean_ret,
            benchmark_observations=bm_obs,
            benchmark_config=bm_cfg,
            analytics_config=cfg,
        )

        with localcontext() as ctx:
            ctx.prec = 4
            ctx.traps[Inexact] = True
            ctx.traps[FloatOperation] = True
            dirty_ret = compute_cash_flow_aware_returns(pts, config=cfg)
            dirty_dd = compute_drawdown_summary(dirty_ret, config=cfg)
            dirty_risk = compute_risk_adjusted_metrics(
                return_summary=dirty_ret,
                drawdown_summary=dirty_dd,
                equity_points=pts,
                config=cfg,
            )
            dirty_bm = compare_against_benchmark(
                return_summary=dirty_ret,
                benchmark_observations=bm_obs,
                benchmark_config=bm_cfg,
                analytics_config=cfg,
            )
            assert getcontext().prec == 4

        assert dirty_ret == clean_ret
        assert dirty_dd == clean_dd
        assert dirty_risk == clean_risk
        assert dirty_bm == clean_bm

    def test_model_validation_metric_invariants_and_bounds(self) -> None:
        with pytest.raises(ValidationError):
            MetricValue(
                metric_name="bad",
                value=None,
                status=MetricAvailabilityStatus.COMPUTED,
                unit="ratio",
                formula="x",
            )
        with pytest.raises(ValidationError):
            MetricValue(
                metric_name="bad2",
                value=Decimal("0"),
                status=MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                reason="zero denom",
                unit="ratio",
                formula="x",
            )
        with pytest.raises(ValidationError):
            MetricValue(
                metric_name="bad3",
                value=None,
                status=MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                reason=None,
                unit="ratio",
                formula="x",
            )
        with pytest.raises(ValidationError):
            AnalyticsConfig(
                annualization_convention=AnnualizationConvention.CUSTOM_PERIODS_PER_YEAR
            )
        with pytest.raises(ValidationError):
            BenchmarkObservation(
                timestamp_utc=_utc(2025, 1, 2, 10, 0),
                available_at_utc=_utc(2025, 1, 2, 9, 59),
                level=Decimal("100"),
                currency="INR",
                source="idx",
            )
        assert resolve_annualization_periods(
            AnalyticsConfig(
                annualization_convention=AnnualizationConvention.CUSTOM_PERIODS_PER_YEAR,
                custom_periods_per_year=Decimal("12"),
            )
        ) == Decimal("12")
        assert (
            resolve_annualization_periods(
                AnalyticsConfig(annualization_convention=AnnualizationConvention.NONE)
            )
            is None
        )

        with pytest.raises(AnalyticsResourceLimitError):
            FrictionSweepConfig(
                sweep_id="too_many",
                baseline_scenario_id="s0",
                scenarios=tuple(
                    FrictionScenarioSpec(scenario_id=f"s{i}", description="d")
                    for i in range(MAX_FRICTION_SCENARIOS + 1)
                ),
            )
        with pytest.raises(AnalyticsResourceLimitError):
            bad_pts = [
                _eq_point(i, _utc(2025, 1, 1) + timedelta(seconds=i), "100")
                for i in range(MAX_ANALYTICS_EQUITY_POINTS + 1)
            ]
            compute_cash_flow_aware_returns(bad_pts)

        with pytest.raises(AnalyticsResourceLimitError):
            compare_against_benchmark(
                return_summary=compute_cash_flow_aware_returns([]),
                benchmark_observations=[
                    BenchmarkObservation(
                        timestamp_utc=_utc(2025, 1, 1),
                        available_at_utc=_utc(2025, 1, 1),
                        level=Decimal("100"),
                        currency="INR",
                        source="s",
                    )
                ]
                * (MAX_BENCHMARK_OBSERVATIONS + 1),
                benchmark_config=BenchmarkConfig(benchmark_id="B", currency="INR"),
            )


class TestReturnsAndMWROracles:
    """Cash-flow-aware TWR, Modified Dietz weighting, MWR/IRR oracles & ruin/suppression."""

    def test_pure_deposit_produces_zero_investment_return_and_modified_dietz_oracle(self) -> None:
        t0 = _utc(2025, 1, 1)
        t1 = _utc(2025, 1, 2)
        t2 = _utc(2025, 1, 3)

        # Period 1: Start 1000, pure mid-day deposit +500 at noon -> End 1500. Zero investment gain.
        # Period 2: Start 1500, no flow -> End 1650 (+10% investment gain).
        pts = [
            _eq_point(0, t0, "1000", ext_flows="0"),
            _eq_point(1, t1, "1500", ext_flows="500"),
            _eq_point(2, t2, "1650", ext_flows="500"),
        ]
        cash = [
            _cash_entry(0, t0, "1000", "1000", kind=CashEntryKind.INITIAL_CAPITAL_DEPOSIT),
            _cash_entry(
                1,
                t0 + timedelta(hours=12),
                "500",
                "1500",
                kind=CashEntryKind.INITIAL_CAPITAL_DEPOSIT,
            ),
        ]
        res = compute_cash_flow_aware_returns(
            pts,
            config=AnalyticsConfig(
                flow_timing_assumption=FlowTimingAssumption.TIME_PROPORTIONAL_MODIFIED_DIETZ
            ),
            cash_entries=cash,
        )
        assert res.periods[0].period_return == Decimal("0")
        assert res.periods[0].investment_gain == Decimal("0")
        assert res.periods[0].dietz_capital_base == Decimal("1250")
        assert res.periods[1].period_return == Decimal("0.1")
        assert res.cumulative_twr_return.value == Decimal("0.1")
        assert res.total_investment_pnl == Decimal("150")

        # Hand Modified Dietz oracle with actual investment gain during deposit period:
        # Period 1: E0=1000, C=+1000 at tau=0.25 of interval -> B_md=1750, gain=350 -> r_1=0.2
        # Period 2: E1=2350, C=-350 at tau=0.5 of interval -> B_md=2175, gain=-217.5 -> r_2=-0.1
        # Cumulative TWR = (1.2)*(0.9) - 1 = 0.08 exactly!
        pts_md = [
            _eq_point(0, t0, "1000", ext_flows="0"),
            _eq_point(1, t1, "2350", ext_flows="1000"),
            _eq_point(2, t2, "1782.5", ext_flows="650"),
        ]
        cash_md = [
            _cash_entry(0, t0, "1000", "1000"),
            _cash_entry(1, t0 + timedelta(hours=6), "1000", "2000"),
            _cash_entry(
                2, t1 + timedelta(hours=12), "-350", "1650", kind=CashEntryKind.CAPITAL_WITHDRAWAL
            ),
        ]
        md_res = compute_cash_flow_aware_returns(
            pts_md,
            config=AnalyticsConfig(
                flow_timing_assumption=FlowTimingAssumption.TIME_PROPORTIONAL_MODIFIED_DIETZ
            ),
            cash_entries=cash_md,
        )
        assert md_res.periods[0].dietz_capital_base == Decimal("1750")
        assert md_res.periods[0].period_return == Decimal("0.2")
        assert md_res.periods[1].dietz_capital_base == Decimal("2175")
        assert md_res.periods[1].period_return == Decimal("-0.1")
        assert md_res.cumulative_twr_return.value == Decimal("0.08")

        # Contrast START_OF_PERIOD (350/2000 = 0.175) vs END_OF_PERIOD (350/1000 = 0.35)
        start_res = compute_cash_flow_aware_returns(
            pts_md,
            config=AnalyticsConfig(flow_timing_assumption=FlowTimingAssumption.START_OF_PERIOD),
            cash_entries=cash_md,
        )
        end_res = compute_cash_flow_aware_returns(
            pts_md,
            config=AnalyticsConfig(flow_timing_assumption=FlowTimingAssumption.END_OF_PERIOD),
            cash_entries=cash_md,
        )
        assert start_res.periods[0].period_return == Decimal("0.175")
        assert end_res.periods[0].period_return == Decimal("0.35")

    def test_mwr_irr_exact_multi_cashflow_oracle_and_closed_form(self) -> None:
        t0 = _utc(2025, 1, 1)
        # Closed form 365-day exact doubling -> IRR = 100% = Decimal("1")
        t1 = t0 + timedelta(days=365)
        cf_only = compute_cash_flow_aware_returns(
            [_eq_point(0, t0, "100000"), _eq_point(1, t1, "200000")]
        )
        assert (
            cf_only.money_weighted_return.annualized_irr.status == MetricAvailabilityStatus.COMPUTED
        )
        assert cf_only.money_weighted_return.annualized_irr.value is not None
        assert abs(cf_only.money_weighted_return.annualized_irr.value - Decimal("1")) < Decimal(
            "1e-18"
        )
        assert cf_only.annualization_suppressed is True

        # Multi-cash-flow IRR oracle:
        # t=0: -100, t=0.5yr (182d + 12h): -50, t=1.0yr (365d): +200
        # 200*x^2 - 50*x - 100 = 0 -> x = (50 + sqrt(82500))/400
        t_mid = t0 + timedelta(days=182, hours=12)
        t_end = t0 + timedelta(days=365)
        pts = [
            _eq_point(0, t0, "100", ext_flows="0"),
            _eq_point(1, t_mid, "160", ext_flows="50"),
            _eq_point(2, t_end, "200", ext_flows="50"),
        ]
        cash = [
            _cash_entry(0, t0, "100", "100"),
            _cash_entry(1, t_mid, "50", "150"),
        ]
        res = compute_cash_flow_aware_returns(pts, cash_entries=cash)
        irr_val = res.money_weighted_return.annualized_irr.value
        assert irr_val is not None
        with isolated_analytics_decimal_context():
            x = (Decimal("1") + irr_val) ** Decimal("-0.5")
            npv = Decimal("-100") - Decimal("50") * x + Decimal("200") * (x**2)
            assert abs(npv) < Decimal("1e-15")
            expected_x = (Decimal("50") + Decimal("82500").sqrt()) / Decimal("400")
            expected_r = (Decimal("1") / (expected_x**2)) - Decimal("1")
            assert abs(irr_val - expected_r) < Decimal("1e-14")

    def test_ruin_irregular_cadence_and_irr_no_root_suppression(self) -> None:
        t0 = _utc(2025, 1, 1)
        ruin_res = compute_cash_flow_aware_returns(
            [_eq_point(0, t0, "100"), _eq_point(1, t0 + timedelta(days=1), "0")]
        )
        assert ruin_res.ruin_reached is True
        assert AnalyticsWarningCode.ACCOUNT_RUIN_REACHED in ruin_res.warnings
        assert (
            ruin_res.annualized_twr_return.status == MetricAvailabilityStatus.UNDEFINED_ACCOUNT_RUIN
        )

        # Irregular spacing suppresses annualization even over >= 90d & >= 30 obs
        pts_irr = [
            _eq_point(i, t0 + timedelta(days=i), Decimal("1000") + Decimal(i)) for i in range(35)
        ]
        pts_irr.append(_eq_point(35, t0 + timedelta(days=120), Decimal("1040")))
        irr_cad_res = compute_cash_flow_aware_returns(pts_irr)
        assert irr_cad_res.annualization_suppressed is True
        assert AnalyticsWarningCode.ANNUALIZATION_SUPPRESSED_IRREGULAR in irr_cad_res.warnings
        assert (
            irr_cad_res.annualized_twr_return.status
            == MetricAvailabilityStatus.UNDEFINED_IRREGULAR_CADENCE
        )

        with pytest.raises(AnalyticsValidationError):
            compute_cash_flow_aware_returns([_eq_point(0, t0, "100"), _eq_point(1, t0, "100")])


class TestDrawdownsAndEpisodes:
    """Flow-neutral drawdown oracle, episodes, recovery & ongoing underwater state."""

    def test_deposit_does_not_mask_investment_drawdown_and_episodes(self) -> None:
        base = _utc(2025, 1, 1)
        # Clean integer-exact 5-point path:
        # w0=1.0 (pnl=0) -> w1=0.8 (pnl=-20, -20% DD) -> deposit +100 -> w2=0.8 (pnl=-20)
        # -> +25% recovery -> w3=1.0 (pnl=+25, Recovered!) -> -10% -> w4=0.9 (pnl=+2.5, Ongoing!)
        pts_clean = [
            _eq_point(0, base, "100", ext_flows="0"),
            _eq_point(1, base + timedelta(days=2), "80", ext_flows="0"),
            _eq_point(2, base + timedelta(days=3), "180", ext_flows="100"),
            _eq_point(3, base + timedelta(days=5), "225", ext_flows="100"),
            _eq_point(4, base + timedelta(days=6), "202.5", ext_flows="100"),
        ]
        cash = [
            _cash_entry(0, base, "100", "100"),
            _cash_entry(1, base + timedelta(days=3), "100", "200"),
        ]
        cfg = AnalyticsConfig(flow_timing_assumption=FlowTimingAssumption.END_OF_PERIOD)
        ret = compute_cash_flow_aware_returns(pts_clean, config=cfg, cash_entries=cash)
        dd = compute_drawdown_summary(ret, config=cfg)

        # Deposit did NOT erase the -20% drawdown on wealth index
        assert dd.points[2].drawdown_fraction == Decimal("0.2")
        assert dd.points[2].monetary_drawdown == Decimal("20")
        assert dd.max_drawdown_fraction.value == Decimal("0.2")
        assert dd.max_monetary_drawdown.value == Decimal("22.5")
        assert dd.episode_count == 2

        ep1, ep2 = dd.episodes
        assert ep1.is_recovered is True
        assert ep1.peak_utc == base
        assert ep1.trough_utc == base + timedelta(days=2)
        assert ep1.recovery_utc == base + timedelta(days=5)
        assert ep1.time_to_trough_days == Decimal("2")
        assert ep1.recovery_duration_days == Decimal("3")
        assert ep1.total_duration_days == Decimal("5")

        assert ep2.is_recovered is False
        assert ep2.recovery_utc is None
        assert ep2.max_depth_fraction == Decimal("0.1")
        assert dd.is_currently_under_water is True
        assert dd.current_drawdown_fraction.value == Decimal("0.1")
        assert dd.total_time_under_water_days == Decimal("6")
        assert dd.time_under_water_ratio.value == Decimal("1")

        dd_direct = compute_drawdowns_from_equity(pts_clean, config=cfg, cash_entries=cash)
        assert dd_direct == dd


class TestTradeStatsAndRiskMetrics:
    """Trade statistics oracle, fee reconciliation & Sharpe/Sortino/Calmar/VaR/ES gates."""

    def test_trade_stats_exact_oracle_and_all_wins_edge_cases(self) -> None:
        # 5 trades: +500, +300, -200, +10 (net 0 BE), -100; open_fee=5, close_fee=5 each
        trades = (
            _trade_entry(0, gross_pnl="500", open_fee="5", close_fee="5", close_fill_id="cf_1"),
            _trade_entry(1, gross_pnl="300", open_fee="5", close_fee="5", close_fill_id="cf_1"),
            _trade_entry(2, gross_pnl="-200", open_fee="5", close_fee="5", close_fill_id="cf_2"),
            _trade_entry(3, gross_pnl="10", open_fee="5", close_fee="5", close_fill_id="cf_3"),
            _trade_entry(4, gross_pnl="-100", open_fee="5", close_fee="5", close_fill_id="cf_4"),
        )
        snap = _dummy_snapshot(
            trades=trades,
            open_lot_fees="15",
            unrealized_gross="100",
            fees_charged="65",
            realized_fees="50",
            realized_gross="510",
            realized_net="460",
            funding_net="-5",
        )
        lot_stats = compute_trade_statistics(
            snap,
            config=AnalyticsConfig(trade_aggregation_level=TradeAggregationLevel.LOT_CLOSE_CYCLE),
        )
        assert lot_stats.total_closed_trades == 5
        assert lot_stats.winning_trades == 2
        assert lot_stats.losing_trades == 2
        assert lot_stats.breakeven_trades == 1
        assert lot_stats.win_rate.value == Decimal("0.4")
        assert lot_stats.average_winner.value == Decimal("390")
        assert lot_stats.average_loser.value == Decimal("-160")
        assert lot_stats.payoff_ratio.value == Decimal("390") / Decimal("160")
        assert lot_stats.expectancy_per_trade.value == Decimal("460") / Decimal("5")
        assert lot_stats.profit_factor.value == Decimal("780") / Decimal("320")
        assert lot_stats.max_consecutive_wins == 2
        assert lot_stats.max_consecutive_losses == 1
        assert lot_stats.total_pnl == Decimal("460") + Decimal("100") - Decimal("15") - Decimal("5")

        # FILL_CLOSE_EVENT merges cf_1 (+490 + 290 = +780) into 1 fill trade -> 4 closed fills
        fill_stats = compute_trade_statistics(
            snap,
            config=AnalyticsConfig(trade_aggregation_level=TradeAggregationLevel.FILL_CLOSE_EVENT),
        )
        assert fill_stats.total_closed_trades == 4
        assert fill_stats.winning_trades == 1
        assert fill_stats.average_winner.value == Decimal("780")

        # All-wins snapshot: average_loser, payoff_ratio, profit_factor MUST be UNDEFINED
        wins_only = _dummy_snapshot(
            trades=(_trade_entry(0, gross_pnl="200", open_fee="5", close_fee="5"),),
            fees_charged="10",
            realized_fees="10",
            realized_gross="200",
            realized_net="190",
        )
        wo_stats = compute_trade_statistics(wins_only)
        assert wo_stats.payoff_ratio.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        assert wo_stats.profit_factor.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        assert (
            wo_stats.average_loser.status == MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE
        )

    def test_risk_adjusted_ratios_suppression_and_core_var_es_parity(self) -> None:
        # 400 days (399d span), 39 returns with 12 negative returns & skew -> Sharpe/Sortino/Calmar
        t0 = _utc(2024, 1, 1)
        eq = Decimal("100000")
        pts = [_eq_point(0, t0, eq, blocked="10000")]
        for i in range(1, 40):
            r = Decimal("-0.015") if i <= 12 else Decimal("0.01")
            if i == 39:
                r = Decimal("0.08")
            eq = eq * (Decimal("1") + r)
            pts.append(
                _eq_point(
                    i,
                    t0 + timedelta(days=i * 10),
                    eq,
                    blocked="20000" if i == 39 else "10000",
                    breach=MarginBreachState.WARNING if i == 39 else MarginBreachState.NORMAL,
                )
            )

        cfg = AnalyticsConfig(
            annualization_convention=AnnualizationConvention.CUSTOM_PERIODS_PER_YEAR,
            custom_periods_per_year=Decimal("36.5"),
            variance_method=SampleVarianceMethod.SAMPLE_N_MINUS_1,
            risk_free_annual_rate=Decimal("0"),
            min_annualization_calendar_days=90,
            min_calmar_calendar_days=365,
            min_annualization_observations=30,
            min_downside_observations_for_sortino=10,
        )
        ret = compute_cash_flow_aware_returns(pts, config=cfg)
        dd = compute_drawdown_summary(ret, config=cfg)
        risk = compute_risk_adjusted_metrics(
            return_summary=ret, drawdown_summary=dd, equity_points=pts, config=cfg
        )
        assert risk.sharpe_ratio.status == MetricAvailabilityStatus.COMPUTED
        assert risk.sortino_ratio.status == MetricAvailabilityStatus.COMPUTED
        assert risk.calmar_ratio.status == MetricAvailabilityStatus.COMPUTED
        assert risk.sample_skewness.status == MetricAvailabilityStatus.COMPUTED
        assert risk.excess_kurtosis.status == MetricAvailabilityStatus.COMPUTED
        assert AnalyticsWarningCode.NON_GAUSSIAN_OPTIONS_SKEW in risk.warnings
        assert AnalyticsWarningCode.ZERO_CASH_YIELD_ASSUMED in risk.warnings
        assert risk.worst_margin_breach_state == MarginBreachState.WARNING

        # Direct parity against Phase 8 core.risk empirical VaR & ES inside 64-digit context
        with isolated_analytics_decimal_context():
            rets = [p.period_return for p in ret.periods if p.period_return is not None]
            losses = [-r for r in rets]
            var95_ref = compute_empirical_var_es(
                losses, Decimal("0.95"), method=EmpiricalQuantileMethod.EMPIRICAL_LOWER
            )
            var99_ref = compute_empirical_var_es(
                losses, Decimal("0.99"), method=EmpiricalQuantileMethod.EMPIRICAL_LOWER
            )
        assert risk.empirical_var_95_loss.value == var95_ref.var_loss
        assert risk.empirical_es_95_loss.value == var95_ref.expected_shortfall_loss
        assert risk.empirical_var_99_loss.value == var99_ref.var_loss
        assert risk.empirical_es_99_loss.value == var99_ref.expected_shortfall_loss

        # Zero volatility suppresses Sharpe & zero drawdown suppresses Calmar
        flat_pts = [_eq_point(i, t0 + timedelta(days=i * 10), "100000") for i in range(40)]
        flat_ret = compute_cash_flow_aware_returns(flat_pts, config=cfg)
        flat_dd = compute_drawdown_summary(flat_ret, config=cfg)
        flat_risk = compute_risk_adjusted_metrics(
            return_summary=flat_ret, drawdown_summary=flat_dd, equity_points=flat_pts, config=cfg
        )
        assert flat_risk.sharpe_ratio.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        assert flat_risk.calmar_ratio.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR


class TestExecutionFrictionSweeps:
    """Full deterministic simulator re-simulation friction sweeps & approximation warnings."""

    def test_full_resimulation_sweep_with_sqlite_repository(self, tmp_path: Path) -> None:
        db_path = tmp_path / "sweep_107.sqlite"
        contract = _contract()
        t0 = _utc(2025, 3, 3, 4, 0)
        t_buy = _utc(2025, 3, 3, 5, 0)
        t_sell = _utc(2025, 3, 4, 5, 0)
        t_end = _utc(2025, 3, 5, 5, 0)

        store = SQLiteHistoricalStore(db_path)
        try:
            store.save_instrument_versions((contract.instrument,))
            store.save_option_contracts((contract,))
            store.save_option_quotes(
                [
                    _quote(obs_ts=t_buy, bid="100.00", ask="102.00", last_price="101.00"),
                    _quote(
                        obs_ts=t_buy + timedelta(milliseconds=500),
                        bid="100.00",
                        ask="102.00",
                        last_price="101.00",
                    ),
                    _quote(obs_ts=t_sell, bid="106.00", ask="108.00", last_price="107.00"),
                    _quote(
                        obs_ts=t_sell + timedelta(milliseconds=500),
                        bid="106.00",
                        ask="108.00",
                        last_price="107.00",
                    ),
                    _quote(obs_ts=t_end, bid="106.00", ask="108.00", last_price="107.00"),
                ]
            )

            buy_order = OrderRequest(
                order_id="ord_buy_1",
                canonical_instrument_id=contract.canonical_contract_id,
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.DAY,
                quantity=Decimal("1"),
                decision_timestamp_utc=t_buy,
                currency="INR",
            )
            sell_order = OrderRequest(
                order_id="ord_sell_1",
                canonical_instrument_id=contract.canonical_contract_id,
                side=OrderSide.SELL,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.DAY,
                quantity=Decimal("1"),
                decision_timestamp_utc=t_sell,
                currency="INR",
            )

            base_policy = ExecutionPolicyConfig(
                latency=LatencyModelConfig(execution_delay_ms=100),
                slippage=SlippageAndImpactConfig(
                    latency_slippage_bps=Decimal("10"),
                    impact_coefficient=Decimal("0"),
                ),
            )
            fee_sched = _fee_schedule(brokerage="40.00")

            sweep_cfg = FrictionSweepConfig(
                sweep_id="sweep_107_full",
                baseline_scenario_id="base_1x",
                scenarios=(
                    FrictionScenarioSpec(
                        scenario_id="zero_0x",
                        description="Zero slippage and fees",
                        slippage_multiplier=Decimal("0"),
                        fee_multiplier=Decimal("0"),
                    ),
                    FrictionScenarioSpec(
                        scenario_id="base_1x",
                        description="Baseline 1x",
                        slippage_multiplier=Decimal("1"),
                        fee_multiplier=Decimal("1"),
                    ),
                    FrictionScenarioSpec(
                        scenario_id="stress_3x",
                        description="Severe 3x fees and 3x slippage",
                        slippage_multiplier=Decimal("3"),
                        fee_multiplier=Decimal("3"),
                        latency_multiplier=Decimal("2"),
                    ),
                ),
            )

            comp = run_execution_friction_sweep(
                sweep_config=sweep_cfg,
                repository=store,
                start_utc=t0,
                initial_capital=Decimal("100000"),
                base_currency="INR",
                orders=((buy_order, contract), (sell_order, contract)),
                base_execution_policy=base_policy,
                base_fee_schedule=fee_sched,
                mtm_timestamps_utc=(t_end,),
                margin_schedule=_margin_schedule(),
            )
        finally:
            store.close()

        assert comp.sweep_mode == FrictionSweepMode.FULL_RESIMULATION
        assert len(comp.scenario_results) == 3
        zero_res, base_res, stress_res = comp.scenario_results
        assert base_res.delta_total_pnl_vs_baseline == Decimal("0")
        assert zero_res.total_fees_and_taxes == Decimal("0")
        assert zero_res.total_slippage_and_impact_cost == Decimal("0")
        assert zero_res.total_pnl > base_res.total_pnl > stress_res.total_pnl
        assert stress_res.total_fees_and_taxes > base_res.total_fees_and_taxes > Decimal("0")
        assert stress_res.total_slippage_and_impact_cost > base_res.total_slippage_and_impact_cost
        assert base_res.total_pnl > Decimal("0")
        assert stress_res.total_pnl <= Decimal("0")
        assert comp.fragile_to_execution_costs is True
        assert AnalyticsWarningCode.FRAGILE_TO_EXECUTION_COSTS in comp.warnings

    def test_cost_stress_approximation_warnings_and_policy_rejection(self) -> None:
        cfg_ok = FrictionSweepConfig(
            sweep_id="approx_1",
            baseline_scenario_id="b1",
            scenarios=(
                FrictionScenarioSpec(scenario_id="b1", description="base"),
                FrictionScenarioSpec(
                    scenario_id="s2",
                    description="2x fee and slip",
                    fee_multiplier=Decimal("2"),
                    slippage_multiplier=Decimal("2"),
                ),
            ),
        )
        t0 = _utc(2025, 3, 1)
        order = OrderRequest(
            order_id="o1",
            canonical_instrument_id="NSE:NFO:NIFTY:OPT:20250626:CE:22000:V1",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            quantity=Decimal("1"),
            decision_timestamp_utc=t0,
            currency="INR",
        )
        fill = FillRecord(
            fill_id="f1",
            order_id="o1",
            canonical_instrument_id="NSE:NFO:NIFTY:OPT:20250626:CE:22000:V1",
            side=OrderSide.BUY,
            filled_quantity=Decimal("1"),
            fill_price=Decimal("100"),
            contract_multiplier=Decimal("50"),
            gross_notional_value=Decimal("5000"),
            net_cash_impact=Decimal("-5050"),
            currency="INR",
            executed_at_utc=t0,
            pricing=FillPricingBreakdown(
                quote_basis=ExecutionQuoteBasis.OBSERVED_TWO_SIDED_L1,
                anchor_price=Decimal("99"),
                latency_slippage_per_unit=Decimal("1"),
                depth_impact_per_unit=Decimal("0"),
                fallback_spread_per_unit=Decimal("0"),
                raw_execution_price=Decimal("100"),
                tick_size=Decimal("0.05"),
                rounded_fill_price=Decimal("100"),
                rounding_adjustment_per_unit=Decimal("0"),
                liquidity_source=LiquiditySourceKind.OBSERVED_L1_SIZE,
                quote_timestamp_utc=t0,
                quote_available_at_utc=t0,
            ),
            fee_breakdown=TransactionCostBreakdown(
                schedule_id="FS1",
                fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
                side=OrderSide.BUY,
                currency="INR",
                premium_turnover=Decimal("5000"),
                brokerage=Decimal("50"),
                taxable_service_base=Decimal("50"),
                total_charges=Decimal("50"),
            ),
        )
        dummy_rep = ExecutionReport(
            order_state=OrderStateSnapshot(
                order=order,
                status=OrderStatus.FILLED,
                submitted_at_utc=t0,
                accepted_at_utc=t0,
                terminal_at_utc=t0,
                requested_quantity=Decimal("1"),
                cumulative_filled_quantity=Decimal("1"),
                remaining_quantity=Decimal("0"),
                average_fill_price=Decimal("100"),
                fills=(fill,),
            ),
            fills=(fill,),
            total_gross_notional=Decimal("5000"),
            total_slippage_and_impact_cost=Decimal("50"),
            total_fees=Decimal("50"),
            total_net_cash_impact=Decimal("-5050"),
        )
        approx = run_cost_stress_sweep_approximation(
            sweep_config=cfg_ok,
            baseline_reports=[dummy_rep],
            baseline_net_realized_pnl=Decimal("80"),
            baseline_total_pnl=Decimal("80"),
            initial_capital=Decimal("10000"),
        )
        assert approx.sweep_mode == FrictionSweepMode.COST_STRESS_APPROXIMATION
        assert AnalyticsWarningCode.APPROXIMATE_FRICTION_SCALING in approx.warnings
        assert approx.scenario_results[1].delta_total_pnl_vs_baseline == Decimal("-100")
        assert approx.fragile_to_execution_costs is True

        bad_cfg = FrictionSweepConfig(
            sweep_id="bad_approx",
            baseline_scenario_id="b1",
            scenarios=(
                FrictionScenarioSpec(
                    scenario_id="b1",
                    description="illegal policy override in approx",
                    depth_overflow_policy_override=DepthOverflowPolicy.WALK_DEPTH_IMPACT,
                ),
            ),
        )
        with pytest.raises(FrictionSweepError):
            run_cost_stress_sweep_approximation(
                sweep_config=bad_cfg,
                baseline_reports=[dummy_rep],
                baseline_net_realized_pnl=Decimal("80"),
                baseline_total_pnl=Decimal("80"),
                initial_capital=Decimal("10000"),
            )


class TestBenchmarkEngine:
    """Causal benchmark conversion, Beta/Alpha/IR/TE oracles & anti-forward-fill checks."""

    def test_exact_beta_alpha_te_ir_and_relative_drawdown_oracle(self) -> None:
        # 21 days (20 aligned returns): strategy r_p = 2 * r_b + 0.001
        # Exact OLS: Beta == 2, Alpha_ann == 252 * 0.001 = 0.252
        t0 = _utc(2025, 1, 1)
        bm_ret_seq = [Decimal("0.01") if i % 2 == 0 else Decimal("-0.005") for i in range(20)]
        bm_lvls = [Decimal("1000")]
        p_lvls = [Decimal("100000")]
        for r_b in bm_ret_seq:
            bm_lvls.append(bm_lvls[-1] * (Decimal("1") + r_b))
            r_p = Decimal("2") * r_b + Decimal("0.001")
            p_lvls.append(p_lvls[-1] * (Decimal("1") + r_p))

        pts = [_eq_point(i, t0 + timedelta(days=i), p_lvls[i]) for i in range(21)]
        und_obs = [
            HistoricalUnderlyingObservation(
                underlying_id="NIFTY",
                price=bm_lvls[i],
                currency="INR",
                quote_timestamp_utc=t0 + timedelta(days=i),
                observation_timestamp_utc=t0 + timedelta(days=i),
                available_at_utc=t0 + timedelta(days=i),
                quality_status=DataQualityStatus.VALID,
                provenance=_prov(),
            )
            for i in range(21)
        ]
        bm_obs = benchmark_observations_from_underlying(und_obs)
        cfg = AnalyticsConfig(
            min_annualization_calendar_days=10,
            min_annualization_observations=5,
            min_benchmark_observations_for_beta_alpha=20,
            annualization_convention=AnnualizationConvention.TRADING_252,
        )
        ret_sum = compute_cash_flow_aware_returns(pts, config=cfg)
        bm_res = compare_against_benchmark(
            return_summary=ret_sum,
            benchmark_observations=bm_obs,
            benchmark_config=BenchmarkConfig(
                benchmark_id="NIFTY",
                return_kind=BenchmarkReturnKind.PRICE_RETURN,
                currency="INR",
            ),
            analytics_config=cfg,
            portfolio_currency="INR",
        )
        assert bm_res.aligned_period_count == 20
        assert bm_res.beta.value is not None
        assert abs(bm_res.beta.value - Decimal("2")) < Decimal("1e-25")
        assert bm_res.alpha_annualized.value is not None
        assert abs(bm_res.alpha_annualized.value - Decimal("0.252")) < Decimal("1e-22")
        assert bm_res.tracking_error_annualized.value is not None
        assert bm_res.tracking_error_annualized.value > Decimal("0")
        assert bm_res.information_ratio.status == MetricAvailabilityStatus.COMPUTED

    def test_causal_lookahead_and_missing_benchmark_no_forward_fill(self) -> None:
        t0 = _utc(2025, 1, 1)
        pts = [
            _eq_point(i, t0 + timedelta(days=i), Decimal("1000") + Decimal(i * 10))
            for i in range(4)
        ]
        ret_sum = compute_cash_flow_aware_returns(pts)
        # Observation at day 2 only becomes available at day 5 -> lookahead!
        # Observation at day 3 marked SUSPECT -> excluded!
        bm_obs = (
            BenchmarkObservation(
                timestamp_utc=t0,
                available_at_utc=t0,
                level=Decimal("100"),
                currency="INR",
                source="idx",
            ),
            BenchmarkObservation(
                timestamp_utc=t0 + timedelta(days=1),
                available_at_utc=t0 + timedelta(days=1),
                level=Decimal("105"),
                currency="INR",
                source="idx",
            ),
            BenchmarkObservation(
                timestamp_utc=t0 + timedelta(days=2),
                available_at_utc=t0 + timedelta(days=5),
                level=Decimal("110"),
                currency="INR",
                source="idx",
            ),
            BenchmarkObservation(
                timestamp_utc=t0 + timedelta(days=3),
                available_at_utc=t0 + timedelta(days=3),
                level=Decimal("115"),
                currency="INR",
                quality_status=DataQualityStatus.SUSPECT,
                source="idx",
            ),
        )
        res = compare_against_benchmark(
            return_summary=ret_sum,
            benchmark_observations=bm_obs,
            benchmark_config=BenchmarkConfig(benchmark_id="IDX", currency="INR"),
        )
        assert res.aligned_period_count == 1
        assert res.unaligned_portfolio_period_count == 2
        assert AnalyticsWarningCode.BENCHMARK_PARTIAL_ALIGNMENT in res.warnings

        with pytest.raises(BenchmarkAlignmentError):
            compare_against_benchmark(
                return_summary=ret_sum,
                benchmark_observations=bm_obs,
                benchmark_config=BenchmarkConfig(benchmark_id="IDX", currency="USD"),
                portfolio_currency="INR",
            )
        bm_back = compare_against_benchmark(
            return_summary=ret_sum,
            benchmark_observations=(
                BenchmarkObservation(
                    timestamp_utc=t0 - timedelta(minutes=10),
                    available_at_utc=t0 - timedelta(minutes=10),
                    level=Decimal("100"),
                    currency="INR",
                    source="idx",
                ),
                BenchmarkObservation(
                    timestamp_utc=t0 + timedelta(days=1) - timedelta(minutes=10),
                    available_at_utc=t0 + timedelta(days=1) - timedelta(minutes=10),
                    level=Decimal("105"),
                    currency="INR",
                    source="idx",
                ),
            ),
            benchmark_config=BenchmarkConfig(
                benchmark_id="IDX",
                currency="INR",
                alignment_policy=BenchmarkAlignmentPolicy.EXACT_WITHIN_BACKWARD_TOLERANCE,
                max_backward_tolerance_seconds=1800,
            ),
        )
        assert bm_back.aligned_period_count == 1


class TestReportingAndPersistence:
    """End-to-end FourLedgerAccountant reporting, canonical hashing & tamper guards."""

    def test_end_to_end_report_determinism_save_load_and_tamper_detection(
        self, tmp_path: Path
    ) -> None:
        t0 = _utc(2025, 3, 1, 4, 0)
        contract = _contract()
        db_path = tmp_path / "report_107.sqlite"

        def _build_accountant(store: SQLiteHistoricalStore) -> FourLedgerAccountant:
            clock = SimulationClock(t0)
            view = CausalDataView(store, clock)
            sim = HistoricalExecutionSimulator(
                policy=ExecutionPolicyConfig(),
                default_fee_schedule=_fee_schedule(),
            )
            acct = FourLedgerAccountant(
                account_id="acct_report_e2e",
                initial_capital=Decimal("100000"),
                base_currency="INR",
                opened_at_utc=t0,
                valuation_policy=ValuationPolicyConfig(),
                default_margin_schedule=_margin_schedule(),
                breach_policy=MarginBreachPolicy.RESTRICT_NEW_POSITIONS,
            )
            acct.register_contract(contract)
            acct.mark_to_market(as_of_utc=t0)

            t1 = _utc(2025, 3, 2, 5, 0)
            clock.advance_to(t1)
            rep1 = sim.simulate_order(
                order=OrderRequest(
                    order_id="o_rep_1",
                    canonical_instrument_id=contract.canonical_contract_id,
                    side=OrderSide.BUY,
                    order_type=OrderType.MARKET,
                    time_in_force=TimeInForce.DAY,
                    quantity=Decimal("1"),
                    decision_timestamp_utc=t1,
                    currency="INR",
                ),
                causal_view=view,
            )
            acct.ingest_execution_report(
                report=rep1,
                contract=contract,
                underlying_spots={"NIFTY": Decimal("22000")},
            )
            t1_mtm = _utc(2025, 3, 2, 6, 0)
            clock.advance_to(t1_mtm)
            acct.mark_to_market(
                as_of_utc=t1_mtm,
                causal_view=view,
                underlying_spots={"NIFTY": Decimal("22000")},
            )

            t2 = _utc(2025, 3, 3, 5, 0)
            clock.advance_to(t2)
            rep2 = sim.simulate_order(
                order=OrderRequest(
                    order_id="o_rep_2",
                    canonical_instrument_id=contract.canonical_contract_id,
                    side=OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    time_in_force=TimeInForce.DAY,
                    quantity=Decimal("1"),
                    decision_timestamp_utc=t2,
                    currency="INR",
                ),
                causal_view=view,
            )
            acct.ingest_execution_report(report=rep2, contract=contract)
            return acct

        store = SQLiteHistoricalStore(db_path)
        try:
            store.save_instrument_versions((contract.instrument,))
            store.save_option_contracts((contract,))
            store.save_option_quotes(
                [
                    _quote(obs_ts=_utc(2025, 3, 2, 5, 0), bid="100", ask="102", last_price="101"),
                    _quote(obs_ts=_utc(2025, 3, 3, 5, 0), bid="110", ask="112", last_price="111"),
                ]
            )
            acct1 = _build_accountant(store)
            acct2 = _build_accountant(store)
        finally:
            store.close()

        rep1 = generate_performance_report(report_id="rep_107", accountant=acct1)
        rep2 = generate_performance_report(report_id="rep_107", accountant=acct2)
        assert rep1.report_sha256 == rep2.report_sha256
        assert serialize_performance_report_json(rep1) == serialize_performance_report_json(rep2)
        assert "research model" in " ".join(rep1.limitations)

        out_path = tmp_path / "perf_report.json"
        saved = save_performance_report_json(rep1, out_path, base_dir=tmp_path)
        reloaded = load_performance_report_json(saved, base_dir=tmp_path)
        assert reloaded == rep1
        assert isinstance(reloaded, PerformanceAnalyticsReport)

        # Tampering detection
        raw_obj = json.loads(saved.read_text(encoding="utf-8"))
        raw_obj["report"]["trade_statistics"]["winning_trades"] = 999
        saved.write_text(json.dumps(raw_obj), encoding="utf-8")
        with pytest.raises(AnalyticsPersistenceError, match="SHA-256"):
            load_performance_report_json(saved, base_dir=tmp_path)

        # Bad schema version & traversal
        raw_obj["schema_version"] = "99.0.0"
        saved.write_text(json.dumps(raw_obj), encoding="utf-8")
        with pytest.raises(AnalyticsPersistenceError, match="schema_version"):
            load_performance_report_json(saved, base_dir=tmp_path)

        with pytest.raises(AnalyticsPersistenceError):
            save_performance_report_json(rep1, tmp_path / "bad.txt", base_dir=tmp_path)
        with pytest.raises(AnalyticsPersistenceError):
            save_performance_report_json(rep1, tmp_path.parent / "escape.json", base_dir=tmp_path)

    def test_unreconciled_check_and_byte_limit(self) -> None:
        acct = FourLedgerAccountant(
            account_id="acct_clean",
            initial_capital=Decimal("50000"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 1, 1),
            valuation_policy=ValuationPolicyConfig(),
            default_margin_schedule=_margin_schedule(),
        )
        rep = generate_performance_report(
            report_id="r_idle",
            accountant=acct,
            additional_limitations=("Custom research note",),
        )
        assert AnalyticsWarningCode.ZERO_CASH_YIELD_ASSUMED in rep.warnings
        assert "Custom research note" in rep.limitations

        import backtesting.analytics.reporting as rep_mod

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(rep_mod, "MAX_SERIALIZED_REPORT_BYTES", 100)
            with pytest.raises(AnalyticsResourceLimitError):
                serialize_performance_report_json(rep)

        with pytest.raises(AnalyticsValidationError):
            generate_performance_report(
                report_id="bad_acct",
                accountant="not_an_accountant",  # type: ignore[arg-type]
            )
        acct.cash_margin_ledger._cash_balance += Decimal("500")
        with pytest.raises(AnalyticsCalculationError):
            generate_performance_report(report_id="unrec", accountant=acct)


class TestAudit1AndAudit2Oracles:
    """Audit 1 remediation verification & Audit 2 independent mathematical recalculations."""

    def test_audit1_schema_calendar_drawdown_and_sweep_guards(self, tmp_path: Path) -> None:
        # 1. Valid signature report vs bad schema_version BEFORE SHA check triggers schema error
        acct = FourLedgerAccountant(
            account_id="acct_a1",
            initial_capital=Decimal("50000"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 3, 3, 4, 0),
        )
        rep = generate_performance_report(report_id="r_a1", accountant=acct)
        p = save_performance_report_json(rep, tmp_path / "r_a1.json", base_dir=tmp_path)
        bad_env = json.loads(p.read_text(encoding="utf-8"))
        bad_env["schema_version"] = "99.0.0"
        p.write_text(json.dumps(bad_env), encoding="utf-8")
        with pytest.raises(AnalyticsPersistenceError, match="schema_version"):
            load_performance_report_json(p, base_dir=tmp_path)

        # Missing & malformed JSON persistence checks
        with pytest.raises(AnalyticsPersistenceError, match="does not exist"):
            load_performance_report_json(tmp_path / "missing.json", base_dir=tmp_path)
        bad_json = tmp_path / "corrupt.json"
        bad_json.write_text("{bad json", encoding="utf-8")
        with pytest.raises(AnalyticsPersistenceError, match="Malformed"):
            load_performance_report_json(bad_json, base_dir=tmp_path)

        # 2. compute_drawdown_summary runtime argument check
        with pytest.raises(AnalyticsValidationError):
            compute_drawdown_summary("not_a_summary")  # type: ignore[arg-type]

        # 3. TRADING_DATE_END_OF_DAY requires calendar even on 0 periods; valid calendar aligns EOD
        cal = build_nse_default_session_calendar()
        t_open = _utc(2025, 3, 3, 4, 0)
        t_day2 = _utc(2025, 3, 4, 4, 0)
        ret_ok = compute_cash_flow_aware_returns(
            [_eq_point(0, t_open, "1000"), _eq_point(1, t_day2, "1050")]
        )
        with pytest.raises(BenchmarkAlignmentError, match="HistoricalExchangeCalendar"):
            compare_against_benchmark(
                return_summary=compute_cash_flow_aware_returns([]),
                benchmark_observations=(),
                benchmark_config=BenchmarkConfig(
                    benchmark_id="B",
                    currency="INR",
                    alignment_policy=BenchmarkAlignmentPolicy.TRADING_DATE_END_OF_DAY,
                ),
            )
        bm_eod = compare_against_benchmark(
            return_summary=ret_ok,
            benchmark_observations=(
                BenchmarkObservation(
                    timestamp_utc=_utc(2025, 3, 3, 3, 50),
                    available_at_utc=_utc(2025, 3, 3, 3, 50),
                    level=Decimal("100"),
                    currency="INR",
                    source="nse",
                ),
                BenchmarkObservation(
                    timestamp_utc=_utc(2025, 3, 4, 3, 55),
                    available_at_utc=_utc(2025, 3, 4, 3, 55),
                    level=Decimal("102"),
                    currency="INR",
                    source="nse",
                ),
            ),
            benchmark_config=BenchmarkConfig(
                benchmark_id="B",
                currency="INR",
                alignment_policy=BenchmarkAlignmentPolicy.TRADING_DATE_END_OF_DAY,
            ),
            exchange_calendar=cal,
        )
        assert bm_eod.aligned_period_count == 1
        assert bm_eod.benchmark_cumulative_return.value == Decimal("0.02")

        # 4. Sweep MTM before start_utc & approx invalid inputs rejected
        con = _contract()
        ord1 = OrderRequest(
            order_id="o_sw_1",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            quantity=Decimal("1"),
            decision_timestamp_utc=_utc(2025, 3, 3, 5, 0),
            currency="INR",
        )
        store = SQLiteHistoricalStore(tmp_path / "a1_sweep.sqlite")
        try:
            with pytest.raises(FrictionSweepError, match="precedes start_utc"):
                run_execution_friction_sweep(
                    sweep_config=FrictionSweepConfig(
                        sweep_id="bad_mtm",
                        baseline_scenario_id="b",
                        scenarios=(FrictionScenarioSpec(scenario_id="b", description="base"),),
                    ),
                    repository=store,
                    start_utc=_utc(2025, 3, 3, 4, 0),
                    initial_capital=Decimal("10000"),
                    base_currency="INR",
                    orders=((ord1, con),),
                    base_execution_policy=ExecutionPolicyConfig(),
                    mtm_timestamps_utc=(_utc(2025, 3, 2, 4, 0),),
                )
        finally:
            store.close()

        with pytest.raises(FrictionSweepError, match="ExecutionReport"):
            run_cost_stress_sweep_approximation(
                sweep_config=FrictionSweepConfig(
                    sweep_id="bad_rep",
                    baseline_scenario_id="b",
                    scenarios=(FrictionScenarioSpec(scenario_id="b", description="base"),),
                ),
                baseline_reports=["bad_item"],  # type: ignore[list-item]
                baseline_net_realized_pnl=Decimal("0"),
                baseline_total_pnl=Decimal("0"),
                initial_capital=Decimal("10000"),
            )

    def test_audit2_independent_oracles_irr_sortino_mar_beta_and_zero_var_benchmark(self) -> None:
        # Oracle A: Asymmetric 4-cash-flow IRR verified independently via exp(-tau * ln(1 + r))
        # t0=0: -10000; t1=90d: -5000 (deposit); t2=180d: +3000 (withdrawal); t3=365d: +14500
        t0 = _utc(2025, 1, 1)
        t1 = t0 + timedelta(days=90)
        t2 = t0 + timedelta(days=180)
        t3 = t0 + timedelta(days=365)
        pts_cf = [
            _eq_point(0, t0, "10000", ext_flows="0"),
            _eq_point(1, t1, "15200", ext_flows="5000"),
            _eq_point(2, t2, "12800", ext_flows="2000"),
            _eq_point(3, t3, "14500", ext_flows="2000"),
        ]
        cash_cf = [
            _cash_entry(0, t1, "5000", "15000", kind=CashEntryKind.INITIAL_CAPITAL_DEPOSIT),
            _cash_entry(1, t2, "-3000", "12000", kind=CashEntryKind.CAPITAL_WITHDRAWAL),
        ]
        ret_cf = compute_cash_flow_aware_returns(pts_cf, cash_entries=cash_cf)
        irr_r = ret_cf.money_weighted_return.annualized_irr.value
        assert irr_r is not None
        with isolated_analytics_decimal_context():
            ln_1pr = decimal_ln(Decimal("1") + irr_r)
            npv_check = (
                Decimal("-10000")
                - Decimal("5000") * decimal_exp(-(Decimal("90") / Decimal("365")) * ln_1pr)
                + Decimal("3000") * decimal_exp(-(Decimal("180") / Decimal("365")) * ln_1pr)
                + Decimal("14500") * decimal_exp(-ln_1pr)
            )
            assert abs(npv_check) < Decimal("1e-18")

        # Oracle B: Independent Beta/Alpha/IR with non-zero Rf = 0.065 and POPULATION_N variance,
        # plus Sortino MAR = 0.002 manual recalculation
        bm_rets = [Decimal("0.012") if i % 3 == 0 else Decimal("-0.004") for i in range(25)]
        st_rets = [
            (Decimal("1.5") * rb + Decimal("0.003")) if i % 2 == 0 else (Decimal("1.5") * rb)
            for i, rb in enumerate(bm_rets)
        ]
        b_lvl = Decimal("1000")
        p_lvl = Decimal("50000")
        bm_series = [
            BenchmarkObservation(
                timestamp_utc=t0,
                available_at_utc=t0,
                level=b_lvl,
                currency="INR",
                source="oracle_idx",
            )
        ]
        eq_series = [_eq_point(0, t0, p_lvl)]
        for i in range(25):
            b_lvl = b_lvl * (Decimal("1") + bm_rets[i])
            p_lvl = p_lvl * (Decimal("1") + st_rets[i])
            ts = t0 + timedelta(days=(i + 1) * 4)  # 100 calendar days, 25 marks (or set min_obs=20)
            bm_series.append(
                BenchmarkObservation(
                    timestamp_utc=ts,
                    available_at_utc=ts,
                    level=b_lvl,
                    currency="INR",
                    source="oracle_idx",
                )
            )
            eq_series.append(_eq_point(i + 1, ts, p_lvl))

        cfg_b = AnalyticsConfig(
            annualization_convention=AnnualizationConvention.CUSTOM_PERIODS_PER_YEAR,
            custom_periods_per_year=Decimal("91.25"),
            variance_method=SampleVarianceMethod.POPULATION_N,
            risk_free_annual_rate=Decimal("0.065"),
            downside_mar_periodic=Decimal("0.002"),
            min_annualization_calendar_days=90,
            min_annualization_observations=20,
            min_downside_observations_for_sortino=5,
            min_benchmark_observations_for_beta_alpha=20,
        )
        ret_b = compute_cash_flow_aware_returns(eq_series, config=cfg_b)
        dd_b = compute_drawdown_summary(ret_b, config=cfg_b)
        risk_b = compute_risk_adjusted_metrics(
            return_summary=ret_b, drawdown_summary=dd_b, equity_points=eq_series, config=cfg_b
        )
        comp_b = compare_against_benchmark(
            return_summary=ret_b,
            benchmark_observations=bm_series,
            benchmark_config=BenchmarkConfig(benchmark_id="ORC", currency="INR"),
            analytics_config=cfg_b,
            portfolio_currency="INR",
        )

        # Independent from-scratch formulas in 64-digit context
        with isolated_analytics_decimal_context():
            n_d = Decimal(25)
            p_ann = Decimal("91.25")
            rf_per = Decimal("0.065") / p_ann
            mean_p = sum(st_rets, Decimal("0")) / n_d
            mean_b = sum(bm_rets, Decimal("0")) / n_d
            cov_pb = (
                sum((p - mean_p) * (b - mean_b) for p, b in zip(st_rets, bm_rets, strict=True))
                / n_d
            )
            var_b = sum(((b - mean_b) ** 2 for b in bm_rets), Decimal("0")) / n_d
            exp_beta = cov_pb / var_b
            exp_alpha = ((mean_p - rf_per) - exp_beta * (mean_b - rf_per)) * p_ann
            acts = [p - b for p, b in zip(st_rets, bm_rets, strict=True)]
            mean_a = sum(acts, Decimal("0")) / n_d
            te_per = decimal_sqrt(sum(((a - mean_a) ** 2 for a in acts), Decimal("0")) / n_d)
            exp_ir = (mean_a / te_per) * decimal_sqrt(p_ann)

            mar = Decimal("0.002")
            exp_dd_dev = decimal_sqrt(
                sum((min(Decimal("0"), r - mar) ** 2 for r in st_rets), Decimal("0")) / n_d
            )
            exp_sortino = ((mean_p - rf_per) / exp_dd_dev) * decimal_sqrt(p_ann)

        assert comp_b.beta.value is not None
        assert abs(comp_b.beta.value - exp_beta) < Decimal("1e-24")
        assert comp_b.alpha_annualized.value is not None
        assert abs(comp_b.alpha_annualized.value - exp_alpha) < Decimal("1e-22")
        assert comp_b.information_ratio.value is not None
        assert abs(comp_b.information_ratio.value - exp_ir) < Decimal("1e-22")
        assert risk_b.periodic_downside_deviation.value is not None
        assert abs(risk_b.periodic_downside_deviation.value - exp_dd_dev) < Decimal("1e-24")
        assert risk_b.sortino_ratio.value is not None
        assert abs(risk_b.sortino_ratio.value - exp_sortino) < Decimal("1e-22")

        # Zero-variance constant benchmark yields UNDEFINED_ZERO_DENOMINATOR for beta/alpha
        flat_bm = [
            BenchmarkObservation(
                timestamp_utc=t0 + timedelta(days=i * 4),
                available_at_utc=t0 + timedelta(days=i * 4),
                level=Decimal("1000"),
                currency="INR",
                source="flat",
            )
            for i in range(26)
        ]
        comp_flat = compare_against_benchmark(
            return_summary=ret_b,
            benchmark_observations=flat_bm,
            benchmark_config=BenchmarkConfig(benchmark_id="FLAT", currency="INR"),
            analytics_config=cfg_b,
        )
        assert comp_flat.beta.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        assert (
            comp_flat.alpha_annualized.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        )

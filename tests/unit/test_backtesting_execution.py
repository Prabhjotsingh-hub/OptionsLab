"""Comprehensive unit, causal, numerical, fee & multi-leg tests for Phase 10.5 execution."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from decimal import (
    Decimal,
    FloatOperation,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import backtesting
import backtesting.execution as bt_exec
from backtesting import (
    MAX_CHILD_SLICES_PER_ORDER,
    MAX_FEE_SCHEDULES_IN_REGISTRY,
    MAX_FILLS_PER_ORDER,
    MAX_ORDERS_PER_PACKAGE,
    BacktestEventKind,
    BrokeragePricingKind,
    CancelFillRacePolicy,
    CancelOrderRequest,
    CausalDataView,
    ChargeRoundingRule,
    DepthOverflowPolicy,
    ExecutionOrderTracker,
    ExecutionPolicyConfig,
    ExecutionProvenanceFlag,
    ExecutionQuoteBasis,
    ExecutionReport,
    ExecutionResourceLimitError,
    ExecutionValidationError,
    FallbackQuoteMode,
    FeeChargeBasis,
    FeeScheduleError,
    FillRecord,
    FreezeQuantityPolicy,
    HistoricalExecutionSimulator,
    LatencyModelConfig,
    LiquidityEvaluation,
    LiquiditySourceKind,
    MultiLegExecutionMode,
    MultiLegOrderPackageRequest,
    OHLCVAmbiguousLimitPolicy,
    OrderRejectionReason,
    OrderSide,
    OrderStateTransitionError,
    OrderStatus,
    OrderType,
    ReplayConfig,
    ReplayCoordinator,
    SequentialLegOrdering,
    SimulationClock,
    SimulationEvent,
    SimultaneousFillPolicy,
    SlippageAndImpactConfig,
    StatutoryFeeComponentStatus,
    TimeInForce,
    UnhedgedExposureStatus,
    VersionedFeeSchedule,
    VersionedFeeScheduleRegistry,
    build_multileg_package_from_strategy,
    calculate_transaction_costs,
    execute_multileg_package,
    round_price_to_tick_against_trader,
    summarize_execution_reports,
)
from backtesting.execution.exceptions import ExecutionCausalityError
from core.enums import (
    BarInterval,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    PositionDirection,
    SettlementType,
    TradingSessionStatus,
)
from core.models.option import OptionContract
from core.models.strategy import Strategy, StrategyLeg
from market_data.historical import (
    DataOrigin,
    ExpiryCadence,
    HistoricalDataGrade,
    HistoricalDataProvenance,
    HistoricalInstrumentVersion,
    HistoricalOptionContract,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    JsonlHistoricalStore,
    SQLiteHistoricalStore,
    build_nse_default_session_calendar,
)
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


def _prov(
    source: str = "nse_feed_l1",
    origin: DataOrigin = DataOrigin.OBSERVED,
) -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source=source,
        data_origin=origin,
        dataset_id="ds_105",
        ingestion_batch_id="b1",
    )


def _contract(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    underlying: str = "NIFTY",
    option_type: OptionType = OptionType.CALL,
    strike: str = "22000",
    exp: date = date(2025, 3, 27),
    eff_from: datetime | None = None,
    eff_to: datetime | None = None,
    avail_at: datetime | None = None,
    multiplier: str = "50",
    tick_size: str = "0.05",
    freeze_qty: str | None = "1800",
    status: InstrumentStatus = InstrumentStatus.ACTIVE,
    currency: str = "INR",
) -> HistoricalOptionContract:
    ef = eff_from or _utc(2025, 3, 1, 0, 0)
    inst = HistoricalInstrumentVersion(
        canonical_instrument_id=cid,
        underlying_id=underlying,
        exchange="NSE",
        segment="NFO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol=(
            f"{underlying}25MAR{strike}{'CE' if option_type == OptionType.CALL else 'PE'}"
        ),
        currency=currency,
        status=status,
        effective_from_utc=ef,
        effective_to_utc=eff_to,
        available_at_utc=avail_at or ef,
        multiplier=Decimal(multiplier),
        tick_size=Decimal(tick_size),
        freeze_quantity=Decimal(freeze_qty) if freeze_qty is not None else None,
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
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    obs_ts: datetime,
    avail_ts: datetime | None = None,
    bid: str | None = "100.00",
    ask: str | None = "101.00",
    bid_size: str | None = "50",
    ask_size: str | None = "50",
    last_price: str | None = "100.50",
    closing_settlement_price: str | None = None,
    volume: str | None = "1000",
    iv: str | None = "0.18",
    origin: DataOrigin = DataOrigin.OBSERVED,
    session_status: TradingSessionStatus = TradingSessionStatus.REGULAR,
    quality_status: DataQualityStatus = DataQualityStatus.VALID,
) -> HistoricalOptionQuote:
    return HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        bid_size=Decimal(bid_size) if bid_size is not None else None,
        ask_size=Decimal(ask_size) if ask_size is not None else None,
        last_price=Decimal(last_price) if last_price is not None else None,
        closing_settlement_price=(
            Decimal(closing_settlement_price) if closing_settlement_price is not None else None
        ),
        volume=Decimal(volume) if volume is not None else None,
        observed_implied_volatility=Decimal(iv) if iv is not None else None,
        quote_timestamp_utc=obs_ts,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts or obs_ts,
        session_status=session_status,
        quality_status=quality_status,
        provenance=_prov(origin=origin),
    )


def _sample_schedule(
    *,
    schedule_id: str = "TEST_NSE_V1",
    eff_from: date = date(2025, 1, 1),
    eff_to: date | None = date(2025, 12, 31),
    brokerage_kind: BrokeragePricingKind = BrokeragePricingKind.FLAT_PER_ORDER,
    brokerage_value: str | None = "20.00",
    strict: bool = False,
) -> VersionedFeeSchedule:
    """Construct an explicit test-only parameterized fee schedule (never production defaults)."""
    return VersionedFeeSchedule(
        schedule_id=schedule_id,
        jurisdiction="IN",
        exchange="NSE",
        segment="NFO",
        currency="INR",
        effective_from_date=eff_from,
        effective_to_date=eff_to,
        authoritative_source_references=("TEST_SYNTHETIC_FIXTURE_TARIFF_2025",),
        brokerage_kind=brokerage_kind,
        brokerage_value=Decimal(brokerage_value) if brokerage_value is not None else None,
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
        strict_require_all_components=strict,
    )


class TestExecutionModelsAndPurity:
    """Validate pure-Decimal invariants, AST purity, exports, and resource limits."""

    def test_ast_purity_zero_floats_and_forbidden_modules(self) -> None:
        exec_dir = _ROOT / "backtesting" / "execution"
        py_files = sorted(exec_dir.rglob("*.py"))
        assert len(py_files) >= 10
        forbidden_imports = {
            "httpx",
            "websockets",
            "requests",
            "sqlite3",
            "numpy",
            "scipy",
            "pandas",
            "random",
        }
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    pytest.fail(f"Binary float constant {node.value!r} forbidden in {path.name}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden_imports, f"Forbidden import {top} in {path}"
                if isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden_imports, f"Forbidden import {top} in {path}"
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "now"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "datetime"
                ):
                    pytest.fail(f"Wall-clock datetime.now() forbidden in {path.name}")

    def test_exports_and_model_validation_errors(self) -> None:
        assert set(bt_exec.__all__).issubset(set(backtesting.__all__))
        t0 = _utc(2025, 3, 20, 5, 0)

        # Reject binary float in Decimal fields, MARKET + limit_price, LIMIT without limit_price
        with pytest.raises(ValidationError):
            bt_exec.OrderRequest(
                order_id="o_bad_float",
                canonical_instrument_id="C1",
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                quantity=Decimal("1"),
                limit_price=10.5,  # type: ignore[arg-type]
                decision_timestamp_utc=t0,
                currency="INR",
            )
        with pytest.raises(ValidationError):
            bt_exec.OrderRequest(
                order_id="o_bad_frac",
                canonical_instrument_id="C1",
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=Decimal("1.5"),
                decision_timestamp_utc=t0,
                currency="INR",
            )
        with pytest.raises(ValidationError):
            bt_exec.OrderRequest(
                order_id="o_bad_mkt_lim",
                canonical_instrument_id="C1",
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=Decimal("1"),
                limit_price=Decimal("100"),
                decision_timestamp_utc=t0,
                currency="INR",
            )
        with pytest.raises(ValidationError):
            bt_exec.OrderRequest(
                order_id="o_bad_lim_none",
                canonical_instrument_id="C1",
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                quantity=Decimal("1"),
                limit_price=None,
                decision_timestamp_utc=t0,
                currency="INR",
            )
        with pytest.raises(ValidationError):
            bt_exec.OrderRequest(
                order_id="o_bad_exp",
                canonical_instrument_id="C1",
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=Decimal("1"),
                decision_timestamp_utc=t0,
                expires_at_utc=t0 - timedelta(seconds=1),
                currency="INR",
            )

        # Deep freeze check on OrderRequest metadata & policy config coherence
        ok_order = bt_exec.OrderRequest(
            order_id="o_meta",
            canonical_instrument_id="C1",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("2"),
            decision_timestamp_utc=t0,
            currency="INR",
            metadata={"tag": "alpha"},
        )
        with pytest.raises(TypeError):
            ok_order.metadata["tag"] = "mutated"  # type: ignore[index]

        with pytest.raises(ValidationError):
            ExecutionPolicyConfig(min_execution_grade="REJECTED")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            ExecutionPolicyConfig(allow_one_sided_sell_haircut=True)
        with pytest.raises(ExecutionResourceLimitError):
            ExecutionPolicyConfig(
                friction_sensitivity_multipliers=tuple(
                    Decimal(str(i + 1)) for i in range(bt_exec.MAX_SENSITIVITY_MULTIPLIERS + 1)
                )
            )
        assert MAX_ORDERS_PER_PACKAGE == 16
        assert MAX_FILLS_PER_ORDER == 500
        assert MAX_CHILD_SLICES_PER_ORDER == 250


class TestOrderLifecycleAndCancelRace:
    """Verify strict finite state machine, no overfills/duplicates, and cancel/fill races."""

    def test_state_machine_partial_fills_and_guards(self) -> None:
        t0 = _utc(2025, 3, 20, 5, 0)
        order = bt_exec.OrderRequest(
            order_id="ord_sm_1",
            canonical_instrument_id="C1",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("10"),
            limit_price=Decimal("105.00"),
            decision_timestamp_utc=t0,
            currency="INR",
        )
        lat = LatencyModelConfig(
            submission_latency_ms=10, acceptance_latency_ms=20, execution_delay_ms=30
        )
        tracker = ExecutionOrderTracker(order, lat)
        assert tracker.snapshot().status == OrderStatus.CREATED
        with pytest.raises(OrderStateTransitionError):
            tracker.resolve_before_fill(t0 + timedelta(milliseconds=60), ExecutionPolicyConfig())

        tracker.submit_and_accept()
        assert tracker.snapshot().status == OrderStatus.ACCEPTED
        with pytest.raises(ExecutionCausalityError):
            tracker.resolve_before_fill(t0 + timedelta(milliseconds=59), ExecutionPolicyConfig())

        sched = _sample_schedule()
        t_fill1 = t0 + timedelta(milliseconds=60)
        pricing = bt_exec.FillPricingBreakdown(
            quote_basis=ExecutionQuoteBasis.OBSERVED_TWO_SIDED_L1,
            anchor_price=Decimal("100.00"),
            latency_slippage_per_unit=Decimal("0"),
            depth_impact_per_unit=Decimal("0"),
            fallback_spread_per_unit=Decimal("0"),
            raw_execution_price=Decimal("100.00"),
            tick_size=Decimal("0.05"),
            rounded_fill_price=Decimal("100.00"),
            rounding_adjustment_per_unit=Decimal("0"),
            liquidity_source=LiquiditySourceKind.OBSERVED_L1_SIZE,
        )
        fee1 = calculate_transaction_costs(
            schedule=sched,
            trade_date=t_fill1.date(),
            side=OrderSide.BUY,
            currency="INR",
            premium_turnover=Decimal("30000"),
            filled_quantity=Decimal("6"),
        )
        fill1 = FillRecord(
            fill_id="f1",
            order_id="ord_sm_1",
            slice_index=0,
            total_slices=1,
            canonical_instrument_id="C1",
            side=OrderSide.BUY,
            filled_quantity=Decimal("6"),
            contract_multiplier=Decimal("50"),
            fill_price=Decimal("100.00"),
            gross_notional_value=Decimal("30000"),
            currency="INR",
            executed_at_utc=t_fill1,
            pricing=pricing,
            fee_breakdown=fee1,
            net_cash_impact=-(Decimal("30000") + fee1.total_charges),
        )
        tracker.apply_fill(fill1)
        assert tracker.status == OrderStatus.PARTIALLY_FILLED
        assert tracker.remaining_quantity == Decimal("4")

        # Duplicate fill_id rejected cleanly
        with pytest.raises(OrderStateTransitionError):
            tracker.apply_fill(fill1)

        # Cannot reject after partial fill
        with pytest.raises(OrderStateTransitionError):
            tracker.reject(OrderRejectionReason.QUOTE_UNAVAILABLE, t_fill1 + timedelta(seconds=1))

        # Overfill rejected cleanly
        overfill = fill1.model_copy(
            update={
                "fill_id": "f_over",
                "filled_quantity": Decimal("5"),
                "gross_notional_value": Decimal("25000"),
                "fee_breakdown": fee1.model_copy(update={"premium_turnover": Decimal("25000")}),
                "net_cash_impact": -(Decimal("25000") + fee1.total_charges),
            }
        )
        with pytest.raises(OrderStateTransitionError):
            tracker.apply_fill(overfill)

        # Complete remaining 4 lots
        t_fill2 = t_fill1 + timedelta(seconds=1)
        fee2 = calculate_transaction_costs(
            schedule=sched,
            trade_date=t_fill2.date(),
            side=OrderSide.BUY,
            currency="INR",
            premium_turnover=Decimal("20000"),
            filled_quantity=Decimal("4"),
            prior_cumulative_brokerage=tracker.cumulative_brokerage_charged,
            is_additional_partial_fill=True,
        )
        assert fee2.brokerage == Decimal("0")
        fill2 = FillRecord(
            fill_id="f2",
            order_id="ord_sm_1",
            slice_index=0,
            total_slices=1,
            canonical_instrument_id="C1",
            side=OrderSide.BUY,
            filled_quantity=Decimal("4"),
            contract_multiplier=Decimal("50"),
            fill_price=Decimal("100.00"),
            gross_notional_value=Decimal("20000"),
            currency="INR",
            executed_at_utc=t_fill2,
            pricing=pricing,
            fee_breakdown=fee2,
            net_cash_impact=-(Decimal("20000") + fee2.total_charges),
        )
        tracker.apply_fill(fill2)
        assert tracker.snapshot().status == OrderStatus.FILLED
        assert tracker.is_terminal

        # Terminal order refuses cancel or extra fills
        with pytest.raises(OrderStateTransitionError):
            tracker.cancel_immediately(t_fill2 + timedelta(seconds=1))
        snap = tracker.snapshot()
        assert snap.cumulative_filled_quantity == Decimal("10")
        assert snap.remaining_quantity == Decimal("0")
        assert snap.average_fill_price == Decimal("100.00")

    def test_simultaneous_cancel_vs_fill_race_policies(self, tmp_path: Path) -> None:
        store = SQLiteHistoricalStore(tmp_path / "race.db")
        t0 = _utc(2025, 3, 20, 5, 0)
        t_exec = _utc(2025, 3, 20, 5, 1)
        con = _contract(eff_from=_utc(2025, 3, 1, 0, 0))
        q = _quote(obs_ts=t_exec, avail_ts=t_exec, ask="102.00", ask_size="5")
        store.save_instrument_versions((con.instrument,))
        store.save_option_contracts((con,))
        store.save_option_quotes((q,))

        sched = _sample_schedule()
        order = bt_exec.OrderRequest(
            order_id="ord_race",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("10"),
            decision_timestamp_utc=t0,
            currency="INR",
        )
        cancel = CancelOrderRequest(
            cancel_request_id="can_1",
            order_id="ord_race",
            requested_at_utc=_utc(2025, 3, 20, 5, 0, 30),
            cancel_latency_ms=30_000,  # effective_cancel_utc == t_exec exactly!
        )
        assert cancel.effective_cancel_utc == t_exec
        clock = SimulationClock(t_exec)
        view = CausalDataView(store, clock)

        # Case 1: CANCEL_WINS (default) -> zero fill, CANCELLED
        sim_cancel = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(cancel_fill_race_policy=CancelFillRacePolicy.CANCEL_WINS),
            default_fee_schedule=sched,
        )
        rep_cancel = sim_cancel.simulate_order(
            order=order, causal_view=view, eval_timestamps_utc=(t_exec,), cancel_request=cancel
        )
        assert rep_cancel.order_state.status == OrderStatus.CANCELLED
        assert rep_cancel.order_state.cumulative_filled_quantity == Decimal("0")

        # Case 2: FILL_IF_ELIGIBLE fills 5 lots and cancels residual 5 lots immediately
        sim_fill = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                cancel_fill_race_policy=CancelFillRacePolicy.FILL_IF_ELIGIBLE
            ),
            default_fee_schedule=sched,
        )
        rep_fill = sim_fill.simulate_order(
            order=order, causal_view=view, eval_timestamps_utc=(t_exec,), cancel_request=cancel
        )
        assert rep_fill.order_state.status == OrderStatus.CANCELLED
        assert rep_fill.order_state.cumulative_filled_quantity == Decimal("5")
        assert ExecutionProvenanceFlag.PARTIAL_FILL_UNFILLED_REMAINDER in (
            rep_fill.order_state.provenance_flags
        )


class TestPricingLiquidityFreezeAndCausality:
    """Test tick rounding, spread crossing, slippage, liquidity, Bhavcopy/OHLCV, & causal bounds."""

    def test_tick_rounding_against_trader_and_slippage_sensitivity(self) -> None:
        # BUY rounds UP, SELL rounds DOWN, clamped >= tick
        assert round_price_to_tick_against_trader(
            Decimal("100.01"), Decimal("0.05"), OrderSide.BUY
        ) == Decimal("100.05")
        assert round_price_to_tick_against_trader(
            Decimal("100.04"), Decimal("0.05"), OrderSide.SELL
        ) == Decimal("100.00")
        assert round_price_to_tick_against_trader(
            Decimal("0.01"), Decimal("0.05"), OrderSide.SELL
        ) == Decimal("0.05")

    def test_causal_lookahead_prevention_sqlite_and_jsonl(self, tmp_path: Path) -> None:
        t0 = _utc(2025, 3, 20, 5, 0)
        t_delayed = _utc(2025, 3, 20, 5, 1)  # quote observed at 05:00 but available at 05:01!
        con = _contract(eff_from=_utc(2025, 3, 1, 0, 0))
        q_future_avail = _quote(obs_ts=t0, avail_ts=t_delayed, bid="99.00", ask="101.00")

        sqlite_store = SQLiteHistoricalStore(tmp_path / "causal.db")
        jsonl_store = JsonlHistoricalStore(tmp_path / "causal_jsonl")
        for store in (sqlite_store, jsonl_store):
            store.save_instrument_versions((con.instrument,))
            store.save_option_contracts((con,))
            store.save_option_quotes((q_future_avail,))

        sched = _sample_schedule()
        sim = HistoricalExecutionSimulator(default_fee_schedule=sched)
        order = bt_exec.OrderRequest(
            order_id="ord_causal",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("10"),
            decision_timestamp_utc=t0,
            currency="INR",
        )

        # At clock=t0, quote available_at_utc=t_delayed is invisible -> REJECTED QUOTE_UNAVAILABLE
        for store in (sqlite_store, jsonl_store):
            view_t0 = CausalDataView(store, SimulationClock(t0))
            rep_t0 = sim.simulate_order(order=order, causal_view=view_t0)
            assert rep_t0.order_state.status == OrderStatus.REJECTED
            assert rep_t0.order_state.rejection_reason == OrderRejectionReason.QUOTE_UNAVAILABLE

            # Cannot evaluate at future timestamp ahead of clock
            with pytest.raises(ExecutionCausalityError):
                sim.simulate_order(
                    order=order, causal_view=view_t0, eval_timestamps_utc=(t_delayed,)
                )

            # Once clock advances to t_delayed, quote becomes visible and fills cleanly at ask=101
            view_t1 = CausalDataView(store, SimulationClock(t_delayed))
            rep_t1 = sim.simulate_order(
                order=order, causal_view=view_t1, eval_timestamps_utc=(t_delayed,)
            )
            assert rep_t1.order_state.status == OrderStatus.FILLED
            assert rep_t1.fills[0].fill_price == Decimal("101.00")

        # Defensive fake leaky CausalDataView raising ExecutionCausalityError
        class _LeakyView(CausalDataView):
            def get_option_quotes(self, **kwargs: Any) -> tuple[HistoricalOptionQuote, ...]:
                _ = kwargs
                return (_quote(obs_ts=t0, avail_ts=t_delayed + timedelta(seconds=10)),)

        leaky_view = _LeakyView(sqlite_store, SimulationClock(t_delayed))
        with pytest.raises(ExecutionCausalityError):
            sim.simulate_order(
                order=order, causal_view=leaky_view, eval_timestamps_utc=(t_delayed,)
            )

    def test_eod_bhavcopy_one_sided_book_ohlcv_and_freeze_slicing(self, tmp_path: Path) -> None:
        store = SQLiteHistoricalStore(tmp_path / "exec_modes.db")
        t_open = _utc(2025, 3, 20, 4, 30)  # 10:00 IST regular NSE session
        t_after_close = _utc(2025, 3, 20, 10, 30)  # 16:00 IST closed NSE session
        cal = build_nse_default_session_calendar()
        con = _contract(eff_from=_utc(2025, 3, 1, 0, 0), freeze_qty="40")

        # EOD Bhavcopy quote (bid=None, ask=None, volume=200 -> max_part 10% = 20 contracts)
        q_eod = _quote(
            obs_ts=t_open,
            avail_ts=t_open,
            bid=None,
            ask=None,
            bid_size=None,
            ask_size=None,
            last_price=None,
            closing_settlement_price="100.00",
            volume="200",
            origin=DataOrigin.EXCHANGE_SETTLEMENT,
        )
        store.save_instrument_versions((con.instrument,))
        store.save_option_contracts((con,))
        store.save_option_quotes((q_eod,))

        sched = _sample_schedule()
        clock = SimulationClock(t_after_close)
        view = CausalDataView(store, clock)

        # 1. Strict default rejects EOD Bhavcopy and never labels it L1 depth
        sim_strict = HistoricalExecutionSimulator(default_fee_schedule=sched, exchange_calendar=cal)
        ord_eod = bt_exec.OrderRequest(
            order_id="ord_eod",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("10"),
            decision_timestamp_utc=t_open,
            currency="INR",
        )
        rep_eod_strict = sim_strict.simulate_order(order=ord_eod, causal_view=view)
        assert rep_eod_strict.order_state.status == OrderStatus.REJECTED
        assert (
            rep_eod_strict.order_state.rejection_reason
            == OrderRejectionReason.EOD_SETTLEMENT_NOT_L1
        )

        # 2. Explicit synthetic spread fallback + estimated liquidity fills at ref + half_spread
        sim_eod_fb = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                min_execution_grade=HistoricalDataGrade.SILVER,
                fallback_quote_mode=FallbackQuoteMode.ALLOW_SYNTHETIC_SPREAD_FALLBACK,
                allow_estimated_liquidity=True,
                slippage=SlippageAndImpactConfig(
                    eod_fallback_half_spread_bps=Decimal("50"),  # 0.50 on 100.00 -> 100.50
                    max_volume_participation_ratio=Decimal("0.10"),
                ),
            ),
            default_fee_schedule=sched,
            exchange_calendar=cal,
        )
        rep_eod_fb = sim_eod_fb.simulate_order(order=ord_eod, causal_view=view)
        assert rep_eod_fb.order_state.status == OrderStatus.FILLED
        assert rep_eod_fb.fills[0].fill_price == Decimal("100.50")
        assert (
            rep_eod_fb.fills[0].pricing.liquidity_source
            == LiquiditySourceKind.ESTIMATED_VOLUME_PARTICIPATION
        )
        assert ExecutionProvenanceFlag.FALLBACK_SYNTHETIC_SPREAD_USED in (
            rep_eod_fb.fills[0].provenance_flags
        )
        assert [p.multiplier for p in rep_eod_fb.fills[0].friction_sensitivity] == [
            Decimal("1"),
            Decimal("1.5"),
            Decimal("2"),
            Decimal("3"),
        ]
        # Verify 2x sensitivity doubles spread/slippage impact cleanly: 100 + 2 * 0.50 = 101.00
        assert rep_eod_fb.fills[0].friction_sensitivity[2].fill_price == Decimal("101.00")

        # 3. Closed trading session rejected cleanly
        ord_closed = bt_exec.OrderRequest(
            order_id="ord_closed",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("10"),
            decision_timestamp_utc=t_after_close,
            currency="INR",
        )
        rep_closed = sim_strict.simulate_order(order=ord_closed, causal_view=view)
        assert rep_closed.order_state.status == OrderStatus.REJECTED
        assert (
            rep_closed.order_state.rejection_reason == OrderRejectionReason.OUTSIDE_REGULAR_SESSION
        )

        # 4. One-sided book SELL without bid rejected vs explicit haircut
        cid_1side = "NSE:NFO:NIFTY:OPT:20250327:PE:18000:V1"
        con_1s = _contract(
            cid=cid_1side, option_type=OptionType.PUT, strike="18000", freeze_qty="40"
        )
        q_1side = _quote(
            cid=cid_1side,
            obs_ts=t_open,
            avail_ts=t_open,
            bid=None,
            ask="10.00",
            bid_size=None,
            ask_size="50",
            last_price="8.00",
            volume="500",
        )
        store.save_instrument_versions((con_1s.instrument,))
        store.save_option_contracts((con_1s,))
        store.save_option_quotes((q_1side,))
        ord_sell_1s = bt_exec.OrderRequest(
            order_id="ord_1side_sell",
            canonical_instrument_id=cid_1side,
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=Decimal("5"),
            decision_timestamp_utc=t_open,
            currency="INR",
        )
        sim_silver = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                min_execution_grade=HistoricalDataGrade.SILVER,
                allow_assumed_liquidity=True,
                slippage=SlippageAndImpactConfig(fallback_max_contracts_per_bar=Decimal("10")),
            ),
            default_fee_schedule=sched,
        )
        rep_1s_rej = sim_silver.simulate_order(order=ord_sell_1s, causal_view=view)
        assert rep_1s_rej.order_state.status == OrderStatus.REJECTED
        assert (
            rep_1s_rej.order_state.rejection_reason
            == OrderRejectionReason.ONE_SIDED_BOOK_UNFILLABLE
        )

        sim_haircut = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                min_execution_grade=HistoricalDataGrade.BRONZE,
                allow_one_sided_sell_haircut=True,
                allow_assumed_liquidity=True,
                slippage=SlippageAndImpactConfig(
                    fallback_max_contracts_per_bar=Decimal("10"),
                    one_sided_sell_haircut_ratio=Decimal("0.5"),
                ),
            ),
            default_fee_schedule=sched,
        )
        rep_1s_haircut = sim_haircut.simulate_order(order=ord_sell_1s, causal_view=view)
        assert rep_1s_haircut.order_state.status == OrderStatus.FILLED
        assert rep_1s_haircut.fills[0].fill_price == Decimal("5.00")
        assert (
            ExecutionProvenanceFlag.ONE_SIDED_HAIRCUT_FILL
            in rep_1s_haircut.fills[0].provenance_flags
        )

        # 5. OHLCV ambiguous intraday limit rejected conservatively vs unambiguous cross
        cid_bar = "NSE:NFO:NIFTY:OPT:20250327:PE:21500:V1"
        con_bar = _contract(
            cid=cid_bar, option_type=OptionType.PUT, strike="21500", freeze_qty="100"
        )
        bar = HistoricalPriceBar(
            canonical_instrument_id=cid_bar,
            interval=BarInterval.ONE_MINUTE,
            observation_timestamp_utc=t_open,
            available_at_utc=t_open,
            open=Decimal("50.00"),
            high=Decimal("55.00"),
            low=Decimal("45.00"),
            close=Decimal("52.00"),
            volume=Decimal("500"),
            currency="INR",
            provenance=_prov(),
        )
        store.save_instrument_versions((con_bar.instrument,))
        store.save_option_contracts((con_bar,))
        store.save_price_bars((bar,))
        sim_bar = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                fallback_quote_mode=FallbackQuoteMode.ALLOW_OHLCV_BAR_CONSERVATIVE,
                allow_estimated_liquidity=True,
                ohlcv_ambiguous_limit_policy=OHLCVAmbiguousLimitPolicy.CONSERVATIVE_REJECT,
            ),
            default_fee_schedule=sched,
        )
        ord_bar_ambig = bt_exec.OrderRequest(
            order_id="ord_bar_ambig",
            canonical_instrument_id=cid_bar,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("10"),
            limit_price=Decimal("50.00"),  # strictly inside [45, 55) -> ambiguous!
            decision_timestamp_utc=t_open,
            currency="INR",
        )
        rep_bar_ambig = sim_bar.simulate_order(order=ord_bar_ambig, causal_view=view)
        assert rep_bar_ambig.order_state.status == OrderStatus.REJECTED
        assert (
            rep_bar_ambig.order_state.rejection_reason == OrderRejectionReason.OHLCV_AMBIGUOUS_LIMIT
        )

        # Unambiguous BUY limit >= bar.high fills cleanly at bar.high (55.00)
        ord_bar_cross = ord_bar_ambig.model_copy(
            update={"order_id": "ord_bar_cross", "limit_price": Decimal("56.00")}
        )
        rep_bar_cross = sim_bar.simulate_order(order=ord_bar_cross, causal_view=view)
        assert rep_bar_cross.order_state.status == OrderStatus.FILLED
        assert rep_bar_cross.fills[0].fill_price == Decimal("55.00")

        # 6. Freeze slicing: freeze=40, ask_sizes=40/40/20, qty=90 -> fills [40, 40, 10]
        cid_frz = "NSE:NFO:NIFTY:OPT:20250327:CE:22500:V1"
        con_frz = _contract(cid=cid_frz, strike="22500", freeze_qty="40")
        t1 = t_open + timedelta(minutes=1)
        t2 = t_open + timedelta(minutes=2)
        store.save_instrument_versions((con_frz.instrument,))
        store.save_option_contracts((con_frz,))
        store.save_option_quotes(
            (
                _quote(cid=cid_frz, obs_ts=t_open, ask_size="40", volume="1000"),
                _quote(cid=cid_frz, obs_ts=t1, ask_size="40", volume="1000"),
                _quote(cid=cid_frz, obs_ts=t2, ask_size="20", volume="1000"),
            )
        )

        ord_big = bt_exec.OrderRequest(
            order_id="ord_freeze",
            canonical_instrument_id=cid_frz,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("90"),
            decision_timestamp_utc=t_open,
            currency="INR",
        )
        rep_reject_frz = sim_strict.simulate_order(
            order=ord_big, causal_view=view, eval_timestamps_utc=(t_open, t1, t2)
        )
        assert rep_reject_frz.order_state.status == OrderStatus.REJECTED
        assert (
            rep_reject_frz.order_state.rejection_reason
            == OrderRejectionReason.FREEZE_QUANTITY_EXCEEDED
        )

        sim_slice = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                freeze_policy=FreezeQuantityPolicy.SLICE_INTO_CHILD_ORDERS
            ),
            default_fee_schedule=sched,
        )
        rep_sliced = sim_slice.simulate_order(
            order=ord_big, causal_view=view, eval_timestamps_utc=(t_open, t1, t2)
        )
        assert rep_sliced.order_state.status == OrderStatus.FILLED
        assert [f.filled_quantity for f in rep_sliced.fills] == [
            Decimal("40"),
            Decimal("40"),
            Decimal("10"),
        ]
        assert ExecutionProvenanceFlag.FREEZE_SLICED_EXECUTION in (
            rep_sliced.order_state.provenance_flags
        )


class TestVersionedFeeSchedules:
    """Verify exact statutory calculations, effective-date windows, and Decimal isolation."""

    def test_registry_versioning_components_and_unconfigured_handling(self) -> None:
        v1 = _sample_schedule(
            schedule_id="SCH_H1", eff_from=date(2025, 1, 1), eff_to=date(2025, 3, 31)
        )
        v2 = _sample_schedule(
            schedule_id="SCH_H2", eff_from=date(2025, 4, 1), eff_to=None, brokerage_value="15.00"
        )
        reg = VersionedFeeScheduleRegistry((v2, v1))
        assert (
            reg.resolve_schedule(
                as_of_date=date(2025, 3, 31), exchange="NSE", segment="NFO", currency="INR"
            ).schedule_id
            == "SCH_H1"
        )
        assert (
            reg.resolve_schedule(
                as_of_date=date(2025, 4, 1), exchange="NSE", segment="NFO", currency="INR"
            ).schedule_id
            == "SCH_H2"
        )

        # Overlapping window rejected
        overlap = _sample_schedule(
            schedule_id="SCH_OVER", eff_from=date(2025, 3, 15), eff_to=date(2025, 6, 1)
        )
        with pytest.raises(FeeScheduleError):
            VersionedFeeScheduleRegistry((v1, overlap))

        # Exact hand-checked arithmetic under constrained caller Decimal context:
        # BUY turnover = 100000 -> brokerage 20.00, exch 50.00, clearing 10.00, sebi 0.10,
        # ipft 5.00 -> taxable_base = 85.10 -> gst = 15.32, stamp = 3.00, stt = 0 -> total = 103.42
        with localcontext() as ctx:
            ctx.prec = 4
            ctx.traps[Inexact] = True
            ctx.traps[FloatOperation] = True
            buy_cost = calculate_transaction_costs(
                schedule=v1,
                trade_date=date(2025, 3, 20),
                side=OrderSide.BUY,
                currency="INR",
                premium_turnover=Decimal("100000"),
                filled_quantity=Decimal("20"),
            )
            assert getcontext().prec == 4
        assert buy_cost.brokerage == Decimal("20.00")
        assert buy_cost.exchange_txn_charge == Decimal("50.00")
        assert buy_cost.clearing_charge == Decimal("10.00")
        assert buy_cost.sebi_turnover_charge == Decimal("0.10")
        assert buy_cost.ipft_charge == Decimal("5.00")
        assert buy_cost.taxable_service_base == Decimal("85.10")
        assert buy_cost.gst == Decimal("15.32")
        assert buy_cost.stamp_duty == Decimal("3.00")
        assert buy_cost.stt == Decimal("0")
        assert buy_cost.total_charges == Decimal("103.42")
        assert (
            buy_cost.component_statuses["stt"]
            == StatutoryFeeComponentStatus.EXPLICITLY_EXEMPT_OR_ZERO
        )

        # SELL turnover = 100000 -> stamp_duty=0 (exempt), stt=100 (HALF_UP_RUPEE)
        sell_cost = calculate_transaction_costs(
            schedule=v1,
            trade_date=date(2025, 3, 20),
            side=OrderSide.SELL,
            currency="INR",
            premium_turnover=Decimal("100000"),
            filled_quantity=Decimal("20"),
        )
        assert sell_cost.stamp_duty == Decimal("0")
        assert sell_cost.stt == Decimal("100")
        assert sell_cost.total_charges == Decimal("200.42")

        # ITM exercise settlement on BUY holder applies exercise STT rate on settlement_notional
        ex_cost = calculate_transaction_costs(
            schedule=v1,
            trade_date=date(2025, 3, 27),
            side=OrderSide.BUY,
            currency="INR",
            premium_turnover=Decimal("50000"),
            filled_quantity=Decimal("10"),
            fee_basis=FeeChargeBasis.OPTION_EXERCISE_SETTLEMENT,
            settlement_notional=Decimal("1000000"),
        )
        assert ex_cost.stt == Decimal("1250")
        assert ex_cost.stamp_duty == Decimal("0")

        # Partial unconfigured schedule flags unavailable cleanly, and strict mode rejects
        partial_sched = VersionedFeeSchedule(
            schedule_id="PARTIAL",
            jurisdiction="IN",
            exchange="NSE",
            segment="NFO",
            currency="INR",
            effective_from_date=date(2025, 1, 1),
            authoritative_source_references=("EXPLICIT_PARTIAL_FIXTURE",),
            brokerage_value=Decimal("20"),
        )
        partial_res = calculate_transaction_costs(
            schedule=partial_sched,
            trade_date=date(2025, 3, 20),
            side=OrderSide.SELL,
            currency="INR",
            premium_turnover=Decimal("10000"),
            filled_quantity=Decimal("2"),
        )
        assert "stt" in partial_res.unavailable_components
        assert (
            partial_res.component_statuses["stt"]
            == StatutoryFeeComponentStatus.UNCONFIGURED_UNAVAILABLE
        )
        strict_sched = partial_sched.model_copy(update={"strict_require_all_components": True})
        with pytest.raises(FeeScheduleError):
            calculate_transaction_costs(
                schedule=strict_sched,
                trade_date=date(2025, 3, 20),
                side=OrderSide.SELL,
                currency="INR",
                premium_turnover=Decimal("10000"),
                filled_quantity=Decimal("2"),
            )


class TestMultiLegAndReplayIntegration:
    """Verify SIMULTANEOUS, SEQUENTIAL, INDEPENDENT modes and Phase 10.4 replay integration."""

    def test_multileg_modes_ratio_scaling_and_unhedged_legging(self, tmp_path: Path) -> None:
        store = SQLiteHistoricalStore(tmp_path / "multileg.db")
        t0 = _utc(2025, 3, 20, 5, 0)
        t_delay = t0 + timedelta(milliseconds=250)

        con_long = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
            strike="22000",
            eff_from=_utc(2025, 3, 1, 0, 0),
        )
        con_short = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22200:V1",
            strike="22200",
            eff_from=_utc(2025, 3, 1, 0, 0),
        )
        store.save_instrument_versions((con_long.instrument, con_short.instrument))
        store.save_option_contracts((con_long, con_short))

        # Ratio 1:2 spread requested (buy 3 long @ 22000, sell 6 short @ 22200).
        # At t0: long has ask_size=5, short has bid_size=4 -> common ratio package scales to 2:4!
        store.save_option_quotes(
            (
                _quote(
                    cid=con_long.canonical_contract_id,
                    obs_ts=t0,
                    bid="200.00",
                    ask="202.00",
                    bid_size="10",
                    ask_size="5",
                ),
                _quote(
                    cid=con_short.canonical_contract_id,
                    obs_ts=t0,
                    bid="90.00",
                    ask="91.00",
                    bid_size="4",
                    ask_size="10",
                ),
                # At t_delay (250ms later): short leg bid dropped out (bid=None) -> legging gap!
                _quote(
                    cid=con_short.canonical_contract_id,
                    obs_ts=t_delay,
                    bid=None,
                    ask="91.00",
                    bid_size=None,
                    ask_size="10",
                ),
            )
        )

        # Build directly from Phase 3 Strategy domain model
        c_long = OptionContract(
            contract_id="c_long",
            underlying_asset_id="NIFTY",
            option_type=OptionType.CALL,
            strike_price=Decimal("22000"),
            expiration_date=date(2025, 3, 27),
            exercise_style=ExerciseStyle.EUROPEAN,
            multiplier=Decimal("50"),
            currency="INR",
            settlement_type=SettlementType.CASH,
        )
        c_short = OptionContract(
            contract_id="c_short",
            underlying_asset_id="NIFTY",
            option_type=OptionType.CALL,
            strike_price=Decimal("22200"),
            expiration_date=date(2025, 3, 27),
            exercise_style=ExerciseStyle.EUROPEAN,
            multiplier=Decimal("50"),
            currency="INR",
            settlement_type=SettlementType.CASH,
        )
        strat = Strategy(
            strategy_id="ratio_call_spread",
            name="1x2 Call Ratio",
            legs=(
                StrategyLeg(
                    contract=c_short,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("6"),
                    entry_premium=Decimal("90"),
                ),
                StrategyLeg(
                    contract=c_long,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("3"),
                    entry_premium=Decimal("202"),
                ),
            ),
            created_at=t0,
        )
        id_map = {
            "c_long": con_long.canonical_contract_id,
            "c_short": con_short.canonical_contract_id,
        }

        sched = _sample_schedule()
        sim = HistoricalExecutionSimulator(default_fee_schedule=sched)
        clock = SimulationClock(t_delay)
        view = CausalDataView(store, clock)

        # 1. SIMULTANEOUS_PACKAGE AON rejects completely cleanly because short lacks 6 lots
        pkg_aon = build_multileg_package_from_strategy(
            strategy=strat,
            package_id="pkg_aon",
            contract_to_canonical_id=id_map,
            execution_mode=MultiLegExecutionMode.SIMULTANEOUS_PACKAGE,
            decision_timestamp_utc=t0,
            simultaneous_policy=SimultaneousFillPolicy.ALL_OR_NONE,
        )
        res_aon = execute_multileg_package(
            simulator=sim, package=pkg_aon, causal_view=view, base_exec_utc=t0
        )
        assert not res_aon.is_fully_filled
        assert res_aon.unhedged_exposure.status == UnhedgedExposureStatus.ALL_LEGS_UNFILLED
        assert all(o.filled_quantity == Decimal("0") for o in res_aon.leg_outcomes)

        # 2. SIMULTANEOUS_PACKAGE COMMON_RATIO_PRO_RATA scales 3:6 -> exact 2:4 ratio!
        pkg_pr = pkg_aon.model_copy(
            update={"simultaneous_policy": SimultaneousFillPolicy.COMMON_RATIO_PRO_RATA}
        )
        res_pr = execute_multileg_package(
            simulator=sim, package=pkg_pr, causal_view=view, base_exec_utc=t0
        )
        assert res_pr.is_ratio_preserved
        assert res_pr.unhedged_exposure.status == UnhedgedExposureStatus.NONE
        fills_by_id = {o.canonical_instrument_id: o.filled_quantity for o in res_pr.leg_outcomes}
        assert fills_by_id[con_long.canonical_contract_id] == Decimal("2")
        assert fills_by_id[con_short.canonical_contract_id] == Decimal("4")

        # 3. SEQUENTIAL_LEG LONG_HEDGE_FIRST places BUY leg before SHORT leg despite input order
        pkg_seq = build_multileg_package_from_strategy(
            strategy=strat,
            package_id="pkg_seq",
            contract_to_canonical_id=id_map,
            execution_mode=MultiLegExecutionMode.SEQUENTIAL_LEG,
            decision_timestamp_utc=t0,
            sequential_ordering=SequentialLegOrdering.LONG_HEDGE_FIRST,
            inter_leg_delay_ms=250,
        )
        res_seq = execute_multileg_package(
            simulator=sim, package=pkg_seq, causal_view=view, base_exec_utc=t0
        )
        # Step 0 must be BUY leg, Step 1 is SELL leg (at t_delay where bid is None -> REJECTED!)
        assert res_seq.leg_outcomes[0].side == OrderSide.BUY
        assert res_seq.leg_outcomes[0].filled_quantity == Decimal("3")
        assert res_seq.leg_outcomes[1].side == OrderSide.SELL
        assert res_seq.leg_outcomes[1].filled_quantity == Decimal("0")
        assert res_seq.unhedged_exposure.status == UnhedgedExposureStatus.LEGGING_GAP_UNHEDGED
        assert not res_seq.is_ratio_preserved

        # 4. INDEPENDENT_LEG fills 3 BUY & 4 SELL -> PARTIAL_PACKAGE_UNHEDGED
        pkg_ind = pkg_aon.model_copy(
            update={"execution_mode": MultiLegExecutionMode.INDEPENDENT_LEG}
        )
        res_ind = execute_multileg_package(
            simulator=sim, package=pkg_ind, causal_view=view, base_exec_utc=t0
        )
        assert not res_ind.is_ratio_preserved
        assert res_ind.unhedged_exposure.status == UnhedgedExposureStatus.PARTIAL_PACKAGE_UNHEDGED

        # 5. Integrate inside Phase 10.4 ReplayCoordinator & summarize ExecutionAuditSummary
        reports: list[ExecutionReport] = []

        def _handler(ev: SimulationEvent, cv: CausalDataView) -> None:
            if ev.event_kind == BacktestEventKind.STRATEGY_SIGNAL:
                o = bt_exec.OrderRequest(
                    order_id=f"rep_{ev.sequence_id}",
                    canonical_instrument_id=con_long.canonical_contract_id,
                    side=OrderSide.BUY,
                    order_type=OrderType.MARKET,
                    quantity=Decimal("2"),
                    decision_timestamp_utc=ev.event_timestamp_utc,
                    currency="INR",
                )
                reports.append(
                    sim.simulate_order(
                        order=o, causal_view=cv, eval_timestamps_utc=(ev.event_timestamp_utc,)
                    )
                )

        sig_ev = SimulationEvent(
            event_id="sig_1",
            event_kind=BacktestEventKind.STRATEGY_SIGNAL,
            event_timestamp_utc=t0,
            sequence_id=0,
            underlying_id="NIFTY",
        )
        coord = ReplayCoordinator(
            store, ReplayConfig(run_id="exec_replay", start_utc=t0, end_utc=t_delay)
        )
        trace = coord.run((sig_ev,), handler=_handler)
        assert len(trace.entries) == 1
        assert len(reports) == 1 and reports[0].order_state.status == OrderStatus.FILLED

        summary = summarize_execution_reports(reports)
        assert summary.filled_orders == 1
        assert summary.total_gross_notional == reports[0].total_gross_notional
        # Determinism check across repeated identical summaries
        summary_b = summarize_execution_reports(reports)
        assert summary.summary_sha256 == summary_b.summary_sha256

    def test_ioc_fok_depth_walk_impact_and_bounds(self, tmp_path: Path) -> None:
        store = SQLiteHistoricalStore(tmp_path / "bounds_ioc.db")
        t0 = _utc(2025, 3, 20, 5, 0)
        con = _contract(eff_from=_utc(2025, 3, 1, 0, 0), freeze_qty="1000")
        q = _quote(
            cid=con.canonical_contract_id,
            obs_ts=t0,
            bid="99.00",
            ask="100.00",
            bid_size="5",
            ask_size="4",
            volume="200",
            iv="0.20",
        )
        store.save_instrument_versions((con.instrument,))
        store.save_option_contracts((con,))
        store.save_option_quotes((q,))

        sched = _sample_schedule()
        view = CausalDataView(store, SimulationClock(t0))

        # 1. WALK_DEPTH_IMPACT allows exceeding L1 ask_size=4 up to participation cap 20 (200*0.10)
        # while applying base overflow slippage + square-root volume impact!
        sim_walk = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                allow_estimated_liquidity=True,
                depth_overflow_policy=DepthOverflowPolicy.WALK_DEPTH_IMPACT,
                slippage=SlippageAndImpactConfig(
                    base_overflow_slippage_bps=Decimal("100"),
                    impact_coefficient=Decimal("0.05"),
                    impact_exponent=Decimal("0.5"),
                    max_volume_participation_ratio=Decimal("0.10"),
                ),
            ),
            default_fee_schedule=sched,
        )
        ord_walk = bt_exec.OrderRequest(
            order_id="ord_walk",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("10"),
            decision_timestamp_utc=t0,
            currency="INR",
        )
        rep_walk = sim_walk.simulate_order(order=ord_walk, causal_view=view)
        assert rep_walk.order_state.status == OrderStatus.FILLED
        assert rep_walk.fills[0].fill_price > Decimal("101.00")
        assert rep_walk.fills[0].pricing.depth_impact_per_unit > Decimal("1.00")

        # 2. IOC partial fill cancels remainder immediately; FOK rejects whole order
        sim_l1 = HistoricalExecutionSimulator(default_fee_schedule=sched)
        ord_ioc = bt_exec.OrderRequest(
            order_id="ord_ioc",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.IOC,
            quantity=Decimal("10"),
            decision_timestamp_utc=t0,
            currency="INR",
        )
        rep_ioc = sim_l1.simulate_order(order=ord_ioc, causal_view=view)
        assert rep_ioc.order_state.status == OrderStatus.CANCELLED
        assert rep_ioc.order_state.cumulative_filled_quantity == Decimal("4")

        ord_fok = ord_ioc.model_copy(
            update={"order_id": "ord_fok", "time_in_force": TimeInForce.FOK}
        )
        rep_fok = sim_l1.simulate_order(order=ord_fok, causal_view=view)
        assert rep_fok.order_state.status == OrderStatus.REJECTED
        assert rep_fok.order_state.cumulative_filled_quantity == Decimal("0")

        # 3. Direct LiquidityEvaluation, MultiLegOrderPackageRequest & resource limits checks
        liq_unavail = LiquidityEvaluation(
            source_kind=LiquiditySourceKind.UNAVAILABLE,
            available_quantity=Decimal("0"),
            reason="Empty depth",
        )
        assert liq_unavail.available_quantity == Decimal("0")
        with pytest.raises(ValidationError):
            LiquidityEvaluation(
                source_kind=LiquiditySourceKind.UNAVAILABLE,
                available_quantity=Decimal("1"),
                reason="Invalid unavailable",
            )

        too_many_scheds = [
            _sample_schedule(
                schedule_id=f"S_{i}",
                eff_from=date(2000, 1, 1) + timedelta(days=i),
                eff_to=date(2000, 1, 1) + timedelta(days=i),
            )
            for i in range(MAX_FEE_SCHEDULES_IN_REGISTRY + 1)
        ]
        with pytest.raises(ExecutionResourceLimitError):
            VersionedFeeScheduleRegistry(too_many_scheds)

        too_many_legs = tuple(
            ord_walk.model_copy(update={"order_id": f"leg_{i}"})
            for i in range(MAX_ORDERS_PER_PACKAGE + 1)
        )
        with pytest.raises(ExecutionResourceLimitError):
            MultiLegOrderPackageRequest(
                package_id="too_big",
                execution_mode=MultiLegExecutionMode.INDEPENDENT_LEG,
                orders=too_many_legs,
                currency="INR",
            )

        with pytest.raises(ExecutionValidationError):
            round_price_to_tick_against_trader(Decimal("10"), Decimal("0"), OrderSide.BUY)


class TestAudit1AndAudit2Coverage:
    """Regression coverage for Audit 1 findings, independent math checks, and edge branches."""

    def test_audit1_liquidity_caps_freeze_recovery_and_multileg_guards(
        self, tmp_path: Path
    ) -> None:
        store = SQLiteHistoricalStore(tmp_path / "audit1_exec.db")
        t0 = _utc(2025, 3, 20, 5, 0)
        t1 = t0 + timedelta(minutes=1)
        t2 = t0 + timedelta(minutes=2)
        con = _contract(eff_from=_utc(2025, 3, 1, 0, 0), freeze_qty="40")
        store.save_instrument_versions((con.instrument,))
        store.save_option_contracts((con,))
        store.save_option_quotes(
            (
                _quote(cid=con.canonical_contract_id, obs_ts=t0, ask_size="20", volume="2000"),
                _quote(cid=con.canonical_contract_id, obs_ts=t1, ask_size="40", volume="2000"),
                _quote(cid=con.canonical_contract_id, obs_ts=t2, ask_size="40", volume="2000"),
            )
        )
        sched = _sample_schedule()
        view = CausalDataView(store, SimulationClock(t2))

        # A1-M01: PARTIAL_FILL_AND_CARRY_OR_CANCEL caps at L1=20 at t0 even if estimated enabled
        sim_cap = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                allow_estimated_liquidity=True,
                depth_overflow_policy=bt_exec.DepthOverflowPolicy.PARTIAL_FILL_AND_CARRY_OR_CANCEL,
                freeze_policy=FreezeQuantityPolicy.SLICE_INTO_CHILD_ORDERS,
            ),
            default_fee_schedule=sched,
        )
        # A1-M03: freeze=40, qty=90 across t0(20), t1(40), t2(40) -> dynamically fills [20, 40, 30]
        ord_dyn = bt_exec.OrderRequest(
            order_id="ord_dyn_freeze",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("90"),
            decision_timestamp_utc=t0,
            currency="INR",
        )
        rep_dyn = sim_cap.simulate_order(
            order=ord_dyn, causal_view=view, eval_timestamps_utc=(t0, t1, t2)
        )
        assert rep_dyn.order_state.status == OrderStatus.FILLED
        assert [f.filled_quantity for f in rep_dyn.fills] == [
            Decimal("20"),
            Decimal("40"),
            Decimal("30"),
        ]
        assert rep_dyn.fills[0].pricing.liquidity_source == LiquiditySourceKind.OBSERVED_L1_SIZE

        # A1-M02: Reject duplicate (instrument, side) and FOK + COMMON_RATIO_PRO_RATA
        o_dup = ord_dyn.model_copy(update={"order_id": "dup_1", "quantity": Decimal("2")})
        o_dup2 = ord_dyn.model_copy(update={"order_id": "dup_2", "quantity": Decimal("2")})
        pkg_dup = bt_exec.MultiLegOrderPackageRequest(
            package_id="pkg_dup",
            execution_mode=MultiLegExecutionMode.SIMULTANEOUS_PACKAGE,
            orders=(o_dup, o_dup2),
            currency="INR",
        )
        with pytest.raises(bt_exec.MultiLegExecutionError):
            execute_multileg_package(
                simulator=sim_cap, package=pkg_dup, causal_view=view, base_exec_utc=t0
            )

        o_fok = ord_dyn.model_copy(
            update={
                "order_id": "fok_1",
                "quantity": Decimal("2"),
                "time_in_force": bt_exec.TimeInForce.FOK,
            }
        )
        pkg_fok_pr = bt_exec.MultiLegOrderPackageRequest(
            package_id="pkg_fok_pr",
            execution_mode=MultiLegExecutionMode.SIMULTANEOUS_PACKAGE,
            orders=(o_fok,),
            simultaneous_policy=SimultaneousFillPolicy.COMMON_RATIO_PRO_RATA,
            currency="INR",
        )
        with pytest.raises(bt_exec.MultiLegExecutionError):
            execute_multileg_package(
                simulator=sim_cap, package=pkg_fok_pr, causal_view=view, base_exec_utc=t0
            )

    def test_ohlcv_sell_limits_slippage_limit_breach_calendar_and_fees_edges(
        self, tmp_path: Path
    ) -> None:
        store = SQLiteHistoricalStore(tmp_path / "audit_edges.db")
        t_hol = _utc(2025, 3, 22, 5, 0)  # Saturday non-trading weekend
        t_open = _utc(2025, 3, 20, 5, 0)  # Thursday trading day
        cal = build_nse_default_session_calendar()
        con = _contract(eff_from=_utc(2025, 3, 1, 0, 0), tick_size="0.05")
        store.save_instrument_versions((con.instrument,))
        store.save_option_contracts((con,))

        bar = HistoricalPriceBar(
            canonical_instrument_id=con.canonical_contract_id,
            interval=BarInterval.ONE_MINUTE,
            observation_timestamp_utc=t_open,
            available_at_utc=t_open,
            open=Decimal("100.00"),
            high=Decimal("105.00"),
            low=Decimal("95.00"),
            close=Decimal("102.00"),
            volume=Decimal("500"),
            currency="INR",
            provenance=_prov(),
        )
        store.save_price_bars((bar,))

        # Brokerage PERCENT_OF_PREMIUM_CAPPED + min/max per-order check
        sched_pct = VersionedFeeSchedule(
            schedule_id="PCT_CAP",
            jurisdiction="IN",
            exchange="NSE",
            segment="NFO",
            currency="INR",
            effective_from_date=date(2025, 1, 1),
            effective_to_date=date(2025, 12, 31),
            authoritative_source_references=("TEST_PCT_TARIFF",),
            brokerage_kind=BrokeragePricingKind.PERCENT_OF_PREMIUM_CAPPED,
            brokerage_value=Decimal("0.01"),
            brokerage_min_per_order=Decimal("10.00"),
            brokerage_max_per_order=Decimal("50.00"),
            exchange_txn_rate_on_premium=Decimal("0"),
            clearing_charge_rate_on_premium=Decimal("0"),
            stt_sell_rate_on_premium=Decimal("0"),
            stt_exercise_rate_on_settlement=Decimal("0"),
            sebi_turnover_rate=Decimal("0"),
            ipft_rate_on_premium=Decimal("0"),
            stamp_duty_buy_rate_on_premium=Decimal("0"),
            gst_rate=Decimal("0.18"),
        )
        reg = VersionedFeeScheduleRegistry((sched_pct,))
        sim_bar = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                fallback_quote_mode=FallbackQuoteMode.ALLOW_OHLCV_BAR_CONSERVATIVE,
                allow_estimated_liquidity=True,
                ohlcv_ambiguous_limit_policy=OHLCVAmbiguousLimitPolicy.PESSIMISTIC_TOUCH_FILL,
            ),
            fee_registry=reg,
            exchange_calendar=cal,
        )
        view = CausalDataView(store, SimulationClock(t_hol))

        # Holiday weekend rejected strictly by HistoricalExchangeCalendar
        ord_hol = bt_exec.OrderRequest(
            order_id="ord_hol",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=Decimal("2"),
            decision_timestamp_utc=t_hol,
            currency="INR",
        )
        rep_hol = sim_bar.simulate_order(order=ord_hol, causal_view=view)
        assert rep_hol.order_state.status == OrderStatus.REJECTED
        assert rep_hol.order_state.rejection_reason == OrderRejectionReason.OUTSIDE_REGULAR_SESSION

        # Unmarketable BUY / SELL limit misaligned tick rejected
        ord_bad_tick = bt_exec.OrderRequest(
            order_id="ord_tick_bad",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("2"),
            limit_price=Decimal("100.03"),
            decision_timestamp_utc=t_open,
            currency="INR",
        )
        rep_bad_tick = sim_bar.simulate_order(order=ord_bad_tick, causal_view=view)
        assert rep_bad_tick.order_state.rejection_reason == OrderRejectionReason.INVALID_LOT_OR_TICK

        # SELL LIMIT strictly inside (95, 105] with PESSIMISTIC_TOUCH_FILL fills at limit_price
        ord_sell_touch = bt_exec.OrderRequest(
            order_id="ord_sell_touch",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            quantity=Decimal("2"),
            limit_price=Decimal("100.00"),
            decision_timestamp_utc=t_open,
            currency="INR",
        )
        rep_sell_touch = sim_bar.simulate_order(order=ord_sell_touch, causal_view=view)
        assert rep_sell_touch.order_state.status == OrderStatus.FILLED
        assert rep_sell_touch.fills[0].fill_price == Decimal("100.00")
        # Gross = 100 * 50 * 2 = 10000; 1% = 100 capped at max 50.00; GST 18% on 50 = 9.00 -> 59.00
        assert rep_sell_touch.total_fees == Decimal("59.00")

        # Expiry gate strictly before execution check + limit breached by slippage
        ord_exp = bt_exec.OrderRequest(
            order_id="ord_exp",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("1"),
            decision_timestamp_utc=t_open,
            expires_at_utc=t_open + timedelta(seconds=10),
            currency="INR",
        )
        rep_exp = sim_bar.simulate_order(
            order=ord_exp,
            causal_view=view,
            eval_timestamps_utc=(t_open + timedelta(seconds=20),),
        )
        assert rep_exp.order_state.status == OrderStatus.EXPIRED
        assert ExecutionProvenanceFlag.ORDER_EXPIRED in rep_exp.order_state.provenance_flags

        # Limit order breached after slippage rounding against BUY quote -> NON_MARKETABLE_LIMIT
        store.save_option_quotes(
            (
                _quote(
                    cid=con.canonical_contract_id,
                    obs_ts=t_open,
                    bid="99.00",
                    ask="100.00",
                    bid_size="20",
                    ask_size="20",
                ),
            )
        )
        sim_slip = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                slippage=SlippageAndImpactConfig(latency_slippage_bps=Decimal("10"))
            ),
            fee_registry=reg,
        )
        ord_breach = bt_exec.OrderRequest(
            order_id="ord_breach",
            canonical_instrument_id=con.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("2"),
            limit_price=Decimal("100.00"),  # ask=100 + 10bps (0.10) = 100.10 > 100.00 limit!
            decision_timestamp_utc=t_open,
            currency="INR",
        )
        rep_breach = sim_slip.simulate_order(order=ord_breach, causal_view=view)
        assert rep_breach.order_state.status == OrderStatus.REJECTED
        assert rep_breach.order_state.rejection_reason == OrderRejectionReason.NON_MARKETABLE_LIMIT

        # Independent summary across mixed terminal states
        summary = summarize_execution_reports((rep_sell_touch, rep_hol, rep_exp, rep_breach))
        assert summary.total_orders == 4
        assert summary.filled_orders == 1
        assert summary.rejected_orders == 2
        assert summary.expired_orders == 1

    def test_audit2_independent_math_multileg_orderings_and_currency_guards(
        self, tmp_path: Path
    ) -> None:
        store = SQLiteHistoricalStore(tmp_path / "audit2_exec.db")
        t0 = _utc(2025, 3, 20, 5, 0)
        t1 = t0 + timedelta(milliseconds=100)
        con_a = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
            strike="22000",
            eff_from=_utc(2025, 3, 1, 0, 0),
        )
        con_b = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22100:V1",
            strike="22100",
            eff_from=_utc(2025, 3, 1, 0, 0),
        )
        store.save_instrument_versions((con_a.instrument, con_b.instrument))
        store.save_option_contracts((con_a, con_b))
        # con_a depth = 25, con_b depth = 4; corrupted USD quote vs INR contract tested explicitly
        store.save_option_quotes(
            (
                _quote(
                    cid=con_a.canonical_contract_id,
                    obs_ts=t0,
                    bid="150.00",
                    ask="151.00",
                    bid_size="25",
                    ask_size="25",
                ),
                _quote(
                    cid=con_b.canonical_contract_id,
                    obs_ts=t0,
                    bid="80.00",
                    ask="81.00",
                    bid_size="4",
                    ask_size="4",
                ),
            )
        )

        # A2-M01: zero brokerage cap sets EXPLICITLY_EXEMPT_OR_ZERO cleanly on initial fill
        sched_zero_cap = VersionedFeeSchedule(
            schedule_id="ZERO_CAP",
            jurisdiction="IN",
            exchange="NSE",
            segment="NFO",
            currency="INR",
            effective_from_date=date(2025, 1, 1),
            authoritative_source_references=("AUDIT2_ZERO_CAP_TEST",),
            brokerage_kind=BrokeragePricingKind.FLAT_PER_CONTRACT,
            brokerage_value=Decimal("5.00"),
            brokerage_max_per_order=Decimal("0"),
            gst_rate=Decimal("0.18"),
        )
        zc_res = calculate_transaction_costs(
            schedule=sched_zero_cap,
            trade_date=date(2025, 3, 20),
            side=OrderSide.BUY,
            currency="INR",
            premium_turnover=Decimal("10000"),
            filled_quantity=Decimal("2"),
        )
        assert zc_res.brokerage == Decimal("0")
        assert zc_res.component_statuses["brokerage"] == (
            StatutoryFeeComponentStatus.EXPLICITLY_EXEMPT_OR_ZERO
        )

        # Independent sequential leg ordering checks (SHORT_FIRST, ILLIQUID_FIRST, LEG_INDEX_ORDER)
        sched = _sample_schedule(
            brokerage_kind=BrokeragePricingKind.FLAT_PER_CONTRACT, brokerage_value="5.00"
        )
        sim = HistoricalExecutionSimulator(default_fee_schedule=sched)
        view = CausalDataView(store, SimulationClock(t1))

        o_buy = bt_exec.OrderRequest(
            order_id="o_buy_22000",
            leg_index=5,
            canonical_instrument_id=con_a.canonical_contract_id,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("2"),
            decision_timestamp_utc=t0,
            currency="INR",
        )
        o_sell = bt_exec.OrderRequest(
            order_id="o_sell_22100",
            leg_index=1,
            canonical_instrument_id=con_b.canonical_contract_id,
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=Decimal("2"),
            decision_timestamp_utc=t0,
            currency="INR",
        )

        for seq_mode, expected_first_id in (
            (SequentialLegOrdering.SHORT_FIRST, "o_sell_22100"),
            (SequentialLegOrdering.ILLIQUID_FIRST, "o_sell_22100"),
            (SequentialLegOrdering.LEG_INDEX_ORDER, "o_sell_22100"),
            (SequentialLegOrdering.LONG_HEDGE_FIRST, "o_buy_22000"),
        ):
            pkg = bt_exec.MultiLegOrderPackageRequest(
                package_id=f"pkg_{seq_mode.value}",
                execution_mode=MultiLegExecutionMode.SEQUENTIAL_LEG,
                orders=(o_buy, o_sell),
                sequential_ordering=seq_mode,
                inter_leg_delay_ms=100,
                currency="INR",
            )
            res = execute_multileg_package(
                simulator=sim, package=pkg, causal_view=view, base_exec_utc=t0
            )
            assert res.leg_outcomes[0].order_id == expected_first_id

        # A2-M02: Mismatched quote currency fails cleanly with CURRENCY_MISMATCH
        cid_ccy = "NSE:NFO:NIFTY:OPT:20250327:CE:22900:V1"
        con_usd = _contract(cid=cid_ccy, strike="22900", currency="INR")
        q_usd = HistoricalOptionQuote(
            canonical_instrument_id=cid_ccy,
            currency="USD",
            bid=Decimal("10.00"),
            ask=Decimal("11.00"),
            bid_size=Decimal("10"),
            ask_size=Decimal("10"),
            quote_timestamp_utc=t0,
            observation_timestamp_utc=t0,
            available_at_utc=t0,
            provenance=_prov(),
        )
        store.save_instrument_versions((con_usd.instrument,))
        store.save_option_contracts((con_usd,))
        store.save_option_quotes((q_usd,))
        ord_inr = o_buy.model_copy(
            update={"order_id": "ord_ccy_mismatch", "canonical_instrument_id": cid_ccy}
        )
        rep_ccy = sim.simulate_order(order=ord_inr, causal_view=view)
        assert rep_ccy.order_state.status == OrderStatus.REJECTED
        assert rep_ccy.order_state.rejection_reason == OrderRejectionReason.CURRENCY_MISMATCH

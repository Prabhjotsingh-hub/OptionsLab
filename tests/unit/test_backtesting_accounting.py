"""Comprehensive unit, oracle, reconciliation, expiry, margin & persistence tests for Phase 10.6."""

from __future__ import annotations

import ast
import json
from datetime import UTC, date, datetime
from decimal import (
    Decimal,
    FloatOperation,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path

import pytest

import backtesting
import backtesting.accounting as bt_acct
from backtesting import (
    ACCOUNTING_JOURNAL_SCHEMA_VERSION,
    AccountingEventJournal,
    AccountingInvariantError,
    AccountingPersistenceError,
    AccountingValidationError,
    BacktestEventKind,
    BrokeragePricingKind,
    CashEntryKind,
    CausalDataView,
    ChargeRoundingRule,
    ExecutionPolicyConfig,
    ExecutionQuoteBasis,
    ExecutionReport,
    FeeChargeBasis,
    FIFOLotMatcher,
    FourLedgerAccountant,
    HistoricalExecutionSimulator,
    InsufficientCashOrMarginError,
    LatencyModelConfig,
    LiquiditySourceKind,
    LotMatchingError,
    LotMatchingMethod,
    MarginBreachPolicy,
    MarginBreachState,
    MarginModelKind,
    MarginScheduleConfig,
    MarkFreshnessStatus,
    MarkPriceBasis,
    MissingMarkPolicy,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    OverClosePolicy,
    PhysicalExpirySettlementMode,
    PositionMarkRecord,
    ReconciliationMismatchError,
    ReconciliationPairKind,
    ReconciliationSeverity,
    ReplayConfig,
    ReplayCoordinator,
    SettlementError,
    SettlementOutcomeKind,
    SimulationClock,
    SimulationEvent,
    SlippageAndImpactConfig,
    TheoreticalMarkInputs,
    TimeInForce,
    TradeKind,
    TransactionCostBreakdown,
    ValuationPolicyConfig,
    VersionedFeeSchedule,
    VersionedMarginScheduleRegistry,
    compute_margin_requirement,
    reconcile_four_ledgers,
    replay_accounting_events,
    replay_journal_file,
)
from backtesting.execution.models import FillPricingBreakdown, FillRecord, OrderStateSnapshot
from core.enums import (
    AssetCategory,
    BarInterval,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.portfolio_valuation import PortfolioAssetMarketInput, PortfolioMarketSnapshot
from core.models.risk import LegMarketContext
from core.portfolio_risk import value_portfolio
from market_data.historical import (
    DataOrigin,
    ExpiryCadence,
    HistoricalDataProvenance,
    HistoricalInstrumentVersion,
    HistoricalOptionContract,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    SQLiteHistoricalStore,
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


def _prov(source: str = "nse_feed_l1") -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source=source,
        data_origin=DataOrigin.OBSERVED,
        dataset_id="ds_106",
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
    multiplier: str = "50",
    settlement_type: SettlementType = SettlementType.CASH,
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
        settlement_type=settlement_type,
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
    ask: str | None = "102.00",
    last_price: str | None = "101.00",
    closing_settlement_price: str | None = None,
) -> HistoricalOptionQuote:
    return HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        bid_size=Decimal("50"),
        ask_size=Decimal("50"),
        last_price=Decimal(last_price) if last_price is not None else None,
        closing_settlement_price=(
            Decimal(closing_settlement_price) if closing_settlement_price is not None else None
        ),
        volume=Decimal("1000"),
        observed_implied_volatility=Decimal("0.18"),
        quote_timestamp_utc=obs_ts,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts or obs_ts,
        session_status=TradingSessionStatus.REGULAR,
        quality_status=DataQualityStatus.VALID,
        provenance=_prov(),
    )


def _fee_schedule(*, stt_exercise_rate: str = "0.00125") -> VersionedFeeSchedule:
    return VersionedFeeSchedule(
        schedule_id="TEST_ACCT_FEE_V1",
        jurisdiction="IN",
        exchange="NSE",
        segment="NFO",
        currency="INR",
        effective_from_date=date(2025, 1, 1),
        effective_to_date=date(2025, 12, 31),
        authoritative_source_references=("TEST_SYNTHETIC_FEE_2025",),
        brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
        brokerage_value=Decimal("20.00"),
        exchange_txn_rate_on_premium=Decimal("0.0005"),
        clearing_charge_rate_on_premium=Decimal("0.0001"),
        stt_sell_rate_on_premium=Decimal("0.001"),
        stt_exercise_rate_on_settlement=Decimal(stt_exercise_rate),
        sebi_turnover_rate=Decimal("0.000001"),
        ipft_rate_on_premium=Decimal("0.00005"),
        stamp_duty_buy_rate_on_premium=Decimal("0.00003"),
        gst_rate=Decimal("0.18"),
        other_statutory_rate_on_premium=Decimal("0"),
        rounding_rule=ChargeRoundingRule.HALF_EVEN_PAISE,
        stt_rounding_rule=ChargeRoundingRule.HALF_UP_RUPEE,
        strict_require_all_components=False,
    )


def _margin_schedule(
    *,
    schedule_id: str = "TEST_MARGIN_V1",
    eff_from: date = date(2025, 1, 1),
    eff_to: date | None = date(2025, 12, 31),
    initial_pct: str = "0.15",
    maint_pct: str = "0.10",
    floor_pct: str = "0.05",
    warning_ratio: str = "0.75",
    breach_ratio: str = "1.00",
    restricted_ratio: str = "1.10",
    liq_ratio: str = "1.25",
    pos_rate: str = "0",
    debit_rate: str = "0",
) -> MarginScheduleConfig:
    return MarginScheduleConfig(
        schedule_id=schedule_id,
        exchange="NSE",
        segment="NFO",
        currency="INR",
        effective_from_date=eff_from,
        effective_to_date=eff_to,
        authoritative_or_research_label="TEST_RESEARCH_MARGIN_SCHEDULE",
        is_assumed_research_model=True,
        model_kind=MarginModelKind.CONFIGURED_RESEARCH_SHORT_NOTIONAL,
        short_option_initial_spot_notional_pct=Decimal(initial_pct),
        short_option_maintenance_pct=Decimal(maint_pct),
        short_otm_floor_pct=Decimal(floor_pct),
        long_option_margin_multiplier=Decimal("0"),
        defined_risk_spread_cap_enabled=True,
        warning_utilization_ratio=Decimal(warning_ratio),
        breach_utilization_ratio=Decimal(breach_ratio),
        restricted_utilization_ratio=Decimal(restricted_ratio),
        liquidation_utilization_ratio=Decimal(liq_ratio),
        financing_annual_rate_on_positive_cash=Decimal(pos_rate),
        financing_annual_rate_on_debit=Decimal(debit_rate),
        financing_day_count=365,
        metadata={"authoritative_source": "TEST_RESEARCH_SCHEDULE"},
    )


def _make_exec_report(
    *,
    order_id: str,
    fill_id: str,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    side: OrderSide,
    qty: str,
    price: str,
    fee: str,
    ts: datetime,
    multiplier: str = "50",
    currency: str = "INR",
) -> ExecutionReport:
    q = Decimal(qty)
    p = Decimal(price)
    m = Decimal(multiplier)
    f = Decimal(fee)
    gross = q * p * m
    order = OrderRequest(
        order_id=order_id,
        canonical_instrument_id=cid,
        side=side,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.IOC,
        quantity=q,
        decision_timestamp_utc=ts,
        currency=currency,
    )
    fill_rec = FillRecord(
        fill_id=fill_id,
        order_id=order_id,
        canonical_instrument_id=cid,
        side=side,
        filled_quantity=q,
        fill_price=p,
        contract_multiplier=m,
        gross_notional_value=gross,
        pricing=FillPricingBreakdown(
            quote_basis=ExecutionQuoteBasis.OBSERVED_TWO_SIDED_L1,
            anchor_price=p,
            latency_slippage_per_unit=Decimal("0"),
            depth_impact_per_unit=Decimal("0"),
            fallback_spread_per_unit=Decimal("0"),
            raw_execution_price=p,
            tick_size=Decimal("0.05"),
            rounded_fill_price=p,
            rounding_adjustment_per_unit=Decimal("0"),
            liquidity_source=LiquiditySourceKind.OBSERVED_L1_SIZE,
            quote_timestamp_utc=ts,
            quote_available_at_utc=ts,
        ),
        fee_breakdown=TransactionCostBreakdown(
            schedule_id="TEST_ACCT_FEE_V1",
            fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
            side=side,
            currency=currency,
            premium_turnover=gross,
            brokerage=f,
            taxable_service_base=f,
            total_charges=f,
        ),
        net_cash_impact=-(gross + f) if side == OrderSide.BUY else (gross - f),
        currency=currency,
        executed_at_utc=ts,
    )
    order_state = OrderStateSnapshot(
        order=order,
        status=OrderStatus.FILLED,
        submitted_at_utc=ts,
        accepted_at_utc=ts,
        terminal_at_utc=ts,
        requested_quantity=q,
        cumulative_filled_quantity=q,
        remaining_quantity=Decimal("0"),
        average_fill_price=p,
        fills=(fill_rec,),
    )
    return ExecutionReport(
        order_state=order_state,
        fills=(fill_rec,),
        total_fees=f,
        total_gross_notional=gross,
        total_net_cash_impact=fill_rec.net_cash_impact,
        report_sha256=f"{fill_id:0<64}"[:64].replace("-", "0").lower(),
    )


class TestAccountingPurityAndExports:
    """Verify AST purity invariants, public exports, and caller Decimal-context isolation."""

    def test_ast_purity_and_sorted_exports(self) -> None:
        bt_dir = _ROOT / "backtesting"
        forbidden = {
            "sqlite3",
            "httpx",
            "websockets",
            "requests",
            "urllib3",
            "aiohttp",
            "sqlalchemy",
            "psycopg",
            "streamlit",
            "numpy",
            "scipy",
            "pandas",
            "random",
        }
        for py_path in sorted(bt_dir.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    raise AssertionError(f"Float literal {node.value!r} forbidden in {py_path}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden, (
                            f"Forbidden import {alias.name} in {py_path}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden, (
                        f"Forbidden from-import {node.module} in {py_path}"
                    )
                elif (
                    isinstance(node, ast.Attribute)
                    and node.attr == "now"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "datetime"
                ):
                    raise AssertionError(f"datetime.now() forbidden in {py_path}")

        assert ACCOUNTING_JOURNAL_SCHEMA_VERSION == "1.0.0"
        assert len(bt_acct.__all__) == len(set(bt_acct.__all__))
        assert bt_acct.__all__ == sorted(bt_acct.__all__, key=lambda n: (not n.isupper(), n))
        assert set(bt_acct.__all__).issubset(set(backtesting.__all__))

    def test_dirty_caller_decimal_context_immunity(self) -> None:
        contract = _contract()
        t0 = _utc(2025, 3, 10, 4, 0)
        t1 = _utc(2025, 3, 10, 4, 15)
        r1 = _make_exec_report(
            order_id="o_ctx_1",
            fill_id="abcdef01",
            side=OrderSide.BUY,
            qty="3",
            price="100.25",
            fee="10.00",
            ts=t1,
        )
        with localcontext() as ctx:
            ctx.prec = 4
            ctx.traps[Inexact] = True
            ctx.traps[FloatOperation] = True
            assert getcontext().prec == 4

            acc = FourLedgerAccountant(
                account_id="acct_ctx",
                initial_capital=Decimal("100000.00"),
                base_currency="INR",
                opened_at_utc=t0,
            )
            trades = acc.ingest_execution_report(report=r1, contract=contract)
            assert len(trades) == 1
            rep = reconcile_four_ledgers(acc, strict=True)
            assert rep.is_reconciled is True


class TestFIFOLotsAndHandCalculatedOracles:
    """Verify exact FIFO, SPECIFIC_LOT, reversals, 1/3 fee tails & short-option equity."""

    def test_multilot_fifo_partial_close_hand_oracle(self) -> None:
        contract = _contract()
        t0 = _utc(2025, 3, 10, 4, 0)
        acc = FourLedgerAccountant(
            account_id="acct_fifo",
            initial_capital=Decimal("500000.00"),
            base_currency="INR",
            opened_at_utc=t0,
        )

        # Buy 2 @ 100, fee 40 => cash delta -10000 - 40
        r1 = _make_exec_report(
            order_id="o1",
            fill_id="f1aabbcc",
            side=OrderSide.BUY,
            qty="2",
            price="100",
            fee="40",
            ts=_utc(2025, 3, 10, 4, 5),
        )
        # Buy 3 @ 120, fee 60 => cash delta -18000 - 60
        r2 = _make_exec_report(
            order_id="o2",
            fill_id="f2aabbcc",
            side=OrderSide.BUY,
            qty="3",
            price="120",
            fee="60",
            ts=_utc(2025, 3, 10, 4, 10),
        )
        # Sell 3 @ 150, fee 60 => FIFO consumes 2 from Lot 1 + 1 from Lot 2
        r3 = _make_exec_report(
            order_id="o3",
            fill_id="f3aabbcc",
            side=OrderSide.SELL,
            qty="3",
            price="150",
            fee="60",
            ts=_utc(2025, 3, 10, 4, 20),
        )
        acc.ingest_execution_report(report=r1, contract=contract)
        acc.ingest_execution_report(report=r2, contract=contract)
        close_trades = acc.ingest_execution_report(report=r3, contract=contract)

        assert [t.trade_kind for t in close_trades] == [TradeKind.CLOSE, TradeKind.CLOSE]
        # Lot 1 close (2 @ 100 -> 150, mult 50): gross 5000, open_fee 40, close_fee 40
        # Lot 2 partial close (1 @ 120 -> 150, mult 50): gross 1500, open_fee 20, close_fee 20
        assert acc.trade_ledger.total_realized_gross_pnl == Decimal("6500")
        assert acc.trade_ledger.total_realized_fees == Decimal("120")
        assert acc.trade_ledger.total_realized_net_pnl == Decimal("6380")

        open_lots = acc.trade_ledger.open_lots
        assert len(open_lots) == 1
        assert open_lots[0].remaining_quantity == Decimal("2")
        assert open_lots[0].remaining_entry_fee_allocated == Decimal("40")

        # Mark remaining 2 @ 160 => unrealized = (160 - 120) * 50 * 2 = 4000
        pt = acc.mark_to_market(
            as_of_utc=_utc(2025, 3, 10, 4, 25),
            explicit_marks={
                contract.canonical_contract_id: PositionMarkRecord(
                    canonical_instrument_id=contract.canonical_contract_id,
                    mark_price=Decimal("160"),
                    mark_basis=MarkPriceBasis.OBSERVED_MID,
                    mark_freshness=MarkFreshnessStatus.CURRENT,
                    mark_timestamp_utc=_utc(2025, 3, 10, 4, 25),
                    available_at_utc=_utc(2025, 3, 10, 4, 25),
                    source_label="mark_160",
                )
            },
        )
        # Cash = 500000 - 10040 - 18060 + 22500 - 60 = 494340
        # Market value = 2 * 160 * 50 = 16000
        # Total Equity = 494340 + 16000 = 510340 = 500000 + 6500 + 4000 - 160
        assert pt.cash_balance == Decimal("494340")
        assert pt.options_market_value == Decimal("16000")
        assert pt.total_equity == Decimal("510340")

        rec = reconcile_four_ledgers(acc, strict=True)
        assert rec.is_reconciled is True
        assert rec.checked_pairs == tuple(ReconciliationPairKind)

    def test_one_third_fee_tail_zero_drift_and_specific_lot(self) -> None:
        contract = _contract()
        t0 = _utc(2025, 3, 10, 4, 0)
        acc = FourLedgerAccountant(
            account_id="acct_spec",
            initial_capital=Decimal("200000"),
            base_currency="INR",
            opened_at_utc=t0,
            matching_method=LotMatchingMethod.SPECIFIC_LOT,
        )
        # Open Lot 1 (qty 1 @ 100, fee 10) and Lot 2 (qty 3 @ 110, fee 10 -> 1/3 fractional fee!)
        r1 = _make_exec_report(
            order_id="os1",
            fill_id="f01spec",
            side=OrderSide.BUY,
            qty="1",
            price="100",
            fee="10.00",
            ts=_utc(2025, 3, 10, 4, 1),
        )
        r2 = _make_exec_report(
            order_id="os2",
            fill_id="f02spec",
            side=OrderSide.BUY,
            qty="3",
            price="110",
            fee="10.00",
            ts=_utc(2025, 3, 10, 4, 2),
        )
        acc.ingest_execution_report(report=r1, contract=contract)
        acc.ingest_execution_report(report=r2, contract=contract)
        lot2_id = acc.trade_ledger.open_lots[1].lot_id

        # Close 1 unit of Lot 2 three times consecutively; remainder tail absorbs rounding paise!
        for k in range(3):
            rk = _make_exec_report(
                order_id=f"oc{k}",
                fill_id=f"fck{k}spec",
                side=OrderSide.SELL,
                qty="1",
                price="120",
                fee="5.00",
                ts=_utc(2025, 3, 10, 4, 5 + k),
            )
            acc.ingest_execution_report(report=rk, contract=contract, specific_lot_ids=(lot2_id,))

        lot2_closes = [t for t in acc.trade_ledger.entries if t.closed_lot_id == lot2_id]
        assert len(lot2_closes) == 3
        assert sum((t.open_fee_allocated for t in lot2_closes), Decimal("0")) == Decimal("10.00")
        # Lot 1 must still remain completely untouched!
        assert len(acc.trade_ledger.open_lots) == 1
        assert acc.trade_ledger.open_lots[0].open_fill_id == "f01spec"
        assert reconcile_four_ledgers(acc, strict=True).is_reconciled is True

        # Reject invalid/non-open lot_id
        bad_rk = _make_exec_report(
            order_id="oc_bad",
            fill_id="fbadspec",
            side=OrderSide.SELL,
            qty="1",
            price="120",
            fee="0",
            ts=_utc(2025, 3, 10, 4, 15),
        )
        with pytest.raises(LotMatchingError):
            acc.ingest_execution_report(
                report=bad_rk, contract=contract, specific_lot_ids=(lot2_id,)
            )

    def test_overclose_reversal_and_reject_policies_plus_short_equity_neutrality(self) -> None:
        contract = _contract()
        t0 = _utc(2025, 3, 10, 4, 0)

        # Short-option equity neutrality + SPLIT_INTO_REVERSAL
        acc = FourLedgerAccountant(
            account_id="acct_rev",
            initial_capital=Decimal("1000000"),
            base_currency="INR",
            opened_at_utc=t0,
            over_close_policy=OverClosePolicy.SPLIT_INTO_REVERSAL,
        )
        # Long 2 @ 100, fee 20 -> Cash = 1,000,000 - 10,000 - 20 = 989,980
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="orev1",
                fill_id="frev1",
                side=OrderSide.BUY,
                qty="2",
                price="100",
                fee="20",
                ts=_utc(2025, 3, 10, 4, 5),
            ),
            contract=contract,
        )
        # Sell 5 @ 110, fee 50 -> closes 2 (fee 20) + reversal opens Short 3 @ 110 (fee 30)
        # Cash += 5 * 110 * 50 - 50 = 27,500 - 50 = 27,450 -> Cash = 1,017,430
        rev_trades = acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="orev2",
                fill_id="frev2",
                side=OrderSide.SELL,
                qty="5",
                price="110",
                fee="50",
                ts=_utc(2025, 3, 10, 4, 10),
            ),
            contract=contract,
        )
        assert [t.trade_kind for t in rev_trades] == [
            TradeKind.CLOSE,
            TradeKind.REVERSAL_OPEN,
        ]
        # Short 3 marked explicitly at 110 -> OptionsMarketValue = -3 * 110 * 50 = -16,500
        # Realized Gross = (110 - 100) * 50 * 2 = 1,000
        # Total Equity = 1,017,430 - 16,500 = 1,000,930 = 1,000,000 + 1,000 - 70
        pt = acc.mark_to_market(
            as_of_utc=_utc(2025, 3, 10, 4, 11),
            explicit_marks={
                contract.canonical_contract_id: PositionMarkRecord(
                    canonical_instrument_id=contract.canonical_contract_id,
                    mark_price=Decimal("110"),
                    mark_basis=MarkPriceBasis.OBSERVED_MID,
                    mark_freshness=MarkFreshnessStatus.CURRENT,
                    mark_timestamp_utc=_utc(2025, 3, 10, 4, 11),
                    available_at_utc=_utc(2025, 3, 10, 4, 11),
                    source_label="mark_110",
                )
            },
        )
        assert pt.cash_balance == Decimal("1017430")
        assert pt.options_market_value == Decimal("-16500")
        assert pt.total_equity == Decimal("1000930")
        assert reconcile_four_ledgers(acc, strict=True).is_reconciled is True

        # REJECT_OVERCLOSE blocks excess exit cleanly
        acc_strict = FourLedgerAccountant(
            account_id="acct_norev",
            initial_capital=Decimal("100000"),
            base_currency="INR",
            opened_at_utc=t0,
            over_close_policy=OverClosePolicy.REJECT_OVERCLOSE,
        )
        acc_strict.ingest_execution_report(
            report=_make_exec_report(
                order_id="orj1",
                fill_id="frj1",
                side=OrderSide.BUY,
                qty="1",
                price="100",
                fee="10",
                ts=_utc(2025, 3, 10, 4, 1),
            ),
            contract=contract,
        )
        with pytest.raises(LotMatchingError):
            acc_strict.ingest_execution_report(
                report=_make_exec_report(
                    order_id="orj2",
                    fill_id="frj2",
                    side=OrderSide.SELL,
                    qty="2",
                    price="105",
                    fee="10",
                    ts=_utc(2025, 3, 10, 4, 2),
                ),
                contract=contract,
            )


class TestCausalValuationAndMissingMarks:
    """Verify CausalDataView MTM, BSM fallback, stale rejection, and unvalued equity identity."""

    def test_causal_view_quote_vs_bsm_and_lookahead_guard(self, tmp_path: Path) -> None:
        db = tmp_path / "acct_hist.sqlite"
        contract = _contract()
        q_ok = _quote(
            obs_ts=_utc(2025, 3, 10, 4, 5),
            avail_ts=_utc(2025, 3, 10, 4, 5),
            bid="110.00",
            ask="114.00",
        )
        q_future = _quote(
            obs_ts=_utc(2025, 3, 10, 4, 20),
            avail_ts=_utc(2025, 3, 10, 4, 20),
            bid="250.00",
            ask="260.00",
        )
        store = SQLiteHistoricalStore(db)
        store.save_instrument_versions((contract.instrument,))
        store.save_option_contracts((contract,))
        store.save_option_quotes((q_ok, q_future))

        clock = SimulationClock(_utc(2025, 3, 10, 4, 10))
        view = CausalDataView(store, clock)
        acc = FourLedgerAccountant(
            account_id="acct_mtm",
            initial_capital=Decimal("100000"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 3, 10, 4, 0),
            valuation_policy=ValuationPolicyConfig(prefer_conservative_liquidation_mark=True),
        )
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="om1",
                fill_id="fm1",
                side=OrderSide.BUY,
                qty="1",
                price="100",
                fee="0",
                ts=_utc(2025, 3, 10, 4, 5),
            ),
            contract=contract,
        )

        # At 04:10, long uses conservative BID (110.00), completely blind to 04:20 quote (250)
        pt1 = acc.mark_to_market(as_of_utc=_utc(2025, 3, 10, 4, 10), causal_view=view)
        assert pt1.options_market_value == Decimal("5500.00")
        pos_mtm = acc.position_ledger.get_position(contract.canonical_contract_id)
        assert pos_mtm is not None
        assert pos_mtm.mark_basis == MarkPriceBasis.OBSERVED_BID_ASK_CONSERVATIVE

        # Explicit lookahead mark triggers causal AccountingInvariantError
        with pytest.raises(AccountingInvariantError, match="Causal violation"):
            acc.mark_to_market(
                as_of_utc=_utc(2025, 3, 10, 4, 10),
                explicit_marks={
                    contract.canonical_contract_id: PositionMarkRecord(
                        canonical_instrument_id=contract.canonical_contract_id,
                        mark_price=Decimal("255"),
                        mark_basis=MarkPriceBasis.OBSERVED_MID,
                        mark_freshness=MarkFreshnessStatus.CURRENT,
                        mark_timestamp_utc=_utc(2025, 3, 10, 4, 15),
                        available_at_utc=_utc(2025, 3, 10, 4, 15),
                        source_label="future_leak",
                    )
                },
            )

        # Test missing/stale quote with BSM theoretical fallback and EXCLUDE_UNVALUED_POSITION
        acc_excl = FourLedgerAccountant(
            account_id="acct_excl",
            initial_capital=Decimal("100000"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 3, 10, 4, 0),
            valuation_policy=ValuationPolicyConfig(
                max_staleness_seconds=60,
                allow_theoretical_bsm_fallback=False,
                missing_mark_policy=MissingMarkPolicy.EXCLUDE_UNVALUED_POSITION,
            ),
        )
        acc_excl.ingest_execution_report(
            report=_make_exec_report(
                order_id="oe1",
                fill_id="fe1",
                side=OrderSide.BUY,
                qty="1",
                price="100",
                fee="25",
                ts=_utc(2025, 3, 10, 4, 5),
            ),
            contract=contract,
        )
        # Advance clock slightly where 04:05 quote is > 60s old
        clock.advance_to(_utc(2025, 3, 10, 4, 10))
        pt_excl = acc_excl.mark_to_market(as_of_utc=_utc(2025, 3, 10, 4, 10), causal_view=view)
        assert pt_excl.unvalued_position_count == 1
        pos_excl = acc_excl.position_ledger.get_position(contract.canonical_contract_id)
        assert pos_excl is not None
        assert pos_excl.mark_price is None
        # Master reconciliation STILL holds cleanly with explicit WARNING!
        rec_excl = reconcile_four_ledgers(acc_excl, strict=True)
        assert rec_excl.is_reconciled is True
        assert any(f.severity == ReconciliationSeverity.WARNING for f in rec_excl.findings)

        # Now test theoretical BSM fallback when stale & BSM allowed
        acc_bsm = FourLedgerAccountant(
            account_id="acct_bsm",
            initial_capital=Decimal("100000"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 3, 10, 4, 0),
            valuation_policy=ValuationPolicyConfig(
                max_staleness_seconds=60,
                allow_theoretical_bsm_fallback=True,
                missing_mark_policy=MissingMarkPolicy.FAIL_STRICT,
            ),
        )
        acc_bsm.ingest_execution_report(
            report=_make_exec_report(
                order_id="ob1",
                fill_id="fb1",
                side=OrderSide.BUY,
                qty="1",
                price="100",
                fee="0",
                ts=_utc(2025, 3, 10, 4, 5),
            ),
            contract=contract,
        )
        pt_bsm = acc_bsm.mark_to_market(
            as_of_utc=_utc(2025, 3, 10, 4, 10),
            causal_view=view,
            theoretical_inputs_by_underlying={
                "NIFTY": TheoreticalMarkInputs(
                    spot_price=Decimal("22000"),
                    risk_free_rate=Decimal("0.065"),
                    volatility=Decimal("0.18"),
                )
            },
        )
        assert pt_bsm.unvalued_position_count == 0
        pos_bsm = acc_bsm.position_ledger.get_position(contract.canonical_contract_id)
        assert pos_bsm is not None
        assert pos_bsm.mark_basis == MarkPriceBasis.THEORETICAL_BSM
        store.close()


class TestMarginBreachAndForcedLiquidation:
    """Verify research margin schedules, collateral isolation, spread caps, and liquidation."""

    def test_margin_registry_spread_cap_and_breach_liquidation(self, tmp_path: Path) -> None:
        db = tmp_path / "margin_hist.sqlite"
        c_short = _contract(cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1", strike="22000")
        c_long = _contract(cid="NSE:NFO:NIFTY:OPT:20250327:CE:22200:V1", strike="22200")
        t0 = _utc(2025, 3, 10, 4, 0)
        t_fill = _utc(2025, 3, 10, 4, 5)
        t_liq = _utc(2025, 3, 10, 5, 0)

        store = SQLiteHistoricalStore(db)
        store.save_instrument_versions((c_short.instrument, c_long.instrument))
        store.save_option_contracts((c_short, c_long))
        store.save_option_quotes(
            (
                _quote(
                    cid=c_short.canonical_contract_id,
                    obs_ts=t_liq,
                    bid="150.00",
                    ask="152.00",
                ),
            )
        )

        sched = _margin_schedule()
        reg = VersionedMarginScheduleRegistry([sched])
        acc = FourLedgerAccountant(
            account_id="acct_margin",
            initial_capital=Decimal("100000.00"),
            base_currency="INR",
            opened_at_utc=t0,
            margin_registry=reg,
            breach_policy=MarginBreachPolicy.RESTRICT_NEW_POSITIONS,
        )
        # Sell 1 CE 22000 @ 100 (mult 50, fee 20) -> Cash = 104980
        # Short margin = max(0.15 * 22000 * 50 * 1, 0.05 * 22000 * 50 * 1) = 165,000 -> Deficit!
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="om_s1",
                fill_id="fm_s1",
                cid=c_short.canonical_contract_id,
                side=OrderSide.SELL,
                qty="1",
                price="100",
                fee="20",
                ts=t_fill,
            ),
            contract=c_short,
            underlying_spots={"NIFTY": Decimal("22000")},
        )
        assert acc.latest_margin is not None
        assert acc.latest_margin.initial_margin == Decimal("165000.00")
        assert acc.latest_risk is not None
        assert acc.latest_risk.breach_state == MarginBreachState.LIQUIDATION_REQUIRED
        # Cash balance NEVER mutated by margin reserve; blocked == min(cash, initial_margin)
        assert acc.cash_margin_ledger.cash_balance == Decimal("104980.00")
        assert acc.cash_margin_ledger.blocked_collateral == Decimal("104980.00")
        assert acc.cash_margin_ledger.available_cash == Decimal("0.00")

        # Restricted account blocks NEW opening short, while permitting risk-reducing buy close
        with pytest.raises(InsufficientCashOrMarginError, match="blocked"):
            acc.ingest_execution_report(
                report=_make_exec_report(
                    order_id="om_block",
                    fill_id="fm_block",
                    cid=c_short.canonical_contract_id,
                    side=OrderSide.SELL,
                    qty="1",
                    price="100",
                    fee="20",
                    ts=_utc(2025, 3, 10, 4, 15),
                ),
                contract=c_short,
            )

        # Defined-risk spread cap + Phase 9 floor check via evaluate_margin_and_risk
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="om_l1",
                fill_id="fm_l1",
                cid=c_long.canonical_contract_id,
                side=OrderSide.BUY,
                qty="1",
                price="50",
                fee="10",
                ts=_utc(2025, 3, 10, 4, 20),
            ),
            contract=c_long,
            underlying_spots={"NIFTY": Decimal("22000")},
            is_forced_liquidation=True,
        )
        risk_spread = acc.evaluate_margin_and_risk(
            as_of_utc=_utc(2025, 3, 10, 4, 21),
            underlying_spots={"NIFTY": Decimal("22000")},
            spread_groups=[
                (
                    (c_short.canonical_contract_id, c_long.canonical_contract_id),
                    Decimal("10000.00"),
                )
            ],
            phase9_stress_worst_loss=Decimal("12000.00"),
        )
        assert risk_spread.breach_state == MarginBreachState.NORMAL
        assert risk_spread.initial_margin == Decimal("12000.00")

        # Separate account testing AUTO_LIQUIDATE_NEXT_BAR with HistoricalExecutionSimulator
        acc_liq = FourLedgerAccountant(
            account_id="acct_autoliq",
            initial_capital=Decimal("100000.00"),
            base_currency="INR",
            opened_at_utc=t0,
            default_margin_schedule=sched,
            breach_policy=MarginBreachPolicy.AUTO_LIQUIDATE_NEXT_BAR,
        )
        acc_liq.ingest_execution_report(
            report=_make_exec_report(
                order_id="al_1",
                fill_id="fal_1",
                cid=c_short.canonical_contract_id,
                side=OrderSide.SELL,
                qty="1",
                price="100",
                fee="20",
                ts=t_fill,
            ),
            contract=c_short,
        )
        clock = SimulationClock(t_liq)
        view = CausalDataView(store, clock)
        sim = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                latency=LatencyModelConfig(),
                slippage=SlippageAndImpactConfig(),
            )
        )
        risk_after = acc_liq.evaluate_margin_and_risk(
            as_of_utc=t_liq,
            underlying_spots={"NIFTY": Decimal("22000")},
            execution_simulator=sim,
            causal_view=view,
            liquidation_fee_schedule=_fee_schedule(),
        )
        assert any("FORCED_LIQUIDATION_EXECUTED" in a for a in risk_after.actions_taken)
        pos_liq = acc_liq.position_ledger.get_position(c_short.canonical_contract_id)
        assert pos_liq is not None
        assert pos_liq.net_quantity == Decimal("0")
        assert reconcile_four_ledgers(acc_liq, strict=True).is_reconciled is True
        store.close()


class TestOptionsExpiryAndSettlement:
    """Verify CASH, PHYSICAL (T+1/pre-expiry), STT exercise, missing spot & idempotency."""

    def test_cash_exercise_stt_missing_spot_upgrade_and_idempotency(self) -> None:
        contract = _contract(exp=date(2025, 3, 27), strike="22000")
        acc = FourLedgerAccountant(
            account_id="acct_settle",
            initial_capital=Decimal("500000.00"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 3, 10, 4, 0),
        )
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="oset_1",
                fill_id="fset_1",
                side=OrderSide.BUY,
                qty="2",
                price="100",
                fee="20",
                ts=_utc(2025, 3, 10, 4, 5),
            ),
            contract=contract,
        )

        # Premature expiry rejected
        with pytest.raises(SettlementError, match="prior to expiration_date"):
            acc.settle_contract_expiry(
                canonical_instrument_id=contract.canonical_contract_id,
                settle_utc=_utc(2025, 3, 26, 10, 0),
                settlement_spot_price=Decimal("22500"),
            )

        # Spot lookahead rejected
        with pytest.raises(SettlementError, match="lookahead"):
            acc.settle_contract_expiry(
                canonical_instrument_id=contract.canonical_contract_id,
                settle_utc=_utc(2025, 3, 27, 10, 0),
                settlement_spot_price=Decimal("22500"),
                spot_available_at_utc=_utc(2025, 3, 27, 10, 5),
            )

        # Missing spot => UNSETTLED_MISSING_PRICE without fabricating 0
        rec_missing = acc.settle_contract_expiry(
            canonical_instrument_id=contract.canonical_contract_id,
            settle_utc=_utc(2025, 3, 27, 10, 0),
            settlement_spot_price=None,
        )
        assert rec_missing.outcome_kind == SettlementOutcomeKind.UNSETTLED_MISSING_PRICE
        assert acc.position_ledger.is_contract_settled(contract.canonical_contract_id) is False

        # Upgrade with spot 22300 + Exercise STT (2788.00) + brokerage/txn/gst (46.65) = 2834.65
        rec_ok = acc.settle_contract_expiry(
            canonical_instrument_id=contract.canonical_contract_id,
            settle_utc=_utc(2025, 3, 27, 10, 15),
            settlement_spot_price=Decimal("22300"),
            spot_available_at_utc=_utc(2025, 3, 27, 10, 15),
            exercise_fee_schedule=_fee_schedule(stt_exercise_rate="0.00125"),
        )
        assert rec_ok.outcome_kind == SettlementOutcomeKind.CASH_SETTLED_EXERCISED
        assert rec_ok.intrinsic_per_unit == Decimal("300")
        assert rec_ok.gross_settlement_cash_flow == Decimal("30000")
        assert rec_ok.settlement_fee_and_tax == Decimal("2834.65")
        assert rec_ok.net_settlement_cash_flow == Decimal("27165.35")

        # Duplicate call returns identical record idempotently with zero duplicate cash/trades!
        cash_before = acc.cash_margin_ledger.cash_balance
        rec_dup = acc.settle_contract_expiry(
            canonical_instrument_id=contract.canonical_contract_id,
            settle_utc=_utc(2025, 3, 27, 10, 30),
            settlement_spot_price=Decimal("22999"),
        )
        assert rec_dup == rec_ok
        assert acc.cash_margin_ledger.cash_balance == cash_before

        # Post-settlement fill strictly rejected!
        with pytest.raises(SettlementError, match="already settled"):
            acc.ingest_execution_report(
                report=_make_exec_report(
                    order_id="opost_1",
                    fill_id="fpost_1",
                    side=OrderSide.BUY,
                    qty="1",
                    price="50",
                    fee="0",
                    ts=_utc(2025, 3, 27, 11, 0),
                ),
                contract=contract,
            )

        assert reconcile_four_ledgers(acc, strict=True).is_reconciled is True

    def test_physical_delivery_t1_and_auto_square_off_modes(self, tmp_path: Path) -> None:
        db = tmp_path / "phys.sqlite"
        c_phys = _contract(
            cid="NSE:NFO:RELIANCE:OPT:20250327:PE:2800:V1",
            underlying="RELIANCE",
            option_type=OptionType.PUT,
            strike="2800",
            exp=date(2025, 3, 27),
            multiplier="250",
            settlement_type=SettlementType.PHYSICAL,
        )
        t_open = _utc(2025, 3, 20, 4, 0)
        t_exp = _utc(2025, 3, 27, 9, 45)
        store = SQLiteHistoricalStore(db)
        store.save_instrument_versions((c_phys.instrument,))
        store.save_option_contracts((c_phys,))
        store.save_option_quotes(
            (_quote(cid=c_phys.canonical_contract_id, obs_ts=t_exp, bid="98.00", ask="102.00"),)
        )

        # Mode 1: PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT
        acc1 = FourLedgerAccountant(
            account_id="acct_p1",
            initial_capital=Decimal("1000000"),
            base_currency="INR",
            opened_at_utc=t_open,
        )
        acc1.ingest_execution_report(
            report=_make_exec_report(
                order_id="op1",
                fill_id="fp1",
                cid=c_phys.canonical_contract_id,
                side=OrderSide.BUY,
                qty="1",
                price="50",
                fee="0",
                ts=t_open,
                multiplier="250",
            ),
            contract=c_phys,
        )
        rec1 = acc1.settle_contract_expiry(
            canonical_instrument_id=c_phys.canonical_contract_id,
            settle_utc=t_exp,
            settlement_spot_price=Decimal("2700"),
            physical_mode=PhysicalExpirySettlementMode.PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT,
            physical_delivery_fee_rate=Decimal("0.001"),
        )
        assert rec1.outcome_kind == SettlementOutcomeKind.PHYSICAL_DELIVERY_T1_LIQUIDATED
        assert rec1.gross_settlement_cash_flow == Decimal("25000")
        # 2700 * 250 * 1 * 0.001 = 675.00
        assert rec1.settlement_fee_and_tax == Decimal("675.00")
        assert reconcile_four_ledgers(acc1, strict=True).is_reconciled is True

        # Mode 2: AUTO_SQUARE_OFF_PRE_EXPIRY
        acc2 = FourLedgerAccountant(
            account_id="acct_p2",
            initial_capital=Decimal("1000000"),
            base_currency="INR",
            opened_at_utc=t_open,
        )
        acc2.ingest_execution_report(
            report=_make_exec_report(
                order_id="op2",
                fill_id="fp2",
                cid=c_phys.canonical_contract_id,
                side=OrderSide.BUY,
                qty="1",
                price="50",
                fee="0",
                ts=t_open,
                multiplier="250",
            ),
            contract=c_phys,
        )
        clock = SimulationClock(t_exp)
        view = CausalDataView(store, clock)
        sim2 = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                latency=LatencyModelConfig(),
                slippage=SlippageAndImpactConfig(),
            )
        )
        rec2 = acc2.settle_contract_expiry(
            canonical_instrument_id=c_phys.canonical_contract_id,
            settle_utc=t_exp,
            settlement_spot_price=Decimal("2700"),
            physical_mode=PhysicalExpirySettlementMode.AUTO_SQUARE_OFF_PRE_EXPIRY,
            execution_simulator=sim2,
            causal_view=view,
            square_off_fee_schedule=_fee_schedule(),
        )
        assert rec2.outcome_kind == SettlementOutcomeKind.AUTO_SQUARED_OFF_PRE_EXPIRY
        assert reconcile_four_ledgers(acc2, strict=True).is_reconciled is True
        store.close()


class TestPersistenceReplayPortfolioAndReconciliationCorruption:
    """Verify JSONL/gzip persistence, tamper checks, replay, Portfolio projection & traps."""

    @pytest.mark.parametrize("filename", ["acct_journal.jsonl", "acct_journal.jsonl.gz"])
    def test_end_to_end_replay_journal_and_phase9_portfolio(
        self, tmp_path: Path, filename: str
    ) -> None:
        contract = _contract()
        t0 = _utc(2025, 3, 10, 4, 0)
        sched = _margin_schedule()

        store = SQLiteHistoricalStore(tmp_path / "replay_src.sqlite")
        store.save_instrument_versions((contract.instrument,))
        store.save_option_contracts((contract,))

        coordinator = ReplayCoordinator(
            store,
            ReplayConfig(
                run_id="r106",
                start_utc=t0,
                end_utc=_utc(2025, 3, 10, 4, 30),
            ),
        )
        acc = FourLedgerAccountant(
            account_id="acct_persist",
            initial_capital=Decimal("500000.00"),
            base_currency="INR",
            opened_at_utc=t0,
            default_margin_schedule=sched,
        )

        def on_fill(ev: SimulationEvent, _view: CausalDataView) -> None:
            rep = _make_exec_report(
                order_id="oj1",
                fill_id="fj1abcde",
                side=OrderSide.BUY,
                qty="2",
                price="100",
                fee="25",
                ts=ev.event_timestamp_utc,
            )
            acc.ingest_execution_report(
                report=rep,
                contract=contract,
                underlying_spots={"NIFTY": Decimal("22000")},
            )

        ev_fill = SimulationEvent(
            event_id="ev_fill_1",
            event_kind=BacktestEventKind.ORDER_FILL,
            event_timestamp_utc=_utc(2025, 3, 10, 4, 5),
            available_at_utc=_utc(2025, 3, 10, 4, 5),
            sequence_id=1,
        )
        coordinator.run((ev_fill,), handler=on_fill)
        store.close()

        acc.deposit_or_withdraw_cash(
            event_id="dep_1",
            cash_delta=Decimal("50000"),
            timestamp_utc=_utc(2025, 3, 10, 4, 10),
            description="Top up capital",
        )
        acc.mark_to_market(
            as_of_utc=_utc(2025, 3, 10, 4, 15),
            explicit_marks={
                contract.canonical_contract_id: PositionMarkRecord(
                    canonical_instrument_id=contract.canonical_contract_id,
                    mark_price=Decimal("125"),
                    mark_basis=MarkPriceBasis.OBSERVED_MID,
                    mark_freshness=MarkFreshnessStatus.CURRENT,
                    mark_timestamp_utc=_utc(2025, 3, 10, 4, 15),
                    available_at_utc=_utc(2025, 3, 10, 4, 15),
                    source_label="mtm_125",
                )
            },
            underlying_spots={"NIFTY": Decimal("22000")},
        )
        orig_snap = acc.snapshot()

        # Persist to journal & test idempotent partial append (crash-recovery simulation)
        jpath = tmp_path / filename
        journal = AccountingEventJournal(jpath, base_dir=tmp_path)
        half = len(acc.journal_events) // 2
        assert journal.append_events(acc.journal_events[:half]) == half
        # Overlap duplicate events idempotently + remainder
        assert journal.append_events(acc.journal_events, idempotent=True) == (
            len(acc.journal_events) - half
        )

        recovered = replay_journal_file(jpath, base_dir=tmp_path)
        rec_snap = recovered.snapshot()
        assert rec_snap.snapshot_sha256 == orig_snap.snapshot_sha256
        assert recovered.equity_curve == acc.equity_curve
        assert reconcile_four_ledgers(recovered, strict=True).is_reconciled is True

        # Project into Phase 9 Portfolio & verify valuation agrees without double counting cash
        ts_val = _utc(2025, 3, 10, 4, 15)
        nifty_asset = UnderlyingAsset(
            asset_id="NIFTY",
            symbol="NIFTY",
            display_name="NIFTY 50",
            category=AssetCategory.INDEX,
            currency="INR",
        )
        portfolio = recovered.to_core_portfolio(
            portfolio_id="pf_106",
            name="Backtest Account",
            assets=(nifty_asset,),
        )
        pmkt = PortfolioMarketSnapshot(
            valuation_timestamp=ts_val,
            asset_inputs=(
                PortfolioAssetMarketInput(
                    asset_id="NIFTY",
                    spot_price=Decimal("22000"),
                ),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id=contract.canonical_contract_id,
                    time_to_expiration=Decimal("0.046"),
                    risk_free_rate=Decimal("0.065"),
                    volatility=Decimal("0.18"),
                ),
            ),
            option_market_quotes=(
                MarketQuote(
                    instrument_id=contract.canonical_contract_id,
                    bid=Decimal("125"),
                    ask=Decimal("125"),
                    last_price=Decimal("125"),
                    quote_timestamp=ts_val,
                    source="nse_feed_l1",
                    currency="INR",
                ),
            ),
            use_observed_option_quotes=True,
        )
        pval = value_portfolio(portfolio, pmkt)
        assert pval.valuation.total_equity_base == recovered.total_equity

    def test_journal_corruption_tamper_and_traversal_rejection(self, tmp_path: Path) -> None:
        with pytest.raises(AccountingPersistenceError):
            AccountingEventJournal(tmp_path / ".." / "escape.jsonl", base_dir=tmp_path)
        with pytest.raises(AccountingPersistenceError):
            AccountingEventJournal(tmp_path / "bad.txt", base_dir=tmp_path)

        acc = FourLedgerAccountant(
            account_id="acct_tamper",
            initial_capital=Decimal("100000"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 3, 10, 4, 0),
        )
        jpath = tmp_path / "tamper.jsonl"
        j = AccountingEventJournal(jpath, base_dir=tmp_path)
        j.write_events(acc.journal_events)

        raw = json.loads(jpath.read_text(encoding="utf-8").strip())
        raw["event"]["payload"]["initial_capital"] = "999999999"
        jpath.write_text(json.dumps(raw) + "\n", encoding="utf-8")
        with pytest.raises(AccountingPersistenceError, match="SHA-256 tamper"):
            j.load_events(verify_hashes=True)

        jpath.write_text("{corrupt json\n", encoding="utf-8")
        with pytest.raises(AccountingPersistenceError, match="Malformed JSON"):
            j.load_events()

        with pytest.raises(AccountingPersistenceError, match="empty"):
            replay_accounting_events(())

    def test_reconciler_detects_tampered_ledger_discrepancy(self) -> None:
        contract = _contract()
        acc = FourLedgerAccountant(
            account_id="acct_rec_bad",
            initial_capital=Decimal("100000"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 3, 10, 4, 0),
        )
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="obad",
                fill_id="fbad",
                side=OrderSide.BUY,
                qty="1",
                price="100",
                fee="10",
                ts=_utc(2025, 3, 10, 4, 5),
            ),
            contract=contract,
        )
        # Inject an unlinked cash balance shift directly to simulate accounting drift bug
        acc.cash_margin_ledger._cash_balance += Decimal("500")
        with pytest.raises(ReconciliationMismatchError):
            reconcile_four_ledgers(acc, strict=True)
        rep = reconcile_four_ledgers(acc, strict=False)
        assert rep.is_reconciled is False
        assert any(f.pair_kind == ReconciliationPairKind.POSITION_TO_CASH for f in rep.findings)


class TestAudit1AndAudit2AccountingOracles:
    """Audit 1 remediation regressions and Audit 2 independent mathematical oracles."""

    def test_audit1_subpaise_clamping_spread_dedup_partial_square_off_and_cash_guards(
        self, tmp_path: Path
    ) -> None:
        # 1. Sub-paise 3-decimal fee reversal & partial close clamping prevents negative fee
        matcher = FIFOLotMatcher()
        t0 = _utc(2025, 3, 10, 4, 0)
        matcher.process_fill(
            fill_id="sub_1",
            canonical_instrument_id="C_SUB",
            underlying_id="NIFTY",
            side=OrderSide.BUY,
            quantity=Decimal("1000"),
            price=Decimal("100"),
            contract_multiplier=Decimal("50"),
            fee_amount=Decimal("0.006"),
            currency="INR",
            timestamp_utc=t0,
        )
        res = matcher.process_fill(
            fill_id="sub_2",
            canonical_instrument_id="C_SUB",
            underlying_id="NIFTY",
            side=OrderSide.SELL,
            quantity=Decimal("999"),
            price=Decimal("105"),
            contract_multiplier=Decimal("50"),
            fee_amount=Decimal("0.006"),
            currency="INR",
            timestamp_utc=_utc(2025, 3, 10, 4, 5),
        )
        assert len(res) == 1
        assert matcher.all_open_lots()[0].remaining_entry_fee_allocated >= Decimal("0")

        matcher_rev = FIFOLotMatcher()
        matcher_rev.process_fill(
            fill_id="sr_1",
            canonical_instrument_id="C_SUB_R",
            underlying_id="NIFTY",
            side=OrderSide.BUY,
            quantity=Decimal("999"),
            price=Decimal("100"),
            contract_multiplier=Decimal("50"),
            fee_amount=Decimal("0"),
            currency="INR",
            timestamp_utc=t0,
        )
        rev_out = matcher_rev.process_fill(
            fill_id="sr_2",
            canonical_instrument_id="C_SUB_R",
            underlying_id="NIFTY",
            side=OrderSide.SELL,
            quantity=Decimal("1000"),
            price=Decimal("105"),
            contract_multiplier=Decimal("50"),
            fee_amount=Decimal("0.006"),
            currency="INR",
            timestamp_utc=_utc(2025, 3, 10, 4, 5),
        )
        assert all(t.open_fee_allocated >= Decimal("0") for t in rev_out)
        assert sum(
            (
                t.close_fee_allocated if t.trade_kind == TradeKind.CLOSE else t.open_fee_allocated
                for t in rev_out
            ),
            Decimal("0"),
        ) == Decimal("0.006")

        # 2. Duplicate instrument across multiple spread_groups & missing Phase 9 stress floor
        c1 = _contract(cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1")
        sched = _margin_schedule()
        acc = FourLedgerAccountant(
            account_id="acct_a1",
            initial_capital=Decimal("50000"),
            base_currency="INR",
            opened_at_utc=t0,
            default_margin_schedule=sched,
            allow_negative_cash=False,
        )
        # Withdrawal exceeding available_cash rejected
        with pytest.raises(InsufficientCashOrMarginError):
            acc.deposit_or_withdraw_cash(
                event_id="w_big",
                cash_delta=Decimal("-60000"),
                timestamp_utc=_utc(2025, 3, 10, 4, 1),
                description="Too large withdrawal",
            )
        # allow_negative_cash=False blocks unaffordable option purchase
        with pytest.raises(InsufficientCashOrMarginError):
            acc.ingest_execution_report(
                report=_make_exec_report(
                    order_id="obig",
                    fill_id="fbig",
                    side=OrderSide.BUY,
                    qty="20",
                    price="100",
                    fee="0",
                    ts=_utc(2025, 3, 10, 4, 2),
                ),
                contract=c1,
            )

        with pytest.raises(AccountingValidationError, match="multiple spread_groups"):
            compute_margin_requirement(
                schedule=sched,
                positions=(),
                underlying_spots={},
                cash_balance=Decimal("50000"),
                equity=Decimal("50000"),
                as_of_utc=t0,
                spread_groups=[
                    ((c1.canonical_contract_id,), Decimal("1000")),
                    ((c1.canonical_contract_id,), Decimal("1000")),
                ],
            )

        stress_sched = _margin_schedule(schedule_id="STRESS_ONLY").model_copy(
            update={"model_kind": MarginModelKind.PHASE9_STRESS_SCENARIO_MARGIN}
        )
        with pytest.raises(AccountingValidationError, match="requires explicit phase9"):
            compute_margin_requirement(
                schedule=stress_sched,
                positions=(),
                underlying_spots={},
                cash_balance=Decimal("50000"),
                equity=Decimal("50000"),
                as_of_utc=t0,
                phase9_stress_worst_loss=None,
            )

        # 3. Partial AUTO_SQUARE_OFF_PRE_EXPIRY leaves remaining quantity unsettled cleanly
        c_phys = _contract(
            cid="NSE:NFO:TCS:OPT:20250327:CE:3900:V1",
            underlying="TCS",
            strike="3900",
            exp=date(2025, 3, 27),
            multiplier="175",
            settlement_type=SettlementType.PHYSICAL,
        )
        db = tmp_path / "partial_sq.sqlite"
        store = SQLiteHistoricalStore(db)
        t_exp = _utc(2025, 3, 27, 9, 45)
        store.save_instrument_versions((c_phys.instrument,))
        store.save_option_contracts((c_phys,))
        store.save_option_quotes(
            (
                HistoricalOptionQuote(
                    canonical_instrument_id=c_phys.canonical_contract_id,
                    currency="INR",
                    bid=Decimal("90.00"),
                    ask=Decimal("95.00"),
                    bid_size=Decimal("1"),
                    ask_size=Decimal("1"),
                    last_price=Decimal("92.00"),
                    volume=Decimal("10"),
                    quote_timestamp_utc=t_exp,
                    observation_timestamp_utc=t_exp,
                    available_at_utc=t_exp,
                    session_status=TradingSessionStatus.REGULAR,
                    quality_status=DataQualityStatus.VALID,
                    provenance=_prov(),
                ),
            )
        )
        acc_p = FourLedgerAccountant(
            account_id="acct_part_sq",
            initial_capital=Decimal("500000"),
            base_currency="INR",
            opened_at_utc=t0,
        )
        acc_p.ingest_execution_report(
            report=_make_exec_report(
                order_id="opsq1",
                fill_id="fpsq1",
                cid=c_phys.canonical_contract_id,
                side=OrderSide.BUY,
                qty="3",
                price="50",
                fee="0",
                ts=t0,
                multiplier="175",
            ),
            contract=c_phys,
        )
        sim_sq = HistoricalExecutionSimulator(
            policy=ExecutionPolicyConfig(
                latency=LatencyModelConfig(),
                slippage=SlippageAndImpactConfig(),
            )
        )
        rec_part = acc_p.settle_contract_expiry(
            canonical_instrument_id=c_phys.canonical_contract_id,
            settle_utc=t_exp,
            settlement_spot_price=Decimal("4000"),
            physical_mode=PhysicalExpirySettlementMode.AUTO_SQUARE_OFF_PRE_EXPIRY,
            execution_simulator=sim_sq,
            causal_view=CausalDataView(store, SimulationClock(t_exp)),
            square_off_fee_schedule=_fee_schedule(),
        )
        assert rec_part.outcome_kind == SettlementOutcomeKind.UNSETTLED_MISSING_PRICE
        pos_rem = acc_p.position_ledger.get_position(c_phys.canonical_contract_id)
        assert pos_rem is not None
        assert pos_rem.net_quantity == Decimal("2")
        # Now remaining 2 contracts settle via T+1 auction cleanly!
        rec_t1 = acc_p.settle_contract_expiry(
            canonical_instrument_id=c_phys.canonical_contract_id,
            settle_utc=_utc(2025, 3, 27, 10, 5),
            settlement_spot_price=Decimal("4000"),
            physical_mode=PhysicalExpirySettlementMode.PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT,
        )
        assert rec_t1.outcome_kind == SettlementOutcomeKind.PHYSICAL_DELIVERY_T1_LIQUIDATED
        assert rec_t1.settled_quantity == Decimal("2")
        assert reconcile_four_ledgers(acc_p, strict=True).is_reconciled is True

        # 4. OHLCV estimated mark fallback + financing interest accrual + journal replay
        c_bar = _contract(cid="NSE:NFO:INFY:OPT:20250327:PE:1600:V1", underlying="INFY")
        t_bar = _utc(2025, 3, 12, 5, 0)
        store.save_instrument_versions((c_bar.instrument,))
        store.save_option_contracts((c_bar,))
        store.save_price_bars(
            (
                HistoricalPriceBar(
                    canonical_instrument_id=c_bar.canonical_contract_id,
                    interval=BarInterval.ONE_MINUTE,
                    currency="INR",
                    open=Decimal("40"),
                    high=Decimal("46"),
                    low=Decimal("39"),
                    close=Decimal("44"),
                    volume=Decimal("100"),
                    observation_timestamp_utc=t_bar,
                    available_at_utc=t_bar,
                    provenance=_prov(),
                ),
            )
        )
        sched_fin = _margin_schedule(pos_rate="0.0365", debit_rate="0.10")
        acc_bar = FourLedgerAccountant(
            account_id="acct_bar",
            initial_capital=Decimal("100000"),
            base_currency="INR",
            opened_at_utc=t0,
            valuation_policy=ValuationPolicyConfig(
                allow_last_observed_stale_carry=False,
                allow_ohlcv_estimated_mark=True,
                missing_mark_policy=MissingMarkPolicy.CARRY_STALE_FLAGGED,
            ),
            default_margin_schedule=sched_fin,
        )
        acc_bar.ingest_execution_report(
            report=_make_exec_report(
                order_id="obar1",
                fill_id="fbar1",
                cid=c_bar.canonical_contract_id,
                side=OrderSide.BUY,
                qty="1",
                price="40",
                fee="0",
                ts=t0,
            ),
            contract=c_bar,
        )
        # Positive cash = 98,000; 1 day @ 3.65% / 365 = +9.80
        fund_e = acc_bar.accrue_financing(
            event_id="fin_1",
            days=Decimal("1"),
            timestamp_utc=t_bar,
            margin_schedule=sched_fin,
        )
        assert fund_e is not None
        assert fund_e.cash_delta == Decimal("9.80")
        pt_bar = acc_bar.mark_to_market(
            as_of_utc=t_bar, causal_view=CausalDataView(store, SimulationClock(t_bar))
        )
        assert pt_bar.options_market_value == Decimal("2200")
        assert reconcile_four_ledgers(acc_bar, strict=True).is_reconciled is True

        # Replay journal preserves exact financing and OHLCV MTM snapshot!
        replayed = replay_accounting_events(acc_bar.journal_events)
        assert replayed.snapshot().snapshot_sha256 == acc_bar.snapshot().snapshot_sha256
        store.close()

    def test_audit2_independent_short_multilot_oracle_and_all_reconciler_traps(
        self,
    ) -> None:
        # Independent Short Multi-Lot FIFO + OTM Expiry Worthless Hand Oracle:
        # Start Cash = 500,000; mult = 50
        # 1) Sell 4 @ 200, fee 40 => +40,000 - 40 => Cash = 539,960
        # 2) Sell 2 @ 180, fee 20 => +18,000 - 20 => Cash = 557,940
        # 3) Buy  5 @ 160, fee 50 => -40,000 - 50 => Cash = 517,890
        #    Closes Short 4 @ 200 (gross=(200-160)*50*4 = +8,000, open=40, close=40)
        #    Closes Short 1 @ 180 (gross=(180-160)*50*1 = +1,000, open=10, close=10)
        #    Remaining Open Short 1 @ 180 (open_fee = 10)
        # 4) Expire OTM at spot 21500 (strike 22000 CALL -> intrinsic 0)
        #    Gross realized on remaining 1 = (180 - 0) * 50 * 1 = +9,000, open=10, close=0
        # Final Realized Gross = 8000 + 1000 + 9000 = 18,000
        # Final Realized Fees = 40+40 + 10+10 + 10 = 110
        # Final Net Realized = 17,890; Final Equity == Final Cash == 517,890
        con = _contract(strike="22000", exp=date(2025, 3, 27))
        acc = FourLedgerAccountant(
            account_id="acct_a2",
            initial_capital=Decimal("500000"),
            base_currency="INR",
            opened_at_utc=_utc(2025, 3, 10, 4, 0),
        )
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="a2_1",
                fill_id="fa2_1",
                side=OrderSide.SELL,
                qty="4",
                price="200",
                fee="40",
                ts=_utc(2025, 3, 10, 4, 5),
            ),
            contract=con,
        )
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="a2_2",
                fill_id="fa2_2",
                side=OrderSide.SELL,
                qty="2",
                price="180",
                fee="20",
                ts=_utc(2025, 3, 10, 4, 10),
            ),
            contract=con,
        )
        acc.ingest_execution_report(
            report=_make_exec_report(
                order_id="a2_3",
                fill_id="fa2_3",
                side=OrderSide.BUY,
                qty="5",
                price="160",
                fee="50",
                ts=_utc(2025, 3, 10, 4, 20),
            ),
            contract=con,
        )
        rec_exp = acc.settle_contract_expiry(
            canonical_instrument_id=con.canonical_contract_id,
            settle_utc=_utc(2025, 3, 27, 10, 0),
            settlement_spot_price=Decimal("21500"),
        )
        assert rec_exp.outcome_kind == SettlementOutcomeKind.EXPIRED_WORTHLESS
        assert acc.cash_margin_ledger.cash_balance == Decimal("517890")
        assert acc.total_equity == Decimal("517890")
        assert acc.trade_ledger.total_realized_gross_pnl == Decimal("18000")
        assert acc.trade_ledger.total_realized_fees == Decimal("110")
        assert acc.trade_ledger.total_realized_net_pnl == Decimal("17890")
        assert reconcile_four_ledgers(acc, strict=True).is_reconciled is True

        # Verify CashToFee trap catches fee mismatch independently
        acc.cash_margin_ledger._cash_entries.append(
            acc.cash_margin_ledger.cash_entries[-1].model_copy(
                update={
                    "cash_entry_id": "bogus_fee",
                    "entry_sequence": len(acc.cash_margin_ledger.cash_entries),
                    "kind": CashEntryKind.TRANSACTION_FEE_AND_TAX,
                    "cash_delta": Decimal("-5"),
                }
            )
        )
        rep = reconcile_four_ledgers(acc, strict=False)
        pairs = {f.pair_kind for f in rep.findings}
        assert ReconciliationPairKind.CASH_TO_FEE in pairs

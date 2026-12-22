"""Four independent ledgers and coordinated FourLedgerAccountant state machine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal

from backtesting.accounting._common import (
    MAX_ACCOUNTING_POSITIONS,
    MAX_LEDGER_RECORDS,
    compute_accounting_sha256,
    isolated_accounting_decimal_context,
    quantize_paise,
    validate_accounting_bool,
    validate_accounting_currency,
    validate_accounting_decimal,
    validate_accounting_id,
    validate_accounting_non_negative_decimal,
    validate_accounting_utc,
)
from backtesting.accounting.enums import (
    AccountingEventKind,
    CashEntryKind,
    LotMatchingMethod,
    MarginBreachPolicy,
    MarginBreachState,
    MarkFreshnessStatus,
    MarkPriceBasis,
    MissingMarkPolicy,
    OverClosePolicy,
    PhysicalExpirySettlementMode,
    SettlementOutcomeKind,
    TradeKind,
)
from backtesting.accounting.exceptions import (
    AccountingInvariantError,
    AccountingResourceLimitError,
    AccountingValidationError,
    InsufficientCashOrMarginError,
    SettlementError,
)
from backtesting.accounting.lots import FIFOLotMatcher
from backtesting.accounting.margin import (
    VersionedMarginScheduleRegistry,
    classify_account_risk_state,
    compute_margin_requirement,
)
from backtesting.accounting.models import (
    AccountingJournalEvent,
    AccountingSnapshot,
    AccountRiskSnapshot,
    CashLedgerEntry,
    CollateralMovementEntry,
    EquityCurvePoint,
    ExpirySettlementRecord,
    MarginRequirementSnapshot,
    MarginScheduleConfig,
    OpenTradeLot,
    OrderFillLedgerEntry,
    PositionMarkRecord,
    PositionSnapshot,
    TradeLedgerEntry,
)
from backtesting.accounting.settlement import process_contract_expiry_settlement
from backtesting.accounting.valuation import (
    TheoreticalMarkInputs,
    ValuationPolicyConfig,
    evaluate_position_mark,
)
from backtesting.events.causal_view import CausalDataView
from backtesting.execution.enums import OrderSide, OrderStatus, OrderType, TimeInForce
from backtesting.execution.fees import VersionedFeeSchedule
from backtesting.execution.models import ExecutionReport, OrderRequest
from backtesting.execution.simulator import HistoricalExecutionSimulator
from core.enums import AssetCategory, PortfolioPositionStatus, PositionDirection, SettlementType
from core.models.asset import UnderlyingAsset
from core.models.portfolio import (
    Portfolio,
    PortfolioCashBalance,
    PortfolioPosition,
)
from core.models.position import OptionPosition
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract

__all__ = [
    "CashMarginLedger",
    "FourLedgerAccountant",
    "OrderFillLedger",
    "PositionLedger",
    "TradeLedger",
]

_ZERO = Decimal("0")


class OrderFillLedger:
    """Append-only Ledger #1 recording order statuses, fills, fees, and report provenance."""

    def __init__(self) -> None:
        self._entries: list[OrderFillLedgerEntry] = []
        self._seen_fill_ids: dict[str, OrderFillLedgerEntry] = {}
        self._filled_qty_by_order: dict[str, Decimal] = {}
        self._requested_qty_by_order: dict[str, Decimal] = {}

    @property
    def entries(self) -> tuple[OrderFillLedgerEntry, ...]:
        """Return immutable ordered tuple of all order/fill ledger entries."""
        return tuple(self._entries)

    @property
    def seen_fill_ids(self) -> frozenset[str]:
        """Return set of fill IDs processed exactly once."""
        return frozenset(self._seen_fill_ids.keys())

    def record_execution_report(
        self,
        report: ExecutionReport,
        *,
        idempotent: bool = False,
    ) -> tuple[OrderFillLedgerEntry, ...]:
        """Record order & fill outcomes from a Phase 10.5 `ExecutionReport`."""
        if not isinstance(report, ExecutionReport):
            raise AccountingValidationError("report must be ExecutionReport.")
        if len(self._entries) + len(report.fills) + 1 > MAX_LEDGER_RECORDS:
            raise AccountingResourceLimitError("OrderFillLedger exceeds MAX_LEDGER_RECORDS.")

        state = report.order_state
        order = state.order
        oid = order.order_id

        prior_req = self._requested_qty_by_order.get(oid)
        if prior_req is not None and prior_req != order.quantity:
            raise AccountingInvariantError(
                f"Order '{oid}' changed requested_quantity ({prior_req} -> {order.quantity})."
            )

        new_entries: list[OrderFillLedgerEntry] = []
        if not report.fills:
            sha = report.report_sha256 or "unhashed_order"
            if idempotent and any(
                e.order_id == oid
                and e.fill_id is None
                and e.order_status == state.status
                and e.report_sha256 == sha
                for e in self._entries
            ):
                return ()
            entry_id = f"ofl_{oid}_{len(self._entries)}"
            if state.terminal_at_utc is not None:
                ev_ts = state.terminal_at_utc
            elif state.transitions:
                ev_ts = state.transitions[-1].timestamp_utc
            else:
                ev_ts = order.decision_timestamp_utc
            entry = OrderFillLedgerEntry(
                entry_id=entry_id,
                order_id=oid,
                fill_id=None,
                canonical_instrument_id=order.canonical_instrument_id,
                order_status=state.status,
                side=order.side,
                requested_quantity=order.quantity,
                filled_quantity=_ZERO,
                remaining_quantity=state.remaining_quantity,
                fill_price=None,
                contract_multiplier=None,
                gross_notional_value=_ZERO,
                total_fees=_ZERO,
                net_cash_impact=_ZERO,
                currency=order.currency,
                fee_schedule_id=None,
                report_sha256=sha,
                event_timestamp_utc=ev_ts,
                provenance_flags=state.provenance_flags,
            )
            self._requested_qty_by_order[oid] = order.quantity
            self._entries.append(entry)
            return ()

        for idx, fill in enumerate(report.fills):
            existing_fill = self._seen_fill_ids.get(fill.fill_id)
            if existing_fill is not None:
                if idempotent and (
                    existing_fill.order_id == fill.order_id
                    and existing_fill.filled_quantity == fill.filled_quantity
                    and existing_fill.fill_price == fill.fill_price
                    and existing_fill.total_fees == fill.fee_breakdown.total_charges
                ):
                    continue
                raise AccountingInvariantError(
                    f"Duplicate fill_id '{fill.fill_id}' rejected by OrderFillLedger."
                )

            with isolated_accounting_decimal_context():
                prior_filled = self._filled_qty_by_order.get(oid, _ZERO)
                next_filled = prior_filled + fill.filled_quantity
                if next_filled > order.quantity:
                    raise AccountingInvariantError(
                        f"Overfill rejected for order '{oid}': "
                        f"cumulative ({next_filled}) > requested ({order.quantity})."
                    )
                rem_after = order.quantity - next_filled

            status_at_fill = (
                OrderStatus.FILLED if rem_after == _ZERO else OrderStatus.PARTIALLY_FILLED
            )
            entry = OrderFillLedgerEntry(
                entry_id=f"ofl_{fill.fill_id}",
                order_id=oid,
                fill_id=fill.fill_id,
                canonical_instrument_id=fill.canonical_instrument_id,
                order_status=status_at_fill,
                side=fill.side,
                requested_quantity=order.quantity,
                filled_quantity=fill.filled_quantity,
                remaining_quantity=rem_after,
                fill_price=fill.fill_price,
                contract_multiplier=fill.contract_multiplier,
                gross_notional_value=fill.gross_notional_value,
                total_fees=fill.fee_breakdown.total_charges,
                net_cash_impact=fill.net_cash_impact,
                currency=fill.currency,
                fee_schedule_id=fill.fee_breakdown.schedule_id,
                report_sha256=report.report_sha256 or f"fill_{idx}",
                event_timestamp_utc=fill.executed_at_utc,
                provenance_flags=fill.provenance_flags,
            )
            self._requested_qty_by_order[oid] = order.quantity
            self._filled_qty_by_order[oid] = next_filled
            self._seen_fill_ids[fill.fill_id] = entry
            self._entries.append(entry)
            new_entries.append(entry)

        return tuple(new_entries)


class TradeLedger:
    """Append-only Ledger #2 backed by deterministic FIFO/specific-lot matching."""

    def __init__(
        self,
        *,
        matching_method: LotMatchingMethod = LotMatchingMethod.FIFO,
        over_close_policy: OverClosePolicy = OverClosePolicy.SPLIT_INTO_REVERSAL,
    ) -> None:
        self._matcher = FIFOLotMatcher(
            matching_method=matching_method, over_close_policy=over_close_policy
        )
        self._trades: list[TradeLedgerEntry] = []

    @property
    def matcher(self) -> FIFOLotMatcher:
        """Return underlying lot matcher (read-only access to open/closed lots)."""
        return self._matcher

    @property
    def entries(self) -> tuple[TradeLedgerEntry, ...]:
        """Return all immutable Trade Ledger entries."""
        return tuple(self._trades)

    @property
    def open_lots(self) -> tuple[OpenTradeLot, ...]:
        """Return active remaining trade lots in deterministic order."""
        return self._matcher.all_open_lots()

    @property
    def total_realized_gross_pnl(self) -> Decimal:
        """Cumulative realized gross P&L across all closing/settlement trades."""
        with isolated_accounting_decimal_context():
            return sum(
                (
                    t.gross_realized_pnl
                    for t in self._trades
                    if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
                ),
                _ZERO,
            )

    @property
    def total_realized_fees(self) -> Decimal:
        """Cumulative entry + exit fees allocated to realized trades."""
        with isolated_accounting_decimal_context():
            return sum(
                (
                    t.open_fee_allocated + t.close_fee_allocated
                    for t in self._trades
                    if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
                ),
                _ZERO,
            )

    @property
    def total_realized_net_pnl(self) -> Decimal:
        """Cumulative net realized P&L after allocated entry/exit fees."""
        with isolated_accounting_decimal_context():
            return sum(
                (
                    t.net_realized_pnl
                    for t in self._trades
                    if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
                ),
                _ZERO,
            )

    def apply_execution_fill(
        self,
        *,
        fill_id: str,
        canonical_instrument_id: str,
        underlying_id: str,
        side: OrderSide,
        quantity: Decimal,
        price: Decimal,
        contract_multiplier: Decimal,
        fee_amount: Decimal,
        currency: str,
        timestamp_utc: datetime,
        fee_schedule_id: str | None = None,
        provenance: str = "execution_fill",
        specific_lot_ids: Sequence[str] | None = None,
    ) -> tuple[TradeLedgerEntry, ...]:
        """Apply fill to FIFO matcher and append resulting trade entries."""
        if len(self._trades) >= MAX_LEDGER_RECORDS:
            raise AccountingResourceLimitError("TradeLedger exceeds MAX_LEDGER_RECORDS.")
        created = self._matcher.process_fill(
            fill_id=fill_id,
            canonical_instrument_id=canonical_instrument_id,
            underlying_id=underlying_id,
            side=side,
            quantity=quantity,
            price=price,
            contract_multiplier=contract_multiplier,
            fee_amount=fee_amount,
            currency=currency,
            timestamp_utc=timestamp_utc,
            fee_schedule_id=fee_schedule_id,
            provenance=provenance,
            is_expiry_settlement=False,
            specific_lot_ids=specific_lot_ids,
        )
        self._trades.extend(created)
        return created

    def record_settlement_trades(self, trades: Sequence[TradeLedgerEntry]) -> None:
        """Append pre-generated expiry settlement trades emitted by settlement engine."""
        if len(self._trades) + len(trades) > MAX_LEDGER_RECORDS:
            raise AccountingResourceLimitError("TradeLedger exceeds MAX_LEDGER_RECORDS.")
        self._trades.extend(trades)


class PositionLedger:
    """Ledger #3 tracking contract holdings, open-lot cost bases, and MTM valuation."""

    def __init__(self) -> None:
        self._contracts: dict[str, HistoricalOptionContract] = {}
        self._positions: dict[str, PositionSnapshot] = {}
        self._marks: dict[str, PositionMarkRecord] = {}
        self._settled_contracts: dict[str, ExpirySettlementRecord] = {}

    def register_contract(self, contract: HistoricalOptionContract) -> None:
        """Register immutable historical contract specification for an instrument."""
        if not isinstance(contract, HistoricalOptionContract):
            raise AccountingValidationError("contract must be HistoricalOptionContract.")
        cid = contract.canonical_contract_id
        existing = self._contracts.get(cid)
        if existing is not None and (
            existing.contract_multiplier != contract.contract_multiplier
            or existing.currency != contract.currency
            or existing.strike_price != contract.strike_price
            or existing.expiration_date != contract.expiration_date
        ):
            raise AccountingInvariantError(
                f"Conflicting contract specification registered for '{cid}'."
            )
        if existing is None and len(self._contracts) >= MAX_ACCOUNTING_POSITIONS:
            raise AccountingResourceLimitError(
                f"Registered positions exceeds MAX_ACCOUNTING_POSITIONS "
                f"({MAX_ACCOUNTING_POSITIONS})."
            )
        self._contracts[cid] = contract

    def get_contract(self, canonical_instrument_id: str) -> HistoricalOptionContract | None:
        """Return registered historical contract metadata, if registered."""
        return self._contracts.get(canonical_instrument_id)

    def get_position(self, canonical_instrument_id: str) -> PositionSnapshot | None:
        """Return current PositionSnapshot for `canonical_instrument_id`."""
        return self._positions.get(canonical_instrument_id)

    @property
    def all_positions(self) -> tuple[PositionSnapshot, ...]:
        """Return all positions sorted deterministically by canonical instrument ID."""
        return tuple(self._positions[k] for k in sorted(self._positions))

    @property
    def open_positions(self) -> tuple[PositionSnapshot, ...]:
        """Return active non-flat positions sorted deterministically."""
        return tuple(
            self._positions[k]
            for k in sorted(self._positions)
            if self._positions[k].net_quantity != _ZERO
        )

    @property
    def total_market_value(self) -> Decimal:
        """Sum of signed MTM market values across all open positions."""
        with isolated_accounting_decimal_context():
            return sum((p.market_value for p in self._positions.values()), _ZERO)

    @property
    def total_unrealized_gross_pnl(self) -> Decimal:
        """Sum of gross unrealized P&L across all open positions."""
        with isolated_accounting_decimal_context():
            return sum((p.unrealized_pnl for p in self._positions.values()), _ZERO)

    def is_contract_settled(self, canonical_instrument_id: str) -> bool:
        """Return True when contract already underwent terminal expiry settlement."""
        rec = self._settled_contracts.get(canonical_instrument_id)
        return rec is not None and rec.outcome_kind != SettlementOutcomeKind.UNSETTLED_MISSING_PRICE

    def get_settlement_record(self, canonical_instrument_id: str) -> ExpirySettlementRecord | None:
        """Return recorded ExpirySettlementRecord if present."""
        return self._settled_contracts.get(canonical_instrument_id)

    @property
    def settlement_records(self) -> tuple[ExpirySettlementRecord, ...]:
        """Return recorded ExpirySettlementRecord entries sorted by instrument ID."""
        return tuple(self._settled_contracts[k] for k in sorted(self._settled_contracts))

    def record_settlement(self, record: ExpirySettlementRecord) -> None:
        """Record idempotent settlement record for contract."""
        self._settled_contracts[record.canonical_instrument_id] = record

    def _compute_position_from_state(
        self,
        *,
        contract: HistoricalOptionContract,
        open_lots: Sequence[OpenTradeLot],
        trades_for_inst: Sequence[TradeLedgerEntry],
        mark: PositionMarkRecord | None,
        status_override: PortfolioPositionStatus | None = None,
    ) -> PositionSnapshot:
        cid = contract.canonical_contract_id
        with isolated_accounting_decimal_context():
            realized_gross = sum(
                (
                    t.gross_realized_pnl
                    for t in trades_for_inst
                    if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
                ),
                _ZERO,
            )
            realized_fees = sum(
                (
                    t.open_fee_allocated + t.close_fee_allocated
                    for t in trades_for_inst
                    if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
                ),
                _ZERO,
            )
            realized_net = realized_gross - realized_fees

            if not open_lots:
                closed_status = status_override or PortfolioPositionStatus.CLOSED
                if any(t.trade_kind == TradeKind.EXPIRY_SETTLEMENT for t in trades_for_inst):
                    settle_rec = self._settled_contracts.get(cid)
                    if settle_rec is not None:
                        if settle_rec.outcome_kind == SettlementOutcomeKind.CASH_SETTLED_EXERCISED:
                            closed_status = PortfolioPositionStatus.EXERCISED
                        elif settle_rec.outcome_kind == SettlementOutcomeKind.CASH_SETTLED_ASSIGNED:
                            closed_status = PortfolioPositionStatus.ASSIGNED
                        elif settle_rec.outcome_kind in {
                            SettlementOutcomeKind.EXPIRED_WORTHLESS,
                            SettlementOutcomeKind.PHYSICAL_DELIVERY_T1_LIQUIDATED,
                        }:
                            closed_status = PortfolioPositionStatus.EXPIRED
                return PositionSnapshot(
                    canonical_instrument_id=cid,
                    underlying_id=contract.underlying_instrument_id,
                    currency=contract.currency,
                    option_type=contract.option_type,
                    strike_price=contract.strike_price,
                    expiration_date=contract.expiration_date,
                    settlement_type=contract.settlement_type,
                    contract_multiplier=contract.contract_multiplier,
                    net_quantity=_ZERO,
                    long_quantity=_ZERO,
                    short_quantity=_ZERO,
                    average_entry_price=None,
                    open_lot_ids=(),
                    realized_gross_pnl=realized_gross,
                    realized_fees=realized_fees,
                    realized_net_pnl=realized_net,
                    unrealized_pnl=_ZERO,
                    mark_price=mark.mark_price if mark else None,
                    mark_basis=mark.mark_basis if mark else MarkPriceBasis.UNAVAILABLE,
                    mark_freshness=mark.mark_freshness if mark else MarkFreshnessStatus.MISSING,
                    mark_timestamp_utc=mark.mark_timestamp_utc if mark else None,
                    market_value=_ZERO,
                    status=closed_status,
                )

            side = open_lots[0].side_opened
            total_qty = sum((lot.remaining_quantity for lot in open_lots), _ZERO)
            weighted_px_sum = sum(
                (lot.entry_price * lot.remaining_quantity for lot in open_lots), _ZERO
            )
            avg_entry = weighted_px_sum / total_qty
            long_qty = total_qty if side == OrderSide.BUY else _ZERO
            short_qty = total_qty if side == OrderSide.SELL else _ZERO
            net_qty = long_qty - short_qty

            mark_px = mark.mark_price if mark is not None else None
            if mark_px is not None:
                mkt_val = net_qty * mark_px * contract.contract_multiplier
                if side == OrderSide.BUY:
                    unrel_gross = sum(
                        (
                            (mark_px - lot.entry_price)
                            * lot.contract_multiplier
                            * lot.remaining_quantity
                            for lot in open_lots
                        ),
                        _ZERO,
                    )
                else:
                    unrel_gross = sum(
                        (
                            (lot.entry_price - mark_px)
                            * lot.contract_multiplier
                            * lot.remaining_quantity
                            for lot in open_lots
                        ),
                        _ZERO,
                    )
            else:
                mkt_val = _ZERO
                unrel_gross = _ZERO

            resolved_status = status_override
            if resolved_status is None:
                if net_qty != _ZERO:
                    resolved_status = PortfolioPositionStatus.OPEN
                else:
                    settle_rec = self._settled_contracts.get(cid)
                    if settle_rec is not None:
                        if settle_rec.outcome_kind == SettlementOutcomeKind.CASH_SETTLED_EXERCISED:
                            resolved_status = PortfolioPositionStatus.EXERCISED
                        elif settle_rec.outcome_kind == SettlementOutcomeKind.CASH_SETTLED_ASSIGNED:
                            resolved_status = PortfolioPositionStatus.ASSIGNED
                        elif settle_rec.outcome_kind == SettlementOutcomeKind.EXPIRED_WORTHLESS:
                            resolved_status = PortfolioPositionStatus.EXPIRED
                        else:
                            resolved_status = PortfolioPositionStatus.CLOSED
                    else:
                        resolved_status = PortfolioPositionStatus.CLOSED

            return PositionSnapshot(
                canonical_instrument_id=cid,
                underlying_id=contract.underlying_instrument_id,
                currency=contract.currency,
                option_type=contract.option_type,
                strike_price=contract.strike_price,
                expiration_date=contract.expiration_date,
                settlement_type=contract.settlement_type,
                contract_multiplier=contract.contract_multiplier,
                net_quantity=net_qty,
                long_quantity=long_qty,
                short_quantity=short_qty,
                average_entry_price=avg_entry,
                open_lot_ids=tuple(lot.lot_id for lot in open_lots),
                realized_gross_pnl=realized_gross,
                realized_fees=realized_fees,
                realized_net_pnl=realized_net,
                unrealized_pnl=unrel_gross,
                mark_price=mark_px,
                mark_basis=mark.mark_basis if mark else MarkPriceBasis.UNAVAILABLE,
                mark_freshness=mark.mark_freshness if mark else MarkFreshnessStatus.MISSING,
                mark_timestamp_utc=mark.mark_timestamp_utc if mark else None,
                market_value=mkt_val,
                status=resolved_status,
            )

    def refresh_instrument(
        self,
        *,
        canonical_instrument_id: str,
        trade_ledger: TradeLedger,
        mark: PositionMarkRecord | None = None,
    ) -> PositionSnapshot:
        """Recompute PositionSnapshot for one instrument directly from open lots and trades."""
        contract = self._contracts.get(canonical_instrument_id)
        if contract is None:
            raise AccountingInvariantError(
                f"Cannot update unregistered contract '{canonical_instrument_id}' "
                f"in PositionLedger."
            )
        if mark is not None:
            self._marks[canonical_instrument_id] = mark
        eff_mark = self._marks.get(canonical_instrument_id)
        open_lots = trade_ledger.matcher.open_lots_for_instrument(canonical_instrument_id)
        inst_trades = [
            t for t in trade_ledger.entries if t.canonical_instrument_id == canonical_instrument_id
        ]
        snap = self._compute_position_from_state(
            contract=contract,
            open_lots=open_lots,
            trades_for_inst=inst_trades,
            mark=eff_mark,
        )
        self._positions[canonical_instrument_id] = snap
        return snap


class CashMarginLedger:
    """Append-only Ledger #4 tracking Cash Movements strictly separate from Collateral & MTM."""

    def __init__(
        self, *, initial_capital: Decimal, base_currency: str, opened_at_utc: datetime
    ) -> None:
        self._base_currency = validate_accounting_currency(base_currency, "base_currency")
        self._initial_capital = validate_accounting_non_negative_decimal(
            initial_capital, "initial_capital"
        )
        ts = validate_accounting_utc(opened_at_utc, "opened_at_utc")
        self._cash_balance = self._initial_capital
        self._blocked_collateral = _ZERO
        self._cumulative_fees = _ZERO
        self._cumulative_net_external_flows = _ZERO
        self._cumulative_funding_net = _ZERO
        self._seen_cash_entry_ids: set[str] = set()
        self._cash_entries: list[CashLedgerEntry] = [
            CashLedgerEntry(
                cash_entry_id="cash_init_0",
                entry_sequence=0,
                kind=CashEntryKind.INITIAL_CAPITAL_DEPOSIT,
                currency=self._base_currency,
                cash_delta=self._initial_capital,
                running_cash_balance=self._cash_balance,
                event_timestamp_utc=ts,
                source_id="account_initialization",
                canonical_instrument_id=None,
                description="Initial committed cash capital deposit.",
            )
        ]
        self._seen_cash_entry_ids.add("cash_init_0")
        self._collateral_entries: list[CollateralMovementEntry] = []

    @property
    def base_currency(self) -> str:
        """Return account base currency."""
        return self._base_currency

    @property
    def initial_capital(self) -> Decimal:
        """Return opening cash balance."""
        return self._initial_capital

    @property
    def cash_balance(self) -> Decimal:
        """Return current exact cash balance."""
        return self._cash_balance

    @property
    def blocked_collateral(self) -> Decimal:
        """Return currently reserved non-cash margin collateral."""
        return self._blocked_collateral

    @property
    def available_cash(self) -> Decimal:
        """Return unencumbered cash balance (`cash_balance - blocked_collateral`)."""
        with isolated_accounting_decimal_context():
            return self._cash_balance - self._blocked_collateral

    @property
    def cumulative_fees_charged(self) -> Decimal:
        """Return total cumulative transaction fees and statutory charges debited."""
        return self._cumulative_fees

    @property
    def cumulative_net_external_flows(self) -> Decimal:
        """Return cumulative post-initialization deposits minus withdrawals."""
        return self._cumulative_net_external_flows

    @property
    def cumulative_funding_net(self) -> Decimal:
        """Return cumulative explicit financing interest credits/debits."""
        return self._cumulative_funding_net

    @property
    def cash_entries(self) -> tuple[CashLedgerEntry, ...]:
        """Return append-only CashLedgerEntry sequence."""
        return tuple(self._cash_entries)

    @property
    def collateral_movements(self) -> tuple[CollateralMovementEntry, ...]:
        """Return append-only CollateralMovementEntry sequence."""
        return tuple(self._collateral_entries)

    def post_cash_entry(
        self,
        *,
        cash_entry_id: str,
        kind: CashEntryKind,
        currency: str,
        cash_delta: Decimal,
        timestamp_utc: datetime,
        source_id: str,
        description: str,
        canonical_instrument_id: str | None = None,
        allow_negative_cash_balance: bool = True,
    ) -> CashLedgerEntry:
        """Post one immutable signed cash movement updating running cash atomically."""
        clean_eid = validate_accounting_id(cash_entry_id, "cash_entry_id", max_length=256)
        if clean_eid in self._seen_cash_entry_ids:
            raise AccountingInvariantError(
                f"Duplicate cash_entry_id '{clean_eid}' rejected by CashMarginLedger."
            )
        if len(self._cash_entries) >= MAX_LEDGER_RECORDS:
            raise AccountingResourceLimitError("CashMarginLedger exceeds MAX_LEDGER_RECORDS.")
        clean_ccy = validate_accounting_currency(currency, "currency")
        if clean_ccy != self._base_currency:
            raise AccountingInvariantError(
                f"Cash entry currency '{clean_ccy}' mismatches ledger currency "
                f"'{self._base_currency}'."
            )
        delta = validate_accounting_decimal(cash_delta, "cash_delta")
        ts = validate_accounting_utc(timestamp_utc, "timestamp_utc")

        if (
            kind
            in {
                CashEntryKind.TRANSACTION_FEE_AND_TAX,
                CashEntryKind.FORCED_LIQUIDATION_FEE_OR_ADJUSTMENT,
            }
            and delta > _ZERO
        ):
            raise AccountingInvariantError(
                f"{kind.value} cash_delta must be non-positive (cash outflow)."
            )

        with isolated_accounting_decimal_context():
            new_cash = self._cash_balance + delta
            if not allow_negative_cash_balance and new_cash < _ZERO:
                raise InsufficientCashOrMarginError(
                    f"Operation '{clean_eid}' would drive cash negative ({new_cash})."
                )
            self._cash_balance = new_cash
            if kind in {
                CashEntryKind.TRANSACTION_FEE_AND_TAX,
                CashEntryKind.FORCED_LIQUIDATION_FEE_OR_ADJUSTMENT,
            }:
                self._cumulative_fees += abs(delta)
            elif kind in {CashEntryKind.INITIAL_CAPITAL_DEPOSIT, CashEntryKind.CAPITAL_WITHDRAWAL}:
                self._cumulative_net_external_flows += delta
            elif kind == CashEntryKind.MARGIN_INTEREST_OR_FUNDING:
                self._cumulative_funding_net += delta

        entry = CashLedgerEntry(
            cash_entry_id=clean_eid,
            entry_sequence=len(self._cash_entries),
            kind=kind,
            currency=clean_ccy,
            cash_delta=delta,
            running_cash_balance=self._cash_balance,
            event_timestamp_utc=ts,
            source_id=source_id,
            canonical_instrument_id=canonical_instrument_id,
            description=description,
        )
        self._seen_cash_entry_ids.add(clean_eid)
        self._cash_entries.append(entry)
        return entry

    def set_blocked_collateral(
        self,
        *,
        target_blocked: Decimal,
        timestamp_utc: datetime,
        source_id: str,
        description: str,
    ) -> CollateralMovementEntry | None:
        """Adjust non-cash blocked collateral without mutating `cash_balance`."""
        clean_target = validate_accounting_non_negative_decimal(target_blocked, "target_blocked")
        ts = validate_accounting_utc(timestamp_utc, "timestamp_utc")
        # Invariant: blocked collateral never exceeds max(0, cash_balance)
        capped_target = min(max(_ZERO, self._cash_balance), clean_target)
        with isolated_accounting_decimal_context():
            delta = capped_target - self._blocked_collateral
        if delta == _ZERO:
            return None
        if len(self._collateral_entries) >= MAX_LEDGER_RECORDS:
            raise AccountingResourceLimitError("Collateral movements exceed MAX_LEDGER_RECORDS.")
        self._blocked_collateral = capped_target
        rec = CollateralMovementEntry(
            movement_id=f"collat_{len(self._collateral_entries)}_{source_id}"[:128],
            entry_sequence=len(self._collateral_entries),
            currency=self._base_currency,
            collateral_delta=delta,
            running_blocked_collateral=self._blocked_collateral,
            event_timestamp_utc=ts,
            source_id=source_id,
            description=description,
        )
        self._collateral_entries.append(rec)
        return rec


class FourLedgerAccountant:
    """Deterministic orchestrator coordinating Order/Fill, Trade, Position & Cash/Margin ledgers."""

    def __init__(
        self,
        *,
        account_id: str,
        initial_capital: Decimal,
        base_currency: str,
        opened_at_utc: datetime,
        matching_method: LotMatchingMethod = LotMatchingMethod.FIFO,
        over_close_policy: OverClosePolicy = OverClosePolicy.SPLIT_INTO_REVERSAL,
        valuation_policy: ValuationPolicyConfig | None = None,
        margin_registry: VersionedMarginScheduleRegistry | None = None,
        default_margin_schedule: MarginScheduleConfig | None = None,
        breach_policy: MarginBreachPolicy = MarginBreachPolicy.RESTRICT_NEW_POSITIONS,
        exchange_calendar: HistoricalExchangeCalendar | None = None,
        allow_negative_cash: bool = True,
    ) -> None:
        self._account_id = validate_accounting_id(account_id, "account_id")
        self._opened_at_utc = validate_accounting_utc(opened_at_utc, "opened_at_utc")
        self._allow_negative_cash = validate_accounting_bool(
            allow_negative_cash, "allow_negative_cash"
        )
        self._breach_policy = breach_policy
        self._valuation_policy = valuation_policy or ValuationPolicyConfig()
        self._margin_registry = margin_registry
        self._default_margin_schedule = default_margin_schedule
        self._exchange_calendar = exchange_calendar

        self._order_fill_ledger = OrderFillLedger()
        self._trade_ledger = TradeLedger(
            matching_method=matching_method, over_close_policy=over_close_policy
        )
        self._position_ledger = PositionLedger()
        self._cash_margin_ledger = CashMarginLedger(
            initial_capital=initial_capital,
            base_currency=base_currency,
            opened_at_utc=self._opened_at_utc,
        )
        self._latest_margin: MarginRequirementSnapshot | None = None
        self._latest_risk: AccountRiskSnapshot | None = None
        self._journal_events: list[AccountingJournalEvent] = []
        self._processed_event_ids: set[str] = set()
        self._equity_curve: list[EquityCurvePoint] = []
        self._last_as_of_utc: datetime = self._opened_at_utc
        self._record_journal_event(
            event_id=f"init_{self._account_id}",
            kind=AccountingEventKind.ACCOUNT_INITIALIZED,
            timestamp_utc=self._opened_at_utc,
            payload={
                "account_id": self._account_id,
                "initial_capital": str(self._cash_margin_ledger.initial_capital),
                "base_currency": self._cash_margin_ledger.base_currency,
                "opened_at_utc": self._opened_at_utc.isoformat(),
                "matching_method": matching_method.value,
                "over_close_policy": over_close_policy.value,
                "breach_policy": breach_policy.value,
                "allow_negative_cash": self._allow_negative_cash,
                "valuation_policy": self._valuation_policy.model_dump(mode="json"),
                "default_margin_schedule": (
                    self._default_margin_schedule.model_dump(mode="json")
                    if self._default_margin_schedule is not None
                    else None
                ),
            },
        )

    @property
    def account_id(self) -> str:
        """Return immutable account identifier."""
        return self._account_id

    @property
    def order_fill_ledger(self) -> OrderFillLedger:
        """Access Ledger #1 (Order & Fill Ledger)."""
        return self._order_fill_ledger

    @property
    def trade_ledger(self) -> TradeLedger:
        """Access Ledger #2 (Trade & FIFO Lot Ledger)."""
        return self._trade_ledger

    @property
    def position_ledger(self) -> PositionLedger:
        """Access Ledger #3 (Position & Valuation Ledger)."""
        return self._position_ledger

    @property
    def cash_margin_ledger(self) -> CashMarginLedger:
        """Access Ledger #4 (Cash & Margin Ledger)."""
        return self._cash_margin_ledger

    @property
    def journal_events(self) -> tuple[AccountingJournalEvent, ...]:
        """Return append-only journal events suitable for JSONL persistence and replay."""
        return tuple(self._journal_events)

    @property
    def equity_curve(self) -> tuple[EquityCurvePoint, ...]:
        """Return chronological MTM EquityCurvePoint series."""
        return tuple(self._equity_curve)

    @property
    def latest_margin(self) -> MarginRequirementSnapshot | None:
        """Return latest evaluated MarginRequirementSnapshot, if any."""
        return self._latest_margin

    @property
    def latest_risk(self) -> AccountRiskSnapshot | None:
        """Return latest evaluated AccountRiskSnapshot, if any."""
        return self._latest_risk

    @property
    def total_equity(self) -> Decimal:
        """Return current Cash + Open Option Market Value."""
        with isolated_accounting_decimal_context():
            return self._cash_margin_ledger.cash_balance + self._position_ledger.total_market_value

    def _record_journal_event(
        self,
        *,
        event_id: str,
        kind: AccountingEventKind,
        timestamp_utc: datetime,
        payload: Mapping[str, object],
    ) -> None:
        clean_eid = validate_accounting_id(event_id, "event_id", max_length=256)
        self._processed_event_ids.add(clean_eid)
        seq = len(self._journal_events)
        digest = compute_accounting_sha256(
            {
                "event_id": clean_eid,
                "sequence_id": seq,
                "event_kind": kind.value,
                "timestamp": timestamp_utc,
                "payload": payload,
            }
        )
        self._journal_events.append(
            AccountingJournalEvent(
                event_id=clean_eid,
                sequence_id=seq,
                event_kind=kind,
                event_timestamp_utc=timestamp_utc,
                payload=payload,
                event_sha256=digest,
            )
        )

    def _resolve_margin_schedule(
        self,
        *,
        as_of_utc: datetime,
        contract_sample: HistoricalOptionContract | None,
        override: MarginScheduleConfig | None,
    ) -> MarginScheduleConfig | None:
        if override is not None:
            return override
        if self._margin_registry is not None and contract_sample is not None:
            trade_d = (
                self._exchange_calendar.local_date(as_of_utc)
                if self._exchange_calendar is not None
                else as_of_utc.date()
            )
            return self._margin_registry.resolve_schedule(
                as_of_date=trade_d,
                exchange=contract_sample.instrument.exchange,
                segment=contract_sample.instrument.segment,
                currency=self._cash_margin_ledger.base_currency,
            )
        return self._default_margin_schedule

    def register_contract(self, contract: HistoricalOptionContract) -> None:
        """Register contract specification required before applying fills/valuation/expiry."""
        self._position_ledger.register_contract(contract)

    def deposit_or_withdraw_cash(
        self,
        *,
        event_id: str,
        cash_delta: Decimal,
        timestamp_utc: datetime,
        description: str,
    ) -> CashLedgerEntry:
        """Post explicit post-initialization capital deposit (> 0) or withdrawal (< 0)."""
        clean_eid = validate_accounting_id(event_id, "event_id", max_length=256)
        if clean_eid in self._processed_event_ids:
            raise AccountingInvariantError(f"Duplicate cash event '{clean_eid}'.")
        delta = validate_accounting_decimal(cash_delta, "cash_delta")
        if delta == _ZERO:
            raise AccountingValidationError("Deposit/withdrawal cash_delta must be non-zero.")
        kind = (
            CashEntryKind.INITIAL_CAPITAL_DEPOSIT
            if delta > _ZERO
            else CashEntryKind.CAPITAL_WITHDRAWAL
        )
        if delta < _ZERO and abs(delta) > self._cash_margin_ledger.available_cash:
            raise InsufficientCashOrMarginError(
                f"Withdrawal ({abs(delta)}) exceeds unencumbered available_cash "
                f"({self._cash_margin_ledger.available_cash})."
            )
        entry = self._cash_margin_ledger.post_cash_entry(
            cash_entry_id=f"cash_{clean_eid}",
            kind=kind,
            currency=self._cash_margin_ledger.base_currency,
            cash_delta=delta,
            timestamp_utc=timestamp_utc,
            source_id=clean_eid,
            description=description,
            allow_negative_cash_balance=self._allow_negative_cash,
        )
        self._last_as_of_utc = max(self._last_as_of_utc, timestamp_utc)
        self._record_journal_event(
            event_id=clean_eid,
            kind=AccountingEventKind.CASH_FLOW_POSTED,
            timestamp_utc=timestamp_utc,
            payload={"cash_delta": str(delta), "description": description},
        )
        return entry

    def accrue_financing(
        self,
        *,
        event_id: str,
        days: Decimal,
        timestamp_utc: datetime,
        margin_schedule: MarginScheduleConfig | None = None,
    ) -> CashLedgerEntry | None:
        """Accrue explicit cash/debit financing interest when rates are non-zero."""
        clean_eid = validate_accounting_id(event_id, "event_id", max_length=256)
        if clean_eid in self._processed_event_ids:
            return None
        clean_days = validate_accounting_non_negative_decimal(days, "days")
        ts = validate_accounting_utc(timestamp_utc, "timestamp_utc")
        sched = margin_schedule or self._default_margin_schedule
        if sched is None or clean_days == _ZERO:
            return None
        cash = self._cash_margin_ledger.cash_balance
        if cash == _ZERO:
            return None
        rate = (
            sched.financing_annual_rate_on_positive_cash
            if cash > _ZERO
            else sched.financing_annual_rate_on_debit
        )
        if rate == _ZERO:
            return None
        with isolated_accounting_decimal_context():
            interest = quantize_paise(
                cash * rate * (clean_days / Decimal(sched.financing_day_count))
            )
        if interest == _ZERO:
            return None
        entry = self._cash_margin_ledger.post_cash_entry(
            cash_entry_id=f"fund_{clean_eid}",
            kind=CashEntryKind.MARGIN_INTEREST_OR_FUNDING,
            currency=self._cash_margin_ledger.base_currency,
            cash_delta=interest,
            timestamp_utc=ts,
            source_id=clean_eid,
            description=f"Financing accrual ({clean_days}d @ {rate}) on cash {cash}.",
            allow_negative_cash_balance=True,
        )
        self._last_as_of_utc = max(self._last_as_of_utc, ts)
        self._record_journal_event(
            event_id=clean_eid,
            kind=AccountingEventKind.FUNDING_ACCRUED,
            timestamp_utc=ts,
            payload={
                "days": str(clean_days),
                "interest": str(interest),
                "margin_schedule": sched.model_dump(mode="json"),
            },
        )
        return entry

    def ingest_execution_report(
        self,
        *,
        report: ExecutionReport,
        contract: HistoricalOptionContract,
        underlying_spots: Mapping[str, Decimal] | None = None,
        specific_lot_ids: Sequence[str] | None = None,
        idempotent: bool = False,
        margin_schedule: MarginScheduleConfig | None = None,
        is_forced_liquidation: bool = False,
    ) -> tuple[TradeLedgerEntry, ...]:
        """Process a Phase 10.5 `ExecutionReport` atomically across all four ledgers."""
        if not isinstance(report, ExecutionReport):
            raise AccountingValidationError("report must be ExecutionReport.")
        self.register_contract(contract)
        cid = contract.canonical_contract_id
        order = report.order_state.order
        if order.canonical_instrument_id != cid:
            raise AccountingInvariantError(
                f"ExecutionReport contract '{order.canonical_instrument_id}' "
                f"disagrees with '{cid}'."
            )
        if contract.currency != self._cash_margin_ledger.base_currency:
            raise AccountingInvariantError(
                f"Contract currency '{contract.currency}' disagrees with account currency "
                f"'{self._cash_margin_ledger.base_currency}'."
            )

        # Verify contract has not expired or settled prior to any new fill
        if report.fills:
            if self._position_ledger.is_contract_settled(cid):
                raise SettlementError(
                    f"Contract '{cid}' is already settled; post-settlement fill rejected."
                )
            for fill in report.fills:
                trade_d = (
                    self._exchange_calendar.local_date(fill.executed_at_utc)
                    if self._exchange_calendar is not None
                    else fill.executed_at_utc.date()
                )
                if contract.is_expired_on(trade_d) or (
                    contract.expired_at_utc is not None
                    and fill.executed_at_utc > contract.expired_at_utc
                ):
                    raise SettlementError(
                        f"Post-expiry trade fill '{fill.fill_id}' rejected on expired contract "
                        f"'{cid}' (exp={contract.expiration_date})."
                    )

            # Enforce new-position restriction if account is in restricted/insolvent breach state
            if (
                not is_forced_liquidation
                and self._latest_risk is not None
                and (self._latest_risk.new_positions_restricted)
            ):
                cur_pos = self._position_ledger.get_position(cid)
                is_risk_reducing = False
                if cur_pos is not None and cur_pos.net_quantity != _ZERO:
                    total_fill_q = sum((f.filled_quantity for f in report.fills), _ZERO)
                    is_risk_reducing = (
                        cur_pos.long_quantity > _ZERO
                        and order.side == OrderSide.SELL
                        and total_fill_q <= cur_pos.long_quantity
                    ) or (
                        cur_pos.short_quantity > _ZERO
                        and order.side == OrderSide.BUY
                        and total_fill_q <= cur_pos.short_quantity
                    )
                if not is_risk_reducing:
                    raise InsufficientCashOrMarginError(
                        f"Account '{self._account_id}' is in state "
                        f"{self._latest_risk.breach_state.value}; new opening order "
                        f"'{order.order_id}' blocked."
                    )

        # Idempotent / deduplicated check on Order & Fill Ledger
        new_ofl_entries = self._order_fill_ledger.record_execution_report(
            report, idempotent=idempotent
        )
        if not new_ofl_entries:
            if not report.fills:
                ev_id = (
                    f"rep_{order.order_id}_{report.report_sha256[:16]}"
                    if report.report_sha256
                    else f"rep_{order.order_id}_{len(self._journal_events)}"
                )
                if ev_id not in self._processed_event_ids:
                    ev_ts = report.order_state.terminal_at_utc or (
                        report.order_state.transitions[-1].timestamp_utc
                        if report.order_state.transitions
                        else order.decision_timestamp_utc
                    )
                    self._last_as_of_utc = max(self._last_as_of_utc, ev_ts)
                    self._record_journal_event(
                        event_id=ev_id,
                        kind=AccountingEventKind.ORDER_REPORT_RECORDED,
                        timestamp_utc=ev_ts,
                        payload={
                            "report": report.model_dump(mode="json"),
                            "contract": contract.model_dump(mode="json"),
                            "specific_lot_ids": (
                                list(specific_lot_ids) if specific_lot_ids is not None else None
                            ),
                            "underlying_spots": (
                                {k: str(v) for k, v in underlying_spots.items()}
                                if underlying_spots is not None
                                else None
                            ),
                            "margin_schedule": (
                                margin_schedule.model_dump(mode="json")
                                if margin_schedule is not None
                                else None
                            ),
                            "is_forced_liquidation": is_forced_liquidation,
                        },
                    )
            return ()

        all_trades: list[TradeLedgerEntry] = []
        last_fill_ts = self._last_as_of_utc

        with isolated_accounting_decimal_context():
            for fill in report.fills:
                if not any(e.fill_id == fill.fill_id for e in new_ofl_entries):
                    continue
                last_fill_ts = max(last_fill_ts, fill.executed_at_utc)

                # Post Cash Ledger movements strictly: premium cash flow + separate fees
                prem_kind = (
                    CashEntryKind.OPTION_PREMIUM_PAID
                    if fill.side == OrderSide.BUY
                    else CashEntryKind.OPTION_PREMIUM_RECEIVED
                )
                prem_delta = (
                    -fill.gross_notional_value
                    if fill.side == OrderSide.BUY
                    else fill.gross_notional_value
                )
                self._cash_margin_ledger.post_cash_entry(
                    cash_entry_id=f"prem_{fill.fill_id}",
                    kind=prem_kind,
                    currency=fill.currency,
                    cash_delta=prem_delta,
                    timestamp_utc=fill.executed_at_utc,
                    source_id=fill.fill_id,
                    canonical_instrument_id=cid,
                    description=(
                        f"{fill.side.value} {fill.filled_quantity} {cid} @ {fill.fill_price}"
                    ),
                    allow_negative_cash_balance=self._allow_negative_cash,
                )
                if fill.fee_breakdown.total_charges > _ZERO:
                    fee_kind = (
                        CashEntryKind.FORCED_LIQUIDATION_FEE_OR_ADJUSTMENT
                        if is_forced_liquidation
                        else CashEntryKind.TRANSACTION_FEE_AND_TAX
                    )
                    self._cash_margin_ledger.post_cash_entry(
                        cash_entry_id=f"fee_{fill.fill_id}",
                        kind=fee_kind,
                        currency=fill.currency,
                        cash_delta=-fill.fee_breakdown.total_charges,
                        timestamp_utc=fill.executed_at_utc,
                        source_id=fill.fill_id,
                        canonical_instrument_id=cid,
                        description=(
                            f"Transaction charges (schedule={fill.fee_breakdown.schedule_id}) "
                            f"on fill {fill.fill_id}"
                        ),
                        allow_negative_cash_balance=self._allow_negative_cash,
                    )

                # Match FIFO/specific lots in Trade Ledger
                fill_trades = self._trade_ledger.apply_execution_fill(
                    fill_id=fill.fill_id,
                    canonical_instrument_id=cid,
                    underlying_id=contract.underlying_instrument_id,
                    side=fill.side,
                    quantity=fill.filled_quantity,
                    price=fill.fill_price,
                    contract_multiplier=fill.contract_multiplier,
                    fee_amount=fill.fee_breakdown.total_charges,
                    currency=fill.currency,
                    timestamp_utc=fill.executed_at_utc,
                    fee_schedule_id=fill.fee_breakdown.schedule_id,
                    provenance=f"order:{order.order_id}|fill:{fill.fill_id}",
                    specific_lot_ids=specific_lot_ids,
                )
                all_trades.extend(fill_trades)

                # Update Position Ledger at entry mark (using fill_price as immediate mark)
                entry_mark = PositionMarkRecord(
                    canonical_instrument_id=cid,
                    mark_price=fill.fill_price,
                    mark_basis=MarkPriceBasis.OBSERVED_BID_ASK_CONSERVATIVE,
                    mark_freshness=MarkFreshnessStatus.CURRENT,
                    mark_timestamp_utc=fill.executed_at_utc,
                    available_at_utc=fill.executed_at_utc,
                    source_label=f"fill_mark:{fill.fill_id}",
                )
                self._position_ledger.refresh_instrument(
                    canonical_instrument_id=cid,
                    trade_ledger=self._trade_ledger,
                    mark=entry_mark,
                )

        self._last_as_of_utc = max(self._last_as_of_utc, last_fill_ts)
        rep_ev_id = (
            f"rep_{order.order_id}_{report.report_sha256[:16]}"
            if report.report_sha256
            else f"rep_{order.order_id}_{len(self._journal_events)}"
        )
        if rep_ev_id not in self._processed_event_ids:
            self._record_journal_event(
                event_id=rep_ev_id,
                kind=AccountingEventKind.ORDER_REPORT_RECORDED,
                timestamp_utc=last_fill_ts,
                payload={
                    "report": report.model_dump(mode="json"),
                    "contract": contract.model_dump(mode="json"),
                    "specific_lot_ids": (
                        list(specific_lot_ids) if specific_lot_ids is not None else None
                    ),
                    "underlying_spots": (
                        {k: str(v) for k, v in underlying_spots.items()}
                        if underlying_spots is not None
                        else None
                    ),
                    "margin_schedule": (
                        margin_schedule.model_dump(mode="json")
                        if margin_schedule is not None
                        else None
                    ),
                    "is_forced_liquidation": is_forced_liquidation,
                },
            )

        # Recompute margin immediately after fills when spots/schedule exist
        eff_sched = self._resolve_margin_schedule(
            as_of_utc=last_fill_ts, contract_sample=contract, override=margin_schedule
        )
        if eff_sched is not None and underlying_spots is not None:
            self.evaluate_margin_and_risk(
                as_of_utc=last_fill_ts,
                underlying_spots=underlying_spots,
                margin_schedule=eff_sched,
            )

        return tuple(all_trades)

    def mark_to_market(
        self,
        *,
        as_of_utc: datetime,
        causal_view: CausalDataView | None = None,
        explicit_marks: Mapping[str, PositionMarkRecord] | None = None,
        theoretical_inputs_by_underlying: Mapping[str, TheoreticalMarkInputs] | None = None,
        underlying_spots: Mapping[str, Decimal] | None = None,
        margin_schedule: MarginScheduleConfig | None = None,
        point_id: str | None = None,
    ) -> EquityCurvePoint:
        """Value open positions causally without fabricating marks, emitting EquityCurvePoint."""
        ts = validate_accounting_utc(as_of_utc, "as_of_utc")
        unvalued_count = 0
        warnings: list[str] = []
        recorded_marks: dict[str, dict[str, object]] = {}

        for pos in self._position_ledger.open_positions:
            cid = pos.canonical_instrument_id
            contract = self._position_ledger.get_contract(cid)
            if contract is None:
                raise AccountingInvariantError(f"Unregistered open contract '{cid}'.")

            resolved_mark: PositionMarkRecord | None = None
            if explicit_marks is not None and cid in explicit_marks:
                resolved_mark = explicit_marks[cid]
                if resolved_mark.available_at_utc is not None and (
                    resolved_mark.available_at_utc > ts
                ):
                    raise AccountingInvariantError(
                        f"Causal violation: mark for '{cid}' available at "
                        f"{resolved_mark.available_at_utc.isoformat()} > {ts.isoformat()}."
                    )
            elif causal_view is not None:
                theo = (
                    theoretical_inputs_by_underlying.get(contract.underlying_instrument_id)
                    if theoretical_inputs_by_underlying is not None
                    else None
                )
                resolved_mark, _ = evaluate_position_mark(
                    contract=contract,
                    net_quantity=pos.net_quantity,
                    causal_view=causal_view,
                    as_of_utc=ts,
                    policy=self._valuation_policy,
                    theoretical_inputs=theo,
                )

            if resolved_mark is None or resolved_mark.mark_freshness == MarkFreshnessStatus.MISSING:
                unvalued_count += 1
                if self._valuation_policy.missing_mark_policy == MissingMarkPolicy.FAIL_STRICT:
                    raise AccountingInvariantError(
                        f"Strict missing-mark failure for open contract '{cid}' "
                        f"at {ts.isoformat()}."
                    )
                if (
                    self._valuation_policy.missing_mark_policy
                    == MissingMarkPolicy.EXCLUDE_UNVALUED_POSITION
                ):
                    resolved_mark = PositionMarkRecord(
                        canonical_instrument_id=cid,
                        mark_price=None,
                        mark_basis=MarkPriceBasis.UNAVAILABLE,
                        mark_freshness=MarkFreshnessStatus.MISSING,
                        source_label="excluded_missing_mark",
                    )
                    self._position_ledger.refresh_instrument(
                        canonical_instrument_id=cid,
                        trade_ledger=self._trade_ledger,
                        mark=resolved_mark,
                    )
                    recorded_marks[cid] = resolved_mark.model_dump(mode="json")
                else:
                    # CARRY_STALE_FLAGGED retains previous mark cleanly with explicit warning
                    warnings.append(f"CARRIED_STALE_OR_MISSING_MARK:{cid}")
            else:
                warnings.extend(resolved_mark.warnings)
                self._position_ledger.refresh_instrument(
                    canonical_instrument_id=cid,
                    trade_ledger=self._trade_ledger,
                    mark=resolved_mark,
                )
                recorded_marks[cid] = resolved_mark.model_dump(mode="json")

        open_list = self._position_ledger.open_positions
        sample_contract = (
            self._position_ledger.get_contract(open_list[0].canonical_instrument_id)
            if open_list
            else None
        )
        eff_sched = self._resolve_margin_schedule(
            as_of_utc=ts, contract_sample=sample_contract, override=margin_schedule
        )
        if eff_sched is not None and underlying_spots is not None:
            self.evaluate_margin_and_risk(
                as_of_utc=ts,
                underlying_spots=underlying_spots,
                margin_schedule=eff_sched,
            )

        breach_st = (
            self._latest_risk.breach_state
            if self._latest_risk is not None
            else MarginBreachState.NORMAL
        )
        resolved_pid = point_id or f"eq_{len(self._equity_curve)}_{int(ts.timestamp())}"
        pt = EquityCurvePoint(
            point_id=resolved_pid,
            as_of_utc=ts,
            currency=self._cash_margin_ledger.base_currency,
            cash_balance=self._cash_margin_ledger.cash_balance,
            blocked_collateral=self._cash_margin_ledger.blocked_collateral,
            available_cash=self._cash_margin_ledger.available_cash,
            options_market_value=self._position_ledger.total_market_value,
            total_equity=self.total_equity,
            cumulative_realized_gross_pnl=self._trade_ledger.total_realized_gross_pnl,
            total_unrealized_gross_pnl=self._position_ledger.total_unrealized_gross_pnl,
            cumulative_fees=self._cash_margin_ledger.cumulative_fees_charged,
            cumulative_net_external_flows=self._cash_margin_ledger.cumulative_net_external_flows,
            cumulative_funding_net=self._cash_margin_ledger.cumulative_funding_net,
            breach_state=breach_st,
            open_position_count=len(open_list),
            unvalued_position_count=unvalued_count,
            warnings=tuple(dict.fromkeys(warnings)),
        )
        self._equity_curve.append(pt)
        self._last_as_of_utc = max(self._last_as_of_utc, ts)
        mtm_ev_id = f"mtm_{resolved_pid}"
        if mtm_ev_id not in self._processed_event_ids:
            self._record_journal_event(
                event_id=mtm_ev_id,
                kind=AccountingEventKind.MARK_TO_MARKET_RECORDED,
                timestamp_utc=ts,
                payload={
                    "point_id": resolved_pid,
                    "explicit_marks": recorded_marks,
                    "underlying_spots": (
                        {k: str(v) for k, v in underlying_spots.items()}
                        if underlying_spots is not None
                        else None
                    ),
                    "margin_schedule": (
                        eff_sched.model_dump(mode="json") if eff_sched is not None else None
                    ),
                },
            )
        return pt

    def evaluate_margin_and_risk(
        self,
        *,
        as_of_utc: datetime,
        underlying_spots: Mapping[str, Decimal],
        margin_schedule: MarginScheduleConfig | None = None,
        spread_groups: Sequence[tuple[tuple[str, ...], Decimal]] | None = None,
        phase9_stress_worst_loss: Decimal | None = None,
        execution_simulator: HistoricalExecutionSimulator | None = None,
        causal_view: CausalDataView | None = None,
        liquidation_fee_schedule: VersionedFeeSchedule | None = None,
    ) -> AccountRiskSnapshot:
        """Compute MarginRequirementSnapshot, update collateral block, and enforce breach policy."""
        ts = validate_accounting_utc(as_of_utc, "as_of_utc")
        open_list = self._position_ledger.open_positions
        sample_c = (
            self._position_ledger.get_contract(open_list[0].canonical_instrument_id)
            if open_list
            else None
        )
        sched = self._resolve_margin_schedule(
            as_of_utc=ts, contract_sample=sample_c, override=margin_schedule
        )
        if sched is None:
            raise AccountingValidationError(
                "Explicit MarginScheduleConfig or VersionedMarginScheduleRegistry required."
            )

        margin_snap = compute_margin_requirement(
            schedule=sched,
            positions=open_list,
            underlying_spots=underlying_spots,
            cash_balance=self._cash_margin_ledger.cash_balance,
            equity=self.total_equity,
            as_of_utc=ts,
            spread_groups=spread_groups,
            phase9_stress_worst_loss=phase9_stress_worst_loss,
        )
        self._cash_margin_ledger.set_blocked_collateral(
            target_blocked=margin_snap.blocked_collateral,
            timestamp_utc=ts,
            source_id=f"margin_{sched.schedule_id}",
            description=f"Collateral update (initial_margin={margin_snap.initial_margin})",
        )
        actions: list[str] = []
        risk_snap = classify_account_risk_state(
            schedule=sched,
            margin_snapshot=margin_snap,
            cash_balance=self._cash_margin_ledger.cash_balance,
            equity=self.total_equity,
            actions_taken=actions,
        )

        # Optional deterministic forced liquidation if AUTO_LIQUIDATE_NEXT_BAR enabled
        if risk_snap.liquidation_required and (
            self._breach_policy == MarginBreachPolicy.AUTO_LIQUIDATE_NEXT_BAR
        ):
            if execution_simulator is None or causal_view is None:
                actions.append(
                    "UNRESOLVED_LIQUIDATION: execution_simulator or causal_view missing."
                )
            else:
                for cid, req_m in sorted(
                    margin_snap.per_instrument_initial_margin.items(),
                    key=lambda p: (-p[1], p[0]),
                ):
                    if req_m <= _ZERO:
                        continue
                    pos = self._position_ledger.get_position(cid)
                    con = self._position_ledger.get_contract(cid)
                    if pos is None or con is None or pos.net_quantity == _ZERO:
                        continue
                    close_side = OrderSide.SELL if pos.net_quantity > _ZERO else OrderSide.BUY
                    liq_order = OrderRequest(
                        order_id=f"liq_{cid}_{int(ts.timestamp())}"[:120],
                        canonical_instrument_id=cid,
                        side=close_side,
                        order_type=OrderType.MARKET,
                        time_in_force=TimeInForce.IOC,
                        quantity=abs(pos.net_quantity),
                        decision_timestamp_utc=ts,
                        currency=pos.currency,
                    )
                    rep = execution_simulator.simulate_order(
                        order=liq_order,
                        causal_view=causal_view,
                        eval_timestamps_utc=(ts,),
                        fee_schedule=liquidation_fee_schedule,
                    )
                    if rep.fills:
                        self.ingest_execution_report(
                            report=rep,
                            contract=con,
                            underlying_spots=underlying_spots,
                            margin_schedule=sched,
                            is_forced_liquidation=True,
                        )
                        actions.append(
                            f"FORCED_LIQUIDATION_EXECUTED:{cid}:qty={rep.order_state.cumulative_filled_quantity}"
                        )
                    else:
                        actions.append(
                            f"UNRESOLVED_LIQUIDATION:{cid}:{rep.order_state.rejection_reason}"
                        )
                # Re-evaluate final margin & risk cleanly after forced closes
                margin_snap = compute_margin_requirement(
                    schedule=sched,
                    positions=self._position_ledger.open_positions,
                    underlying_spots=underlying_spots,
                    cash_balance=self._cash_margin_ledger.cash_balance,
                    equity=self.total_equity,
                    as_of_utc=ts,
                    spread_groups=spread_groups,
                    phase9_stress_worst_loss=phase9_stress_worst_loss,
                )
                self._cash_margin_ledger.set_blocked_collateral(
                    target_blocked=margin_snap.blocked_collateral,
                    timestamp_utc=ts,
                    source_id=f"margin_postliq_{sched.schedule_id}",
                    description="Post-liquidation collateral update",
                )
                risk_snap = classify_account_risk_state(
                    schedule=sched,
                    margin_snapshot=margin_snap,
                    cash_balance=self._cash_margin_ledger.cash_balance,
                    equity=self.total_equity,
                    actions_taken=actions,
                )

        self._latest_margin = margin_snap
        self._latest_risk = risk_snap
        self._last_as_of_utc = max(self._last_as_of_utc, ts)
        return risk_snap

    def settle_contract_expiry(
        self,
        *,
        canonical_instrument_id: str,
        settle_utc: datetime,
        settlement_spot_price: Decimal | None,
        spot_available_at_utc: datetime | None = None,
        spot_provenance: str = "exchange_expiry_settlement",
        physical_mode: PhysicalExpirySettlementMode = (
            PhysicalExpirySettlementMode.PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT
        ),
        exercise_fee_schedule: VersionedFeeSchedule | None = None,
        physical_delivery_fee_rate: Decimal = Decimal("0"),
        execution_simulator: HistoricalExecutionSimulator | None = None,
        causal_view: CausalDataView | None = None,
        square_off_fee_schedule: VersionedFeeSchedule | None = None,
    ) -> ExpirySettlementRecord:
        """Settle option holdings at expiry idempotently across all four ledgers."""
        ts = validate_accounting_utc(settle_utc, "settle_utc")
        prior = self._position_ledger.get_settlement_record(canonical_instrument_id)
        if prior is not None and (
            prior.outcome_kind != SettlementOutcomeKind.UNSETTLED_MISSING_PRICE
        ):
            return prior

        contract = self._position_ledger.get_contract(canonical_instrument_id)
        pos = self._position_ledger.get_position(canonical_instrument_id)
        if contract is None or pos is None:
            raise SettlementError(
                f"Contract/position '{canonical_instrument_id}' not registered for settlement."
            )

        # AUTO_SQUARE_OFF_PRE_EXPIRY for physically settled positions if simulator supplied
        if (
            contract.settlement_type == SettlementType.PHYSICAL
            and physical_mode == PhysicalExpirySettlementMode.AUTO_SQUARE_OFF_PRE_EXPIRY
            and pos.net_quantity != _ZERO
        ):
            if execution_simulator is None or causal_view is None:
                raise SettlementError(
                    "AUTO_SQUARE_OFF_PRE_EXPIRY requires execution_simulator and causal_view."
                )
            close_side = OrderSide.SELL if pos.net_quantity > _ZERO else OrderSide.BUY
            sq_order = OrderRequest(
                order_id=f"autosq_{canonical_instrument_id}_{contract.expiration_date}"[:120],
                canonical_instrument_id=canonical_instrument_id,
                side=close_side,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.IOC,
                quantity=abs(pos.net_quantity),
                decision_timestamp_utc=ts,
                currency=pos.currency,
            )
            rep = execution_simulator.simulate_order(
                order=sq_order,
                causal_view=causal_view,
                eval_timestamps_utc=(ts,),
                fee_schedule=square_off_fee_schedule,
            )
            if not rep.fills:
                unsettled = ExpirySettlementRecord(
                    settlement_id=f"settle_{canonical_instrument_id}_{contract.expiration_date}",
                    canonical_instrument_id=canonical_instrument_id,
                    expiration_date=contract.expiration_date,
                    settlement_type=contract.settlement_type,
                    physical_mode=physical_mode.value,
                    outcome_kind=SettlementOutcomeKind.UNSETTLED_MISSING_PRICE,
                    settled_quantity=_ZERO,
                    settlement_spot_price=settlement_spot_price,
                    currency=pos.currency,
                    settled_at_utc=ts,
                    spot_provenance="auto_square_off_unfilled",
                    warnings=(f"AUTO_SQUARE_OFF_UNFILLED: {rep.order_state.rejection_reason}",),
                )
                self._position_ledger.record_settlement(unsettled)
                return unsettled

            trades = self.ingest_execution_report(report=rep, contract=contract)
            with isolated_accounting_decimal_context():
                gross_sq = sum(
                    (
                        -f.gross_notional_value
                        if f.side == OrderSide.BUY
                        else f.gross_notional_value
                        for f in rep.fills
                    ),
                    _ZERO,
                )
            if rep.order_state.remaining_quantity > _ZERO:
                partial_rec = ExpirySettlementRecord(
                    settlement_id=(f"settle_{canonical_instrument_id}_{contract.expiration_date}"),
                    canonical_instrument_id=canonical_instrument_id,
                    expiration_date=contract.expiration_date,
                    settlement_type=contract.settlement_type,
                    physical_mode=physical_mode.value,
                    outcome_kind=SettlementOutcomeKind.UNSETTLED_MISSING_PRICE,
                    settled_quantity=rep.order_state.cumulative_filled_quantity,
                    settlement_spot_price=settlement_spot_price,
                    intrinsic_per_unit=rep.fills[0].fill_price,
                    gross_settlement_cash_flow=gross_sq,
                    settlement_fee_and_tax=rep.total_fees,
                    net_settlement_cash_flow=rep.total_net_cash_impact,
                    fee_schedule_id=rep.fills[0].fee_breakdown.schedule_id,
                    currency=pos.currency,
                    settled_at_utc=ts,
                    spot_provenance="auto_square_off_partial",
                    trade_ids=tuple(t.trade_id for t in trades),
                    warnings=(
                        f"AUTO_SQUARE_OFF_PARTIAL_UNSETTLED: remaining="
                        f"{rep.order_state.remaining_quantity}.",
                    ),
                )
                self._position_ledger.record_settlement(partial_rec)
                return partial_rec

            sq_rec = ExpirySettlementRecord(
                settlement_id=f"settle_{canonical_instrument_id}_{contract.expiration_date}",
                canonical_instrument_id=canonical_instrument_id,
                expiration_date=contract.expiration_date,
                settlement_type=contract.settlement_type,
                physical_mode=physical_mode.value,
                outcome_kind=SettlementOutcomeKind.AUTO_SQUARED_OFF_PRE_EXPIRY,
                settled_quantity=rep.order_state.cumulative_filled_quantity,
                settlement_spot_price=settlement_spot_price,
                intrinsic_per_unit=rep.fills[0].fill_price,
                gross_settlement_cash_flow=gross_sq,
                settlement_fee_and_tax=rep.total_fees,
                net_settlement_cash_flow=rep.total_net_cash_impact,
                fee_schedule_id=rep.fills[0].fee_breakdown.schedule_id,
                currency=pos.currency,
                settled_at_utc=ts,
                spot_provenance=spot_provenance,
                trade_ids=tuple(t.trade_id for t in trades),
            )
            self._position_ledger.record_settlement(sq_rec)
            self._position_ledger.refresh_instrument(
                canonical_instrument_id=canonical_instrument_id, trade_ledger=self._trade_ledger
            )
            self._last_as_of_utc = max(self._last_as_of_utc, ts)
            self._record_journal_event(
                event_id=f"exp_{sq_rec.settlement_id}",
                kind=AccountingEventKind.EXPIRY_SETTLED,
                timestamp_utc=ts,
                payload={
                    "outcome_kind": SettlementOutcomeKind.AUTO_SQUARED_OFF_PRE_EXPIRY.value,
                    "settlement_record": sq_rec.model_dump(mode="json"),
                },
            )
            return sq_rec

        rec, settle_trades = process_contract_expiry_settlement(
            contract=contract,
            position=pos,
            lot_matcher=self._trade_ledger.matcher,
            settle_utc=ts,
            settlement_spot_price=settlement_spot_price,
            spot_available_at_utc=spot_available_at_utc,
            spot_provenance=spot_provenance,
            physical_mode=physical_mode,
            exercise_fee_schedule=exercise_fee_schedule,
            physical_delivery_fee_rate=physical_delivery_fee_rate,
        )
        if rec.outcome_kind == SettlementOutcomeKind.UNSETTLED_MISSING_PRICE:
            self._position_ledger.record_settlement(rec)
            return rec

        with isolated_accounting_decimal_context():
            self._trade_ledger.record_settlement_trades(settle_trades)
            cash_ids: list[str] = []
            if rec.gross_settlement_cash_flow != _ZERO:
                settle_cash_kind = (
                    CashEntryKind.PHYSICAL_DELIVERY_DEBIT_OR_CREDIT
                    if contract.settlement_type == SettlementType.PHYSICAL
                    else CashEntryKind.EXPIRY_CASH_SETTLEMENT
                )
                c_main = self._cash_margin_ledger.post_cash_entry(
                    cash_entry_id=f"csettle_{rec.settlement_id}",
                    kind=settle_cash_kind,
                    currency=rec.currency,
                    cash_delta=rec.gross_settlement_cash_flow,
                    timestamp_utc=ts,
                    source_id=rec.settlement_id,
                    canonical_instrument_id=canonical_instrument_id,
                    description=(
                        f"Expiry settlement ({rec.outcome_kind.value}) "
                        f"for {canonical_instrument_id}"
                    ),
                    allow_negative_cash_balance=self._allow_negative_cash,
                )
                cash_ids.append(c_main.cash_entry_id)

            if rec.settlement_fee_and_tax > _ZERO:
                c_fee = self._cash_margin_ledger.post_cash_entry(
                    cash_entry_id=f"cfee_{rec.settlement_id}",
                    kind=CashEntryKind.TRANSACTION_FEE_AND_TAX,
                    currency=rec.currency,
                    cash_delta=-rec.settlement_fee_and_tax,
                    timestamp_utc=ts,
                    source_id=rec.settlement_id,
                    canonical_instrument_id=canonical_instrument_id,
                    description=(f"Expiry settlement charges/STT for {canonical_instrument_id}"),
                    allow_negative_cash_balance=self._allow_negative_cash,
                )
                cash_ids.append(c_fee.cash_entry_id)

        final_rec = rec.model_copy(update={"cash_entry_ids": tuple(cash_ids)})
        self._position_ledger.record_settlement(final_rec)
        self._position_ledger.refresh_instrument(
            canonical_instrument_id=canonical_instrument_id, trade_ledger=self._trade_ledger
        )
        self._last_as_of_utc = max(self._last_as_of_utc, ts)
        self._record_journal_event(
            event_id=f"exp_{final_rec.settlement_id}",
            kind=AccountingEventKind.EXPIRY_SETTLED,
            timestamp_utc=ts,
            payload={
                "canonical_instrument_id": canonical_instrument_id,
                "settlement_spot_price": (
                    str(settlement_spot_price) if settlement_spot_price is not None else None
                ),
                "spot_available_at_utc": (
                    spot_available_at_utc.isoformat() if spot_available_at_utc is not None else None
                ),
                "spot_provenance": spot_provenance,
                "physical_mode": physical_mode.value,
                "physical_delivery_fee_rate": str(physical_delivery_fee_rate),
                "exercise_fee_schedule": (
                    exercise_fee_schedule.model_dump(mode="json")
                    if exercise_fee_schedule is not None
                    else None
                ),
            },
        )
        return final_rec

    def snapshot(self, *, as_of_utc: datetime | None = None) -> AccountingSnapshot:
        """Emit an immutable, content-hashed `AccountingSnapshot` of all four ledgers."""
        ts = (
            validate_accounting_utc(as_of_utc, "as_of_utc")
            if as_of_utc is not None
            else self._last_as_of_utc
        )
        snap_payload = {
            "account_id": self._account_id,
            "as_of_utc": ts,
            "base_currency": self._cash_margin_ledger.base_currency,
            "initial_capital": self._cash_margin_ledger.initial_capital,
            "cash_balance": self._cash_margin_ledger.cash_balance,
            "blocked_collateral": self._cash_margin_ledger.blocked_collateral,
            "available_cash": self._cash_margin_ledger.available_cash,
            "options_market_value": self._position_ledger.total_market_value,
            "total_equity": self.total_equity,
            "cumulative_realized_gross_pnl": self._trade_ledger.total_realized_gross_pnl,
            "cumulative_realized_fees": self._trade_ledger.total_realized_fees,
            "cumulative_realized_net_pnl": self._trade_ledger.total_realized_net_pnl,
            "total_unrealized_gross_pnl": self._position_ledger.total_unrealized_gross_pnl,
            "cumulative_fees_charged": self._cash_margin_ledger.cumulative_fees_charged,
            "cumulative_net_external_flows": self._cash_margin_ledger.cumulative_net_external_flows,
            "cumulative_funding_net": self._cash_margin_ledger.cumulative_funding_net,
            "order_fill_entries": [
                e.model_dump(mode="json") for e in self._order_fill_ledger.entries
            ],
            "trade_entries": [e.model_dump(mode="json") for e in self._trade_ledger.entries],
            "open_lots": [lot.model_dump(mode="json") for lot in self._trade_ledger.open_lots],
            "positions": [p.model_dump(mode="json") for p in self._position_ledger.all_positions],
            "cash_entries": [
                c.model_dump(mode="json") for c in self._cash_margin_ledger.cash_entries
            ],
            "collateral_movements": [
                m.model_dump(mode="json") for m in self._cash_margin_ledger.collateral_movements
            ],
            "settlement_records": [
                s.model_dump(mode="json") for s in self._position_ledger.settlement_records
            ],
        }
        digest = compute_accounting_sha256(snap_payload)
        return AccountingSnapshot(
            account_id=self._account_id,
            as_of_utc=ts,
            base_currency=self._cash_margin_ledger.base_currency,
            initial_capital=self._cash_margin_ledger.initial_capital,
            cash_balance=self._cash_margin_ledger.cash_balance,
            blocked_collateral=self._cash_margin_ledger.blocked_collateral,
            available_cash=self._cash_margin_ledger.available_cash,
            options_market_value=self._position_ledger.total_market_value,
            total_equity=self.total_equity,
            cumulative_realized_gross_pnl=self._trade_ledger.total_realized_gross_pnl,
            cumulative_realized_fees=self._trade_ledger.total_realized_fees,
            cumulative_realized_net_pnl=self._trade_ledger.total_realized_net_pnl,
            total_unrealized_gross_pnl=self._position_ledger.total_unrealized_gross_pnl,
            cumulative_fees_charged=self._cash_margin_ledger.cumulative_fees_charged,
            cumulative_net_external_flows=self._cash_margin_ledger.cumulative_net_external_flows,
            cumulative_funding_net=self._cash_margin_ledger.cumulative_funding_net,
            latest_margin=self._latest_margin,
            latest_risk=self._latest_risk,
            order_fill_entries=self._order_fill_ledger.entries,
            trade_entries=self._trade_ledger.entries,
            open_lots=self._trade_ledger.open_lots,
            positions=self._position_ledger.all_positions,
            cash_entries=self._cash_margin_ledger.cash_entries,
            collateral_movements=self._cash_margin_ledger.collateral_movements,
            settlement_records=self._position_ledger.settlement_records,
            snapshot_sha256=digest,
        )

    def to_core_portfolio(
        self,
        *,
        portfolio_id: str,
        name: str,
        as_of_utc: datetime | None = None,
        assets: Sequence[UnderlyingAsset] | None = None,
        asset_category_default: AssetCategory = AssetCategory.INDEX,
    ) -> Portfolio:
        """Project open option holdings & post-trade cash into a Phase 9 `Portfolio`.

        Invariant: OptionPosition represents active holdings and CashMarginLedger carries
        the already-post-trade cash balance cleanly inside distinct `account_bucket`s so
        `OptionPosition.net_initial_cash_flow` is NEVER double-counted into cash.
        """
        clean_pid = validate_accounting_id(portfolio_id, "portfolio_id")
        clean_name = name.strip() if isinstance(name, str) and name.strip() else clean_pid
        ts = (
            validate_accounting_utc(as_of_utc, "as_of_utc")
            if as_of_utc is not None
            else self._last_as_of_utc
        )
        base_ccy = self._cash_margin_ledger.base_currency
        asset_map: dict[str, UnderlyingAsset] = {}
        if assets is not None:
            for a in assets:
                asset_map[a.asset_id] = a

        standalone_positions: list[PortfolioPosition] = []
        for idx, pos in enumerate(self._position_ledger.open_positions):
            cid = pos.canonical_instrument_id
            contract = self._position_ledger.get_contract(cid)
            if contract is None:
                raise AccountingInvariantError(f"Unregistered contract '{cid}' in PositionLedger.")
            uid = contract.underlying_instrument_id
            if uid not in asset_map:
                asset_map[uid] = UnderlyingAsset(
                    asset_id=uid,
                    symbol=uid,
                    display_name=uid,
                    category=asset_category_default,
                    currency=contract.currency,
                )
            direction = (
                PositionDirection.LONG if pos.net_quantity > _ZERO else PositionDirection.SHORT
            )
            abs_qty = abs(pos.net_quantity)
            entry_prem = pos.average_entry_price
            if entry_prem is None:
                raise AccountingInvariantError(f"Open position '{cid}' missing entry price.")
            core_opt_pos = OptionPosition(
                position_id=f"opt_{idx}_{cid}"[:128],
                contract=contract.to_option_contract(),
                direction=direction,
                quantity=abs_qty,
                entry_premium=entry_prem,
                transaction_cost=_ZERO,  # Fees already reflected in CashMarginLedger
                currency=pos.currency,
                created_at=ts,
            )
            standalone_positions.append(
                PortfolioPosition(
                    portfolio_position_id=f"ppos_{idx}_{cid}"[:128],
                    portfolio_id=clean_pid,
                    position=core_opt_pos,
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=ts,
                )
            )

        avail_cash = self._cash_margin_ledger.available_cash
        blocked = self._cash_margin_ledger.blocked_collateral
        cash_balances: list[PortfolioCashBalance] = []
        if avail_cash >= _ZERO:
            cash_balances.append(
                PortfolioCashBalance(
                    currency=base_ccy,
                    amount=avail_cash,
                    as_of=ts,
                    account_bucket="unencumbered_cash",
                    source="four_ledger_accountant",
                    is_margin_collateral=False,
                )
            )
            if blocked > _ZERO:
                cash_balances.append(
                    PortfolioCashBalance(
                        currency=base_ccy,
                        amount=blocked,
                        as_of=ts,
                        account_bucket="margin_collateral",
                        source="four_ledger_accountant",
                        is_margin_collateral=True,
                    )
                )
        else:
            cash_balances.append(
                PortfolioCashBalance(
                    currency=base_ccy,
                    amount=self._cash_margin_ledger.cash_balance,
                    as_of=ts,
                    account_bucket="cash_deficit",
                    source="four_ledger_accountant",
                    is_margin_collateral=False,
                )
            )

        return Portfolio(
            portfolio_id=clean_pid,
            name=clean_name,
            as_of=ts,
            base_currency=base_ccy,
            assets=tuple(asset_map[k] for k in sorted(asset_map)),
            standalone_positions=tuple(standalone_positions),
            strategies=(),
            cash_balances=tuple(cash_balances),
        )

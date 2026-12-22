"""Independent six-pair cross-ledger reconciler for Phase 10.6 accounting ledgers."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from backtesting.accounting._common import (
    compute_accounting_sha256,
    isolated_accounting_decimal_context,
    validate_accounting_bool,
    validate_accounting_utc,
)
from backtesting.accounting.enums import (
    CashEntryKind,
    ReconciliationPairKind,
    ReconciliationSeverity,
    SettlementOutcomeKind,
    TradeKind,
)
from backtesting.accounting.exceptions import ReconciliationMismatchError
from backtesting.accounting.ledgers import FourLedgerAccountant
from backtesting.accounting.models import (
    PositionSnapshot,
    ReconciliationFinding,
    ReconciliationReport,
    TradeLedgerEntry,
)
from backtesting.execution.enums import OrderSide
from core.enums import PortfolioPositionStatus

__all__ = ["reconcile_four_ledgers"]

_ZERO = Decimal("0")
_OPTION_CASH_KINDS = frozenset(
    {
        CashEntryKind.OPTION_PREMIUM_PAID,
        CashEntryKind.OPTION_PREMIUM_RECEIVED,
        CashEntryKind.EXPIRY_CASH_SETTLEMENT,
        CashEntryKind.PHYSICAL_DELIVERY_DEBIT_OR_CREDIT,
    }
)
_FEE_CASH_KINDS = frozenset(
    {
        CashEntryKind.TRANSACTION_FEE_AND_TAX,
        CashEntryKind.FORCED_LIQUIDATION_FEE_OR_ADJUSTMENT,
    }
)


def _signed_trade_cash_flow(trade: TradeLedgerEntry) -> Decimal:
    if trade.trade_kind in {TradeKind.OPEN, TradeKind.REVERSAL_OPEN}:
        active_side = trade.opened_side
        active_px = trade.entry_price
    else:
        active_side = OrderSide.SELL if trade.opened_side == OrderSide.BUY else OrderSide.BUY
        active_px = trade.exit_price if trade.exit_price is not None else _ZERO
    notional = active_px * trade.contract_multiplier * trade.matched_quantity
    return -notional if active_side == OrderSide.BUY else notional


def reconcile_four_ledgers(
    accountant: FourLedgerAccountant,
    *,
    reconciled_at_utc: datetime | None = None,
    strict: bool = False,
) -> ReconciliationReport:
    """Perform exhaustive exact cross-ledger reconciliation across all six pairs.

    Pairs verified:
      1. `FILL_TO_TRADE`: Filled OrderFillLedger quantities & fees vs TradeLedger entries.
      2. `TRADE_TO_POSITION`: TradeLedger lots & realized P&L vs PositionLedger snapshots.
      3. `POSITION_TO_CASH`: Trade/settlement cash flows & master equity vs CashLedger.
      4. `CASH_TO_FEE`: CashLedger fees vs OrderFillLedger + settlement charges & lot/trade fees.
      5. `MARGIN_TO_POSITION`: Margin snapshot collateral & active holdings vs Ledgers #3/#4.
      6. `EXPIRY_TO_POSITION`: ExpirySettlementRecords vs flat position, trades, and cash entries.
    """
    strict_flag = validate_accounting_bool(strict, "strict")
    ts = (
        validate_accounting_utc(reconciled_at_utc, "reconciled_at_utc")
        if reconciled_at_utc is not None
        else accountant.snapshot().as_of_utc
    )

    ofl = accountant.order_fill_ledger.entries
    trades = accountant.trade_ledger.entries
    open_lots = accountant.trade_ledger.open_lots
    positions = accountant.position_ledger.all_positions
    pos_by_id: dict[str, PositionSnapshot] = {p.canonical_instrument_id: p for p in positions}
    cash_entries = accountant.cash_margin_ledger.cash_entries
    cash_by_id = {c.cash_entry_id: c for c in cash_entries}
    settlements = accountant.position_ledger.settlement_records

    findings: list[ReconciliationFinding] = []
    f_seq = 0

    def _add_finding(
        *,
        pair: ReconciliationPairKind,
        ledgers: tuple[str, str],
        identifiers: tuple[str, ...],
        expected: Decimal,
        actual: Decimal,
        severity: ReconciliationSeverity,
        message: str,
        refs: tuple[str, ...] = (),
    ) -> None:
        nonlocal f_seq
        f_seq += 1
        findings.append(
            ReconciliationFinding(
                finding_id=f"rec_{pair.value.lower()}_{f_seq}",
                pair_kind=pair,
                ledger_names=ledgers,
                affected_identifiers=identifiers,
                expected_value=expected,
                actual_value=actual,
                difference=actual - expected,
                severity=severity,
                supporting_references=refs,
                message=message[:512],
            )
        )

    with isolated_accounting_decimal_context():
        # 1. FILL_TO_TRADE
        filled_ofl = {e.fill_id: e for e in ofl if e.fill_id is not None}
        trades_by_fill: dict[str, list[TradeLedgerEntry]] = {}
        non_expiry_trades = [t for t in trades if t.trade_kind != TradeKind.EXPIRY_SETTLEMENT]
        for t in non_expiry_trades:
            active_fill_id = (
                t.open_fill_id
                if t.trade_kind in {TradeKind.OPEN, TradeKind.REVERSAL_OPEN}
                else (t.close_fill_id or t.open_fill_id)
            )
            trades_by_fill.setdefault(active_fill_id, []).append(t)

        for fid, f_entry in sorted(filled_ofl.items()):
            matched = trades_by_fill.get(fid, [])
            trade_qty = sum((t.matched_quantity for t in matched), _ZERO)
            if trade_qty != f_entry.filled_quantity:
                _add_finding(
                    pair=ReconciliationPairKind.FILL_TO_TRADE,
                    ledgers=("OrderFillLedger", "TradeLedger"),
                    identifiers=(fid, f_entry.canonical_instrument_id),
                    expected=f_entry.filled_quantity,
                    actual=trade_qty,
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Fill '{fid}' quantity ({f_entry.filled_quantity}) disagrees with "
                        f"TradeLedger total quantity ({trade_qty})."
                    ),
                )
            trade_fee_for_fill = sum(
                (
                    t.open_fee_allocated
                    if t.trade_kind in {TradeKind.OPEN, TradeKind.REVERSAL_OPEN}
                    else t.close_fee_allocated
                    for t in matched
                ),
                _ZERO,
            )
            if trade_fee_for_fill != f_entry.total_fees:
                _add_finding(
                    pair=ReconciliationPairKind.FILL_TO_TRADE,
                    ledgers=("OrderFillLedger", "TradeLedger"),
                    identifiers=(fid,),
                    expected=f_entry.total_fees,
                    actual=trade_fee_for_fill,
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Fill '{fid}' fee ({f_entry.total_fees}) disagrees with TradeLedger "
                        f"allocated fees ({trade_fee_for_fill})."
                    ),
                )
        for fid, orphan_list in sorted(trades_by_fill.items()):
            if fid not in filled_ofl:
                _add_finding(
                    pair=ReconciliationPairKind.FILL_TO_TRADE,
                    ledgers=("OrderFillLedger", "TradeLedger"),
                    identifiers=(fid,),
                    expected=_ZERO,
                    actual=sum((t.matched_quantity for t in orphan_list), _ZERO),
                    severity=ReconciliationSeverity.ERROR,
                    message=f"TradeLedger references unknown fill_id '{fid}'.",
                )

        # 2. TRADE_TO_POSITION
        lots_by_inst: dict[str, list[object]] = {}
        for lot in open_lots:
            lots_by_inst.setdefault(lot.canonical_instrument_id, []).append(lot)

        trades_by_inst: dict[str, list[TradeLedgerEntry]] = {}
        for t in trades:
            trades_by_inst.setdefault(t.canonical_instrument_id, []).append(t)

        all_cids = sorted(set(pos_by_id) | set(trades_by_inst) | set(lots_by_inst))
        for cid in all_cids:
            pos = pos_by_id.get(cid)
            inst_lots = [lot for lot in open_lots if lot.canonical_instrument_id == cid]
            inst_trades = trades_by_inst.get(cid, [])
            exp_long = sum(
                (lot.remaining_quantity for lot in inst_lots if lot.side_opened == OrderSide.BUY),
                _ZERO,
            )
            exp_short = sum(
                (lot.remaining_quantity for lot in inst_lots if lot.side_opened == OrderSide.SELL),
                _ZERO,
            )
            exp_net = exp_long - exp_short
            exp_realized_gross = sum(
                (
                    t.gross_realized_pnl
                    for t in inst_trades
                    if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
                ),
                _ZERO,
            )
            exp_realized_fees = sum(
                (
                    t.open_fee_allocated + t.close_fee_allocated
                    for t in inst_trades
                    if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
                ),
                _ZERO,
            )
            if pos is None:
                _add_finding(
                    pair=ReconciliationPairKind.TRADE_TO_POSITION,
                    ledgers=("TradeLedger", "PositionLedger"),
                    identifiers=(cid,),
                    expected=exp_net,
                    actual=_ZERO,
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Instrument '{cid}' exists in TradeLedger/lots "
                        f"but missing from PositionLedger."
                    ),
                )
                continue
            if (
                pos.long_quantity != exp_long
                or pos.short_quantity != exp_short
                or pos.net_quantity != exp_net
            ):
                _add_finding(
                    pair=ReconciliationPairKind.TRADE_TO_POSITION,
                    ledgers=("TradeLedger", "PositionLedger"),
                    identifiers=(cid,),
                    expected=exp_net,
                    actual=pos.net_quantity,
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Position quantity mismatch for '{cid}': expected net={exp_net} "
                        f"(L={exp_long}, S={exp_short}), got net={pos.net_quantity}."
                    ),
                )
            if pos.open_lot_ids != tuple(lot.lot_id for lot in inst_lots):
                _add_finding(
                    pair=ReconciliationPairKind.TRADE_TO_POSITION,
                    ledgers=("TradeLedger", "PositionLedger"),
                    identifiers=(cid,),
                    expected=Decimal(len(inst_lots)),
                    actual=Decimal(len(pos.open_lot_ids)),
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Open lot IDs mismatch for '{cid}' between TradeLedger and PositionLedger."
                    ),
                )
            if (
                pos.realized_gross_pnl != exp_realized_gross
                or pos.realized_fees != exp_realized_fees
            ):
                _add_finding(
                    pair=ReconciliationPairKind.TRADE_TO_POSITION,
                    ledgers=("TradeLedger", "PositionLedger"),
                    identifiers=(cid,),
                    expected=exp_realized_gross,
                    actual=pos.realized_gross_pnl,
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Realized P&L/fees mismatch for '{cid}': "
                        f"expected gross={exp_realized_gross}, got={pos.realized_gross_pnl}."
                    ),
                )

        # 3. POSITION_TO_CASH (option cash flows + master equity identity)
        trade_implied_option_cf = sum((_signed_trade_cash_flow(t) for t in trades), _ZERO)
        ledger_option_cf = sum(
            (e.cash_delta for e in cash_entries if e.kind in _OPTION_CASH_KINDS),
            _ZERO,
        )
        if ledger_option_cf != trade_implied_option_cf:
            _add_finding(
                pair=ReconciliationPairKind.POSITION_TO_CASH,
                ledgers=("PositionLedger", "CashMarginLedger"),
                identifiers=(accountant.account_id,),
                expected=trade_implied_option_cf,
                actual=ledger_option_cf,
                severity=ReconciliationSeverity.ERROR,
                message=(
                    f"Option cash flow mismatch: TradeLedger implies {trade_implied_option_cf}, "
                    f"CashLedger recorded {ledger_option_cf}."
                ),
            )

        # Exact algebraic identity including any unvalued open option cost basis:
        # CashBalance + sum(marked market_value) ==
        #   InitialCapital + NetExt + Funding + RealizedGross + sum(marked unrealized)
        #   - sum(open cost basis of UNMARKED open lots) - TotalFeesCharged
        unvalued_cost_basis = _ZERO
        unvalued_cids: list[str] = []
        for lot in open_lots:
            p_snap = pos_by_id.get(lot.canonical_instrument_id)
            if p_snap is None or p_snap.mark_price is None:
                lot_basis = lot.entry_price * lot.contract_multiplier * lot.remaining_quantity
                unvalued_cost_basis += lot_basis if lot.side_opened == OrderSide.BUY else -lot_basis
                unvalued_cids.append(lot.canonical_instrument_id)

        lhs_equity = accountant.total_equity
        rhs_equity = (
            accountant.cash_margin_ledger.initial_capital
            + accountant.cash_margin_ledger.cumulative_net_external_flows
            + accountant.cash_margin_ledger.cumulative_funding_net
            + accountant.trade_ledger.total_realized_gross_pnl
            + accountant.position_ledger.total_unrealized_gross_pnl
            - unvalued_cost_basis
            - accountant.cash_margin_ledger.cumulative_fees_charged
        )
        if lhs_equity != rhs_equity:
            _add_finding(
                pair=ReconciliationPairKind.POSITION_TO_CASH,
                ledgers=("PositionLedger", "CashMarginLedger"),
                identifiers=(accountant.account_id,),
                expected=rhs_equity,
                actual=lhs_equity,
                severity=ReconciliationSeverity.ERROR,
                message=(
                    f"Master equity conservation violated: Cash+MktVal={lhs_equity} != "
                    f"AccountingIdentity={rhs_equity}."
                ),
            )
        elif unvalued_cids:
            _add_finding(
                pair=ReconciliationPairKind.POSITION_TO_CASH,
                ledgers=("PositionLedger", "CashMarginLedger"),
                identifiers=tuple(sorted(set(unvalued_cids))),
                expected=rhs_equity,
                actual=lhs_equity,
                severity=ReconciliationSeverity.WARNING,
                message=(
                    "Master equity holds with unvalued open position(s) excluded from MTM "
                    "(open cost basis retained explicitly)."
                ),
            )

        # Verify running cash sequence consistency
        running_check = _ZERO
        for ce in cash_entries:
            running_check += ce.cash_delta
            if running_check != ce.running_cash_balance:
                _add_finding(
                    pair=ReconciliationPairKind.POSITION_TO_CASH,
                    ledgers=("CashMarginLedger", "CashMarginLedger"),
                    identifiers=(ce.cash_entry_id,),
                    expected=running_check,
                    actual=ce.running_cash_balance,
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Cash entry '{ce.cash_entry_id}' running_cash_balance "
                        f"({ce.running_cash_balance}) != cumulative sum ({running_check})."
                    ),
                )
        if running_check != accountant.cash_margin_ledger.cash_balance:
            _add_finding(
                pair=ReconciliationPairKind.POSITION_TO_CASH,
                ledgers=("CashMarginLedger", "CashMarginLedger"),
                identifiers=(accountant.account_id,),
                expected=running_check,
                actual=accountant.cash_margin_ledger.cash_balance,
                severity=ReconciliationSeverity.ERROR,
                message="CashMarginLedger cash_balance diverges from sum of cash_entries.",
            )

        # 4. CASH_TO_FEE
        cash_fee_sum = sum(
            (abs(e.cash_delta) for e in cash_entries if e.kind in _FEE_CASH_KINDS),
            _ZERO,
        )
        fill_fee_sum = sum((e.total_fees for e in ofl if e.fill_id is not None), _ZERO)
        # Note: AUTO_SQUARED_OFF_PRE_EXPIRY executes an actual fill already inside OrderFillLedger
        non_fill_settle_fees = sum(
            (
                s.settlement_fee_and_tax
                for s in settlements
                if s.outcome_kind != SettlementOutcomeKind.AUTO_SQUARED_OFF_PRE_EXPIRY
            ),
            _ZERO,
        )
        exp_cash_fees = fill_fee_sum + non_fill_settle_fees
        if cash_fee_sum != exp_cash_fees or (
            cash_fee_sum != accountant.cash_margin_ledger.cumulative_fees_charged
        ):
            _add_finding(
                pair=ReconciliationPairKind.CASH_TO_FEE,
                ledgers=("CashMarginLedger", "OrderFillLedger"),
                identifiers=(accountant.account_id,),
                expected=exp_cash_fees,
                actual=cash_fee_sum,
                severity=ReconciliationSeverity.ERROR,
                message=(
                    f"CashLedger fee outflow ({cash_fee_sum}) disagrees with fill + settlement "
                    f"fees ({exp_cash_fees})."
                ),
            )
        allocated_realized_fees = sum(
            (
                t.open_fee_allocated + t.close_fee_allocated
                for t in trades
                if t.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}
            ),
            _ZERO,
        )
        unallocated_open_lot_fees = sum(
            (lot.remaining_entry_fee_allocated for lot in open_lots), _ZERO
        )
        if allocated_realized_fees + unallocated_open_lot_fees != cash_fee_sum:
            _add_finding(
                pair=ReconciliationPairKind.CASH_TO_FEE,
                ledgers=("CashMarginLedger", "TradeLedger"),
                identifiers=(accountant.account_id,),
                expected=cash_fee_sum,
                actual=allocated_realized_fees + unallocated_open_lot_fees,
                severity=ReconciliationSeverity.ERROR,
                message=(
                    f"Fee allocation conservation broken: realized ({allocated_realized_fees}) "
                    f"+ open_lots ({unallocated_open_lot_fees}) != cash_fees ({cash_fee_sum})."
                ),
            )

        # 5. MARGIN_TO_POSITION
        latest_m = accountant.latest_margin
        if latest_m is not None:
            exp_blocked = min(
                max(_ZERO, accountant.cash_margin_ledger.cash_balance),
                latest_m.blocked_collateral,
            )
            actual_blocked = accountant.cash_margin_ledger.blocked_collateral
            if actual_blocked != exp_blocked:
                _add_finding(
                    pair=ReconciliationPairKind.MARGIN_TO_POSITION,
                    ledgers=("CashMarginLedger", "PositionLedger"),
                    identifiers=(latest_m.schedule_id,),
                    expected=exp_blocked,
                    actual=actual_blocked,
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Blocked collateral ({actual_blocked}) disagrees with margin snapshot "
                        f"({exp_blocked})."
                    ),
                )
            for p_open in accountant.position_ledger.open_positions:
                if p_open.canonical_instrument_id not in latest_m.per_instrument_initial_margin:
                    _add_finding(
                        pair=ReconciliationPairKind.MARGIN_TO_POSITION,
                        ledgers=("MarginSnapshot", "PositionLedger"),
                        identifiers=(p_open.canonical_instrument_id,),
                        expected=Decimal("1"),
                        actual=_ZERO,
                        severity=ReconciliationSeverity.WARNING,
                        message=(
                            f"Open contract '{p_open.canonical_instrument_id}' absent from latest "
                            f"margin snapshot '{latest_m.schedule_id}' (re-evaluate margin)."
                        ),
                    )
        elif any(p.short_quantity > _ZERO for p in accountant.position_ledger.open_positions):
            _add_finding(
                pair=ReconciliationPairKind.MARGIN_TO_POSITION,
                ledgers=("MarginSnapshot", "PositionLedger"),
                identifiers=(accountant.account_id,),
                expected=Decimal("1"),
                actual=_ZERO,
                severity=ReconciliationSeverity.WARNING,
                message="Short option position(s) exist without a margin evaluation snapshot.",
            )

        # 6. EXPIRY_TO_POSITION
        trade_ids_set = {t.trade_id for t in trades}
        for srec in settlements:
            cid = srec.canonical_instrument_id
            pos_opt = pos_by_id.get(cid)
            if srec.outcome_kind == SettlementOutcomeKind.UNSETTLED_MISSING_PRICE:
                _add_finding(
                    pair=ReconciliationPairKind.EXPIRY_TO_POSITION,
                    ledgers=("PositionLedger", "CashMarginLedger"),
                    identifiers=(srec.settlement_id, cid),
                    expected=_ZERO,
                    actual=pos_opt.net_quantity if pos_opt else _ZERO,
                    severity=ReconciliationSeverity.WARNING,
                    message=f"Expired contract '{cid}' remains UNSETTLED_MISSING_PRICE.",
                )
                continue

            if (
                pos_opt is None
                or pos_opt.net_quantity != _ZERO
                or pos_opt.status == PortfolioPositionStatus.OPEN
            ):
                _add_finding(
                    pair=ReconciliationPairKind.EXPIRY_TO_POSITION,
                    ledgers=("PositionLedger", "TradeLedger"),
                    identifiers=(srec.settlement_id, cid),
                    expected=_ZERO,
                    actual=pos_opt.net_quantity if pos_opt else _ZERO,
                    severity=ReconciliationSeverity.ERROR,
                    message=(
                        f"Settled contract '{cid}' still appears open/non-zero in PositionLedger."
                    ),
                )
            for tid in srec.trade_ids:
                if tid not in trade_ids_set:
                    _add_finding(
                        pair=ReconciliationPairKind.EXPIRY_TO_POSITION,
                        ledgers=("PositionLedger", "TradeLedger"),
                        identifiers=(srec.settlement_id, tid),
                        expected=Decimal("1"),
                        actual=_ZERO,
                        severity=ReconciliationSeverity.ERROR,
                        message=(
                            f"Settlement '{srec.settlement_id}' references missing trade '{tid}'."
                        ),
                    )
            if srec.outcome_kind != SettlementOutcomeKind.AUTO_SQUARED_OFF_PRE_EXPIRY:
                cash_sum_for_settle = _ZERO
                for ceid in srec.cash_entry_ids:
                    if ceid not in cash_by_id:
                        _add_finding(
                            pair=ReconciliationPairKind.EXPIRY_TO_POSITION,
                            ledgers=("PositionLedger", "CashMarginLedger"),
                            identifiers=(srec.settlement_id, ceid),
                            expected=Decimal("1"),
                            actual=_ZERO,
                            severity=ReconciliationSeverity.ERROR,
                            message=(
                                f"Settlement '{srec.settlement_id}' "
                                f"references missing cash entry '{ceid}'."
                            ),
                        )
                    else:
                        cash_sum_for_settle += cash_by_id[ceid].cash_delta
                if cash_sum_for_settle != srec.net_settlement_cash_flow:
                    _add_finding(
                        pair=ReconciliationPairKind.EXPIRY_TO_POSITION,
                        ledgers=("PositionLedger", "CashMarginLedger"),
                        identifiers=(srec.settlement_id, cid),
                        expected=srec.net_settlement_cash_flow,
                        actual=cash_sum_for_settle,
                        severity=ReconciliationSeverity.ERROR,
                        message=(
                            f"Settlement '{srec.settlement_id}' net cash "
                            f"({srec.net_settlement_cash_flow}) "
                            f"disagrees with posted cash entries ({cash_sum_for_settle})."
                        ),
                    )

    is_reconciled = not any(f.severity == ReconciliationSeverity.ERROR for f in findings)
    digest = compute_accounting_sha256(
        {
            "reconciled_at_utc": ts,
            "is_reconciled": is_reconciled,
            "findings": [f.model_dump(mode="json") for f in findings],
        }
    )
    report = ReconciliationReport(
        reconciled_at_utc=ts,
        is_reconciled=is_reconciled,
        checked_pairs=tuple(ReconciliationPairKind),
        findings=tuple(findings),
        report_sha256=digest,
    )
    if strict_flag and not report.is_reconciled:
        err_msgs = "; ".join(
            f.message for f in findings if f.severity == ReconciliationSeverity.ERROR
        )
        raise ReconciliationMismatchError(f"Four-ledger reconciliation failed: {err_msgs}")
    return report

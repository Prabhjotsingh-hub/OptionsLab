"""Deterministic FIFO and specific-lot matching engine with zero-drift fee allocation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from backtesting.accounting._common import (
    MAX_OPEN_LOTS,
    isolated_accounting_decimal_context,
    quantize_paise,
    validate_accounting_currency,
    validate_accounting_id,
    validate_accounting_non_negative_decimal,
    validate_accounting_optional_id,
    validate_accounting_positive_decimal,
    validate_accounting_utc,
)
from backtesting.accounting.enums import (
    LotMatchingMethod,
    LotStatus,
    OverClosePolicy,
    TradeKind,
)
from backtesting.accounting.exceptions import (
    AccountingResourceLimitError,
    AccountingValidationError,
    LotMatchingError,
)
from backtesting.accounting.models import OpenTradeLot, TradeLedgerEntry
from backtesting.execution.enums import OrderSide

__all__ = ["FIFOLotMatcher"]

_ZERO = Decimal("0")


class FIFOLotMatcher:
    """Deterministic FIFO & specific-lot matching engine isolating contracts and multipliers."""

    def __init__(
        self,
        *,
        matching_method: LotMatchingMethod = LotMatchingMethod.FIFO,
        over_close_policy: OverClosePolicy = OverClosePolicy.SPLIT_INTO_REVERSAL,
    ) -> None:
        if not isinstance(matching_method, LotMatchingMethod):
            raise AccountingValidationError("matching_method must be LotMatchingMethod.")
        if not isinstance(over_close_policy, OverClosePolicy):
            raise AccountingValidationError("over_close_policy must be OverClosePolicy.")
        self._matching_method = matching_method
        self._over_close_policy = over_close_policy
        self._open_lots_by_inst: dict[str, list[OpenTradeLot]] = {}
        self._closed_lots: list[OpenTradeLot] = []
        self._all_lots: dict[str, OpenTradeLot] = {}
        self._seen_open_fill_ids: set[str] = set()
        self._instrument_meta: dict[str, tuple[str, Decimal]] = {}
        self._next_lot_seq: int = 0
        self._next_trade_seq: int = 0

    @property
    def matching_method(self) -> LotMatchingMethod:
        """Return configured lot-matching discipline."""
        return self._matching_method

    @property
    def over_close_policy(self) -> OverClosePolicy:
        """Return configured policy when closing quantity exceeds open position."""
        return self._over_close_policy

    def open_lots_for_instrument(self, canonical_instrument_id: str) -> tuple[OpenTradeLot, ...]:
        """Return active open/partially-closed lots in FIFO order for `canonical_instrument_id`."""
        cid = validate_accounting_id(canonical_instrument_id, "canonical_instrument_id")
        return tuple(self._open_lots_by_inst.get(cid, ()))

    def all_open_lots(self) -> tuple[OpenTradeLot, ...]:
        """Return all active open lots ordered deterministically by `(instrument, sequence)`."""
        ordered: list[OpenTradeLot] = []
        for cid in sorted(self._open_lots_by_inst):
            ordered.extend(self._open_lots_by_inst[cid])
        return tuple(ordered)

    def _select_candidate_indices(
        self,
        *,
        open_lots: Sequence[OpenTradeLot],
        canonical_instrument_id: str,
        specific_lot_ids: Sequence[str] | None,
        close_target_qty: Decimal,
    ) -> list[int]:
        if self._matching_method == LotMatchingMethod.FIFO:
            if specific_lot_ids is not None:
                raise LotMatchingError("specific_lot_ids provided while LotMatchingMethod is FIFO.")
            return list(range(len(open_lots)))

        if specific_lot_ids is None or len(specific_lot_ids) == 0:
            raise LotMatchingError(
                "LotMatchingMethod.SPECIFIC_LOT requires explicit non-empty specific_lot_ids."
            )
        lot_pos_by_id = {lot.lot_id: idx for idx, lot in enumerate(open_lots)}
        selected_indices: list[int] = []
        seen: set[str] = set()
        avail_sum = _ZERO
        for raw_lid in specific_lot_ids:
            lid = validate_accounting_id(raw_lid, "specific_lot_id")
            if lid in seen:
                raise LotMatchingError(f"Duplicate specific_lot_id '{lid}' specified.")
            idx = lot_pos_by_id.get(lid)
            if idx is None:
                raise LotMatchingError(
                    f"Specific lot '{lid}' is not open on contract '{canonical_instrument_id}'."
                )
            seen.add(lid)
            selected_indices.append(idx)
            avail_sum += open_lots[idx].remaining_quantity

        if avail_sum < close_target_qty:
            raise LotMatchingError(
                f"Selected specific_lot_ids quantity ({avail_sum}) insufficient to close "
                f"target quantity ({close_target_qty})."
            )
        return selected_indices

    def process_fill(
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
        is_expiry_settlement: bool = False,
        specific_lot_ids: Sequence[str] | None = None,
    ) -> tuple[TradeLedgerEntry, ...]:
        """Match or open FIFO/specific lots cleanly for one accepted fill or settlement."""
        clean_fid = validate_accounting_id(fill_id, "fill_id")
        clean_cid = validate_accounting_id(canonical_instrument_id, "canonical_instrument_id")
        clean_uid = validate_accounting_id(underlying_id, "underlying_id")
        clean_qty = validate_accounting_positive_decimal(quantity, "quantity")
        clean_px = validate_accounting_non_negative_decimal(price, "price")
        clean_mult = validate_accounting_positive_decimal(
            contract_multiplier, "contract_multiplier"
        )
        clean_fee = validate_accounting_non_negative_decimal(fee_amount, "fee_amount")
        clean_ccy = validate_accounting_currency(currency, "currency")
        clean_ts = validate_accounting_utc(timestamp_utc, "timestamp_utc")
        clean_sched = validate_accounting_optional_id(fee_schedule_id, "fee_schedule_id")
        clean_prov = validate_accounting_id(provenance, "provenance", max_length=256)

        if not isinstance(side, OrderSide):
            raise AccountingValidationError("side must be OrderSide.")
        if clean_fid in self._seen_open_fill_ids:
            raise LotMatchingError(f"Duplicate fill_id '{clean_fid}' rejected by lot matcher.")

        prior_meta = self._instrument_meta.get(clean_cid)
        if prior_meta is not None:
            prior_ccy, prior_mult = prior_meta
            if prior_ccy != clean_ccy:
                raise LotMatchingError(
                    f"Currency mismatch on '{clean_cid}': "
                    f"expected '{prior_ccy}', got '{clean_ccy}'."
                )
            if prior_mult != clean_mult:
                raise LotMatchingError(
                    f"Contract multiplier mismatch on '{clean_cid}': expected {prior_mult}, "
                    f"got {clean_mult}."
                )

        existing = self._open_lots_by_inst.get(clean_cid, [])
        active_side = existing[0].side_opened if existing else None

        # Validate atomically BEFORE mutating internal state
        total_open_qty = sum((lot.remaining_quantity for lot in existing), _ZERO)
        is_closing = active_side is not None and active_side != side
        if not is_closing and specific_lot_ids is not None:
            raise LotMatchingError("specific_lot_ids only allowed when closing an open position.")

        if (
            is_closing
            and clean_qty > total_open_qty
            and (self._over_close_policy == OverClosePolicy.REJECT_OVERCLOSE)
        ):
            raise LotMatchingError(
                f"Over-closing rejected on '{clean_cid}': close qty ({clean_qty}) > "
                f"open qty ({total_open_qty})."
            )

        total_open_count = sum(len(v) for v in self._open_lots_by_inst.values())
        if not is_closing and total_open_count >= MAX_OPEN_LOTS:
            raise AccountingResourceLimitError(
                f"Active open lots ({total_open_count}) exceeds MAX_OPEN_LOTS ({MAX_OPEN_LOTS})."
            )

        trades: list[TradeLedgerEntry] = []

        with isolated_accounting_decimal_context():
            if not is_closing:
                lot_seq = self._next_lot_seq
                new_lot = OpenTradeLot(
                    lot_id=f"lot_{clean_fid}_{lot_seq}",
                    lot_sequence=lot_seq,
                    canonical_instrument_id=clean_cid,
                    underlying_id=clean_uid,
                    side_opened=side,
                    original_quantity=clean_qty,
                    remaining_quantity=clean_qty,
                    entry_price=clean_px,
                    contract_multiplier=clean_mult,
                    entry_fee_allocated=clean_fee,
                    remaining_entry_fee_allocated=clean_fee,
                    opened_at_utc=clean_ts,
                    open_fill_id=clean_fid,
                    fee_schedule_id=clean_sched,
                    currency=clean_ccy,
                    status=LotStatus.OPEN,
                )
                trade_seq = self._next_trade_seq
                open_trade = TradeLedgerEntry(
                    trade_id=f"trd_{clean_fid}_{trade_seq}",
                    trade_sequence=trade_seq,
                    trade_kind=TradeKind.OPEN,
                    matching_method=self._matching_method,
                    canonical_instrument_id=clean_cid,
                    underlying_id=clean_uid,
                    opened_side=side,
                    closed_lot_id=None,
                    open_fill_id=clean_fid,
                    close_fill_id=None,
                    matched_quantity=clean_qty,
                    contract_multiplier=clean_mult,
                    entry_price=clean_px,
                    exit_price=None,
                    gross_realized_pnl=_ZERO,
                    open_fee_allocated=clean_fee,
                    close_fee_allocated=_ZERO,
                    net_realized_pnl=_ZERO,
                    currency=clean_ccy,
                    event_timestamp_utc=clean_ts,
                    provenance=clean_prov,
                )
                self._next_lot_seq += 1
                self._next_trade_seq += 1
                self._open_lots_by_inst.setdefault(clean_cid, []).append(new_lot)
                self._all_lots[new_lot.lot_id] = new_lot
                self._instrument_meta[clean_cid] = (clean_ccy, clean_mult)
                self._seen_open_fill_ids.add(clean_fid)
                return (open_trade,)

            # Opposite side: match against open lots
            close_target_qty = min(clean_qty, total_open_qty)
            selected_indices = self._select_candidate_indices(
                open_lots=existing,
                canonical_instrument_id=clean_cid,
                specific_lot_ids=specific_lot_ids,
                close_target_qty=close_target_qty,
            )

            reversal_qty = clean_qty - close_target_qty
            if reversal_qty > _ZERO:
                total_close_fee_pool = min(
                    clean_fee, quantize_paise((clean_fee * close_target_qty) / clean_qty)
                )
                reversal_fee = clean_fee - total_close_fee_pool
            else:
                total_close_fee_pool = clean_fee
                reversal_fee = _ZERO

            updated_lots = list(existing)
            rem_to_match = close_target_qty
            rem_close_fee = total_close_fee_pool
            closed_trade_kind = (
                TradeKind.EXPIRY_SETTLEMENT if is_expiry_settlement else TradeKind.CLOSE
            )

            for idx in selected_indices:
                if rem_to_match <= _ZERO:
                    break
                lot = updated_lots[idx]
                m_qty = min(lot.remaining_quantity, rem_to_match)

                if m_qty == lot.remaining_quantity:
                    open_fee_alloc = lot.remaining_entry_fee_allocated
                    new_rem_entry_fee = _ZERO
                    new_rem_qty = _ZERO
                    new_status = (
                        LotStatus.EXPIRED
                        if is_expiry_settlement and clean_px == _ZERO
                        else (
                            LotStatus.EXERCISED
                            if is_expiry_settlement and lot.side_opened == OrderSide.BUY
                            else (
                                LotStatus.ASSIGNED
                                if is_expiry_settlement and lot.side_opened == OrderSide.SELL
                                else LotStatus.CLOSED
                            )
                        )
                    )
                else:
                    open_fee_alloc = min(
                        lot.remaining_entry_fee_allocated,
                        quantize_paise(
                            (lot.remaining_entry_fee_allocated * m_qty) / lot.remaining_quantity
                        ),
                    )
                    new_rem_entry_fee = lot.remaining_entry_fee_allocated - open_fee_alloc
                    new_rem_qty = lot.remaining_quantity - m_qty
                    new_status = LotStatus.PARTIALLY_CLOSED

                if rem_to_match == m_qty:
                    close_fee_alloc = rem_close_fee
                    rem_close_fee = _ZERO
                else:
                    raw_cfee = quantize_paise((total_close_fee_pool * m_qty) / close_target_qty)
                    close_fee_alloc = min(raw_cfee, rem_close_fee)
                    rem_close_fee -= close_fee_alloc

                if lot.side_opened == OrderSide.BUY:
                    gross_pnl = (clean_px - lot.entry_price) * lot.contract_multiplier * m_qty
                else:
                    gross_pnl = (lot.entry_price - clean_px) * lot.contract_multiplier * m_qty
                net_pnl = gross_pnl - open_fee_alloc - close_fee_alloc

                updated_lot = lot.model_copy(
                    update={
                        "remaining_quantity": new_rem_qty,
                        "remaining_entry_fee_allocated": new_rem_entry_fee,
                        "status": new_status,
                    }
                )
                updated_lots[idx] = updated_lot
                self._all_lots[updated_lot.lot_id] = updated_lot
                if new_rem_qty == _ZERO:
                    self._closed_lots.append(updated_lot)

                trade_seq = self._next_trade_seq
                self._next_trade_seq += 1
                trades.append(
                    TradeLedgerEntry(
                        trade_id=f"trd_{clean_fid}_{trade_seq}",
                        trade_sequence=trade_seq,
                        trade_kind=closed_trade_kind,
                        matching_method=self._matching_method,
                        canonical_instrument_id=clean_cid,
                        underlying_id=clean_uid,
                        opened_side=lot.side_opened,
                        closed_lot_id=lot.lot_id,
                        open_fill_id=lot.open_fill_id,
                        close_fill_id=clean_fid,
                        matched_quantity=m_qty,
                        contract_multiplier=lot.contract_multiplier,
                        entry_price=lot.entry_price,
                        exit_price=clean_px,
                        gross_realized_pnl=gross_pnl,
                        open_fee_allocated=open_fee_alloc,
                        close_fee_allocated=close_fee_alloc,
                        net_realized_pnl=net_pnl,
                        currency=clean_ccy,
                        event_timestamp_utc=clean_ts,
                        provenance=clean_prov,
                    )
                )
                rem_to_match -= m_qty

            surviving = [lot for lot in updated_lots if lot.remaining_quantity > _ZERO]

            if reversal_qty > _ZERO:
                lot_seq = self._next_lot_seq
                self._next_lot_seq += 1
                rev_lot = OpenTradeLot(
                    lot_id=f"lot_{clean_fid}_{lot_seq}",
                    lot_sequence=lot_seq,
                    canonical_instrument_id=clean_cid,
                    underlying_id=clean_uid,
                    side_opened=side,
                    original_quantity=reversal_qty,
                    remaining_quantity=reversal_qty,
                    entry_price=clean_px,
                    contract_multiplier=clean_mult,
                    entry_fee_allocated=reversal_fee,
                    remaining_entry_fee_allocated=reversal_fee,
                    opened_at_utc=clean_ts,
                    open_fill_id=clean_fid,
                    fee_schedule_id=clean_sched,
                    currency=clean_ccy,
                    status=LotStatus.OPEN,
                )
                surviving.append(rev_lot)
                self._all_lots[rev_lot.lot_id] = rev_lot

                rev_trade_seq = self._next_trade_seq
                self._next_trade_seq += 1
                trades.append(
                    TradeLedgerEntry(
                        trade_id=f"trd_{clean_fid}_{rev_trade_seq}",
                        trade_sequence=rev_trade_seq,
                        trade_kind=TradeKind.REVERSAL_OPEN,
                        matching_method=self._matching_method,
                        canonical_instrument_id=clean_cid,
                        underlying_id=clean_uid,
                        opened_side=side,
                        closed_lot_id=None,
                        open_fill_id=clean_fid,
                        close_fill_id=None,
                        matched_quantity=reversal_qty,
                        contract_multiplier=clean_mult,
                        entry_price=clean_px,
                        exit_price=None,
                        gross_realized_pnl=_ZERO,
                        open_fee_allocated=reversal_fee,
                        close_fee_allocated=_ZERO,
                        net_realized_pnl=_ZERO,
                        currency=clean_ccy,
                        event_timestamp_utc=clean_ts,
                        provenance=clean_prov,
                    )
                )

            self._open_lots_by_inst[clean_cid] = surviving
            self._instrument_meta[clean_cid] = (clean_ccy, clean_mult)
            self._seen_open_fill_ids.add(clean_fid)
            return tuple(trades)

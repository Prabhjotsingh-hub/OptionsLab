"""Idempotent options expiry & settlement engine (CASH and PHYSICAL modes)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from backtesting.accounting._common import (
    isolated_accounting_decimal_context,
    quantize_paise,
    validate_accounting_non_negative_decimal,
    validate_accounting_utc,
)
from backtesting.accounting.enums import (
    PhysicalExpirySettlementMode,
    SettlementOutcomeKind,
)
from backtesting.accounting.exceptions import SettlementError
from backtesting.accounting.lots import FIFOLotMatcher
from backtesting.accounting.models import (
    ExpirySettlementRecord,
    PositionSnapshot,
    TradeLedgerEntry,
)
from backtesting.execution.enums import FeeChargeBasis, OrderSide
from backtesting.execution.fees import VersionedFeeSchedule, calculate_transaction_costs
from core.enums import PositionDirection, SettlementType
from core.payoff import calculate_contract_expiry_payoff, calculate_intrinsic_value_per_unit
from market_data.historical.contracts import HistoricalOptionContract

__all__ = ["process_contract_expiry_settlement"]

_ZERO = Decimal("0")


def process_contract_expiry_settlement(
    *,
    contract: HistoricalOptionContract,
    position: PositionSnapshot,
    lot_matcher: FIFOLotMatcher,
    settle_utc: datetime,
    settlement_spot_price: Decimal | None,
    spot_available_at_utc: datetime | None = None,
    spot_provenance: str = "exchange_expiry_settlement",
    physical_mode: PhysicalExpirySettlementMode = (
        PhysicalExpirySettlementMode.PHYSICAL_DELIVERY_T1_AUCTION_SETTLEMENT
    ),
    exercise_fee_schedule: VersionedFeeSchedule | None = None,
    physical_delivery_fee_rate: Decimal = Decimal("0"),
) -> tuple[ExpirySettlementRecord, tuple[TradeLedgerEntry, ...]]:
    """Compute and apply causal options expiry settlement across open FIFO lots.

    Returns `(ExpirySettlementRecord, closed_trades)`.
    Raises `SettlementError` on premature expiry settlement or lookahead settlement spot leakage.
    Handles missing settlement price explicitly by returning `UNSETTLED_MISSING_PRICE`.
    """
    if not isinstance(contract, HistoricalOptionContract):
        raise SettlementError("contract must be HistoricalOptionContract.")
    if not isinstance(position, PositionSnapshot):
        raise SettlementError("position must be PositionSnapshot.")
    if contract.canonical_contract_id != position.canonical_instrument_id:
        raise SettlementError("Contract canonical_contract_id disagrees with position.")
    ts = validate_accounting_utc(settle_utc, "settle_utc")
    clean_delivery_rate = validate_accounting_non_negative_decimal(
        physical_delivery_fee_rate, "physical_delivery_fee_rate"
    )

    if position.expiration_date > ts.date():
        raise SettlementError(
            f"Cannot settle contract '{contract.canonical_contract_id}' at {ts.date()} "
            f"prior to expiration_date {position.expiration_date}."
        )
    if spot_available_at_utc is not None:
        avail = validate_accounting_utc(spot_available_at_utc, "spot_available_at_utc")
        if avail > ts:
            raise SettlementError(
                f"Settlement spot lookahead violation: available_at_utc ({avail.isoformat()}) "
                f"> settle_utc ({ts.isoformat()})."
            )

    cid = contract.canonical_contract_id
    settle_id = f"settle_{cid}_{contract.expiration_date.isoformat()}"
    net_qty = position.net_quantity

    if settlement_spot_price is None:
        return (
            ExpirySettlementRecord(
                settlement_id=settle_id,
                canonical_instrument_id=cid,
                expiration_date=contract.expiration_date,
                settlement_type=contract.settlement_type,
                physical_mode=(
                    physical_mode.value
                    if contract.settlement_type == SettlementType.PHYSICAL
                    else None
                ),
                outcome_kind=SettlementOutcomeKind.UNSETTLED_MISSING_PRICE,
                settled_quantity=_ZERO,
                settlement_spot_price=None,
                intrinsic_per_unit=_ZERO,
                gross_settlement_cash_flow=_ZERO,
                settlement_fee_and_tax=_ZERO,
                net_settlement_cash_flow=_ZERO,
                fee_schedule_id=(
                    exercise_fee_schedule.schedule_id if exercise_fee_schedule else None
                ),
                currency=contract.currency,
                settled_at_utc=ts,
                spot_provenance="missing_settlement_spot",
                warnings=(f"UNSETTLED_OBLIGATION: missing settlement spot for '{cid}' at expiry.",),
            ),
            (),
        )

    clean_spot = validate_accounting_non_negative_decimal(
        settlement_spot_price, "settlement_spot_price"
    )
    if net_qty == _ZERO:
        return (
            ExpirySettlementRecord(
                settlement_id=settle_id,
                canonical_instrument_id=cid,
                expiration_date=contract.expiration_date,
                settlement_type=contract.settlement_type,
                physical_mode=(
                    physical_mode.value
                    if contract.settlement_type == SettlementType.PHYSICAL
                    else None
                ),
                outcome_kind=SettlementOutcomeKind.EXPIRED_WORTHLESS,
                settled_quantity=_ZERO,
                settlement_spot_price=clean_spot,
                intrinsic_per_unit=_ZERO,
                gross_settlement_cash_flow=_ZERO,
                settlement_fee_and_tax=_ZERO,
                net_settlement_cash_flow=_ZERO,
                fee_schedule_id=None,
                currency=contract.currency,
                settled_at_utc=ts,
                spot_provenance=spot_provenance,
            ),
            (),
        )

    core_contract = contract.to_option_contract()
    abs_qty = abs(net_qty)
    direction = PositionDirection.LONG if net_qty > _ZERO else PositionDirection.SHORT
    intrinsic = calculate_intrinsic_value_per_unit(
        contract.option_type, contract.strike_price, clean_spot
    )
    signed_payoff = calculate_contract_expiry_payoff(
        core_contract, expiry_price=clean_spot, quantity=abs_qty, direction=direction
    )
    close_side = OrderSide.SELL if net_qty > _ZERO else OrderSide.BUY

    settle_fee = _ZERO
    fee_sid: str | None = None
    warnings: list[str] = []

    with isolated_accounting_decimal_context():
        if intrinsic == _ZERO:
            outcome = SettlementOutcomeKind.EXPIRED_WORTHLESS
        elif contract.settlement_type == SettlementType.CASH:
            outcome = (
                SettlementOutcomeKind.CASH_SETTLED_EXERCISED
                if net_qty > _ZERO
                else SettlementOutcomeKind.CASH_SETTLED_ASSIGNED
            )
            if net_qty > _ZERO and exercise_fee_schedule is not None:
                fee_sid = exercise_fee_schedule.schedule_id
                settle_notional = clean_spot * contract.contract_multiplier * abs_qty
                cost = calculate_transaction_costs(
                    schedule=exercise_fee_schedule,
                    trade_date=contract.expiration_date,
                    side=OrderSide.BUY,  # Holder exercise triggers Option Exercise STT
                    currency=contract.currency,
                    premium_turnover=abs(signed_payoff),
                    filled_quantity=abs_qty,
                    fee_basis=FeeChargeBasis.OPTION_EXERCISE_SETTLEMENT,
                    settlement_notional=settle_notional,
                )
                settle_fee = cost.total_charges
        else:
            # SettlementType.PHYSICAL: ITM option settles into T+1 equivalent cash obligation
            outcome = SettlementOutcomeKind.PHYSICAL_DELIVERY_T1_LIQUIDATED
            warnings.append(
                "PHYSICAL_DELIVERY_T1_CASH_REPRESENTATION: "
                "equity assignment represented via cash ledger."
            )
            delivery_notional = clean_spot * contract.contract_multiplier * abs_qty
            if clean_delivery_rate > _ZERO:
                settle_fee = quantize_paise(delivery_notional * clean_delivery_rate)

        trades = lot_matcher.process_fill(
            fill_id=settle_id,
            canonical_instrument_id=cid,
            underlying_id=contract.underlying_instrument_id,
            side=close_side,
            quantity=abs_qty,
            price=intrinsic,
            contract_multiplier=contract.contract_multiplier,
            fee_amount=settle_fee,
            currency=contract.currency,
            timestamp_utc=ts,
            fee_schedule_id=fee_sid,
            provenance=f"expiry_settlement:{outcome.value}",
            is_expiry_settlement=True,
        )
        net_cf = signed_payoff - settle_fee

    rec = ExpirySettlementRecord(
        settlement_id=settle_id,
        canonical_instrument_id=cid,
        expiration_date=contract.expiration_date,
        settlement_type=contract.settlement_type,
        physical_mode=(
            physical_mode.value if contract.settlement_type == SettlementType.PHYSICAL else None
        ),
        outcome_kind=outcome,
        settled_quantity=abs_qty,
        settlement_spot_price=clean_spot,
        intrinsic_per_unit=intrinsic,
        gross_settlement_cash_flow=signed_payoff,
        settlement_fee_and_tax=settle_fee,
        net_settlement_cash_flow=net_cf,
        fee_schedule_id=fee_sid,
        currency=contract.currency,
        settled_at_utc=ts,
        spot_provenance=spot_provenance,
        trade_ids=tuple(t.trade_id for t in trades),
        warnings=tuple(warnings),
    )
    return rec, trades

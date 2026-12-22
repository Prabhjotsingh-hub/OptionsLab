"""Immutable Pydantic v2 domain models for four-ledger accounting and settlement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from backtesting.accounting._common import (
    MAX_ACCOUNTING_POSITIONS,
    MAX_LEDGER_RECORDS,
    MAX_OPEN_LOTS,
    MAX_RECONCILIATION_FINDINGS,
    freeze_accounting_metadata,
    isolated_accounting_decimal_context,
    validate_accounting_bool,
    validate_accounting_currency,
    validate_accounting_date,
    validate_accounting_decimal,
    validate_accounting_id,
    validate_accounting_int,
    validate_accounting_non_negative_decimal,
    validate_accounting_optional_id,
    validate_accounting_positive_decimal,
    validate_accounting_unit_decimal,
    validate_accounting_utc,
)
from backtesting.accounting.enums import (
    AccountingEventKind,
    CashEntryKind,
    LotMatchingMethod,
    LotStatus,
    MarginBreachState,
    MarginModelKind,
    MarkFreshnessStatus,
    MarkPriceBasis,
    ReconciliationPairKind,
    ReconciliationSeverity,
    SettlementOutcomeKind,
    TradeKind,
)
from backtesting.accounting.exceptions import (
    AccountingResourceLimitError,
    AccountingValidationError,
)
from backtesting.execution.enums import ExecutionProvenanceFlag, OrderSide, OrderStatus
from core.enums import OptionType, PortfolioPositionStatus, SettlementType

__all__ = [
    "AccountRiskSnapshot",
    "AccountingJournalEvent",
    "AccountingSnapshot",
    "CashLedgerEntry",
    "CollateralMovementEntry",
    "EquityCurvePoint",
    "ExpirySettlementRecord",
    "MarginRequirementSnapshot",
    "MarginScheduleConfig",
    "OpenTradeLot",
    "OrderFillLedgerEntry",
    "PositionMarkRecord",
    "PositionSnapshot",
    "ReconciliationFinding",
    "ReconciliationReport",
    "TradeLedgerEntry",
]

_ZERO = Decimal("0")


def _empty_meta() -> Mapping[str, str]:
    return MappingProxyType({})


def _empty_decimal_map() -> Mapping[str, Decimal]:
    return MappingProxyType({})


def _validate_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = validate_accounting_id(value, field_name).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise AccountingValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise AccountingValidationError(f"{field_name} must be a {enum_cls.__name__} enum or string.")


class OrderFillLedgerEntry(BaseModel):
    """Append-only Order & Fill Ledger entry capturing execution provenance & fees."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entry_id: str
    order_id: str
    fill_id: str | None = None
    canonical_instrument_id: str
    order_status: OrderStatus
    side: OrderSide
    requested_quantity: Decimal
    filled_quantity: Decimal
    remaining_quantity: Decimal
    fill_price: Decimal | None = None
    contract_multiplier: Decimal | None = None
    gross_notional_value: Decimal = Decimal("0")
    total_fees: Decimal = Decimal("0")
    net_cash_impact: Decimal = Decimal("0")
    currency: str
    fee_schedule_id: str | None = None
    report_sha256: str
    event_timestamp_utc: datetime
    provenance_flags: tuple[ExecutionProvenanceFlag, ...] = ()

    @field_validator(
        "entry_id", "order_id", "canonical_instrument_id", "report_sha256", mode="before"
    )
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name))

    @field_validator("fill_id", "fee_schedule_id", mode="before")
    @classmethod
    def _val_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_accounting_optional_id(value, str(info.field_name))

    @field_validator("order_status", mode="before")
    @classmethod
    def _val_ostatus(cls, value: object) -> OrderStatus:
        return _validate_enum(value, OrderStatus, "order_status")

    @field_validator("side", mode="before")
    @classmethod
    def _val_side(cls, value: object) -> OrderSide:
        return _validate_enum(value, OrderSide, "side")

    @field_validator("requested_quantity", mode="before")
    @classmethod
    def _val_req_qty(cls, value: object) -> Decimal:
        return validate_accounting_positive_decimal(value, "requested_quantity")

    @field_validator(
        "filled_quantity",
        "remaining_quantity",
        "gross_notional_value",
        "total_fees",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator("fill_price", "contract_multiplier", mode="before")
    @classmethod
    def _val_opt_pos(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_positive_decimal(value, str(info.field_name))

    @field_validator("net_cash_impact", mode="before")
    @classmethod
    def _val_cash_imp(cls, value: object) -> Decimal:
        return validate_accounting_decimal(value, "net_cash_impact")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator("event_timestamp_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "event_timestamp_utc")

    @model_validator(mode="after")
    def _validate_fill_ledger_invariants(self) -> OrderFillLedgerEntry:
        if self.fill_id is not None:
            if self.filled_quantity <= _ZERO:
                raise AccountingValidationError("Fill entry requires filled_quantity > 0.")
            if self.fill_price is None or self.contract_multiplier is None:
                raise AccountingValidationError(
                    "Fill entry requires fill_price and contract_multiplier."
                )
            with isolated_accounting_decimal_context():
                exp_gross = self.fill_price * self.contract_multiplier * self.filled_quantity
                if self.gross_notional_value != exp_gross:
                    raise AccountingValidationError(
                        f"gross_notional_value ({self.gross_notional_value}) != {exp_gross}."
                    )
                exp_cash = (
                    -(exp_gross + self.total_fees)
                    if self.side == OrderSide.BUY
                    else (exp_gross - self.total_fees)
                )
                if self.net_cash_impact != exp_cash:
                    raise AccountingValidationError(
                        f"net_cash_impact ({self.net_cash_impact}) != {exp_cash}."
                    )
        return self


class OpenTradeLot(BaseModel):
    """Immutable snapshot of a FIFO/specific open option trade lot with remaining fee basis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lot_id: str
    lot_sequence: int
    canonical_instrument_id: str
    underlying_id: str
    side_opened: OrderSide
    original_quantity: Decimal
    remaining_quantity: Decimal
    entry_price: Decimal
    contract_multiplier: Decimal
    entry_fee_allocated: Decimal
    remaining_entry_fee_allocated: Decimal
    opened_at_utc: datetime
    open_fill_id: str
    fee_schedule_id: str | None = None
    currency: str
    status: LotStatus = LotStatus.OPEN

    @field_validator(
        "lot_id", "canonical_instrument_id", "underlying_id", "open_fill_id", mode="before"
    )
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name))

    @field_validator("fee_schedule_id", mode="before")
    @classmethod
    def _val_opt_sid(cls, value: object) -> str | None:
        return validate_accounting_optional_id(value, "fee_schedule_id")

    @field_validator("lot_sequence", mode="before")
    @classmethod
    def _val_seq(cls, value: object) -> int:
        return validate_accounting_int(value, "lot_sequence", minimum=0)

    @field_validator("side_opened", mode="before")
    @classmethod
    def _val_side(cls, value: object) -> OrderSide:
        return _validate_enum(value, OrderSide, "side_opened")

    @field_validator("status", mode="before")
    @classmethod
    def _val_status(cls, value: object) -> LotStatus:
        return _validate_enum(value, LotStatus, "status")

    @field_validator("original_quantity", "contract_multiplier", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_positive_decimal(value, str(info.field_name))

    @field_validator(
        "remaining_quantity",
        "entry_price",
        "entry_fee_allocated",
        "remaining_entry_fee_allocated",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator("opened_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "opened_at_utc")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @model_validator(mode="after")
    def _validate_lot_invariants(self) -> OpenTradeLot:
        if self.remaining_quantity > self.original_quantity:
            raise AccountingValidationError("remaining_quantity cannot exceed original_quantity.")
        if self.remaining_entry_fee_allocated > self.entry_fee_allocated:
            raise AccountingValidationError(
                "remaining_entry_fee_allocated cannot exceed entry_fee_allocated."
            )
        if self.remaining_quantity == _ZERO and self.status in {
            LotStatus.OPEN,
            LotStatus.PARTIALLY_CLOSED,
        }:
            raise AccountingValidationError("Exhausted lot cannot remain OPEN or PARTIALLY_CLOSED.")
        return self


class TradeLedgerEntry(BaseModel):
    """Immutable append-only record of an option open, close, reversal, or settlement trade."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trade_id: str
    trade_sequence: int
    trade_kind: TradeKind
    matching_method: LotMatchingMethod
    canonical_instrument_id: str
    underlying_id: str
    opened_side: OrderSide
    closed_lot_id: str | None = None
    open_fill_id: str
    close_fill_id: str | None = None
    matched_quantity: Decimal
    contract_multiplier: Decimal
    entry_price: Decimal
    exit_price: Decimal | None = None
    gross_realized_pnl: Decimal = Decimal("0")
    open_fee_allocated: Decimal
    close_fee_allocated: Decimal = Decimal("0")
    net_realized_pnl: Decimal = Decimal("0")
    currency: str
    event_timestamp_utc: datetime
    provenance: str

    @field_validator(
        "trade_id",
        "canonical_instrument_id",
        "underlying_id",
        "open_fill_id",
        "provenance",
        mode="before",
    )
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name), max_length=256)

    @field_validator("closed_lot_id", "close_fill_id", mode="before")
    @classmethod
    def _val_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_accounting_optional_id(value, str(info.field_name))

    @field_validator("trade_sequence", mode="before")
    @classmethod
    def _val_seq(cls, value: object) -> int:
        return validate_accounting_int(value, "trade_sequence", minimum=0)

    @field_validator("trade_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> TradeKind:
        return _validate_enum(value, TradeKind, "trade_kind")

    @field_validator("matching_method", mode="before")
    @classmethod
    def _val_meth(cls, value: object) -> LotMatchingMethod:
        return _validate_enum(value, LotMatchingMethod, "matching_method")

    @field_validator("opened_side", mode="before")
    @classmethod
    def _val_side(cls, value: object) -> OrderSide:
        return _validate_enum(value, OrderSide, "opened_side")

    @field_validator("matched_quantity", "contract_multiplier", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_positive_decimal(value, str(info.field_name))

    @field_validator(
        "entry_price",
        "open_fee_allocated",
        "close_fee_allocated",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator("exit_price", mode="before")
    @classmethod
    def _val_opt_nonneg(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_non_negative_decimal(value, "exit_price")

    @field_validator("gross_realized_pnl", "net_realized_pnl", mode="before")
    @classmethod
    def _val_signed_pnl(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator("event_timestamp_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "event_timestamp_utc")

    @model_validator(mode="after")
    def _validate_trade_invariants(self) -> TradeLedgerEntry:
        with isolated_accounting_decimal_context():
            if self.trade_kind in {TradeKind.CLOSE, TradeKind.EXPIRY_SETTLEMENT}:
                if self.exit_price is None or self.closed_lot_id is None:
                    raise AccountingValidationError(
                        "Closing/settlement trade requires closed_lot_id and exit_price."
                    )
                if self.opened_side == OrderSide.BUY:
                    exp_gross = (
                        (self.exit_price - self.entry_price)
                        * self.contract_multiplier
                        * self.matched_quantity
                    )
                else:
                    exp_gross = (
                        (self.entry_price - self.exit_price)
                        * self.contract_multiplier
                        * self.matched_quantity
                    )
                if self.gross_realized_pnl != exp_gross:
                    raise AccountingValidationError(
                        f"gross_realized_pnl ({self.gross_realized_pnl}) != {exp_gross}."
                    )
                exp_net = exp_gross - self.open_fee_allocated - self.close_fee_allocated
                if self.net_realized_pnl != exp_net:
                    raise AccountingValidationError(
                        f"net_realized_pnl ({self.net_realized_pnl}) != {exp_net}."
                    )
            else:
                if self.gross_realized_pnl != _ZERO or self.net_realized_pnl != _ZERO:
                    raise AccountingValidationError(
                        "OPEN/REVERSAL_OPEN trade must have zero realized P&L."
                    )
        return self


class PositionMarkRecord(BaseModel):
    """Causal non-fabricated option valuation mark with explicit provenance and freshness."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    mark_price: Decimal | None = None
    mark_basis: MarkPriceBasis
    mark_freshness: MarkFreshnessStatus
    mark_timestamp_utc: datetime | None = None
    available_at_utc: datetime | None = None
    underlying_spot_price: Decimal | None = None
    source_label: str
    warnings: tuple[str, ...] = ()

    @field_validator("canonical_instrument_id", "source_label", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name), max_length=256)

    @field_validator("mark_price", mode="before")
    @classmethod
    def _val_opt_nonneg(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_non_negative_decimal(value, "mark_price")

    @field_validator("underlying_spot_price", mode="before")
    @classmethod
    def _val_opt_pos(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_positive_decimal(value, "underlying_spot_price")

    @field_validator("mark_basis", mode="before")
    @classmethod
    def _val_mb(cls, value: object) -> MarkPriceBasis:
        return _validate_enum(value, MarkPriceBasis, "mark_basis")

    @field_validator("mark_freshness", mode="before")
    @classmethod
    def _val_mf(cls, value: object) -> MarkFreshnessStatus:
        return _validate_enum(value, MarkFreshnessStatus, "mark_freshness")

    @field_validator("mark_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_accounting_utc(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_mark_invariants(self) -> PositionMarkRecord:
        if self.mark_basis == MarkPriceBasis.UNAVAILABLE or (
            self.mark_freshness == MarkFreshnessStatus.MISSING
        ):
            if self.mark_price is not None:
                raise AccountingValidationError(
                    "MISSING/UNAVAILABLE mark must preserve mark_price=None without fabrication."
                )
        elif self.mark_price is None:
            raise AccountingValidationError(
                f"Mark basis {self.mark_basis.value} requires explicit non-None mark_price."
            )
        if (
            self.mark_timestamp_utc is not None
            and self.available_at_utc is not None
            and self.mark_timestamp_utc > self.available_at_utc
        ):
            raise AccountingValidationError("mark_timestamp_utc cannot follow available_at_utc.")
        return self


class PositionSnapshot(BaseModel):
    """Immutable Position Ledger state reconciled directly from open lots and trades."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    underlying_id: str
    currency: str
    option_type: OptionType
    strike_price: Decimal
    expiration_date: date
    settlement_type: SettlementType
    contract_multiplier: Decimal
    net_quantity: Decimal
    long_quantity: Decimal
    short_quantity: Decimal
    average_entry_price: Decimal | None = None
    open_lot_ids: tuple[str, ...] = ()
    realized_gross_pnl: Decimal = Decimal("0")
    realized_fees: Decimal = Decimal("0")
    realized_net_pnl: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    mark_price: Decimal | None = None
    mark_basis: MarkPriceBasis = MarkPriceBasis.UNAVAILABLE
    mark_freshness: MarkFreshnessStatus = MarkFreshnessStatus.MISSING
    mark_timestamp_utc: datetime | None = None
    market_value: Decimal = Decimal("0")
    status: PortfolioPositionStatus = PortfolioPositionStatus.OPEN

    @field_validator("canonical_instrument_id", "underlying_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator("option_type", mode="before")
    @classmethod
    def _val_otype(cls, value: object) -> OptionType:
        return _validate_enum(value, OptionType, "option_type")

    @field_validator("settlement_type", mode="before")
    @classmethod
    def _val_stype(cls, value: object) -> SettlementType:
        return _validate_enum(value, SettlementType, "settlement_type")

    @field_validator("strike_price", "contract_multiplier", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_positive_decimal(value, str(info.field_name))

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _val_exp(cls, value: object) -> date:
        return validate_accounting_date(value, "expiration_date")

    @field_validator(
        "net_quantity",
        "realized_gross_pnl",
        "realized_net_pnl",
        "unrealized_pnl",
        "market_value",
        mode="before",
    )
    @classmethod
    def _val_signed_decs(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))

    @field_validator("long_quantity", "short_quantity", "realized_fees", mode="before")
    @classmethod
    def _val_nonneg_decs(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator("average_entry_price", "mark_price", mode="before")
    @classmethod
    def _val_opt_nonneg(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator("mark_basis", mode="before")
    @classmethod
    def _val_mb(cls, value: object) -> MarkPriceBasis:
        return _validate_enum(value, MarkPriceBasis, "mark_basis")

    @field_validator("mark_freshness", mode="before")
    @classmethod
    def _val_mf(cls, value: object) -> MarkFreshnessStatus:
        return _validate_enum(value, MarkFreshnessStatus, "mark_freshness")

    @field_validator("status", mode="before")
    @classmethod
    def _val_pstatus(cls, value: object) -> PortfolioPositionStatus:
        return _validate_enum(value, PortfolioPositionStatus, "status")

    @field_validator("mark_timestamp_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_accounting_utc(value, "mark_timestamp_utc")

    @model_validator(mode="after")
    def _validate_position_invariants(self) -> PositionSnapshot:
        with isolated_accounting_decimal_context():
            if self.long_quantity > _ZERO and self.short_quantity > _ZERO:
                raise AccountingValidationError(
                    "Position cannot simultaneously carry positive long and short quantities."
                )
            if self.net_quantity != self.long_quantity - self.short_quantity:
                raise AccountingValidationError(
                    f"net_quantity ({self.net_quantity}) != "
                    f"long ({self.long_quantity}) - short ({self.short_quantity})."
                )
            if self.realized_net_pnl != self.realized_gross_pnl - self.realized_fees:
                raise AccountingValidationError(
                    "realized_net_pnl must equal realized_gross_pnl - realized_fees."
                )
            if self.net_quantity == _ZERO and self.market_value != _ZERO:
                raise AccountingValidationError(
                    "Flat position (net_quantity == 0) must have zero market_value."
                )
            if self.net_quantity != _ZERO and self.mark_price is not None:
                exp_mv = self.net_quantity * self.mark_price * self.contract_multiplier
                if self.market_value != exp_mv:
                    raise AccountingValidationError(
                        f"market_value ({self.market_value}) != {exp_mv}."
                    )
        return self


class CashLedgerEntry(BaseModel):
    """Immutable append-only cash balance movement strictly separate from MTM valuation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cash_entry_id: str
    entry_sequence: int
    kind: CashEntryKind
    currency: str
    cash_delta: Decimal
    running_cash_balance: Decimal
    event_timestamp_utc: datetime
    source_id: str
    canonical_instrument_id: str | None = None
    description: str

    @field_validator("cash_entry_id", "source_id", "description", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name), max_length=256)

    @field_validator("canonical_instrument_id", mode="before")
    @classmethod
    def _val_opt_id(cls, value: object) -> str | None:
        return validate_accounting_optional_id(value, "canonical_instrument_id")

    @field_validator("entry_sequence", mode="before")
    @classmethod
    def _val_seq(cls, value: object) -> int:
        return validate_accounting_int(value, "entry_sequence", minimum=0)

    @field_validator("kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> CashEntryKind:
        return _validate_enum(value, CashEntryKind, "kind")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator("cash_delta", "running_cash_balance", mode="before")
    @classmethod
    def _val_cash(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))

    @field_validator("event_timestamp_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "event_timestamp_utc")


class CollateralMovementEntry(BaseModel):
    """Non-cash collateral block/release ledger tracking blocked vs available cash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    movement_id: str
    entry_sequence: int
    currency: str
    collateral_delta: Decimal
    running_blocked_collateral: Decimal
    event_timestamp_utc: datetime
    source_id: str
    description: str

    @field_validator("movement_id", "source_id", "description", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name), max_length=256)

    @field_validator("entry_sequence", mode="before")
    @classmethod
    def _val_seq(cls, value: object) -> int:
        return validate_accounting_int(value, "entry_sequence", minimum=0)

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator("collateral_delta", mode="before")
    @classmethod
    def _val_delta(cls, value: object) -> Decimal:
        return validate_accounting_decimal(value, "collateral_delta")

    @field_validator("running_blocked_collateral", mode="before")
    @classmethod
    def _val_blocked(cls, value: object) -> Decimal:
        return validate_accounting_non_negative_decimal(value, "running_blocked_collateral")

    @field_validator("event_timestamp_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "event_timestamp_utc")


class MarginScheduleConfig(BaseModel):
    """Effective-dated explicit margin & financing assumptions (marked research vs official)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schedule_id: str
    exchange: str
    segment: str
    currency: str
    effective_from_date: date
    effective_to_date: date | None = None
    authoritative_or_research_label: str
    is_assumed_research_model: bool = True
    model_kind: MarginModelKind = MarginModelKind.CONFIGURED_RESEARCH_SHORT_NOTIONAL
    short_option_initial_spot_notional_pct: Decimal
    short_option_maintenance_pct: Decimal
    short_otm_floor_pct: Decimal
    long_option_margin_multiplier: Decimal = Decimal("0")
    defined_risk_spread_cap_enabled: bool = True
    stress_shock_ratio: Decimal | None = None
    warning_utilization_ratio: Decimal = Decimal("0.80")
    breach_utilization_ratio: Decimal = Decimal("1.00")
    restricted_utilization_ratio: Decimal = Decimal("1.10")
    liquidation_utilization_ratio: Decimal = Decimal("1.25")
    financing_annual_rate_on_positive_cash: Decimal = Decimal("0")
    financing_annual_rate_on_debit: Decimal = Decimal("0")
    financing_day_count: int = 365
    metadata: Mapping[str, str] = Field(default_factory=_empty_meta)

    @field_validator("schedule_id", "authoritative_or_research_label", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name), max_length=256)

    @field_validator("exchange", "segment", mode="before")
    @classmethod
    def _val_upper(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name)).upper()

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator("effective_from_date", mode="before")
    @classmethod
    def _val_from(cls, value: object) -> date:
        return validate_accounting_date(value, "effective_from_date")

    @field_validator("effective_to_date", mode="before")
    @classmethod
    def _val_to(cls, value: object) -> date | None:
        if value is None:
            return None
        return validate_accounting_date(value, "effective_to_date")

    @field_validator("is_assumed_research_model", "defined_risk_spread_cap_enabled", mode="before")
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_accounting_bool(value, str(info.field_name))

    @field_validator("model_kind", mode="before")
    @classmethod
    def _val_mk(cls, value: object) -> MarginModelKind:
        return _validate_enum(value, MarginModelKind, "model_kind")

    @field_validator(
        "short_option_initial_spot_notional_pct",
        "short_option_maintenance_pct",
        "short_otm_floor_pct",
        "long_option_margin_multiplier",
        mode="before",
    )
    @classmethod
    def _val_pcts(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_unit_decimal(
            value, str(info.field_name), allow_zero=True, allow_one=True
        )

    @field_validator("stress_shock_ratio", mode="before")
    @classmethod
    def _val_stress(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_unit_decimal(
            value, "stress_shock_ratio", allow_zero=False, allow_one=True
        )

    @field_validator(
        "warning_utilization_ratio",
        "breach_utilization_ratio",
        "restricted_utilization_ratio",
        "liquidation_utilization_ratio",
        mode="before",
    )
    @classmethod
    def _val_thresholds(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_positive_decimal(value, str(info.field_name))

    @field_validator(
        "financing_annual_rate_on_positive_cash",
        "financing_annual_rate_on_debit",
        mode="before",
    )
    @classmethod
    def _val_rates(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_unit_decimal(value, str(info.field_name), allow_zero=True)

    @field_validator("financing_day_count", mode="before")
    @classmethod
    def _val_dc(cls, value: object) -> int:
        return validate_accounting_int(value, "financing_day_count", minimum=250, maximum=366)

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta_before(cls, value: object) -> Mapping[str, str]:
        return freeze_accounting_metadata(value, "metadata")

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_margin_sched_invariants(self) -> MarginScheduleConfig:
        object.__setattr__(self, "metadata", freeze_accounting_metadata(self.metadata, "metadata"))
        if self.effective_to_date is not None and self.effective_to_date < self.effective_from_date:
            raise AccountingValidationError("effective_to_date cannot precede effective_from_date.")
        if self.short_option_maintenance_pct > self.short_option_initial_spot_notional_pct:
            raise AccountingValidationError(
                "short_option_maintenance_pct cannot exceed short_option_initial_spot_notional_pct."
            )
        if self.short_otm_floor_pct > self.short_option_initial_spot_notional_pct:
            raise AccountingValidationError(
                "short_otm_floor_pct cannot exceed short_option_initial_spot_notional_pct."
            )
        if not (
            self.warning_utilization_ratio
            <= self.breach_utilization_ratio
            <= self.restricted_utilization_ratio
            <= self.liquidation_utilization_ratio
        ):
            raise AccountingValidationError(
                "Margin utilization thresholds must obey warning <= breach <= restricted <= liq."
            )
        return self

    def is_effective_on(self, as_of_date: date) -> bool:
        """Return True iff `as_of_date` lies within inclusive schedule window."""
        checked = validate_accounting_date(as_of_date, "as_of_date")
        if checked < self.effective_from_date:
            return False
        return self.effective_to_date is None or checked <= self.effective_to_date


class MarginRequirementSnapshot(BaseModel):
    """Point-in-time initial/maintenance margin requirement breakdown & provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schedule_id: str
    model_kind: MarginModelKind
    is_assumed_research_model: bool
    currency: str
    as_of_utc: datetime
    initial_margin: Decimal
    maintenance_margin: Decimal
    blocked_collateral: Decimal
    available_cash: Decimal
    margin_excess_or_deficit: Decimal
    utilization_ratio: Decimal | None = None
    per_instrument_initial_margin: Mapping[str, Decimal] = Field(default_factory=_empty_decimal_map)
    warnings: tuple[str, ...] = ()

    @field_validator("schedule_id", mode="before")
    @classmethod
    def _val_sid(cls, value: object) -> str:
        return validate_accounting_id(value, "schedule_id")

    @field_validator("model_kind", mode="before")
    @classmethod
    def _val_mk(cls, value: object) -> MarginModelKind:
        return _validate_enum(value, MarginModelKind, "model_kind")

    @field_validator("is_assumed_research_model", mode="before")
    @classmethod
    def _val_bool(cls, value: object) -> bool:
        return validate_accounting_bool(value, "is_assumed_research_model")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "as_of_utc")

    @field_validator("initial_margin", "maintenance_margin", "blocked_collateral", mode="before")
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator("available_cash", "margin_excess_or_deficit", mode="before")
    @classmethod
    def _val_signed(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))

    @field_validator("utilization_ratio", mode="before")
    @classmethod
    def _val_opt_nonneg(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_non_negative_decimal(value, "utilization_ratio")

    @field_validator("per_instrument_initial_margin", mode="before")
    @classmethod
    def _val_per_inst_before(cls, value: object) -> Mapping[str, Decimal]:
        if not isinstance(value, Mapping):
            raise AccountingValidationError("per_instrument_initial_margin must be a mapping.")
        cleaned = {
            validate_accounting_id(k, "instrument_id"): validate_accounting_non_negative_decimal(
                v, f"margin[{k}]"
            )
            for k, v in sorted(value.items(), key=lambda p: str(p[0]))
        }
        return MappingProxyType(cleaned)

    @field_serializer("per_instrument_initial_margin")
    def _serialize_per_inst(self, value: Mapping[str, Decimal]) -> dict[str, Decimal]:
        return dict(value)

    @model_validator(mode="after")
    def _freeze_map_after(self) -> MarginRequirementSnapshot:
        cleaned = {
            validate_accounting_id(k, "instrument_id"): validate_accounting_non_negative_decimal(
                v, f"margin[{k}]"
            )
            for k, v in sorted(self.per_instrument_initial_margin.items(), key=lambda p: str(p[0]))
        }
        object.__setattr__(self, "per_instrument_initial_margin", MappingProxyType(cleaned))
        return self


class AccountRiskSnapshot(BaseModel):
    """Account breach classification & action telemetry emitted during risk evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of_utc: datetime
    breach_state: MarginBreachState
    equity: Decimal
    cash_balance: Decimal
    blocked_collateral: Decimal
    available_cash: Decimal
    initial_margin: Decimal
    maintenance_margin: Decimal
    new_positions_restricted: bool
    liquidation_required: bool
    account_insolvent: bool
    actions_taken: tuple[str, ...] = ()

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "as_of_utc")

    @field_validator("breach_state", mode="before")
    @classmethod
    def _val_bs(cls, value: object) -> MarginBreachState:
        return _validate_enum(value, MarginBreachState, "breach_state")

    @field_validator("equity", "cash_balance", "available_cash", mode="before")
    @classmethod
    def _val_signed(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))

    @field_validator("blocked_collateral", "initial_margin", "maintenance_margin", mode="before")
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator(
        "new_positions_restricted", "liquidation_required", "account_insolvent", mode="before"
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_accounting_bool(value, str(info.field_name))


class EquityCurvePoint(BaseModel):
    """Immutable mark-to-market accounting snapshot reconciling Cash + MTM to Equity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    point_id: str
    as_of_utc: datetime
    currency: str
    cash_balance: Decimal
    blocked_collateral: Decimal
    available_cash: Decimal
    options_market_value: Decimal
    total_equity: Decimal
    cumulative_realized_gross_pnl: Decimal
    total_unrealized_gross_pnl: Decimal
    cumulative_fees: Decimal
    cumulative_net_external_flows: Decimal
    cumulative_funding_net: Decimal
    breach_state: MarginBreachState
    open_position_count: int
    unvalued_position_count: int = 0
    warnings: tuple[str, ...] = ()

    @field_validator("point_id", mode="before")
    @classmethod
    def _val_pid(cls, value: object) -> str:
        return validate_accounting_id(value, "point_id")

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "as_of_utc")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator(
        "cash_balance",
        "available_cash",
        "options_market_value",
        "total_equity",
        "cumulative_realized_gross_pnl",
        "total_unrealized_gross_pnl",
        "cumulative_net_external_flows",
        "cumulative_funding_net",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))

    @field_validator("blocked_collateral", "cumulative_fees", mode="before")
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator("breach_state", mode="before")
    @classmethod
    def _val_bs(cls, value: object) -> MarginBreachState:
        return _validate_enum(value, MarginBreachState, "breach_state")

    @field_validator("open_position_count", "unvalued_position_count", mode="before")
    @classmethod
    def _val_cnt(cls, value: object, info: Any) -> int:
        return validate_accounting_int(value, str(info.field_name), minimum=0, maximum=100_000)

    @model_validator(mode="after")
    def _validate_equity_point_invariants(self) -> EquityCurvePoint:
        with isolated_accounting_decimal_context():
            if self.available_cash != self.cash_balance - self.blocked_collateral:
                raise AccountingValidationError(
                    "available_cash must equal cash_balance - blocked_collateral."
                )
            if self.total_equity != self.cash_balance + self.options_market_value:
                raise AccountingValidationError(
                    "total_equity must equal cash_balance + options_market_value."
                )
        return self


class ExpirySettlementRecord(BaseModel):
    """Immutable idempotent record of an option contract expiry & settlement event."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    settlement_id: str
    canonical_instrument_id: str
    expiration_date: date
    settlement_type: SettlementType
    physical_mode: str | None = None
    outcome_kind: SettlementOutcomeKind
    settled_quantity: Decimal
    settlement_spot_price: Decimal | None = None
    intrinsic_per_unit: Decimal = Decimal("0")
    gross_settlement_cash_flow: Decimal = Decimal("0")
    settlement_fee_and_tax: Decimal = Decimal("0")
    net_settlement_cash_flow: Decimal = Decimal("0")
    fee_schedule_id: str | None = None
    currency: str
    settled_at_utc: datetime
    spot_provenance: str
    trade_ids: tuple[str, ...] = ()
    cash_entry_ids: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @field_validator("settlement_id", "canonical_instrument_id", "spot_provenance", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name), max_length=256)

    @field_validator("physical_mode", "fee_schedule_id", mode="before")
    @classmethod
    def _val_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_accounting_optional_id(value, str(info.field_name))

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _val_exp(cls, value: object) -> date:
        return validate_accounting_date(value, "expiration_date")

    @field_validator("settlement_type", mode="before")
    @classmethod
    def _val_stype(cls, value: object) -> SettlementType:
        return _validate_enum(value, SettlementType, "settlement_type")

    @field_validator("outcome_kind", mode="before")
    @classmethod
    def _val_out(cls, value: object) -> SettlementOutcomeKind:
        return _validate_enum(value, SettlementOutcomeKind, "outcome_kind")

    @field_validator("settled_quantity", mode="before")
    @classmethod
    def _val_sqty(cls, value: object) -> Decimal:
        return validate_accounting_decimal(value, "settled_quantity")

    @field_validator("settlement_spot_price", mode="before")
    @classmethod
    def _val_spot(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_non_negative_decimal(value, "settlement_spot_price")

    @field_validator("intrinsic_per_unit", "settlement_fee_and_tax", mode="before")
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @field_validator("gross_settlement_cash_flow", "net_settlement_cash_flow", mode="before")
    @classmethod
    def _val_signed_cf(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "currency")

    @field_validator("settled_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "settled_at_utc")


class ReconciliationFinding(BaseModel):
    """Explicit machine-readable discrepancy reported by the cross-ledger reconciler."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str
    pair_kind: ReconciliationPairKind
    ledger_names: tuple[str, str]
    affected_identifiers: tuple[str, ...]
    expected_value: Decimal
    actual_value: Decimal
    difference: Decimal
    severity: ReconciliationSeverity
    supporting_references: tuple[str, ...] = ()
    message: str

    @field_validator("finding_id", "message", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name), max_length=512)

    @field_validator("pair_kind", mode="before")
    @classmethod
    def _val_pair(cls, value: object) -> ReconciliationPairKind:
        return _validate_enum(value, ReconciliationPairKind, "pair_kind")

    @field_validator("severity", mode="before")
    @classmethod
    def _val_sev(cls, value: object) -> ReconciliationSeverity:
        return _validate_enum(value, ReconciliationSeverity, "severity")

    @field_validator("expected_value", "actual_value", "difference", mode="before")
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))


class ReconciliationReport(BaseModel):
    """Complete deterministic cross-ledger reconciliation report across all six pairs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reconciled_at_utc: datetime
    is_reconciled: bool
    checked_pairs: tuple[ReconciliationPairKind, ...]
    findings: tuple[ReconciliationFinding, ...]
    report_sha256: str

    @field_validator("reconciled_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "reconciled_at_utc")

    @field_validator("is_reconciled", mode="before")
    @classmethod
    def _val_bool(cls, value: object) -> bool:
        return validate_accounting_bool(value, "is_reconciled")

    @field_validator("findings", mode="before")
    @classmethod
    def _val_findings(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise AccountingValidationError("findings must be a sequence.")
        if len(value) > MAX_RECONCILIATION_FINDINGS:
            raise AccountingResourceLimitError(
                f"findings count ({len(value)}) exceeds MAX_RECONCILIATION_FINDINGS."
            )
        return tuple(value)


class AccountingSnapshot(BaseModel):
    """Point-in-time frozen audit snapshot across all four independent ledgers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    account_id: str
    as_of_utc: datetime
    base_currency: str
    initial_capital: Decimal
    cash_balance: Decimal
    blocked_collateral: Decimal
    available_cash: Decimal
    options_market_value: Decimal
    total_equity: Decimal
    cumulative_realized_gross_pnl: Decimal
    cumulative_realized_fees: Decimal
    cumulative_realized_net_pnl: Decimal
    total_unrealized_gross_pnl: Decimal
    cumulative_fees_charged: Decimal
    cumulative_net_external_flows: Decimal
    cumulative_funding_net: Decimal
    order_fill_entries: tuple[OrderFillLedgerEntry, ...]
    open_lots: tuple[OpenTradeLot, ...]
    trade_entries: tuple[TradeLedgerEntry, ...]
    positions: tuple[PositionSnapshot, ...]
    cash_entries: tuple[CashLedgerEntry, ...]
    collateral_movements: tuple[CollateralMovementEntry, ...]
    settlement_records: tuple[ExpirySettlementRecord, ...]
    latest_margin: MarginRequirementSnapshot | None = None
    latest_risk: AccountRiskSnapshot | None = None
    snapshot_sha256: str

    @field_validator("account_id", "snapshot_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name))

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "as_of_utc")

    @field_validator("base_currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_accounting_currency(value, "base_currency")

    @field_validator(
        "initial_capital",
        "cash_balance",
        "available_cash",
        "options_market_value",
        "total_equity",
        "cumulative_realized_gross_pnl",
        "cumulative_realized_net_pnl",
        "total_unrealized_gross_pnl",
        "cumulative_net_external_flows",
        "cumulative_funding_net",
        mode="before",
    )
    @classmethod
    def _val_signed_fields(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_decimal(value, str(info.field_name))

    @field_validator(
        "blocked_collateral",
        "cumulative_realized_fees",
        "cumulative_fees_charged",
        mode="before",
    )
    @classmethod
    def _val_nonneg_fields(cls, value: object, info: Any) -> Decimal:
        return validate_accounting_non_negative_decimal(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_snapshot_bounds(self) -> AccountingSnapshot:
        if len(self.open_lots) > MAX_OPEN_LOTS:
            raise AccountingResourceLimitError("open_lots exceeds MAX_OPEN_LOTS.")
        if len(self.positions) > MAX_ACCOUNTING_POSITIONS:
            raise AccountingResourceLimitError("positions exceeds MAX_ACCOUNTING_POSITIONS.")
        if len(self.order_fill_entries) > MAX_LEDGER_RECORDS:
            raise AccountingResourceLimitError("order_fill_entries exceeds MAX_LEDGER_RECORDS.")
        return self


class AccountingJournalEvent(BaseModel):
    """Append-only deterministic event record persisted to JSONL journal for recovery."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    sequence_id: int
    event_kind: AccountingEventKind
    event_timestamp_utc: datetime
    payload: Mapping[str, Any] = Field(default_factory=_empty_meta)
    event_sha256: str

    @field_validator("event_id", "event_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_accounting_id(value, str(info.field_name))

    @field_validator("sequence_id", mode="before")
    @classmethod
    def _val_seq(cls, value: object) -> int:
        return validate_accounting_int(value, "sequence_id", minimum=0)

    @field_validator("event_kind", mode="before")
    @classmethod
    def _val_ek(cls, value: object) -> AccountingEventKind:
        return _validate_enum(value, AccountingEventKind, "event_kind")

    @field_validator("event_timestamp_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_accounting_utc(value, "event_timestamp_utc")

    @field_serializer("payload")
    def _serialize_payload(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return dict(value)

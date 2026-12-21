"""Effective-dated historical option contract models and strike-ladder snapshots."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import ExerciseStyle, OptionType, SettlementType
from core.models.option import OptionContract
from core.validators import validate_currency_code, validate_strict_date
from market_data.historical._common import (
    MAX_IDENTIFIER_LENGTH,
    MAX_STRIKE_LADDER_SIZE,
    validate_bounded_positive_decimal,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_positive_decimal,
    validate_sequence_input,
)
from market_data.historical.enums import ExpiryCadence
from market_data.historical.exceptions import (
    HistoricalCausalityError,
    HistoricalValidationError,
)
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.instruments import (
    InstrumentKind,
    InstrumentStatus,
    _validate_exercise_style,
    _validate_option_type,
)

__all__ = [
    "HistoricalOptionContract",
    "HistoricalStrikeLadderSnapshot",
]


def _validate_settlement_type(value: object) -> SettlementType:
    if isinstance(value, SettlementType):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "settlement_type", uppercase=True)
        try:
            return SettlementType(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(f"Unsupported SettlementType: '{value}'.") from exc
    raise HistoricalValidationError("settlement_type must be a SettlementType enum or string.")


def _validate_cadence(value: object) -> ExpiryCadence:
    if isinstance(value, ExpiryCadence):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "expiry_cadence", uppercase=True)
        try:
            return ExpiryCadence(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(f"Unsupported ExpiryCadence: '{value}'.") from exc
    raise HistoricalValidationError("expiry_cadence must be an ExpiryCadence enum or string.")


class HistoricalOptionContract(BaseModel):
    """Immutable effective-dated option specification bound to a versioned instrument."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument: HistoricalInstrumentVersion
    underlying_instrument_id: str
    option_type: OptionType
    strike_price: Decimal
    expiration_date: date
    exercise_style: ExerciseStyle
    settlement_type: SettlementType
    lot_size: Decimal
    contract_multiplier: Decimal
    currency: str
    expiry_cadence: ExpiryCadence = ExpiryCadence.UNKNOWN
    listed_at_utc: datetime | None = None
    expired_at_utc: datetime | None = None

    @field_validator("underlying_instrument_id", mode="before")
    @classmethod
    def _validate_underlying_id(cls, value: object) -> str:
        return validate_bounded_text(
            value, "underlying_instrument_id", max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("option_type", mode="before")
    @classmethod
    def _validate_opt_type(cls, value: object) -> OptionType:
        try:
            return _validate_option_type(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("strike_price", "lot_size", "contract_multiplier", mode="before")
    @classmethod
    def _validate_pos_decimals(cls, value: object, info: Any) -> Decimal:
        return validate_bounded_positive_decimal(value, str(info.field_name))

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _validate_exp_date(cls, value: object) -> date:
        try:
            return validate_strict_date(value, "expiration_date")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("exercise_style", mode="before")
    @classmethod
    def _validate_ex_style(cls, value: object) -> ExerciseStyle:
        try:
            return _validate_exercise_style(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("settlement_type", mode="before")
    @classmethod
    def _validate_settle(cls, value: object) -> SettlementType:
        return _validate_settlement_type(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_ccy(cls, value: object) -> str:
        try:
            return validate_currency_code(value, "currency")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("expiry_cadence", mode="before")
    @classmethod
    def _validate_expiry_cadence(cls, value: object) -> ExpiryCadence:
        return _validate_cadence(value)

    @field_validator("listed_at_utc", "expired_at_utc", mode="before")
    @classmethod
    def _validate_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_contract_relationships(self) -> HistoricalOptionContract:
        if self.instrument.instrument_kind != InstrumentKind.OPTION:
            raise HistoricalValidationError(
                "HistoricalOptionContract.instrument must have instrument_kind='OPTION'; "
                f"received '{self.instrument.instrument_kind.value}'."
            )
        if self.underlying_instrument_id != self.instrument.underlying_id:
            raise HistoricalValidationError(
                f"underlying_instrument_id '{self.underlying_instrument_id}' does not match "
                f"instrument.underlying_id '{self.instrument.underlying_id}'."
            )
        if self.currency != self.instrument.currency:
            raise HistoricalValidationError(
                f"contract currency '{self.currency}' conflicts with instrument currency "
                f"'{self.instrument.currency}'."
            )
        if (
            self.instrument.multiplier is None
            or self.contract_multiplier != self.instrument.multiplier
        ):
            raise HistoricalValidationError(
                f"contract_multiplier ({self.contract_multiplier}) must match "
                f"instrument.multiplier ({self.instrument.multiplier})."
            )
        if self.lot_size != self.contract_multiplier and self.lot_size != Decimal("1"):
            raise HistoricalValidationError(
                f"Inconsistent lot_size ({self.lot_size}) vs contract_multiplier "
                f"({self.contract_multiplier}); lot_size must equal contract_multiplier "
                "(unit lot) or Decimal('1') (standardized contract)."
            )
        if (
            self.listed_at_utc is not None
            and self.listed_at_utc > self.instrument.effective_from_utc
        ):
            raise HistoricalCausalityError(
                "listed_at_utc cannot follow instrument.effective_from_utc."
            )
        if (
            self.listed_at_utc is not None
            and self.expired_at_utc is not None
            and self.expired_at_utc < self.listed_at_utc
        ):
            raise HistoricalCausalityError("expired_at_utc cannot precede listed_at_utc.")
        if self.instrument.status == InstrumentStatus.EXPIRED and self.expired_at_utc is not None:
            exp_date_ist = self.expired_at_utc.astimezone(ZoneInfo("Asia/Kolkata")).date()
            if exp_date_ist < self.expiration_date:
                # Allow UTC day boundary offset safely while rejecting gross premature expiry
                exp_date_utc = self.expired_at_utc.astimezone(UTC).date()
                if exp_date_utc < self.expiration_date:
                    raise HistoricalCausalityError(
                        f"expired_at_utc ({self.expired_at_utc.isoformat()}) precedes "
                        f"expiration_date ({self.expiration_date.isoformat()})."
                    )
        return self

    @property
    def canonical_contract_id(self) -> str:
        """Return canonical immutable instrument ID."""
        return self.instrument.canonical_instrument_id

    @property
    def effective_available_at_utc(self) -> datetime:
        """Return contract metadata availability time derived from version metadata."""
        return self.instrument.effective_available_at_utc

    def is_visible_at(self, clock_utc: datetime) -> bool:
        """Enforce availability, effective validity, and listed_at_utc <= clock_utc."""
        ts = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
        if not self.instrument.is_visible_at(ts):
            return False
        return self.listed_at_utc is None or self.listed_at_utc <= ts

    @property
    def is_weekly(self) -> bool:
        """Return True when contract represents a weekly option expiry series."""
        return self.expiry_cadence == ExpiryCadence.WEEKLY

    def is_expired_on(self, trading_date: date) -> bool:
        """Return True iff `trading_date` is strictly past `expiration_date`."""
        d = validate_strict_date(trading_date, "trading_date")
        return d > self.expiration_date

    def to_option_contract(self) -> OptionContract:
        """Convert into protected core `OptionContract` cleanly without mutating core."""
        return OptionContract(
            contract_id=self.canonical_contract_id,
            underlying_asset_id=self.underlying_instrument_id,
            option_type=self.option_type,
            strike_price=self.strike_price,
            expiration_date=self.expiration_date,
            exercise_style=self.exercise_style,
            multiplier=self.contract_multiplier,
            currency=self.currency,
            settlement_type=self.settlement_type,
        )


class HistoricalStrikeLadderSnapshot(BaseModel):
    """Point-in-time valid option strike ladder recorded for an expiry slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str
    underlying_instrument_id: str
    expiration_date: date
    currency: str
    strikes: tuple[Decimal, ...]
    step_interval: Decimal | None = None
    observation_timestamp_utc: datetime
    available_at_utc: datetime
    source: str

    @field_validator("snapshot_id", "underlying_instrument_id", "source", mode="before")
    @classmethod
    def _validate_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _validate_exp(cls, value: object) -> date:
        try:
            return validate_strict_date(value, "expiration_date")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_ccy(cls, value: object) -> str:
        try:
            return validate_currency_code(value, "currency")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("strikes", mode="before")
    @classmethod
    def _validate_strikes(cls, value: object) -> tuple[Decimal, ...]:
        raw = validate_sequence_input(
            value, "strikes", max_items=MAX_STRIKE_LADDER_SIZE, min_items=1
        )
        parsed = [
            validate_bounded_positive_decimal(item, f"strikes[{idx}]")
            for idx, item in enumerate(raw)
        ]
        if len(set(parsed)) != len(parsed):
            raise HistoricalValidationError("HistoricalStrikeLadderSnapshot contains duplicates.")
        return tuple(sorted(parsed))

    @field_validator("step_interval", mode="before")
    @classmethod
    def _validate_step(cls, value: object) -> Decimal | None:
        return validate_optional_bounded_positive_decimal(value, "step_interval")

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _validate_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_ladder_causality(self) -> HistoricalStrikeLadderSnapshot:
        if self.available_at_utc < self.observation_timestamp_utc:
            raise HistoricalCausalityError(
                "available_at_utc cannot precede observation_timestamp_utc."
            )
        return self

    def is_visible_at(self, clock_utc: datetime) -> bool:
        """Enforce `available_at_utc <= clock_utc` causal visibility."""
        clock = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
        return self.available_at_utc <= clock

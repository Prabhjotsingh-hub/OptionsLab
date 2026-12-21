"""Immutable point-in-time historical instrument versions and corporate action links."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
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

from core.enums import AssetCategory
from core.models.asset import UnderlyingAsset
from core.validators import (
    validate_currency_code,
    validate_strict_date,
    validate_string_metadata,
)
from market_data.historical._common import (
    MAX_IDENTIFIER_LENGTH,
    freeze_metadata_after,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_non_negative_decimal,
    validate_optional_bounded_positive_decimal,
    validate_optional_bounded_text,
)
from market_data.historical.enums import CorporateActionType
from market_data.historical.exceptions import (
    HistoricalCausalityError,
    HistoricalValidationError,
)
from market_data.instruments import (
    CanonicalInstrumentRecord,
    InstrumentKind,
    InstrumentStatus,
    _validate_kind,
    _validate_status,
)

__all__ = [
    "CorporateActionRecord",
    "HistoricalInstrumentVersion",
    "InstrumentRevisionLink",
]


def _empty_metadata() -> Mapping[str, str]:
    return MappingProxyType({})


def _validate_action_type(value: object) -> CorporateActionType:
    if isinstance(value, CorporateActionType):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "action_type", uppercase=True)
        try:
            return CorporateActionType(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(f"Unsupported CorporateActionType: '{value}'.") from exc
    raise HistoricalValidationError("action_type must be a CorporateActionType enum or string.")


class InstrumentRevisionLink(BaseModel):
    """Links an updated instrument version to its predecessor and corporate-action cause."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    previous_canonical_id: str | None = None
    corporate_action_id: str | None = None
    action_type: CorporateActionType | None = None
    previous_symbol: str | None = None
    adjustment_factor: Decimal | None = None
    effective_at_utc: datetime | None = None

    @field_validator(
        "previous_canonical_id",
        "corporate_action_id",
        "previous_symbol",
        mode="before",
    )
    @classmethod
    def _validate_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_optional_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("action_type", mode="before")
    @classmethod
    def _validate_opt_action_type(cls, value: object) -> CorporateActionType | None:
        if value is None:
            return None
        return _validate_action_type(value)

    @field_validator("adjustment_factor", mode="before")
    @classmethod
    def _validate_opt_factor(cls, value: object) -> Decimal | None:
        return validate_optional_bounded_positive_decimal(value, "adjustment_factor")

    @field_validator("effective_at_utc", mode="before")
    @classmethod
    def _validate_opt_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, "effective_at_utc")

    @model_validator(mode="after")
    def _validate_link_non_empty(self) -> InstrumentRevisionLink:
        if (
            self.previous_canonical_id is None
            and self.corporate_action_id is None
            and self.previous_symbol is None
        ):
            raise HistoricalValidationError(
                "InstrumentRevisionLink must specify at least one predecessor or action link."
            )
        return self


class HistoricalInstrumentVersion(BaseModel):
    """Immutable point-in-time historical instrument revision with non-overlapping validity.

    Uses `canonical_instrument_id` as the immutable primary identity key rather than
    mutable trading symbols or recycled exchange tokens, supporting symbol renames,
    lot-size revisions, corporate actions, expired contracts, and delisted instruments.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    underlying_id: str
    exchange: str
    segment: str
    instrument_kind: InstrumentKind
    trading_symbol: str
    exchange_token: str | None = None
    currency: str
    status: InstrumentStatus
    effective_from_utc: datetime
    effective_to_utc: datetime | None = None
    available_at_utc: datetime | None = None
    isin: str | None = None
    multiplier: Decimal | None = None
    tick_size: Decimal | None = None
    freeze_quantity: Decimal | None = None
    revision_link: InstrumentRevisionLink | None = None
    source_provider: str
    metadata: Mapping[str, str] = Field(default_factory=_empty_metadata)

    @field_validator(
        "canonical_instrument_id",
        "underlying_id",
        "trading_symbol",
        "source_provider",
        mode="before",
    )
    @classmethod
    def _validate_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("exchange", "segment", mode="before")
    @classmethod
    def _validate_upper_venue(cls, value: object, info: Any) -> str:
        return validate_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH, uppercase=True
        )

    @field_validator("exchange_token", "isin", mode="before")
    @classmethod
    def _validate_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_optional_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("instrument_kind", mode="before")
    @classmethod
    def _validate_inst_kind(cls, value: object) -> InstrumentKind:
        try:
            return _validate_kind(value, "instrument_kind")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_ccy(cls, value: object) -> str:
        try:
            return validate_currency_code(value, "currency")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("status", mode="before")
    @classmethod
    def _validate_inst_status(cls, value: object) -> InstrumentStatus:
        try:
            return _validate_status(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("effective_from_utc", mode="before")
    @classmethod
    def _validate_eff_from(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "effective_from_utc")

    @field_validator("effective_to_utc", "available_at_utc", mode="before")
    @classmethod
    def _validate_eff_to(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("multiplier", "tick_size", "freeze_quantity", mode="before")
    @classmethod
    def _validate_opt_decimals(cls, value: object, info: Any) -> Decimal | None:
        return validate_optional_bounded_positive_decimal(value, str(info.field_name))

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_meta_before(cls, value: object) -> Mapping[str, str]:
        try:
            return validate_string_metadata(value, "metadata")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("metadata", mode="after")
    @classmethod
    def _freeze_meta(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        return freeze_metadata_after(value)

    @field_serializer("metadata")
    def _serialize_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_version_invariants(self) -> HistoricalInstrumentVersion:
        if self.effective_to_utc is not None and self.effective_to_utc <= self.effective_from_utc:
            raise HistoricalCausalityError(
                f"effective_to_utc ({self.effective_to_utc.isoformat()}) must strictly follow "
                f"effective_from_utc ({self.effective_from_utc.isoformat()})."
            )
        if self.instrument_kind in (InstrumentKind.OPTION, InstrumentKind.FUTURE) and (
            self.multiplier is None
        ):
            raise HistoricalValidationError(
                f"{self.instrument_kind.value} version requires explicit positive multiplier."
            )
        if self.revision_link is not None:
            prev_id = self.revision_link.previous_canonical_id
            if prev_id is not None and prev_id == self.canonical_instrument_id:
                raise HistoricalValidationError(
                    "revision_link.previous_canonical_id cannot equal canonical_instrument_id."
                )
            eff = self.revision_link.effective_at_utc
            if eff is not None and eff != self.effective_from_utc:
                raise HistoricalCausalityError(
                    "revision_link.effective_at_utc must match version effective_from_utc."
                )
        return self

    @property
    def identity_key(self) -> str:
        """Return immutable canonical identity key independent of mutable symbols."""
        return self.canonical_instrument_id

    @property
    def effective_available_at_utc(self) -> datetime:
        """Return explicit publication availability time or fallback to effective_from_utc."""
        return (
            self.available_at_utc if self.available_at_utc is not None else self.effective_from_utc
        )

    def is_effective_at(self, as_of_utc: datetime) -> bool:
        """Return True iff `as_of_utc` lies within half-open `[effective_from, effective_to)`."""
        ts = validate_bounded_utc_timestamp(as_of_utc, "as_of_utc")
        if ts < self.effective_from_utc:
            return False
        return self.effective_to_utc is None or ts < self.effective_to_utc

    def is_visible_at(self, clock_utc: datetime) -> bool:
        """Enforce both half-open effective validity and `available_at_utc <= clock_utc`."""
        ts = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
        return self.is_effective_at(ts) and self.effective_available_at_utc <= ts

    def is_tradable_at(self, as_of_utc: datetime) -> bool:
        """Return True iff version is effective and status is ACTIVE at `as_of_utc`."""
        return self.is_effective_at(as_of_utc) and self.status == InstrumentStatus.ACTIVE

    def same_canonical_identity(self, other: HistoricalInstrumentVersion) -> bool:
        """Compare stable canonical identity independently of symbol or status snapshots."""
        if not isinstance(other, HistoricalInstrumentVersion):
            return False
        return self.canonical_instrument_id == other.canonical_instrument_id

    def shares_underlying(self, other: HistoricalInstrumentVersion) -> bool:
        """Return True iff both versions reference the same stable underlying identity."""
        if not isinstance(other, HistoricalInstrumentVersion):
            return False
        return self.underlying_id == other.underlying_id and self.currency == other.currency

    @classmethod
    def from_canonical_record(
        cls,
        record: CanonicalInstrumentRecord,
        *,
        canonical_instrument_id: str,
        underlying_id: str,
        effective_from_utc: datetime,
        effective_to_utc: datetime | None = None,
        available_at_utc: datetime | None = None,
        currency: str | None = None,
        revision_link: InstrumentRevisionLink | None = None,
    ) -> HistoricalInstrumentVersion:
        """Construct a versioned historical record from a Stage 7.4.3 CanonicalInstrumentRecord."""
        if not isinstance(record, CanonicalInstrumentRecord):
            raise HistoricalValidationError("record must be a CanonicalInstrumentRecord instance.")
        resolved_ccy = currency if currency is not None else record.currency
        if resolved_ccy is None:
            raise HistoricalValidationError(
                "CanonicalInstrumentRecord is missing currency and none was provided."
            )
        return cls(
            canonical_instrument_id=canonical_instrument_id,
            underlying_id=underlying_id,
            exchange=record.exchange,
            segment=record.segment,
            instrument_kind=record.instrument_kind,
            trading_symbol=record.trading_symbol,
            exchange_token=record.exchange_token,
            currency=resolved_ccy,
            status=record.status,
            effective_from_utc=effective_from_utc,
            effective_to_utc=effective_to_utc,
            available_at_utc=available_at_utc,
            isin=record.isin,
            multiplier=record.multiplier,
            tick_size=record.tick_size,
            freeze_quantity=record.freeze_quantity,
            revision_link=revision_link,
            source_provider=record.source_provider,
            metadata=record.metadata,
        )

    def to_underlying_asset(self) -> UnderlyingAsset:
        """Project spot EQUITY/INDEX/ETF version into core UnderlyingAsset cleanly."""
        if self.instrument_kind not in (
            InstrumentKind.EQUITY,
            InstrumentKind.INDEX,
            InstrumentKind.ETF,
        ):
            raise HistoricalValidationError(
                f"Cannot build UnderlyingAsset from {self.instrument_kind.value} version."
            )
        cat_map = {
            InstrumentKind.EQUITY: AssetCategory.EQUITY,
            InstrumentKind.INDEX: AssetCategory.INDEX,
            InstrumentKind.ETF: AssetCategory.ETF,
        }
        return UnderlyingAsset(
            asset_id=self.underlying_id,
            symbol=self.trading_symbol.replace(" ", "_"),
            display_name=self.trading_symbol,
            category=cat_map[self.instrument_kind],
            currency=self.currency,
            exchange=self.exchange,
        )


class CorporateActionRecord(BaseModel):
    """Immutable corporate or exchange action driving instrument adjustments or renames."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    corporate_action_id: str
    underlying_id: str
    action_type: CorporateActionType
    ex_date: date
    announcement_available_at_utc: datetime
    effective_from_utc: datetime
    price_adjustment_factor: Decimal | None = None
    strike_adjustment_factor: Decimal | None = None
    multiplier_adjustment_factor: Decimal | None = None
    cash_adjustment_per_unit: Decimal | None = None
    old_symbol: str | None = None
    new_symbol: str | None = None
    source: str

    @field_validator("corporate_action_id", "underlying_id", "source", mode="before")
    @classmethod
    def _validate_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("action_type", mode="before")
    @classmethod
    def _validate_type(cls, value: object) -> CorporateActionType:
        return _validate_action_type(value)

    @field_validator("ex_date", mode="before")
    @classmethod
    def _validate_ex(cls, value: object) -> date:
        try:
            return validate_strict_date(value, "ex_date")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("announcement_available_at_utc", "effective_from_utc", mode="before")
    @classmethod
    def _validate_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator(
        "price_adjustment_factor",
        "strike_adjustment_factor",
        "multiplier_adjustment_factor",
        mode="before",
    )
    @classmethod
    def _validate_pos_factors(cls, value: object, info: Any) -> Decimal | None:
        return validate_optional_bounded_positive_decimal(value, str(info.field_name))

    @field_validator("cash_adjustment_per_unit", mode="before")
    @classmethod
    def _validate_cash_adj(cls, value: object) -> Decimal | None:
        return validate_optional_bounded_non_negative_decimal(value, "cash_adjustment_per_unit")

    @field_validator("old_symbol", "new_symbol", mode="before")
    @classmethod
    def _validate_symbols(cls, value: object, info: Any) -> str | None:
        return validate_optional_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH
        )

    @model_validator(mode="after")
    def _validate_action_invariants(self) -> CorporateActionRecord:
        if self.announcement_available_at_utc > self.effective_from_utc:
            raise HistoricalCausalityError(
                "CorporateActionRecord announcement_available_at_utc cannot follow "
                "effective_from_utc."
            )
        if self.action_type == CorporateActionType.SYMBOL_CHANGE and (
            self.old_symbol is None or self.new_symbol is None
        ):
            raise HistoricalValidationError(
                "SYMBOL_CHANGE corporate action requires both old_symbol and new_symbol."
            )
        if (
            self.old_symbol is not None
            and self.new_symbol is not None
            and self.old_symbol == self.new_symbol
        ):
            raise HistoricalValidationError(
                "CorporateActionRecord old_symbol and new_symbol must differ."
            )
        return self

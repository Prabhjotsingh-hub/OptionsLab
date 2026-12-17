"""Provider-agnostic canonical instrument contracts and thread-safe indexed registry."""

from __future__ import annotations

import threading
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation, Overflow, localcontext
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from core.enums import AssetCategory, ExerciseStyle, OptionType, SettlementType
from core.exceptions import (
    DomainValidationError,
    MarketDataError,
    ProviderDataNormalizationError,
    SymbolNotFoundError,
)
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.validators import (
    validate_currency_code,
    validate_non_blank_text,
    validate_positive_decimal,
    validate_strict_date,
    validate_string_metadata,
    validate_utc_timestamp,
)

_MAX_DECIMAL_DIGITS = 1000
_MAX_DECIMAL_ABS_EXP = 999_999
_MICROSECOND = timedelta(microseconds=1)


class InstrumentKind(StrEnum):
    """Canonical exchange instrument classification."""

    EQUITY = "EQUITY"
    INDEX = "INDEX"
    ETF = "ETF"
    FUTURE = "FUTURE"
    OPTION = "OPTION"


class InstrumentStatus(StrEnum):
    """Explicit lifecycle/tradability state for canonical instrument records."""

    ACTIVE = "ACTIVE"
    EXPIRED = "EXPIRED"
    SUSPENDED = "SUSPENDED"
    INACTIVE = "INACTIVE"
    UNKNOWN = "UNKNOWN"


class AmbiguousInstrumentError(MarketDataError):
    """Raised when an instrument resolution query matches multiple distinct records."""


class UnsupportedInstrumentError(ProviderDataNormalizationError):
    """Raised when an external instrument record uses an unsupported type or segment."""


class InstrumentRegistryStateError(MarketDataError):
    """Raised when the instrument registry is uninitialized, empty, or stale for a strict query."""


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


def _empty_immutable_metadata() -> Mapping[str, str]:
    return MappingProxyType({})


def _validate_clean_identifier(value: object, field_name: str, *, uppercase: bool = False) -> str:
    cleaned = validate_non_blank_text(value, field_name)
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in cleaned):
        raise DomainValidationError(f"{field_name} contains disallowed Unicode control characters.")
    return cleaned.upper() if uppercase else cleaned


def _normalize_lookup_symbol(value: object, field_name: str) -> str:
    cleaned = _validate_clean_identifier(value, field_name)
    return " ".join(cleaned.split()).upper()


def _validate_bounded_positive_decimal(value: object, field_name: str) -> Decimal:
    dec = validate_positive_decimal(value, field_name)
    tup = dec.as_tuple()
    if len(tup.digits) > _MAX_DECIMAL_DIGITS:
        raise DomainValidationError(
            f"{field_name} exceeds maximum supported significand length ({_MAX_DECIMAL_DIGITS})."
        )
    exp = tup.exponent
    if not isinstance(exp, int) or abs(exp + len(tup.digits) - 1) > _MAX_DECIMAL_ABS_EXP:
        raise DomainValidationError(f"{field_name} exponent exceeds supported numeric bounds.")
    return dec


def _canonical_decimal_key(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = _MAX_DECIMAL_DIGITS + 20
        ctx.Emax = _MAX_DECIMAL_ABS_EXP
        ctx.Emin = -_MAX_DECIMAL_ABS_EXP
        ctx.traps[InvalidOperation] = True
        ctx.traps[Overflow] = True
        normalized = value.normalize()
        if normalized == Decimal("0"):
            return Decimal("0")
        return normalized


def _validate_kind(value: object, field_name: str) -> InstrumentKind:
    if isinstance(value, InstrumentKind):
        return value
    if isinstance(value, str):
        cleaned = validate_non_blank_text(value, field_name).upper()
        try:
            return InstrumentKind(cleaned)
        except ValueError as exc:
            raise DomainValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise DomainValidationError(f"{field_name} must be an InstrumentKind enum or string.")


def _validate_status(value: object) -> InstrumentStatus:
    if isinstance(value, InstrumentStatus):
        return value
    if isinstance(value, str):
        cleaned = validate_non_blank_text(value, "status").upper()
        try:
            return InstrumentStatus(cleaned)
        except ValueError as exc:
            raise DomainValidationError(f"Unsupported InstrumentStatus: '{value}'.") from exc
    raise DomainValidationError("status must be an InstrumentStatus enum or string.")


def _validate_option_type(value: object) -> OptionType:
    if isinstance(value, OptionType):
        return value
    if isinstance(value, str):
        cleaned = validate_non_blank_text(value, "option_type").upper()
        try:
            return OptionType(cleaned)
        except ValueError as exc:
            raise DomainValidationError(f"Unsupported option_type: '{value}'.") from exc
    raise DomainValidationError("option_type must be an OptionType enum or string.")


def _validate_exercise_style(value: object) -> ExerciseStyle:
    if isinstance(value, ExerciseStyle):
        return value
    if isinstance(value, str):
        cleaned = validate_non_blank_text(value, "exercise_style").upper()
        try:
            return ExerciseStyle(cleaned)
        except ValueError as exc:
            raise DomainValidationError(f"Unsupported exercise_style: '{value}'.") from exc
    raise DomainValidationError("exercise_style must be an ExerciseStyle enum or string.")


class CanonicalInstrumentRecord(BaseModel):
    """Provider-agnostic immutable canonical representation of an exchange instrument."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument_key: str
    exchange: str
    segment: str
    exchange_token: str | None = None
    trading_symbol: str
    display_name: str | None = None
    instrument_kind: InstrumentKind
    option_type: OptionType | None = None
    strike_price: Decimal | None = None
    expiration_date: date | None = None
    exercise_style: ExerciseStyle | None = None
    multiplier: Decimal | None = None
    tick_size: Decimal | None = None
    freeze_quantity: Decimal | None = None
    underlying_key: str | None = None
    underlying_symbol: str | None = None
    underlying_kind: InstrumentKind | None = None
    currency: str | None = None
    isin: str | None = None
    security_type: str | None = None
    status: InstrumentStatus = InstrumentStatus.ACTIVE
    is_weekly: bool | None = None
    source_provider: str
    metadata: Mapping[str, str] = Field(default_factory=_empty_immutable_metadata)

    @field_validator("instrument_key", "trading_symbol", "source_provider", mode="before")
    @classmethod
    def _validate_required_ids(cls, value: object, info: Any) -> str:
        return _validate_clean_identifier(value, str(info.field_name))

    @field_validator("exchange", "segment", mode="before")
    @classmethod
    def _validate_upper_ids(cls, value: object, info: Any) -> str:
        return _validate_clean_identifier(value, str(info.field_name), uppercase=True)

    @field_validator(
        "exchange_token",
        "display_name",
        "underlying_key",
        "isin",
        "security_type",
        mode="before",
    )
    @classmethod
    def _validate_optional_ids(cls, value: object, info: Any) -> str | None:
        if value is None:
            return None
        return _validate_clean_identifier(value, str(info.field_name))

    @field_validator("underlying_symbol", mode="before")
    @classmethod
    def _validate_underlying_symbol(cls, value: object) -> str | None:
        if value is None:
            return None
        return _normalize_lookup_symbol(value, "underlying_symbol")

    @field_validator("instrument_kind", mode="before")
    @classmethod
    def _validate_instrument_kind(cls, value: object) -> InstrumentKind:
        return _validate_kind(value, "instrument_kind")

    @field_validator("underlying_kind", mode="before")
    @classmethod
    def _validate_underlying_kind(cls, value: object) -> InstrumentKind | None:
        if value is None:
            return None
        return _validate_kind(value, "underlying_kind")

    @field_validator("option_type", mode="before")
    @classmethod
    def _validate_opt_type(cls, value: object) -> OptionType | None:
        if value is None:
            return None
        return _validate_option_type(value)

    @field_validator("exercise_style", mode="before")
    @classmethod
    def _validate_ex_style(cls, value: object) -> ExerciseStyle | None:
        if value is None:
            return None
        return _validate_exercise_style(value)

    @field_validator("strike_price", "multiplier", "tick_size", "freeze_quantity", mode="before")
    @classmethod
    def _validate_opt_pos_decimal(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _validate_bounded_positive_decimal(value, str(info.field_name))

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _validate_exp_date(cls, value: object) -> date | None:
        if value is None:
            return None
        return validate_strict_date(value, "expiration_date")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_currency_code(value, "currency")

    @field_validator("status", mode="before")
    @classmethod
    def _validate_inst_status(cls, value: object) -> InstrumentStatus:
        return _validate_status(value)

    @field_validator("is_weekly", mode="before")
    @classmethod
    def _validate_weekly_flag(cls, value: object) -> bool | None:
        if value is None:
            return None
        if not isinstance(value, bool):
            raise DomainValidationError("is_weekly must be a strict boolean or None.")
        return value

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_meta_before(cls, value: object) -> Mapping[str, str]:
        return validate_string_metadata(value, "metadata")

    @field_validator("metadata", mode="after")
    @classmethod
    def _freeze_meta_after(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        return MappingProxyType(dict(value))

    @field_serializer("metadata")
    def _serialize_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_instrument_invariants(self) -> CanonicalInstrumentRecord:
        if self.instrument_kind == InstrumentKind.OPTION:
            if self.option_type is None:
                raise DomainValidationError("OPTION instrument must specify option_type.")
            if self.strike_price is None:
                raise DomainValidationError("OPTION instrument must specify strike_price > 0.")
            if self.expiration_date is None:
                raise DomainValidationError("OPTION instrument must specify expiration_date.")
            if self.multiplier is None:
                raise DomainValidationError(
                    "OPTION instrument must specify positive multiplier (lot_size)."
                )
            if self.underlying_key is None and self.underlying_symbol is None:
                raise DomainValidationError(
                    "OPTION instrument must specify underlying_key or underlying_symbol."
                )
        elif self.instrument_kind == InstrumentKind.FUTURE:
            if self.option_type is not None or self.strike_price is not None:
                raise DomainValidationError(
                    "FUTURE instrument cannot specify option_type or strike_price."
                )
            if self.expiration_date is None:
                raise DomainValidationError("FUTURE instrument must specify expiration_date.")
            if self.multiplier is None:
                raise DomainValidationError(
                    "FUTURE instrument must specify positive multiplier (lot_size)."
                )
            if self.underlying_key is None and self.underlying_symbol is None:
                raise DomainValidationError(
                    "FUTURE instrument must specify underlying_key or underlying_symbol."
                )
        else:
            if self.option_type is not None or self.strike_price is not None:
                raise DomainValidationError(
                    f"{self.instrument_kind.value} instrument cannot specify option fields."
                )
            if self.expiration_date is not None:
                raise DomainValidationError(
                    f"{self.instrument_kind.value} instrument cannot specify expiration_date."
                )
        return self

    def to_underlying_asset(self, *, currency: str | None = None) -> UnderlyingAsset:
        """Convert spot EQUITY/INDEX/ETF record into core UnderlyingAsset cleanly."""
        if self.instrument_kind not in (
            InstrumentKind.EQUITY,
            InstrumentKind.INDEX,
            InstrumentKind.ETF,
        ):
            raise DomainValidationError(
                f"Cannot build UnderlyingAsset from {self.instrument_kind.value} instrument."
            )
        resolved_currency = (
            validate_currency_code(currency, "currency") if currency is not None else self.currency
        )
        if resolved_currency is None:
            raise DomainValidationError(
                "Currency is missing on record and no explicit currency was supplied."
            )
        category_map = {
            InstrumentKind.EQUITY: AssetCategory.EQUITY,
            InstrumentKind.INDEX: AssetCategory.INDEX,
            InstrumentKind.ETF: AssetCategory.ETF,
        }
        ticker_source = (
            self.trading_symbol if " " not in self.trading_symbol else self.exchange_token
        )
        if ticker_source is None:
            ticker_source = self.trading_symbol.replace(" ", "_")
        return UnderlyingAsset(
            asset_id=self.instrument_key,
            symbol=ticker_source,
            display_name=self.display_name or self.trading_symbol,
            category=category_map[self.instrument_kind],
            currency=resolved_currency,
            exchange=self.exchange,
        )

    def to_option_contract(
        self,
        *,
        currency: str | None = None,
        exercise_style: ExerciseStyle | None = None,
        settlement_type: SettlementType | None = None,
    ) -> OptionContract:
        """Convert canonical OPTION record into core OptionContract without silent defaults."""
        if self.instrument_kind != InstrumentKind.OPTION:
            raise DomainValidationError(
                f"Cannot build OptionContract from {self.instrument_kind.value} instrument."
            )
        resolved_currency = (
            validate_currency_code(currency, "currency") if currency is not None else self.currency
        )
        if resolved_currency is None:
            raise DomainValidationError(
                "OptionContract currency is unavailable on record and was not supplied explicitly."
            )
        resolved_style = (
            _validate_exercise_style(exercise_style)
            if exercise_style is not None
            else self.exercise_style
        )
        if resolved_style is None:
            raise DomainValidationError(
                "OptionContract exercise_style is unavailable and was not supplied explicitly."
            )
        if (
            self.option_type is None
            or self.strike_price is None
            or self.expiration_date is None
            or self.multiplier is None
        ):
            raise DomainValidationError("Incomplete option specification.")
        underlying_id = self.underlying_key or self.underlying_symbol
        if underlying_id is None:
            raise DomainValidationError("Missing underlying identifier on option record.")
        return OptionContract(
            contract_id=self.instrument_key,
            underlying_asset_id=underlying_id,
            option_type=self.option_type,
            strike_price=self.strike_price,
            expiration_date=self.expiration_date,
            exercise_style=resolved_style,
            multiplier=self.multiplier,
            currency=resolved_currency,
            settlement_type=settlement_type,
            metadata=self.metadata,
        )


@dataclass(frozen=True, slots=True)
class RegistryIngestionSummary:
    """Deterministic summary returned by `InstrumentRegistry.ingest()` / `replace_all()`."""

    total_records: int
    ingested_count: int
    deduplicated_count: int
    replaced: bool
    exchanges: tuple[str, ...]
    segments: tuple[str, ...]
    active_count: int
    inactive_or_expired_count: int


@dataclass(frozen=True, slots=True)
class _RegistrySnapshot:
    """Immutable copy-on-write snapshot holding sorted records and consistent indexes."""

    records: tuple[CanonicalInstrumentRecord, ...]
    by_exchange_key: Mapping[tuple[str, str], CanonicalInstrumentRecord]
    by_instrument_key: Mapping[str, tuple[CanonicalInstrumentRecord, ...]]
    by_exchange_token: Mapping[tuple[str, str], tuple[CanonicalInstrumentRecord, ...]]
    by_trading_symbol: Mapping[str, tuple[CanonicalInstrumentRecord, ...]]
    by_exchange_trading_symbol: Mapping[tuple[str, str], tuple[CanonicalInstrumentRecord, ...]]
    by_exchange: Mapping[str, tuple[CanonicalInstrumentRecord, ...]]
    by_segment: Mapping[str, tuple[CanonicalInstrumentRecord, ...]]
    by_underlying: Mapping[str, tuple[CanonicalInstrumentRecord, ...]]
    by_expiry: Mapping[date, tuple[CanonicalInstrumentRecord, ...]]
    by_strike: Mapping[Decimal, tuple[CanonicalInstrumentRecord, ...]]
    by_option_type: Mapping[OptionType, tuple[CanonicalInstrumentRecord, ...]]
    by_kind: Mapping[InstrumentKind, tuple[CanonicalInstrumentRecord, ...]]
    by_option_spec: Mapping[
        tuple[str, date, Decimal, OptionType], tuple[CanonicalInstrumentRecord, ...]
    ]
    master_timestamp: datetime | None
    last_ingested_at: datetime | None


def _empty_snapshot() -> _RegistrySnapshot:
    empty_map: Mapping[Any, Any] = MappingProxyType({})
    return _RegistrySnapshot(
        records=(),
        by_exchange_key=empty_map,
        by_instrument_key=empty_map,
        by_exchange_token=empty_map,
        by_trading_symbol=empty_map,
        by_exchange_trading_symbol=empty_map,
        by_exchange=empty_map,
        by_segment=empty_map,
        by_underlying=empty_map,
        by_expiry=empty_map,
        by_strike=empty_map,
        by_option_type=empty_map,
        by_kind=empty_map,
        by_option_spec=empty_map,
        master_timestamp=None,
        last_ingested_at=None,
    )


def _freeze_index[K](
    bucket: dict[K, list[CanonicalInstrumentRecord]],
) -> Mapping[K, tuple[CanonicalInstrumentRecord, ...]]:
    return MappingProxyType({k: tuple(v) for k, v in bucket.items()})


def _build_snapshot(
    primary: dict[tuple[str, str], CanonicalInstrumentRecord],
    *,
    master_timestamp: datetime | None,
    last_ingested_at: datetime,
) -> _RegistrySnapshot:
    ordered = tuple(
        sorted(
            primary.values(),
            key=lambda r: (r.exchange, r.segment, r.instrument_key),
        )
    )
    by_instrument_key: dict[str, list[CanonicalInstrumentRecord]] = {}
    by_exchange_token: dict[tuple[str, str], list[CanonicalInstrumentRecord]] = {}
    by_trading_symbol: dict[str, list[CanonicalInstrumentRecord]] = {}
    by_exchange_trading_symbol: dict[tuple[str, str], list[CanonicalInstrumentRecord]] = {}
    by_exchange: dict[str, list[CanonicalInstrumentRecord]] = {}
    by_segment: dict[str, list[CanonicalInstrumentRecord]] = {}
    by_underlying: dict[str, list[CanonicalInstrumentRecord]] = {}
    by_expiry: dict[date, list[CanonicalInstrumentRecord]] = {}
    by_strike: dict[Decimal, list[CanonicalInstrumentRecord]] = {}
    by_option_type: dict[OptionType, list[CanonicalInstrumentRecord]] = {}
    by_kind: dict[InstrumentKind, list[CanonicalInstrumentRecord]] = {}
    by_option_spec: dict[
        tuple[str, date, Decimal, OptionType], list[CanonicalInstrumentRecord]
    ] = {}

    for rec in ordered:
        by_instrument_key.setdefault(rec.instrument_key, []).append(rec)
        if rec.exchange_token is not None:
            by_exchange_token.setdefault((rec.exchange, rec.exchange_token), []).append(rec)
        sym_norm = _normalize_lookup_symbol(rec.trading_symbol, "trading_symbol")
        by_trading_symbol.setdefault(sym_norm, []).append(rec)
        by_exchange_trading_symbol.setdefault((rec.exchange, sym_norm), []).append(rec)
        by_exchange.setdefault(rec.exchange, []).append(rec)
        by_segment.setdefault(rec.segment, []).append(rec)
        by_kind.setdefault(rec.instrument_kind, []).append(rec)

        underlying_aliases: list[str] = []
        if rec.underlying_key is not None:
            underlying_aliases.append(
                _normalize_lookup_symbol(rec.underlying_key, "underlying_key")
            )
        if rec.underlying_symbol is not None:
            sym_u = _normalize_lookup_symbol(rec.underlying_symbol, "underlying_symbol")
            if sym_u not in underlying_aliases:
                underlying_aliases.append(sym_u)
        for alias in underlying_aliases:
            by_underlying.setdefault(alias, []).append(rec)

        if rec.expiration_date is not None:
            by_expiry.setdefault(rec.expiration_date, []).append(rec)
        if rec.strike_price is not None:
            strike_key = _canonical_decimal_key(rec.strike_price)
            by_strike.setdefault(strike_key, []).append(rec)
        if rec.option_type is not None:
            by_option_type.setdefault(rec.option_type, []).append(rec)

        if (
            rec.instrument_kind == InstrumentKind.OPTION
            and rec.expiration_date is not None
            and rec.strike_price is not None
            and rec.option_type is not None
        ):
            c_strike = _canonical_decimal_key(rec.strike_price)
            for alias in underlying_aliases:
                spec_key = (alias, rec.expiration_date, c_strike, rec.option_type)
                by_option_spec.setdefault(spec_key, []).append(rec)

    return _RegistrySnapshot(
        records=ordered,
        by_exchange_key=MappingProxyType(dict(primary)),
        by_instrument_key=_freeze_index(by_instrument_key),
        by_exchange_token=_freeze_index(by_exchange_token),
        by_trading_symbol=_freeze_index(by_trading_symbol),
        by_exchange_trading_symbol=_freeze_index(by_exchange_trading_symbol),
        by_exchange=_freeze_index(by_exchange),
        by_segment=_freeze_index(by_segment),
        by_underlying=_freeze_index(by_underlying),
        by_expiry=_freeze_index(by_expiry),
        by_strike=_freeze_index(by_strike),
        by_option_type=_freeze_index(by_option_type),
        by_kind=_freeze_index(by_kind),
        by_option_spec=_freeze_index(by_option_spec),
        master_timestamp=master_timestamp,
        last_ingested_at=last_ingested_at,
    )


class InstrumentRegistry:
    """Thread-safe atomic snapshot registry for canonical market-data instruments."""

    def __init__(
        self,
        *,
        max_age_seconds: Decimal | int | None = None,
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if max_age_seconds is not None:
            self._max_age_seconds: Decimal | None = _validate_bounded_positive_decimal(
                max_age_seconds, "max_age_seconds"
            )
        else:
            self._max_age_seconds = None
        if not callable(utc_now_fn):
            raise DomainValidationError("utc_now_fn must be callable.")
        self._utc_now_fn = utc_now_fn
        self._lock = threading.RLock()
        self._snapshot: _RegistrySnapshot = _empty_snapshot()

    @property
    def count(self) -> int:
        """Return total number of canonical instrument records currently indexed."""
        with self._lock:
            return len(self._snapshot.records)

    @property
    def is_empty(self) -> bool:
        """Return True when the registry contains no records."""
        return self.count == 0

    @property
    def last_ingested_at(self) -> datetime | None:
        """Return UTC timestamp of the latest ingestion or replacement operation."""
        with self._lock:
            return self._snapshot.last_ingested_at

    @property
    def master_timestamp(self) -> datetime | None:
        """Return UTC master-snapshot timestamp associated with current data, if provided."""
        with self._lock:
            return self._snapshot.master_timestamp

    @property
    def exchanges(self) -> tuple[str, ...]:
        """Return sorted tuple of indexed exchange codes."""
        with self._lock:
            return tuple(sorted(self._snapshot.by_exchange))

    @property
    def segments(self) -> tuple[str, ...]:
        """Return sorted tuple of indexed segment codes."""
        with self._lock:
            return tuple(sorted(self._snapshot.by_segment))

    def _is_snapshot_stale(
        self, snap: _RegistrySnapshot, *, reference_timestamp: datetime | None = None
    ) -> bool:
        if self._max_age_seconds is None:
            return False
        anchor = snap.master_timestamp or snap.last_ingested_at
        if anchor is None:
            return True
        now = (
            validate_utc_timestamp(reference_timestamp, "reference_timestamp")
            if reference_timestamp is not None
            else validate_utc_timestamp(self._utc_now_fn(), "utc_now_fn()")
        )
        delta = now - anchor
        age_micros = (
            (delta.days * 86_400_000_000) + (delta.seconds * 1_000_000) + delta.microseconds
        )
        if age_micros < 0:
            return False
        with localcontext() as ctx:
            ctx.prec = 50
            age_seconds = Decimal(age_micros) / Decimal("1000000")
            return age_seconds > self._max_age_seconds

    def is_stale(self, *, reference_timestamp: datetime | None = None) -> bool:
        """Return True when max_age_seconds is configured and the snapshot exceeds max age."""
        if self._max_age_seconds is None:
            return False
        with self._lock:
            snap = self._snapshot
        return self._is_snapshot_stale(snap, reference_timestamp=reference_timestamp)

    def _ready_snapshot(
        self,
        *,
        require_non_empty: bool = False,
        check_staleness: bool = True,
    ) -> _RegistrySnapshot:
        with self._lock:
            snap = self._snapshot
        if require_non_empty and not snap.records:
            raise InstrumentRegistryStateError(
                "InstrumentRegistry has not ingested any instrument records."
            )
        if check_staleness and self._max_age_seconds is not None and self._is_snapshot_stale(snap):
            raise InstrumentRegistryStateError(
                "InstrumentRegistry snapshot exceeds configured max_age_seconds."
            )
        return snap

    def ensure_ready(
        self,
        *,
        require_non_empty: bool = True,
        check_staleness: bool = True,
    ) -> None:
        """Explicitly verify that the registry is non-empty and fresh."""
        self._ready_snapshot(
            require_non_empty=require_non_empty,
            check_staleness=check_staleness,
        )

    def clear(self) -> None:
        """Atomically clear all indexed instrument records."""
        with self._lock:
            self._snapshot = _empty_snapshot()

    def ingest(
        self,
        records: Iterable[CanonicalInstrumentRecord],
        *,
        replace: bool = False,
        duplicate_policy: Literal["reject", "deduplicate_identical"] = "reject",
        master_timestamp: datetime | None = None,
    ) -> RegistryIngestionSummary:
        """Validate and atomically ingest records into the registry (zero partial mutation)."""
        if duplicate_policy not in ("reject", "deduplicate_identical"):
            raise DomainValidationError(
                f"Unsupported duplicate_policy '{duplicate_policy}'; "
                "expected 'reject' or 'deduplicate_identical'."
            )
        if not isinstance(replace, bool):
            raise DomainValidationError("replace must be a strict boolean.")
        validated_master_ts = (
            validate_utc_timestamp(master_timestamp, "master_timestamp")
            if master_timestamp is not None
            else None
        )
        ingested_at = validate_utc_timestamp(self._utc_now_fn(), "utc_now_fn()")

        batch = list(records)
        with self._lock:
            base_primary: dict[tuple[str, str], CanonicalInstrumentRecord] = (
                {} if replace else dict(self._snapshot.by_exchange_key)
            )
            dedup_count = 0
            for idx, rec in enumerate(batch):
                if not isinstance(rec, CanonicalInstrumentRecord):
                    raise DomainValidationError(
                        f"Registry record at index {idx} must be a CanonicalInstrumentRecord, "
                        f"not {type(rec).__name__}."
                    )
                composite_key = (rec.exchange, rec.instrument_key)
                existing = base_primary.get(composite_key)
                if existing is not None:
                    if duplicate_policy == "reject":
                        raise ProviderDataNormalizationError(
                            f"Duplicate instrument_key '{rec.instrument_key}' for exchange "
                            f"'{rec.exchange}'."
                        )
                    if existing != rec:
                        raise ProviderDataNormalizationError(
                            f"Conflicting duplicate instrument record for key "
                            f"'{rec.instrument_key}' on exchange '{rec.exchange}'."
                        )
                    dedup_count += 1
                    continue
                base_primary[composite_key] = rec

            effective_master_ts = (
                validated_master_ts
                if validated_master_ts is not None
                else (None if replace else self._snapshot.master_timestamp)
            )
            next_snapshot = _build_snapshot(
                base_primary,
                master_timestamp=effective_master_ts,
                last_ingested_at=ingested_at,
            )
            self._snapshot = next_snapshot

        active = sum(1 for r in next_snapshot.records if r.status == InstrumentStatus.ACTIVE)
        inactive = len(next_snapshot.records) - active
        return RegistryIngestionSummary(
            total_records=len(next_snapshot.records),
            ingested_count=len(batch) - dedup_count,
            deduplicated_count=dedup_count,
            replaced=replace,
            exchanges=tuple(sorted(next_snapshot.by_exchange)),
            segments=tuple(sorted(next_snapshot.by_segment)),
            active_count=active,
            inactive_or_expired_count=inactive,
        )

    def replace_all(
        self,
        records: Iterable[CanonicalInstrumentRecord],
        *,
        duplicate_policy: Literal["reject", "deduplicate_identical"] = "reject",
        master_timestamp: datetime | None = None,
    ) -> RegistryIngestionSummary:
        """Atomically replace the entire registry dataset without leaving stale index entries."""
        return self.ingest(
            records,
            replace=True,
            duplicate_policy=duplicate_policy,
            master_timestamp=master_timestamp,
        )

    @staticmethod
    def _filter_candidates(
        candidates: Iterable[CanonicalInstrumentRecord],
        *,
        exchange: str | None = None,
        segment: str | None = None,
        include_inactive: bool = True,
        reference_date: date | None = None,
    ) -> tuple[CanonicalInstrumentRecord, ...]:
        clean_ex = (
            _validate_clean_identifier(exchange, "exchange", uppercase=True)
            if exchange is not None
            else None
        )
        clean_seg = (
            _validate_clean_identifier(segment, "segment", uppercase=True)
            if segment is not None
            else None
        )
        ref_date = (
            validate_strict_date(reference_date, "reference_date")
            if reference_date is not None
            else None
        )
        out: list[CanonicalInstrumentRecord] = []
        for rec in candidates:
            if clean_ex is not None and rec.exchange != clean_ex:
                continue
            if clean_seg is not None and rec.segment != clean_seg:
                continue
            if not include_inactive:
                if rec.status != InstrumentStatus.ACTIVE:
                    continue
                if (
                    ref_date is not None
                    and rec.expiration_date is not None
                    and rec.expiration_date < ref_date
                ):
                    continue
            out.append(rec)
        return tuple(out)

    @staticmethod
    def _require_unique_match(
        matches: tuple[CanonicalInstrumentRecord, ...],
        *,
        query_desc: str,
        empty_reason: str | None = None,
    ) -> CanonicalInstrumentRecord:
        if not matches:
            detail = f" ({empty_reason})" if empty_reason else ""
            raise SymbolNotFoundError(f"Instrument not found for {query_desc}{detail}.")
        if len(matches) > 1:
            keys = ", ".join(f"{r.exchange}:{r.instrument_key}" for r in matches[:5])
            raise AmbiguousInstrumentError(
                f"Ambiguous lookup for {query_desc}: matched {len(matches)} records ({keys})."
            )
        return matches[0]

    def get_by_instrument_key(
        self,
        instrument_key: str,
        *,
        exchange: str | None = None,
        segment: str | None = None,
        check_staleness: bool = True,
    ) -> CanonicalInstrumentRecord:
        """Resolve an instrument unambiguously by canonical `instrument_key`."""
        clean_key = _validate_clean_identifier(instrument_key, "instrument_key")
        snap = self._ready_snapshot(check_staleness=check_staleness)
        if exchange is not None and segment is None:
            clean_ex = _validate_clean_identifier(exchange, "exchange", uppercase=True)
            rec = snap.by_exchange_key.get((clean_ex, clean_key))
            if rec is None:
                raise SymbolNotFoundError(
                    f"Instrument key '{clean_key}' not found on exchange '{clean_ex}'."
                )
            return rec
        matches = self._filter_candidates(
            snap.by_instrument_key.get(clean_key, ()),
            exchange=exchange,
            segment=segment,
        )
        return self._require_unique_match(matches, query_desc=f"instrument_key='{clean_key}'")

    def get_by_exchange_token(
        self,
        exchange_token: str,
        *,
        exchange: str,
        segment: str | None = None,
        check_staleness: bool = True,
    ) -> CanonicalInstrumentRecord:
        """Resolve an instrument by exchange-scoped numeric/string `exchange_token`."""
        clean_tok = _validate_clean_identifier(exchange_token, "exchange_token")
        clean_ex = _validate_clean_identifier(exchange, "exchange", uppercase=True)
        snap = self._ready_snapshot(check_staleness=check_staleness)
        matches = self._filter_candidates(
            snap.by_exchange_token.get((clean_ex, clean_tok), ()),
            segment=segment,
        )
        return self._require_unique_match(
            matches, query_desc=f"exchange='{clean_ex}', exchange_token='{clean_tok}'"
        )

    def get_by_trading_symbol(
        self,
        trading_symbol: str,
        *,
        exchange: str | None = None,
        segment: str | None = None,
        check_staleness: bool = True,
    ) -> CanonicalInstrumentRecord:
        """Resolve an instrument unambiguously by `trading_symbol` (with optional exchange)."""
        norm_sym = _normalize_lookup_symbol(trading_symbol, "trading_symbol")
        snap = self._ready_snapshot(check_staleness=check_staleness)
        if exchange is not None:
            clean_ex = _validate_clean_identifier(exchange, "exchange", uppercase=True)
            base = snap.by_exchange_trading_symbol.get((clean_ex, norm_sym), ())
            matches = self._filter_candidates(base, segment=segment)
        else:
            matches = self._filter_candidates(
                snap.by_trading_symbol.get(norm_sym, ()),
                segment=segment,
            )
        return self._require_unique_match(matches, query_desc=f"trading_symbol='{norm_sym}'")

    def resolve_option_contract(
        self,
        *,
        underlying: str,
        expiration_date: date | str,
        strike_price: Decimal | int | str,
        option_type: OptionType | str,
        exchange: str | None = None,
        segment: str | None = None,
        include_inactive: bool = False,
        reference_date: date | None = None,
        check_staleness: bool = True,
    ) -> CanonicalInstrumentRecord:
        """Resolve one option contract by `(underlying, expiration_date, strike, option_type)`."""
        norm_underlying = _normalize_lookup_symbol(underlying, "underlying")
        exp_date = validate_strict_date(expiration_date, "expiration_date")
        c_strike = _canonical_decimal_key(
            _validate_bounded_positive_decimal(strike_price, "strike_price")
        )
        opt_type = _validate_option_type(option_type)
        if not isinstance(include_inactive, bool):
            raise DomainValidationError("include_inactive must be a strict boolean.")
        ref_date = (
            validate_strict_date(reference_date, "reference_date")
            if reference_date is not None
            else None
        )

        snap = self._ready_snapshot(check_staleness=check_staleness)
        raw_matches = snap.by_option_spec.get((norm_underlying, exp_date, c_strike, opt_type), ())
        all_scoped = self._filter_candidates(
            raw_matches,
            exchange=exchange,
            segment=segment,
            include_inactive=True,
        )
        active_scoped = self._filter_candidates(
            all_scoped,
            include_inactive=include_inactive,
            reference_date=ref_date,
        )
        empty_reason: str | None = None
        if not active_scoped and all_scoped and not include_inactive:
            empty_reason = (
                "only inactive or expired contracts matched (status is not ACTIVE or past expiry)"
            )
        return self._require_unique_match(
            active_scoped,
            query_desc=(
                f"option({norm_underlying}, {exp_date.isoformat()}, {c_strike}, {opt_type.value})"
            ),
            empty_reason=empty_reason,
        )

    def find_instruments(
        self,
        *,
        exchange: str | None = None,
        segment: str | None = None,
        underlying: str | None = None,
        instrument_kind: InstrumentKind | str | None = None,
        expiration_date: date | str | None = None,
        strike_price: Decimal | int | str | None = None,
        option_type: OptionType | str | None = None,
        include_inactive: bool = True,
        check_staleness: bool = True,
    ) -> tuple[CanonicalInstrumentRecord, ...]:
        """Query deterministic filtered instrument tuple using smallest available index bucket."""
        clean_ex = (
            _validate_clean_identifier(exchange, "exchange", uppercase=True)
            if exchange is not None
            else None
        )
        clean_seg = (
            _validate_clean_identifier(segment, "segment", uppercase=True)
            if segment is not None
            else None
        )
        norm_under = (
            _normalize_lookup_symbol(underlying, "underlying") if underlying is not None else None
        )
        kind_val = (
            _validate_kind(instrument_kind, "instrument_kind")
            if instrument_kind is not None
            else None
        )
        exp_val = (
            validate_strict_date(expiration_date, "expiration_date")
            if expiration_date is not None
            else None
        )
        strike_val = (
            _canonical_decimal_key(_validate_bounded_positive_decimal(strike_price, "strike_price"))
            if strike_price is not None
            else None
        )
        opt_val = _validate_option_type(option_type) if option_type is not None else None
        if not isinstance(include_inactive, bool):
            raise DomainValidationError("include_inactive must be a strict boolean.")

        snap = self._ready_snapshot(check_staleness=check_staleness)

        # Pick smallest indexed bucket available
        candidate_lists: list[tuple[CanonicalInstrumentRecord, ...]] = []
        if (
            norm_under is not None
            and exp_val is not None
            and strike_val is not None
            and opt_val is not None
        ):
            candidate_lists.append(
                snap.by_option_spec.get((norm_under, exp_val, strike_val, opt_val), ())
            )
        if strike_val is not None:
            candidate_lists.append(snap.by_strike.get(strike_val, ()))
        if exp_val is not None:
            candidate_lists.append(snap.by_expiry.get(exp_val, ()))
        if norm_under is not None:
            candidate_lists.append(snap.by_underlying.get(norm_under, ()))
        if clean_seg is not None:
            candidate_lists.append(snap.by_segment.get(clean_seg, ()))
        if opt_val is not None:
            candidate_lists.append(snap.by_option_type.get(opt_val, ()))
        if kind_val is not None:
            candidate_lists.append(snap.by_kind.get(kind_val, ()))
        if clean_ex is not None:
            candidate_lists.append(snap.by_exchange.get(clean_ex, ()))

        pool = min(candidate_lists, key=len) if candidate_lists else snap.records

        filtered: list[CanonicalInstrumentRecord] = []
        for rec in pool:
            if clean_ex is not None and rec.exchange != clean_ex:
                continue
            if clean_seg is not None and rec.segment != clean_seg:
                continue
            if norm_under is not None:
                aliases = {
                    _normalize_lookup_symbol(x, "underlying")
                    for x in (rec.underlying_key, rec.underlying_symbol)
                    if x is not None
                }
                if norm_under not in aliases:
                    continue
            if kind_val is not None and rec.instrument_kind != kind_val:
                continue
            if exp_val is not None and rec.expiration_date != exp_val:
                continue
            if strike_val is not None and (
                rec.strike_price is None or _canonical_decimal_key(rec.strike_price) != strike_val
            ):
                continue
            if opt_val is not None and rec.option_type != opt_val:
                continue
            if not include_inactive and rec.status != InstrumentStatus.ACTIVE:
                continue
            filtered.append(rec)
        return tuple(filtered)

    def all_records(self) -> tuple[CanonicalInstrumentRecord, ...]:
        """Return all currently indexed canonical instrument records in deterministic order."""
        with self._lock:
            return self._snapshot.records

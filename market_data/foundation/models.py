"""Canonical immutable Phase 13.2 historical market-data contracts."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime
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

from core.enums import (
    BarInterval,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.models.market_data import _validate_bar_interval, _validate_quality_status
from market_data.foundation._common import (
    MAX_IDENTIFIER_LENGTH,
    MAX_TEXT_LENGTH,
    coerce_decimal_field,
    coerce_nonneg_decimal_field,
    coerce_opt_nonneg_decimal_field,
    coerce_opt_pos_decimal_field,
    coerce_pos_decimal_field,
    compute_foundation_sha256,
    freeze_str_map,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_currency,
    validate_dataset_version,
    validate_enum_member,
    validate_opt_bounded_text,
    validate_seq,
    validate_sha256_required,
    validate_strict_bool,
    validate_strict_date_field,
    validate_strict_int,
)
from market_data.foundation.enums import (
    AcquisitionAccessStatus,
    CompletenessStatus,
    FormatSupportStatus,
    FoundationDatasetKind,
    FoundationStorageTier,
    ReferenceRateBenchmark,
    SourceFormatKind,
)
from market_data.foundation.exceptions import (
    FoundationValidationError,
    IncompleteManifestError,
)
from market_data.historical.calendars import (
    ExpiryScheduleRule,
    HistoricalExchangeCalendar,
)
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    BhavcopyFormat,
    DataOrigin,
    HistoricalDataGrade,
)
from market_data.historical.instruments import CorporateActionRecord, HistoricalInstrumentVersion
from market_data.historical.quality import HistoricalValidationFinding
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
    _validate_data_origin,
)
from market_data.instruments import _validate_exercise_style, _validate_option_type

__all__ = [
    "AcquisitionSourceRecord",
    "BlockedSourceRecord",
    "CanonicalOptionIdentifier",
    "ContractSpecificationRecord",
    "CorporateActionEvent",
    "DatasetCatalog",
    "DatasetCatalogEntry",
    "DatasetQualityMetrics",
    "DerivativesBhavcopyRecord",
    "EquityIndexEodRecord",
    "ExpiryScheduleRecord",
    "FoundationIngestionRecord",
    "FoundationQualityFinding",
    "FoundationQualityReport",
    "IndiaVixObservation",
    "InstrumentMasterRecord",
    "LotSizeHistoryRecord",
    "Phase13DatasetQualityReport",
    "RiskFreeRateObservation",
    "SourceManifest",
    "TradingSessionCalendarRecord",
    "VersionedTransactionFeeRecord",
    "WindowedCoverageAssessment",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_MIN_RATE = Decimal("-0.20")
_MAX_RATE = Decimal("1.00")


def _empty_str_map() -> Mapping[str, str]:
    return MappingProxyType({})


def _empty_int_map() -> Mapping[str, int]:
    return MappingProxyType({})


class SourceManifest(BaseModel):
    """Immutable provenance & integrity manifest binding a raw source artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_id: str
    dataset_kind: FoundationDatasetKind
    source_format: SourceFormatKind
    support_status: FormatSupportStatus
    source_identifier: str
    dataset_version: str
    raw_relative_path: str
    raw_sha256: str
    byte_size: int
    encoding: str = "utf-8"
    retrieved_at_utc: datetime
    available_at_utc: datetime
    data_origin: DataOrigin
    is_synthetic_test_fixture: bool = False
    circular_or_doc_reference: str
    verified_column_headers: tuple[str, ...] = ()
    metadata: Mapping[str, str] = Field(default_factory=_empty_str_map)

    @field_validator("manifest_id", "source_identifier", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise IncompleteManifestError(f"SourceManifest.{info.field_name} is required.")
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("dataset_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> FoundationDatasetKind:
        return validate_enum_member(value, FoundationDatasetKind, "dataset_kind")

    @field_validator("source_format", mode="before")
    @classmethod
    def _val_fmt(cls, value: object) -> SourceFormatKind:
        return validate_enum_member(value, SourceFormatKind, "source_format")

    @field_validator("support_status", mode="before")
    @classmethod
    def _val_sup(cls, value: object) -> FormatSupportStatus:
        return validate_enum_member(value, FormatSupportStatus, "support_status")

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise IncompleteManifestError("SourceManifest.dataset_version is required.")
        return validate_dataset_version(value, "dataset_version")

    @field_validator("raw_relative_path", "circular_or_doc_reference", mode="before")
    @classmethod
    def _val_req_text(cls, value: object, info: Any) -> str:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise IncompleteManifestError(f"SourceManifest.{info.field_name} cannot be blank.")
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_TEXT_LENGTH)

    @field_validator("encoding", mode="before")
    @classmethod
    def _val_enc(cls, value: object) -> str:
        return validate_bounded_text(value, "encoding", max_length=32)

    @field_validator("raw_sha256", mode="before")
    @classmethod
    def _val_sha(cls, value: object) -> str:
        if value is None or (isinstance(value, str) and not value.strip()):
            raise IncompleteManifestError("SourceManifest.raw_sha256 is required.")
        return validate_sha256_required(value, "raw_sha256")

    @field_validator("byte_size", mode="before")
    @classmethod
    def _val_bytes(cls, value: object) -> int:
        return validate_strict_int(value, "byte_size", minimum=1, maximum=1_000_000_000)

    @field_validator("retrieved_at_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("data_origin", mode="before")
    @classmethod
    def _val_origin(cls, value: object) -> DataOrigin:
        return _validate_data_origin(value)

    @field_validator("is_synthetic_test_fixture", mode="before")
    @classmethod
    def _val_synth(cls, value: object) -> bool:
        return validate_strict_bool(value, "is_synthetic_test_fixture")

    @field_validator("verified_column_headers", mode="before")
    @classmethod
    def _val_headers(cls, value: object) -> tuple[str, ...]:
        raw = validate_seq(value, "verified_column_headers", max_items=256)
        return tuple(
            validate_bounded_text(x, "verified_column_headers[]", max_length=128) for x in raw
        )

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta(cls, value: object) -> Mapping[str, str]:
        return freeze_str_map(value, "metadata")

    @field_serializer("metadata")
    def _ser_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_manifest_invariants(self) -> SourceManifest:
        if (
            ".." in self.raw_relative_path
            or ":" in self.raw_relative_path
            or self.raw_relative_path.startswith(("/", "\\"))
        ):
            raise IncompleteManifestError(
                "raw_relative_path must be a relative path without traversal or drive letters."
            )
        if self.retrieved_at_utc < self.available_at_utc:
            raise IncompleteManifestError(
                "SourceManifest.retrieved_at_utc cannot precede available_at_utc."
            )
        if self.is_synthetic_test_fixture and self.data_origin != DataOrigin.SYNTHETIC:
            raise FoundationValidationError(
                "Synthetic test fixture manifests must strictly use DataOrigin.SYNTHETIC; "
                "synthetic data cannot claim observed or exchange-settlement provenance."
            )
        if not self.is_synthetic_test_fixture and self.data_origin == DataOrigin.SYNTHETIC:
            raise FoundationValidationError(
                "DataOrigin.SYNTHETIC requires is_synthetic_test_fixture=True."
            )
        if (
            self.source_format
            in (
                SourceFormatKind.NSE_CM_EOD_UNVERIFIED,
                SourceFormatKind.INDIA_VIX_UNVERIFIED,
                SourceFormatKind.RBI_FBIL_RATE_UNVERIFIED,
                SourceFormatKind.NSE_CIRCULAR_UNVERIFIED,
            )
            and self.support_status != FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE
        ):
            raise IncompleteManifestError(
                f"Unverified source format '{self.source_format.value}' cannot claim "
                f"support_status='{self.support_status.value}'."
            )
        if self.support_status == FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE:
            raise IncompleteManifestError(
                f"Source format '{self.source_format.value}' is blocked pending inspection "
                "of verified official sample files."
            )
        return self


class EquityIndexEodRecord(BaseModel):
    """Canonical NSE equity or index daily OHLCV record preserving adjustment clarity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    underlying_symbol: str
    isin: str | None = None
    interval: BarInterval = BarInterval.ONE_DAY
    observation_timestamp_utc: datetime
    available_at_utc: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    previous_close: Decimal | None = None
    adjusted_close: Decimal | None = None
    volume: Decimal
    turnover_value: Decimal | None = None
    currency: str = "INR"
    is_non_tradable_index: bool = False
    is_adjusted: bool = False
    provenance: HistoricalDataProvenance
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    dataset_version: str

    @field_validator("canonical_instrument_id", "underlying_symbol", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("isin", mode="before")
    @classmethod
    def _val_isin(cls, value: object) -> str | None:
        return validate_opt_bounded_text(value, "isin", max_length=32)

    @field_validator("interval", mode="before")
    @classmethod
    def _val_int(cls, value: object) -> BarInterval:
        return _validate_bar_interval(value)

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("open", "high", "low", "close", mode="before")
    @classmethod
    def _val_ohlc(cls, value: object, info: Any) -> Decimal:
        return coerce_pos_decimal_field(value, str(info.field_name))

    @field_validator("previous_close", "adjusted_close", mode="before")
    @classmethod
    def _val_opt_pos(cls, value: object, info: Any) -> Decimal | None:
        return coerce_opt_pos_decimal_field(value, str(info.field_name))

    @field_validator("volume", mode="before")
    @classmethod
    def _val_vol(cls, value: object) -> Decimal:
        return coerce_nonneg_decimal_field(value, "volume")

    @field_validator("turnover_value", mode="before")
    @classmethod
    def _val_turn(cls, value: object) -> Decimal | None:
        return coerce_opt_nonneg_decimal_field(value, "turnover_value")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_currency(value, "currency")

    @field_validator("is_non_tradable_index", "is_adjusted", mode="before")
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))

    @field_validator("quality_status", mode="before")
    @classmethod
    def _val_qual(cls, value: object) -> DataQualityStatus:
        return _validate_quality_status(value)

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @model_validator(mode="after")
    def _val_invariants(self) -> EquityIndexEodRecord:
        if self.available_at_utc < self.observation_timestamp_utc:
            raise FoundationValidationError(
                "EquityIndexEodRecord available_at_utc cannot precede observation_timestamp_utc."
            )
        if (
            self.low > self.high
            or self.low > min(self.open, self.close)
            or self.high < max(self.open, self.close)
        ):
            raise FoundationValidationError("EquityIndexEodRecord violates OHLC envelope bounds.")
        if self.is_adjusted != self.provenance.is_adjusted:
            raise FoundationValidationError(
                "EquityIndexEodRecord.is_adjusted mismatches provenance.is_adjusted."
            )
        if self.is_adjusted and self.adjusted_close is None:
            raise FoundationValidationError(
                "Adjusted EquityIndexEodRecord must populate adjusted_close."
            )
        return self

    def to_historical_price_bar(self) -> HistoricalPriceBar:
        """Convert to Phase 10 immutable HistoricalPriceBar."""
        return HistoricalPriceBar(
            canonical_instrument_id=self.canonical_instrument_id,
            interval=self.interval,
            observation_timestamp_utc=self.observation_timestamp_utc,
            available_at_utc=self.available_at_utc,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            adjusted_close=self.adjusted_close,
            volume=self.volume,
            open_interest=None,
            currency=self.currency,
            provenance=self.provenance,
            quality_status=self.quality_status,
        )


class DerivativesBhavcopyRecord(BaseModel):
    """Canonical NSE Legacy/UDiFF derivatives Bhavcopy observation (never fabricates L1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_contract_id: str
    underlying_symbol: str
    bhavcopy_format: BhavcopyFormat
    trade_date: date
    expiration_date: date
    option_type: OptionType
    strike_price: Decimal
    lot_size: Decimal
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    close: Decimal | None = None
    last_price: Decimal | None = None
    settlement_price: Decimal
    underlying_spot_price: Decimal | None = None
    volume_contracts: Decimal | None = None
    open_interest: Decimal | None = None
    currency: str = "INR"
    observation_timestamp_utc: datetime
    available_at_utc: datetime
    provenance: HistoricalDataProvenance
    dataset_version: str

    @field_validator("canonical_contract_id", "underlying_symbol", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("bhavcopy_format", mode="before")
    @classmethod
    def _val_fmt(cls, value: object) -> BhavcopyFormat:
        return validate_enum_member(value, BhavcopyFormat, "bhavcopy_format")

    @field_validator("trade_date", "expiration_date", mode="before")
    @classmethod
    def _val_dates(cls, value: object, info: Any) -> date:
        return validate_strict_date_field(value, str(info.field_name))

    @field_validator("option_type", mode="before")
    @classmethod
    def _val_opt(cls, value: object) -> OptionType:
        return _validate_option_type(value)

    @field_validator("strike_price", "lot_size", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: Any) -> Decimal:
        return coerce_pos_decimal_field(value, str(info.field_name))

    @field_validator("settlement_price", mode="before")
    @classmethod
    def _val_settle(cls, value: object) -> Decimal:
        return coerce_nonneg_decimal_field(value, "settlement_price")

    @field_validator("underlying_spot_price", mode="before")
    @classmethod
    def _val_spot(cls, value: object) -> Decimal | None:
        return coerce_opt_pos_decimal_field(value, "underlying_spot_price")

    @field_validator(
        "open",
        "high",
        "low",
        "close",
        "last_price",
        "volume_contracts",
        "open_interest",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal | None:
        return coerce_opt_nonneg_decimal_field(value, str(info.field_name))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_currency(value, "currency")

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @model_validator(mode="after")
    def _val_invariants(self) -> DerivativesBhavcopyRecord:
        if self.trade_date > self.expiration_date:
            raise FoundationValidationError("Bhavcopy trade_date cannot follow expiration_date.")
        if self.available_at_utc < self.observation_timestamp_utc:
            raise FoundationValidationError(
                "Bhavcopy available_at_utc cannot precede observation_timestamp_utc."
            )
        if self.provenance.data_origin not in (
            DataOrigin.EXCHANGE_SETTLEMENT,
            DataOrigin.SYNTHETIC,
        ):
            raise FoundationValidationError(
                "Bhavcopy records must carry EXCHANGE_SETTLEMENT or SYNTHETIC provenance, "
                "never OBSERVED L1 quote status."
            )
        if (
            self.open is not None
            and self.high is not None
            and self.low is not None
            and self.close is not None
            and (
                self.low > self.high
                or self.low > min(self.open, self.close)
                or self.high < max(self.open, self.close)
            )
        ):
            raise FoundationValidationError("Bhavcopy OHLC values violate envelope bounds.")
        return self

    def to_historical_option_quote(self) -> HistoricalOptionQuote:
        """Convert to Phase 10 HistoricalOptionQuote with bid/ask strictly None."""
        return HistoricalOptionQuote(
            canonical_instrument_id=self.canonical_contract_id,
            currency=self.currency,
            bid=None,
            ask=None,
            bid_size=None,
            ask_size=None,
            last_price=self.last_price,
            closing_settlement_price=self.settlement_price,
            volume=self.volume_contracts,
            open_interest=self.open_interest,
            observed_implied_volatility=None,
            underlying_spot_price=self.underlying_spot_price,
            underlying_timestamp_utc=(
                self.observation_timestamp_utc if self.underlying_spot_price is not None else None
            ),
            quote_timestamp_utc=self.observation_timestamp_utc,
            observation_timestamp_utc=self.observation_timestamp_utc,
            available_at_utc=self.available_at_utc,
            session_status=TradingSessionStatus.REGULAR,
            quality_status=DataQualityStatus.VALID,
            provenance=self.provenance,
        )


class CanonicalOptionIdentifier(BaseModel):
    """Canonical collision-free option contract identity decoupled from recycled tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_contract_id: str
    underlying_id: str
    underlying_symbol: str
    exchange: str = "NSE"
    segment: str = "NFO"
    option_type: OptionType
    exercise_style: ExerciseStyle
    settlement_type: SettlementType
    strike_price: Decimal
    expiration_date: date
    multiplier: Decimal
    version_tag: str = "V1"
    dataset_version: str

    @field_validator("canonical_contract_id", "underlying_id", "underlying_symbol", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("exchange", "segment", "version_tag", mode="before")
    @classmethod
    def _val_tags(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=32, uppercase=True)

    @field_validator("option_type", mode="before")
    @classmethod
    def _val_opt(cls, value: object) -> OptionType:
        return _validate_option_type(value)

    @field_validator("exercise_style", mode="before")
    @classmethod
    def _val_ex(cls, value: object) -> ExerciseStyle:
        return _validate_exercise_style(value)

    @field_validator("settlement_type", mode="before")
    @classmethod
    def _val_st(cls, value: object) -> SettlementType:
        return validate_enum_member(value, SettlementType, "settlement_type")

    @field_validator("strike_price", "multiplier", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: Any) -> Decimal:
        return coerce_pos_decimal_field(value, str(info.field_name))

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _val_exp(cls, value: object) -> date:
        return validate_strict_date_field(value, "expiration_date")

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")


class InstrumentMasterRecord(BaseModel):
    """Effective-dated instrument master envelope wrapping HistoricalInstrumentVersion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: HistoricalInstrumentVersion
    isin: str | None = None
    source_manifest_id: str
    dataset_version: str

    @field_validator("isin", mode="before")
    @classmethod
    def _val_isin(cls, value: object) -> str | None:
        return validate_opt_bounded_text(value, "isin", max_length=32)

    @field_validator("source_manifest_id", mode="before")
    @classmethod
    def _val_mid(cls, value: object) -> str:
        return validate_bounded_text(value, "source_manifest_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @model_validator(mode="after")
    def _val_sync(self) -> InstrumentMasterRecord:
        if (
            self.isin is not None
            and self.version.isin is not None
            and self.isin != self.version.isin
        ):
            raise FoundationValidationError("InstrumentMasterRecord.isin mismatches version.isin.")
        return self


class ContractSpecificationRecord(BaseModel):
    """Effective-dated historical option contract specification (tick, freeze, multiplier)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spec_id: str
    option_contract: HistoricalOptionContract
    tick_size: Decimal
    freeze_quantity: Decimal | None = None
    effective_from_utc: datetime
    effective_to_utc: datetime | None = None
    available_at_utc: datetime
    circular_reference: str
    provenance: HistoricalDataProvenance
    dataset_version: str

    @field_validator("spec_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return validate_bounded_text(value, "spec_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("tick_size", mode="before")
    @classmethod
    def _val_tick(cls, value: object) -> Decimal:
        return coerce_pos_decimal_field(value, "tick_size")

    @field_validator("freeze_quantity", mode="before")
    @classmethod
    def _val_frz(cls, value: object) -> Decimal | None:
        return coerce_opt_pos_decimal_field(value, "freeze_quantity")

    @field_validator("effective_from_utc", "effective_to_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None and info.field_name == "effective_to_utc":
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("circular_reference", mode="before")
    @classmethod
    def _val_circ(cls, value: object) -> str:
        return validate_bounded_text(value, "circular_reference", max_length=MAX_TEXT_LENGTH)

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @model_validator(mode="after")
    def _val_invariants(self) -> ContractSpecificationRecord:
        if self.effective_to_utc is not None and self.effective_to_utc <= self.effective_from_utc:
            raise FoundationValidationError("effective_to_utc must follow effective_from_utc.")
        if self.option_contract.instrument.tick_size is not None and (
            self.option_contract.instrument.tick_size != self.tick_size
        ):
            raise FoundationValidationError(
                "ContractSpecificationRecord.tick_size mismatches instrument.tick_size."
            )
        return self


class TradingSessionCalendarRecord(BaseModel):
    """Versioned exchange calendar & holiday record anchored to exchange circulars."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_id: str
    calendar: HistoricalExchangeCalendar
    circular_reference: str
    known_as_of_utc: datetime
    provenance: HistoricalDataProvenance
    dataset_version: str

    @field_validator("record_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return validate_bounded_text(value, "record_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("circular_reference", mode="before")
    @classmethod
    def _val_circ(cls, value: object) -> str:
        return validate_bounded_text(value, "circular_reference", max_length=MAX_TEXT_LENGTH)

    @field_validator("known_as_of_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "known_as_of_utc")

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")


class ExpiryScheduleRecord(BaseModel):
    """Effective-dated expiry weekday & holiday-shift rule with circular citation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schedule_record_id: str
    underlying_symbol: str
    rule: ExpiryScheduleRule
    circular_reference: str
    known_as_of_utc: datetime
    provenance: HistoricalDataProvenance
    dataset_version: str

    @field_validator("schedule_record_id", "underlying_symbol", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH, uppercase=True
        )

    @field_validator("circular_reference", mode="before")
    @classmethod
    def _val_circ(cls, value: object) -> str:
        return validate_bounded_text(value, "circular_reference", max_length=MAX_TEXT_LENGTH)

    @field_validator("known_as_of_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "known_as_of_utc")

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")


class LotSizeHistoryRecord(BaseModel):
    """Effective-dated historical F&O lot-size & freeze-quantity revision entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lot_record_id: str
    underlying_symbol: str
    lot_size: Decimal
    freeze_quantity: Decimal | None = None
    effective_from_date: date
    effective_to_date: date | None = None
    applies_to_existing_contracts: bool = False
    circular_reference: str
    available_at_utc: datetime
    provenance: HistoricalDataProvenance
    dataset_version: str

    @field_validator("lot_record_id", "underlying_symbol", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("lot_size", mode="before")
    @classmethod
    def _val_lot(cls, value: object) -> Decimal:
        d = coerce_pos_decimal_field(value, "lot_size")
        if d != d.to_integral_value():
            raise FoundationValidationError("lot_size must be a positive integer Decimal.")
        return d

    @field_validator("freeze_quantity", mode="before")
    @classmethod
    def _val_frz(cls, value: object) -> Decimal | None:
        return coerce_opt_pos_decimal_field(value, "freeze_quantity")

    @field_validator("effective_from_date", "effective_to_date", mode="before")
    @classmethod
    def _val_dates(cls, value: object, info: Any) -> date | None:
        if value is None and info.field_name == "effective_to_date":
            return None
        return validate_strict_date_field(value, str(info.field_name))

    @field_validator("applies_to_existing_contracts", mode="before")
    @classmethod
    def _val_bool(cls, value: object) -> bool:
        return validate_strict_bool(value, "applies_to_existing_contracts")

    @field_validator("circular_reference", mode="before")
    @classmethod
    def _val_circ(cls, value: object) -> str:
        return validate_bounded_text(value, "circular_reference", max_length=MAX_TEXT_LENGTH)

    @field_validator("available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "available_at_utc")

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @model_validator(mode="after")
    def _val_dates_order(self) -> LotSizeHistoryRecord:
        if self.effective_to_date is not None and self.effective_to_date < self.effective_from_date:
            raise FoundationValidationError("effective_to_date cannot precede effective_from_date.")
        return self


class CorporateActionEvent(BaseModel):
    """Canonical corporate-action envelope wrapping Phase 10 CorporateActionRecord."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: CorporateActionRecord
    record_date: date | None = None
    remarks: str | None = None
    provenance: HistoricalDataProvenance
    dataset_version: str

    @field_validator("record_date", mode="before")
    @classmethod
    def _val_rec_date(cls, value: object) -> date | None:
        if value is None:
            return None
        return validate_strict_date_field(value, "record_date")

    @field_validator("remarks", mode="before")
    @classmethod
    def _val_rem(cls, value: object) -> str | None:
        return validate_opt_bounded_text(value, "remarks", max_length=MAX_TEXT_LENGTH)

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")


class IndiaVixObservation(BaseModel):
    """Canonical daily/intraday India VIX index observation (volume explicitly zero)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str = "NSE:INDEX:INDIAVIX"
    observation_timestamp_utc: datetime
    available_at_utc: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    previous_close: Decimal | None = None
    currency: str = "INR"
    provenance: HistoricalDataProvenance
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    dataset_version: str

    @field_validator("canonical_instrument_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return validate_bounded_text(
            value, "canonical_instrument_id", max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("open", "high", "low", "close", mode="before")
    @classmethod
    def _val_ohlc(cls, value: object, info: Any) -> Decimal:
        return coerce_pos_decimal_field(value, str(info.field_name))

    @field_validator("previous_close", mode="before")
    @classmethod
    def _val_prev(cls, value: object) -> Decimal | None:
        return coerce_opt_pos_decimal_field(value, "previous_close")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_currency(value, "currency")

    @field_validator("quality_status", mode="before")
    @classmethod
    def _val_qual(cls, value: object) -> DataQualityStatus:
        return _validate_quality_status(value)

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @model_validator(mode="after")
    def _val_invariants(self) -> IndiaVixObservation:
        if self.available_at_utc < self.observation_timestamp_utc:
            raise FoundationValidationError(
                "IndiaVixObservation available_at_utc cannot precede observation_timestamp_utc."
            )
        if (
            self.low > self.high
            or self.low > min(self.open, self.close)
            or self.high < max(self.open, self.close)
        ):
            raise FoundationValidationError("IndiaVixObservation violates OHLC envelope.")
        return self

    def to_historical_price_bar(self) -> HistoricalPriceBar:
        """Project to Phase 10 HistoricalPriceBar with zero volume."""
        return HistoricalPriceBar(
            canonical_instrument_id=self.canonical_instrument_id,
            interval=BarInterval.ONE_DAY,
            observation_timestamp_utc=self.observation_timestamp_utc,
            available_at_utc=self.available_at_utc,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            adjusted_close=None,
            volume=_ZERO,
            open_interest=None,
            currency=self.currency,
            provenance=self.provenance,
            quality_status=self.quality_status,
        )

    def to_underlying_observation(self) -> HistoricalUnderlyingObservation:
        """Project to HistoricalUnderlyingObservation using VIX close as spot level."""
        return HistoricalUnderlyingObservation(
            underlying_id=self.canonical_instrument_id,
            price=self.close,
            volume=None,
            currency=self.currency,
            quote_timestamp_utc=self.observation_timestamp_utc,
            observation_timestamp_utc=self.observation_timestamp_utc,
            available_at_utc=self.available_at_utc,
            session_status=TradingSessionStatus.REGULAR,
            quality_status=self.quality_status,
            provenance=self.provenance,
        )


class RiskFreeRateObservation(BaseModel):
    """Canonical causal risk-free interest rate curve observation (RBI T-Bill / FBIL MIBOR)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rate_id: str
    benchmark: ReferenceRateBenchmark
    tenor_days: int
    rate_annualized: Decimal
    day_count_basis: str = "ACT/365"
    currency: str = "INR"
    observation_date: date
    available_at_utc: datetime
    provenance: HistoricalDataProvenance
    dataset_version: str

    @field_validator("rate_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return validate_bounded_text(value, "rate_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("benchmark", mode="before")
    @classmethod
    def _val_bm(cls, value: object) -> ReferenceRateBenchmark:
        return validate_enum_member(value, ReferenceRateBenchmark, "benchmark")

    @field_validator("tenor_days", mode="before")
    @classmethod
    def _val_tenor(cls, value: object) -> int:
        return validate_strict_int(value, "tenor_days", minimum=1, maximum=36_500)

    @field_validator("rate_annualized", mode="before")
    @classmethod
    def _val_rate(cls, value: object) -> Decimal:
        d = coerce_decimal_field(value, "rate_annualized")
        if d < _MIN_RATE or d > _MAX_RATE:
            raise FoundationValidationError(
                f"rate_annualized must lie in [{_MIN_RATE}, {_MAX_RATE}]; got {d}."
            )
        return d

    @field_validator("day_count_basis", mode="before")
    @classmethod
    def _val_dc(cls, value: object) -> str:
        cleaned = validate_bounded_text(value, "day_count_basis", max_length=16, uppercase=True)
        if cleaned not in ("ACT/365", "ACT/360", "30/360"):
            raise FoundationValidationError(f"Unsupported day_count_basis '{cleaned}'.")
        return cleaned

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_currency(value, "currency")

    @field_validator("observation_date", mode="before")
    @classmethod
    def _val_obs_date(cls, value: object) -> date:
        return validate_strict_date_field(value, "observation_date")

    @field_validator("available_at_utc", mode="before")
    @classmethod
    def _val_avail(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "available_at_utc")

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @model_validator(mode="after")
    def _val_causality(self) -> RiskFreeRateObservation:
        if self.available_at_utc.astimezone(UTC).date() < self.observation_date:
            raise FoundationValidationError(
                "RiskFreeRateObservation available_at_utc date cannot precede observation_date."
            )
        return self


class VersionedTransactionFeeRecord(BaseModel):
    """Canonical effective-dated Indian transaction cost & statutory tax schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schedule_id: str
    jurisdiction: str = "IN"
    exchange: str = "NSE"
    segment: str = "NFO"
    currency: str = "INR"
    effective_from_date: date
    effective_to_date: date | None = None
    authoritative_source_references: tuple[str, ...]
    brokerage_kind: str = "FLAT_PER_ORDER"
    brokerage_value: Decimal | None = None
    brokerage_min_per_order: Decimal = _ZERO
    brokerage_max_per_order: Decimal | None = None
    apply_brokerage_per_order_once: bool = True
    exchange_txn_rate_on_premium: Decimal | None = None
    clearing_charge_rate_on_premium: Decimal | None = None
    stt_sell_rate_on_premium: Decimal | None = None
    stt_exercise_rate_on_settlement: Decimal | None = None
    sebi_turnover_rate: Decimal | None = None
    ipft_rate_on_premium: Decimal | None = None
    stamp_duty_buy_rate_on_premium: Decimal | None = None
    gst_rate: Decimal | None = None
    other_statutory_rate_on_premium: Decimal | None = None
    rounding_rule: str = "HALF_EVEN_PAISE"
    stt_rounding_rule: str = "HALF_UP_RUPEE"
    strict_require_all_components: bool = False
    dataset_version: str
    metadata: Mapping[str, str] = Field(default_factory=_empty_str_map)

    @field_validator("schedule_id", mode="before")
    @classmethod
    def _val_sid(cls, value: object) -> str:
        return validate_bounded_text(value, "schedule_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("jurisdiction", "exchange", "segment", mode="before")
    @classmethod
    def _val_tags(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=32, uppercase=True)

    @field_validator("brokerage_kind", "rounding_rule", "stt_rounding_rule", mode="before")
    @classmethod
    def _val_rule_tags(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=64, uppercase=True)

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_currency(value, "currency")

    @field_validator("effective_from_date", "effective_to_date", mode="before")
    @classmethod
    def _val_dates(cls, value: object, info: Any) -> date | None:
        if value is None and info.field_name == "effective_to_date":
            return None
        return validate_strict_date_field(value, str(info.field_name))

    @field_validator("authoritative_source_references", mode="before")
    @classmethod
    def _val_refs(cls, value: object) -> tuple[str, ...]:
        raw = validate_seq(value, "authoritative_source_references", min_items=1, max_items=64)
        return tuple(validate_bounded_text(x, "citation", max_length=256) for x in raw)

    @field_validator(
        "brokerage_value",
        "brokerage_min_per_order",
        "brokerage_max_per_order",
        mode="before",
    )
    @classmethod
    def _val_brok(cls, value: object, info: Any) -> Decimal | None:
        if value is None and info.field_name != "brokerage_min_per_order":
            return None
        return coerce_nonneg_decimal_field(value, str(info.field_name))

    @field_validator(
        "exchange_txn_rate_on_premium",
        "clearing_charge_rate_on_premium",
        "stt_sell_rate_on_premium",
        "stt_exercise_rate_on_settlement",
        "sebi_turnover_rate",
        "ipft_rate_on_premium",
        "stamp_duty_buy_rate_on_premium",
        "gst_rate",
        "other_statutory_rate_on_premium",
        mode="before",
    )
    @classmethod
    def _val_rates(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        d = coerce_nonneg_decimal_field(value, str(info.field_name))
        if d > _ONE:
            raise FoundationValidationError(f"{info.field_name} must be <= 1; received {d}.")
        return d

    @field_validator(
        "apply_brokerage_per_order_once", "strict_require_all_components", mode="before"
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta(cls, value: object) -> Mapping[str, str]:
        return freeze_str_map(value, "metadata")

    @field_serializer("metadata")
    def _ser_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _val_dates_order(self) -> VersionedTransactionFeeRecord:
        if self.effective_to_date is not None and self.effective_to_date < self.effective_from_date:
            raise FoundationValidationError("effective_to_date cannot precede effective_from_date.")
        return self

    def covers_date(self, trade_date: date) -> bool:
        """Return True iff `trade_date` falls within inclusive effective window."""
        d = validate_strict_date_field(trade_date, "trade_date")
        if d < self.effective_from_date:
            return False
        return self.effective_to_date is None or d <= self.effective_to_date

    def to_backtest_schedule_dict(self) -> dict[str, Any]:
        """Export keyword dictionary directly compatible with VersionedFeeSchedule."""
        return {
            "schedule_id": self.schedule_id,
            "jurisdiction": self.jurisdiction,
            "exchange": self.exchange,
            "segment": self.segment,
            "currency": self.currency,
            "effective_from_date": self.effective_from_date,
            "effective_to_date": self.effective_to_date,
            "authoritative_source_references": self.authoritative_source_references,
            "brokerage_kind": self.brokerage_kind,
            "brokerage_value": self.brokerage_value,
            "brokerage_min_per_order": self.brokerage_min_per_order,
            "brokerage_max_per_order": self.brokerage_max_per_order,
            "apply_brokerage_per_order_once": self.apply_brokerage_per_order_once,
            "exchange_txn_rate_on_premium": self.exchange_txn_rate_on_premium,
            "clearing_charge_rate_on_premium": self.clearing_charge_rate_on_premium,
            "stt_sell_rate_on_premium": self.stt_sell_rate_on_premium,
            "stt_exercise_rate_on_settlement": self.stt_exercise_rate_on_settlement,
            "sebi_turnover_rate": self.sebi_turnover_rate,
            "ipft_rate_on_premium": self.ipft_rate_on_premium,
            "stamp_duty_buy_rate_on_premium": self.stamp_duty_buy_rate_on_premium,
            "gst_rate": self.gst_rate,
            "other_statutory_rate_on_premium": self.other_statutory_rate_on_premium,
            "rounding_rule": self.rounding_rule,
            "stt_rounding_rule": self.stt_rounding_rule,
            "strict_require_all_components": self.strict_require_all_components,
            "metadata": dict(self.metadata),
        }


class FoundationQualityFinding(BaseModel):
    """Structured audit finding emitted by a Phase 13.2 data-integrity gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    control_name: str
    item_key: str
    finding: HistoricalValidationFinding
    rejected: bool


class FoundationQualityReport(BaseModel):
    """Tamper-evident integrity & quality audit summary for an ingested batch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_id: str
    ingestion_id: str
    dataset_kind: FoundationDatasetKind
    dataset_version: str
    evaluated_count: int
    accepted_count: int
    rejected_count: int
    duplicate_count: int = 0
    conflict_count: int = 0
    crossed_or_stale_count: int = 0
    missing_session_dates: tuple[date, ...] = ()
    grade_counts: Mapping[str, int] = Field(default_factory=_empty_int_map)
    finding_counts_by_code: Mapping[str, int] = Field(default_factory=_empty_int_map)
    rejected_items: tuple[FoundationQualityFinding, ...] = ()
    passed_fail_closed_gate: bool
    failures: tuple[str, ...] = ()
    report_checksum_sha256: str = ""

    @field_validator("report_id", "ingestion_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("dataset_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> FoundationDatasetKind:
        return validate_enum_member(value, FoundationDatasetKind, "dataset_kind")

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @field_validator(
        "evaluated_count",
        "accepted_count",
        "rejected_count",
        "duplicate_count",
        "conflict_count",
        "crossed_or_stale_count",
        mode="before",
    )
    @classmethod
    def _val_cnt(cls, value: object, info: Any) -> int:
        return validate_strict_int(value, str(info.field_name), minimum=0)

    @field_validator("missing_session_dates", mode="before")
    @classmethod
    def _val_dates(cls, value: object) -> tuple[date, ...]:
        raw = validate_seq(value, "missing_session_dates", max_items=5_000)
        return tuple(sorted({validate_strict_date_field(d, "missing_date") for d in raw}))

    @field_validator("grade_counts", "finding_counts_by_code", mode="before")
    @classmethod
    def _val_cnt_map(cls, value: object, info: Any) -> Mapping[str, int]:
        if not isinstance(value, Mapping):
            raise FoundationValidationError(f"{info.field_name} must be a mapping.")
        cleaned = {
            validate_bounded_text(k, f"{info.field_name}.key", max_length=64): validate_strict_int(
                v, f"{info.field_name}[{k}]", minimum=0
            )
            for k, v in sorted(value.items(), key=lambda p: str(p[0]))
        }
        return MappingProxyType(cleaned)

    @field_validator("passed_fail_closed_gate", mode="before")
    @classmethod
    def _val_ok(cls, value: object) -> bool:
        return validate_strict_bool(value, "passed_fail_closed_gate")

    @field_validator("failures", mode="before")
    @classmethod
    def _val_fail(cls, value: object) -> tuple[str, ...]:
        raw = validate_seq(value, "failures", max_items=256)
        return tuple(
            validate_bounded_text(x, "failures[]", max_length=MAX_TEXT_LENGTH) for x in raw
        )

    @field_serializer("grade_counts", "finding_counts_by_code")
    def _ser_cnt_map(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)

    @model_validator(mode="after")
    def _val_report(self) -> FoundationQualityReport:
        if self.accepted_count + self.rejected_count > self.evaluated_count:
            raise FoundationValidationError(
                "accepted_count + rejected_count cannot exceed evaluated_count."
            )
        if not self.passed_fail_closed_gate and not self.failures:
            raise FoundationValidationError(
                "Failed quality report must provide non-empty failures."
            )
        if self.passed_fail_closed_gate and (self.conflict_count > 0 or self.failures):
            raise FoundationValidationError(
                "passed_fail_closed_gate cannot be True with unresolved conflicts or failures."
            )
        expected = compute_foundation_sha256(
            {
                "report_id": self.report_id,
                "ingestion_id": self.ingestion_id,
                "dataset_kind": self.dataset_kind.value,
                "dataset_version": self.dataset_version,
                "evaluated_count": self.evaluated_count,
                "accepted_count": self.accepted_count,
                "rejected_count": self.rejected_count,
                "duplicate_count": self.duplicate_count,
                "conflict_count": self.conflict_count,
                "crossed_or_stale_count": self.crossed_or_stale_count,
                "missing_session_dates": self.missing_session_dates,
                "grade_counts": dict(self.grade_counts),
                "finding_counts_by_code": dict(self.finding_counts_by_code),
                "passed_fail_closed_gate": self.passed_fail_closed_gate,
                "failures": self.failures,
            }
        )
        if not self.report_checksum_sha256:
            object.__setattr__(self, "report_checksum_sha256", expected)
        elif self.report_checksum_sha256 != expected:
            raise FoundationValidationError(
                "FoundationQualityReport report_checksum_sha256 fails tamper check."
            )
        return self


class FoundationIngestionRecord(BaseModel):
    """Immutable durable ledger record tracking one idempotent ingestion execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ingestion_id: str
    dataset_kind: FoundationDatasetKind
    dataset_version: str
    source_manifest_id: str
    raw_sha256: str
    normalized_sha256: str | None = None
    storage_tiers: tuple[FoundationStorageTier, ...]
    submitted_count: int
    accepted_count: int
    rejected_count: int
    duplicate_count: int
    conflict_count: int
    persisted_count: int
    is_idempotent_replay: bool = False
    started_at_utc: datetime
    completed_at_utc: datetime
    quality_report_checksum_sha256: str
    notes: str | None = None

    @field_validator("ingestion_id", "source_manifest_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("dataset_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> FoundationDatasetKind:
        return validate_enum_member(value, FoundationDatasetKind, "dataset_kind")

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return validate_dataset_version(value, "dataset_version")

    @field_validator("raw_sha256", "quality_report_checksum_sha256", mode="before")
    @classmethod
    def _val_shas(cls, value: object, info: Any) -> str:
        return validate_sha256_required(value, str(info.field_name))

    @field_validator("normalized_sha256", mode="before")
    @classmethod
    def _val_opt_sha(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_sha256_required(value, "normalized_sha256")

    @field_validator("storage_tiers", mode="before")
    @classmethod
    def _val_tiers(cls, value: object) -> tuple[FoundationStorageTier, ...]:
        raw = validate_seq(value, "storage_tiers", min_items=1, max_items=8)
        return tuple(validate_enum_member(x, FoundationStorageTier, "storage_tiers[]") for x in raw)

    @field_validator(
        "submitted_count",
        "accepted_count",
        "rejected_count",
        "duplicate_count",
        "conflict_count",
        "persisted_count",
        mode="before",
    )
    @classmethod
    def _val_cnt(cls, value: object, info: Any) -> int:
        return validate_strict_int(value, str(info.field_name), minimum=0)

    @field_validator("is_idempotent_replay", mode="before")
    @classmethod
    def _val_bool(cls, value: object) -> bool:
        return validate_strict_bool(value, "is_idempotent_replay")

    @field_validator("started_at_utc", "completed_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("notes", mode="before")
    @classmethod
    def _val_notes(cls, value: object) -> str | None:
        return validate_opt_bounded_text(value, "notes", max_length=MAX_TEXT_LENGTH)

    @model_validator(mode="after")
    def _val_run(self) -> FoundationIngestionRecord:
        if self.completed_at_utc < self.started_at_utc:
            raise FoundationValidationError("completed_at_utc cannot precede started_at_utc.")
        if self.accepted_count + self.rejected_count > self.submitted_count:
            raise FoundationValidationError(
                "accepted_count + rejected_count cannot exceed submitted_count."
            )
        return self


class AcquisitionSourceRecord(BaseModel):
    """Auditable metadata record for an officially acquired or circular-derived dataset file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    dataset_kind: FoundationDatasetKind
    source_format: SourceFormatKind
    access_status: AcquisitionAccessStatus
    source_name: str
    source_url: str
    relative_path: str
    sha256: str
    byte_size: int
    downloaded_at_utc: datetime
    publication_date: date | None = None
    effective_from_date: date | None = None
    effective_to_date: date | None = None
    licensing_conditions: str
    notes: str | None = None

    @field_validator("source_id", "source_name", mode="before")
    @classmethod
    def _val_names(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("dataset_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> FoundationDatasetKind:
        return validate_enum_member(value, FoundationDatasetKind, "dataset_kind")

    @field_validator("source_format", mode="before")
    @classmethod
    def _val_fmt(cls, value: object) -> SourceFormatKind:
        return validate_enum_member(value, SourceFormatKind, "source_format")

    @field_validator("access_status", mode="before")
    @classmethod
    def _val_status(cls, value: object) -> AcquisitionAccessStatus:
        return validate_enum_member(value, AcquisitionAccessStatus, "access_status")

    @field_validator("source_url", "relative_path", "licensing_conditions", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_TEXT_LENGTH)

    @field_validator("sha256", mode="before")
    @classmethod
    def _val_sha(cls, value: object) -> str:
        return validate_sha256_required(value, "sha256")

    @field_validator("byte_size", mode="before")
    @classmethod
    def _val_bytes(cls, value: object) -> int:
        return validate_strict_int(value, "byte_size", minimum=1, maximum=1_000_000_000)

    @field_validator("downloaded_at_utc", mode="before")
    @classmethod
    def _val_dt(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "downloaded_at_utc")

    @field_validator("publication_date", "effective_from_date", "effective_to_date", mode="before")
    @classmethod
    def _val_dates(cls, value: object, info: Any) -> date | None:
        if value is None:
            return None
        return validate_strict_date_field(value, str(info.field_name))

    @field_validator("notes", mode="before")
    @classmethod
    def _val_notes(cls, value: object) -> str | None:
        return validate_opt_bounded_text(value, "notes", max_length=MAX_TEXT_LENGTH)


class BlockedSourceRecord(BaseModel):
    """Honest record of an external dataset that could not be obtained via static unauth fetch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_kind: FoundationDatasetKind
    source_name: str
    attempted_urls: tuple[str, ...]
    attempted_at_utc: datetime
    blocker_category: str
    blocker_details: str
    resolution_requirement: str

    @field_validator("dataset_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> FoundationDatasetKind:
        return validate_enum_member(value, FoundationDatasetKind, "dataset_kind")

    @field_validator("source_name", "blocker_category", mode="before")
    @classmethod
    def _val_short(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("attempted_urls", mode="before")
    @classmethod
    def _val_urls(cls, value: object) -> tuple[str, ...]:
        raw = validate_seq(value, "attempted_urls", min_items=1, max_items=16)
        return tuple(
            validate_bounded_text(u, "attempted_urls[]", max_length=MAX_TEXT_LENGTH) for u in raw
        )

    @field_validator("attempted_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "attempted_at_utc")

    @field_validator("blocker_details", "resolution_requirement", mode="before")
    @classmethod
    def _val_long(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_TEXT_LENGTH)


class DatasetQualityMetrics(BaseModel):
    """Quantitative Stage 5 dataset quality breakdown without silent imputation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_trading_sessions: int
    observed_trading_sessions: int
    session_completeness_ratio: Decimal
    distinct_underlyings_covered: int
    distinct_contracts_covered: int
    distinct_expiries_covered: int
    distinct_strikes_covered: int
    missing_session_count: int
    duplicate_record_count: int
    conflict_record_count: int
    invalid_price_count: int
    zero_ltp_option_rows: int = 0
    zero_settle_option_rows: int = 0
    eod_settlement_quote_count: int = 0
    observed_l1_quote_count: int = 0
    risk_free_rate_count: int = 0
    corporate_action_count: int = 0
    corporate_action_consistent: bool
    contract_spec_consistent: bool
    fee_schedule_coverage_complete: bool
    provenance_integrity_verified: bool

    @field_validator(
        "expected_trading_sessions",
        "observed_trading_sessions",
        "distinct_underlyings_covered",
        "distinct_contracts_covered",
        "distinct_expiries_covered",
        "distinct_strikes_covered",
        "missing_session_count",
        "duplicate_record_count",
        "conflict_record_count",
        "invalid_price_count",
        "zero_ltp_option_rows",
        "zero_settle_option_rows",
        "eod_settlement_quote_count",
        "observed_l1_quote_count",
        "risk_free_rate_count",
        "corporate_action_count",
        mode="before",
    )
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_strict_int(value, str(info.field_name), minimum=0)

    @field_validator("session_completeness_ratio", mode="before")
    @classmethod
    def _val_ratio(cls, value: object) -> Decimal:
        d = coerce_nonneg_decimal_field(value, "session_completeness_ratio")
        if d > _ONE:
            raise FoundationValidationError("session_completeness_ratio cannot exceed 1.")
        return d

    @field_validator(
        "corporate_action_consistent",
        "contract_spec_consistent",
        "fee_schedule_coverage_complete",
        "provenance_integrity_verified",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))


class WindowedCoverageAssessment(BaseModel):
    """Fail-closed completeness telemetry for a contiguous target walk-forward window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_start_date: date
    window_end_date: date
    expected_sessions: int
    observed_sessions: int
    missing_session_dates: tuple[date, ...] = ()
    session_completeness_ratio: Decimal
    derivatives_rows_in_window: int
    equity_index_rows_in_window: int
    india_vix_rows_in_window: int
    risk_free_rate_observations_in_window: int
    observed_l1_quotes_in_window: int = 0
    continuous_eod_window_complete: bool
    ready_for_observed_l1_walk_forward: bool

    @field_validator("window_start_date", "window_end_date", mode="before")
    @classmethod
    def _val_win_dates(cls, value: object, info: Any) -> date:
        return validate_strict_date_field(value, str(info.field_name))

    @field_validator(
        "expected_sessions",
        "observed_sessions",
        "derivatives_rows_in_window",
        "equity_index_rows_in_window",
        "india_vix_rows_in_window",
        "risk_free_rate_observations_in_window",
        "observed_l1_quotes_in_window",
        mode="before",
    )
    @classmethod
    def _val_win_ints(cls, value: object, info: Any) -> int:
        return validate_strict_int(value, str(info.field_name), minimum=0)

    @field_validator("missing_session_dates", mode="before")
    @classmethod
    def _val_missing_dates(cls, value: object) -> tuple[date, ...]:
        raw = validate_seq(value, "missing_session_dates", max_items=5_000)
        return tuple(validate_strict_date_field(x, "missing_session_dates[]") for x in raw)

    @field_validator("session_completeness_ratio", mode="before")
    @classmethod
    def _val_win_ratio(cls, value: object) -> Decimal:
        d = coerce_nonneg_decimal_field(value, "session_completeness_ratio")
        if d > _ONE:
            raise FoundationValidationError("session_completeness_ratio cannot exceed 1.")
        return d

    @field_validator(
        "continuous_eod_window_complete", "ready_for_observed_l1_walk_forward", mode="before"
    )
    @classmethod
    def _val_win_bools(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _val_window_gates(self) -> WindowedCoverageAssessment:
        if self.window_end_date < self.window_start_date:
            raise FoundationValidationError("window_end_date cannot precede window_start_date.")
        if self.continuous_eod_window_complete and (
            self.expected_sessions == 0
            or self.observed_sessions != self.expected_sessions
            or len(self.missing_session_dates) > 0
            or self.session_completeness_ratio != _ONE
            or self.derivatives_rows_in_window == 0
            or self.equity_index_rows_in_window == 0
            or self.india_vix_rows_in_window == 0
        ):
            raise FoundationValidationError(
                "continuous_eod_window_complete=True requires 100% expected session alignment, "
                "zero missing_session_dates, and non-empty F&O, equity/index, and VIX coverage."
            )
        if self.ready_for_observed_l1_walk_forward and (
            not self.continuous_eod_window_complete or self.observed_l1_quotes_in_window == 0
        ):
            raise FoundationValidationError(
                "ready_for_observed_l1_walk_forward=True requires continuous_eod_window_complete "
                "and observed L1 quotes."
            )
        return self


class Phase13DatasetQualityReport(BaseModel):
    """Comprehensive Stage 5 dataset-level quality assessment report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_id: str
    generated_at_utc: datetime
    date_range_start: date | None = None
    date_range_end: date | None = None
    overall_completeness: CompletenessStatus
    ready_for_continuous_walk_forward: bool
    ready_for_observed_l1_backtesting: bool
    ready_for_structural_parser_and_regime_research: bool
    acceptance_thresholds: Mapping[str, str]
    section_statuses: Mapping[str, CompletenessStatus]
    metrics: DatasetQualityMetrics
    continuous_window: WindowedCoverageAssessment | None = None
    gaps_and_blockers: tuple[str, ...] = ()
    report_checksum_sha256: str = ""

    @field_validator("report_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return validate_bounded_text(value, "report_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("generated_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "generated_at_utc")

    @field_validator("date_range_start", "date_range_end", mode="before")
    @classmethod
    def _val_dates(cls, value: object, info: Any) -> date | None:
        if value is None:
            return None
        return validate_strict_date_field(value, str(info.field_name))

    @field_validator("overall_completeness", mode="before")
    @classmethod
    def _val_comp(cls, value: object) -> CompletenessStatus:
        return validate_enum_member(value, CompletenessStatus, "overall_completeness")

    @field_validator(
        "ready_for_continuous_walk_forward",
        "ready_for_observed_l1_backtesting",
        "ready_for_structural_parser_and_regime_research",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))

    @field_validator("acceptance_thresholds", mode="before")
    @classmethod
    def _val_thresh(cls, value: object) -> Mapping[str, str]:
        return freeze_str_map(value, "acceptance_thresholds")

    @field_validator("section_statuses", mode="before")
    @classmethod
    def _val_sec(cls, value: object) -> Mapping[str, CompletenessStatus]:
        if not isinstance(value, Mapping):
            raise FoundationValidationError("section_statuses must be a mapping.")
        return MappingProxyType(
            {
                validate_bounded_text(
                    k, "section_statuses.key", max_length=64
                ): validate_enum_member(v, CompletenessStatus, f"section_statuses[{k}]")
                for k, v in sorted(value.items(), key=lambda p: str(p[0]))
            }
        )

    @field_serializer("acceptance_thresholds", "section_statuses")
    def _ser_maps(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return {str(k): v.value if hasattr(v, "value") else v for k, v in value.items()}

    @field_validator("gaps_and_blockers", mode="before")
    @classmethod
    def _val_gaps(cls, value: object) -> tuple[str, ...]:
        raw = validate_seq(value, "gaps_and_blockers", max_items=128)
        return tuple(
            validate_bounded_text(x, "gaps_and_blockers[]", max_length=MAX_TEXT_LENGTH) for x in raw
        )

    @model_validator(mode="after")
    def _seal_report(self) -> Phase13DatasetQualityReport:
        # Enforce honesty: EOD-only or missing sessions cannot falsely claim L1 or WF readiness.
        if self.metrics.observed_l1_quote_count == 0 and self.ready_for_observed_l1_backtesting:
            raise FoundationValidationError(
                "Cannot mark ready_for_observed_l1_backtesting=True with zero L1 quotes."
            )
        if self.metrics.missing_session_count > 0 and self.ready_for_continuous_walk_forward:
            raise FoundationValidationError(
                "Cannot mark ready_for_continuous_walk_forward=True when missing sessions exist."
            )
        if self.ready_for_continuous_walk_forward and (
            self.metrics.observed_l1_quote_count == 0
            or self.metrics.conflict_record_count > 0
            or self.metrics.invalid_price_count > 0
            or not self.metrics.provenance_integrity_verified
            or not self.metrics.fee_schedule_coverage_complete
        ):
            raise FoundationValidationError(
                "ready_for_continuous_walk_forward=True requires L1 quotes, zero conflicts/invalid "
                "prices, verified provenance, and complete fee coverage."
            )
        payload = self.model_dump(mode="json", exclude={"report_checksum_sha256"})
        digest = compute_foundation_sha256(payload)
        if self.report_checksum_sha256 and self.report_checksum_sha256 != digest:
            raise FoundationValidationError(
                "Phase13DatasetQualityReport report_checksum_sha256 fails tamper check."
            )
        object.__setattr__(self, "report_checksum_sha256", digest)
        return self


class DatasetCatalogEntry(BaseModel):
    """Single reproducible dataset inventory entry for Stage 6 catalog reporting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_identifier: str
    dataset_kind: FoundationDatasetKind
    source: str
    source_format: SourceFormatKind
    date_range_start: date | None = None
    date_range_end: date | None = None
    instruments: tuple[str, ...] = ()
    record_count: int
    file_count: int
    checksums_sha256: tuple[str, ...] = ()
    provenance_grade: HistoricalDataGrade
    data_quality_status: CompletenessStatus
    licensing_restrictions: str
    known_gaps: tuple[str, ...] = ()

    @field_validator("dataset_identifier", "source", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("dataset_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> FoundationDatasetKind:
        return validate_enum_member(value, FoundationDatasetKind, "dataset_kind")

    @field_validator("source_format", mode="before")
    @classmethod
    def _val_fmt(cls, value: object) -> SourceFormatKind:
        return validate_enum_member(value, SourceFormatKind, "source_format")

    @field_validator("date_range_start", "date_range_end", mode="before")
    @classmethod
    def _val_dates(cls, value: object, info: Any) -> date | None:
        if value is None:
            return None
        return validate_strict_date_field(value, str(info.field_name))

    @field_validator("instruments", mode="before")
    @classmethod
    def _val_insts(cls, value: object) -> tuple[str, ...]:
        raw = validate_seq(value, "instruments", max_items=10_000)
        return tuple(
            validate_bounded_text(x, "instruments[]", max_length=MAX_IDENTIFIER_LENGTH) for x in raw
        )

    @field_validator("record_count", "file_count", mode="before")
    @classmethod
    def _val_cnt(cls, value: object, info: Any) -> int:
        return validate_strict_int(value, str(info.field_name), minimum=0)

    @field_validator("checksums_sha256", mode="before")
    @classmethod
    def _val_shas(cls, value: object) -> tuple[str, ...]:
        raw = validate_seq(value, "checksums_sha256", max_items=5_000)
        return tuple(validate_sha256_required(x, "checksums_sha256[]") for x in raw)

    @field_validator("provenance_grade", mode="before")
    @classmethod
    def _val_grade(cls, value: object) -> HistoricalDataGrade:
        return validate_enum_member(value, HistoricalDataGrade, "provenance_grade")

    @field_validator("data_quality_status", mode="before")
    @classmethod
    def _val_dqs(cls, value: object) -> CompletenessStatus:
        return validate_enum_member(value, CompletenessStatus, "data_quality_status")

    @field_validator("licensing_restrictions", mode="before")
    @classmethod
    def _val_lic(cls, value: object) -> str:
        return validate_bounded_text(value, "licensing_restrictions", max_length=MAX_TEXT_LENGTH)

    @field_validator("known_gaps", mode="before")
    @classmethod
    def _val_gaps(cls, value: object) -> tuple[str, ...]:
        raw = validate_seq(value, "known_gaps", max_items=64)
        return tuple(
            validate_bounded_text(x, "known_gaps[]", max_length=MAX_TEXT_LENGTH) for x in raw
        )


class DatasetCatalog(BaseModel):
    """Complete Stage 6 reproducible dataset inventory with SHA-256 verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    catalog_id: str
    generated_at_utc: datetime
    repository_root: str
    entries: tuple[DatasetCatalogEntry, ...]
    blocked_sources: tuple[BlockedSourceRecord, ...] = ()
    catalog_checksum_sha256: str = ""

    @field_validator("catalog_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return validate_bounded_text(value, "catalog_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("generated_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "generated_at_utc")

    @field_validator("repository_root", mode="before")
    @classmethod
    def _val_root(cls, value: object) -> str:
        return validate_bounded_text(value, "repository_root", max_length=MAX_TEXT_LENGTH)

    @model_validator(mode="after")
    def _seal_catalog(self) -> DatasetCatalog:
        payload = self.model_dump(mode="json", exclude={"catalog_checksum_sha256"})
        digest = compute_foundation_sha256(payload)
        if self.catalog_checksum_sha256 and self.catalog_checksum_sha256 != digest:
            raise FoundationValidationError(
                "DatasetCatalog catalog_checksum_sha256 fails tamper check."
            )
        object.__setattr__(self, "catalog_checksum_sha256", digest)
        return self

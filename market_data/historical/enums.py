"""Enumerations for Phase 10.2 historical data models, calendars, and quality grading."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "BhavcopyFormat",
    "ConflictPolicy",
    "CorporateActionType",
    "DataOrigin",
    "DuplicateResolutionStatus",
    "ExpiryCadence",
    "HistoricalDataGrade",
    "HistoricalRecordType",
    "HistoricalValidationCode",
    "StorageBackendKind",
    "ValidationSeverity",
]


class HistoricalDataGrade(StrEnum):
    """Explainable quality tier assigned to historical quotes and snapshots."""

    GOLD = "GOLD"
    SILVER = "SILVER"
    BRONZE = "BRONZE"
    REJECTED = "REJECTED"


class DataOrigin(StrEnum):
    """Provenance classification separating actual observations from synthetic reconstructions."""

    OBSERVED = "OBSERVED"
    EXCHANGE_SETTLEMENT = "EXCHANGE_SETTLEMENT"
    CORPORATE_ACTION_ADJUSTED = "CORPORATE_ACTION_ADJUSTED"
    RECONSTRUCTED = "RECONSTRUCTED"
    INTERPOLATED = "INTERPOLATED"
    ESTIMATED = "ESTIMATED"
    SYNTHETIC = "SYNTHETIC"


class CorporateActionType(StrEnum):
    """Corporate or exchange action affecting historical instrument versions or strikes."""

    SPLIT = "SPLIT"
    REVERSE_SPLIT = "REVERSE_SPLIT"
    BONUS = "BONUS"
    RIGHTS = "RIGHTS"
    MERGER = "MERGER"
    DEMERGER = "DEMERGER"
    EXTRAORDINARY_DIVIDEND = "EXTRAORDINARY_DIVIDEND"
    ORDINARY_DIVIDEND = "ORDINARY_DIVIDEND"
    SYMBOL_CHANGE = "SYMBOL_CHANGE"
    LOT_SIZE_REVISION = "LOT_SIZE_REVISION"


class ExpiryCadence(StrEnum):
    """Contract expiration cadence classification."""

    WEEKLY = "WEEKLY"
    MONTHLY = "MONTHLY"
    QUARTERLY = "QUARTERLY"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    ANNUAL = "ANNUAL"
    UNKNOWN = "UNKNOWN"


class ValidationSeverity(StrEnum):
    """Severity of a deterministic historical-data validation finding."""

    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


class HistoricalValidationCode(StrEnum):
    """Deterministic machine-readable finding codes for historical data quality grading."""

    # Hard rejection / error codes
    FUTURE_AVAILABILITY_LEAK = "FUTURE_AVAILABILITY_LEAK"
    SUSPICIOUS_TIMESTAMP_ORDER = "SUSPICIOUS_TIMESTAMP_ORDER"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    PRE_EFFECTIVE_OBSERVATION = "PRE_EFFECTIVE_OBSERVATION"
    POST_EFFECTIVE_OBSERVATION = "POST_EFFECTIVE_OBSERVATION"
    POST_EXPIRY_OBSERVATION = "POST_EXPIRY_OBSERVATION"
    CROSSED_MARKET = "CROSSED_MARKET"
    NON_POSITIVE_PRICE = "NON_POSITIVE_PRICE"
    NEGATIVE_SIZE_OR_VOLUME = "NEGATIVE_SIZE_OR_VOLUME"
    NEGATIVE_OPEN_INTEREST = "NEGATIVE_OPEN_INTEREST"
    ORPHAN_QUOTE_SIZE = "ORPHAN_QUOTE_SIZE"
    NO_PRICE_PRESENT = "NO_PRICE_PRESENT"
    INVALID_OHLC_ENVELOPE = "INVALID_OHLC_ENVELOPE"
    INSTRUMENT_MISMATCH = "INSTRUMENT_MISMATCH"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    DUPLICATE_OBSERVATION = "DUPLICATE_OBSERVATION"
    EXPIRED_INSTRUMENT_STATUS = "EXPIRED_INSTRUMENT_STATUS"
    SUSPENDED_OR_INACTIVE_INSTRUMENT = "SUSPENDED_OR_INACTIVE_INSTRUMENT"
    NON_TRADING_CALENDAR_DAY = "NON_TRADING_CALENDAR_DAY"
    NON_TRADING_SESSION_STATUS = "NON_TRADING_SESSION_STATUS"
    SUSPECT_QUALITY_STATUS = "SUSPECT_QUALITY_STATUS"
    NON_FINITE_NUMERIC = "NON_FINITE_NUMERIC"
    INVALID_DECIMAL = "INVALID_DECIMAL"
    INVALID_VERSION_CHAIN = "INVALID_VERSION_CHAIN"
    ADJUSTED_UNADJUSTED_MIX = "ADJUSTED_UNADJUSTED_MIX"
    TICK_SIZE_VIOLATION = "TICK_SIZE_VIOLATION"

    # Non-fatal quality degradation / warning / info codes
    LOCKED_MARKET = "LOCKED_MARKET"
    MISSING_BID_ASK_SPREAD = "MISSING_BID_ASK_SPREAD"
    MISSING_QUOTE_SIZES = "MISSING_QUOTE_SIZES"
    ONE_SIDED_QUOTE = "ONE_SIDED_QUOTE"
    LTP_WITHOUT_TWO_SIDED_QUOTE = "LTP_WITHOUT_TWO_SIDED_QUOTE"
    STALE_OBSERVATION = "STALE_OBSERVATION"
    PARTIAL_OR_INDICATIVE_STATUS = "PARTIAL_OR_INDICATIVE_STATUS"
    ASYNCHRONOUS_SPOT_LAG = "ASYNCHRONOUS_SPOT_LAG"
    NON_OBSERVED_DATA_ORIGIN = "NON_OBSERVED_DATA_ORIGIN"
    SYNTHETIC_OR_ESTIMATED_DATA = "SYNTHETIC_OR_ESTIMATED_DATA"
    PROVISIONAL_EXCHANGE_CALENDAR = "PROVISIONAL_EXCHANGE_CALENDAR"
    ZERO_VOLUME = "ZERO_VOLUME"
    UNVERIFIED_PROVIDER_ANALYTICS = "UNVERIFIED_PROVIDER_ANALYTICS"


class BhavcopyFormat(StrEnum):
    """Supported official NSE Futures & Options EOD Bhavcopy CSV schemas."""

    NSE_FO_LEGACY_CSV = "NSE_FO_LEGACY_CSV"
    NSE_FO_UDIFF_CSV = "NSE_FO_UDIFF_CSV"


class DuplicateResolutionStatus(StrEnum):
    """Outcome classification for repository record uniqueness and conflict checks."""

    INSERTED = "INSERTED"
    EXACT_DUPLICATE_SKIPPED = "EXACT_DUPLICATE_SKIPPED"
    CONFLICT_DETECTED = "CONFLICT_DETECTED"
    DISTINCT_SOURCE_ACCEPTED = "DISTINCT_SOURCE_ACCEPTED"


class ConflictPolicy(StrEnum):
    """Policy governing behavior when same-key, same-source observations disagree."""

    FAIL_ON_CONFLICT = "FAIL_ON_CONFLICT"
    QUARANTINE_AND_SKIP = "QUARANTINE_AND_SKIP"


class StorageBackendKind(StrEnum):
    """Supported durable historical storage backend types."""

    SQLITE = "SQLITE"
    JSONL = "JSONL"


class HistoricalRecordType(StrEnum):
    """Record categories persisted across historical storage backends and snapshots."""

    INSTRUMENT_VERSION = "INSTRUMENT_VERSION"
    OPTION_CONTRACT = "OPTION_CONTRACT"
    OPTION_QUOTE = "OPTION_QUOTE"
    PRICE_BAR = "PRICE_BAR"
    UNDERLYING_OBSERVATION = "UNDERLYING_OBSERVATION"
    OPTION_CHAIN_SNAPSHOT = "OPTION_CHAIN_SNAPSHOT"

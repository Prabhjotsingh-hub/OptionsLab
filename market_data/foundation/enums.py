"""Enumerations for Phase 13.2 historical market-data foundation."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "AcquisitionAccessStatus",
    "ChainAssemblyMode",
    "CompletenessStatus",
    "FormatSupportStatus",
    "FoundationDatasetKind",
    "FoundationStorageTier",
    "ReferenceRateBenchmark",
    "SourceFormatKind",
]


class CompletenessStatus(StrEnum):
    """Explicit Stage 5 dataset completeness classification."""

    COMPLETE = "COMPLETE"
    PARTIALLY_COMPLETE = "PARTIALLY_COMPLETE"
    INCOMPLETE = "INCOMPLETE"
    UNAVAILABLE = "UNAVAILABLE"


class AcquisitionAccessStatus(StrEnum):
    """Provenance acquisition status for external reference and market feeds."""

    ACQUIRED_OFFICIAL = "ACQUIRED_OFFICIAL"
    CANONICAL_CIRCULAR_DERIVED = "CANONICAL_CIRCULAR_DERIVED"
    BLOCKED_REQUIRES_INTERACTIVE_OR_AUTH = "BLOCKED_REQUIRES_INTERACTIVE_OR_AUTH"
    UNAVAILABLE = "UNAVAILABLE"


class FoundationDatasetKind(StrEnum):
    """Canonical historical dataset categories managed in Phase 13.2."""

    EQUITY_INDEX_EOD = "EQUITY_INDEX_EOD"
    DERIVATIVES_BHAVCOPY = "DERIVATIVES_BHAVCOPY"
    OPTION_CONTRACT_SPEC = "OPTION_CONTRACT_SPEC"
    INSTRUMENT_MASTER = "INSTRUMENT_MASTER"
    TRADING_CALENDAR = "TRADING_CALENDAR"
    EXPIRY_SCHEDULE = "EXPIRY_SCHEDULE"
    LOT_SIZE_HISTORY = "LOT_SIZE_HISTORY"
    CORPORATE_ACTION = "CORPORATE_ACTION"
    INDIA_VIX = "INDIA_VIX"
    RISK_FREE_RATE = "RISK_FREE_RATE"
    TRANSACTION_FEE_SCHEDULE = "TRANSACTION_FEE_SCHEDULE"
    OPTION_CHAIN_SNAPSHOT = "OPTION_CHAIN_SNAPSHOT"


class SourceFormatKind(StrEnum):
    """Explicit raw source format classification distinguishing verified vs blocked schemas."""

    NSE_FO_LEGACY_CSV = "NSE_FO_LEGACY_CSV"
    NSE_FO_UDIFF_CSV = "NSE_FO_UDIFF_CSV"
    NSE_CM_EOD_LEGACY_CSV = "NSE_CM_EOD_LEGACY_CSV"
    NSE_CM_EOD_UDIFF_CSV = "NSE_CM_EOD_UDIFF_CSV"
    NSE_INDICES_DAILY_CSV = "NSE_INDICES_DAILY_CSV"
    NSE_FO_MKTLOTS_CSV = "NSE_FO_MKTLOTS_CSV"
    NSE_EQUITY_MASTER_CSV = "NSE_EQUITY_MASTER_CSV"
    NSE_CIRCULAR_PDF = "NSE_CIRCULAR_PDF"
    NSE_HOLIDAY_MASTER_JSON = "NSE_HOLIDAY_MASTER_JSON"
    NSE_CORPORATE_ACTIONS_JSON = "NSE_CORPORATE_ACTIONS_JSON"
    RBI_WSS_RATES_HTML = "RBI_WSS_RATES_HTML"
    UPSTOX_BOD_JSON = "UPSTOX_BOD_JSON"
    CANONICAL_JSON_BUNDLE = "CANONICAL_JSON_BUNDLE"
    NSE_CM_EOD_UNVERIFIED = "NSE_CM_EOD_UNVERIFIED"
    INDIA_VIX_UNVERIFIED = "INDIA_VIX_UNVERIFIED"
    RBI_FBIL_RATE_UNVERIFIED = "RBI_FBIL_RATE_UNVERIFIED"
    NSE_CIRCULAR_UNVERIFIED = "NSE_CIRCULAR_UNVERIFIED"


class FormatSupportStatus(StrEnum):
    """Honest adapter support classification governed by inspected official sample availability."""

    VERIFIED_SUPPORTED = "VERIFIED_SUPPORTED"
    CANONICAL_MANIFEST_ONLY = "CANONICAL_MANIFEST_ONLY"
    BLOCKED_MISSING_OFFICIAL_SAMPLE = "BLOCKED_MISSING_OFFICIAL_SAMPLE"


class ReferenceRateBenchmark(StrEnum):
    """Authoritative INR sovereign / money-market risk-free rate benchmarks."""

    RBI_91D_TBILL = "RBI_91D_TBILL"
    RBI_182D_TBILL = "RBI_182D_TBILL"
    RBI_364D_TBILL = "RBI_364D_TBILL"
    RBI_CALL_MONEY_WAR = "RBI_CALL_MONEY_WAR"
    FBIL_OVERNIGHT_MIBOR = "FBIL_OVERNIGHT_MIBOR"
    FBIL_14D_MIBOR = "FBIL_14D_MIBOR"
    FBIL_1M_MIBOR = "FBIL_1M_MIBOR"
    FBIL_3M_MIBOR = "FBIL_3M_MIBOR"
    CCIL_ZCYC = "CCIL_ZCYC"


class FoundationStorageTier(StrEnum):
    """Three-tier immutable storage architecture layers."""

    RAW_IMMUTABLE = "RAW_IMMUTABLE"
    CANONICAL_SQLITE = "CANONICAL_SQLITE"
    NORMALIZED_PARQUET = "NORMALIZED_PARQUET"


class ChainAssemblyMode(StrEnum):
    """Option-chain reconstruction mode enforcing EOD vs observed L1 separation."""

    EOD_SETTLEMENT_AS_AVAILABLE = "EOD_SETTLEMENT_AS_AVAILABLE"
    OBSERVED_L1_QUOTES = "OBSERVED_L1_QUOTES"

"""Format adapters for verified NSE Bhavcopy, Upstox BOD, canonical bundles, and blockers."""

from __future__ import annotations

import csv
import gzip
import hashlib
import html
import io
import json
import re
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from core.enums import ExerciseStyle, OptionType, SettlementType
from market_data.foundation._common import (
    coerce_nonneg_decimal_field,
    coerce_pos_decimal_field,
    compute_bytes_sha256,
    load_upstox_instruments_json,
    validate_bounded_text,
    validate_dataset_version,
    validate_safe_file_path,
    validate_strict_bool,
    validate_strict_date_field,
    validate_strict_int,
)
from market_data.foundation.enums import (
    FormatSupportStatus,
    FoundationDatasetKind,
    ReferenceRateBenchmark,
    SourceFormatKind,
)
from market_data.foundation.exceptions import (
    FoundationValidationError,
    UnverifiedSourceFormatError,
)
from market_data.foundation.models import (
    CanonicalOptionIdentifier,
    ContractSpecificationRecord,
    CorporateActionEvent,
    DerivativesBhavcopyRecord,
    EquityIndexEodRecord,
    ExpiryScheduleRecord,
    IndiaVixObservation,
    InstrumentMasterRecord,
    LotSizeHistoryRecord,
    RiskFreeRateObservation,
    SourceManifest,
    TradingSessionCalendarRecord,
    VersionedTransactionFeeRecord,
)
from market_data.historical._common import (
    MAX_CSV_ROWS,
    MAX_DECOMPRESSED_BYTES,
    MAX_FILE_BYTES,
    MAX_ZIP_COMPRESSION_RATIO,
    validate_safe_archive_member_name,
)
from market_data.historical.bhavcopy import (
    LEGACY_NSE_FO_REQUIRED_HEADERS,
    UDIFF_NSE_FO_REQUIRED_HEADERS,
    BhavcopyParseResult,
    BhavcopyRejectedRow,
    detect_bhavcopy_format,
    parse_nse_bhavcopy_text,
)
from market_data.historical.calendars import (
    CalendarDayOverride,
    ExpiryScheduleRule,
    build_nse_default_session_calendar,
)
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    BhavcopyFormat,
    CorporateActionType,
    DataOrigin,
    ExpiryCadence,
    HistoricalValidationCode,
    ValidationSeverity,
)
from market_data.historical.exceptions import BhavcopyParseError
from market_data.historical.instruments import (
    CorporateActionRecord,
    HistoricalInstrumentVersion,
)
from market_data.historical.quality import HistoricalValidationFinding
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentStatus

__all__ = [
    "LEGACY_NSE_CM_REQUIRED_HEADERS",
    "NSE_EQUITY_MASTER_REQUIRED_HEADERS",
    "NSE_INDICES_DAILY_REQUIRED_HEADERS",
    "UDIFF_NSE_CM_REQUIRED_HEADERS",
    "BhavcopyAdapterOutput",
    "CircularReferenceBundleOutput",
    "CmEquityAdapterOutput",
    "FoMktLotEntry",
    "FoMktLotsAdapterOutput",
    "IndicesDailyAdapterOutput",
    "NseEquityMasterEntry",
    "SourceFormatCapability",
    "UpstoxBodAdapterOutput",
    "derive_historical_contracts_from_bhavcopy",
    "filter_bhavcopy_csv_text",
    "list_source_format_support",
    "parse_canonical_circular_reference_bundle",
    "parse_canonical_equity_eod_bundle",
    "parse_canonical_india_vix_bundle",
    "parse_canonical_risk_free_rate_bundle",
    "parse_legacy_fo_bhavcopy_adapter",
    "parse_nse_cm_equity_eod_adapter",
    "parse_nse_corporate_actions_adapter",
    "parse_nse_equity_master_adapter",
    "parse_nse_fo_mktlots_adapter",
    "parse_nse_holiday_master_adapter",
    "parse_nse_indices_daily_adapter",
    "parse_raw_india_vix_csv",
    "parse_raw_nse_circular_csv",
    "parse_raw_nse_equity_eod_csv",
    "parse_raw_rbi_fbil_rates_csv",
    "parse_rbi_wss_rates_adapter",
    "parse_udiff_fo_bhavcopy_adapter",
    "parse_upstox_bod_instruments_adapter",
]

_IST = ZoneInfo("Asia/Kolkata")
_DEFAULT_NSE_EOD_AVAILABLE_IST = time(18, 30, 0)
_DEFAULT_CLOSE_IST = time(15, 30, 0)

LEGACY_NSE_CM_REQUIRED_HEADERS: frozenset[str] = frozenset(
    {
        "SYMBOL",
        "SERIES",
        "OPEN",
        "HIGH",
        "LOW",
        "CLOSE",
        "LAST",
        "PREVCLOSE",
        "TOTTRDQTY",
        "TOTTRDVAL",
        "TIMESTAMP",
        "TOTALTRADES",
        "ISIN",
    }
)

UDIFF_NSE_CM_REQUIRED_HEADERS: frozenset[str] = frozenset(
    {
        "TradDt",
        "BizDt",
        "Sgmt",
        "Src",
        "FinInstrmTp",
        "ISIN",
        "TckrSymb",
        "SctySrs",
        "OpnPric",
        "HghPric",
        "LwPric",
        "ClsPric",
        "TtlTradgVol",
    }
)

NSE_INDICES_DAILY_REQUIRED_HEADERS: frozenset[str] = frozenset(
    {
        "Index Name",
        "Index Date",
        "Open Index Value",
        "High Index Value",
        "Low Index Value",
        "Closing Index Value",
        "Volume",
    }
)

NSE_EQUITY_MASTER_REQUIRED_HEADERS: frozenset[str] = frozenset(
    {
        "SYMBOL",
        "NAME OF COMPANY",
        "SERIES",
        "DATE OF LISTING",
        "PAID UP VALUE",
        "MARKET LOT",
        "ISIN NUMBER",
        "FACE VALUE",
    }
)

_NSE_INDEX_OPTION_SYMBOLS: frozenset[str] = frozenset(
    {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "INDIAVIX"}
)

_CANONICAL_INDEX_NAME_MAP: Mapping[str, str] = {
    "NIFTY 50": "NIFTY",
    "NIFTY BANK": "BANKNIFTY",
    "NIFTY FINANCIAL SERVICES": "FINNIFTY",
    "NIFTY MIDCAP SELECT": "MIDCPNIFTY",
    "NIFTY NEXT 50": "NIFTYNXT50",
    "INDIA VIX": "INDIAVIX",
}

_MONTH_ABBR_NUM: Mapping[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


class CmEquityAdapterOutput(BaseModel):
    """Normalized records parsed from verified NSE CM Legacy or UDiFF EOD Bhavcopy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_format: SourceFormatKind
    source_filename: str
    total_data_rows: int
    matched_rows: int
    skipped_rows: int
    records: tuple[EquityIndexEodRecord, ...]


class IndicesDailyAdapterOutput(BaseModel):
    """Normalized NSE daily index OHLC + India VIX records parsed from `ind_close_all`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_filename: str
    trade_date: date
    total_data_rows: int
    index_records: tuple[EquityIndexEodRecord, ...]
    india_vix_observations: tuple[IndiaVixObservation, ...]


class FoMktLotEntry(BaseModel):
    """Single parsed row from official NSE `fo_mktlots.csv`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    section: str
    underlying_name: str
    symbol: str
    month_lots: Mapping[str, int]


class FoMktLotsAdapterOutput(BaseModel):
    """Parsed `fo_mktlots.csv` matrix plus effective-dated `LotSizeHistoryRecord`s."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_filename: str
    month_columns: tuple[str, ...]
    entries: tuple[FoMktLotEntry, ...]
    lot_size_records: tuple[LotSizeHistoryRecord, ...]


class NseEquityMasterEntry(BaseModel):
    """Single parsed row from official NSE `EQUITY_L.csv`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    company_name: str
    series: str
    date_of_listing: date
    paid_up_value: Decimal
    market_lot: int
    isin: str
    face_value: Decimal


class SourceFormatCapability(BaseModel):
    """Explicit support statement for each candidate historical input format."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_format: SourceFormatKind
    dataset_kind: FoundationDatasetKind
    support_status: FormatSupportStatus
    verified_sample_in_repo: str | None = None
    blocker_or_notes: str


class BhavcopyAdapterOutput(BaseModel):
    """Normalized records produced by Legacy or UDiFF NSE F&O Bhavcopy adapters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bhavcopy_format: BhavcopyFormat
    parse_result: BhavcopyParseResult
    records: tuple[DerivativesBhavcopyRecord, ...]
    underlying_observations: tuple[HistoricalUnderlyingObservation, ...]
    observed_lot_sizes: tuple[LotSizeHistoryRecord, ...]


class UpstoxBodAdapterOutput(BaseModel):
    """Normalized instruments, contracts, identifiers & specs from Upstox BOD JSON."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_version: str
    total_raw_rows: int
    skipped_unsupported_count: int
    canonical_records: tuple[CanonicalInstrumentRecord, ...]
    instrument_versions: tuple[HistoricalInstrumentVersion, ...]
    instrument_master_records: tuple[InstrumentMasterRecord, ...]
    option_contracts: tuple[HistoricalOptionContract, ...]
    option_identifiers: tuple[CanonicalOptionIdentifier, ...]
    contract_specs: tuple[ContractSpecificationRecord, ...]


class CircularReferenceBundleOutput(BaseModel):
    """Normalized contract specs, lot history, expiry rules, calendars & CA events."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lot_sizes: tuple[LotSizeHistoryRecord, ...] = ()
    expiry_schedules: tuple[ExpiryScheduleRecord, ...] = ()
    calendars: tuple[TradingSessionCalendarRecord, ...] = ()
    corporate_actions: tuple[CorporateActionEvent, ...] = ()
    fee_schedules: tuple[VersionedTransactionFeeRecord, ...] = ()


def list_source_format_support() -> tuple[SourceFormatCapability, ...]:
    """Return honest capability matrix citing inspected sample vs missing official formats."""
    return (
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_FO_LEGACY_CSV,
            dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo=(
                "market_data/historical/bhavcopy.py (LEGACY_NSE_FO_REQUIRED_HEADERS)"
            ),
            blocker_or_notes=(
                "Verified Legacy pre-July-2024 F&O Bhavcopy headers; "
                "EOD settlement only (bid/ask=None)."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_FO_UDIFF_CSV,
            dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo=(
                "market_data/historical/bhavcopy.py (UDIFF_NSE_FO_REQUIRED_HEADERS)"
            ),
            blocker_or_notes=(
                "Verified post-July-2024 UDiFF F&O Bhavcopy headers; "
                "extracts UndrlygPric & NewBrdLotQty."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_CM_EOD_LEGACY_CSV,
            dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo="data/historical_nse/sources/bhavcopy_cm/cm_2022-03-31_legacy.csv.zip",
            blocker_or_notes="Verified Legacy pre-July-2024 CM Bhavcopy (unadjusted OHLCV + ISIN).",
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_CM_EOD_UDIFF_CSV,
            dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo="data/historical_nse/sources/bhavcopy_cm/cm_2025-03-27_udiff.csv.zip",
            blocker_or_notes="Verified UDiFF post-July-2024 CM Bhavcopy (unadjusted OHLCV + ISIN).",
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_INDICES_DAILY_CSV,
            dataset_kind=FoundationDatasetKind.INDIA_VIX,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo="data/historical_nse/sources/indices/ind_close_all_2025-03-27.csv",
            blocker_or_notes=(
                "Verified NSE ind_close_all CSV covering Nifty indices & India VIX "
                "('-' sentinel allowed strictly for missing non-tradable index Volume)."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_FO_MKTLOTS_CSV,
            dataset_kind=FoundationDatasetKind.LOT_SIZE_HISTORY,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo="data/historical_nse/sources/reference/fo_mktlots.csv",
            blocker_or_notes="Verified NSE fo_mktlots.csv multi-month contract lot-size matrix.",
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_EQUITY_MASTER_CSV,
            dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo="data/historical_nse/sources/reference/EQUITY_L.csv",
            blocker_or_notes="Verified NSE EQUITY_L.csv ISIN & listing-date master table.",
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_CIRCULAR_PDF,
            dataset_kind=FoundationDatasetKind.TRANSACTION_FEE_SCHEDULE,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo="data/historical_nse/sources/reference/FAOP68685.pdf",
            blocker_or_notes=(
                "Official NSE PDF circular archived & hashed; rules projected into bundles."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.RBI_WSS_RATES_HTML,
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo=(
                "data/historical_nse/sources/rates_rbi_wss/rbi_wss_rates_2026-12-25_id28927.html"
            ),
            blocker_or_notes=(
                "Verified official RBI Weekly Statistical Supplement Ratios and Rates HTML table "
                "(Call Money WAR + 91D/182D/364D T-Bill primary yields). Skips '..' sentinels."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_HOLIDAY_MASTER_JSON,
            dataset_kind=FoundationDatasetKind.TRADING_CALENDAR,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo=(
                "data/historical_nse/sources/reference/nse_holiday_master_2026.json"
            ),
            blocker_or_notes=(
                "Verified official NSE holiday-master JSON covering regular & election closures "
                "plus Muhurat special trading sessions."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_CORPORATE_ACTIONS_JSON,
            dataset_kind=FoundationDatasetKind.CORPORATE_ACTION,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo=(
                "data/historical_nse/sources/reference/nse_corporate_actions_2022_2026.json"
            ),
            blocker_or_notes=(
                "Verified official NSE corporate actions JSON covering bonus, demerger & "
                "cash dividends across 2022-2026."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.UPSTOX_BOD_JSON,
            dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo="tests/fixtures/market_data/upstox_nse_bod_sample.json",
            blocker_or_notes="Verified against inspected repository BOD JSON & NSE.json.gz.",
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            verified_sample_in_repo=None,
            blocker_or_notes=(
                "Accepts strictly typed canonical JSON matching SourceManifest provenance."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_CM_EOD_UNVERIFIED,
            dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
            support_status=FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE,
            verified_sample_in_repo=None,
            blocker_or_notes=(
                "Deprecated unverified tag kept blocked; use NSE_CM_EOD_LEGACY_CSV or "
                "NSE_CM_EOD_UDIFF_CSV."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.INDIA_VIX_UNVERIFIED,
            dataset_kind=FoundationDatasetKind.INDIA_VIX,
            support_status=FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE,
            verified_sample_in_repo=None,
            blocker_or_notes=("Deprecated unverified tag kept blocked; use NSE_INDICES_DAILY_CSV."),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.RBI_FBIL_RATE_UNVERIFIED,
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            support_status=FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE,
            verified_sample_in_repo=None,
            blocker_or_notes=(
                "Blocked: dbie.rbi.org.in TLS mismatch, data.rbi.org.in Angular/SAP SPA, "
                "rbi.org.in WSS WebForm postback, and fbil.org.in interactive UI."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_CIRCULAR_UNVERIFIED,
            dataset_kind=FoundationDatasetKind.LOT_SIZE_HISTORY,
            support_status=FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE,
            verified_sample_in_repo=None,
            blocker_or_notes=(
                "Unverified arbitrary circular CSV remains blocked; use NSE_FO_MKTLOTS_CSV "
                "or CANONICAL_JSON_BUNDLE."
            ),
        ),
    )


def _read_bounded_bytes(path: Path) -> bytes:
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise FoundationValidationError(
            f"Source file '{path.name}' ({size} bytes) exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})."
        )
    return path.read_bytes()


def _decode_bounded_csv_bytes(raw_bytes: bytes, path: Path) -> tuple[str, str]:
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise FoundationValidationError(
            f"Source file '{path.name}' exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})."
        )
    lower = path.name.lower()
    if lower.endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
                infos = [info for info in zf.infolist() if not info.is_dir()]
                if len(infos) != 1:
                    raise BhavcopyParseError(
                        f"ZIP archive '{path.name}' must contain exactly 1 CSV member."
                    )
                info = infos[0]
                member_name = validate_safe_archive_member_name(info.filename)
                if not member_name.lower().endswith(".csv"):
                    raise BhavcopyParseError(
                        f"ZIP member '{member_name}' must have a .csv extension."
                    )
                if info.file_size > MAX_DECOMPRESSED_BYTES:
                    raise FoundationValidationError("ZIP member exceeds MAX_DECOMPRESSED_BYTES.")
                if (
                    info.compress_size > 0
                    and info.file_size > info.compress_size * MAX_ZIP_COMPRESSION_RATIO
                ):
                    raise FoundationValidationError(
                        "ZIP member compression ratio exceeds MAX_ZIP_COMPRESSION_RATIO."
                    )
                with zf.open(info, mode="r") as fp:
                    chunk = fp.read(MAX_DECOMPRESSED_BYTES + 1)
                if len(chunk) > MAX_DECOMPRESSED_BYTES:
                    raise FoundationValidationError("Decompressed ZIP exceeds byte cap.")
                if (
                    info.compress_size > 0
                    and len(chunk) > info.compress_size * MAX_ZIP_COMPRESSION_RATIO
                ):
                    raise FoundationValidationError(
                        "Decompressed ZIP bytes exceed MAX_ZIP_COMPRESSION_RATIO."
                    )
                return chunk.decode("utf-8-sig"), member_name
        except (zipfile.BadZipFile, UnicodeDecodeError, RuntimeError, zlib.error) as exc:
            raise BhavcopyParseError(f"Invalid ZIP file '{path.name}': {exc}") from exc
    if lower.endswith(".csv.gz"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes), mode="rb") as gz:
                chunk = gz.read(MAX_DECOMPRESSED_BYTES + 1)
                if len(chunk) > MAX_DECOMPRESSED_BYTES:
                    raise FoundationValidationError("Decompressed .csv.gz exceeds byte cap.")
                return chunk.decode("utf-8-sig"), path.name
        except (OSError, EOFError, UnicodeDecodeError, zlib.error) as exc:
            raise BhavcopyParseError(f"Invalid gzip CSV '{path.name}': {exc}") from exc
    try:
        return raw_bytes.decode("utf-8-sig"), path.name
    except UnicodeDecodeError as exc:
        raise BhavcopyParseError(f"Invalid UTF-8 CSV '{path.name}': {exc}") from exc


def _default_nse_eod_available_utc(obs_ts_utc: datetime) -> datetime:
    ist_date = obs_ts_utc.astimezone(_IST).date()
    return datetime.combine(ist_date, _DEFAULT_NSE_EOD_AVAILABLE_IST, tzinfo=_IST).astimezone(UTC)


def _parse_nse_dd_mmm_yyyy(raw: object, field_name: str) -> date:
    s = validate_bounded_text(raw, field_name, max_length=32).upper()
    parts = s.split("-")
    if len(parts) != 3:
        raise FoundationValidationError(f"Invalid DD-MMM-YYYY {field_name}: '{raw}'.")
    mon = _MONTH_ABBR_NUM.get(parts[1])
    if mon is None:
        raise FoundationValidationError(f"Invalid month abbreviation in {field_name}: '{raw}'.")
    try:
        return date(int(parts[2]), mon, int(parts[0]))
    except ValueError as exc:
        raise FoundationValidationError(f"Invalid {field_name} date '{raw}': {exc}") from exc


def _parse_nse_dd_mm_yyyy(raw: object, field_name: str) -> date:
    s = validate_bounded_text(raw, field_name, max_length=32)
    parts = s.split("-")
    if len(parts) != 3:
        raise FoundationValidationError(f"Invalid DD-MM-YYYY {field_name}: '{raw}'.")
    try:
        return date(int(parts[2]), int(parts[1]), int(parts[0]))
    except ValueError as exc:
        raise FoundationValidationError(f"Invalid {field_name} date '{raw}': {exc}") from exc


def filter_bhavcopy_csv_text(
    csv_text: str,
    *,
    filter_symbols: Sequence[str],
    include_futures: bool = True,
) -> str:
    """Filter raw Legacy or UDiFF Bhavcopy CSV text deterministically to target symbols."""
    target_set = {s.strip().upper() for s in filter_symbols if s and s.strip()}
    if not target_set:
        raise FoundationValidationError("filter_symbols cannot be empty when specified.")
    reader = csv.reader(io.StringIO(csv_text))
    headers = next(reader, None)
    if not headers:
        raise BhavcopyParseError("Bhavcopy CSV contains no headers.")
    clean_headers = [h.strip() for h in headers]
    if "TckrSymb" in clean_headers:
        sym_idx = clean_headers.index("TckrSymb")
        inst_idx = clean_headers.index("FinInstrmTp")
        opt_codes = frozenset({"IDO", "STO"})
        fut_codes = frozenset({"IDF", "STF"})
    elif "SYMBOL" in [h.upper() for h in clean_headers]:
        up = [h.upper() for h in clean_headers]
        sym_idx = up.index("SYMBOL")
        inst_idx = up.index("INSTRUMENT")
        opt_codes = frozenset({"OPTIDX", "OPTSTK"})
        fut_codes = frozenset({"FUTIDX", "FUTSTK"})
    else:
        raise BhavcopyParseError("Unrecognized Bhavcopy headers for symbol filtering.")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    allowed_insts = opt_codes | fut_codes if include_futures else opt_codes
    row_count = 0
    for row in reader:
        row_count += 1
        if row_count > MAX_CSV_ROWS:
            raise FoundationValidationError(
                f"Bhavcopy row count exceeds MAX_CSV_ROWS ({MAX_CSV_ROWS})."
            )
        if len(row) <= max(sym_idx, inst_idx):
            continue
        sym_val = row[sym_idx].strip().upper()
        inst_val = row[inst_idx].strip().upper()
        if sym_val in target_set and inst_val in allowed_insts:
            writer.writerow(row)
    return buf.getvalue()


def derive_historical_contracts_from_bhavcopy(
    file_or_text: str | Path,
    *,
    dataset_version: str,
    filter_symbols: Sequence[str] | None = None,
    lot_size_resolver: Callable[[str, date, date], Decimal] | None = None,
    available_at_utc: datetime | None = None,
    is_raw_text: bool = False,
) -> tuple[HistoricalOptionContract, ...]:
    """Derive point-in-time HistoricalOptionContract specs strictly from official Bhavcopy rows."""
    ver = validate_dataset_version(dataset_version)
    if is_raw_text:
        text = str(file_or_text)
    else:
        path = validate_safe_file_path(
            file_or_text, allowed_extensions=frozenset({".csv", ".csv.gz", ".zip"})
        )
        if not path.exists() or not path.is_file():
            raise BhavcopyParseError(f"Bhavcopy file does not exist: '{file_or_text}'.")
        text, _ = _decode_bounded_csv_bytes(_read_bounded_bytes(path), path)

    if filter_symbols is not None:
        text = filter_bhavcopy_csv_text(text, filter_symbols=filter_symbols, include_futures=False)

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise BhavcopyParseError("Bhavcopy CSV has no headers.")
    detected = detect_bhavcopy_format(reader.fieldnames)

    contracts_by_key: dict[tuple[str, date, OptionType, Decimal], HistoricalOptionContract] = {}
    for row_idx, row in enumerate(reader, start=1):
        if row_idx > MAX_CSV_ROWS:
            raise FoundationValidationError(
                f"Bhavcopy row count exceeds MAX_CSV_ROWS ({MAX_CSV_ROWS})."
            )
        clean = {
            str(k).strip(): (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k
        }
        if detected == BhavcopyFormat.NSE_FO_LEGACY_CSV:
            u = {k.upper(): v for k, v in clean.items()}
            if u.get("INSTRUMENT", "").upper() not in ("OPTIDX", "OPTSTK"):
                continue
            sym = u["SYMBOL"].upper()
            trad_dt = _parse_nse_dd_mmm_yyyy(u["TIMESTAMP"], "TIMESTAMP")
            exp_dt = _parse_nse_dd_mmm_yyyy(u["EXPIRY_DT"], "EXPIRY_DT")
            raw_opt = u["OPTION_TYP"].upper()
            strike = coerce_pos_decimal_field(u["STRIKE_PR"], "STRIKE_PR").normalize()
            raw_lot = ""
            inst_id = ""
        else:
            if clean.get("FinInstrmTp", "").upper() not in ("IDO", "STO"):
                continue
            sym = clean["TckrSymb"].upper()
            trad_dt = validate_strict_date_field(clean["TradDt"], "TradDt")
            exp_dt = validate_strict_date_field(clean["XpryDt"], "XpryDt")
            raw_opt = clean["OptnTp"].upper()
            strike = coerce_pos_decimal_field(clean["StrkPric"], "StrkPric").normalize()
            raw_lot = clean.get("NewBrdLotQty", "")
            inst_id = clean.get("FinInstrmId", "")

        opt_type = OptionType.CALL if raw_opt == "CE" else OptionType.PUT
        k = (sym, exp_dt, opt_type, strike)
        if k in contracts_by_key:
            continue

        resolved_lot: Decimal | None = None
        if raw_lot:
            resolved_lot = coerce_pos_decimal_field(raw_lot, "NewBrdLotQty").normalize()
        if lot_size_resolver is not None:
            cir_lot = coerce_pos_decimal_field(
                lot_size_resolver(sym, trad_dt, exp_dt), "lot_size_resolver"
            ).normalize()
            if resolved_lot is not None and resolved_lot != cir_lot:
                raise FoundationValidationError(
                    f"UDiFF NewBrdLotQty ({resolved_lot}) conflicts with circular lot_size "
                    f"({cir_lot}) for {sym} on {trad_dt} (exp {exp_dt})."
                )
            resolved_lot = cir_lot
        if resolved_lot is None:
            raise FoundationValidationError(
                f"Cannot derive lot size for Legacy Bhavcopy contract {sym} on {trad_dt} "
                "without lot_size_resolver."
            )

        is_idx = sym in _NSE_INDEX_OPTION_SYMBOLS
        und_id = f"NSE:INDEX:{sym}" if is_idx else f"NSE:EQ:{sym}"
        opt_tag = "CE" if opt_type == OptionType.CALL else "PE"
        strike_s = format(strike, "f")
        cid = f"NSE:NFO:{sym}:OPT:{exp_dt.strftime('%Y%m%d')}:{opt_tag}:{strike_s}:V1"
        eff_from = datetime.combine(trad_dt, time(3, 45, 0), tzinfo=UTC)
        # Keep contract effective until end of expiry day (23:59:59 IST = 18:29:59 UTC)
        # so 15:30 IST (10:00 UTC) close observations stay inside [from, to).
        eff_to_cand = datetime.combine(exp_dt, time(18, 29, 59), tzinfo=UTC)
        eff_to = eff_to_cand if eff_to_cand > eff_from else None
        avail = available_at_utc if available_at_utc is not None else eff_from

        ver_obj = HistoricalInstrumentVersion(
            canonical_instrument_id=cid,
            underlying_id=und_id,
            exchange="NSE",
            segment="NFO",
            instrument_kind=InstrumentKind.OPTION,
            trading_symbol=f"{sym}{exp_dt.strftime('%y%b%d').upper()}{opt_tag}{strike_s}",
            exchange_token=inst_id or None,
            currency="INR",
            status=InstrumentStatus.ACTIVE,
            effective_from_utc=eff_from,
            effective_to_utc=eff_to,
            available_at_utc=avail,
            multiplier=resolved_lot,
            tick_size=Decimal("0.05"),
            source_provider=f"nse_bhavcopy:{ver}",
            metadata={"underlying_symbol": sym},
        )
        contracts_by_key[k] = HistoricalOptionContract(
            instrument=ver_obj,
            underlying_instrument_id=und_id,
            option_type=opt_type,
            strike_price=strike,
            expiration_date=exp_dt,
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH if is_idx else SettlementType.PHYSICAL,
            lot_size=resolved_lot,
            contract_multiplier=resolved_lot,
            currency="INR",
            listed_at_utc=eff_from,
            expired_at_utc=eff_to,
        )
    return tuple(contracts_by_key[k] for k in sorted(contracts_by_key))


def _extract_bhavcopy_adapter_output(
    csv_text: str,
    *,
    expected_format: BhavcopyFormat,
    contracts: Sequence[HistoricalOptionContract],
    source_filename: str,
    dataset_version: str,
    source_identifier: str | None = None,
    available_at_utc: datetime | None = None,
    raw_sha256_override: str | None = None,
    circular_reference: str = "NSE F&O Daily Bhavcopy",
    data_origin_override: DataOrigin = DataOrigin.EXCHANGE_SETTLEMENT,
    filter_symbols: Sequence[str] | None = None,
) -> BhavcopyAdapterOutput:
    ver = validate_dataset_version(dataset_version)
    src_sha = raw_sha256_override or hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    eff_text = (
        filter_bhavcopy_csv_text(csv_text, filter_symbols=filter_symbols, include_futures=True)
        if filter_symbols is not None
        else csv_text
    )
    reader_probe = csv.DictReader(io.StringIO(eff_text))
    if not reader_probe.fieldnames:
        raise BhavcopyParseError(f"Bhavcopy '{source_filename}' contains no CSV headers.")
    detected = detect_bhavcopy_format(reader_probe.fieldnames)
    if detected != expected_format:
        raise BhavcopyParseError(f"Expected {expected_format.value} but detected {detected.value}.")
    if data_origin_override not in (DataOrigin.EXCHANGE_SETTLEMENT, DataOrigin.SYNTHETIC):
        raise FoundationValidationError(
            "Bhavcopy adapter cannot assign OBSERVED L1 origin to EOD settlement data."
        )

    parsed = parse_nse_bhavcopy_text(
        eff_text,
        contracts=contracts,
        source_filename=source_filename,
        source_identifier=source_identifier,
        available_at_utc=available_at_utc,
        include_price_bars=True,
        expected_format=expected_format,
        raw_sha256_override=src_sha,
    )

    contract_map = {c.canonical_contract_id: c for c in contracts}
    bars_by_key = {
        (b.canonical_instrument_id, b.observation_timestamp_utc): b for b in parsed.price_bars
    }
    records_out: list[DerivativesBhavcopyRecord] = []
    kept_quotes: list[HistoricalOptionQuote] = []
    kept_bars: list[HistoricalPriceBar] = []
    extra_rejected: list[BhavcopyRejectedRow] = []
    und_obs_map: dict[tuple[str, datetime], HistoricalUnderlyingObservation] = {}
    lot_exp_map: dict[tuple[str, date, date], Decimal] = {}
    lot_map: dict[tuple[str, date, Decimal], LotSizeHistoryRecord] = {}

    for row_idx, q in enumerate(parsed.option_quotes, start=1):
        con = contract_map[q.canonical_instrument_id]
        bar = bars_by_key.get((q.canonical_instrument_id, q.observation_timestamp_utc))
        trade_dt = q.observation_timestamp_utc.astimezone(_IST).date()
        # Propagate explicit manifest origin & dataset version to all catalog objects
        prov = HistoricalDataProvenance(
            source=q.provenance.source,
            data_origin=data_origin_override,
            dataset_id=ver,
            ingestion_batch_id=q.provenance.ingestion_batch_id,
            raw_checksum_sha256=src_sha,
            is_adjusted=False,
        )
        obs_avail = (
            q.available_at_utc
            if available_at_utc is not None
            else _default_nse_eod_available_utc(q.observation_timestamp_utc)
        )
        try:
            rec = DerivativesBhavcopyRecord(
                canonical_contract_id=con.canonical_contract_id,
                underlying_symbol=(
                    con.instrument.metadata.get("underlying_symbol") or con.underlying_instrument_id
                ),
                bhavcopy_format=detected,
                trade_date=trade_dt,
                expiration_date=con.expiration_date,
                option_type=con.option_type,
                strike_price=con.strike_price,
                lot_size=con.lot_size,
                open=bar.open if bar is not None else None,
                high=bar.high if bar is not None else None,
                low=bar.low if bar is not None else None,
                close=bar.close if bar is not None else None,
                last_price=q.last_price,
                settlement_price=(
                    q.closing_settlement_price
                    if q.closing_settlement_price is not None
                    else Decimal("0")
                ),
                underlying_spot_price=q.underlying_spot_price,
                volume_contracts=q.volume,
                open_interest=q.open_interest,
                currency=q.currency,
                observation_timestamp_utc=q.observation_timestamp_utc,
                available_at_utc=obs_avail,
                provenance=prov,
                dataset_version=ver,
            )
        except FoundationValidationError as exc:
            rej_code = (
                HistoricalValidationCode.POST_EXPIRY_OBSERVATION
                if "expiration_date" in str(exc) or "expired" in str(exc).lower()
                else HistoricalValidationCode.SUSPECT_QUALITY_STATUS
            )
            extra_rejected.append(
                BhavcopyRejectedRow(
                    source_filename=source_filename,
                    row_number=row_idx,
                    raw_symbol=con.canonical_contract_id,
                    reason_code=rej_code,
                    reason=str(exc),
                    finding=HistoricalValidationFinding(
                        code=rej_code,
                        severity=ValidationSeverity.ERROR,
                        message=str(exc),
                        instrument_id=con.canonical_contract_id,
                        observation_timestamp_utc=q.observation_timestamp_utc,
                    ),
                )
            )
            continue

        kept_quotes.append(q.model_copy(update={"provenance": prov, "available_at_utc": obs_avail}))
        if bar is not None:
            kept_bars.append(
                bar.model_copy(update={"provenance": prov, "available_at_utc": obs_avail})
            )
        records_out.append(rec)

        if q.underlying_spot_price is not None:
            ukey = (con.underlying_instrument_id, q.observation_timestamp_utc)
            if ukey not in und_obs_map:
                und_obs_map[ukey] = HistoricalUnderlyingObservation(
                    underlying_id=con.underlying_instrument_id,
                    price=q.underlying_spot_price,
                    currency=q.currency,
                    quote_timestamp_utc=q.observation_timestamp_utc,
                    observation_timestamp_utc=q.observation_timestamp_utc,
                    available_at_utc=obs_avail,
                    provenance=prov,
                )

        if detected == BhavcopyFormat.NSE_FO_UDIFF_CSV:
            exp_key = (rec.underlying_symbol, trade_dt, con.expiration_date)
            existing_exp_lot = lot_exp_map.get(exp_key)
            if existing_exp_lot is not None and existing_exp_lot != con.lot_size:
                raise FoundationValidationError(
                    f"Conflicting lot sizes for '{rec.underlying_symbol}' on {trade_dt} "
                    f"(exp {con.expiration_date}): {existing_exp_lot} vs {con.lot_size}."
                )
            lot_exp_map[exp_key] = con.lot_size

            norm_lot = con.lot_size.normalize()
            lkey = (rec.underlying_symbol, trade_dt, norm_lot)
            if lkey not in lot_map:
                lot_str = format(norm_lot, "f")
                lot_map[lkey] = LotSizeHistoryRecord(
                    lot_record_id=(
                        f"lot_{rec.underlying_symbol}_{trade_dt.isoformat()}_{lot_str}_{ver}"
                    ),
                    underlying_symbol=rec.underlying_symbol,
                    lot_size=con.lot_size,
                    freeze_quantity=con.instrument.freeze_quantity,
                    effective_from_date=trade_dt,
                    effective_to_date=trade_dt,
                    applies_to_existing_contracts=False,
                    circular_reference=circular_reference,
                    available_at_utc=obs_avail,
                    provenance=prov,
                    dataset_version=ver,
                )

    final_parsed = parsed.model_copy(
        update={
            "option_quotes": tuple(kept_quotes),
            "price_bars": tuple(kept_bars),
            "rejected_rows": (*parsed.rejected_rows, *extra_rejected),
        }
    )
    return BhavcopyAdapterOutput(
        bhavcopy_format=detected,
        parse_result=final_parsed,
        records=tuple(records_out),
        underlying_observations=tuple(
            und_obs_map[k] for k in sorted(und_obs_map, key=lambda x: (x[0], x[1]))
        ),
        observed_lot_sizes=tuple(
            lot_map[k] for k in sorted(lot_map, key=lambda x: (x[0], x[1], x[2]))
        ),
    )


def parse_legacy_fo_bhavcopy_adapter(
    file_or_text: str | Path,
    *,
    contracts: Sequence[HistoricalOptionContract],
    dataset_version: str,
    source_filename: str | None = None,
    source_identifier: str | None = None,
    available_at_utc: datetime | None = None,
    is_raw_text: bool = False,
    data_origin: DataOrigin = DataOrigin.EXCHANGE_SETTLEMENT,
    filter_symbols: Sequence[str] | None = None,
) -> BhavcopyAdapterOutput:
    """Parse verified NSE Legacy F&O Bhavcopy CSV into canonical foundation records."""
    if is_raw_text:
        text = str(file_or_text)
        fname = source_filename or "legacy_bhavcopy.csv"
        raw_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    else:
        path = validate_safe_file_path(
            file_or_text, allowed_extensions=frozenset({".csv", ".csv.gz", ".zip"})
        )
        if not path.exists() or not path.is_file():
            raise BhavcopyParseError(f"Legacy Bhavcopy file does not exist: '{file_or_text}'.")
        raw_bytes = _read_bounded_bytes(path)
        raw_sha = compute_bytes_sha256(raw_bytes)
        text, fname = _decode_bounded_csv_bytes(raw_bytes, path)
    _ = LEGACY_NSE_FO_REQUIRED_HEADERS
    return _extract_bhavcopy_adapter_output(
        text,
        expected_format=BhavcopyFormat.NSE_FO_LEGACY_CSV,
        contracts=contracts,
        source_filename=fname,
        dataset_version=dataset_version,
        source_identifier=source_identifier,
        available_at_utc=available_at_utc,
        raw_sha256_override=raw_sha,
        circular_reference="NSE Legacy F&O Bhavcopy Archive",
        data_origin_override=data_origin,
        filter_symbols=filter_symbols,
    )


def parse_udiff_fo_bhavcopy_adapter(
    file_or_text: str | Path,
    *,
    contracts: Sequence[HistoricalOptionContract],
    dataset_version: str,
    source_filename: str | None = None,
    source_identifier: str | None = None,
    available_at_utc: datetime | None = None,
    is_raw_text: bool = False,
    data_origin: DataOrigin = DataOrigin.EXCHANGE_SETTLEMENT,
    filter_symbols: Sequence[str] | None = None,
) -> BhavcopyAdapterOutput:
    """Parse verified NSE UDiFF F&O Bhavcopy CSV into canonical records, spot & lots."""
    if is_raw_text:
        text = str(file_or_text)
        fname = source_filename or "udiff_bhavcopy.csv"
        raw_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    else:
        path = validate_safe_file_path(
            file_or_text, allowed_extensions=frozenset({".csv", ".csv.gz", ".zip"})
        )
        if not path.exists() or not path.is_file():
            raise BhavcopyParseError(f"UDiFF Bhavcopy file does not exist: '{file_or_text}'.")
        raw_bytes = _read_bounded_bytes(path)
        raw_sha = compute_bytes_sha256(raw_bytes)
        text, fname = _decode_bounded_csv_bytes(raw_bytes, path)
    _ = UDIFF_NSE_FO_REQUIRED_HEADERS
    return _extract_bhavcopy_adapter_output(
        text,
        expected_format=BhavcopyFormat.NSE_FO_UDIFF_CSV,
        contracts=contracts,
        source_filename=fname,
        dataset_version=dataset_version,
        source_identifier=source_identifier,
        available_at_utc=available_at_utc,
        raw_sha256_override=raw_sha,
        circular_reference="NSE UDiFF F&O Bhavcopy Archive",
        data_origin_override=data_origin,
        filter_symbols=filter_symbols,
    )


def parse_upstox_bod_instruments_adapter(
    file_path: str | Path,
    *,
    dataset_version: str,
    effective_from_utc: datetime,
    available_at_utc: datetime,
    data_origin: DataOrigin = DataOrigin.OBSERVED,
    circular_reference: str = "Upstox NSE BOD Instrument Master JSON",
    reference_date: date | None = None,
    default_exercise_style: ExerciseStyle | None = ExerciseStyle.EUROPEAN,
    source_manifest_id: str | None = None,
    filter_underlyings: Sequence[str] | None = None,
) -> UpstoxBodAdapterOutput:
    """Parse inspected Upstox BOD JSON or JSON.gz file into versioned canonical contracts."""
    ver = validate_dataset_version(dataset_version)
    safe_path = validate_safe_file_path(
        file_path, allowed_extensions=frozenset({".json", ".json.gz"})
    )
    raw_bytes = _read_bounded_bytes(safe_path)
    raw_sha = compute_bytes_sha256(raw_bytes)
    payload_bytes = raw_bytes
    if safe_path.name.lower().endswith(".gz"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes), mode="rb") as gz:
                payload_bytes = gz.read(MAX_DECOMPRESSED_BYTES + 1)
                if len(payload_bytes) > MAX_DECOMPRESSED_BYTES:
                    raise FoundationValidationError(
                        "Decompressed Upstox BOD .json.gz exceeds MAX_DECOMPRESSED_BYTES."
                    )
                if len(payload_bytes) // max(len(raw_bytes), 1) > MAX_ZIP_COMPRESSION_RATIO:
                    raise FoundationValidationError(
                        "Upstox BOD .json.gz exceeds MAX_ZIP_COMPRESSION_RATIO."
                    )
        except (OSError, EOFError, zlib.error) as exc:
            raise FoundationValidationError(
                f"Malformed Upstox BOD gzip '{safe_path.name}': {exc}"
            ) from exc
    if filter_underlyings is not None:
        sym_set = {s.strip().upper() for s in filter_underlyings if s and s.strip()}
        try:
            raw_items = json.loads(payload_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FoundationValidationError(
                f"Malformed Upstox BOD JSON payload '{safe_path.name}': {exc}"
            ) from exc
        if not isinstance(raw_items, list):
            raise FoundationValidationError("Upstox BOD JSON root must be a list.")
        filtered_items = [
            item
            for item in raw_items
            if isinstance(item, Mapping)
            and str(item.get("segment") or "").upper() in {"NSE_EQ", "NSE_FO", "NSE_INDEX"}
            and (
                str(item.get("underlying_symbol") or "").strip().upper() in sym_set
                or str(item.get("trading_symbol") or "").strip().upper() in sym_set
                or str(item.get("name") or "").strip().upper() in sym_set
            )
        ]
        payload_bytes = json.dumps(filtered_items).encode("utf-8")
    manifest_id = source_manifest_id or f"man_upstox_bod_{ver}"
    batch = load_upstox_instruments_json(
        payload_bytes,
        default_currency="INR",
        reference_date=reference_date,
        on_unsupported="skip",
    )

    prov = HistoricalDataProvenance(
        source=f"upstox_bod:{safe_path.name}",
        data_origin=data_origin,
        dataset_id=ver,
        raw_checksum_sha256=raw_sha,
        is_adjusted=False,
    )

    versions: list[HistoricalInstrumentVersion] = []
    masters: list[InstrumentMasterRecord] = []
    contracts: list[HistoricalOptionContract] = []
    identifiers: list[CanonicalOptionIdentifier] = []
    specs: list[ContractSpecificationRecord] = []
    pre_expired_skipped = 0

    for rec in batch.records:
        eff_to: datetime | None = None
        if rec.underlying_symbol:
            und_sym = rec.underlying_symbol.upper()
        elif rec.instrument_kind == InstrumentKind.INDEX:
            und_sym = rec.trading_symbol.strip().replace(" ", "").upper()
        else:
            und_sym = rec.trading_symbol.split()[0].upper()
        if rec.instrument_kind == InstrumentKind.OPTION and rec.expiration_date is not None:
            eff_to_cand = datetime.combine(rec.expiration_date, time(18, 29, 59), tzinfo=UTC)
            if eff_to_cand <= effective_from_utc:
                pre_expired_skipped += 1
                continue
            eff_to = eff_to_cand
            exp_str = rec.expiration_date.strftime("%Y%m%d")
            opt_tag = "CE" if (rec.option_type and rec.option_type.value == "CALL") else "PE"
            strike_s = format(rec.strike_price.normalize(), "f") if rec.strike_price else "0"
            cid = f"{rec.exchange}:{rec.segment}:{und_sym}:OPT:{exp_str}:{opt_tag}:{strike_s}:V1"
            und_id = rec.underlying_key or f"{rec.exchange}:{und_sym}"
        else:
            sym_clean = rec.trading_symbol.replace(" ", "_").upper()
            cid = f"{rec.exchange}:{rec.segment}:{sym_clean}:V1"
            und_id = rec.underlying_key or cid

        ver_obj = HistoricalInstrumentVersion.from_canonical_record(
            rec,
            canonical_instrument_id=cid,
            underlying_id=und_id,
            effective_from_utc=effective_from_utc,
            effective_to_utc=eff_to,
            available_at_utc=available_at_utc,
            currency=rec.currency or "INR",
        ).model_copy(update={"metadata": MappingProxyType({"underlying_symbol": und_sym})})
        versions.append(ver_obj)
        masters.append(
            InstrumentMasterRecord(
                version=ver_obj,
                isin=rec.isin,
                source_manifest_id=manifest_id,
                dataset_version=ver,
            )
        )

        if (
            rec.instrument_kind == InstrumentKind.OPTION
            and rec.option_type is not None
            and rec.strike_price is not None
            and rec.expiration_date is not None
            and rec.multiplier is not None
        ):
            settlement = (
                SettlementType.CASH
                if rec.underlying_kind == InstrumentKind.INDEX
                else SettlementType.PHYSICAL
            )
            ex_style = rec.exercise_style or default_exercise_style
            if ex_style is None:
                raise FoundationValidationError(
                    f"Missing exercise_style for option contract '{cid}'."
                )
            cadence = (
                ExpiryCadence.WEEKLY
                if rec.is_weekly is True
                else (ExpiryCadence.MONTHLY if rec.is_weekly is False else ExpiryCadence.UNKNOWN)
            )
            hcon = HistoricalOptionContract(
                instrument=ver_obj,
                underlying_instrument_id=und_id,
                option_type=rec.option_type,
                strike_price=rec.strike_price,
                expiration_date=rec.expiration_date,
                exercise_style=ex_style,
                settlement_type=settlement,
                lot_size=rec.multiplier,
                contract_multiplier=rec.multiplier,
                currency=rec.currency or "INR",
                expiry_cadence=cadence,
                listed_at_utc=effective_from_utc,
                expired_at_utc=eff_to,
            )
            contracts.append(hcon)
            identifiers.append(
                CanonicalOptionIdentifier(
                    canonical_contract_id=cid,
                    underlying_id=und_id,
                    underlying_symbol=(rec.underlying_symbol or und_id),
                    exchange=rec.exchange,
                    segment=rec.segment,
                    option_type=rec.option_type,
                    exercise_style=hcon.exercise_style,
                    settlement_type=settlement,
                    strike_price=rec.strike_price,
                    expiration_date=rec.expiration_date,
                    multiplier=rec.multiplier,
                    version_tag="V1",
                    dataset_version=ver,
                )
            )
            specs.append(
                ContractSpecificationRecord(
                    spec_id=f"spec_{cid}",
                    option_contract=hcon,
                    tick_size=rec.tick_size or Decimal("0.05"),
                    freeze_quantity=rec.freeze_quantity,
                    effective_from_utc=effective_from_utc,
                    effective_to_utc=eff_to,
                    available_at_utc=available_at_utc,
                    circular_reference=circular_reference,
                    provenance=prov,
                    dataset_version=ver,
                )
            )

    return UpstoxBodAdapterOutput(
        dataset_version=ver,
        total_raw_rows=batch.total_raw_rows,
        skipped_unsupported_count=batch.skipped_unsupported_count + pre_expired_skipped,
        canonical_records=batch.records,
        instrument_versions=tuple(versions),
        instrument_master_records=tuple(masters),
        option_contracts=tuple(contracts),
        option_identifiers=tuple(identifiers),
        contract_specs=tuple(specs),
    )


def _enforce_canonical_row_provenance(
    item: dict[str, Any],
    *,
    manifest: SourceManifest,
    is_adjusted: bool = False,
) -> None:
    if "dataset_version" in item and item["dataset_version"] != manifest.dataset_version:
        raise FoundationValidationError(
            "Bundle row dataset_version disagrees with SourceManifest.dataset_version."
        )
    if "provenance" in item:
        raw_prov = item["provenance"]
        if isinstance(raw_prov, HistoricalDataProvenance):
            row_origin = raw_prov.data_origin
        elif isinstance(raw_prov, Mapping) and "data_origin" in raw_prov:
            try:
                row_origin = DataOrigin(str(raw_prov["data_origin"]))
            except ValueError as exc:
                raise FoundationValidationError(
                    f"Unsupported provenance data_origin '{raw_prov['data_origin']}'."
                ) from exc
        else:
            raise FoundationValidationError("Malformed provenance block in canonical bundle row.")
        if row_origin != manifest.data_origin:
            raise FoundationValidationError(
                f"Canonical bundle row data_origin '{row_origin.value}' conflicts with "
                f"manifest data_origin '{manifest.data_origin.value}'."
            )
    item["dataset_version"] = manifest.dataset_version
    item["provenance"] = HistoricalDataProvenance(
        source=manifest.source_identifier,
        data_origin=manifest.data_origin,
        dataset_id=manifest.dataset_version,
        raw_checksum_sha256=manifest.raw_sha256,
        is_adjusted=is_adjusted,
    )


def parse_canonical_equity_eod_bundle(
    payload_or_path: Sequence[Mapping[str, Any]] | str | Path,
    *,
    manifest: SourceManifest,
) -> tuple[EquityIndexEodRecord, ...]:
    """Validate structured canonical equity/index EOD records under manifest provenance."""
    if manifest.dataset_kind != FoundationDatasetKind.EQUITY_INDEX_EOD:
        raise FoundationValidationError(
            f"Manifest dataset_kind must be EQUITY_INDEX_EOD, got {manifest.dataset_kind.value}."
        )
    if manifest.source_format != SourceFormatKind.CANONICAL_JSON_BUNDLE:
        raise UnverifiedSourceFormatError(
            f"Format '{manifest.source_format.value}' requires inspected raw sample."
        )
    rows: Sequence[Mapping[str, Any]]
    if isinstance(payload_or_path, (str, Path)):
        p = validate_safe_file_path(payload_or_path, allowed_extensions=frozenset({".json"}))
        raw = json.loads(_read_bounded_bytes(p).decode(manifest.encoding))
        if not isinstance(raw, list):
            raise FoundationValidationError("Canonical JSON equity bundle must be a JSON array.")
        rows = raw
    else:
        rows = payload_or_path

    if len(rows) > MAX_CSV_ROWS:
        raise FoundationValidationError(f"Record count exceeds {MAX_CSV_ROWS}.")

    out: list[EquityIndexEodRecord] = []
    for row in rows:
        item = dict(row)
        _enforce_canonical_row_provenance(
            item, manifest=manifest, is_adjusted=bool(item.get("is_adjusted", False))
        )
        out.append(EquityIndexEodRecord.model_validate(item))
    return tuple(out)


def parse_canonical_india_vix_bundle(
    payload_or_path: Sequence[Mapping[str, Any]] | str | Path,
    *,
    manifest: SourceManifest,
) -> tuple[IndiaVixObservation, ...]:
    """Validate canonical India VIX records under SourceManifest provenance."""
    if manifest.dataset_kind != FoundationDatasetKind.INDIA_VIX:
        raise FoundationValidationError("Manifest dataset_kind must be INDIA_VIX.")
    if manifest.source_format != SourceFormatKind.CANONICAL_JSON_BUNDLE:
        raise UnverifiedSourceFormatError(
            f"Format '{manifest.source_format.value}' requires inspected official VIX CSV sample."
        )
    rows: Sequence[Mapping[str, Any]]
    if isinstance(payload_or_path, (str, Path)):
        p = validate_safe_file_path(payload_or_path, allowed_extensions=frozenset({".json"}))
        raw = json.loads(_read_bounded_bytes(p).decode(manifest.encoding))
        if not isinstance(raw, list):
            raise FoundationValidationError("Canonical JSON VIX bundle must be a JSON array.")
        rows = raw
    else:
        rows = payload_or_path

    if len(rows) > MAX_CSV_ROWS:
        raise FoundationValidationError(f"Record count exceeds {MAX_CSV_ROWS}.")

    out: list[IndiaVixObservation] = []
    for row in rows:
        item = dict(row)
        _enforce_canonical_row_provenance(item, manifest=manifest)
        out.append(IndiaVixObservation.model_validate(item))
    return tuple(out)


def parse_canonical_risk_free_rate_bundle(
    payload_or_path: Sequence[Mapping[str, Any]] | str | Path,
    *,
    manifest: SourceManifest,
) -> tuple[RiskFreeRateObservation, ...]:
    """Validate canonical RBI/FBIL risk-free rate observations under SourceManifest."""
    if manifest.dataset_kind != FoundationDatasetKind.RISK_FREE_RATE:
        raise FoundationValidationError("Manifest dataset_kind must be RISK_FREE_RATE.")
    if manifest.source_format != SourceFormatKind.CANONICAL_JSON_BUNDLE:
        raise UnverifiedSourceFormatError(
            f"Format '{manifest.source_format.value}' requires inspected official RBI/FBIL sample."
        )
    rows: Sequence[Mapping[str, Any]]
    if isinstance(payload_or_path, (str, Path)):
        p = validate_safe_file_path(payload_or_path, allowed_extensions=frozenset({".json"}))
        raw = json.loads(_read_bounded_bytes(p).decode(manifest.encoding))
        if not isinstance(raw, list):
            raise FoundationValidationError("Canonical JSON rate bundle must be a JSON array.")
        rows = raw
    else:
        rows = payload_or_path

    if len(rows) > MAX_CSV_ROWS:
        raise FoundationValidationError(f"Record count exceeds {MAX_CSV_ROWS}.")

    out: list[RiskFreeRateObservation] = []
    for row in rows:
        item = dict(row)
        _enforce_canonical_row_provenance(item, manifest=manifest)
        out.append(RiskFreeRateObservation.model_validate(item))
    return tuple(out)


_CIRCULAR_DATASET_KINDS = frozenset(
    {
        FoundationDatasetKind.LOT_SIZE_HISTORY,
        FoundationDatasetKind.EXPIRY_SCHEDULE,
        FoundationDatasetKind.TRADING_CALENDAR,
        FoundationDatasetKind.CORPORATE_ACTION,
        FoundationDatasetKind.TRANSACTION_FEE_SCHEDULE,
    }
)


def parse_canonical_circular_reference_bundle(
    payload_or_path: Mapping[str, Any] | str | Path,
    *,
    manifest: SourceManifest,
) -> CircularReferenceBundleOutput:
    """Validate canonical circular reference bundle (lots, expiries, calendars, CA, fees)."""
    if manifest.dataset_kind not in _CIRCULAR_DATASET_KINDS:
        raise FoundationValidationError(
            f"Manifest dataset_kind '{manifest.dataset_kind.value}' is not a valid circular "
            "reference dataset kind."
        )
    if manifest.source_format != SourceFormatKind.CANONICAL_JSON_BUNDLE:
        raise UnverifiedSourceFormatError(
            f"Format '{manifest.source_format.value}' requires inspected official circular sample."
        )
    data: Mapping[str, Any]
    if isinstance(payload_or_path, (str, Path)):
        p = validate_safe_file_path(payload_or_path, allowed_extensions=frozenset({".json"}))
        raw = json.loads(_read_bounded_bytes(p).decode(manifest.encoding))
        if not isinstance(raw, Mapping):
            raise FoundationValidationError(
                "Canonical circular reference bundle must be a JSON object."
            )
        data = raw
    else:
        data = payload_or_path

    prov = HistoricalDataProvenance(
        source=manifest.source_identifier,
        data_origin=manifest.data_origin,
        dataset_id=manifest.dataset_version,
        raw_checksum_sha256=manifest.raw_sha256,
        is_adjusted=False,
    )
    ver = manifest.dataset_version

    total_rows = (
        len(data.get("lot_sizes", ()))
        + len(data.get("expiry_schedules", ()))
        + len(data.get("calendars", ()))
        + len(data.get("corporate_actions", ()))
        + len(data.get("fee_schedules", ()))
    )
    if total_rows > MAX_CSV_ROWS:
        raise FoundationValidationError(f"Circular bundle row count exceeds {MAX_CSV_ROWS}.")

    lots: list[LotSizeHistoryRecord] = []
    for r in data.get("lot_sizes", ()):
        item = dict(r)
        _enforce_canonical_row_provenance(item, manifest=manifest)
        lots.append(LotSizeHistoryRecord.model_validate(item))

    expiries: list[ExpiryScheduleRecord] = []
    for r in data.get("expiry_schedules", ()):
        item = dict(r)
        _enforce_canonical_row_provenance(item, manifest=manifest)
        expiries.append(
            ExpiryScheduleRecord.model_validate(
                {
                    "schedule_record_id": item["schedule_record_id"],
                    "underlying_symbol": item["underlying_symbol"],
                    "rule": ExpiryScheduleRule.model_validate(item["rule"]),
                    "circular_reference": item["circular_reference"],
                    "known_as_of_utc": item["known_as_of_utc"],
                    "provenance": item["provenance"],
                    "dataset_version": item["dataset_version"],
                }
            )
        )

    calendars: list[TradingSessionCalendarRecord] = []
    for r in data.get("calendars", ()):
        item = dict(r)
        _enforce_canonical_row_provenance(item, manifest=manifest)
        overrides = tuple(CalendarDayOverride.model_validate(o) for o in item.get("holidays", ()))
        rules = tuple(ExpiryScheduleRule.model_validate(er) for er in item.get("expiry_rules", ()))
        is_auth = validate_strict_bool(
            item.get("is_authoritative_exchange_calendar", False),
            "is_authoritative_exchange_calendar",
        )
        cal_obj = build_nse_default_session_calendar(
            calendar_id=item["calendar_id"],
            holidays=overrides,
            expiry_rules=rules,
            is_authoritative_exchange_calendar=is_auth,
        )
        calendars.append(
            TradingSessionCalendarRecord(
                record_id=item["record_id"],
                calendar=cal_obj,
                circular_reference=item["circular_reference"],
                known_as_of_utc=item["known_as_of_utc"],
                provenance=item["provenance"],
                dataset_version=item["dataset_version"],
            )
        )

    actions: list[CorporateActionEvent] = []
    for r in data.get("corporate_actions", ()):
        item = dict(r)
        _enforce_canonical_row_provenance(item, manifest=manifest)
        actions.append(
            CorporateActionEvent(
                action=CorporateActionRecord.model_validate(
                    {**dict(item["action"]), "source": manifest.source_identifier}
                ),
                record_date=(
                    validate_strict_date_field(item["record_date"], "record_date")
                    if item.get("record_date") is not None
                    else None
                ),
                remarks=item.get("remarks"),
                provenance=item["provenance"],
                dataset_version=item["dataset_version"],
            )
        )

    fees: list[VersionedTransactionFeeRecord] = []
    for r in data.get("fee_schedules", ()):
        item = dict(r)
        if "dataset_version" in item and item["dataset_version"] != ver:
            raise FoundationValidationError(
                "Fee schedule row dataset_version disagrees with SourceManifest.dataset_version."
            )
        item["dataset_version"] = ver
        fees.append(VersionedTransactionFeeRecord.model_validate(item))

    _ = (CorporateActionType, prov)
    return CircularReferenceBundleOutput(
        lot_sizes=tuple(lots),
        expiry_schedules=tuple(expiries),
        calendars=tuple(calendars),
        corporate_actions=tuple(actions),
        fee_schedules=tuple(fees),
    )


def parse_nse_cm_equity_eod_adapter(
    file_or_text: str | Path,
    *,
    manifest: SourceManifest,
    filter_symbols: Sequence[str] | None = None,
    filter_series: Sequence[str] = ("EQ",),
    available_at_utc: datetime | None = None,
    is_raw_text: bool = False,
) -> CmEquityAdapterOutput:
    """Parse verified NSE CM Legacy or UDiFF EOD Bhavcopy CSV into canonical records."""
    if manifest.dataset_kind != FoundationDatasetKind.EQUITY_INDEX_EOD:
        raise FoundationValidationError("Manifest dataset_kind must be EQUITY_INDEX_EOD.")
    if manifest.source_format not in (
        SourceFormatKind.NSE_CM_EOD_LEGACY_CSV,
        SourceFormatKind.NSE_CM_EOD_UDIFF_CSV,
    ):
        raise UnverifiedSourceFormatError(
            f"Unsupported NSE CM EOD source_format '{manifest.source_format.value}'."
        )

    if is_raw_text:
        text = str(file_or_text)
        fname = Path(manifest.raw_relative_path).name
    else:
        path = validate_safe_file_path(
            file_or_text, allowed_extensions=frozenset({".csv", ".csv.gz", ".zip"})
        )
        if not path.exists() or not path.is_file():
            raise BhavcopyParseError(f"NSE CM Bhavcopy file does not exist: '{file_or_text}'.")
        text, fname = _decode_bounded_csv_bytes(_read_bounded_bytes(path), path)

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise BhavcopyParseError(f"NSE CM Bhavcopy '{fname}' has no CSV headers.")
    header_set = {h.strip() for h in reader.fieldnames if h and h.strip()}
    upper_headers = {h.upper() for h in header_set}

    if manifest.source_format == SourceFormatKind.NSE_CM_EOD_LEGACY_CSV:
        if not LEGACY_NSE_CM_REQUIRED_HEADERS.issubset(upper_headers):
            raise BhavcopyParseError(f"Legacy CM headers missing required columns in '{fname}'.")
        is_udiff = False
    else:
        if not UDIFF_NSE_CM_REQUIRED_HEADERS.issubset(header_set):
            raise BhavcopyParseError(f"UDiFF CM headers missing required columns in '{fname}'.")
        is_udiff = True

    sym_filter = {s.strip().upper() for s in filter_symbols} if filter_symbols is not None else None
    series_filter = {s.strip().upper() for s in filter_series}
    prov = HistoricalDataProvenance(
        source=manifest.source_identifier,
        data_origin=manifest.data_origin,
        dataset_id=manifest.dataset_version,
        raw_checksum_sha256=manifest.raw_sha256,
        is_adjusted=False,
    )

    records: list[EquityIndexEodRecord] = []
    total_rows = 0
    skipped = 0
    for row_num, raw_row in enumerate(reader, start=2):
        total_rows += 1
        if total_rows > MAX_CSV_ROWS:
            raise FoundationValidationError(
                f"CM Bhavcopy '{fname}' exceeds MAX_CSV_ROWS ({MAX_CSV_ROWS})."
            )
        row = {
            str(k).strip(): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
            if k
        }
        if is_udiff:
            sym = row.get("TckrSymb", "").upper()
            ser = row.get("SctySrs", "").upper()
            raw_dt = row.get("TradDt", "")
            raw_o, raw_h, raw_l, raw_c = (
                row.get("OpnPric", ""),
                row.get("HghPric", ""),
                row.get("LwPric", ""),
                row.get("ClsPric", ""),
            )
            raw_v = row.get("TtlTradgVol", "")
            raw_isin = row.get("ISIN", "").upper()
        else:
            u = {k.upper(): v for k, v in row.items()}
            sym = u.get("SYMBOL", "").upper()
            ser = u.get("SERIES", "").upper()
            raw_dt = u.get("TIMESTAMP", "")
            raw_o, raw_h, raw_l, raw_c = (
                u.get("OPEN", ""),
                u.get("HIGH", ""),
                u.get("LOW", ""),
                u.get("CLOSE", ""),
            )
            raw_v = u.get("TOTTRDQTY", "")
            raw_isin = u.get("ISIN", "").upper()

        if series_filter and ser not in series_filter:
            skipped += 1
            continue
        if sym_filter is not None and sym not in sym_filter:
            skipped += 1
            continue
        if not sym:
            raise BhavcopyParseError(f"CM Bhavcopy '{fname}' row {row_num} missing symbol.")

        trade_dt = (
            validate_strict_date_field(raw_dt, "TradDt")
            if is_udiff
            else _parse_nse_dd_mmm_yyyy(raw_dt, "TIMESTAMP")
        )
        obs_utc = datetime.combine(trade_dt, _DEFAULT_CLOSE_IST, tzinfo=_IST).astimezone(UTC)
        avail_utc = available_at_utc or _default_nse_eod_available_utc(obs_utc)
        records.append(
            EquityIndexEodRecord(
                canonical_instrument_id=f"NSE:CM:{sym}:{ser}:V1",
                underlying_symbol=sym,
                isin=raw_isin or None,
                observation_timestamp_utc=obs_utc,
                available_at_utc=avail_utc,
                open=coerce_pos_decimal_field(raw_o, f"{fname}.open"),
                high=coerce_pos_decimal_field(raw_h, f"{fname}.high"),
                low=coerce_pos_decimal_field(raw_l, f"{fname}.low"),
                close=coerce_pos_decimal_field(raw_c, f"{fname}.close"),
                adjusted_close=None,
                volume=coerce_nonneg_decimal_field(raw_v or "0", f"{fname}.volume"),
                is_adjusted=False,
                is_non_tradable_index=False,
                provenance=prov,
                dataset_version=manifest.dataset_version,
            )
        )

    return CmEquityAdapterOutput(
        source_format=manifest.source_format,
        source_filename=fname,
        total_data_rows=total_rows,
        matched_rows=len(records),
        skipped_rows=skipped,
        records=tuple(records),
    )


def parse_nse_indices_daily_adapter(
    file_or_text: str | Path,
    *,
    manifest: SourceManifest,
    target_index_names: Sequence[str] | None = None,
    available_at_utc: datetime | None = None,
    is_raw_text: bool = False,
) -> IndicesDailyAdapterOutput:
    """Parse verified NSE `ind_close_all_DDMMYYYY.csv` covering indices & India VIX."""
    if manifest.source_format != SourceFormatKind.NSE_INDICES_DAILY_CSV:
        raise UnverifiedSourceFormatError(
            f"Expected NSE_INDICES_DAILY_CSV, got '{manifest.source_format.value}'."
        )
    if manifest.dataset_kind not in (
        FoundationDatasetKind.INDIA_VIX,
        FoundationDatasetKind.EQUITY_INDEX_EOD,
    ):
        raise FoundationValidationError(
            "Manifest dataset_kind for NSE_INDICES_DAILY_CSV must be INDIA_VIX or EQUITY_INDEX_EOD."
        )

    if is_raw_text:
        text = str(file_or_text)
        fname = Path(manifest.raw_relative_path).name
    else:
        path = validate_safe_file_path(file_or_text, allowed_extensions=frozenset({".csv"}))
        if not path.exists() or not path.is_file():
            raise BhavcopyParseError(f"NSE indices file does not exist: '{file_or_text}'.")
        text, fname = _decode_bounded_csv_bytes(_read_bounded_bytes(path), path)

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise BhavcopyParseError(f"Indices CSV '{fname}' has no headers.")
    hset = {h.strip() for h in reader.fieldnames if h and h.strip()}
    if not NSE_INDICES_DAILY_REQUIRED_HEADERS.issubset(hset):
        raise BhavcopyParseError(f"Indices CSV '{fname}' missing required official columns.")

    target_set = (
        {t.strip().upper() for t in target_index_names} if target_index_names is not None else None
    )
    prov = HistoricalDataProvenance(
        source=manifest.source_identifier,
        data_origin=manifest.data_origin,
        dataset_id=manifest.dataset_version,
        raw_checksum_sha256=manifest.raw_sha256,
        is_adjusted=False,
    )

    idx_recs: list[EquityIndexEodRecord] = []
    vix_recs: list[IndiaVixObservation] = []
    seen_dates: set[date] = set()
    total_rows = 0
    for row in reader:
        total_rows += 1
        if total_rows > MAX_CSV_ROWS:
            raise FoundationValidationError(f"Indices CSV exceeds MAX_CSV_ROWS ({MAX_CSV_ROWS}).")
        clean = {
            str(k).strip(): (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k
        }
        raw_name = clean["Index Name"].strip()
        up_name = raw_name.upper()
        if target_set is not None and up_name not in target_set:
            continue

        row_dt = _parse_nse_dd_mm_yyyy(clean["Index Date"], "Index Date")
        seen_dates.add(row_dt)
        obs_utc = datetime.combine(row_dt, _DEFAULT_CLOSE_IST, tzinfo=_IST).astimezone(UTC)
        avail_utc = available_at_utc or _default_nse_eod_available_utc(obs_utc)

        raw_vol = clean.get("Volume", "")
        vol_val: object = "0" if raw_vol in ("", "-") else raw_vol
        sym_slug = _CANONICAL_INDEX_NAME_MAP.get(
            up_name,
            "".join(ch for ch in up_name if ch.isalnum())[:24] or "INDEX",
        )
        if up_name == "INDIA VIX":
            if raw_vol not in ("", "-", "0"):
                raise FoundationValidationError(
                    f"Unexpected non-zero India VIX Volume '{raw_vol}' in '{fname}'."
                )
            vix_recs.append(
                IndiaVixObservation(
                    canonical_instrument_id="NSE:INDEX:INDIAVIX",
                    observation_timestamp_utc=obs_utc,
                    available_at_utc=avail_utc,
                    open=coerce_pos_decimal_field(clean["Open Index Value"], "Open Index Value"),
                    high=coerce_pos_decimal_field(clean["High Index Value"], "High Index Value"),
                    low=coerce_pos_decimal_field(clean["Low Index Value"], "Low Index Value"),
                    close=coerce_pos_decimal_field(
                        clean["Closing Index Value"], "Closing Index Value"
                    ),
                    provenance=prov,
                    dataset_version=manifest.dataset_version,
                )
            )
        else:
            idx_recs.append(
                EquityIndexEodRecord(
                    canonical_instrument_id=f"NSE:INDEX:{sym_slug}",
                    underlying_symbol=sym_slug,
                    observation_timestamp_utc=obs_utc,
                    available_at_utc=avail_utc,
                    open=coerce_pos_decimal_field(clean["Open Index Value"], "Open Index Value"),
                    high=coerce_pos_decimal_field(clean["High Index Value"], "High Index Value"),
                    low=coerce_pos_decimal_field(clean["Low Index Value"], "Low Index Value"),
                    close=coerce_pos_decimal_field(
                        clean["Closing Index Value"], "Closing Index Value"
                    ),
                    adjusted_close=None,
                    volume=coerce_nonneg_decimal_field(vol_val, "Volume"),
                    is_adjusted=False,
                    is_non_tradable_index=True,
                    provenance=prov,
                    dataset_version=manifest.dataset_version,
                )
            )

    if len(seen_dates) != 1:
        raise FoundationValidationError(
            f"Indices file '{fname}' must cover exactly 1 trade_date (found {len(seen_dates)})."
        )
    return IndicesDailyAdapterOutput(
        source_filename=fname,
        trade_date=next(iter(seen_dates)),
        total_data_rows=total_rows,
        index_records=tuple(idx_recs),
        india_vix_observations=tuple(vix_recs),
    )


def parse_nse_fo_mktlots_adapter(
    file_or_text: str | Path,
    *,
    manifest: SourceManifest,
    effective_from_date: date,
    circular_reference: str | None = None,
    filter_symbols: Sequence[str] | None = None,
    is_raw_text: bool = False,
) -> FoMktLotsAdapterOutput:
    """Parse verified NSE `fo_mktlots.csv` whitespace-padded contract lot-size matrix."""
    if manifest.source_format != SourceFormatKind.NSE_FO_MKTLOTS_CSV:
        raise UnverifiedSourceFormatError(
            f"Expected NSE_FO_MKTLOTS_CSV, got '{manifest.source_format.value}'."
        )
    if manifest.dataset_kind != FoundationDatasetKind.LOT_SIZE_HISTORY:
        raise FoundationValidationError("Manifest dataset_kind must be LOT_SIZE_HISTORY.")

    if is_raw_text:
        text = str(file_or_text)
        fname = Path(manifest.raw_relative_path).name
    else:
        path = validate_safe_file_path(file_or_text, allowed_extensions=frozenset({".csv"}))
        if not path.exists() or not path.is_file():
            raise BhavcopyParseError(f"fo_mktlots.csv file does not exist: '{file_or_text}'.")
        text, fname = _decode_bounded_csv_bytes(_read_bounded_bytes(path), path)

    reader_rows = csv.reader(io.StringIO(text))
    hdr_row = next(reader_rows, None)
    if hdr_row is None:
        raise BhavcopyParseError(f"'{fname}' is empty.")
    first_hdr = [c.strip().upper() for c in hdr_row if c.strip()]
    if len(first_hdr) < 3 or first_hdr[0] != "UNDERLYING" or first_hdr[1] != "SYMBOL":
        raise BhavcopyParseError(f"Unrecognized header in '{fname}': {hdr_row!r}")
    active_months = [c.strip().upper() for c in hdr_row[2:] if c.strip()]
    all_months: tuple[str, ...] = tuple(active_months)
    section = "INDICES"
    sym_filter = {s.strip().upper() for s in filter_symbols} if filter_symbols is not None else None
    eff_from = validate_strict_date_field(effective_from_date, "effective_from_date")
    prov = HistoricalDataProvenance(
        source=manifest.source_identifier,
        data_origin=manifest.data_origin,
        dataset_id=manifest.dataset_version,
        raw_checksum_sha256=manifest.raw_sha256,
        is_adjusted=False,
    )
    circ_ref = circular_reference or manifest.circular_or_doc_reference

    def _parse_mmm_yy(label: str) -> date | None:
        parts = label.strip().upper().split("-")
        if len(parts) != 2:
            return None
        mon_num = _MONTH_ABBR_NUM.get(parts[0])
        if mon_num is None or not parts[1].isdigit():
            return None
        yr = 2000 + int(parts[1]) if len(parts[1]) == 2 else int(parts[1])
        return date(yr, mon_num, 1)

    entries: list[FoMktLotEntry] = []
    lot_recs: list[LotSizeHistoryRecord] = []
    for row_num, raw_cells in enumerate(reader_rows, start=2):
        if row_num > MAX_CSV_ROWS:
            raise FoundationValidationError(f"'{fname}' exceeds MAX_CSV_ROWS ({MAX_CSV_ROWS}).")
        if len(raw_cells) < 2:
            continue
        col0 = raw_cells[0].strip()
        col1 = raw_cells[1].strip()
        if not col0 and not col1:
            continue
        if col1.upper() == "SYMBOL" and "DERIVATIVES" in col0.upper():
            section = "INDICES" if "INDEX" in col0.upper() else "INDIVIDUAL_SECURITIES"
            active_months = [c.strip().upper() for c in raw_cells[2:] if c.strip()]
            continue
        sym = col1.upper()
        if not sym or (sym_filter is not None and sym not in sym_filter):
            continue
        month_lots: dict[str, int] = {}
        for idx_m, m_lbl in enumerate(active_months):
            cell = raw_cells[2 + idx_m].strip() if 2 + idx_m < len(raw_cells) else ""
            if cell:
                try:
                    raw_int = int(cell)
                except ValueError as exc:
                    raise FoundationValidationError(
                        f"Non-integer lot size '{cell}' for {sym} month {m_lbl}."
                    ) from exc
                val = validate_strict_int(raw_int, f"lot[{sym}][{m_lbl}]", minimum=1)
                month_lots[m_lbl] = val
        if not month_lots:
            continue
        entries.append(
            FoMktLotEntry(
                section=section,
                underlying_name=col0,
                symbol=sym,
                month_lots=MappingProxyType(month_lots),
            )
        )
        # Emit front-month record plus step-change records for forward month columns
        ordered_months = list(month_lots.items())
        segments: list[tuple[date, int]] = [(eff_from, ordered_months[0][1])]
        prev_lot = ordered_months[0][1]
        for m_lbl, m_lot in ordered_months[1:]:
            if m_lot != prev_lot:
                m_start = _parse_mmm_yy(m_lbl)
                if m_start is not None and m_start > segments[-1][0]:
                    segments.append((m_start, m_lot))
                    prev_lot = m_lot
        for idx_s, (seg_start, seg_lot) in enumerate(segments):
            seg_end = (
                segments[idx_s + 1][0] - timedelta(days=1) if idx_s + 1 < len(segments) else None
            )
            lot_recs.append(
                LotSizeHistoryRecord(
                    lot_record_id=(
                        f"lot_mktlots_{sym}_{seg_start.isoformat()}_{seg_lot}_{manifest.dataset_version}"
                    ),
                    underlying_symbol=sym,
                    lot_size=Decimal(seg_lot),
                    effective_from_date=seg_start,
                    effective_to_date=seg_end,
                    applies_to_existing_contracts=False,
                    circular_reference=circ_ref,
                    available_at_utc=manifest.available_at_utc,
                    provenance=prov,
                    dataset_version=manifest.dataset_version,
                )
            )

    return FoMktLotsAdapterOutput(
        source_filename=fname,
        month_columns=all_months,
        entries=tuple(entries),
        lot_size_records=tuple(lot_recs),
    )


def parse_nse_equity_master_adapter(
    file_or_text: str | Path,
    *,
    manifest: SourceManifest,
    filter_symbols: Sequence[str] | None = None,
    is_raw_text: bool = False,
) -> tuple[NseEquityMasterEntry, ...]:
    """Parse verified NSE `EQUITY_L.csv` listed equity master (with trimmed headers)."""
    if manifest.source_format != SourceFormatKind.NSE_EQUITY_MASTER_CSV:
        raise UnverifiedSourceFormatError(
            f"Expected NSE_EQUITY_MASTER_CSV, got '{manifest.source_format.value}'."
        )
    if manifest.dataset_kind != FoundationDatasetKind.INSTRUMENT_MASTER:
        raise FoundationValidationError("Manifest dataset_kind must be INSTRUMENT_MASTER.")
    if is_raw_text:
        text = str(file_or_text)
        fname = Path(manifest.raw_relative_path).name
    else:
        path = validate_safe_file_path(file_or_text, allowed_extensions=frozenset({".csv"}))
        if not path.exists() or not path.is_file():
            raise BhavcopyParseError(f"EQUITY_L.csv file does not exist: '{file_or_text}'.")
        text, fname = _decode_bounded_csv_bytes(_read_bounded_bytes(path), path)

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise BhavcopyParseError(f"'{fname}' has no headers.")
    hset = {h.strip().upper() for h in reader.fieldnames if h and h.strip()}
    if not NSE_EQUITY_MASTER_REQUIRED_HEADERS.issubset(hset):
        raise BhavcopyParseError(f"'{fname}' missing required NSE EQUITY_L.csv columns.")

    sym_filter = {s.strip().upper() for s in filter_symbols} if filter_symbols is not None else None
    out: list[NseEquityMasterEntry] = []
    for total, raw_row in enumerate(reader, start=1):
        if total > MAX_CSV_ROWS:
            raise FoundationValidationError(f"'{fname}' exceeds MAX_CSV_ROWS ({MAX_CSV_ROWS}).")
        row = {
            str(k).strip().upper(): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
            if k
        }
        sym = row["SYMBOL"].upper()
        if sym_filter is not None and sym not in sym_filter:
            continue
        try:
            raw_mkt_lot = int(row["MARKET LOT"])
        except ValueError as exc:
            raise FoundationValidationError(
                f"Invalid MARKET LOT '{row.get('MARKET LOT')}' for {sym}."
            ) from exc
        out.append(
            NseEquityMasterEntry(
                symbol=sym,
                company_name=validate_bounded_text(
                    row["NAME OF COMPANY"], "company_name", max_length=256
                ),
                series=row["SERIES"].upper(),
                date_of_listing=_parse_nse_dd_mmm_yyyy(row["DATE OF LISTING"], "DATE OF LISTING"),
                paid_up_value=coerce_nonneg_decimal_field(row["PAID UP VALUE"], "PAID UP VALUE"),
                market_lot=validate_strict_int(raw_mkt_lot, "MARKET LOT", minimum=1),
                isin=validate_bounded_text(row["ISIN NUMBER"], "ISIN NUMBER", max_length=32),
                face_value=coerce_pos_decimal_field(row["FACE VALUE"], "FACE VALUE"),
            )
        )
    return tuple(out)


def parse_rbi_wss_rates_adapter(
    file_or_html: str | Path,
    *,
    manifest: SourceManifest,
    is_raw_html: bool = False,
) -> tuple[RiskFreeRateObservation, ...]:
    """Parse verified RBI WSS Ratios & Rates HTML bulletin into RiskFreeRateObservations."""
    if manifest.dataset_kind != FoundationDatasetKind.RISK_FREE_RATE:
        raise FoundationValidationError("Manifest dataset_kind must be RISK_FREE_RATE.")
    if manifest.source_format != SourceFormatKind.RBI_WSS_RATES_HTML:
        raise UnverifiedSourceFormatError(
            f"Expected RBI_WSS_RATES_HTML, got '{manifest.source_format.value}'."
        )

    if is_raw_html:
        raw_text = str(file_or_html)
        fname = Path(manifest.raw_relative_path).name
    else:
        path = validate_safe_file_path(
            file_or_html, allowed_extensions=frozenset({".html", ".htm"})
        )
        if not path.exists() or not path.is_file():
            raise FoundationValidationError(f"RBI WSS HTML file does not exist: '{file_or_html}'.")
        raw_bytes = _read_bounded_bytes(path)
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw_text = raw_bytes.decode("latin-1")
        fname = path.name

    m_pub = re.search(
        r"Date\s*:\s*(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z.]*\s+"
        r"(\d{1,2}),\s+(20\d{2})",
        raw_text,
        re.IGNORECASE,
    )
    if not m_pub:
        raise FoundationValidationError(f"RBI WSS bulletin '{fname}' missing publication Date.")
    pub_dt = date(
        int(m_pub.group(3)),
        _MONTH_ABBR_NUM[m_pub.group(1)[:3].upper()],
        int(m_pub.group(2)),
    )

    def _extract_td_cells(tr_html: str) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        for match in re.finditer(r"<t[dh]([^>]*)>(.*?)</t[dh]>", tr_html, re.S | re.I):
            attrs = match.group(1)
            m_cs = re.search(r'colspan\s*=\s*["\']?(\d+)', attrs, re.I)
            cs = int(m_cs.group(1)) if m_cs else 1
            txt = html.unescape(re.sub(r"<[^>]+>", "", match.group(2))).replace("\xa0", " ")
            txt = re.sub(r"\s+", " ", txt).strip()
            out.append((cs, txt))
        return out

    row_map: Mapping[str, tuple[ReferenceRateBenchmark, int]] = {
        "Call Money Rate (Weighted Average)": (ReferenceRateBenchmark.RBI_CALL_MONEY_WAR, 1),
        "91-Day Treasury Bill (Primary) Yield": (ReferenceRateBenchmark.RBI_91D_TBILL, 91),
        "182-Day Treasury Bill (Primary) Yield": (ReferenceRateBenchmark.RBI_182D_TBILL, 182),
        "364-Day Treasury Bill (Primary) Yield": (ReferenceRateBenchmark.RBI_364D_TBILL, 364),
    }

    trs = re.findall(r"<tr[^>]*>(.*?)</tr>", raw_text, re.S | re.I)
    years_row: list[tuple[int, str]] | None = None
    dates_row: list[tuple[int, str]] | None = None
    rate_rows: dict[tuple[ReferenceRateBenchmark, int], list[str]] = {}
    md_pattern = re.compile(r"^([A-Za-z]+)\.?\s*(\d{1,2})$")

    for idx_r, tr in enumerate(trs):
        cells = _extract_td_cells(tr)
        if not cells:
            continue
        first = cells[0][1]
        if "Item/Week Ended" in first or "Item / Week Ended" in first:
            years_row = cells
            if len(cells) >= 7 and all(md_pattern.match(c[1]) for c in cells[1:7]):
                dates_row = cells
            else:
                for look_ahead in range(idx_r + 1, min(idx_r + 4, len(trs))):
                    nxt = _extract_td_cells(trs[look_ahead])
                    if len([c for c in nxt if md_pattern.match(c[1])]) >= 6:
                        dates_row = nxt
                        break
        for prefix, spec in row_map.items():
            if first.startswith(prefix):
                rate_rows[spec] = [c[1] for c in cells]

    if years_row is None or dates_row is None or not rate_rows:
        raise FoundationValidationError(
            f"RBI WSS bulletin '{fname}' missing expected Ratios and Rates headers or rate rows."
        )

    md_cells = [c[1] for c in dates_row if md_pattern.match(c[1])]
    if len(md_cells) != 6:
        raise FoundationValidationError(
            f"RBI WSS bulletin '{fname}' expected 6 weekly column dates, found {len(md_cells)}."
        )

    col_years: list[int] = []
    if len(years_row) >= 2 and all(re.fullmatch(r"20\d{2}", c[1]) for c in years_row[1:]):
        for cs, y_txt in years_row[1:]:
            col_years.extend([int(y_txt)] * cs)

    def _safe_date(y: int, m: int, d: int) -> date | None:
        try:
            return date(y, m, d)
        except ValueError:
            return None

    if len(col_years) != 6:
        col_years = []
        for idx_c, md in enumerate(md_cells):
            m_md = md_pattern.match(md)
            if m_md is None:
                raise FoundationValidationError(f"Malformed RBI column date '{md}' in '{fname}'.")
            mon_lookup = _MONTH_ABBR_NUM.get(m_md.group(1)[:3].upper())
            if mon_lookup is None:
                raise FoundationValidationError(
                    f"Unknown RBI month '{m_md.group(1)}' in '{fname}'."
                )
            mon_val: int = mon_lookup
            day_num = int(m_md.group(2))
            if idx_c == 0:
                target_ago = pub_dt - timedelta(days=365)
                valid_cands = [
                    cy
                    for cy in (pub_dt.year - 2, pub_dt.year - 1, pub_dt.year)
                    if _safe_date(cy, mon_val, day_num) is not None
                ]
                if not valid_cands:
                    raise FoundationValidationError(
                        f"Invalid calendar date '{md}' relative to {pub_dt} in '{fname}'."
                    )
                yr = min(
                    valid_cands,
                    key=lambda cy: abs((date(cy, mon_val, day_num) - target_ago).days),
                )
            else:
                recent_cands = [
                    cy
                    for cy in range(pub_dt.year, pub_dt.year - 5, -1)
                    if (cand_dt := _safe_date(cy, mon_val, day_num)) is not None
                    and cand_dt <= pub_dt
                ]
                if not recent_cands:
                    raise FoundationValidationError(
                        f"Invalid calendar date '{md}' relative to {pub_dt} in '{fname}'."
                    )
                yr = recent_cands[0]
            col_years.append(yr)

    col_dates: list[date] = []
    for yr, md in zip(col_years, md_cells, strict=True):
        m_md = md_pattern.match(md)
        if m_md is None:
            raise FoundationValidationError(f"Invalid RBI column date '{md}' in '{fname}'.")
        mon_num = _MONTH_ABBR_NUM.get(m_md.group(1)[:3].upper())
        if mon_num is None:
            raise FoundationValidationError(f"Unknown RBI month '{m_md.group(1)}' in '{fname}'.")
        resolved_dt = _safe_date(yr, mon_num, int(m_md.group(2)))
        if resolved_dt is None:
            raise FoundationValidationError(
                f"Invalid calendar date '{md}' for inferred year {yr} in '{fname}'."
            )
        col_dates.append(resolved_dt)

    prov = HistoricalDataProvenance(
        source=manifest.source_identifier,
        data_origin=manifest.data_origin,
        dataset_id=manifest.dataset_version,
        raw_checksum_sha256=manifest.raw_sha256,
        is_adjusted=False,
    )
    hundred = Decimal("100")
    out: list[RiskFreeRateObservation] = []
    for (benchmark, tenor), vals in sorted(rate_rows.items(), key=lambda p: p[0][1]):
        if len(vals) != 7:
            raise FoundationValidationError(
                f"RBI WSS row '{vals[:1]}' in '{fname}' expected 7 cells, got {len(vals)}."
            )
        for obs_dt, raw_val in zip(col_dates, vals[1:], strict=True):
            cleaned = raw_val.strip()
            if cleaned in ("..", "-", ""):
                continue
            try:
                pct = Decimal(cleaned)
            except Exception as exc:
                raise FoundationValidationError(
                    f"Non-numeric RBI WSS yield '{cleaned}' in '{fname}'."
                ) from exc
            avail_dt = max(pub_dt, obs_dt)
            base_avail_utc = datetime.combine(avail_dt, time(12, 0), tzinfo=UTC)
            avail_utc = (
                max(base_avail_utc, manifest.available_at_utc)
                if manifest.available_at_utc.date() == avail_dt
                else base_avail_utc
            )
            out.append(
                RiskFreeRateObservation(
                    rate_id=f"rbi_wss_{benchmark.value}_{obs_dt.isoformat()}_{manifest.dataset_version}",
                    benchmark=benchmark,
                    tenor_days=tenor,
                    rate_annualized=pct / hundred,
                    day_count_basis="ACT/365",
                    currency="INR",
                    observation_date=obs_dt,
                    available_at_utc=avail_utc,
                    provenance=prov,
                    dataset_version=manifest.dataset_version,
                )
            )
    if not out:
        raise FoundationValidationError(
            f"RBI WSS bulletin '{fname}' yielded zero numeric rate observations."
        )
    return tuple(out)


def parse_nse_holiday_master_adapter(
    file_or_json: str | Path,
    *,
    manifest: SourceManifest,
    is_raw_json: bool = False,
) -> tuple[CalendarDayOverride, ...]:
    """Parse verified NSE `holiday-master?type=trading` JSON into CalendarDayOverrides."""
    if manifest.dataset_kind != FoundationDatasetKind.TRADING_CALENDAR:
        raise FoundationValidationError("Manifest dataset_kind must be TRADING_CALENDAR.")
    if manifest.source_format != SourceFormatKind.NSE_HOLIDAY_MASTER_JSON:
        raise UnverifiedSourceFormatError(
            f"Expected NSE_HOLIDAY_MASTER_JSON, got '{manifest.source_format.value}'."
        )

    if is_raw_json:
        raw_text = str(file_or_json)
        fname = Path(manifest.raw_relative_path).name
    else:
        path = validate_safe_file_path(file_or_json, allowed_extensions=frozenset({".json"}))
        if not path.exists() or not path.is_file():
            raise FoundationValidationError(f"NSE holiday JSON not found: '{file_or_json}'.")
        raw_text = _read_bounded_bytes(path).decode("utf-8")
        fname = path.name

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise FoundationValidationError(f"Malformed NSE holiday JSON '{fname}': {exc}") from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("FO"), list):
        raise FoundationValidationError(
            f"NSE holiday JSON '{fname}' must contain an object with an 'FO' list."
        )

    overrides: dict[date, CalendarDayOverride] = {}
    for entry in payload["FO"]:
        if not isinstance(entry, Mapping):
            continue
        dt = _parse_nse_dd_mmm_yyyy(str(entry.get("tradingDate", "")), "tradingDate")
        desc = validate_bounded_text(
            str(entry.get("description", "NSE Holiday")), "description", max_length=256
        )
        is_muhurat = "MUHURAT" in desc.upper() or "*" in desc
        # Skip Saturday/Sunday regular holidays unless Muhurat special trading session
        if dt.weekday() >= 5 and not is_muhurat:
            continue
        overrides[dt] = CalendarDayOverride(
            calendar_date=dt,
            is_trading_day=is_muhurat,
            reason=f"{desc} (NSE holiday-master)",
            known_as_of_utc=min(
                manifest.available_at_utc, datetime.combine(dt, time(0, 0), tzinfo=UTC)
            ),
        )
    return tuple(overrides[d] for d in sorted(overrides))


def parse_nse_corporate_actions_adapter(
    file_or_json: str | Path,
    *,
    manifest: SourceManifest,
    target_symbols: Sequence[str] | None = None,
    is_raw_json: bool = False,
) -> tuple[CorporateActionEvent, ...]:
    """Parse verified NSE `corporates-corporateActions` JSON into CorporateActionEvents."""
    if manifest.dataset_kind != FoundationDatasetKind.CORPORATE_ACTION:
        raise FoundationValidationError("Manifest dataset_kind must be CORPORATE_ACTION.")
    if manifest.source_format != SourceFormatKind.NSE_CORPORATE_ACTIONS_JSON:
        raise UnverifiedSourceFormatError(
            f"Expected NSE_CORPORATE_ACTIONS_JSON, got '{manifest.source_format.value}'."
        )

    if is_raw_json:
        raw_text = str(file_or_json)
        fname = Path(manifest.raw_relative_path).name
    else:
        path = validate_safe_file_path(file_or_json, allowed_extensions=frozenset({".json"}))
        if not path.exists() or not path.is_file():
            raise FoundationValidationError(
                f"NSE corporate actions JSON not found: '{file_or_json}'."
            )
        raw_text = _read_bounded_bytes(path).decode("utf-8")
        fname = path.name

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise FoundationValidationError(
            f"Malformed NSE corporate actions JSON '{fname}': {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise FoundationValidationError(
            f"NSE corporate actions JSON '{fname}' root must be a symbol->records mapping."
        )

    sym_filter = {s.strip().upper() for s in target_symbols} if target_symbols is not None else None
    out: list[CorporateActionEvent] = []
    seen_subjects_by_id: dict[str, set[str]] = {}

    for raw_sym, rows in sorted(payload.items()):
        sym = str(raw_sym).strip().upper()
        if sym_filter is not None and sym not in sym_filter:
            continue
        if not isinstance(rows, list):
            raise FoundationValidationError(
                f"Corporate action rows for '{sym}' in '{fname}' must be a list."
            )
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            subject = str(row.get("subject", "")).strip()
            ex_raw = str(row.get("exDate", "")).strip()
            if not subject or not ex_raw or ex_raw == "-":
                continue
            ex_dt = _parse_nse_dd_mmm_yyyy(ex_raw, "exDate")
            subj_u = subject.upper()
            price_f: Decimal | None = None
            strike_f: Decimal | None = None
            mult_f: Decimal | None = None
            cash_adj: Decimal | None = None

            if "BONUS" in subj_u:
                action_t = CorporateActionType.BONUS
                m_ratio = re.search(r"(\d+)\s*:\s*(\d+)", subject)
                if m_ratio is None:
                    raise FoundationValidationError(
                        f"Missing bonus ratio in subject '{subject}' for {sym} on {ex_dt}."
                    )
                new_sh = Decimal(m_ratio.group(1))
                old_sh = Decimal(m_ratio.group(2))
                if new_sh <= Decimal("0") or old_sh <= Decimal("0"):
                    raise FoundationValidationError(
                        f"Bonus ratio must have positive components in '{subject}' for {sym}."
                    )
                price_f = old_sh / (old_sh + new_sh)
                strike_f = price_f
                mult_f = (old_sh + new_sh) / old_sh
            elif "DEMERGER" in subj_u:
                action_t = CorporateActionType.DEMERGER
            elif "SPLIT" in subj_u:
                action_t = CorporateActionType.SPLIT
                m_fv = re.search(
                    r"FROM\s+(?:RS\.?|RE\.?|INR)?\s*(\d+(?:\.\d+)?)\s*(?:/-)?\s*"
                    r"(?:PER\s+SHARE)?\s+TO\s+(?:RS\.?|RE\.?|INR)?\s*(\d+(?:\.\d+)?)",
                    subj_u,
                )
                if m_fv is not None:
                    old_fv = Decimal(m_fv.group(1))
                    new_fv = Decimal(m_fv.group(2))
                    if old_fv <= Decimal("0") or new_fv <= Decimal("0"):
                        raise FoundationValidationError(
                            f"Split face values must be positive in '{subject}' for {sym}."
                        )
                    price_f = new_fv / old_fv
                    strike_f = price_f
                    mult_f = old_fv / new_fv
                else:
                    m_split_ratio = re.search(r"(\d+)\s*:\s*(\d+)", subject)
                    if m_split_ratio is None:
                        raise FoundationValidationError(
                            f"Cannot parse SPLIT factor from subject '{subject}' for {sym}."
                        )
                    new_sh = Decimal(m_split_ratio.group(1))
                    old_sh = Decimal(m_split_ratio.group(2))
                    if new_sh <= Decimal("0") or old_sh <= Decimal("0"):
                        raise FoundationValidationError(
                            f"Split ratio must be positive in '{subject}' for {sym}."
                        )
                    price_f = old_sh / new_sh
                    strike_f = price_f
                    mult_f = new_sh / old_sh
            elif "DIVIDEND" in subj_u:
                amt_matches = re.findall(r"Rs\.?\s*(\d+(?:\.\d+)?)", subject, re.I)
                if not amt_matches:
                    continue
                cash_adj = sum((Decimal(x) for x in amt_matches), Decimal("0"))
                action_t = (
                    CorporateActionType.EXTRAORDINARY_DIVIDEND
                    if "SPECIAL" in subj_u
                    else CorporateActionType.ORDINARY_DIVIDEND
                )
            else:
                continue

            eff_utc = datetime.combine(ex_dt, time(3, 45), tzinfo=UTC)
            rec_raw = str(row.get("recDate", "")).strip()
            rec_dt = (
                _parse_nse_dd_mmm_yyyy(rec_raw, "recDate") if rec_raw and rec_raw != "-" else None
            )
            base_ca_id = f"CA_NSE_CORP_{sym}_{action_t.value}_{ex_dt.strftime('%Y%m%d')}"
            norm_subj = " ".join(subj_u.split())
            existing_subjs = seen_subjects_by_id.setdefault(base_ca_id, set())
            if norm_subj in existing_subjs:
                continue
            existing_subjs.add(norm_subj)
            ca_id = (
                base_ca_id if len(existing_subjs) == 1 else f"{base_ca_id}_{len(existing_subjs)}"
            )
            rec = CorporateActionRecord(
                corporate_action_id=ca_id,
                underlying_id=f"NSE:EQ:{sym}",
                action_type=action_t,
                ex_date=ex_dt,
                announcement_available_at_utc=eff_utc,
                effective_from_utc=eff_utc,
                price_adjustment_factor=price_f,
                strike_adjustment_factor=strike_f,
                multiplier_adjustment_factor=mult_f,
                cash_adjustment_per_unit=cash_adj,
                source=manifest.source_identifier,
            )
            ca_prov = HistoricalDataProvenance(
                source=manifest.source_identifier,
                data_origin=manifest.data_origin,
                dataset_id=manifest.dataset_version,
                raw_checksum_sha256=manifest.raw_sha256,
                is_adjusted=False,
            )
            out.append(
                CorporateActionEvent(
                    action=rec,
                    record_date=rec_dt,
                    remarks=subject[:256],
                    provenance=ca_prov,
                    dataset_version=manifest.dataset_version,
                )
            )
    return tuple(out)


def parse_raw_nse_equity_eod_csv(_raw_csv_or_path: str | Path) -> list[EquityIndexEodRecord]:
    """Fail closed: no inspected official NSE CM Equity/Index EOD CSV sample exists in repo."""
    raise UnverifiedSourceFormatError(
        "Raw NSE equity/index EOD CSV parser is blocked: no verified official NSE CM EOD CSV "
        "sample file exists in repository; supply canonical JSON bundle via SourceManifest "
        "or commit an inspected official sample first."
    )


def parse_raw_india_vix_csv(_raw_csv_or_path: str | Path) -> list[IndiaVixObservation]:
    """Fail closed: no inspected official NiftyIndices/NSE India VIX CSV sample exists in repo."""
    raise UnverifiedSourceFormatError(
        "Raw India VIX CSV parser is blocked: no verified official NiftyIndices/NSE VIX CSV "
        "sample file exists in repository; supply canonical JSON bundle via SourceManifest "
        "or commit an inspected official sample first."
    )


def parse_raw_rbi_fbil_rates_csv(_raw_csv_or_path: str | Path) -> list[RiskFreeRateObservation]:
    """Fail closed: no inspected official RBI DBIE / FBIL rate CSV sample exists in repo."""
    raise UnverifiedSourceFormatError(
        "Raw RBI DBIE / FBIL rate CSV parser is blocked: no verified official RBI/FBIL CSV "
        "sample file exists in repository; supply canonical JSON bundle via SourceManifest "
        "or commit an inspected official sample first."
    )


def parse_raw_nse_circular_csv(_raw_csv_or_path: str | Path) -> CircularReferenceBundleOutput:
    """Fail closed: no inspected official NSE circular / fo_mktlots sample file exists in repo."""
    raise UnverifiedSourceFormatError(
        "Raw NSE circular / fo_mktlots parser is blocked: no verified official NSE circular "
        "sample file exists in repository; supply canonical JSON bundle via SourceManifest "
        "or commit an inspected official sample first."
    )

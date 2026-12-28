"""Format adapters for verified NSE Bhavcopy, Upstox BOD, canonical bundles, and blockers."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from core.enums import ExerciseStyle, SettlementType
from market_data.foundation._common import (
    compute_bytes_sha256,
    load_upstox_instruments_json,
    validate_dataset_version,
    validate_safe_file_path,
    validate_strict_bool,
    validate_strict_date_field,
)
from market_data.foundation.enums import (
    FormatSupportStatus,
    FoundationDatasetKind,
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
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind

__all__ = [
    "BhavcopyAdapterOutput",
    "CircularReferenceBundleOutput",
    "SourceFormatCapability",
    "UpstoxBodAdapterOutput",
    "list_source_format_support",
    "parse_canonical_circular_reference_bundle",
    "parse_canonical_equity_eod_bundle",
    "parse_canonical_india_vix_bundle",
    "parse_canonical_risk_free_rate_bundle",
    "parse_legacy_fo_bhavcopy_adapter",
    "parse_raw_india_vix_csv",
    "parse_raw_nse_circular_csv",
    "parse_raw_nse_equity_eod_csv",
    "parse_raw_rbi_fbil_rates_csv",
    "parse_udiff_fo_bhavcopy_adapter",
    "parse_upstox_bod_instruments_adapter",
]

_IST = ZoneInfo("Asia/Kolkata")
_DEFAULT_NSE_EOD_AVAILABLE_IST = time(18, 30, 0)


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
            source_format=SourceFormatKind.UPSTOX_BOD_JSON,
            dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            verified_sample_in_repo="tests/fixtures/market_data/upstox_nse_bod_sample.json",
            blocker_or_notes="Verified against inspected repository BOD JSON fixture.",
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
                "Blocked: no inspected official NSE CM Equity/Index EOD CSV sample in repository."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.INDIA_VIX_UNVERIFIED,
            dataset_kind=FoundationDatasetKind.INDIA_VIX,
            support_status=FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE,
            verified_sample_in_repo=None,
            blocker_or_notes=(
                "Blocked: no inspected official NiftyIndices/NSE India VIX CSV sample in repo."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.RBI_FBIL_RATE_UNVERIFIED,
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            support_status=FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE,
            verified_sample_in_repo=None,
            blocker_or_notes=(
                "Blocked: no inspected official RBI DBIE or FBIL rate CSV sample in repository."
            ),
        ),
        SourceFormatCapability(
            source_format=SourceFormatKind.NSE_CIRCULAR_UNVERIFIED,
            dataset_kind=FoundationDatasetKind.LOT_SIZE_HISTORY,
            support_status=FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE,
            verified_sample_in_repo=None,
            blocker_or_notes=(
                "Blocked: no inspected official NSE circular / fo_mktlots raw file in repository."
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
) -> BhavcopyAdapterOutput:
    ver = validate_dataset_version(dataset_version)
    reader_probe = csv.DictReader(io.StringIO(csv_text))
    if not reader_probe.fieldnames:
        raise BhavcopyParseError(f"Bhavcopy '{source_filename}' contains no CSV headers.")
    detected = detect_bhavcopy_format(reader_probe.fieldnames)
    if detected != expected_format:
        raise BhavcopyParseError(f"Expected {expected_format.value} but detected {detected.value}.")
    if data_origin_override not in (DataOrigin.EXCHANGE_SETTLEMENT, DataOrigin.SYNTHETIC):
        raise FoundationValidationError(
            "Bhavcopy adapter cannot assign OBSERVED L1 origin to EOD settlement data."
        )

    src_sha = raw_sha256_override or hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    parsed = parse_nse_bhavcopy_text(
        csv_text,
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
    lot_map: dict[tuple[str, date], LotSizeHistoryRecord] = {}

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
            lkey = (rec.underlying_symbol, trade_dt)
            existing_lot = lot_map.get(lkey)
            if existing_lot is not None and Decimal(existing_lot.lot_size) != con.lot_size:
                raise FoundationValidationError(
                    f"Conflicting lot sizes for '{rec.underlying_symbol}' on {trade_dt}: "
                    f"{existing_lot.lot_size} vs {con.lot_size}."
                )
            if existing_lot is None:
                lot_map[lkey] = LotSizeHistoryRecord(
                    lot_record_id=f"lot_{rec.underlying_symbol}_{trade_dt.isoformat()}_{ver}",
                    underlying_symbol=rec.underlying_symbol,
                    lot_size=con.lot_size,
                    freeze_quantity=con.instrument.freeze_quantity,
                    effective_from_date=trade_dt,
                    applies_to_existing_contracts=True,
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
        observed_lot_sizes=tuple(lot_map[k] for k in sorted(lot_map, key=lambda x: (x[0], x[1]))),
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
) -> UpstoxBodAdapterOutput:
    """Parse inspected Upstox BOD JSON fixture/file into versioned canonical contracts."""
    ver = validate_dataset_version(dataset_version)
    safe_path = validate_safe_file_path(file_path, allowed_extensions=frozenset({".json"}))
    raw_bytes = _read_bounded_bytes(safe_path)
    raw_sha = compute_bytes_sha256(raw_bytes)
    manifest_id = source_manifest_id or f"man_upstox_bod_{ver}"
    batch = load_upstox_instruments_json(
        raw_bytes,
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

    for rec in batch.records:
        eff_to: datetime | None = None
        und_sym = (rec.underlying_symbol or rec.trading_symbol.split()[0]).upper()
        if rec.instrument_kind == InstrumentKind.OPTION and rec.expiration_date is not None:
            exp_str = rec.expiration_date.strftime("%Y%m%d")
            opt_tag = "CE" if (rec.option_type and rec.option_type.value == "CALL") else "PE"
            strike_s = format(rec.strike_price.normalize(), "f") if rec.strike_price else "0"
            cid = f"{rec.exchange}:{rec.segment}:{und_sym}:OPT:{exp_str}:{opt_tag}:{strike_s}:V1"
            und_id = rec.underlying_key or f"{rec.exchange}:{und_sym}"
            eff_to_cand = datetime.combine(rec.expiration_date, time(10, 0, 0), tzinfo=UTC)
            if eff_to_cand > effective_from_utc:
                eff_to = eff_to_cand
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
        skipped_unsupported_count=batch.skipped_unsupported_count,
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

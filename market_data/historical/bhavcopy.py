"""Verified NSE F&O Legacy and UDiFF Bhavcopy parser & candidate normalizer."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import zipfile
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from core.enums import (
    BarInterval,
    DataQualityStatus,
    OptionType,
    TradingSessionStatus,
)
from core.validators import validate_strict_date
from market_data.historical._common import (
    MAX_CSV_ROWS,
    MAX_DECOMPRESSED_BYTES,
    MAX_FILE_BYTES,
    MAX_IDENTIFIER_LENGTH,
    MAX_ZIP_COMPRESSION_RATIO,
    validate_bounded_non_negative_decimal,
    validate_bounded_positive_decimal,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_safe_archive_member_name,
    validate_safe_file_path,
)
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    BhavcopyFormat,
    DataOrigin,
    HistoricalValidationCode,
    ValidationSeverity,
)
from market_data.historical.exceptions import (
    BhavcopyParseError,
    HistoricalResourceLimitError,
    HistoricalValidationError,
)
from market_data.historical.quality import HistoricalValidationFinding
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionQuote,
    HistoricalPriceBar,
)

__all__ = [
    "LEGACY_NSE_FO_REQUIRED_HEADERS",
    "UDIFF_NSE_FO_REQUIRED_HEADERS",
    "BhavcopyParseResult",
    "BhavcopyRejectedRow",
    "detect_bhavcopy_format",
    "parse_nse_bhavcopy_file",
    "parse_nse_bhavcopy_text",
]

_IST = ZoneInfo("Asia/Kolkata")
_DEFAULT_CLOSE_IST = time(15, 30, 0)
_DEFAULT_AVAILABLE_IST = time(16, 0, 0)

# Verified official NSE Legacy F&O Bhavcopy required headers
LEGACY_NSE_FO_REQUIRED_HEADERS: frozenset[str] = frozenset(
    {
        "INSTRUMENT",
        "SYMBOL",
        "EXPIRY_DT",
        "STRIKE_PR",
        "OPTION_TYP",
        "OPEN",
        "HIGH",
        "LOW",
        "CLOSE",
        "SETTLE_PR",
        "CONTRACTS",
        "OPEN_INT",
        "TIMESTAMP",
    }
)

# Verified official SEBI/NSE UDiFF F&O Bhavcopy required headers (July 2024+)
UDIFF_NSE_FO_REQUIRED_HEADERS: frozenset[str] = frozenset(
    {
        "TradDt",
        "BizDt",
        "Sgmt",
        "Src",
        "FinInstrmTp",
        "TckrSymb",
        "XpryDt",
        "StrkPric",
        "OptnTp",
        "OpnPric",
        "HghPric",
        "LwPric",
        "ClsPric",
        "LastPric",
        "UndrlygPric",
        "SttlmPric",
        "OpnIntrst",
        "TtlTradgVol",
        "NewBrdLotQty",
    }
)

_MONTH_ABBR = {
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


class BhavcopyRejectedRow(BaseModel):
    """Structured rejection detail preserving exact source-row traceability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_filename: str
    row_number: int
    raw_symbol: str | None = None
    reason_code: HistoricalValidationCode
    reason: str
    finding: HistoricalValidationFinding


class BhavcopyParseResult(BaseModel):
    """Normalized EOD option quotes, OHLC bars & rejected row audit from NSE Bhavcopy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bhavcopy_format: BhavcopyFormat
    source_filename: str
    source_sha256: str
    source_identifier: str
    total_data_rows: int
    option_quotes: tuple[HistoricalOptionQuote, ...]
    price_bars: tuple[HistoricalPriceBar, ...]
    futures_rows_skipped: int
    rejected_rows: tuple[BhavcopyRejectedRow, ...]


def detect_bhavcopy_format(headers: Sequence[str]) -> BhavcopyFormat:
    """Identify verified Legacy vs UDiFF NSE F&O Bhavcopy schema or raise BhavcopyParseError."""
    header_set = {h.strip() for h in headers if h and h.strip()}
    if UDIFF_NSE_FO_REQUIRED_HEADERS.issubset(header_set):
        return BhavcopyFormat.NSE_FO_UDIFF_CSV
    upper_set = {h.upper() for h in header_set}
    if LEGACY_NSE_FO_REQUIRED_HEADERS.issubset(upper_set):
        return BhavcopyFormat.NSE_FO_LEGACY_CSV
    raise BhavcopyParseError(
        "Unrecognized or unsupported NSE Bhavcopy CSV header schema; refusing to guess columns."
    )


def _parse_nse_date(raw: str, field_name: str, *, fmt: BhavcopyFormat) -> date:
    cleaned = raw.strip()
    if fmt == BhavcopyFormat.NSE_FO_UDIFF_CSV:
        return validate_strict_date(cleaned, field_name)
    # Legacy supports DD-MMM-YYYY (e.g., 29-Jul-2021) or strict ISO YYYY-MM-DD
    if len(cleaned) == 10 and cleaned[4] == "-":
        return validate_strict_date(cleaned, field_name)
    parts = cleaned.split("-")
    if len(parts) != 3:
        raise HistoricalValidationError(
            f"{field_name} '{raw}' is not valid DD-MMM-YYYY or YYYY-MM-DD."
        )
    try:
        day_num = int(parts[0])
        mon_num = _MONTH_ABBR[parts[1].upper()]
        yr_num = int(parts[2])
        return date(yr_num, mon_num, day_num)
    except (KeyError, ValueError) as exc:
        raise HistoricalValidationError(f"Invalid {field_name} date '{raw}'.") from exc


def _build_contract_lookup(
    contracts: Sequence[HistoricalOptionContract],
) -> dict[tuple[str, date, OptionType, Decimal], list[HistoricalOptionContract]]:
    index: dict[tuple[str, date, OptionType, Decimal], list[HistoricalOptionContract]] = {}
    for con in contracts:
        sym_norm = " ".join(con.instrument.trading_symbol.split()).upper()
        # Support indexing by underlying symbol stored on metadata or stripped underlying_id
        und_sym = (
            (
                con.instrument.metadata.get("underlying_symbol")
                or con.underlying_instrument_id.split(":")[-1]
            )
            .strip()
            .upper()
        )
        key = (
            und_sym,
            con.expiration_date,
            con.option_type,
            con.strike_price.normalize(),
        )
        index.setdefault(key, []).append(con)
        if sym_norm != und_sym:
            # Keep alternate key if symbol itself passed
            alt_key = (
                sym_norm,
                con.expiration_date,
                con.option_type,
                con.strike_price.normalize(),
            )
            index.setdefault(alt_key, []).append(con)
    return index


def _resolve_contract_for_row(
    lookup: dict[tuple[str, date, OptionType, Decimal], list[HistoricalOptionContract]],
    *,
    underlying_symbol: str,
    expiry_date: date,
    option_type: OptionType,
    strike_price: Decimal,
    obs_utc: datetime,
) -> HistoricalOptionContract:
    key = (
        underlying_symbol.strip().upper(),
        expiry_date,
        option_type,
        strike_price.normalize(),
    )
    candidates = [con for con in lookup.get(key, ()) if con.instrument.is_effective_at(obs_utc)]
    if len(candidates) == 0:
        raise HistoricalValidationError(
            f"Unresolved contract in catalog for ({underlying_symbol}, "
            f"{expiry_date.isoformat()}, {option_type.value}, {strike_price})."
        )
    if len(candidates) > 1:
        ids = ", ".join(c.canonical_contract_id for c in candidates)
        raise HistoricalValidationError(
            f"Ambiguous multiple effective contracts matching row: {ids}."
        )
    return candidates[0]


def _make_rejection(
    *,
    source_filename: str,
    row_number: int,
    raw_symbol: str | None,
    code: HistoricalValidationCode,
    reason: str,
) -> BhavcopyRejectedRow:
    finding = HistoricalValidationFinding(
        code=code,
        severity=ValidationSeverity.ERROR,
        message=reason[:480],
        field_name="bhavcopy_row",
    )
    return BhavcopyRejectedRow(
        source_filename=source_filename,
        row_number=row_number,
        raw_symbol=raw_symbol,
        reason_code=code,
        reason=reason[:480],
        finding=finding,
    )


def _read_bounded_zip_csv(raw_bytes: bytes, path: Path) -> tuple[str, str]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if len(infos) != 1:
                raise BhavcopyParseError(
                    f"ZIP archive '{path.name}' must contain exactly 1 CSV member; "
                    f"found {len(infos)}."
                )
            info = infos[0]
            member_name = validate_safe_archive_member_name(info.filename)
            if not member_name.lower().endswith(".csv"):
                raise BhavcopyParseError(f"Archive member '{member_name}' is not a .csv file.")
            if info.file_size > MAX_DECOMPRESSED_BYTES:
                raise HistoricalResourceLimitError(
                    f"ZIP uncompressed size ({info.file_size}) exceeds MAX_DECOMPRESSED_BYTES."
                )
            comp_size = max(info.compress_size, 1)
            if info.file_size // comp_size > MAX_ZIP_COMPRESSION_RATIO:
                raise HistoricalResourceLimitError(
                    f"Archive '{member_name}' exceeds safe ZIP compression ratio."
                )
            with zf.open(info, mode="r") as member_fp:
                chunk = member_fp.read(MAX_DECOMPRESSED_BYTES + 1)
                if len(chunk) > MAX_DECOMPRESSED_BYTES:
                    raise HistoricalResourceLimitError(
                        "Decompressed ZIP stream exceeded MAX_DECOMPRESSED_BYTES."
                    )
                return chunk.decode("utf-8-sig"), f"{path.name}:{member_name}"
    except (zipfile.BadZipFile, UnicodeDecodeError) as exc:
        raise BhavcopyParseError(f"Malformed ZIP archive '{path.name}': {exc}") from exc


def parse_nse_bhavcopy_file(
    file_path: str | Path,
    *,
    contracts: Sequence[HistoricalOptionContract],
    source_identifier: str | None = None,
    available_at_utc: datetime | None = None,
    include_price_bars: bool = True,
    expected_format: BhavcopyFormat | None = None,
) -> BhavcopyParseResult:
    """Safely parse a bounded `.csv`, `.csv.gz`, or single-CSV `.zip` NSE Bhavcopy file."""
    safe_path = validate_safe_file_path(
        file_path,
        allowed_extensions=frozenset({".csv", ".csv.gz", ".zip"}),
    )
    if not safe_path.exists() or not safe_path.is_file():
        raise BhavcopyParseError(f"Bhavcopy file does not exist: '{file_path}'.")
    file_size = safe_path.stat().st_size
    if file_size > MAX_FILE_BYTES:
        raise HistoricalResourceLimitError(
            f"Bhavcopy file ({file_size} bytes) exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})."
        )
    raw_bytes = safe_path.read_bytes()
    lower = safe_path.name.lower()
    if lower.endswith(".zip"):
        text, effective_name = _read_bounded_zip_csv(raw_bytes, safe_path)
    elif lower.endswith(".csv.gz"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes), mode="rb") as gz:
                decomp = gz.read(MAX_DECOMPRESSED_BYTES + 1)
                if len(decomp) > MAX_DECOMPRESSED_BYTES:
                    raise HistoricalResourceLimitError(
                        "Decompressed .csv.gz exceeded MAX_DECOMPRESSED_BYTES."
                    )
                text = decomp.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise BhavcopyParseError(f"Malformed gzip file '{safe_path.name}': {exc}") from exc
        effective_name = safe_path.name
    else:
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise BhavcopyParseError(f"Invalid UTF-8 CSV '{safe_path.name}': {exc}") from exc
        effective_name = safe_path.name

    return parse_nse_bhavcopy_text(
        text,
        contracts=contracts,
        source_filename=effective_name,
        source_identifier=source_identifier,
        available_at_utc=available_at_utc,
        include_price_bars=include_price_bars,
        expected_format=expected_format,
        raw_sha256_override=hashlib.sha256(raw_bytes).hexdigest(),
    )


def parse_nse_bhavcopy_text(
    csv_text: str,
    *,
    contracts: Sequence[HistoricalOptionContract],
    source_filename: str,
    source_identifier: str | None = None,
    available_at_utc: datetime | None = None,
    include_price_bars: bool = True,
    expected_format: BhavcopyFormat | None = None,
    raw_sha256_override: str | None = None,
) -> BhavcopyParseResult:
    """Parse verified Legacy or UDiFF NSE F&O Bhavcopy CSV text deterministically."""
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise BhavcopyParseError("Bhavcopy CSV content must be a non-empty string.")
    fname = validate_bounded_text(
        source_filename, "source_filename", max_length=MAX_IDENTIFIER_LENGTH * 2
    )
    source_id = validate_bounded_text(
        source_identifier or f"nse_bhavcopy:{fname}",
        "source_identifier",
        max_length=MAX_IDENTIFIER_LENGTH,
    )
    src_sha = raw_sha256_override or hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    avail_override = (
        validate_bounded_utc_timestamp(available_at_utc, "available_at_utc")
        if available_at_utc is not None
        else None
    )

    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise BhavcopyParseError(f"Bhavcopy '{fname}' contains no CSV headers.")
    detected_fmt = detect_bhavcopy_format(reader.fieldnames)
    if expected_format is not None and detected_fmt != expected_format:
        raise BhavcopyParseError(
            f"Expected Bhavcopy format {expected_format.value} but detected {detected_fmt.value}."
        )

    lookup = _build_contract_lookup(contracts)
    quotes_out: list[HistoricalOptionQuote] = []
    bars_out: list[HistoricalPriceBar] = []
    rejected_out: list[BhavcopyRejectedRow] = []
    futures_skipped = 0
    total_rows = 0

    for row_num, raw_row in enumerate(reader, start=2):
        total_rows += 1
        if total_rows > MAX_CSV_ROWS:
            raise HistoricalResourceLimitError(
                f"Bhavcopy '{fname}' row count exceeds MAX_CSV_ROWS ({MAX_CSV_ROWS})."
            )
        # Normalize stripped header lookup safely
        row: dict[str, str] = {
            str(k).strip(): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
            if k is not None
        }
        if detected_fmt == BhavcopyFormat.NSE_FO_LEGACY_CSV:
            # Normalize uppercase keys for legacy case variants
            u_row = {k.upper(): v for k, v in row.items()}
            inst_code = u_row.get("INSTRUMENT", "").upper()
            sym = u_row.get("SYMBOL", "")
            if inst_code in ("FUTIDX", "FUTSTK"):
                futures_skipped += 1
                continue
            if inst_code not in ("OPTIDX", "OPTSTK"):
                rejected_out.append(
                    _make_rejection(
                        source_filename=fname,
                        row_number=row_num,
                        raw_symbol=sym or None,
                        code=HistoricalValidationCode.INSTRUMENT_MISMATCH,
                        reason=f"Unsupported legacy INSTRUMENT '{inst_code}'.",
                    )
                )
                continue
            raw_exp = u_row.get("EXPIRY_DT", "")
            raw_strike = u_row.get("STRIKE_PR", "")
            raw_opt = u_row.get("OPTION_TYP", "").upper()
            raw_open = u_row.get("OPEN", "")
            raw_high = u_row.get("HIGH", "")
            raw_low = u_row.get("LOW", "")
            raw_close = u_row.get("CLOSE", "")
            raw_last = u_row.get("CLOSE", "")
            raw_settle = u_row.get("SETTLE_PR", "")
            raw_vol = u_row.get("CONTRACTS", "")
            raw_oi = u_row.get("OPEN_INT", "")
            raw_trad_dt = u_row.get("TIMESTAMP", "")
            raw_spot = ""
            raw_lot = ""
        else:
            inst_code = row.get("FinInstrmTp", "").upper()
            sym = row.get("TckrSymb", "")
            if inst_code in ("IDF", "STF"):
                futures_skipped += 1
                continue
            if inst_code not in ("IDO", "STO"):
                rejected_out.append(
                    _make_rejection(
                        source_filename=fname,
                        row_number=row_num,
                        raw_symbol=sym or None,
                        code=HistoricalValidationCode.INSTRUMENT_MISMATCH,
                        reason=f"Unsupported UDiFF FinInstrmTp '{inst_code}'.",
                    )
                )
                continue
            raw_exp = row.get("XpryDt", "")
            raw_strike = row.get("StrkPric", "")
            raw_opt = row.get("OptnTp", "").upper()
            raw_open = row.get("OpnPric", "")
            raw_high = row.get("HghPric", "")
            raw_low = row.get("LwPric", "")
            raw_close = row.get("ClsPric", "")
            raw_last = row.get("LastPric", "") or raw_close
            raw_settle = row.get("SttlmPric", "")
            raw_vol = row.get("TtlTradgVol", "")
            raw_oi = row.get("OpnIntrst", "")
            raw_trad_dt = row.get("TradDt", "")
            raw_spot = row.get("UndrlygPric", "")
            raw_lot = row.get("NewBrdLotQty", "")

        try:
            if not sym:
                raise HistoricalValidationError("Missing underlying symbol.")
            if raw_opt not in ("CE", "PE"):
                raise HistoricalValidationError(
                    f"Invalid option type '{raw_opt}'; expected CE or PE."
                )
            opt_type = OptionType.CALL if raw_opt == "CE" else OptionType.PUT
            exp_date = _parse_nse_date(raw_exp, "expiry_date", fmt=detected_fmt)
            trad_date = _parse_nse_date(raw_trad_dt, "trade_date", fmt=detected_fmt)
            strike = validate_bounded_positive_decimal(raw_strike, "strike_price")

            obs_utc = datetime.combine(trad_date, _DEFAULT_CLOSE_IST, tzinfo=_IST).astimezone(UTC)
            eff_avail = avail_override or datetime.combine(
                trad_date, _DEFAULT_AVAILABLE_IST, tzinfo=_IST
            ).astimezone(UTC)
            if eff_avail < obs_utc:
                raise HistoricalValidationError(
                    f"available_at_utc ({eff_avail.isoformat()}) cannot precede close "
                    f"({obs_utc.isoformat()})."
                )

            contract = _resolve_contract_for_row(
                lookup,
                underlying_symbol=sym,
                expiry_date=exp_date,
                option_type=opt_type,
                strike_price=strike,
                obs_utc=obs_utc,
            )
            if raw_lot:
                lot_val = validate_bounded_positive_decimal(raw_lot, "NewBrdLotQty")
                if lot_val != contract.lot_size and lot_val != contract.contract_multiplier:
                    raise HistoricalValidationError(
                        f"UDiFF NewBrdLotQty ({lot_val}) mismatches contract lot_size "
                        f"({contract.lot_size})."
                    )

            settle_px = validate_bounded_non_negative_decimal(raw_settle, "settlement_price")
            last_px = (
                validate_bounded_non_negative_decimal(raw_last, "last_price") if raw_last else None
            )
            vol_val = validate_bounded_non_negative_decimal(raw_vol, "volume") if raw_vol else None
            oi_val = (
                validate_bounded_non_negative_decimal(raw_oi, "open_interest") if raw_oi else None
            )
            spot_val = (
                validate_bounded_positive_decimal(raw_spot, "underlying_spot_price")
                if raw_spot
                else None
            )

            prov = HistoricalDataProvenance(
                source=source_id,
                data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
                dataset_id=f"bhavcopy_{detected_fmt.value.lower()}",
                ingestion_batch_id=f"{fname}#row{row_num}",
                raw_checksum_sha256=src_sha,
                is_adjusted=False,
            )
            # CRITICAL: Never fabricate bid, ask, bid_size, ask_size, or IV!
            quote = HistoricalOptionQuote(
                canonical_instrument_id=contract.canonical_contract_id,
                currency=contract.currency,
                bid=None,
                ask=None,
                bid_size=None,
                ask_size=None,
                last_price=last_px,
                closing_settlement_price=settle_px,
                volume=vol_val,
                open_interest=oi_val,
                observed_implied_volatility=None,
                underlying_spot_price=spot_val,
                underlying_timestamp_utc=obs_utc if spot_val is not None else None,
                quote_timestamp_utc=obs_utc,
                observation_timestamp_utc=obs_utc,
                available_at_utc=eff_avail,
                session_status=TradingSessionStatus.REGULAR,
                quality_status=DataQualityStatus.VALID,
                provenance=prov,
            )
            bar_obj: HistoricalPriceBar | None = None
            if include_price_bars and raw_open and raw_high and raw_low and raw_close:
                o_px = validate_bounded_non_negative_decimal(raw_open, "open")
                h_px = validate_bounded_non_negative_decimal(raw_high, "high")
                l_px = validate_bounded_non_negative_decimal(raw_low, "low")
                c_px = validate_bounded_non_negative_decimal(raw_close, "close")
                if (
                    o_px > Decimal("0")
                    and h_px > Decimal("0")
                    and l_px > Decimal("0")
                    and c_px > Decimal("0")
                ):
                    bar_obj = HistoricalPriceBar(
                        canonical_instrument_id=contract.canonical_contract_id,
                        interval=BarInterval.ONE_DAY,
                        observation_timestamp_utc=obs_utc,
                        available_at_utc=eff_avail,
                        open=o_px,
                        high=h_px,
                        low=l_px,
                        close=c_px,
                        adjusted_close=None,
                        volume=vol_val if vol_val is not None else Decimal("0"),
                        open_interest=oi_val,
                        currency=contract.currency,
                        provenance=prov,
                        quality_status=DataQualityStatus.VALID,
                    )

            quotes_out.append(quote)
            if bar_obj is not None:
                bars_out.append(bar_obj)
        except Exception as exc:
            msg = str(exc)
            if "date" in msg.lower():
                code = HistoricalValidationCode.INVALID_TIMESTAMP
            elif "contract" in msg.lower() or "lot" in msg.lower():
                code = HistoricalValidationCode.INSTRUMENT_MISMATCH
            elif "ohlc" in msg.lower() or "low" in msg.lower() or "high" in msg.lower():
                code = HistoricalValidationCode.INVALID_OHLC_ENVELOPE
            elif "negative" in msg.lower():
                code = HistoricalValidationCode.NEGATIVE_SIZE_OR_VOLUME
            else:
                code = HistoricalValidationCode.INVALID_DECIMAL
            rejected_out.append(
                _make_rejection(
                    source_filename=fname,
                    row_number=row_num,
                    raw_symbol=sym or None,
                    code=code,
                    reason=msg,
                )
            )

    return BhavcopyParseResult(
        bhavcopy_format=detected_fmt,
        source_filename=fname,
        source_sha256=src_sha,
        source_identifier=source_id,
        total_data_rows=total_rows,
        option_quotes=tuple(quotes_out),
        price_bars=tuple(bars_out),
        futures_rows_skipped=futures_skipped,
        rejected_rows=tuple(rejected_out),
    )

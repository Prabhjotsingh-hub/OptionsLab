"""Upstox BOD instrument-master normalization and safe offline dataset ingestion."""

from __future__ import annotations

import gzip
import io
import json
import re
import unicodedata
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from core.enums import OptionType
from core.exceptions import DomainValidationError, MarketDataError, ProviderDataNormalizationError
from core.validators import validate_non_blank_text, validate_strict_date
from market_data.instruments import (
    CanonicalInstrumentRecord,
    InstrumentKind,
    InstrumentStatus,
    UnsupportedInstrumentError,
    _validate_bounded_positive_decimal,
    _validate_clean_identifier,
)
from market_data.normalization import normalize_decimal, normalize_optional_decimal

UPSTOX_INSTRUMENTS_DOCS_URL = "https://upstox.com/developer/api-documentation/instruments/"
UPSTOX_APPENDIX_PATTERN_URL = "https://upstox.com/developer/api-documentation/appendix/"
UPSTOX_EXPIRED_INSTRUMENTS_DOCS_URL = (
    "https://upstox.com/developer/api-documentation/get-expired-option-contracts/"
)
UPSTOX_INSTRUMENTS_VERIFIED_DATE = "2026-12-17"

_IST = ZoneInfo("Asia/Kolkata")
_UNIX_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MIN_VALID_EPOCH_MS = 315_532_800_000  # 1980-01-01T00:00:00Z in ms
_MAX_VALID_EPOCH_MS = 4_102_444_800_000  # 2100-01-01T00:00:00Z in ms

_DEFAULT_MAX_COMPRESSED_BYTES = 64 * 1024 * 1024
_DEFAULT_MAX_DECOMPRESSED_BYTES = 128 * 1024 * 1024
_DEFAULT_MAX_RECORDS = 500_000
_CHUNK_SIZE = 65_536

# Upstox Field Pattern Appendix permits `[\w ]+` (ASCII word chars and internal spaces) for token.
_UPSTOX_KEY_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_ ]+\Z")
_NEGATIVE_NUMERIC_STR_PATTERN = re.compile(r"^-\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?\Z")

# Verified against Upstox Developer API Appendix > Field Pattern (`NSE_EQ`, `NSE_FO`,
# `NCD_FO`, `BSE_EQ`, `BSE_FO`, `BCD_FO`, `MCX_FO`, `NSE_COM`, `NSE_INDEX`,
# `BSE_INDEX`, `MCX_INDEX`). Unsupported/unverified segments remain excluded.
_SEGMENT_EXCHANGE_PREFIX: Mapping[str, str] = {
    "NSE_EQ": "NSE",
    "NSE_FO": "NSE",
    "NSE_INDEX": "NSE",
    "NSE_COM": "NSE",
    "NCD_FO": "NSE",
    "BSE_EQ": "BSE",
    "BSE_FO": "BSE",
    "BSE_INDEX": "BSE",
    "BCD_FO": "BSE",
    "MCX_FO": "MCX",
    "MCX_INDEX": "MCX",
}

_KNOWN_EXCHANGES = frozenset({"NSE", "BSE", "MCX"})

_INSTRUMENT_TYPE_TO_KIND: Mapping[str, InstrumentKind] = {
    "EQ": InstrumentKind.EQUITY,
    "INDEX": InstrumentKind.INDEX,
    "ETF": InstrumentKind.ETF,
    "FUT": InstrumentKind.FUTURE,
    "FUTIDX": InstrumentKind.FUTURE,
    "FUTSTK": InstrumentKind.FUTURE,
    "CE": InstrumentKind.OPTION,
    "PE": InstrumentKind.OPTION,
}

_UNDERLYING_TYPE_MAP: Mapping[str, InstrumentKind] = {
    "INDEX": InstrumentKind.INDEX,
    "EQUITY": InstrumentKind.EQUITY,
    "EQ": InstrumentKind.EQUITY,
    "STOCK": InstrumentKind.EQUITY,
    "STK": InstrumentKind.EQUITY,
    "ETF": InstrumentKind.ETF,
    "FUTURE": InstrumentKind.FUTURE,
    "FUT": InstrumentKind.FUTURE,
}

_SAFE_METADATA_KEYS = (
    "short_name",
    "security_type",
    "minimum_lot",
)


@dataclass(frozen=True, slots=True)
class UpstoxNormalizationBatchResult:
    """Deterministic outcome from parsing and normalizing an Upstox BOD payload batch."""

    records: tuple[CanonicalInstrumentRecord, ...]
    total_raw_rows: int
    skipped_unsupported_count: int


def _clean_optional_str(raw: object, field_name: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ProviderDataNormalizationError(
            f"Upstox '{field_name}' must be a string or None, got {type(raw).__name__}."
        )
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return _validate_clean_identifier(stripped, field_name)
    except DomainValidationError as exc:
        raise ProviderDataNormalizationError(str(exc)) from None


def _clean_required_str(payload: Mapping[str, Any], field_name: str) -> str:
    if field_name not in payload or payload[field_name] is None:
        raise ProviderDataNormalizationError(
            f"Upstox instrument record missing required field '{field_name}'."
        )
    raw = payload[field_name]
    if not isinstance(raw, str):
        raise ProviderDataNormalizationError(
            f"Upstox '{field_name}' must be a non-blank string, got {type(raw).__name__}."
        )
    try:
        return _validate_clean_identifier(raw, field_name)
    except DomainValidationError as exc:
        raise ProviderDataNormalizationError(str(exc)) from None


def _validate_upstox_instrument_key(payload: Mapping[str, Any], segment: str) -> str:
    """Validate strict Upstox `<SEGMENT>|<TOKEN>` key format without silent trimming."""
    if "instrument_key" not in payload or payload["instrument_key"] is None:
        raise ProviderDataNormalizationError(
            "Upstox instrument record missing required field 'instrument_key'."
        )
    raw = payload["instrument_key"]
    if not isinstance(raw, str):
        raise ProviderDataNormalizationError(
            f"Upstox 'instrument_key' must be a string, not {type(raw).__name__}."
        )
    if not raw or raw != raw.strip():
        raise ProviderDataNormalizationError(
            "Upstox 'instrument_key' must be non-empty without leading or trailing whitespace."
        )
    if any(
        (not ch.isprintable()) or ch in "\t\r\n" or unicodedata.category(ch) in {"Cc", "Cf"}
        for ch in raw
    ):
        raise ProviderDataNormalizationError(
            "Upstox 'instrument_key' contains disallowed control or non-printable characters."
        )
    if raw.count("|") != 1:
        raise ProviderDataNormalizationError(
            f"Upstox 'instrument_key' ({raw!r}) must contain exactly one '|' separator."
        )
    prefix, token_part = raw.split("|", 1)
    if not prefix or not token_part or token_part != token_part.strip():
        raise ProviderDataNormalizationError(
            f"Upstox 'instrument_key' ({raw!r}) must have non-empty segment and token parts."
        )
    if prefix != segment:
        raise ProviderDataNormalizationError(
            f"Upstox 'instrument_key' prefix '{prefix}' does not match segment '{segment}'."
        )
    if _UPSTOX_KEY_TOKEN_PATTERN.fullmatch(token_part) is None:
        raise ProviderDataNormalizationError(
            f"Upstox 'instrument_key' token '{token_part}' violates "
            "Upstox Field Pattern Appendix rules."
        )
    return raw


def _parse_upstox_expiry_date(raw_expiry: object, *, required: bool) -> date | None:
    """Parse Upstox BOD expiry (epoch ms in IST or strict ISO YYYY-MM-DD)."""
    if raw_expiry is None or raw_expiry == "":
        if required:
            raise ProviderDataNormalizationError(
                "Upstox derivative record is missing required 'expiry'."
            )
        return None

    if isinstance(raw_expiry, bool):
        raise ProviderDataNormalizationError("Upstox 'expiry' cannot be a boolean.")

    if isinstance(raw_expiry, float):
        raise ProviderDataNormalizationError(
            "Upstox 'expiry' cannot be a binary float; expected ISO YYYY-MM-DD or epoch ms int."
        )

    if isinstance(raw_expiry, int):
        return _epoch_ms_to_ist_date(raw_expiry)

    if isinstance(raw_expiry, str):
        cleaned = validate_non_blank_text(raw_expiry, "expiry")
        if cleaned.isdigit() or (cleaned.startswith("-") and cleaned[1:].isdigit()):
            try:
                epoch_ms = int(cleaned)
            except ValueError:
                raise ProviderDataNormalizationError(
                    "Upstox 'expiry' integer timestamp is invalid."
                ) from None
            return _epoch_ms_to_ist_date(epoch_ms)
        try:
            return validate_strict_date(cleaned, "expiry")
        except DomainValidationError as exc:
            raise ProviderDataNormalizationError(
                f"Invalid Upstox 'expiry' date '{cleaned}': {exc}"
            ) from None

    raise ProviderDataNormalizationError(
        f"Unsupported Upstox 'expiry' type {type(raw_expiry).__name__}."
    )


def _epoch_ms_to_ist_date(epoch_ms: int) -> date:
    if epoch_ms < _MIN_VALID_EPOCH_MS or epoch_ms > _MAX_VALID_EPOCH_MS:
        raise ProviderDataNormalizationError(
            f"Upstox 'expiry' epoch milliseconds out of supported range (1980-2100): {epoch_ms}."
        )
    sec, rem_ms = divmod(epoch_ms, 1000)
    utc_dt = _UNIX_EPOCH_UTC + timedelta(seconds=sec, milliseconds=rem_ms)
    return utc_dt.astimezone(_IST).date()


def _parse_upstox_option_strike(raw_strike: object, *, is_option: bool) -> Decimal | None:
    if raw_strike is None:
        if is_option:
            raise ProviderDataNormalizationError(
                "Upstox OPTION record is missing required 'strike_price'."
            )
        return None
    dec = normalize_decimal(raw_strike, "strike_price", allow_zero=True, allow_negative=False)
    if is_option:
        if dec <= Decimal("0"):
            raise ProviderDataNormalizationError(
                f"Upstox OPTION record must have strictly positive 'strike_price', got {dec}."
            )
        return dec
    if dec != Decimal("0"):
        raise ProviderDataNormalizationError(
            f"Non-option Upstox record cannot carry non-zero strike_price ({dec})."
        )
    return None


def _parse_lot_size(raw_lot: object, *, required: bool) -> Decimal | None:
    if raw_lot is None:
        if required:
            raise ProviderDataNormalizationError(
                "Upstox derivative record is missing required 'lot_size'."
            )
        return None
    dec = normalize_decimal(raw_lot, "lot_size", allow_zero=False, allow_negative=False)
    try:
        dec = _validate_bounded_positive_decimal(dec, "lot_size")
    except DomainValidationError as exc:
        raise ProviderDataNormalizationError(str(exc)) from None
    with localcontext() as ctx:
        ctx.prec = 1020
        ctx.Emax = 999_999
        ctx.Emin = -999_999
        if dec != dec.to_integral_value():
            raise ProviderDataNormalizationError(
                f"Upstox 'lot_size' must be a positive integer count, got {dec}."
            )
    return dec


def _resolve_status(
    payload: Mapping[str, Any],
    *,
    instrument_key: str,
    expiry_date: date | None,
    suspended_keys: frozenset[str],
    reference_date: date | None,
) -> InstrumentStatus:
    """Resolve lifecycle status using strict deterministic precedence:

    1. Suspended (`suspended=True` or key in `suspended_keys`) -> `SUSPENDED`
    2. Inactive (`is_active=False`) -> `INACTIVE`
    3. Explicit non-ACTIVE `status` (`EXPIRED`, `SUSPENDED`, `INACTIVE`, `UNKNOWN`) -> exact value
    4. Demonstrable expiry (`expiry_date < reference_date`) -> `EXPIRED` (overrides stale `ACTIVE`)
    5. Explicit `status="ACTIVE"` when not expired on `reference_date` (or `reference_date` omitted)
       -> `ACTIVE`
    6. Implicit default when `status` omitted:
       - With `expiry_date` present and `reference_date` provided (`expiry_date >= reference_date`)
         -> `ACTIVE`
       - With `expiry_date` present and `reference_date` omitted -> `UNKNOWN` (never fabricates
         `ACTIVE` without knowing the evaluation date)
       - Spot non-expiring instruments (`expiry_date is None`) -> `ACTIVE`
    """
    raw_suspended = payload.get("suspended")
    if raw_suspended is not None and not isinstance(raw_suspended, bool):
        raise ProviderDataNormalizationError("Upstox 'suspended' flag must be a boolean or None.")
    if raw_suspended is True or instrument_key in suspended_keys:
        return InstrumentStatus.SUSPENDED

    raw_active = payload.get("is_active")
    if raw_active is not None and not isinstance(raw_active, bool):
        raise ProviderDataNormalizationError("Upstox 'is_active' flag must be a boolean or None.")
    if raw_active is False:
        return InstrumentStatus.INACTIVE

    explicit_status: InstrumentStatus | None = None
    raw_status = _clean_optional_str(payload.get("status"), "status")
    if raw_status is not None:
        upper_status = raw_status.upper()
        try:
            explicit_status = InstrumentStatus(upper_status)
        except ValueError as exc:
            raise UnsupportedInstrumentError(
                f"Unsupported Upstox instrument status '{raw_status}'."
            ) from exc
        if explicit_status != InstrumentStatus.ACTIVE:
            return explicit_status

    if expiry_date is not None:
        if reference_date is not None:
            if expiry_date < reference_date:
                return InstrumentStatus.EXPIRED
            return InstrumentStatus.ACTIVE
        if explicit_status == InstrumentStatus.ACTIVE:
            return InstrumentStatus.ACTIVE
        return InstrumentStatus.UNKNOWN

    return InstrumentStatus.ACTIVE


def normalize_upstox_instrument_record(
    payload: object,
    *,
    suspended_keys: Iterable[str] = (),
    default_currency: str | None = None,
    reference_date: date | None = None,
) -> CanonicalInstrumentRecord:
    """Normalize a single Upstox BOD JSON instrument record into `CanonicalInstrumentRecord`.

    Verified against official Upstox BOD instrument docs (`2026-12-17`).
    Does NOT silently infer `ExerciseStyle.EUROPEAN`, `multiplier`, or `currency`.
    """
    if not isinstance(payload, Mapping):
        raise ProviderDataNormalizationError(
            f"Upstox instrument record must be a mapping, not {type(payload).__name__}."
        )

    exchange = _clean_required_str(payload, "exchange").upper()
    if exchange not in _KNOWN_EXCHANGES:
        raise UnsupportedInstrumentError(f"Unsupported exchange '{exchange}' in Upstox record.")

    segment = _clean_required_str(payload, "segment").upper()
    expected_exchange = _SEGMENT_EXCHANGE_PREFIX.get(segment)
    if expected_exchange is None:
        raise UnsupportedInstrumentError(f"Unsupported Upstox segment '{segment}'.")
    if expected_exchange != exchange:
        raise ProviderDataNormalizationError(
            f"Conflicting Upstox exchange '{exchange}' and segment '{segment}'."
        )

    instrument_key = _validate_upstox_instrument_key(payload, segment)

    raw_inst_type = _clean_required_str(payload, "instrument_type").upper()
    kind = _INSTRUMENT_TYPE_TO_KIND.get(raw_inst_type)
    if kind is None:
        raise UnsupportedInstrumentError(
            f"Unsupported Upstox instrument_type '{raw_inst_type}' for '{instrument_key}'."
        )

    option_type: OptionType | None = None
    if raw_inst_type == "CE":
        option_type = OptionType.CALL
    elif raw_inst_type == "PE":
        option_type = OptionType.PUT

    if kind == InstrumentKind.OPTION and option_type is None:
        raise ProviderDataNormalizationError(
            f"Upstox OPTION record '{instrument_key}' must map cleanly to CE or PE."
        )

    trading_symbol = _clean_required_str(payload, "trading_symbol")
    display_name = _clean_optional_str(payload.get("name"), "name")
    exchange_token_raw = payload.get("exchange_token")
    if exchange_token_raw is not None:
        if isinstance(exchange_token_raw, bool) or not isinstance(exchange_token_raw, (str, int)):
            raise ProviderDataNormalizationError(
                "Upstox 'exchange_token' must be a string, int, or None."
            )
        if isinstance(exchange_token_raw, int) and exchange_token_raw < 0:
            raise ProviderDataNormalizationError(
                f"Upstox integer 'exchange_token' must be non-negative, got {exchange_token_raw}."
            )
        exchange_token = _clean_optional_str(str(exchange_token_raw), "exchange_token")
        if (
            exchange_token is not None
            and _NEGATIVE_NUMERIC_STR_PATTERN.fullmatch(exchange_token) is not None
            and any(ch in "123456789" for ch in exchange_token)
        ):
            raise ProviderDataNormalizationError(
                f"Upstox 'exchange_token' must be non-negative, got {exchange_token!r}."
            )
    else:
        exchange_token = None

    is_derivative = kind in (InstrumentKind.OPTION, InstrumentKind.FUTURE)
    expiry_date = _parse_upstox_expiry_date(payload.get("expiry"), required=is_derivative)
    raw_strike = payload.get("strike_price") if "strike_price" in payload else payload.get("strike")
    strike_price = _parse_upstox_option_strike(
        raw_strike, is_option=(kind == InstrumentKind.OPTION)
    )

    multiplier = _parse_lot_size(payload.get("lot_size"), required=is_derivative)
    tick_size = normalize_optional_decimal(payload.get("tick_size"), "tick_size")
    if tick_size == Decimal("0"):
        tick_size = None
    freeze_quantity = normalize_optional_decimal(payload.get("freeze_quantity"), "freeze_quantity")
    if freeze_quantity == Decimal("0"):
        freeze_quantity = None

    underlying_key = _clean_optional_str(payload.get("underlying_key"), "underlying_key")
    underlying_symbol = _clean_optional_str(payload.get("underlying_symbol"), "underlying_symbol")
    if is_derivative and underlying_key is None and underlying_symbol is None:
        raise ProviderDataNormalizationError(
            f"Upstox derivative '{instrument_key}' lacks 'underlying_key' and 'underlying_symbol'."
        )

    raw_underlying_type = _clean_optional_str(payload.get("underlying_type"), "underlying_type")
    underlying_kind: InstrumentKind | None = None
    if raw_underlying_type is not None:
        underlying_kind = _UNDERLYING_TYPE_MAP.get(raw_underlying_type.upper())
        if underlying_kind is None:
            raise UnsupportedInstrumentError(
                f"Unsupported Upstox underlying_type '{raw_underlying_type}'."
            )

    raw_weekly = payload.get("weekly")
    if raw_weekly is not None and not isinstance(raw_weekly, bool):
        raise ProviderDataNormalizationError("Upstox 'weekly' must be a boolean or None.")

    raw_currency = _clean_optional_str(payload.get("currency"), "currency")
    resolved_currency = raw_currency if raw_currency is not None else default_currency

    suspended_set = frozenset(suspended_keys)
    ref_date = (
        validate_strict_date(reference_date, "reference_date")
        if reference_date is not None
        else None
    )
    status = _resolve_status(
        payload,
        instrument_key=instrument_key,
        expiry_date=expiry_date,
        suspended_keys=suspended_set,
        reference_date=ref_date,
    )

    metadata: dict[str, str] = {}
    for mkey in _SAFE_METADATA_KEYS:
        mval = payload.get(mkey)
        if mval is not None:
            sval = str(mval).strip()
            if sval:
                metadata[mkey] = sval

    try:
        return CanonicalInstrumentRecord(
            instrument_key=instrument_key,
            exchange=exchange,
            segment=segment,
            exchange_token=exchange_token,
            trading_symbol=trading_symbol,
            display_name=display_name,
            instrument_kind=kind,
            option_type=option_type,
            strike_price=strike_price,
            expiration_date=expiry_date,
            exercise_style=None,
            multiplier=multiplier,
            tick_size=tick_size,
            freeze_quantity=freeze_quantity,
            underlying_key=underlying_key,
            underlying_symbol=underlying_symbol,
            underlying_kind=underlying_kind,
            currency=resolved_currency,
            isin=_clean_optional_str(payload.get("isin"), "isin"),
            security_type=_clean_optional_str(payload.get("security_type"), "security_type"),
            status=status,
            is_weekly=raw_weekly,
            source_provider="upstox",
            metadata=metadata,
        )
    except (ValidationError, DomainValidationError, MarketDataError) as exc:
        raise ProviderDataNormalizationError(
            f"Upstox record '{instrument_key}' failed canonical validation: {exc}"
        ) from None


def normalize_upstox_instruments(
    raw_records: object,
    *,
    suspended_keys: Iterable[str] = (),
    default_currency: str | None = None,
    reference_date: date | None = None,
    on_unsupported: Literal["raise", "skip"] = "raise",
    max_records: int = _DEFAULT_MAX_RECORDS,
) -> UpstoxNormalizationBatchResult:
    """Normalize a sequence of raw Upstox BOD dictionaries into canonical instrument records."""
    if on_unsupported not in ("raise", "skip"):
        raise DomainValidationError("on_unsupported must be 'raise' or 'skip'.")
    if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1:
        raise DomainValidationError("max_records must be a positive integer.")
    if isinstance(raw_records, (str, bytes)) or not isinstance(raw_records, list):
        raise ProviderDataNormalizationError(
            "Upstox BOD instrument dataset must be a JSON array (list of records)."
        )
    if len(raw_records) > max_records:
        raise ProviderDataNormalizationError(
            f"Upstox BOD dataset record count ({len(raw_records)}) exceeds limit ({max_records})."
        )

    suspended_set = frozenset(
        _validate_clean_identifier(k, "suspended_keys item") for k in suspended_keys
    )
    normalized: list[CanonicalInstrumentRecord] = []
    skipped = 0

    for item in raw_records:
        try:
            rec = normalize_upstox_instrument_record(
                item,
                suspended_keys=suspended_set,
                default_currency=default_currency,
                reference_date=reference_date,
            )
        except UnsupportedInstrumentError:
            if on_unsupported == "skip":
                skipped += 1
                continue
            raise
        normalized.append(rec)

    return UpstoxNormalizationBatchResult(
        records=tuple(normalized),
        total_raw_rows=len(raw_records),
        skipped_unsupported_count=skipped,
    )


def load_upstox_instruments_json(
    raw_json: bytes | str,
    *,
    suspended_keys: Iterable[str] = (),
    default_currency: str | None = None,
    reference_date: date | None = None,
    on_unsupported: Literal["raise", "skip"] = "raise",
    max_bytes: int = _DEFAULT_MAX_DECOMPRESSED_BYTES,
    max_records: int = _DEFAULT_MAX_RECORDS,
) -> UpstoxNormalizationBatchResult:
    """Safely decode and normalize an uncompressed Upstox BOD JSON payload."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise DomainValidationError("max_bytes must be a positive integer.")
    if isinstance(raw_json, bytes):
        if len(raw_json) > max_bytes:
            raise ProviderDataNormalizationError(
                f"Upstox JSON payload size ({len(raw_json)}) exceeds limit ({max_bytes})."
            )
        try:
            text = raw_json.decode("utf-8")
        except UnicodeDecodeError:
            raise ProviderDataNormalizationError(
                "Upstox JSON payload is not valid UTF-8."
            ) from None
    elif isinstance(raw_json, str):
        raw_bytes_len = len(raw_json.encode("utf-8", errors="replace"))
        if raw_bytes_len > max_bytes:
            raise ProviderDataNormalizationError(
                f"Upstox JSON text size ({raw_bytes_len}) exceeds limit ({max_bytes})."
            )
        text = raw_json
    else:
        raise ProviderDataNormalizationError(
            f"Upstox JSON payload must be bytes or str, not {type(raw_json).__name__}."
        )

    try:
        decoded = json.loads(text)
    except (json.JSONDecodeError, ValueError, RecursionError):
        raise ProviderDataNormalizationError(
            "Upstox JSON instrument payload is malformed."
        ) from None

    return normalize_upstox_instruments(
        decoded,
        suspended_keys=suspended_keys,
        default_currency=default_currency,
        reference_date=reference_date,
        on_unsupported=on_unsupported,
        max_records=max_records,
    )


def load_upstox_instruments_gzip(
    compressed_data: bytes,
    *,
    suspended_keys: Iterable[str] = (),
    default_currency: str | None = None,
    reference_date: date | None = None,
    on_unsupported: Literal["raise", "skip"] = "raise",
    max_compressed_bytes: int = _DEFAULT_MAX_COMPRESSED_BYTES,
    max_decompressed_bytes: int = _DEFAULT_MAX_DECOMPRESSED_BYTES,
    max_records: int = _DEFAULT_MAX_RECORDS,
) -> UpstoxNormalizationBatchResult:
    """Safely stream-decompress a `.json.gz` Upstox BOD payload with bounded memory caps."""
    if not isinstance(compressed_data, (bytes, bytearray)):
        raise ProviderDataNormalizationError("compressed_data must be bytes.")
    if (
        isinstance(max_compressed_bytes, bool)
        or not isinstance(max_compressed_bytes, int)
        or max_compressed_bytes < 1
    ):
        raise DomainValidationError("max_compressed_bytes must be a positive integer.")
    if (
        isinstance(max_decompressed_bytes, bool)
        or not isinstance(max_decompressed_bytes, int)
        or max_decompressed_bytes < 1
    ):
        raise DomainValidationError("max_decompressed_bytes must be a positive integer.")
    if len(compressed_data) > max_compressed_bytes:
        raise ProviderDataNormalizationError(
            f"Compressed Upstox payload ({len(compressed_data)} bytes) exceeds limit "
            f"({max_compressed_bytes})."
        )
    if not compressed_data:
        raise ProviderDataNormalizationError("Compressed Upstox payload is empty.")

    out = bytearray()
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(compressed_data), mode="rb") as gz:
            while True:
                chunk = gz.read(_CHUNK_SIZE)
                if not chunk:
                    break
                if len(out) + len(chunk) > max_decompressed_bytes:
                    raise ProviderDataNormalizationError(
                        f"Decompressed Upstox payload exceeds safe limit "
                        f"({max_decompressed_bytes} bytes)."
                    )
                out.extend(chunk)
    except (gzip.BadGzipFile, EOFError, zlib.error, OSError):
        raise ProviderDataNormalizationError(
            "Corrupt or truncated gzip stream in Upstox instrument payload."
        ) from None

    return load_upstox_instruments_json(
        bytes(out),
        suspended_keys=suspended_keys,
        default_currency=default_currency,
        reference_date=reference_date,
        on_unsupported=on_unsupported,
        max_bytes=max_decompressed_bytes,
        max_records=max_records,
    )

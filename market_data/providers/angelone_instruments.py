"""Angel One SmartAPI ScripMaster (`OpenAPIScripMaster.json`) normalization."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Any, Literal

from pydantic import ValidationError

from core.enums import OptionType
from core.exceptions import DomainValidationError, MarketDataError, ProviderDataNormalizationError
from core.validators import validate_strict_date
from market_data.instruments import (
    CanonicalInstrumentRecord,
    InstrumentKind,
    InstrumentStatus,
    UnsupportedInstrumentError,
    _validate_clean_identifier,
)
from market_data.normalization import normalize_decimal

ANGELONE_SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)
ANGELONE_INSTRUMENTS_VERIFIED_DATE = "2026-12-18"

_DEFAULT_MAX_JSON_BYTES = 128 * 1024 * 1024
_DEFAULT_MAX_RECORDS = 500_000
_DDMMMYYYY_PATTERN = re.compile(r"^(\d{2})([A-Z]{3})(\d{4})\Z")
_DDMMMYYYY_MONTHS: Mapping[str, int] = {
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
_NUMERIC_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_]+\Z")

# Official Angel One SmartAPI `exch_seg` -> canonical exchange code mapping.
_SEGMENT_EXCHANGE_MAP: Mapping[str, str] = {
    "NSE": "NSE",
    "BSE": "BSE",
    "NFO": "NSE",
    "BFO": "BSE",
    "CDS": "NSE",
    "MCX": "MCX",
    "NCDEX": "NCDEX",
    "NCO": "NSE",
}

_INSTRUMENT_TYPE_TO_KIND: Mapping[str, InstrumentKind] = {
    "": InstrumentKind.EQUITY,
    "EQ": InstrumentKind.EQUITY,
    "AMXIDX": InstrumentKind.INDEX,
    "INDEX": InstrumentKind.INDEX,
    "ETF": InstrumentKind.ETF,
    "OPTIDX": InstrumentKind.OPTION,
    "OPTSTK": InstrumentKind.OPTION,
    "OPTCUR": InstrumentKind.OPTION,
    "OPTFUT": InstrumentKind.OPTION,
    "FUTIDX": InstrumentKind.FUTURE,
    "FUTSTK": InstrumentKind.FUTURE,
    "FUTCUR": InstrumentKind.FUTURE,
    "FUTCOM": InstrumentKind.FUTURE,
    "FUT": InstrumentKind.FUTURE,
}

_DERIVATIVE_UNDERLYING_KIND: Mapping[str, InstrumentKind] = {
    "OPTIDX": InstrumentKind.INDEX,
    "FUTIDX": InstrumentKind.INDEX,
    "OPTSTK": InstrumentKind.EQUITY,
    "FUTSTK": InstrumentKind.EQUITY,
}


@dataclass(frozen=True, slots=True)
class AngelOneNormalizationBatchResult:
    """Deterministic outcome from normalizing Angel One SmartAPI ScripMaster rows."""

    records: tuple[CanonicalInstrumentRecord, ...]
    total_raw_rows: int
    skipped_unsupported_count: int


def _clean_decimal_scale(value: Decimal) -> Decimal:
    """Normalize decimal fractional trailing zeros without emitting scientific notation."""
    with localcontext() as ctx:
        ctx.prec = 60
        normalized = value.normalize(ctx)
        exp = normalized.as_tuple().exponent
        if isinstance(exp, int) and exp > 0:
            return normalized.quantize(Decimal("1"), context=ctx)
        return normalized


def _clean_required_text(payload: Mapping[str, Any], field_name: str) -> str:
    if field_name not in payload or payload[field_name] is None:
        raise ProviderDataNormalizationError(
            f"Angel One instrument record missing required field '{field_name}'."
        )
    raw = payload[field_name]
    if not isinstance(raw, str):
        raise ProviderDataNormalizationError(
            f"Angel One '{field_name}' must be a string, got {type(raw).__name__}."
        )
    try:
        return _validate_clean_identifier(raw, field_name)
    except DomainValidationError as exc:
        raise ProviderDataNormalizationError(str(exc)) from None


def _clean_optional_text(raw: object, field_name: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ProviderDataNormalizationError(
            f"Angel One '{field_name}' must be a string or None, got {type(raw).__name__}."
        )
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return _validate_clean_identifier(stripped, field_name)
    except DomainValidationError as exc:
        raise ProviderDataNormalizationError(str(exc)) from None


def _parse_angelone_expiry(raw_expiry: object, *, required: bool) -> date | None:
    if raw_expiry is None:
        if required:
            raise ProviderDataNormalizationError(
                "Angel One derivative record is missing required 'expiry'."
            )
        return None
    if not isinstance(raw_expiry, str):
        raise ProviderDataNormalizationError(
            f"Angel One 'expiry' must be a string, got {type(raw_expiry).__name__}."
        )
    cleaned = raw_expiry.strip()
    if not cleaned:
        if required:
            raise ProviderDataNormalizationError("Angel One derivative record has empty 'expiry'.")
        return None
    upper_exp = cleaned.upper()
    ddmmm_match = _DDMMMYYYY_PATTERN.fullmatch(upper_exp)
    if ddmmm_match is not None:
        day_str, mon_str, year_str = ddmmm_match.groups()
        month_num = _DDMMMYYYY_MONTHS.get(mon_str)
        if month_num is None:
            raise ProviderDataNormalizationError(
                f"Invalid Angel One DDMMMYYYY expiry month '{cleaned}'."
            )
        try:
            return date(int(year_str), month_num, int(day_str))
        except ValueError as exc:
            raise ProviderDataNormalizationError(
                f"Invalid Angel One DDMMMYYYY expiry '{cleaned}': {exc}"
            ) from None
    try:
        return validate_strict_date(cleaned, "expiry")
    except DomainValidationError as exc:
        raise ProviderDataNormalizationError(
            f"Invalid Angel One 'expiry' date '{cleaned}': {exc}"
        ) from None


def _parse_angelone_lot_size(raw_lot: object, *, required: bool) -> Decimal | None:
    if raw_lot is None or raw_lot == "":
        if required:
            raise ProviderDataNormalizationError(
                "Angel One derivative record is missing required positive 'lotsize'."
            )
        return None
    dec = normalize_decimal(raw_lot, "lotsize", allow_zero=False, allow_negative=False)
    if dec != dec.to_integral_value():
        raise ProviderDataNormalizationError(
            f"Angel One 'lotsize' must be an exact positive integer, got {dec}."
        )
    return _clean_decimal_scale(dec)


def _parse_angelone_strike(
    raw_strike: object,
    *,
    is_option: bool,
    strike_divisor: Decimal,
) -> Decimal | None:
    if raw_strike is None or raw_strike == "":
        if is_option:
            raise ProviderDataNormalizationError(
                "Angel One OPTION record is missing required 'strike'."
            )
        return None
    dec = normalize_decimal(raw_strike, "strike", allow_zero=True, allow_negative=True)
    if not is_option:
        return None
    if dec <= Decimal("0"):
        raise ProviderDataNormalizationError(
            f"Angel One OPTION record must have strictly positive 'strike', got {dec}."
        )
    with localcontext() as ctx:
        ctx.prec = 60
        scaled = dec / strike_divisor
    return _clean_decimal_scale(scaled)


def _parse_angelone_tick_size(
    raw_tick: object,
    *,
    tick_size_divisor: Decimal,
) -> Decimal | None:
    if raw_tick is None or raw_tick == "":
        return None
    dec = normalize_decimal(raw_tick, "tick_size", allow_zero=True, allow_negative=True)
    if dec <= Decimal("0"):
        return None
    with localcontext() as ctx:
        ctx.prec = 60
        scaled = dec / tick_size_divisor
    return _clean_decimal_scale(scaled)


def _resolve_status(
    payload: Mapping[str, Any],
    *,
    instrument_key: str,
    expiry_date: date | None,
    suspended_keys: frozenset[str],
    reference_date: date | None,
) -> InstrumentStatus:
    raw_suspended = payload.get("suspended")
    if raw_suspended is not None and not isinstance(raw_suspended, bool):
        raise ProviderDataNormalizationError(
            "Angel One 'suspended' flag must be a boolean or None."
        )
    if raw_suspended is True or instrument_key in suspended_keys:
        return InstrumentStatus.SUSPENDED

    raw_active = payload.get("is_active")
    if raw_active is not None and not isinstance(raw_active, bool):
        raise ProviderDataNormalizationError(
            "Angel One 'is_active' flag must be a boolean or None."
        )
    if raw_active is False:
        return InstrumentStatus.INACTIVE

    explicit_status: InstrumentStatus | None = None
    raw_status = _clean_optional_text(payload.get("status"), "status")
    if raw_status is not None:
        try:
            explicit_status = InstrumentStatus(raw_status.upper())
        except ValueError as exc:
            raise UnsupportedInstrumentError(
                f"Unsupported Angel One instrument status '{raw_status}'."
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


def normalize_angelone_instrument_record(
    payload: object,
    *,
    suspended_keys: Iterable[str] = (),
    default_currency: str | None = None,
    reference_date: date | None = None,
    strike_divisor: Decimal = Decimal("100"),
    tick_size_divisor: Decimal = Decimal("100"),
) -> CanonicalInstrumentRecord:
    """Normalize a single Angel One ScripMaster entry into `CanonicalInstrumentRecord`."""
    if not isinstance(payload, Mapping):
        raise ProviderDataNormalizationError(
            f"Angel One instrument record must be a mapping, not {type(payload).__name__}."
        )

    strike_div = _validate_positive_divisor(strike_divisor, "strike_divisor")
    tick_div = _validate_positive_divisor(tick_size_divisor, "tick_size_divisor")
    exch_seg = _clean_required_text(payload, "exch_seg").upper()
    exchange = _SEGMENT_EXCHANGE_MAP.get(exch_seg)
    if exchange is None:
        raise UnsupportedInstrumentError(f"Unsupported Angel One exch_seg '{exch_seg}'.")

    token = _clean_required_text(payload, "token")
    if _NUMERIC_TOKEN_PATTERN.fullmatch(token) is None:
        raise ProviderDataNormalizationError(
            f"Angel One 'token' ({token!r}) contains unsupported characters."
        )
    instrument_key = f"{exch_seg}|{token}"

    raw_inst_type = payload.get("instrumenttype")
    if raw_inst_type is None:
        inst_type = ""
    elif isinstance(raw_inst_type, str):
        inst_type = raw_inst_type.strip().upper()
    else:
        raise ProviderDataNormalizationError(
            f"Angel One 'instrumenttype' must be a string, got {type(raw_inst_type).__name__}."
        )
    kind = _INSTRUMENT_TYPE_TO_KIND.get(inst_type)
    if kind is None:
        raise UnsupportedInstrumentError(
            f"Unsupported Angel One instrumenttype '{inst_type}' for '{instrument_key}'."
        )

    trading_symbol = _clean_required_text(payload, "symbol")
    name_clean = _clean_optional_text(payload.get("name"), "name")

    option_type: OptionType | None = None
    if kind == InstrumentKind.OPTION:
        upper_sym = trading_symbol.upper()
        if upper_sym.endswith("CE"):
            option_type = OptionType.CALL
        elif upper_sym.endswith("PE"):
            option_type = OptionType.PUT
        else:
            raise ProviderDataNormalizationError(
                f"Angel One OPTION symbol '{trading_symbol}' must end with CE or PE."
            )

    is_derivative = kind in (InstrumentKind.OPTION, InstrumentKind.FUTURE)
    expiry_date = _parse_angelone_expiry(payload.get("expiry"), required=is_derivative)
    strike_price = _parse_angelone_strike(
        payload.get("strike"),
        is_option=(kind == InstrumentKind.OPTION),
        strike_divisor=strike_div,
    )
    multiplier = _parse_angelone_lot_size(payload.get("lotsize"), required=is_derivative)
    tick_size = _parse_angelone_tick_size(
        payload.get("tick_size"),
        tick_size_divisor=tick_div,
    )

    underlying_symbol = name_clean if is_derivative else None
    if is_derivative and underlying_symbol is None:
        raise ProviderDataNormalizationError(
            f"Angel One derivative '{instrument_key}' is missing 'name' underlying identifier."
        )
    underlying_kind = _DERIVATIVE_UNDERLYING_KIND.get(inst_type) if is_derivative else None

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
    if name_clean is not None:
        metadata["short_name"] = name_clean
    if inst_type:
        metadata["angelone_instrumenttype"] = inst_type

    try:
        return CanonicalInstrumentRecord(
            source_provider="angelone",
            instrument_key=instrument_key,
            exchange=exchange,
            segment=exch_seg,
            trading_symbol=trading_symbol,
            display_name=name_clean or trading_symbol,
            exchange_token=token,
            instrument_kind=kind,
            underlying_key=None,
            underlying_symbol=underlying_symbol,
            underlying_kind=underlying_kind,
            option_type=option_type,
            exercise_style=None,
            strike_price=strike_price,
            expiration_date=expiry_date,
            multiplier=multiplier,
            tick_size=tick_size,
            freeze_quantity=None,
            currency=default_currency,
            isin=None,
            security_type=None,
            is_weekly=None,
            status=status,
            metadata=metadata,
        )
    except (ValidationError, DomainValidationError, MarketDataError) as exc:
        raise ProviderDataNormalizationError(
            f"Failed to construct CanonicalInstrumentRecord for Angel One '{instrument_key}': {exc}"
        ) from exc


def normalize_angelone_instruments(
    rows: Iterable[object],
    *,
    suspended_keys: Iterable[str] = (),
    default_currency: str | None = None,
    reference_date: date | None = None,
    strike_divisor: Decimal = Decimal("100"),
    tick_size_divisor: Decimal = Decimal("100"),
    on_unsupported: Literal["raise", "skip"] = "raise",
    max_records: int = _DEFAULT_MAX_RECORDS,
) -> AngelOneNormalizationBatchResult:
    """Normalize a sequence of raw Angel One ScripMaster entries."""
    if on_unsupported not in ("raise", "skip"):
        raise DomainValidationError("on_unsupported must be 'raise' or 'skip'.")
    if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1:
        raise DomainValidationError("max_records must be a positive integer.")

    suspended_set = frozenset(suspended_keys)
    records: list[CanonicalInstrumentRecord] = []
    total_raw = 0
    skipped = 0

    for row in rows:
        total_raw += 1
        if total_raw > max_records:
            raise ProviderDataNormalizationError(
                f"Angel One ScripMaster count exceeds safe max_records limit ({max_records})."
            )
        try:
            rec = normalize_angelone_instrument_record(
                row,
                suspended_keys=suspended_set,
                default_currency=default_currency,
                reference_date=reference_date,
                strike_divisor=strike_divisor,
                tick_size_divisor=tick_size_divisor,
            )
        except UnsupportedInstrumentError:
            if on_unsupported == "skip":
                skipped += 1
                continue
            raise
        records.append(rec)

    return AngelOneNormalizationBatchResult(
        records=tuple(records),
        total_raw_rows=total_raw,
        skipped_unsupported_count=skipped,
    )


def load_angelone_instruments_json(
    raw_bytes: bytes,
    *,
    suspended_keys: Iterable[str] = (),
    default_currency: str | None = None,
    reference_date: date | None = None,
    strike_divisor: Decimal = Decimal("100"),
    tick_size_divisor: Decimal = Decimal("100"),
    on_unsupported: Literal["raise", "skip"] = "raise",
    max_bytes: int = _DEFAULT_MAX_JSON_BYTES,
    max_records: int = _DEFAULT_MAX_RECORDS,
) -> AngelOneNormalizationBatchResult:
    """Parse bounded raw UTF-8 Angel One `OpenAPIScripMaster.json` bytes safely."""
    if not isinstance(raw_bytes, bytes):
        raise ProviderDataNormalizationError("raw_bytes must be bytes.")
    if not raw_bytes:
        raise ProviderDataNormalizationError("Angel One ScripMaster payload is empty.")
    if len(raw_bytes) > max_bytes:
        raise ProviderDataNormalizationError(
            f"Angel One JSON size ({len(raw_bytes)}) exceeds max_bytes limit ({max_bytes})."
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProviderDataNormalizationError(
            f"Angel One ScripMaster payload is not valid UTF-8: {exc}"
        ) from None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ProviderDataNormalizationError(
            f"Angel One ScripMaster JSON is malformed: {exc}"
        ) from None
    if not isinstance(parsed, list):
        raise ProviderDataNormalizationError(
            "Angel One ScripMaster payload must decode to a JSON array, "
            f"got {type(parsed).__name__}."
        )
    return normalize_angelone_instruments(
        parsed,
        suspended_keys=suspended_keys,
        default_currency=default_currency,
        reference_date=reference_date,
        strike_divisor=strike_divisor,
        tick_size_divisor=tick_size_divisor,
        on_unsupported=on_unsupported,
        max_records=max_records,
    )


def _validate_positive_divisor(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise DomainValidationError(f"{name} must be a positive finite Decimal.")
    return normalize_decimal(value, name, allow_zero=False, allow_negative=False)

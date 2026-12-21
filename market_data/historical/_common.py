"""Internal shared validation helpers and resource bounds for historical market data."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, Overflow, localcontext
from types import MappingProxyType

from core.validators import (
    coerce_strict_decimal,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_positive_decimal,
    validate_utc_timestamp,
)
from market_data.historical.exceptions import (
    HistoricalDataError,
    HistoricalResourceLimitError,
    HistoricalValidationError,
)

MAX_IDENTIFIER_LENGTH: int = 128
MAX_TEXT_LENGTH: int = 512
MAX_DECIMAL_SIGNIFICAND_DIGITS: int = 1_000
MAX_DECIMAL_ABS_EXPONENT: int = 999_999
MAX_BATCH_OBSERVATIONS: int = 50_000
MAX_CALENDAR_DAYS: int = 15_000
MAX_CALENDAR_OVERRIDES: int = 5_000
MAX_EXPIRY_RULES: int = 250
MAX_STRIKE_LADDER_SIZE: int = 1_000
MAX_CHAIN_QUOTES_PER_SNAPSHOT: int = 5_000
MAX_VERSION_CHAIN_LENGTH: int = 1_000

MIN_HISTORICAL_UTC: datetime = datetime(1970, 1, 1, tzinfo=UTC)
MAX_HISTORICAL_UTC: datetime = datetime(2100, 1, 1, tzinfo=UTC)

_SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}\Z")


@contextmanager
def isolated_historical_decimal_context() -> Iterator[None]:
    """Run historical Decimal checks in an isolated context immune to caller settings."""
    with localcontext() as ctx:
        ctx.prec = MAX_DECIMAL_SIGNIFICAND_DIGITS + 20
        ctx.rounding = ROUND_HALF_EVEN
        ctx.Emin = -MAX_DECIMAL_ABS_EXPONENT
        ctx.Emax = MAX_DECIMAL_ABS_EXPONENT
        ctx.traps[InvalidOperation] = True
        ctx.traps[Overflow] = True
        yield


def _check_decimal_bounds(dec: Decimal, field_name: str) -> Decimal:
    tup = dec.as_tuple()
    if len(tup.digits) > MAX_DECIMAL_SIGNIFICAND_DIGITS:
        raise HistoricalResourceLimitError(
            f"{field_name} exceeds MAX_DECIMAL_SIGNIFICAND_DIGITS "
            f"({MAX_DECIMAL_SIGNIFICAND_DIGITS})."
        )
    exp = tup.exponent
    if not isinstance(exp, int) or abs(exp + len(tup.digits) - 1) > MAX_DECIMAL_ABS_EXPONENT:
        raise HistoricalResourceLimitError(
            f"{field_name} exponent exceeds supported numeric magnitude bounds."
        )
    return dec


def validate_strict_bool(value: object, field_name: str) -> bool:
    """Validate a strict boolean without accepting integers or strings."""
    if not isinstance(value, bool):
        raise HistoricalValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def validate_strict_int(
    value: object,
    field_name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate an integer while rejecting booleans and enforcing optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise HistoricalValidationError(f"{field_name} must be an int, not {type(value).__name__}.")
    if minimum is not None and value < minimum:
        raise HistoricalValidationError(f"{field_name} must be >= {minimum}; received {value}.")
    if maximum is not None and value > maximum:
        raise HistoricalResourceLimitError(f"{field_name} must be <= {maximum}; received {value}.")
    return value


def validate_bounded_text(
    value: object,
    field_name: str,
    *,
    max_length: int = MAX_TEXT_LENGTH,
    uppercase: bool = False,
) -> str:
    """Validate printable non-blank text without control characters within size bounds."""
    cleaned = validate_non_blank_text(value, field_name)
    if len(cleaned) > max_length:
        raise HistoricalResourceLimitError(f"{field_name} exceeds maximum length ({max_length}).")
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in cleaned):
        raise HistoricalValidationError(
            f"{field_name} contains disallowed Unicode control characters."
        )
    return cleaned.upper() if uppercase else cleaned


def validate_optional_bounded_text(
    value: object,
    field_name: str,
    *,
    max_length: int = MAX_TEXT_LENGTH,
    uppercase: bool = False,
) -> str | None:
    """Validate optional bounded text or return None."""
    if value is None:
        return None
    return validate_bounded_text(value, field_name, max_length=max_length, uppercase=uppercase)


def validate_bounded_positive_decimal(value: object, field_name: str) -> Decimal:
    """Validate strictly positive Decimal within significance and magnitude limits."""
    try:
        dec = validate_positive_decimal(value, field_name)
    except HistoricalDataError:
        raise
    except Exception as exc:
        raise HistoricalValidationError(str(exc)) from exc
    return _check_decimal_bounds(dec, field_name)


def validate_bounded_non_negative_decimal(value: object, field_name: str) -> Decimal:
    """Validate non-negative Decimal within significance and magnitude limits."""
    try:
        dec = validate_non_negative_decimal(value, field_name)
    except HistoricalDataError:
        raise
    except Exception as exc:
        raise HistoricalValidationError(str(exc)) from exc
    return _check_decimal_bounds(dec, field_name)


def validate_optional_bounded_positive_decimal(value: object, field_name: str) -> Decimal | None:
    """Validate optional strictly positive bounded Decimal."""
    if value is None:
        return None
    return validate_bounded_positive_decimal(value, field_name)


def validate_optional_bounded_non_negative_decimal(
    value: object, field_name: str
) -> Decimal | None:
    """Validate optional non-negative bounded Decimal."""
    if value is None:
        return None
    return validate_bounded_non_negative_decimal(value, field_name)


def validate_bounded_strict_decimal(value: object, field_name: str) -> Decimal:
    """Validate any finite signed Decimal within significance and magnitude bounds."""
    try:
        dec = coerce_strict_decimal(value, field_name)
    except Exception as exc:
        raise HistoricalValidationError(str(exc)) from exc
    return _check_decimal_bounds(dec, field_name)


def validate_bounded_utc_timestamp(value: object, field_name: str) -> datetime:
    """Validate timezone-aware UTC datetime within historical domain limits."""
    try:
        ts = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise HistoricalValidationError(str(exc)) from exc
    if ts < MIN_HISTORICAL_UTC or ts > MAX_HISTORICAL_UTC:
        raise HistoricalResourceLimitError(
            f"{field_name} ({ts.isoformat()}) lies outside supported historical range "
            f"[{MIN_HISTORICAL_UTC.isoformat()}, {MAX_HISTORICAL_UTC.isoformat()}]."
        )
    return ts


def validate_sequence_input(
    value: object,
    field_name: str,
    *,
    max_items: int,
    min_items: int = 0,
) -> tuple[object, ...]:
    """Validate sequence excluding strings/bytes within strict collection size bounds."""
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise HistoricalValidationError(f"{field_name} must be a non-string sequence.")
    if len(value) > max_items:
        raise HistoricalResourceLimitError(
            f"{field_name} length ({len(value)}) exceeds limit ({max_items})."
        )
    if len(value) < min_items:
        raise HistoricalValidationError(
            f"{field_name} requires at least {min_items} item(s); received {len(value)}."
        )
    return tuple(value)


def validate_sha256_hex(value: object, field_name: str = "raw_checksum_sha256") -> str | None:
    """Validate an optional lowercase/uppercase 64-character SHA-256 hex digest."""
    if value is None:
        return None
    cleaned = validate_bounded_text(value, field_name, max_length=64).lower()
    if not _SHA256_HEX_PATTERN.match(cleaned):
        raise HistoricalValidationError(
            f"{field_name} must be a valid 64-character hexadecimal SHA-256 digest."
        )
    return cleaned


def freeze_metadata_after(value: Mapping[str, str]) -> Mapping[str, str]:
    """Return deeply immutable MappingProxyType copy of validated metadata."""
    return MappingProxyType(dict(value))

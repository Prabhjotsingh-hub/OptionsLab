"""Shared deterministic domain validation helpers.

Centralizes identifier normalization, ISO 4217 currency validation, strict Decimal
coercion, immutable metadata wrapping, and date/UTC timestamp validation to prevent
duplicated business logic across domain models.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from types import MappingProxyType

from core.exceptions import DomainValidationError

CALCULATION_DECIMAL_PRECISION: int = 28


@contextmanager
def calculation_decimal_context() -> Iterator[None]:
    """Execute Decimal arithmetic inside an isolated local context with fixed precision.

    Prevents external changes to `decimal.getcontext().prec` from altering domain or
    payoff calculations, and never mutates the caller's thread-local Decimal context.
    """
    with localcontext() as ctx:
        ctx.prec = CALCULATION_DECIMAL_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        yield


_SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9._/\-]{0,31}$")
_CURRENCY_PATTERN = re.compile(r"^[A-Z]{3}$")
_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

RECOGNIZED_ISO_CURRENCIES: frozenset[str] = frozenset(
    {
        "AED",
        "AUD",
        "BRL",
        "CAD",
        "CHF",
        "CLP",
        "CNH",
        "CNY",
        "COP",
        "CZK",
        "DKK",
        "EUR",
        "GBP",
        "HKD",
        "HUF",
        "IDR",
        "ILS",
        "INR",
        "JPY",
        "KRW",
        "MXN",
        "MYR",
        "NOK",
        "NZD",
        "PEN",
        "PHP",
        "PLN",
        "RON",
        "SAR",
        "SEK",
        "SGD",
        "THB",
        "TRY",
        "TWD",
        "USD",
        "ZAR",
    }
)


def validate_non_blank_text(value: object, field_name: str) -> str:
    """Validate that an input is a non-blank printable string without control characters."""
    if not isinstance(value, str):
        raise DomainValidationError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise DomainValidationError(f"{field_name} must not be empty or blank.")
    if any(not ch.isprintable() for ch in cleaned):
        raise DomainValidationError(
            f"{field_name} must not contain control or non-printable characters."
        )
    return cleaned


def normalize_trading_symbol(value: object, field_name: str = "symbol") -> str:
    """Normalize a trading symbol to uppercase and validate its character set."""
    cleaned = validate_non_blank_text(value, field_name).upper()
    if not _SYMBOL_PATTERN.match(cleaned):
        raise DomainValidationError(
            f"{field_name} '{cleaned}' contains invalid characters or length; "
            "expected 1-32 alphanumeric characters or '.', '_', '/', '-'."
        )
    return cleaned


def validate_currency_code(value: object, field_name: str = "currency") -> str:
    """Validate and normalize an ISO 4217 3-letter currency code."""
    cleaned = validate_non_blank_text(value, field_name).upper()
    if not _CURRENCY_PATTERN.match(cleaned):
        raise DomainValidationError(
            f"{field_name} '{cleaned}' must be a 3-letter uppercase ISO 4217 currency code."
        )
    if cleaned not in RECOGNIZED_ISO_CURRENCIES:
        raise DomainValidationError(
            f"{field_name} '{cleaned}' is not a recognized ISO 4217 currency code."
        )
    return cleaned


def coerce_strict_decimal(value: object, field_name: str) -> Decimal:
    """Coerce an input to a finite Decimal while rejecting binary floats and booleans."""
    if isinstance(value, bool):
        raise DomainValidationError(
            f"{field_name} must be a numeric Decimal, int, or str, not bool."
        )
    if isinstance(value, float):
        raise DomainValidationError(
            f"{field_name} must be provided as Decimal, int, or str; "
            "raw float inputs are disallowed to preserve exact monetary precision."
        )
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise DomainValidationError(f"{field_name} must not be an empty numeric string.")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise DomainValidationError(
                f"{field_name} '{value}' is not a valid Decimal number."
            ) from exc
    else:
        raise DomainValidationError(f"{field_name} must be a Decimal, int, or numeric string.")

    if not dec.is_finite():
        raise DomainValidationError(
            f"{field_name} must be a finite Decimal value (NaN/Infinity disallowed)."
        )
    if dec == Decimal("0") and dec.is_signed():
        dec = dec.copy_abs()
    return dec


def validate_positive_decimal(value: object, field_name: str) -> Decimal:
    """Validate that a Decimal value is finite and strictly greater than zero (> 0)."""
    dec = coerce_strict_decimal(value, field_name)
    if dec <= Decimal("0"):
        raise DomainValidationError(
            f"{field_name} must be strictly positive (> 0); received {dec}."
        )
    return dec


def validate_non_negative_decimal(value: object, field_name: str) -> Decimal:
    """Validate that a Decimal value is finite and non-negative (>= 0)."""
    dec = coerce_strict_decimal(value, field_name)
    if dec < Decimal("0"):
        raise DomainValidationError(f"{field_name} cannot be negative (< 0); received {dec}.")
    return dec


def validate_optional_non_negative_decimal(
    value: object,
    field_name: str,
) -> Decimal | None:
    """Validate an optional Decimal value as finite and non-negative when present."""
    if value is None:
        return None
    return validate_non_negative_decimal(value, field_name)


def validate_strict_date(value: object, field_name: str) -> date:
    """Validate a date-only field, rejecting datetime objects to prevent silent truncation."""
    if isinstance(value, datetime):
        raise DomainValidationError(
            f"{field_name} must be a date-only value, not a datetime; "
            "implicit truncation of timestamps to expiration dates is disallowed."
        )
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not _ISO_DATE_PATTERN.match(cleaned):
            raise DomainValidationError(
                f"{field_name} string must be in strict YYYY-MM-DD date format without timestamp."
            )
        try:
            return date.fromisoformat(cleaned)
        except ValueError as exc:
            raise DomainValidationError(
                f"{field_name} '{value}' is not a valid calendar date."
            ) from exc
    raise DomainValidationError(
        f"{field_name} must be a datetime.date instance or YYYY-MM-DD date string."
    )


def validate_utc_timestamp(value: object, field_name: str) -> datetime:
    """Validate that a timestamp is a timezone-aware datetime and normalize it to UTC."""
    if isinstance(value, date) and not isinstance(value, datetime):
        raise DomainValidationError(
            f"{field_name} must be a timezone-aware datetime, not a date-only value."
        )
    if isinstance(value, str):
        cleaned = value.strip()
        if _ISO_DATE_PATTERN.match(cleaned):
            raise DomainValidationError(
                f"{field_name} must include a time and timezone offset, not a date-only string."
            )
        try:
            parsed = datetime.fromisoformat(cleaned)
        except ValueError as exc:
            raise DomainValidationError(
                f"{field_name} '{value}' is not a valid ISO-8601 datetime."
            ) from exc
        dt = parsed
    elif isinstance(value, datetime):
        dt = value
    else:
        raise DomainValidationError(f"{field_name} must be a timezone-aware datetime.")

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise DomainValidationError(
            f"{field_name} must be timezone-aware (naive datetimes are disallowed)."
        )
    return dt.astimezone(UTC)


def validate_string_metadata(
    value: object,
    field_name: str = "metadata",
) -> Mapping[str, str]:
    """Validate an optional metadata mapping and return an immutable MappingProxyType view."""
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise DomainValidationError(
            f"{field_name} must be a mapping of string keys to string values."
        )
    validated: dict[str, str] = {}
    for raw_key, raw_val in value.items():
        key = validate_non_blank_text(raw_key, f"{field_name} key")
        if not isinstance(raw_val, str):
            raise DomainValidationError(f"{field_name} value for key '{key}' must be a string.")
        validated[key] = raw_val.strip()
    return MappingProxyType(validated)

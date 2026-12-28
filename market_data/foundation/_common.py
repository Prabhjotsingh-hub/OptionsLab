"""Shared deterministic helpers, Decimal bounds, and validators for market_data.foundation."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Any

from core.exceptions import DomainValidationError
from core.validators import validate_currency_code, validate_strict_date
from market_data.foundation.exceptions import FoundationValidationError
from market_data.historical._common import (
    MAX_DECIMAL_ABS_EXPONENT,
    MAX_DECIMAL_SIGNIFICAND_DIGITS,
    MAX_IDENTIFIER_LENGTH,
    MAX_TEXT_LENGTH,
    isolated_historical_decimal_context,
    validate_bounded_non_negative_decimal,
    validate_bounded_positive_decimal,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_non_negative_decimal,
    validate_optional_bounded_positive_decimal,
    validate_optional_bounded_text,
    validate_safe_file_path,
    validate_sequence_input,
    validate_sha256_hex,
    validate_strict_bool,
    validate_strict_int,
)
from market_data.historical.exceptions import HistoricalDataError
from market_data.historical.serialization import canonical_json_dumps
from market_data.instruments import InstrumentRegistry
from market_data.providers.upstox_instruments import load_upstox_instruments_json

__all__ = [
    "FOUNDATION_SCHEMA_VERSION",
    "MAX_IDENTIFIER_LENGTH",
    "MAX_TEXT_LENGTH",
    "RegistryType",
    "coerce_decimal_field",
    "coerce_nonneg_decimal_field",
    "coerce_opt_nonneg_decimal_field",
    "coerce_opt_pos_decimal_field",
    "coerce_pos_decimal_field",
    "compute_bytes_sha256",
    "compute_foundation_sha256",
    "freeze_str_map",
    "isolated_historical_decimal_context",
    "load_upstox_instruments_json",
    "validate_bounded_text",
    "validate_bounded_utc_timestamp",
    "validate_currency",
    "validate_dataset_version",
    "validate_enum_member",
    "validate_opt_bounded_text",
    "validate_safe_file_path",
    "validate_seq",
    "validate_sha256_required",
    "validate_strict_bool",
    "validate_strict_date_field",
    "validate_strict_int",
]

RegistryType = InstrumentRegistry
FOUNDATION_SCHEMA_VERSION: str = "1.0.0"
_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_ZERO = Decimal("0")


def validate_enum_member[EnumT: Enum](
    value: object,
    enum_cls: type[EnumT],
    field_name: str,
) -> EnumT:
    """Validate strict enum membership from Enum instance or uppercase string."""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            cleaned = validate_bounded_text(
                value, field_name, max_length=MAX_IDENTIFIER_LENGTH, uppercase=True
            )
            return enum_cls(cleaned)
        except (ValueError, HistoricalDataError, DomainValidationError) as exc:
            raise FoundationValidationError(
                f"Unsupported {enum_cls.__name__} value for '{field_name}': '{value}'."
            ) from exc
    raise FoundationValidationError(f"{field_name} must be a {enum_cls.__name__} enum or string.")


def validate_dataset_version(value: object, field_name: str = "dataset_version") -> str:
    """Validate immutable dataset version string (e.g. '2025.03.28-v1')."""
    try:
        cleaned = validate_bounded_text(value, field_name, max_length=64)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc
    if _VERSION_PATTERN.fullmatch(cleaned) is None:
        raise FoundationValidationError(
            f"{field_name} '{cleaned}' must match [A-Za-z0-9][A-Za-z0-9._-]{{0,63}}."
        )
    return cleaned


def validate_sha256_required(value: object, field_name: str) -> str:
    """Validate non-empty lowercase 64-char SHA-256 hex digest."""
    try:
        res = validate_sha256_hex(value, field_name)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc
    if res is None:
        raise FoundationValidationError(f"{field_name} is required.")
    return res


def validate_opt_bounded_text(
    value: object,
    field_name: str,
    *,
    max_length: int = MAX_TEXT_LENGTH,
) -> str | None:
    """Validate optional bounded text."""
    try:
        return validate_optional_bounded_text(value, field_name, max_length=max_length)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc


def validate_currency(value: object, field_name: str = "currency") -> str:
    """Validate strict ISO currency code."""
    try:
        return validate_currency_code(value, field_name)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc


def validate_strict_date_field(value: object, field_name: str) -> date:
    """Validate calendar date without datetime coercion."""
    try:
        return validate_strict_date(value, field_name)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc


def validate_seq(
    value: object,
    field_name: str,
    *,
    max_items: int = 50_000,
    min_items: int = 0,
) -> tuple[object, ...]:
    """Validate bounded sequence input safely without accepting strings/mappings."""
    try:
        return validate_sequence_input(value, field_name, max_items=max_items, min_items=min_items)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc


def coerce_pos_decimal_field(value: object, field_name: str) -> Decimal:
    """Coerce strictly positive Decimal (rejecting float/bool/NaN/Inf)."""
    try:
        return validate_bounded_positive_decimal(value, field_name)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc


def coerce_nonneg_decimal_field(value: object, field_name: str) -> Decimal:
    """Coerce non-negative Decimal (rejecting float/bool/NaN/Inf)."""
    try:
        return validate_bounded_non_negative_decimal(value, field_name)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc


def coerce_opt_pos_decimal_field(value: object, field_name: str) -> Decimal | None:
    """Coerce optional strictly positive Decimal."""
    try:
        return validate_optional_bounded_positive_decimal(value, field_name)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc


def coerce_opt_nonneg_decimal_field(value: object, field_name: str) -> Decimal | None:
    """Coerce optional non-negative Decimal."""
    try:
        return validate_optional_bounded_non_negative_decimal(value, field_name)
    except (HistoricalDataError, DomainValidationError) as exc:
        raise FoundationValidationError(str(exc)) from exc


def coerce_decimal_field(value: object, field_name: str) -> Decimal:
    """Coerce signed finite Decimal without float tolerance or unbounded scale."""
    if isinstance(value, (bool, float)):
        raise FoundationValidationError(
            f"{field_name} cannot be {type(value).__name__}; pass Decimal or str."
        )
    if isinstance(value, (int, str, Decimal)):
        try:
            d = Decimal(str(value)) if not isinstance(value, Decimal) else value
        except Exception as exc:
            raise FoundationValidationError(f"Invalid Decimal for '{field_name}': {exc}") from exc
        if not d.is_finite():
            raise FoundationValidationError(f"{field_name} must be finite.")
        tup = d.as_tuple()
        if len(tup.digits) > MAX_DECIMAL_SIGNIFICAND_DIGITS:
            raise FoundationValidationError(
                f"{field_name} exceeds MAX_DECIMAL_SIGNIFICAND_DIGITS "
                f"({MAX_DECIMAL_SIGNIFICAND_DIGITS})."
            )
        exp = tup.exponent
        if isinstance(exp, int) and abs(exp) > MAX_DECIMAL_ABS_EXPONENT:
            raise FoundationValidationError(
                f"{field_name} exponent exceeds MAX_DECIMAL_ABS_EXPONENT "
                f"({MAX_DECIMAL_ABS_EXPONENT})."
            )
        return d
    raise FoundationValidationError(
        f"{field_name} must be Decimal, int, or numeric str; got {type(value).__name__}."
    )


def freeze_str_map(value: object, field_name: str, *, max_items: int = 64) -> Mapping[str, str]:
    """Validate and freeze bounded string metadata mapping."""
    if not isinstance(value, Mapping):
        raise FoundationValidationError(f"{field_name} must be a mapping.")
    if len(value) > max_items:
        raise FoundationValidationError(f"{field_name} exceeds {max_items} items.")
    cleaned: dict[str, str] = {}
    for k, v in sorted(value.items(), key=lambda pair: str(pair[0])):
        ck = validate_bounded_text(k, f"{field_name}.key", max_length=MAX_IDENTIFIER_LENGTH)
        cv = validate_bounded_text(v, f"{field_name}[{ck}]", max_length=MAX_TEXT_LENGTH)
        cleaned[ck] = cv
    return MappingProxyType(cleaned)


def _normalize_json_value(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        with isolated_historical_decimal_context():
            norm = obj.normalize()
            return "0" if norm == _ZERO else format(norm, "f")
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Mapping):
        return {
            str(k): _normalize_json_value(v)
            for k, v in sorted(obj.items(), key=lambda p: str(p[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_normalize_json_value(x) for x in obj]
    return obj


def compute_foundation_sha256(payload: Any) -> str:
    """Compute canonical deterministic SHA-256 hex digest over Python structures."""
    try:
        normalized = _normalize_json_value(payload)
        encoded = canonical_json_dumps(normalized).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    except (HistoricalDataError, DomainValidationError, TypeError, ValueError) as exc:
        raise FoundationValidationError(
            f"Canonical SHA-256 serialization failed closed: {exc}"
        ) from exc


def compute_bytes_sha256(raw: bytes) -> str:
    """Return lowercase SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(raw).hexdigest()

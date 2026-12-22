"""Shared pure-Decimal isolation, rounding, bounds, and SHA-256 helpers for accounting."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from decimal import (
    ROUND_HALF_EVEN,
    Clamped,
    Decimal,
    DivisionByZero,
    FloatOperation,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from types import MappingProxyType
from typing import Any

from backtesting.accounting.exceptions import (
    AccountingResourceLimitError,
    AccountingValidationError,
)
from backtesting.events._common import (
    MAX_EVENT_ID_LENGTH,
    validate_backtest_id,
    validate_backtest_int,
    validate_backtest_utc,
)
from core.validators import (
    coerce_strict_decimal,
    validate_currency_code,
    validate_strict_date,
)

__all__ = [
    "ACCOUNTING_CALCULATION_PRECISION",
    "MAX_ACCOUNTING_FILE_BYTES",
    "MAX_ACCOUNTING_POSITIONS",
    "MAX_DECIMAL_ABS_EXPONENT",
    "MAX_DECIMAL_SIGNIFICAND_DIGITS",
    "MAX_LEDGER_RECORDS",
    "MAX_MARGIN_SCHEDULES",
    "MAX_MARK_POINTS",
    "MAX_OPEN_LOTS",
    "MAX_RECONCILIATION_FINDINGS",
    "compute_accounting_sha256",
    "freeze_accounting_metadata",
    "isolated_accounting_decimal_context",
    "quantize_paise",
    "validate_accounting_bool",
    "validate_accounting_currency",
    "validate_accounting_date",
    "validate_accounting_decimal",
    "validate_accounting_id",
    "validate_accounting_int",
    "validate_accounting_non_negative_decimal",
    "validate_accounting_optional_id",
    "validate_accounting_positive_decimal",
    "validate_accounting_unit_decimal",
    "validate_accounting_utc",
]

MAX_LEDGER_RECORDS: int = 100_000
MAX_OPEN_LOTS: int = 10_000
MAX_ACCOUNTING_POSITIONS: int = 1_000
MAX_MARK_POINTS: int = 50_000
MAX_MARGIN_SCHEDULES: int = 250
MAX_RECONCILIATION_FINDINGS: int = 5_000
MAX_ACCOUNTING_FILE_BYTES: int = 50 * 1024 * 1024
MAX_DECIMAL_SIGNIFICAND_DIGITS: int = 1_000
MAX_DECIMAL_ABS_EXPONENT: int = 999_999
ACCOUNTING_CALCULATION_PRECISION: int = 64

_ZERO = Decimal("0")
_ONE = Decimal("1")
_PAISE = Decimal("0.01")


@contextmanager
def isolated_accounting_decimal_context() -> Iterator[None]:
    """Run accounting Decimal arithmetic isolated from external traps and precision."""
    with localcontext() as ctx:
        ctx.prec = ACCOUNTING_CALCULATION_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        ctx.Emin = -MAX_DECIMAL_ABS_EXPONENT
        ctx.Emax = MAX_DECIMAL_ABS_EXPONENT
        ctx.traps[Clamped] = False
        ctx.traps[Inexact] = False
        ctx.traps[Rounded] = False
        ctx.traps[Subnormal] = False
        ctx.traps[Underflow] = False
        ctx.traps[FloatOperation] = False
        ctx.traps[DivisionByZero] = True
        ctx.traps[InvalidOperation] = True
        ctx.traps[Overflow] = True
        yield


def quantize_paise(amount: Decimal) -> Decimal:
    """Round Decimal money/fee allocation to exact 2-decimal paise under ROUND_HALF_EVEN."""
    with isolated_accounting_decimal_context():
        q = amount.quantize(_PAISE, rounding=ROUND_HALF_EVEN)
        return _ZERO if q == _ZERO else q


def validate_accounting_id(
    value: object, field_name: str, *, max_length: int = MAX_EVENT_ID_LENGTH
) -> str:
    """Validate bounded printable accounting identifier."""
    try:
        return validate_backtest_id(value, field_name, max_length=max_length)
    except Exception as exc:
        if "exceeds maximum" in str(exc):
            raise AccountingResourceLimitError(str(exc)) from exc
        raise AccountingValidationError(str(exc)) from exc


def validate_accounting_optional_id(
    value: object, field_name: str, *, max_length: int = MAX_EVENT_ID_LENGTH
) -> str | None:
    """Validate optional bounded identifier."""
    if value is None:
        return None
    return validate_accounting_id(value, field_name, max_length=max_length)


def validate_accounting_utc(value: object, field_name: str) -> datetime:
    """Validate timezone-aware UTC datetime within backtest horizon."""
    try:
        return validate_backtest_utc(value, field_name)
    except Exception as exc:
        raise AccountingValidationError(str(exc)) from exc


def validate_accounting_date(value: object, field_name: str) -> date:
    """Validate strict calendar date without accepting datetime."""
    try:
        validated: date = validate_strict_date(value, field_name)
        return validated
    except Exception as exc:
        raise AccountingValidationError(str(exc)) from exc


def validate_accounting_currency(value: object, field_name: str = "currency") -> str:
    """Validate ISO 4217 uppercase currency code."""
    try:
        return validate_currency_code(value, field_name)
    except Exception as exc:
        raise AccountingValidationError(str(exc)) from exc


def validate_accounting_bool(value: object, field_name: str) -> bool:
    """Validate strict Python boolean."""
    if not isinstance(value, bool):
        raise AccountingValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def validate_accounting_int(
    value: object, field_name: str, *, minimum: int = 0, maximum: int = 1_000_000_000
) -> int:
    """Validate strict bounded integer without bools."""
    try:
        return validate_backtest_int(value, field_name, minimum=minimum, maximum=maximum)
    except Exception as exc:
        if "exceeds maximum" in str(exc):
            raise AccountingResourceLimitError(str(exc)) from exc
        raise AccountingValidationError(str(exc)) from exc


def validate_accounting_decimal(value: object, field_name: str) -> Decimal:
    """Coerce strict finite Decimal (rejecting float/bool/NaN/Inf) with digit bounds."""
    try:
        dec = coerce_strict_decimal(value, field_name)
    except Exception as exc:
        raise AccountingValidationError(str(exc)) from exc
    tup = dec.as_tuple()
    if len(tup.digits) > MAX_DECIMAL_SIGNIFICAND_DIGITS:
        raise AccountingResourceLimitError(
            f"{field_name} exceeds MAX_DECIMAL_SIGNIFICAND_DIGITS "
            f"({MAX_DECIMAL_SIGNIFICAND_DIGITS})."
        )
    exp = tup.exponent
    if not isinstance(exp, int) or abs(exp + len(tup.digits) - 1) > MAX_DECIMAL_ABS_EXPONENT:
        raise AccountingResourceLimitError(
            f"{field_name} exceeds supported Decimal magnitude bounds."
        )
    return _ZERO if dec == _ZERO else dec


def validate_accounting_positive_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal > 0."""
    dec = validate_accounting_decimal(value, field_name)
    if dec <= _ZERO:
        raise AccountingValidationError(
            f"{field_name} must be strictly positive (> 0); received {dec}."
        )
    return dec


def validate_accounting_non_negative_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal >= 0."""
    dec = validate_accounting_decimal(value, field_name)
    if dec < _ZERO:
        raise AccountingValidationError(f"{field_name} cannot be negative (< 0); received {dec}.")
    return dec


def validate_accounting_unit_decimal(
    value: object, field_name: str, *, allow_zero: bool = True, allow_one: bool = False
) -> Decimal:
    """Validate ratio inside [0, 1] or (0, 1] as configured."""
    dec = validate_accounting_decimal(value, field_name)
    if not allow_zero and dec <= _ZERO:
        raise AccountingValidationError(f"{field_name} must be > 0; received {dec}.")
    if allow_zero and dec < _ZERO:
        raise AccountingValidationError(f"{field_name} cannot be negative; received {dec}.")
    if allow_one:
        if dec > _ONE:
            raise AccountingValidationError(f"{field_name} cannot exceed 1; received {dec}.")
    elif dec >= _ONE:
        raise AccountingValidationError(f"{field_name} must be < 1; received {dec}.")
    return dec


def freeze_accounting_metadata(value: object, field_name: str) -> Mapping[str, str]:
    """Validate string key/value metadata mapping and freeze as MappingProxyType."""
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise AccountingValidationError(f"{field_name} must be a mapping.")
    cleaned: dict[str, str] = {}
    for k, v in sorted(value.items(), key=lambda pair: str(pair[0])):
        if not isinstance(k, str) or not isinstance(v, str):
            raise AccountingValidationError(f"{field_name} keys and values must be strings.")
        clean_k = validate_accounting_id(k, f"{field_name}.key", max_length=128)
        clean_v = validate_accounting_id(v, f"{field_name}.{clean_k}", max_length=512)
        cleaned[clean_k] = clean_v
    return MappingProxyType(cleaned)


def compute_accounting_sha256(obj: Mapping[str, Any] | Sequence[Any]) -> str:
    """Compute canonical deterministic SHA-256 hex digest over Decimal/UTC-safe payloads."""

    def _encode(val: Any) -> Any:
        if val is None or isinstance(val, (bool, str, int)):
            return val
        if isinstance(val, float):
            raise AccountingValidationError("Binary floats prohibited in accounting digests.")
        if isinstance(val, Decimal):
            with isolated_accounting_decimal_context():
                norm = val.normalize()
                return "0" if norm == _ZERO else str(norm)
        if isinstance(val, datetime):
            return validate_accounting_utc(val, "digest.datetime").isoformat()
        if isinstance(val, date):
            return val.isoformat()
        if isinstance(val, Mapping):
            return {str(k): _encode(v) for k, v in sorted(val.items(), key=lambda p: str(p[0]))}
        if isinstance(val, (list, tuple)):
            return [_encode(item) for item in val]
        if hasattr(val, "model_dump"):
            return _encode(val.model_dump(mode="python"))
        return str(val)

    dumped = json.dumps(_encode(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()

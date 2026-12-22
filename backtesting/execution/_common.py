"""Shared Decimal isolation, rounding, bounds, and canonical hashing for execution."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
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

from backtesting.events._common import (
    MAX_EVENT_ID_LENGTH,
    validate_backtest_id,
    validate_backtest_int,
    validate_backtest_utc,
)
from backtesting.execution.enums import ChargeRoundingRule, OrderSide
from backtesting.execution.exceptions import (
    ExecutionPricingError,
    ExecutionResourceLimitError,
    ExecutionValidationError,
)
from core.validators import (
    coerce_strict_decimal,
    validate_currency_code,
    validate_strict_date,
)

__all__ = [
    "MAX_CHILD_SLICES_PER_ORDER",
    "MAX_DECIMAL_ABS_EXPONENT",
    "MAX_DECIMAL_SIGNIFICAND_DIGITS",
    "MAX_FEE_SCHEDULES_IN_REGISTRY",
    "MAX_FILLS_PER_ORDER",
    "MAX_ORDERS_PER_PACKAGE",
    "MAX_ORDER_EVENTS_IN_LEDGER",
    "MAX_SENSITIVITY_MULTIPLIERS",
    "compute_execution_sha256",
    "freeze_string_mapping",
    "isolated_execution_decimal_context",
    "round_charge_amount",
    "round_price_to_tick_against_trader",
    "validate_execution_bool",
    "validate_execution_currency",
    "validate_execution_date",
    "validate_execution_decimal_bounds",
    "validate_execution_id",
    "validate_execution_int",
    "validate_execution_non_negative_decimal",
    "validate_execution_optional_id",
    "validate_execution_positive_decimal",
    "validate_execution_unit_interval_decimal",
    "validate_execution_utc",
]

MAX_ORDERS_PER_PACKAGE: int = 16
MAX_FILLS_PER_ORDER: int = 500
MAX_CHILD_SLICES_PER_ORDER: int = 250
MAX_ORDER_EVENTS_IN_LEDGER: int = 5_000
MAX_FEE_SCHEDULES_IN_REGISTRY: int = 250
MAX_SENSITIVITY_MULTIPLIERS: int = 16
MAX_DECIMAL_SIGNIFICAND_DIGITS: int = 1_000
MAX_DECIMAL_ABS_EXPONENT: int = 999_999
EXECUTION_CALCULATION_PRECISION: int = 64

_TEN_THOUSAND = Decimal("10000")
_ZERO = Decimal("0")
_ONE = Decimal("1")
_PAISE_QUANT = Decimal("0.01")
_RUPEE_QUANT = Decimal("1")


@contextmanager
def isolated_execution_decimal_context() -> Iterator[None]:
    """Run execution arithmetic strictly isolated from caller Decimal settings."""
    with localcontext() as ctx:
        ctx.prec = EXECUTION_CALCULATION_PRECISION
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


def validate_execution_id(
    value: object, field_name: str, *, max_length: int = MAX_EVENT_ID_LENGTH
) -> str:
    """Validate bounded printable execution identifier."""
    try:
        return validate_backtest_id(value, field_name, max_length=max_length)
    except Exception as exc:
        if "exceeds maximum" in str(exc):
            raise ExecutionResourceLimitError(str(exc)) from exc
        raise ExecutionValidationError(str(exc)) from exc


def validate_execution_optional_id(
    value: object, field_name: str, *, max_length: int = MAX_EVENT_ID_LENGTH
) -> str | None:
    """Validate optional bounded identifier."""
    if value is None:
        return None
    return validate_execution_id(value, field_name, max_length=max_length)


def validate_execution_utc(value: object, field_name: str) -> datetime:
    """Validate timezone-aware UTC timestamp within backtest bounds."""
    try:
        return validate_backtest_utc(value, field_name)
    except Exception as exc:
        raise ExecutionValidationError(str(exc)) from exc


def validate_execution_date(value: object, field_name: str) -> date:
    """Validate strict date object without accepting datetimes."""
    try:
        validated: date = validate_strict_date(value, field_name)
        return validated
    except Exception as exc:
        raise ExecutionValidationError(str(exc)) from exc


def validate_execution_currency(value: object, field_name: str = "currency") -> str:
    """Validate ISO 4217 currency code using core registry."""
    try:
        return validate_currency_code(value, field_name)
    except Exception as exc:
        raise ExecutionValidationError(str(exc)) from exc


def validate_execution_bool(value: object, field_name: str) -> bool:
    """Validate strict boolean without int/string coercion."""
    if not isinstance(value, bool):
        raise ExecutionValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def validate_execution_int(
    value: object, field_name: str, *, minimum: int = 0, maximum: int = 1_000_000_000
) -> int:
    """Validate strict bounded integer."""
    try:
        return validate_backtest_int(value, field_name, minimum=minimum, maximum=maximum)
    except Exception as exc:
        if "exceeds maximum" in str(exc):
            raise ExecutionResourceLimitError(str(exc)) from exc
        raise ExecutionValidationError(str(exc)) from exc


def validate_execution_decimal_bounds(value: object, field_name: str) -> Decimal:
    """Coerce strict Decimal (rejecting float/bool/NaN/Inf) and check numeric bounds."""
    try:
        dec = coerce_strict_decimal(value, field_name)
    except Exception as exc:
        raise ExecutionValidationError(str(exc)) from exc
    tup = dec.as_tuple()
    if len(tup.digits) > MAX_DECIMAL_SIGNIFICAND_DIGITS:
        raise ExecutionResourceLimitError(
            f"{field_name} exceeds MAX_DECIMAL_SIGNIFICAND_DIGITS "
            f"({MAX_DECIMAL_SIGNIFICAND_DIGITS})."
        )
    exp = tup.exponent
    if not isinstance(exp, int) or abs(exp + len(tup.digits) - 1) > MAX_DECIMAL_ABS_EXPONENT:
        raise ExecutionResourceLimitError(
            f"{field_name} exceeds supported Decimal magnitude bounds."
        )
    return dec


def validate_execution_positive_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal strictly greater than zero."""
    dec = validate_execution_decimal_bounds(value, field_name)
    if dec <= _ZERO:
        raise ExecutionValidationError(
            f"{field_name} must be strictly positive (> 0); received {dec}."
        )
    return dec


def validate_execution_non_negative_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal >= 0."""
    dec = validate_execution_decimal_bounds(value, field_name)
    if dec < _ZERO:
        raise ExecutionValidationError(f"{field_name} cannot be negative (< 0); received {dec}.")
    return dec


def validate_execution_unit_interval_decimal(
    value: object, field_name: str, *, allow_zero: bool = True
) -> Decimal:
    """Validate fractional rate strictly within `[0, 1)` or `(0, 1]` as specified."""
    dec = validate_execution_decimal_bounds(value, field_name)
    if allow_zero:
        if dec < _ZERO or dec >= _ONE:
            raise ExecutionValidationError(f"{field_name} must lie in [0, 1); received {dec}.")
    elif dec <= _ZERO or dec > _ONE:
        raise ExecutionValidationError(f"{field_name} must lie in (0, 1]; received {dec}.")
    return dec


def freeze_string_mapping(value: object, field_name: str) -> Mapping[str, str]:
    """Validate string key/value metadata mapping and freeze as MappingProxyType."""
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ExecutionValidationError(f"{field_name} must be a mapping.")
    cleaned: dict[str, str] = {}
    for k, v in sorted(value.items(), key=lambda pair: str(pair[0])):
        if not isinstance(k, str) or not isinstance(v, str):
            raise ExecutionValidationError(f"{field_name} keys and values must be strings.")
        clean_k = validate_execution_id(k, f"{field_name}.key", max_length=128)
        clean_v = validate_execution_id(v, f"{field_name}.{clean_k}", max_length=512)
        cleaned[clean_k] = clean_v
    return MappingProxyType(cleaned)


def round_price_to_tick_against_trader(
    raw_price: Decimal,
    tick_size: Decimal,
    side: OrderSide,
) -> Decimal:
    """Round execution price to exact `tick_size` multiple conservatively against the trader.

    - `BUY`: ceiling to nearest `tick_size` increment (`ceil(raw / tick) * tick`)
    - `SELL`: floor to nearest `tick_size` increment clamped at minimum `tick_size`
    """
    if tick_size <= _ZERO:
        raise ExecutionValidationError("tick_size must be strictly positive.")
    try:
        with isolated_execution_decimal_context():
            ticks = raw_price / tick_size
            if side == OrderSide.BUY:
                rounded_ticks = ticks.to_integral_value(rounding=ROUND_CEILING)
                result = rounded_ticks * tick_size
                if result < tick_size:
                    result = tick_size
            else:
                rounded_ticks = ticks.to_integral_value(rounding=ROUND_FLOOR)
                result = rounded_ticks * tick_size
                if result < tick_size:
                    result = tick_size
            if not result.is_finite():
                raise ExecutionPricingError("Tick-rounded price became non-finite.")
            return result
    except (InvalidOperation, Overflow) as exc:
        raise ExecutionPricingError(f"Decimal overflow rounding price to tick: {exc}") from exc


def round_charge_amount(raw_amount: Decimal, rule: ChargeRoundingRule) -> Decimal:
    """Quantize a non-negative statutory or brokerage fee under explicit rounding rule."""
    if raw_amount < _ZERO or not raw_amount.is_finite():
        raise ExecutionValidationError("Fee amount to round must be finite and non-negative.")
    try:
        with isolated_execution_decimal_context():
            if rule == ChargeRoundingRule.UNROUNDED:
                return raw_amount
            if rule == ChargeRoundingRule.HALF_EVEN_PAISE:
                return raw_amount.quantize(_PAISE_QUANT, rounding=ROUND_HALF_EVEN)
            if rule == ChargeRoundingRule.HALF_UP_PAISE:
                return raw_amount.quantize(_PAISE_QUANT, rounding=ROUND_HALF_UP)
            if rule == ChargeRoundingRule.HALF_EVEN_RUPEE:
                return raw_amount.quantize(_RUPEE_QUANT, rounding=ROUND_HALF_EVEN)
            return raw_amount.quantize(_RUPEE_QUANT, rounding=ROUND_HALF_UP)
    except (InvalidOperation, Overflow) as exc:
        raise ExecutionPricingError(f"Decimal overflow rounding transaction fee: {exc}") from exc


def compute_execution_sha256(obj: Mapping[str, Any] | Sequence[Any]) -> str:
    """Compute canonical deterministic SHA-256 hex digest over Decimal/UTC-safe structures."""

    def _encode(val: Any) -> Any:
        if val is None or isinstance(val, (bool, str, int)):
            return val
        if isinstance(val, float):
            raise ExecutionValidationError("Binary floats prohibited in execution digests.")
        if isinstance(val, Decimal):
            with isolated_execution_decimal_context():
                norm = val.normalize()
                return "0" if norm == _ZERO else str(norm)
        if isinstance(val, datetime):
            return validate_execution_utc(val, "digest.datetime").isoformat()
        if hasattr(val, "isoformat"):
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

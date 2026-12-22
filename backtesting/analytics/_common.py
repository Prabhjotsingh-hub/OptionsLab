"""Internal pure-Decimal math helpers, resource bounds & isolated context for Phase 10.7."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import (
    ROUND_HALF_EVEN,
    Clamped,
    Decimal,
    DecimalException,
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

from backtesting.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsResourceLimitError,
    AnalyticsValidationError,
)
from core.validators import (
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_utc_timestamp,
)
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "MAX_ANALYTICS_EQUITY_POINTS",
    "MAX_ANALYTICS_TRADES",
    "MAX_BENCHMARK_OBSERVATIONS",
    "MAX_DRAWDOWN_EPISODES",
    "MAX_FRICTION_SCENARIOS",
    "MAX_REPORT_WARNINGS",
    "MAX_SERIALIZED_REPORT_BYTES",
    "compute_analytics_sha256",
    "decimal_exp",
    "decimal_ln",
    "decimal_pow",
    "decimal_sqrt",
    "isolated_analytics_decimal_context",
    "quantize_analytics_metric",
]

MAX_ANALYTICS_EQUITY_POINTS: int = 250_000
MAX_ANALYTICS_TRADES: int = 250_000
MAX_BENCHMARK_OBSERVATIONS: int = 250_000
MAX_FRICTION_SCENARIOS: int = 64
MAX_DRAWDOWN_EPISODES: int = 50_000
MAX_REPORT_WARNINGS: int = 1_000
MAX_SERIALIZED_REPORT_BYTES: int = 10 * 1024 * 1024

_WORKING_PRECISION: int = 64
_MAX_SIGNIFICAND_DIGITS: int = 500
_MAX_ABS_EXP: int = 100_000
_MIN_UTC: datetime = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC: datetime = datetime(2100, 1, 1, tzinfo=UTC)
_QUANT_8 = Decimal("0.00000001")
_ZERO = Decimal("0")
_ONE = Decimal("1")


@contextmanager
def isolated_analytics_decimal_context() -> Iterator[None]:
    """Run Phase 10.7 math in an isolated 64-digit Decimal context immune to caller traps."""
    with localcontext() as ctx:
        ctx.prec = _WORKING_PRECISION
        ctx.rounding = ROUND_HALF_EVEN
        ctx.Emin = -999_999
        ctx.Emax = 999_999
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


def decimal_sqrt(value: Decimal, *, field_name: str = "value") -> Decimal:
    """Compute exact 64-digit Decimal square root of a non-negative finite Decimal."""
    if value < _ZERO:
        raise AnalyticsCalculationError(
            f"Cannot compute square root of negative {field_name}: {value}."
        )
    if value == _ZERO:
        return _ZERO
    with isolated_analytics_decimal_context():
        try:
            return value.sqrt()
        except DecimalException as exc:
            raise AnalyticsCalculationError(f"decimal_sqrt failed for {field_name}: {exc}") from exc


def decimal_ln(value: Decimal, *, field_name: str = "value") -> Decimal:
    """Compute 64-digit natural logarithm of a strictly positive finite Decimal."""
    if value <= _ZERO:
        raise AnalyticsCalculationError(
            f"Cannot compute natural log of non-positive {field_name}: {value}."
        )
    with isolated_analytics_decimal_context():
        try:
            return value.ln()
        except DecimalException as exc:
            raise AnalyticsCalculationError(f"decimal_ln failed for {field_name}: {exc}") from exc


def decimal_exp(value: Decimal, *, field_name: str = "value") -> Decimal:
    """Compute 64-digit exponential of a bounded finite Decimal."""
    with isolated_analytics_decimal_context():
        try:
            return value.exp()
        except DecimalException as exc:
            raise AnalyticsCalculationError(f"decimal_exp failed for {field_name}: {exc}") from exc


def decimal_pow(base: Decimal, exponent: Decimal, *, field_name: str = "base") -> Decimal:
    """Compute `base ** exponent` purely in 64-digit Decimal for `base >= 0`."""
    if base < _ZERO:
        raise AnalyticsCalculationError(
            f"Cannot raise negative {field_name} ({base}) to fractional exponent ({exponent})."
        )
    if exponent == _ZERO:
        return _ONE
    if base == _ZERO:
        if exponent < _ZERO:
            raise AnalyticsCalculationError(
                f"Zero {field_name} cannot be raised to negative power."
            )
        return _ZERO
    with isolated_analytics_decimal_context():
        return decimal_exp(
            exponent * decimal_ln(base, field_name=field_name), field_name=field_name
        )


def quantize_analytics_metric(value: Decimal) -> Decimal:
    """Round high-precision metric ratio cleanly to 8 decimal places when desired."""
    with isolated_analytics_decimal_context():
        norm = value.quantize(_QUANT_8)
        return norm + _ZERO


def _check_decimal_bounds(dec: Decimal, field_name: str) -> Decimal:
    tup = dec.as_tuple()
    if len(tup.digits) > _MAX_SIGNIFICAND_DIGITS:
        raise AnalyticsResourceLimitError(
            f"{field_name} exceeds maximum precision ({_MAX_SIGNIFICAND_DIGITS} digits)."
        )
    exp = tup.exponent
    if not isinstance(exp, int) or abs(exp + len(tup.digits) - 1) > _MAX_ABS_EXP:
        raise AnalyticsResourceLimitError(f"{field_name} magnitude exceeds supported bounds.")
    return _ZERO if dec == _ZERO else dec


def validate_analytics_bool(value: object, field_name: str) -> bool:
    """Validate strict bool without accepting ints or strings."""
    if not isinstance(value, bool):
        raise AnalyticsValidationError(f"{field_name} must be bool, not {type(value).__name__}.")
    return value


def validate_analytics_int(
    value: object,
    field_name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate int excluding bool while enforcing inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise AnalyticsValidationError(f"{field_name} must be int, not {type(value).__name__}.")
    if minimum is not None and value < minimum:
        raise AnalyticsValidationError(f"{field_name} must be >= {minimum}; got {value}.")
    if maximum is not None and value > maximum:
        raise AnalyticsResourceLimitError(f"{field_name} must be <= {maximum}; got {value}.")
    return value


def validate_analytics_id(value: object, field_name: str, *, max_length: int = 128) -> str:
    """Validate bounded non-blank text identifier rejecting control characters."""
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise AnalyticsValidationError(str(exc)) from exc
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise AnalyticsValidationError(f"{field_name} contains disallowed control characters.")
    if len(cleaned) > max_length:
        raise AnalyticsResourceLimitError(
            f"{field_name} length ({len(cleaned)}) exceeds max ({max_length})."
        )
    return cleaned


def validate_analytics_optional_id(
    value: object, field_name: str, *, max_length: int = 256
) -> str | None:
    """Validate optional bounded identifier cleanly."""
    if value is None:
        return None
    return validate_analytics_id(value, field_name, max_length=max_length)


def validate_analytics_currency(value: object, field_name: str = "currency") -> str:
    """Validate uppercase ISO currency code."""
    try:
        return validate_currency_code(value, field_name)
    except Exception as exc:
        raise AnalyticsValidationError(str(exc)) from exc


def validate_analytics_utc(value: object, field_name: str) -> datetime:
    """Validate timezone-aware UTC datetime inside `[1970, 2100]`."""
    try:
        ts = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise AnalyticsValidationError(str(exc)) from exc
    if ts < _MIN_UTC or ts > _MAX_UTC:
        raise AnalyticsValidationError(f"{field_name} timestamp {ts.isoformat()} out of bounds.")
    return ts


def validate_analytics_decimal(value: object, field_name: str) -> Decimal:
    """Validate strict finite Decimal rejecting float and bool."""
    try:
        dec = coerce_strict_decimal(value, field_name)
    except Exception as exc:
        raise AnalyticsValidationError(str(exc)) from exc
    return _check_decimal_bounds(dec, field_name)


def validate_analytics_non_negative_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal `>= 0`."""
    dec = validate_analytics_decimal(value, field_name)
    if dec < _ZERO:
        raise AnalyticsValidationError(f"{field_name} must be >= 0; got {dec}.")
    return dec


def validate_analytics_positive_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal `> 0`."""
    dec = validate_analytics_decimal(value, field_name)
    if dec <= _ZERO:
        raise AnalyticsValidationError(f"{field_name} must be > 0; got {dec}.")
    return dec


def freeze_analytics_metadata(value: object, field_name: str = "metadata") -> Mapping[str, str]:
    """Validate and deeply freeze string metadata mapping."""
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise AnalyticsValidationError(f"{field_name} must be a mapping.")
    cleaned: dict[str, str] = {}
    for k, v in sorted(value.items(), key=lambda p: str(p[0])):
        ck = validate_analytics_id(k, f"{field_name}.key", max_length=128)
        cv = validate_analytics_id(v, f"{field_name}[{ck}]", max_length=512)
        cleaned[ck] = cv
    return MappingProxyType(cleaned)


def compute_analytics_sha256(payload: object) -> str:
    """Compute insertion-order-independent canonical SHA-256 hex digest."""
    encoded = canonical_json_dumps(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

"""Internal pure-Decimal helpers, bounds, SHA-256 & deterministic PRNG for Phase 10.8."""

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

from backtesting.validation.exceptions import (
    ValidationError,
    ValidationResourceLimitError,
    ValidationStatisticalError,
)
from core.validators import (
    coerce_strict_decimal,
    validate_non_blank_text,
    validate_utc_timestamp,
)
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "MAX_BOOTSTRAP_RESAMPLES",
    "MAX_HOLDING_AUDIT_RECORDS",
    "MAX_INFORMATION_INTERVALS",
    "MAX_LEAKAGE_FINDINGS",
    "MAX_NESTED_OUTER_FOLDS",
    "MAX_PARAMETER_CANDIDATES",
    "MAX_SERIALIZED_VALIDATION_REPORT_BYTES",
    "MAX_VALIDATION_OBSERVATIONS",
    "MAX_WALK_FORWARD_FOLDS",
    "compute_validation_sha256",
    "deterministic_u01_sequence",
    "isolated_validation_decimal_context",
    "pure_decimal_sqrt",
    "validate_validation_bool",
    "validate_validation_decimal",
    "validate_validation_id",
    "validate_validation_int",
    "validate_validation_non_negative_decimal",
    "validate_validation_optional_id",
    "validate_validation_positive_decimal",
    "validate_validation_utc",
]

MAX_VALIDATION_OBSERVATIONS: int = 250_000
MAX_WALK_FORWARD_FOLDS: int = 500
MAX_PARAMETER_CANDIDATES: int = 1_000
MAX_NESTED_OUTER_FOLDS: int = 100
MAX_INFORMATION_INTERVALS: int = 250_000
MAX_BOOTSTRAP_RESAMPLES: int = 5_000
MAX_LEAKAGE_FINDINGS: int = 10_000
MAX_HOLDING_AUDIT_RECORDS: int = 10_000
MAX_SERIALIZED_VALIDATION_REPORT_BYTES: int = 10 * 1024 * 1024

_WORKING_PRECISION: int = 64
_MAX_SIGNIFICAND_DIGITS: int = 500
_MAX_ABS_EXP: int = 100_000
_MIN_UTC: datetime = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC: datetime = datetime(2100, 1, 1, tzinfo=UTC)
_ZERO = Decimal("0")
_TWO_POW_64 = Decimal(1 << 64)


@contextmanager
def isolated_validation_decimal_context() -> Iterator[None]:
    """Execute Phase 10.8 arithmetic in an isolated 64-digit Decimal context."""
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


def pure_decimal_sqrt(value: Decimal, *, field_name: str = "value") -> Decimal:
    """Compute exact 64-digit Decimal square root of a non-negative finite Decimal."""
    if value < _ZERO:
        raise ValidationStatisticalError(
            f"Cannot take square root of negative {field_name}: {value}."
        )
    if value == _ZERO:
        return _ZERO
    with isolated_validation_decimal_context():
        try:
            return value.sqrt()
        except DecimalException as exc:
            raise ValidationStatisticalError(
                f"Decimal sqrt failed for {field_name}: {exc}"
            ) from exc


def deterministic_u01_sequence(*, seed: int, count: int) -> tuple[Decimal, ...]:
    """Generate deterministic `U[0, 1)` pure-Decimal draws via SHA-256 counter (zero `random`).

    Each 64-bit unsigned integer digest slice is divided by `2**64` in isolated 64-digit Decimal.
    """
    clean_seed = validate_validation_int(seed, "seed", minimum=0)
    clean_count = validate_validation_int(count, "count", minimum=0, maximum=2_500_000)
    if clean_count == 0:
        return ()
    out: list[Decimal] = []
    with isolated_validation_decimal_context():
        seed_bytes = str(clean_seed).encode("utf-8")
        counter = 0
        while len(out) < clean_count:
            digest = hashlib.sha256(seed_bytes + b":" + str(counter).encode("ascii")).digest()
            counter += 1
            for offset in range(0, 32, 8):
                if len(out) >= clean_count:
                    break
                word = int.from_bytes(digest[offset : offset + 8], "big")
                out.append(Decimal(word) / _TWO_POW_64)
    return tuple(out)


def compute_validation_sha256(payload: object) -> str:
    """Compute canonical deterministic SHA-256 hex digest over normalized JSON payload."""
    return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()


def _check_decimal_bounds(dec: Decimal, field_name: str) -> Decimal:
    tup = dec.as_tuple()
    if len(tup.digits) > _MAX_SIGNIFICAND_DIGITS:
        raise ValidationResourceLimitError(
            f"{field_name} exceeds max precision ({_MAX_SIGNIFICAND_DIGITS} digits)."
        )
    exp = tup.exponent
    if not isinstance(exp, int) or abs(exp + len(tup.digits) - 1) > _MAX_ABS_EXP:
        raise ValidationResourceLimitError(f"{field_name} magnitude exceeds supported bounds.")
    return _ZERO if dec == _ZERO else dec


def validate_validation_bool(value: object, field_name: str) -> bool:
    """Validate strict bool rejecting int/str coercion."""
    if not isinstance(value, bool):
        raise ValidationError(f"{field_name} must be bool, not {type(value).__name__}.")
    return value


def validate_validation_int(
    value: object,
    field_name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate strict int excluding bool within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{field_name} must be int, not {type(value).__name__}.")
    if minimum is not None and value < minimum:
        raise ValidationError(f"{field_name} must be >= {minimum}; got {value}.")
    if maximum is not None and value > maximum:
        raise ValidationResourceLimitError(f"{field_name} must be <= {maximum}; got {value}.")
    return value


def validate_validation_id(value: object, field_name: str, *, max_length: int = 128) -> str:
    """Validate non-blank identifier without control characters."""
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise ValidationError(str(exc)) from exc
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValidationError(f"{field_name} contains disallowed control characters.")
    if len(cleaned) > max_length:
        raise ValidationResourceLimitError(
            f"{field_name} length ({len(cleaned)}) exceeds max ({max_length})."
        )
    return cleaned


def validate_validation_optional_id(
    value: object, field_name: str, *, max_length: int = 256
) -> str | None:
    """Validate optional identifier cleanly."""
    if value is None:
        return None
    return validate_validation_id(value, field_name, max_length=max_length)


def validate_validation_utc(value: object, field_name: str) -> datetime:
    """Validate timezone-aware timestamp normalized to UTC inside `[1970, 2100]`."""
    try:
        ts = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise ValidationError(str(exc)) from exc
    if ts < _MIN_UTC or ts > _MAX_UTC:
        raise ValidationError(
            f"{field_name} timestamp {ts.isoformat()} out of bounds [1970, 2100]."
        )
    return ts


def validate_validation_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite strict Decimal rejecting float and bool."""
    try:
        dec = coerce_strict_decimal(value, field_name)
    except Exception as exc:
        raise ValidationError(str(exc)) from exc
    return _check_decimal_bounds(dec, field_name)


def validate_validation_non_negative_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal `>= 0`."""
    dec = validate_validation_decimal(value, field_name)
    if dec < _ZERO:
        raise ValidationError(f"{field_name} must be >= 0; got {dec}.")
    return dec


def validate_validation_positive_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal `> 0`."""
    dec = validate_validation_decimal(value, field_name)
    if dec <= _ZERO:
        raise ValidationError(f"{field_name} must be > 0; got {dec}.")
    return dec


def freeze_validation_metadata(value: object, field_name: str = "metadata") -> Mapping[str, str]:
    """Validate and freeze string metadata mapping cleanly."""
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ValidationError(f"{field_name} must be a mapping.")
    cleaned: dict[str, str] = {}
    for k, v in sorted(value.items(), key=lambda p: str(p[0])):
        ck = validate_validation_id(k, f"{field_name}.key", max_length=128)
        cv = validate_validation_id(v, f"{field_name}[{ck}]", max_length=512)
        cleaned[ck] = cv
    return MappingProxyType(cleaned)

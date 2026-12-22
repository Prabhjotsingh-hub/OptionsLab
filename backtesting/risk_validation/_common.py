"""Internal pure-Decimal helpers, bounds, SHA-256 & survival functions for Phase 10.9."""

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

from backtesting.analytics._common import decimal_exp, decimal_ln, decimal_sqrt
from backtesting.risk_validation.exceptions import (
    RiskBacktestError,
    RiskBacktestResourceLimitError,
    RiskBacktestValidationError,
    RiskStatisticalError,
)
from core.pricing import standard_normal_cdf
from core.validators import (
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_utc_timestamp,
)
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "MAX_BINOMIAL_EXACT_N",
    "MAX_CONFIDENCE_LEVELS",
    "MAX_MODEL_COMPARISONS",
    "MAX_RISK_BOOTSTRAP_RESAMPLES",
    "MAX_RISK_FOLDS",
    "MAX_RISK_OBSERVATIONS",
    "MAX_SERIALIZED_RISK_REPORT_BYTES",
    "MAX_TAIL_EXCEEDANCES",
    "binomial_cdf_le",
    "chi2_df1_survival",
    "chi2_df2_survival",
    "compute_risk_backtest_sha256",
    "freeze_risk_metadata",
    "isolated_risk_backtest_decimal_context",
    "pure_decimal_exp",
    "pure_decimal_ln",
    "pure_decimal_sqrt",
    "standard_normal_two_sided_pvalue",
    "validate_risk_bool",
    "validate_risk_confidence",
    "validate_risk_currency",
    "validate_risk_decimal",
    "validate_risk_id",
    "validate_risk_int",
    "validate_risk_non_negative_decimal",
    "validate_risk_optional_id",
    "validate_risk_positive_decimal",
    "validate_risk_utc",
]

MAX_RISK_OBSERVATIONS: int = 250_000
MAX_TAIL_EXCEEDANCES: int = 50_000
MAX_MODEL_COMPARISONS: int = 64
MAX_CONFIDENCE_LEVELS: int = 16
MAX_RISK_FOLDS: int = 500
MAX_RISK_BOOTSTRAP_RESAMPLES: int = 5_000
MAX_BINOMIAL_EXACT_N: int = 10_000
MAX_SERIALIZED_RISK_REPORT_BYTES: int = 10 * 1024 * 1024

_WORKING_PRECISION: int = 64
_MAX_SIGNIFICAND_DIGITS: int = 500
_MAX_ABS_EXP: int = 100_000
_MIN_UTC: datetime = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC: datetime = datetime(2100, 1, 1, tzinfo=UTC)
_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_MIN_EXP_ARG = Decimal("-1800")


@contextmanager
def isolated_risk_backtest_decimal_context() -> Iterator[None]:
    """Run Phase 10.9 arithmetic in an isolated 64-digit Decimal context."""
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
    """Compute 64-digit pure-Decimal square root with domain error translation."""
    try:
        with isolated_risk_backtest_decimal_context():
            return decimal_sqrt(value, field_name=field_name)
    except Exception as exc:
        raise RiskStatisticalError(str(exc)) from exc


def pure_decimal_ln(value: Decimal, *, field_name: str = "value") -> Decimal:
    """Compute 64-digit pure-Decimal natural logarithm with domain error translation."""
    try:
        with isolated_risk_backtest_decimal_context():
            return decimal_ln(value, field_name=field_name)
    except Exception as exc:
        raise RiskStatisticalError(str(exc)) from exc


def pure_decimal_exp(value: Decimal) -> Decimal:
    """Compute 64-digit pure-Decimal exponential handling extreme negative underflow safely."""
    if value < _MIN_EXP_ARG:
        return _ZERO
    try:
        with isolated_risk_backtest_decimal_context():
            return decimal_exp(value)
    except Exception as exc:
        raise RiskStatisticalError(f"Decimal exp failed: {exc}") from exc


def chi2_df1_survival(stat: Decimal) -> Decimal:
    """Exact pure-Decimal `P(Chi2(df=1) >= stat) = 2 * Phi(-sqrt(stat))`."""
    if stat <= _ZERO:
        return _ONE
    with isolated_risk_backtest_decimal_context():
        z = pure_decimal_sqrt(stat, field_name="chi2_df1_stat")
        tail = standard_normal_cdf(-z)
        p_val = _TWO * tail
        if p_val > _ONE:
            return _ONE
        if p_val < _ZERO:
            return _ZERO
        return p_val


def chi2_df2_survival(stat: Decimal) -> Decimal:
    """Exact pure-Decimal `P(Chi2(df=2) >= stat) = exp(-stat / 2)`."""
    if stat <= _ZERO:
        return _ONE
    with isolated_risk_backtest_decimal_context():
        p_val = pure_decimal_exp(-stat / _TWO)
        if p_val > _ONE:
            return _ONE
        if p_val < _ZERO:
            return _ZERO
        return p_val


def standard_normal_two_sided_pvalue(z_stat: Decimal) -> Decimal:
    """Exact pure-Decimal `P(|Z| >= |z_stat|) = 2 * Phi(-|z_stat|)`."""
    with isolated_risk_backtest_decimal_context():
        p_val = _TWO * standard_normal_cdf(-abs(z_stat))
        if p_val > _ONE:
            return _ONE
        if p_val < _ZERO:
            return _ZERO
        return p_val


def binomial_cdf_le(*, n: int, k: int, p: Decimal) -> Decimal:
    """Exact pure-Decimal cumulative binomial `P(Binomial(n, p) <= k)` via log-PMF."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise RiskStatisticalError("Binomial n must be integer >= 1.")
    if isinstance(k, bool) or not isinstance(k, int):
        raise RiskStatisticalError("Binomial k must be an integer.")
    if p <= _ZERO or p >= _ONE:
        raise RiskStatisticalError(f"Binomial probability p must lie in (0, 1); got {p}.")
    if k < 0:
        return _ZERO
    if k >= n:
        return _ONE

    # Use normal approximation only beyond MAX_BINOMIAL_EXACT_N to keep runtime bounded
    if n > MAX_BINOMIAL_EXACT_N:
        with isolated_risk_backtest_decimal_context():
            mean = Decimal(n) * p
            var = mean * (_ONE - p)
            sd = pure_decimal_sqrt(var, field_name="binomial_sd")
            z = (Decimal(k) + Decimal("0.5") - mean) / sd
            cdf = standard_normal_cdf(z)
            return min(_ONE, max(_ZERO, cdf))

    # Flip tail when summing upper complement saves iterations
    if k > n // 2:
        complement = binomial_cdf_le(n=n, k=n - k - 1, p=_ONE - p)
        with isolated_risk_backtest_decimal_context():
            res = _ONE - complement
            return min(_ONE, max(_ZERO, res))

    with isolated_risk_backtest_decimal_context():
        q = _ONE - p
        ln_p = pure_decimal_ln(p, field_name="p")
        ln_q = pure_decimal_ln(q, field_name="1 - p")
        ln_odds = ln_p - ln_q
        ln_pmf = Decimal(n) * ln_q
        log_probs: list[Decimal] = [ln_pmf]
        max_lp = ln_pmf
        for i in range(k):
            ln_pmf = (
                ln_pmf
                + pure_decimal_ln(Decimal(n - i), field_name="n_minus_i")
                - pure_decimal_ln(Decimal(i + 1), field_name="i_plus_1")
                + ln_odds
            )
            log_probs.append(ln_pmf)
            if ln_pmf > max_lp:
                max_lp = ln_pmf
        # Sum probabilities scaled by exp(max_lp) to avoid underflow when n is large
        scaled_sum = _ZERO
        for lp in log_probs:
            scaled_sum += pure_decimal_exp(lp - max_lp)
        total = scaled_sum * pure_decimal_exp(max_lp)
        return min(_ONE, max(_ZERO, total))


def compute_risk_backtest_sha256(payload: object) -> str:
    """Compute canonical deterministic SHA-256 hex digest over normalized JSON payload."""
    return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()


def _check_decimal_bounds(dec: Decimal, field_name: str) -> Decimal:
    tup = dec.as_tuple()
    if len(tup.digits) > _MAX_SIGNIFICAND_DIGITS:
        raise RiskBacktestResourceLimitError(
            f"{field_name} exceeds max precision ({_MAX_SIGNIFICAND_DIGITS} digits)."
        )
    exp = tup.exponent
    if not isinstance(exp, int) or abs(exp + len(tup.digits) - 1) > _MAX_ABS_EXP:
        raise RiskBacktestResourceLimitError(f"{field_name} magnitude exceeds supported bounds.")
    return _ZERO if dec == _ZERO else dec


def validate_risk_bool(value: object, field_name: str) -> bool:
    """Validate strict bool rejecting int/str coercion."""
    if not isinstance(value, bool):
        raise RiskBacktestValidationError(f"{field_name} must be bool, not {type(value).__name__}.")
    return value


def validate_risk_int(
    value: object,
    field_name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate strict int excluding bool within inclusive optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RiskBacktestValidationError(f"{field_name} must be int, not {type(value).__name__}.")
    if minimum is not None and value < minimum:
        raise RiskBacktestValidationError(f"{field_name} must be >= {minimum}; got {value}.")
    if maximum is not None and value > maximum:
        raise RiskBacktestResourceLimitError(f"{field_name} must be <= {maximum}; got {value}.")
    return value


def validate_risk_id(value: object, field_name: str, *, max_length: int = 128) -> str:
    """Validate non-blank identifier without control characters."""
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise RiskBacktestValidationError(str(exc)) from exc
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise RiskBacktestValidationError(f"{field_name} contains disallowed control characters.")
    if len(cleaned) > max_length:
        raise RiskBacktestResourceLimitError(
            f"{field_name} length ({len(cleaned)}) exceeds max ({max_length})."
        )
    return cleaned


def validate_risk_optional_id(
    value: object, field_name: str, *, max_length: int = 256
) -> str | None:
    """Validate optional identifier cleanly."""
    if value is None:
        return None
    return validate_risk_id(value, field_name, max_length=max_length)


def validate_risk_currency(value: object, field_name: str = "currency") -> str:
    """Validate strict 3-letter uppercase ISO currency code."""
    try:
        return validate_currency_code(value, field_name)
    except Exception as exc:
        raise RiskBacktestValidationError(str(exc)) from exc


def validate_risk_utc(value: object, field_name: str) -> datetime:
    """Validate timezone-aware timestamp normalized to UTC inside `[1970, 2100]`."""
    try:
        ts = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise RiskBacktestValidationError(str(exc)) from exc
    if ts < _MIN_UTC or ts > _MAX_UTC:
        raise RiskBacktestValidationError(
            f"{field_name} timestamp {ts.isoformat()} out of bounds [1970, 2100]."
        )
    return ts


def validate_risk_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite strict Decimal rejecting float, bool, NaN and Infinity."""
    try:
        dec = coerce_strict_decimal(value, field_name)
    except Exception as exc:
        raise RiskBacktestValidationError(str(exc)) from exc
    try:
        return _check_decimal_bounds(dec, field_name)
    except DecimalException as exc:
        raise RiskBacktestError(str(exc)) from exc


def validate_risk_non_negative_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal `>= 0`."""
    dec = validate_risk_decimal(value, field_name)
    if dec < _ZERO:
        raise RiskBacktestValidationError(f"{field_name} must be >= 0; got {dec}.")
    return dec


def validate_risk_positive_decimal(value: object, field_name: str) -> Decimal:
    """Validate finite Decimal `> 0`."""
    dec = validate_risk_decimal(value, field_name)
    if dec <= _ZERO:
        raise RiskBacktestValidationError(f"{field_name} must be > 0; got {dec}.")
    return dec


def validate_risk_confidence(value: object, field_name: str = "confidence_level") -> Decimal:
    """Validate strict tail confidence level in `(0, 1)`."""
    alpha = validate_risk_decimal(value, field_name)
    if alpha <= _ZERO or alpha >= _ONE:
        raise RiskBacktestValidationError(f"{field_name} must lie strictly in (0, 1); got {alpha}.")
    return alpha


def freeze_risk_metadata(value: object, field_name: str = "metadata") -> Mapping[str, str]:
    """Validate and freeze string metadata mapping cleanly."""
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise RiskBacktestValidationError(f"{field_name} must be a mapping.")
    cleaned: dict[str, str] = {}
    for k, v in sorted(value.items(), key=lambda p: str(p[0])):
        ck = validate_risk_id(k, f"{field_name}.key", max_length=128)
        cv = validate_risk_id(v, f"{field_name}[{ck}]", max_length=512)
        cleaned[ck] = cv
    return MappingProxyType(cleaned)

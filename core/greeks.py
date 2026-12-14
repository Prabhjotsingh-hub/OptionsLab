"""Analytical Black-Scholes-Merton (BSM) Option Greeks Engine (Phase 5.2).

Implements pure-Decimal certified-interval numerical evaluation for European-style
non-dividend-paying option Greeks without binary floating-point arithmetic,
`Context.ln()`, `Context.exp()`, or external numerical dependencies:

Public APIs:
- `standard_normal_pdf`
- `calculate_bsm_greeks`
- `calculate_delta`
- `calculate_gamma`
- `calculate_theta`
- `calculate_vega`
- `calculate_rho`
- `calculate_bsm_contract_greeks`
- `calculate_position_greeks`

Numerical design highlights:
- Arbitrary-exponent scaled interval arithmetic (`_SVal`) isolates caller Decimal
  contexts, prevents premature underflow/overflow on extreme intermediate terms
  (e.g., `exp(-r*T)` or `phi(d1)` tails multiplied by large financial scale factors),
  and avoids exponent-overflowing `sigma**2` in `d1` evaluation.
- Near-ATM `ln(S/K)` preserves aligned differences and uses exact tuple exponent
  factoring (`S/K = m * 10^e`) before ratio division.
- Normal CDF `N(x)` combines alternating Taylor series with uniform interval
  monotonicity bounds in the central region (`|x / sqrt(2)| < 15`) and a
  positive directed-interval modified Lentz continued fraction in the tail
  (`|x / sqrt(2)| >= 15`), retaining sub-representable tail probabilities inside
  `_SVal` until final combination and strict 28-digit `ROUND_HALF_EVEN` midpoint
  resolution across an adaptive precision ladder `(200, 500, 1000, 2200)`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Clamped,
    Context,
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
)
from functools import lru_cache

from core.enums import OptionType, PositionDirection
from core.exceptions import DomainValidationError, PricingCalculationError
from core.models.greeks import (
    BsmGreeksResult,
    PositionGreeksResult,
    _validate_positive_greek_decimal,
    _validate_strict_greek_decimal,
)
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.payoff import validate_european_contract
from core.validators import CALCULATION_DECIMAL_PRECISION

__all__ = [
    "calculate_bsm_contract_greeks",
    "calculate_bsm_greeks",
    "calculate_delta",
    "calculate_gamma",
    "calculate_position_greeks",
    "calculate_rho",
    "calculate_theta",
    "calculate_vega",
    "standard_normal_pdf",
]

_PUBLIC_PRECISION: int = CALCULATION_DECIMAL_PRECISION
_PUBLIC_DECIMAL_EMIN: int = -999_999
_PUBLIC_DECIMAL_EMAX: int = 999_999
_PUBLIC_ETINY: int = _PUBLIC_DECIMAL_EMIN - (_PUBLIC_PRECISION - 1)
_PRECISION_LADDER: tuple[int, ...] = (200, 500, 1000, 2200)
_MAX_LENTZ_ITERATIONS: int = 6_000
_MIN_TAIL_SPLIT_U: int = 15
_MAX_EXP_INPUT_MAG = Decimal("1e9")
_SAFE_SIGMA_SQ_EXP: int = 200_000

_ZERO = Decimal("0.00")
_ONE = Decimal("1")
_TWO = Decimal("2")
_THREE = Decimal("3")
_FOUR = Decimal("4")

_ENGINE_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: True,
    DivisionByZero: True,
    Overflow: True,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}


def _tail_split_u(prec: int) -> Decimal:
    """Choose precision-balanced central/tail crossover `u_split ~ ceil(sqrt(prec))`."""
    k = _MIN_TAIL_SPLIT_U
    while k * k < prec:
        k += 1
    return Decimal(k)


def _material_err_abs(err_m: Decimal, err_e: int, min_useful_exp: int) -> Decimal:
    """Materialize non-negative `_SVal` error safely bounded against extreme negative exponents."""
    if err_m <= 0:
        return Decimal("0")
    if err_e < min_useful_exp - 20:
        return Decimal((0, (1,), max(min_useful_exp - 10, MIN_EMIN)))
    return _ce(max(120, len(err_m.as_tuple().digits) + 20)).scaleb(err_m, Decimal(err_e))


class _RetryHigherPrecisionError(Exception):
    """Internal control-flow signal requesting escalation along `_PRECISION_LADDER`."""


def _he(prec: int) -> Context:
    return Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_ENGINE_TRAPS,
    )


def _fl(prec: int) -> Context:
    return Context(
        prec=prec,
        rounding=ROUND_FLOOR,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_ENGINE_TRAPS,
    )


def _ce(prec: int) -> Context:
    return Context(
        prec=prec,
        rounding=ROUND_CEILING,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_ENGINE_TRAPS,
    )


def _ce_sum(ctx: Context, *terms: Decimal) -> Decimal:
    acc = Decimal("0")
    for term in terms:
        if term != 0:
            acc = ctx.add(acc, term)
    return acc


def _half_ulp_hi(x: Decimal, prec: int) -> Decimal:
    return Decimal("0") if x == 0 else Decimal((0, (5,), x.adjusted() - prec))


def _sqrt_lo_exact(a: Decimal, prec: int) -> Decimal:
    """Return directed lower bound <= sqrt(a), compensating Python sqrt always using HALF_EVEN."""
    if a == 0:
        return Decimal("0")
    s = _he(prec).sqrt(a)
    c2 = _he(max(2 * prec + 20, len(a.as_tuple().digits) + 20))
    return s if c2.multiply(s, s) <= a else _fl(prec).next_minus(s)


def _sqrt_hi_exact(a: Decimal, prec: int) -> Decimal:
    """Return directed upper bound >= sqrt(a), compensating Python sqrt always using HALF_EVEN."""
    if a == 0:
        return Decimal("0")
    s = _he(prec).sqrt(a)
    c2 = _he(max(2 * prec + 20, len(a.as_tuple().digits) + 20))
    return s if c2.multiply(s, s) >= a else _ce(prec).next_plus(s)


# ---------------------------------------------------------------------------
# Scaled arbitrary-exponent interval arithmetic (_SVal)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SVal:
    """Normalized value `m * 10^e` paired with non-negative error `err_m * 10^err_e`."""

    m: Decimal
    e: int
    err_m: Decimal = Decimal("0")
    err_e: int = 0

    def is_zero(self) -> bool:
        return self.m == 0


def _norm_dec_pair(m: Decimal, e: int, prec: int) -> tuple[Decimal, int, Decimal, int]:
    if m == 0:
        return Decimal("0"), 0, Decimal("0"), 0
    adj = m.adjusted()
    c = _he(prec)
    mn = c.scaleb(c.plus(m), Decimal(-adj))
    if len(m.as_tuple().digits) <= prec:
        return mn, e + adj, Decimal("0"), 0
    return mn, e + adj, Decimal("5"), e + adj - prec


def _norm_err(em: Decimal, ee: int) -> tuple[Decimal, int]:
    if em <= 0:
        return Decimal("0"), 0
    adj = em.adjusted()
    c = _ce(60)
    return c.scaleb(c.plus(em), Decimal(-adj)), ee + adj


def _s_add_err(em1: Decimal, ee1: int, em2: Decimal, ee2: int) -> tuple[Decimal, int]:
    if em1 <= 0:
        return _norm_err(em2, ee2)
    if em2 <= 0:
        return _norm_err(em1, ee1)
    c = _ce(80)
    if ee1 >= ee2:
        gap = ee1 - ee2
        if gap > 75:
            return _norm_err(c.add(em1, Decimal("1e-70")), ee1)
        return _norm_err(c.add(em1, c.scaleb(em2, Decimal(-gap))), ee1)
    gap = ee2 - ee1
    if gap > 75:
        return _norm_err(c.add(em2, Decimal("1e-70")), ee2)
    return _norm_err(c.add(em2, c.scaleb(em1, Decimal(-gap))), ee2)


def _s_mul_err(em1: Decimal, ee1: int, em2: Decimal, ee2: int) -> tuple[Decimal, int]:
    if em1 <= 0 or em2 <= 0:
        return Decimal("0"), 0
    return _norm_err(_ce(80).multiply(em1, em2), ee1 + ee2)


def _s_from_dec(d: Decimal, prec: int) -> _SVal:
    return _SVal(*_norm_dec_pair(d, 0, prec))


def _s_from_interval(lo: Decimal, hi: Decimal, exp_shift: int, prec: int) -> _SVal:
    if lo > hi:
        raise PricingCalculationError(f"Inverted numerical enclosure interval [{lo}, {hi}].")
    if lo == 0 and hi == 0:
        return _SVal(Decimal("0"), 0, Decimal("0"), 0)
    p_w = max(prec + 60, len(lo.as_tuple().digits) + 40, len(hi.as_tuple().digits) + 40, 120)
    c_mid, c_ce = _he(p_w), _ce(120)
    mid = c_mid.divide(c_mid.add(lo, hi), _TWO)
    rad = max(c_ce.subtract(hi, mid).copy_abs(), c_ce.subtract(mid, lo).copy_abs())
    mn, en, rm, re = _norm_dec_pair(mid, exp_shift, prec)
    if rad == 0:
        return _SVal(mn, en, rm, re)
    em_r, ee_r = _norm_err(rad, exp_shift)
    if rm <= 0:
        return _SVal(mn, en, em_r, ee_r)
    return _SVal(mn, en, *_s_add_err(rm, re, em_r, ee_r))


def _s_neg(a: _SVal) -> _SVal:
    return _SVal(a.m.copy_negate() if a.m != 0 else Decimal("0"), a.e, a.err_m, a.err_e)


def _s_abs(a: _SVal) -> _SVal:
    return _SVal(a.m.copy_abs(), a.e, a.err_m, a.err_e)


def _s_to_decimal_exact_or_wide(a: _SVal) -> Decimal:
    """Reconstruct center `a.m * 10^a.e` via exact Decimal tuple shift (never truncates digits)."""
    if a.is_zero():
        return Decimal("0")
    tm = a.m.as_tuple()
    return Decimal((tm.sign, tm.digits, int(tm.exponent) + a.e))


def _s_mul(a: _SVal, b: _SVal, prec: int) -> _SVal:
    e1m, e1e = _s_mul_err(a.m.copy_abs(), a.e, b.err_m, b.err_e)
    e2m, e2e = _s_mul_err(b.m.copy_abs(), b.e, a.err_m, a.err_e)
    e3m, e3e = _s_mul_err(a.err_m, a.err_e, b.err_m, b.err_e)
    erm, ere = _s_add_err(*_s_add_err(e1m, e1e, e2m, e2e), e3m, e3e)
    if a.is_zero() or b.is_zero():
        return _SVal(Decimal("0"), 0, erm, ere)
    prod = _he(prec).multiply(a.m, b.m)
    mn, en, _, _ = _norm_dec_pair(prod, a.e + b.e, prec)
    return _SVal(mn, en, *_s_add_err(erm, ere, Decimal("5"), en - prec))


def _s_div(a: _SVal, b: _SVal, prec: int) -> _SVal:
    if b.is_zero():
        raise PricingCalculationError("Division by zero encountered in analytical Greeks.")
    if b.err_m > 0:
        gap = b.e - b.err_e
        if gap < -1:
            raise _RetryHigherPrecisionError("Divisor uncertainty interval spans zero.")
        err_sh = _ce(80).scaleb(b.err_m, Decimal(-gap)) if gap <= 75 else Decimal("1e-70")
        b_lo_m = _fl(80).subtract(b.m.copy_abs(), err_sh)
        if b_lo_m <= 0:
            raise _RetryHigherPrecisionError("Divisor uncertainty interval reaches zero.")
    else:
        b_lo_m = b.m.copy_abs()
    q = _he(prec).divide(a.m, b.m)
    mn, en, _, _ = _norm_dec_pair(q, a.e - b.e, prec)
    q_abs_m, q_abs_e = (
        (Decimal("0"), 0) if a.is_zero() else _s_add_err(mn.copy_abs(), en, Decimal("5"), en - prec)
    )
    num_m, num_e = _s_add_err(a.err_m, a.err_e, *_s_mul_err(q_abs_m, q_abs_e, b.err_m, b.err_e))
    div_em, div_ee = _norm_err(_ce(80).divide(num_m, b_lo_m), num_e - b.e)
    tot_em, tot_ee = (
        _s_add_err(div_em, div_ee, Decimal("5"), en - prec) if not a.is_zero() else (div_em, div_ee)
    )
    return _SVal(mn, en, tot_em, tot_ee)


def _s_sqrt(a: _SVal, prec: int) -> _SVal:
    if a.is_zero():
        if a.err_m <= 0:
            return _SVal(Decimal("0"), 0, Decimal("0"), 0)
        raise _RetryHigherPrecisionError("Square root interval at zero has unbounded derivative.")
    if a.m < 0:
        raise PricingCalculationError("Square root of negative quantity in analytical Greeks.")
    if a.err_m > 0:
        gap = a.e - a.err_e
        if gap < -1:
            raise _RetryHigherPrecisionError("Square root interval contains negative numbers.")
        err_sh = _ce(80).scaleb(a.err_m, Decimal(-gap)) if gap <= 75 else Decimal("1e-70")
        a_lo_m = _fl(80).subtract(a.m, err_sh)
        if a_lo_m <= 0:
            raise _RetryHigherPrecisionError("Square root interval touches zero.")
    else:
        a_lo_m = a.m
    shift = a.e % 2
    even_e = a.e - shift
    c = _he(prec)
    s_raw = c.sqrt(c.scaleb(a.m, Decimal(shift)))
    mn, en_rel, _, _ = _norm_dec_pair(s_raw, even_e // 2, prec)
    if a.err_m <= 0:
        return _SVal(mn, en_rel, Decimal("5"), en_rel - prec)
    s_lo_a = _sqrt_lo_exact(_fl(80).scaleb(a_lo_m, Decimal(shift)), 80)
    s_lo_hat = _sqrt_lo_exact(_fl(80).scaleb(a.m, Decimal(shift)), 80)
    denom_lo = _fl(80).add(s_lo_a, s_lo_hat)
    prop_m, prop_e = _norm_err(_ce(80).divide(a.err_m, denom_lo), a.err_e - (even_e // 2))
    return _SVal(mn, en_rel, *_s_add_err(prop_m, prop_e, Decimal("5"), en_rel - prec))


def _s_add(a: _SVal, b: _SVal, prec: int) -> _SVal:
    if a.is_zero() and b.is_zero():
        return _SVal(Decimal("0"), 0, *_s_add_err(a.err_m, a.err_e, b.err_m, b.err_e))
    if a.is_zero():
        return _SVal(b.m, b.e, *_s_add_err(a.err_m, a.err_e, b.err_m, b.err_e))
    if b.is_zero():
        return _SVal(a.m, a.e, *_s_add_err(a.err_m, a.err_e, b.err_m, b.err_e))
    if a.e < b.e:
        a, b = b, a
    gap = a.e - b.e
    if gap > prec + 25:
        tail_m, tail_e = _s_add_err(b.m.copy_abs(), b.e, b.err_m, b.err_e)
        return _SVal(a.m, a.e, *_s_add_err(a.err_m, a.err_e, tail_m, tail_e))
    c_hi = _he(prec + 30 + gap)
    raw = c_hi.add(c_hi.scaleb(a.m, Decimal(gap)), b.m)
    if raw == 0:
        return _SVal(Decimal("0"), 0, *_s_add_err(a.err_m, a.err_e, b.err_m, b.err_e))
    mn, en, _, _ = _norm_dec_pair(raw, b.e, prec)
    return _SVal(
        mn,
        en,
        *_s_add_err(*_s_add_err(a.err_m, a.err_e, b.err_m, b.err_e), Decimal("5"), en - prec),
    )


# ---------------------------------------------------------------------------
# Pure-Decimal certified elementary constants (Machin pi and ln(2), ln(10))
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _machin_pi_interval(prec: int) -> tuple[Decimal, Decimal]:
    """Enclose `pi` via second-order Machin `4 * (4*atan(1/5) - atan(1/239))`."""
    p_hi = prec + 40
    c_hi, c_ce = _he(p_hi), _ce(120)

    def _atan_enc(denom: int) -> tuple[Decimal, Decimal]:
        inv = c_hi.divide(_ONE, Decimal(denom))
        e_inv = _half_ulp_hi(inv, p_hi) if denom != 5 else Decimal("0")
        inv2 = c_hi.multiply(inv, inv)
        e_inv2 = (
            _ce_sum(
                c_ce,
                c_ce.multiply(_TWO, c_ce.multiply(inv, e_inv)),
                c_ce.multiply(e_inv, e_inv),
                _half_ulp_hi(inv2, p_hi),
            )
            if e_inv != 0
            else Decimal("0")
        )
        t, e_t, tot, e_tot, k = inv, e_inv, inv, e_inv, 1
        tol = Decimal((0, (1,), -(prec + 32)))
        while True:
            t_old_abs, e_t_old = t.copy_abs(), e_t
            t = c_hi.multiply(c_hi.copy_negate(t), inv2)
            e_t = _ce_sum(
                c_ce,
                c_ce.multiply(t_old_abs, e_inv2),
                c_ce.multiply(inv2, e_t_old),
                c_ce.multiply(e_t_old, e_inv2),
                _half_ulp_hi(t, p_hi),
            )
            s = c_hi.divide(t, Decimal(2 * k + 1))
            e_s = _ce_sum(c_ce, c_ce.divide(e_t, Decimal(2 * k + 1)), _half_ulp_hi(s, p_hi))
            if c_ce.add(s.copy_abs(), e_s) <= tol:
                return tot, _ce_sum(c_ce, e_tot, s.copy_abs(), e_s)
            tot = c_hi.add(tot, s)
            e_tot = _ce_sum(c_ce, e_tot, e_s, _half_ulp_hi(tot, p_hi))
            k += 1

    a5, ea5 = _atan_enc(5)
    a239, ea239 = _atan_enc(239)
    t1 = c_hi.multiply(_FOUR, a5)
    e1 = _ce_sum(c_ce, c_ce.multiply(_FOUR, ea5), _half_ulp_hi(t1, p_hi))
    df = c_hi.subtract(t1, a239)
    ed = _ce_sum(c_ce, e1, ea239, _half_ulp_hi(df, p_hi))
    pi_e = c_hi.multiply(_FOUR, df)
    epi = _ce_sum(c_ce, c_ce.multiply(_FOUR, ed), _half_ulp_hi(pi_e, p_hi))
    return _fl(prec).subtract(pi_e, epi), _ce(prec).add(pi_e, epi)


@lru_cache(maxsize=16)
def _ln2_ln10_intervals(prec: int) -> tuple[tuple[Decimal, Decimal], tuple[Decimal, Decimal]]:
    """Enclose `(ln(2), ln(10))` via `(1/5, 1/7, 1/9)` atanh Machin identities."""
    p_hi = prec + 40
    c_fl, c_ce = _fl(p_hi), _ce(p_hi)

    def _atanh_inv(denom: int) -> tuple[Decimal, Decimal]:
        d, d2 = Decimal(denom), Decimal(denom * denom)
        inv_lo, inv_hi = c_fl.divide(_ONE, d), c_ce.divide(_ONE, d)
        inv2_lo, inv2_hi = c_fl.divide(_ONE, d2), c_ce.divide(_ONE, d2)
        pw_lo, pw_hi, s_lo, s_hi, k = inv_lo, inv_hi, Decimal("0"), Decimal("0"), 0
        tol = Decimal((0, (1,), -(p_hi - 8)))
        denom_g = c_fl.subtract(_ONE, inv2_hi)
        while True:
            odd = Decimal(2 * k + 1)
            t_lo, t_hi = c_fl.divide(pw_lo, odd), c_ce.divide(pw_hi, odd)
            if t_hi <= tol:
                return s_lo, c_ce.add(s_hi, c_ce.divide(t_hi, denom_g))
            s_lo, s_hi = c_fl.add(s_lo, t_lo), c_ce.add(s_hi, t_hi)
            pw_lo, pw_hi = c_fl.multiply(pw_lo, inv2_lo), c_ce.multiply(pw_hi, inv2_hi)
            k += 1

    l5, h5 = _atanh_inv(5)
    l7, h7 = _atanh_inv(7)
    l9, h9 = _atanh_inv(9)
    ln2_lo = c_fl.multiply(_TWO, c_fl.add(l5, l7))
    ln2_hi = c_ce.multiply(_TWO, c_ce.add(h5, h7))
    ln10_lo = c_fl.add(c_fl.multiply(_THREE, ln2_lo), c_fl.multiply(_TWO, l9))
    ln10_hi = c_ce.add(c_ce.multiply(_THREE, ln2_hi), c_ce.multiply(_TWO, h9))
    return (_fl(prec).plus(ln2_lo), _ce(prec).plus(ln2_hi)), (
        _fl(prec).plus(ln10_lo),
        _ce(prec).plus(ln10_hi),
    )


# ---------------------------------------------------------------------------
# Sign-aware atanh & exponent-factored endpoint-reduced ln(S / K)
# ---------------------------------------------------------------------------


def _z_point_bounds(w: Decimal, p_w: int) -> tuple[Decimal, Decimal]:
    """Sign-aware directed interval enclosing `z = (w - 1) / (w + 1)` for `w > 0`."""
    c_fl, c_ce = _fl(p_w), _ce(p_w)
    if w == _ONE:
        return Decimal("0"), Decimal("0")
    n_lo, n_hi = c_fl.subtract(w, _ONE), c_ce.subtract(w, _ONE)
    d_lo, d_hi = c_fl.add(w, _ONE), c_ce.add(w, _ONE)
    if w > _ONE:
        return c_fl.divide(n_lo, d_hi), c_ce.divide(n_hi, d_lo)
    return c_fl.divide(n_lo, d_lo), min(Decimal("0"), c_ce.divide(n_hi, d_hi))


def _two_atanh_nonneg_interval(
    u_lo: Decimal, u_hi: Decimal, p_w: int, tol_exp: int
) -> tuple[Decimal, Decimal]:
    """Enclose `2 * atanh(u)` on `0 <= u_lo <= u_hi < 1` via strictly non-negative arithmetic."""
    if u_hi == 0:
        return Decimal("0"), Decimal("0")
    c_fl, c_ce = _fl(p_w), _ce(p_w)
    tol = Decimal((0, (1,), tol_exp))

    if u_lo == 0:
        s_lo = Decimal("0")
    else:
        u2_lo = c_fl.multiply(u_lo, u_lo)
        pw, s_lo, k = u_lo, Decimal("0"), 0
        while True:
            t_k = c_fl.divide(pw, Decimal(2 * k + 1))
            if t_k <= tol:
                break
            s_lo = c_fl.add(s_lo, t_k)
            pw = c_fl.multiply(pw, u2_lo)
            k += 1

    u2_hi = c_ce.multiply(u_hi, u_hi)
    one_minus_u2_lo = c_fl.subtract(_ONE, u2_hi)
    if one_minus_u2_lo <= 0:
        raise _RetryHigherPrecisionError("atanh argument too close to 1.")
    pw, s_hi, k = u_hi, Decimal("0"), 0
    while True:
        t_k = c_ce.divide(pw, Decimal(2 * k + 1))
        if t_k <= tol:
            s_hi = c_ce.add(s_hi, c_ce.divide(t_k, one_minus_u2_lo))
            break
        s_hi = c_ce.add(s_hi, t_k)
        pw = c_ce.multiply(pw, u2_hi)
        k += 1

    return c_fl.multiply(_TWO, s_lo), c_ce.multiply(_TWO, s_hi)


def _eval_two_atanh_z_interval(
    z_lo: Decimal, z_hi: Decimal, prec: int, p_w: int
) -> tuple[Decimal, Decimal]:
    max_z = max(z_lo.copy_abs(), z_hi.copy_abs())
    if max_z == 0:
        return Decimal("0"), Decimal("0")
    tol_exp = max_z.adjusted() - (prec + 35)
    if z_lo >= 0:
        lo, hi = _two_atanh_nonneg_interval(z_lo, z_hi, p_w, tol_exp)
        return _fl(prec + 20).plus(lo), _ce(prec + 20).plus(hi)
    if z_hi <= 0:
        lp, hp = _two_atanh_nonneg_interval(z_hi.copy_negate(), z_lo.copy_negate(), p_w, tol_exp)
        return _fl(prec + 20).plus(hp.copy_negate()), _ce(prec + 20).plus(lp.copy_negate())
    _, h_neg = _two_atanh_nonneg_interval(Decimal("0"), z_lo.copy_negate(), p_w, tol_exp)
    _, h_pos = _two_atanh_nonneg_interval(Decimal("0"), z_hi, p_w, tol_exp)
    return _fl(prec + 20).plus(h_neg.copy_negate()), _ce(prec + 20).plus(h_pos)


def _aligned_span(a: Decimal, b: Decimal) -> int:
    ta, tb = a.as_tuple(), b.as_tuple()
    return (
        max(int(ta.exponent) + len(ta.digits) - 1, int(tb.exponent) + len(tb.digits) - 1)
        - min(int(ta.exponent), int(tb.exponent))
        + 1
    )


def _ln_ratio_sv(spot: Decimal, strike: Decimal, prec: int) -> _SVal:
    """Enclose exact `ln(spot / strike)` via exponent factoring before division."""
    if spot == strike:
        return _SVal(Decimal("0"), 0, Decimal("0"), 0)

    t_s, t_k = spot.as_tuple(), strike.as_tuple()
    e_s, e_k = spot.adjusted(), strike.adjusted()
    exp_diff = e_s - e_k

    if abs(exp_diff) <= 1:
        s_sc = Decimal((0, t_s.digits, int(t_s.exponent) - e_k))
        k_sc = Decimal((0, t_k.digits, int(t_k.exponent) - e_k))
        e10 = 0
        c_cmp = _he(max(len(t_s.digits), len(t_k.digits)) + 16)
        if (
            c_cmp.multiply(_TWO, k_sc)
            <= c_cmp.multiply(_THREE, s_sc)
            <= c_cmp.multiply(_FOUR, k_sc)
        ):
            p_diff = max(prec + 60, _aligned_span(s_sc, k_sc) + 16)
            diff = _he(p_diff).subtract(s_sc, k_sc)
            if diff == 0:
                return _SVal(Decimal("0"), 0, Decimal("0"), 0)
            p_sum = max(prec + 60, _aligned_span(s_sc, k_sc) + 16)
            d_lo, d_hi = _fl(p_sum).add(s_sc, k_sc), _ce(p_sum).add(s_sc, k_sc)
            p_z = prec + 60
            c_fl_z, c_ce_z = _fl(p_z), _ce(p_z)
            if diff > 0:
                z_lo, z_hi = c_fl_z.divide(diff, d_hi), c_ce_z.divide(diff, d_lo)
            else:
                z_lo, z_hi = c_fl_z.divide(diff, d_lo), min(Decimal("0"), c_ce_z.divide(diff, d_hi))
            ln_lo, ln_hi = _eval_two_atanh_z_interval(z_lo, z_hi, prec + 10, p_z)
            return _s_from_interval(ln_lo, ln_hi, 0, prec)
    else:
        e10 = exp_diff
        s_sc = Decimal((0, t_s.digits, 1 - len(t_s.digits)))
        k_sc = Decimal((0, t_k.digits, 1 - len(t_k.digits)))

    p_w = max(prec + 80, len(t_s.digits) + 40, len(t_k.digits) + 40)
    q_lo, q_hi = _fl(p_w).divide(s_sc, k_sc), _ce(p_w).divide(s_sc, k_sc)

    j = 0
    while q_lo > Decimal("1.42") or (q_hi > Decimal("1.42") and q_lo >= Decimal("1.40")):
        q_lo, q_hi = _fl(p_w).divide(q_lo, _TWO), _ce(p_w).divide(q_hi, _TWO)
        j += 1
    while q_hi < Decimal("0.70") or (q_lo < Decimal("0.70") and q_hi <= Decimal("0.71")):
        q_lo, q_hi = _fl(p_w).multiply(q_lo, _TWO), _ce(p_w).multiply(q_hi, _TWO)
        j -= 1

    z_lo, _ = _z_point_bounds(q_lo, p_w + 10)
    _, z_hi = _z_point_bounds(q_hi, p_w + 10)
    lnw_lo, lnw_hi = _eval_two_atanh_z_interval(z_lo, z_hi, p_w - 10, p_w + 10)
    (ln2_lo, ln2_hi), (ln10_lo, ln10_hi) = _ln2_ln10_intervals(p_w)

    def _scale_iv(c_int: int, lo: Decimal, hi: Decimal) -> tuple[Decimal, Decimal]:
        ci = Decimal(c_int)
        if c_int >= 0:
            return _fl(p_w).multiply(ci, lo), _ce(p_w).multiply(ci, hi)
        return _fl(p_w).multiply(ci, hi), _ce(p_w).multiply(ci, lo)

    t10_lo, t10_hi = _scale_iv(e10, ln10_lo, ln10_hi)
    t2_lo, t2_hi = _scale_iv(j, ln2_lo, ln2_hi)
    p_comb = prec + 30 + (abs(e10).bit_length() // 3 + 5 if e10 != 0 else 0)
    tot_lo = _fl(prec + 15).add(_fl(p_comb).plus(lnw_lo), _fl(p_comb).add(t10_lo, t2_lo))
    tot_hi = _ce(prec + 15).add(_ce(p_comb).plus(lnw_hi), _ce(p_comb).add(t10_hi, t2_hi))
    return _s_from_interval(tot_lo, tot_hi, 0, prec)


# ---------------------------------------------------------------------------
# Arbitrary-exponent exp(-u) via Machin range reduction + binary-halved Taylor
# ---------------------------------------------------------------------------


def _exp_neg_small_interval(y_lo: Decimal, y_hi: Decimal, prec: int) -> tuple[Decimal, Decimal]:
    if y_hi < 0 or y_lo > y_hi:
        raise PricingCalculationError("Invalid exponential reduction interval.")
    if y_hi == 0:
        return _ONE, _ONE
    p_hi = prec + 40
    c_hi, c_fl_hi, c_ce_hi, err_ctx = _he(p_hi), _fl(p_hi), _ce(p_hi), _ce(120)
    m = 0
    pow2 = _ONE
    while c_ce_hi.divide(y_hi, pow2) > Decimal("0.5"):
        m += 1
        pow2 = Decimal(1 << m)

    def _eval_pt(z_pt: Decimal) -> tuple[Decimal, Decimal]:
        if z_pt == 0:
            return _ONE, _ONE
        term, e_term, tot, e_tot, k = _ONE, Decimal("0"), _ONE, Decimal("0"), 0
        tol = Decimal((0, (1,), -(prec + 25)))
        while True:
            k += 1
            prod = c_hi.multiply(c_hi.copy_negate(term), z_pt)
            e_prod = _ce_sum(err_ctx, err_ctx.multiply(e_term, z_pt), _half_ulp_hi(prod, p_hi))
            term = c_hi.divide(prod, Decimal(k))
            e_term = _ce_sum(err_ctx, err_ctx.divide(e_prod, Decimal(k)), _half_ulp_hi(term, p_hi))
            rem_ub = err_ctx.add(term.copy_abs(), e_term)
            if rem_ub <= tol:
                e_fin = err_ctx.add(e_tot, rem_ub)
                break
            tot = c_hi.add(tot, term)
            e_tot = _ce_sum(err_ctx, e_tot, e_term, _half_ulp_hi(tot, p_hi))
        return c_fl_hi.subtract(tot, e_fin), c_ce_hi.add(tot, e_fin)

    lo_s, _ = _eval_pt(c_ce_hi.divide(y_hi, pow2))
    _, hi_s = _eval_pt(c_fl_hi.divide(y_lo, pow2))
    for _ in range(m):
        lo_s = c_fl_hi.multiply(lo_s, lo_s)
        hi_s = c_ce_hi.multiply(hi_s, hi_s)
    return _fl(prec + 20).plus(lo_s), _ce(prec + 20).plus(hi_s)


def _exp_any_interval(a_lo: Decimal, a_hi: Decimal, prec: int) -> tuple[Decimal, Decimal]:
    if a_hi <= 0:
        return _exp_neg_small_interval(a_hi.copy_negate(), a_lo.copy_negate(), prec)
    p_w = prec + 30
    if a_lo >= 0:
        el, eh = _exp_neg_small_interval(a_lo, a_hi, prec + 10)
        return _fl(p_w).divide(_ONE, eh), _ce(p_w).divide(_ONE, el)
    el_neg, _ = _exp_neg_small_interval(Decimal("0"), a_lo.copy_negate(), prec + 10)
    el_pos, _ = _exp_neg_small_interval(Decimal("0"), a_hi, prec + 10)
    return el_neg, _ce(p_w).divide(_ONE, el_pos)


def _s_exp_neg(u: _SVal, prec: int) -> _SVal:
    """Evaluate `exp(-u)` as a scaled `_SVal` without premature underflow/overflow."""
    if u.is_zero() and u.err_m == 0:
        return _SVal(_ONE, 0, Decimal("0"), 0)

    # Guard astronomically large exponential inputs beyond 1e9 (exp(-1e9) < 10^-4.34e8)
    # strictly in relative normalized exponent form so arbitrary u.e never overflows scaleb.
    if u.e >= 9:
        if u.err_m <= 0:
            if u.m > 0:
                return _s_from_interval(Decimal("0"), _ONE, -10_000_000, prec)
            raise PricingCalculationError("Exponential factor overflows supported numerical range.")
        gap_u = u.e - u.err_e
        if gap_u >= 2:
            err_rel = _ce(30).scaleb(u.err_m, Decimal(-gap_u)) if gap_u <= 40 else Decimal("1e-35")
            mag_lo = _fl(30).subtract(u.m.copy_abs(), err_rel)
            if mag_lo >= _ONE or (u.e > 9 and mag_lo >= Decimal("0.1")):
                if u.m > 0:
                    return _s_from_interval(Decimal("0"), _ONE, -10_000_000, prec)
                raise PricingCalculationError(
                    "Exponential factor overflows supported numerical range."
                )
    if u.err_m > 0 and u.err_e >= 9:
        raise _RetryHigherPrecisionError(
            "Exponential input uncertainty exponent exceeds single-pass reduction range."
        )

    tu = u.m.as_tuple()
    u_val = Decimal((tu.sign, tu.digits, int(tu.exponent) + u.e))
    extra_k10 = max(0, u.e) + 20
    p_ln = max(prec + 80 + extra_k10, len(tu.digits) + 40)
    err_d = _material_err_abs(u.err_m, u.err_e, u.e - p_ln)
    u_lo, u_hi = _fl(p_ln).subtract(u_val, err_d), _ce(p_ln).add(u_val, err_d)
    _, (ln10_lo, ln10_hi) = _ln2_ln10_intervals(p_ln)
    k10 = int(
        _he(40)
        .divide(
            _he(40).plus(u_val),
            _he(p_ln).divide(_he(p_ln).add(ln10_lo, ln10_hi), _TWO),
        )
        .to_integral_value()
    )
    kc = Decimal(k10)
    kl_lo, kl_hi = (
        (_fl(p_ln).multiply(kc, ln10_lo), _ce(p_ln).multiply(kc, ln10_hi))
        if k10 >= 0
        else (_fl(p_ln).multiply(kc, ln10_hi), _ce(p_ln).multiply(kc, ln10_lo))
    )
    rem_lo, rem_hi = _fl(p_ln).subtract(u_lo, kl_hi), _ce(p_ln).subtract(u_hi, kl_lo)
    if _ce(40).subtract(rem_hi, rem_lo) > Decimal("20"):
        raise _RetryHigherPrecisionError(
            "Exponential remainder interval too wide at current precision."
        )
    el, eh = _exp_any_interval(rem_hi.copy_negate(), rem_lo.copy_negate(), prec + 10)
    return _s_from_interval(el, eh, -k10, prec)


# ---------------------------------------------------------------------------
# Normal PDF & Certified Central/Tail Normal CDF returning _SVal
# ---------------------------------------------------------------------------


def _norm_pdf_sv(x: _SVal, prec: int) -> _SVal:
    """Evaluate standard normal PDF `exp(-x^2 / 2) / sqrt(2 * pi)` as `_SVal`."""
    pi_lo, pi_hi = _machin_pi_interval(prec + 40)
    two_pi_lo = _fl(prec + 40).multiply(_TWO, pi_lo)
    two_pi_hi = _ce(prec + 40).multiply(_TWO, pi_hi)
    s2pi_lo = _sqrt_lo_exact(two_pi_lo, prec + 30)
    s2pi_hi = _sqrt_hi_exact(two_pi_hi, prec + 30)
    inv_s2pi_lo = _fl(prec + 25).divide(_ONE, s2pi_hi)
    inv_s2pi_hi = _ce(prec + 25).divide(_ONE, s2pi_lo)
    inv_s2pi_sv = _s_from_interval(inv_s2pi_lo, inv_s2pi_hi, 0, prec)

    if x.is_zero() and x.err_m == 0:
        return inv_s2pi_sv

    x_sq = _s_mul(x, x, prec + 20)
    half_x2 = _s_div(x_sq, _SVal(_TWO, 0), prec + 20)
    exp_sv = _s_exp_neg(half_x2, prec)
    return _s_mul(inv_s2pi_sv, exp_sv, prec)


def _phi_mvt_bound(x_min: Decimal, x_err_abs: Decimal, prec: int) -> Decimal:
    """Compute rigorous upper bound `phi_ub(x_min) * x_err_abs` with exact `sqrt(2*pi)` constant."""
    pi_lo, _ = _machin_pi_interval(max(120, prec))
    s2pi_lo = _sqrt_lo_exact(_fl(120).multiply(_TWO, pi_lo), 120)
    inv_s2pi_hi = _ce(120).divide(_ONE, s2pi_lo)
    if x_min < _TWO:
        return _ce(120).multiply(inv_s2pi_hi, x_err_abs)
    half_xm2 = _s_div(_s_from_dec(_fl(120).multiply(x_min, x_min), 120), _SVal(_TWO, 0), 120)
    ex = _s_exp_neg(half_xm2, 80)
    ex_hi = _ce(120).add(
        _ce(120).scaleb(ex.m, Decimal(ex.e)),
        _ce(120).scaleb(ex.err_m, Decimal(ex.err_e)) if ex.err_m > 0 else Decimal("0"),
    )
    return _ce(120).multiply(_ce(120).multiply(inv_s2pi_hi, ex_hi), x_err_abs)


def _s_cdf_central_enclosed(x: _SVal, prec: int) -> _SVal:
    """Evaluate `N(x)` in the central region via alternating erf series + MVT."""
    if x.err_m > 0 and x.err_e >= 2:
        raise _RetryHigherPrecisionError("Central CDF input error interval is too wide.")
    x_err_abs = _material_err_abs(x.err_m, x.err_e, x.e - prec - 120)
    if x.is_zero():
        if x_err_abs == 0:
            return _SVal(Decimal("5"), -1, Decimal("0"), 0)
        mvt_0 = _phi_mvt_bound(Decimal("0"), x_err_abs, 80)
        return _s_from_interval(
            _fl(prec + 40).subtract(Decimal("0.5"), mvt_0),
            _ce(prec + 40).add(Decimal("0.5"), mvt_0),
            0,
            prec,
        )

    x_abs = _s_abs(x)
    x_hat_exact = _s_to_decimal_exact_or_wide(x_abs)
    sig_x = len(x_abs.m.as_tuple().digits)
    x_est_ce = _ce(30).plus(x_hat_exact)
    loss_digits = (
        int(
            _ce(40).divide(_ce(40).multiply(x_est_ce, x_est_ce), Decimal("4.6")).to_integral_value()
        )
        + 2
    )
    p_c = max(prec + 2 * loss_digits + 100, sig_x + 2 * loss_digits + 80)
    c, c_fl, c_ce, c_err = _he(p_c), _fl(p_c), _ce(p_c), _ce(120)

    x_c_lo, x_c_hi = c_fl.plus(x_hat_exact), c_ce.plus(x_hat_exact)
    s2_lo, s2_hi = _sqrt_lo_exact(_TWO, p_c), _sqrt_hi_exact(_TWO, p_c)
    u_lo, u_hi = c_fl.divide(x_c_lo, s2_hi), c_ce.divide(x_c_hi, s2_lo)
    u = c.divide(c.add(u_lo, u_hi), _TWO)
    e_u = max(c_err.subtract(u_hi, u).copy_abs(), c_err.subtract(u, u_lo).copy_abs())

    u2 = c.multiply(u, u)
    e_u2 = _ce_sum(
        c_err,
        c_err.multiply(_TWO, c_err.multiply(u, e_u)),
        c_err.multiply(e_u, e_u),
        _half_ulp_hi(u2, p_c),
    )
    u2_hi = c_err.add(u2, e_u2)

    a_k, e_a, tot, e_tot, k = u, e_u, u, e_u, 0
    tol = Decimal((0, (1,), -(prec + loss_digits + 45)))
    while True:
        k += 1
        a_old_abs = a_k.copy_abs()
        prod = c.multiply(c.copy_negate(a_k), u2)
        e_prod = _ce_sum(
            c_err,
            c_err.multiply(e_a, u2),
            c_err.multiply(a_old_abs, e_u2),
            c_err.multiply(e_a, e_u2),
            _half_ulp_hi(prod, p_c),
        )
        a_k = c.divide(prod, Decimal(k))
        e_a = _ce_sum(c_err, c_err.divide(e_prod, Decimal(k)), _half_ulp_hi(a_k, p_c))
        term_k = c.divide(a_k, Decimal(2 * k + 1))
        e_term = _ce_sum(c_err, c_err.divide(e_a, Decimal(2 * k + 1)), _half_ulp_hi(term_k, p_c))
        rem_ub = c_err.add(term_k.copy_abs(), e_term)
        if Decimal(k) > u2_hi and rem_ub <= tol:
            e_sum_fin = c_err.add(e_tot, rem_ub)
            break
        tot = c.add(tot, term_k)
        e_tot = _ce_sum(c_err, e_tot, e_term, _half_ulp_hi(tot, p_c))

    pi_lo, pi_hi = _machin_pi_interval(p_c)
    sp_lo, sp_hi = _sqrt_lo_exact(pi_lo, p_c), _sqrt_hi_exact(pi_hi, p_c)
    s_lo, s_hi = c_fl.subtract(tot, e_sum_fin), c_ce.add(tot, e_sum_fin)
    erf_lo = c_fl.divide(c_fl.multiply(_TWO, s_lo), sp_hi if s_lo >= 0 else sp_lo)
    erf_hi = c_ce.divide(c_ce.multiply(_TWO, s_hi), sp_lo if s_hi >= 0 else sp_hi)

    if x.m >= 0:
        cdf_lo = c_fl.divide(c_fl.add(_ONE, erf_lo), _TWO)
        cdf_hi = c_ce.divide(c_ce.add(_ONE, erf_hi), _TWO)
    else:
        cdf_lo = c_fl.divide(c_fl.subtract(_ONE, erf_hi), _TWO)
        cdf_hi = c_ce.divide(c_ce.subtract(_ONE, erf_lo), _TWO)

    if x_err_abs > 0:
        x_min = max(Decimal("0"), _fl(max(80, sig_x + 10)).subtract(x_hat_exact, x_err_abs))
        mvt = _phi_mvt_bound(x_min, x_err_abs, p_c)
        cdf_lo, cdf_hi = c_fl.subtract(cdf_lo, mvt), c_ce.add(cdf_hi, mvt)
    return _s_from_interval(cdf_lo, cdf_hi, 0, prec)


def _lentz_cf_point_bounds(u_pt: Decimal, p_w: int) -> tuple[Decimal, Decimal]:
    """Positive directed-interval modified Lentz convergent bracket for `f(u) = u + K((k/2)/u)`."""
    c_fl, c_ce = _fl(p_w), _ce(p_w)
    fl_v, fh_v = u_pt, u_pt
    c_lo, c_hi = u_pt, u_pt
    d_lo, d_hi = Decimal("0"), Decimal("0")
    tol = Decimal((0, (1,), -(p_w - 30)))
    half = Decimal("0.5")
    for k in range(1, _MAX_LENTZ_ITERATIONS + 1):
        ak = Decimal(k) * half
        d_lo_n = c_fl.divide(_ONE, c_ce.add(u_pt, c_ce.multiply(ak, d_hi)))
        d_hi_n = c_ce.divide(_ONE, c_fl.add(u_pt, c_fl.multiply(ak, d_lo)))
        c_lo_n = c_fl.add(u_pt, c_fl.divide(ak, c_hi))
        c_hi_n = c_ce.add(u_pt, c_ce.divide(ak, c_lo))
        fn_lo = c_fl.multiply(fl_v, c_fl.multiply(c_lo_n, d_lo_n))
        fn_hi = c_ce.multiply(fh_v, c_ce.multiply(c_hi_n, d_hi_n))
        lo, hi = min(fl_v, fn_lo), max(fh_v, fn_hi)
        if c_ce.subtract(hi, lo) <= c_ce.multiply(tol, lo):
            return lo, hi
        fl_v, fh_v, c_lo, c_hi, d_lo, d_hi = fn_lo, fn_hi, c_lo_n, c_hi_n, d_lo_n, d_hi_n
    raise _RetryHigherPrecisionError(
        "Lentz continued fraction did not converge within iteration cap."
    )


def _s_cdf_tail_enclosed(x: _SVal, prec: int) -> _SVal:
    """Evaluate `N(x)` in the tail region, keeping sub-representable scale in `_SVal`."""
    p_w = max(prec + 60, len(x.m.as_tuple().digits) + 40)
    x_abs = _s_abs(x)
    x_hat = _s_to_decimal_exact_or_wide(x_abs)
    c_fl, c_ce = _fl(p_w), _ce(p_w)

    # Center point u interval enclosing |x_hat| / sqrt(2)
    s2_lo, s2_hi = _sqrt_lo_exact(_TWO, p_w), _sqrt_hi_exact(_TWO, p_w)
    u_lo = c_fl.divide(c_fl.plus(x_hat), s2_hi)
    u_hi = c_ce.divide(c_ce.plus(x_hat), s2_lo)
    f_lo, _ = _lentz_cf_point_bounds(u_lo, p_w)
    _, f_hi = _lentz_cf_point_bounds(u_hi, p_w)

    pi_lo, pi_hi = _machin_pi_interval(p_w)
    sp_lo, sp_hi = _sqrt_lo_exact(pi_lo, p_w), _sqrt_hi_exact(pi_hi, p_w)
    denom_sv = _s_from_interval(
        c_fl.multiply(_TWO, c_fl.multiply(sp_lo, f_lo)),
        c_ce.multiply(_TWO, c_ce.multiply(sp_hi, f_hi)),
        0,
        prec,
    )

    u_sv = _s_from_interval(u_lo, u_hi, 0, prec)
    exp_sv = _s_exp_neg(_s_mul(u_sv, u_sv, prec), prec)
    tail_sv = _s_div(exp_sv, denom_sv, prec)

    # Propagate any SVal input uncertainty on x linearly in _SVal via MVT: phi(|x_min|) * |err_x|
    if x.err_m > 0:
        x_err_sv = _SVal(x.err_m, x.err_e, Decimal("0"), 0)
        x_min_sv = _s_add(x_abs, _s_neg(x_err_sv), prec)
        if x_min_sv.m < 0:
            x_min_sv = _SVal(Decimal("0"), 0, Decimal("0"), 0)
        mvt_sv = _s_mul(_norm_pdf_sv(x_min_sv, min(prec, 80)), x_err_sv, 80)
        mvt_ub_m, mvt_ub_e = _s_add_err(mvt_sv.m.copy_abs(), mvt_sv.e, mvt_sv.err_m, mvt_sv.err_e)
        tail_sv = _SVal(
            tail_sv.m,
            tail_sv.e,
            *_s_add_err(tail_sv.err_m, tail_sv.err_e, mvt_ub_m, mvt_ub_e),
        )

    if x.m < 0:
        return tail_sv
    return _s_add(_SVal(_ONE, 0, Decimal("0"), 0), _s_neg(tail_sv), prec)


def _norm_cdf_sv(x: _SVal, prec: int) -> _SVal:
    """Dispatch `N(x)` between central Taylor series and precision-balanced tail Lentz CF."""
    if x.is_zero() and x.err_m == 0:
        return _SVal(Decimal("5"), -1, Decimal("0"), 0)
    u_split = _tail_split_u(prec)
    # Conservative threshold u_est ~ |x| / 1.414
    x_abs_hi = _ce(30).add(
        _ce(30).scaleb(x.m.copy_abs(), Decimal(x.e)),
        _material_err_abs(x.err_m, x.err_e, x.e - 60) if x.err_e < 30 else Decimal("1e30"),
    )
    if _ce(30).divide(x_abs_hi, Decimal("1.414")) < u_split:
        return _s_cdf_central_enclosed(x, prec)
    # If x_min drops near/below threshold due to wide interval, evaluate safely in central series
    if x.err_m > 0 and x.err_e > x.e + 1:
        raise _RetryHigherPrecisionError("CDF input error interval spans tail threshold.")
    x_abs_lo = _fl(30).subtract(
        _fl(30).scaleb(x.m.copy_abs(), Decimal(x.e)),
        _material_err_abs(x.err_m, x.err_e, x.e - 60),
    )
    if _fl(30).divide(x_abs_lo, Decimal("1.415")) < u_split:
        return _s_cdf_central_enclosed(x, prec)
    return _s_cdf_tail_enclosed(x, prec)


# ---------------------------------------------------------------------------
# Strict 28-digit public rounding with midpoint-straddle exclusion
# ---------------------------------------------------------------------------


def _strict_round_28(sv: _SVal, prec: int) -> Decimal:
    """Convert certified `_SVal` to 28-digit `Decimal` or escalate on ambiguity/underprecision."""
    if sv.is_zero() and sv.err_m == 0:
        return _ZERO

    if sv.is_zero() or sv.e < _PUBLIC_ETINY - 1:
        hi_m, hi_e = _s_add_err(sv.m.copy_abs(), sv.e, sv.err_m, sv.err_e)
        if hi_e < _PUBLIC_ETINY - 1 or (hi_e == _PUBLIC_ETINY - 1 and hi_m <= Decimal("5")):
            return _ZERO
        # Straddles subnormal boundary +-5e-1_000_027 without resolving clearly to zero
        raise _RetryHigherPrecisionError("Subnormal threshold uncertainty unresolved.")

    e_ref = sv.e
    tau_e = e_ref - 100
    if sv.err_m > 0 and (sv.err_e > tau_e or (sv.err_e == tau_e and sv.err_m > Decimal("2.5"))):
        raise _RetryHigherPrecisionError("Working precision error exceeds 1e-100 relative budget.")

    if sv.e > _PUBLIC_DECIMAL_EMAX + 1:
        raise PricingCalculationError(
            "Analytical Greek result overflows supported public Decimal exponent range."
        )

    p_sc = max(prec + 60, len(sv.m.as_tuple().digits) + 60)
    tm = sv.m.as_tuple()
    vs = Decimal((tm.sign, tm.digits, int(tm.exponent) + sv.e))
    es = _material_err_abs(sv.err_m, sv.err_e, sv.e - p_sc)
    lo_edge = _fl(p_sc).subtract(vs, es)
    hi_edge = _ce(p_sc).add(vs, es)

    c_pub = Context(
        prec=_PUBLIC_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=_PUBLIC_DECIMAL_EMIN,
        Emax=_PUBLIC_DECIMAL_EMAX,
        traps=_ENGINE_TRAPS,
    )
    try:
        rl = c_pub.plus(lo_edge)
        rh = c_pub.plus(hi_edge)
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError(
            "Analytical Greek result overflows supported public Decimal range."
        ) from exc

    if rl != rh:
        raise _RetryHigherPrecisionError(
            f"28-digit ROUND_HALF_EVEN midpoint straddle detected ({rl} != {rh})."
        )
    return _ZERO if rl == 0 else rl


# ---------------------------------------------------------------------------
# Core BSM intermediate & Greek evaluators in _SVal
# ---------------------------------------------------------------------------


def _d1_d2_sv(
    spot: Decimal,
    strike: Decimal,
    time_exp: Decimal,
    rate: Decimal,
    vol: Decimal,
    prec: int,
) -> tuple[_SVal, _SVal, _SVal, _SVal]:
    """Compute `(d1, d2, sqrt_t, vol_sqrt_t)` in `_SVal` without premature `sigma^2` overflow."""
    t_sv = _s_from_dec(time_exp, prec)
    r_sv = _s_from_dec(rate, prec)
    v_sv = _s_from_dec(vol, prec)

    sqrt_t = _s_sqrt(t_sv, prec)
    vol_sqrt_t = _s_mul(v_sv, sqrt_t, prec)
    if vol_sqrt_t.is_zero():
        raise PricingCalculationError("Total volatility scale sigma * sqrt(T) underflows to zero.")

    ln_sk = _ln_ratio_sv(spot, strike, prec)
    log_term = _s_div(ln_sk, vol_sqrt_t, prec)

    # Whenever sigma^2 is well within Decimal exponent bounds and r + sigma^2 / 2 is exact,
    # combine drift cleanly first so exact drifts (r = -sigma^2 / 2) cancel with zero error.
    if abs(vol.adjusted()) <= _SAFE_SIGMA_SQ_EXP:
        p_drift = max(
            prec + 40, len(rate.as_tuple().digits) + 20, 2 * len(vol.as_tuple().digits) + 20
        )
        c_d = _he(p_drift)
        c_d.clear_flags()
        half_v2 = c_d.divide(c_d.multiply(vol, vol), _TWO)
        drift_num = c_d.add(rate, half_v2)
        if not c_d.flags[Inexact] and (
            rate == 0
            or drift_num == 0
            or drift_num.adjusted() >= min(rate.adjusted(), half_v2.adjusted()) - 2
        ):
            drift_term = _s_div(_s_mul(_s_from_dec(drift_num, prec), sqrt_t, prec), v_sv, prec)
            d1 = _s_add(log_term, drift_term, prec)
            d2 = _s_add(d1, _s_neg(vol_sqrt_t), prec)
            return d1, d2, sqrt_t, vol_sqrt_t

    rate_term = _s_div(_s_mul(r_sv, sqrt_t, prec), v_sv, prec)
    vol_half_term = _s_div(vol_sqrt_t, _SVal(_TWO, 0), prec)
    d1 = _s_add(_s_add(log_term, rate_term, prec), vol_half_term, prec)
    d2 = _s_add(d1, _s_neg(vol_sqrt_t), prec)
    return d1, d2, sqrt_t, vol_sqrt_t


def _gamma_sv(
    spot: Decimal,
    vol_sqrt_t: _SVal,
    pdf_d1: _SVal,
    prec: int,
) -> _SVal:
    denom = _s_mul(_s_from_dec(spot, prec), vol_sqrt_t, prec)
    return _s_div(pdf_d1, denom, prec)


def _vega_sv(spot: Decimal, sqrt_t: _SVal, pdf_d1: _SVal, prec: int) -> _SVal:
    return _s_mul(_s_mul(_s_from_dec(spot, prec), pdf_d1, prec), sqrt_t, prec)


def _delta_sv(option_type: OptionType, d1: _SVal, prec: int) -> _SVal:
    if option_type == OptionType.CALL:
        return _norm_cdf_sv(d1, prec)
    return _s_neg(_norm_cdf_sv(_s_neg(d1), prec))


def _theta_sv(
    option_type: OptionType,
    spot: Decimal,
    strike: Decimal,
    time_exp: Decimal,
    rate: Decimal,
    vol: Decimal,
    sqrt_t: _SVal,
    pdf_d1: _SVal,
    d2: _SVal,
    prec: int,
) -> _SVal:
    s_sv = _s_from_dec(spot, prec)
    k_sv = _s_from_dec(strike, prec)
    r_sv = _s_from_dec(rate, prec)
    t_sv = _s_from_dec(time_exp, prec)
    v_sv = _s_from_dec(vol, prec)

    diff_num = _s_mul(_s_mul(s_sv, pdf_d1, prec), v_sv, prec)
    diff_den = _s_mul(_SVal(_TWO, 0), sqrt_t, prec)
    diffusive = _s_neg(_s_div(diff_num, diff_den, prec))
    if rate == 0:
        return diffusive

    rt = _s_mul(r_sv, t_sv, prec)
    df = _s_exp_neg(rt, prec)
    if option_type == OptionType.CALL:
        prob_d2 = _norm_cdf_sv(d2, prec)
        carry = _s_neg(_s_mul(_s_mul(_s_mul(r_sv, k_sv, prec), df, prec), prob_d2, prec))
    else:
        prob_neg_d2 = _norm_cdf_sv(_s_neg(d2), prec)
        carry = _s_mul(_s_mul(_s_mul(r_sv, k_sv, prec), df, prec), prob_neg_d2, prec)
    return _s_add(diffusive, carry, prec)


def _rho_sv(
    option_type: OptionType,
    strike: Decimal,
    time_exp: Decimal,
    rate: Decimal,
    d2: _SVal,
    prec: int,
) -> _SVal:
    k_sv = _s_from_dec(strike, prec)
    t_sv = _s_from_dec(time_exp, prec)
    r_sv = _s_from_dec(rate, prec)
    df = _s_exp_neg(_s_mul(r_sv, t_sv, prec), prec)
    kt_df = _s_mul(_s_mul(k_sv, t_sv, prec), df, prec)
    if option_type == OptionType.CALL:
        return _s_mul(kt_df, _norm_cdf_sv(d2, prec), prec)
    return _s_neg(_s_mul(kt_df, _norm_cdf_sv(_s_neg(d2), prec), prec))


def _run_with_adaptive_precision[T](fn: Callable[[int], T]) -> T:
    """Execute `_SVal` calculation along `_PRECISION_LADDER`, escalating on ambiguity."""
    last_exc: Exception | None = None
    for prec in _PRECISION_LADDER:
        try:
            return fn(prec)
        except _RetryHigherPrecisionError as exc:
            last_exc = exc
            continue
    raise PricingCalculationError(
        "Analytical Greeks calculation did not reach resolvable 28-digit precision at "
        f"{_PRECISION_LADDER[-1]} digits: {last_exc}"
    )


def _validate_option_type(option_type: object) -> OptionType:
    if not isinstance(option_type, OptionType):
        raise DomainValidationError("option_type must be an OptionType enum member.")
    return option_type


def _validate_bsm_greek_inputs(
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    return (
        _validate_positive_greek_decimal(spot_price, "spot_price"),
        _validate_positive_greek_decimal(strike_price, "strike_price"),
        _validate_positive_greek_decimal(time_to_expiration, "time_to_expiration"),
        _validate_strict_greek_decimal(risk_free_rate, "risk_free_rate"),
        _validate_positive_greek_decimal(volatility, "volatility"),
    )


# ---------------------------------------------------------------------------
# Public Analytical Greeks Engine API
# ---------------------------------------------------------------------------


def standard_normal_pdf(x: Decimal | int | str) -> Decimal:
    """Calculate the standard normal probability density function `phi(x)`.

    Computes `exp(-x^2 / 2) / sqrt(2 * pi)` strictly in isolated pure-`Decimal`
    interval arithmetic and rounds once to `CALCULATION_DECIMAL_PRECISION` (`28`).
    Enforces the 1,000-significand-digit contract on `x`.
    """
    x_dec = _validate_strict_greek_decimal(x, "x")

    def _compute(prec: int) -> Decimal:
        return _strict_round_28(_norm_pdf_sv(_s_from_dec(x_dec, prec), prec), prec)

    return _run_with_adaptive_precision(_compute)


def calculate_delta(
    option_type: OptionType,
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> Decimal:
    """Calculate analytical BSM Delta (`N(d1)` for CALL, `-N(-d1)` for PUT)."""
    opt = _validate_option_type(option_type)
    spot, strike, time_exp, rate, vol = _validate_bsm_greek_inputs(
        spot_price, strike_price, time_to_expiration, risk_free_rate, volatility
    )

    def _compute(prec: int) -> Decimal:
        d1, _, _, _ = _d1_d2_sv(spot, strike, time_exp, rate, vol, prec)
        return _strict_round_28(_delta_sv(opt, d1, prec), prec)

    return _run_with_adaptive_precision(_compute)


def calculate_gamma(
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> Decimal:
    """Calculate option-type-invariant analytical BSM Gamma `phi(d1) / (S * sigma * sqrt(T))`."""
    spot, strike, time_exp, rate, vol = _validate_bsm_greek_inputs(
        spot_price, strike_price, time_to_expiration, risk_free_rate, volatility
    )

    def _compute(prec: int) -> Decimal:
        d1, _, _, vol_sqrt_t = _d1_d2_sv(spot, strike, time_exp, rate, vol, prec)
        pdf_d1 = _norm_pdf_sv(d1, prec)
        return _strict_round_28(_gamma_sv(spot, vol_sqrt_t, pdf_d1, prec), prec)

    return _run_with_adaptive_precision(_compute)


def calculate_theta(
    option_type: OptionType,
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> Decimal:
    """Calculate analytical BSM annualized Theta (`currency` per `1.00` calendar year)."""
    opt = _validate_option_type(option_type)
    spot, strike, time_exp, rate, vol = _validate_bsm_greek_inputs(
        spot_price, strike_price, time_to_expiration, risk_free_rate, volatility
    )

    def _compute(prec: int) -> Decimal:
        d1, d2, sqrt_t, _ = _d1_d2_sv(spot, strike, time_exp, rate, vol, prec)
        pdf_d1 = _norm_pdf_sv(d1, prec)
        return _strict_round_28(
            _theta_sv(opt, spot, strike, time_exp, rate, vol, sqrt_t, pdf_d1, d2, prec),
            prec,
        )

    return _run_with_adaptive_precision(_compute)


def calculate_vega(
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> Decimal:
    """Calculate option-type-invariant analytical BSM Vega `S * phi(d1) * sqrt(T)` per 1.00 vol."""
    spot, strike, time_exp, rate, vol = _validate_bsm_greek_inputs(
        spot_price, strike_price, time_to_expiration, risk_free_rate, volatility
    )

    def _compute(prec: int) -> Decimal:
        d1, _, sqrt_t, _ = _d1_d2_sv(spot, strike, time_exp, rate, vol, prec)
        pdf_d1 = _norm_pdf_sv(d1, prec)
        return _strict_round_28(_vega_sv(spot, sqrt_t, pdf_d1, prec), prec)

    return _run_with_adaptive_precision(_compute)


def calculate_rho(
    option_type: OptionType,
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> Decimal:
    """Calculate analytical BSM Rho (`currency` per `1.00` rate change)."""
    opt = _validate_option_type(option_type)
    spot, strike, time_exp, rate, vol = _validate_bsm_greek_inputs(
        spot_price, strike_price, time_to_expiration, risk_free_rate, volatility
    )

    def _compute(prec: int) -> Decimal:
        _, d2, _, _ = _d1_d2_sv(spot, strike, time_exp, rate, vol, prec)
        return _strict_round_28(_rho_sv(opt, strike, time_exp, rate, d2, prec), prec)

    return _run_with_adaptive_precision(_compute)


def _compute_unit_greeks_with_sv(
    option_type: OptionType,
    spot: Decimal,
    strike: Decimal,
    time_exp: Decimal,
    rate: Decimal,
    vol: Decimal,
    prec: int,
) -> tuple[BsmGreeksResult, tuple[_SVal, _SVal, _SVal, _SVal, _SVal]]:
    """Compute working-precision unit Greek intervals alongside rounded `BsmGreeksResult`."""
    d1_sv, d2_sv, sqrt_t_sv, vol_sqrt_t_sv = _d1_d2_sv(spot, strike, time_exp, rate, vol, prec)
    pdf_d1 = _norm_pdf_sv(d1_sv, prec)
    u_delta_sv = _delta_sv(option_type, d1_sv, prec)
    u_gamma_sv = _gamma_sv(spot, vol_sqrt_t_sv, pdf_d1, prec)
    u_theta_sv = _theta_sv(
        option_type, spot, strike, time_exp, rate, vol, sqrt_t_sv, pdf_d1, d2_sv, prec
    )
    u_vega_sv = _vega_sv(spot, sqrt_t_sv, pdf_d1, prec)
    u_rho_sv = _rho_sv(option_type, strike, time_exp, rate, d2_sv, prec)

    d1_pub = _strict_round_28(d1_sv, prec)
    d2_pub = _strict_round_28(d2_sv, prec)
    if d2_pub > d1_pub:
        raise _RetryHigherPrecisionError("Rounded d2 exceeded rounded d1.")
    unit_greeks = BsmGreeksResult(
        option_type=option_type,
        spot_price=spot,
        strike_price=strike,
        time_to_expiration=time_exp,
        risk_free_rate=rate,
        volatility=vol,
        delta=_strict_round_28(u_delta_sv, prec),
        gamma=_strict_round_28(u_gamma_sv, prec),
        theta=_strict_round_28(u_theta_sv, prec),
        vega=_strict_round_28(u_vega_sv, prec),
        rho=_strict_round_28(u_rho_sv, prec),
        d1=d1_pub,
        d2=d2_pub,
    )
    return unit_greeks, (u_delta_sv, u_gamma_sv, u_theta_sv, u_vega_sv, u_rho_sv)


def calculate_bsm_greeks(
    option_type: OptionType,
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> BsmGreeksResult:
    """Calculate complete per-unit analytical BSM Greeks returning `BsmGreeksResult`."""
    opt = _validate_option_type(option_type)
    spot, strike, time_exp, rate, vol = _validate_bsm_greek_inputs(
        spot_price, strike_price, time_to_expiration, risk_free_rate, volatility
    )

    def _compute(prec: int) -> BsmGreeksResult:
        unit_greeks, _ = _compute_unit_greeks_with_sv(opt, spot, strike, time_exp, rate, vol, prec)
        return unit_greeks

    return _run_with_adaptive_precision(_compute)


def calculate_bsm_contract_greeks(
    contract: OptionContract,
    spot_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> BsmGreeksResult:
    """Calculate per-unit analytical BSM Greeks for a validated European `OptionContract`."""
    validate_european_contract(contract)
    _validate_positive_greek_decimal(contract.strike_price, "strike_price")
    return calculate_bsm_greeks(
        option_type=contract.option_type,
        spot_price=spot_price,
        strike_price=contract.strike_price,
        time_to_expiration=time_to_expiration,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
    )


def calculate_position_greeks(
    position: OptionPosition,
    spot_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> PositionGreeksResult:
    """Calculate linearly scaled analytical BSM Greeks for one `OptionPosition`.

    Applies `signed_exposure_units = direction_sign * quantity * multiplier` strictly once
    and excludes `entry_premium` and `transaction_cost`. Multiplies at internal working
    precision prior to single 28-digit public rounding so small unit Greeks remain accurate
    when scaled to large notional exposures.
    """
    if not isinstance(position, OptionPosition):
        raise DomainValidationError("position must be an OptionPosition instance.")
    validate_european_contract(position.contract)

    contract = position.contract
    strike = _validate_positive_greek_decimal(contract.strike_price, "strike_price")
    qty = _validate_positive_greek_decimal(position.quantity, "quantity")
    mult = _validate_positive_greek_decimal(contract.multiplier, "multiplier")
    spot, _, time_exp, rate, vol = _validate_bsm_greek_inputs(
        spot_price, strike, time_to_expiration, risk_free_rate, volatility
    )

    opt = contract.option_type
    dir_sign = Decimal("1") if position.direction == PositionDirection.LONG else Decimal("-1")

    def _compute(prec: int) -> PositionGreeksResult:
        unit_greeks, (u_delta_sv, u_gamma_sv, u_theta_sv, u_vega_sv, u_rho_sv) = (
            _compute_unit_greeks_with_sv(opt, spot, strike, time_exp, rate, vol, prec)
        )
        exp_sv = _s_mul(
            _s_from_dec(dir_sign, prec),
            _s_mul(_s_from_dec(qty, prec), _s_from_dec(mult, prec), prec),
            prec,
        )
        signed_exp_pub = _strict_round_28(exp_sv, prec)
        if signed_exp_pub == Decimal("0"):
            raise PricingCalculationError(
                "Position signed_exposure_units underflows supported public Decimal range."
            )

        return PositionGreeksResult(
            position_id=position.position_id,
            contract_id=contract.contract_id,
            option_type=opt,
            direction=position.direction,
            quantity=qty,
            multiplier=mult,
            currency=position.currency,
            signed_exposure_units=signed_exp_pub,
            unit_greeks=unit_greeks,
            delta=_strict_round_28(_s_mul(exp_sv, u_delta_sv, prec), prec),
            gamma=_strict_round_28(_s_mul(exp_sv, u_gamma_sv, prec), prec),
            theta=_strict_round_28(_s_mul(exp_sv, u_theta_sv, prec), prec),
            vega=_strict_round_28(_s_mul(exp_sv, u_vega_sv, prec), prec),
            rho=_strict_round_28(_s_mul(exp_sv, u_rho_sv, prec), prec),
        )

    return _run_with_adaptive_precision(_compute)

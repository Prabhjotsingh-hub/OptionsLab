"""Independent high-precision oracle and unit tests for Phase 6 Stage 6.2 volatility engine."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Clamped,
    Context,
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
from fractions import Fraction
from pathlib import Path

import pytest

import core
import core.volatility as vol_mod
from core.enums import OptionType
from core.exceptions import DomainValidationError, PricingCalculationError
from core.models.pricing import BsmPricingResult
from core.models.volatility import (
    HistoricalVolatilityResult,
    ImpliedVolatilityConfig,
    ImpliedVolatilityResult,
    PriceObservation,
    RollingHistoricalVolatilityResult,
)
from core.pricing import calculate_bsm_price, calculate_discount_factor
from core.volatility import (
    calculate_historical_volatility,
    calculate_historical_volatility_from_observations,
    calculate_historical_volatility_from_prices,
    calculate_implied_volatility,
    calculate_log_returns,
    calculate_rolling_historical_volatility,
)

# ---------------------------------------------------------------------------
# Independent Pure-Decimal Mathematical Oracle (Zero core.volatility/pricing/greeks reuse)
# Precisions: 80-120 working digits; HV/IV agreement checked to >= 1e-12 or exact 28 digits.
# ---------------------------------------------------------------------------

_ORA_TRAPS = {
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


def _octx(prec: int) -> Context:
    return Context(
        prec=prec, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX, traps=_ORA_TRAPS
    )


def _o_chud_pi(prec: int) -> Decimal:
    """Compute pi via Chudnovsky hypergeometric series."""
    p = prec + 60
    c = _octx(p)
    k_val, m_val, l_val, x_val, s_val = (
        Decimal(6),
        Decimal(1),
        Decimal(13591409),
        Decimal(1),
        Decimal(13591409),
    )
    c3 = Decimal("262537412640768000")
    for k in range(1, prec // 13 + 10):
        num = c.subtract(
            c.multiply(k_val, c.multiply(k_val, k_val)), c.multiply(Decimal(16), k_val)
        )
        m_val = c.divide(c.multiply(m_val, num), Decimal(k * k * k))
        l_val = c.add(l_val, Decimal(545140134))
        x_val = c.multiply(x_val, c.copy_negate(c3))
        nxt = c.add(s_val, c.divide(c.multiply(m_val, l_val), x_val))
        if nxt == s_val:
            break
        s_val = nxt
        k_val = c.add(k_val, Decimal(12))
    return _octx(prec + 20).divide(c.multiply(Decimal(426880), c.sqrt(Decimal(10005))), s_val)


def _o_machin19_ln2_ln10(prec: int) -> tuple[Decimal, Decimal]:
    """Compute `(ln(2), ln(10))` via `(1/19, 1/49, 1/161)` Machin identities."""
    p = prec + 60
    c = _octx(p)

    def _at(d: int) -> Decimal:
        iv, iv2 = c.divide(Decimal(1), Decimal(d)), c.divide(Decimal(1), Decimal(d * d))
        pw, tot, k = iv, iv, 1
        while True:
            pw = c.multiply(pw, iv2)
            nxt = c.add(tot, c.divide(pw, Decimal(2 * k + 1)))
            if nxt == tot:
                break
            tot, k = nxt, k + 1
        return tot

    a19, a49, a161 = _at(19), _at(49), _at(161)
    ln2 = c.add(
        c.subtract(c.multiply(Decimal(14), a19), c.multiply(Decimal(4), a49)),
        c.multiply(Decimal(6), a161),
    )
    ln10 = c.add(
        c.subtract(c.multiply(Decimal(46), a19), c.multiply(Decimal(12), a49)),
        c.multiply(Decimal(20), a161),
    )
    return _octx(prec).plus(ln2), _octx(prec).plus(ln10)


def _o_brent_agm_ln(x: Decimal, prec: int) -> Decimal:
    """Compute `ln(x)` via Brent-Salamin AGM elliptic formula + Chudnovsky pi."""
    if x == Decimal(1):
        return Decimal(0)
    c_chk = _octx(max(prec + 40, len(x.as_tuple().digits) + 20))
    xm1 = c_chk.subtract(x, Decimal(1))
    cancel_extra = max(0, -xm1.adjusted()) if xm1 != 0 else prec
    p_eff = prec + cancel_extra
    pi_c = _o_chud_pi(p_eff + 60)
    ln2_c, ln10_c = _o_machin19_ln2_ln10(p_eff + 60)
    p = p_eff + 100
    c = _octx(p)
    t_x = x.as_tuple()
    adj = x.adjusted()
    x_norm = Decimal((0, t_x.digits, 1 - len(t_x.digits)))
    m = (p_eff // 2 + 28) * 4
    s = c.multiply(x_norm, Decimal(1 << m))
    a, b = Decimal(1), c.divide(Decimal(4), s)
    tol = Decimal((0, (1,), -(p - 16)))
    while c.subtract(a, b).copy_abs() > tol:
        a, b = c.divide(c.add(a, b), Decimal(2)), c.sqrt(c.multiply(a, b))
    ln_xn = c.subtract(
        c.divide(c.plus(pi_c), c.multiply(Decimal(2), a)), c.multiply(Decimal(m), c.plus(ln2_c))
    )
    return _octx(prec + 20).add(ln_xn, c.multiply(Decimal(adj), c.plus(ln10_c)))


def _o_brent_ratio_ln(a: Decimal, b: Decimal, prec: int) -> Decimal:
    if a == b:
        return Decimal(0)
    ta, tb = a.as_tuple(), b.as_tuple()
    ea, eb = a.adjusted(), b.adjusted()
    if abs(ea - eb) <= 2:
        p_q = max(prec + 60, len(ta.digits) + 30, len(tb.digits) + 30)
        a_sc = Decimal((0, ta.digits, int(ta.exponent) - eb))
        b_sc = Decimal((0, tb.digits, int(tb.exponent) - eb))
        return _o_brent_agm_ln(_octx(p_q).divide(a_sc, b_sc), prec)
    p_q = max(prec + 100, len(ta.digits) + 30, len(tb.digits) + 30)
    q = _octx(p_q).divide(
        Decimal((0, ta.digits, 1 - len(ta.digits))), Decimal((0, tb.digits, 1 - len(tb.digits)))
    )
    _, ln10_c = _o_machin19_ln2_ln10(prec + 100)
    return _octx(prec + 20).add(
        _o_brent_agm_ln(q, prec + 60), _octx(p_q).multiply(Decimal(ea - eb), ln10_c)
    )


def _o_exp_inv_agm(arg: Decimal, prec: int) -> Decimal:
    """Compute `exp(arg)` by Newton-solving `ln(y) = arg - k*ln10` (for moderate |arg| <= 50)."""
    if arg == 0:
        return Decimal(1)
    u_neg = arg.copy_negate()
    p_top = max(prec + 120, len(arg.as_tuple().digits) + 50)
    pi_f = _o_chud_pi(p_top)
    ln2_f, ln10_f = _o_machin19_ln2_ln10(p_top)
    c_top = _octx(p_top)
    k10 = int(_octx(40).divide(_octx(40).plus(u_neg), _octx(40).plus(ln10_f)).to_integral_value())
    r = c_top.subtract(c_top.multiply(Decimal(k10), ln10_f), u_neg)

    sched = []
    cur = p_top
    while cur > 90:
        sched.append(cur)
        cur = max(70, cur // 2 + 35)
    sched.append(70)
    sched = sorted(set(sched))

    y = (
        Decimal("0.4")
        if r < Decimal("-0.5")
        else (Decimal("2.5") if r > Decimal("0.5") else Decimal("1"))
    )
    for ps in sched:
        cs = _octx(ps)
        pis, ln2s, rs = cs.plus(pi_f), cs.plus(ln2_f), cs.plus(r)
        mp = (ps // 2 + 22) * 4
        pw2 = Decimal(1 << mp)
        toln = Decimal((0, (1,), -(max(20, ps - 32))))
        for _ in range(12):
            s = cs.multiply(y, pw2)
            aa, bb = Decimal(1), cs.divide(Decimal(4), s)
            at = Decimal((0, (1,), -(ps - 18)))
            while cs.subtract(aa, bb).copy_abs() > at:
                aa, bb = cs.divide(cs.add(aa, bb), Decimal(2)), cs.sqrt(cs.multiply(aa, bb))
            ln_y = cs.subtract(
                cs.divide(pis, cs.multiply(Decimal(2), aa)), cs.multiply(Decimal(mp), ln2s)
            )
            diff = cs.subtract(rs, ln_y)
            y = cs.multiply(y, cs.add(Decimal(1), diff))
            if diff.copy_abs() <= toln:
                break
    return _octx(prec).scaleb(y, Decimal(-k10))


def _o_kummer_cdf(x: Decimal, prec: int) -> Decimal:
    """Compute `N(x)` independently via Kummer series (`|x|<=20`) or tail asymptotic (`|x|>20`)."""
    if x == 0:
        return Decimal("0.5")
    ax = x.copy_abs()
    if ax > Decimal("20"):
        p_t = prec + 40
        c_t = _octx(p_t)
        u2_t = c_t.divide(c_t.multiply(ax, ax), Decimal(2))
        if u2_t > Decimal((p_t + 10) * 3):
            return Decimal(1) if x > 0 else Decimal(0)
        pi_t = _o_chud_pi(p_t)
        inv_ax2 = c_t.divide(Decimal(1), c_t.multiply(ax, ax))
        term = Decimal(1)
        tot = Decimal(1)
        k = 1
        tol_t = Decimal((0, (1,), -(p_t - 5)))
        while True:
            nxt = c_t.multiply(term, c_t.multiply(Decimal(-(2 * k - 1)), inv_ax2))
            if nxt.copy_abs() >= term.copy_abs() or nxt.copy_abs() <= tol_t:
                break
            tot = c_t.add(tot, nxt)
            term = nxt
            k += 1
        tail = c_t.divide(
            c_t.multiply(_o_exp_inv_agm(u2_t.copy_negate(), p_t), tot),
            c_t.multiply(c_t.sqrt(c_t.multiply(Decimal(2), pi_t)), ax),
        )
        return _octx(prec).subtract(Decimal(1), tail) if x > 0 else _octx(prec).plus(tail)
    x_abs_i = int(_octx(20).plus(ax).to_integral_value()) + 1
    p = max(prec + (x_abs_i * x_abs_i) // 2 + 160, len(x.as_tuple().digits) + 160)
    c = _octx(p)
    pi_c = _o_chud_pi(p)
    u = c.divide(c.plus(x.copy_abs()), c.sqrt(Decimal(2)))
    u2, tu2 = c.multiply(u, u), c.multiply(Decimal(2), c.multiply(u, u))
    tm, tot, k = u, u, 0
    tol = Decimal((0, (1,), -(p - 60)))
    while True:
        nt = c.divide(c.multiply(tm, tu2), Decimal(2 * k + 3))
        r = c.divide(tu2, Decimal(2 * k + 3))
        if r < 1 and c.divide(nt, c.subtract(Decimal(1), r)) <= c.multiply(tol, tot):
            tot = c.add(tot, nt)
            break
        tot, tm, k = c.add(tot, nt), nt, k + 1
    exp_neg_u2 = _o_exp_inv_agm(c.copy_negate(u2), p - 30)
    erf = c.multiply(c.divide(Decimal(2), c.sqrt(pi_c)), c.multiply(exp_neg_u2, tot))
    return (
        _octx(prec).divide(c.add(Decimal(1), erf), Decimal(2))
        if x > 0
        else _octx(prec).divide(c.subtract(Decimal(1), erf), Decimal(2))
    )


def _o_round28(val: Decimal) -> Decimal:
    r = Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=-999_999, Emax=999_999).plus(val)
    return Decimal("0.00") if r == 0 else r


def _o_hv(
    prices: list[Decimal], ann: Decimal, prec: int = 80
) -> dict[str, Decimal | tuple[Decimal, ...]]:
    c = _octx(prec + 30)
    rets = [_o_brent_ratio_ln(prices[i], prices[i - 1], prec) for i in range(1, len(prices))]
    first_ratio = Fraction(prices[1]) / Fraction(prices[0])
    equal_ratios = all(
        Fraction(prices[i]) / Fraction(prices[i - 1]) == first_ratio for i in range(2, len(prices))
    )
    if equal_ratios:
        return {
            "returns": tuple(_o_round28(r) for r in rets),
            "mean": _o_round28(rets[0]),
            "variance": Decimal("0.00"),
            "periodic": Decimal("0.00"),
            "annualized": Decimal("0.00"),
        }
    n = Decimal(len(rets))
    total = Decimal(0)
    for r in rets:
        total = c.add(total, r)
    mean = c.divide(total, n)
    sq_sum = Decimal(0)
    for r in rets:
        diff = c.subtract(r, mean)
        sq_sum = c.add(sq_sum, c.multiply(diff, diff))
    var = c.divide(sq_sum, c.subtract(n, Decimal(1)))
    per = Decimal(0) if var == 0 else c.sqrt(var)
    ann_vol = c.multiply(c.sqrt(ann), per)
    return {
        "returns": tuple(_o_round28(r) for r in rets),
        "mean": _o_round28(mean),
        "variance": _o_round28(var),
        "periodic": _o_round28(per),
        "annualized": _o_round28(ann_vol),
    }


def _o_bsm_price(
    opt: OptionType, s: Decimal, k: Decimal, t: Decimal, r: Decimal, v: Decimal, prec: int = 80
) -> Decimal:
    c = _octx(prec)
    st = c.sqrt(t)
    vst = c.multiply(v, st)
    ln_sk = _o_brent_ratio_ln(s, k, prec)
    d1 = c.add(
        c.divide(ln_sk, vst),
        c.divide(c.multiply(c.add(r, c.divide(c.multiply(v, v), Decimal(2))), t), vst),
    )
    d2 = c.subtract(d1, vst)
    df = _o_exp_inv_agm(c.multiply(c.copy_negate(r), t), prec)
    if opt == OptionType.CALL:
        return c.subtract(
            c.multiply(s, _o_kummer_cdf(d1, prec)),
            c.multiply(c.multiply(k, df), _o_kummer_cdf(d2, prec)),
        )
    return c.subtract(
        c.multiply(c.multiply(k, df), _o_kummer_cdf(c.copy_negate(d2), prec)),
        c.multiply(s, _o_kummer_cdf(c.copy_negate(d1), prec)),
    )


def _o_brent_iv(
    opt: OptionType, target: Decimal, s: Decimal, k: Decimal, t: Decimal, r: Decimal, prec: int = 80
) -> Decimal:
    """Independent test-only Brent's root solver against the Kummer/AGM BSM oracle."""
    c = _octx(prec)
    a, b = Decimal("1e-5"), Decimal("5")
    while _o_bsm_price(opt, s, k, t, r, b, prec) < target:
        a, b = b, b * 2
    fa = _o_bsm_price(opt, s, k, t, r, a, prec) - target
    fb = _o_bsm_price(opt, s, k, t, r, b, prec) - target
    if fa.copy_abs() < fb.copy_abs():
        a, b, fa, fb = b, a, fb, fa
    c_pt, fc = a, fa
    d = b - a
    mflag = True
    tol = Decimal("1e-26")
    for _ in range(200):
        if fb == 0 or (b - a).copy_abs() <= tol:
            return _o_round28(b)
        if fa != fc and fb != fc:
            s_cand = (
                c.divide(c.multiply(a, c.multiply(fb, fc)), c.multiply(fa - fb, fa - fc))
                + c.divide(c.multiply(b, c.multiply(fa, fc)), c.multiply(fb - fa, fb - fc))
                + c.divide(c.multiply(c_pt, c.multiply(fa, fb)), c.multiply(fc - fa, fc - fb))
            )
        else:
            s_cand = c.subtract(b, c.divide(c.multiply(fb, c.subtract(b, a)), c.subtract(fb, fa)))
        lo_ab, hi_ab = (
            min(c.divide(c.add(Decimal(3) * a, b), Decimal(4)), b),
            max(c.divide(c.add(Decimal(3) * a, b), Decimal(4)), b),
        )
        cond = (
            not (lo_ab < s_cand < hi_ab)
            or (mflag and (s_cand - b).copy_abs() >= (b - c_pt).copy_abs() / Decimal(2))
            or (not mflag and (s_cand - b).copy_abs() >= (c_pt - d).copy_abs() / Decimal(2))
            or (mflag and (b - c_pt).copy_abs() < tol)
            or (not mflag and (c_pt - d).copy_abs() < tol)
        )
        if cond:
            s_cand = c.divide(c.add(a, b), Decimal(2))
            mflag = True
        else:
            mflag = False
        fs = _o_bsm_price(opt, s, k, t, r, s_cand, prec) - target
        if fs == 0:
            return _o_round28(s_cand)
        d, c_pt, fc = c_pt, b, fb
        if fa * fs < 0:
            b, fb = s_cand, fs
        else:
            a, fa = s_cand, fs
        if fa.copy_abs() < fb.copy_abs():
            a, b, fa, fb = b, a, fb, fa
    return _o_round28(b)


# ---------------------------------------------------------------------------
# 1. Architecture & Public Export Boundaries
# ---------------------------------------------------------------------------


class TestArchitectureAndExports:
    """Verify pure-Decimal boundaries, imports, and Stage 6.2 exports."""

    def test_public_exports_and_stage_6_3_not_prematurely_exported(self) -> None:
        expected_vol_funcs = {
            "calculate_log_returns",
            "calculate_historical_volatility",
            "calculate_historical_volatility_from_prices",
            "calculate_historical_volatility_from_observations",
            "calculate_rolling_historical_volatility",
            "calculate_implied_volatility",
            "build_volatility_smile",
            "calculate_volatility_skew",
            "build_volatility_surface",
        }
        expected_vol_models_and_enums = {
            "QuotePriceSource",
            "PriceObservation",
            "HistoricalVolatilityResult",
            "RollingHistoricalVolatilityPoint",
            "RollingHistoricalVolatilityResult",
            "ImpliedVolatilityConfig",
            "ImpliedVolatilityResult",
            "OptionQuoteInput",
            "VolatilitySmilePoint",
            "VolatilitySmile",
            "VolatilitySkewResult",
            "VolatilitySurface",
        }
        assert set(vol_mod.__all__) == expected_vol_funcs
        assert len(vol_mod.__all__) == len(set(vol_mod.__all__))
        assert len(core.__all__) == len(set(core.__all__))
        for name in expected_vol_funcs:
            assert hasattr(vol_mod, name)
            assert hasattr(core, name)
            assert name in core.__all__
            assert getattr(core, name) is getattr(vol_mod, name)
        for name in expected_vol_models_and_enums:
            assert hasattr(core, name)
            assert name in core.__all__

    def test_core_volatility_uses_pure_decimal_without_forbidden_deps(self) -> None:
        src = Path(__file__).resolve().parent.parent.parent / "core" / "volatility.py"
        tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
        forbidden = {"math", "numpy", "scipy", "pandas", "streamlit", "config", "app"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("exp", "ln", "log10", "log")
            elif isinstance(node, ast.Constant):
                assert not isinstance(node.value, float)


# ---------------------------------------------------------------------------
# 2. Historical Volatility & Rolling Historical Volatility Tests
# ---------------------------------------------------------------------------


class TestHistoricalVolatilityEngine:
    """Verify log returns, sample variance, annualization, spacing, and rolling HV."""

    def test_matches_independent_brent_agm_oracle_and_hand_values(self) -> None:
        prices = [Decimal("100"), Decimal("102"), Decimal("101"), Decimal("104"), Decimal("103")]
        res = calculate_historical_volatility(prices)
        ref = _o_hv(prices, Decimal("252"))
        assert isinstance(res, HistoricalVolatilityResult)
        assert res.observation_spacing_verified is False
        assert res.observation_interval_seconds is None
        assert res.log_returns == ref["returns"]
        assert res.mean_log_return == ref["mean"]
        assert res.sample_variance == ref["variance"]
        assert res.periodic_volatility == ref["periodic"]
        assert res.annualized_volatility == ref["annualized"]

        # Exact geometric ratio progression => constant log returns ln(1.1) => zero variance!
        zero_var_geom = calculate_historical_volatility(["100", "110", "121"])
        assert zero_var_geom.sample_variance == Decimal("0.00")
        assert zero_var_geom.periodic_volatility == Decimal("0.00")
        assert zero_var_geom.annualized_volatility == Decimal("0.00")

        # Constant prices => exact zero variance & zero vols
        const = calculate_historical_volatility_from_prices(["50", "50", "50", "50"])
        assert const.mean_log_return == Decimal("0.00")
        assert const.sample_variance == Decimal("0.00")
        assert const.annualized_volatility == Decimal("0.00")

    def test_sample_variance_vs_population_variance_and_annualization_scaling(self) -> None:
        # 3 prices => 2 distinct returns => sample variance divides by (2 - 1) = 1, NOT 2!
        p = [Decimal("100"), Decimal("200"), Decimal("100")]
        hv_252 = calculate_historical_volatility(p, annualization_factor=252)
        assert hv_252.return_count == 2
        ln2 = _o_brent_agm_ln(Decimal("2"), 60)
        expected_sample_var = _o_round28(Decimal("2") * ln2 * ln2)
        assert (hv_252.sample_variance - expected_sample_var).copy_abs() <= Decimal("1e-26")

        for factor in (Decimal("52"), Decimal("12"), Decimal("365"), Decimal("4")):
            hv_f = calculate_historical_volatility(p, annualization_factor=factor)
            ratio = hv_f.annualized_volatility / hv_252.annualized_volatility
            expected_ratio = _octx(40).sqrt(factor / Decimal("252"))
            assert (ratio - expected_ratio).copy_abs() <= Decimal("1e-26")

        # Price-scale invariance: c * P_i produces identical log returns and volatilities
        scaled_p = [Decimal("7.5") * x for x in p]
        hv_scaled = calculate_historical_volatility(scaled_p, annualization_factor=252)
        assert hv_scaled.log_returns == hv_252.log_returns
        assert hv_scaled.annualized_volatility == hv_252.annualized_volatility

    def test_timestamped_observations_equal_spacing_utc_and_rejection(self) -> None:
        base = datetime(2026, 6, 1, 16, 0, tzinfo=UTC)
        obs = [
            PriceObservation(observed_at=base + timedelta(days=i), price=Decimal(p))
            for i, p in enumerate(["100", "101.5", "100.2", "102.8"])
        ]
        res = calculate_historical_volatility_from_observations(obs, annualization_factor="252")
        assert res.observation_spacing_verified is True
        assert res.observation_interval_seconds == Decimal("86400")
        assert calculate_historical_volatility(obs) == res

        # Equivalent mixed-timezone instants preserving exact UTC spacing accepted
        mixed_tz = [
            obs[0],
            PriceObservation(observed_at="2026-06-02T12:00:00-04:00", price=Decimal("101.5")),  # type: ignore[arg-type]
            obs[2],
            obs[3],
        ]
        assert calculate_historical_volatility(mixed_tz) == res

        # Irregular spacing rejected (weekend gap: 2 days instead of 1 day)
        irregular = [
            obs[0],
            obs[1],
            PriceObservation(observed_at=base + timedelta(days=3), price=Decimal("102")),
        ]
        with pytest.raises(DomainValidationError, match="Irregular observation timestamp spacing"):
            calculate_historical_volatility(irregular)

        # Non-increasing / duplicate timestamps rejected without sorting
        decreasing = [obs[1], obs[0], obs[2]]
        with pytest.raises(DomainValidationError, match="strictly after"):
            calculate_historical_volatility(decreasing)

    def test_extreme_magnitudes_and_invalid_hv_inputs(self) -> None:
        # Extreme valid magnitudes across exponent spectrum
        extreme_p = [Decimal("1e-50000"), Decimal("2e-50000"), Decimal("1.5e-50000")]
        hv_ext = calculate_historical_volatility(extreme_p)
        assert hv_ext.annualized_volatility > Decimal("0")

        huge_p = [Decimal("1e99999"), Decimal("1.0000000000001e99999"), Decimal("1e99999")]
        hv_huge = calculate_historical_volatility(huge_p)
        assert hv_huge.periodic_volatility > Decimal("0")

        with pytest.raises(DomainValidationError):
            calculate_log_returns(["100"])
        with pytest.raises(DomainValidationError):
            calculate_historical_volatility(["100", "101"])
        for bad in (0, "-5", 101.2, True, Decimal("NaN"), Decimal("Infinity")):
            bad_seq: list[Decimal | int | str] = ["100", "101", bad]  # type: ignore[list-item]
            with pytest.raises(DomainValidationError):
                calculate_historical_volatility(bad_seq)
        with pytest.raises(DomainValidationError, match="annualization_factor"):
            calculate_historical_volatility(["100", "101", "102"], annualization_factor="0")

    def test_calculate_log_returns_happy_path_and_mixed_input_rejections(self) -> None:
        rets_geom = calculate_log_returns(["100", "110", "121"])
        expected_ln11 = _o_round28(_o_brent_ratio_ln(Decimal("110"), Decimal("100"), 80))
        assert rets_geom == (expected_ln11, expected_ln11)
        assert all(isinstance(r, Decimal) for r in rets_geom)

        rets_sym = calculate_log_returns(["100", "200", "100"])
        expected_ln2 = _o_round28(_o_brent_agm_ln(Decimal("2"), 80))
        assert rets_sym == (expected_ln2, -expected_ln2)

        base = datetime(2026, 6, 1, 16, 0, tzinfo=UTC)
        obs = [
            PriceObservation(observed_at=base + timedelta(days=i), price=Decimal(p))
            for i, p in enumerate(["100", "101", "102"])
        ]
        # Mixed PriceObservation and scalar prices rejected in both directions
        with pytest.raises(DomainValidationError, match="PriceObservation"):
            calculate_historical_volatility_from_observations([obs[0], Decimal("101"), obs[2]])  # type: ignore[list-item]
        with pytest.raises(DomainValidationError, match="Mixed PriceObservation"):
            calculate_historical_volatility([Decimal("100"), obs[1], Decimal("102")])  # type: ignore[arg-type]

        # Non-sequence observations rejected explicitly
        with pytest.raises(DomainValidationError, match="sequence"):
            calculate_historical_volatility_from_observations("100,101,102")  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError, match="sequence"):
            calculate_historical_volatility({obs[0], obs[1], obs[2]})  # type: ignore[arg-type]

    def test_rolling_historical_volatility_invariants_and_oracle_agreement(self) -> None:
        base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
        obs = [
            PriceObservation(observed_at=base + timedelta(hours=i), price=Decimal(p))
            for i, p in enumerate(["100", "102", "101", "105", "103", "106"])
        ]
        prices = [o.price for o in obs]
        w = 3  # 3 returns => 4 prices per window, total 5 returns => 3 rolling points
        roll = calculate_rolling_historical_volatility(obs, window=w, annualization_factor=252)
        assert isinstance(roll, RollingHistoricalVolatilityResult)
        assert roll.observation_spacing_verified is True
        assert len(roll.points) == (len(prices) - 1) - w + 1
        for k, pt in enumerate(roll.points):
            assert pt.window_end_index == k + w
            assert pt.observed_at == obs[k + w].observed_at
            sub_hv = calculate_historical_volatility(
                prices[k : k + w + 1], annualization_factor=252
            )
            assert pt.periodic_volatility == sub_hv.periodic_volatility
            assert pt.annualized_volatility == sub_hv.annualized_volatility
            ref = _o_hv(prices[k : k + w + 1], Decimal("252"))
            assert pt.annualized_volatility == ref["annualized"]

        # Full-return window matches single historical volatility calculation
        roll_full = calculate_rolling_historical_volatility(obs, window=5)
        assert len(roll_full.points) == 1
        assert (
            roll_full.points[0].annualized_volatility
            == calculate_historical_volatility(obs).annualized_volatility
        )

        # Validation failures reject whole series without partial output
        with pytest.raises(DomainValidationError, match="window"):
            calculate_rolling_historical_volatility(obs, window=1)
        with pytest.raises(DomainValidationError, match="exceed"):
            calculate_rolling_historical_volatility(obs, window=6)
        with pytest.raises(DomainValidationError):
            calculate_rolling_historical_volatility(obs, window=True)
        bad_obs = [
            *obs[:-1],
            PriceObservation(observed_at=base + timedelta(hours=10), price=Decimal("107")),
        ]
        with pytest.raises(DomainValidationError, match="Irregular"):
            calculate_rolling_historical_volatility(bad_obs, window=2)

    @pytest.mark.parametrize(
        "geom_prices",
        [
            ["100", "110", "121"],
            ["100", "200", "400"],
            ["100", "150", "225"],
            ["3", "3.3", "3.63"],
            ["1", "10", "100"],
            ["100", "110", "121", "133.1"],
            ["2", "5", "12.5", "31.25"],
            ["50", "50", "50", "50"],
        ],
    )
    def test_exact_geometric_progressions_have_exact_zero_variance(
        self, geom_prices: list[str]
    ) -> None:
        res = calculate_historical_volatility(geom_prices, annualization_factor=252)
        ref = _o_hv([Decimal(x) for x in geom_prices], Decimal("252"))
        assert res.mean_log_return == ref["mean"]
        assert res.mean_log_return == res.log_returns[0]
        assert res.sample_variance == Decimal("0.00")
        assert res.periodic_volatility == Decimal("0.00")
        assert res.annualized_volatility == Decimal("0.00")

        # Scaling and annualization invariance preserve exact zero variance
        scaled = [Decimal("3.75") * Decimal(x) for x in geom_prices]
        res_scaled = calculate_historical_volatility(scaled, annualization_factor="365")
        assert res_scaled.sample_variance == Decimal("0.00")
        assert res_scaled.annualized_volatility == Decimal("0.00")

    def test_nearly_equal_and_70_digit_indistinguishable_unequal_ratios_detected(self) -> None:
        # 1. Very close but genuinely unequal prices -> non-zero sample variance
        close_prices = ["100", "110", "121.000001"]
        close_res = calculate_historical_volatility(close_prices)
        close_ref = _o_hv([Decimal(x) for x in close_prices], Decimal("252"))
        assert close_res.sample_variance > Decimal("0")
        assert close_res.sample_variance == close_ref["variance"]
        assert close_res.annualized_volatility == close_ref["annualized"]

        # 2. Unequal ratios differing beyond 70 working digits must NEVER be classified equal!
        p_near = [Decimal("100"), Decimal("110"), Decimal("121." + "0" * 74 + "1")]
        assert vol_mod._has_exact_equal_ratios(tuple(p_near)) is False

        # 3. Rolling HV window containing an exact geometric progression alongside a non-zero window
        mixed = ["100", "110", "121", "130"]
        roll = calculate_rolling_historical_volatility(mixed, window=2)
        assert len(roll.points) == 2
        assert roll.points[0].periodic_volatility == Decimal("0.00")
        assert roll.points[0].annualized_volatility == Decimal("0.00")
        assert roll.points[1].periodic_volatility > Decimal("0")
        assert roll.points[1].annualized_volatility > Decimal("0")

        # 4. Strict caller Decimal traps preserved for exact geometric & unequal HV
        with localcontext() as ctx:
            ctx.prec = 6
            ctx.rounding = ROUND_FLOOR
            ctx.Emin = -10
            ctx.Emax = 10
            for trap in (
                InvalidOperation,
                FloatOperation,
                DivisionByZero,
                Overflow,
                Underflow,
                Subnormal,
                Inexact,
                Rounded,
                Clamped,
            ):
                ctx.traps[trap] = True
            ctx.clear_flags()
            traps_before = dict(ctx.traps)

            geom_out = calculate_historical_volatility(["100", "110", "121"])
            assert geom_out.sample_variance == Decimal("0.00")
            assert geom_out.annualized_volatility == Decimal("0.00")
            assert calculate_historical_volatility(close_prices) == close_res
            assert ctx.prec == 6
            assert ctx.rounding == ROUND_FLOOR
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == traps_before
            assert all(not flag for flag in ctx.flags.values())


# ---------------------------------------------------------------------------
# 3. Implied Volatility Engine, Oracle, Bounds & Plateau Tests
# ---------------------------------------------------------------------------


class TestImpliedVolatilityEngine:
    """Verify BSM IV solver, bounds, bracket invariants, Newton/bisection, and plateaus."""

    @pytest.mark.parametrize(
        ("opt", "spot", "strike", "t_exp", "rate", "true_vol"),
        [
            (OptionType.CALL, "100", "100", "1", "0.05", "0.20"),
            (OptionType.PUT, "100", "100", "1", "0.05", "0.20"),
            (OptionType.CALL, "120", "100", "0.5", "0.03", "0.35"),
            (OptionType.PUT, "120", "100", "0.5", "-0.02", "0.35"),
            (OptionType.CALL, "80", "100", "1.5", "-0.04", "0.25"),
            (OptionType.PUT, "80", "100", "0.25", "0.02", "0.55"),
            (OptionType.CALL, "100", "100", "0.05", "0.01", "0.01"),
            (OptionType.PUT, "100", "100", "2.0", "0", "3.50"),
        ],
    )
    def test_matches_independent_oracle_and_revalidates_bsm_price(
        self,
        opt: OptionType,
        spot: str,
        strike: str,
        t_exp: str,
        rate: str,
        true_vol: str,
    ) -> None:
        s, k, t, r, v = (
            Decimal(spot),
            Decimal(strike),
            Decimal(t_exp),
            Decimal(rate),
            Decimal(true_vol),
        )
        # Generate market price from independent oracle rather than production BSM!
        mkt_price = _o_round28(_o_bsm_price(opt, s, k, t, r, v, prec=80))
        res = calculate_implied_volatility(opt, mkt_price, s, k, t, r)
        assert isinstance(res, ImpliedVolatilityResult)
        assert res.converged is True
        assert res.is_exact_lower_bound is False
        assert res.iterations >= 1

        oracle_iv = _o_brent_iv(opt, mkt_price, s, k, t, r, prec=80)
        vol_bound = Decimal("1e-12") * max(Decimal("1"), v)
        assert (res.implied_volatility - oracle_iv).copy_abs() <= vol_bound
        assert (res.implied_volatility - v).copy_abs() <= vol_bound

        # Returned rounded IV must re-evaluate cleanly against production BSM
        reval = calculate_bsm_price(opt, s, k, t, r, res.implied_volatility).theoretical_price
        assert reval == res.theoretical_price_at_iv
        assert (reval - mkt_price).copy_abs() <= Decimal("1e-14") + Decimal("1e-12") * mkt_price

    def test_bsm_monotonicity_bounds_and_exact_lower_bound_convention(self) -> None:
        # Verify BSM monotonicity across volatilities
        s, k, t, r = Decimal("110"), Decimal("100"), Decimal("1"), Decimal("0.05")
        vols = [Decimal("0"), Decimal("0.05"), Decimal("0.20"), Decimal("0.80"), Decimal("3.0")]
        for opt in (OptionType.CALL, OptionType.PUT):
            prices = [calculate_bsm_price(opt, s, k, t, r, sig).theoretical_price for sig in vols]
            assert prices == sorted(prices)

        # Call & negative-rate Put no-arbitrage boundaries
        df_neg = calculate_discount_factor(Decimal("-0.04"), Decimal("1"))
        v_min_call = calculate_bsm_price(OptionType.CALL, s, k, t, r, "0").theoretical_price
        v_min_put_neg = calculate_bsm_price(
            OptionType.PUT, "90", "100", "1", "-0.04", "0"
        ).theoretical_price
        v_max_put_neg = Context(prec=28, rounding=ROUND_HALF_EVEN).plus(Decimal("100") * df_neg)

        # Exact lower-bound convention
        lb_call = calculate_implied_volatility(OptionType.CALL, v_min_call, s, k, t, r)
        assert lb_call.is_exact_lower_bound is True
        assert lb_call.implied_volatility == Decimal("0.00")
        assert lb_call.iterations == 0
        assert lb_call.residual == Decimal("0.00")

        lb_put_neg = calculate_implied_volatility(
            OptionType.PUT, v_min_put_neg, "90", "100", "1", "-0.04"
        )
        assert lb_put_neg.is_exact_lower_bound is True
        assert lb_put_neg.implied_volatility == Decimal("0.00")

        # Strictly below lower bound raises PricingCalculationError
        with pytest.raises(PricingCalculationError, match="no-arbitrage"):
            calculate_implied_volatility(
                OptionType.CALL, v_min_call - Decimal("0.0001"), s, k, t, r
            )
        with pytest.raises(PricingCalculationError, match="no-arbitrage"):
            calculate_implied_volatility(
                OptionType.PUT, v_min_put_neg - Decimal("0.0001"), "90", "100", "1", "-0.04"
            )

        # Just above lower bound solves to positive IV
        above_lb = calculate_implied_volatility(
            OptionType.CALL, v_min_call + Decimal("0.05"), s, k, t, r
        )
        assert above_lb.is_exact_lower_bound is False
        assert above_lb.implied_volatility > Decimal("0")

        # At or above upper bound raises PricingCalculationError
        with pytest.raises(PricingCalculationError, match="no-arbitrage"):
            calculate_implied_volatility(OptionType.CALL, s, s, k, t, r)
        with pytest.raises(PricingCalculationError, match="no-arbitrage"):
            calculate_implied_volatility(OptionType.PUT, v_max_put_neg, "90", "100", "1", "-0.04")

        # Just below upper bound solves cleanly with large volatility
        near_ub_cfg = ImpliedVolatilityConfig(max_volatility=Decimal("50"))
        near_ub = calculate_implied_volatility(
            OptionType.CALL, s - Decimal("0.1"), s, k, t, r, config=near_ub_cfg
        )
        assert near_ub.implied_volatility > Decimal("5")

    def test_bracket_expansions_and_strict_sign_invariant_across_updates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Very small volatility forces lower bracket expansion below 1e-6 (sigma ~ 1e-8)
        small_v = Decimal("1e-8")
        mkt_small = calculate_bsm_price(
            OptionType.CALL, "100", "100", "1", "0", small_v
        ).theoretical_price
        res_small = calculate_implied_volatility(OptionType.CALL, mkt_small, "100", "100", "1", "0")
        assert (res_small.implied_volatility - small_v).copy_abs() <= Decimal("1e-12")

        # Very large volatility forces upper bracket expansion above 1.0 (e.g., sigma = 8)
        mkt_big = calculate_bsm_price(
            OptionType.CALL, "100", "100", "1", "0", "8"
        ).theoretical_price
        res_big = calculate_implied_volatility(OptionType.CALL, mkt_big, "100", "100", "1", "0")
        assert (res_big.implied_volatility - Decimal("8")).copy_abs() <= Decimal("8e-12")

        # Verify bracket expansion failures outside configured [min_volatility, max_volatility]
        with pytest.raises(PricingCalculationError, match="max_volatility"):
            calculate_implied_volatility(
                OptionType.CALL,
                mkt_big,
                "100",
                "100",
                "1",
                "0",
                config=ImpliedVolatilityConfig(max_volatility=Decimal("5")),
            )
        with pytest.raises(PricingCalculationError, match="min_volatility"):
            calculate_implied_volatility(
                OptionType.CALL,
                mkt_small,
                "100",
                "100",
                "1",
                "0",
                config=ImpliedVolatilityConfig(min_volatility=Decimal("1e-6")),
            )

        # Verify strict bracket invariant holds when Vega is zero (bisection fallback)
        monkeypatch.setattr(vol_mod, "calculate_vega", lambda *_a, **_kw: Decimal("0"))
        mkt_mid = calculate_bsm_price(
            OptionType.CALL, "100", "100", "1", "0.05", "0.25"
        ).theoretical_price
        res_bisect = calculate_implied_volatility(
            OptionType.CALL, mkt_mid, "100", "100", "1", "0.05"
        )
        assert (res_bisect.implied_volatility - Decimal("0.25")).copy_abs() <= Decimal("1e-12")

    def test_newton_safeguard_bisection_fallback_when_vega_raises_or_undershoots(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Vega raises PricingCalculationError => bisection fallback still converges
        def _boom(*_a: object, **_kw: object) -> Decimal:
            raise PricingCalculationError("vega overflow")

        monkeypatch.setattr(vol_mod, "calculate_vega", _boom)
        mkt = calculate_bsm_price(
            OptionType.PUT, "100", "105", "0.5", "0.02", "0.30"
        ).theoretical_price
        res = calculate_implied_volatility(OptionType.PUT, mkt, "100", "105", "0.5", "0.02")
        assert (res.implied_volatility - Decimal("0.30")).copy_abs() <= Decimal("1e-12")

        # 2. Tiny positive Vega proposing jump outside bracket => bisection fallback
        monkeypatch.setattr(vol_mod, "calculate_vega", lambda *_a, **_kw: Decimal("1e-40"))
        res2 = calculate_implied_volatility(OptionType.PUT, mkt, "100", "105", "0.5", "0.02")
        assert (res2.implied_volatility - Decimal("0.30")).copy_abs() <= Decimal("1e-12")

    def test_plateaus_at_endpoints_midpoint_and_newton_candidates_raise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Construct deterministic quantized plateau tests via calculate_bsm_price monkeypatch at:
        # (a) lower endpoint, (b) upper endpoint, (c) midpoint, (d) Newton candidate.
        def _fake_result(price: Decimal) -> BsmPricingResult:
            return BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0"),
                volatility=Decimal("0.20"),
                theoretical_price=price,
                intrinsic_value=Decimal("0"),
                time_value=price,
                discount_factor=Decimal("1"),
                discounted_strike=Decimal("100"),
                d1=Decimal("0.1"),
                d2=Decimal("-0.1"),
            )

        # Midpoint plateau around [0.4, 0.6] returning exact target 5.0
        def _mid_plateau(
            *_args: object,
            volatility: Decimal,
            **_kwargs: object,
        ) -> BsmPricingResult:
            v = Decimal(volatility)
            if v == Decimal("0"):
                return _fake_result(Decimal("0"))
            if v < Decimal("0.4"):
                return _fake_result(Decimal("3"))
            if v <= Decimal("0.6"):
                return _fake_result(Decimal("5"))
            return _fake_result(Decimal("8"))

        monkeypatch.setattr(vol_mod, "calculate_bsm_price", _mid_plateau)
        with pytest.raises(PricingCalculationError, match="plateau"):
            calculate_implied_volatility(OptionType.CALL, "5", "100", "100", "1", "0")

        # Lower-bracket plateau at min_volatility
        def _lo_plateau(
            *_args: object,
            volatility: Decimal,
            **_kwargs: object,
        ) -> BsmPricingResult:
            v = Decimal(volatility)
            if v == Decimal("0"):
                return _fake_result(Decimal("0"))
            if v <= Decimal("0.5"):
                return _fake_result(Decimal("5"))
            return _fake_result(Decimal("8"))

        monkeypatch.setattr(vol_mod, "calculate_bsm_price", _lo_plateau)
        with pytest.raises(PricingCalculationError, match="min_volatility"):
            calculate_implied_volatility(OptionType.CALL, "5", "100", "100", "1", "0")

        # Upper-bracket plateau at max_volatility
        def _hi_plateau(
            *_args: object,
            volatility: Decimal,
            **_kwargs: object,
        ) -> BsmPricingResult:
            v = Decimal(volatility)
            if v == Decimal("0"):
                return _fake_result(Decimal("0"))
            if v < Decimal("0.5"):
                return _fake_result(Decimal("3"))
            return _fake_result(Decimal("5"))

        monkeypatch.setattr(vol_mod, "calculate_bsm_price", _hi_plateau)
        with pytest.raises(PricingCalculationError, match="max_volatility"):
            calculate_implied_volatility(
                OptionType.CALL,
                "5",
                "100",
                "100",
                "1",
                "0",
                config=ImpliedVolatilityConfig(max_volatility=Decimal("1")),
            )

        # Newton-candidate zero hit landing on plateau [0.24, 0.36]
        def _newton_plateau(
            *_args: object,
            volatility: Decimal,
            **_kwargs: object,
        ) -> BsmPricingResult:
            v = Decimal(volatility)
            if v == Decimal("0"):
                return _fake_result(Decimal("0"))
            if v < Decimal("0.24"):
                return _fake_result(v * Decimal("20"))
            if v <= Decimal("0.36"):
                return _fake_result(Decimal("5"))
            return _fake_result(Decimal("5") + (v - Decimal("0.36")) * Decimal("20"))

        monkeypatch.setattr(vol_mod, "calculate_bsm_price", _newton_plateau)
        monkeypatch.setattr(vol_mod, "calculate_vega", lambda *_a, **_kw: Decimal("20"))
        with pytest.raises(PricingCalculationError, match="plateau"):
            calculate_implied_volatility(OptionType.CALL, "5", "100", "100", "1", "0")

    def test_max_iterations_exhaustion_revalidation_failure_and_context_isolation(
        self,
    ) -> None:
        mkt = calculate_bsm_price(
            OptionType.CALL, "100", "100", "1", "0.05", "0.25"
        ).theoretical_price
        with pytest.raises(PricingCalculationError, match="did not converge within 2 iterations"):
            calculate_implied_volatility(
                OptionType.CALL,
                mkt,
                "100",
                "100",
                "1",
                "0.05",
                config=ImpliedVolatilityConfig(max_iterations=2),
            )

        # Invalid arguments rejected cleanly
        with pytest.raises(DomainValidationError):
            calculate_implied_volatility(OptionType.CALL, "-1", "100", "100", "1", "0.05")
        for bad in (True, 0.25, Decimal("NaN"), Decimal("Infinity")):
            with pytest.raises(DomainValidationError):
                calculate_implied_volatility(OptionType.CALL, bad, "100", "100", "1", "0.05")  # type: ignore[arg-type]

        # Strict caller Decimal context and all traps preserved identically across HV and IV
        prices = ["100", "102", "101", "104"]
        expected_hv = calculate_historical_volatility(prices)
        expected_iv = calculate_implied_volatility(OptionType.CALL, mkt, "100", "100", "1", "0.05")

        with localcontext() as ctx:
            ctx.prec = 6
            ctx.rounding = ROUND_FLOOR
            ctx.Emin = -10
            ctx.Emax = 10
            for trap in (
                InvalidOperation,
                FloatOperation,
                DivisionByZero,
                Overflow,
                Underflow,
                Subnormal,
                Inexact,
                Rounded,
                Clamped,
            ):
                ctx.traps[trap] = True
            ctx.clear_flags()
            traps_before = dict(ctx.traps)

            assert calculate_historical_volatility(prices) == expected_hv
            assert (
                calculate_implied_volatility(OptionType.CALL, mkt, "100", "100", "1", "0.05")
                == expected_iv
            )
            assert ctx.prec == 6
            assert ctx.rounding == ROUND_FLOOR
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == traps_before
            assert all(not flag for flag in ctx.flags.values())

    def test_high_precision_market_price_boundary_rounding_m01(self) -> None:
        # Call (S=110, K=100, T=1, r=0): exact v_min = 10, v_max = 110
        # 1. >28-digit prices strictly above v_min that round to v_min -> PricingCalculationError
        for near_lo in (Decimal("10." + "0" * 34 + "1"), Decimal("10." + "0" * 26 + "4")):
            with pytest.raises(PricingCalculationError, match="rounds to"):
                calculate_implied_volatility(OptionType.CALL, near_lo, "110", "100", "1", "0")

        # 2. Negative-rate Put >28-digit price just above v_min that rounds to v_min
        v_min_put = calculate_bsm_price(
            OptionType.PUT, "90", "100", "1", "-0.04", "0"
        ).theoretical_price
        near_lo_put = Context(prec=50, rounding=ROUND_HALF_EVEN).add(v_min_put, Decimal("1e-35"))
        with pytest.raises(PricingCalculationError, match="rounds to"):
            calculate_implied_volatility(OptionType.PUT, near_lo_put, "90", "100", "1", "-0.04")

        # 3. >28-digit prices strictly below v_max that round to v_max -> PricingCalculationError
        for near_hi in (Decimal("109." + "9" * 34), Decimal("109." + "9" * 25 + "6")):
            with pytest.raises(PricingCalculationError, match="upper"):
                calculate_implied_volatility(OptionType.CALL, near_hi, "110", "100", "1", "0")

        # 4. Just outside lower bound raises no-arbitrage PricingCalculationError; exact v_min works
        with pytest.raises(PricingCalculationError, match="no-arbitrage"):
            calculate_implied_volatility(
                OptionType.CALL, Decimal("9." + "9" * 34), "110", "100", "1", "0"
            )
        exact_lb = calculate_implied_volatility(
            OptionType.CALL, Decimal("10"), "110", "100", "1", "0"
        )
        assert exact_lb.is_exact_lower_bound is True
        assert exact_lb.implied_volatility == Decimal("0.00")

        # 5. Immediately inside public 28-digit boundaries (10 + 6e-27 -> 10 + 1 ULP_28)
        inside_lo = Decimal("10." + "0" * 26 + "6")
        res_in_lo = calculate_implied_volatility(
            OptionType.CALL,
            inside_lo,
            "110",
            "100",
            "1",
            "0",
            config=ImpliedVolatilityConfig(vol_tolerance=Decimal("1e-2")),
        )
        assert res_in_lo.is_exact_lower_bound is False
        assert res_in_lo.market_price == Decimal("10.00000000000000000000000001")
        assert res_in_lo.implied_volatility > Decimal("0")

    def test_revalidation_failures_degenerate_bracket_midpoint_hit_and_tolerance_overflow(
        self,
    ) -> None:
        # 1. Revalidation residual failure inside _validate_and_build_iv_result
        cfg = ImpliedVolatilityConfig()
        with pytest.raises(PricingCalculationError, match="Re-evaluated BSM price residual"):
            vol_mod._validate_and_build_iv_result(
                option_type=OptionType.CALL,
                spot=Decimal("100"),
                strike=Decimal("100"),
                time_exp=Decimal("1"),
                rate=Decimal("0.05"),
                market_price=Decimal("10.45058357218556678165123121"),
                v_min=Decimal("4.87705754992859909085746802"),
                v_max=Decimal("100"),
                cand=Decimal("0.30"),
                lo=Decimal("0.2999999999999"),
                hi=Decimal("0.3000000000001"),
                iters=3,
                cfg=cfg,
                tol_v=Decimal("1e-12"),
            )

        # 2. Final bracket-containment failure inside _validate_and_build_iv_result
        with pytest.raises(PricingCalculationError, match="outside the converged bracket"):
            vol_mod._validate_and_build_iv_result(
                option_type=OptionType.CALL,
                spot=Decimal("100"),
                strike=Decimal("100"),
                time_exp=Decimal("1"),
                rate=Decimal("0.05"),
                market_price=Decimal("10.45058357218556678165123121"),
                v_min=Decimal("4.87705754992859909085746802"),
                v_max=Decimal("100"),
                cand=Decimal("0.20000000000000"),
                lo=Decimal("0.20000000000010"),
                hi=Decimal("0.20000000000020"),
                iters=3,
                cfg=cfg,
                tol_v=Decimal("1e-10"),
            )

        # 3. Degenerate initial bracket (min_volatility >= 1.0 -> lo >= hi) & initial midpoint hit
        mkt_2 = calculate_bsm_price(
            OptionType.CALL, "100", "100", "1", "0.05", "2.0"
        ).theoretical_price
        res_mid0 = calculate_implied_volatility(
            OptionType.CALL,
            mkt_2,
            "100",
            "100",
            "1",
            "0.05",
            config=ImpliedVolatilityConfig(
                min_volatility=Decimal("1.5"),
                max_volatility=Decimal("2.5"),
                vol_tolerance=Decimal("1.0"),
                price_abs_tolerance=Decimal("1e-6"),
                price_rel_tolerance=Decimal("1e-6"),
            ),
        )
        assert res_mid0.iterations == 0
        assert res_mid0.is_exact_lower_bound is False
        assert res_mid0.implied_volatility == Decimal("2.0")

        # 4. Exact-width plateau termination (fx_new == 0 and width_now <= req_w_new)
        mkt_025 = calculate_bsm_price(
            OptionType.CALL, "100", "100", "1", "0.05", "0.25"
        ).theoretical_price
        res_exact_w = calculate_implied_volatility(
            OptionType.CALL,
            mkt_025,
            "100",
            "100",
            "1",
            "0.05",
            config=ImpliedVolatilityConfig(vol_tolerance=Decimal("0.5")),
        )
        assert res_exact_w.converged is True
        assert res_exact_w.iterations >= 1

        # 5. L-02: _compute_combined_price_tolerance Overflow -> PricingCalculationError
        with localcontext() as ctx:
            ctx.prec = 6
            ctx.traps[Overflow] = True
            ctx.clear_flags()
            with pytest.raises(PricingCalculationError, match="tolerance calculation overflowed"):
                vol_mod._compute_combined_price_tolerance(
                    Decimal("9e999999"), Decimal("1e-14"), Decimal("10")
                )
            assert ctx.prec == 6
            assert ctx.traps[Overflow] is True
            assert all(not flag for flag in ctx.flags.values())

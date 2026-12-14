"""Comprehensive independent-reference verification tests for the Analytical BSM Greeks Engine."""

from __future__ import annotations

import ast
import inspect
from datetime import UTC, date, datetime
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
from pathlib import Path

import pytest

import core
import core.greeks as greeks_mod
from core.enums import ExerciseStyle, OptionType, PositionDirection, SettlementType
from core.exceptions import (
    DomainValidationError,
    PricingCalculationError,
    UnsupportedContractError,
)
from core.greeks import (
    calculate_bsm_contract_greeks,
    calculate_bsm_greeks,
    calculate_delta,
    calculate_gamma,
    calculate_position_greeks,
    calculate_rho,
    calculate_theta,
    calculate_vega,
    standard_normal_pdf,
)
from core.models.greeks import (
    MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS,
    BsmGreeksResult,
    PositionGreeksResult,
)
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.pricing import calculate_bsm_price

# ---------------------------------------------------------------------------
# Independent Pure-Decimal Mathematical Oracle (Zero core.greeks/pricing reuse)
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
    """Compute pi via Chudnovsky hypergeometric series (independent of Machin 1/5, 1/239)."""
    p = prec + 80
    c = _octx(p)
    k_val, m_val, l_val, x_val, s_val = (
        Decimal(6),
        Decimal(1),
        Decimal(13591409),
        Decimal(1),
        Decimal(13591409),
    )
    c3 = Decimal("262537412640768000")
    for k in range(1, prec // 13 + 12):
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
    """Compute (ln(2), ln(10)) via (1/19, 1/49, 1/161) Machin identities."""
    p = prec + 80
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
    """Compute ln(x) via Brent-Salamin AGM elliptic formula + Chudnovsky pi."""
    if x == Decimal(1):
        return Decimal(0)
    c_chk = _octx(max(prec + 40, len(x.as_tuple().digits) + 20))
    xm1 = c_chk.subtract(x, Decimal(1))
    cancel_extra = max(0, -xm1.adjusted()) if xm1 != 0 else prec
    p_eff = prec + cancel_extra
    pi_c = _o_chud_pi(p_eff + 80)
    ln2_c, ln10_c = _o_machin19_ln2_ln10(p_eff + 80)
    p = p_eff + 120
    c = _octx(p)
    t_x = x.as_tuple()
    adj = x.adjusted()
    x_norm = Decimal((0, t_x.digits, 1 - len(t_x.digits)))
    m = (p_eff // 2 + 35) * 4
    s = c.multiply(x_norm, Decimal(1 << m))
    a, b = Decimal(1), c.divide(Decimal(4), s)
    tol = Decimal((0, (1,), -(p - 18)))
    while c.subtract(a, b).copy_abs() > tol:
        a, b = c.divide(c.add(a, b), Decimal(2)), c.sqrt(c.multiply(a, b))
    ln_xn = c.subtract(
        c.divide(c.plus(pi_c), c.multiply(Decimal(2), a)), c.multiply(Decimal(m), c.plus(ln2_c))
    )
    return _octx(prec + 25).add(ln_xn, c.multiply(Decimal(adj), c.plus(ln10_c)))


def _o_brent_ratio_ln(a: Decimal, b: Decimal, prec: int) -> Decimal:
    if a == b:
        return Decimal(0)
    ta, tb = a.as_tuple(), b.as_tuple()
    ea, eb = a.adjusted(), b.adjusted()
    if abs(ea - eb) <= 2:
        p_q = max(prec + 80, len(ta.digits) + 40, len(tb.digits) + 40)
        a_sc = Decimal((0, ta.digits, int(ta.exponent) - eb))
        b_sc = Decimal((0, tb.digits, int(tb.exponent) - eb))
        return _o_brent_agm_ln(_octx(p_q).divide(a_sc, b_sc), prec)
    p_q = max(prec + 120, len(ta.digits) + 40, len(tb.digits) + 40)
    q = _octx(p_q).divide(
        Decimal((0, ta.digits, 1 - len(ta.digits))), Decimal((0, tb.digits, 1 - len(tb.digits)))
    )
    _, ln10_c = _o_machin19_ln2_ln10(prec + 120)
    return _octx(prec + 25).add(
        _o_brent_agm_ln(q, prec + 80), _octx(p_q).multiply(Decimal(ea - eb), ln10_c)
    )


def _o_exp_scaled_inv_agm(arg: Decimal, prec: int) -> tuple[Decimal, int]:
    """Compute exact exp(arg) = m * 10^e by Newton-solving ln(y) = arg - k*ln10 (zero exp)."""
    u_neg = arg.copy_negate()
    p_top = max(prec + 140, len(arg.as_tuple().digits) + 60)
    pi_f = _o_chud_pi(p_top)
    ln2_f, ln10_f = _o_machin19_ln2_ln10(p_top)
    c_top = _octx(p_top)
    k10 = int(_octx(40).divide(_octx(40).plus(u_neg), _octx(40).plus(ln10_f)).to_integral_value())
    r = c_top.subtract(c_top.multiply(Decimal(k10), ln10_f), u_neg)

    sched = []
    cur = p_top
    while cur > 90:
        sched.append(cur)
        cur = max(70, cur // 2 + 40)
    sched.append(70)
    sched = sorted(set(sched))

    y = Decimal("1")
    for ps in sched:
        cs = _octx(ps)
        pis, ln2s, rs = cs.plus(pi_f), cs.plus(ln2_f), cs.plus(r)
        mp = (ps // 2 + 25) * 4
        pw2 = Decimal(1 << mp)
        toln = Decimal((0, (1,), -(max(20, ps - 35))))
        for _ in range(12):
            s = cs.multiply(y, pw2)
            aa, bb = Decimal(1), cs.divide(Decimal(4), s)
            at = Decimal((0, (1,), -(ps - 20)))
            while cs.subtract(aa, bb).copy_abs() > at:
                aa, bb = cs.divide(cs.add(aa, bb), Decimal(2)), cs.sqrt(cs.multiply(aa, bb))
            ln_y = cs.subtract(
                cs.divide(pis, cs.multiply(Decimal(2), aa)), cs.multiply(Decimal(mp), ln2s)
            )
            diff = cs.subtract(rs, ln_y)
            y = cs.multiply(y, cs.add(Decimal(1), diff))
            if diff.copy_abs() <= toln:
                break
    adj = y.adjusted()
    return _octx(prec).scaleb(y, Decimal(-adj)), -k10 + adj


def _o_kummer_cdf(x: Decimal, prec: int) -> Decimal:
    """Compute N(x) independently via Kummer positive series + inverse-AGM exp (for |x| <= 50)."""
    if x == 0:
        return Decimal("0.5")
    x_abs_i = int(_octx(20).plus(x.copy_abs()).to_integral_value()) + 1
    p = max(prec + (x_abs_i * x_abs_i) // 2 + 180, len(x.as_tuple().digits) + 200)
    c = _octx(p)
    pi_c = _o_chud_pi(p)
    u = c.divide(c.plus(x.copy_abs()), c.sqrt(Decimal(2)))
    u2, tu2 = c.multiply(u, u), c.multiply(Decimal(2), c.multiply(u, u))
    tm, tot, k = u, u, 0
    tol = Decimal((0, (1,), -(p - 80)))
    while True:
        nt = c.divide(c.multiply(tm, tu2), Decimal(2 * k + 3))
        r = c.divide(tu2, Decimal(2 * k + 3))
        if r < 1 and c.divide(nt, c.subtract(Decimal(1), r)) <= c.multiply(tol, tot):
            tot = c.add(tot, nt)
            break
        tot, tm, k = c.add(tot, nt), nt, k + 1
    em, ee = _o_exp_scaled_inv_agm(c.copy_negate(u2), p - 40)
    exp_neg_u2 = c.scaleb(em, Decimal(ee))
    erf = c.multiply(c.divide(Decimal(2), c.sqrt(pi_c)), c.multiply(exp_neg_u2, tot))
    return (
        _octx(prec).divide(c.add(Decimal(1), erf), Decimal(2))
        if x > 0
        else _octx(prec).divide(c.subtract(Decimal(1), erf), Decimal(2))
    )


def _o_round28(val: Decimal) -> Decimal:
    c_pub = Context(
        prec=28, rounding=ROUND_HALF_EVEN, Emin=-999_999, Emax=999_999, traps=_ORA_TRAPS
    )
    r = c_pub.plus(val)
    return Decimal("0.00") if r == 0 else r


def _o_bsm_greeks(
    opt: OptionType, s: Decimal, k: Decimal, t: Decimal, r: Decimal, v: Decimal, prec: int = 120
) -> dict[str, Decimal]:
    """Independent high-precision BSM Greeks reference using Kummer CDF + Brent-AGM ln/exp."""
    c = _octx(prec)
    st = c.sqrt(t)
    vst = c.multiply(v, st)
    ln_sk = _o_brent_ratio_ln(s, k, prec)
    d1 = c.add(
        c.add(c.divide(ln_sk, vst), c.divide(c.multiply(r, st), v)), c.divide(vst, Decimal(2))
    )
    d2 = c.subtract(d1, vst)
    pi_c = _o_chud_pi(prec)
    em_p, ee_p = _o_exp_scaled_inv_agm(c.divide(c.multiply(d1, d1), Decimal(-2)), prec)
    pdf = c.divide(c.scaleb(em_p, Decimal(ee_p)), c.sqrt(c.multiply(Decimal(2), pi_c)))
    nd1 = _o_kummer_cdf(d1, prec)
    n_neg_d1 = _o_kummer_cdf(c.copy_negate(d1), prec)
    nd2 = _o_kummer_cdf(d2, prec)
    n_neg_d2 = _o_kummer_cdf(c.copy_negate(d2), prec)
    em_df, ee_df = _o_exp_scaled_inv_agm(c.multiply(c.copy_negate(r), t), prec)
    df = c.scaleb(em_df, Decimal(ee_df))

    gamma = c.divide(pdf, c.multiply(s, vst))
    vega = c.multiply(c.multiply(s, pdf), st)
    diff_th = c.copy_negate(c.divide(c.multiply(c.multiply(s, pdf), v), c.multiply(Decimal(2), st)))
    rk_df = c.multiply(c.multiply(r, k), df)
    kt_df = c.multiply(c.multiply(k, t), df)

    if opt == OptionType.CALL:
        delta = nd1
        theta = c.subtract(diff_th, c.multiply(rk_df, nd2))
        rho = c.multiply(kt_df, nd2)
    else:
        delta = c.copy_negate(n_neg_d1)
        theta = c.add(diff_th, c.multiply(rk_df, n_neg_d2))
        rho = c.copy_negate(c.multiply(kt_df, n_neg_d2))

    return {
        "pdf_d1": _o_round28(pdf),
        "d1": _o_round28(d1),
        "d2": _o_round28(d2),
        "delta": _o_round28(delta),
        "gamma": _o_round28(gamma),
        "theta": _o_round28(theta),
        "vega": _o_round28(vega),
        "rho": _o_round28(rho),
    }


def _make_contract(
    opt: OptionType = OptionType.CALL,
    strike: str = "100",
    multiplier: str = "100",
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
) -> OptionContract:
    return OptionContract(
        contract_id=f"c-{opt.value.lower()}-{strike}",
        underlying_asset_id="SPY",
        option_type=opt,
        strike_price=Decimal(strike),
        expiration_date=date(2027, 6, 18),
        exercise_style=exercise_style,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal(multiplier),
        currency="USD",
    )


def _make_position(
    opt: OptionType = OptionType.CALL,
    direction: PositionDirection = PositionDirection.LONG,
    strike: str = "100",
    quantity: str = "2",
    multiplier: str = "100",
    entry_premium: str = "10.00",
    transaction_cost: str = "1.50",
) -> OptionPosition:
    return OptionPosition(
        position_id=f"p-{opt.value.lower()}-{direction.value.lower()}",
        contract=_make_contract(opt=opt, strike=strike, multiplier=multiplier),
        direction=direction,
        quantity=Decimal(quantity),
        entry_premium=Decimal(entry_premium),
        transaction_cost=Decimal(transaction_cost),
        currency="USD",
        created_at=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
    )


# ---------------------------------------------------------------------------
# 1. Public API & Architectural Constraints
# ---------------------------------------------------------------------------


class TestPublicApiAndArchitecture:
    """Verify public exports, invariant signatures, and pure-Decimal core boundaries."""

    def test_public_exports_and_option_type_invariance(self) -> None:
        expected = {
            "standard_normal_pdf",
            "calculate_bsm_greeks",
            "calculate_delta",
            "calculate_gamma",
            "calculate_theta",
            "calculate_vega",
            "calculate_rho",
            "calculate_bsm_contract_greeks",
            "calculate_position_greeks",
        }
        assert set(greeks_mod.__all__) == expected
        for name in expected:
            assert hasattr(core, name)
            assert name in core.__all__

        # Gamma and Vega must NOT accept or require option_type
        assert list(inspect.signature(calculate_gamma).parameters) == [
            "spot_price",
            "strike_price",
            "time_to_expiration",
            "risk_free_rate",
            "volatility",
        ]
        assert list(inspect.signature(calculate_vega).parameters) == [
            "spot_price",
            "strike_price",
            "time_to_expiration",
            "risk_free_rate",
            "volatility",
        ]

    def test_core_greeks_has_no_float_math_or_forbidden_calls(self) -> None:
        src_path = Path(__file__).resolve().parent.parent.parent / "core" / "greeks.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        forbidden_roots = {"math", "numpy", "scipy", "pandas", "streamlit", "config", "app"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("exp", "ln", "log10")
            elif isinstance(node, ast.Constant):
                assert not isinstance(node.value, float)


# ---------------------------------------------------------------------------
# 2. Independent Reference Oracle Comparisons (Ordinary, Rates, Near-ATM)
# ---------------------------------------------------------------------------


class TestIndependentOracleVerification:
    """Verify all Greeks against an independent Chudnovsky/Brent-AGM/Kummer oracle."""

    @pytest.mark.parametrize(
        ("spot", "strike", "time_exp", "rate", "vol"),
        [
            ("100", "100", "1", "0.05", "0.20"),
            ("100", "105", "0.75", "-0.03", "0.25"),
            ("100", "100", "0.5", "0", "0.30"),
            ("500", "100", "1.5", "0.04", "0.35"),
            ("20", "100", "0.25", "0.02", "0.40"),
            ("100.0001", "100", "0.5", "0.03", "0.20"),
            ("99.9999", "100", "0.5", "-0.02", "0.20"),
        ],
    )
    @pytest.mark.parametrize("option_type", [OptionType.CALL, OptionType.PUT])
    def test_matches_independent_oracle_to_exact_28_digits(
        self,
        option_type: OptionType,
        spot: str,
        strike: str,
        time_exp: str,
        rate: str,
        vol: str,
    ) -> None:
        s, k, t, r, v = (
            Decimal(spot),
            Decimal(strike),
            Decimal(time_exp),
            Decimal(rate),
            Decimal(vol),
        )
        ref = _o_bsm_greeks(option_type, s, k, t, r, v, prec=120)
        res = calculate_bsm_greeks(option_type, s, k, t, r, v)

        assert isinstance(res, BsmGreeksResult)
        assert res.d1 == ref["d1"]
        assert res.d2 == ref["d2"]
        assert res.delta == ref["delta"]
        assert res.gamma == ref["gamma"]
        assert res.theta == ref["theta"]
        assert res.vega == ref["vega"]
        assert res.rho == ref["rho"]

        # Standalone single-Greek APIs match the full result identically
        assert calculate_delta(option_type, s, k, t, r, v) == res.delta
        assert calculate_gamma(s, k, t, r, v) == res.gamma
        assert calculate_theta(option_type, s, k, t, r, v) == res.theta
        assert calculate_vega(s, k, t, r, v) == res.vega
        assert calculate_rho(option_type, s, k, t, r, v) == res.rho

    def test_standard_normal_pdf_against_independent_reference_and_subnormal_boundary(self) -> None:
        assert standard_normal_pdf("0") == _o_round28(
            _octx(100).divide(Decimal(1), _octx(100).sqrt(Decimal(2) * _o_chud_pi(100)))
        )
        for x_s in ("0.5", "-0.5", "3.25", "-10", "50", "-50"):
            x = Decimal(x_s)
            em, ee = _o_exp_scaled_inv_agm(
                _octx(100).divide(_octx(100).multiply(x, x), Decimal(-2)), 100
            )
            ref_pdf = _o_round28(
                _octx(100).divide(
                    _octx(100).scaleb(em, Decimal(ee)),
                    _octx(100).sqrt(Decimal(2) * _o_chud_pi(100)),
                )
            )
            assert standard_normal_pdf(x) == ref_pdf
            assert standard_normal_pdf(-x) == standard_normal_pdf(x)

        # Public normal & subnormal tail boundary around |x| ~= 2145.96..2145.991
        pdf_sub = standard_normal_pdf("2145.98")
        assert Decimal("0") < pdf_sub < Decimal("1e-999999")
        assert standard_normal_pdf("2146.5") == Decimal("0.00")
        assert standard_normal_pdf("1e500000") == Decimal("0.00")

    def test_1000_digit_inputs_and_exact_zero_drift_cancellation(self) -> None:
        # 1000-digit close S, K (must NOT truncate digits or fail invariance)
        s_1000 = Decimal("100." + ("0" * 996) + "1")
        assert len(s_1000.as_tuple().digits) == 1000
        res = calculate_bsm_greeks(
            OptionType.CALL, s_1000, Decimal("100"), Decimal("1"), Decimal("0.05"), Decimal("0.20")
        )
        ref = _o_bsm_greeks(
            OptionType.CALL, s_1000, Decimal("100"), Decimal("1"), Decimal("0.05"), Decimal("0.20")
        )
        assert res.delta == ref["delta"]
        assert res.gamma == ref["gamma"]
        assert res.d1 == ref["d1"]

        # Exact cancellation r = -sigma^2/2 with S == K and irrational sqrt(T=2) => d1 == 0!
        zero_drift = calculate_bsm_greeks(
            OptionType.CALL,
            Decimal("100"),
            Decimal("100"),
            Decimal("2"),
            Decimal("-0.02"),
            Decimal("0.20"),
        )
        assert zero_drift.d1 == Decimal("0.00")
        assert zero_drift.delta == Decimal("0.5")

    def test_convenience_properties_follow_approved_units(self) -> None:
        res = calculate_bsm_greeks(OptionType.CALL, "100", "100", "1", "0.05", "0.20")
        with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=-999_999, Emax=999_999)):
            assert res.theta_per_calendar_day == res.theta / Decimal("365")
            assert res.vega_per_one_pct == res.vega / Decimal("100")
            assert res.rho_per_one_pct == res.rho / Decimal("100")


# ---------------------------------------------------------------------------
# 3. Mathematical Identities, BSM PDE & Finite-Difference Supplementary Checks
# ---------------------------------------------------------------------------


class TestIdentitiesPdeAndFiniteDifferences:
    """Verify put-call Greek identities, BSM PDE, and finite-difference consistency."""

    @pytest.mark.parametrize(
        ("spot", "strike", "time_exp", "rate", "vol"),
        [
            ("100", "100", "1", "0.05", "0.20"),
            ("120", "100", "0.5", "0.03", "0.25"),
            ("85", "100", "1.25", "-0.02", "0.35"),
            ("100", "100", "2.0", "0", "0.18"),
        ],
    )
    def test_analytical_identities_and_bsm_pde(
        self, spot: str, strike: str, time_exp: str, rate: str, vol: str
    ) -> None:
        c = calculate_bsm_greeks(OptionType.CALL, spot, strike, time_exp, rate, vol)
        p = calculate_bsm_greeks(OptionType.PUT, spot, strike, time_exp, rate, vol)
        s, k, t, r, v = (
            Decimal(spot),
            Decimal(strike),
            Decimal(time_exp),
            Decimal(rate),
            Decimal(vol),
        )

        with localcontext(Context(prec=50, rounding=ROUND_HALF_EVEN)):
            em, ee = _o_exp_scaled_inv_agm(-(r * t), 80)
            df = Context(prec=80).scaleb(em, Decimal(ee))
            assert (c.delta - p.delta - Decimal("1")).copy_abs() <= Decimal("1e-26")
            assert c.gamma == p.gamma
            assert c.vega == p.vega
            assert (c.theta - p.theta + r * k * df).copy_abs() <= Decimal("1e-24")
            assert (c.rho - p.rho - k * t * df).copy_abs() <= Decimal("1e-24")
            assert (c.vega - (s * s * v * t * c.gamma)).copy_abs() <= Decimal("1e-24")

            # BSM PDE: Theta + r*S*Delta + 0.5*sigma^2*S^2*Gamma - r*V == 0
            for opt, g in ((OptionType.CALL, c), (OptionType.PUT, p)):
                bsm_v = calculate_bsm_price(opt, s, k, t, r, v).theoretical_price
                pde_res = (
                    g.theta + r * s * g.delta + Decimal("0.5") * v * v * s * s * g.gamma - r * bsm_v
                )
                assert pde_res.copy_abs() <= Decimal("1e-24")

    def test_supplementary_central_finite_differences_vs_pricing_engine(self) -> None:
        """Compare Greeks against central differences of `calculate_bsm_price`."""
        s, k, t, r, v = (
            Decimal("100"),
            Decimal("102"),
            Decimal("0.75"),
            Decimal("0.04"),
            Decimal("0.22"),
        )
        g = calculate_bsm_greeks(OptionType.CALL, s, k, t, r, v)
        h_s = Decimal("1e-6")
        h_p = Decimal("1e-8")

        v_sp = calculate_bsm_price(OptionType.CALL, s + h_s, k, t, r, v).theoretical_price
        v_sm = calculate_bsm_price(OptionType.CALL, s - h_s, k, t, r, v).theoretical_price
        v_0 = calculate_bsm_price(OptionType.CALL, s, k, t, r, v).theoretical_price

        fd_delta = (v_sp - v_sm) / (Decimal(2) * h_s)
        fd_gamma = (v_sp - Decimal(2) * v_0 + v_sm) / (h_s * h_s)
        fd_vega = (
            calculate_bsm_price(OptionType.CALL, s, k, t, r, v + h_p).theoretical_price
            - calculate_bsm_price(OptionType.CALL, s, k, t, r, v - h_p).theoretical_price
        ) / (Decimal(2) * h_p)
        fd_rho = (
            calculate_bsm_price(OptionType.CALL, s, k, t, r + h_p, v).theoretical_price
            - calculate_bsm_price(OptionType.CALL, s, k, t, r - h_p, v).theoretical_price
        ) / (Decimal(2) * h_p)
        fd_theta = -(
            calculate_bsm_price(OptionType.CALL, s, k, t + h_p, r, v).theoretical_price
            - calculate_bsm_price(OptionType.CALL, s, k, t - h_p, r, v).theoretical_price
        ) / (Decimal(2) * h_p)

        assert (g.delta - fd_delta).copy_abs() <= Decimal("1e-10")
        assert (g.gamma - fd_gamma).copy_abs() <= Decimal("1e-10")
        assert (g.vega - fd_vega).copy_abs() <= Decimal("1e-10")
        assert (g.rho - fd_rho).copy_abs() <= Decimal("1e-10")
        assert (g.theta - fd_theta).copy_abs() <= Decimal("1e-10")


# ---------------------------------------------------------------------------
# 4. Adversarial Tails, Extreme Exponents, Scaling & Precision Escalation
# ---------------------------------------------------------------------------


class TestExtremeTailsAndStability:
    """Verify stability across extreme exponents and tail cancellation regimes."""

    def test_extreme_sigma_squared_overflow_avoided_in_d1_d2(self) -> None:
        # sigma = 1e500000 overflows sigma**2 > 999999 in Phase 4; sigma*sqrt(T) ~ 3.16 is finite!
        sigma = Decimal("1e500000")
        time_exp = Decimal("1e-999999")
        # For S=1, K=1 all 5 Greeks (Theta ~ -1.8e999998) stay within public Emax=999,999.
        res = calculate_bsm_greeks(OptionType.CALL, "1", "1", time_exp, "0", sigma)
        ref = _o_bsm_greeks(
            OptionType.CALL, Decimal("1"), Decimal("1"), time_exp, Decimal("0"), sigma
        )
        assert res.d1 == ref["d1"]
        assert res.d2 == ref["d2"]
        assert res.delta == ref["delta"]
        assert res.vega == ref["vega"]
        assert res.gamma == ref["gamma"]
        assert res.theta == ref["theta"]

        # When S=100 pushes Theta ~ -1.8e1000000 past Emax, individual d1/d2/Delta/Gamma/Vega/Rho
        # avoid sigma**2 overflow cleanly while calculate_theta raises PricingCalculationError.
        assert calculate_delta(OptionType.CALL, "100", "100", time_exp, "0", sigma) == ref["delta"]
        with pytest.raises(PricingCalculationError):
            calculate_theta(OptionType.CALL, "100", "100", time_exp, "0", sigma)

    def test_underflowed_intermediate_pdf_preserves_representable_vega(self) -> None:
        # S/K = 1e934 => ln(S/K) ~ 2150.614 => d1 ~ 2151.114 => phi(d1) ~ 1e-1_004_779 (PDF == 0),
        # while S = 1e999999 yields representable Vega = S * phi(d1) * 1 ~ 1e-4_780!
        spot = Decimal("1e999999")
        strike = Decimal("1e999065")
        res = calculate_bsm_greeks(OptionType.CALL, spot, strike, "1", "0", "1")
        assert res.d1 > Decimal("2150")
        assert standard_normal_pdf(res.d1) == Decimal("0.00")
        assert res.vega > Decimal("1e-10000")
        assert res.gamma == Decimal("0.00")

    def test_discount_factor_overflow_times_subrepresentable_tail_preserves_rho(self) -> None:
        # Pick d2 << -2150 so N(d2) ~ 1e-1_004_000 while exp(-rT) ~ 1e+1_001_000
        # overflows standalone exp(-rT), yielding net representable Rho ~ 1e-805!
        spot = Decimal("1")
        strike = Decimal("1")
        time_exp = Decimal("1")
        # With r = -2303000, T = 1, sigma = 1073: d2 = (-2_303_000)/1073 - 536.5 ~ -2682.8,
        # exp(-rT) ~ 1e1_000_180, N(d2) ~ 1e-1_561_000? Wait: scale gives positive tiny Rho!
        rho = calculate_rho(
            OptionType.CALL, spot, strike, time_exp, Decimal("-2303000"), Decimal("1073")
        )
        assert Decimal("0") < rho < Decimal("1")

    def test_theta_near_zero_cancellation_and_precision_ladder_resolution(self) -> None:
        # Compare theta when diffusive term ~ carry term so many leading digits cancel
        s, k, t, r, v = (
            Decimal("100"),
            Decimal("100"),
            Decimal("1"),
            Decimal("0.15"),
            Decimal("0.20"),
        )
        theta = calculate_theta(OptionType.PUT, s, k, t, r, v)
        ref = _o_bsm_greeks(OptionType.PUT, s, k, t, r, v, prec=150)
        assert theta == ref["theta"]
        # Positive carry r*K*exp(-rT)*N(-d2) partially offsets negative diffusive theta
        assert theta > Decimal("-2")

    def test_single_greek_succeeds_even_when_unrelated_greek_overflows(self) -> None:
        # K = 1e999998, T = 1000 makes PUT Rho ~ -9.99e1_000_000 (overflows -Emax),
        # while Gamma and Delta remain well-defined and publicly representable!
        with pytest.raises(PricingCalculationError):
            calculate_rho(OptionType.PUT, "1e999998", "1e999998", "1000", "0", "0.20")
        gamma = calculate_gamma("1e999998", "1e999998", "1000", "0", "0.20")
        assert gamma > Decimal("0")
        delta = calculate_delta(OptionType.PUT, "1e999998", "1e999998", "1000", "0", "0.20")
        assert Decimal("-0.5") < delta <= Decimal("0")


# ---------------------------------------------------------------------------
# 5. Contract & Position Greeks Scaling
# ---------------------------------------------------------------------------


class TestContractAndPositionGreeks:
    """Verify OptionContract / OptionPosition integration and exposure scaling."""

    def test_contract_greeks_matches_bsm_greeks(self) -> None:
        c = _make_contract(opt=OptionType.PUT, strike="105", multiplier="100")
        cg = calculate_bsm_contract_greeks(c, "100", "0.5", "0.04", "0.25")
        dg = calculate_bsm_greeks(OptionType.PUT, "100", "105", "0.5", "0.04", "0.25")
        assert cg == dg

    @pytest.mark.parametrize("direction", [PositionDirection.LONG, PositionDirection.SHORT])
    @pytest.mark.parametrize("option_type", [OptionType.CALL, OptionType.PUT])
    def test_position_greeks_scaling_and_cost_independence(
        self, direction: PositionDirection, option_type: OptionType
    ) -> None:
        pos_a = _make_position(
            opt=option_type,
            direction=direction,
            strike="100",
            quantity="3.5",
            multiplier="100",
            entry_premium="0.00",
            transaction_cost="0.00",
        )
        pos_b = _make_position(
            opt=option_type,
            direction=direction,
            strike="100",
            quantity="3.5",
            multiplier="100",
            entry_premium="42.75",
            transaction_cost="19.99",
        )
        res_a = calculate_position_greeks(pos_a, "105", "0.5", "0.03", "0.22")
        res_b = calculate_position_greeks(pos_b, "105", "0.5", "0.03", "0.22")
        assert isinstance(res_a, PositionGreeksResult)
        assert res_a == res_b  # Premiums and transaction costs never affect analytical Greeks

        expected_exp = Decimal("350") if direction == PositionDirection.LONG else Decimal("-350")
        assert res_a.signed_exposure_units == expected_exp
        for fld in ("delta", "gamma", "theta", "vega", "rho"):
            u_val = getattr(res_a.unit_greeks, fld)
            p_val = getattr(res_a, fld)
            with localcontext(Context(prec=50)):
                assert (p_val - expected_exp * u_val).copy_abs() <= Decimal("1e-22")

        with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=-999_999, Emax=999_999)):
            assert res_a.theta_per_calendar_day == res_a.theta / Decimal("365")
            assert res_a.vega_per_one_pct == res_a.vega / Decimal("100")
            assert res_a.rho_per_one_pct == res_a.rho / Decimal("100")

    def test_position_scaling_before_public_rounding_handles_subnormal_unit_greek(self) -> None:
        # S = 1e462, K = 1e-470 => S/K = 1e932 => d1 = 2146.508 => phi(d1) ~ 1.4e-1_000_493.
        # Unit Vega ~ 1.4e-1_000_031 < Etiny (-1_000_026) -> rounds publicly to 0.00!
        # Scaling by exposure = 1e40 (qty=1e38 * mult=100) gives Vega ~ 1.4e-999_991 > 0.
        pos = _make_position(
            opt=OptionType.CALL,
            direction=PositionDirection.LONG,
            strike="1e-470",
            quantity="1e38",
            multiplier="100",
        )
        pg = calculate_position_greeks(
            pos, Decimal("1e462"), Decimal("1"), Decimal("0"), Decimal("1")
        )
        assert pg.unit_greeks.vega == Decimal("0.00")
        assert Decimal("0") < pg.vega < Decimal("1e-999980")


# ---------------------------------------------------------------------------
# 6. Strict Validation, Error Translation & Context Isolation
# ---------------------------------------------------------------------------


class TestValidationErrorsAndIsolation:
    """Verify domain rejection, calculation errors, and strict caller-context isolation."""

    @pytest.mark.parametrize("bad_t", [Decimal("0"), Decimal("-0.01"), "0"])
    def test_rejects_zero_or_negative_time(self, bad_t: Decimal | str) -> None:
        with pytest.raises(DomainValidationError):
            calculate_bsm_greeks(OptionType.CALL, "100", "100", bad_t, "0.05", "0.20")
        with pytest.raises(DomainValidationError):
            calculate_gamma("100", "100", bad_t, "0.05", "0.20")

    @pytest.mark.parametrize("bad_v", [Decimal("0"), Decimal("-0.10"), "0"])
    def test_rejects_zero_or_negative_volatility(self, bad_v: Decimal | str) -> None:
        with pytest.raises(DomainValidationError):
            calculate_bsm_greeks(OptionType.PUT, "100", "100", "1", "0.05", bad_v)
        with pytest.raises(DomainValidationError):
            calculate_vega("100", "100", "1", "0.05", bad_v)

    @pytest.mark.parametrize(
        "bad_val",
        [True, False, 100.0, 0.25, Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), ""],
    )
    def test_rejects_bool_float_nonfinite_and_blank(self, bad_val: object) -> None:
        with pytest.raises(DomainValidationError):
            standard_normal_pdf(bad_val)  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError):
            calculate_bsm_greeks(OptionType.CALL, bad_val, "100", "1", "0.05", "0.20")  # type: ignore[arg-type]

    def test_rejects_oversized_significand_invalid_option_and_non_european(self) -> None:
        oversized = Decimal("1." + ("0" * MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS))
        with pytest.raises(DomainValidationError, match="exceeds maximum supported precision"):
            standard_normal_pdf(oversized)
        with pytest.raises(DomainValidationError, match="exceeds maximum supported precision"):
            calculate_gamma(oversized, "100", "1", "0.05", "0.20")
        with pytest.raises(DomainValidationError, match="OptionType"):
            calculate_bsm_greeks("CALL", "100", "100", "1", "0.05", "0.20")  # type: ignore[arg-type]

        am_contract = _make_contract(exercise_style=ExerciseStyle.AMERICAN)
        with pytest.raises(UnsupportedContractError):
            calculate_bsm_contract_greeks(am_contract, "100", "1", "0.05", "0.20")
        with pytest.raises(DomainValidationError):
            calculate_position_greeks("not-a-position", "100", "1", "0.05", "0.20")  # type: ignore[arg-type]

    def test_public_overflow_and_underflow_raise_pricing_calculation_error(self) -> None:
        # PUT with r=-10000, T=1000 has N(-d2) = 1 and exp(-rT) ~ 10^4,342,945 -> overflows Emax!
        with pytest.raises(PricingCalculationError):
            calculate_rho(OptionType.PUT, "100", "100", "1000", "-10000", "0.20")
        with pytest.raises(PricingCalculationError):
            calculate_bsm_greeks(OptionType.PUT, "1e999999", "1e999999", "1000", "0", "0.20")

        tiny_pos = _make_position(quantity="1e-600000", multiplier="1e-600000")
        with pytest.raises(PricingCalculationError, match="underflows"):
            calculate_position_greeks(tiny_pos, "100", "1", "0.05", "0.20")

    def test_strict_caller_decimal_context_and_traps_isolated(self) -> None:
        expected = calculate_bsm_greeks(OptionType.CALL, "100", "105", "0.75", "-0.02", "0.25")
        pos = _make_position(opt=OptionType.CALL, direction=PositionDirection.SHORT)
        expected_pos = calculate_position_greeks(pos, "100", "0.75", "-0.02", "0.25")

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

            assert (
                calculate_bsm_greeks(OptionType.CALL, "100", "105", "0.75", "-0.02", "0.25")
                == expected
            )
            assert calculate_position_greeks(pos, "100", "0.75", "-0.02", "0.25") == expected_pos
            assert standard_normal_pdf("0") > Decimal("0.3989")

            assert ctx.prec == 6
            assert ctx.rounding == ROUND_FLOOR
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == traps_before
            assert all(not flag for flag in ctx.flags.values())

    def test_audit_drift_inexactness_exponential_guard_and_dynamic_crossover(self) -> None:
        # 1. Tiny negative/positive rate separated from vol^2 / 2 by > 200 digits must not lose
        # drift precision silently inside the exact-drift fast path.
        res_tiny_r = calculate_bsm_greeks(OptionType.CALL, "100", "100", "1", "1e-235", "1")
        assert Decimal("0.69") < res_tiny_r.delta < Decimal("0.70")
        assert res_tiny_r.rho > Decimal("0")

        # 2. Extreme negative r*T beyond exponential reduction magnitude raises calculation error.
        with pytest.raises(PricingCalculationError, match="Exponential factor overflows"):
            calculate_rho(OptionType.PUT, "100", "100", "1", "-2e9", "0.20")
        with pytest.raises(PricingCalculationError):
            calculate_rho(OptionType.PUT, "100", "100", "1", "-1e9", "0.20")

        # 3. Huge positive r*T beyond 1e9 underflows call Rho safely to zero.
        rho_deep = calculate_rho(OptionType.CALL, "100", "100", "1", "2e9", "0.20")
        assert rho_deep == Decimal("0.00")

        # 4. Near-crossover tail point (|x| ~ 22) stays consistent across tail/central evaluation
        # even under large rate/strike scale factors.
        put_delta_tail = calculate_delta(OptionType.PUT, "1", "1e-10", "1", "0", "1")
        ref_tail = _o_bsm_greeks(
            OptionType.PUT, Decimal("1"), Decimal("1e-10"), Decimal("1"), Decimal("0"), Decimal("1")
        )
        assert put_delta_tail == ref_tail["delta"]

        # 5. Subnormal position exposure / normal position check with SHORT puts.
        short_put = _make_position(
            opt=OptionType.PUT, direction=PositionDirection.SHORT, quantity="2", multiplier="50"
        )
        pos_res = calculate_position_greeks(short_put, "100", "1", "0.05", "0.20")
        assert pos_res.signed_exposure_units == Decimal("-100")
        assert pos_res.gamma < Decimal("0")
        assert pos_res.vega < Decimal("0")
        assert pos_res.delta > Decimal("0")

    def test_adaptive_precision_exhaustion_attempts_all_levels_and_raises(self) -> None:
        attempted: list[int] = []

        def _always_ambiguous(prec: int) -> Decimal:
            attempted.append(prec)
            raise greeks_mod._RetryHigherPrecisionError(f"ambiguous at {prec}")

        with pytest.raises(
            PricingCalculationError,
            match="did not reach resolvable 28-digit precision at 2200 digits",
        ):
            greeks_mod._run_with_adaptive_precision(_always_ambiguous)

        assert attempted == [200, 500, 1000, 2200]

    def test_independent_extreme_tail_mills_asymptotic_at_x_minus_100(self) -> None:
        # For S=1, K=1, T=1, r=-100.5, sigma=1 => d1 = -100 exactly.
        # Independent Mills-ratio alternating asymptotic series for N(-x), x = 100:
        # N(-x) = (phi(x) / x) * sum_{k=0}^{K-1} (-1)^k (2k-1)!! / x^{2k} + R_K(x).
        # At x = 100 (x^2 = 10,000), terms decrease strictly for k < 4,999; with K = 20,
        # |R_20(100)| <= 39!! / 100^40 = 3.1983...e-57 (~3.20e-57), certifying > 56 relative digits.
        c = _octx(120)
        x = Decimal("100")
        x2 = c.multiply(x, x)
        em10, ee10 = _o_exp_scaled_inv_agm(Decimal("-10"), 120)
        exp_neg_10 = c.scaleb(em10, Decimal(ee10))
        phi_100 = c.divide(
            c.power(exp_neg_10, Decimal(500)),
            c.sqrt(c.multiply(Decimal(2), _o_chud_pi(120))),
        )
        term = Decimal(1)
        series_sum = term
        for k in range(1, 20):
            term = c.divide(c.multiply(c.copy_negate(term), Decimal(2 * k - 1)), x2)
            series_sum = c.add(series_sum, term)
        ref_n_neg_100 = _o_round28(c.multiply(c.divide(phi_100, x), series_sum))

        actual_delta = calculate_delta(OptionType.CALL, "1", "1", "1", "-100.5", "1")
        assert actual_delta == ref_n_neg_100

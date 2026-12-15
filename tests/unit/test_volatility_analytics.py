"""Unit and independent-oracle tests for Phase 6 Stage 6.3.1 Volatility Smile Builder."""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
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

import pytest
from pydantic import ValidationError

import core
import core.enums as core_enums
import core.models as core_models
import core.models.volatility as core_vol_models
import core.volatility as core_vol
from core.enums import (
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    QuotePriceSource,
    SettlementType,
)
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    PricingCalculationError,
    QuoteConsistencyError,
)
from core.models.market import MarketQuote
from core.models.option import OptionContract
from core.models.volatility import (
    OptionQuoteInput,
    VolatilitySkewResult,
    VolatilitySmile,
    VolatilitySmilePoint,
    VolatilitySurface,
)
from core.pricing import calculate_bsm_price
from core.volatility import (
    build_volatility_smile,
    build_volatility_surface,
    calculate_implied_volatility,
    calculate_volatility_skew,
)

# ---------------------------------------------------------------------------
# Independent Pure-Decimal Logarithm Oracle (Brent-Salamin AGM + Chudnovsky pi)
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


def _o_machin_ln2_ln10(prec: int) -> tuple[Decimal, Decimal]:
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


def _o_brent_ln_ratio(a: Decimal, b: Decimal, prec: int = 80) -> Decimal:
    if a == b:
        return Decimal("0.00")
    ta, tb = a.as_tuple(), b.as_tuple()
    ea, eb = a.adjusted(), b.adjusted()
    p_q = max(prec + 80, len(ta.digits) + 30, len(tb.digits) + 30)
    q = _octx(p_q).divide(
        Decimal((0, ta.digits, 1 - len(ta.digits))), Decimal((0, tb.digits, 1 - len(tb.digits)))
    )
    pi_c = _o_chud_pi(prec + 80)
    ln2_c, ln10_c = _o_machin_ln2_ln10(prec + 80)
    p = prec + 120
    c = _octx(p)
    m = (prec // 2 + 32) * 4
    s = c.multiply(q, Decimal(1 << m))
    aa, bb = Decimal(1), c.divide(Decimal(4), s)
    tol = Decimal((0, (1,), -(p - 16)))
    while c.subtract(aa, bb).copy_abs() > tol:
        aa, bb = c.divide(c.add(aa, bb), Decimal(2)), c.sqrt(c.multiply(aa, bb))
    ln_q = c.subtract(
        c.divide(c.plus(pi_c), c.multiply(Decimal(2), aa)), c.multiply(Decimal(m), c.plus(ln2_c))
    )
    res = _octx(prec + 20).add(ln_q, c.multiply(Decimal(ea - eb), c.plus(ln10_c)))
    r28 = Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX).plus(res)
    return Decimal("0.00") if r28 == 0 else r28


# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------

_VAL_TS = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)
_EXP_DATE = date(2027, 6, 18)


def _contract(
    *,
    strike: str,
    opt: OptionType = OptionType.CALL,
    underlying: str = "SPY",
    currency: str = "USD",
    exp: date = _EXP_DATE,
    style: ExerciseStyle = ExerciseStyle.EUROPEAN,
) -> OptionContract:
    return OptionContract(
        contract_id=f"{underlying}-{opt.value}-{strike}",
        underlying_asset_id=underlying,
        option_type=opt,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=style,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("100"),
        currency=currency,
    )


def _quote(
    *,
    instrument_id: str = "SPY-OPT",
    bid: Decimal | str | None = "4.90",
    ask: Decimal | str | None = "5.10",
    last_price: Decimal | str | None = "5.00",
    currency: str = "USD",
    quality: DataQualityStatus = DataQualityStatus.VALID,
    ts: datetime = _VAL_TS,
) -> MarketQuote:
    return MarketQuote(
        instrument_id=instrument_id,
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        last_price=Decimal(last_price) if last_price is not None else None,
        quote_timestamp=ts,
        source="OPRA",
        currency=currency,
        quality_status=quality,
    )


class TestVolatilitySmileBuilder:
    """Comprehensive tests for Stage 6.3.1 build_volatility_smile()."""

    def test_valid_call_and_put_smiles_sorting_moneyness_and_exact_lower_bound(self) -> None:
        spot, t_exp, rate = Decimal("100"), Decimal("1"), Decimal("0.05")
        strikes_unsorted = ["110", "90", "100"]
        vols = {"90": "0.24", "100": "0.20", "110": "0.18"}

        call_inputs = [
            OptionQuoteInput(
                contract=_contract(strike=k, opt=OptionType.CALL),
                market_quote=_quote(
                    bid=calculate_bsm_price(
                        OptionType.CALL, spot, k, t_exp, rate, vols[k]
                    ).theoretical_price
                    - Decimal("0.05"),
                    ask=calculate_bsm_price(
                        OptionType.CALL, spot, k, t_exp, rate, vols[k]
                    ).theoretical_price
                    + Decimal("0.05"),
                ),
            )
            for k in strikes_unsorted
        ]
        snapshot = tuple(call_inputs)
        smile = build_volatility_smile(
            call_inputs,
            spot_price=spot,
            valuation_timestamp=_VAL_TS,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
        )
        assert isinstance(smile, VolatilitySmile)
        assert tuple(call_inputs) == snapshot
        assert [pt.strike_price for pt in smile.points] == [
            Decimal("90"),
            Decimal("100"),
            Decimal("110"),
        ]
        for pt in smile.points:
            k_str = str(pt.strike_price)
            assert (pt.implied_volatility - Decimal(vols[k_str])).copy_abs() <= Decimal("1e-12")
            assert pt.price_source == QuotePriceSource.MID
            assert pt.moneyness == Context(prec=28, rounding=ROUND_HALF_EVEN).divide(
                spot, pt.strike_price
            )
            assert pt.log_moneyness == _o_brent_ln_ratio(spot, pt.strike_price)

        # Put smile + exact lower bound (IV = 0.00)
        v_min_put = calculate_bsm_price(
            OptionType.PUT, spot, "120", t_exp, rate, "0"
        ).theoretical_price
        put_inputs = [
            OptionQuoteInput(
                contract=_contract(strike="120", opt=OptionType.PUT),
                explicit_price=v_min_put,
            ),
            OptionQuoteInput(
                contract=_contract(strike="100", opt=OptionType.PUT),
                explicit_price=calculate_bsm_price(
                    OptionType.PUT, spot, "100", t_exp, rate, "0.22"
                ).theoretical_price,
            ),
        ]
        put_smile = build_volatility_smile(
            put_inputs,
            spot_price=spot,
            valuation_timestamp=_VAL_TS,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
        )
        assert put_smile.option_type == OptionType.PUT
        assert put_smile.points[0].strike_price == Decimal("100")
        assert put_smile.points[1].strike_price == Decimal("120")
        assert put_smile.points[1].implied_volatility == Decimal("0.00")

    def test_quote_sources_bid_ask_mid_last_explicit_and_conflicts(self) -> None:
        spot, t_exp, rate = Decimal("100"), Decimal("1"), Decimal("0.02")
        p_18 = calculate_bsm_price(
            OptionType.CALL, spot, "100", t_exp, rate, "0.18"
        ).theoretical_price
        p_20 = calculate_bsm_price(
            OptionType.CALL, spot, "100", t_exp, rate, "0.20"
        ).theoretical_price
        p_22 = calculate_bsm_price(
            OptionType.CALL, spot, "100", t_exp, rate, "0.22"
        ).theoretical_price
        q = _quote(bid=p_18, ask=p_22, last_price=p_20)
        c = _contract(strike="100")

        for src, target_price in (
            (QuotePriceSource.BID, p_18),
            (QuotePriceSource.ASK, p_22),
            (QuotePriceSource.MID, q.mid_price),
            (QuotePriceSource.LAST, p_20),
        ):
            assert target_price is not None
            expected_iv = calculate_implied_volatility(
                OptionType.CALL, target_price, spot, "100", t_exp, rate
            ).implied_volatility
            sm = build_volatility_smile(
                [OptionQuoteInput(contract=c, market_quote=q)],
                spot_price=spot,
                valuation_timestamp=_VAL_TS,
                time_to_expiration=t_exp,
                risk_free_rate=rate,
                price_source=src,
            )
            assert sm.points[0].price_source == src
            assert sm.points[0].implied_volatility == expected_iv

        # Item explicit_price + matching EXPLICIT smile source works; non-EXPLICIT conflicts
        sm_exp = build_volatility_smile(
            [OptionQuoteInput(contract=c, explicit_price=p_20)],
            spot_price=spot,
            valuation_timestamp=_VAL_TS,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
            price_source=QuotePriceSource.EXPLICIT,
        )
        assert sm_exp.points[0].price_source == QuotePriceSource.EXPLICIT
        assert sm_exp.points[0].quote_timestamp is None

        with pytest.raises(QuoteConsistencyError, match="explicit_price"):
            build_volatility_smile(
                [OptionQuoteInput(contract=c, explicit_price=p_20)],
                spot_price=spot,
                valuation_timestamp=_VAL_TS,
                time_to_expiration=t_exp,
                risk_free_rate=rate,
                price_source=QuotePriceSource.BID,
            )
        with pytest.raises(QuoteConsistencyError, match="conflicts"):
            build_volatility_smile(
                [OptionQuoteInput(contract=c, market_quote=q, price_source=QuotePriceSource.ASK)],
                spot_price=spot,
                valuation_timestamp=_VAL_TS,
                time_to_expiration=t_exp,
                risk_free_rate=rate,
                price_source=QuotePriceSource.BID,
            )

    def test_input_validation_and_homogeneity_rejections(self) -> None:
        c100 = _contract(strike="100")
        p_ok = calculate_bsm_price(OptionType.CALL, "100", "100", "1", "0", "0.2").theoretical_price
        valid_item = OptionQuoteInput(contract=c100, explicit_price=p_ok)

        bad_seqs: tuple[object, ...] = ("abc", b"abc", {1, 2}, [])
        for bad_seq in bad_seqs:
            with pytest.raises(DomainValidationError):
                build_volatility_smile(
                    bad_seq,  # type: ignore[arg-type]
                    spot_price="100",
                    valuation_timestamp=_VAL_TS,
                    time_to_expiration="1",
                    risk_free_rate="0",
                )
        with pytest.raises(DomainValidationError, match="OptionQuoteInput"):
            build_volatility_smile(
                [123],  # type: ignore[list-item]
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
            )
        with pytest.raises(DomainValidationError, match="Duplicate strike_price"):
            build_volatility_smile(
                [valid_item, OptionQuoteInput(contract=c100, explicit_price=p_ok)],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
            )
        with pytest.raises(DomainValidationError, match="Mixed option_type"):
            build_volatility_smile(
                [
                    valid_item,
                    OptionQuoteInput(
                        contract=_contract(strike="105", opt=OptionType.PUT), explicit_price=p_ok
                    ),
                ],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
            )
        with pytest.raises(DomainValidationError, match="underlying_asset_id"):
            build_volatility_smile(
                [
                    valid_item,
                    OptionQuoteInput(
                        contract=_contract(strike="105", underlying="QQQ"), explicit_price=p_ok
                    ),
                ],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
            )
        with pytest.raises(DomainValidationError, match="expiration_date"):
            build_volatility_smile(
                [
                    valid_item,
                    OptionQuoteInput(
                        contract=_contract(strike="105", exp=date(2027, 9, 17)),
                        explicit_price=p_ok,
                    ),
                ],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
            )
        with pytest.raises(CurrencyMismatchError):
            build_volatility_smile(
                [
                    valid_item,
                    OptionQuoteInput(
                        contract=_contract(strike="105", currency="EUR"), explicit_price=p_ok
                    ),
                ],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
            )
        with pytest.raises(ValidationError, match="EUROPEAN"):
            OptionQuoteInput(
                contract=_contract(strike="100", style=ExerciseStyle.AMERICAN),
                explicit_price=p_ok,
            )
        with pytest.raises(DomainValidationError, match="after"):
            build_volatility_smile(
                [valid_item],
                spot_price="100",
                valuation_timestamp=datetime(2028, 1, 1, 0, 0, tzinfo=UTC),
                time_to_expiration="1",
                risk_free_rate="0",
            )
        with pytest.raises(DomainValidationError, match="ACT/365F"):
            build_volatility_smile(
                [valid_item],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="2.0",
                risk_free_rate="0",
            )
        with pytest.raises(DomainValidationError, match="price_source"):
            build_volatility_smile(
                [valid_item],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
                price_source="MID",  # type: ignore[arg-type]
            )
        with pytest.raises(DomainValidationError, match="iv_config"):
            build_volatility_smile(
                [valid_item],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
                iv_config={"vol_tolerance": "1e-12"},  # type: ignore[arg-type]
            )
        with pytest.raises(DomainValidationError, match="allow_stale_quotes"):
            build_volatility_smile(
                [valid_item],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
                allow_stale_quotes=1,  # type: ignore[arg-type]
            )

    def test_quote_quality_age_missing_sides_and_iv_failures(self) -> None:
        c = _contract(strike="100")
        p_ok = calculate_bsm_price(OptionType.CALL, "100", "100", "1", "0", "0.2").theoretical_price

        # Missing quote sides rejected by OptionQuoteInput and build_volatility_smile
        for kw, src in (
            ({"bid": None, "ask": p_ok, "last_price": p_ok}, QuotePriceSource.BID),
            ({"bid": p_ok, "ask": None, "last_price": p_ok}, QuotePriceSource.ASK),
            ({"bid": None, "ask": p_ok, "last_price": p_ok}, QuotePriceSource.MID),
            ({"bid": p_ok, "ask": p_ok, "last_price": None}, QuotePriceSource.LAST),
        ):
            with pytest.raises(ValidationError):
                OptionQuoteInput(contract=c, market_quote=_quote(**kw), price_source=src)  # type: ignore[arg-type]

        with pytest.raises(QuoteConsistencyError, match="LAST"):
            build_volatility_smile(
                [
                    OptionQuoteInput(
                        contract=c, market_quote=_quote(bid=p_ok, ask=p_ok, last_price=None)
                    )
                ],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
                price_source=QuotePriceSource.LAST,
            )

        # Crossed quote & negative price
        with pytest.raises(ValidationError, match="cannot exceed ask"):
            _quote(bid="5.50", ask="5.00")
        with pytest.raises(ValidationError, match="negative"):
            OptionQuoteInput(contract=c, explicit_price=Decimal("-1"))

        # Future quote timestamp
        with pytest.raises(QuoteConsistencyError, match="after"):
            build_volatility_smile(
                [
                    OptionQuoteInput(
                        contract=c,
                        market_quote=_quote(bid=p_ok, ask=p_ok, ts=_VAL_TS + timedelta(seconds=1)),
                    )
                ],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
            )

        # Quality statuses: STALE gated by allow_stale_quotes; others always rejected
        stale_item = OptionQuoteInput(
            contract=c,
            market_quote=_quote(bid=p_ok, ask=p_ok, quality=DataQualityStatus.STALE),
        )
        with pytest.raises(QuoteConsistencyError, match="STALE"):
            build_volatility_smile(
                [stale_item],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
                allow_stale_quotes=False,
            )
        sm_stale = build_volatility_smile(
            [stale_item],
            spot_price="100",
            valuation_timestamp=_VAL_TS,
            time_to_expiration="1",
            risk_free_rate="0",
            allow_stale_quotes=True,
        )
        assert sm_stale.points[0].quality_status == DataQualityStatus.STALE

        for bad_q in (
            DataQualityStatus.INDICATIVE,
            DataQualityStatus.PARTIAL,
            DataQualityStatus.SUSPECT,
        ):
            with pytest.raises(QuoteConsistencyError, match=bad_q.value):
                build_volatility_smile(
                    [
                        OptionQuoteInput(
                            contract=c, market_quote=_quote(bid=p_ok, ask=p_ok, quality=bad_q)
                        )
                    ],
                    spot_price="100",
                    valuation_timestamp=_VAL_TS,
                    time_to_expiration="1",
                    risk_free_rate="0",
                    allow_stale_quotes=True,
                )

        # Exact fractional quote-age boundary accepted; > boundary rejected
        aged = OptionQuoteInput(
            contract=c,
            market_quote=_quote(
                bid=p_ok, ask=p_ok, ts=_VAL_TS - timedelta(seconds=5, microseconds=500_000)
            ),
        )
        sm_age_ok = build_volatility_smile(
            [aged],
            spot_price="100",
            valuation_timestamp=_VAL_TS,
            time_to_expiration="1",
            risk_free_rate="0",
            max_quote_age_seconds=Decimal("5.5"),
        )
        assert len(sm_age_ok.points) == 1
        with pytest.raises(QuoteConsistencyError, match="Quote age"):
            build_volatility_smile(
                [aged],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
                max_quote_age_seconds=Decimal("5.499999"),
            )
        with pytest.raises(DomainValidationError):
            build_volatility_smile(
                [aged],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
                max_quote_age_seconds="-1",
            )

        # Arbitrage violation propagates PricingCalculationError
        with pytest.raises(PricingCalculationError, match="no-arbitrage"):
            build_volatility_smile(
                [OptionQuoteInput(contract=c, explicit_price=Decimal("105"))],
                spot_price="100",
                valuation_timestamp=_VAL_TS,
                time_to_expiration="1",
                risk_free_rate="0",
            )

    def test_decimal_context_isolation_and_overflow_translation(self) -> None:
        c = _contract(strike="100")
        p_ok = calculate_bsm_price(OptionType.CALL, "100", "100", "1", "0", "0.2").theoretical_price
        item = OptionQuoteInput(contract=c, explicit_price=p_ok)
        expected = build_volatility_smile(
            [item],
            spot_price="100",
            valuation_timestamp=_VAL_TS,
            time_to_expiration="1",
            risk_free_rate="0",
        )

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
                build_volatility_smile(
                    [item],
                    spot_price="100",
                    valuation_timestamp=_VAL_TS,
                    time_to_expiration="1",
                    risk_free_rate="0",
                )
                == expected
            )
            with pytest.raises(PricingCalculationError, match="max_quote_age_seconds"):
                build_volatility_smile(
                    [item],
                    spot_price="100",
                    valuation_timestamp=_VAL_TS,
                    time_to_expiration="1",
                    risk_free_rate="0",
                    max_quote_age_seconds=Decimal("1e999999"),
                )
            # Exact-lower-bound PUT (IV=0) with S/K > 1e999999 reaches moneyness overflow guard
            extreme_put = OptionQuoteInput(
                contract=_contract(strike="1e-900000", opt=OptionType.PUT),
                explicit_price=Decimal("0"),
            )
            with pytest.raises(PricingCalculationError, match="Moneyness or log-moneyness"):
                build_volatility_smile(
                    [extreme_put],
                    spot_price=Decimal("1e900000"),
                    valuation_timestamp=_VAL_TS,
                    time_to_expiration="1",
                    risk_free_rate="0",
                )
            assert ctx.prec == 6
            assert ctx.rounding == ROUND_FLOOR
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == traps_before
            assert all(not flag for flag in ctx.flags.values())


# ---------------------------------------------------------------------------
# Stage 6.3.2 — Volatility Skew Analytics Tests
# ---------------------------------------------------------------------------


class TestVolatilitySkewAnalytics:
    """Comprehensive tests for Stage 6.3.2 calculate_volatility_skew()."""

    def test_skew_slope_butterfly_against_independent_oracle_call_and_put(self) -> None:
        spot, t_exp, rate = Decimal("100"), Decimal("1"), Decimal("0.05")
        vols = {"90": "0.26", "100": "0.20", "110": "0.18", "120": "0.21"}
        inputs = [
            OptionQuoteInput(
                contract=_contract(strike=k, opt=OptionType.CALL),
                explicit_price=calculate_bsm_price(
                    OptionType.CALL, spot, k, t_exp, rate, v
                ).theoretical_price,
            )
            for k, v in vols.items()
        ]
        smile = build_volatility_smile(
            inputs,
            spot_price=spot,
            valuation_timestamp=_VAL_TS,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
        )
        smile_snapshot = smile.model_copy()

        # Default wings (90, 120) with exact spot ATM (100)
        res_default = calculate_volatility_skew(smile)
        assert isinstance(res_default, VolatilitySkewResult)
        assert smile == smile_snapshot
        assert res_default.low_strike == Decimal("90")
        assert res_default.high_strike == Decimal("120")
        assert res_default.atm_strike == Decimal("100")

        iv90 = smile.points[0].implied_volatility
        iv100 = smile.points[1].implied_volatility
        iv120 = smile.points[3].implied_volatility
        ln_120_90 = _o_brent_ln_ratio(Decimal("120"), Decimal("90"), 80)
        c80 = _octx(80)
        exp_skew = Context(prec=28, rounding=ROUND_HALF_EVEN).plus(c80.subtract(iv90, iv120))
        exp_slope = Context(prec=28, rounding=ROUND_HALF_EVEN).plus(
            c80.divide(c80.subtract(iv120, iv90), ln_120_90)
        )
        exp_bf = Context(prec=28, rounding=ROUND_HALF_EVEN).plus(
            c80.subtract(c80.multiply(Decimal("0.5"), c80.add(iv90, iv120)), iv100)
        )
        assert res_default.strike_skew == exp_skew
        assert (res_default.log_moneyness_slope - exp_slope).copy_abs() <= Decimal("1e-26")
        assert res_default.butterfly_spread == exp_bf
        assert (
            VolatilitySkewResult.model_validate_json(res_default.model_dump_json()) == res_default
        )

        with pytest.raises(ValidationError):
            res_default.strike_skew = Decimal("0")  # type: ignore[misc]

        # Explicit sub-wings (90, 110) and PUT smile with exact lower-bound IV=0 wing
        res_sub = calculate_volatility_skew(smile, low_strike=90, high_strike="110")
        assert res_sub.low_strike == Decimal("90")
        assert res_sub.high_strike == Decimal("110")
        assert res_sub.atm_strike == Decimal("100")
        assert res_sub.strike_skew > Decimal("0")
        assert res_sub.log_moneyness_slope < Decimal("0")

        v_min_put = calculate_bsm_price(
            OptionType.PUT, spot, "120", t_exp, rate, "0"
        ).theoretical_price
        put_smile = build_volatility_smile(
            [
                OptionQuoteInput(
                    contract=_contract(strike="90", opt=OptionType.PUT),
                    explicit_price=calculate_bsm_price(
                        OptionType.PUT, spot, "90", t_exp, rate, "0.25"
                    ).theoretical_price,
                ),
                OptionQuoteInput(
                    contract=_contract(strike="100", opt=OptionType.PUT),
                    explicit_price=calculate_bsm_price(
                        OptionType.PUT, spot, "100", t_exp, rate, "0.20"
                    ).theoretical_price,
                ),
                OptionQuoteInput(
                    contract=_contract(strike="120", opt=OptionType.PUT),
                    explicit_price=v_min_put,
                ),
            ],
            spot_price=spot,
            valuation_timestamp=_VAL_TS,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
        )
        put_skew = calculate_volatility_skew(put_smile)
        assert put_skew.option_type == OptionType.PUT
        assert put_skew.high_strike_iv == Decimal("0.00")
        assert put_skew.butterfly_spread is not None

    def test_atm_exact_matching_policy_and_explicit_atm_selection(self) -> None:
        # Smile without exact spot_price=100 strike (strikes 95, 99.9, 100.1, 110)
        pts = tuple(
            VolatilitySmilePoint(
                strike_price=Decimal(k),
                option_type=OptionType.CALL,
                market_price=Decimal("5"),
                price_source=QuotePriceSource.EXPLICIT,
                implied_volatility=Decimal(iv),
                moneyness=Context(prec=28, rounding=ROUND_HALF_EVEN).divide(
                    Decimal("100"), Decimal(k)
                ),
                log_moneyness=_o_brent_ln_ratio(Decimal("100"), Decimal(k)),
            )
            for k, iv in [("95", "0.24"), ("99.9", "0.21"), ("100.1", "0.20"), ("110", "0.18")]
        )
        smile_no_atm = VolatilitySmile(
            underlying_asset_id="SPY",
            option_type=OptionType.CALL,
            currency="USD",
            spot_price=Decimal("100"),
            valuation_timestamp=_VAL_TS,
            expiration_date=_EXP_DATE,
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0.05"),
            points=pts,
        )
        # Never silently picks nearest 99.9 or 100.1
        res_no_atm = calculate_volatility_skew(smile_no_atm)
        assert res_no_atm.atm_strike is None
        assert res_no_atm.atm_iv is None
        assert res_no_atm.butterfly_spread is None

        # Explicit atm_strike="99.9" works cleanly
        res_exp_atm = calculate_volatility_skew(smile_no_atm, atm_strike="99.9")
        assert res_exp_atm.atm_strike == Decimal("99.9")
        assert res_exp_atm.atm_iv == Decimal("0.21")
        assert res_exp_atm.butterfly_spread == Decimal("0.00")

        # Exact ATM equal to the low wing (spot=100, strikes 100, 105, 110)
        smile_spot_low = build_volatility_smile(
            [
                OptionQuoteInput(
                    contract=_contract(strike=k),
                    explicit_price=calculate_bsm_price(
                        OptionType.CALL, "100", k, "1", "0.05", iv
                    ).theoretical_price,
                )
                for k, iv in [("100", "0.24"), ("105", "0.21"), ("110", "0.18")]
            ],
            spot_price="100",
            valuation_timestamp=_VAL_TS,
            time_to_expiration="1",
            risk_free_rate="0.05",
        )
        res_spot_low = calculate_volatility_skew(smile_spot_low)
        assert res_spot_low.atm_strike == Decimal("100")
        assert res_spot_low.atm_iv == smile_spot_low.points[0].implied_volatility
        assert res_spot_low.butterfly_spread is not None
        assert (
            res_spot_low.butterfly_spread
            - (
                Decimal("0.5")
                * (
                    smile_spot_low.points[0].implied_volatility
                    + smile_spot_low.points[2].implied_volatility
                )
                - smile_spot_low.points[0].implied_volatility
            )
        ).copy_abs() <= Decimal("1e-26")

        # Exact ATM equal to the high wing (spot=110, strikes 90, 100, 110)
        smile_spot_high = build_volatility_smile(
            [
                OptionQuoteInput(
                    contract=_contract(strike=k),
                    explicit_price=calculate_bsm_price(
                        OptionType.CALL, "110", k, "1", "0.05", iv
                    ).theoretical_price,
                )
                for k, iv in [("90", "0.25"), ("100", "0.21"), ("110", "0.19")]
            ],
            spot_price="110",
            valuation_timestamp=_VAL_TS,
            time_to_expiration="1",
            risk_free_rate="0.05",
        )
        res_spot_high = calculate_volatility_skew(smile_spot_high)
        assert res_spot_high.atm_strike == Decimal("110")
        assert res_spot_high.atm_iv == smile_spot_high.points[2].implied_volatility
        assert res_spot_high.butterfly_spread is not None

        # Explicit ATM equal to a wing strike (atm_strike=90 on [90, 100, 110]) accepted
        res_exp_wing_atm = calculate_volatility_skew(
            smile_spot_high, low_strike=90, high_strike=110, atm_strike=90
        )
        assert res_exp_wing_atm.atm_strike == Decimal("90")
        assert res_exp_wing_atm.butterfly_spread is not None

    def test_skew_validation_rejections_and_context_isolation(self) -> None:
        smile = build_volatility_smile(
            [
                OptionQuoteInput(
                    contract=_contract(strike=k),
                    explicit_price=calculate_bsm_price(
                        OptionType.CALL, "100", k, "1", "0.05", iv
                    ).theoretical_price,
                )
                for k, iv in [("90", "0.24"), ("100", "0.20"), ("110", "0.18")]
            ],
            spot_price="100",
            valuation_timestamp=_VAL_TS,
            time_to_expiration="1",
            risk_free_rate="0.05",
        )

        # Invalid smile type
        with pytest.raises(DomainValidationError, match="VolatilitySmile"):
            calculate_volatility_skew("not-a-smile")  # type: ignore[arg-type]

        # Single-point smile rejected when wings omitted
        single_smile = build_volatility_smile(
            [
                OptionQuoteInput(
                    contract=_contract(strike="100"),
                    explicit_price=calculate_bsm_price(
                        OptionType.CALL, "100", "100", "1", "0.05", "0.2"
                    ).theoretical_price,
                )
            ],
            spot_price="100",
            valuation_timestamp=_VAL_TS,
            time_to_expiration="1",
            risk_free_rate="0.05",
        )
        with pytest.raises(DomainValidationError, match="At least 2"):
            calculate_volatility_skew(single_smile)

        # Partial wing specification
        with pytest.raises(DomainValidationError, match="both be provided or both be omitted"):
            calculate_volatility_skew(smile, low_strike=90)
        with pytest.raises(DomainValidationError, match="both be provided or both be omitted"):
            calculate_volatility_skew(smile, high_strike=110)

        # Equal, reversed, missing, and invalid wing/ATM strikes
        with pytest.raises(DomainValidationError, match="strictly less"):
            calculate_volatility_skew(smile, low_strike=100, high_strike=100)
        with pytest.raises(DomainValidationError, match="strictly less"):
            calculate_volatility_skew(smile, low_strike=110, high_strike=90)
        with pytest.raises(DomainValidationError, match="does not exist"):
            calculate_volatility_skew(smile, low_strike=95, high_strike=110)
        with pytest.raises(DomainValidationError, match="does not exist"):
            calculate_volatility_skew(smile, low_strike=90, high_strike=115)
        with pytest.raises(DomainValidationError, match="does not exist"):
            calculate_volatility_skew(smile, low_strike=90, high_strike=110, atm_strike=105)

        for bad_k in (0, "-10", True, 95.5, Decimal("NaN")):
            with pytest.raises(DomainValidationError):
                calculate_volatility_skew(smile, low_strike=bad_k, high_strike=110)  # type: ignore[arg-type]

        # Extreme Decimal overflow translated cleanly into PricingCalculationError
        huge_pts = (
            VolatilitySmilePoint(
                strike_price=Decimal("1"),
                option_type=OptionType.CALL,
                market_price=Decimal("1"),
                price_source=QuotePriceSource.EXPLICIT,
                implied_volatility=Decimal("1e999999"),
                moneyness=Decimal("1"),
                log_moneyness=Decimal("0"),
            ),
            VolatilitySmilePoint(
                strike_price=Decimal("1.0001"),
                option_type=OptionType.CALL,
                market_price=Decimal("1"),
                price_source=QuotePriceSource.EXPLICIT,
                implied_volatility=Decimal("0"),
                moneyness=Context(prec=28, rounding=ROUND_HALF_EVEN).divide(
                    Decimal("1"), Decimal("1.0001")
                ),
                log_moneyness=Decimal("0"),
            ),
        )
        huge_smile = VolatilitySmile(
            underlying_asset_id="SPY",
            option_type=OptionType.CALL,
            currency="USD",
            spot_price=Decimal("1"),
            valuation_timestamp=_VAL_TS,
            expiration_date=_EXP_DATE,
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0"),
            points=huge_pts,
        )
        with pytest.raises(PricingCalculationError, match="overflow"):
            calculate_volatility_skew(huge_smile)

        # Caller Decimal context and all 9 traps preserved identically
        expected_skew = calculate_volatility_skew(smile)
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

            assert calculate_volatility_skew(smile) == expected_skew
            assert ctx.prec == 6
            assert ctx.rounding == ROUND_FLOOR
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == traps_before
            assert all(not flag for flag in ctx.flags.values())


# ---------------------------------------------------------------------------
# Stage 6.3.3 — Volatility Surface Builder Tests
# ---------------------------------------------------------------------------


class TestVolatilitySurfaceBuilder:
    """Comprehensive tests for Stage 6.3.3 build_volatility_surface()."""

    @staticmethod
    def _build_slice(
        *,
        exp: date,
        t_exp: str,
        strikes_vols: list[tuple[str, str]],
        opt: OptionType = OptionType.CALL,
        spot: str = "100",
        rate: str = "0.05",
        underlying: str = "SPY",
        currency: str = "USD",
        val_ts: datetime = _VAL_TS,
    ) -> VolatilitySmile:
        items = [
            OptionQuoteInput(
                contract=_contract(
                    strike=k,
                    opt=opt,
                    underlying=underlying,
                    currency=currency,
                    exp=exp,
                ),
                explicit_price=calculate_bsm_price(opt, spot, k, t_exp, rate, iv).theoretical_price,
            )
            for k, iv in strikes_vols
        ]
        return build_volatility_smile(
            items,
            spot_price=spot,
            valuation_timestamp=val_ts,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
        )

    def test_valid_single_and_multi_expiry_surfaces_sorting_rates_and_no_interpolation(
        self,
    ) -> None:
        exp_1 = date(2026, 9, 18)
        t_1 = "0.2520547945205479452054794521"
        exp_2 = date(2026, 12, 18)
        t_2 = "0.5013698630136986301369863014"
        exp_3 = date(2027, 6, 18)
        t_3 = "1"

        # Asymmetric strike grids (missing 95 on exp_2, missing 110 on exp_3) and distinct rates
        s1 = self._build_slice(
            exp=exp_1, t_exp=t_1, strikes_vols=[("95", "0.23"), ("100", "0.20")], rate="0.03"
        )
        s2 = self._build_slice(
            exp=exp_2, t_exp=t_2, strikes_vols=[("100", "0.21"), ("110", "0.18")], rate="0.045"
        )
        s3 = self._build_slice(
            exp=exp_3, t_exp=t_3, strikes_vols=[("95", "0.24"), ("105", "0.19")], rate="0.055"
        )

        # Single-smile surface
        single_surf = build_volatility_surface([s1])
        assert isinstance(single_surf, VolatilitySurface)
        assert len(single_surf.smiles) == 1

        # Multi-smile surface supplied out of chronological order
        unsorted = [s3, s1, s2]
        input_snapshot = tuple(unsorted)
        surf = build_volatility_surface(unsorted)
        assert tuple(unsorted) == input_snapshot
        assert [sm.expiration_date for sm in surf.smiles] == [exp_1, exp_2, exp_3]
        assert [sm.risk_free_rate for sm in surf.smiles] == [
            Decimal("0.03"),
            Decimal("0.045"),
            Decimal("0.055"),
        ]
        # Asymmetric missing strikes are never fabricated or interpolated
        assert [pt.strike_price for pt in surf.smiles[0].points] == [
            Decimal("95"),
            Decimal("100"),
        ]
        assert [pt.strike_price for pt in surf.smiles[1].points] == [
            Decimal("100"),
            Decimal("110"),
        ]
        assert [pt.strike_price for pt in surf.smiles[2].points] == [
            Decimal("95"),
            Decimal("105"),
        ]
        assert surf.smiles == (s1, s2, s3)
        assert VolatilitySurface.model_validate_json(surf.model_dump_json()) == surf

        with pytest.raises(ValidationError):
            surf.spot_price = Decimal("101")  # type: ignore[misc]

        # PUT surface supported cleanly
        p1 = self._build_slice(
            exp=exp_1,
            t_exp=t_1,
            strikes_vols=[("90", "0.25"), ("100", "0.21")],
            opt=OptionType.PUT,
            rate="-0.01",
        )
        p2 = self._build_slice(
            exp=exp_3,
            t_exp=t_3,
            strikes_vols=[("90", "0.26"), ("100", "0.22")],
            opt=OptionType.PUT,
            rate="0.02",
        )
        put_surf = build_volatility_surface((p2, p1))
        assert put_surf.option_type == OptionType.PUT
        assert [sm.expiration_date for sm in put_surf.smiles] == [exp_1, exp_3]

        # Tight caller Decimal context remains untouched and yields identical surface
        with localcontext() as ctx:
            ctx.prec = 6
            ctx.rounding = ROUND_FLOOR
            ctx.Emin = -10
            ctx.Emax = 10
            ctx.clear_flags()
            traps_before = dict(ctx.traps)
            isolated_surf = build_volatility_surface((s3, s1, s2))
            assert isolated_surf == surf
            assert ctx.prec == 6
            assert ctx.rounding == ROUND_FLOOR
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == traps_before
            assert all(not flag for flag in ctx.flags.values())

    def test_surface_invalid_inputs_homogeneity_and_ordering_rejections(self) -> None:
        exp_1 = date(2026, 9, 18)
        t_1 = "0.2520547945205479452054794521"
        exp_2 = date(2027, 6, 18)
        t_2 = "1"
        base = self._build_slice(exp=exp_1, t_exp=t_1, strikes_vols=[("100", "0.20")])

        # Sequence / element validation
        bad_seqs: tuple[object, ...] = ([], "smiles", b"smiles", {1, 2}, (s for s in [base]))
        for bad in bad_seqs:
            with pytest.raises(DomainValidationError):
                build_volatility_surface(bad)  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError, match="VolatilitySmile"):
            build_volatility_surface([123])  # type: ignore[list-item]

        # Duplicate expiry
        dup = self._build_slice(exp=exp_1, t_exp=t_1, strikes_vols=[("105", "0.19")])
        with pytest.raises(DomainValidationError, match="Duplicate expiration_date"):
            build_volatility_surface([base, dup])

        # Header mismatches
        diff_underlying = self._build_slice(
            exp=exp_2, t_exp=t_2, strikes_vols=[("100", "0.20")], underlying="QQQ"
        )
        with pytest.raises(DomainValidationError, match="underlying_asset_id"):
            build_volatility_surface([base, diff_underlying])

        diff_opt = self._build_slice(
            exp=exp_2, t_exp=t_2, strikes_vols=[("100", "0.20")], opt=OptionType.PUT
        )
        with pytest.raises(DomainValidationError, match="option_type"):
            build_volatility_surface([base, diff_opt])

        diff_curr = self._build_slice(
            exp=exp_2, t_exp=t_2, strikes_vols=[("100", "0.20")], currency="EUR"
        )
        with pytest.raises(CurrencyMismatchError, match="currency"):
            build_volatility_surface([base, diff_curr])

        diff_spot = self._build_slice(
            exp=exp_2, t_exp=t_2, strikes_vols=[("100", "0.20")], spot="105"
        )
        with pytest.raises(DomainValidationError, match="spot_price"):
            build_volatility_surface([base, diff_spot])

        diff_ts = self._build_slice(
            exp=exp_2,
            t_exp="0.997",
            strikes_vols=[("100", "0.20")],
            val_ts=_VAL_TS + timedelta(days=1),
        )
        with pytest.raises(DomainValidationError, match="valuation_timestamp"):
            build_volatility_surface([base, diff_ts])

        # Non-increasing / inconsistent time_to_expiration across increasing expiries
        later_equal_t = VolatilitySmile.model_construct(
            underlying_asset_id=base.underlying_asset_id,
            option_type=base.option_type,
            currency=base.currency,
            spot_price=base.spot_price,
            valuation_timestamp=base.valuation_timestamp,
            expiration_date=exp_2,
            time_to_expiration=base.time_to_expiration,
            risk_free_rate=base.risk_free_rate,
            allow_stale_quotes=False,
            points=base.points,
        )
        with pytest.raises(DomainValidationError, match="strictly increasing time_to_expiration"):
            build_volatility_surface([base, later_equal_t])

        later_smaller_t = later_equal_t.model_copy(update={"time_to_expiration": Decimal("0.10")})
        with pytest.raises(DomainValidationError, match="strictly increasing time_to_expiration"):
            build_volatility_surface([base, later_smaller_t])


# ---------------------------------------------------------------------------
# Stage 6.3.4 — Public Exports, Package Imports & Cross-Stage Integration
# ---------------------------------------------------------------------------


class TestPhase6PublicExportsAndIntegration:
    """Verify Stage 6.3.4 public core exports, import safety, and end-to-end integration."""

    def test_public_core_exports_all_consistency_and_non_volatility_preservation(self) -> None:
        vol_models = (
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
        )
        vol_funcs = (
            "calculate_log_returns",
            "calculate_historical_volatility",
            "calculate_historical_volatility_from_prices",
            "calculate_historical_volatility_from_observations",
            "calculate_rolling_historical_volatility",
            "calculate_implied_volatility",
            "build_volatility_smile",
            "calculate_volatility_skew",
            "build_volatility_surface",
        )
        assert len(core.__all__) == len(set(core.__all__))
        assert len(core_models.__all__) == len(set(core_models.__all__))
        assert len(core_vol.__all__) == len(set(core_vol.__all__))

        assert core.QuotePriceSource is core_enums.QuotePriceSource
        assert "QuotePriceSource" in core.__all__

        for model_name in vol_models:
            assert model_name in core.__all__
            assert model_name in core_models.__all__
            assert getattr(core, model_name) is getattr(core_models, model_name)
            assert getattr(core, model_name) is getattr(core_vol_models, model_name)

        for func_name in vol_funcs:
            assert func_name in core.__all__
            assert func_name in core_vol.__all__
            assert getattr(core, func_name) is getattr(core_vol, func_name)

        # Existing non-volatility exports remain intact
        non_vol_exports = (
            "UnderlyingAsset",
            "OptionContract",
            "OptionPosition",
            "Strategy",
            "BsmPricingResult",
            "BsmGreeksResult",
            "analyze_position_payoff",
            "analyze_strategy_payoff",
            "build_strategy_price_grid",
            "calculate_bsm_price",
            "calculate_bsm_greeks",
        )
        for name in non_vol_exports:
            assert name in core.__all__
            assert hasattr(core, name)

    def test_fresh_subprocess_imports_have_no_circular_dependencies(self) -> None:
        snippets = (
            "import core; assert hasattr(core, 'build_volatility_surface')",
            "import core.volatility, core.models.volatility, core; "
            "assert core.build_volatility_smile is core.volatility.build_volatility_smile",
            "from core import QuotePriceSource, VolatilitySurface, calculate_volatility_skew",
        )
        for code in snippets:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"

    def test_cross_stage_core_workflow_smile_skew_and_surface_integration(self) -> None:
        exp_1 = date(2026, 9, 18)
        t_1 = "0.2520547945205479452054794521"
        exp_2 = date(2027, 6, 18)
        t_2 = "1"
        spot = "100"

        q1_items = [
            core.OptionQuoteInput(
                contract=_contract(strike="95", opt=OptionType.CALL, exp=exp_1),
                market_quote=MarketQuote(
                    instrument_id="OPT-95-C",
                    source="OPRA",
                    currency="USD",
                    quote_timestamp=_VAL_TS - timedelta(seconds=10),
                    bid=core.calculate_bsm_price(
                        OptionType.CALL, spot, "95", t_1, "0.04", "0.24"
                    ).theoretical_price
                    - Decimal("0.10"),
                    ask=core.calculate_bsm_price(
                        OptionType.CALL, spot, "95", t_1, "0.04", "0.24"
                    ).theoretical_price
                    + Decimal("0.10"),
                    quality_status=DataQualityStatus.VALID,
                ),
            ),
            core.OptionQuoteInput(
                contract=_contract(strike="100", opt=OptionType.CALL, exp=exp_1),
                explicit_price=core.calculate_bsm_price(
                    OptionType.CALL, spot, "100", t_1, "0.04", "0.20"
                ).theoretical_price,
            ),
            core.OptionQuoteInput(
                contract=_contract(strike="105", opt=OptionType.CALL, exp=exp_1),
                explicit_price=core.calculate_bsm_price(
                    OptionType.CALL, spot, "105", t_1, "0.04", "0.22"
                ).theoretical_price,
            ),
        ]
        smile_1 = core.build_volatility_smile(
            q1_items,
            spot_price=spot,
            valuation_timestamp=_VAL_TS,
            time_to_expiration=t_1,
            risk_free_rate="0.04",
            max_quote_age_seconds="30",
        )
        skew_1 = core.calculate_volatility_skew(smile_1)
        assert skew_1.atm_strike == Decimal("100")
        assert skew_1.butterfly_spread is not None

        q2_items = [
            core.OptionQuoteInput(
                contract=_contract(strike="95", opt=OptionType.CALL, exp=exp_2),
                explicit_price=core.calculate_bsm_price(
                    OptionType.CALL, spot, "95", t_2, "0.05", "0.25"
                ).theoretical_price,
            ),
            core.OptionQuoteInput(
                contract=_contract(strike="110", opt=OptionType.CALL, exp=exp_2),
                explicit_price=core.calculate_bsm_price(
                    OptionType.CALL, spot, "110", t_2, "0.05", "0.19"
                ).theoretical_price,
            ),
        ]
        smile_2 = core.build_volatility_smile(
            q2_items,
            spot_price=spot,
            valuation_timestamp=_VAL_TS,
            time_to_expiration=t_2,
            risk_free_rate="0.05",
        )
        skew_2 = core.calculate_volatility_skew(smile_2)
        assert skew_2.atm_strike is None
        assert skew_2.butterfly_spread is None

        surface = core.build_volatility_surface([smile_2, smile_1])
        assert surface.smiles == (smile_1, smile_2)
        assert core.VolatilitySurface.model_validate_json(surface.model_dump_json()) == surface

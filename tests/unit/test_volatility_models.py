"""Comprehensive unit tests for Phase 6.1 volatility analytics domain models."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import (
    ROUND_FLOOR,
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

import pytest
from pydantic import ValidationError

import core.models as core_models
from core.enums import (
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    QuotePriceSource,
    SettlementType,
)
from core.models import (
    HistoricalVolatilityResult,
    ImpliedVolatilityConfig,
    ImpliedVolatilityResult,
    MarketQuote,
    OptionContract,
    OptionQuoteInput,
    PriceObservation,
    RollingHistoricalVolatilityPoint,
    RollingHistoricalVolatilityResult,
    VolatilitySkewResult,
    VolatilitySmile,
    VolatilitySmilePoint,
    VolatilitySurface,
)


def _make_contract(
    *,
    contract_id: str = "opt-100",
    underlying: str = "SPY",
    opt: OptionType = OptionType.CALL,
    strike: str = "100",
    exp: date = date(2027, 6, 18),
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
    currency: str = "USD",
) -> OptionContract:
    return OptionContract(
        contract_id=contract_id,
        underlying_asset_id=underlying,
        option_type=opt,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=exercise_style,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("100"),
        currency=currency,
    )


def _make_quote(
    *,
    bid: str | None = "4.80",
    ask: str | None = "5.20",
    last_price: str | None = "5.00",
    currency: str = "USD",
    quality: DataQualityStatus = DataQualityStatus.VALID,
    ts: datetime = datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
) -> MarketQuote:
    return MarketQuote(
        instrument_id="opt-100",
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        last_price=Decimal(last_price) if last_price is not None else None,
        quote_timestamp=ts,
        source="OPRA",
        currency=currency,
        quality_status=quality,
    )


def _make_smile_point(
    *,
    strike: str = "100",
    opt: OptionType = OptionType.CALL,
    spot: str = "100",
    iv: str = "0.20",
    price: str = "10.45",
    source: QuotePriceSource = QuotePriceSource.MID,
    qts: datetime | None = datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
    quality: DataQualityStatus = DataQualityStatus.VALID,
) -> VolatilitySmilePoint:
    k_dec = Decimal(strike)
    s_dec = Decimal(spot)
    return VolatilitySmilePoint(
        strike_price=k_dec,
        option_type=opt,
        market_price=Decimal(price),
        price_source=source,
        quote_timestamp=None if source == QuotePriceSource.EXPLICIT else qts,
        quality_status=quality,
        implied_volatility=Decimal(iv),
        moneyness=s_dec / k_dec,
        log_moneyness=Decimal("0"),
    )


def _make_smile(
    *,
    opt: OptionType = OptionType.CALL,
    exp: date = date(2027, 6, 18),
    time_to_exp: str = "1",
    val_ts: datetime = datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
    spot: str = "100",
    currency: str = "USD",
    underlying: str = "SPY",
    allow_stale: bool = False,
    points: tuple[VolatilitySmilePoint, ...] | None = None,
) -> VolatilitySmile:
    pts = points or (
        _make_smile_point(strike="95", opt=opt, spot=spot, iv="0.22"),
        _make_smile_point(strike="100", opt=opt, spot=spot, iv="0.20"),
    )
    return VolatilitySmile(
        underlying_asset_id=underlying,
        option_type=opt,
        currency=currency,
        spot_price=Decimal(spot),
        valuation_timestamp=val_ts,
        expiration_date=exp,
        time_to_expiration=Decimal(time_to_exp),
        risk_free_rate=Decimal("0.05"),
        allow_stale_quotes=allow_stale,
        points=pts,
    )


class TestExportsAndEnums:
    """Verify Stage 6.1 exports and QuotePriceSource enum."""

    def test_quote_price_source_and_model_exports(self) -> None:
        assert [s.value for s in QuotePriceSource] == ["MID", "BID", "ASK", "LAST", "EXPLICIT"]
        for name in (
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
        ):
            assert hasattr(core_models, name)
            assert name in core_models.__all__


class TestHistoricalVolatilityModels:
    """Validate PriceObservation, HistoricalVolatilityResult, and Rolling HV models."""

    def test_price_observation_utc_and_immutability(self) -> None:
        obs = PriceObservation(
            observed_at="2026-06-18T16:00:00-04:00",  # type: ignore[arg-type]
            price="100.25",  # type: ignore[arg-type]
        )
        assert obs.observed_at == datetime(2026, 6, 18, 20, 0, tzinfo=UTC)
        assert obs.price == Decimal("100.25")
        with pytest.raises(ValidationError):
            obs.price = Decimal("101")  # type: ignore[misc]
        with pytest.raises(ValidationError):
            PriceObservation(
                observed_at=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                price=Decimal("100"),
                extra_field="nope",  # type: ignore[call-arg]
            )

    @pytest.mark.parametrize("bad_price", [0, "-1", 100.5, True, Decimal("NaN"), Decimal("Inf")])
    def test_price_observation_rejects_invalid_prices(self, bad_price: object) -> None:
        with pytest.raises(ValidationError):
            PriceObservation(
                observed_at=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                price=bad_price,  # type: ignore[arg-type]
            )

    def test_price_observation_rejects_naive_timestamp(self) -> None:
        with pytest.raises(ValidationError):
            PriceObservation(
                observed_at="2026-06-18T12:00:00",  # type: ignore[arg-type]
                price=Decimal("100"),
            )

    def test_historical_volatility_result_invariants_and_roundtrip(self) -> None:
        res = HistoricalVolatilityResult(
            observation_count=4,
            return_count=3,
            annualization_factor=Decimal("252"),
            observation_spacing_verified=True,
            observation_interval_seconds=Decimal("86400"),
            mean_log_return=Decimal("0.001"),
            sample_variance=Decimal("0.0004"),
            periodic_volatility=Decimal("0.02"),
            annualized_volatility=Decimal("0.3174901573277509"),
            log_returns=(Decimal("0.01"), Decimal("-0.01"), Decimal("0.003")),
        )
        assert HistoricalVolatilityResult.model_validate_json(res.model_dump_json()) == res

        with pytest.raises(ValidationError, match="return_count"):
            HistoricalVolatilityResult(
                observation_count=4,
                return_count=2,
                annualization_factor=Decimal("252"),
                observation_spacing_verified=False,
                mean_log_return=Decimal("0"),
                sample_variance=Decimal("0"),
                periodic_volatility=Decimal("0"),
                annualized_volatility=Decimal("0"),
                log_returns=(Decimal("0"), Decimal("0")),
            )

        with pytest.raises(ValidationError, match="observation_interval_seconds"):
            HistoricalVolatilityResult(
                observation_count=3,
                return_count=2,
                annualization_factor=Decimal("252"),
                observation_spacing_verified=True,
                observation_interval_seconds=None,
                mean_log_return=Decimal("0"),
                sample_variance=Decimal("0"),
                periodic_volatility=Decimal("0"),
                annualized_volatility=Decimal("0"),
                log_returns=(Decimal("0"), Decimal("0")),
            )

        with pytest.raises(ValidationError, match="Zero sample_variance"):
            HistoricalVolatilityResult(
                observation_count=3,
                return_count=2,
                annualization_factor=Decimal("252"),
                observation_spacing_verified=False,
                mean_log_return=Decimal("0"),
                sample_variance=Decimal("0"),
                periodic_volatility=Decimal("0.01"),
                annualized_volatility=Decimal("0.15"),
                log_returns=(Decimal("0"), Decimal("0")),
            )

    def test_rolling_historical_volatility_spacing_and_order(self) -> None:
        t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
        p1 = RollingHistoricalVolatilityPoint(
            window_end_index=2,
            observed_at=t0,
            periodic_volatility=Decimal("0.01"),
            annualized_volatility=Decimal("0.15"),
        )
        p2 = RollingHistoricalVolatilityPoint(
            window_end_index=3,
            observed_at=t0 + timedelta(days=1),
            periodic_volatility=Decimal("0.02"),
            annualized_volatility=Decimal("0.30"),
        )
        p3_bad = RollingHistoricalVolatilityPoint(
            window_end_index=4,
            observed_at=t0 + timedelta(days=3),
            periodic_volatility=Decimal("0.02"),
            annualized_volatility=Decimal("0.30"),
        )
        ok = RollingHistoricalVolatilityResult(
            window_size=2,
            annualization_factor=Decimal("252"),
            observation_spacing_verified=True,
            points=(p1, p2),
        )
        assert RollingHistoricalVolatilityResult.model_validate_json(ok.model_dump_json()) == ok

        with pytest.raises(ValidationError, match="exact equal spacing"):
            RollingHistoricalVolatilityResult(
                window_size=2,
                annualization_factor=Decimal("252"),
                observation_spacing_verified=True,
                points=(p1, p2, p3_bad),
            )


class TestImpliedVolatilityAndOptionQuoteModels:
    """Validate ImpliedVolatilityConfig, ImpliedVolatilityResult, and OptionQuoteInput."""

    def test_iv_config_defaults_and_rejections(self) -> None:
        cfg = ImpliedVolatilityConfig()
        assert cfg.vol_tolerance == Decimal("1e-12")
        assert cfg.max_volatility == Decimal("100")
        assert cfg.max_iterations == 100
        assert ImpliedVolatilityConfig.model_validate_json(cfg.model_dump_json()) == cfg

        with pytest.raises(ValidationError, match="min_volatility"):
            ImpliedVolatilityConfig(min_volatility=Decimal("5"), max_volatility=Decimal("5"))
        with pytest.raises(ValidationError, match="At least one"):
            ImpliedVolatilityConfig(
                price_abs_tolerance=Decimal("0"), price_rel_tolerance=Decimal("0")
            )
        with pytest.raises(ValidationError):
            ImpliedVolatilityConfig(max_iterations=True)

    def test_iv_result_invariants_lower_bound_and_json_roundtrip(self) -> None:
        lb_res = ImpliedVolatilityResult(
            option_type=OptionType.CALL,
            spot_price=Decimal("100"),
            strike_price=Decimal("100"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0"),
            market_price=Decimal("0"),
            theoretical_price_at_iv=Decimal("0"),
            residual=Decimal("0"),
            implied_volatility=Decimal("0"),
            iterations=0,
            converged=True,
            is_exact_lower_bound=True,
            lower_bound=Decimal("0"),
            upper_bound=Decimal("100"),
        )
        assert ImpliedVolatilityResult.model_validate_json(lb_res.model_dump_json()) == lb_res

        with pytest.raises(ValidationError, match="unconverged"):
            ImpliedVolatilityResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0"),
                market_price=Decimal("5"),
                theoretical_price_at_iv=Decimal("5"),
                residual=Decimal("0"),
                implied_volatility=Decimal("0.2"),
                iterations=5,
                converged=False,
                is_exact_lower_bound=False,
                lower_bound=Decimal("0"),
                upper_bound=Decimal("100"),
            )

        with pytest.raises(ValidationError, match="residual"):
            ImpliedVolatilityResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0"),
                market_price=Decimal("5"),
                theoretical_price_at_iv=Decimal("5.001"),
                residual=Decimal("0"),
                implied_volatility=Decimal("0.2"),
                iterations=5,
                converged=True,
                is_exact_lower_bound=False,
                lower_bound=Decimal("0"),
                upper_bound=Decimal("100"),
            )

    def test_option_quote_input_exclusivity_currency_and_sources(self) -> None:
        c = _make_contract()
        q = _make_quote()

        q_mid = OptionQuoteInput(contract=c, market_quote=q)
        assert q_mid.resolved_price_source == QuotePriceSource.MID

        q_exp = OptionQuoteInput(contract=c, explicit_price="5.10")  # type: ignore[arg-type]
        assert q_exp.resolved_price_source == QuotePriceSource.EXPLICIT

        with pytest.raises(ValidationError, match="EUROPEAN"):
            OptionQuoteInput(
                contract=_make_contract(exercise_style=ExerciseStyle.AMERICAN),
                explicit_price=Decimal("5"),
            )
        with pytest.raises(ValidationError, match="exactly one"):
            OptionQuoteInput(contract=c, market_quote=q, explicit_price=Decimal("5"))
        with pytest.raises(ValidationError, match="exactly one"):
            OptionQuoteInput(contract=c)
        with pytest.raises(ValidationError, match="explicit_price requires"):
            OptionQuoteInput(
                contract=c,
                explicit_price=Decimal("5"),
                price_source=QuotePriceSource.MID,
            )
        with pytest.raises(ValidationError, match="EXPLICIT"):
            OptionQuoteInput(
                contract=c,
                market_quote=q,
                price_source=QuotePriceSource.EXPLICIT,
            )
        with pytest.raises(ValidationError, match="currency"):
            OptionQuoteInput(contract=c, market_quote=_make_quote(currency="EUR"))
        with pytest.raises(ValidationError, match="bid and ask"):
            OptionQuoteInput(
                contract=c,
                market_quote=_make_quote(bid=None, ask="5.20"),
                price_source=QuotePriceSource.MID,
            )


class TestSmileSkewAndSurfaceModels:
    """Validate VolatilitySmilePoint, VolatilitySmile, VolatilitySkewResult, and Surface."""

    def test_smile_point_provenance_rules(self) -> None:
        pt_exp = _make_smile_point(source=QuotePriceSource.EXPLICIT)
        assert pt_exp.quote_timestamp is None

        with pytest.raises(ValidationError, match="quote_timestamp"):
            VolatilitySmilePoint(
                strike_price=Decimal("100"),
                option_type=OptionType.CALL,
                market_price=Decimal("5"),
                price_source=QuotePriceSource.EXPLICIT,
                quote_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                implied_volatility=Decimal("0.20"),
                moneyness=Decimal("1"),
                log_moneyness=Decimal("0"),
            )
        with pytest.raises(ValidationError, match="quote_timestamp"):
            VolatilitySmilePoint(
                strike_price=Decimal("100"),
                option_type=OptionType.CALL,
                market_price=Decimal("5"),
                price_source=QuotePriceSource.MID,
                quote_timestamp=None,
                implied_volatility=Decimal("0.20"),
                moneyness=Decimal("1"),
                log_moneyness=Decimal("0"),
            )

    def test_smile_invariants_maturity_stale_future_and_order(self) -> None:
        smile = _make_smile()
        assert VolatilitySmile.model_validate_json(smile.model_dump_json()) == smile

        # Same-day intraday expiry allowed when inside ACT/365F window
        same_day = _make_smile(
            exp=date(2026, 6, 18),
            val_ts=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
            time_to_exp="0.001",
            points=(_make_smile_point(qts=datetime(2026, 6, 18, 11, 59, tzinfo=UTC)),),
        )
        assert same_day.time_to_expiration == Decimal("0.001")

        # Inconsistent ACT/365F maturity rejected
        with pytest.raises(ValidationError, match="ACT/365F"):
            _make_smile(time_to_exp="2.0")

        # Mixed option type rejected
        with pytest.raises(ValidationError, match="option_type"):
            _make_smile(points=(_make_smile_point(opt=OptionType.PUT),))

        # Duplicate / non-increasing strikes rejected
        with pytest.raises(ValidationError, match="strictly increasing"):
            _make_smile(
                points=(
                    _make_smile_point(strike="100"),
                    _make_smile_point(strike="100"),
                )
            )

        # Stale quote rejected unless opted in
        stale_pt = _make_smile_point(quality=DataQualityStatus.STALE)
        with pytest.raises(ValidationError, match="STALE"):
            _make_smile(points=(stale_pt,), allow_stale=False)
        assert _make_smile(points=(stale_pt,), allow_stale=True).allow_stale_quotes is True

        # Future quote timestamp rejected
        future_pt = _make_smile_point(qts=datetime(2026, 6, 18, 12, 1, tzinfo=UTC))
        with pytest.raises(ValidationError, match="after"):
            _make_smile(points=(future_pt,))

    def test_skew_and_surface_invariants(self) -> None:
        skew = VolatilitySkewResult(
            underlying_asset_id="SPY",
            option_type=OptionType.CALL,
            currency="USD",
            expiration_date=date(2027, 6, 18),
            time_to_expiration=Decimal("1"),
            low_strike=Decimal("90"),
            high_strike=Decimal("110"),
            atm_strike=Decimal("100"),
            low_strike_iv=Decimal("0.24"),
            high_strike_iv=Decimal("0.18"),
            atm_iv=Decimal("0.20"),
            strike_skew=Decimal("0.06"),
            log_moneyness_slope=Decimal("-0.298996"),
            butterfly_spread=Decimal("0.01"),
        )
        assert VolatilitySkewResult.model_validate_json(skew.model_dump_json()) == skew

        with pytest.raises(ValidationError, match="butterfly_spread"):
            VolatilitySkewResult(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                expiration_date=date(2027, 6, 18),
                time_to_expiration=Decimal("1"),
                low_strike=Decimal("90"),
                high_strike=Decimal("110"),
                atm_strike=Decimal("100"),
                low_strike_iv=Decimal("0.24"),
                high_strike_iv=Decimal("0.18"),
                atm_iv=Decimal("0.20"),
                strike_skew=Decimal("0.06"),
                log_moneyness_slope=Decimal("-0.298996"),
                butterfly_spread=Decimal("0.05"),
            )

        s1 = _make_smile(exp=date(2026, 9, 18), time_to_exp="0.2520547945205479452054794521")
        s2 = _make_smile(exp=date(2027, 6, 18), time_to_exp="1")
        surf = VolatilitySurface(
            underlying_asset_id="SPY",
            option_type=OptionType.CALL,
            currency="USD",
            spot_price=Decimal("100"),
            valuation_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
            smiles=(s1, s2),
        )
        assert VolatilitySurface.model_validate_json(surf.model_dump_json()) == surf

        with pytest.raises(ValidationError, match="option_type"):
            VolatilitySurface(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                spot_price=Decimal("100"),
                valuation_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                smiles=(
                    s1,
                    _make_smile(opt=OptionType.PUT, exp=date(2027, 6, 18), time_to_exp="1"),
                ),
            )

        with pytest.raises(ValidationError, match="currency"):
            VolatilitySurface(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                spot_price=Decimal("100"),
                valuation_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                smiles=(s1, _make_smile(currency="EUR", exp=date(2027, 6, 18), time_to_exp="1")),
            )

        with pytest.raises(ValidationError, match="strictly increasing expiration_date"):
            VolatilitySurface(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                spot_price=Decimal("100"),
                valuation_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                smiles=(s2, s2),
            )

    def test_model_validators_isolate_strict_caller_decimal_traps(self) -> None:
        expected_smile = _make_smile()
        pts = expected_smile.points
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

            smile = _make_smile(points=pts)
            assert smile == expected_smile
            assert ctx.prec == 6
            assert ctx.rounding == ROUND_FLOOR
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == traps_before
            assert all(not flag for flag in ctx.flags.values())

    def test_stage_6_1_low_finding_closure_rejections(self) -> None:
        c = _make_contract()
        # 1. OptionQuoteInput missing bid/ask/last_price for BID, ASK, LAST
        with pytest.raises(ValidationError, match="bid"):
            OptionQuoteInput(
                contract=c,
                market_quote=_make_quote(bid=None, ask="5.20", last_price="5.00"),
                price_source=QuotePriceSource.BID,
            )
        with pytest.raises(ValidationError, match="ask"):
            OptionQuoteInput(
                contract=c,
                market_quote=_make_quote(bid="4.80", ask=None, last_price="5.00"),
                price_source=QuotePriceSource.ASK,
            )
        with pytest.raises(ValidationError, match="last_price"):
            OptionQuoteInput(
                contract=c,
                market_quote=_make_quote(bid="4.80", ask="5.20", last_price=None),
                price_source=QuotePriceSource.LAST,
            )

        # 2. VolatilitySmile rejecting tampered moneyness and INDICATIVE quotes
        bad_moneyness_pt = VolatilitySmilePoint(
            strike_price=Decimal("100"),
            option_type=OptionType.CALL,
            market_price=Decimal("5"),
            price_source=QuotePriceSource.MID,
            quote_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
            implied_volatility=Decimal("0.20"),
            moneyness=Decimal("2.0"),
            log_moneyness=Decimal("0"),
        )
        with pytest.raises(ValidationError, match="moneyness"):
            _make_smile(points=(bad_moneyness_pt,))
        indicative_pt = _make_smile_point(quality=DataQualityStatus.INDICATIVE)
        with pytest.raises(ValidationError, match="INDICATIVE"):
            _make_smile(points=(indicative_pt,), allow_stale=False)

        # 3. VolatilitySkewResult rejecting low>=high, partial ATM, and tampered strike_skew
        with pytest.raises(ValidationError, match="low_strike"):
            VolatilitySkewResult(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                expiration_date=date(2027, 6, 18),
                time_to_expiration=Decimal("1"),
                low_strike=Decimal("110"),
                high_strike=Decimal("100"),
                low_strike_iv=Decimal("0.24"),
                high_strike_iv=Decimal("0.18"),
                strike_skew=Decimal("0.06"),
                log_moneyness_slope=Decimal("-0.1"),
            )
        with pytest.raises(ValidationError, match="all be provided or all None"):
            VolatilitySkewResult(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                expiration_date=date(2027, 6, 18),
                time_to_expiration=Decimal("1"),
                low_strike=Decimal("90"),
                high_strike=Decimal("110"),
                atm_strike=Decimal("100"),
                low_strike_iv=Decimal("0.24"),
                high_strike_iv=Decimal("0.18"),
                strike_skew=Decimal("0.06"),
                log_moneyness_slope=Decimal("-0.1"),
            )
        with pytest.raises(ValidationError, match="strike_skew"):
            VolatilitySkewResult(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                expiration_date=date(2027, 6, 18),
                time_to_expiration=Decimal("1"),
                low_strike=Decimal("90"),
                high_strike=Decimal("110"),
                low_strike_iv=Decimal("0.24"),
                high_strike_iv=Decimal("0.18"),
                strike_skew=Decimal("0.10"),
                log_moneyness_slope=Decimal("-0.1"),
            )

        # 4. VolatilitySurface rejecting underlying, spot, valuation_timestamp, and T mismatches
        s1 = _make_smile(exp=date(2026, 9, 18), time_to_exp="0.2520547945205479452054794521")
        with pytest.raises(ValidationError, match="underlying_asset_id"):
            VolatilitySurface(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                spot_price=Decimal("100"),
                valuation_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                smiles=(
                    s1,
                    _make_smile(underlying="QQQ", exp=date(2027, 6, 18), time_to_exp="1"),
                ),
            )
        with pytest.raises(ValidationError, match="spot_price"):
            VolatilitySurface(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                spot_price=Decimal("100"),
                valuation_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                smiles=(s1, _make_smile(spot="105", exp=date(2027, 6, 18), time_to_exp="1")),
            )
        with pytest.raises(ValidationError, match="valuation_timestamp"):
            VolatilitySurface(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                spot_price=Decimal("100"),
                valuation_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                smiles=(
                    s1,
                    _make_smile(
                        val_ts=datetime(2026, 6, 19, 12, 0, tzinfo=UTC),
                        exp=date(2027, 6, 18),
                        time_to_exp="0.997",
                    ),
                ),
            )
        with pytest.raises(ValidationError, match="time_to_expiration"):
            VolatilitySurface(
                underlying_asset_id="SPY",
                option_type=OptionType.CALL,
                currency="USD",
                spot_price=Decimal("100"),
                valuation_timestamp=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
                smiles=(
                    _make_smile(exp=date(2027, 6, 18), time_to_exp="1.001"),
                    _make_smile(exp=date(2027, 6, 19), time_to_exp="1.001"),
                ),
            )

        # 5. ImpliedVolatilityResult rejecting market_price >= upper_bound and < lower_bound
        with pytest.raises(ValidationError, match="lower_bound"):
            ImpliedVolatilityResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0"),
                market_price=Decimal("100"),
                theoretical_price_at_iv=Decimal("100"),
                residual=Decimal("0"),
                implied_volatility=Decimal("0.2"),
                iterations=5,
                converged=True,
                is_exact_lower_bound=False,
                lower_bound=Decimal("0"),
                upper_bound=Decimal("100"),
            )
        with pytest.raises(ValidationError, match="lower_bound"):
            ImpliedVolatilityResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("110"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0"),
                market_price=Decimal("9"),
                theoretical_price_at_iv=Decimal("9"),
                residual=Decimal("0"),
                implied_volatility=Decimal("0.2"),
                iterations=5,
                converged=True,
                is_exact_lower_bound=False,
                lower_bound=Decimal("10"),
                upper_bound=Decimal("110"),
            )

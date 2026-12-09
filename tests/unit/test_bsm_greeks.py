"""Unit, invariant, scaling, and isolation tests for Phase 5.1 Greeks domain models."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    Clamped,
    Decimal,
    Inexact,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from fractions import Fraction

import pytest
from pydantic import ValidationError

from core.enums import ExerciseStyle, OptionType, PositionDirection, SettlementType
from core.exceptions import DomainValidationError, PricingCalculationError
from core.models.greeks import (
    _MAX_GREEKS_INVARIANT_PRECISION,
    MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS,
    BsmGreeksResult,
    PositionGreeksResult,
    _invariant_precision,
    _invariant_validation_context,
    _safe_upper_add,
)
from core.models.option import OptionContract
from core.models.position import OptionPosition


def _atm_call_greeks() -> BsmGreeksResult:
    """Reference 28-digit CALL BsmGreeksResult for (100, 100, 1, 0.05, 0.20)."""
    return BsmGreeksResult(
        option_type=OptionType.CALL,
        spot_price=Decimal("100"),
        strike_price=Decimal("100"),
        time_to_expiration=Decimal("1"),
        risk_free_rate=Decimal("0.05"),
        volatility=Decimal("0.20"),
        delta=Decimal("0.6368306511756190712232599524"),
        gamma=Decimal("0.01876201734584689391870849387"),
        theta=Decimal("-6.414027546438195800775436976"),
        vega=Decimal("37.52403469169378783741698775"),
        rho=Decimal("53.23248154537634034067476403"),
        d1=Decimal("0.35"),
        d2=Decimal("0.15"),
    )


def _atm_put_greeks() -> BsmGreeksResult:
    """Reference 28-digit PUT BsmGreeksResult for (100, 100, 1, 0.05, 0.20)."""
    return BsmGreeksResult(
        option_type=OptionType.PUT,
        spot_price=Decimal("100"),
        strike_price=Decimal("100"),
        time_to_expiration=Decimal("1"),
        risk_free_rate=Decimal("0.05"),
        volatility=Decimal("0.20"),
        delta=Decimal("-0.3631693488243809287767400476"),
        gamma=Decimal("0.01876201734584689391870849387"),
        theta=Decimal("-1.657880423934625755318310377"),
        vega=Decimal("37.52403469169378783741698775"),
        rho=Decimal("-41.89046090469506056846776794"),
        d1=Decimal("0.35"),
        d2=Decimal("0.15"),
    )


def _positive_theta_put_greeks() -> BsmGreeksResult:
    """Reference 28-digit deep-ITM European PUT with positive theta (50, 100, 1, 0.10, 0.10)."""
    return BsmGreeksResult(
        option_type=OptionType.PUT,
        spot_price=Decimal("50"),
        strike_price=Decimal("100"),
        time_to_expiration=Decimal("1"),
        risk_free_rate=Decimal("0.10"),
        volatility=Decimal("0.10"),
        delta=Decimal("-0.9999999979668288882312550910"),
        gamma=Decimal("2.457228506067253352409584927E-9"),
        theta=Decimal("9.048374139639889183067288200"),
        vega=Decimal("6.143071265168133381023962316E-7"),
        rho=Decimal("-90.48374170355245508907955105"),
        d1=Decimal("-5.881471805599453094172321215"),
        d2=Decimal("-5.981471805599453094172321215"),
    )


def _make_position(
    option_type: OptionType = OptionType.CALL,
    direction: PositionDirection = PositionDirection.LONG,
    quantity: str = "3",
    multiplier: str = "100",
    entry_premium: str = "5.25",
    transaction_cost: str = "12.50",
) -> OptionPosition:
    """Create a validated OptionPosition for scaling consistency tests."""
    contract = OptionContract(
        contract_id=f"opt-{option_type.value.lower()}-100",
        underlying_asset_id="asset-greeks-001",
        option_type=option_type,
        strike_price=Decimal("100"),
        expiration_date=date(2027, 6, 18),
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal(multiplier),
        currency="USD",
    )
    return OptionPosition(
        position_id=f"pos-{direction.value.lower()}-{option_type.value.lower()}",
        contract=contract,
        direction=direction,
        quantity=Decimal(quantity),
        entry_premium=Decimal(entry_premium),
        transaction_cost=Decimal(transaction_cost),
        currency="USD",
        created_at=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
    )


class TestBsmGreeksResultModel:
    """Tests for BsmGreeksResult validation, invariants, properties, and serialization."""

    def test_valid_call_and_put_construction_immutability_and_json_roundtrip(self) -> None:
        call_res = _atm_call_greeks()
        put_res = _atm_put_greeks()
        pos_theta_put = _positive_theta_put_greeks()

        assert call_res.delta > Decimal("0")
        assert put_res.delta < Decimal("0")
        assert pos_theta_put.theta > Decimal("0")

        for model in (call_res, put_res, pos_theta_put):
            restored = BsmGreeksResult.model_validate_json(model.model_dump_json())
            assert restored == model

        with pytest.raises(ValidationError):
            call_res.delta = Decimal("0.5")  # type: ignore[misc]
        with pytest.raises(ValidationError):
            BsmGreeksResult(**call_res.model_dump(), unexpected="bad")  # type: ignore[call-arg]

    def test_scaled_convenience_properties_and_extreme_overflow(self) -> None:
        call_res = _atm_call_greeks()
        with localcontext() as ctx:
            ctx.prec = 28
            expected_theta_day = call_res.theta / Decimal("365")
            expected_vega_pct = call_res.vega / Decimal("100")
            expected_rho_pct = call_res.rho / Decimal("100")

        assert call_res.theta_per_calendar_day == expected_theta_day
        assert call_res.vega_per_one_pct == expected_vega_pct
        assert call_res.rho_per_one_pct == expected_rho_pct

        # Subnormal negative theta scaling must normalize to unsigned zero (never -0.00)
        tiny_neg = BsmGreeksResult(
            option_type=OptionType.CALL,
            spot_price=Decimal("100"),
            strike_price=Decimal("100"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0.05"),
            volatility=Decimal("0.20"),
            delta=Decimal("0.6"),
            gamma=Decimal("0.00"),
            theta=Decimal("-1e-1000026"),
            vega=Decimal("0.00"),
            rho=Decimal("0.00"),
            d1=Decimal("0.35"),
            d2=Decimal("0.15"),
        )
        assert tiny_neg.theta_per_calendar_day == Decimal("0.00")
        assert not tiny_neg.theta_per_calendar_day.is_signed()

        # Theta beyond Emax=999,999 raises PricingCalculationError cleanly on scaled access
        extreme_theta = BsmGreeksResult(
            option_type=OptionType.CALL,
            spot_price=Decimal("100"),
            strike_price=Decimal("100"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0.05"),
            volatility=Decimal("0.20"),
            delta=Decimal("0.6"),
            gamma=Decimal("0.00"),
            theta=Decimal("1e1000005"),
            vega=Decimal("0.00"),
            rho=Decimal("0.00"),
            d1=Decimal("0.35"),
            d2=Decimal("0.15"),
        )
        with pytest.raises(PricingCalculationError, match="convenience property overflows"):
            _ = extreme_theta.theta_per_calendar_day

    @pytest.mark.parametrize(
        ("field_name", "bad_value"),
        [
            ("spot_price", True),
            ("spot_price", 100.0),
            ("spot_price", "0"),
            ("spot_price", Decimal("NaN")),
            ("strike_price", Decimal("-10")),
            ("strike_price", Decimal("Infinity")),
            ("time_to_expiration", "0"),
            ("time_to_expiration", "-0.1"),
            ("risk_free_rate", False),
            ("risk_free_rate", 0.05),
            ("risk_free_rate", Decimal("-Infinity")),
            ("volatility", "0"),
            ("volatility", "-0.20"),
            ("delta", True),
            ("delta", 0.5),
            ("gamma", -0.01),
            ("gamma", Decimal("-0.0001")),
            ("theta", Decimal("NaN")),
            ("vega", Decimal("-1e-10")),
            ("rho", "not_a_number"),
            ("d1", 0.35),
            ("d2", Decimal("Infinity")),
            ("option_type", "FUTURE"),
            ("option_type", 1),
        ],
    )
    def test_rejects_invalid_field_types_and_domains(
        self, field_name: str, bad_value: object
    ) -> None:
        payload = _atm_call_greeks().model_dump()
        payload[field_name] = bad_value
        with pytest.raises(ValidationError):
            BsmGreeksResult(**payload)

    def test_delta_rho_and_d1_d2_invariants(self) -> None:
        call_payload = _atm_call_greeks().model_dump()
        put_payload = _atm_put_greeks().model_dump()

        # CALL delta outside [0, 1] and rho < 0
        for bad_delta in (Decimal("-0.0001"), Decimal("1.0001")):
            bad = dict(call_payload, delta=bad_delta)
            with pytest.raises(ValidationError, match="CALL delta"):
                BsmGreeksResult(**bad)

        with pytest.raises(ValidationError, match="CALL rho"):
            BsmGreeksResult(**dict(call_payload, rho=Decimal("-0.01")))

        # PUT delta outside [-1, 0] and rho > 0
        for bad_delta in (Decimal("-1.0001"), Decimal("0.0001")):
            bad = dict(put_payload, delta=bad_delta)
            with pytest.raises(ValidationError, match="PUT delta"):
                BsmGreeksResult(**bad)

        with pytest.raises(ValidationError, match="PUT rho"):
            BsmGreeksResult(**dict(put_payload, rho=Decimal("0.01")))

        # d2 > d1 rejected
        with pytest.raises(ValidationError, match="requires d2"):
            BsmGreeksResult(**dict(call_payload, d1=Decimal("0.10"), d2=Decimal("0.20")))

        # d1 - d2 inconsistent with vol * sqrt(T) rejected
        with pytest.raises(ValidationError, match="conflicts with volatility"):
            BsmGreeksResult(**dict(call_payload, d1=Decimal("0.40"), d2=Decimal("0.15")))

        # Valid deep-tail tiny-volatility case where d1 == d2 at 28 digits must be accepted
        equal_d = BsmGreeksResult(
            option_type=OptionType.CALL,
            spot_price=Decimal("1e600000"),
            strike_price=Decimal("1e600000"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("1.5e-599997"),
            volatility=Decimal("1e-600000"),
            delta=Decimal("1"),
            gamma=Decimal("2.035958435352829408874933948E-488582"),
            theta=Decimal("-1.5e-599997"),
            vega=Decimal("2.035958435352829408874933948E+111418"),
            rho=Decimal("1e600000"),
            d1=Decimal("1500"),
            d2=Decimal("1500"),
        )
        assert equal_d.d1 == equal_d.d2

    def test_gamma_vega_identity_and_adversarial_exponent_invariants(self) -> None:
        call_payload = _atm_call_greeks().model_dump()

        # Tampered vega or gamma rejected
        with pytest.raises(ValidationError, match="Gamma-Vega identity"):
            BsmGreeksResult(**dict(call_payload, vega=Decimal("37.50")))
        with pytest.raises(ValidationError, match="Gamma-Vega identity"):
            BsmGreeksResult(**dict(call_payload, gamma=Decimal("0.00")))

        # Valid extreme-exponent cases (D01_Vega and >100-digit input precision)
        d01_vega = BsmGreeksResult(
            option_type=OptionType.CALL,
            spot_price=Decimal("1e500000"),
            strike_price=Decimal("1e500000"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0"),
            volatility=Decimal("4400"),
            delta=Decimal("1"),
            gamma=Decimal("0.00"),
            theta=Decimal("-1.982106004767900208194752017E-550990"),
            vega=Decimal("9.009572748945000946339781896E-550994"),
            rho=Decimal("0.00"),
            d1=Decimal("2200"),
            d2=Decimal("-2200"),
        )
        assert BsmGreeksResult.model_validate_json(d01_vega.model_dump_json()) == d01_vega

        # >120-digit spot input must not truncate during invariant checking
        high_prec_spot = Decimal("100." + "0" * 121 + "1")
        high_prec = BsmGreeksResult(
            option_type=OptionType.CALL,
            spot_price=high_prec_spot,
            strike_price=Decimal("100"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0"),
            volatility=Decimal("1e-122"),
            delta=Decimal("0.503989"),
            gamma=Decimal("3.989422804014326779399460599E+119"),
            theta=Decimal("0"),
            vega=Decimal("3.989422804014326779399460599E+1"),
            rho=Decimal("50"),
            d1=Decimal("0.01"),
            d2=Decimal("0.01"),
        )
        assert high_prec.spot_price == high_prec_spot

        # Overflow inside Gamma-Vega check must NOT silently accept Infinity <= Infinity
        with pytest.raises(ValidationError, match="Gamma-Vega identity"):
            BsmGreeksResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("1e600000000000000000"),
                strike_price=Decimal("1e600000000000000000"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0"),
                volatility=Decimal("0.20"),
                delta=Decimal("1"),
                gamma=Decimal("1"),
                theta=Decimal("0"),
                vega=Decimal("1"),
                rho=Decimal("0"),
                d1=Decimal("0.1"),
                d2=Decimal("-0.1"),
            )


class TestPositionGreeksResultModel:
    """Tests for PositionGreeksResult scaling, multiplier handling, and invariants."""

    def _build_position_greeks(
        self,
        unit: BsmGreeksResult,
        position: OptionPosition,
    ) -> PositionGreeksResult:
        dir_sign = Decimal(position.direction_sign)
        exposure = dir_sign * position.quantity * position.contract.multiplier
        with localcontext() as ctx:
            ctx.prec = 28
            return PositionGreeksResult(
                position_id=position.position_id,
                contract_id=position.contract.contract_id,
                option_type=position.contract.option_type,
                direction=position.direction,
                quantity=position.quantity,
                multiplier=position.contract.multiplier,
                currency=position.currency,
                signed_exposure_units=exposure,
                unit_greeks=unit,
                delta=exposure * unit.delta,
                gamma=exposure * unit.gamma,
                theta=exposure * unit.theta,
                vega=exposure * unit.vega,
                rho=exposure * unit.rho,
            )

    def test_long_and_short_scaling_multiplier_once_and_cost_independence(self) -> None:
        unit_call = _atm_call_greeks()
        long_paid = _make_position(
            OptionType.CALL, PositionDirection.LONG, "3", "100", "5.25", "12.50"
        )
        long_zero_cost = _make_position(
            OptionType.CALL, PositionDirection.LONG, "3", "100", "0.00", "0.00"
        )
        short_pos = _make_position(
            OptionType.CALL, PositionDirection.SHORT, "3", "100", "9.99", "40.00"
        )

        res_paid = self._build_position_greeks(unit_call, long_paid)
        res_free = self._build_position_greeks(unit_call, long_zero_cost)
        res_short = self._build_position_greeks(unit_call, short_pos)

        assert res_paid.signed_exposure_units == Decimal("300")
        assert res_free.signed_exposure_units == Decimal("300")
        assert res_paid.delta == res_free.delta
        assert res_paid.gamma == res_free.gamma
        assert res_paid.theta == res_free.theta
        assert res_paid.vega == res_free.vega
        assert res_paid.rho == res_free.rho

        assert res_short.signed_exposure_units == Decimal("-300")
        assert res_short.delta == -res_paid.delta
        assert res_short.gamma < Decimal("0")
        assert res_short.vega < Decimal("0")
        assert res_short.rho == -res_paid.rho

        # Convenience properties on PositionGreeksResult
        with localcontext() as ctx:
            ctx.prec = 28
            assert res_short.theta_per_calendar_day == res_short.theta / Decimal("365")
            assert res_short.vega_per_one_pct == res_short.vega / Decimal("100")
            assert res_short.rho_per_one_pct == res_short.rho / Decimal("100")

        restored = PositionGreeksResult.model_validate_json(res_short.model_dump_json())
        assert restored == res_short

    def test_rejects_invalid_position_scaling_signs_double_multiplier_and_tampering(self) -> None:
        unit_call = _atm_call_greeks()
        long_pos = _make_position(OptionType.CALL, PositionDirection.LONG, "3", "100")
        short_pos = _make_position(OptionType.CALL, PositionDirection.SHORT, "3", "100")
        valid_long = self._build_position_greeks(unit_call, long_pos).model_dump()
        valid_short = self._build_position_greeks(unit_call, short_pos).model_dump()

        # Extra field & immutability & bad inputs
        model_long = self._build_position_greeks(unit_call, long_pos)
        with pytest.raises(ValidationError):
            model_long.delta = Decimal("0")  # type: ignore[misc]
        with pytest.raises(ValidationError):
            PositionGreeksResult(**valid_long, extra_field=1)  # type: ignore[call-arg]
        for field_name, bad_val in (
            ("position_id", "   "),
            ("contract_id", ""),
            ("quantity", "0"),
            ("multiplier", True),
            ("currency", "ZZZ"),
            ("signed_exposure_units", 300.0),
            ("delta", Decimal("NaN")),
            ("gamma", False),
            ("theta", Decimal("Infinity")),
            ("vega", "bad"),
            ("rho", 1.5),
        ):
            with pytest.raises(ValidationError):
                PositionGreeksResult(**dict(valid_long, **{field_name: bad_val}))

        # Mismatched option_type
        with pytest.raises(ValidationError, match=r"does not match unit_greeks\.option_type"):
            PositionGreeksResult(**dict(valid_long, option_type=OptionType.PUT))

        # Wrong signed_exposure_units sign
        with pytest.raises(ValidationError, match="LONG signed_exposure_units"):
            PositionGreeksResult(**dict(valid_long, signed_exposure_units=Decimal("-300")))
        with pytest.raises(ValidationError, match="SHORT signed_exposure_units"):
            PositionGreeksResult(**dict(valid_short, signed_exposure_units=Decimal("300")))

        # Wrong exposure magnitude (e.g., forgetting multiplier)
        with pytest.raises(ValidationError, match="signed_exposure_units is inconsistent"):
            PositionGreeksResult(**dict(valid_long, signed_exposure_units=Decimal("3")))

        # Double-applied multiplier on delta/gamma rejected
        with pytest.raises(ValidationError, match="gamma is inconsistent"):
            PositionGreeksResult(**dict(valid_long, gamma=valid_long["gamma"] * Decimal("100")))
        with pytest.raises(ValidationError, match="vega is inconsistent"):
            PositionGreeksResult(**dict(valid_short, vega=-valid_short["vega"]))

        # Exposure multiplication overflow must fail cleanly (not Infinity <= Infinity)
        with pytest.raises(ValidationError, match="signed_exposure_units is inconsistent"):
            PositionGreeksResult(
                **dict(
                    valid_long,
                    quantity=Decimal("1e600000000000000000"),
                    multiplier=Decimal("1e600000000000000000"),
                    signed_exposure_units=Decimal("1e999999"),
                )
            )

        # Scaled exposure overflow against unit_greeks must reject cleanly
        with pytest.raises(ValidationError, match="delta is inconsistent"):
            PositionGreeksResult(
                **dict(
                    valid_long,
                    quantity=Decimal("1e600000000000000000"),
                    multiplier=Decimal("2"),
                    signed_exposure_units=Decimal("2e600000000000000000"),
                )
            )

    def test_f1_strict_position_exposure_signs_and_tiny_exposures(self) -> None:
        sub_unit = BsmGreeksResult(
            option_type=OptionType.CALL,
            spot_price=Decimal("100"),
            strike_price=Decimal("100"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0"),
            volatility=Decimal("1"),
            delta=Decimal("1"),
            gamma=Decimal("0"),
            theta=Decimal("0"),
            vega=Decimal("0"),
            rho=Decimal("0"),
            d1=Decimal("1"),
            d2=Decimal("0"),
        )
        atm_unit = _atm_call_greeks()

        # Ordinary LONG and SHORT with zero signed_exposure_units must fail strict sign check
        ordinary_long = self._build_position_greeks(
            atm_unit, _make_position(OptionType.CALL, PositionDirection.LONG, "3", "100")
        ).model_dump()
        ordinary_short = self._build_position_greeks(
            atm_unit, _make_position(OptionType.CALL, PositionDirection.SHORT, "3", "100")
        ).model_dump()
        with pytest.raises(ValidationError, match=r"LONG signed_exposure_units must be strictly"):
            PositionGreeksResult(**dict(ordinary_long, signed_exposure_units=Decimal("0")))
        with pytest.raises(ValidationError, match=r"SHORT signed_exposure_units must be strictly"):
            PositionGreeksResult(**dict(ordinary_short, signed_exposure_units=Decimal("0")))

        # Tiny quantity * multiplier below the old _output_rounding_bound(0) = 5e-1000027:
        # zero signed exposure must still be rejected for both LONG and SHORT.
        def _tiny_result(
            direction: PositionDirection,
            signed_exposure_units: Decimal,
            delta: Decimal,
        ) -> PositionGreeksResult:
            return PositionGreeksResult(
                position_id="pos-tiny-001",
                contract_id="opt-call-100",
                option_type=OptionType.CALL,
                direction=direction,
                quantity=Decimal("1e-1000027"),
                multiplier=Decimal("1"),
                currency="USD",
                signed_exposure_units=signed_exposure_units,
                unit_greeks=sub_unit,
                delta=delta,
                gamma=Decimal("0"),
                theta=Decimal("0"),
                vega=Decimal("0"),
                rho=Decimal("0"),
            )

        with pytest.raises(ValidationError, match=r"LONG signed_exposure_units must be strictly"):
            _tiny_result(PositionDirection.LONG, Decimal("0"), Decimal("0"))
        with pytest.raises(ValidationError, match=r"SHORT signed_exposure_units must be strictly"):
            _tiny_result(PositionDirection.SHORT, Decimal("0"), Decimal("0"))

        # Tiny valid positive LONG and negative SHORT exposures must be accepted and round-trip.
        valid_tiny_long = _tiny_result(
            PositionDirection.LONG, Decimal("1e-1000027"), Decimal("1e-1000027")
        )
        valid_tiny_short = _tiny_result(
            PositionDirection.SHORT, Decimal("-1e-1000027"), Decimal("-1e-1000027")
        )
        assert valid_tiny_long.signed_exposure_units > Decimal("0")
        assert valid_tiny_short.signed_exposure_units < Decimal("0")
        assert (
            PositionGreeksResult.model_validate_json(valid_tiny_long.model_dump_json())
            == valid_tiny_long
        )
        assert (
            PositionGreeksResult.model_validate_json(valid_tiny_short.model_dump_json())
            == valid_tiny_short
        )

    def test_extreme_position_scaling_preserves_sub_etiny_unit_underflow(self) -> None:
        # Sub-Etiny unit_gamma rounds publicly to 0.00 while 1e600000 * 4e-1000027 = 4e-400027.
        sub_unit = BsmGreeksResult(
            option_type=OptionType.CALL,
            spot_price=Decimal("1e500000"),
            strike_price=Decimal("1e500000"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0"),
            volatility=Decimal("4400"),
            delta=Decimal("1"),
            gamma=Decimal("0.00"),
            theta=Decimal("0.00"),
            vega=Decimal("0.00"),
            rho=Decimal("0.00"),
            d1=Decimal("2200"),
            d2=Decimal("-2200"),
        )
        huge_pos = PositionGreeksResult(
            position_id="pos-huge-001",
            contract_id="opt-call-huge",
            option_type=OptionType.CALL,
            direction=PositionDirection.LONG,
            quantity=Decimal("1e300000"),
            multiplier=Decimal("1e300000"),
            currency="USD",
            signed_exposure_units=Decimal("1e600000"),
            unit_greeks=sub_unit,
            delta=Decimal("1e600000"),
            gamma=Decimal("4e-400027"),
            theta=Decimal("0.00"),
            vega=Decimal("0.00"),
            rho=Decimal("0.00"),
        )
        assert huge_pos.gamma == Decimal("4e-400027")

    @pytest.mark.parametrize(
        ("caller_prec", "caller_emin", "caller_emax", "caller_traps"),
        [
            (6, None, None, ()),
            (None, -10, None, ()),
            (None, None, 10, ()),
            (6, -10, 10, (Inexact, Rounded, Underflow, Subnormal, Clamped)),
        ],
    )
    def test_caller_decimal_context_and_trap_isolation(
        self,
        caller_prec: int | None,
        caller_emin: int | None,
        caller_emax: int | None,
        caller_traps: tuple[type[object], ...],
    ) -> None:
        unit_ref = _atm_call_greeks()
        pos = _make_position(OptionType.CALL, PositionDirection.SHORT, "3", "100")
        pos_ref = self._build_position_greeks(unit_ref, pos)
        ref_unit_theta_day = unit_ref.theta_per_calendar_day
        ref_unit_vega_pct = unit_ref.vega_per_one_pct
        ref_pos_rho_pct = pos_ref.rho_per_one_pct
        unit_json = unit_ref.model_dump_json()
        pos_json = pos_ref.model_dump_json()

        with localcontext() as ctx:
            if caller_prec is not None:
                ctx.prec = caller_prec
            if caller_emin is not None:
                ctx.Emin = caller_emin
            if caller_emax is not None:
                ctx.Emax = caller_emax
            for trap in caller_traps:
                ctx.traps[trap] = True  # type: ignore[index]
            expected_prec = ctx.prec
            expected_emin = ctx.Emin
            expected_emax = ctx.Emax
            expected_rounding = ctx.rounding
            expected_traps = dict(ctx.traps)
            expected_flags = dict(ctx.flags)

            restored_unit = BsmGreeksResult.model_validate_json(unit_json)
            restored_pos = PositionGreeksResult.model_validate_json(pos_json)
            assert restored_unit == unit_ref
            assert restored_pos == pos_ref
            assert restored_unit.theta_per_calendar_day == ref_unit_theta_day
            assert restored_unit.vega_per_one_pct == ref_unit_vega_pct
            assert restored_pos.rho_per_one_pct == ref_pos_rho_pct

            assert ctx.prec == expected_prec
            assert ctx.Emin == expected_emin
            assert ctx.Emax == expected_emax
            assert ctx.rounding == expected_rounding
            assert dict(ctx.traps) == expected_traps
            assert dict(ctx.flags) == expected_flags


class TestSafeUpperAddContract:
    """Adversarial and exact-reference tests for `_safe_upper_add` (F2)."""

    def test_f2_safe_upper_add_mathematical_contract_and_boundaries(self) -> None:
        # Zero operands and empty/single calls
        assert _safe_upper_add() == Decimal("0")
        assert _safe_upper_add(Decimal("0"), Decimal("-0.00")) == Decimal("0")
        assert _safe_upper_add(Decimal("0"), Decimal("1.25")) == Decimal("1.25")
        assert _safe_upper_add(Decimal("1.25"), Decimal("0")) == Decimal("1.25")

        # Exact reported counterexample: a=5e-28, b=5e-150 at prec=170 (and symmetric order)
        with _invariant_validation_context(170):
            a_rep = Decimal("5e-28")
            b_rep = Decimal("5e-150")
            exact_rep = Fraction(a_rep) + Fraction(b_rep)
            res_ab = _safe_upper_add(a_rep, b_rep)
            res_ba = _safe_upper_add(b_rep, a_rep)
            assert Fraction(res_ab) >= exact_rep
            assert Fraction(res_ba) >= exact_rep
            assert res_ab == res_ba

            # Exponent differences around 100, around prec=170, at threshold 170,
            # and on both sides (169, 170, 171) in both operand orders.
            for exp_gap in (0, 1, 99, 100, 101, 122, 168, 169, 170, 171, 220):
                cases = [
                    (Decimal("1"), Decimal(f"1e-{exp_gap}")),
                    (Decimal("1"), Decimal(f"9.999999999e-{exp_gap}")),
                    (Decimal("9." + "9" * 169), Decimal(f"9.999999999e-{exp_gap}")),
                    (Decimal("9." + "9" * 169 + "5"), Decimal(f"5e-{exp_gap}")),
                    (Decimal("1." + "0" * 169 + "9"), Decimal(f"1e-{exp_gap}")),
                ]
                for x, y in cases:
                    exact_sum = Fraction(x) + Fraction(y)
                    upper_xy = _safe_upper_add(x, y)
                    upper_yx = _safe_upper_add(y, x)
                    assert Fraction(upper_xy) >= exact_sum
                    assert Fraction(upper_yx) >= exact_sum

        # Threshold scaling at higher active precision (prec=220)
        with _invariant_validation_context(220):
            for exp_gap in (169, 170, 219, 220, 221):
                x = Decimal("1")
                y = Decimal(f"9.99e-{exp_gap}")
                exact_sum = Fraction(x) + Fraction(y)
                assert Fraction(_safe_upper_add(x, y)) >= exact_sum
                assert Fraction(_safe_upper_add(y, x)) >= exact_sum

        # Adjacent representable values, equal exponents, and gaps below/equal/above ULP
        with _invariant_validation_context(170):
            ulp = Decimal("1e-169")
            adj_pairs = [
                (Decimal("1"), Decimal("1").next_plus()),
                (Decimal("1"), ulp / Decimal("2")),
                (Decimal("1"), ulp),
                (Decimal("1"), ulp * Decimal("2")),
                (Decimal("5." + "1" * 180), Decimal("4." + "9" * 180)),
            ]
            for x, y in adj_pairs:
                assert Fraction(_safe_upper_add(x, y)) >= Fraction(x) + Fraction(y)

        # Extremely separated exponents (O(1) shortcut avoids massive digit alignment)
        extreme_tiny = Decimal(f"1e{MIN_EMIN}")
        res_extreme = _safe_upper_add(Decimal("1"), extreme_tiny)
        assert res_extreme > Decimal("1")
        assert _safe_upper_add(extreme_tiny, Decimal("1")) == res_extreme
        with localcontext() as hi:
            hi.prec = 1000
            hi.Emin = MIN_EMIN
            hi.Emax = MAX_EMAX
            assert res_extreme - Decimal("1") >= extreme_tiny

        # Overflow and non-finite terms return Infinity explicitly
        max_170 = Decimal("9." + "9" * 169 + f"E+{MAX_EMAX}")
        assert _safe_upper_add(max_170, Decimal("1")) == Decimal("Infinity")
        assert _safe_upper_add(max_170, Decimal("1e-1000")) == Decimal("Infinity")
        assert _safe_upper_add(max_170, max_170, Decimal("1")) == Decimal("Infinity")
        assert _safe_upper_add(Decimal("1"), Decimal("Infinity")) == Decimal("Infinity")
        assert _safe_upper_add(Decimal("NaN"), Decimal("1")) == Decimal("Infinity")

        # Negative term violates precondition cleanly
        with pytest.raises(ValueError, match="non-negative"):
            _safe_upper_add(Decimal("1"), Decimal("-0.01"))

    def test_f2_safe_upper_add_isolated_from_restrictive_caller_context(self) -> None:
        a = Decimal("5e-28")
        b = Decimal("5e-150")
        exact = Fraction(a) + Fraction(b)
        with localcontext() as ctx:
            ctx.prec = 6
            ctx.Emin = -10
            ctx.Emax = 10
            for trap in (Overflow, Inexact, Rounded, Underflow, Subnormal, Clamped):
                ctx.traps[trap] = True
            expected_traps = dict(ctx.traps)
            expected_flags = dict(ctx.flags)

            res = _safe_upper_add(a, b)
            assert Fraction(res) >= exact
            assert ctx.prec == 6
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == expected_traps
            assert dict(ctx.flags) == expected_flags

    def test_f2_safe_upper_add_excessive_caller_precision_bounded(self) -> None:
        a = Decimal("1")
        b = Decimal("1e-50000")
        with localcontext() as ctx:
            ctx.prec = 10_000_000
            res = _safe_upper_add(a, b)
            assert res > a
            with localcontext() as hi:
                hi.prec = 100_000
                assert res - a >= b
            assert ctx.prec == 10_000_000


class TestSignificandResourceBoundary:
    """Deterministic resource-boundary tests for P5.1-F04."""

    @staticmethod
    def _n_digit_spot(digit_count: int) -> Decimal:
        # 100.000...1 with total significand length == digit_count (requires digit_count >= 4)
        return Decimal("100." + ("0" * (digit_count - 4)) + "1")

    def test_f04_accepts_below_and_at_limit_and_rejects_above_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        limit = MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS

        # Immediately below (limit - 1 = 999) and at limit (1000) accepted deterministically.
        for digit_count in (limit - 1, limit):
            spot = self._n_digit_spot(digit_count)
            assert len(spot.as_tuple().digits) == digit_count
            res = BsmGreeksResult(
                option_type=OptionType.CALL,
                spot_price=spot,
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0"),
                volatility=Decimal(f"1e-{digit_count - 3}"),
                delta=Decimal("0.503989"),
                gamma=Decimal(f"3.989422804014326779399460599E+{digit_count - 6}"),
                theta=Decimal("0"),
                vega=Decimal("3.989422804014326779399460599E+1"),
                rho=Decimal("50"),
                d1=Decimal("0.01"),
                d2=Decimal("0.01"),
            )
            assert res.spot_price == spot
            assert BsmGreeksResult.model_validate_json(res.model_dump_json()) == res

        # Immediately above limit (1001 digits) rejected at field validation BEFORE
        # _invariant_validation_context is ever entered, and caller context stays untouched.
        oversized_spot = self._n_digit_spot(limit + 1)
        assert len(oversized_spot.as_tuple().digits) == limit + 1
        unit = _atm_call_greeks()

        seen_precs: list[int] = []
        orig_invariant_ctx = _invariant_validation_context

        def _spy_context(prec: int) -> object:
            seen_precs.append(prec)
            return orig_invariant_ctx(prec)

        monkeypatch.setattr("core.models.greeks._invariant_validation_context", _spy_context)

        with localcontext() as ctx:
            ctx.prec = 6
            ctx.Emin = -10
            ctx.Emax = 10
            ctx.traps[Inexact] = True
            expected_traps = dict(ctx.traps)
            expected_flags = dict(ctx.flags)

            with pytest.raises(ValidationError, match="exceeds maximum supported precision"):
                BsmGreeksResult(
                    option_type=OptionType.CALL,
                    spot_price=oversized_spot,
                    strike_price=Decimal("100"),
                    time_to_expiration=Decimal("1"),
                    risk_free_rate=Decimal("0"),
                    volatility=Decimal("0.20"),
                    delta=Decimal("0.6"),
                    gamma=Decimal("0.01"),
                    theta=Decimal("-6"),
                    vega=Decimal("37"),
                    rho=Decimal("53"),
                    d1=Decimal("0.35"),
                    d2=Decimal("0.15"),
                )
            assert seen_precs == []

            # Oversized PositionGreeksResult field also rejected at field validation without any
            # oversized invariant context being created.
            oversized_qty = Decimal("1." + ("0" * limit))
            assert len(oversized_qty.as_tuple().digits) == limit + 1
            with pytest.raises(ValidationError, match="exceeds maximum supported precision"):
                PositionGreeksResult(
                    position_id="pos-oversized",
                    contract_id="opt-call-100",
                    option_type=OptionType.CALL,
                    direction=PositionDirection.LONG,
                    quantity=oversized_qty,
                    multiplier=Decimal("100"),
                    currency="USD",
                    signed_exposure_units=Decimal("100"),
                    unit_greeks=unit,
                    delta=Decimal("63"),
                    gamma=Decimal("1.87"),
                    theta=Decimal("-641"),
                    vega=Decimal("3752"),
                    rho=Decimal("5323"),
                )
            assert all(p <= _MAX_GREEKS_INVARIANT_PRECISION for p in seen_precs)

            assert ctx.prec == 6
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == expected_traps
            assert dict(ctx.flags) == expected_flags

    def test_f04_invariant_helpers_enforce_precision_cap_directly(self) -> None:
        oversized = Decimal("1" + ("0" * MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS))
        assert len(oversized.as_tuple().digits) == MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS + 1
        with pytest.raises(DomainValidationError, match="exceeds maximum supported precision"):
            _invariant_precision(oversized)
        with (
            pytest.raises(DomainValidationError, match="must lie within"),
            _invariant_validation_context(_MAX_GREEKS_INVARIANT_PRECISION + 1),
        ):
            pass  # pragma: no cover
        with (
            pytest.raises(DomainValidationError, match="must lie within"),
            _invariant_validation_context(0),
        ):
            pass  # pragma: no cover

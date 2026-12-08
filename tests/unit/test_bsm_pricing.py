"""Unit, boundary, and invariant tests for the Black-Scholes-Merton pricing engine."""

from __future__ import annotations

import itertools
import math
from datetime import date
from decimal import (
    Clamped,
    Decimal,
    DecimalException,
    Inexact,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)

import pytest
from pydantic import ValidationError

from core.enums import ExerciseStyle, OptionType, SettlementType
from core.exceptions import (
    DomainValidationError,
    PricingCalculationError,
    UnsupportedContractError,
)
from core.models.option import OptionContract
from core.models.pricing import (
    BsmD1D2,
    BsmInputs,
    BsmPricingResult,
    PutCallParityResult,
)
from core.payoff import CALCULATION_DECIMAL_PRECISION
from core.pricing import (
    _normal_constants_55,
    calculate_bsm_call_price,
    calculate_bsm_contract_price,
    calculate_bsm_price,
    calculate_bsm_put_price,
    calculate_d1_d2,
    calculate_discount_factor,
    standard_normal_cdf,
    validate_put_call_parity,
)


def _make_contract(
    option_type: OptionType = OptionType.CALL,
    strike: str = "100.00",
    multiplier: str = "100",
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
) -> OptionContract:
    """Create a deterministic OptionContract for BSM pricing tests."""
    return OptionContract(
        contract_id=f"bsm-{option_type.value.lower()}-{strike}",
        underlying_asset_id="asset-bsm-001",
        option_type=option_type,
        strike_price=Decimal(strike),
        expiration_date=date(2027, 6, 18),
        exercise_style=exercise_style,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal(multiplier),
        currency="USD",
    )


class TestBsmModels:
    """Tests for Phase 4 BSM Pydantic v2 domain models and invariants."""

    def test_bsm_inputs_valid_and_immutable(self) -> None:
        inputs = BsmInputs(
            option_type=OptionType.CALL,
            spot_price=Decimal("100.00"),
            strike_price=Decimal("100.00"),
            time_to_expiration=Decimal("1.0"),
            risk_free_rate=Decimal("0.05"),
            volatility=Decimal("0.20"),
        )
        assert inputs.spot_price == Decimal("100.00")
        assert inputs.risk_free_rate == Decimal("0.05")
        with pytest.raises(ValidationError):
            inputs.spot_price = Decimal("105.00")  # type: ignore[misc]
        with pytest.raises(ValidationError):
            BsmInputs(
                option_type=OptionType.CALL,
                spot_price=Decimal("100.00"),
                strike_price=Decimal("100.00"),
                time_to_expiration=Decimal("1.0"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                unexpected="bad",  # type: ignore[call-arg]
            )

    def test_bsm_inputs_rejects_invalid_domains(self) -> None:
        with pytest.raises(ValidationError, match="strictly positive"):
            BsmInputs(
                option_type=OptionType.CALL,
                spot_price=Decimal("0"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
            )
        with pytest.raises(ValidationError, match="strictly positive"):
            BsmInputs(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("0"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
            )
        with pytest.raises(ValidationError, match="cannot be negative"):
            BsmInputs(
                option_type=OptionType.PUT,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("-0.1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
            )
        with pytest.raises(ValidationError, match="cannot be negative"):
            BsmInputs(
                option_type=OptionType.PUT,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("-0.01"),
            )

    def test_bsm_d1_d2_invariants(self) -> None:
        valid = BsmD1D2(
            d1=Decimal("0.35"),
            d2=Decimal("0.15"),
            n_d1=Decimal("0.6368306511756190913158268018"),
            n_d2=Decimal("0.5596176923702424938605865265"),
            n_neg_d1=Decimal("0.3631693488243809086841731982"),
            n_neg_d2=Decimal("0.4403823076297575061394134735"),
        )
        assert valid.d1 > valid.d2

        with pytest.raises(ValidationError, match="BsmD1D2 requires d2"):
            BsmD1D2(
                d1=Decimal("0.10"),
                d2=Decimal("0.20"),
                n_d1=Decimal("0.54"),
                n_d2=Decimal("0.58"),
                n_neg_d1=Decimal("0.46"),
                n_neg_d2=Decimal("0.42"),
            )

        with pytest.raises(ValidationError, match=r"\[0, 1\]"):
            BsmD1D2(
                d1=Decimal("0.35"),
                d2=Decimal("0.15"),
                n_d1=Decimal("1.01"),
                n_d2=Decimal("0.55"),
                n_neg_d1=Decimal("0"),
                n_neg_d2=Decimal("0.45"),
            )

        with pytest.raises(ValidationError, match="cannot be negative"):
            BsmD1D2(
                d1=Decimal("0.35"),
                d2=Decimal("0.15"),
                n_d1=Decimal("0.63"),
                n_d2=Decimal("-0.01"),
                n_neg_d1=Decimal("0.37"),
                n_neg_d2=Decimal("1"),
            )

    def test_bsm_pricing_result_invariants_and_json_roundtrip(self) -> None:
        result = calculate_bsm_price(
            OptionType.CALL,
            spot_price=Decimal("42"),
            strike_price=Decimal("40"),
            time_to_expiration=Decimal("0.5"),
            risk_free_rate=Decimal("0.10"),
            volatility=Decimal("0.20"),
        )
        restored = BsmPricingResult.model_validate_json(result.model_dump_json())
        assert restored == result

        with pytest.raises(ValidationError, match="must specify d1 and d2"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                theoretical_price=Decimal("10"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("10"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                d1=Decimal("0.35"),
                d2=None,
            )

        with pytest.raises(ValidationError, match="must specify d1 and d2"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                theoretical_price=Decimal("10"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("10"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                d1=None,
                d2=None,
            )

        with pytest.raises(ValidationError, match="requires d2"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                theoretical_price=Decimal("10"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("10"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                d1=Decimal("0.10"),
                d2=Decimal("0.20"),
            )

        with pytest.raises(ValidationError, match="time_to_expiration == 0 must have d1=None"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("0"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                theoretical_price=Decimal("0"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("0"),
                discount_factor=Decimal("1"),
                discounted_strike=Decimal("100"),
                d1=Decimal("0"),
                d2=Decimal("0"),
            )

        with pytest.raises(ValidationError, match="discount_factor == 1"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("0"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                theoretical_price=Decimal("0"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("0"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("100"),
            )

        with pytest.raises(ValidationError, match="discounted_strike == strike_price"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("0"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                theoretical_price=Decimal("0"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("0"),
                discount_factor=Decimal("1"),
                discounted_strike=Decimal("95"),
            )

        with pytest.raises(ValidationError, match="theoretical_price == intrinsic_value"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("0"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                theoretical_price=Decimal("1"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("1"),
                discount_factor=Decimal("1"),
                discounted_strike=Decimal("100"),
            )

        with pytest.raises(ValidationError, match="volatility == 0 must have d1=None"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0"),
                theoretical_price=Decimal("5"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("5"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                d1=Decimal("1"),
                d2=Decimal("1"),
            )

        with pytest.raises(ValidationError, match="time_value is inconsistent"):
            BsmPricingResult(
                option_type=OptionType.CALL,
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
                theoretical_price=Decimal("10"),
                intrinsic_value=Decimal("0"),
                time_value=Decimal("9.999999"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                d1=Decimal("0.35"),
                d2=Decimal("0.15"),
            )

        # Deep-ITM cancellation where time_value keeps more trailing digits than
        # (theoretical_price - intrinsic_value) must remain valid within ULP bounds.
        deep_itm = calculate_bsm_price(OptionType.CALL, "150", "100", "0.0001", "0.05", "0.01")
        assert deep_itm.time_value != deep_itm.theoretical_price - deep_itm.intrinsic_value
        assert BsmPricingResult.model_validate_json(deep_itm.model_dump_json()) == deep_itm

        # Validator arithmetic must be isolated from caller Decimal prec.
        with localcontext() as ctx:
            ctx.prec = 6
            assert BsmPricingResult.model_validate_json(deep_itm.model_dump_json()) == deep_itm

    def test_bsm_pricing_result_time_value_bound_includes_intrinsic_value(self) -> None:
        # P4-F08: Deep-ITM put where intrinsic_value = 100 (half-ULP = 5e-26) dominates
        # theoretical_price = 9.5 (half-ULP = 5e-28) and time_value ~= -90.5 (half-ULP = 5e-27).
        # A 4e-26 rounding discrepancy from intrinsic_value exceeds (5e-28 + 5e-27 = 5.5e-27)
        # and is valid only when intrinsic_value's half-ULP contribution is included (<= 5.55e-26).
        accepted = BsmPricingResult(
            option_type=OptionType.PUT,
            spot_price=Decimal("20"),
            strike_price=Decimal("120"),
            time_to_expiration=Decimal("10"),
            risk_free_rate=Decimal("0.25"),
            volatility=Decimal("0.10"),
            theoretical_price=Decimal("9.5"),
            intrinsic_value=Decimal("100"),
            time_value=Decimal("-90.5") - Decimal("4e-26"),
            discount_factor=Decimal("0.08208499862389879516952027003"),
            discounted_strike=Decimal("9.850199834867855420342432404"),
            d1=Decimal("-10"),
            d2=Decimal("-10.31622776601683793319988935"),
        )
        assert BsmPricingResult.model_validate_json(accepted.model_dump_json()) == accepted

        # A 6e-26 discrepancy exceeds the combined 3-term bound (~5.55e-26) and must be rejected.
        with pytest.raises(ValidationError, match="time_value is inconsistent"):
            BsmPricingResult(
                option_type=OptionType.PUT,
                spot_price=Decimal("20"),
                strike_price=Decimal("120"),
                time_to_expiration=Decimal("10"),
                risk_free_rate=Decimal("0.25"),
                volatility=Decimal("0.10"),
                theoretical_price=Decimal("9.5"),
                intrinsic_value=Decimal("100"),
                time_value=Decimal("-90.5") - Decimal("6e-26"),
                discount_factor=Decimal("0.08208499862389879516952027003"),
                discounted_strike=Decimal("9.850199834867855420342432404"),
                d1=Decimal("-10"),
                d2=Decimal("-10.31622776601683793319988935"),
            )

    def test_bsm_pricing_result_zero_volatility_deterministic_invariants(self) -> None:
        # P4-F10: Verify deterministic discounted-strike and forward-payoff invariants
        # for volatility == 0, T > 0 across Call & Put, JSON round-trip, and caller contexts.
        call_itm = calculate_bsm_price(OptionType.CALL, "103", "100", "1", "0.05", "0")
        call_otm = calculate_bsm_price(OptionType.CALL, "90", "100", "1", "0.05", "0")
        put_itm = calculate_bsm_price(OptionType.PUT, "90", "100", "1", "0.05", "0")
        put_neg_r = calculate_bsm_price(OptionType.PUT, "100", "100", "1", "-0.07", "0")
        put_otm = calculate_bsm_price(OptionType.PUT, "105", "100", "1", "0.05", "0")

        with localcontext() as ctx:
            ctx.prec = 6
            ctx.Emin = -10
            ctx.Emax = 10
            ctx.traps[Inexact] = True
            ctx.traps[Rounded] = True
            ctx.traps[Underflow] = True
            ctx.traps[Subnormal] = True
            ctx.traps[Clamped] = True
            expected_prec = ctx.prec
            expected_emin = ctx.Emin
            expected_emax = ctx.Emax
            expected_rounding = ctx.rounding
            expected_traps = dict(ctx.traps)
            expected_flags = dict(ctx.flags)

            for valid_res in (call_itm, call_otm, put_itm, put_neg_r, put_otm):
                assert valid_res.d1 is None
                assert valid_res.d2 is None
                restored = BsmPricingResult.model_validate_json(valid_res.model_dump_json())
                assert restored == valid_res

            # Incorrect discounted_strike rejected
            with pytest.raises(ValidationError, match="discounted_strike inconsistent"):
                BsmPricingResult(
                    option_type=OptionType.CALL,
                    spot_price=Decimal("100"),
                    strike_price=Decimal("100"),
                    time_to_expiration=Decimal("1"),
                    risk_free_rate=Decimal("0.05"),
                    volatility=Decimal("0"),
                    theoretical_price=Decimal("6"),
                    intrinsic_value=Decimal("0"),
                    time_value=Decimal("6"),
                    discount_factor=Decimal("0.95"),
                    discounted_strike=Decimal("94"),
                    d1=None,
                    d2=None,
                )

            # Incorrect deterministic Call price rejected (even when time_value matches price)
            with pytest.raises(ValidationError, match="deterministic discounted-forward payoff"):
                BsmPricingResult(
                    option_type=OptionType.CALL,
                    spot_price=Decimal("100"),
                    strike_price=Decimal("100"),
                    time_to_expiration=Decimal("1"),
                    risk_free_rate=Decimal("0.05"),
                    volatility=Decimal("0"),
                    theoretical_price=Decimal("5.01"),
                    intrinsic_value=Decimal("0"),
                    time_value=Decimal("5.01"),
                    discount_factor=Decimal("0.95"),
                    discounted_strike=Decimal("95"),
                    d1=None,
                    d2=None,
                )

            # Incorrect deterministic Put price rejected (even when time_value matches price)
            with pytest.raises(ValidationError, match="deterministic discounted-forward payoff"):
                BsmPricingResult(
                    option_type=OptionType.PUT,
                    spot_price=Decimal("90"),
                    strike_price=Decimal("100"),
                    time_to_expiration=Decimal("1"),
                    risk_free_rate=Decimal("0.05"),
                    volatility=Decimal("0"),
                    theoretical_price=Decimal("5.50"),
                    intrinsic_value=Decimal("10"),
                    time_value=Decimal("-4.50"),
                    discount_factor=Decimal("0.95"),
                    discounted_strike=Decimal("95"),
                    d1=None,
                    d2=None,
                )

            assert ctx.prec == expected_prec
            assert ctx.Emin == expected_emin
            assert ctx.Emax == expected_emax
            assert ctx.rounding == expected_rounding
            assert dict(ctx.traps) == expected_traps
            assert dict(ctx.flags) == expected_flags

    def test_put_call_parity_result_invariants(self) -> None:
        valid = validate_put_call_parity(
            call_price=Decimal("10.45058357218556678165123121"),
            put_price=Decimal("5.573526022256967690793763188"),
            spot_price=Decimal("100"),
            strike_price=Decimal("100"),
            time_to_expiration=Decimal("1"),
            risk_free_rate=Decimal("0.05"),
        )
        assert valid.residual != valid.call_minus_put - valid.forward_intrinsic_parity
        restored = PutCallParityResult.model_validate_json(valid.model_dump_json())
        assert restored == valid

        with localcontext() as ctx:
            ctx.prec = 6
            assert PutCallParityResult.model_validate_json(valid.model_dump_json()) == valid

        with pytest.raises(ValidationError, match="residual is inconsistent"):
            PutCallParityResult(
                call_price=Decimal("10"),
                put_price=Decimal("5"),
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                call_minus_put=Decimal("5"),
                forward_intrinsic_parity=Decimal("5"),
                residual=Decimal("0.0001"),
                absolute_residual=Decimal("0.0001"),
                tolerance=Decimal("1"),
                is_satisfied=True,
            )

        with pytest.raises(ValidationError, match="cannot be negative"):
            PutCallParityResult(
                call_price=Decimal("10"),
                put_price=Decimal("5"),
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                call_minus_put=Decimal("5"),
                forward_intrinsic_parity=Decimal("5"),
                residual=Decimal("0"),
                absolute_residual=Decimal("-1"),
                tolerance=Decimal("1e-12"),
                is_satisfied=True,
            )

        with pytest.raises(ValidationError, match="boolean"):
            PutCallParityResult(
                call_price=Decimal("10"),
                put_price=Decimal("5"),
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                call_minus_put=Decimal("5"),
                forward_intrinsic_parity=Decimal("5"),
                residual=Decimal("0"),
                absolute_residual=Decimal("0"),
                tolerance=Decimal("1e-12"),
                is_satisfied="yes",  # type: ignore[arg-type]
            )

        with pytest.raises(ValidationError, match=r"abs\(residual\)"):
            PutCallParityResult(
                call_price=Decimal("10.1"),
                put_price=Decimal("5"),
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                call_minus_put=Decimal("5.1"),
                forward_intrinsic_parity=Decimal("5"),
                residual=Decimal("0.1"),
                absolute_residual=Decimal("0.2"),
                tolerance=Decimal("1"),
                is_satisfied=True,
            )

        with pytest.raises(ValidationError, match="is_satisfied"):
            PutCallParityResult(
                call_price=Decimal("10.5"),
                put_price=Decimal("5"),
                spot_price=Decimal("100"),
                strike_price=Decimal("100"),
                time_to_expiration=Decimal("1"),
                risk_free_rate=Decimal("0.05"),
                discount_factor=Decimal("0.95"),
                discounted_strike=Decimal("95"),
                call_minus_put=Decimal("5.5"),
                forward_intrinsic_parity=Decimal("5"),
                residual=Decimal("0.5"),
                absolute_residual=Decimal("0.5"),
                tolerance=Decimal("0.1"),
                is_satisfied=True,
            )


class TestStandardNormalCdf:
    """Independent reference accuracy, symmetry, and tail tests for standard_normal_cdf."""

    @pytest.mark.parametrize(
        ("x", "expected"),
        [
            ("0", Decimal("0.5")),
            ("1", Decimal("0.8413447460685429485852325456")),
            ("-1", Decimal("0.1586552539314570514147674544")),
            ("1.96", Decimal("0.9750021048517795658634157310")),
            ("-1.96", Decimal("0.02499789514822043413658426904")),
            ("2.5", Decimal("0.9937903346742238648330218954")),
            ("5", Decimal("0.9999997133484281208060883262")),
            ("-5", Decimal("2.866515718791939116737523329E-7")),
        ],
    )
    def test_matches_independent_high_precision_values(self, x: str, expected: Decimal) -> None:
        actual = standard_normal_cdf(x)
        tolerance = Decimal("1e-26")
        assert abs(actual - expected) <= tolerance

    @pytest.mark.parametrize(
        ("x", "expected", "rel_tol"),
        [
            # Immediately below and above series / Lentz-CF transition (6 * sqrt(2) ~= 8.48528137)
            ("-8.48", Decimal("1.125969704969006273394495669E-17"), Decimal("1e-25")),
            ("8.48", Decimal("0.9999999999999999887403029503"), Decimal("1e-26")),
            ("-8.49", Decimal("1.033185498616864643403579239E-17"), Decimal("1e-25")),
            ("8.49", Decimal("0.9999999999999999896681450138"), Decimal("1e-26")),
            # Far negative tails (cross-checked via 250-digit Taylor + asymptotic series)
            ("-8.5", Decimal("9.479534822203318354151050468E-18"), Decimal("1e-25")),
            ("-12", Decimal("1.776482112077678997696171002E-33"), Decimal("1e-25")),
            ("-20", Decimal("2.753624118606233695075622781E-89"), Decimal("1e-25")),
            ("-50", Decimal("1.080597946761636621168705789E-545"), Decimal("1e-25")),
            # Extreme representable negative tails beyond previous u^2 = 2,000,000 cutoff
            ("-2000", Decimal("2.168070788087478426182963330E-868593"), Decimal("1e-25")),
            ("-2145.95", Decimal("1.604852173555593189589707369E-999989"), Decimal("1e-25")),
            # Subnormal representable probability near Decimal Etiny = -1,000,026
            ("-2145.97", Decimal("3.680096945387702544E-1000008"), Decimal("1e-17")),
        ],
    )
    def test_matches_independent_transition_and_extreme_tail_references(
        self,
        x: str,
        expected: Decimal,
        rel_tol: Decimal,
    ) -> None:
        actual = standard_normal_cdf(x)
        assert actual > Decimal("0")
        with localcontext() as ctx:
            ctx.prec = 40
            assert abs(actual - expected) <= expected * rel_tol

    @pytest.mark.parametrize("x", ["0.5", "3.2", "6.0", "8.5", "12.0"])
    def test_matches_math_erf_across_regions(self, x: str) -> None:
        actual = standard_normal_cdf(Decimal(x))
        ref = 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))
        assert math.isclose(float(actual), ref, rel_tol=1e-14, abs_tol=1e-15)

    @pytest.mark.parametrize(
        "x", ["0.25", "1.5", "8.48", "8.49", "8.5", "12", "15", "20", "50", "2000", "2145.95"]
    )
    def test_symmetry_and_tail_behaviour(self, x: str) -> None:
        pos = standard_normal_cdf(Decimal(x))
        neg = standard_normal_cdf(-Decimal(x))
        assert Decimal("0") < neg < Decimal("0.5") < pos <= Decimal("1")
        with localcontext() as ctx:
            ctx.prec = CALCULATION_DECIMAL_PRECISION
            assert abs((pos + neg) - Decimal("1")) <= Decimal("1e-27")

    def test_extreme_tails_and_overflow_guards(self) -> None:
        # Beyond public subnormal limit (Etiny = -1,000,026) and working limit (Etiny = -1,000,048)
        assert standard_normal_cdf("-2145.99") == Decimal("1E-1000026")
        assert standard_normal_cdf("-2146.02") == Decimal("0")
        assert standard_normal_cdf("2146.02") == Decimal("1")
        assert standard_normal_cdf("-2500") == Decimal("0")
        assert standard_normal_cdf("2500") == Decimal("1")

        # Extreme finite magnitudes that would overflow u * u or x / sqrt(2) without early guards
        for extreme in ("1e10", "1e500000", "1e999999", "1e1000000"):
            assert standard_normal_cdf(extreme) == Decimal("1")
            assert standard_normal_cdf(f"-{extreme}") == Decimal("0")

    def test_monotonicity_across_domain(self) -> None:
        grid = [
            "-2146.02",
            "-2145.99",
            "-2145.97",
            "-2145.95",
            "-2000",
            "-50",
            "-20",
            "-12",
            "-8.5",
            "-8.49",
            "-8.48",
            "-3",
            "-1",
            "-0.001",
            "0",
            "0.001",
            "1",
            "3",
            "8.48",
            "8.49",
            "8.5",
            "10",
        ]
        values = [standard_normal_cdf(x) for x in grid]
        for left, right in itertools.pairwise(values):
            assert left < right


class TestBsmPricingCalculations:
    """Tests for discount factor, d1/d2, call/put pricing, parity, and time value."""

    def test_hull_textbook_example_15_6(self) -> None:
        # Hull benchmark: S=42, K=40, T=0.5, r=0.10, sigma=0.20
        d1_d2 = calculate_d1_d2("42", "40", "0.5", "0.10", "0.20")
        assert abs(d1_d2.d1 - Decimal("0.7692626281060313809090800815")) <= Decimal("1e-26")
        assert abs(d1_d2.d2 - Decimal("0.6278412718687218760289112091")) <= Decimal("1e-26")

        call_res = calculate_bsm_price(OptionType.CALL, "42", "40", "0.5", "0.10", "0.20")
        put_res = calculate_bsm_price(OptionType.PUT, "42", "40", "0.5", "0.10", "0.20")
        assert abs(
            call_res.theoretical_price - Decimal("4.759422392871533219600728463")
        ) <= Decimal("1e-25")
        assert abs(put_res.theoretical_price - Decimal("0.808599372900093583257741254")) <= Decimal(
            "1e-25"
        )
        assert call_res.intrinsic_value == Decimal("2")
        assert call_res.time_value == call_res.theoretical_price - Decimal("2")
        assert put_res.intrinsic_value == Decimal("0")
        assert put_res.time_value == put_res.theoretical_price

    @pytest.mark.parametrize(
        ("spot", "strike", "expiry", "rate", "vol", "exp_call", "exp_put"),
        [
            (
                "100",
                "100",
                "1",
                "0.05",
                "0.20",
                Decimal("10.45058357218556678165123121"),
                Decimal("5.573526022256967690793763188"),
            ),
            (
                "105",
                "100",
                "0.25",
                "0",
                "0.30",
                Decimal("8.948650508709053149902332899"),
                Decimal("3.948650508709053149902332899"),
            ),
        ],
    )
    def test_bsm_matches_high_precision_benchmarks_and_wrappers(
        self,
        spot: str,
        strike: str,
        expiry: str,
        rate: str,
        vol: str,
        exp_call: Decimal,
        exp_put: Decimal,
    ) -> None:
        call_res = calculate_bsm_price(OptionType.CALL, spot, strike, expiry, rate, vol)
        put_res = calculate_bsm_price(OptionType.PUT, spot, strike, expiry, rate, vol)
        assert abs(call_res.theoretical_price - exp_call) <= Decimal("1e-25")
        assert abs(put_res.theoretical_price - exp_put) <= Decimal("1e-25")
        assert (
            calculate_bsm_call_price(spot, strike, expiry, rate, vol) == call_res.theoretical_price
        )
        assert calculate_bsm_put_price(spot, strike, expiry, rate, vol) == put_res.theoretical_price

    def test_negative_time_value_is_preserved_signed(self) -> None:
        # Deep-ITM European put with r > 0: theoretical price < intrinsic value => time_value < 0
        deep_put = calculate_bsm_price(OptionType.PUT, "60", "100", "1", "0.10", "0.10")
        assert deep_put.intrinsic_value == Decimal("40")
        assert abs(
            deep_put.theoretical_price - Decimal("30.48377417437677032736108665")
        ) <= Decimal("1e-24")
        assert deep_put.time_value < Decimal("0")
        assert deep_put.time_value == deep_put.theoretical_price - deep_put.intrinsic_value

        # Deep-ITM European call with r < 0: theoretical price < intrinsic value => time_value < 0
        deep_call = calculate_bsm_price(OptionType.CALL, "150", "100", "1", "-0.05", "0.10")
        assert deep_call.intrinsic_value == Decimal("50")
        assert abs(
            deep_call.theoretical_price - Decimal("44.87347979528085688621947853")
        ) <= Decimal("1e-24")
        assert deep_call.time_value < Decimal("0")

    def test_zero_time_to_expiration_boundary(self) -> None:
        call_itm = calculate_bsm_price(OptionType.CALL, "112.5", "100", "0", "0.08", "0.35")
        assert call_itm.theoretical_price == Decimal("12.5")
        assert call_itm.intrinsic_value == Decimal("12.5")
        assert call_itm.time_value == Decimal("0")
        assert call_itm.discount_factor == Decimal("1")
        assert call_itm.discounted_strike == Decimal("100")
        assert call_itm.d1 is None
        assert call_itm.d2 is None

        put_otm = calculate_bsm_price(OptionType.PUT, "112.5", "100", "0", "0.08", "0")
        assert put_otm.theoretical_price == Decimal("0")
        assert put_otm.intrinsic_value == Decimal("0")
        assert put_otm.time_value == Decimal("0")
        assert put_otm.d1 is None
        assert put_otm.d2 is None

        put_itm = calculate_bsm_price(OptionType.PUT, "88", "100", "0", "0.05", "0.25")
        assert put_itm.theoretical_price == Decimal("12")
        assert put_itm.intrinsic_value == Decimal("12")
        assert put_itm.time_value == Decimal("0")

    def test_zero_volatility_boundary(self) -> None:
        # S=100, K=100, T=1, r=0.05, sigma=0 => discounted strike = 100 * exp(-0.05)
        df = calculate_discount_factor("0.05", "1")
        disc_k = Decimal("100") * df

        call_res = calculate_bsm_price(OptionType.CALL, "100", "100", "1", "0.05", "0")
        with localcontext() as ctx:
            ctx.prec = CALCULATION_DECIMAL_PRECISION
            expected_call = Decimal("100") - disc_k
        assert abs(call_res.theoretical_price - expected_call) <= Decimal("1e-26")
        assert call_res.intrinsic_value == Decimal("0")
        assert call_res.time_value == call_res.theoretical_price
        assert call_res.d1 is None
        assert call_res.d2 is None

        put_res = calculate_bsm_price(OptionType.PUT, "100", "100", "1", "0.05", "0")
        assert put_res.theoretical_price == Decimal("0")
        assert put_res.intrinsic_value == Decimal("0")
        assert put_res.time_value == Decimal("0")

        # Forward-OTM call, Forward-ITM put when r < 0
        put_neg_r = calculate_bsm_price(OptionType.PUT, "100", "100", "1", "-0.05", "0")
        assert put_neg_r.theoretical_price > Decimal("0")
        call_neg_r = calculate_bsm_price(OptionType.CALL, "100", "100", "1", "-0.05", "0")
        assert call_neg_r.theoretical_price == Decimal("0")

    @pytest.mark.parametrize(
        ("spot", "strike", "expiry", "rate", "vol"),
        [
            ("100", "100", "1", "0.05", "0.20"),
            ("42", "40", "0.5", "0.10", "0.20"),
            ("150", "100", "1", "-0.05", "0.10"),
            ("60", "100", "1", "0.10", "0.10"),
            ("105", "100", "0.25", "0", "0.30"),
            ("100", "100", "0", "0.05", "0.20"),
            ("95", "100", "1", "0.05", "0"),
        ],
    )
    def test_put_call_parity_satisfied(
        self, spot: str, strike: str, expiry: str, rate: str, vol: str
    ) -> None:
        c = calculate_bsm_call_price(spot, strike, expiry, rate, vol)
        p = calculate_bsm_put_price(spot, strike, expiry, rate, vol)
        parity = validate_put_call_parity(c, p, spot, strike, expiry, rate)
        assert parity.is_satisfied is True
        assert parity.absolute_residual <= Decimal("1e-24")

    def test_put_call_parity_detects_violation(self) -> None:
        c = calculate_bsm_call_price("100", "100", "1", "0.05", "0.20")
        p = calculate_bsm_put_price("100", "100", "1", "0.05", "0.20") + Decimal("0.01")
        parity = validate_put_call_parity(
            c, p, "100", "100", "1", "0.05", tolerance=Decimal("1e-6")
        )
        assert parity.is_satisfied is False
        assert abs(parity.residual - Decimal("-0.01")) <= Decimal("1e-12")
        assert abs(parity.absolute_residual - Decimal("0.01")) <= Decimal("1e-12")

    def test_contract_integration_and_non_european_rejection(self) -> None:
        european_call = _make_contract(OptionType.CALL, strike="40", multiplier="100")
        res = calculate_bsm_contract_price(
            european_call,
            spot_price=Decimal("42"),
            time_to_expiration=Decimal("0.5"),
            risk_free_rate=Decimal("0.10"),
            volatility=Decimal("0.20"),
        )
        direct = calculate_bsm_price(OptionType.CALL, "42", "40", "0.5", "0.10", "0.20")
        assert res == direct

        american_put = _make_contract(
            OptionType.PUT,
            strike="40",
            exercise_style=ExerciseStyle.AMERICAN,
        )
        with pytest.raises(UnsupportedContractError, match="EUROPEAN"):
            calculate_bsm_contract_price(american_put, "42", "0.5", "0.10", "0.20")

    def test_discount_factor_and_d1_d2_boundaries(self) -> None:
        assert calculate_discount_factor("0.05", "0") == Decimal("1")
        assert calculate_discount_factor("0", "2.5") == Decimal("1")
        df = calculate_discount_factor("0.05", "1")
        assert math.isclose(float(df), math.exp(-0.05), rel_tol=1e-15)

        with pytest.raises(DomainValidationError, match="time_to_expiration must be strictly"):
            calculate_d1_d2("100", "100", "0", "0.05", "0.20")
        with pytest.raises(DomainValidationError, match="volatility must be strictly"):
            calculate_d1_d2("100", "100", "1", "0.05", "0")

    @pytest.mark.parametrize(
        ("fn", "args"),
        [
            (standard_normal_cdf, (1.5,)),
            (standard_normal_cdf, (True,)),
            (standard_normal_cdf, (Decimal("NaN"),)),
            (standard_normal_cdf, (Decimal("Infinity"),)),
            (calculate_discount_factor, ("0.05", "-1")),
            (calculate_discount_factor, (Decimal("NaN"), "1")),
            (calculate_bsm_price, ("INVALID", "100", "100", "1", "0.05", "0.2")),
            (calculate_bsm_price, (OptionType.CALL, "0", "100", "1", "0.05", "0.2")),
            (calculate_bsm_price, (OptionType.CALL, "100", "0", "1", "0.05", "0.2")),
            (calculate_bsm_price, (OptionType.CALL, "100", "100", "-1", "0.05", "0.2")),
            (calculate_bsm_price, (OptionType.CALL, "100", "100", "1", "0.05", "-0.1")),
            (validate_put_call_parity, ("-1", "5", "100", "100", "1", "0.05")),
            (validate_put_call_parity, ("10", "-1", "100", "100", "1", "0.05")),
            (validate_put_call_parity, ("10", "5", "0", "100", "1", "0.05")),
            (validate_put_call_parity, ("10", "5", "100", "0", "1", "0.05")),
            (validate_put_call_parity, ("10", "5", "100", "100", "-1", "0.05")),
            (validate_put_call_parity, ("10", "5", "100", "100", "1", "0.05", "-1e-6")),
        ],
    )
    def test_invalid_inputs_raise_domain_validation_error(
        self, fn: object, args: tuple[object, ...]
    ) -> None:
        with pytest.raises(DomainValidationError):
            fn(*args)  # type: ignore[operator]

    def test_numerical_overflow_and_underflow_raise_pricing_calculation_error(self) -> None:
        # Discount factor overflow & underflow
        with pytest.raises(PricingCalculationError, match="overflows"):
            calculate_discount_factor(Decimal("-1e10"), Decimal("1e10"))
        with pytest.raises(PricingCalculationError, match="underflows"):
            calculate_discount_factor(Decimal("1e6"), Decimal("100"))

        # Discounted strike product overflow (K * exp(-rT))
        with pytest.raises(PricingCalculationError, match="Discounted strike"):
            calculate_bsm_price(
                OptionType.CALL,
                Decimal("100"),
                Decimal("1e999900"),
                Decimal("1"),
                Decimal("-1e5"),
                Decimal("0.20"),
            )

        # sigma * sqrt(T) underflow to zero
        with pytest.raises(PricingCalculationError, match="underflows to zero"):
            calculate_d1_d2(
                Decimal("100"),
                Decimal("100"),
                Decimal("1e-900000"),
                Decimal("0.05"),
                Decimal("1e-600000"),
            )

        # S / K quotient overflow in d1/d2
        with pytest.raises(PricingCalculationError, match="d1/d2 calculation"):
            calculate_bsm_price(
                OptionType.CALL,
                Decimal("1e600000"),
                Decimal("1e-600000"),
                Decimal("1"),
                Decimal("0.05"),
                Decimal("0.20"),
            )

        # Put-call parity discounted strike overflow
        with pytest.raises(PricingCalculationError, match="Put-call parity"):
            validate_put_call_parity(
                Decimal("10"),
                Decimal("5"),
                Decimal("100"),
                Decimal("1e999900"),
                Decimal("1"),
                Decimal("-1e5"),
            )

        # P4-F07: Overflow inside rate * time_to_exp before exp() must map cleanly to
        # PricingCalculationError while preserving overflow (r < 0) vs underflow (r > 0).
        with pytest.raises(PricingCalculationError, match="overflows"):
            calculate_discount_factor(Decimal("-1e600000"), Decimal("1e600000"))
        with pytest.raises(PricingCalculationError, match="overflows"):
            calculate_bsm_price(
                OptionType.CALL,
                Decimal("100"),
                Decimal("100"),
                Decimal("1e600000"),
                Decimal("-1e600000"),
                Decimal("0.20"),
            )
        with pytest.raises(PricingCalculationError, match="overflows"):
            validate_put_call_parity(
                Decimal("10"),
                Decimal("5"),
                Decimal("100"),
                Decimal("100"),
                Decimal("1e600000"),
                Decimal("-1e600000"),
            )

        with pytest.raises(PricingCalculationError, match="underflows"):
            calculate_discount_factor(Decimal("1e600000"), Decimal("1e600000"))
        with pytest.raises(PricingCalculationError, match="underflows"):
            calculate_bsm_price(
                OptionType.PUT,
                Decimal("100"),
                Decimal("100"),
                Decimal("1e600000"),
                Decimal("1e600000"),
                Decimal("0.20"),
            )
        with pytest.raises(PricingCalculationError, match="underflows"):
            validate_put_call_parity(
                Decimal("10"),
                Decimal("5"),
                Decimal("100"),
                Decimal("100"),
                Decimal("1e600000"),
                Decimal("1e600000"),
            )

    def test_bsm_valuation_path_overflows_translate_and_preserve_caller_context(self) -> None:
        # P4-F09: Audit every arithmetic branch inside calculate_bsm_price() and public
        # call/put/contract wrappers while verifying caller Decimal context & trap isolation.
        near_emax_carry = Decimal("9.9999999999999999999999999999e999999")
        call_contract = _make_contract(OptionType.CALL, strike="2e1000000")
        put_contract = _make_contract(OptionType.PUT, strike="1.5e1000000")

        with localcontext() as ctx:
            ctx.prec = 6
            ctx.Emin = -10
            ctx.Emax = 10
            ctx.traps[Inexact] = True
            ctx.traps[Rounded] = True
            ctx.traps[Underflow] = True
            expected_prec = ctx.prec
            expected_emin = ctx.Emin
            expected_emax = ctx.Emax
            expected_rounding = ctx.rounding
            expected_traps = dict(ctx.traps)
            expected_flags = dict(ctx.flags)

            # 1. Intrinsic value overflow (Call & Put)
            with pytest.raises(PricingCalculationError, match="Intrinsic value"):
                calculate_bsm_call_price(Decimal("2e1000000"), "100", "1", "0.05", "0.20")
            with pytest.raises(PricingCalculationError, match="Intrinsic value"):
                calculate_bsm_put_price("100", Decimal("2e1000000"), "1", "0.05", "0.20")

            # 2. T == 0 public strike rounding overflow (Call & Put)
            with pytest.raises(PricingCalculationError, match="Public Decimal rounding"):
                calculate_bsm_price(
                    OptionType.CALL, Decimal("2e1000000"), Decimal("2e1000000"), "0", "0.05", "0.20"
                )
            with pytest.raises(PricingCalculationError, match="Public Decimal rounding"):
                calculate_bsm_price(
                    OptionType.PUT, Decimal("2e1000000"), Decimal("2e1000000"), "0", "0.05", "0.20"
                )

            # 3. Deterministic sigma == 0 forward payoff overflow (Call & Put)
            with pytest.raises(PricingCalculationError, match="option valuation overflows"):
                calculate_bsm_call_price(Decimal("2e1000000"), Decimal("2e1000000"), "1", "1", "0")
            with pytest.raises(PricingCalculationError, match="option valuation overflows"):
                calculate_bsm_put_price(
                    Decimal("1.8e1000000"), Decimal("1.5e1000000"), "1", "1", "0"
                )
            with pytest.raises(PricingCalculationError, match="option valuation overflows"):
                calculate_bsm_contract_price(put_contract, Decimal("1.8e1000000"), "1", "1", "0")

            # 4. Positive-volatility valuation formula overflow (Call & Contract wrapper)
            with pytest.raises(PricingCalculationError, match="option valuation overflows"):
                calculate_bsm_call_price(
                    Decimal("2e1000000"), Decimal("2e1000000"), "1", "1", "0.20"
                )
            with pytest.raises(PricingCalculationError, match="option valuation overflows"):
                calculate_bsm_contract_price(call_contract, Decimal("2e1000000"), "1", "1", "0.20")

            # 5. Public 50->28-digit rounding carry overflow (Call & Put)
            with pytest.raises(PricingCalculationError, match="Public Decimal rounding"):
                calculate_bsm_call_price("5e999999", near_emax_carry, "1", "0", "0")
            with pytest.raises(PricingCalculationError, match="Public Decimal rounding"):
                calculate_bsm_put_price("5e999999", near_emax_carry, "1", "0", "0.001")

            assert ctx.prec == expected_prec
            assert ctx.Emin == expected_emin
            assert ctx.Emax == expected_emax
            assert ctx.rounding == expected_rounding
            assert dict(ctx.traps) == expected_traps
            assert dict(ctx.flags) == expected_flags

    @pytest.mark.parametrize(
        ("caller_prec", "caller_emin", "caller_emax", "caller_traps"),
        [
            (6, None, None, ()),
            (None, -10, None, ()),
            (None, None, 10, ()),
            (6, -10, 10, ()),
            (None, None, None, (Inexact,)),
            (None, None, None, (Rounded,)),
            (None, None, None, (Underflow,)),
            (None, None, None, (Inexact, Rounded, Underflow)),
            (6, -10, 10, (Inexact, Rounded, Underflow, Subnormal, Clamped)),
        ],
    )
    def test_isolated_from_caller_decimal_context(
        self,
        caller_prec: int | None,
        caller_emin: int | None,
        caller_emax: int | None,
        caller_traps: tuple[type[DecimalException], ...],
    ) -> None:
        ref_tail = standard_normal_cdf("-2145.97")
        ref_call = calculate_bsm_price(OptionType.CALL, "42", "40", "0.5", "0.10", "0.20")
        ref_put = calculate_bsm_price(OptionType.PUT, "42", "40", "0.5", "0.10", "0.20")
        ref_deep = calculate_bsm_price(OptionType.CALL, "150", "100", "0.0001", "0.05", "0.01")
        ref_large = calculate_bsm_price(OptionType.CALL, "1e15", "1e15", "1", "0.05", "0.20")
        ref_parity = validate_put_call_parity(
            ref_call.theoretical_price,
            ref_put.theoretical_price,
            "42",
            "40",
            "0.5",
            "0.10",
        )

        # Ensure cold cached constant initialization is also exercised under caller traps.
        if caller_traps:
            _normal_constants_55.cache_clear()

        with localcontext() as ctx:
            if caller_prec is not None:
                ctx.prec = caller_prec
            if caller_emin is not None:
                ctx.Emin = caller_emin
            if caller_emax is not None:
                ctx.Emax = caller_emax
            for trap in caller_traps:
                ctx.traps[trap] = True
            expected_prec = ctx.prec
            expected_emin = ctx.Emin
            expected_emax = ctx.Emax
            expected_rounding = ctx.rounding
            expected_traps = dict(ctx.traps)

            tail = standard_normal_cdf("-2145.97")
            call_res = calculate_bsm_price(OptionType.CALL, "42", "40", "0.5", "0.10", "0.20")
            put_res = calculate_bsm_price(OptionType.PUT, "42", "40", "0.5", "0.10", "0.20")
            deep_res = calculate_bsm_price(OptionType.CALL, "150", "100", "0.0001", "0.05", "0.01")
            large_res = calculate_bsm_price(OptionType.CALL, "1e15", "1e15", "1", "0.05", "0.20")
            restored_deep = BsmPricingResult.model_validate_json(deep_res.model_dump_json())
            restored_large = BsmPricingResult.model_validate_json(large_res.model_dump_json())
            parity_res = validate_put_call_parity(
                call_res.theoretical_price,
                put_res.theoretical_price,
                "42",
                "40",
                "0.5",
                "0.10",
            )
            restored_parity = PutCallParityResult.model_validate_json(parity_res.model_dump_json())

            assert tail == ref_tail
            assert call_res == ref_call
            assert put_res == ref_put
            assert restored_deep == ref_deep
            assert restored_large == ref_large
            assert restored_parity == ref_parity
            assert ctx.prec == expected_prec
            assert ctx.Emin == expected_emin
            assert ctx.Emax == expected_emax
            assert ctx.rounding == expected_rounding
            assert dict(ctx.traps) == expected_traps

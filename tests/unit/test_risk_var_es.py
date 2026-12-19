"""Comprehensive unit & mathematical tests for Stage 8.4 VaR & Expected Shortfall Engine."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import (
    ROUND_DOWN,
    Context,
    Decimal,
    FloatOperation,
    localcontext,
)

import pytest
from pydantic import ValidationError

import core
import core.enums as enums_mod
import core.models as models_mod
import core.models.risk as risk_models_mod
import core.risk as risk_mod
from core.enums import (
    CalculationStatus,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    ExerciseStyle,
    HorizonDayCount,
    MultiPeriodReturnMode,
    OptionType,
    PositionDirection,
    ProbabilityMeasure,
    RiskEstimationFlag,
    RiskMeasure,
    RiskMethodology,
    SettlementType,
)
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    MissingRiskMarketDataError,
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
)
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions, CalculationWarning
from core.models.risk import (
    MAX_HISTORICAL_LOSS_OBSERVATIONS,
    MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS,
    EmpiricalVarEsResult,
    HistoricalPriceSeriesInput,
    HistoricalReturnSeriesInput,
    HistoricalVarConfig,
    LegMarketContext,
    ParametricVarConfig,
    RiskCalculationMetadata,
    RiskHorizon,
    RiskResultMetadata,
    VarEsResult,
)
from core.models.strategy import Strategy, StrategyLeg
from core.payoff import calculate_contract_expiry_payoff
from core.pricing import _norm_cdf_working, calculate_bsm_contract_price
from core.risk import (
    _cdf_interval_probs_working,
    _inv_norm_cdf_working,
    _norm_pdf_working,
    _solve_quadratic_gaussian_var_es,
    calculate_historical_var_es,
    calculate_parametric_delta_gamma_var_es,
    calculate_parametric_delta_normal_var_es,
    calculate_strategy_greeks,
    compute_empirical_var_es,
)

_CREATED_AT = datetime(2026, 6, 1, 9, 30, tzinfo=UTC)


def _d(val: str) -> Decimal:
    return Decimal(val)


def _make_contract(
    *,
    contract_id: str = "CALL-100",
    option_type: OptionType = OptionType.CALL,
    strike: str = "100",
    multiplier: str = "10",
    currency: str = "USD",
    expiration: date = date(2026, 9, 1),
) -> OptionContract:
    return OptionContract(
        contract_id=contract_id,
        underlying_asset_id="NIFTY",
        option_type=option_type,
        strike_price=Decimal(strike),
        expiration_date=expiration,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal(multiplier),
        currency=currency,
    )


def _make_position(
    *,
    position_id: str = "pos-1",
    contract: OptionContract | None = None,
    direction: PositionDirection = PositionDirection.LONG,
    quantity: str = "2",
    entry_premium: str = "5.00",
    transaction_cost: str = "1.25",
) -> OptionPosition:
    c = contract or _make_contract()
    return OptionPosition(
        position_id=position_id,
        contract=c,
        direction=direction,
        quantity=Decimal(quantity),
        entry_premium=Decimal(entry_premium),
        transaction_cost=Decimal(transaction_cost),
        currency=c.currency,
        created_at=_CREATED_AT,
    )


def _make_strategy(
    legs: tuple[StrategyLeg, ...],
    strategy_id: str = "strat-1",
) -> Strategy:
    return Strategy(
        strategy_id=strategy_id,
        name="Test Strategy",
        legs=legs,
        created_at=_CREATED_AT,
    )


class TestStage84ExportsAndBoundary:
    def test_internal_exports_present_and_top_level_core_deferred(self) -> None:
        expected_funcs = {
            "calculate_strategy_greeks",
            "compute_empirical_var_es",
            "calculate_historical_var_es",
            "calculate_parametric_delta_normal_var_es",
            "calculate_parametric_delta_gamma_var_es",
        }
        assert expected_funcs.issubset(set(risk_mod.__all__))

        expected_models = {
            "MAX_HISTORICAL_LOSS_OBSERVATIONS",
            "EmpiricalVarEsResult",
            "HistoricalPriceSeriesInput",
            "HistoricalReturnSeriesInput",
            "HistoricalVarConfig",
            "ParametricVarConfig",
            "VarEsResult",
        }
        assert expected_models.issubset(set(risk_models_mod.__all__))
        assert expected_models.issubset(set(models_mod.__all__))
        assert hasattr(enums_mod, "MultiPeriodReturnMode")
        assert hasattr(enums_mod.RiskEstimationFlag, "PARABOLA_EXTRAPOLATION_WARNING")

        # Top-level core.__init__.py exports remain deferred to Stage 8.6
        for fn_name in (
            "compute_empirical_var_es",
            "calculate_historical_var_es",
            "calculate_parametric_delta_normal_var_es",
            "calculate_parametric_delta_gamma_var_es",
        ):
            assert fn_name not in core.__all__


class TestEmpiricalVarEs:
    def test_worked_benchmark_fractional_acerbi_tasche(self) -> None:
        # Phase 8.1 benchmark: N=10, alpha=0.85 -> k*=9, VaR=18.00, ES=41/1.5
        losses = ["-12", "-8", "-5", "-2", "0", "3", "7", "11", "18", "32"]
        res = compute_empirical_var_es(
            losses=list(reversed(losses)),
            confidence_level=Decimal("0.85"),
            method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
        )
        assert res.quantile_method == EmpiricalQuantileMethod.EMPIRICAL_LOWER
        assert res.sample_size == 10
        assert res.tail_order_index == 9
        assert res.tail_effective_weight == Decimal("1.5")
        assert res.var_loss == Decimal("18")
        assert res.expected_shortfall_loss == Decimal("27.33333333333333333333333333")
        assert res.min_loss == Decimal("-12")
        assert res.max_loss == Decimal("32")
        assert res.expected_shortfall_loss >= res.var_loss

    def test_all_profit_losses_preserve_negative_values_without_zero_clamping(self) -> None:
        losses = [_d("-50"), _d("-40"), _d("-30"), _d("-20"), _d("-10")]
        res = compute_empirical_var_es(losses, Decimal("0.80"))
        assert res.var_loss == Decimal("-20")
        assert res.expected_shortfall_loss == Decimal("-10")
        assert res.max_loss == Decimal("-10")

    def test_ties_constant_and_single_observation(self) -> None:
        res_const = compute_empirical_var_es(["-0.00", "0", "0.00", "0"], "0.75")
        assert res_const.var_loss == Decimal("0")
        assert res_const.expected_shortfall_loss == Decimal("0")
        assert repr(res_const.var_loss) != "Decimal('-0')"

        res_single = compute_empirical_var_es(["42.5"], "0.95")
        assert res_single.tail_order_index == 1
        assert res_single.var_loss == Decimal("42.5")
        assert res_single.expected_shortfall_loss == Decimal("42.5")

        res_ties = compute_empirical_var_es(["1", "10", "10", "10", "10"], "0.50")
        assert res_ties.tail_order_index == 3
        assert res_ties.var_loss == Decimal("10")
        assert res_ties.expected_shortfall_loss == Decimal("10")

    def test_linear_type_7_exact_piecewise_linear_integral(self) -> None:
        # N=2, [0, 100]: q(p)=100p -> VaR(0.5)=50, ES(0.5)=75
        res_two = compute_empirical_var_es(
            ["0", "100"],
            "0.5",
            method=EmpiricalQuantileMethod.LINEAR_TYPE_7,
        )
        assert res_two.tail_order_index is None
        assert res_two.var_loss == Decimal("50")
        assert res_two.expected_shortfall_loss == Decimal("75")

        # N=5, [0, 10, 20, 40, 100], alpha=0.625 -> VaR=30, ES=21.875/0.375
        res_five = compute_empirical_var_es(
            ["0", "10", "20", "40", "100"],
            "0.625",
            method=EmpiricalQuantileMethod.LINEAR_TYPE_7,
        )
        assert res_five.var_loss == Decimal("30")
        assert res_five.expected_shortfall_loss == Decimal("58.33333333333333333333333333")

        res_one = compute_empirical_var_es(
            ["15"], "0.90", method=EmpiricalQuantileMethod.LINEAR_TYPE_7
        )
        assert res_one.var_loss == Decimal("15")
        assert res_one.expected_shortfall_loss == Decimal("15")

    def test_empirical_validation_and_resource_limits(self) -> None:
        with pytest.raises(RiskValidationError):
            compute_empirical_var_es([], "0.95")
        with pytest.raises(RiskValidationError):
            compute_empirical_var_es("123", "0.95")
        with pytest.raises(DomainValidationError):
            compute_empirical_var_es([1.5, 2.5], "0.95")  # type: ignore[list-item]
        with pytest.raises(RiskValidationError):
            compute_empirical_var_es(["1", "2"], Decimal("1.0"))
        with pytest.raises(RiskValidationError):
            compute_empirical_var_es(["1", "2"], Decimal("0.0"))
        with pytest.raises(RiskValidationError):
            compute_empirical_var_es(["1", "2"], "0.95", method="INVALID")  # type: ignore[arg-type]
        with pytest.raises(RiskResourceLimitError):
            compute_empirical_var_es(
                [Decimal("1")] * (MAX_HISTORICAL_LOSS_OBSERVATIONS + 1),
                "0.95",
            )


class TestPureDecimalInverseNormalAndQuadraticDistribution:
    @pytest.mark.parametrize(
        "prob",
        [
            Decimal("1e-100"),
            Decimal("1e-50"),
            Decimal("0.000001"),
            Decimal("0.01"),
            Decimal("0.075"),
            Decimal("0.25"),
            Decimal("0.5"),
            Decimal("0.75"),
            Decimal("0.95"),
            Decimal("0.99"),
            Decimal("0.999999"),
            Decimal("0.999999999999"),
            Decimal("0." + "9" * 30),
        ],
    )
    def test_inverse_normal_cdf_accuracy_and_symmetry(self, prob: Decimal) -> None:
        z = _inv_norm_cdf_working(prob)
        with localcontext(Context(prec=60, Emin=-999_999, Emax=999_999)):
            q_tail = prob if prob <= Decimal("0.5") else Decimal("1") - prob
            abs_z = z.copy_abs()
            cdf_tail = _norm_cdf_working(-abs_z)
            rel_err = (cdf_tail - q_tail).copy_abs() / q_tail
            assert rel_err < Decimal("1e-40")

    def test_exact_chi_square_q1_zero_q2_plus_one_to_25_digits(self) -> None:
        alpha = Decimal("0.95")
        var_w, es_w, tail_zs, z_star = _solve_quadratic_gaussian_var_es(
            q0=Decimal("0"),
            q1=Decimal("0"),
            q2=Decimal("1"),
            alpha=alpha,
        )
        assert z_star == Decimal("0")
        assert len(tail_zs) == 2
        with localcontext(Context(prec=60, Emin=-999_999, Emax=999_999)):
            z_half = _inv_norm_cdf_working((Decimal("1") + alpha) / Decimal("2"))
            phi_z = _norm_pdf_working(z_half)
            expected_var = z_half * z_half
            expected_es = Decimal("1") + (Decimal("2") * z_half * phi_z) / (Decimal("1") - alpha)
            assert (var_w - expected_var).copy_abs() < Decimal("1e-25")
            assert (es_w - expected_es).copy_abs() < Decimal("1e-25")

    def test_exact_concave_chi_square_q1_zero_q2_minus_one_to_25_digits(self) -> None:
        alpha = Decimal("0.95")
        var_w, es_w, tail_zs, z_star = _solve_quadratic_gaussian_var_es(
            q0=Decimal("0"),
            q1=Decimal("0"),
            q2=Decimal("-1"),
            alpha=alpha,
        )
        assert z_star == Decimal("0")
        assert len(tail_zs) == 2
        with localcontext(Context(prec=60, Emin=-999_999, Emax=999_999)):
            r_half = _inv_norm_cdf_working(Decimal("1") - alpha / Decimal("2"))
            phi_r = _norm_pdf_working(r_half)
            expected_var = -(r_half * r_half)
            expected_es = Decimal("-1") + (Decimal("2") * r_half * phi_r) / (Decimal("1") - alpha)
            assert (var_w - expected_var).copy_abs() < Decimal("1e-25")
            assert (es_w - expected_es).copy_abs() < Decimal("1e-25")
            assert es_w > var_w

    def test_asymmetric_convex_and_concave_roots_exact_probability_check(self) -> None:
        alpha = Decimal("0.95")
        with localcontext(Context(prec=60, Emin=-999_999, Emax=999_999)):
            # Asymmetric Case B: L(Z) = 5 + 12*Z + 3*Z^2 (q2 > 0)
            var_b, es_b, zs_b, _ = _solve_quadratic_gaussian_var_es(
                q0=_d("5"), q1=_d("12"), q2=_d("3"), alpha=alpha
            )
            assert len(zs_b) == 2
            p_in_b, p_out_b = _cdf_interval_probs_working(zs_b[0], zs_b[1])
            assert (p_in_b - alpha).copy_abs() < Decimal("1e-35")
            assert (p_out_b - _d("0.05")).copy_abs() < Decimal("1e-35")
            for z_pt in zs_b:
                l_pt = _d("5") + _d("12") * z_pt + _d("3") * z_pt * z_pt
                assert (l_pt - var_b).copy_abs() < Decimal("1e-35")
            assert es_b > var_b

            # Asymmetric Case C: L(Z) = 5 - 12*Z - 3*Z^2 (q2 < 0)
            var_c, es_c, zs_c, _ = _solve_quadratic_gaussian_var_es(
                q0=_d("5"), q1=_d("-12"), q2=_d("-3"), alpha=alpha
            )
            assert len(zs_c) == 2
            p_in_c, _ = _cdf_interval_probs_working(zs_c[0], zs_c[1])
            assert (p_in_c - _d("0.05")).copy_abs() < Decimal("1e-35")
            for z_pt in zs_c:
                l_pt = _d("5") - _d("12") * z_pt - _d("3") * z_pt * z_pt
                assert (l_pt - var_c).copy_abs() < Decimal("1e-35")
            assert es_c > var_c

    def test_near_linear_vertex_retains_quadratic_curvature(self) -> None:
        alpha = Decimal("0.95")
        var_w, es_w, tail_zs, z_star = _solve_quadratic_gaussian_var_es(
            q0=Decimal("0"),
            q1=Decimal("100"),
            q2=Decimal("0.5"),
            alpha=alpha,
        )
        assert z_star == Decimal("-100")
        assert len(tail_zs) == 1
        with localcontext(Context(prec=60, Emin=-999_999, Emax=999_999)):
            z95 = _inv_norm_cdf_working(alpha)
            phi95 = _norm_pdf_working(z95)
            expected_var = Decimal("100") * z95 + Decimal("0.5") * z95 * z95
            expected_es = Decimal("100") * (phi95 / Decimal("0.05")) + Decimal("0.5") * (
                Decimal("1") + z95 * phi95 / Decimal("0.05")
            )
            assert (var_w - expected_var).copy_abs() < Decimal("1e-25")
            assert (es_w - expected_es).copy_abs() < Decimal("1e-25")


class TestParametricDeltaNormalAndDeltaGamma:
    def test_worked_stage81_long_call_exact_28_digit_benchmark(self) -> None:
        pos = _make_position(
            position_id="c-worked",
            contract=_make_contract(contract_id="c-worked", strike="100", multiplier="10"),
            direction=PositionDirection.LONG,
            quantity="2",
            entry_premium="999",
            transaction_cost="500",
        )
        ctx = LegMarketContext(
            contract_id="c-worked",
            time_to_expiration=_d("0.25"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        horizon = RiskHorizon(
            value=_d("1"),
            day_count=HorizonDayCount.TRADING_252,
            calendar_days=_d("1"),
            include_theta_carry=True,
        )
        cfg = ParametricVarConfig(
            confidence_level=_d("0.95"),
            horizon=horizon,
            underlying_volatility=_d("0.20"),
            underlying_drift=_d("0"),
            calculated_at=_CREATED_AT,
        )

        dn = calculate_parametric_delta_normal_var_es(
            pos, spot_price="100", leg_contexts=ctx, config=cfg
        )
        assert dn.methodology == RiskMethodology.PARAMETRIC_DELTA_NORMAL
        assert dn.probability_measure == ProbabilityMeasure.PHYSICAL
        assert dn.baseline_theoretical_value == Decimal("92.29994259205730739146211240")
        assert (dn.var_loss - Decimal("24.17600952762067463831165797")).copy_abs() < Decimal(
            "1e-23"
        )
        assert (
            dn.expected_shortfall_loss - Decimal("30.17189091222075591394490728")
        ).copy_abs() < Decimal("1e-23")
        assert dn.metadata.status == CalculationStatus.SUCCESS
        assert (
            RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO
            in dn.metadata.calculation.estimation_flags
        )
        assert dn.baseline_greeks is not None

        dg = calculate_parametric_delta_gamma_var_es(
            pos, spot_price="100", leg_contexts=ctx, config=cfg
        )
        assert dg.methodology == RiskMethodology.PARAMETRIC_DELTA_GAMMA
        assert dg.baseline_theoretical_value == Decimal("92.29994259205730739146211240")
        assert (dg.var_loss - Decimal("22.48878105491384666287682952")).copy_abs() < Decimal(
            "1e-23"
        )
        assert (
            dg.expected_shortfall_loss - Decimal("27.43241927596756703130071898")
        ).copy_abs() < Decimal("1e-23")
        assert dg.expected_shortfall_loss >= dg.var_loss
        assert dg.var_loss < dn.var_loss
        assert dg.expected_shortfall_loss < dn.expected_shortfall_loss

    def test_position_vs_single_leg_strategy_parity_and_nonzero_drift(self) -> None:
        contract = _make_contract()
        pos = _make_position(contract=contract, quantity="3")
        strat = _make_strategy(
            (StrategyLeg.from_position(pos),),
            strategy_id=pos.position_id,
        )
        ctx = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("0.50"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg = ParametricVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(value=_d("2"), day_count=HorizonDayCount.TRADING_252),
            underlying_volatility=_d("0.22"),
            underlying_drift=_d("0.12"),
            calculated_at=_CREATED_AT,
        )
        pos_dn = calculate_parametric_delta_normal_var_es(
            pos, spot_price="100", leg_contexts=ctx, config=cfg
        )
        strat_dn = calculate_parametric_delta_normal_var_es(
            strat, spot_price="100", leg_contexts=(ctx,), config=cfg
        )
        assert pos_dn.var_loss == strat_dn.var_loss
        assert pos_dn.expected_shortfall_loss == strat_dn.expected_shortfall_loss
        assert (
            RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO
            not in pos_dn.metadata.calculation.estimation_flags
        )

    def test_short_gamma_straddle_and_non_positive_spot_extrapolation_warning(self) -> None:
        call_c = _make_contract(contract_id="STRAD-C", option_type=OptionType.CALL, strike="100")
        put_c = _make_contract(contract_id="STRAD-P", option_type=OptionType.PUT, strike="100")
        c_greeks = calculate_strategy_greeks(
            _make_strategy(
                (
                    StrategyLeg(
                        contract=call_c,
                        direction=PositionDirection.SHORT,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("5"),
                    ),
                )
            ),
            spot_price="100",
            leg_contexts=[
                LegMarketContext(
                    contract_id="STRAD-C",
                    time_to_expiration=_d("0.25"),
                    risk_free_rate=_d("0"),
                    volatility=_d("0.20"),
                )
            ],
        )
        p_greeks = calculate_strategy_greeks(
            _make_strategy(
                (
                    StrategyLeg(
                        contract=put_c,
                        direction=PositionDirection.SHORT,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("5"),
                    ),
                )
            ),
            spot_price="100",
            leg_contexts=[
                LegMarketContext(
                    contract_id="STRAD-P",
                    time_to_expiration=_d("0.25"),
                    risk_free_rate=_d("0"),
                    volatility=_d("0.20"),
                )
            ],
        )
        q_put = c_greeks.net_delta.copy_abs()
        q_call = p_greeks.net_delta.copy_abs()
        strat = _make_strategy(
            (
                StrategyLeg(
                    contract=call_c,
                    direction=PositionDirection.SHORT,
                    quantity=q_call,
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=put_c,
                    direction=PositionDirection.SHORT,
                    quantity=q_put,
                    entry_premium=Decimal("5"),
                ),
            ),
            strategy_id="short-straddle",
        )
        ctxs = {
            "STRAD-C": LegMarketContext(
                contract_id="STRAD-C",
                time_to_expiration=_d("0.25"),
                risk_free_rate=_d("0"),
                volatility=_d("0.20"),
            ),
            "STRAD-P": LegMarketContext(
                contract_id="STRAD-P",
                time_to_expiration=_d("0.25"),
                risk_free_rate=_d("0"),
                volatility=_d("0.20"),
            ),
        }
        cfg = ParametricVarConfig(
            confidence_level=_d("0.99"),
            horizon=RiskHorizon(
                value=_d("5"),
                day_count=HorizonDayCount.TRADING_252,
                calendar_days=_d("7"),
                include_theta_carry=True,
            ),
            underlying_volatility=_d("0.25"),
            underlying_drift=_d("0"),
            calculated_at=_CREATED_AT,
        )

        dn = calculate_parametric_delta_normal_var_es(
            strat, spot_price="100", leg_contexts=ctxs, config=cfg
        )
        dg = calculate_parametric_delta_gamma_var_es(
            strat, spot_price="100", leg_contexts=ctxs, config=cfg
        )
        assert dg.var_loss > dn.var_loss
        assert dg.expected_shortfall_loss > dg.var_loss
        assert (
            RiskEstimationFlag.PARABOLA_EXTRAPOLATION_WARNING
            in dg.metadata.calculation.estimation_flags
        )
        assert dg.metadata.status == CalculationStatus.WARNING

        # Extreme volatility induces S(z_tail) <= 0 even when |Z*| >= 5
        itm_pos = _make_position(contract=_make_contract(strike="90"), quantity="1")
        ctx_itm = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("1.0"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg_extreme = ParametricVarConfig(
            confidence_level=_d("0.99"),
            horizon=RiskHorizon(value=_d("30"), day_count=HorizonDayCount.TRADING_252),
            underlying_volatility=_d("2.0"),
            underlying_drift=_d("0"),
            calculated_at=_CREATED_AT,
        )
        dg_extreme = calculate_parametric_delta_gamma_var_es(
            itm_pos, spot_price="100", leg_contexts=ctx_itm, config=cfg_extreme
        )
        assert (
            RiskEstimationFlag.PARABOLA_EXTRAPOLATION_WARNING
            in dg_extreme.metadata.calculation.estimation_flags
        )

    def test_exact_zero_delta_synthetic_forward_cancel_emits_warning(self) -> None:
        call_a = _make_contract(contract_id="C-LONG", option_type=OptionType.CALL, strike="100")
        call_b = _make_contract(contract_id="C-SHORT", option_type=OptionType.CALL, strike="100")
        strat = _make_strategy(
            (
                StrategyLeg(
                    contract=call_a,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=call_b,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            strategy_id="flat-book",
        )
        ctxs = [
            LegMarketContext(
                contract_id="C-LONG",
                time_to_expiration=_d("0.25"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.20"),
            ),
            LegMarketContext(
                contract_id="C-SHORT",
                time_to_expiration=_d("0.25"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.20"),
            ),
        ]
        cfg = ParametricVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
            underlying_volatility=_d("0.20"),
            underlying_drift=_d("0.08"),
            calculated_at=_CREATED_AT,
        )
        dn = calculate_parametric_delta_normal_var_es(
            strat, spot_price="100", leg_contexts=ctxs, config=cfg
        )
        dg = calculate_parametric_delta_gamma_var_es(
            strat, spot_price="100", leg_contexts=ctxs, config=cfg
        )
        assert dn.var_loss == Decimal("0")
        assert dn.expected_shortfall_loss == Decimal("0")
        assert dn.metadata.status == CalculationStatus.WARNING
        assert (
            RiskEstimationFlag.ZERO_DELTA_GAMMA_WARNING in dn.metadata.calculation.estimation_flags
        )
        assert dg.var_loss == Decimal("0")
        assert dg.expected_shortfall_loss == Decimal("0")
        assert dg.metadata.status == CalculationStatus.WARNING
        assert (
            RiskEstimationFlag.ZERO_DELTA_GAMMA_WARNING in dg.metadata.calculation.estimation_flags
        )

    def test_parametric_rejects_horizon_equal_or_past_expiration(self) -> None:
        pos = _make_position()
        ctx_t25 = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("0.25"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg_equal = ParametricVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(value=_d("63"), day_count=HorizonDayCount.TRADING_252),
            underlying_volatility=_d("0.20"),
            underlying_drift=_d("0"),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_parametric_delta_normal_var_es(
                pos, spot_price="100", leg_contexts=ctx_t25, config=cfg_equal
            )
        with pytest.raises(RiskConsistencyError):
            calculate_parametric_delta_gamma_var_es(
                pos, spot_price="100", leg_contexts=ctx_t25, config=cfg_equal
            )

        cfg_cal_equal = ParametricVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(
                value=_d("73"), day_count=HorizonDayCount.ACT_365, include_theta_carry=True
            ),
            underlying_volatility=_d("0.20"),
            underlying_drift=_d("0"),
        )
        ctx_t20 = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("0.20"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_parametric_delta_gamma_var_es(
                pos, spot_price="100", leg_contexts=ctx_t20, config=cfg_cal_equal
            )

    def test_delta_gamma_no_silent_fallback_when_solver_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pos = _make_position()
        ctx = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("0.25"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg = ParametricVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
            underlying_volatility=_d("0.20"),
            underlying_drift=_d("0"),
        )

        def _broken_solver(
            **_kwargs: object,
        ) -> tuple[Decimal, Decimal, tuple[Decimal, ...], Decimal | None]:
            raise RiskCalculationError("Injected radial solver failure.")

        monkeypatch.setattr(risk_mod, "_solve_quadratic_gaussian_var_es", _broken_solver)
        with pytest.raises(RiskCalculationError, match="Injected radial solver failure"):
            calculate_parametric_delta_gamma_var_es(
                pos, spot_price="100", leg_contexts=ctx, config=cfg
            )


class TestHistoricalSimulationVarEs:
    def test_historical_price_ratios_vs_manual_full_revaluation_and_scaling(self) -> None:
        prices = tuple(
            Decimal(p)
            for p in (
                "100",
                "102",
                "98",
                "95",
                "101",
                "104",
                "99",
                "96",
                "94",
                "100",
                "103",
                "105",
                "97",
                "92",
                "98",
                "101",
                "99",
                "93",
                "96",
                "102",
                "100",
            )
        )
        price_input = HistoricalPriceSeriesInput(prices=prices, equally_spaced_confirmed=True)
        pos1 = _make_position(quantity="1", entry_premium="12", transaction_cost="3")
        pos5 = _make_position(quantity="5", entry_premium="88", transaction_cost="19")
        ctx = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("0.25"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg = HistoricalVarConfig(
            confidence_level=_d("0.90"),
            horizon=RiskHorizon(
                value=_d("1"), day_count=HorizonDayCount.ACT_365, include_theta_carry=True
            ),
            calculated_at=_CREATED_AT,
        )

        res1 = calculate_historical_var_es(
            pos1,
            spot_price="100",
            leg_contexts=ctx,
            historical_prices_or_returns=price_input,
            config=cfg,
        )
        res5 = calculate_historical_var_es(
            pos5,
            spot_price="100",
            leg_contexts=ctx,
            historical_prices_or_returns=price_input,
            config=cfg,
        )

        assert res1.methodology == RiskMethodology.HISTORICAL_SIMULATION
        assert res1.sample_size == 20
        assert res1.metadata.status == CalculationStatus.WARNING
        assert (
            RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS
            in res1.metadata.calculation.estimation_flags
        )
        assert (res5.var_loss - Decimal("5") * res1.var_loss).copy_abs() < Decimal("1e-24")
        assert (
            res5.expected_shortfall_loss - Decimal("5") * res1.expected_shortfall_loss
        ).copy_abs() < Decimal("1e-24")

        t_rem = Decimal("0.25") - Decimal("1") / Decimal("365")
        v0 = (
            Decimal("10")
            * calculate_bsm_contract_price(
                pos1.contract, "100", "0.25", "0.05", "0.20"
            ).theoretical_price
        )
        v_next = (
            Decimal("10")
            * calculate_bsm_contract_price(
                pos1.contract,
                Decimal("100") * (Decimal("102") / Decimal("100")),
                t_rem,
                "0.05",
                "0.20",
            ).theoretical_price
        )
        assert res1.historical_losses is not None
        assert (res1.historical_losses[0] - (v0 - v_next)).copy_abs() < Decimal("1e-24")

    def test_multi_period_non_overlapping_vs_rolling_and_type7_historical(self) -> None:
        rets = HistoricalReturnSeriesInput(
            log_returns=tuple(
                _d(x) for x in ("-0.02", "0.01", "-0.03", "0.02", "-0.01", "0.03", "-0.04")
            )
        )
        pos = _make_position(direction=PositionDirection.SHORT, quantity="1")
        ctx = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("0.50"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg_disjoint = HistoricalVarConfig(
            confidence_level=_d("0.80"),
            horizon=RiskHorizon(value=_d("3"), day_count=HorizonDayCount.TRADING_252),
            bar_horizon_steps=3,
            return_mode=MultiPeriodReturnMode.NON_OVERLAPPING,
            min_return_observations=2,
            calculated_at=_CREATED_AT,
        )
        cfg_rolling = HistoricalVarConfig(
            confidence_level=_d("0.80"),
            horizon=RiskHorizon(value=_d("3"), day_count=HorizonDayCount.TRADING_252),
            bar_horizon_steps=3,
            return_mode=MultiPeriodReturnMode.ROLLING_OVERLAPPING,
            quantile_method=EmpiricalQuantileMethod.LINEAR_TYPE_7,
            min_return_observations=2,
            calculated_at=_CREATED_AT,
        )

        res_dis = calculate_historical_var_es(
            pos,
            spot_price="100",
            leg_contexts=ctx,
            historical_prices_or_returns=rets,
            config=cfg_disjoint,
        )
        res_rol = calculate_historical_var_es(
            pos,
            spot_price="100",
            leg_contexts=ctx,
            historical_prices_or_returns=rets,
            config=cfg_rolling,
        )
        assert res_dis.sample_size == 2
        assert (
            RiskEstimationFlag.OVERLAPPING_HORIZON_RETURNS
            not in res_dis.metadata.calculation.estimation_flags
        )
        assert res_rol.sample_size == 5
        assert res_rol.quantile_method == EmpiricalQuantileMethod.LINEAR_TYPE_7
        assert (
            RiskEstimationFlag.OVERLAPPING_HORIZON_RETURNS
            in res_rol.metadata.calculation.estimation_flags
        )
        assert any(
            w.warning_code == "OVERLAPPING_HORIZON_RETURNS_AUTOCORRELATED"
            for w in res_rol.metadata.warnings
        )

    def test_calendar_spread_mixed_expiry_boundary_and_past_expiry_rejection(self) -> None:
        prices = tuple(Decimal("100") + Decimal(i % 7 - 3) for i in range(101))
        price_in = HistoricalPriceSeriesInput(prices=prices, equally_spaced_confirmed=True)
        near_c = _make_contract(contract_id="NEAR-C", strike="100", expiration=date(2026, 9, 1))
        far_c = _make_contract(contract_id="FAR-C", strike="100", expiration=date(2026, 12, 1))
        strat = _make_strategy(
            (
                StrategyLeg(
                    contract=near_c,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("3"),
                ),
                StrategyLeg(
                    contract=far_c,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("6"),
                ),
            ),
            strategy_id="calendar-spread",
        )
        ctxs = {
            "NEAR-C": LegMarketContext(
                contract_id="NEAR-C",
                time_to_expiration=_d("0.20"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.20"),
            ),
            "FAR-C": LegMarketContext(
                contract_id="FAR-C",
                time_to_expiration=_d("0.50"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.22"),
            ),
        }
        cfg_exact = HistoricalVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(
                value=_d("73"), day_count=HorizonDayCount.ACT_365, include_theta_carry=True
            ),
            calculated_at=_CREATED_AT,
        )
        res = calculate_historical_var_es(
            strat,
            spot_price="100",
            leg_contexts=ctxs,
            historical_prices_or_returns=price_in,
            config=cfg_exact,
        )
        assert (
            RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in res.metadata.calculation.estimation_flags
        )
        assert (
            RiskEstimationFlag.NON_UNIFORM_EXPIRATION in res.metadata.calculation.estimation_flags
        )
        assert res.metadata.status == CalculationStatus.SUCCESS

        # Verify first loss mixes Phase 2 settlement (near leg) and BSM at T_rem=0.30 (far leg)
        s_shock = Decimal("100") * (prices[1] / prices[0])
        v0_near = (
            Decimal("-10")
            * calculate_bsm_contract_price(near_c, "100", "0.20", "0.05", "0.20").theoretical_price
        )
        v0_far = (
            Decimal("10")
            * calculate_bsm_contract_price(far_c, "100", "0.50", "0.05", "0.22").theoretical_price
        )
        v1_near = calculate_contract_expiry_payoff(
            near_c, s_shock, Decimal("1"), PositionDirection.SHORT
        )
        v1_far = (
            Decimal("10")
            * calculate_bsm_contract_price(far_c, s_shock, "0.30", "0.05", "0.22").theoretical_price
        )
        assert res.historical_losses is not None
        assert (
            res.historical_losses[0] - ((v0_near + v0_far) - (v1_near + v1_far))
        ).copy_abs() < Decimal("1e-24")

        cfg_past = HistoricalVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(
                value=_d("74"), day_count=HorizonDayCount.ACT_365, include_theta_carry=True
            ),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_historical_var_es(
                strat,
                spot_price="100",
                leg_contexts=ctxs,
                historical_prices_or_returns=price_in,
                config=cfg_past,
            )

    def test_stale_context_handling_and_high_digit_historical_series(self) -> None:
        # Include 980-digit price late in series (regression test for A1-M02 & A1-M01)
        high_prec_price = Decimal("100." + "1" * 977)
        prices = tuple([Decimal("100") + Decimal(i % 5) for i in range(69)] + [high_prec_price])
        price_in = HistoricalPriceSeriesInput(prices=prices, equally_spaced_confirmed=True)
        pos = _make_position()
        stale_ctx = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("0.25"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
            data_quality=DataQualityStatus.STALE,
        )
        cfg = HistoricalVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
        )
        with pytest.raises(QuoteConsistencyError):
            calculate_historical_var_es(
                pos,
                spot_price="100",
                leg_contexts=stale_ctx,
                historical_prices_or_returns=price_in,
                config=cfg,
            )
        res_stale = calculate_historical_var_es(
            pos,
            spot_price="100",
            leg_contexts=stale_ctx,
            historical_prices_or_returns=price_in,
            config=cfg,
            allow_stale_contexts=True,
        )
        assert res_stale.metadata.data_quality == DataQualityStatus.STALE
        assert (
            RiskEstimationFlag.STALE_INPUT_ALLOWED
            in res_stale.metadata.calculation.estimation_flags
        )


class TestContextIsolationLimitsAndModelInvariants:
    def test_caller_dirty_decimal_context_preserved_and_isolated(self) -> None:
        pos = _make_position()
        ctx = LegMarketContext(
            contract_id="CALL-100",
            time_to_expiration=_d("0.25"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg = ParametricVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(
                value=_d("1"),
                day_count=HorizonDayCount.TRADING_252,
                calendar_days=_d("1"),
                include_theta_carry=True,
            ),
            underlying_volatility=_d("0.20"),
            underlying_drift=_d("0"),
            calculated_at=_CREATED_AT,
        )
        dirty = Context(prec=4, rounding=ROUND_DOWN, Emin=-2, Emax=2, traps=[FloatOperation])
        with localcontext(dirty) as active:
            res = calculate_parametric_delta_gamma_var_es(
                pos, spot_price="100", leg_contexts=ctx, config=cfg
            )
            assert active.prec == 4
            assert active.rounding == ROUND_DOWN
            assert active.traps[FloatOperation] is True
            assert (res.var_loss - Decimal("22.48878105491384666287682952")).copy_abs() < Decimal(
                "1e-23"
            )

    def test_significand_limit_and_extreme_exponent_bounds(self) -> None:
        oversized = Decimal("1." + "2" * MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS)
        with pytest.raises(RiskResourceLimitError):
            compute_empirical_var_es([oversized, Decimal("2")], "0.95")

        with pytest.raises(ValidationError):
            HistoricalPriceSeriesInput(
                prices=(Decimal("100"), Decimal("101")), equally_spaced_confirmed=False
            )

        with pytest.raises(RiskCalculationError):
            compute_empirical_var_es([Decimal("1e1000000"), Decimal("2e1000000")], "0.95")

    def test_model_invariants_and_tamper_guards(self) -> None:
        with pytest.raises(ValidationError):
            EmpiricalVarEsResult(
                quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                confidence_level=_d("0.95"),
                sample_size=20,
                tail_order_index=19,
                tail_effective_weight=_d("1"),
                var_loss=_d("50"),
                expected_shortfall_loss=_d("49"),
                min_loss=_d("0"),
                max_loss=_d("60"),
            )

        horizon = RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252)
        meta = RiskResultMetadata(
            result_id="tamper-1",
            currency="USD",
            status=CalculationStatus.SUCCESS,
            calculation=RiskCalculationMetadata(
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
                confidence_level=_d("0.95"),
                horizon=horizon,
                quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                sample_size=2,
                calculated_at=_CREATED_AT,
                assumptions=CalculationAssumptions(model_name="TEST"),
            ),
        )
        with pytest.raises(ValidationError):
            VarEsResult(
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                currency="USD",
                confidence_level=_d("0.95"),
                horizon=horizon,
                horizon_years_vol=horizon.volatility_years,
                horizon_years_calendar=horizon.calendar_years,
                spot_price=_d("100"),
                baseline_theoretical_value=_d("10"),
                var_loss=_d("5"),
                expected_shortfall_loss=_d("4"),
                quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                sample_size=2,
                tail_effective_weight=_d("0.1"),
                historical_losses=(Decimal("4"), Decimal("5")),
                metadata=meta,
            )

        c1 = _make_contract(contract_id="LEG-1")
        c2 = _make_contract(contract_id="LEG-2", strike="105")
        strat = _make_strategy(
            (
                StrategyLeg(
                    contract=c1,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=c2,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("3"),
                ),
            )
        )
        with pytest.raises(MissingRiskMarketDataError):
            calculate_parametric_delta_normal_var_es(
                strat,
                spot_price="100",
                leg_contexts=LegMarketContext(
                    contract_id="LEG-1",
                    time_to_expiration=_d("0.25"),
                    risk_free_rate=_d("0.05"),
                    volatility=_d("0.20"),
                ),
                config=ParametricVarConfig(
                    confidence_level=_d("0.95"),
                    horizon=horizon,
                    underlying_volatility=_d("0.20"),
                    underlying_drift=_d("0"),
                ),
            )
        assert isinstance(CurrencyMismatchError("x"), Exception)
        assert isinstance(CalculationWarning(warning_code="W", message="M"), CalculationWarning)

    def test_audit1_extended_branches_synthetic_forward_low_alpha_and_invalid_args(self) -> None:
        # 1. Zero-Gamma non-zero Delta synthetic forward in Delta-Gamma == Delta-Normal identically
        call_c = _make_contract(contract_id="SYN-C", option_type=OptionType.CALL, strike="100")
        put_c = _make_contract(contract_id="SYN-P", option_type=OptionType.PUT, strike="100")
        synth_fwd = _make_strategy(
            (
                StrategyLeg(
                    contract=call_c,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=put_c,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            strategy_id="synth-fwd",
        )
        ctxs = {
            "SYN-C": LegMarketContext(
                contract_id="SYN-C",
                time_to_expiration=_d("0.25"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.20"),
            ),
            "SYN-P": LegMarketContext(
                contract_id="SYN-P",
                time_to_expiration=_d("0.25"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.20"),
            ),
        }
        cfg_fwd = ParametricVarConfig(
            confidence_level=_d("0.95"),
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
            underlying_volatility=_d("0.20"),
            underlying_drift=_d("0"),
            calculated_at=_CREATED_AT,
        )
        dn_fwd = calculate_parametric_delta_normal_var_es(
            synth_fwd, spot_price="100", leg_contexts=ctxs, config=cfg_fwd
        )
        dg_fwd = calculate_parametric_delta_gamma_var_es(
            synth_fwd, spot_price="100", leg_contexts=ctxs, config=cfg_fwd
        )
        assert (dg_fwd.var_loss - dn_fwd.var_loss).copy_abs() < Decimal("1e-26")
        assert (
            dg_fwd.expected_shortfall_loss - dn_fwd.expected_shortfall_loss
        ).copy_abs() < Decimal("1e-26")

        # 2. Quadratic solver branches: negative q1 near-linear |Z*| > 50, low alpha=0.25, z_hi <= 0
        var_nl, es_nl, zs_nl, z_star_nl = _solve_quadratic_gaussian_var_es(
            q0=_d("0"), q1=_d("-100"), q2=_d("-0.5"), alpha=_d("0.95")
        )
        assert z_star_nl == Decimal("-100")
        assert len(zs_nl) == 1
        assert es_nl > var_nl

        var_low, es_low, zs_low, _ = _solve_quadratic_gaussian_var_es(
            q0=_d("0"), q1=_d("10"), q2=_d("-1"), alpha=_d("0.25")
        )
        assert len(zs_low) == 2
        assert es_low > var_low

        p_in_neg, p_out_neg = _cdf_interval_probs_working(_d("-3"), _d("-1"))
        assert p_in_neg > Decimal("0")
        assert (p_in_neg + p_out_neg - Decimal("1")).copy_abs() < Decimal("1e-40")

        # 3. Multi-period HistoricalPriceSeriesInput & insufficient window rejection
        short_prices = HistoricalPriceSeriesInput(
            prices=tuple(Decimal("100") + Decimal(i) for i in range(5)),
            equally_spaced_confirmed=True,
        )
        pos = _make_position(quantity="1")
        ctx_pos = ctxs["SYN-C"].model_copy(update={"contract_id": "CALL-100"})
        cfg_multi_price = HistoricalVarConfig(
            confidence_level=_d("0.80"),
            horizon=RiskHorizon(value=_d("2"), day_count=HorizonDayCount.TRADING_252),
            bar_horizon_steps=2,
            return_mode=MultiPeriodReturnMode.NON_OVERLAPPING,
            min_return_observations=2,
            calculated_at=_CREATED_AT,
        )
        res_mp = calculate_historical_var_es(
            pos,
            spot_price="100",
            leg_contexts=ctx_pos,
            historical_prices_or_returns=short_prices,
            config=cfg_multi_price,
        )
        assert res_mp.sample_size == 2

        cfg_too_few = cfg_multi_price.model_copy(update={"min_return_observations": 10})
        with pytest.raises(RiskValidationError):
            calculate_historical_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx_pos,
                historical_prices_or_returns=short_prices,
                config=cfg_too_few,
            )

        # 4. Runtime argument validation checks
        with pytest.raises(RiskValidationError):
            calculate_historical_var_es(
                "bad-target",  # type: ignore[arg-type]
                spot_price="100",
                leg_contexts=ctx_pos,
                historical_prices_or_returns=short_prices,
                config=cfg_multi_price,
            )
        with pytest.raises(RiskValidationError):
            calculate_historical_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx_pos,
                historical_prices_or_returns="bad-series",  # type: ignore[arg-type]
                config=cfg_multi_price,
            )
        with pytest.raises(RiskValidationError):
            calculate_historical_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx_pos,
                historical_prices_or_returns=short_prices,
                config="bad-config",  # type: ignore[arg-type]
            )
        with pytest.raises(RiskValidationError):
            calculate_parametric_delta_normal_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx_pos,
                config="bad-config",  # type: ignore[arg-type]
            )

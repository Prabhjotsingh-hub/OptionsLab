"""Comprehensive mathematical, financial & adversarial tests for Stage 8.5 Monte Carlo."""

from __future__ import annotations

import ast
import random
from datetime import UTC, date, datetime
from decimal import (
    ROUND_DOWN,
    Context,
    Decimal,
    FloatOperation,
    localcontext,
)
from pathlib import Path

import pytest
from pydantic import ValidationError

import core
import core.models as models_mod
import core.models.risk as risk_models_mod
import core.risk as risk_mod
from core.enums import (
    CalculationStatus,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    ExerciseStyle,
    HorizonDayCount,
    OptionType,
    PositionDirection,
    ProbabilityMeasure,
    RiskEstimationFlag,
    RiskMeasure,
    RiskMethodology,
    SettlementType,
)
from core.exceptions import (
    DomainValidationError,
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
    UnsupportedContractError,
)
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions
from core.models.risk import (
    MAX_MC_COMPUTE_OPS,
    MAX_MC_EXPIRY_PATHS,
    MAX_MC_HORIZON_PATHS,
    MAX_MC_TIME_STEPS,
    LegMarketContext,
    MonteCarloConfig,
    MonteCarloRiskResult,
    MonteCarloValuationResult,
    RiskCalculationMetadata,
    RiskHorizon,
    RiskResultMetadata,
)
from core.models.strategy import Strategy, StrategyLeg
from core.payoff import calculate_contract_expiry_payoff
from core.pricing import _norm_cdf_working, calculate_bsm_contract_price, calculate_discount_factor
from core.risk import (
    _exp_working,
    _generate_dyadic_uniforms,
    _inv_norm_cdf_mc,
    _inv_norm_cdf_working,
    _scaled_two_pass_mean_std_se,
    calculate_monte_carlo_price,
    calculate_monte_carlo_var_es,
    compute_empirical_var_es,
)

_CREATED_AT = datetime(2026, 6, 1, 9, 30, tzinfo=UTC)


def _d(val: str) -> Decimal:
    return Decimal(val)


def _make_contract(
    *,
    contract_id: str = "MC-CALL-100",
    option_type: OptionType = OptionType.CALL,
    strike: str = "100",
    multiplier: str = "10",
    currency: str = "USD",
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
    expiration: date = date(2026, 9, 1),
) -> OptionContract:
    return OptionContract(
        contract_id=contract_id,
        underlying_asset_id="NIFTY",
        option_type=option_type,
        strike_price=Decimal(strike),
        expiration_date=expiration,
        exercise_style=exercise_style,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal(multiplier),
        currency=currency,
    )


def _make_position(
    *,
    position_id: str = "mc-pos-1",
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
    strategy_id: str = "mc-strat-1",
) -> Strategy:
    return Strategy(
        strategy_id=strategy_id,
        name="MC Test Strategy",
        legs=legs,
        created_at=_CREATED_AT,
    )


class TestStage85ExportsAndStaticPurity:
    def test_internal_exports_present_and_top_level_core_deferred(self) -> None:
        assert "calculate_monte_carlo_price" in risk_mod.__all__
        assert "calculate_monte_carlo_var_es" in risk_mod.__all__
        for name in (
            "MAX_MC_COMPUTE_OPS",
            "MAX_MC_CONFIDENCE_LEVELS",
            "MAX_MC_EXPIRY_PATHS",
            "MAX_MC_HORIZON_PATHS",
            "MAX_MC_TIME_STEPS",
            "MonteCarloConfig",
            "MonteCarloRiskResult",
            "MonteCarloValuationResult",
        ):
            assert name in risk_models_mod.__all__
            assert name in models_mod.__all__

        # Stage 8.5 engine functions and models remain deferred from core.__init__.py until 8.6
        for deferred in (
            "calculate_monte_carlo_price",
            "calculate_monte_carlo_var_es",
            "MonteCarloConfig",
            "MonteCarloRiskResult",
            "MonteCarloValuationResult",
        ):
            assert deferred not in core.__all__
            assert not hasattr(core, deferred)

    def test_core_risk_has_no_float_random_random_or_prohibited_imports(self) -> None:
        root = Path(__file__).resolve().parents[2]
        for rel in ("core/risk.py", "core/models/risk.py"):
            source = (root / rel).read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in {
                            "numpy",
                            "scipy",
                            "pandas",
                            "market_data",
                        }
                elif isinstance(node, ast.ImportFrom):
                    mod_root = (node.module or "").split(".")[0]
                    assert mod_root not in {"numpy", "scipy", "pandas", "market_data"}
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        assert node.func.id != "float"
                    elif isinstance(node.func, ast.Attribute):
                        # Never call rng.random()
                        assert not (
                            node.func.attr == "random"
                            and not (
                                isinstance(node.func.value, ast.Name)
                                and node.func.value.id == "random"
                            )
                        )


class TestZeroFloatPrngAndInverseNormal:
    def test_dyadic_uniforms_open_interval_determinism_and_no_random_random(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _forbidden_random(_self: object) -> float:
            raise AssertionError("random.Random.random() must never be called.")

        monkeypatch.setattr(random.Random, "random", _forbidden_random)

        u_a = _generate_dyadic_uniforms(seed=42, count=20)
        u_b = _generate_dyadic_uniforms(seed=42, count=20)
        u_diff = _generate_dyadic_uniforms(seed=99, count=20)
        assert u_a == u_b
        assert u_a != u_diff

        # Match independent bit extraction formula (2*b + 1) / 2^65
        rng = random.Random(42)
        two_pow_65 = Decimal(1 << 65)
        with localcontext(Context(prec=58, Emin=-999_999, Emax=999_999)):
            for u_val in u_a:
                assert isinstance(u_val, Decimal)
                assert Decimal("0") < u_val < Decimal("1")
                expected = Decimal((rng.getrandbits(64) << 1) + 1) / two_pow_65
                assert u_val == expected

        assert _generate_dyadic_uniforms(seed=1, count=0) == ()
        with pytest.raises(RiskValidationError):
            _generate_dyadic_uniforms(seed=1, count=-1)

    @pytest.mark.parametrize(
        "prob",
        [
            Decimal("1e-100"),
            Decimal("1e-30"),
            Decimal("0.075"),
            Decimal("0.25"),
            Decimal("0.5"),
            Decimal("0.75"),
            Decimal("0.95"),
            Decimal("0.999999999999"),
        ],
    )
    def test_mc_inverse_normal_accuracy_and_symmetry(self, prob: Decimal) -> None:
        with localcontext(Context(prec=120, Emin=-999_999, Emax=999_999)):
            z_mc = _inv_norm_cdf_mc(prob)
            z_sym = _inv_norm_cdf_mc(Decimal("1") - prob)
            assert (z_mc + z_sym).copy_abs() < Decimal("1e-34")
            z_ref = _inv_norm_cdf_working(prob)
            assert (z_mc - z_ref).copy_abs() <= Decimal("1e-35") * max(
                Decimal("1"), z_ref.copy_abs()
            )
            q_tail = prob if prob <= Decimal("0.5") else Decimal("1") - prob
            err_cdf = (_norm_cdf_working(-z_mc.copy_abs()) - q_tail).copy_abs() / q_tail
            assert err_cdf < Decimal("1e-33")

    def test_inverse_normal_endpoint_and_antithetic_single_icdf_evaluation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for bad in (Decimal("0"), Decimal("-0.1"), Decimal("1"), Decimal("1.1")):
            with pytest.raises(RiskCalculationError):
                _inv_norm_cdf_mc(bad)

        icdf_calls = 0
        orig_icdf = risk_mod._inv_norm_cdf_mc

        def _counting_icdf(prob: Decimal) -> Decimal:
            nonlocal icdf_calls
            icdf_calls += 1
            return orig_icdf(prob)

        monkeypatch.setattr(risk_mod, "_inv_norm_cdf_mc", _counting_icdf)
        contract = _make_contract()
        cfg = MonteCarloConfig(
            num_paths=200,
            seed=7,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            antithetic=True,
            calculated_at=_CREATED_AT,
        )
        res = calculate_monte_carlo_price(
            contract,
            spot_price="100",
            time_to_expiration="0.25",
            risk_free_rate="0.05",
            volatility="0.20",
            config=cfg,
        )
        assert icdf_calls == 100
        assert res.independent_sample_units == 100
        assert res.effective_paths == 200


class TestMonteCarloDiagnosticValuation:
    @pytest.mark.parametrize(
        ("option_type", "spot", "strike", "t_exp", "rate", "vol", "seed"),
        [
            (OptionType.CALL, "100", "100", "0.25", "0.05", "0.20", 42),
            (OptionType.CALL, "120", "100", "0.50", "0.04", "0.25", 101),
            (OptionType.CALL, "90", "110", "0.75", "0.06", "0.30", 202),
            (OptionType.PUT, "100", "100", "0.25", "0.05", "0.20", 303),
            (OptionType.PUT, "85", "100", "0.50", "0.04", "0.25", 404),
            (OptionType.PUT, "115", "100", "1.00", "0.03", "0.18", 505),
        ],
    )
    def test_10k_antithetic_prices_agree_with_analytical_bsm_within_3_se(
        self,
        option_type: OptionType,
        spot: str,
        strike: str,
        t_exp: str,
        rate: str,
        vol: str,
        seed: int,
    ) -> None:
        contract = _make_contract(option_type=option_type, strike=strike)
        cfg = MonteCarloConfig(
            num_paths=10_000,
            seed=seed,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            antithetic=True,
            calculated_at=_CREATED_AT,
        )
        res = calculate_monte_carlo_price(
            contract,
            spot_price=spot,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
            volatility=vol,
            config=cfg,
        )
        assert res.probability_measure == ProbabilityMeasure.RISK_NEUTRAL
        assert res.standard_error > Decimal("0")
        assert res.z_score_vs_bsm is not None
        assert res.abs_diff_vs_bsm <= Decimal("3") * res.standard_error
        assert res.z_score_vs_bsm <= Decimal("3")
        assert res.ci_95_lower <= res.estimated_price <= res.ci_95_upper

    def test_put_call_parity_with_common_random_numbers_and_variance_reduction(self) -> None:
        call_c = _make_contract(contract_id="PCP-C", option_type=OptionType.CALL, strike="100")
        put_c = _make_contract(contract_id="PCP-P", option_type=OptionType.PUT, strike="100")
        cfg_anti = MonteCarloConfig(
            num_paths=2_000,
            seed=12345,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            antithetic=True,
            calculated_at=_CREATED_AT,
        )
        cfg_plain = MonteCarloConfig(
            num_paths=2_000,
            seed=12345,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            antithetic=False,
            calculated_at=_CREATED_AT,
        )

        c_res = calculate_monte_carlo_price(
            call_c,
            spot_price="100",
            time_to_expiration="0.5",
            risk_free_rate="0.05",
            volatility="0.20",
            config=cfg_anti,
        )
        p_res = calculate_monte_carlo_price(
            put_c,
            spot_price="100",
            time_to_expiration="0.5",
            risk_free_rate="0.05",
            volatility="0.20",
            config=cfg_anti,
        )
        c_plain = calculate_monte_carlo_price(
            call_c,
            spot_price="100",
            time_to_expiration="0.5",
            risk_free_rate="0.05",
            volatility="0.20",
            config=cfg_plain,
        )

        # Put-call parity with common random numbers matches discounted forward residual
        df = calculate_discount_factor("0.05", "0.5")
        parity_rhs = Decimal("100") - Decimal("100") * df
        parity_diff = ((c_res.estimated_price - p_res.estimated_price) - parity_rhs).copy_abs()
        assert parity_diff <= c_res.standard_error + p_res.standard_error

        # Antithetic sampling strictly reduces estimator SE on monotone European payoff vs plain MC
        assert c_res.standard_error < c_plain.standard_error

        # Non-antithetic supports odd path count without altering requested paths
        cfg_odd = MonteCarloConfig(
            num_paths=101,
            seed=11,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            antithetic=False,
            calculated_at=_CREATED_AT,
        )
        odd_res = calculate_monte_carlo_price(
            call_c,
            spot_price="100",
            time_to_expiration="0.25",
            risk_free_rate="0.05",
            volatility="0.20",
            config=cfg_odd,
        )
        assert odd_res.requested_paths == 101
        assert odd_res.effective_paths == 101
        assert odd_res.independent_sample_units == 101

    def test_zero_volatility_exact_expiry_and_rejection_guards(self) -> None:
        contract = _make_contract(strike="100")
        cfg = MonteCarloConfig(
            num_paths=200,
            seed=5,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            calculated_at=_CREATED_AT,
        )
        # Zero vol -> exact discounted forward intrinsic
        res_zv = calculate_monte_carlo_price(
            contract,
            spot_price="100",
            time_to_expiration="0.5",
            risk_free_rate="0.06",
            volatility="0",
            config=cfg,
        )
        assert res_zv.standard_error == Decimal("0")
        assert res_zv.z_score_vs_bsm is None
        assert res_zv.estimated_price == res_zv.bsm_analytical_price

        # Zero horizon -> exact immediate intrinsic
        res_t0 = calculate_monte_carlo_price(
            contract,
            spot_price="107",
            time_to_expiration="0",
            risk_free_rate="0.06",
            volatility="0.20",
            config=cfg,
        )
        assert res_t0.estimated_price == Decimal("7")
        assert res_t0.standard_error == Decimal("0")
        assert RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in res_t0.estimation_flags

        # Measure and drift separation guards
        cfg_phys = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            annualized_drift=_d("0.10"),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_monte_carlo_price(
                contract,
                spot_price="100",
                time_to_expiration="0.25",
                risk_free_rate="0.05",
                volatility="0.20",
                config=cfg_phys,
            )

        cfg_mismatch = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            annualized_drift=_d("0.10"),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_monte_carlo_price(
                contract,
                spot_price="100",
                time_to_expiration="0.25",
                risk_free_rate="0.05",
                volatility="0.20",
                config=cfg_mismatch,
            )

        american = _make_contract(exercise_style=ExerciseStyle.AMERICAN)
        with pytest.raises(UnsupportedContractError):
            calculate_monte_carlo_price(
                american,
                spot_price="100",
                time_to_expiration="0.25",
                risk_free_rate="0.05",
                volatility="0.20",
                config=cfg,
            )


class TestMonteCarloRiskAndMultiExpiry:
    def test_physical_measure_reproducibility_homogeneity_and_sunk_cost_isolation(self) -> None:
        pos1 = _make_position(quantity="1", entry_premium="2.00", transaction_cost="0.50")
        pos3 = _make_position(quantity="3", entry_premium="99.00", transaction_cost="50.00")
        ctx = LegMarketContext(
            contract_id="MC-CALL-100",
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
        cfg = MonteCarloConfig(
            num_paths=400,
            seed=42,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            antithetic=True,
            annualized_drift=_d("0.10"),
            underlying_volatility=_d("0.20"),
            horizon=horizon,
            calculated_at=_CREATED_AT,
        )

        res1_a = calculate_monte_carlo_var_es(
            pos1,
            spot_price="100",
            leg_contexts=ctx,
            mc_config=cfg,
            confidence_levels=("0.95", "0.99"),
        )
        res1_b = calculate_monte_carlo_var_es(
            pos1,
            spot_price="100",
            leg_contexts=ctx,
            mc_config=cfg,
            confidence_levels=("0.99", "0.95"),  # auto-sorted ascending
        )
        res3 = calculate_monte_carlo_var_es(
            pos3,
            spot_price="100",
            leg_contexts=ctx,
            mc_config=cfg,
            confidence_levels=("0.95", "0.99"),
        )

        assert res1_a == res1_b
        assert res1_a.probability_measure == ProbabilityMeasure.PHYSICAL
        assert res1_a.confidence_levels == (Decimal("0.95"), Decimal("0.99"))
        assert res1_a.metadata.status == CalculationStatus.WARNING
        assert (
            RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS
            in res1_a.metadata.calculation.estimation_flags
        )
        for item in res1_a.var_es_results:
            assert item.expected_shortfall_loss >= item.var_loss
        assert res1_a.var_es_results[1].var_loss >= res1_a.var_es_results[0].var_loss

        # Positive homogeneity & sunk entry premium / fee invariance
        for r1, r3 in zip(res1_a.var_es_results, res3.var_es_results, strict=True):
            assert (r3.var_loss - Decimal("3") * r1.var_loss).copy_abs() < Decimal("1e-23")
            assert (
                r3.expected_shortfall_loss - Decimal("3") * r1.expected_shortfall_loss
            ).copy_abs() < Decimal("1e-23")
        assert (res3.mean_mtm_pnl - Decimal("3") * res1_a.mean_mtm_pnl).copy_abs() < Decimal(
            "1e-23"
        )

    def test_zero_vol_deterministic_risk_and_short_leg_flip(self) -> None:
        pos_long = _make_position(direction=PositionDirection.LONG, quantity="1")
        pos_short = _make_position(direction=PositionDirection.SHORT, quantity="1")
        ctx = LegMarketContext(
            contract_id="MC-CALL-100",
            time_to_expiration=_d("0.50"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            annualized_drift=_d("0.12"),
            underlying_volatility=_d("0"),
            horizon=RiskHorizon(
                value=_d("10"), day_count=HorizonDayCount.ACT_365, include_theta_carry=True
            ),
            calculated_at=_CREATED_AT,
        )
        r_long = calculate_monte_carlo_var_es(
            pos_long, spot_price="100", leg_contexts=ctx, mc_config=cfg, confidence_levels=("0.95",)
        )
        r_short = calculate_monte_carlo_var_es(
            pos_short,
            spot_price="100",
            leg_contexts=ctx,
            mc_config=cfg,
            confidence_levels=("0.95",),
        )
        assert r_long.pnl_std_dev == Decimal("0")
        assert r_long.standard_error_mean == Decimal("0")
        assert (r_long.mean_mtm_pnl + r_short.mean_mtm_pnl).copy_abs() < Decimal("1e-25")
        assert (
            r_long.var_es_results[0].var_loss + r_short.var_es_results[0].var_loss
        ).copy_abs() < Decimal("1e-25")

    def test_multi_expiry_calendar_and_diagonal_exact_event_stepping_and_compounding(self) -> None:
        # Construct 4-leg multi-expiry book spanning T=0, T=0.05 (2 legs), T=0.15, T=0.20, T=0.40
        # Requested horizon: 73 ACT/365 calendar days = 0.20 yr
        c0 = _make_contract(contract_id="EXP-NOW", strike="95", expiration=date(2026, 6, 1))
        c1a = _make_contract(contract_id="EXP-005A", strike="100", expiration=date(2026, 6, 19))
        c1b = _make_contract(
            contract_id="EXP-005B",
            option_type=OptionType.PUT,
            strike="102",
            expiration=date(2026, 6, 19),
        )
        c2 = _make_contract(contract_id="EXP-020", strike="105", expiration=date(2026, 8, 13))
        c3 = _make_contract(contract_id="EXP-040", strike="100", expiration=date(2026, 10, 25))

        strat = _make_strategy(
            (
                StrategyLeg(
                    contract=c0,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=c1a,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("4"),
                ),
                StrategyLeg(
                    contract=c1b,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("3"),
                ),
                StrategyLeg(
                    contract=c2,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("2"),
                ),
                StrategyLeg(
                    contract=c3,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("6"),
                ),
            ),
            strategy_id="diagonal-multi-expiry",
        )
        ctxs = {
            "EXP-NOW": LegMarketContext(
                contract_id="EXP-NOW",
                time_to_expiration=_d("0"),
                risk_free_rate=_d("0.04"),
                volatility=_d("0.20"),
            ),
            "EXP-005A": LegMarketContext(
                contract_id="EXP-005A",
                time_to_expiration=_d("0.05"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.22"),
            ),
            "EXP-005B": LegMarketContext(
                contract_id="EXP-005B",
                time_to_expiration=_d("0.05"),
                risk_free_rate=_d("0.06"),
                volatility=_d("0.21"),
            ),
            "EXP-020": LegMarketContext(
                contract_id="EXP-020",
                time_to_expiration=_d("0.20"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.19"),
            ),
            "EXP-040": LegMarketContext(
                contract_id="EXP-040",
                time_to_expiration=_d("0.40"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.25"),
            ),
        }
        horizon = RiskHorizon(
            value=_d("73"), day_count=HorizonDayCount.ACT_365, include_theta_carry=True
        )
        cfg = MonteCarloConfig(
            num_paths=120,
            seed=77,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            antithetic=True,
            annualized_drift=_d("0.08"),
            underlying_volatility=_d("0.20"),
            horizon=horizon,
            calculated_at=_CREATED_AT,
        )

        res = calculate_monte_carlo_var_es(
            strat,
            spot_price="100",
            leg_contexts=ctxs,
            mc_config=cfg,
            confidence_levels=("0.90", "0.95"),
        )
        assert res.has_multi_expiry_events is True
        assert res.event_times_calendar_years == (Decimal("0.05"), Decimal("0.2"))
        assert res.settled_leg_count == 4
        assert res.active_horizon_leg_count == 1
        assert (
            RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in res.metadata.calculation.estimation_flags
        )
        assert (
            RiskEstimationFlag.NON_UNIFORM_EXPIRATION in res.metadata.calculation.estimation_flags
        )

        # Independent step-by-step path replay verification over all 60 antithetic pairs
        with localcontext(Context(prec=58, Emin=-999_999, Emax=999_999)):
            v0 = Decimal("0")
            for leg in strat.legs:
                l_ctx = ctxs[leg.contract.contract_id]
                if l_ctx.time_to_expiration == Decimal("0"):
                    v0 += calculate_contract_expiry_payoff(
                        leg.contract, _d("100"), leg.quantity, leg.direction
                    )
                else:
                    sign = (
                        Decimal("1") if leg.direction == PositionDirection.LONG else Decimal("-1")
                    )
                    v0 += (
                        sign
                        * leg.quantity
                        * leg.contract.multiplier
                        * calculate_bsm_contract_price(
                            leg.contract,
                            "100",
                            l_ctx.time_to_expiration,
                            l_ctx.risk_free_rate,
                            l_ctx.volatility,
                        ).theoretical_price
                    )

            uniforms = _generate_dyadic_uniforms(77, 120)  # 60 pairs * 2 events
            drift_05 = (_d("0.08") - _d("0.5") * _d("0.04")) * _d("0.05")
            diff_05 = _d("0.20") * _d("0.05").sqrt()
            drift_15 = (_d("0.08") - _d("0.5") * _d("0.04")) * _d("0.15")
            diff_15 = _d("0.20") * _d("0.15").sqrt()

            c0_carry = _exp_working(_d("0.04") * _d("0.20"))
            c1a_carry = _exp_working(_d("0.05") * _d("0.15"))
            c1b_carry = _exp_working(_d("0.06") * _d("0.15"))
            v_c0_h = c0_carry * calculate_contract_expiry_payoff(
                c0, _d("100"), Decimal("1"), PositionDirection.LONG
            )

            ref_losses: list[Decimal] = []
            for m in range(60):
                z1 = _inv_norm_cdf_mc(uniforms[2 * m])
                z2 = _inv_norm_cdf_mc(uniforms[2 * m + 1])
                for sgn in (Decimal("1"), Decimal("-1")):
                    s_005 = _d("100") * _exp_working(drift_05 + sgn * diff_05 * z1)
                    v_005 = c1a_carry * calculate_contract_expiry_payoff(
                        c1a, s_005, Decimal("1"), PositionDirection.SHORT
                    ) + c1b_carry * calculate_contract_expiry_payoff(
                        c1b, s_005, Decimal("2"), PositionDirection.LONG
                    )
                    s_020 = s_005 * _exp_working(drift_15 + sgn * diff_15 * z2)
                    v_020_exp = calculate_contract_expiry_payoff(
                        c2, s_020, Decimal("1"), PositionDirection.SHORT
                    )
                    v_020_bsm = (
                        Decimal("20")
                        * calculate_bsm_contract_price(
                            c3, s_020, _d("0.20"), _d("0.05"), _d("0.25")
                        ).theoretical_price
                    )
                    ref_losses.append(v0 - (v_c0_h + v_005 + v_020_exp + v_020_bsm))

            for alpha, item in zip(res.confidence_levels, res.var_es_results, strict=True):
                ref_emp = compute_empirical_var_es(ref_losses, alpha)
                assert (item.var_loss - ref_emp.var_loss).copy_abs() < Decimal("1e-23")
                assert (
                    item.expected_shortfall_loss - ref_emp.expected_shortfall_loss
                ).copy_abs() < Decimal("1e-23")

    def test_instantaneous_horizon_past_expiry_and_resource_caps(self) -> None:
        pos = _make_position(quantity="1")
        ctx = LegMarketContext(
            contract_id="MC-CALL-100",
            time_to_expiration=_d("0.01"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg_inst = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            annualized_drift=_d("0.05"),
            underlying_volatility=_d("0.20"),
            horizon=RiskHorizon(
                value=_d("5"), day_count=HorizonDayCount.TRADING_252, include_theta_carry=False
            ),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_monte_carlo_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx,
                mc_config=cfg_inst,
                confidence_levels=("0.95",),
            )

        # Enforce MAX_MC_HORIZON_PATHS before allocating simulation
        ctx_long = ctx.model_copy(update={"time_to_expiration": _d("1.0")})
        cfg_over_horizon = MonteCarloConfig(
            num_paths=MAX_MC_HORIZON_PATHS + 1,
            seed=1,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            antithetic=False,
            annualized_drift=_d("0.05"),
            underlying_volatility=_d("0.20"),
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
        )
        with pytest.raises(RiskResourceLimitError):
            calculate_monte_carlo_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx_long,
                mc_config=cfg_over_horizon,
                confidence_levels=("0.95",),
            )

        # Enforce max_time_steps and MAX_MC_COMPUTE_OPS
        c_near = _make_contract(contract_id="N1", expiration=date(2026, 7, 1))
        c_far = _make_contract(contract_id="F1", expiration=date(2026, 11, 1))
        cal_strat = _make_strategy(
            (
                StrategyLeg(
                    contract=c_near,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("3"),
                ),
                StrategyLeg(
                    contract=c_far,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("6"),
                ),
            )
        )
        cfg_steps = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            annualized_drift=_d("0.05"),
            underlying_volatility=_d("0.20"),
            max_time_steps=1,
            horizon=RiskHorizon(
                value=_d("73"), day_count=HorizonDayCount.ACT_365, include_theta_carry=True
            ),
        )
        with pytest.raises(RiskResourceLimitError):
            calculate_monte_carlo_var_es(
                cal_strat,
                spot_price="100",
                leg_contexts={
                    "N1": ctx.model_copy(
                        update={"contract_id": "N1", "time_to_expiration": _d("0.10")}
                    ),
                    "F1": ctx.model_copy(
                        update={"contract_id": "F1", "time_to_expiration": _d("0.40")}
                    ),
                },
                mc_config=cfg_steps,
                confidence_levels=("0.95",),
            )

        assert MAX_MC_COMPUTE_OPS == 2_000_000
        assert MAX_MC_TIME_STEPS == 1_000
        assert MAX_MC_EXPIRY_PATHS == 50_000


class TestStabilityContextIsolationAndModelInvariants:
    def test_scaled_two_pass_variance_and_dirty_caller_context(self) -> None:
        # Huge level offset 1e40 + small +/- 1 spread stays positive & exact without cancellation
        with localcontext(Context(prec=60, Emin=-999_999, Emax=999_999)):
            vals = [
                _d("1e40") + _d("-1"),
                _d("1e40") + _d("1"),
                _d("1e40") + _d("-1"),
                _d("1e40") + _d("1"),
            ]
        mean_v, std_v, se_v = _scaled_two_pass_mean_std_se(vals)
        assert mean_v == _d("1e40")
        assert std_v > Decimal("1")
        assert se_v > Decimal("0")

        contract = _make_contract()
        cfg = MonteCarloConfig(
            num_paths=120,
            seed=9,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            calculated_at=_CREATED_AT,
        )
        dirty = Context(prec=4, rounding=ROUND_DOWN, Emin=-2, Emax=2, traps=[FloatOperation])
        with localcontext(dirty) as active:
            res = calculate_monte_carlo_price(
                contract,
                spot_price="100",
                time_to_expiration="0.25",
                risk_free_rate="0.05",
                volatility="0.20",
                config=cfg,
            )
            assert active.prec == 4
            assert active.rounding == ROUND_DOWN
            assert active.traps[FloatOperation] is True
            assert res.effective_paths == 120

    def test_model_and_risk_tamper_guards(self) -> None:
        # Bool seed / odd antithetic / missing physical drift rejected
        with pytest.raises(ValidationError):
            MonteCarloConfig(
                num_paths=100, seed=True, probability_measure=ProbabilityMeasure.RISK_NEUTRAL
            )
        with pytest.raises(ValidationError):
            MonteCarloConfig(
                num_paths=101,
                seed=1,
                probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
                antithetic=True,
            )
        with pytest.raises(ValidationError):
            MonteCarloConfig(num_paths=100, seed=1, probability_measure=ProbabilityMeasure.PHYSICAL)

        # Stale rejection & explicit opt-in
        pos = _make_position()
        stale_ctx = LegMarketContext(
            contract_id="MC-CALL-100",
            time_to_expiration=_d("0.25"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
            data_quality=DataQualityStatus.STALE,
        )
        cfg_ok = MonteCarloConfig(
            num_paths=100,
            seed=5,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            annualized_drift=_d("0.05"),
            underlying_volatility=_d("0.20"),
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
            calculated_at=_CREATED_AT,
        )
        with pytest.raises(QuoteConsistencyError):
            calculate_monte_carlo_var_es(
                pos,
                spot_price="100",
                leg_contexts=stale_ctx,
                mc_config=cfg_ok,
                confidence_levels=("0.95",),
            )
        res_stale = calculate_monte_carlo_var_es(
            pos,
            spot_price="100",
            leg_contexts=stale_ctx,
            mc_config=cfg_ok,
            confidence_levels=("0.95",),
            allow_stale_contexts=True,
        )
        assert res_stale.metadata.data_quality == DataQualityStatus.STALE
        assert (
            RiskEstimationFlag.STALE_INPUT_ALLOWED
            in res_stale.metadata.calculation.estimation_flags
        )

        # Valuation & Risk result tamper invariants
        with pytest.raises(ValidationError):
            MonteCarloValuationResult(
                contract_id="C1",
                option_type=OptionType.CALL,
                currency="USD",
                spot_price=_d("100"),
                strike_price=_d("100"),
                time_to_expiration=_d("0.25"),
                risk_free_rate=_d("0.05"),
                volatility=_d("0.20"),
                seed=1,
                requested_paths=100,
                effective_paths=100,
                antithetic=True,
                independent_sample_units=99,  # mismatch
                estimated_price=_d("5"),
                standard_error=_d("0.1"),
                ci_95_lower=_d("4.8"),
                ci_95_upper=_d("5.2"),
                bsm_analytical_price=_d("5"),
                abs_diff_vs_bsm=_d("0"),
                z_score_vs_bsm=_d("0"),
                calculated_at=_CREATED_AT,
                assumptions=CalculationAssumptions(model_name="TEST"),
            )

        with pytest.raises(ValidationError):
            MonteCarloRiskResult(
                strategy_id="s1",
                underlying_asset_id="NIFTY",
                currency="USD",
                spot_price=_d("100"),
                baseline_theoretical_value=_d("10"),
                annualized_drift=_d("0.05"),
                underlying_volatility=_d("0.20"),
                horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
                horizon_years_vol=_d("1") / _d("252"),
                horizon_years_calendar=_d("0"),
                seed=1,
                requested_paths=100,
                effective_paths=100,
                antithetic=True,
                independent_sample_units=50,
                quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                confidence_levels=(_d("0.95"),),
                var_es_results=(),  # mismatch length
                mean_mtm_pnl=_d("0"),
                pnl_std_dev=_d("1"),
                standard_error_mean=_d("0.1"),
                has_multi_expiry_events=False,
                event_times_calendar_years=(),
                settled_leg_count=0,
                active_horizon_leg_count=1,
                metadata=RiskResultMetadata(
                    result_id="r1",
                    currency="USD",
                    status=CalculationStatus.SUCCESS,
                    calculation=RiskCalculationMetadata(
                        methodology=RiskMethodology.MONTE_CARLO,
                        risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
                        probability_measure=ProbabilityMeasure.PHYSICAL,
                        confidence_level=_d("0.95"),
                        horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
                        quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                        sample_size=100,
                        seed=1,
                        calculated_at=_CREATED_AT,
                        assumptions=CalculationAssumptions(model_name="TEST"),
                    ),
                ),
            )
        assert issubclass(DomainValidationError, Exception)

        # Reject ambiguous horizon or mismatched underlying volatility in diagnostic MC price
        contract = _make_contract()
        cfg_with_horizon = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_monte_carlo_price(
                contract,
                spot_price="100",
                time_to_expiration="0.25",
                risk_free_rate="0.05",
                volatility="0.20",
                config=cfg_with_horizon,
            )

        cfg_wrong_vol = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            underlying_volatility=_d("0.30"),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_monte_carlo_price(
                contract,
                spot_price="100",
                time_to_expiration="0.25",
                risk_free_rate="0.05",
                volatility="0.20",
                config=cfg_wrong_vol,
            )

        # Reject RISK_NEUTRAL or missing horizon/vol in physical VaR/ES engine
        pos = _make_position()
        ctx_valid = LegMarketContext(
            contract_id="MC-CALL-100",
            time_to_expiration=_d("0.25"),
            risk_free_rate=_d("0.05"),
            volatility=_d("0.20"),
        )
        cfg_rn = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
        )
        with pytest.raises(RiskConsistencyError):
            calculate_monte_carlo_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx_valid,
                mc_config=cfg_rn,
                confidence_levels=("0.95",),
            )
        cfg_no_vol = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            annualized_drift=_d("0.05"),
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_monte_carlo_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx_valid,
                mc_config=cfg_no_vol,
                confidence_levels=("0.95",),
            )
        cfg_no_horizon = MonteCarloConfig(
            num_paths=100,
            seed=1,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            annualized_drift=_d("0.05"),
            underlying_volatility=_d("0.20"),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_monte_carlo_var_es(
                pos,
                spot_price="100",
                leg_contexts=ctx_valid,
                mc_config=cfg_no_horizon,
                confidence_levels=("0.95",),
            )

        # Exercise non-antithetic physical VaR with LINEAR_TYPE_7
        cfg_non_anti = MonteCarloConfig(
            num_paths=101,
            seed=12,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            antithetic=False,
            annualized_drift=_d("0.05"),
            underlying_volatility=_d("0.20"),
            horizon=RiskHorizon(value=_d("1"), day_count=HorizonDayCount.TRADING_252),
            quantile_method=EmpiricalQuantileMethod.LINEAR_TYPE_7,
            calculated_at=_CREATED_AT,
        )
        res_na = calculate_monte_carlo_var_es(
            pos,
            spot_price="100",
            leg_contexts=ctx_valid,
            mc_config=cfg_non_anti,
            confidence_levels=("0.95",),
        )
        assert res_na.effective_paths == 101
        assert res_na.independent_sample_units == 101
        assert res_na.quantile_method == EmpiricalQuantileMethod.LINEAR_TYPE_7

"""Comprehensive tests for Stage 8.2 risk models, enums, exceptions, and strategy Greeks."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import ROUND_FLOOR, Decimal, getcontext, localcontext, setcontext
from typing import Any

import pytest
from pydantic import ValidationError

import core
import core.models as core_models
import core.risk as risk_mod
from core.enums import (
    CalculationStatus,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    ExerciseStyle,
    GreekExposureType,
    HorizonDayCount,
    OptionType,
    PositionDirection,
    ProbabilityMeasure,
    RiskEstimationFlag,
    RiskMeasure,
    RiskMethodology,
    ScenarioFactor,
    SettlementType,
)
from core.exceptions import (
    CurrencyMismatchError,
    DomainError,
    DomainValidationError,
    MissingRiskMarketDataError,
    OptionsLabError,
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskError,
    RiskResourceLimitError,
    RiskValidationError,
    StrategyConsistencyError,
    UnsupportedContractError,
    UnsupportedRiskMethodologyError,
)
from core.greeks import calculate_bsm_contract_greeks, calculate_position_greeks
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions, CalculationWarning
from core.models.risk import (
    MAX_MONTE_CARLO_SAMPLE_SIZE,
    MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS,
    MAX_STRATEGY_RISK_LEGS,
    LegGreeksContribution,
    LegMarketContext,
    RiskCalculationMetadata,
    RiskHorizon,
    RiskResultMetadata,
    StrategyGreeksSummary,
)
from core.models.strategy import Strategy, StrategyLeg
from core.pricing import calculate_discount_factor
from core.risk import calculate_strategy_greeks

TS_UTC = datetime(2026, 4, 1, 14, 0, 0, tzinfo=UTC)
EXP_JUNE = date(2026, 7, 1)
EXP_SEPT = date(2026, 9, 18)


def _make_contract(
    contract_id: str,
    *,
    option_type: OptionType = OptionType.CALL,
    strike: Decimal = Decimal("100.00"),
    expiration_date: date = EXP_JUNE,
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
    multiplier: Decimal = Decimal("100"),
    currency: str = "USD",
    underlying: str = "UNDER-1",
) -> OptionContract:
    return OptionContract(
        contract_id=contract_id,
        underlying_asset_id=underlying,
        option_type=option_type,
        strike_price=strike,
        expiration_date=expiration_date,
        exercise_style=exercise_style,
        settlement_type=SettlementType.PHYSICAL,
        multiplier=multiplier,
        currency=currency,
    )


def _make_assumptions() -> CalculationAssumptions:
    return CalculationAssumptions(
        model_name="BSM_EUROPEAN_NO_DIVIDEND",
        day_count_convention="ACT/365",
        compounding_convention="CONTINUOUS",
        volatility_convention="DECIMAL_ANNUALIZED",
    )


def _ctx(
    contract_id: str,
    t: str = "0.25",
    r: str = "0.05",
    vol: str = "0.20",
    *,
    data_quality: DataQualityStatus = DataQualityStatus.VALID,
    source: str | None = None,
) -> LegMarketContext:
    return LegMarketContext(
        contract_id=contract_id,
        time_to_expiration=Decimal(t),
        risk_free_rate=Decimal(r),
        volatility=Decimal(vol),
        data_quality=data_quality,
        source=source,
    )


class TestEnumsAndExceptionsHierarchy:
    """Verify Stage 8.2 enums, exception inheritance, and clean package exports."""

    def test_enums_and_exports(self) -> None:
        assert set(RiskMeasure) == {
            RiskMeasure.VALUE_AT_RISK,
            RiskMeasure.EXPECTED_SHORTFALL,
            RiskMeasure.STRESS_LOSS,
            RiskMeasure.GREEK_EXPOSURE,
        }
        assert set(RiskMethodology) == {
            RiskMethodology.ANALYTICAL_GREEKS,
            RiskMethodology.HISTORICAL_SIMULATION,
            RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            RiskMethodology.PARAMETRIC_DELTA_GAMMA,
            RiskMethodology.MONTE_CARLO,
            RiskMethodology.SCENARIO_REVALUATION,
        }
        assert set(HorizonDayCount) == {HorizonDayCount.ACT_365, HorizonDayCount.TRADING_252}
        assert set(ScenarioFactor) == {
            ScenarioFactor.SPOT,
            ScenarioFactor.VOLATILITY,
            ScenarioFactor.TIME,
            ScenarioFactor.RISK_FREE_RATE,
        }
        assert set(GreekExposureType) == {
            GreekExposureType.DELTA,
            GreekExposureType.GAMMA,
            GreekExposureType.THETA,
            GreekExposureType.VEGA,
            GreekExposureType.RHO,
        }
        assert len(core.__all__) == len(set(core.__all__))
        assert len(core_models.__all__) == len(set(core_models.__all__))
        assert set(risk_mod.__all__) == {
            "calculate_strategy_greeks",
            "compute_empirical_var_es",
            "calculate_historical_var_es",
            "calculate_monte_carlo_price",
            "calculate_monte_carlo_var_es",
            "calculate_parametric_delta_normal_var_es",
            "calculate_parametric_delta_gamma_var_es",
        }
        for exported in (
            "RiskMeasure",
            "RiskMethodology",
            "HorizonDayCount",
            "ScenarioFactor",
            "GreekExposureType",
            "ProbabilityMeasure",
            "EmpiricalQuantileMethod",
            "RiskEstimationFlag",
            "RiskError",
            "RiskValidationError",
            "UnsupportedRiskMethodologyError",
            "RiskConsistencyError",
            "MissingRiskMarketDataError",
            "RiskResourceLimitError",
            "RiskCalculationError",
            "LegMarketContext",
            "RiskHorizon",
            "RiskCalculationMetadata",
            "RiskResultMetadata",
            "LegGreeksContribution",
            "StrategyGreeksSummary",
            "calculate_strategy_greeks",
        ):
            assert exported in core.__all__

    def test_exception_hierarchy_distinction(self) -> None:
        assert issubclass(RiskError, DomainError)
        assert issubclass(RiskError, OptionsLabError)
        assert issubclass(RiskValidationError, DomainValidationError)
        assert issubclass(RiskValidationError, RiskError)
        assert issubclass(UnsupportedRiskMethodologyError, RiskError)
        assert issubclass(RiskConsistencyError, RiskValidationError)
        assert issubclass(RiskConsistencyError, StrategyConsistencyError)
        assert issubclass(MissingRiskMarketDataError, RiskValidationError)
        assert issubclass(RiskResourceLimitError, RiskError)
        assert issubclass(RiskCalculationError, RiskError)


class TestRiskDomainModelsAndValidation:
    """Verify frozen models, Decimal discipline, confidence/horizon bounds, and invariants."""

    def test_leg_market_context_validation_and_immutability(self) -> None:
        ctx = _ctx("opt-c100", source="unit-test")
        assert ctx.data_quality == DataQualityStatus.VALID
        assert ctx.source == "unit-test"
        with pytest.raises(ValidationError):
            ctx.volatility = Decimal("0.30")  # type: ignore[misc]

        with pytest.raises(ValidationError):
            LegMarketContext(
                contract_id="opt-c100",
                time_to_expiration=0.25,  # type: ignore[arg-type]
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
            )
        with pytest.raises(ValidationError):
            LegMarketContext(
                contract_id="   ",
                time_to_expiration=Decimal("0.25"),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
            )
        with pytest.raises(RiskResourceLimitError):
            LegMarketContext(
                contract_id="opt-c100",
                time_to_expiration=Decimal("1." + "1" * MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS),
                risk_free_rate=Decimal("0.05"),
                volatility=Decimal("0.20"),
            )

    def test_risk_horizon_units_carry_and_overflow(self) -> None:
        h_252 = RiskHorizon(value=Decimal("10"), day_count=HorizonDayCount.TRADING_252)
        assert h_252.volatility_years == Decimal("10") / Decimal("252")
        assert h_252.calendar_years == Decimal("0.00")

        h_carry = RiskHorizon(
            value=Decimal("1"),
            day_count=HorizonDayCount.TRADING_252,
            calendar_days=Decimal("3"),
            include_theta_carry=True,
        )
        assert h_carry.calendar_years == Decimal("3") / Decimal("365")

        h_365 = RiskHorizon(
            value=Decimal("7"),
            day_count=HorizonDayCount.ACT_365,
            include_theta_carry=True,
        )
        assert h_365.volatility_years == h_365.calendar_years

        with pytest.raises(ValidationError):
            RiskHorizon(value=Decimal("0"))
        with pytest.raises(ValidationError):
            RiskHorizon(
                value=Decimal("1"),
                day_count=HorizonDayCount.ACT_365,
                include_theta_carry="yes",  # type: ignore[arg-type]
            )
        with pytest.raises(ValidationError):
            RiskHorizon(
                value=Decimal("1"),
                day_count=HorizonDayCount.TRADING_252,
                include_theta_carry=True,
            )
        with pytest.raises(ValidationError):
            RiskHorizon(
                value=Decimal("5"),
                day_count=HorizonDayCount.ACT_365,
                calendar_days=Decimal("7"),
                include_theta_carry=True,
            )
        with pytest.raises(ValidationError):
            RiskHorizon(
                value=Decimal("5"),
                day_count=HorizonDayCount.TRADING_252,
                calendar_days=Decimal("5"),
                include_theta_carry=False,
            )

        extreme_h = RiskHorizon(value=Decimal("1e1000003"), day_count=HorizonDayCount.ACT_365)
        with pytest.raises(RiskCalculationError):
            _ = extreme_h.volatility_years

    def test_confidence_levels_metadata_and_result_envelope(self) -> None:
        horizon = RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252)
        for bad_alpha in ("0", "1", "-0.05", "1.01", "NaN", "Infinity"):
            with pytest.raises(ValidationError):
                RiskCalculationMetadata.model_validate(
                    {
                        "methodology": RiskMethodology.PARAMETRIC_DELTA_NORMAL,
                        "risk_measure": RiskMeasure.VALUE_AT_RISK,
                        "confidence_level": bad_alpha,
                        "horizon": horizon,
                        "calculated_at": TS_UTC,
                        "assumptions": _make_assumptions(),
                    }
                )

        # Valid metadata across methodologies
        meta_mc = RiskCalculationMetadata(
            methodology=RiskMethodology.MONTE_CARLO,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            confidence_level=Decimal("0.975"),
            horizon=horizon,
            quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
            sample_size=10_000,
            seed=42,
            calculated_at=TS_UTC,
            assumptions=_make_assumptions(),
            estimation_flags=(RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO,),
        )
        res_warn = RiskResultMetadata(
            result_id="risk-001",
            currency="USD",
            status=CalculationStatus.WARNING,
            calculation=meta_mc,
            warnings=(
                CalculationWarning(
                    warning_code="PHYSICAL_DRIFT_ASSUMED_ZERO",
                    message="Drift assumed zero.",
                ),
            ),
        )
        assert res_warn.currency == "USD"

        meta_greeks = RiskCalculationMetadata(
            methodology=RiskMethodology.ANALYTICAL_GREEKS,
            risk_measure=RiskMeasure.GREEK_EXPOSURE,
            calculated_at=TS_UTC,
            assumptions=_make_assumptions(),
        )
        res_ok = RiskResultMetadata(
            result_id="risk-ok",
            currency="USD",
            status=CalculationStatus.SUCCESS,
            calculation=meta_greeks,
        )
        assert res_ok.warnings == ()

        # Resource cap and invalid field checks
        with pytest.raises(RiskResourceLimitError):
            RiskCalculationMetadata(
                methodology=RiskMethodology.MONTE_CARLO,
                risk_measure=RiskMeasure.VALUE_AT_RISK,
                probability_measure=ProbabilityMeasure.PHYSICAL,
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                sample_size=MAX_MONTE_CARLO_SAMPLE_SIZE + 1,
                seed=7,
                calculated_at=TS_UTC,
                assumptions=_make_assumptions(),
            )

        bad_meta_payloads: list[dict[str, Any]] = [
            # sample_size < 1
            {
                "methodology": RiskMethodology.HISTORICAL_SIMULATION,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "quantile_method": EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                "sample_size": 0,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            # boolean seed rejected
            {
                "methodology": RiskMethodology.MONTE_CARLO,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "probability_measure": ProbabilityMeasure.PHYSICAL,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "seed": True,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            # non-sequence estimation_flags
            {
                "methodology": RiskMethodology.ANALYTICAL_GREEKS,
                "risk_measure": RiskMeasure.GREEK_EXPOSURE,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
                "estimation_flags": "NON_UNIFORM_EXPIRATION",
            },
            # duplicate estimation_flags
            {
                "methodology": RiskMethodology.ANALYTICAL_GREEKS,
                "risk_measure": RiskMeasure.GREEK_EXPOSURE,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
                "estimation_flags": (
                    RiskEstimationFlag.NON_UNIFORM_EXPIRATION,
                    RiskEstimationFlag.NON_UNIFORM_EXPIRATION,
                ),
            },
            # VaR missing confidence / horizon
            {
                "methodology": RiskMethodology.PARAMETRIC_DELTA_NORMAL,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "horizon": horizon,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            {
                "methodology": RiskMethodology.PARAMETRIC_DELTA_NORMAL,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "confidence_level": Decimal("0.95"),
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            # ANALYTICAL_GREEKS mismatch
            {
                "methodology": RiskMethodology.ANALYTICAL_GREEKS,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            {
                "methodology": RiskMethodology.SCENARIO_REVALUATION,
                "risk_measure": RiskMeasure.GREEK_EXPOSURE,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            # HISTORICAL missing quantile / <2 samples / with measure
            {
                "methodology": RiskMethodology.HISTORICAL_SIMULATION,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            {
                "methodology": RiskMethodology.HISTORICAL_SIMULATION,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "quantile_method": EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                "sample_size": 1,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            {
                "methodology": RiskMethodology.HISTORICAL_SIMULATION,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "probability_measure": ProbabilityMeasure.PHYSICAL,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "quantile_method": EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            # MONTE_CARLO missing measure / seed / sample_size < 100
            {
                "methodology": RiskMethodology.MONTE_CARLO,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "seed": 1,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            {
                "methodology": RiskMethodology.MONTE_CARLO,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "probability_measure": ProbabilityMeasure.PHYSICAL,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            {
                "methodology": RiskMethodology.MONTE_CARLO,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "probability_measure": ProbabilityMeasure.PHYSICAL,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "sample_size": 50,
                "seed": 1,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
            # Parametric forbidding sample_size / quantile_method
            {
                "methodology": RiskMethodology.PARAMETRIC_DELTA_GAMMA,
                "risk_measure": RiskMeasure.VALUE_AT_RISK,
                "confidence_level": Decimal("0.95"),
                "horizon": horizon,
                "quantile_method": EmpiricalQuantileMethod.LINEAR_TYPE_7,
                "calculated_at": TS_UTC,
                "assumptions": _make_assumptions(),
            },
        ]
        for bad_payload in bad_meta_payloads:
            with pytest.raises(ValidationError):
                RiskCalculationMetadata.model_validate(bad_payload)

        # RiskResultMetadata envelope errors
        with pytest.raises(ValidationError):
            RiskResultMetadata.model_validate(
                {
                    "result_id": "risk-w",
                    "currency": "USD",
                    "status": CalculationStatus.SUCCESS,
                    "calculation": meta_mc,
                    "warnings": "not-seq",
                }
            )
        with pytest.raises(ValidationError):
            RiskResultMetadata(
                result_id="risk-002",
                currency="USD",
                status=CalculationStatus.SUCCESS,
                calculation=meta_mc,
                warnings=(CalculationWarning(warning_code="W", message="Unexpected"),),
            )
        with pytest.raises(ValidationError):
            RiskResultMetadata(
                result_id="risk-003",
                currency="USD",
                status=CalculationStatus.WARNING,
                calculation=meta_mc,
                warnings=(),
            )
        with pytest.raises(ValidationError):
            RiskResultMetadata(
                result_id="risk-004",
                currency="USD",
                status=CalculationStatus.FAILED,
                calculation=meta_mc,
                warnings=(),
            )


class TestCalculateStrategyGreeks:
    """Verify exact Strategy Greek aggregation, identities, context isolation, and errors."""

    def test_single_leg_matches_position_greeks_exactly(self) -> None:
        contract = _make_contract("c-100", strike=Decimal("100"), multiplier=Decimal("10"))
        pos = OptionPosition(
            position_id="pos-1",
            contract=contract,
            direction=PositionDirection.LONG,
            quantity=Decimal("2"),
            entry_premium=Decimal("6.00"),
            transaction_cost=Decimal("5.00"),
            currency="USD",
            created_at=TS_UTC,
        )
        strat = Strategy(
            strategy_id="strat-1",
            name="Single Call",
            legs=(StrategyLeg.from_position(pos),),
            created_at=TS_UTC,
        )
        pos_greeks = calculate_position_greeks(
            pos,
            spot_price="100",
            time_to_expiration="0.25",
            risk_free_rate="0.05",
            volatility="0.20",
        )
        summary = calculate_strategy_greeks(
            strat,
            spot_price="100",
            leg_contexts=[_ctx("c-100")],
        )

        assert summary.leg_count == 1
        assert summary.net_delta == pos_greeks.delta
        assert summary.net_gamma == pos_greeks.gamma
        assert summary.net_theta == pos_greeks.theta
        assert summary.net_vega == pos_greeks.vega
        assert summary.net_rho == pos_greeks.rho
        assert summary.net_theta_per_calendar_day == pos_greeks.theta_per_calendar_day
        assert summary.net_vega_per_one_pct == pos_greeks.vega_per_one_pct
        assert summary.net_rho_per_one_pct == pos_greeks.rho_per_one_pct
        leg0 = summary.leg_greeks[0]
        assert leg0.theta_per_calendar_day == pos_greeks.theta_per_calendar_day
        assert leg0.vega_per_one_pct == pos_greeks.vega_per_one_pct
        assert leg0.rho_per_one_pct == pos_greeks.rho_per_one_pct
        assert leg0.signed_exposure_units == Decimal("20")
        assert summary.estimation_flags == ()

    def test_bull_call_spread_regression_and_mapping_vs_sequence(self) -> None:
        c_low = _make_contract("c-100", strike=Decimal("100"), multiplier=Decimal("100"))
        c_high = _make_contract("c-110", strike=Decimal("110"), multiplier=Decimal("100"))
        strat = Strategy(
            strategy_id="bull-call",
            name="Bull Call Spread",
            legs=(
                StrategyLeg(
                    contract=c_low,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("3"),
                    entry_premium=Decimal("5.00"),
                ),
                StrategyLeg(
                    contract=c_high,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("3"),
                    entry_premium=Decimal("2.00"),
                ),
            ),
            created_at=TS_UTC,
        )
        ctx_map = {
            "c-100": _ctx("c-100", t="0.50", r="0.04", vol="0.22"),
            "c-110": _ctx("c-110", t="0.50", r="0.04", vol="0.20"),
        }

        res_seq = calculate_strategy_greeks(
            strat, spot_price="103", leg_contexts=[ctx_map["c-100"], ctx_map["c-110"]]
        )
        res_map = calculate_strategy_greeks(strat, spot_price="103", leg_contexts=ctx_map)
        assert res_seq == res_map

        ug1 = calculate_bsm_contract_greeks(c_low, "103", "0.50", "0.04", "0.22")
        ug2 = calculate_bsm_contract_greeks(c_high, "103", "0.50", "0.04", "0.20")
        assert res_seq.leg_greeks[0].signed_exposure_units == Decimal("300")
        assert res_seq.leg_greeks[1].signed_exposure_units == Decimal("-300")
        with localcontext() as ctx:
            ctx.prec = 28
            expected_delta = Decimal("300") * ug1.delta - Decimal("300") * ug2.delta
            assert abs(res_seq.net_delta - expected_delta) <= Decimal("1e-24")

    def test_put_call_parity_synthetic_forward_and_gamma_neutral_ratio(self) -> None:
        """Verify Put-Call parity Greek identity and gamma-neutral ratio offsetting."""
        call_c = _make_contract(
            "syn-c", option_type=OptionType.CALL, strike=Decimal("105"), multiplier=Decimal("50")
        )
        put_c = _make_contract(
            "syn-p", option_type=OptionType.PUT, strike=Decimal("105"), multiplier=Decimal("50")
        )
        strat = Strategy(
            strategy_id="syn-fwd",
            name="Synthetic Forward",
            legs=(
                StrategyLeg(
                    contract=call_c,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("10.00"),
                    transaction_cost=Decimal("99.00"),
                ),
                StrategyLeg(
                    contract=put_c,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("4.00"),
                    transaction_cost=Decimal("77.00"),
                ),
            ),
            created_at=TS_UTC,
        )
        summary = calculate_strategy_greeks(
            strat,
            spot_price="110",
            leg_contexts={
                "syn-c": _ctx("syn-c", t="0.75", r="0.06", vol="0.25"),
                "syn-p": _ctx("syn-p", t="0.75", r="0.06", vol="0.25"),
            },
        )
        exposure = Decimal("100")
        df = calculate_discount_factor("0.06", "0.75")
        expected_theta = -exposure * Decimal("0.06") * Decimal("105") * df
        expected_rho = exposure * Decimal("105") * Decimal("0.75") * df

        assert abs(summary.net_delta - exposure) <= Decimal("1e-24")
        assert abs(summary.net_gamma) <= Decimal("1e-24")
        assert abs(summary.net_vega) <= Decimal("1e-23")
        assert abs(summary.net_theta - expected_theta) <= Decimal("1e-22")
        assert abs(summary.net_rho - expected_rho) <= Decimal("1e-22")

        # Gamma-neutral ratio between identical-expiry calls of distinct strikes K1=95, K2=110
        g1 = calculate_bsm_contract_greeks(call_c, "100", "0.25", "0.05", "0.20").gamma
        k2_call = _make_contract("k2-c", strike=Decimal("110"), multiplier=Decimal("50"))
        g2 = calculate_bsm_contract_greeks(k2_call, "100", "0.25", "0.05", "0.20").gamma
        ratio_qty = g1 / g2
        gamma_neutral = Strategy(
            strategy_id="gam-neutral",
            name="Gamma Neutral Ratio",
            legs=(
                StrategyLeg(
                    contract=call_c,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("3.00"),
                ),
                StrategyLeg(
                    contract=k2_call,
                    direction=PositionDirection.SHORT,
                    quantity=ratio_qty,
                    entry_premium=Decimal("2.00"),
                ),
            ),
            created_at=TS_UTC,
        )
        gn_res = calculate_strategy_greeks(
            gamma_neutral,
            spot_price="100",
            leg_contexts=[_ctx("syn-c"), _ctx("k2-c")],
        )
        assert abs(gn_res.net_gamma) <= Decimal("1e-24")

    def test_delta_neutral_heterogeneous_multiplier_and_calendar(self) -> None:
        """Verify exact flat zero normalization, heterogeneous multipliers, and calendar flags."""
        c1 = _make_contract(
            "c-mini", strike=Decimal("100"), multiplier=Decimal("10"), expiration_date=EXP_JUNE
        )
        c2 = _make_contract(
            "c-std", strike=Decimal("100"), multiplier=Decimal("100"), expiration_date=EXP_SEPT
        )

        offset = Strategy(
            strategy_id="exact-flat",
            name="Offsetting Pair",
            legs=(
                StrategyLeg(
                    contract=c1,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("5"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=c1,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("5"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )
        flat = calculate_strategy_greeks(
            offset,
            spot_price="100",
            leg_contexts=[_ctx("c-mini", r="0.00"), _ctx("c-mini", r="0.00")],
        )
        assert flat.net_delta == Decimal("0.00")
        assert flat.net_gamma == Decimal("0.00")
        assert flat.net_theta == Decimal("0.00")
        assert flat.net_vega == Decimal("0.00")
        assert flat.net_rho == Decimal("0.00")
        assert flat.net_theta_per_calendar_day == Decimal("0.00")

        cal = Strategy(
            strategy_id="cal-het",
            name="Calendar Heterogeneous",
            legs=(
                StrategyLeg(
                    contract=c1,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("10"),
                    entry_premium=Decimal("4"),
                ),
                StrategyLeg(
                    contract=c2,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("7"),
                ),
            ),
            created_at=TS_UTC,
        )
        cal_res = calculate_strategy_greeks(
            cal,
            spot_price="100",
            leg_contexts={
                "c-mini": _ctx("c-mini", t="0.25", r="0.05", vol="0.20"),
                "c-std": _ctx("c-std", t="0.50", r="0.05", vol="0.24"),
            },
        )
        assert cal_res.has_uniform_expiration is False
        assert cal_res.has_uniform_multiplier is False
        assert RiskEstimationFlag.NON_UNIFORM_EXPIRATION in cal_res.estimation_flags
        assert RiskEstimationFlag.NON_UNIFORM_MULTIPLIER in cal_res.estimation_flags
        assert cal_res.net_vega > Decimal("0")

    def test_context_isolation_does_not_mutate_or_leak_caller_context(self) -> None:
        contract = _make_contract("c-iso")
        strat = Strategy(
            strategy_id="s-iso",
            name="Iso",
            legs=(
                StrategyLeg(
                    contract=contract,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )
        ctx_in = [_ctx("c-iso", t="0.30", r="0.03", vol="0.25")]
        baseline = calculate_strategy_greeks(strat, spot_price="102", leg_contexts=ctx_in)

        orig = getcontext().copy()
        try:
            getcontext().prec = 4
            getcontext().rounding = ROUND_FLOOR
            perturbed = calculate_strategy_greeks(strat, spot_price="102", leg_contexts=ctx_in)
            assert getcontext().prec == 4
            assert getcontext().rounding == ROUND_FLOOR
        finally:
            setcontext(orig)

        assert perturbed == baseline

    def test_error_paths_and_model_tamper_guards(self) -> None:
        amer = _make_contract("c-am", exercise_style=ExerciseStyle.AMERICAN)
        strat_am = Strategy(
            strategy_id="s-am",
            name="American",
            legs=(
                StrategyLeg(
                    contract=amer,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )
        with pytest.raises(UnsupportedContractError):
            calculate_strategy_greeks(strat_am, spot_price="100", leg_contexts=[_ctx("c-am")])

        euro = _make_contract("c-eu")
        strat = Strategy(
            strategy_id="s-eu",
            name="Euro",
            legs=(
                StrategyLeg(
                    contract=euro,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )

        # Invalid top-level args
        with pytest.raises(RiskValidationError):
            calculate_strategy_greeks("not-a-strategy", spot_price="100", leg_contexts=[])  # type: ignore[arg-type]
        with pytest.raises(RiskValidationError):
            calculate_strategy_greeks(
                strat,
                spot_price="100",
                leg_contexts=[_ctx("c-eu")],
                allow_stale_contexts="yes",  # type: ignore[arg-type]
            )
        with pytest.raises(MissingRiskMarketDataError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts=None)  # type: ignore[arg-type]
        with pytest.raises(MissingRiskMarketDataError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts=[])
        with pytest.raises(MissingRiskMarketDataError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts={})
        with pytest.raises(RiskValidationError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts="bad")  # type: ignore[arg-type]
        with pytest.raises(RiskValidationError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts=["bad"])  # type: ignore[list-item]
        with pytest.raises(RiskValidationError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts={"c-eu": "bad"})  # type: ignore[dict-item]
        with pytest.raises(RiskConsistencyError):
            calculate_strategy_greeks(
                strat, spot_price="100", leg_contexts=[_ctx("c-eu"), _ctx("c-eu")]
            )
        with pytest.raises(RiskConsistencyError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts={"wrong": _ctx("c-eu")})
        with pytest.raises(RiskConsistencyError):
            calculate_strategy_greeks(
                strat,
                spot_price="100",
                leg_contexts={"c-eu": _ctx("c-eu"), "extra": _ctx("extra")},
            )
        with pytest.raises(RiskConsistencyError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts=[_ctx("wrong")])
        with pytest.raises(RiskValidationError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts=[_ctx("c-eu", t="0")])
        with pytest.raises(RiskValidationError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts=[_ctx("c-eu", vol="0")])

        # Defensive checks when malformed Strategy constructed via model_construct
        empty_strat = Strategy.model_construct(
            strategy_id="s-empty",
            name="Empty",
            description="",
            legs=(),
            created_at=TS_UTC,
            metadata={},
        )
        with pytest.raises(RiskConsistencyError):
            calculate_strategy_greeks(empty_strat, spot_price="100", leg_contexts=[])

        other_und_leg = StrategyLeg(
            contract=_make_contract("c-oth", underlying="OTHER"),
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("5"),
        )
        bad_und_strat = Strategy.model_construct(
            strategy_id="s-bad-und",
            name="Bad Und",
            description="",
            legs=(strat.legs[0], other_und_leg),
            created_at=TS_UTC,
            metadata={},
        )
        with pytest.raises(RiskConsistencyError):
            calculate_strategy_greeks(
                bad_und_strat, spot_price="100", leg_contexts=[_ctx("c-eu"), _ctx("c-oth")]
            )

        other_ccy_leg = StrategyLeg(
            contract=_make_contract("c-eur", currency="EUR"),
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("5"),
        )
        bad_ccy_strat = Strategy.model_construct(
            strategy_id="s-bad-ccy",
            name="Bad Ccy",
            description="",
            legs=(strat.legs[0], other_ccy_leg),
            created_at=TS_UTC,
            metadata={},
        )
        with pytest.raises(CurrencyMismatchError):
            calculate_strategy_greeks(
                bad_ccy_strat, spot_price="100", leg_contexts=[_ctx("c-eu"), _ctx("c-eur")]
            )

        # Stale and unacceptable qualities
        stale_ctx = _ctx("c-eu", data_quality=DataQualityStatus.STALE)
        with pytest.raises(QuoteConsistencyError):
            calculate_strategy_greeks(strat, spot_price="100", leg_contexts=[stale_ctx])

        res_stale = calculate_strategy_greeks(
            strat, spot_price="100", leg_contexts=[stale_ctx], allow_stale_contexts=True
        )
        assert RiskEstimationFlag.STALE_INPUT_ALLOWED in res_stale.estimation_flags

        bad_ctx = _ctx("c-eu", data_quality=DataQualityStatus.SUSPECT)
        with pytest.raises(QuoteConsistencyError):
            calculate_strategy_greeks(
                strat, spot_price="100", leg_contexts=[bad_ctx], allow_stale_contexts=True
            )

        # Resource limit: > MAX_STRATEGY_RISK_LEGS
        many_legs = tuple(
            StrategyLeg(
                contract=_make_contract(f"c-{i}"),
                direction=PositionDirection.LONG,
                quantity=Decimal("1"),
                entry_premium=Decimal("5"),
            )
            for i in range(MAX_STRATEGY_RISK_LEGS + 1)
        )
        huge_strat = Strategy(
            strategy_id="s-huge", name="Too Many Legs", legs=many_legs, created_at=TS_UTC
        )
        with pytest.raises(RiskResourceLimitError):
            calculate_strategy_greeks(huge_strat, spot_price="100", leg_contexts={})

        # Manual LegGreeksContribution and StrategyGreeksSummary tamper checks
        good = calculate_strategy_greeks(strat, spot_price="100", leg_contexts=[_ctx("c-eu")])

        leg_dict = good.leg_greeks[0].model_dump()
        for bad_leg_override in (
            {"leg_index": -1},
            {"leg_index": True},
            {"option_type": OptionType.PUT},
            {"time_to_expiration": Decimal("0.50")},
            {"risk_free_rate": Decimal("0.01")},
            {"volatility": Decimal("0.30")},
            {"signed_exposure_units": Decimal("-100")},
            {"signed_exposure_units": Decimal("999")},
            {"delta": Decimal("9999")},
        ):
            payload = dict(leg_dict, **bad_leg_override)
            with pytest.raises(ValidationError):
                LegGreeksContribution.model_validate(payload)

        short_contract = _make_contract("c-sh")
        short_strat = Strategy(
            strategy_id="s-sh",
            name="Short",
            legs=(
                StrategyLeg(
                    contract=short_contract,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )
        good_short = calculate_strategy_greeks(
            short_strat, spot_price="100", leg_contexts=[_ctx("c-sh")]
        )
        short_leg_payload = dict(
            good_short.leg_greeks[0].model_dump(), signed_exposure_units=Decimal("100")
        )
        with pytest.raises(ValidationError):
            LegGreeksContribution.model_validate(short_leg_payload)

        sum_dict = good.model_dump()
        for bad_sum_override in (
            {"leg_greeks": "not-seq"},
            {"leg_greeks": ()},
            {"estimation_flags": "bad"},
            {
                "estimation_flags": (
                    RiskEstimationFlag.NON_UNIFORM_EXPIRATION,
                    RiskEstimationFlag.NON_UNIFORM_EXPIRATION,
                )
            },
            {"net_delta": Decimal("999999")},
            {"has_uniform_multiplier": False},
            {"spot_price": Decimal("999")},
        ):
            payload = dict(sum_dict, **bad_sum_override)
            with pytest.raises(ValidationError):
                StrategyGreeksSummary.model_validate(payload)

        bad_idx_leg = dict(leg_dict, leg_index=2)
        with pytest.raises(ValidationError):
            StrategyGreeksSummary.model_validate(
                dict(sum_dict, leg_greeks=(LegGreeksContribution.model_validate(bad_idx_leg),))
            )

        eur_leg = calculate_strategy_greeks(
            Strategy(
                strategy_id="s-eurl",
                name="EURL",
                legs=(
                    StrategyLeg(
                        contract=_make_contract("c-eurl", currency="EUR"),
                        direction=PositionDirection.LONG,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("5"),
                    ),
                ),
                created_at=TS_UTC,
            ),
            spot_price="100",
            leg_contexts=[_ctx("c-eurl")],
        ).leg_greeks[0]
        with pytest.raises(ValidationError):
            StrategyGreeksSummary.model_validate(dict(sum_dict, leg_greeks=(eur_leg,)))

        with pytest.raises(RiskResourceLimitError):
            StrategyGreeksSummary.model_validate(
                dict(sum_dict, leg_greeks=(good.leg_greeks[0],) * (MAX_STRATEGY_RISK_LEGS + 1))
            )

        # Overflow when aggregating extreme position sizes across 2 legs
        huge_q1 = StrategyLeg(
            contract=_make_contract("q-1", multiplier=Decimal("1e500000")),
            direction=PositionDirection.LONG,
            quantity=Decimal("1e500000"),
            entry_premium=Decimal("1"),
        )
        # Note 1e500000 * 1e500000 = 1e1000000 > public Emax=999_999 triggers RiskCalculationError
        huge_q_strat = Strategy(
            strategy_id="s-ovf", name="Overflow", legs=(huge_q1,), created_at=TS_UTC
        )
        with pytest.raises((RiskCalculationError, DomainError)):
            calculate_strategy_greeks(huge_q_strat, spot_price="100", leg_contexts=[_ctx("q-1")])

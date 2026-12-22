"""Comprehensive tests & independent oracles for Phase 10.9 Empirical VaR & ES Validation."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, Decimal, Inexact, localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

from backtesting import (
    BaselTrafficLightZone,
    CalibrationVerdict,
    CausalDataView,
    OverlappingHorizonPolicy,
    RealizedLossBasis,
    RealizedLossRecord,
    RiskAlignmentError,
    RiskAlignmentFailurePolicy,
    RiskBacktestPersistenceError,
    RiskBacktestResourceLimitError,
    RiskBacktestValidationError,
    RiskBacktestWarningCode,
    RiskExclusionReason,
    RiskForecastRecord,
    RiskStatisticalError,
    SimulationClock,
    align_forecasts_and_realized_losses,
    binomial_cdf_le,
    chi2_df1_survival,
    chi2_df2_survival,
    classify_basel_traffic_light,
    compare_risk_models,
    compute_breach_clustering,
    evaluate_es_calibration,
    evaluate_multi_confidence_horizon_risk,
    evaluate_var_backtest,
    evaluate_walk_forward_risk_validation,
    forecast_from_mc_result,
    forecast_from_portfolio_risk_result,
    forecast_from_var_es_result,
    generate_empirical_risk_validation_report,
    load_risk_validation_report_json,
    pure_decimal_exp,
    run_acerbi_szekely_z1_test,
    run_acerbi_szekely_z2_test,
    run_christoffersen_independence_test,
    run_conditional_coverage_test,
    run_kupiec_pof_test,
    run_mcneil_frey_test,
    save_risk_validation_report_json,
    serialize_risk_validation_report_json,
)
from backtesting.analytics.enums import MetricAvailabilityStatus
from backtesting.validation.enums import WalkForwardMode
from backtesting.validation.models import FoldBoundary
from core.enums import (
    CalculationStatus,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    HorizonDayCount,
    PortfolioComponentKind,
    ProbabilityMeasure,
    RiskMeasure,
    RiskMethodology,
)
from core.models.portfolio import PortfolioRiskSummary, PortfolioValuation
from core.models.portfolio_risk import PortfolioRiskRunResult
from core.models.result import CalculationAssumptions
from core.models.risk import (
    EmpiricalVarEsResult,
    MonteCarloRiskResult,
    RiskCalculationMetadata,
    RiskHorizon,
    RiskResultMetadata,
    VarEsResult,
)
from market_data.historical.sqlite_store import SQLiteHistoricalStore

_T0 = datetime(2025, 1, 2, 15, 30, tzinfo=UTC)
_H1D = RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252)
_H5D = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.TRADING_252)


def _make_pair_inputs(
    *,
    count: int,
    alpha: Decimal = Decimal("0.95"),
    var_val: Decimal = Decimal("100"),
    es_val: Decimal = Decimal("130"),
    breach_indices: frozenset[int] = frozenset(),
    breach_loss: Decimal = Decimal("160"),
    non_breach_loss: Decimal = Decimal("20"),
    step_days: int = 1,
    horizon_days: int = 1,
    model_id: str = "hist_sim",
    methodology: RiskMethodology = RiskMethodology.HISTORICAL_SIMULATION,
    horizon: RiskHorizon = _H1D,
    pred_sd: Decimal | None = Decimal("50"),
    basis: RealizedLossBasis = RealizedLossBasis.HYPOTHETICAL_CLEAN,
    currency: str = "INR",
    quality: DataQualityStatus = DataQualityStatus.VALID,
) -> tuple[list[RiskForecastRecord], list[RealizedLossRecord]]:
    forecasts: list[RiskForecastRecord] = []
    outcomes: list[RealizedLossRecord] = []
    for idx in range(count):
        ts_fc = _T0 + timedelta(days=idx * step_days)
        ts_start = ts_fc
        ts_end = ts_start + timedelta(days=horizon_days)
        loss = breach_loss if idx in breach_indices else non_breach_loss
        forecasts.append(
            RiskForecastRecord(
                forecast_id=f"{model_id}_fc_{idx}",
                model_id=model_id,
                methodology=methodology,
                currency=currency,
                confidence_level=alpha,
                horizon=horizon,
                forecast_timestamp_utc=ts_fc,
                target_start_utc=ts_start,
                target_end_utc=ts_end,
                available_at_utc=ts_fc,
                var_loss=var_val,
                expected_shortfall_loss=es_val,
                baseline_portfolio_value=Decimal("10000"),
                predictive_std_dev=pred_sd,
                horizon_pnl_basis=basis,
                quality_status=quality,
            )
        )
        outcomes.append(
            RealizedLossRecord(
                observation_id=f"out_{idx}",
                currency=currency,
                target_start_utc=ts_start,
                target_end_utc=ts_end,
                outcome_available_at_utc=ts_end,
                realized_pnl=-loss,
                realized_loss=loss,
                loss_basis=basis,
            )
        )
    return forecasts, outcomes


class TestSignConventionsAndContracts:
    def test_strict_positive_loss_sign_and_domain_validations(self) -> None:
        rec = RealizedLossRecord(
            observation_id="obs_gain",
            currency="INR",
            target_start_utc=_T0,
            target_end_utc=_T0 + timedelta(days=1),
            outcome_available_at_utc=_T0 + timedelta(days=1),
            realized_pnl=Decimal("50"),
            realized_loss=Decimal("-50"),
        )
        assert rec.realized_loss == Decimal("-50")

        with pytest.raises(
            (RiskBacktestValidationError, PydanticValidationError),
            match="must equal -realized_pnl",
        ):
            RealizedLossRecord(
                observation_id="bad_sign",
                currency="INR",
                target_start_utc=_T0,
                target_end_utc=_T0 + timedelta(days=1),
                outcome_available_at_utc=_T0 + timedelta(days=1),
                realized_pnl=Decimal("50"),
                realized_loss=Decimal("50"),
            )

        with pytest.raises(
            (RiskBacktestValidationError, PydanticValidationError),
            match="cannot be less than var_loss",
        ):
            RiskForecastRecord(
                forecast_id="bad_es",
                model_id="m1",
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                currency="INR",
                confidence_level=Decimal("0.95"),
                horizon=_H1D,
                forecast_timestamp_utc=_T0,
                target_start_utc=_T0,
                target_end_utc=_T0 + timedelta(days=1),
                available_at_utc=_T0,
                var_loss=Decimal("100"),
                expected_shortfall_loss=Decimal("90"),
            )

        with pytest.raises(PydanticValidationError):
            RiskForecastRecord(
                forecast_id="bad_float",
                model_id="m1",
                methodology=RiskMethodology.MONTE_CARLO,
                currency="INR",
                confidence_level=0.95,  # type: ignore[arg-type]
                horizon=_H1D,
                forecast_timestamp_utc=_T0,
                target_start_utc=_T0,
                target_end_utc=_T0 + timedelta(days=1),
                available_at_utc=_T0,
                var_loss=Decimal("100"),
                expected_shortfall_loss=Decimal("120"),
            )

        naive_ts = _T0.replace(tzinfo=None)
        with pytest.raises(PydanticValidationError):
            RiskForecastRecord(
                forecast_id="naive_ts",
                model_id="m1",
                methodology=RiskMethodology.MONTE_CARLO,
                currency="INR",
                confidence_level=Decimal("0.95"),
                horizon=_H1D,
                forecast_timestamp_utc=naive_ts,
                target_start_utc=_T0,
                target_end_utc=_T0 + timedelta(days=1),
                available_at_utc=_T0,
                var_loss=Decimal("100"),
                expected_shortfall_loss=Decimal("120"),
            )

        # Temporal ordering & metadata immutability checks inside models
        with pytest.raises(PydanticValidationError, match="target_end_utc must be strictly >"):
            RiskForecastRecord(
                forecast_id="bad_win",
                model_id="m1",
                methodology="MONTE_CARLO",  # type: ignore[arg-type]
                currency="INR",
                confidence_level=Decimal("0.95"),
                horizon=_H1D,
                forecast_timestamp_utc=_T0,
                target_start_utc=_T0,
                target_end_utc=_T0,
                available_at_utc=_T0,
                var_loss=Decimal("10"),
                expected_shortfall_loss=Decimal("15"),
            )

        with pytest.raises(PydanticValidationError, match="available_at_utc"):
            RiskForecastRecord(
                forecast_id="bad_avail",
                model_id="m1",
                methodology=RiskMethodology.MONTE_CARLO,
                currency="INR",
                confidence_level=Decimal("0.95"),
                horizon=_H1D,
                forecast_timestamp_utc=_T0,
                target_start_utc=_T0,
                target_end_utc=_T0 + timedelta(days=1),
                available_at_utc=_T0 + timedelta(minutes=1),
                var_loss=Decimal("10"),
                expected_shortfall_loss=Decimal("15"),
            )

        with pytest.raises(PydanticValidationError):
            RiskForecastRecord(
                forecast_id="bad_alpha",
                model_id="m1",
                methodology=RiskMethodology.MONTE_CARLO,
                currency="INR",
                confidence_level=Decimal("1.0"),
                horizon=_H1D,
                forecast_timestamp_utc=_T0,
                target_start_utc=_T0,
                target_end_utc=_T0 + timedelta(days=1),
                available_at_utc=_T0,
                var_loss=Decimal("100"),
                expected_shortfall_loss=Decimal("120"),
            )

    def test_strict_greater_than_breach_vs_boundary_equality(self) -> None:
        fc = RiskForecastRecord(
            forecast_id="eq_fc",
            model_id="m1",
            methodology=RiskMethodology.HISTORICAL_SIMULATION,
            currency="INR",
            confidence_level=Decimal("0.95"),
            horizon=_H1D,
            forecast_timestamp_utc=_T0,
            target_start_utc=_T0,
            target_end_utc=_T0 + timedelta(days=1),
            available_at_utc=_T0,
            var_loss=Decimal("100"),
            expected_shortfall_loss=Decimal("130"),
        )
        out_eq = RealizedLossRecord(
            observation_id="out_eq",
            currency="INR",
            target_start_utc=_T0,
            target_end_utc=_T0 + timedelta(days=1),
            outcome_available_at_utc=_T0 + timedelta(days=1),
            realized_pnl=Decimal("-100"),
            realized_loss=Decimal("100"),
        )
        aligned = align_forecasts_and_realized_losses(forecasts=[fc], outcomes=[out_eq])
        pair = aligned.retained_pairs[0]
        assert pair.is_breach is False
        assert pair.is_boundary_equality is True
        assert pair.exceedance_over_var == Decimal("0")
        var_res = evaluate_var_backtest(aligned_series=aligned)
        assert var_res.breach_count == 0
        assert var_res.boundary_equality_count == 1

    def test_caller_decimal_context_isolation(self) -> None:
        with localcontext() as ctx:
            ctx.prec = 4
            ctx.rounding = ROUND_DOWN
            ctx.traps[Inexact] = True
            k = run_kupiec_pof_test(
                sample_count=250,
                breach_count=12,
                confidence_level=Decimal("0.95"),
            )
            assert k.lr_uc.value is not None
            assert k.lr_uc.value < Decimal("0.03")
            assert ctx.prec == 4
            assert ctx.rounding == ROUND_DOWN


class TestCausalAlignmentAndAdapters:
    def test_rejects_duplicates_leakage_basis_currency_and_causal_clock(
        self, tmp_path: Path
    ) -> None:
        fcs, outs = _make_pair_inputs(count=5, breach_indices=frozenset({2}))
        with pytest.raises(RiskAlignmentError, match="Duplicate forecast_id"):
            align_forecasts_and_realized_losses(forecasts=[fcs[0], fcs[0]], outcomes=outs)

        with pytest.raises(RiskAlignmentError, match="Duplicate observation_id"):
            align_forecasts_and_realized_losses(forecasts=fcs, outcomes=[outs[0], outs[0]])

        repo = SQLiteHistoricalStore(tmp_path / "hist.db")
        try:
            clock = SimulationClock(start_utc=_T0 + timedelta(days=3))
            cview = CausalDataView(repo, clock)
            with pytest.raises(RiskAlignmentError, match="CAUSAL_LEAKAGE_VIOLATION"):
                align_forecasts_and_realized_losses(
                    forecasts=fcs,
                    outcomes=outs,
                    causal_view=cview,
                    failure_policy=RiskAlignmentFailurePolicy.FAIL_STRICT,
                )
            quarantined = align_forecasts_and_realized_losses(
                forecasts=fcs,
                outcomes=outs,
                causal_view=cview,
                failure_policy=RiskAlignmentFailurePolicy.QUARANTINE_WITH_AUDIT,
            )
            assert len(quarantined.retained_pairs) == 3
            assert any(
                r.reason == RiskExclusionReason.CAUSAL_LEAKAGE_VIOLATION
                for r in quarantined.excluded_records
            )
        finally:
            repo.close()

        dirty_out = RealizedLossRecord(
            observation_id="dirty_0",
            currency="INR",
            target_start_utc=outs[0].target_start_utc,
            target_end_utc=outs[0].target_end_utc,
            outcome_available_at_utc=outs[0].outcome_available_at_utc,
            realized_pnl=outs[0].realized_pnl,
            realized_loss=outs[0].realized_loss,
            loss_basis=RealizedLossBasis.ACTUAL_DIRTY,
        )
        with pytest.raises(RiskAlignmentError, match="LOSS_BASIS_MISMATCH"):
            align_forecasts_and_realized_losses(forecasts=[fcs[0]], outcomes=[dirty_out])

        usd_out = RealizedLossRecord(
            observation_id="usd_0",
            currency="USD",
            target_start_utc=outs[0].target_start_utc,
            target_end_utc=outs[0].target_end_utc,
            outcome_available_at_utc=outs[0].outcome_available_at_utc,
            realized_pnl=outs[0].realized_pnl,
            realized_loss=outs[0].realized_loss,
        )
        with pytest.raises(RiskAlignmentError, match="CURRENCY_MISMATCH"):
            align_forecasts_and_realized_losses(forecasts=[fcs[0]], outcomes=[usd_out])

        # Missing matching outcome & stale quality handling
        with pytest.raises(RiskAlignmentError, match="MISSING_MATCHING_OUTCOME"):
            align_forecasts_and_realized_losses(forecasts=[fcs[0]], outcomes=[outs[1]])

        stale_fcs, stale_outs = _make_pair_inputs(
            count=3, quality=DataQualityStatus.STALE, breach_indices=frozenset({1})
        )
        with pytest.raises(RiskAlignmentError, match="STALE_OR_CORRUPT_FORECAST"):
            align_forecasts_and_realized_losses(forecasts=stale_fcs, outcomes=stale_outs)
        allowed_stale = align_forecasts_and_realized_losses(
            forecasts=stale_fcs,
            outcomes=stale_outs,
            allow_stale_or_indicative=True,
        )
        assert (
            RiskBacktestWarningCode.STALE_OR_INDICATIVE_FORECASTS_PRESENT in allowed_stale.warnings
        )

    def test_overlapping_horizon_policies_reject_thin_and_warn(self) -> None:
        fcs, outs = _make_pair_inputs(
            count=20,
            step_days=1,
            horizon_days=5,
            horizon=_H5D,
            breach_indices=frozenset({0, 1, 2, 10}),
        )
        with pytest.raises(RiskAlignmentError, match="Overlapping forecast horizon"):
            align_forecasts_and_realized_losses(
                forecasts=fcs,
                outcomes=outs,
                overlapping_policy=OverlappingHorizonPolicy.REJECT_OVERLAPPING,
            )

        thinned = align_forecasts_and_realized_losses(
            forecasts=fcs,
            outcomes=outs,
            overlapping_policy=OverlappingHorizonPolicy.DEDUPLICATE_NON_OVERLAPPING,
        )
        assert not thinned.has_overlapping_horizons
        assert len(thinned.retained_pairs) == 4
        assert any(
            e.reason == RiskExclusionReason.OVERLAPPING_HORIZON_THINNED
            for e in thinned.excluded_records
        )

        warned = align_forecasts_and_realized_losses(
            forecasts=fcs,
            outcomes=outs,
            overlapping_policy=OverlappingHorizonPolicy.ALLOW_WITH_DEPENDENCE_WARNING,
        )
        assert warned.has_overlapping_horizons is True
        assert RiskBacktestWarningCode.OVERLAPPING_HORIZON_DEPENDENCE in warned.warnings
        var_suppressed = evaluate_var_backtest(
            aligned_series=warned,
            thin_overlapping_for_inference=False,
        )
        assert var_suppressed.inference_suppressed_due_to_overlap is True
        assert var_suppressed.verdict == CalibrationVerdict.INCONCLUSIVE
        es_suppressed = evaluate_es_calibration(
            aligned_series=warned,
            thin_overlapping_for_inference=False,
            bootstrap_resamples=100,
        )
        assert es_suppressed.verdict == CalibrationVerdict.INCONCLUSIVE

        # Thinned automatically during inference when thin_overlapping_for_inference=True
        var_thinned = evaluate_var_backtest(
            aligned_series=warned,
            thin_overlapping_for_inference=True,
        )
        assert var_thinned.non_overlapping_sample_count == 4
        assert var_thinned.inference_suppressed_due_to_overlap is False

    def test_phase_8_and_9_adapters(self) -> None:
        assump = CalculationAssumptions(model_name="BSM", day_count_convention="ACT/365")
        meta = RiskResultMetadata(
            result_id="res_var_1",
            currency="INR",
            status=CalculationStatus.SUCCESS,
            calculation=RiskCalculationMetadata(
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                risk_measure=RiskMeasure.VALUE_AT_RISK,
                confidence_level=Decimal("0.95"),
                horizon=_H1D,
                quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                sample_size=2,
                calculated_at=_T0,
                assumptions=assump,
            ),
        )
        var_res = VarEsResult(
            methodology=RiskMethodology.HISTORICAL_SIMULATION,
            currency="INR",
            confidence_level=Decimal("0.95"),
            horizon=_H1D,
            horizon_years_vol=_H1D.volatility_years,
            horizon_years_calendar=_H1D.calendar_years,
            spot_price=Decimal("22000"),
            baseline_theoretical_value=Decimal("500"),
            var_loss=Decimal("100"),
            expected_shortfall_loss=Decimal("125"),
            quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
            sample_size=2,
            tail_effective_weight=Decimal("0.05"),
            historical_losses=(Decimal("80"), Decimal("125")),
            metadata=meta,
        )
        fc_v = forecast_from_var_es_result(
            result=var_res,
            forecast_id="adp_var",
            model_id="hist_p8",
            target_start_utc=_T0,
            target_end_utc=_T0 + timedelta(days=1),
        )
        assert fc_v.var_loss == Decimal("100")
        assert fc_v.expected_shortfall_loss == Decimal("125")

        mc_meta = RiskResultMetadata(
            result_id="res_mc_1",
            currency="INR",
            status=CalculationStatus.SUCCESS,
            calculation=RiskCalculationMetadata(
                methodology=RiskMethodology.MONTE_CARLO,
                risk_measure=RiskMeasure.VALUE_AT_RISK,
                probability_measure=ProbabilityMeasure.PHYSICAL,
                confidence_level=Decimal("0.95"),
                horizon=_H1D,
                quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                sample_size=100,
                seed=7,
                calculated_at=_T0,
                assumptions=assump,
            ),
        )
        mc_res = MonteCarloRiskResult(
            strategy_id="strat_1",
            underlying_asset_id="NIFTY",
            currency="INR",
            spot_price=Decimal("22000"),
            baseline_theoretical_value=Decimal("500"),
            annualized_drift=Decimal("0"),
            underlying_volatility=Decimal("0.2"),
            horizon=_H1D,
            horizon_years_vol=_H1D.volatility_years,
            horizon_years_calendar=_H1D.calendar_years,
            seed=7,
            requested_paths=100,
            effective_paths=100,
            antithetic=True,
            independent_sample_units=50,
            quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
            confidence_levels=(Decimal("0.95"),),
            var_es_results=(
                EmpiricalVarEsResult(
                    confidence_level=Decimal("0.95"),
                    quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                    sample_size=100,
                    tail_order_index=95,
                    tail_effective_weight=Decimal("0.05"),
                    var_loss=Decimal("95"),
                    expected_shortfall_loss=Decimal("120"),
                    min_loss=Decimal("-200"),
                    max_loss=Decimal("350"),
                ),
            ),
            mean_mtm_pnl=Decimal("0"),
            pnl_std_dev=Decimal("55"),
            standard_error_mean=Decimal("5.5"),
            has_multi_expiry_events=False,
            event_times_calendar_years=(),
            settled_leg_count=0,
            active_horizon_leg_count=1,
            metadata=mc_meta,
        )
        fc_mc = forecast_from_mc_result(
            result=mc_res,
            confidence_level=Decimal("0.95"),
            forecast_id="adp_mc",
            model_id="mc_p8",
            target_start_utc=_T0,
            target_end_utc=_T0 + timedelta(days=1),
        )
        assert fc_mc.predictive_std_dev == Decimal("55")
        assert fc_mc.var_loss == Decimal("95")

        with pytest.raises(RiskBacktestValidationError, match="contains no slice"):
            forecast_from_mc_result(
                result=mc_res,
                confidence_level=Decimal("0.99"),
                forecast_id="adp_mc_miss",
                model_id="mc_p8",
                target_start_utc=_T0,
                target_end_utc=_T0 + timedelta(days=1),
            )

        p_val = PortfolioValuation(
            portfolio_id="port_1",
            base_currency="INR",
            valuation_timestamp=_T0,
            active_position_count=0,
            inactive_position_count=0,
            option_market_value_base=Decimal("500"),
            cash_balance_base=Decimal("1000"),
            total_equity_base=Decimal("1500"),
            total_net_initial_cash_flow_base=Decimal("0"),
            total_unrealized_pnl_base=Decimal("500"),
            asset_exposures=(),
            currency_exposures=(),
            total_dollar_delta_base=Decimal("0"),
            total_vega_base=Decimal("0"),
            total_theta_base=Decimal("0"),
            total_rho_base=Decimal("0"),
            assumptions=assump,
        )
        p_sum = PortfolioRiskSummary(
            portfolio_id="port_1",
            base_currency="INR",
            methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            confidence_level=Decimal("0.95"),
            horizon=_H1D,
            portfolio_var_loss=Decimal("110"),
            portfolio_es_loss=Decimal("140"),
            metadata=RiskResultMetadata(
                result_id="res_port_1",
                currency="INR",
                status=CalculationStatus.SUCCESS,
                calculation=RiskCalculationMetadata(
                    methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
                    risk_measure=RiskMeasure.VALUE_AT_RISK,
                    probability_measure=ProbabilityMeasure.PHYSICAL,
                    confidence_level=Decimal("0.95"),
                    horizon=_H1D,
                    calculated_at=_T0,
                    assumptions=assump,
                ),
            ),
        )
        p_run = PortfolioRiskRunResult(
            summary=p_sum,
            baseline_valuation=p_val,
            baseline_theoretical_total_base=Decimal("500"),
            horizon_years_vol=_H1D.volatility_years,
            horizon_years_calendar=_H1D.calendar_years,
            primary_attribution_kind=PortfolioComponentKind.ASSET,
        )
        fc_port = forecast_from_portfolio_risk_result(
            result=p_run,
            forecast_id="adp_port",
            model_id="port_dn",
            target_start_utc=_T0,
            target_end_utc=_T0 + timedelta(days=1),
        )
        assert fc_port.var_loss == Decimal("110")
        assert fc_port.expected_shortfall_loss == Decimal("140")


class TestStatisticalOraclesVaR:
    def test_exact_pure_decimal_chi2_and_binomial_oracles(self) -> None:
        p_05 = chi2_df1_survival(Decimal("3.841458820694124"))
        p_01 = chi2_df1_survival(Decimal("6.6348966010212145"))
        assert abs(p_05 - Decimal("0.05")) < Decimal("1e-12")
        assert abs(p_01 - Decimal("0.01")) < Decimal("1e-12")
        assert chi2_df1_survival(Decimal("0")) == Decimal("1")
        assert chi2_df2_survival(Decimal("0")) == Decimal("1")
        assert pure_decimal_exp(Decimal("-2500")) == Decimal("0")

        for x_str in ("0", "2", "5.991464547107982", "13.815510557964274"):
            x = Decimal(x_str)
            expected = Decimal(str(math.exp(-float(x) / 2.0)))
            assert abs(chi2_df2_survival(x) - expected) < Decimal("1e-12")

        c4 = binomial_cdf_le(n=250, k=4, p=Decimal("0.01"))
        c5 = binomial_cdf_le(n=250, k=5, p=Decimal("0.01"))
        c9 = binomial_cdf_le(n=250, k=9, p=Decimal("0.01"))
        c10 = binomial_cdf_le(n=250, k=10, p=Decimal("0.01"))
        ref_c4 = sum(math.comb(250, i) * (0.01**i) * (0.99 ** (250 - i)) for i in range(5))
        assert abs(float(c4) - ref_c4) < 1e-12
        assert c4 < Decimal("0.95") <= c5
        assert c9 < Decimal("0.9999") <= c10

        # Upper-half tail flip and boundaries + large-N normal approximation
        assert binomial_cdf_le(n=10, k=-1, p=Decimal("0.5")) == Decimal("0")
        assert binomial_cdf_le(n=10, k=10, p=Decimal("0.5")) == Decimal("1")
        assert abs(
            binomial_cdf_le(n=10, k=8, p=Decimal("0.5")) - Decimal("0.9892578125")
        ) < Decimal("1e-9")
        big_cdf = binomial_cdf_le(n=12_000, k=120, p=Decimal("0.01"))
        assert Decimal("0.45") < big_cdf < Decimal("0.55")

    def test_kupiec_pof_hand_oracle_and_boundaries(self) -> None:
        k_exact = run_kupiec_pof_test(
            sample_count=100, breach_count=5, confidence_level=Decimal("0.95")
        )
        assert k_exact.lr_uc.value == Decimal("0")
        assert k_exact.p_value.value == Decimal("1")
        assert k_exact.rejected_null is False

        k_red = run_kupiec_pof_test(
            sample_count=250, breach_count=12, confidence_level=Decimal("0.99")
        )
        p = 0.01
        phat = 12 / 250
        oracle_lr = 2.0 * (238 * math.log((1 - phat) / (1 - p)) + 12 * math.log(phat / p))
        assert k_red.lr_uc.value is not None
        assert abs(float(k_red.lr_uc.value) - oracle_lr) < 1e-12
        assert k_red.rejected_null is True

        k_zero = run_kupiec_pof_test(
            sample_count=250, breach_count=0, confidence_level=Decimal("0.99")
        )
        oracle_zero = -2.0 * 250.0 * math.log(0.99)
        assert k_zero.lr_uc.value is not None
        assert abs(float(k_zero.lr_uc.value) - oracle_zero) < 1e-12
        assert k_zero.rejected_null is True

        # Large-N asymptotic path (> MAX_BINOMIAL_EXACT_N)
        k_big = run_kupiec_pof_test(
            sample_count=12_000, breach_count=120, confidence_level=Decimal("0.99")
        )
        assert k_big.lr_uc.value == Decimal("0")
        assert k_big.binomial_two_sided_pvalue.value is not None
        assert k_big.binomial_two_sided_pvalue.value > Decimal("0.99")

    def test_kupiec_x_zero_vs_x_n_boundaries(self) -> None:
        k0 = run_kupiec_pof_test(sample_count=60, breach_count=0, confidence_level=Decimal("0.95"))
        assert k0.lr_uc.value is not None
        assert abs(float(k0.lr_uc.value) - (-120.0 * math.log(0.95))) < 1e-12
        assert k0.rejected_null is True

        kn = run_kupiec_pof_test(sample_count=20, breach_count=20, confidence_level=Decimal("0.95"))
        assert kn.lr_uc.value is not None
        assert abs(float(kn.lr_uc.value) - (-40.0 * math.log(0.05))) < 1e-12
        assert kn.rejected_null is True

    def test_christoffersen_clustering_vs_dispersed_and_undefined_cells(self) -> None:
        clustered = [False] * 40 + [True] * 5 + [False] * 55
        ci_clust = run_christoffersen_independence_test(breaches=clustered)
        assert ci_clust.n11 == 4
        assert ci_clust.n10 == 1
        assert ci_clust.n01 == 1
        assert ci_clust.n00 == 93
        assert ci_clust.lr_ind.status == MetricAvailabilityStatus.COMPUTED
        assert ci_clust.rejected_null is True

        kupiec_c = run_kupiec_pof_test(
            sample_count=100, breach_count=5, confidence_level=Decimal("0.95")
        )
        cc_clust = run_conditional_coverage_test(kupiec=kupiec_c, christoffersen_ind=ci_clust)
        assert cc_clust.lr_cc.value == ci_clust.lr_ind.value
        assert cc_clust.lr_cc.value is not None
        assert cc_clust.p_value.value is not None
        assert (
            abs(float(cc_clust.p_value.value) - math.exp(-float(cc_clust.lr_cc.value) / 2.0))
            < 1e-12
        )
        assert cc_clust.rejected_null is True

        dispersed = [i in {10, 30, 50, 70, 90} for i in range(100)]
        ci_disp = run_christoffersen_independence_test(breaches=dispersed)
        assert ci_disp.n11 == 0
        assert ci_disp.rejected_null is False

        # Insufficient transitions (len=2 -> 1 transition)
        ci_tiny = run_christoffersen_independence_test(breaches=[False, True])
        assert ci_tiny.lr_ind.status == MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE

        zero_b = [False] * 50
        ci_zero = run_christoffersen_independence_test(breaches=zero_b)
        assert ci_zero.lr_ind.value is None
        assert ci_zero.lr_ind.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        assert ci_zero.rejected_null is None
        kup_z = run_kupiec_pof_test(
            sample_count=50, breach_count=0, confidence_level=Decimal("0.95")
        )
        cc_zero = run_conditional_coverage_test(kupiec=kup_z, christoffersen_ind=ci_zero)
        assert cc_zero.used_unconditional_fallback is True
        assert cc_zero.lr_cc.value is None
        assert cc_zero.active_p_value == kup_z.p_value.value

    def test_basel_traffic_light_standard_and_generalized_including_large_n(self) -> None:
        assert (
            classify_basel_traffic_light(
                sample_count=250, breach_count=4, confidence_level=Decimal("0.99")
            ).zone
            == BaselTrafficLightZone.GREEN
        )
        assert (
            classify_basel_traffic_light(
                sample_count=250, breach_count=5, confidence_level=Decimal("0.99")
            ).zone
            == BaselTrafficLightZone.YELLOW
        )
        assert (
            classify_basel_traffic_light(
                sample_count=250, breach_count=9, confidence_level=Decimal("0.99")
            ).zone
            == BaselTrafficLightZone.YELLOW
        )
        assert (
            classify_basel_traffic_light(
                sample_count=250, breach_count=10, confidence_level=Decimal("0.99")
            ).zone
            == BaselTrafficLightZone.RED
        )

        gen_g = classify_basel_traffic_light(
            sample_count=250, breach_count=12, confidence_level=Decimal("0.95")
        )
        assert gen_g.is_standard_250_99_rule is False
        assert gen_g.zone == BaselTrafficLightZone.GREEN
        assert (
            classify_basel_traffic_light(
                sample_count=250,
                breach_count=gen_g.green_max_breaches,
                confidence_level=Decimal("0.95"),
            ).zone
            == BaselTrafficLightZone.GREEN
        )
        assert (
            classify_basel_traffic_light(
                sample_count=250,
                breach_count=gen_g.green_max_breaches + 1,
                confidence_level=Decimal("0.95"),
            ).zone
            == BaselTrafficLightZone.YELLOW
        )
        assert (
            classify_basel_traffic_light(
                sample_count=250,
                breach_count=gen_g.yellow_max_breaches + 1,
                confidence_level=Decimal("0.95"),
            ).zone
            == BaselTrafficLightZone.RED
        )

        large_g = classify_basel_traffic_light(
            sample_count=12_000, breach_count=120, confidence_level=Decimal("0.99")
        )
        assert large_g.zone == BaselTrafficLightZone.GREEN

    def test_breach_clustering_durations_and_saturated_warning(self) -> None:
        flags = [False, True, False, False, True, True, False, True]
        summary = compute_breach_clustering(breaches=flags)
        assert summary.breach_count == 4
        assert summary.consecutive_breach_pairs == 1
        assert summary.max_consecutive_breaches == 2
        assert summary.inter_breach_durations == (3, 1, 2)
        assert summary.mean_inter_breach_duration.value == Decimal("2")
        assert summary.min_inter_breach_duration == 1
        assert summary.max_inter_breach_duration == 3

        fcs_sat, outs_sat = _make_pair_inputs(
            count=25,
            var_val=Decimal("10"),
            es_val=Decimal("15"),
            breach_indices=frozenset(range(25)),
        )
        aligned_sat = align_forecasts_and_realized_losses(forecasts=fcs_sat, outcomes=outs_sat)
        res_sat = evaluate_var_backtest(aligned_series=aligned_sat)
        assert RiskBacktestWarningCode.ALL_BREACHES_SATURATED in res_sat.warnings
        assert res_sat.verdict == CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED


class TestExpectedShortfallOracles:
    def test_mcneil_frey_and_acerbi_szekely_exact_oracles(self) -> None:
        fcs, outs = _make_pair_inputs(
            count=100,
            alpha=Decimal("0.95"),
            var_val=Decimal("100"),
            es_val=Decimal("150"),
            breach_indices=frozenset({10, 30, 50, 70, 90}),
            pred_sd=Decimal("20"),
        )
        breach_vals = {
            10: Decimal("135"),
            30: Decimal("145"),
            50: Decimal("150"),
            70: Decimal("155"),
            90: Decimal("165"),
        }
        outs_cal = [
            o.model_copy(update={"realized_pnl": -breach_vals[i], "realized_loss": breach_vals[i]})
            if i in breach_vals
            else o
            for i, o in enumerate(outs)
        ]
        aligned_cal = align_forecasts_and_realized_losses(forecasts=fcs, outcomes=outs_cal)
        es_cal = evaluate_es_calibration(aligned_series=aligned_cal, bootstrap_resamples=300)
        assert es_cal.exceedance_count == 5
        assert es_cal.mcneil_frey.mean_raw_residual.value == Decimal("0")
        assert es_cal.mcneil_frey.t_statistic.value == Decimal("0")
        assert es_cal.mcneil_frey.rejected_null is False
        assert es_cal.acerbi_szekely_z1.z1_statistic.value == Decimal("0")
        assert es_cal.acerbi_szekely_z2.z2_statistic.value == Decimal("0")
        assert es_cal.tail_severity_ratio_es.value == Decimal("1")
        assert es_cal.verdict == CalibrationVerdict.CALIBRATED

        fcs_u, outs_u = _make_pair_inputs(
            count=200,
            alpha=Decimal("0.95"),
            var_val=Decimal("100"),
            es_val=Decimal("150"),
            breach_indices=frozenset({10, 30, 50, 70, 90, 110, 130, 150, 170, 190}),
            pred_sd=Decimal("20"),
        )
        outs_under = [
            o.model_copy(
                update={
                    "realized_pnl": -Decimal("380") - Decimal(i),
                    "realized_loss": Decimal("380") + Decimal(i),
                }
            )
            if i in {10, 30, 50, 70, 90, 110, 130, 150, 170, 190}
            else o
            for i, o in enumerate(outs_u)
        ]
        aligned_under = align_forecasts_and_realized_losses(forecasts=fcs_u, outcomes=outs_under)
        es_under = evaluate_es_calibration(aligned_series=aligned_under, bootstrap_resamples=300)
        assert es_under.mcneil_frey.t_statistic.value is not None
        assert es_under.mcneil_frey.t_statistic.value > Decimal("5")
        assert es_under.mcneil_frey.rejected_null is True
        assert es_under.acerbi_szekely_z1.z1_statistic.value is not None
        assert es_under.acerbi_szekely_z1.z1_statistic.value < Decimal("-1")
        assert es_under.acerbi_szekely_z1.rejected_null is True
        assert es_under.acerbi_szekely_z2.z2_statistic.value is not None
        assert es_under.acerbi_szekely_z2.z2_statistic.value < Decimal("-1")
        assert es_under.acerbi_szekely_z2.rejected_null is True
        assert es_under.verdict == CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED

    def test_insufficient_exceedances_zero_dispersion_and_non_positive_es(self) -> None:
        # Zero exceedances on large expected breach sample triggers overconservative verdict
        fcs_over, outs_over = _make_pair_inputs(
            count=120,
            alpha=Decimal("0.95"),
            var_val=Decimal("1000"),
            es_val=Decimal("1500"),
            breach_indices=frozenset(),
        )
        aligned_over = align_forecasts_and_realized_losses(forecasts=fcs_over, outcomes=outs_over)
        es_over = evaluate_es_calibration(aligned_series=aligned_over, bootstrap_resamples=100)
        assert es_over.verdict == CalibrationVerdict.MISCALIBRATED_OVERCONSERVATIVE

        # Single exceedance -> M < 3 for McNeil-Frey, M < 3 skips Z1 bootstrap
        fcs, outs = _make_pair_inputs(count=40, breach_indices=frozenset({10}))
        aligned_one = align_forecasts_and_realized_losses(forecasts=fcs, outcomes=outs)
        es_one = evaluate_es_calibration(aligned_series=aligned_one)
        assert (
            es_one.mcneil_frey.t_statistic.status
            == MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE
        )
        assert es_one.verdict == CalibrationVerdict.INCONCLUSIVE
        assert RiskBacktestWarningCode.INSUFFICIENT_TAIL_EXCEEDANCES in es_one.warnings

        # Zero dispersion across 3 identical exceedances -> UNDEFINED_ZERO_DENOMINATOR on t-stat
        fcs_zvar, outs_zvar = _make_pair_inputs(
            count=20,
            var_val=Decimal("100"),
            es_val=Decimal("130"),
            breach_indices=frozenset({1, 5, 9}),
            breach_loss=Decimal("160"),
        )
        aligned_zv = align_forecasts_and_realized_losses(forecasts=fcs_zvar, outcomes=outs_zvar)
        mf_zv = run_mcneil_frey_test(
            exceedance_pairs=[p for p in aligned_zv.retained_pairs if p.is_breach],
            bootstrap_resamples=100,
        )
        assert mf_zv.t_statistic.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        assert mf_zv.std_standardized_residual.value == Decimal("0")

        # Zero scale fallback denominator guard (VaR == ES == 0 and pred_sd=None)
        fcs_zscale, outs_zscale = _make_pair_inputs(
            count=10,
            var_val=Decimal("0"),
            es_val=Decimal("0"),
            breach_indices=frozenset({1, 3, 5}),
            breach_loss=Decimal("10"),
            non_breach_loss=Decimal("-5"),
            pred_sd=None,
        )
        aligned_zs = align_forecasts_and_realized_losses(forecasts=fcs_zscale, outcomes=outs_zscale)
        mf_zs = run_mcneil_frey_test(
            exceedance_pairs=[p for p in aligned_zs.retained_pairs if p.is_breach],
            bootstrap_resamples=100,
        )
        assert (
            mf_zs.mean_standardized_residual.status
            == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        )

        # Non-positive ES guard on Z1/Z2 + tiny n < 10 on Z2
        fcs_neg, outs_neg = _make_pair_inputs(
            count=8,
            var_val=Decimal("-10"),
            es_val=Decimal("-5"),
            breach_indices=frozenset({1, 4, 6}),
            breach_loss=Decimal("25"),
            non_breach_loss=Decimal("-20"),
            pred_sd=None,
        )
        aligned_neg = align_forecasts_and_realized_losses(forecasts=fcs_neg, outcomes=outs_neg)
        es_neg = evaluate_es_calibration(aligned_series=aligned_neg, bootstrap_resamples=100)
        assert (
            es_neg.acerbi_szekely_z1.z1_statistic.status
            == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        )
        assert es_neg.acerbi_szekely_z1.mean_residual_fallback.value == Decimal("30")
        assert (
            es_neg.acerbi_szekely_z2.z2_statistic.status
            == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        )
        assert RiskBacktestWarningCode.NON_POSITIVE_ES_RESIDUAL_FALLBACK in es_neg.warnings

        z2_tiny = run_acerbi_szekely_z2_test(
            pairs=aligned_zs.retained_pairs[:5],
            confidence_level=Decimal("0.95"),
            bootstrap_resamples=100,
        )
        assert z2_tiny.z2_statistic.status == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        z1_empty = run_acerbi_szekely_z1_test(exceedance_pairs=[], bootstrap_resamples=100)
        assert (
            z1_empty.z1_statistic.status == MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE
        )
        with pytest.raises(RiskStatisticalError):
            run_acerbi_szekely_z2_test(
                pairs=[],
                confidence_level=Decimal("0.95"),
                bootstrap_resamples=100,
            )


class TestWalkForwardComparisonAndReporting:
    def test_walk_forward_oos_pooling_deduplication_and_fdr(self) -> None:
        fcs, outs = _make_pair_inputs(
            count=120,
            alpha=Decimal("0.95"),
            var_val=Decimal("100"),
            es_val=Decimal("150"),
            breach_indices=frozenset({25, 45, 65, 85, 105}),
        )
        aligned = align_forecasts_and_realized_losses(forecasts=fcs, outcomes=outs)
        f0 = FoldBoundary(
            fold_index=0,
            fold_id="fold_0",
            mode=WalkForwardMode.ROLLING,
            train_start_utc=_T0,
            train_end_utc=_T0 + timedelta(days=20),
            test_start_utc=_T0 + timedelta(days=20),
            test_end_utc=_T0 + timedelta(days=80),
        )
        f1 = FoldBoundary(
            fold_index=1,
            fold_id="fold_1",
            mode=WalkForwardMode.ROLLING,
            train_start_utc=_T0 + timedelta(days=20),
            train_end_utc=_T0 + timedelta(days=60),
            test_start_utc=_T0 + timedelta(days=60),
            test_end_utc=_T0 + timedelta(days=120),
        )
        wf_res = evaluate_walk_forward_risk_validation(
            aligned_series=aligned,
            folds=[f0, f1],
            bootstrap_resamples=200,
        )
        assert len(wf_res.fold_results) == 2
        assert wf_res.pooled_unique_sample_count == 100
        assert wf_res.excluded_overlap_observations >= 1
        assert RiskBacktestWarningCode.MULTIPLE_TESTING_PENALTY_APPLIED in wf_res.warnings

        empty_fold = FoldBoundary(
            fold_index=2,
            fold_id="fold_empty",
            mode=WalkForwardMode.ROLLING,
            train_start_utc=_T0 + timedelta(days=100),
            train_end_utc=_T0 + timedelta(days=150),
            test_start_utc=_T0 + timedelta(days=150),
            test_end_utc=_T0 + timedelta(days=180),
        )
        with pytest.raises(RiskAlignmentError, match="Zero aligned OOS observations"):
            evaluate_walk_forward_risk_validation(
                aligned_series=aligned,
                folds=[empty_fold],
                bootstrap_resamples=100,
            )

        with pytest.raises(RiskAlignmentError, match="Duplicate fold_id"):
            evaluate_walk_forward_risk_validation(
                aligned_series=aligned,
                folds=[f0, f0],
                bootstrap_resamples=100,
            )

    def test_nested_overlapping_horizons_and_zero_mean_loss_comparison(self) -> None:
        # Construct nested variable-duration horizons: [0, 10), [1, 3), [4, 6)
        spans = [(0, 10), (1, 3), (4, 6)]
        fcs_n = [
            RiskForecastRecord(
                forecast_id=f"n_fc_{i}",
                model_id="nested_m",
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                currency="INR",
                confidence_level=Decimal("0.95"),
                horizon=_H1D,
                forecast_timestamp_utc=_T0 + timedelta(days=s),
                target_start_utc=_T0 + timedelta(days=s),
                target_end_utc=_T0 + timedelta(days=e),
                available_at_utc=_T0 + timedelta(days=s),
                var_loss=Decimal("50"),
                expected_shortfall_loss=Decimal("70"),
            )
            for i, (s, e) in enumerate(spans)
        ]
        outs_n = [
            RealizedLossRecord(
                observation_id=f"n_out_{i}",
                currency="INR",
                target_start_utc=_T0 + timedelta(days=s),
                target_end_utc=_T0 + timedelta(days=e),
                outcome_available_at_utc=_T0 + timedelta(days=e),
                realized_pnl=Decimal("0"),
                realized_loss=Decimal("0"),
            )
            for i, (s, e) in enumerate(spans)
        ]
        aligned_nested = align_forecasts_and_realized_losses(
            forecasts=fcs_n,
            outcomes=outs_n,
            overlapping_policy=OverlappingHorizonPolicy.ALLOW_WITH_DEPENDENCE_WARNING,
        )
        assert aligned_nested.has_overlapping_horizons is True
        assert aligned_nested.overlap_pair_count == 2

        # Zero mean_realized_loss inside compare_risk_models -> UNDEFINED_ZERO_DENOMINATOR
        fc_a, out_z = _make_pair_inputs(
            count=20,
            alpha=Decimal("0.95"),
            var_val=Decimal("50"),
            es_val=Decimal("70"),
            breach_indices=frozenset(),
            non_breach_loss=Decimal("0"),
            model_id="m_zero_a",
        )
        fc_b, _ = _make_pair_inputs(
            count=20,
            alpha=Decimal("0.95"),
            var_val=Decimal("80"),
            es_val=Decimal("100"),
            breach_indices=frozenset(),
            non_breach_loss=Decimal("0"),
            model_id="m_zero_b",
        )
        sa = align_forecasts_and_realized_losses(forecasts=fc_a, outcomes=out_z)
        sb = align_forecasts_and_realized_losses(forecasts=fc_b, outcomes=out_z)
        comp_z = compare_risk_models(aligned_models=[sa, sb], bootstrap_resamples=100)
        assert (
            comp_z.rows[0].conservatism_excess_ratio.status
            == MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR
        )

    def test_model_comparison_penalizes_overconservative_zero_breach_model(self) -> None:
        breaches = frozenset({10, 30, 50, 70, 90})
        fc_cal, outs = _make_pair_inputs(
            count=100,
            alpha=Decimal("0.95"),
            var_val=Decimal("100"),
            es_val=Decimal("155"),
            breach_indices=breaches,
            breach_loss=Decimal("155"),
            non_breach_loss=Decimal("20"),
            model_id="calibrated_hs",
            methodology=RiskMethodology.HISTORICAL_SIMULATION,
        )
        fc_inf, _ = _make_pair_inputs(
            count=100,
            alpha=Decimal("0.95"),
            var_val=Decimal("10000"),
            es_val=Decimal("12000"),
            breach_indices=breaches,
            model_id="inflated_zero_breach",
            methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
        )
        fc_bad, _ = _make_pair_inputs(
            count=100,
            alpha=Decimal("0.95"),
            var_val=Decimal("15"),
            es_val=Decimal("25"),
            breach_indices=breaches,
            model_id="undercalibrated_dn",
            methodology=RiskMethodology.MONTE_CARLO,
        )
        s_cal = align_forecasts_and_realized_losses(forecasts=fc_cal, outcomes=outs)
        s_inf = align_forecasts_and_realized_losses(forecasts=fc_inf, outcomes=outs)
        s_bad = align_forecasts_and_realized_losses(forecasts=fc_bad, outcomes=outs)

        comp = compare_risk_models(
            aligned_models=[s_inf, s_bad, s_cal],
            bootstrap_resamples=200,
        )
        assert comp.top_calibrated_model_id == "calibrated_hs"
        assert comp.rows[0].model_id == "calibrated_hs"
        assert comp.rows[0].rank == 1
        inflated_row = next(r for r in comp.rows if r.model_id == "inflated_zero_breach")
        assert inflated_row.is_overconservative_zero_breach is True
        assert inflated_row.is_statistically_calibrated is False
        assert inflated_row.rank > comp.rows[0].rank

        # Mismatched calendar and duplicate model_id validation checks
        with pytest.raises(RiskAlignmentError, match="Duplicate model_id"):
            compare_risk_models(aligned_models=[s_cal, s_cal], bootstrap_resamples=100)
        fc_usd, out_usd = _make_pair_inputs(
            count=100, alpha=Decimal("0.95"), currency="USD", model_id="usd_mod"
        )
        s_usd = align_forecasts_and_realized_losses(forecasts=fc_usd, outcomes=out_usd)
        with pytest.raises(RiskAlignmentError, match="currency USD"):
            compare_risk_models(aligned_models=[s_cal, s_usd], bootstrap_resamples=100)

    def test_multi_confidence_horizon_and_report_sha256_tamper_verification(
        self, tmp_path: Path
    ) -> None:
        fc95, out95 = _make_pair_inputs(
            count=40, alpha=Decimal("0.95"), breach_indices=frozenset({5, 25})
        )
        fc99, _ = _make_pair_inputs(
            count=40,
            alpha=Decimal("0.99"),
            var_val=Decimal("180"),
            es_val=Decimal("220"),
            breach_indices=frozenset(),
            model_id="hist_sim",
        )
        fc99 = [f.model_copy(update={"forecast_id": f"{f.forecast_id}_99"}) for f in fc99]
        slices = evaluate_multi_confidence_horizon_risk(
            forecasts=fc95 + fc99,
            outcomes=out95,
            bootstrap_resamples=200,
        )
        assert len(slices) == 2
        assert slices[0][0].confidence_level == Decimal("0.95")
        assert slices[1][0].confidence_level == Decimal("0.99")

        report = generate_empirical_risk_validation_report(
            report_id="rpt_109",
            created_at_utc=_T0 + timedelta(days=60),
            var_results=[s[1] for s in slices],
            es_results=[s[2] for s in slices],
            metadata={"env": "test"},
        )
        assert len(report.report_sha256) == 64
        json_str = serialize_risk_validation_report_json(report)
        assert "report_sha256" in json_str

        out_file = save_risk_validation_report_json(report, tmp_path / "risk_report.json")
        reloaded = load_risk_validation_report_json(out_file)
        assert reloaded == report

        tampered_obj = json.loads(out_file.read_text(encoding="utf-8"))
        tampered_obj["model_id"] = "tampered_model"
        out_file.write_text(json.dumps(tampered_obj), encoding="utf-8")
        with pytest.raises(RiskBacktestPersistenceError, match="SHA-256 tamper mismatch"):
            load_risk_validation_report_json(out_file)

        corrupt_file = tmp_path / "corrupt.json"
        corrupt_file.write_text("{bad json", encoding="utf-8")
        with pytest.raises(RiskBacktestPersistenceError):
            load_risk_validation_report_json(corrupt_file)

        with pytest.raises(RiskBacktestPersistenceError, match="does not exist"):
            load_risk_validation_report_json(tmp_path / "missing_report.json")

        with pytest.raises(RiskBacktestPersistenceError):
            save_risk_validation_report_json(report, tmp_path / ".." / "escape.json")

        with pytest.raises(RiskBacktestResourceLimitError):
            run_kupiec_pof_test(
                sample_count=300_000,
                breach_count=1,
                confidence_level=Decimal("0.95"),
            )


class TestDefensiveGuardsAndCoverage:
    def test_common_validators_and_resource_bounds(self) -> None:
        assert chi2_df1_survival(Decimal("-1")) == Decimal("1")
        assert chi2_df2_survival(Decimal("-1")) == Decimal("1")
        with pytest.raises(RiskStatisticalError):
            binomial_cdf_le(n=0, k=0, p=Decimal("0.5"))
        with pytest.raises(RiskStatisticalError):
            binomial_cdf_le(n=10, k=1, p=Decimal("1"))

        with pytest.raises(PydanticValidationError):
            RealizedLossRecord(
                observation_id="obs_bad_utc",
                currency="INR",
                target_start_utc=datetime(1960, 1, 1, tzinfo=UTC),
                target_end_utc=datetime(1960, 1, 2, tzinfo=UTC),
                outcome_available_at_utc=datetime(1960, 1, 2, tzinfo=UTC),
                realized_pnl=Decimal("0"),
                realized_loss=Decimal("0"),
            )

        oversized_dec = Decimal("1." + "0" * 520 + "1")
        with pytest.raises(RiskBacktestResourceLimitError):
            RealizedLossRecord(
                observation_id="obs_big_prec",
                currency="INR",
                target_start_utc=_T0,
                target_end_utc=_T0 + timedelta(days=1),
                outcome_available_at_utc=_T0 + timedelta(days=1),
                realized_pnl=-oversized_dec,
                realized_loss=oversized_dec,
            )

        with pytest.raises(RiskStatisticalError):
            run_christoffersen_independence_test(breaches=[1])  # type: ignore[list-item]

    def test_alignment_quarantine_stale_outcome_and_comparison_mismatches(self) -> None:
        fcs, outs = _make_pair_inputs(count=4, alpha=Decimal("0.95"), breach_indices=frozenset({1}))
        # Stale outcome triggers STALE_OR_CORRUPT_FORECAST exclusion under quarantine
        stale_outs = [
            outs[0].model_copy(update={"quality_status": DataQualityStatus.STALE}),
            *outs[1:],
        ]
        res = align_forecasts_and_realized_losses(
            forecasts=fcs,
            outcomes=stale_outs,
            failure_policy=RiskAlignmentFailurePolicy.QUARANTINE_WITH_AUDIT,
        )
        assert len(res.retained_pairs) == 3
        assert any(
            e.reason == RiskExclusionReason.STALE_OR_CORRUPT_FORECAST for e in res.excluded_records
        )

        # Duplicate outcome window check
        dup_out = outs[0].model_copy(update={"observation_id": "dup_window_out"})
        with pytest.raises(RiskAlignmentError, match="Ambiguous duplicate outcome window"):
            align_forecasts_and_realized_losses(forecasts=fcs, outcomes=[*outs, dup_out])

        # Mixed series model / horizon errors
        f_other = fcs[1].model_copy(update={"model_id": "other_model"})
        with pytest.raises(RiskAlignmentError, match="Mixed model/methodology"):
            align_forecasts_and_realized_losses(forecasts=[fcs[0], f_other], outcomes=outs)

        f_alpha = fcs[1].model_copy(update={"confidence_level": Decimal("0.99")})
        with pytest.raises(RiskAlignmentError, match="Mixed confidence_level"):
            align_forecasts_and_realized_losses(forecasts=[fcs[0], f_alpha], outcomes=outs)

        # Model comparison horizon / confidence / basis / count errors
        fc99, out99 = _make_pair_inputs(count=4, alpha=Decimal("0.99"), model_id="m99")
        s99 = align_forecasts_and_realized_losses(forecasts=fc99, outcomes=out99)
        s95 = align_forecasts_and_realized_losses(forecasts=fcs, outcomes=outs)
        with pytest.raises(RiskBacktestValidationError, match="at least 2"):
            compare_risk_models(aligned_models=[s95])
        with pytest.raises(RiskAlignmentError, match="confidence"):
            compare_risk_models(aligned_models=[s95, s99])

        # Empty var_results in report generation rejected
        with pytest.raises(RiskBacktestValidationError):
            generate_empirical_risk_validation_report(
                report_id="empty",
                created_at_utc=_T0,
                var_results=[],
                es_results=[],
            )

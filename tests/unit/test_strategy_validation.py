"""Unit, causality, statistical, anti-forgery & empirical tests for Stage 12.7 Validation."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from backtesting.analytics.enums import FrictionSweepMode, MetricAvailabilityStatus
from backtesting.analytics.models import (
    FrictionScenarioResult,
    FrictionSweepComparisonResult,
    MetricValue,
)
from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.risk_validation.alignment import align_forecasts_and_realized_losses
from backtesting.risk_validation.enums import CalibrationVerdict, RealizedLossBasis
from backtesting.risk_validation.es_tests import evaluate_es_calibration
from backtesting.risk_validation.models import RealizedLossRecord, RiskForecastRecord
from backtesting.risk_validation.var_tests import evaluate_var_backtest
from backtesting.validation.enums import (
    EmbargoMode,
    FoldPartitionRole,
    HoldoutLifecycleState,
    OverlapBoundaryMode,
    SelectionTieBreakPolicy,
    ValidationWarningCode,
    WalkForwardMode,
)
from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.holdout import HoldoutRegistry, create_holdout_specification
from backtesting.validation.models import (
    EmbargoConfig,
    InformationInterval,
    LockedHoldoutReceipt,
    ParameterSelectionHistory,
    SelectionCriterionConfig,
    SelectionTrialRecord,
    TemporalObservation,
    WalkForwardConfig,
)
from core.enums import (
    AssetCategory,
    BarInterval,
    DataQualityStatus,
    ExerciseStyle,
    HorizonDayCount,
    OptionType,
    RiskMethodology,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.models.risk import RiskHorizon
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.historical.sqlite_store import SQLiteHistoricalStore
from ml.monitoring.enums import MonitoringAlertSeverity
from ml.regimes.enums import CanonicalRegimeLabel
from ml.registry.enums import ModelLifecycleState
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from strategy.enums import (
    EpistemicOriginTag,
    MarketContextStatus,
    OperatingMode,
    StrategyBenchmarkRole,
    StrategyFamily,
    StrategyValidationVerdict,
    ValidationDimension,
    ValidationEvidenceStatus,
)
from strategy.exceptions import StrategyDataProvenanceError, StrategyValidationError
from strategy.models import (
    BenchmarkDifferentialResult,
    CalibrationEvidenceSpec,
    ChainContractQuote,
    ChainQuoteUniverse,
    MarketContextSnapshot,
    ModelProvenanceSummary,
    ProvenanceAttestation,
    RecommendationEligibilityResult,
    RepositoryDataAvailabilityReport,
    SpreadStressScenarioRecord,
    StrategyValidationConfig,
    StrategyValidationReport,
    StrategyValidationRequest,
    ValidationDimensionRecord,
    compute_strategy_validation_report_checksum,
)
from strategy.validation import (
    assess_empirical_data_availability,
    build_spread_widened_chain_universe,
    build_spread_widened_counterfactual,
    compute_centered_block_bootstrap_excess_pvalue,
    validate_strategy_evidence,
)

_SHA = "a" * 64
_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_ZERO = Decimal("0")
_ONE = Decimal("1")


def _build_full_synthetic_validation_inputs(
    *,
    num_days: int = 120,
    num_cycles: int = 60,
    is_synthetic: bool = True,
    candidate_daily_ret: Decimal = Decimal("0.0040"),
    benchmark_daily_ret: Decimal = Decimal("0.0005"),
    availability: RepositoryDataAvailabilityReport | None = None,
) -> tuple[StrategyValidationRequest, list[TemporalObservation]]:
    start_day = date(2024, 1, 1)
    daily_c: list[tuple[date, Decimal]] = []
    daily_b1: list[tuple[date, Decimal]] = []
    daily_b2: list[tuple[date, Decimal]] = []
    obs_list: list[TemporalObservation] = []

    for i in range(num_days):
        d = start_day + timedelta(days=i)
        # Small deterministic pseudo-variation so sample variance > 0 without numpy
        wiggle = Decimal(str((i * 7) % 11 - 5)) * Decimal("0.0001")
        daily_c.append((d, candidate_daily_ret + wiggle))
        daily_b1.append((d, benchmark_daily_ret + wiggle * Decimal("0.2")))
        daily_b2.append((d, benchmark_daily_ret + Decimal("0.0001") + wiggle * Decimal("0.2")))
        ts_obs = datetime(d.year, d.month, d.day, 10, 0, tzinfo=UTC)
        obs_list.append(
            TemporalObservation(
                sample_id=f"obs_{i:04d}",
                observation_timestamp_utc=ts_obs,
                signal_timestamp_utc=ts_obs,
                decision_timestamp_utc=ts_obs,
                entry_timestamp_utc=ts_obs + timedelta(minutes=5),
                exit_timestamp_utc=ts_obs + timedelta(hours=4),
                label_available_at_utc=ts_obs + timedelta(hours=5),
                information_interval=InformationInterval(
                    start_utc=ts_obs,
                    end_utc=ts_obs + timedelta(hours=5),
                    interval_label="trade_span",
                ),
            )
        )

    h_start = obs_list[-20].observation_timestamp_utc
    h_end = obs_list[-1].label_available_at_utc + timedelta(days=1)

    wf_cfg = WalkForwardConfig(
        validation_id="wf_strat_val",
        mode=WalkForwardMode.ROLLING,
        overlap_boundary_mode=OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
        train_window_seconds=20 * 86_400,
        validation_window_seconds=10 * 86_400,
        test_window_seconds=10 * 86_400,
        step_seconds=10 * 86_400,
        pre_eval_purge_gap_seconds=86_400,
        embargo=EmbargoConfig(mode=EmbargoMode.FIXED_DURATION, embargo_duration_seconds=86_400),
        holdout_start_utc=h_start,
        max_folds=10,
        min_train_observations=5,
        min_validation_observations=2,
        min_test_observations=2,
    )
    schedule = generate_walk_forward_folds(observations=obs_list, config=wf_cfg)

    dev_obs = [o for o in obs_list if o.observation_timestamp_utc < h_start]
    hold_obs = [o for o in obs_list if o.observation_timestamp_utc >= h_start]
    h_spec = create_holdout_specification(
        holdout_id="hold_strat_1",
        dataset_version="ds_v1",
        dev_observations=dev_obs,
        holdout_observations=hold_obs,
        dev_cutoff_utc=dev_obs[-1].label_available_at_utc,
        holdout_start_utc=h_start,
        holdout_end_utc=h_end,
        selected_candidate_id="bull_call_spread_v1",
        selected_parameters={"delta": "0.30"},
        protocol_payload={"horizon": 7},
    )
    reg = HoldoutRegistry(h_spec, created_clock_utc=h_end)
    _, receipt = reg.evaluate_once(
        candidate_id="bull_call_spread_v1",
        parameters={"delta": "0.30"},
        protocol_payload={"horizon": 7},
        holdout_observations=hold_obs,
        evaluator=lambda _obs: {"net_return": "0.05"},
        clock_utc=h_end,
    )

    # Phase 10.9 aligned risk series -> run real VaR and ES tests
    forecasts: list[RiskForecastRecord] = []
    realized: list[RealizedLossRecord] = []
    for k in range(60):
        t_start = _T0 + timedelta(days=k)
        t_end = t_start + timedelta(days=1)
        forecasts.append(
            RiskForecastRecord(
                forecast_id=f"rf_{k}",
                model_id="risk_v1",
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                currency="INR",
                confidence_level=Decimal("0.95"),
                horizon=RiskHorizon(value=_ONE, day_count=HorizonDayCount.TRADING_252),
                forecast_timestamp_utc=t_start,
                target_start_utc=t_start,
                target_end_utc=t_end,
                available_at_utc=t_start,
                var_loss=Decimal("1000"),
                expected_shortfall_loss=Decimal("1500"),
                baseline_portfolio_value=Decimal("100000"),
                predictive_std_dev=Decimal("500"),
                horizon_pnl_basis=RealizedLossBasis.HYPOTHETICAL_CLEAN,
            )
        )
        # 3 clean breaches around ES=1500 (~5% of 60 -> calibrated Kupiec + Acerbi Z1/Z2!)
        loss_val = Decimal("1500") if k in (10, 30, 50) else Decimal("200")
        realized.append(
            RealizedLossRecord(
                observation_id=f"rl_{k}",
                currency="INR",
                target_start_utc=t_start,
                target_end_utc=t_end,
                outcome_available_at_utc=t_end,
                realized_pnl=-loss_val,
                realized_loss=loss_val,
                loss_basis=RealizedLossBasis.HYPOTHETICAL_CLEAN,
            )
        )
    aligned = align_forecasts_and_realized_losses(forecasts=forecasts, outcomes=realized)
    var_res = evaluate_var_backtest(aligned_series=aligned)
    es_res = evaluate_es_calibration(aligned_series=aligned, bootstrap_resamples=100, seed=42)

    avail = availability or RepositoryDataAvailabilityReport(
        assessment_timestamp_utc=_T0,
        has_observed_underlying_bars=not is_synthetic,
        observed_underlying_bar_count=0 if is_synthetic else 1500,
        has_observed_option_chains=not is_synthetic,
        observed_option_chain_count=0 if is_synthetic else 1500,
        has_fee_schedules=True,
        has_margin_schedules=True,
        has_valid_empirical_calibration=not is_synthetic,
        has_valid_ml_artifacts=True,
        is_empirical_ready=not is_synthetic,
        missing_datasets=(
            ("historical_nse_underlying_ohlcv_bars", "historical_nse_l1_option_chains")
            if is_synthetic
            else ()
        ),
        disclosure=(
            "Empirical observed datasets verified."
            if not is_synthetic
            else "Synthetic test fixture harness; missing real NSE historical archives."
        ),
    )

    fold_rets = {f.boundary.fold_id: Decimal("0.04") for f in schedule.folds}
    mv_prov = (
        ModelProvenanceSummary(
            target_key="fwd_dir_5p",
            model_id="dir_model",
            version_id="1.0.0",
            lifecycle_state=ModelLifecycleState.PROMOTED,
            is_synthetic_data=is_synthetic,
            source_data_origins=(
                (DataOrigin.SYNTHETIC,) if is_synthetic else (DataOrigin.OBSERVED,)
            ),
            validation_report_id="vr_1",
            validation_verdict=(
                ValidationVerdict.SYNTHETIC_FIXTURE_ONLY if is_synthetic else ValidationVerdict.PASS
            ),
            empirical_status=(
                EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
                if is_synthetic
                else EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            ),
            monitoring_report_id="mr_1",
            monitoring_status=MonitoringAlertSeverity.NORMAL,
            monitoring_as_of_utc=_T0,
        ),
    )

    req = StrategyValidationRequest(
        validation_id="val_test_01",
        strategy_family=StrategyFamily.BULL_CALL_SPREAD,
        operating_mode=(
            OperatingMode.SYNTHETIC_RESEARCH if is_synthetic else OperatingMode.HISTORICAL_BACKTEST
        ),
        as_of_utc=h_end,
        validation_config=StrategyValidationConfig(
            min_sample_days=min(num_days, 100),
            min_non_overlapping_cycles=min(num_cycles, 50),
            min_oos_folds=min(len(schedule.folds), 4),
            min_distinct_regimes=2,
            bootstrap_resamples=80,
        ),
        data_availability=avail,
        walk_forward_schedule=schedule,
        observations=tuple(obs_list),
        oos_daily_returns=tuple(daily_c),
        benchmark_daily_returns={
            StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE: tuple(daily_b1),
            StrategyBenchmarkRole.B2_REGIME_HYSTERESIS_RULE: tuple(daily_b2),
        },
        oos_cycle_returns=tuple(Decimal("0.015") for _ in range(num_cycles)),
        fold_oos_returns=fold_rets,
        regime_oos_returns={
            CanonicalRegimeLabel.LOW_VOLATILITY: (Decimal("0.02"), Decimal("0.01")),
            CanonicalRegimeLabel.NORMAL_VOLATILITY: (Decimal("0.015"), Decimal("0.01")),
        },
        var_backtest_result=var_res,
        es_calibration_result=es_res,
        friction_sweep_result=FrictionSweepComparisonResult(
            sweep_id="sw_pass_1",
            baseline_scenario_id="base_1x",
            sweep_mode=FrictionSweepMode.FULL_RESIMULATION,
            scenario_results=(
                FrictionScenarioResult(
                    scenario_id="base_1x",
                    spec_sha256=_SHA,
                    sweep_mode=FrictionSweepMode.FULL_RESIMULATION,
                    filled_orders=20,
                    unfilled_or_rejected_orders=0,
                    total_gross_turnover=Decimal("200000"),
                    total_fees_and_taxes=Decimal("500"),
                    total_slippage_and_impact_cost=Decimal("400"),
                    net_realized_pnl=Decimal("12000"),
                    total_pnl=Decimal("12000"),
                    cumulative_twr_return=MetricValue(
                        metric_name="cum_twr",
                        value=Decimal("0.12"),
                        status=MetricAvailabilityStatus.COMPUTED,
                        unit="ratio",
                        formula="twr",
                    ),
                    max_drawdown_fraction=MetricValue(
                        metric_name="mdd",
                        value=Decimal("0.04"),
                        status=MetricAvailabilityStatus.COMPUTED,
                        unit="ratio",
                        formula="mdd",
                    ),
                    delta_total_pnl_vs_baseline=_ZERO,
                    delta_fees_vs_baseline=_ZERO,
                    delta_turnover_vs_baseline=_ZERO,
                    account_sha256=_SHA,
                ),
                FrictionScenarioResult(
                    scenario_id="stress_1_5x",
                    spec_sha256=_SHA,
                    sweep_mode=FrictionSweepMode.FULL_RESIMULATION,
                    filled_orders=20,
                    unfilled_or_rejected_orders=0,
                    total_gross_turnover=Decimal("200000"),
                    total_fees_and_taxes=Decimal("750"),
                    total_slippage_and_impact_cost=Decimal("600"),
                    net_realized_pnl=Decimal("10500"),
                    total_pnl=Decimal("10500"),
                    cumulative_twr_return=MetricValue(
                        metric_name="cum_twr",
                        value=Decimal("0.105"),
                        status=MetricAvailabilityStatus.COMPUTED,
                        unit="ratio",
                        formula="twr",
                    ),
                    max_drawdown_fraction=MetricValue(
                        metric_name="mdd",
                        value=Decimal("0.05"),
                        status=MetricAvailabilityStatus.COMPUTED,
                        unit="ratio",
                        formula="mdd",
                    ),
                    delta_total_pnl_vs_baseline=Decimal("-1500"),
                    delta_fees_vs_baseline=Decimal("250"),
                    delta_turnover_vs_baseline=_ZERO,
                    account_sha256=_SHA,
                ),
            ),
            fragile_to_execution_costs=False,
            comparison_sha256=_SHA,
        ),
        spread_stress_results=(
            SpreadStressScenarioRecord(
                scenario_label="baseline_1.0x",
                spread_multiplier=Decimal("1.0"),
                candidate_count_generated=4,
                eligible_count=2,
                mean_net_ev=Decimal("1500"),
                mean_net_roc=Decimal("0.15"),
            ),
            SpreadStressScenarioRecord(
                scenario_label="stressed_1.5x",
                spread_multiplier=Decimal("1.5"),
                candidate_count_generated=4,
                eligible_count=2,
                mean_net_ev=Decimal("1100"),
                mean_net_roc=Decimal("0.11"),
            ),
        ),
        holdout_receipt=receipt,
        holdout_net_return=Decimal("0.05"),
        holdout_sharpe=Decimal("1.20"),
        ml_provenance=mv_prov,
        data_origins=((DataOrigin.SYNTHETIC,) if is_synthetic else (DataOrigin.OBSERVED,)),
        epistemic_origins=(
            (EpistemicOriginTag.SYNTHETIC_TEST,)
            if is_synthetic
            else (EpistemicOriginTag.OBSERVED_L1,)
        ),
        is_synthetic_data=is_synthetic,
        num_trials_tested=3,
        trial_sharpe_variance=Decimal("0.001"),
        max_drawdown_observed=Decimal("0.08"),
    )
    return req, obs_list


class TestStage127ValidationFoundation:
    """Comprehensive tests for validation verdicts, leakage, spread widening & anti-forgery."""

    def test_repository_empirical_availability_is_honest_about_missing_data(self) -> None:
        rep_empty = assess_empirical_data_availability(
            as_of_utc=_T0,
            observed_underlying_bar_count=0,
            observed_option_chain_count=0,
            fee_schedule_count=0,
            margin_schedule_count=0,
            data_origins=(DataOrigin.SYNTHETIC,),
        )
        assert rep_empty.is_empirical_ready is False
        assert "historical_nse_underlying_ohlcv_bars" in rep_empty.missing_datasets
        assert "historical_nse_l1_option_chains" in rep_empty.missing_datasets
        assert "non_synthetic_observed_data_origin_required" in rep_empty.missing_datasets

        # Even non-zero bar counts from synthetic origins must NOT mark empirical ready
        rep_synth_counts = assess_empirical_data_availability(
            as_of_utc=_T0,
            observed_underlying_bar_count=2000,
            observed_option_chain_count=2000,
            fee_schedule_count=1,
            margin_schedule_count=1,
            data_origins=(DataOrigin.SYNTHETIC,),
        )
        assert rep_synth_counts.is_empirical_ready is False
        assert rep_synth_counts.has_observed_underlying_bars is False

    def test_spread_widened_chain_universe_widens_around_mid_and_updates_checksum(self) -> None:
        c = OptionContract(
            contract_id="NIFTY26MAY24000CE",
            underlying_asset_id="NIFTY",
            option_type=OptionType.CALL,
            strike_price=Decimal("24000"),
            expiration_date=date(2026, 5, 28),
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH,
            multiplier=Decimal("25"),
            currency="INR",
        )
        asset = UnderlyingAsset(
            asset_id="NIFTY",
            symbol="NIFTY",
            display_name="NIFTY 50 Index",
            category=AssetCategory.INDEX,
            exchange="NSE",
            currency="INR",
        )
        hq = HistoricalOptionQuote(
            canonical_instrument_id="NIFTY26MAY24000CE",
            currency="INR",
            bid=Decimal("99.00"),
            ask=Decimal("101.00"),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
            last_price=Decimal("100.00"),
            volume=Decimal("1000"),
            open_interest=Decimal("10000"),
            quote_timestamp_utc=_T0,
            observation_timestamp_utc=_T0,
            available_at_utc=_T0,
            session_status=TradingSessionStatus.REGULAR,
            quality_status=DataQualityStatus.VALID,
            provenance=HistoricalDataProvenance(source="nse_l1", data_origin=DataOrigin.OBSERVED),
        )
        cu = ChainQuoteUniverse(
            underlying_asset=asset,
            valuation_timestamp=_T0,
            retrieved_at=_T0,
            risk_free_rate=Decimal("0.06"),
            entries=(
                ChainContractQuote(
                    contract=c,
                    historical_quote=hq,
                    quote_grade=HistoricalDataGrade.GOLD,
                    data_quality=DataQualityStatus.VALID,
                    bsm_implied_vol=Decimal("0.18"),
                    bsm_delta=Decimal("0.50"),
                ),
            ),
            universe_checksum_sha256=_SHA,
        )
        widened = build_spread_widened_chain_universe(cu, spread_multiplier=Decimal("1.5"))
        w_hq = widened.entries[0].historical_quote
        assert w_hq.bid == Decimal("98.50")
        assert w_hq.ask == Decimal("101.50")
        assert widened.universe_checksum_sha256 != cu.universe_checksum_sha256
        with pytest.raises(StrategyValidationError):
            build_spread_widened_chain_universe(cu, spread_multiplier=Decimal("0.5"))

    def test_synthetic_data_never_achieves_empirically_validated_and_separates_dimensions(
        self,
    ) -> None:
        req, _ = _build_full_synthetic_validation_inputs(is_synthetic=True)
        rep = validate_strategy_evidence(req)
        assert rep.verdict == StrategyValidationVerdict.SYNTHETIC_FIXTURE_ONLY
        assert rep.empirical_status == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        assert rep.is_synthetic is True
        assert (
            rep.dimension_assessments[ValidationDimension.MATHEMATICAL_CORRECTNESS].status
            == ValidationEvidenceStatus.VERIFIED_PASSED
        )
        assert (
            rep.dimension_assessments[ValidationDimension.HISTORICAL_EMPIRICAL_PERFORMANCE].status
            == ValidationEvidenceStatus.SYNTHETIC_ONLY
        )
        assert (
            rep.dimension_assessments[ValidationDimension.REAL_WORLD_PROFITABILITY].status
            == ValidationEvidenceStatus.UNAVAILABLE_EVIDENCE
        )

        # True non-synthetic empirical run succeeds ONLY when every empirical gate holds
        req_obs, _ = _build_full_synthetic_validation_inputs(is_synthetic=False)
        rep_obs = validate_strategy_evidence(req_obs)
        assert rep_obs.verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED
        assert (
            rep_obs.empirical_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        )
        assert (
            rep_obs.dimension_assessments[ValidationDimension.STATISTICAL_RELIABILITY].status
            == ValidationEvidenceStatus.VERIFIED_PASSED
        )
        # REAL_WORLD_PROFITABILITY still NEVER marked VERIFIED_PASSED!
        assert (
            rep_obs.dimension_assessments[ValidationDimension.REAL_WORLD_PROFITABILITY].status
            == ValidationEvidenceStatus.UNAVAILABLE_EVIDENCE
        )

    def test_leakage_insufficient_friction_tail_ml_holdout_and_benchmark_failures(self) -> None:
        req_base, _ = _build_full_synthetic_validation_inputs(is_synthetic=True)

        # 1. Causal clock overflow / validation window reuse -> FAIL_LEAKAGE_DETECTED
        req_leak = req_base.model_copy(
            update={
                "causal_clock_utc": _T0 + timedelta(hours=2),
                "expected_causal_cutoff_utc": _T0,
            }
        )
        rep_leak = validate_strategy_evidence(req_leak)
        assert rep_leak.verdict == StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED
        assert rep_leak.leakage_detected is True

        # Validation reuse warning -> FAIL_LEAKAGE_DETECTED
        bad_hist = ParameterSelectionHistory(
            selection_id="sel_reused",
            total_candidates_tested=1,
            validation_window_eval_counts={"w0": 26},
            trials=(
                SelectionTrialRecord(
                    trial_index=0,
                    fold_id="f0",
                    candidate_id="c1",
                    eval_partition_role=FoldPartitionRole.VALIDATION,
                    eval_window_key="w0",
                    score=Decimal("1.0"),
                    observation_count=10,
                    accepted=True,
                ),
            ),
            winning_candidate_id="c1",
            winning_score=Decimal("1.0"),
            criterion=SelectionCriterionConfig(
                metric_name="sharpe",
                higher_is_better=True,
                tie_break_policy=SelectionTieBreakPolicy.FIRST_LEXICOGRAPHIC_ID,
            ),
            warnings=(ValidationWarningCode.VALIDATION_WINDOW_REUSED,),
            selection_sha256=_SHA,
        )
        rep_reuse = validate_strategy_evidence(
            req_base.model_copy(update={"selection_history": bad_hist})
        )
        assert rep_reuse.verdict == StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED

        # 2. Insufficient sample size (< 20 days -> p-value is None, never fabricated!)
        small_diff = compute_centered_block_bootstrap_excess_pvalue(
            benchmark_role=StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE,
            candidate_daily_returns=req_base.oos_daily_returns[:10],
            benchmark_daily_returns=req_base.benchmark_daily_returns[
                StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE
            ][:10],
        )
        assert small_diff.one_sided_p_value is None
        assert small_diff.insufficient_sample_reason is not None

        rep_small = validate_strategy_evidence(
            req_base.model_copy(
                update={
                    "oos_daily_returns": req_base.oos_daily_returns[:15],
                    "oos_cycle_returns": req_base.oos_cycle_returns[:5],
                }
            )
        )
        assert rep_small.verdict == StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA

        # 3. Friction fragility -> FAIL_FRICTION_FRAGILE
        fragile_sweep = FrictionSweepComparisonResult(
            sweep_id="sw_1",
            baseline_scenario_id="base",
            sweep_mode=FrictionSweepMode.FULL_RESIMULATION,
            scenario_results=(
                FrictionScenarioResult(
                    scenario_id="base",
                    spec_sha256=_SHA,
                    sweep_mode=FrictionSweepMode.FULL_RESIMULATION,
                    filled_orders=10,
                    unfilled_or_rejected_orders=0,
                    total_gross_turnover=Decimal("100000"),
                    total_fees_and_taxes=Decimal("500"),
                    total_slippage_and_impact_cost=Decimal("500"),
                    net_realized_pnl=Decimal("-100"),
                    total_pnl=Decimal("-100"),
                    cumulative_twr_return=MetricValue(
                        metric_name="cum_twr",
                        value=Decimal("-0.01"),
                        status=MetricAvailabilityStatus.COMPUTED,
                        unit="ratio",
                        formula="twr",
                    ),
                    max_drawdown_fraction=MetricValue(
                        metric_name="mdd",
                        value=Decimal("0.05"),
                        status=MetricAvailabilityStatus.COMPUTED,
                        unit="ratio",
                        formula="mdd",
                    ),
                    delta_total_pnl_vs_baseline=_ZERO,
                    delta_fees_vs_baseline=_ZERO,
                    delta_turnover_vs_baseline=_ZERO,
                    account_sha256=_SHA,
                ),
            ),
            fragile_to_execution_costs=True,
            comparison_sha256=_SHA,
        )
        rep_fric = validate_strategy_evidence(
            req_base.model_copy(update={"friction_sweep_result": fragile_sweep})
        )
        assert rep_fric.verdict == StrategyValidationVerdict.FAIL_FRICTION_FRAGILE

        # 4. VaR / ES calibration failure -> FAIL_TAIL_RISK_EXCEEDED
        assert req_base.var_backtest_result is not None
        bad_var = req_base.var_backtest_result.model_copy(
            update={"verdict": CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED}
        )
        rep_tail = validate_strategy_evidence(
            req_base.model_copy(update={"var_backtest_result": bad_var})
        )
        assert rep_tail.verdict == StrategyValidationVerdict.FAIL_TAIL_RISK_EXCEEDED

        # 5. Unvalidated / failing ML dependency -> FAIL_UNVALIDATED_ML_DEPENDENCY
        bad_ml = (
            ModelProvenanceSummary(
                target_key="fwd_dir_5p",
                model_id="dir_model",
                version_id="1.0.0",
                lifecycle_state=ModelLifecycleState.PROMOTED,
                is_synthetic_data=True,
                source_data_origins=(DataOrigin.SYNTHETIC,),
                validation_report_id="vr_fail_1",
                validation_verdict=ValidationVerdict.FAIL_BENCHMARK_NOT_BEATEN,
                empirical_status=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY,
                monitoring_report_id="mr_fail_1",
                monitoring_status=MonitoringAlertSeverity.CRITICAL,
                monitoring_as_of_utc=_T0,
            ),
        )
        rep_ml = validate_strategy_evidence(req_base.model_copy(update={"ml_provenance": bad_ml}))
        assert rep_ml.verdict == StrategyValidationVerdict.FAIL_UNVALIDATED_ML_DEPENDENCY

        # 6. Holdout degradation -> FAIL_HOLDOUT_DEGRADATION
        rep_hold = validate_strategy_evidence(
            req_base.model_copy(update={"holdout_net_return": Decimal("-0.02")})
        )
        assert rep_hold.verdict == StrategyValidationVerdict.FAIL_HOLDOUT_DEGRADATION

        # 7. Benchmark not beaten -> FAIL_BENCHMARK_NOT_BEATEN (high benchmark returns!)
        req_bench_win, _ = _build_full_synthetic_validation_inputs(
            is_synthetic=True,
            candidate_daily_ret=Decimal("0.0010"),
            benchmark_daily_ret=Decimal("0.0050"),
        )
        rep_bench = validate_strategy_evidence(req_bench_win)
        assert rep_bench.verdict == StrategyValidationVerdict.FAIL_BENCHMARK_NOT_BEATEN

    def test_adversarial_anti_forgery_guards_on_validation_models(self) -> None:
        # 1. REAL_WORLD_PROFITABILITY can never be VERIFIED_PASSED
        with pytest.raises(
            (StrategyValidationError, ValidationError), match="REAL_WORLD_PROFITABILITY"
        ):
            ValidationDimensionRecord(
                dimension=ValidationDimension.REAL_WORLD_PROFITABILITY,
                status=ValidationEvidenceStatus.VERIFIED_PASSED,
                summary="Forged.",
                disclaimer="Invalid.",
            )

        # 2. Small-sample < 20 days cannot claim statistical p-value
        with pytest.raises((StrategyValidationError, ValidationError), match="fewer than 20"):
            BenchmarkDifferentialResult(
                benchmark_role=StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE,
                aligned_day_count=12,
                one_sided_p_value=Decimal("0.01"),
            )

        # 3. LIVE_ANALYTICAL validation request forbids synthetic inputs
        req, _ = _build_full_synthetic_validation_inputs(is_synthetic=True)
        with pytest.raises(StrategyDataProvenanceError, match="LIVE_ANALYTICAL"):
            validate_strategy_evidence(
                req.model_copy(update={"operating_mode": OperatingMode.LIVE_ANALYTICAL})
            )

        # 4. Cannot forge EMPIRICALLY_VALIDATED report with synthetic flag
        rep_synth = validate_strategy_evidence(req)
        dumped = rep_synth.model_dump(mode="python")
        with pytest.raises(StrategyDataProvenanceError, match="EMPIRICALLY_VALIDATED"):
            StrategyValidationReport.model_validate(
                {**dumped, "verdict": StrategyValidationVerdict.EMPIRICALLY_VALIDATED}
            )

    def test_audit_1b_sqlite_repo_and_empirical_gates(self) -> None:
        # 1. SQLiteHistoricalStore with synthetic-only records -> never empirical ready
        synth_store = SQLiteHistoricalStore(":memory:")
        synth_prov = HistoricalDataProvenance(
            source="unit_synth_feed", data_origin=DataOrigin.SYNTHETIC
        )
        bar_synth = HistoricalPriceBar(
            canonical_instrument_id="NIFTY",
            interval=BarInterval.ONE_DAY,
            observation_timestamp_utc=_T0,
            available_at_utc=_T0,
            open=Decimal("24000"),
            high=Decimal("24100"),
            low=Decimal("23950"),
            close=Decimal("24050"),
            volume=Decimal("1000"),
            currency="INR",
            provenance=synth_prov,
        )
        synth_store.save_price_bars([bar_synth])
        u_obs_synth = HistoricalUnderlyingObservation(
            underlying_id="NIFTY",
            price=Decimal("24050"),
            currency="INR",
            quote_timestamp_utc=_T0,
            observation_timestamp_utc=_T0,
            available_at_utc=_T0,
            provenance=synth_prov,
        )
        oq_synth = HistoricalOptionQuote(
            canonical_instrument_id="NIFTY26MAY24000CE",
            currency="INR",
            bid=Decimal("100"),
            ask=Decimal("102"),
            quote_timestamp_utc=_T0,
            observation_timestamp_utc=_T0,
            available_at_utc=_T0,
            provenance=synth_prov,
        )
        snap_synth = HistoricalOptionChainSnapshot(
            snapshot_id="snap_s1",
            underlying=u_obs_synth,
            quotes=(oq_synth,),
            observation_timestamp_utc=_T0,
            available_at_utc=_T0,
            source="unit_synth_feed",
        )
        synth_store.save_option_chain_snapshot(snap_synth)
        avail_repo_synth = assess_empirical_data_availability(
            as_of_utc=_T0,
            historical_repository=synth_store,
            fee_schedule_count=1,
            margin_schedule_count=1,
        )
        assert avail_repo_synth.is_empirical_ready is False
        assert avail_repo_synth.observed_underlying_bar_count == 0
        assert avail_repo_synth.observed_option_chain_count == 0

        # Unattested caller counts with default data_origins=() also cannot claim empirical ready
        avail_unattested = assess_empirical_data_availability(
            as_of_utc=_T0,
            observed_underlying_bar_count=2000,
            observed_option_chain_count=2000,
            fee_schedule_count=1,
            margin_schedule_count=1,
        )
        assert avail_unattested.is_empirical_ready is False
        assert "explicit_observed_data_origin_attestation" in avail_unattested.missing_datasets

        # Observed records in SQLiteHistoricalStore pass availability when schedules present
        obs_store = SQLiteHistoricalStore(":memory:")
        obs_prov = HistoricalDataProvenance(source="nse_eod_obs", data_origin=DataOrigin.OBSERVED)
        obs_store.save_price_bars([bar_synth.model_copy(update={"provenance": obs_prov})])
        obs_store.save_option_chain_snapshot(
            snap_synth.model_copy(
                update={
                    "underlying": u_obs_synth.model_copy(update={"provenance": obs_prov}),
                    "quotes": (oq_synth.model_copy(update={"provenance": obs_prov}),),
                }
            )
        )
        avail_repo_obs = assess_empirical_data_availability(
            as_of_utc=_T0,
            historical_repository=obs_store,
            fee_schedule_count=1,
            margin_schedule_count=1,
        )
        assert avail_repo_obs.is_empirical_ready is True
        assert avail_repo_obs.observed_underlying_bar_count == 1
        assert avail_repo_obs.observed_option_chain_count == 1

    def test_audit_1b_spread_widening_tick_clamping_and_counterfactual_provenance(self) -> None:
        c = OptionContract(
            contract_id="NIFTY26MAY24000CE",
            underlying_asset_id="NIFTY",
            option_type=OptionType.CALL,
            strike_price=Decimal("24000"),
            expiration_date=date(2026, 5, 28),
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH,
            multiplier=Decimal("25"),
            currency="INR",
        )
        asset = UnderlyingAsset(
            asset_id="NIFTY",
            symbol="NIFTY",
            display_name="NIFTY 50 Index",
            category=AssetCategory.INDEX,
            exchange="NSE",
            currency="INR",
        )
        hq = HistoricalOptionQuote(
            canonical_instrument_id="NIFTY26MAY24000CE",
            currency="INR",
            bid=Decimal("99.90"),
            ask=Decimal("100.10"),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
            last_price=Decimal("100.00"),
            quote_timestamp_utc=_T0,
            observation_timestamp_utc=_T0,
            available_at_utc=_T0,
            provenance=HistoricalDataProvenance(source="nse_l1", data_origin=DataOrigin.OBSERVED),
        )
        cu = ChainQuoteUniverse(
            underlying_asset=asset,
            valuation_timestamp=_T0,
            retrieved_at=_T0,
            risk_free_rate=Decimal("0.06"),
            entries=(
                ChainContractQuote(
                    contract=c,
                    historical_quote=hq,
                    quote_grade=HistoricalDataGrade.GOLD,
                    data_quality=DataQualityStatus.VALID,
                    bsm_implied_vol=Decimal("0.18"),
                    bsm_delta=Decimal("0.50"),
                ),
            ),
            universe_checksum_sha256=_SHA,
        )
        # Non-grid factor 1.1x snaps down bid to 99.85 & up ask to 100.15, tagged SYNTHETIC
        widened = build_spread_widened_chain_universe(cu, spread_multiplier=Decimal("1.1"))
        w_hq = widened.entries[0].historical_quote
        assert w_hq.bid == Decimal("99.85")
        assert w_hq.ask == Decimal("100.15")
        assert w_hq.provenance.data_origin == DataOrigin.SYNTHETIC

        # Sub-paise tick 0.001 clamps strictly >= tick > 0 & clears stale BSM metrics on mid shift
        hq_sub = hq.model_copy(update={"bid": Decimal("0.002"), "ask": Decimal("0.004")})
        cu_sub = cu.model_copy(
            update={"entries": (cu.entries[0].model_copy(update={"historical_quote": hq_sub}),)}
        )
        w_sub = build_spread_widened_chain_universe(
            cu_sub, spread_multiplier=Decimal("5.0"), tick_size=Decimal("0.001")
        )
        assert w_sub.entries[0].historical_quote.bid == Decimal("0.001")
        w_ask_sub = w_sub.entries[0].historical_quote.ask
        assert w_ask_sub is not None and w_ask_sub >= Decimal("0.008")
        assert w_sub.entries[0].bsm_implied_vol is None
        assert w_sub.entries[0].bsm_delta is None

        # HISTORICAL_BACKTEST + VALID_OBSERVED downgrades to DEGRADED_FALLBACK_ONLY; LIVE blocked
        hist_ctx = MarketContextSnapshot(
            context_id="ctx_hist_cf",
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.06"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=cu.universe_checksum_sha256,
            context_status=MarketContextStatus.VALID_OBSERVED,
            eligibility=RecommendationEligibilityResult(
                is_eligible_for_recommendation_generation=True,
                is_eligible_for_live_mode=False,
            ),
            provenance=ProvenanceAttestation(
                as_of_utc=_T0,
                observed_at_utc=_T0,
                available_at_utc=_T0,
                data_origins=(EpistemicOriginTag.OBSERVED_L1,),
                is_synthetic=False,
                empirical_validation_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
                staleness_seconds=_ZERO,
            ),
            context_checksum_sha256=_SHA,
        )
        w_ctx, _ = build_spread_widened_counterfactual(
            hist_ctx, cu, spread_multiplier=Decimal("1.5")
        )
        assert w_ctx.context_status == MarketContextStatus.DEGRADED_FALLBACK_ONLY
        assert w_ctx.provenance.is_synthetic is True
        assert EpistemicOriginTag.OBSERVED_L1 not in w_ctx.provenance.data_origins
        assert EpistemicOriginTag.SYNTHETIC_TEST in w_ctx.provenance.data_origins

        with pytest.raises(StrategyDataProvenanceError, match="LIVE_ANALYTICAL"):
            build_spread_widened_counterfactual(
                hist_ctx.model_copy(
                    update={
                        "operating_mode": OperatingMode.LIVE_ANALYTICAL,
                        "eligibility": RecommendationEligibilityResult(
                            is_eligible_for_recommendation_generation=True,
                            is_eligible_for_live_mode=True,
                        ),
                    }
                ),
                cu,
                spread_multiplier=Decimal("1.5"),
            )

    def test_audit_1b_bootstrap_input_validation_and_bypass_blocks(self) -> None:
        # 1. Bootstrap input validation: duplicate dates, raw float, bad resamples
        d0 = date(2025, 1, 1)
        dup_series = ((d0, Decimal("0.01")), (d0, Decimal("0.02")))
        with pytest.raises(StrategyValidationError, match="Duplicate date"):
            compute_centered_block_bootstrap_excess_pvalue(
                benchmark_role=StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE,
                candidate_daily_returns=dup_series,
                benchmark_daily_returns=((d0, Decimal("0.0")),),
            )
        with pytest.raises(StrategyValidationError, match="float"):
            compute_centered_block_bootstrap_excess_pvalue(
                benchmark_role=StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE,
                candidate_daily_returns=((d0, 0.01),),  # type: ignore[arg-type]
                benchmark_daily_returns=((d0, Decimal("0.0")),),
            )
        with pytest.raises(StrategyValidationError, match="num_resamples"):
            compute_centered_block_bootstrap_excess_pvalue(
                benchmark_role=StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE,
                candidate_daily_returns=((d0, Decimal("0.01")),),
                benchmark_daily_returns=((d0, Decimal("0.0")),),
                num_resamples=5,
            )

        # 2. Bypass checks on validate_strategy_evidence (non-synthetic baseline)
        req_obs, _obs_list = _build_full_synthetic_validation_inputs(is_synthetic=False)

        # 2a. Missing walk_forward_schedule / incomplete fold_oos_returns -> INCONCLUSIVE
        rep_no_wf = validate_strategy_evidence(
            req_obs.model_copy(update={"walk_forward_schedule": None})
        )
        assert rep_no_wf.verdict == StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA

        rep_no_folds = validate_strategy_evidence(
            req_obs.model_copy(update={"fold_oos_returns": {}})
        )
        assert rep_no_folds.verdict == StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA

        # 2b. LOCKED holdout (never evaluated) -> INCONCLUSIVE (cannot become EMPIRICALLY_VALIDATED)
        assert req_obs.holdout_receipt is not None
        locked_payload = {
            **req_obs.holdout_receipt.model_dump(mode="python"),
            "state": HoldoutLifecycleState.LOCKED,
            "evaluation_count": 0,
            "evaluated_candidate_id": None,
        }
        from backtesting.validation.holdout import _compute_receipt_sha256

        locked_draft = LockedHoldoutReceipt.model_validate(locked_payload)
        locked_receipt = locked_draft.model_copy(
            update={"receipt_sha256": _compute_receipt_sha256(locked_draft)}
        )
        rep_locked = validate_strategy_evidence(
            req_obs.model_copy(update={"holdout_receipt": locked_receipt})
        )
        assert rep_locked.verdict == StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA

        # 2c. Tampered holdout receipt SHA -> FAIL_LEAKAGE_DETECTED
        rep_tampered_hr = validate_strategy_evidence(
            req_obs.model_copy(
                update={
                    "holdout_receipt": req_obs.holdout_receipt.model_copy(
                        update={"receipt_sha256": _SHA}
                    )
                }
            )
        )
        assert rep_tampered_hr.verdict == StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED

        # 2d. CausalDataView clock exceeding cutoff -> FAIL_LEAKAGE_DETECTED
        store = SQLiteHistoricalStore(":memory:")
        cv_future = CausalDataView(store, SimulationClock(req_obs.as_of_utc + timedelta(days=5)))
        rep_cv_leak = validate_strategy_evidence(req_obs, causal_view=cv_future)
        assert rep_cv_leak.verdict == StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED

        # 2e. Synthetic ML or calibration artifact never becomes EMPIRICALLY_VALIDATED
        synth_ml = (req_obs.ml_provenance[0].model_copy(update={"is_synthetic_data": True}),)
        rep_ml_bypass = validate_strategy_evidence(
            req_obs.model_copy(
                update={
                    "ml_provenance": synth_ml,
                    "validation_config": req_obs.validation_config.model_copy(
                        update={"require_ml_provenance_pass": False}
                    ),
                }
            )
        )
        assert rep_ml_bypass.verdict == StrategyValidationVerdict.SYNTHETIC_FIXTURE_ONLY
        assert (
            rep_ml_bypass.dimension_assessments[ValidationDimension.OPERATIONAL_READINESS].status
            != ValidationEvidenceStatus.VERIFIED_PASSED
        )
        synth_cal = CalibrationEvidenceSpec(
            evidence_id="cal_synth_1",
            as_of_utc=_T0,
            empirical_status=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY,
            validation_verdict=ValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
            eval_partition_role=FoldPartitionRole.VALIDATION,
            is_synthetic_data=True,
            observed_data_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
        )
        rep_cal_bypass = validate_strategy_evidence(
            req_obs.model_copy(update={"calibration_evidence": synth_cal})
        )
        assert rep_cal_bypass.verdict == StrategyValidationVerdict.SYNTHETIC_FIXTURE_ONLY

        # 2f. Reserved extra_hypothesis_p_values IDs rejected by StrategyValidationRequest
        with pytest.raises((StrategyValidationError, ValidationError), match="reserved benchmark"):
            StrategyValidationRequest.model_validate(
                {
                    **req_obs.model_dump(mode="python"),
                    "extra_hypothesis_p_values": (("vs_B1_UNCONDITIONAL_RULE", Decimal("0.01")),),
                }
            )

        # 2g. Empty regime tuple not counted toward min_distinct_regimes
        rep_empty_reg = validate_strategy_evidence(
            req_obs.model_copy(
                update={
                    "regime_oos_returns": {
                        CanonicalRegimeLabel.LOW_VOLATILITY: (Decimal("0.01"),),
                        CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS: (),
                    }
                }
            )
        )
        assert rep_empty_reg.verdict == StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA

    def test_audit_1b_validation_report_checksum_and_cross_field_antiforgery(self) -> None:
        req_obs, _ = _build_full_synthetic_validation_inputs(is_synthetic=False)
        rep_obs = validate_strategy_evidence(req_obs)
        assert rep_obs.report_checksum_sha256 == compute_strategy_validation_report_checksum(
            rep_obs
        )

        dumped = rep_obs.model_dump(mode="python")

        # 1. Stale checksum rejected when payload field mutated
        with pytest.raises((StrategyValidationError, ValidationError), match="checksum"):
            StrategyValidationReport.model_validate({**dumped, "validation_id": "val_tampered_id"})

        # 2. Even with recomputed checksum, cross-field tampering fails invariants
        def _resign(patch: dict[str, object]) -> dict[str, object]:
            draft = rep_obs.model_copy(update={**patch, "report_checksum_sha256": "0" * 64})
            chk = compute_strategy_validation_report_checksum(draft)
            dumped_tampered = draft.model_dump(mode="python")
            dumped_tampered["report_checksum_sha256"] = chk
            return dumped_tampered

        with pytest.raises(
            (StrategyValidationError, ValidationError), match="holdout_evaluation_count"
        ):
            StrategyValidationReport.model_validate(_resign({"holdout_evaluation_count": 5}))

        with pytest.raises((StrategyValidationError, ValidationError), match="holdout_touched"):
            StrategyValidationReport.model_validate(
                _resign({"holdout_touched": False, "holdout_evaluation_count": 0})
            )

        with pytest.raises((StrategyValidationError, ValidationError), match="covering B1 and B2"):
            StrategyValidationReport.model_validate(
                _resign(
                    {
                        "by_fdr_q_values": {"dummy": Decimal("0.01")},
                        "multiple_testing_summary": None,
                    }
                )
            )

        with pytest.raises(
            (StrategyValidationError, ValidationError), match="missing_evidence_items"
        ):
            StrategyValidationReport.model_validate(_resign({"missing_evidence_items": ("x",)}))

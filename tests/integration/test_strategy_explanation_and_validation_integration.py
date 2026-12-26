"""End-to-end integration: Stages 12.2 -> 12.3 -> 12.4 -> 12.5 -> 12.6 -> 12.7."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import BrokeragePricingKind
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.models import ExecutionPolicyConfig
from backtesting.risk_validation.alignment import align_forecasts_and_realized_losses
from backtesting.risk_validation.enums import CalibrationVerdict, RealizedLossBasis
from backtesting.risk_validation.models import RealizedLossRecord, RiskForecastRecord
from backtesting.validation.enums import (
    EmbargoMode,
    OverlapBoundaryMode,
    WalkForwardMode,
)
from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.holdout import HoldoutRegistry, create_holdout_specification
from backtesting.validation.models import (
    EmbargoConfig,
    InformationInterval,
    TemporalObservation,
    WalkForwardConfig,
)
from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    HorizonDayCount,
    OptionType,
    RiskMethodology,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    OptionChainEntry,
    OptionChainSnapshot,
    UnderlyingQuote,
)
from core.models.option import OptionContract
from core.models.risk import RiskHorizon
from core.pricing import calculate_bsm_price
from market_data.historical.calendars import build_nse_default_session_calendar
from market_data.historical.enums import DataOrigin
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentRegistry
from market_data.policies import StalenessPolicy
from ml.regimes.enums import CanonicalRegimeLabel
from ml.validation.enums import EmpiricalValidationStatus
from strategy.context import build_market_context
from strategy.enums import (
    EpistemicOriginTag,
    ExpirySelectionMode,
    ExplanationCompletenessStatus,
    OperatingMode,
    StrategyBenchmarkRole,
    StrategyFamily,
    StrategyValidationVerdict,
    StrikeSelectionMode,
    ValidationDimension,
    ValidationEvidenceStatus,
)
from strategy.evaluator import evaluate_strategy_candidates
from strategy.explainer import explain_ranking_and_selection
from strategy.generator import generate_strategy_candidates
from strategy.models import (
    ExpirySelectionConfig,
    PortfolioOverlayConfig,
    SpreadStressScenarioRecord,
    StrategyEvaluationConfig,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrategyRankingConfig,
    StrategyValidationConfig,
    StrategyValidationRequest,
    StrikeSelectionConfig,
)
from strategy.portfolio_overlay import assess_portfolio_compatibility_batch
from strategy.ranking import rank_and_select_strategies
from strategy.validation import (
    assess_empirical_data_availability,
    build_spread_widened_counterfactual,
    validate_strategy_evidence,
)


def test_end_to_end_pipeline_stages_12_2_through_12_7() -> None:
    """Verify full Stage 12.2->12.7 pipeline including L1 spread counterfactuals & validation."""
    as_of = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    exp1 = date(2026, 5, 28)
    spot = Decimal("24000")
    rate = Decimal("0.065")
    nifty = UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )

    entries: list[OptionChainEntry] = []
    recs: list[CanonicalInstrumentRecord] = []
    tok = 90000
    tag = exp1.strftime("%d%b%y").upper()
    for opt_t in (OptionType.CALL, OptionType.PUT):
        sfx = "CE" if opt_t == OptionType.CALL else "PE"
        for k_str in ("23700", "24000", "24300"):
            tok += 1
            k = Decimal(k_str)
            cid = f"NIFTY{tag}{int(k)}{sfx}"
            con = OptionContract(
                contract_id=cid,
                underlying_asset_id="NIFTY",
                option_type=opt_t,
                strike_price=k,
                expiration_date=exp1,
                exercise_style=ExerciseStyle.EUROPEAN,
                settlement_type=SettlementType.CASH,
                multiplier=Decimal("25"),
                currency="INR",
            )
            theo = calculate_bsm_price(
                spot_price=spot,
                strike_price=k,
                time_to_expiration=Decimal("27") / Decimal("365"),
                risk_free_rate=rate,
                volatility=Decimal("0.18"),
                option_type=opt_t,
            ).theoretical_price
            mid = max(Decimal("5.0"), theo.quantize(Decimal("0.05")))
            entries.append(
                OptionChainEntry(
                    contract=con,
                    quote=MarketQuote(
                        instrument_id=cid,
                        bid=(mid - Decimal("2")).quantize(Decimal("0.05")),
                        ask=(mid + Decimal("2")).quantize(Decimal("0.05")),
                        last_price=mid,
                        currency="INR",
                        quote_timestamp=as_of,
                        quality_status=DataQualityStatus.VALID,
                        source="synthetic_chain_127",
                        bid_size=Decimal("200"),
                        ask_size=Decimal("200"),
                    ),
                    volume=Decimal("5000"),
                    open_interest=Decimal("50000"),
                )
            )
            recs.append(
                CanonicalInstrumentRecord(
                    exchange="NSE",
                    segment="NSE_FO",
                    instrument_key=cid,
                    exchange_token=str(tok),
                    trading_symbol=cid,
                    instrument_kind=InstrumentKind.OPTION,
                    underlying_symbol="NIFTY",
                    option_type=opt_t,
                    strike_price=k,
                    expiration_date=exp1,
                    exercise_style=ExerciseStyle.EUROPEAN,
                    multiplier=Decimal("25"),
                    tick_size=Decimal("0.05"),
                    freeze_quantity=Decimal("50"),
                    currency="INR",
                    source_provider="synthetic_master_127",
                )
            )

    uq = UnderlyingQuote(
        asset=nifty,
        quote=MarketQuote(
            instrument_id="NIFTY",
            bid=spot - Decimal("1"),
            ask=spot + Decimal("1"),
            last_price=spot,
            currency="INR",
            quote_timestamp=as_of,
            quality_status=DataQualityStatus.VALID,
            source="synthetic_spot_127",
            bid_size=Decimal("1000"),
            ask_size=Decimal("1000"),
        ),
        volume=Decimal("500000"),
        retrieved_at=as_of,
        session_status=TradingSessionStatus.REGULAR,
        latency_class=DataLatencyClass.REAL_TIME,
    )
    chain = OptionChainSnapshot(
        underlying=nifty,
        underlying_quote=uq,
        valuation_timestamp=as_of,
        retrieved_at=as_of,
        entries=tuple(entries),
        source="synthetic_chain_127",
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )

    bars: list[OHLCVBar] = []
    px = Decimal("22000")
    for idx in range(25):
        bts = as_of - timedelta(days=25 - idx)
        step = Decimal("120") if idx % 3 != 0 else Decimal("-60")
        close_px = px + step
        bars.append(
            OHLCVBar(
                instrument_id="NIFTY",
                interval=BarInterval.ONE_DAY,
                bar_timestamp=bts,
                open=px,
                high=max(px, close_px) + Decimal("30"),
                low=min(px, close_px) - Decimal("30"),
                close=close_px,
                volume=Decimal("100000"),
                currency="INR",
                source="synthetic_bars_127",
            )
        )
        px = close_px

    hist_series = HistoricalOHLCVSeries(
        asset=nifty,
        interval=BarInterval.ONE_DAY,
        bars=tuple(bars),
        source="synthetic_bars_127",
        retrieved_at=as_of,
    )
    inst_reg = InstrumentRegistry()
    inst_reg.ingest(recs)

    ctx, universe = build_market_context(
        uq,
        chain,
        as_of_utc=as_of,
        risk_free_rate=rate,
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        ),
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        historical_bars=hist_series,
        instrument_registry=inst_reg,
        calendar=build_nse_default_session_calendar(),
    )
    assert universe is not None

    fee_reg = VersionedFeeScheduleRegistry(
        [
            VersionedFeeSchedule(
                schedule_id="fee_127",
                jurisdiction="INDIA",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_source_references=("synthetic_fee_schedule",),
                brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
                brokerage_value=Decimal("20"),
                exchange_txn_rate_on_premium=Decimal("0.0003503"),
                clearing_charge_rate_on_premium=Decimal("0"),
                stt_sell_rate_on_premium=Decimal("0.001"),
                stt_exercise_rate_on_settlement=Decimal("0.00125"),
                sebi_turnover_rate=Decimal("0.000001"),
                ipft_rate_on_premium=Decimal("0"),
                stamp_duty_buy_rate_on_premium=Decimal("0.00003"),
                gst_rate=Decimal("0.18"),
                other_statutory_rate_on_premium=Decimal("0"),
                strict_require_all_components=True,
            )
        ]
    )
    margin_reg = VersionedMarginScheduleRegistry(
        [
            MarginScheduleConfig(
                schedule_id="margin_127",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_or_research_label="synthetic_margin",
                short_option_initial_spot_notional_pct=Decimal("0.15"),
                short_option_maintenance_pct=Decimal("0.12"),
                short_otm_floor_pct=Decimal("0.05"),
                defined_risk_spread_cap_enabled=True,
            )
        ]
    )

    gen_cfg = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.BULL_CALL_SPREAD, StrategyFamily.LONG_CALL),
        expiry_selection=ExpirySelectionConfig(
            mode=ExpirySelectionMode.EXACT_EXPIRY,
            exact_expiries=(exp1,),
        ),
        strike_selection=StrikeSelectionConfig(
            mode=StrikeSelectionMode.EXACT_STRIKE,
            exact_strikes=(Decimal("23700"), Decimal("24000"), Decimal("24300")),
        ),
        execution_policy=ExecutionPolicyConfig(),
        available_capital_budget=Decimal("1500000"),
        max_risk_per_trade=Decimal("800000"),
    )
    gen_res = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=gen_cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
    )
    assert gen_res.candidates

    eval_cfg = StrategyEvaluationConfig(
        evaluation_horizon_days=20,
        mc_paths=100,
        allow_theoretical_gbm_fallback=True,
    )
    eval_batch = evaluate_strategy_candidates(
        gen_res,
        ctx,
        universe,
        evaluation_config=eval_cfg,
        fee_registry=fee_reg,
        historical_bars=hist_series,
    )
    cand_map = {c.candidate_id: c for c in gen_res.candidates}
    eval_cands = [cand_map[ev.candidate_id] for ev in eval_batch.evaluated]
    port_res = assess_portfolio_compatibility_batch(
        eval_cands,
        eval_batch.evaluated,
        portfolio=None,
        overlay_config=PortfolioOverlayConfig(),
    )

    rank_res = rank_and_select_strategies(
        ctx,
        gen_res,
        eval_batch,
        portfolio_assessments=port_res,
        ranking_config=StrategyRankingConfig(
            min_expected_roc=Decimal("-0.50"),
            require_positive_15x_friction_ev=False,
            top_k=3,
        ),
    )

    # 1. Stage 12.7 Explanation from live upstream pipeline outputs
    expl_report = explain_ranking_and_selection(rank_res, context=ctx)
    assert expl_report.is_synthetic is True
    assert expl_report.is_provisional is True
    assert expl_report.is_empirically_calibrated is False
    if expl_report.selected_explanations:
        assert (
            expl_report.selected_explanations[0].completeness_status
            == ExplanationCompletenessStatus.COMPLETE
        )
        assert expl_report.selected_explanations[0].portfolio_section.portfolio_assessed is False

    # 2. Layer A counterfactual 1.5x L1 spread widening feeds directly into candidate gen & eval
    ctx_wide, widened_u = build_spread_widened_counterfactual(
        ctx, universe, spread_multiplier=Decimal("1.5")
    )
    assert ctx_wide.provenance.is_synthetic is True
    assert widened_u.entries[0].historical_quote.provenance.data_origin == DataOrigin.SYNTHETIC
    gen_wide = generate_strategy_candidates(
        ctx_wide,
        widened_u,
        generation_config=gen_cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
    )
    eval_wide = evaluate_strategy_candidates(
        gen_wide,
        ctx_wide,
        widened_u,
        evaluation_config=eval_cfg,
        fee_registry=fee_reg,
        historical_bars=hist_series,
    )
    assert eval_wide.evaluated

    # 3. Stage 12.7 Validation Engine executes real Phase 10.8 + 10.9 pipeline cleanly
    avail = assess_empirical_data_availability(
        as_of_utc=as_of,
        observed_underlying_bar_count=25,
        observed_option_chain_count=1,
        fee_schedule_count=1,
        margin_schedule_count=1,
        data_origins=(DataOrigin.SYNTHETIC,),
    )
    assert avail.is_empirical_ready is False

    start_d = date(2025, 1, 1)
    obs_list = []
    d_c = []
    d_b1 = []
    d_b2 = []
    for i in range(90):
        d = start_d + timedelta(days=i)
        wiggle = Decimal(str((i * 5) % 9 - 4)) * Decimal("0.0001")
        d_c.append((d, Decimal("0.0045") + wiggle))
        d_b1.append((d, Decimal("0.0004") + wiggle * Decimal("0.2")))
        d_b2.append((d, Decimal("0.0005") + wiggle * Decimal("0.2")))
        t_obs = datetime(d.year, d.month, d.day, 10, 0, tzinfo=UTC)
        obs_list.append(
            TemporalObservation(
                sample_id=f"int_obs_{i:04d}",
                observation_timestamp_utc=t_obs,
                signal_timestamp_utc=t_obs,
                decision_timestamp_utc=t_obs,
                entry_timestamp_utc=t_obs + timedelta(minutes=5),
                exit_timestamp_utc=t_obs + timedelta(hours=3),
                label_available_at_utc=t_obs + timedelta(hours=4),
                information_interval=InformationInterval(
                    start_utc=t_obs,
                    end_utc=t_obs + timedelta(hours=4),
                    interval_label="intraday",
                ),
            )
        )
    h_start = obs_list[-15].observation_timestamp_utc
    h_end = obs_list[-1].label_available_at_utc + timedelta(days=1)
    wf_sched = generate_walk_forward_folds(
        observations=obs_list,
        config=WalkForwardConfig(
            validation_id="wf_int_127",
            mode=WalkForwardMode.ROLLING,
            overlap_boundary_mode=OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
            train_window_seconds=15 * 86_400,
            validation_window_seconds=7 * 86_400,
            test_window_seconds=7 * 86_400,
            step_seconds=7 * 86_400,
            pre_eval_purge_gap_seconds=86_400,
            embargo=EmbargoConfig(mode=EmbargoMode.FIXED_DURATION, embargo_duration_seconds=86_400),
            holdout_start_utc=h_start,
            max_folds=8,
            min_train_observations=5,
            min_validation_observations=2,
            min_test_observations=2,
        ),
    )
    dev_obs = [o for o in obs_list if o.observation_timestamp_utc < h_start]
    hold_obs = [o for o in obs_list if o.observation_timestamp_utc >= h_start]
    h_spec = create_holdout_specification(
        holdout_id="hold_int_1",
        dataset_version="ds_synth_1",
        dev_observations=dev_obs,
        holdout_observations=hold_obs,
        dev_cutoff_utc=dev_obs[-1].label_available_at_utc,
        holdout_start_utc=h_start,
        holdout_end_utc=h_end,
        selected_candidate_id="bull_call",
        selected_parameters={"width": "300"},
        protocol_payload={"mode": "synthetic"},
    )
    reg = HoldoutRegistry(h_spec, created_clock_utc=h_end)
    _, receipt = reg.evaluate_once(
        candidate_id="bull_call",
        parameters={"width": "300"},
        protocol_payload={"mode": "synthetic"},
        holdout_observations=hold_obs,
        evaluator=lambda _o: {"ret": "0.04"},
        clock_utc=h_end,
    )

    forecasts = []
    realized = []
    for idx_r in range(60):
        t0 = as_of + timedelta(days=idx_r)
        t1 = t0 + timedelta(days=1)
        forecasts.append(
            RiskForecastRecord(
                forecast_id=f"rf_i_{idx_r}",
                model_id="int_risk",
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                currency="INR",
                confidence_level=Decimal("0.95"),
                horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                forecast_timestamp_utc=t0,
                target_start_utc=t0,
                target_end_utc=t1,
                available_at_utc=t0,
                var_loss=Decimal("1000"),
                expected_shortfall_loss=Decimal("1500"),
                baseline_portfolio_value=Decimal("100000"),
                predictive_std_dev=Decimal("500"),
                horizon_pnl_basis=RealizedLossBasis.HYPOTHETICAL_CLEAN,
            )
        )
        loss_v = Decimal("1500") if idx_r in (10, 30, 50) else Decimal("200")
        realized.append(
            RealizedLossRecord(
                observation_id=f"rl_i_{idx_r}",
                currency="INR",
                target_start_utc=t0,
                target_end_utc=t1,
                outcome_available_at_utc=t1,
                realized_pnl=-loss_v,
                realized_loss=loss_v,
                loss_basis=RealizedLossBasis.HYPOTHETICAL_CLEAN,
            )
        )
    raw_risk = align_forecasts_and_realized_losses(forecasts=forecasts, outcomes=realized)

    v_req = StrategyValidationRequest(
        validation_id="val_int_127",
        strategy_family=StrategyFamily.BULL_CALL_SPREAD,
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        as_of_utc=h_end,
        validation_config=StrategyValidationConfig(
            min_sample_days=90,
            min_non_overlapping_cycles=40,
            min_oos_folds=4,
            min_distinct_regimes=2,
            bootstrap_resamples=80,
        ),
        data_availability=avail,
        walk_forward_schedule=wf_sched,
        observations=tuple(obs_list),
        oos_daily_returns=tuple(d_c),
        benchmark_daily_returns={
            StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE: tuple(d_b1),
            StrategyBenchmarkRole.B2_REGIME_HYSTERESIS_RULE: tuple(d_b2),
        },
        oos_cycle_returns=tuple(Decimal("0.012") for _ in range(40)),
        fold_oos_returns={f.boundary.fold_id: Decimal("0.03") for f in wf_sched.folds},
        regime_oos_returns={
            CanonicalRegimeLabel.LOW_VOLATILITY: (Decimal("0.02"), Decimal("0.01")),
            CanonicalRegimeLabel.NORMAL_VOLATILITY: (Decimal("0.01"), Decimal("0.01")),
        },
        spread_stress_results=(
            SpreadStressScenarioRecord(
                scenario_label="stressed_1.5x_live_chain",
                spread_multiplier=Decimal("1.5"),
                candidate_count_generated=len(gen_wide.candidates),
                eligible_count=len(eval_wide.evaluated),
                mean_net_ev=Decimal("900"),
                mean_net_roc=Decimal("0.09"),
            ),
        ),
        holdout_receipt=receipt,
        holdout_net_return=Decimal("0.04"),
        holdout_sharpe=Decimal("1.10"),
        data_origins=(DataOrigin.SYNTHETIC,),
        epistemic_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
        is_synthetic_data=True,
    )
    v_rep = validate_strategy_evidence(v_req, raw_risk_series=raw_risk)
    assert v_rep.verdict == StrategyValidationVerdict.SYNTHETIC_FIXTURE_ONLY
    assert v_rep.empirical_status == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
    assert v_rep.var_backtest_result is not None
    assert v_rep.es_calibration_result is not None
    assert v_rep.var_backtest_result.verdict in (
        CalibrationVerdict.CALIBRATED,
        CalibrationVerdict.MARGINAL_WARNING,
    )
    assert (
        v_rep.dimension_assessments[ValidationDimension.REAL_WORLD_PROFITABILITY].status
        == ValidationEvidenceStatus.UNAVAILABLE_EVIDENCE
    )

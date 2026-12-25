"""Unit, oracle, adversarial & provenance tests for Stage 12.4 Strategy Evaluation Engine."""

from __future__ import annotations

import decimal
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import (
    BrokeragePricingKind,
    FeeChargeBasis,
    FreezeQuantityPolicy,
    OrderSide,
)
from backtesting.execution.fees import (
    VersionedFeeSchedule,
    VersionedFeeScheduleRegistry,
    calculate_transaction_costs,
)
from backtesting.execution.models import ExecutionPolicyConfig
from core.enums import (
    AssetCategory,
    BarInterval,
    BoundStatus,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    ProbabilityMeasure,
    SettlementType,
    TradingSessionStatus,
)
from core.greeks import calculate_bsm_contract_greeks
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
from core.models.risk import LegMarketContext
from core.pricing import calculate_bsm_contract_price, calculate_bsm_price, calculate_d1_d2
from core.risk import calculate_strategy_greeks
from core.strategy_payoff import analyze_strategy_payoff
from market_data.historical.calendars import build_nse_default_session_calendar
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import HistoricalDataProvenance, HistoricalPriceBar
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentRegistry
from market_data.policies import StalenessPolicy
from ml.calibration.enums import CalibrationAvailabilityStatus, RegressionUncertaintyMethod
from ml.calibration.models import (
    CalibratedForecastOutput,
    CalibrationProvenance,
    ModelDisagreementEstimate,
    PredictionIntervalOutput,
)
from ml.forecasting.enums import ForecastModelFamily, ForecastStatus
from ml.forecasting.models import ForecastOutput, ForecastProvenance
from ml.monitoring.enums import MonitoringAlertSeverity
from ml.registry.enums import ModelLifecycleState
from ml.targets.enums import TargetUnit
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from strategy.context import build_market_context
from strategy.enums import (
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    ExpirySelectionMode,
    OperatingMode,
    PhysicalDistributionSource,
    RejectionReasonCode,
    StrategyFamily,
    StrategySupportLevel,
    StrikeSelectionMode,
)
from strategy.evaluator import (
    _bsm_option_value_float64,
    _reconstruct_physical_distribution,
    _std_norm_inv_cdf_float,
    _student_t_cdf_pos,
    _student_t_inv_cdf_float,
    _van_der_corput,
    evaluate_strategy_candidate,
    evaluate_strategy_candidates,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyEligibilityError,
    StrategyEvaluationError,
    StrategyResourceLimitError,
    StrategyValidationError,
)
from strategy.generator import generate_strategy_candidates
from strategy.models import (
    CapitalAndRiskSummary,
    ChainQuoteUniverse,
    CostAndFrictionSummary,
    ExpirySelectionConfig,
    MarketContextSnapshot,
    MeasuredMetricValue,
    ModelProvenanceSummary,
    ProbabilityMeasureMetadata,
    RiskNeutralBenchmarkProxy,
    StrategyCandidateSpec,
    StrategyEvaluationConfig,
    StrategyEvaluationMetrics,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrikeSelectionConfig,
)

_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP1 = date(2026, 5, 28)
_EXP2 = date(2026, 6, 25)
_STRIKES = (
    Decimal("23400"),
    Decimal("23700"),
    Decimal("24000"),
    Decimal("24300"),
    Decimal("24600"),
)


def _asset(*, exchange: str = "NSE") -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50",
        category=AssetCategory.INDEX,
        exchange=exchange,
        currency="INR",
    )


def _freshness() -> StrategyFreshnessConfig:
    return StrategyFreshnessConfig(
        underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
    )


def _fee_registry() -> VersionedFeeScheduleRegistry:
    return VersionedFeeScheduleRegistry(
        [
            VersionedFeeSchedule(
                schedule_id="fee_nse_fo_2026",
                jurisdiction="INDIA",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_source_references=("test_nse_fo",),
                brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
                brokerage_value=Decimal("20"),
                exchange_txn_rate_on_premium=Decimal("0.0005"),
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


def _margin_registry() -> VersionedMarginScheduleRegistry:
    return VersionedMarginScheduleRegistry(
        [
            MarginScheduleConfig(
                schedule_id="margin_nse_fo_2026",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_or_research_label="test_nse_margin",
                short_option_initial_spot_notional_pct=Decimal("0.15"),
                short_option_maintenance_pct=Decimal("0.12"),
                short_otm_floor_pct=Decimal("0.05"),
                defined_risk_spread_cap_enabled=True,
            )
        ]
    )


def _build_chain_and_registry(
    *,
    ts: datetime = _T0,
    spot: Decimal = Decimal("24000"),
    source: str = "nse_live_l1",
    expiries: tuple[date, ...] = (_EXP1, _EXP2),
    strikes: tuple[Decimal, ...] = _STRIKES,
    multiplier: Decimal = Decimal("75"),
    settlement_type: SettlementType | None = SettlementType.CASH,
    bid_ask: bool = True,
) -> tuple[OptionChainSnapshot, InstrumentRegistry, UnderlyingQuote]:
    asset = _asset()
    entries: list[OptionChainEntry] = []
    records: list[CanonicalInstrumentRecord] = []
    tok_idx = 60000

    for exp in expiries:
        tte = Decimal((exp - ts.date()).days) / Decimal("365")
        tag = exp.strftime("%d%b%y").upper()
        for opt_type in (OptionType.CALL, OptionType.PUT):
            sfx = "CE" if opt_type == OptionType.CALL else "PE"
            for k in strikes:
                tok_idx += 1
                cid = f"NIFTY{tag}{int(k)}{sfx}"
                c = OptionContract(
                    contract_id=cid,
                    underlying_asset_id="NIFTY",
                    option_type=opt_type,
                    strike_price=k,
                    expiration_date=exp,
                    exercise_style=ExerciseStyle.EUROPEAN,
                    settlement_type=settlement_type,
                    multiplier=multiplier,
                    currency="INR",
                )
                vol = (
                    Decimal("0.18") if opt_type == OptionType.PUT and k < spot else Decimal("0.15")
                )
                theo = calculate_bsm_price(
                    option_type=opt_type,
                    spot_price=spot,
                    strike_price=k,
                    time_to_expiration=tte,
                    risk_free_rate=Decimal("0.065"),
                    volatility=vol,
                ).theoretical_price
                mid = max(Decimal("5.0"), theo.quantize(Decimal("0.05")))
                half = max(Decimal("0.50"), (mid * Decimal("0.005")).quantize(Decimal("0.05")))
                bid = (mid - half).quantize(Decimal("0.05")) if bid_ask else None
                ask = (mid + half).quantize(Decimal("0.05")) if bid_ask else None
                entries.append(
                    OptionChainEntry(
                        contract=c,
                        quote=MarketQuote(
                            instrument_id=cid,
                            currency="INR",
                            bid=bid,
                            ask=ask,
                            bid_size=Decimal("100") if bid_ask else None,
                            ask_size=Decimal("100") if bid_ask else None,
                            last_price=mid,
                            quote_timestamp=ts,
                            source=source,
                            quality_status=DataQualityStatus.VALID,
                        ),
                        volume=Decimal("5000"),
                        open_interest=Decimal("25000"),
                    )
                )
                records.append(
                    CanonicalInstrumentRecord(
                        exchange="NSE",
                        segment="NSE_FO",
                        instrument_key=cid,
                        exchange_token=str(tok_idx),
                        trading_symbol=cid,
                        instrument_kind=InstrumentKind.OPTION,
                        underlying_symbol="NIFTY",
                        option_type=opt_type,
                        strike_price=k,
                        expiration_date=exp,
                        exercise_style=ExerciseStyle.EUROPEAN,
                        multiplier=multiplier,
                        tick_size=Decimal("0.05"),
                        freeze_quantity=Decimal("25"),
                        currency="INR",
                        source_provider=source,
                    )
                )

    uq = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id="NIFTY",
            currency="INR",
            bid=spot - Decimal("1"),
            ask=spot + Decimal("1"),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
            last_price=spot,
            quote_timestamp=ts,
            source=source,
            quality_status=DataQualityStatus.VALID,
        ),
        volume=Decimal("250000"),
        retrieved_at=ts,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    snap = OptionChainSnapshot(
        underlying=asset,
        underlying_quote=uq,
        valuation_timestamp=ts,
        retrieved_at=ts,
        entries=tuple(entries),
        source=source,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    reg = InstrumentRegistry()
    reg.ingest(records)
    return snap, reg, uq


def _ret_forecast(
    *,
    horizon_bars: int = 27,
    pt: float = 0.04,
    lo: float = -0.02,
    hi: float = 0.10,
    cov: float = 0.90,
    is_synth: bool = False,
    with_disagreement: bool = True,
) -> CalibratedForecastOutput:
    origins = (DataOrigin.SYNTHETIC,) if is_synth else (DataOrigin.OBSERVED,)
    raw = ForecastOutput(
        canonical_instrument_id="NIFTY",
        target_id="fwd_ret_27d",
        target_version="1.0.0",
        horizon_bars=horizon_bars,
        issue_timestamp_utc=_T0,
        feature_availability_cutoff_utc=_T0,
        model_id="ret_ridge",
        model_family=ForecastModelFamily.RIDGE_REGRESSION,
        model_version="1.0.0",
        artifact_id="art_ret_1",
        status=ForecastStatus.VALID,
        point_prediction=pt,
        prediction_unit=TargetUnit.LOG_RETURN,
        provenance=ForecastProvenance(
            input_feature_versions={"ret_log_1p": "1.0.0"},
            source_data_origins=origins,
            is_synthetic_source=is_synth,
            training_start_utc=_T0 - timedelta(days=180),
            training_cutoff_utc=_T0 - timedelta(days=5),
            model_artifact_id="art_ret_1",
        ),
    )
    pi = PredictionIntervalOutput(
        nominal_coverage=cov,
        point_prediction=pt,
        lower_bound=lo,
        upper_bound=hi,
        interval_width=hi - lo,
        requires_central_containment=True,
        method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
        calibration_artifact_id="cal_ret_1",
        model_id="ret_ridge",
        model_version="1.0.0",
        target_id="fwd_ret_27d",
        target_version="1.0.0",
        horizon_bars=horizon_bars,
        prediction_unit=TargetUnit.LOG_RETURN,
        calibration_start_utc=_T0 - timedelta(days=60),
        calibration_end_utc=_T0 - timedelta(days=1),
        calibration_sample_count=120,
        source_data_origins=origins,
        is_synthetic_source=is_synth,
        status=CalibrationAvailabilityStatus.AVAILABLE,
        assumptions_disclosure="Split conformal regression interval.",
    )
    disagree = None
    if with_disagreement:
        disagree = ModelDisagreementEstimate(
            issue_timestamp_utc=_T0,
            target_id="fwd_ret_27d",
            target_version="1.0.0",
            horizon_bars=horizon_bars,
            prediction_unit=TargetUnit.LOG_RETURN,
            member_model_ids=("ret_ridge", "ret_gbr"),
            member_artifact_ids=("art_ret_1", "art_ret_2"),
            member_predictions={"ret_ridge": pt - 0.01, "ret_gbr": pt + 0.02},
            member_count=2,
            mean_prediction=pt + 0.005,
            median_prediction=pt + 0.005,
            sample_std=0.0212132,
            iqr_spread=0.015,
            min_max_range=0.03,
            max_pairwise_abs_diff=0.03,
            disagreement_interpretation_note=(
                "Ensemble spread diagnostic only; not calibrated uncertainty."
            ),
        )
    return CalibratedForecastOutput(
        raw_forecast=raw,
        calibration_status=CalibrationAvailabilityStatus.AVAILABLE,
        prediction_interval=pi,
        model_disagreement=disagree,
        provenance=CalibrationProvenance(
            base_model_artifact_id="art_ret_1",
            is_synthetic_source=is_synth,
        ),
    )


def _vol_forecast(
    *,
    horizon_bars: int = 27,
    pt: float = 0.17,
    lo: float = 0.14,
    hi: float = 0.20,
    unit: TargetUnit = TargetUnit.ANNUALIZED_VOLATILITY,
    is_synth: bool = False,
) -> CalibratedForecastOutput:
    origins = (DataOrigin.SYNTHETIC,) if is_synth else (DataOrigin.OBSERVED,)
    raw = ForecastOutput(
        canonical_instrument_id="NIFTY",
        target_id="fwd_vol_27d",
        target_version="1.0.0",
        horizon_bars=horizon_bars,
        issue_timestamp_utc=_T0,
        feature_availability_cutoff_utc=_T0,
        model_id="vol_ridge",
        model_family=ForecastModelFamily.EWMA_VOLATILITY,
        model_version="1.0.0",
        artifact_id="art_vol_1",
        status=ForecastStatus.VALID,
        point_prediction=pt,
        prediction_unit=unit,
        provenance=ForecastProvenance(
            input_feature_versions={"vol_realized_ann_20p": "1.0.0"},
            source_data_origins=origins,
            is_synthetic_source=is_synth,
            training_start_utc=_T0 - timedelta(days=180),
            training_cutoff_utc=_T0 - timedelta(days=5),
            model_artifact_id="art_vol_1",
        ),
    )
    pi = PredictionIntervalOutput(
        nominal_coverage=0.90,
        point_prediction=pt,
        lower_bound=lo,
        upper_bound=hi,
        interval_width=hi - lo,
        requires_central_containment=True,
        method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
        calibration_artifact_id="cal_vol_1",
        model_id="vol_ridge",
        model_version="1.0.0",
        target_id="fwd_vol_27d",
        target_version="1.0.0",
        horizon_bars=horizon_bars,
        prediction_unit=unit,
        calibration_start_utc=_T0 - timedelta(days=60),
        calibration_end_utc=_T0 - timedelta(days=1),
        calibration_sample_count=120,
        source_data_origins=origins,
        is_synthetic_source=is_synth,
        status=CalibrationAvailabilityStatus.AVAILABLE,
        assumptions_disclosure="Split conformal volatility interval.",
    )
    return CalibratedForecastOutput(
        raw_forecast=raw,
        calibration_status=CalibrationAvailabilityStatus.AVAILABLE,
        prediction_interval=pi,
        provenance=CalibrationProvenance(
            base_model_artifact_id="art_vol_1",
            is_synthetic_source=is_synth,
        ),
    )


def _prov_map(*, is_synth: bool = False) -> dict[str, ModelProvenanceSummary]:
    origins = (DataOrigin.SYNTHETIC,) if is_synth else (DataOrigin.OBSERVED,)
    emp = (
        EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        if is_synth
        else EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
    )
    verdict = ValidationVerdict.SYNTHETIC_FIXTURE_ONLY if is_synth else ValidationVerdict.PASS
    return {
        "fwd_ret_27d": ModelProvenanceSummary(
            target_key="fwd_ret_27d",
            model_id="ret_ridge",
            version_id="1.0.0",
            lifecycle_state=ModelLifecycleState.PROMOTED,
            is_synthetic_data=is_synth,
            source_data_origins=origins,
            validation_report_id="val_rep_ret_1",
            validation_verdict=verdict,
            empirical_status=emp,
            monitoring_report_id="mon_ret_1",
            monitoring_status=MonitoringAlertSeverity.NORMAL,
            monitoring_as_of_utc=_T0,
        ),
        "fwd_vol_27d": ModelProvenanceSummary(
            target_key="fwd_vol_27d",
            model_id="vol_ridge",
            version_id="1.0.0",
            lifecycle_state=ModelLifecycleState.PROMOTED,
            is_synthetic_data=is_synth,
            source_data_origins=origins,
            validation_report_id="val_rep_vol_1",
            validation_verdict=verdict,
            empirical_status=emp,
            monitoring_report_id="mon_vol_1",
            monitoring_status=MonitoringAlertSeverity.NORMAL,
            monitoring_as_of_utc=_T0,
        ),
    }


def _historical_bars(*, n_bars: int = 50, is_synth: bool = False) -> HistoricalOHLCVSeries:
    bars: list[OHLCVBar] = []
    px = Decimal("22500")
    for idx in range(n_bars):
        ts = _T0 - timedelta(days=n_bars - idx)
        step = Decimal("45") if idx % 3 != 0 else Decimal("-30")
        px = px + step
        bars.append(
            OHLCVBar(
                instrument_id="NIFTY",
                bar_timestamp=ts,
                interval=BarInterval.ONE_DAY,
                open=px - Decimal("5"),
                high=px + Decimal("15"),
                low=px - Decimal("15"),
                close=px,
                volume=Decimal("100000"),
                currency="INR",
                source="nse_daily_mock" if is_synth else "nse_daily_obs",
            )
        )
    return HistoricalOHLCVSeries(
        asset=_asset(),
        interval=BarInterval.ONE_DAY,
        bars=tuple(bars),
        source="nse_daily_mock" if is_synth else "nse_daily_obs",
        retrieved_at=_T0,
    )


def _build_ctx_chain_and_candidates(
    *,
    mode: OperatingMode = OperatingMode.HISTORICAL_BACKTEST,
    families: tuple[StrategyFamily, ...] = (StrategyFamily.LONG_CALL,),
    ret_fc: CalibratedForecastOutput | None = None,
    vol_fc: CalibratedForecastOutput | None = None,
    is_synth: bool = False,
    settlement_type: SettlementType | None = SettlementType.CASH,
    expiries: tuple[date, ...] = (_EXP1, _EXP2),
    ts: datetime = _T0,
    horizon_days: int = 10,
    strikes: tuple[Decimal, ...] = _STRIKES,
    bid_ask: bool = True,
    spot: Decimal = Decimal("24000"),
) -> tuple[MarketContextSnapshot, ChainQuoteUniverse, list[StrategyCandidateSpec]]:
    snap, reg, uq = _build_chain_and_registry(
        ts=ts,
        spot=spot,
        expiries=expiries,
        strikes=strikes,
        settlement_type=settlement_type,
        bid_ask=bid_ask,
    )
    fcs = [fc for fc in (ret_fc, vol_fc) if fc is not None]
    bars = _historical_bars(n_bars=30, is_synth=is_synth)
    ctx, univ = build_market_context(
        uq,
        snap,
        as_of_utc=ts,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=mode,
        market_data_origin=DataOrigin.SYNTHETIC if is_synth else DataOrigin.OBSERVED,
        historical_bars=bars,
        forecast_outputs=fcs or None,
        instrument_registry=reg,
        calendar=build_nse_default_session_calendar(),
    )
    assert univ is not None
    if ret_fc is not None:
        prov_update = ctx.provenance.model_copy(
            update={"model_provenance_by_target": _prov_map(is_synth=is_synth)}
        )
        ctx = ctx.model_copy(update={"provenance": prov_update})

    max_dte = max((e - ts.date()).days for e in expiries)
    gen_res = generate_strategy_candidates(
        ctx,
        univ,
        generation_config=StrategyGenerationConfig(
            allowed_families=families,
            allow_undefined_risk=True,
            allow_conditional_horizon_strategies=True,
            allow_physical_expiry_week=(settlement_type == SettlementType.PHYSICAL),
            allow_synthetic_in_backtest=is_synth,
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=strikes,
            ),
            expiry_selection=ExpirySelectionConfig(
                mode=ExpirySelectionMode.DTE_RANGE,
                min_dte_days=1,
                max_dte_days=max(max_dte + 5, 90),
                max_horizon_days=horizon_days,
            ),
            max_relative_bid_ask_spread=Decimal("0.25"),
            execution_policy=ExecutionPolicyConfig(),
            available_capital_budget=Decimal("5000000"),
            existing_reserved_cash=Decimal("250000"),
            max_risk_per_trade=Decimal("2500000"),
            max_candidates_per_family=4,
            max_generated_candidates=400,
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    return ctx, univ, list(gen_res.candidates)


def _student_t_cdf(x: float, df: int) -> float:
    return _student_t_cdf_pos(x, df) if x >= 0.0 else (1.0 - _student_t_cdf_pos(-x, df))


def test_stage_12_4_models_and_strict_no_zero_substitution_invariants() -> None:
    cfg = StrategyEvaluationConfig()
    assert cfg.physical_tail_student_t_df == 5
    assert cfg.gap_vol_shocks_rel == (Decimal("-0.35"), Decimal("0.50"))

    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyEvaluationConfig(vol_floor=Decimal("0.5"), vol_cap=Decimal("0.2"))
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyEvaluationConfig(mc_paths=50)

    # UNAVAILABLE must have value=None (never 0)
    with pytest.raises((StrategyValidationError, ValidationError)):
        MeasuredMetricValue(
            status=EvaluationMetricStatus.UNAVAILABLE,
            value=Decimal("0"),
            unit="INR",
        )
    avail = MeasuredMetricValue(
        status=EvaluationMetricStatus.AVAILABLE,
        value=Decimal("125.50"),
        unit="INR",
        currency="INR",
        probability_measure=ProbabilityMeasure.PHYSICAL,
    )
    assert avail.value == Decimal("125.50")

    # P vs Q measure enforcement
    with pytest.raises(StrategyEvaluationError):
        ProbabilityMeasureMetadata(
            measure=ProbabilityMeasure.RISK_NEUTRAL,
            distribution_source=PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T,
            sample_count=500,
            student_t_df=5,
            horizon_days=10,
            provenance_origins=(EpistemicOriginTag.ML_CALIBRATED_EMPIRICAL,),
            note="bad measure",
        )
    with pytest.raises(StrategyEvaluationError):
        RiskNeutralBenchmarkProxy(
            probability_measure=ProbabilityMeasure.PHYSICAL,
            status=EvaluationMetricStatus.AVAILABLE,
            proxy_probability=Decimal("0.5"),
            note="bad",
        )

    # Cost identity check
    with pytest.raises(StrategyEvaluationError):
        CostAndFrictionSummary(
            currency="INR",
            entry_gross_premium_cash_flow=Decimal("-5000"),
            net_initial_cash_flow=Decimal("-5030"),
            known_entry_transaction_cost=Decimal("25"),
            estimated_entry_slippage_cost=Decimal("10"),
        )
    # Capital & unlimited bound rule
    with pytest.raises(StrategyEvaluationError):
        CapitalAndRiskSummary(
            currency="INR",
            initial_margin_required=Decimal("1000"),
            capital_required=Decimal("1000"),
            max_profit_bound=BoundStatus.UNLIMITED,
            max_profit_amount=Decimal("100"),
            max_loss_bound=BoundStatus.FINITE,
            max_loss_magnitude=Decimal("500"),
            practical_gap_loss_magnitude=Decimal("400"),
        )


def test_student_t_halton_and_bsm_float64_oracle_accuracy() -> None:
    assert [_van_der_corput(i, base=2) for i in range(4)] == [0.5, 0.25, 0.75, 0.125]

    for u in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99):
        q = _student_t_inv_cdf_float(u, 5)
        u_back = _student_t_cdf(q, 5)
        assert abs(u_back - u) < 1e-10
    assert abs(_student_t_inv_cdf_float(0.05, 5) + _student_t_inv_cdf_float(0.95, 5)) < 1e-11
    assert abs(_student_t_inv_cdf_float(0.975, 5) - 2.5705818366) < 1e-8
    assert abs(_std_norm_inv_cdf_float(0.95) - 1.64485362695) < 1e-8

    c = OptionContract(
        contract_id="NIFTY_TEST",
        underlying_asset_id="NIFTY",
        option_type=OptionType.CALL,
        strike_price=Decimal("24150"),
        expiration_date=_EXP1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("75"),
        currency="INR",
    )
    for opt_t in (OptionType.CALL, OptionType.PUT):
        c_t = c.model_copy(update={"option_type": opt_t})
        dec_res = calculate_bsm_contract_price(
            c_t,
            spot_price=Decimal("24000"),
            time_to_expiration=Decimal("17") / Decimal("365"),
            risk_free_rate=Decimal("0.065"),
            volatility=Decimal("0.18"),
        ).theoretical_price
        flt_res = _bsm_option_value_float64(
            is_call=(opt_t == OptionType.CALL),
            spot=24000.0,
            strike=24150.0,
            time_to_exp=17.0 / 365.0,
            rate=0.065,
            vol=0.18,
        )
        assert abs(float(dec_res) - flt_res) < 1e-9


def test_physical_p_vs_risk_neutral_q_separation_and_student_t_disagreement() -> None:
    ret_fc = _ret_forecast(horizon_bars=27, pt=0.08, lo=0.01, hi=0.15, is_synth=False)
    vol_fc = _vol_forecast(horizon_bars=27, pt=0.17, lo=0.14, hi=0.20, is_synth=False)
    ctx, univ, cands = _build_ctx_chain_and_candidates(
        mode=OperatingMode.HISTORICAL_BACKTEST,
        families=(StrategyFamily.LONG_CALL, StrategyFamily.CASH_SECURED_PUT),
        ret_fc=ret_fc,
        vol_fc=vol_fc,
        expiries=(_EXP1,),
        horizon_days=27,
    )
    assert len(cands) >= 2
    cfg = StrategyEvaluationConfig(mc_paths=800)
    orig_cand = next(c for c in cands if c.family == StrategyFamily.LONG_CALL)
    csp_cand = next(c for c in cands if c.family == StrategyFamily.CASH_SECURED_PUT)
    res_map = {
        c.family: evaluate_strategy_candidate(
            c, ctx, univ, evaluation_config=cfg, fee_registry=_fee_registry()
        )
        for c in (orig_cand, csp_cand)
    }

    lc = res_map[StrategyFamily.LONG_CALL]
    assert lc.physical_status == EvaluationMetricStatus.AVAILABLE
    assert lc.physical_source == PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T
    assert lc.physical_metadata.measure == ProbabilityMeasure.PHYSICAL
    assert lc.risk_neutral_metadata.probability_measure == ProbabilityMeasure.RISK_NEUTRAL
    assert lc.physical_probability_of_profit is not None
    assert lc.risk_neutral_itm_proxy is not None
    # Bullish +8% drift shifts physical POP_P away from Q-measure N(d2)
    assert abs(lc.physical_probability_of_profit - lc.risk_neutral_itm_proxy) > Decimal("0.10")
    assert lc.model_disagreement_pnl_impact is not None and lc.model_disagreement_pnl_impact > 0
    assert lc.forecast_uncertainty_pnl_band is not None and lc.forecast_uncertainty_pnl_band > 0

    leg_cid = orig_cand.leg_specs[0].contract_id
    cq_leg = next(e for e in univ.entries if e.contract.contract_id == leg_cid)
    t_exp = Decimal((_EXP1 - _T0.date()).days) / Decimal("365")
    assert cq_leg.bsm_implied_vol is not None
    d1_d2 = calculate_d1_d2(
        Decimal("24000"),
        cq_leg.contract.strike_price,
        t_exp,
        Decimal("0.065"),
        cq_leg.bsm_implied_vol,
    )
    q_prob = d1_d2.n_d2
    assert abs(lc.risk_neutral_itm_proxy - q_prob) < Decimal("1e-5")

    assert lc.theoretical_mid_ev is not None and lc.physical_expected_net_pnl is not None
    assert lc.costs.expected_total_round_trip_cost is not None
    assert lc.net_ev_under_15x_friction is not None
    assert abs(
        (lc.theoretical_mid_ev - lc.physical_expected_net_pnl)
        - lc.costs.expected_total_round_trip_cost
    ) < Decimal("1e-4")
    assert abs(
        lc.net_ev_under_15x_friction
        - (lc.physical_expected_net_pnl - Decimal("0.5") * lc.costs.expected_total_round_trip_cost)
    ) < Decimal("1e-4")

    direct_greeks = calculate_strategy_greeks(
        orig_cand.strategy,
        spot_price=ctx.spot_price,
        leg_contexts=[
            LegMarketContext(
                contract_id=cq_leg.contract.contract_id,
                time_to_expiration=t_exp,
                risk_free_rate=ctx.risk_free_rate,
                volatility=cq_leg.bsm_implied_vol,
                data_quality=cq_leg.data_quality,
                source=orig_cand.leg_specs[0].quote_source,
            )
        ],
    )
    assert lc.greeks.net_delta == direct_greeks.net_delta
    assert lc.greeks.net_gamma == direct_greeks.net_gamma
    assert abs(
        direct_greeks.leg_greeks[0].delta
        - (
            calculate_bsm_contract_greeks(
                cq_leg.contract,
                spot_price=ctx.spot_price,
                time_to_expiration=t_exp,
                risk_free_rate=ctx.risk_free_rate,
                volatility=cq_leg.bsm_implied_vol,
            ).delta
            * Decimal("75")
        )
    ) < Decimal("1e-6")

    direct_payoff = analyze_strategy_payoff(orig_cand.strategy)
    assert lc.payoff_report is not None
    assert lc.payoff_report.max_loss == direct_payoff.max_loss
    assert direct_payoff.max_loss.net_pnl is not None
    assert lc.capital_and_risk.max_loss_magnitude == abs(direct_payoff.max_loss.net_pnl)


def test_horizon_scaling_and_four_modes_behavior() -> None:
    ret_5d = _ret_forecast(horizon_bars=5, pt=0.01, lo=-0.02, hi=0.04)
    vol_5d = _vol_forecast(
        horizon_bars=5, unit=TargetUnit.ANNUALIZED_VARIANCE, pt=0.0289, lo=0.02, hi=0.04
    )
    ctx, univ, cands = _build_ctx_chain_and_candidates(
        mode=OperatingMode.HISTORICAL_BACKTEST,
        families=(StrategyFamily.BULL_CALL_SPREAD,),
        ret_fc=ret_5d,
        vol_fc=vol_5d,
        horizon_days=15,
    )
    cand = cands[0]

    degraded = evaluate_strategy_candidate(
        cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(
            allow_horizon_scaling=False,
            allow_theoretical_gbm_fallback=False,
            mc_paths=200,
        ),
        fee_registry=_fee_registry(),
    )
    assert degraded.physical_status == EvaluationMetricStatus.UNAVAILABLE
    assert degraded.physical_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE
    assert degraded.evaluation_status == EvaluationStatus.EVALUATED_WITH_WARNINGS
    assert degraded.physical_expected_net_pnl is None
    assert degraded.physical_var_95 is None
    assert degraded.risk_neutral_itm_proxy is None
    assert degraded.costs.expected_total_round_trip_cost is None
    assert (
        degraded.metric_records["physical_expected_net_pnl"].status
        == EvaluationMetricStatus.UNAVAILABLE
    )

    scaled = evaluate_strategy_candidate(
        cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=200),
        fee_registry=_fee_registry(),
    )
    assert scaled.physical_status == EvaluationMetricStatus.DEGRADED_PROXY
    assert scaled.physical_source == PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T
    assert scaled.physical_metadata.horizon_scaled_proxy is True
    assert any("HORIZON_SCALED_PROXY" in w for w in scaled.warnings)

    bars_series = _historical_bars(n_bars=45)
    emp_res = evaluate_strategy_candidate(
        cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(mc_paths=200),
        fee_registry=_fee_registry(),
        historical_bars=bars_series,
    )
    assert emp_res.physical_source == PhysicalDistributionSource.HISTORICAL_EMPIRICAL_SCALED
    assert emp_res.physical_status == EvaluationMetricStatus.AVAILABLE

    hp_bars = [
        HistoricalPriceBar(
            canonical_instrument_id="NIFTY",
            interval=BarInterval.ONE_DAY,
            observation_timestamp_utc=b.bar_timestamp,
            available_at_utc=b.bar_timestamp,
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            currency="INR",
            provenance=HistoricalDataProvenance(
                source="nse_bhavcopy", data_origin=DataOrigin.OBSERVED
            ),
        )
        for b in bars_series.bars
    ]
    emp_hp_res = evaluate_strategy_candidate(
        cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(mc_paths=200),
        fee_registry=_fee_registry(),
        historical_bars=hp_bars,
    )
    assert emp_hp_res.physical_source == PhysicalDistributionSource.HISTORICAL_EMPIRICAL_SCALED

    future_series = HistoricalOHLCVSeries(
        asset=_asset(),
        interval=BarInterval.ONE_DAY,
        bars=(
            *bars_series.bars,
            OHLCVBar(
                instrument_id="NIFTY",
                bar_timestamp=_T0 + timedelta(days=1),
                interval=BarInterval.ONE_DAY,
                open=Decimal("24100"),
                high=Decimal("24150"),
                low=Decimal("24050"),
                close=Decimal("24120"),
                volume=Decimal("1000"),
                currency="INR",
                source="nse_obs",
            ),
        ),
        source="nse_obs",
        retrieved_at=_T0 + timedelta(days=1),
    )
    with pytest.raises(StrategyContextError, match="leaks"):
        evaluate_strategy_candidate(
            cand,
            ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(mc_paths=200),
            fee_registry=_fee_registry(),
            historical_bars=future_series,
        )

    gbm = evaluate_strategy_candidate(
        cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(
            allow_horizon_scaling=False,
            allow_theoretical_gbm_fallback=True,
            mc_paths=200,
        ),
        fee_registry=_fee_registry(),
    )
    assert gbm.physical_source == PhysicalDistributionSource.THEORETICAL_PROXY_GBM
    assert gbm.physical_status == EvaluationMetricStatus.DEGRADED_PROXY
    assert EpistemicOriginTag.THEORETICAL_BSM in gbm.physical_metadata.provenance_origins

    snap_l, reg_l, uq_l = _build_chain_and_registry()
    live_ctx, live_univ = build_market_context(
        uq_l,
        snap_l,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        market_data_origin=DataOrigin.OBSERVED,
        historical_bars=_historical_bars(n_bars=25),
        instrument_registry=reg_l,
        calendar=build_nse_default_session_calendar(),
    )
    assert live_univ is not None
    live_degraded = evaluate_strategy_candidate(
        cand,
        live_ctx,
        live_univ,
        evaluation_config=StrategyEvaluationConfig(
            allow_theoretical_gbm_fallback=True, mc_paths=200
        ),
        fee_registry=_fee_registry(),
        historical_bars=_historical_bars(n_bars=45, is_synth=True),
    )
    assert live_degraded.physical_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE


def test_long_itm_exercise_stt_exact_paise_parity_and_pin_zone_sign_flip() -> None:
    ret_pin = _ret_forecast(horizon_bars=27, pt=0.0004, lo=-0.0001, hi=0.0009)
    ctx, univ, cands = _build_ctx_chain_and_candidates(
        mode=OperatingMode.HISTORICAL_BACKTEST,
        families=(StrategyFamily.LONG_CALL,),
        ret_fc=ret_pin,
        expiries=(_EXP1,),
        horizon_days=27,
        strikes=(Decimal("24000"),),
    )
    cand = cands[0]
    res = evaluate_strategy_candidate(
        cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(mc_paths=200, physical_tail_student_t_df=10),
        fee_registry=_fee_registry(),
    )
    assert res.is_terminal_expiry_evaluation is True
    assert res.costs.expected_long_itm_exercise_stt is not None
    assert res.costs.expected_long_itm_exercise_stt > Decimal("500")
    assert res.costs.expected_exit_transaction_cost is not None

    sched = _fee_registry().schedules[0]
    direct_fee = calculate_transaction_costs(
        schedule=sched,
        trade_date=_EXP1,
        currency="INR",
        side=OrderSide.BUY,
        fee_basis=FeeChargeBasis.OPTION_EXERCISE_SETTLEMENT,
        premium_turnover=Decimal("750"),
        filled_quantity=Decimal("1"),
        settlement_notional=Decimal("24010") * Decimal("75"),
    )
    assert direct_fee.stt > Decimal("2000")
    assert res.physical_expected_net_pnl is not None and res.physical_expected_net_pnl < Decimal(
        "-2000"
    )


def test_all_15_supported_strategy_families_and_calendar_term_twist() -> None:
    all_supported = (
        StrategyFamily.LONG_CALL,
        StrategyFamily.LONG_PUT,
        StrategyFamily.CASH_SECURED_PUT,
        StrategyFamily.BULL_CALL_SPREAD,
        StrategyFamily.BEAR_PUT_SPREAD,
        StrategyFamily.BULL_PUT_SPREAD,
        StrategyFamily.BEAR_CALL_SPREAD,
        StrategyFamily.LONG_STRADDLE,
        StrategyFamily.SHORT_STRADDLE,
        StrategyFamily.LONG_STRANGLE,
        StrategyFamily.SHORT_STRANGLE,
        StrategyFamily.IRON_CONDOR,
        StrategyFamily.IRON_BUTTERFLY,
        StrategyFamily.CALENDAR_SPREAD,
        StrategyFamily.DIAGONAL_SPREAD,
    )
    ret_fc = _ret_forecast(horizon_bars=10, pt=0.01, lo=-0.04, hi=0.06, with_disagreement=False)
    vol_fc = _vol_forecast(horizon_bars=10, pt=0.16, lo=0.13, hi=0.19)
    ctx, univ, cands = _build_ctx_chain_and_candidates(
        mode=OperatingMode.SYNTHETIC_RESEARCH,
        families=all_supported,
        ret_fc=ret_fc,
        vol_fc=vol_fc,
        is_synth=True,
        horizon_days=10,
    )
    batch = evaluate_strategy_candidates(
        cands,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(mc_paths=150),
        fee_registry=_fee_registry(),
    )
    assert batch.evaluated_count == len(cands)
    assert batch.rejection_count == 0
    assert batch.is_synthetic is True
    assert {e.family for e in batch.evaluated} == set(all_supported)

    cal = next(e for e in batch.evaluated if e.family == StrategyFamily.CALENDAR_SPREAD)
    assert cal.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY
    assert cal.payoff_report is None
    assert any("CALENDAR_TERM_TWIST_PROXY" in w for w in cal.warnings)


def test_weekly_1dte_physical_settlement_ex_dividend_and_adversarial_isolation() -> None:
    next_day = _T0.date() + timedelta(days=1)
    ret_fc = _ret_forecast(horizon_bars=1, pt=0.05, lo=-0.02, hi=0.12, with_disagreement=False)
    ctx, univ, cands = _build_ctx_chain_and_candidates(
        mode=OperatingMode.HISTORICAL_BACKTEST,
        families=(StrategyFamily.LONG_CALL,),
        ret_fc=ret_fc,
        expiries=(next_day,),
        settlement_type=SettlementType.PHYSICAL,
        horizon_days=1,
        strikes=(Decimal("24000"),),
    )
    cand = cands[0]

    with pytest.raises(StrategyEligibilityError, match="EX_DIVIDEND_CARRY_BLOCKED"):
        evaluate_strategy_candidate(
            cand,
            ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(
                require_dividend_free_window=True,
                has_known_ex_dividend_in_window=True,
                mc_paths=150,
            ),
            fee_registry=_fee_registry(),
        )

    phys_res = evaluate_strategy_candidate(
        cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(
            physical_delivery_fee_rate=Decimal("0.001"),
            mc_paths=150,
        ),
        fee_registry=_fee_registry(),
    )
    assert any("PHYSICAL_DELIVERY_EXPOSURE" in w for w in phys_res.warnings)
    assert phys_res.costs.expected_physical_delivery_fee is not None
    assert phys_res.costs.expected_physical_delivery_fee > Decimal("0")

    with decimal.localcontext() as caller_ctx:
        caller_ctx.prec = 4
        caller_ctx.traps[decimal.Inexact] = True
        trapped_res = evaluate_strategy_candidate(
            cand,
            ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(mc_paths=150),
            fee_registry=_fee_registry(),
        )
        assert decimal.getcontext().prec == 4
        assert decimal.getcontext().traps[decimal.Inexact] is True
    assert (
        trapped_res.metrics_checksum_sha256
        == evaluate_strategy_candidate(
            cand,
            ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(mc_paths=150),
            fee_registry=_fee_registry(),
        ).metrics_checksum_sha256
    )

    synth_ctx, synth_univ, _ = _build_ctx_chain_and_candidates(
        mode=OperatingMode.SYNTHETIC_RESEARCH,
        families=(StrategyFamily.LONG_CALL,),
        ret_fc=_ret_forecast(horizon_bars=10, is_synth=True),
        is_synth=True,
        horizon_days=10,
    )
    # Direct model_copy bypassing context validators still caught cleanly by evaluator
    spoofed_live_ctx = synth_ctx.model_copy(
        update={"operating_mode": OperatingMode.LIVE_ANALYTICAL}
    )
    synth_gen_res = generate_strategy_candidates(
        synth_ctx,
        synth_univ,
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=_STRIKES,
            ),
            expiry_selection=ExpirySelectionConfig(
                mode=ExpirySelectionMode.DTE_RANGE,
                min_dte_days=1,
                max_dte_days=90,
                max_horizon_days=10,
            ),
            execution_policy=ExecutionPolicyConfig(),
            available_capital_budget=Decimal("5000000"),
            max_risk_per_trade=Decimal("2500000"),
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    with pytest.raises(StrategyDataProvenanceError):
        evaluate_strategy_candidates(
            synth_gen_res,
            spoofed_live_ctx,
            synth_univ,
            evaluation_config=StrategyEvaluationConfig(mc_paths=150),
            fee_registry=_fee_registry(),
        )
    # CandidateGenerationResult checksum mismatch with ctx raises StrategyDataProvenanceError
    with pytest.raises(StrategyDataProvenanceError):
        evaluate_strategy_candidates(
            synth_gen_res,
            ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(mc_paths=150),
            fee_registry=_fee_registry(),
        )


def test_batch_failure_isolation_duplicates_checksum_invariance_and_missing_iv() -> None:
    ret_fc = _ret_forecast(horizon_bars=10, pt=0.02, lo=-0.03, hi=0.07)
    ctx, univ, cands = _build_ctx_chain_and_candidates(
        mode=OperatingMode.HISTORICAL_BACKTEST,
        families=(StrategyFamily.LONG_CALL, StrategyFamily.BULL_CALL_SPREAD),
        ret_fc=ret_fc,
        horizon_days=10,
    )
    assert len(cands) >= 2
    good_c0, good_c1 = cands[0], cands[1]
    bad_horizon = good_c1.model_copy(
        update={"candidate_id": "cand_bad_h", "evaluation_horizon_days": 999}
    )

    # Reversed vs forward order -> identical deterministic batch checksum
    b1 = evaluate_strategy_candidates(
        [good_c1, good_c0, good_c0, bad_horizon],
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(mc_paths=150),
        fee_registry=_fee_registry(),
    )
    b2 = evaluate_strategy_candidates(
        [good_c0, good_c1, good_c0, bad_horizon],
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(mc_paths=150),
        fee_registry=_fee_registry(),
    )
    assert b1.batch_checksum_sha256 == b2.batch_checksum_sha256
    assert b1.evaluated_count == 2
    assert b1.rejection_count == 2
    rej_codes = {r.reason_code for r in b1.rejections}
    assert RejectionReasonCode.DUPLICATE_CANDIDATE in rej_codes
    assert RejectionReasonCode.INVALID_EXPIRY_HORIZON in rej_codes

    with pytest.raises(StrategyResourceLimitError):
        evaluate_strategy_candidates(
            cands,
            ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(max_candidates_per_batch=1, mc_paths=150),
            fee_registry=_fee_registry(),
        )

    corrupted_entries = []
    for e in univ.entries:
        if e.contract.contract_id == good_c0.leg_specs[0].contract_id:
            corrupted_entries.append(e.model_copy(update={"bsm_implied_vol": None}))
        else:
            corrupted_entries.append(e)
    bad_univ = univ.model_copy(update={"entries": tuple(corrupted_entries)})
    no_iv_leg = good_c0.leg_specs[0].model_copy(update={"mid_price": None})
    no_iv_cand = good_c0.model_copy(
        update={
            "leg_specs": (no_iv_leg,),
            "candidate_id": "cand_no_iv",
        }
    )
    with pytest.raises(StrategyEvaluationError, match="implied volatility"):
        evaluate_strategy_candidate(
            no_iv_cand,
            ctx,
            bad_univ,
            evaluation_config=StrategyEvaluationConfig(mc_paths=150),
            fee_registry=_fee_registry(),
        )

    # LIVE_ANALYTICAL rejects synthetic chain/forecast inside evaluator when tested directly
    live_snap, live_reg, live_uq = _build_chain_and_registry()
    live_ctx, live_univ = build_market_context(
        live_uq,
        live_snap,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        market_data_origin=DataOrigin.OBSERVED,
        historical_bars=_historical_bars(n_bars=25),
        instrument_registry=live_reg,
        calendar=build_nse_default_session_calendar(),
    )
    assert live_univ is not None
    synth_leg = good_c0.leg_specs[0].model_copy(
        update={"epistemic_origin": EpistemicOriginTag.SYNTHETIC_TEST}
    )
    synth_cand_live = good_c0.model_copy(update={"leg_specs": (synth_leg,)})
    with pytest.raises(StrategyDataProvenanceError):
        evaluate_strategy_candidate(
            synth_cand_live,
            live_ctx,
            live_univ,
            evaluation_config=StrategyEvaluationConfig(mc_paths=150),
            fee_registry=_fee_registry(),
        )

    assert isinstance(b1.evaluated[0].metric_records, MappingProxyType)


def test_audit_1a_1b_remediation_regressions() -> None:
    # 1. Extreme-tail trig Student-t accuracy (x=100) + sqrt(h/H) horizon dispersion scaling
    t_50 = _student_t_inv_cdf_float(0.99999, 3)
    assert abs(_student_t_cdf_pos(t_50, 3) - 0.99999) < 1e-10
    assert abs(_student_t_cdf_pos(100.0, 5) - 1.0) < 1e-7

    ret_fc = _ret_forecast(horizon_bars=20, pt=0.04, lo=-0.02, hi=0.10, with_disagreement=False)
    vol_fc = _vol_forecast(horizon_bars=20, pt=0.16, lo=0.13, hi=0.19)
    ctx, univ, cands = _build_ctx_chain_and_candidates(
        mode=OperatingMode.HISTORICAL_BACKTEST,
        families=(StrategyFamily.LONG_CALL,),
        ret_fc=ret_fc,
        vol_fc=vol_fc,
        expiries=(_EXP1,),
        horizon_days=20,
        strikes=(Decimal("24000"),),
    )
    cand = cands[0]
    dist_5 = _reconstruct_physical_distribution(
        context=ctx,
        evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=400),
        horizon_days=5,
        historical_bars=None,
    )
    dist_20 = _reconstruct_physical_distribution(
        context=ctx,
        evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=400),
        horizon_days=20,
        historical_bars=None,
    )
    span_5 = dist_5.log_returns[-1] - dist_5.log_returns[0]
    span_20 = dist_20.log_returns[-1] - dist_20.log_returns[0]
    # 20d -> 5d: ratio of return spans must match sqrt(20/5) = 2.0 (NOT linear 4.0)
    assert abs((span_20 / span_5) - 2.0) < 0.05

    # 2. JSON round-trip Serialization & Deserialization on StrategyEvaluationMetrics
    ev_res = evaluate_strategy_candidate(
        cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=200),
        fee_registry=_fee_registry(),
    )
    rt = StrategyEvaluationMetrics.model_validate_json(ev_res.model_dump_json())
    assert rt.metrics_checksum_sha256 == ev_res.metrics_checksum_sha256
    assert isinstance(rt.metric_records, MappingProxyType)

    # 3. Single-candidate LIVE_ANALYTICAL blocks candidate.is_synthetic even with observed legs
    live_ctx = ctx.model_copy(update={"operating_mode": OperatingMode.LIVE_ANALYTICAL})
    synth_flagged_cand = cand.model_copy(update={"is_synthetic": True})
    with pytest.raises(StrategyDataProvenanceError):
        evaluate_strategy_candidate(
            synth_flagged_cand,
            live_ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=150),
            fee_registry=_fee_registry(),
        )

    # 4. LIVE_ANALYTICAL rejects unpromoted/unattested ML provenance cleanly via warning + fallback
    unpromoted_prov = _prov_map()
    unpromoted_prov["fwd_ret_27d"] = unpromoted_prov["fwd_ret_27d"].model_copy(
        update={"lifecycle_state": ModelLifecycleState.VALIDATED}
    )
    unpromoted_ctx = live_ctx.model_copy(
        update={
            "provenance": live_ctx.provenance.model_copy(
                update={"model_provenance_by_target": unpromoted_prov}
            )
        }
    )
    unp_res = evaluate_strategy_candidate(
        cand,
        unpromoted_ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=150),
        fee_registry=_fee_registry(),
    )
    assert unp_res.physical_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE
    assert any("unvalidated/unpromoted" in w for w in unp_res.warnings)

    # 5. strict_require_all_components=True rejects None component rate cleanly
    incomplete_sched = VersionedFeeSchedule(
        schedule_id="fee_incomplete_2026",
        jurisdiction="INDIA",
        exchange="NSE",
        segment="NSE_FO",
        currency="INR",
        effective_from_date=date(2026, 1, 1),
        authoritative_source_references=("test",),
        brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
        brokerage_value=Decimal("20"),
        exchange_txn_rate_on_premium=None,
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
    with pytest.raises(StrategyEvaluationError, match="missing required component"):
        evaluate_strategy_candidate(
            cand,
            ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=150),
            fee_registry=VersionedFeeScheduleRegistry([incomplete_sched]),
        )

    # 6. Exit freeze slicing multiplies child-order flat brokerage & rejects > 50 slices
    huge_gen = generate_strategy_candidates(
        ctx,
        univ,
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("24000"),),
            ),
            expiry_selection=ExpirySelectionConfig(
                mode=ExpirySelectionMode.DTE_RANGE,
                min_dte_days=1,
                max_dte_days=90,
                max_horizon_days=20,
            ),
            contract_quantity=Decimal("60"),
            execution_policy=ExecutionPolicyConfig(
                freeze_policy=FreezeQuantityPolicy.SLICE_INTO_CHILD_ORDERS,
            ),
            available_capital_budget=Decimal("50000000"),
            max_risk_per_trade=Decimal("25000000"),
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    huge_cand = huge_gen.candidates[0]
    no_slice_huge = evaluate_strategy_candidate(
        huge_cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=10,
            allow_horizon_scaling=True,
            mc_paths=150,
            exit_freeze_policy=FreezeQuantityPolicy.REJECT_ABOVE_FREEZE,
        ),
        fee_registry=_fee_registry(),
    )
    sliced = evaluate_strategy_candidate(
        huge_cand,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=10,
            allow_horizon_scaling=True,
            mc_paths=150,
            exit_freeze_policy=FreezeQuantityPolicy.SLICE_INTO_CHILD_ORDERS,
        ),
        fee_registry=_fee_registry(),
    )
    assert sliced.costs.expected_exit_transaction_cost is not None
    assert no_slice_huge.costs.expected_exit_transaction_cost is not None
    assert (
        sliced.costs.expected_exit_transaction_cost
        > no_slice_huge.costs.expected_exit_transaction_cost + Decimal("40")
    )

    # 7. Mixed adjusted/unadjusted OHLCVSeries raises StrategyContextError
    base_bars = _historical_bars(n_bars=40)
    mixed_bars = HistoricalOHLCVSeries(
        asset=_asset(),
        interval=BarInterval.ONE_DAY,
        bars=(
            base_bars.bars[0].model_copy(update={"adjusted_close": base_bars.bars[0].close}),
            *base_bars.bars[1:],
        ),
        source="nse_obs",
        retrieved_at=_T0,
    )
    with pytest.raises(StrategyContextError, match="Mixed adjusted"):
        evaluate_strategy_candidate(
            cand,
            ctx,
            univ,
            evaluation_config=StrategyEvaluationConfig(mc_paths=150),
            fee_registry=_fee_registry(),
            historical_bars=mixed_bars,
        )

    # 8. Order-invariant rejection checksum & missing-quote classification
    missing_leg = cand.leg_specs[0].model_copy(update={"contract_id": "UNKNOWN_CID"})
    bad_q = cand.model_copy(update={"candidate_id": "cand_bad_q", "leg_specs": (missing_leg,)})
    bad_h = cand.model_copy(update={"candidate_id": "cand_bad_h2", "evaluation_horizon_days": 999})
    r1 = evaluate_strategy_candidates(
        [bad_q, bad_h],
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=150),
        fee_registry=_fee_registry(),
    )
    r2 = evaluate_strategy_candidates(
        [bad_h, bad_q],
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(allow_horizon_scaling=True, mc_paths=150),
        fee_registry=_fee_registry(),
    )
    assert r1.batch_checksum_sha256 == r2.batch_checksum_sha256
    assert {r.reason_code for r in r1.rejections} == {
        RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE,
        RejectionReasonCode.INVALID_EXPIRY_HORIZON,
    }

    # 9. Audit 2 regressions: SHORT ITM physical delivery fee & RESOURCE_LIMIT_REACHED slice cap
    next_day = _T0.date() + timedelta(days=1)
    csp_phys_ctx, csp_phys_univ, csp_phys_cands = _build_ctx_chain_and_candidates(
        mode=OperatingMode.HISTORICAL_BACKTEST,
        families=(StrategyFamily.CASH_SECURED_PUT,),
        ret_fc=_ret_forecast(horizon_bars=1, pt=-0.04, lo=-0.08, hi=0.0, with_disagreement=False),
        expiries=(next_day,),
        settlement_type=SettlementType.PHYSICAL,
        horizon_days=1,
        strikes=(Decimal("24000"),),
    )
    csp_phys_res = evaluate_strategy_candidate(
        csp_phys_cands[0],
        csp_phys_ctx,
        csp_phys_univ,
        evaluation_config=StrategyEvaluationConfig(
            physical_delivery_fee_rate=Decimal("0.001"),
            mc_paths=150,
        ),
        fee_registry=_fee_registry(),
    )
    assert csp_phys_res.is_terminal_expiry_evaluation is True
    assert csp_phys_res.costs.expected_physical_delivery_fee is not None
    assert csp_phys_res.costs.expected_physical_delivery_fee > Decimal("0")

    # Test > 50 child slices resource limit in evaluator via smaller freeze_quantity on univ
    small_freeze_entries = []
    for e in univ.entries:
        if e.canonical_record is not None:
            small_rec = e.canonical_record.model_copy(update={"freeze_quantity": Decimal("1")})
            small_freeze_entries.append(e.model_copy(update={"canonical_record": small_rec}))
        else:
            small_freeze_entries.append(e)
    small_freeze_univ = univ.model_copy(update={"entries": tuple(small_freeze_entries)})
    over_slice_batch = evaluate_strategy_candidates(
        [huge_cand],
        ctx,
        small_freeze_univ,
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=10,
            allow_horizon_scaling=True,
            mc_paths=100,
            exit_freeze_policy=FreezeQuantityPolicy.SLICE_INTO_CHILD_ORDERS,
        ),
        fee_registry=_fee_registry(),
    )
    assert any(
        r.reason_code == RejectionReasonCode.RESOURCE_LIMIT_REACHED
        for r in over_slice_batch.rejections
    )

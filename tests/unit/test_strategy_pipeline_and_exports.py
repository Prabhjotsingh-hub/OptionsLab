"""Unit, export, failure-mode, determinism & boundary tests for Phase 12.8 pipeline."""

from __future__ import annotations

import ast
import decimal
import importlib
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Decimal, Inexact, Rounded, localcontext
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import strategy
from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import BrokeragePricingKind
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.models import ExecutionPolicyConfig
from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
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
from core.models.portfolio import Portfolio, PortfolioCashBalance
from core.models.portfolio_valuation import PortfolioAssetMarketInput, PortfolioMarketSnapshot
from core.models.risk import LegMarketContext
from core.pricing import calculate_bsm_price
from market_data.historical.calendars import build_nse_default_session_calendar
from market_data.historical.enums import DataOrigin
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentRegistry
from market_data.policies import StalenessPolicy
from ml.validation.enums import EmpiricalValidationStatus
from strategy.enums import (
    EpistemicOriginTag,
    ExpirySelectionMode,
    ExplanationCompletenessStatus,
    MarketContextStatus,
    OperatingMode,
    PipelineOutcomeStatus,
    PipelineStageName,
    PipelineStageStatus,
    RejectionReasonCode,
    StrategyFamily,
    StrikeSelectionMode,
    WeightCalibrationStatus,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyEngineError,
    StrategyEvaluationError,
    StrategyPortfolioError,
    StrategyResourceLimitError,
    StrategyStaleDataError,
    StrategyValidationError,
)
from strategy.models import (
    ExpirySelectionConfig,
    PortfolioOverlayConfig,
    RankingWeightSpec,
    RepositoryDataAvailabilityReport,
    StrategyEngineConfig,
    StrategyEvaluationConfig,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrategyPipelineRequest,
    StrategyPipelineResult,
    StrategyRankingConfig,
    StrategyValidationConfig,
    StrategyValidationRequest,
    StrikeSelectionConfig,
    compute_strategy_pipeline_result_checksum,
)
from strategy.pipeline import generate_strategy_recommendations, run_strategy_pipeline

_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP1 = date(2026, 5, 28)


def _nifty_asset() -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )


def _fee_registry() -> VersionedFeeScheduleRegistry:
    return VersionedFeeScheduleRegistry(
        [
            VersionedFeeSchedule(
                schedule_id="fee_128_unit",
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


def _margin_registry() -> VersionedMarginScheduleRegistry:
    return VersionedMarginScheduleRegistry(
        [
            MarginScheduleConfig(
                schedule_id="margin_128_unit",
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


def _build_chain_and_registry(
    *,
    source: str = "synthetic_feed_128",
    ts: datetime = _T0,
    reversed_entries: bool = False,
) -> tuple[UnderlyingQuote, OptionChainSnapshot, InstrumentRegistry, HistoricalOHLCVSeries]:
    asset = _nifty_asset()
    spot = Decimal("24000")
    rate = Decimal("0.065")
    entries: list[OptionChainEntry] = []
    recs: list[CanonicalInstrumentRecord] = []
    tok = 70000
    tag = _EXP1.strftime("%d%b%y").upper()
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
                expiration_date=_EXP1,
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
                        bid=(mid - Decimal("1.0")).quantize(Decimal("0.05")),
                        ask=(mid + Decimal("1.0")).quantize(Decimal("0.05")),
                        last_price=mid,
                        currency="INR",
                        quote_timestamp=ts,
                        quality_status=DataQualityStatus.VALID,
                        source=source,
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
                    expiration_date=_EXP1,
                    exercise_style=ExerciseStyle.EUROPEAN,
                    multiplier=Decimal("25"),
                    tick_size=Decimal("0.05"),
                    freeze_quantity=Decimal("50"),
                    currency="INR",
                    source_provider=source,
                )
            )

    if reversed_entries:
        entries.reverse()

    uq = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id="NIFTY",
            bid=spot - Decimal("1"),
            ask=spot + Decimal("1"),
            last_price=spot,
            currency="INR",
            quote_timestamp=ts,
            quality_status=DataQualityStatus.VALID,
            source=source,
            bid_size=Decimal("1000"),
            ask_size=Decimal("1000"),
        ),
        volume=Decimal("500000"),
        retrieved_at=ts,
        session_status=TradingSessionStatus.REGULAR,
        latency_class=DataLatencyClass.REAL_TIME,
    )
    chain = OptionChainSnapshot(
        underlying=asset,
        underlying_quote=uq,
        valuation_timestamp=ts,
        retrieved_at=ts,
        entries=tuple(entries),
        source=source,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    bars: list[OHLCVBar] = []
    px = Decimal("22000")
    for idx in range(25):
        bts = ts - timedelta(days=25 - idx)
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
                source=source,
            )
        )
        px = close_px
    series = HistoricalOHLCVSeries(
        asset=asset,
        interval=BarInterval.ONE_DAY,
        bars=tuple(bars),
        source=source,
        retrieved_at=ts,
    )
    reg = InstrumentRegistry()
    reg.ingest(recs)
    return uq, chain, reg, series


def _engine_config(
    *,
    mode: OperatingMode = OperatingMode.SYNTHETIC_RESEARCH,
    allow_partial_results: bool = True,
    fail_on_ineligible_context: bool = False,
    require_empirical_validation: bool = False,
    allow_gbm_fallback: bool = True,
    min_expected_roc: Decimal = Decimal("-1.0"),
    require_15x: bool = False,
    exact_strikes: tuple[Decimal, ...] = (Decimal("23700"), Decimal("24000"), Decimal("24300")),
    require_portfolio: bool = False,
    max_generated: int = 100,
) -> StrategyEngineConfig:
    return StrategyEngineConfig(
        operating_mode=mode,
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        ),
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.BULL_CALL_SPREAD, StrategyFamily.LONG_CALL),
            expiry_selection=ExpirySelectionConfig(
                mode=ExpirySelectionMode.EXACT_EXPIRY,
                exact_expiries=(_EXP1,),
            ),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=exact_strikes,
            ),
            execution_policy=ExecutionPolicyConfig(),
            available_capital_budget=Decimal("1500000"),
            max_risk_per_trade=Decimal("800000"),
            max_candidates_per_family=min(25, max_generated),
            max_generated_candidates=max_generated,
        ),
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=20,
            mc_paths=100,
            allow_theoretical_gbm_fallback=allow_gbm_fallback,
        ),
        portfolio_config=PortfolioOverlayConfig(require_portfolio_assessment=require_portfolio),
        ranking_config=StrategyRankingConfig(
            min_expected_roc=min_expected_roc,
            require_positive_15x_friction_ev=require_15x,
            require_portfolio_assessment=require_portfolio,
        ),
        allow_partial_results=allow_partial_results,
        fail_on_ineligible_context=fail_on_ineligible_context,
        require_empirical_validation=require_empirical_validation,
    )


def test_root_exports_completeness_lazy_loading_and_isolation() -> None:
    """Verify strategy/__init__.py exports, __all__, privacy, laziness, and zero side effects."""
    submodules = [
        "strategy.context",
        "strategy.enums",
        "strategy.evaluator",
        "strategy.exceptions",
        "strategy.explainer",
        "strategy.generator",
        "strategy.models",
        "strategy.pipeline",
        "strategy.portfolio_overlay",
        "strategy.ranking",
        "strategy.universe",
        "strategy.validation",
    ]
    expected_union: set[str] = set()
    for mod_name in submodules:
        mod = importlib.import_module(mod_name)
        mod_all = getattr(mod, "__all__", ())
        assert mod_all, f"{mod_name}.__all__ must not be empty"
        expected_union.update(mod_all)

    assert set(strategy.__all__) == expected_union
    assert len(strategy.__all__) == len(set(strategy.__all__))
    assert all(not name.startswith("_") for name in strategy.__all__)
    assert "calculation_decimal_context" not in strategy.__all__

    for sym in strategy.__all__:
        val = getattr(strategy, sym)
        assert val is not None
        assert sym in dir(strategy)

    with pytest.raises(AttributeError):
        _ = strategy._run_stage
    with pytest.raises(AttributeError):
        _ = strategy.nonexistent_public_symbol

    # Verify in a clean subprocess that `import strategy` does NOT eagerly load heavy submodules,
    # UI, broker, network, or numerical libraries, and that `from strategy import *` works cleanly.
    repo_root = str(Path(__file__).resolve().parents[2])
    code_lazy = (
        "import sys, strategy; "
        "loaded = set(sys.modules); "
        "forbidden = {'app', 'streamlit', 'httpx', 'websockets', 'numpy', "
        "'strategy.pipeline', 'strategy.context', 'strategy.validation', "
        "'strategy.evaluator', 'strategy.portfolio_overlay'}; "
        "overlap = loaded & forbidden; "
        "assert not overlap, f'Eagerly loaded forbidden modules: {overlap}'; "
        "from strategy import run_strategy_pipeline; "
        "assert callable(run_strategy_pipeline)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code_lazy],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed: {proc.stderr}"

    code_star = (
        "ns = {}; "
        "exec('from strategy import *', ns); "
        "import strategy; "
        "missing = [s for s in strategy.__all__ if s not in ns]; "
        "assert not missing, f'Missing from star import: {missing}'"
    )
    proc_star = subprocess.run(
        [sys.executable, "-c", code_star],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_star.returncode == 0, f"Star import check failed: {proc_star.stderr}"


def test_pipeline_request_config_and_result_contract_validation() -> None:
    """Verify strict Pydantic v2 validation and tamper-resistance across new pipeline models."""
    uq, chain, _, _ = _build_chain_and_registry()
    fee_reg = _fee_registry()
    margin_reg = _margin_registry()
    cfg = _engine_config()

    # Reject LIVE_ANALYTICAL disabling require_non_synthetic_in_live
    with pytest.raises(StrategyDataProvenanceError):
        StrategyEngineConfig(
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            freshness_config=cfg.freshness_config,
            generation_config=cfg.generation_config,
            ranking_config=StrategyRankingConfig(require_non_synthetic_in_live=False),
        )

    # Reject invalid request inputs
    with pytest.raises(StrategyValidationError):
        run_strategy_pipeline("bad_request")  # type: ignore[arg-type]

    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyPipelineRequest(
            as_of_utc=datetime(2026, 5, 1, 10, 0),  # noqa: DTZ001
            risk_free_rate=Decimal("0.065"),
            engine_config=cfg,
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_quote=uq,
            option_chain=chain,
        )

    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyPipelineRequest(
            as_of_utc=_T0,
            risk_free_rate=0.065,  # type: ignore[arg-type]
            engine_config=cfg,
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_quote=uq,
            option_chain=chain,
        )

    # Validation request operating_mode mismatch / future timestamp rejected
    bad_val_req = StrategyValidationRequest(
        validation_id="vr_bad_mode",
        strategy_family=StrategyFamily.LONG_CALL,
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        as_of_utc=_T0,
        data_availability=RepositoryDataAvailabilityReport(
            assessment_timestamp_utc=_T0,
            has_observed_underlying_bars=False,
            observed_underlying_bar_count=0,
            has_observed_option_chains=False,
            observed_option_chain_count=0,
            has_fee_schedules=True,
            has_margin_schedules=True,
            has_valid_empirical_calibration=False,
            has_valid_ml_artifacts=False,
            is_empirical_ready=False,
            missing_datasets=("historical_nse_underlying_ohlcv_bars",),
            disclosure="Synthetic test fixture only.",
        ),
        data_origins=(DataOrigin.SYNTHETIC,),
        epistemic_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
        is_synthetic_data=True,
    )
    with pytest.raises(StrategyDataProvenanceError):
        StrategyPipelineRequest(
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=cfg,
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_quote=uq,
            option_chain=chain,
            validation_request=bad_val_req,
        )

    fut_val_req = bad_val_req.model_copy(
        update={
            "operating_mode": OperatingMode.SYNTHETIC_RESEARCH,
            "as_of_utc": _T0 + timedelta(minutes=5),
        }
    )
    with pytest.raises(StrategyContextError):
        StrategyPipelineRequest(
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=cfg,
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_quote=uq,
            option_chain=chain,
            validation_request=fut_val_req,
        )

    # Result tamper-resistance & anti-forgery invariants
    res = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=_build_chain_and_registry()[2],
        historical_bars=_build_chain_and_registry()[3],
        calendar=build_nse_default_session_calendar(),
    )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyPipelineResult.model_validate(
            {**res.model_dump(mode="python"), "pipeline_checksum_sha256": "f" * 64}
        )
    with pytest.raises(StrategyDataProvenanceError):
        StrategyPipelineResult.model_validate(
            {**res.model_dump(mode="python"), "live_trading_authorized": True}
        )
    with pytest.raises(StrategyDataProvenanceError):
        StrategyPipelineResult.model_validate(
            {**res.model_dump(mode="python"), "research_only": False}
        )
    with pytest.raises(StrategyDataProvenanceError):
        StrategyPipelineResult.model_validate(
            {**res.model_dump(mode="python"), "is_empirically_validated": True}
        )
    with pytest.raises(StrategyDataProvenanceError):
        StrategyPipelineResult.model_validate(
            {
                **res.model_dump(mode="python"),
                "empirical_validation_status": (
                    EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
                ),
            }
        )


def test_negative_and_partial_pipeline_workflows() -> None:
    """Verify blocked contexts, empty/rejected candidates, and missing stages."""
    uq, chain, reg, bars = _build_chain_and_registry()
    fee_reg = _fee_registry()
    margin_reg = _margin_registry()
    cal = build_nse_default_session_calendar()

    # 1. Missing option chain -> BLOCKED_INVALID_CONTEXT (or StrategyContextError if fail=True)
    res_no_chain = generate_strategy_recommendations(
        uq,
        None,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=_engine_config(),
        fee_registry=fee_reg,
        margin_registry=margin_reg,
    )
    assert res_no_chain.outcome_status == PipelineOutcomeStatus.BLOCKED_INVALID_CONTEXT
    assert res_no_chain.market_context.context_status == MarketContextStatus.BLOCKED_MISSING_CHAIN
    assert res_no_chain.stage_records[PipelineStageName.MARKET_CONTEXT].status == (
        PipelineStageStatus.BLOCKED
    )
    assert res_no_chain.stage_records[PipelineStageName.CANDIDATE_GENERATION].status == (
        PipelineStageStatus.SKIPPED
    )
    assert res_no_chain.recommendations == ()
    assert res_no_chain.rejections

    with pytest.raises(StrategyContextError):
        generate_strategy_recommendations(
            uq,
            None,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(fail_on_ineligible_context=True),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
        )

    # 2. Stale quote -> BLOCKED_INVALID_CONTEXT or StrategyStaleDataError when fail=True
    stale_uq, stale_chain, _, _ = _build_chain_and_registry(ts=_T0 - timedelta(hours=2))
    res_stale = generate_strategy_recommendations(
        stale_uq,
        stale_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=_engine_config(),
        fee_registry=fee_reg,
        margin_registry=margin_reg,
    )
    assert res_stale.outcome_status == PipelineOutcomeStatus.BLOCKED_INVALID_CONTEXT
    assert res_stale.market_context.context_status == MarketContextStatus.BLOCKED_STALE_DATA

    with pytest.raises(StrategyStaleDataError):
        generate_strategy_recommendations(
            stale_uq,
            stale_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(fail_on_ineligible_context=True),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
        )

    # 3. No generated candidates -> NO_ELIGIBLE_CANDIDATES
    res_empty_gen = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=_engine_config(exact_strikes=(Decimal("29000"),)),
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=bars,
        calendar=cal,
    )
    assert res_empty_gen.outcome_status == PipelineOutcomeStatus.NO_ELIGIBLE_CANDIDATES
    assert res_empty_gen.recommendations == ()
    assert res_empty_gen.stage_records[PipelineStageName.QUANTITATIVE_EVALUATION].status == (
        PipelineStageStatus.SKIPPED
    )
    assert res_empty_gen.explanation_report is not None

    # 4. All candidates rejected in ranking -> NO_ELIGIBLE_CANDIDATES + explanation rejections
    res_all_rej = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=_engine_config(min_expected_roc=Decimal("5.0")),
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=bars,
        calendar=cal,
    )
    assert res_all_rej.outcome_status == PipelineOutcomeStatus.NO_ELIGIBLE_CANDIDATES
    assert res_all_rej.recommendations == ()
    assert any(
        r.reason_code == RejectionReasonCode.NEGATIVE_NET_EXPECTED_VALUE
        for r in res_all_rej.rejections
    )
    assert res_all_rej.explanation_report is not None
    assert len(res_all_rej.explanation_report.rejection_explanations) > 0

    # 5. Evaluation unavailable (no ML, no historical bars, no GBM fallback)
    res_eval_unavail = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=_engine_config(allow_gbm_fallback=False),
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=None,
        calendar=cal,
    )
    assert res_eval_unavail.stage_records[PipelineStageName.QUANTITATIVE_EVALUATION].status == (
        PipelineStageStatus.UNAVAILABLE
    )
    assert res_eval_unavail.stage_records[PipelineStageName.EXPLANATION].status == (
        PipelineStageStatus.COMPLETED
    )
    assert res_eval_unavail.explanation_report is not None
    assert len(res_eval_unavail.explanation_report.rejection_explanations) > 0
    assert res_eval_unavail.outcome_status == PipelineOutcomeStatus.FAILED_UPSTREAM_UNAVAILABLE
    with pytest.raises(StrategyEvaluationError):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(allow_gbm_fallback=False, allow_partial_results=False),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg,
            historical_bars=None,
            calendar=cal,
        )

    # 6. Portfolio unavailable -> PARTIAL_RECOMMENDATIONS_PRODUCED when allow_partial_results=True,
    #    raises StrategyPortfolioError when allow_partial_results=False or require_portfolio=True.
    res_partial = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=_engine_config(),
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=bars,
        calendar=cal,
    )
    assert res_partial.outcome_status == PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED
    assert res_partial.is_partial is True
    assert res_partial.portfolio_assessed is False
    assert res_partial.is_provisional_ranking is True
    assert res_partial.is_empirically_validated is False
    assert res_partial.is_synthetic is True
    assert res_partial.stage_records[PipelineStageName.PORTFOLIO_OVERLAY].status == (
        PipelineStageStatus.UNAVAILABLE
    )
    assert res_partial.stage_records[PipelineStageName.EXPLANATION].status == (
        PipelineStageStatus.COMPLETED
    )
    assert res_partial.stage_records[PipelineStageName.EMPIRICAL_VALIDATION].status == (
        PipelineStageStatus.UNAVAILABLE
    )
    assert res_partial.explanation_report is not None
    assert (
        res_partial.explanation_report.overall_completeness
        == ExplanationCompletenessStatus.COMPLETE
    )

    with pytest.raises(StrategyPortfolioError):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(allow_partial_results=False),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg,
            historical_bars=bars,
            calendar=cal,
        )
    with pytest.raises(StrategyPortfolioError):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(require_portfolio=True),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg,
            historical_bars=bars,
            calendar=cal,
        )

    # 7. Missing empirical validation when require_empirical_validation=True raises
    with pytest.raises(StrategyValidationError):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(require_empirical_validation=True),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg,
            historical_bars=bars,
            calendar=cal,
        )

    # 8. Synthetic data strictly rejected in LIVE_ANALYTICAL
    with pytest.raises(StrategyDataProvenanceError):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(mode=OperatingMode.LIVE_ANALYTICAL),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg,
            historical_bars=bars,
            calendar=cal,
        )

    # 9. Missing calibration in LIVE_ANALYTICAL with WALK_FORWARD_CALIBRATED raises
    obs_uq, obs_chain, obs_reg, obs_bars = _build_chain_and_registry(source="nse_feed_l1")
    wf_weights = RankingWeightSpec(
        weight_calibration_id="wf_missing",
        calibration_status=WeightCalibrationStatus.WALK_FORWARD_CALIBRATED,
        w_net_roc=Decimal("0.30"),
        w_tail_es=Decimal("0.25"),
        w_model_uncertainty=Decimal("0.15"),
        w_liquidity_drag=Decimal("0.15"),
        w_portfolio_es=Decimal("0.15"),
    )
    live_cfg = StrategyEngineConfig(
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        freshness_config=_engine_config().freshness_config,
        generation_config=_engine_config().generation_config,
        evaluation_config=_engine_config().evaluation_config,
        ranking_config=StrategyRankingConfig(
            weight_spec=wf_weights,
            min_expected_roc=Decimal("-1"),
            require_positive_15x_friction_ev=False,
        ),
    )
    with pytest.raises(StrategyDataProvenanceError):
        generate_strategy_recommendations(
            obs_uq,
            obs_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=live_cfg,
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=obs_reg,
            historical_bars=obs_bars,
            calendar=cal,
        )

    # 10. Incomplete explanation -> EXPLANATION stage PARTIAL (or raises if allow_partial=False)
    import strategy.pipeline as pipe_mod
    from strategy.explainer import explain_ranking_and_selection as orig_explain

    def _partial_explain(ranking_result: Any, *, context: Any = None, config: Any = None) -> Any:
        rep = orig_explain(ranking_result, context=context, config=config)
        return rep.model_copy(
            update={
                "overall_completeness": ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
            }
        )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipe_mod, "explain_ranking_and_selection", _partial_explain)
        res_part_expl = generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg,
            historical_bars=bars,
            calendar=cal,
        )
        assert (
            res_part_expl.stage_records[PipelineStageName.EXPLANATION].status
            == PipelineStageStatus.PARTIAL
        )
        assert (
            res_part_expl.outcome_status == PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED
        )

    # 11. Explanation FAILED (INCOMPLETE_UNEXPLAINABLE) -> PARTIAL when allow_partial=True,
    #     raises StrategyEngineError when allow_partial_results=False (Audit 1 HIGH-3)
    def _failed_explain(ranking_result: Any, *, context: Any = None, config: Any = None) -> Any:
        rep = orig_explain(ranking_result, context=context, config=config)
        return rep.model_copy(
            update={"overall_completeness": ExplanationCompletenessStatus.INCOMPLETE_UNEXPLAINABLE}
        )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipe_mod, "explain_ranking_and_selection", _failed_explain)
        res_fail_expl = generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg,
            historical_bars=bars,
            calendar=cal,
        )
        assert (
            res_fail_expl.stage_records[PipelineStageName.EXPLANATION].status
            == PipelineStageStatus.FAILED
        )
        assert (
            res_fail_expl.outcome_status == PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED
        )
        assert res_fail_expl.is_partial is True

        pf_tmp = Portfolio(
            portfolio_id="pf_expl_fail_128",
            name="Expl Fail Book",
            base_currency="INR",
            as_of=_T0,
            assets=(_nifty_asset(),),
            standalone_positions=(),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("2000000"), as_of=_T0),
            ),
        )
        pf_snap_tmp = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="NIFTY", spot_price=Decimal("24000")),
            ),
            leg_contexts=tuple(
                LegMarketContext(
                    contract_id=e.contract.contract_id,
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.065"),
                    volatility=Decimal("0.18"),
                )
                for e in chain.entries
            ),
            use_observed_option_quotes=False,
            allow_stale_inputs=False,
        )
        with pytest.raises(StrategyEngineError, match="INCOMPLETE_UNEXPLAINABLE"):
            generate_strategy_recommendations(
                uq,
                chain,
                as_of_utc=_T0,
                risk_free_rate=Decimal("0.065"),
                engine_config=_engine_config(allow_partial_results=False),
                fee_registry=fee_reg,
                margin_registry=margin_reg,
                instrument_registry=reg,
                historical_bars=bars,
                portfolio=pf_tmp,
                portfolio_market_snapshot=pf_snap_tmp,
                calendar=cal,
            )


def test_audit_round1_remediations_contracts_truncation_backtest_and_stage8() -> None:
    """Verify Audit 1 remediations: HIGH-1/2/3, MEDIUM-1/2/3/4/5, and LOW-1."""
    uq, chain, reg, bars = _build_chain_and_registry()
    fee_reg = _fee_registry()
    margin_reg = _margin_registry()
    cal = build_nse_default_session_calendar()

    # MEDIUM-4: non-iterable forecast_outputs & typed request validation
    with pytest.raises((StrategyValidationError, ValidationError)):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            forecast_outputs=123,  # type: ignore[arg-type]
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_asset="not_an_asset",  # type: ignore[arg-type]
        )

    # Stage 3 resource-limit truncation: PARTIAL when allow_partial_results=True,
    # StrategyResourceLimitError when allow_partial_results=False.
    trunc_cfg = _engine_config(max_generated=1)
    res_trunc = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=trunc_cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=bars,
        calendar=cal,
    )
    assert (
        res_trunc.stage_records[PipelineStageName.CANDIDATE_GENERATION].status
        == PipelineStageStatus.PARTIAL
    )
    assert res_trunc.outcome_status == PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED
    assert res_trunc.is_partial is True

    with pytest.raises(StrategyResourceLimitError):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(max_generated=1, allow_partial_results=False),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg,
            historical_bars=bars,
            calendar=cal,
        )

    # HISTORICAL_BACKTEST: allow_synthetic_in_backtest=False blocks synthetic, True allows
    bt_cfg_block = StrategyEngineConfig(
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        freshness_config=_engine_config().freshness_config,
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.BULL_CALL_SPREAD, StrategyFamily.LONG_CALL),
            expiry_selection=ExpirySelectionConfig(
                mode=ExpirySelectionMode.EXACT_EXPIRY,
                exact_expiries=(_EXP1,),
            ),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("23700"), Decimal("24000"), Decimal("24300")),
            ),
            execution_policy=ExecutionPolicyConfig(),
            available_capital_budget=Decimal("1500000"),
            max_risk_per_trade=Decimal("800000"),
            allow_synthetic_in_backtest=False,
        ),
        evaluation_config=_engine_config().evaluation_config,
        ranking_config=_engine_config().ranking_config,
    )
    res_bt_block = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=bt_cfg_block,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=bars,
        calendar=cal,
    )
    assert res_bt_block.outcome_status == PipelineOutcomeStatus.NO_ELIGIBLE_CANDIDATES
    assert any(
        r.reason_code == RejectionReasonCode.SYNTHETIC_DATA_BLOCKED for r in res_bt_block.rejections
    )

    bt_cfg_allow = StrategyEngineConfig(
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        freshness_config=_engine_config().freshness_config,
        generation_config=bt_cfg_block.generation_config.model_copy(
            update={"allow_synthetic_in_backtest": True}
        ),
        evaluation_config=_engine_config().evaluation_config,
        ranking_config=_engine_config().ranking_config,
    )
    res_bt_allow = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=bt_cfg_allow,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=bars,
        calendar=cal,
    )
    assert res_bt_allow.outcome_status == PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED

    # MEDIUM-1: PortfolioOverlay with unavailable_checks marks PORTFOLIO_OVERLAY as PARTIAL
    nifty = _nifty_asset()
    pf_empty = Portfolio(
        portfolio_id="pf_unavail_128",
        name="Unassessed ES Book",
        base_currency="INR",
        as_of=_T0,
        assets=(nifty,),
        standalone_positions=(),
        cash_balances=(PortfolioCashBalance(currency="INR", amount=Decimal("2000000"), as_of=_T0),),
    )
    pf_snap_empty = PortfolioMarketSnapshot(
        valuation_timestamp=_T0,
        asset_inputs=(PortfolioAssetMarketInput(asset_id="NIFTY", spot_price=Decimal("24000")),),
        leg_contexts=tuple(
            LegMarketContext(
                contract_id=e.contract.contract_id,
                time_to_expiration=Decimal("27") / Decimal("365"),
                risk_free_rate=Decimal("0.065"),
                volatility=Decimal("0.18"),
            )
            for e in chain.entries
        ),
        use_observed_option_quotes=False,
        allow_stale_inputs=False,
    )
    cfg_unavail_port = StrategyEngineConfig(
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        freshness_config=_engine_config().freshness_config,
        generation_config=_engine_config().generation_config,
        evaluation_config=_engine_config().evaluation_config,
        portfolio_config=PortfolioOverlayConfig(
            require_tail_risk_when_limits_configured=False,
            max_portfolio_es_base=Decimal("500000"),  # triggers unavailable_checks without returns
        ),
        ranking_config=_engine_config().ranking_config,
    )
    res_port_unavail = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=cfg_unavail_port,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=bars,
        portfolio=pf_empty,
        portfolio_market_snapshot=pf_snap_empty,
        calendar=cal,
    )
    assert (
        res_port_unavail.stage_records[PipelineStageName.PORTFOLIO_OVERLAY].status
        == PipelineStageStatus.PARTIAL
    )
    assert res_port_unavail.outcome_status == PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED
    assert res_port_unavail.is_partial is True

    # HIGH-1: validation_request config/family/availability mismatches rejected
    base_avail = RepositoryDataAvailabilityReport(
        assessment_timestamp_utc=_T0,
        has_observed_underlying_bars=False,
        observed_underlying_bar_count=0,
        has_observed_option_chains=False,
        observed_option_chain_count=0,
        has_fee_schedules=True,
        has_margin_schedules=True,
        has_valid_empirical_calibration=False,
        has_valid_ml_artifacts=False,
        is_empirical_ready=False,
        missing_datasets=("historical_nse_underlying_ohlcv_bars",),
        disclosure="Synthetic test.",
    )
    vreq_bad_cfg = StrategyValidationRequest(
        validation_id="vr_cfg_mismatch",
        strategy_family=StrategyFamily.LONG_CALL,
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        as_of_utc=_T0,
        validation_config=StrategyValidationConfig(min_sample_days=10),
        data_availability=base_avail,
        data_origins=(DataOrigin.SYNTHETIC,),
        epistemic_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
        is_synthetic_data=True,
    )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyPipelineRequest(
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_quote=uq,
            option_chain=chain,
            validation_request=vreq_bad_cfg,
        )

    vreq_bad_fam = StrategyValidationRequest(
        validation_id="vr_fam_mismatch",
        strategy_family=StrategyFamily.IRON_CONDOR,  # not in allowed_families!
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        as_of_utc=_T0,
        validation_config=StrategyValidationConfig(),
        data_availability=base_avail,
        data_origins=(DataOrigin.SYNTHETIC,),
        epistemic_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
        is_synthetic_data=True,
    )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyPipelineRequest(
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_quote=uq,
            option_chain=chain,
            validation_request=vreq_bad_fam,
        )

    # HIGH-2: Cross-artifact tamper-resistance on StrategyPipelineResult even with recomputed hash
    tampered_stages = dict(res_port_unavail.stage_records)
    tampered_stages[PipelineStageName.MARKET_CONTEXT] = tampered_stages[
        PipelineStageName.MARKET_CONTEXT
    ].model_copy(update={"artifact_checksum_sha256": "e" * 64})
    tampered_stage = res_port_unavail.model_copy(update={"stage_records": tampered_stages})
    dumped = tampered_stage.model_dump(mode="python")
    dumped["pipeline_checksum_sha256"] = compute_strategy_pipeline_result_checksum(tampered_stage)
    with pytest.raises(StrategyContextError):
        StrategyPipelineResult.model_validate(dumped)

    assert res_port_unavail.explanation_report is not None
    tampered_expl_obj = res_port_unavail.explanation_report.model_copy(
        update={"market_context_id": "ctx_tampered"}
    )
    tampered_expl = res_port_unavail.model_copy(update={"explanation_report": tampered_expl_obj})
    dumped2 = tampered_expl.model_dump(mode="python")
    dumped2["pipeline_checksum_sha256"] = compute_strategy_pipeline_result_checksum(tampered_expl)
    with pytest.raises(StrategyContextError):
        StrategyPipelineResult.model_validate(dumped2)

    # Audit 2 M-1: Forward-dated portfolio / snapshot / aligned_returns rejected
    future_ts = _T0 + timedelta(minutes=5)
    pf_future = Portfolio(
        portfolio_id="pf_fut_128",
        name="Future Book",
        base_currency="INR",
        as_of=future_ts,
        assets=(nifty,),
        standalone_positions=(),
        cash_balances=(
            PortfolioCashBalance(currency="INR", amount=Decimal("2000000"), as_of=future_ts),
        ),
    )
    pf_snap_future = PortfolioMarketSnapshot(
        valuation_timestamp=future_ts,
        asset_inputs=(PortfolioAssetMarketInput(asset_id="NIFTY", spot_price=Decimal("24000")),),
        leg_contexts=(),
        use_observed_option_quotes=False,
        allow_stale_inputs=False,
    )
    with pytest.raises(StrategyContextError, match=r"portfolio\.as_of"):
        StrategyPipelineRequest(
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_quote=uq,
            option_chain=chain,
            portfolio=pf_future,
            portfolio_market_snapshot=pf_snap_future,
        )
    with pytest.raises(StrategyContextError, match="valuation_timestamp"):
        StrategyPipelineRequest(
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            underlying_quote=uq,
            option_chain=chain,
            portfolio=pf_empty,
            portfolio_market_snapshot=pf_snap_future,
        )

    # Audit 2 L-1: All generated candidates rejected by Stage 4 domain horizon
    # should produce NO_ELIGIBLE_CANDIDATES rather than FAILED_UPSTREAM_UNAVAILABLE.
    cfg_horizon_rej = StrategyEngineConfig(
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        freshness_config=_engine_config().freshness_config,
        generation_config=_engine_config().generation_config,
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=60,  # > 27 DTE causes INVALID_EXPIRY_HORIZON per candidate
            mc_paths=100,
            allow_theoretical_gbm_fallback=True,
        ),
        ranking_config=_engine_config().ranking_config,
    )
    res_h_rej = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=cfg_horizon_rej,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg,
        historical_bars=bars,
        calendar=cal,
    )
    assert res_h_rej.outcome_status == PipelineOutcomeStatus.NO_ELIGIBLE_CANDIDATES
    assert (
        res_h_rej.stage_records[PipelineStageName.QUANTITATIVE_EVALUATION].status
        == PipelineStageStatus.COMPLETED_WITH_WARNINGS
    )
    assert all(
        r.reason_code != RejectionReasonCode.MISSING_REQUIRED_RISK_DATA
        for r in res_h_rej.rejections
    )

    # Audit 2 L-2: chain_universe_checksum_sha256 mismatch when one is None rejected
    tampered_none_chain = res_port_unavail.model_copy(
        update={"chain_universe_checksum_sha256": None}
    )
    dumped3 = tampered_none_chain.model_dump(mode="python")
    dumped3["pipeline_checksum_sha256"] = compute_strategy_pipeline_result_checksum(
        tampered_none_chain
    )
    with pytest.raises(StrategyDataProvenanceError):
        StrategyPipelineResult.model_validate(dumped3)


def test_pipeline_internal_failure_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unexpected internal exceptions surface as StrategyEngineError, never empty pass."""
    import strategy.pipeline as pipe_mod

    uq, chain, reg, bars = _build_chain_and_registry()

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("unexpected numerical fault")

    monkeypatch.setattr(pipe_mod, "generate_strategy_candidates", _boom)

    with pytest.raises(StrategyEngineError, match="CANDIDATE_GENERATION"):
        generate_strategy_recommendations(
            uq,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=_engine_config(),
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
            instrument_registry=reg,
            historical_bars=bars,
            calendar=build_nse_default_session_calendar(),
        )


def test_pipeline_determinism_order_invariance_and_decimal_trap_isolation() -> None:
    """Verify bitwise determinism, chain input-order invariance, and Decimal trap safety."""
    uq1, chain1, reg1, bars1 = _build_chain_and_registry(reversed_entries=False)
    uq2, chain2, reg2, bars2 = _build_chain_and_registry(reversed_entries=True)
    fee_reg = _fee_registry()
    margin_reg = _margin_registry()
    cfg = _engine_config()
    cal = build_nse_default_session_calendar()

    res1 = generate_strategy_recommendations(
        uq1,
        chain1,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        engine_config=cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        instrument_registry=reg1,
        historical_bars=bars1,
        calendar=cal,
    )

    trap_ctx = decimal.Context(prec=12, rounding=ROUND_HALF_EVEN, traps=[Inexact, Rounded])
    with localcontext(trap_ctx):
        res2 = generate_strategy_recommendations(
            uq2,
            chain2,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            engine_config=cfg,
            fee_registry=fee_reg,
            margin_registry=margin_reg,
            instrument_registry=reg2,
            historical_bars=bars2,
            calendar=cal,
        )

    assert res1.pipeline_id == res2.pipeline_id
    assert res1.pipeline_checksum_sha256 == res2.pipeline_checksum_sha256
    assert [r.candidate.candidate_id for r in res1.recommendations] == [
        r.candidate.candidate_id for r in res2.recommendations
    ]
    assert res1.explanation_report is not None and res2.explanation_report is not None
    assert (
        res1.explanation_report.report_checksum_sha256
        == res2.explanation_report.report_checksum_sha256
    )


def test_phase128_acyclic_dependency_graph_and_protected_layers() -> None:
    """Verify acyclic strategy DAG and zero reverse imports from Phases 1-11 into strategy."""
    repo_root = Path(__file__).resolve().parents[2]
    strategy_dir = repo_root / "strategy"

    # Expected module tier order (strictly topological)
    tiers: dict[str, int] = {
        "enums.py": 0,
        "exceptions.py": 0,
        "models.py": 1,
        "context.py": 2,
        "universe.py": 2,
        "generator.py": 3,
        "evaluator.py": 4,
        "portfolio_overlay.py": 4,
        "ranking.py": 4,
        "explainer.py": 4,
        "validation.py": 4,
        "pipeline.py": 5,
        "__init__.py": 6,
    }
    py_files = sorted(strategy_dir.glob("*.py"))
    assert {p.name for p in py_files} == set(tiers.keys())

    for py_path in py_files:
        my_tier = tiers[py_path.name]
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("strategy.")
            ):
                target_file = node.module.split(".")[1] + ".py"
                assert target_file in tiers
                if py_path.name != "__init__.py":
                    assert tiers[target_file] < my_tier, (
                        f"Cycle/tier violation: {py_path.name} imports {node.module}"
                    )

    # Verify zero imports from strategy in protected Phases 1-11 packages
    for pkg in ("core", "config", "app", "market_data", "backtesting", "ml"):
        for py_path in (repo_root / pkg).rglob("*.py"):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".", 1)[0] != "strategy", (
                            f"Protected module {py_path} imports {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert node.module.split(".", 1)[0] != "strategy", (
                        f"Protected module {py_path} imports from {node.module}"
                    )

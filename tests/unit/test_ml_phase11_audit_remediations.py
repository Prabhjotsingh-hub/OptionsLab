"""Phase 11.9 Final Independent Audit — Regression & Edge-Case Verification Suite."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
from pydantic import ValidationError

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import (
    EmbargoMode,
    MultipleTestingDependenceMode,
    WalkForwardMode,
)
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from core.enums import BarInterval
from market_data.historical.enums import DataOrigin
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import HistoricalDataProvenance, HistoricalPriceBar
from market_data.historical.sqlite_store import SQLiteHistoricalStore
from market_data.instruments import InstrumentKind, InstrumentStatus
from ml.calibration import (
    CalibratedForecastOutput,
    CalibrationAvailabilityStatus,
    CalibrationProvenance,
    PredictionIntervalOutput,
    RegressionUncertaintyMethod,
    split_chronological_calibration_windows,
)
from ml.features.catalog import DEFAULT_FEATURE_CATALOG
from ml.features.enums import (
    FeatureObservationStatus,
    FeatureUnit,
    MissingDataPolicy,
    PriceSeriesBasis,
    VolatilityAnnualizationBasis,
)
from ml.features.models import (
    FeatureObservation,
    FeaturePipelineConfig,
    FeatureProvenance,
    FeatureSpecification,
    FeatureVector,
)
from ml.features.pipeline import CausalFeaturePipeline
from ml.forecasting import (
    AlignedTrainingSample,
    BenchmarkComparisonResult,
    ForecastDataset,
    ForecastEvaluationStatus,
    ForecastMetricsSummary,
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastOutput,
    ForecastProvenance,
    ForecastStatus,
    HyperparameterMetric,
    HyperparameterSearchGrid,
    RegimeConditioningMode,
    fit_forecast_model,
    run_advanced_model_benchmark_comparison,
    run_purged_walk_forward_forecast_comparison,
)
from ml.monitoring import (
    MonitoringAlertSeverity,
    MonitoringCategory,
    MonitoringDataQualityIssue,
    create_monitoring_baseline,
    run_offline_monitoring,
)
from ml.regimes import (
    HMMRegimeConfig,
    build_default_regime_feature_pipeline_config,
    compute_gaussian_log_pdf_matrix,
    compute_stationary_distribution,
    infer_hmm_series,
    run_purged_walk_forward_regime_evaluation,
)
from ml.registry import (
    MLRegistryGovernanceError,
    MLRegistryIntegrityError,
    MLRegistryValidationError,
    ModelLifecycleState,
    ReproducibilityCheckLevel,
    TrainingRunOutcome,
    open_local_model_registry,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetMissingDataError,
    TargetObservation,
    TargetObservationStatus,
    TargetProvenance,
    TargetSpecification,
    TargetUnit,
    TargetValidationError,
    build_target_series_from_bars,
)
from ml.validation import (
    EmpiricalValidationStatus,
    LossDifferentialFunction,
    MLValidationConfigError,
    MLValidationPersistenceError,
    ValidationVerdict,
    WalkForwardEvaluationSettings,
    apply_multiple_comparison_control,
    compute_diebold_mariano_test,
    compute_extended_regression_metrics,
    compute_pointwise_loss_vector,
    load_walk_forward_report_json,
    run_comprehensive_walk_forward_validation,
    serialize_walk_forward_report_json,
    student_t_two_sided_pvalue,
)
from tests.unit.test_ml_monitoring_drift_and_metrics import _make_mon_obs
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _seed_regime_store
from tests.unit.test_ml_registry_lineage_governance_and_repro import (
    _dummy_validation_report,
    _make_training_samples,
)

_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5 and cur != date(2024, 1, 26):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _feature_prov(obs_ts: datetime) -> FeatureProvenance:
    return FeatureProvenance(
        source_dataset_ids=("synth_p119",),
        source_names=("SYNTH",),
        source_data_origins=(DataOrigin.SYNTHETIC,),
        source_record_count=1,
        earliest_observation_utc=obs_ts,
        latest_observation_utc=obs_ts,
        max_available_at_utc=obs_ts,
        corporate_action_policy_checked=True,
        is_synthetic_source=True,
        input_checksum_sha256="a" * 64,
    )


def _target_prov() -> TargetProvenance:
    return TargetProvenance(
        source_dataset_ids=("synth_p119",),
        source_names=("SYNTH",),
        source_data_origins=(DataOrigin.SYNTHETIC,),
        source_record_count=2,
        is_synthetic_source=True,
        corporate_action_policy_checked=True,
        input_checksum_sha256="b" * 64,
    )


class TestFeaturesAndRegimesAuditRemediations:
    def test_feature_tail_pagination_and_adjusted_ohlc_scaling(self) -> None:
        days = _trading_days(date(2024, 1, 2), 90)
        store = SQLiteHistoricalStore(":memory:")
        ver = HistoricalInstrumentVersion(
            canonical_instrument_id=_NIFTY_ID,
            underlying_id="NIFTY50",
            exchange="NSE",
            segment="NSE_INDEX",
            instrument_kind=InstrumentKind.INDEX,
            trading_symbol="NIFTY 50",
            currency="INR",
            status=InstrumentStatus.ACTIVE,
            effective_from_utc=datetime(2020, 1, 1, tzinfo=UTC),
            available_at_utc=datetime(2020, 1, 1, tzinfo=UTC),
            source_provider="SYNTH",
        )
        store.save_instrument_versions([ver])

        bars: list[HistoricalPriceBar] = []
        closes = [100.0 + 0.5 * i for i in range(90)]
        for idx, (d, c) in enumerate(zip(days, closes, strict=True)):
            obs = datetime(d.year, d.month, d.day, 10, 0, tzinfo=UTC)
            bars.append(
                HistoricalPriceBar(
                    canonical_instrument_id=_NIFTY_ID,
                    interval=BarInterval.ONE_DAY,
                    observation_timestamp_utc=obs,
                    available_at_utc=obs + timedelta(hours=1),
                    open=Decimal(f"{c:.4f}"),
                    high=Decimal(f"{c + 1.0:.4f}"),
                    low=Decimal(f"{c - 1.0:.4f}"),
                    close=Decimal(f"{c:.4f}"),
                    adjusted_close=Decimal(f"{(c * 0.5 if idx < 60 else c):.4f}"),
                    volume=Decimal("1000"),
                    currency="INR",
                    provenance=HistoricalDataProvenance(
                        source="SYNTH",
                        data_origin=DataOrigin.SYNTHETIC,
                        dataset_id="ds_p119",
                        is_adjusted=True,
                    ),
                )
            )
        store.save_price_bars(bars)

        spec_ret = FeatureSpecification.from_definition(
            DEFAULT_FEATURE_CATALOG.resolve("ret_simple_1p"),
            price_basis=PriceSeriesBasis.ADJUSTED_CLOSE,
        )
        cfg = FeaturePipelineConfig(
            pipeline_id="p_pag",
            pipeline_version="1.0.0",
            price_basis=PriceSeriesBasis.ADJUSTED_CLOSE,
            feature_specs=(spec_ret,),
            max_bars_per_query=20,
            enforce_exchange_calendar=False,
        )
        pred_ts = bars[-1].available_at_utc
        res = CausalFeaturePipeline(cfg).compute(
            CausalDataView(store, SimulationClock(pred_ts)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=pred_ts,
        )
        expected_last_ret = closes[-1] / closes[-2] - 1.0
        assert math.isclose(
            res.feature_vector.get("ret_simple_1p").value or 0.0,
            expected_last_ret,
            rel_tol=1e-9,
        )

        # Adjusted ATR across 2:1 split scales OHLC instead of producing artificial jump
        spec_atr = FeatureSpecification.from_definition(
            DEFAULT_FEATURE_CATALOG.resolve("range_atr_rel_14p"),
            price_basis=PriceSeriesBasis.ADJUSTED_CLOSE,
        )
        cfg_atr = FeaturePipelineConfig(
            pipeline_id="p_atr_adj",
            pipeline_version="1.0.0",
            price_basis=PriceSeriesBasis.ADJUSTED_CLOSE,
            feature_specs=(spec_atr,),
            enforce_exchange_calendar=False,
        )
        atr_res = CausalFeaturePipeline(cfg_atr).compute(
            CausalDataView(store, SimulationClock(pred_ts)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=pred_ts,
        )
        atr_val = atr_res.feature_vector.get("range_atr_rel_14p").value
        assert atr_val is not None and atr_val < 0.05

    def test_subnormal_underflow_and_stationary_sign_and_wf_purge_zero(self) -> None:
        # Subnormal float64 underflow must not crash Gaussian log-PDF evaluation
        lp = compute_gaussian_log_pdf_matrix(
            np.array([[1e-160, 0.0]], dtype=np.float64),
            means=np.array([[0.0, 0.0]], dtype=np.float64),
            covariances=np.array([np.eye(2, dtype=np.float64)], dtype=np.float64),
        )
        assert np.all(np.isfinite(lp))

        # Negative Perron eigenvector fallback aligns sign instead of returning uniform 1/K
        t_mat = np.array([[0.95, 0.05], [0.20, 0.80]], dtype=np.float64)
        pi = compute_stationary_distribution(t_mat, max_iter=0)
        assert math.isclose(float(pi[0]), 0.8, rel_tol=1e-9)
        assert math.isclose(float(pi[1]), 0.2, rel_tol=1e-9)

        # Weekly default regime config maps 52.0 annualization
        wk_cfg = build_default_regime_feature_pipeline_config(
            sampling_interval=BarInterval.ONE_WEEK
        )
        assert wk_cfg.annualization_basis == VolatilityAnnualizationBasis.WEEKLY_52
        assert wk_cfg.annualization_factor == 52.0

        # Purged walk-forward regime evaluation with pre_eval_purge_gap_seconds=0 works cleanly
        store, decs = _seed_regime_store(160)
        fcfg = build_default_regime_feature_pipeline_config()
        pipe = CausalFeaturePipeline(fcfg)
        clk = SimulationClock(decs[0])
        view = CausalDataView(store, clk)
        vecs = []
        for ts in decs:
            clk.advance_to(ts)
            vecs.append(
                pipe.compute(
                    view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=ts
                ).feature_vector
            )
        valid_vecs = [v for v in vecs if v.is_complete_valid]
        wf = WalkForwardConfig(
            validation_id="wf_zero_gap",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=int(
                (
                    valid_vecs[45].prediction_timestamp_utc - valid_vecs[0].prediction_timestamp_utc
                ).total_seconds()
            ),
            test_window_seconds=int(timedelta(days=20).total_seconds()),
            step_seconds=int(timedelta(days=20).total_seconds()),
            pre_eval_purge_gap_seconds=0,
            holdout_start_utc=valid_vecs[-5].prediction_timestamp_utc,
            max_folds=1,
        )
        fold_evals = run_purged_walk_forward_regime_evaluation(
            valid_vecs,
            walk_forward_config=wf,
            r3_config=HMMRegimeConfig(n_states=2, min_samples_required=25),
        )
        assert len(fold_evals) == 1
        assert isinstance(fold_evals[0].r3_test_series.diagnostics.regime_counts, MappingProxyType)

        # Out-of-order burn_in_vectors rejected strictly
        hmm_art = fold_evals[0].r3_artifact
        eval_slice = valid_vecs[-2:]
        rev_burn = [valid_vecs[-4], valid_vecs[-5]]
        with pytest.raises(Exception, match="strictly increasing"):
            infer_hmm_series(hmm_art, eval_slice, burn_in_vectors=rev_burn)


class TestTargetsAndForecastingAuditRemediations:
    def test_execution_lag_gap_and_spec_lag_validation(self) -> None:
        days = [date(2024, 1, 2), date(2024, 1, 5), date(2024, 1, 8), date(2024, 1, 9)]
        bars = []
        for idx, d in enumerate(days):
            obs = datetime(d.year, d.month, d.day, 10, 0, tzinfo=UTC)
            bars.append(
                HistoricalPriceBar(
                    canonical_instrument_id=_NIFTY_ID,
                    interval=BarInterval.ONE_DAY,
                    observation_timestamp_utc=obs,
                    available_at_utc=obs + timedelta(hours=1),
                    open=Decimal("100"),
                    high=Decimal(str(102 + idx)),
                    low=Decimal("99"),
                    close=Decimal(str(100 + idx)),
                    volume=Decimal("1000"),
                    currency="INR",
                    provenance=HistoricalDataProvenance(
                        source="SYNTH",
                        data_origin=DataOrigin.SYNTHETIC,
                        dataset_id="ds_gap",
                    ),
                )
            )
        spec_fail = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p"),
            missing_data_policy=MissingDataPolicy.FAIL_CLOSED,
        )
        # Missing trading sessions between anchor_bar (Jan 2) and start_bar (Jan 5) must fail!
        with pytest.raises(TargetMissingDataError, match="Missing trading session"):
            build_target_series_from_bars(
                bars,
                canonical_instrument_id=_NIFTY_ID,
                decision_timestamps_utc=[bars[0].available_at_utc],
                spec=spec_fail,
            )

        # Catalog cannot have shorter execution_lag_bars than definition
        bad_lag_spec = spec_fail.model_copy(update={"execution_lag_bars": 1})
        strict_cat_def = DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p").model_copy(
            update={"execution_lag_bars": 2}
        )
        strict_cat = type(DEFAULT_TARGET_CATALOG)(
            catalog_version="1.0.0", definitions=(strict_cat_def,)
        )
        with pytest.raises(TargetValidationError, match="execution_lag_bars"):
            strict_cat.validate_specification(bad_lag_spec)

    def test_20_feature_forecast_preprocessing_and_small_scale_gbdt_and_immutability(self) -> None:
        # Construct 20 distinct features (> MAX_REGIME_FEATURES=16, <= MAX_FORECAST_FEATURES=32)
        fids = tuple(f"feat_{k:02d}" for k in range(20))
        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
        t0 = datetime(2024, 1, 2, 10, 0, tzinfo=UTC)
        samples: list[AlignedTrainingSample] = []
        for i in range(45):
            ts = t0 + timedelta(days=i)
            obs_tuple = tuple(
                FeatureObservation(
                    feature_id=fid,
                    version="1.0.0",
                    canonical_instrument_id=_NIFTY_ID,
                    observation_timestamp_utc=ts,
                    available_at_utc=ts,
                    prediction_timestamp_utc=ts,
                    computed_at_utc=ts,
                    value=0.01 * ((i + k) % 7 + 1),
                    unit=FeatureUnit.ANNUALIZED_VOLATILITY,
                    status=FeatureObservationStatus.VALID,
                    provenance=_feature_prov(ts),
                )
                for k, fid in enumerate(fids)
            )
            fv = FeatureVector(
                canonical_instrument_id=_NIFTY_ID,
                prediction_timestamp_utc=ts,
                computed_at_utc=ts,
                observations=obs_tuple,
            )
            # Small-scale variance target (order 1e-6)
            y_val = 1e-6 * float(1 + (i % 5))
            tgt = TargetObservation(
                target_id=spec.target_id,
                version=spec.version,
                canonical_instrument_id=_NIFTY_ID,
                observation_timestamp_utc=ts,
                issue_timestamp_utc=ts,
                target_start_utc=ts + timedelta(days=1),
                target_end_utc=ts + timedelta(days=2),
                label_available_at_utc=ts + timedelta(days=2),
                value=y_val,
                unit=spec.unit,
                status=TargetObservationStatus.VALID,
                provenance=_target_prov(),
            )
            samples.append(
                AlignedTrainingSample(
                    sample_id=f"s20_{i:03d}",
                    feature_vector=fv,
                    target_observation=tgt,
                )
            )

        cfg_ridge = ForecastModelConfig(
            model_id="ridge_20f",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            target_spec=spec,
            feature_ids=fids,
            min_training_samples=20,
        )
        art_r = fit_forecast_model(samples[:-5], config=cfg_ridge)
        assert len(art_r.metadata.feature_ids) == 20

        cfg_gbdt = ForecastModelConfig(
            model_id="gbdt_small",
            model_family=ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
            target_spec=spec,
            feature_ids=fids[:4],
            n_estimators=10,
            max_depth=2,
            min_training_samples=20,
            use_feature_scaling=False,
        )
        art_g = fit_forecast_model(samples[:-5], config=cfg_gbdt)
        assert art_g.tree_payload is not None
        assert any(
            any(node.feature_index is not None for node in tree.nodes)
            for tree in art_g.tree_payload.trees
        )

        # Frozen mappings on BenchmarkComparisonResult
        dummy_m = ForecastMetricsSummary(
            target_unit=TargetUnit.ANNUALIZED_VOLATILITY,
            sample_count=10,
            abstained_prediction_count=0,
            mae=0.01,
            rmse=0.02,
            bias=0.0,
        )
        bcr = BenchmarkComparisonResult(
            evaluation_id="ev_bcr",
            canonical_instrument_id=_NIFTY_ID,
            target_id=spec.target_id,
            target_version=spec.version,
            benchmark_model_id="b0",
            status=ForecastEvaluationStatus.COMPLETE,
            fold_evaluations_by_model={"b0": ()},
            pooled_metrics_by_model={"b0": dummy_m},
            pooled_oos_r2_vs_benchmark_by_model={"b0": None},
            evaluation_checksum_sha256="a" * 64,
        )
        assert isinstance(bcr.pooled_metrics_by_model, MappingProxyType)

    def test_zero_purge_gap_walk_forward_and_target_sibling_lifecycle_isolation(self) -> None:
        # 1. Sibling non-ACTIVE contract on same underlying_id must NOT block target instrument;
        #    target version with available_at_utc=None stays visible via effective_available_at_utc.
        days = _trading_days(date(2024, 1, 2), 6)
        bars = [
            HistoricalPriceBar(
                canonical_instrument_id=_NIFTY_ID,
                interval=BarInterval.ONE_DAY,
                observation_timestamp_utc=datetime(d.year, d.month, d.day, 10, 0, tzinfo=UTC),
                available_at_utc=datetime(d.year, d.month, d.day, 10, 30, tzinfo=UTC),
                open=Decimal("21500"),
                high=Decimal("21800"),
                low=Decimal("21400"),
                close=Decimal(str(21500 + i * 25)),
                volume=Decimal("10000"),
                currency="INR",
                provenance=HistoricalDataProvenance(
                    source="SYNTH",
                    data_origin=DataOrigin.SYNTHETIC,
                    dataset_id="ds_sib",
                ),
            )
            for i, d in enumerate(days)
        ]
        sibling_expired = HistoricalInstrumentVersion(
            canonical_instrument_id="NSE_FO:NIFTY24JAN21500CE",
            underlying_id="NIFTY 50",
            exchange="NSE",
            segment="NSE_FO",
            instrument_kind=InstrumentKind.OPTION,
            trading_symbol="NIFTY24JAN21500CE",
            currency="INR",
            status=InstrumentStatus.EXPIRED,
            multiplier=Decimal("50"),
            effective_from_utc=datetime(2024, 1, 1, tzinfo=UTC),
            available_at_utc=datetime(2024, 1, 1, tzinfo=UTC),
            source_provider="SYNTH",
        )
        target_active = HistoricalInstrumentVersion(
            canonical_instrument_id=_NIFTY_ID,
            underlying_id="NIFTY 50",
            exchange="NSE",
            segment="NSE_INDEX",
            instrument_kind=InstrumentKind.INDEX,
            trading_symbol="NIFTY 50",
            currency="INR",
            status=InstrumentStatus.ACTIVE,
            effective_from_utc=datetime(2024, 1, 1, tzinfo=UTC),
            available_at_utc=None,
            source_provider="SYNTH",
        )
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p"),
            missing_data_policy=MissingDataPolicy.ABSTAIN_ON_GAP,
        )
        tser_ok = build_target_series_from_bars(
            bars,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=[bars[0].available_at_utc],
            spec=spec_ret,
            instrument_versions=(sibling_expired, target_active),
        )
        assert tser_ok.observations[0].status == TargetObservationStatus.VALID

        target_susp = target_active.model_copy(update={"status": InstrumentStatus.SUSPENDED})
        tser_blk = build_target_series_from_bars(
            bars,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=[bars[0].available_at_utc],
            spec=spec_ret,
            instrument_versions=(target_susp,),
        )
        assert tser_blk.observations[0].status == TargetObservationStatus.LIFECYCLE_BLOCKED

        # 2. pre_eval_purge_gap_seconds=0 with in_fold_hmm_config & model_selection must not
        #    raise RegimeCausalityError / ForecastCausalityError on exact boundary timestamps.
        t0 = datetime(2024, 1, 2, 10, 0, tzinfo=UTC)
        samples: list[AlignedTrainingSample] = []
        reg_fids = ("ret_log_1p", "vol_realized_ann_20p", "mom_roc_10p", "trend_sma_dist_20p")
        spec_vol = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p")
        )
        for i in range(80):
            ts = t0 + timedelta(days=i)
            fv = FeatureVector(
                canonical_instrument_id=_NIFTY_ID,
                prediction_timestamp_utc=ts,
                computed_at_utc=ts,
                observations=tuple(
                    FeatureObservation(
                        feature_id=fid,
                        version="1.0.0",
                        canonical_instrument_id=_NIFTY_ID,
                        observation_timestamp_utc=ts,
                        available_at_utc=ts,
                        prediction_timestamp_utc=ts,
                        computed_at_utc=ts,
                        value=(
                            0.12 + 0.01 * math.sin(i * 0.4)
                            if "vol" in fid
                            else 0.002 * math.cos(i * 0.3)
                        ),
                        unit=(
                            FeatureUnit.ANNUALIZED_VOLATILITY
                            if "vol" in fid
                            else FeatureUnit.LOG_RETURN
                        ),
                        status=FeatureObservationStatus.VALID,
                        provenance=_feature_prov(ts),
                    )
                    for fid in reg_fids
                ),
            )
            tgt = TargetObservation(
                target_id=spec_vol.target_id,
                version=spec_vol.version,
                canonical_instrument_id=_NIFTY_ID,
                observation_timestamp_utc=ts,
                issue_timestamp_utc=ts,
                target_start_utc=ts + timedelta(hours=1),
                target_end_utc=ts + timedelta(hours=2),
                label_available_at_utc=ts + timedelta(hours=2),
                value=0.14 + 0.015 * math.sin(i * 0.4),
                unit=TargetUnit.ANNUALIZED_VOLATILITY,
                status=TargetObservationStatus.VALID,
                provenance=_target_prov(),
            )
            samples.append(
                AlignedTrainingSample(
                    sample_id=f"zpg_{i:03d}", feature_vector=fv, target_observation=tgt
                )
            )

        ds_zero_gap = ForecastDataset(
            dataset_id="ds_zero_purge",
            canonical_instrument_id=_NIFTY_ID,
            target_spec=spec_vol,
            feature_ids=reg_fids,
            samples=tuple(samples),
        )
        wf_zero = WalkForwardConfig(
            validation_id="wf_zpg",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=35 * 86_400,
            test_window_seconds=12 * 86_400,
            step_seconds=12 * 86_400,
            pre_eval_purge_gap_seconds=0,
            embargo=EmbargoConfig(mode=EmbargoMode.NONE),
            holdout_start_utc=samples[-3].feature_vector.prediction_timestamp_utc,
        )
        hmm_cfg = HMMRegimeConfig(
            n_states=2,
            min_samples_required=15,
            max_iter=20,
            random_seed=42,
        )
        bench_cfg = ForecastModelConfig(
            model_id="ewma_bench",
            model_family=ForecastModelFamily.EWMA_VOLATILITY,
            target_spec=spec_vol,
            feature_ids=("ret_log_1p",),
            min_training_samples=8,
        )
        cand_cfg = ForecastModelConfig(
            model_id="ridge_reg",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            target_spec=spec_vol,
            feature_ids=reg_fids,
            regime_conditioning_mode=RegimeConditioningMode.HARD_GROUPED,
            min_training_samples=8,
            ridge_alpha=1.0,
        )
        cand_cfg_2 = cand_cfg.model_copy(update={"ridge_alpha": 5.0})
        wf_res = run_purged_walk_forward_forecast_comparison(
            ds_zero_gap,
            evaluation_id="ev_zpg_base",
            walk_forward_config=wf_zero,
            model_configs=(bench_cfg, cand_cfg),
            benchmark_model_id="ewma_bench",
            in_fold_hmm_config=hmm_cfg,
            regime_feature_ids=reg_fids,
        )
        assert len(wf_res.fold_evaluations_by_model["ridge_reg"]) >= 1

        adv_res = run_advanced_model_benchmark_comparison(
            ds_zero_gap,
            evaluation_id="ev_zpg_adv",
            walk_forward_config=wf_zero,
            model_configs=(bench_cfg, cand_cfg),
            benchmark_model_id="ewma_bench",
            search_grids_by_model_id={
                "ridge_reg": HyperparameterSearchGrid(
                    search_id="sg_ridge",
                    base_config=cand_cfg,
                    candidates=(cand_cfg, cand_cfg_2),
                    selection_metric=HyperparameterMetric.RMSE,
                    min_total_samples_for_tuning=10,
                    max_evaluations_per_validation_window=2,
                )
            },
            in_fold_hmm_config=hmm_cfg,
            regime_feature_ids=reg_fids,
        )
        assert len(adv_res.comparison.fold_evaluations_by_model["ridge_reg"]) >= 1


class TestCalibrationAndValidationAuditRemediations:
    def test_falsy_zero_pvalue_fdr_and_qlike_variance_units_and_zero_point_pred(self) -> None:
        # 1. Strong Student-t stat gives positive finite tail p-value without cancellation
        p_tail = student_t_two_sided_pvalue(15.0, 20)
        assert 0.0 < p_tail < 1e-9

        # 2. Explicit one_sided_improvement_p_value=0.0 must stay 0.0 (NOT become 1.0!) in FDR
        dm0 = compute_diebold_mariano_test(
            hypothesis_id="h_zero",
            model_id="cand",
            benchmark_model_id="bench",
            target_id="t",
            horizon_bars=5,
            loss_function=LossDifferentialFunction.SQUARED_ERROR,
            candidate_losses=[0.01] * 30,
            benchmark_losses=[0.20 + 0.01 * (i % 3) for i in range(30)],
            bootstrap_resamples=20,
        ).model_copy(update={"two_sided_p_value": 0.0, "one_sided_improvement_p_value": 0.0})
        adj, fdr_rep = apply_multiple_comparison_control(
            [dm0], dependence_mode=MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE
        )
        assert adj[0].one_sided_improvement_p_value == 0.0
        assert adj[0].adjusted_q_value == 0.0
        assert adj[0].rejected_fdr is True
        assert fdr_rep is not None and fdr_rep.rejected_count == 1

        # 3. QLIKE pointwise loss matches extended regression metrics on LOG_VARIANCE
        preds_lv = [-3.2, -3.5, -2.8, -3.0]
        targs_lv = [-3.1, -3.4, -2.9, -3.1]
        ts0 = datetime(2024, 1, 2, 10, 0, tzinfo=UTC)
        tgt_objs = [
            TargetObservation(
                target_id="fwd_logvar_20p",
                version="1.0.0",
                canonical_instrument_id=_NIFTY_ID,
                observation_timestamp_utc=ts0 + timedelta(days=i),
                issue_timestamp_utc=ts0 + timedelta(days=i),
                target_start_utc=ts0 + timedelta(days=i + 1),
                target_end_utc=ts0 + timedelta(days=i + 2),
                label_available_at_utc=ts0 + timedelta(days=i + 2),
                value=y,
                unit=TargetUnit.LOG_VARIANCE,
                status=TargetObservationStatus.VALID,
                provenance=_target_prov(),
            )
            for i, y in enumerate(targs_lv)
        ]
        ext = compute_extended_regression_metrics(preds_lv, tgt_objs)
        qlike_vec = compute_pointwise_loss_vector(
            predictions=preds_lv,
            targets=targs_lv,
            loss_function=LossDifferentialFunction.QLIKE,
            target_unit=TargetUnit.LOG_VARIANCE,
        )
        assert ext.qlike is not None
        assert math.isclose(float(np.mean(qlike_vec)), ext.qlike, rel_tol=1e-12)

        # 4. CalibratedForecastOutput catches mismatch even when point_prediction == 0.0
        raw_zero = ForecastOutput(
            canonical_instrument_id=_NIFTY_ID,
            target_id="fwd_log_ret_1p",
            target_version="1.0.0",
            horizon_bars=1,
            issue_timestamp_utc=ts0,
            feature_availability_cutoff_utc=ts0,
            model_id="nz",
            model_family=ForecastModelFamily.NAIVE_ZERO,
            model_version="1.0.0",
            artifact_id="fc_nz_1",
            status=ForecastStatus.VALID,
            point_prediction=0.0,
            prediction_unit=TargetUnit.LOG_RETURN,
            provenance=ForecastProvenance(
                input_feature_versions={"ret_log_1p": "1.0.0"},
                training_start_utc=ts0 - timedelta(days=10),
                training_cutoff_utc=ts0 - timedelta(days=1),
                model_artifact_id="fc_nz_1",
            ),
        )
        bad_iv = PredictionIntervalOutput(
            calibration_artifact_id="cal_1",
            calibrator_role_label="UNCONDITIONAL",
            model_id="nz",
            model_version="1.0.0",
            target_id="fwd_log_ret_1p",
            target_version="1.0.0",
            horizon_bars=1,
            requires_central_containment=True,
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            nominal_coverage=0.90,
            point_prediction=0.5,
            lower_bound=0.4,
            upper_bound=0.6,
            interval_width=0.2,
            prediction_unit=TargetUnit.LOG_RETURN,
            calibration_start_utc=ts0 - timedelta(days=10),
            calibration_end_utc=ts0 - timedelta(days=1),
            calibration_sample_count=20,
            status=CalibrationAvailabilityStatus.AVAILABLE,
            assumptions_disclosure="test",
        )
        with pytest.raises(ValidationError, match="must match"):
            CalibratedForecastOutput(
                raw_forecast=raw_zero,
                calibration_status=CalibrationAvailabilityStatus.AVAILABLE,
                prediction_interval=bad_iv,
                provenance=CalibrationProvenance(
                    base_model_artifact_id="fc_nz_1",
                    interval_calibrator_artifact_id="cal_1",
                ),
            )

    def test_calibration_embargo_and_validation_checksum_and_overlap_guard(self) -> None:
        _, samples = _make_training_samples(40)
        ds = ForecastDataset(
            dataset_id="ds_val_p119",
            canonical_instrument_id=_NIFTY_ID,
            target_spec=TargetSpecification.from_definition(
                DEFAULT_TARGET_CATALOG.resolve(samples[0].target_observation.target_id)
            ),
            feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
            samples=tuple(samples),
        )
        split = split_chronological_calibration_windows(
            ds,
            embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=1),
        )
        assert split.embargoed_count >= 1
        assert len(split.train_samples) >= 8 and len(split.final_eval_samples) >= 2

        # Validation report SHA-256 must detect verdict tampering and reject overlap
        rep = _dummy_validation_report(
            ForecastModelConfig(
                model_id="m_chk",
                model_family=ForecastModelFamily.RIDGE_REGRESSION,
                target_spec=ds.target_spec,
                feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
                min_training_samples=15,
            ),
            is_synthetic=True,
            verdict=ValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
            empirical_status=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY,
        )
        tampered = json.loads(serialize_walk_forward_report_json(rep))
        tampered["verdict"] = ValidationVerdict.PASS.value
        with pytest.raises(MLValidationPersistenceError, match="SHA-256"):
            load_walk_forward_report_json(json.dumps(tampered))

        _, ov_samples = _make_training_samples(120)
        ds_ov = ForecastDataset(
            dataset_id="ds_ov_p119",
            canonical_instrument_id=_NIFTY_ID,
            target_spec=TargetSpecification.from_definition(
                DEFAULT_TARGET_CATALOG.resolve(ov_samples[0].target_observation.target_id)
            ),
            feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
            samples=tuple(ov_samples),
        )
        overlap_wf = WalkForwardConfig(
            validation_id="wf_overlap",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=int(timedelta(days=40).total_seconds()),
            test_window_seconds=int(timedelta(days=12).total_seconds()),
            step_seconds=int(timedelta(days=3).total_seconds()),
            holdout_start_utc=ov_samples[-2].target_observation.issue_timestamp_utc,
            max_folds=3,
        )
        with pytest.raises(MLValidationConfigError, match="Overlapping outer test folds"):
            run_comprehensive_walk_forward_validation(
                ds_ov,
                walk_forward_config=overlap_wf,
                model_configs=[
                    ForecastModelConfig(
                        model_id="bench",
                        model_family=ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
                        target_spec=ds_ov.target_spec,
                        feature_ids=("vol_realized_ann_20p",),
                        min_training_samples=10,
                    ),
                    ForecastModelConfig(
                        model_id="cand",
                        model_family=ForecastModelFamily.RIDGE_REGRESSION,
                        target_spec=ds_ov.target_spec,
                        feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
                        min_training_samples=10,
                    ),
                ],
                settings=WalkForwardEvaluationSettings(
                    evaluation_id="ev_ov", benchmark_model_id="bench"
                ),
            )


class TestRegistryAndMonitoringAuditRemediations:
    def test_registry_suspended_guard_atomic_rollback_lineage_sha_and_repro(
        self, tmp_path: Path
    ) -> None:
        reg = open_local_model_registry(tmp_path / "reg_p119")
        cfg, samples = _make_training_samples(24)
        cutoff = samples[-4].target_observation.issue_timestamp_utc
        train_slice = [
            s
            for s in samples[:-3]
            if s.target_observation.label_available_at_utc is not None
            and s.target_observation.label_available_at_utc <= cutoff
        ]
        art = fit_forecast_model(train_slice, config=cfg, training_cutoff_utc=cutoff)
        reg.register_model(
            model_id="ridge_gov",
            model_config=cfg,
            prediction_task="volatility",
            description="Test",
            creation_provenance="test",
        )

        # Register real-market v1.0.0 & promote it
        run1 = reg.register_training_run(
            run_id="run_obs_1",
            model_id="ridge_gov",
            model_config=cfg,
            training_cutoff_utc=cutoff,
            label_availability_cutoff_utc=art.metadata.training_max_label_available_at_utc,
            training_observation_count=art.metadata.training_sample_count,
            training_data_provenance_sha256="c" * 64,
            feature_versions={"vol_realized_ann_20p": "1.0.0", "ret_log_1p": "1.0.0"},
            outcome=TrainingRunOutcome.SUCCEEDED,
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_data=False,
            output_artifact_hashes={
                art.metadata.artifact_id: art.metadata.artifact_checksum_sha256
            },
        )
        reg.register_model_version(
            model_id="ridge_gov",
            version_id="v1.0.0",
            training_run_id=run1.run_id,
            forecast_artifact=art,
        )
        reg.transition_lifecycle(
            model_id="ridge_gov",
            version_id="v1.0.0",
            to_state=ModelLifecycleState.VALIDATION_PENDING,
            reason="submit",
            actor="tester",
        )
        rep_pass = _dummy_validation_report(
            cfg,
            is_synthetic=False,
            verdict=ValidationVerdict.PASS,
            empirical_status=EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED,
            eval_id="ev_pass_1",
        )
        reg.associate_validation_report(model_id="ridge_gov", version_id="v1.0.0", report=rep_pass)
        for st in (
            ModelLifecycleState.VALIDATED,
            ModelLifecycleState.CANDIDATE,
            ModelLifecycleState.PROMOTED,
        ):
            reg.transition_lifecycle(
                model_id="ridge_gov", version_id="v1.0.0", to_state=st, reason="ok", actor="tester"
            )

        # Register synthetic v2.0.0 (VALIDATED) -> rollback MUST fail WITHOUT suspending v1.0.0
        run2 = reg.register_training_run(
            run_id="run_syn_2",
            model_id="ridge_gov",
            model_config=cfg,
            training_cutoff_utc=cutoff,
            label_availability_cutoff_utc=art.metadata.training_max_label_available_at_utc,
            training_observation_count=art.metadata.training_sample_count,
            training_data_provenance_sha256="d" * 64,
            feature_versions={"vol_realized_ann_20p": "1.0.0", "ret_log_1p": "1.0.0"},
            outcome=TrainingRunOutcome.SUCCEEDED,
            source_data_origins=(DataOrigin.SYNTHETIC,),
            is_synthetic_data=True,
            output_artifact_hashes={
                art.metadata.artifact_id: art.metadata.artifact_checksum_sha256
            },
        )
        reg.register_model_version(
            model_id="ridge_gov",
            version_id="v2.0.0",
            training_run_id=run2.run_id,
            forecast_artifact=art,
            parent_version_id="v1.0.0",
        )
        reg.transition_lifecycle(
            model_id="ridge_gov",
            version_id="v2.0.0",
            to_state=ModelLifecycleState.VALIDATION_PENDING,
            reason="submit",
            actor="tester",
        )
        rep_syn = _dummy_validation_report(
            cfg,
            is_synthetic=True,
            verdict=ValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
            empirical_status=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY,
            eval_id="ev_syn_2",
        )
        reg.associate_validation_report(model_id="ridge_gov", version_id="v2.0.0", report=rep_syn)
        reg.transition_lifecycle(
            model_id="ridge_gov",
            version_id="v2.0.0",
            to_state=ModelLifecycleState.VALIDATED,
            reason="val",
            actor="tester",
        )
        with pytest.raises(MLRegistryGovernanceError, match="Synthetic-fixture-only"):
            reg.rollback_to_version(
                model_id="ridge_gov", target_version_id="v2.0.0", reason="bad", actor="tester"
            )
        assert (
            reg.get_model_version("ridge_gov", "v1.0.0").lifecycle_state
            == ModelLifecycleState.PROMOTED
        )

        # Suspended version refuses validation report mutation
        reg.transition_lifecycle(
            model_id="ridge_gov",
            version_id="v1.0.0",
            to_state=ModelLifecycleState.SUSPENDED,
            reason="suspend",
            actor="tester",
        )
        with pytest.raises(MLRegistryGovernanceError, match="post-promotion"):
            reg.associate_validation_report(
                model_id="ridge_gov", version_id="v1.0.0", report=rep_pass
            )

        # Reproducibility checks require required inputs (never silent pass)
        with pytest.raises(MLRegistryValidationError, match="training_samples"):
            reg.verify_version_reproducibility(
                reference_model_id="ridge_gov",
                reference_version_id="v1.0.0",
                candidate_version_id="v1.0.0",
                check_level=ReproducibilityCheckLevel.DETERMINISTIC_TRAINING_REPEATABILITY,
            )
        with pytest.raises(MLRegistryValidationError, match="evaluation_feature_vectors"):
            reg.verify_version_reproducibility(
                reference_model_id="ridge_gov",
                reference_version_id="v1.0.0",
                candidate_version_id="v1.0.0",
                check_level=ReproducibilityCheckLevel.PREDICTION_EQUIVALENCE,
            )

        # Tampered lineage file fails SHA-256 verification
        lineage_file = tmp_path / "reg_p119" / "lineage" / "ridge_gov.json"
        lin_data = json.loads(lineage_file.read_text(encoding="utf-8"))
        lin_data["edges"] = []
        lineage_file.write_text(json.dumps(lin_data), encoding="utf-8")
        with pytest.raises(MLRegistryIntegrityError, match="SHA-256 mismatch"):
            reg.query_model_lineage("ridge_gov", "v1.0.0")

    def test_monitoring_missing_feature_dq_duplicate_dedup_and_critical_metric_alignment(
        self,
    ) -> None:
        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
        ref = [_make_mon_obs(i, vol_val=0.14 + 0.004 * (i % 6)) for i in range(25)]
        base = create_monitoring_baseline(
            baseline_id="base_m119",
            baseline_version="1.0.0",
            model_id="m_mon",
            model_version_id="v1.0.0",
            target_spec=spec,
            feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
            reference_observations=ref,
        )

        # 1. Missing feature in observation does NOT crash pipeline; triggers DATA_QUALITY issue
        obs_full = _make_mon_obs(0, day_offset=30)
        assert obs_full.feature_vector is not None
        partial_fv = FeatureVector(
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=obs_full.feature_vector.prediction_timestamp_utc,
            computed_at_utc=obs_full.feature_vector.computed_at_utc,
            observations=(obs_full.feature_vector.get("vol_realized_ann_20p"),),
        )
        obs_missing = obs_full.model_copy(
            update={"observation_id": "obs_missing_feat", "feature_vector": partial_fv}
        )
        batch_missing = [_make_mon_obs(i + 1, day_offset=30) for i in range(21)] + [obs_missing]
        rep_m = run_offline_monitoring(
            report_id="rep_miss_p119",
            baseline=base,
            observations=batch_missing,
            evaluation_as_of_utc=datetime(2024, 6, 1, tzinfo=UTC),
        )
        assert (
            rep_m.data_quality.issue_counts.get(MonitoringDataQualityIssue.MISSING_FEATURE.value, 0)
            == 1
        )

        # 2. Duplicate observation_id deduplicated cleanly in drift & labeled performance
        dup_obs = [_make_mon_obs(0, day_offset=40) for _ in range(15)] + [
            _make_mon_obs(i + 1, day_offset=40) for i in range(5)
        ]
        rep_dup = run_offline_monitoring(
            report_id="rep_dup_p119",
            baseline=base,
            observations=dup_obs,
            evaluation_as_of_utc=datetime(2024, 6, 1, tzinfo=UTC),
        )
        assert rep_dup.data_quality.duplicate_count == 14
        assert rep_dup.performance.labeled_sample_count == 6

        # 3. CRITICAL alert strictly aligns metric & threshold (observed_value >= threshold)
        cur_crit = [
            _make_mon_obs(
                i,
                day_offset=40,
                vol_val=0.45 + 0.01 * (i % 4),
                ret_val=0.001 * (i % 3),
                pred_val=0.50 if i < 15 else 0.15,
            )
            for i in range(25)
        ]
        rep_crit = run_offline_monitoring(
            report_id="rep_crit_p119",
            baseline=base,
            observations=cur_crit,
            evaluation_as_of_utc=datetime(2024, 6, 1, tzinfo=UTC),
        )
        assert rep_crit.overall_status == MonitoringAlertSeverity.CRITICAL
        for a in rep_crit.alerts:
            assert a.observed_value >= a.threshold
            if (
                a.category == MonitoringCategory.FEATURE_DRIFT
                and a.severity == MonitoringAlertSeverity.CRITICAL
            ):
                assert a.threshold in (
                    base.threshold_config.psi_critical,
                    base.threshold_config.mean_shift_z_critical,
                    base.threshold_config.missingness_increase_critical,
                )

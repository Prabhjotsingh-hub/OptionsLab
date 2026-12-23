"""Unit tests for Phase 11.4 evaluation metrics, purged walk-forward comparison, and AST purity."""

from __future__ import annotations

import ast
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import EmbargoMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from ml.features.pipeline import CausalFeaturePipeline
from ml.forecasting import (
    ForecastEvaluationError,
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastOutput,
    ForecastProvenance,
    ForecastStatus,
    RegimeConditioningMode,
    assemble_aligned_forecast_dataset,
    evaluate_forecast_outputs,
    run_purged_walk_forward_forecast_comparison,
)
from ml.regimes import (
    DEFAULT_REGIME_FEATURE_IDS,
    HMMRegimeConfig,
    build_default_regime_feature_pipeline_config,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservation,
    TargetObservationStatus,
    TargetProvenance,
    TargetSpecification,
    TargetUnit,
    build_target_series_from_repository,
)
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _NIFTY_ID, _seed_regime_store

_ROOT = Path(__file__).resolve().parents[2]


def _eval_pair(
    idx: int,
    *,
    y_true: float,
    y_pred: float,
    unit: TargetUnit,
    bench_pred: float | None = None,
) -> tuple[TargetObservation, ForecastOutput, ForecastOutput | None]:
    ts = datetime(2024, 1, 1, 12, 0, tzinfo=UTC) + timedelta(days=idx)
    t_prov = TargetProvenance(input_checksum_sha256="a" * 64)
    tgt = TargetObservation(
        target_id="t_eval",
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=ts - timedelta(hours=2),
        issue_timestamp_utc=ts,
        target_start_utc=ts + timedelta(hours=12),
        target_end_utc=ts + timedelta(days=1),
        label_available_at_utc=ts + timedelta(days=1, hours=2),
        value=y_true,
        unit=unit,
        status=TargetObservationStatus.VALID,
        provenance=t_prov,
    )
    f_prov = ForecastProvenance(
        input_feature_versions={"ret_log_1p": "1.0.0"},
        training_start_utc=datetime(2023, 10, 1, tzinfo=UTC),
        training_cutoff_utc=datetime(2023, 12, 31, tzinfo=UTC),
        model_artifact_id="fc_m_test",
    )
    out = ForecastOutput(
        canonical_instrument_id=_NIFTY_ID,
        target_id="t_eval",
        target_version="1.0.0",
        horizon_bars=1,
        issue_timestamp_utc=ts,
        feature_availability_cutoff_utc=ts,
        model_id="m_test",
        model_family=ForecastModelFamily.NAIVE_HISTORICAL_MEAN,
        model_version="1.0.0",
        artifact_id="fc_m_test",
        status=ForecastStatus.VALID,
        point_prediction=y_pred,
        prediction_unit=unit,
        provenance=f_prov,
    )
    b_out = (
        out.model_copy(
            update={
                "model_id": "m_bench",
                "model_family": ForecastModelFamily.NAIVE_ZERO,
                "point_prediction": bench_pred,
            }
        )
        if bench_pred is not None
        else None
    )
    return tgt, out, b_out


class TestEvaluationMetricsOracles:
    def test_regression_campbell_thompson_and_qlike_oracles(self) -> None:
        pairs = [
            _eval_pair(0, y_true=0.02, y_pred=0.01, unit=TargetUnit.LOG_RETURN, bench_pred=0.0),
            _eval_pair(1, y_true=-0.04, y_pred=-0.02, unit=TargetUnit.LOG_RETURN, bench_pred=0.0),
            _eval_pair(2, y_true=0.03, y_pred=0.03, unit=TargetUnit.LOG_RETURN, bench_pred=0.0),
            _eval_pair(3, y_true=-0.01, y_pred=-0.02, unit=TargetUnit.LOG_RETURN, bench_pred=0.0),
        ]
        tgts = [p[0] for p in pairs]
        outs = [p[1] for p in pairs]
        bouts = [p[2] for p in pairs if p[2] is not None]

        m = evaluate_forecast_outputs(outs, tgts, benchmark_outputs=bouts)
        assert math.isclose(m.mae or 0.0, 0.01, abs_tol=1e-14)
        assert math.isclose(m.rmse or 0.0, math.sqrt(0.00015), abs_tol=1e-14)
        assert math.isclose(m.bias or 0.0, 0.0, abs_tol=1e-14)
        assert math.isclose(m.oos_r2_vs_zero or 0.0, 0.8, abs_tol=1e-14)
        assert math.isclose(m.oos_r2_vs_benchmark or 0.0, 0.8, abs_tol=1e-14)
        assert m.directional_accuracy_diagnostic == 1.0

        # Zero-denominator target list returns None for R2 rather than crashing with inf
        zero_tgts = [p[0].model_copy(update={"value": 0.0}) for p in pairs]
        mz = evaluate_forecast_outputs(outs, zero_tgts)
        assert mz.oos_r2_vs_zero is None

        # Volatility QLIKE exact oracle: rv_true = [0.04, 0.09], rv_pred = [0.02, 0.09]
        vp0 = _eval_pair(
            0, y_true=0.2, y_pred=math.sqrt(0.02), unit=TargetUnit.ANNUALIZED_VOLATILITY
        )
        vp1 = _eval_pair(1, y_true=0.3, y_pred=0.3, unit=TargetUnit.ANNUALIZED_VOLATILITY)
        mv = evaluate_forecast_outputs([vp0[1], vp1[1]], [vp0[0], vp1[0]])
        expected_qlike = 0.5 * ((2.0 - math.log(2.0) - 1.0) + 0.0)
        assert math.isclose(mv.qlike or 0.0, expected_qlike, rel_tol=1e-12)

    def test_classification_metrics_and_empty_error(self) -> None:
        cp = [
            _eval_pair(0, y_true=1.0, y_pred=0.8, unit=TargetUnit.BINARY_CLASS),
            _eval_pair(1, y_true=1.0, y_pred=0.4, unit=TargetUnit.BINARY_CLASS),
            _eval_pair(2, y_true=0.0, y_pred=0.2, unit=TargetUnit.BINARY_CLASS),
            _eval_pair(3, y_true=0.0, y_pred=0.6, unit=TargetUnit.BINARY_CLASS),
        ]
        m = evaluate_forecast_outputs([x[1] for x in cp], [x[0] for x in cp])
        assert m.classification_accuracy == 0.5
        assert m.balanced_accuracy == 0.5
        assert math.isclose(m.brier_score or 0.0, (0.04 + 0.36 + 0.04 + 0.36) / 4.0, abs_tol=1e-14)
        exp_ll = -0.25 * (math.log(0.8) + math.log(0.4) + math.log(0.8) + math.log(0.4))
        assert math.isclose(m.log_loss or 0.0, exp_ll, rel_tol=1e-12)

        with pytest.raises(ForecastEvaluationError):
            evaluate_forecast_outputs([], [])


class TestWalkForwardForecastComparisonAndPurity:
    def test_purged_walk_forward_enforces_purging_and_honest_comparison(self) -> None:
        store, decision_times = _seed_regime_store(230)
        feat_cfg = build_default_regime_feature_pipeline_config()
        pipeline = CausalFeaturePipeline(feat_cfg)

        clock = SimulationClock(decision_times[0])
        causal_view = CausalDataView(store, clock)
        fvs = []
        for ts in decision_times:
            clock.advance_to(ts)
            fvs.append(
                pipeline.compute(
                    causal_view,
                    canonical_instrument_id=_NIFTY_ID,
                    prediction_timestamp_utc=ts,
                ).feature_vector
            )

        spec_ret5 = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_5p")
        )
        t_series = build_target_series_from_repository(
            store,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=decision_times,
            spec=spec_ret5,
        )
        ds = assemble_aligned_forecast_dataset(
            dataset_id="ds_wf_ret5",
            feature_vectors=fvs,
            target_series=t_series,
            target_spec=spec_ret5,
            feature_ids=DEFAULT_REGIME_FEATURE_IDS,
        )

        # Anchor valid samples to build chronological WalkForwardConfig with holdout quarantine
        valid_ts = [
            s.target_observation.issue_timestamp_utc
            for s in ds.samples
            if s.target_observation.status == TargetObservationStatus.VALID
            and s.feature_vector.is_complete_valid
        ]
        assert len(valid_ts) >= 120
        holdout_cutoff = valid_ts[-15]
        train_sec = int((valid_ts[70] - valid_ts[0]).total_seconds())
        test_sec = int(timedelta(days=28).total_seconds())
        step_sec = int(timedelta(days=28).total_seconds())

        wf_cfg = WalkForwardConfig(
            validation_id="wf_fc_ret5",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=train_sec,
            test_window_seconds=test_sec,
            step_seconds=step_sec,
            pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
            embargo=EmbargoConfig(
                mode=EmbargoMode.OBSERVATION_COUNT,
                embargo_observation_count=2,
            ),
            holdout_start_utc=holdout_cutoff,
            max_folds=2,
        )
        cfgs = [
            ForecastModelConfig(
                model_id="naive_mean",
                model_family=ForecastModelFamily.NAIVE_HISTORICAL_MEAN,
                target_spec=spec_ret5,
                feature_ids=DEFAULT_REGIME_FEATURE_IDS,
                min_training_samples=20,
            ),
            ForecastModelConfig(
                model_id="ridge_l2",
                model_family=ForecastModelFamily.RIDGE_REGRESSION,
                target_spec=spec_ret5,
                feature_ids=DEFAULT_REGIME_FEATURE_IDS,
                ridge_alpha=5.0,
                min_training_samples=20,
            ),
            ForecastModelConfig(
                model_id="regime_ridge",
                model_family=ForecastModelFamily.REGIME_CONDITIONED_RIDGE,
                target_spec=spec_ret5,
                feature_ids=DEFAULT_REGIME_FEATURE_IDS,
                ridge_alpha=5.0,
                regime_conditioning_mode=RegimeConditioningMode.PROBABILISTIC_MIXTURES,
                min_regime_effective_weight=10.0,
                min_training_samples=20,
            ),
        ]
        hmm_cfg = HMMRegimeConfig(n_states=2, min_samples_required=20, n_init=2, random_seed=17)

        res = run_purged_walk_forward_forecast_comparison(
            ds,
            evaluation_id="eval_wf_ret5",
            walk_forward_config=wf_cfg,
            model_configs=cfgs,
            benchmark_model_id="naive_mean",
            in_fold_hmm_config=hmm_cfg,
            regime_feature_ids=DEFAULT_REGIME_FEATURE_IDS,
            is_synthetic_data=True,
        )
        assert res.holdout_touched is False
        assert res.is_synthetic_data is True
        assert len(res.fold_evaluations_by_model["ridge_l2"]) >= 1
        assert any(fe.purged_train_count > 0 for fe in res.fold_evaluations_by_model["ridge_l2"])
        assert "ridge_l2" in res.pooled_metrics_by_model
        assert "regime_ridge" in res.pooled_oos_r2_vs_benchmark_by_model

    def test_ml_targets_and_forecasting_ast_purity(self) -> None:
        forbidden_imports = {"scipy", "sklearn", "pandas", "matplotlib", "requests", "urllib"}
        for pkg in ("ml/targets", "ml/forecasting"):
            for py_file in sorted((_ROOT / pkg).glob("*.py")):
                source = py_file.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root_mod = alias.name.split(".")[0]
                            assert root_mod not in forbidden_imports, (
                                f"Forbidden import {alias.name} in {py_file}"
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        root_mod = node.module.split(".")[0]
                        assert root_mod not in forbidden_imports, (
                            f"Forbidden import {node.module} in {py_file}"
                        )
                    elif isinstance(node, ast.Attribute):
                        assert not (
                            node.attr == "now"
                            and isinstance(node.value, ast.Name)
                            and node.value.id == "datetime"
                        ), f"Forbidden wall-clock datetime.now() in {py_file}"

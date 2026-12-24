"""Unit tests for Phase 11.7 unified walk-forward validation, leakage attacks & AST purity."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import EmbargoMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from ml.features.models import FeatureVector
from ml.features.pipeline import CausalFeaturePipeline
from ml.forecasting import (
    ForecastDataset,
    ForecastModelConfig,
    ForecastModelFamily,
    HyperparameterMetric,
    HyperparameterSearchGrid,
    assemble_aligned_forecast_dataset,
)
from ml.regimes import (
    DEFAULT_REGIME_FEATURE_IDS,
    HMMRegimeConfig,
    build_default_regime_feature_pipeline_config,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservationStatus,
    TargetSpecification,
    build_target_series_from_repository,
)
from ml.validation import (
    EmpiricalValidationStatus,
    MLValidationCausalityError,
    MLValidationConfigError,
    MLValidationPersistenceError,
    RobustnessAnalysisCategory,
    RobustnessCheckPoint,
    RobustnessDimension,
    ValidationVerdict,
    WalkForwardEvaluationSettings,
    load_walk_forward_report_json,
    run_comprehensive_walk_forward_validation,
    run_controlled_robustness_analysis,
    serialize_walk_forward_report_json,
)
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _NIFTY_ID, _seed_regime_store

_ROOT = Path(__file__).resolve().parents[2]


def _build_fixture_dataset(
    target_name: str,
    *,
    n_days: int = 260,
    with_extra_features: tuple[str, ...] = ("ret_log_1p",),
) -> tuple[ForecastDataset, list[datetime]]:
    store, decision_times = _seed_regime_store(n_days)
    feat_ids = (*DEFAULT_REGIME_FEATURE_IDS, *with_extra_features)
    feat_cfg = build_default_regime_feature_pipeline_config(feature_ids=feat_ids)
    pipeline = CausalFeaturePipeline(feat_cfg)
    clock = SimulationClock(decision_times[0])
    view = CausalDataView(store, clock)
    vectors: list[FeatureVector] = []
    for ts in decision_times:
        clock.advance_to(ts)
        vectors.append(
            pipeline.compute(
                view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=ts
            ).feature_vector
        )

    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve(target_name))
    tgts = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec,
    )
    ds = assemble_aligned_forecast_dataset(
        dataset_id=f"ds_val_{target_name}",
        feature_vectors=vectors,
        target_series=tgts,
        target_spec=spec,
        feature_ids=feat_ids,
    )
    valid_ts = [
        s.target_observation.issue_timestamp_utc
        for s in ds.samples
        if s.target_observation.status == TargetObservationStatus.VALID
        and s.feature_vector.is_complete_valid
    ]
    return ds, valid_ts


class TestUnifiedWalkForwardAndLeakageAttacks:
    def test_expanding_and_rolling_walk_forward_purging_json_and_checksum(self) -> None:
        ds, valid_ts = _build_fixture_dataset("fwd_rv_ann_5p", n_days=260)
        assert len(valid_ts) >= 160
        holdout_ts = valid_ts[-12]

        for mode in (WalkForwardMode.EXPANDING, WalkForwardMode.ROLLING):
            wf_cfg = WalkForwardConfig(
                validation_id=f"wf_{mode.value.lower()}",
                mode=mode,
                train_window_seconds=int((valid_ts[85] - valid_ts[0]).total_seconds()),
                test_window_seconds=int(timedelta(days=34).total_seconds()),
                step_seconds=int(timedelta(days=34).total_seconds()),
                pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
                embargo=EmbargoConfig(
                    mode=EmbargoMode.OBSERVATION_COUNT,
                    embargo_observation_count=2,
                ),
                holdout_start_utc=holdout_ts,
                max_folds=2,
            )
            models = [
                ForecastModelConfig(
                    model_id="hv_pers",
                    model_family=ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
                    target_spec=ds.target_spec,
                    feature_ids=("vol_realized_ann_20p",),
                    min_training_samples=15,
                ),
                ForecastModelConfig(
                    model_id="ridge_vol",
                    model_family=ForecastModelFamily.RIDGE_REGRESSION,
                    target_spec=ds.target_spec,
                    feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
                    ridge_alpha=1.0,
                    min_training_samples=15,
                ),
            ]
            settings = WalkForwardEvaluationSettings(
                evaluation_id=f"eval_{mode.value.lower()}",
                benchmark_model_id="hv_pers",
                bootstrap_resamples=30,
                min_marginal_coverage_samples=8,
                min_regime_subgroup_samples=6,
            )
            hmm_cfg = HMMRegimeConfig(min_samples_required=35)
            report = run_comprehensive_walk_forward_validation(
                ds,
                walk_forward_config=wf_cfg,
                model_configs=models,
                settings=settings,
                in_fold_hmm_config=hmm_cfg,
            )
            assert report.leakage_clean is True
            assert report.holdout_touched is False
            assert report.is_synthetic_data is True
            assert (
                report.empirical_validation_status
                == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
            )
            assert len(report.fold_records_by_model["ridge_vol"]) == 2

            for rec in report.fold_records_by_model["ridge_vol"]:
                fs = rec.fold_spec
                assert fs.train_label_availability_cutoff_utc <= fs.train_end_utc
                assert fs.train_end_utc < fs.calibration_fit_start_utc
                assert fs.calibration_label_availability_cutoff_utc <= fs.evaluation_start_utc
                assert fs.evaluation_end_utc <= holdout_ts
                assert fs.interval_calibrator_id is not None
                assert rec.regression_metrics is not None

            # Deterministic JSON persistence & checksum verification
            raw_json = serialize_walk_forward_report_json(report)
            reloaded = load_walk_forward_report_json(raw_json)
            assert reloaded.report_checksum_sha256 == report.report_checksum_sha256

            tampered = raw_json.replace(report.evaluation_id, "eval_tampered", 1)
            with pytest.raises(MLValidationPersistenceError, match="SHA-256"):
                load_walk_forward_report_json(tampered)

    def test_rejects_robustness_feedback_and_lookahead_leakage_attacks(self) -> None:
        # 1. Robustness checkpoint cannot claim feedback into model selection
        with pytest.raises(MLValidationCausalityError, match="never feed back"):
            RobustnessCheckPoint(
                check_id="bad_fb",
                label="bad",
                dimension=RobustnessDimension.TRAINING_WINDOW_LENGTH,
                category=RobustnessAnalysisCategory.PREDECLARED,
                fold_count=2,
                effective_samples=40,
                verdict=ValidationVerdict.PASS,
                feeds_back_into_selection=True,
            )

        # 2. Controlled robustness sweep runs deterministically without selection feedback
        ds, valid_ts = _build_fixture_dataset("fwd_rv_ann_5p", n_days=240)
        holdout_ts = valid_ts[-12]
        bench_cfg = ForecastModelConfig(
            model_id="hv_pers",
            model_family=ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
            target_spec=ds.target_spec,
            feature_ids=("vol_realized_ann_20p",),
            min_training_samples=15,
        )
        cand_cfg = ForecastModelConfig(
            model_id="ridge_rob",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            target_spec=ds.target_spec,
            feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
            min_training_samples=15,
        )
        wf1 = WalkForwardConfig(
            validation_id="wf_rob_1",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=int((valid_ts[75] - valid_ts[0]).total_seconds()),
            test_window_seconds=int(timedelta(days=35).total_seconds()),
            step_seconds=int(timedelta(days=35).total_seconds()),
            pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
            embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=2),
            holdout_start_utc=holdout_ts,
            max_folds=2,
        )
        wf2 = wf1.model_copy(
            update={
                "validation_id": "wf_rob_2",
                "train_window_seconds": int((valid_ts[85] - valid_ts[0]).total_seconds()),
            }
        )
        s1 = WalkForwardEvaluationSettings(
            evaluation_id="rob_s1",
            benchmark_model_id="hv_pers",
            bootstrap_resamples=20,
            min_marginal_coverage_samples=8,
        )
        s2 = s1.model_copy(update={"evaluation_id": "rob_s2"})

        sweep = run_controlled_robustness_analysis(
            ds,
            sweep_id="sweep_w",
            model_config=cand_cfg,
            benchmark_config=bench_cfg,
            dimension=RobustnessDimension.TRAINING_WINDOW_LENGTH,
            variant_configs=[("w75", wf1, cand_cfg, s1), ("w85", wf2, cand_cfg, s2)],
        )
        assert len(sweep.checkpoints) == 2
        assert all(not cp.feeds_back_into_selection for cp in sweep.checkpoints)

        # 3. Leakage injection on first feature observation raises MLValidationCausalityError
        obs0 = ds.samples[5].feature_vector.observations[0]
        bad_obs0 = obs0.model_copy(
            update={
                "available_at_utc": ds.samples[5].feature_vector.prediction_timestamp_utc
                + timedelta(hours=6)
            }
        )
        bad_obs = (bad_obs0, *ds.samples[5].feature_vector.observations[1:])
        bad_fv = ds.samples[5].feature_vector.model_copy(update={"observations": bad_obs})
        bad_samples = list(ds.samples)
        bad_samples[5] = bad_samples[5].model_copy(update={"feature_vector": bad_fv})
        with pytest.raises(MLValidationCausalityError, match="feature availability"):
            run_comprehensive_walk_forward_validation(
                ds.model_copy(update={"samples": tuple(bad_samples)}),
                walk_forward_config=wf1,
                model_configs=[bench_cfg, cand_cfg],
                settings=s1,
            )

    def test_in_fold_hyperparameter_search_and_empirical_guard(self) -> None:
        ds, valid_ts = _build_fixture_dataset("fwd_rv_ann_5p", n_days=290)
        holdout_ts = valid_ts[-12]
        wf_cfg = WalkForwardConfig(
            validation_id="wf_hp",
            mode=WalkForwardMode.EXPANDING,
            train_window_seconds=int((valid_ts[105] - valid_ts[0]).total_seconds()),
            test_window_seconds=int(timedelta(days=34).total_seconds()),
            step_seconds=int(timedelta(days=34).total_seconds()),
            pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
            embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=2),
            holdout_start_utc=holdout_ts,
            max_folds=2,
        )
        bench_cfg = ForecastModelConfig(
            model_id="hv_pers",
            model_family=ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
            target_spec=ds.target_spec,
            feature_ids=("vol_realized_ann_20p",),
            min_training_samples=15,
        )
        ridge_cfg = ForecastModelConfig(
            model_id="ridge_hp",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            target_spec=ds.target_spec,
            feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
            min_training_samples=15,
        )
        grid = HyperparameterSearchGrid(
            search_id="ridge_g",
            base_config=ridge_cfg,
            candidates=(
                ridge_cfg.model_copy(update={"ridge_alpha": 0.5}),
                ridge_cfg.model_copy(update={"ridge_alpha": 2.0}),
            ),
            selection_metric=HyperparameterMetric.RMSE,
            min_total_samples_for_tuning=30,
        )
        settings = WalkForwardEvaluationSettings(
            evaluation_id="eval_hp",
            benchmark_model_id="hv_pers",
            bootstrap_resamples=25,
            min_marginal_coverage_samples=8,
        )
        rep = run_comprehensive_walk_forward_validation(
            ds,
            walk_forward_config=wf_cfg,
            model_configs=[bench_cfg, ridge_cfg],
            settings=settings,
            search_grids_by_model_id={"ridge_hp": grid},
        )
        assert all(
            r.fold_spec.selected_candidate_id is not None
            for r in rep.fold_records_by_model["ridge_hp"]
        )
        with pytest.raises(MLValidationConfigError):
            run_comprehensive_walk_forward_validation(
                ds,
                walk_forward_config=wf_cfg,
                model_configs=[bench_cfg, ridge_cfg],
                settings=settings.model_copy(update={"benchmark_model_id": "missing_bench"}),
            )

    def test_settings_boundary_validation_and_historical_empirical_guard(self) -> None:
        # 1. Invalid split sums & probability tolerances rejected cleanly at config boundary
        with pytest.raises((MLValidationConfigError, ValidationError), match=r"0\.95"):
            WalkForwardEvaluationSettings(
                evaluation_id="bad_frac",
                benchmark_model_id="hv_pers",
                train_fit_fraction=0.75,
                calibration_fit_fraction=0.25,
                use_calibration_selection=True,
            )
        with pytest.raises((MLValidationConfigError, ValidationError), match="nominal_coverage"):
            WalkForwardEvaluationSettings(
                evaluation_id="bad_cov",
                benchmark_model_id="hv_pers",
                nominal_coverage=1.05,
            )
        with pytest.raises((MLValidationConfigError, ValidationError), match="bootstrap_resamples"):
            WalkForwardEvaluationSettings(
                evaluation_id="bad_boot",
                benchmark_model_id="hv_pers",
                bootstrap_resamples=3,
            )


def test_ml_validation_ast_purity_no_forbidden_libraries_or_wallclock() -> None:
    forbidden_roots = {
        "scipy",
        "sklearn",
        "scikit_learn",
        "pandas",
        "matplotlib",
        "seaborn",
        "requests",
        "httpx",
        "urllib",
        "pickle",
        "lightgbm",
        "xgboost",
        "torch",
    }
    val_dir = _ROOT / "ml" / "validation"
    py_files = sorted(val_dir.glob("*.py"))
    assert len(py_files) >= 8

    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, f"{path.name} imports forbidden {root}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"{path.name} imports forbidden {root}"
            elif (
                isinstance(node, ast.Attribute)
                and node.attr in ("now", "utcnow", "today")
                and isinstance(node.value, ast.Name)
                and node.value.id == "datetime"
            ):
                raise AssertionError(f"{path.name} calls non-deterministic datetime.{node.attr}")

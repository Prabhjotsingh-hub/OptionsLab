"""Unit tests for ml.registry lineage DAG, lifecycle governance, rollback & reproducibility."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from backtesting.validation.enums import WalkForwardMode
from market_data.historical.enums import DataOrigin
from ml.features.enums import FeatureObservationStatus, FeatureUnit
from ml.features.models import FeatureObservation, FeatureProvenance, FeatureVector
from ml.forecasting import (
    AlignedTrainingSample,
    ForecastModelConfig,
    ForecastModelFamily,
    fit_forecast_model,
)
from ml.registry import (
    LineageEdge,
    LineageEdgeKind,
    MLRegistryGovernanceError,
    MLRegistryLineageError,
    ModelLifecycleState,
    ModelLineageGraph,
    ReproducibilityCheckLevel,
    ReproducibilityMetadata,
    TrainingRunOutcome,
)
from ml.registry.service import open_local_model_registry
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservation,
    TargetObservationStatus,
    TargetProvenance,
    TargetSpecification,
    TargetUnit,
)
from ml.validation import (
    ComprehensiveWalkForwardReport,
    DataEligibilitySummary,
    EmpiricalValidationStatus,
    ValidationVerdict,
    WalkForwardEvaluationSettings,
    compute_ml_validation_sha256,
)

_ROOT = Path(__file__).resolve().parents[2]
_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _make_training_samples(n: int = 24) -> tuple[ForecastModelConfig, list[AlignedTrainingSample]]:
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
    cfg = ForecastModelConfig(
        model_id="ridge_gov",
        model_family=ForecastModelFamily.RIDGE_REGRESSION,
        target_spec=spec,
        feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
        min_training_samples=12,
    )
    samples: list[AlignedTrainingSample] = []
    for i in range(n):
        obs_ts = datetime(2024, 1, 1, 10, 0, tzinfo=UTC) + timedelta(days=i)
        avail_ts = obs_ts + timedelta(minutes=30)
        issue_ts = obs_ts + timedelta(hours=1)
        t_end = obs_ts + timedelta(days=2)
        f_prov = FeatureProvenance(
            source_dataset_ids=("synth",),
            source_names=("SYNTHETIC",),
            source_data_origins=(DataOrigin.SYNTHETIC,),
            source_record_count=1,
            earliest_observation_utc=obs_ts,
            latest_observation_utc=obs_ts,
            max_available_at_utc=avail_ts,
            is_synthetic_source=True,
            input_checksum_sha256="a" * 64,
        )
        o_v = FeatureObservation(
            feature_id="vol_realized_ann_20p",
            version="1.0.0",
            canonical_instrument_id=_NIFTY_ID,
            observation_timestamp_utc=obs_ts,
            available_at_utc=avail_ts,
            prediction_timestamp_utc=issue_ts,
            computed_at_utc=issue_ts,
            value=0.14 + 0.002 * (i % 7),
            unit=FeatureUnit.ANNUALIZED_VOLATILITY,
            status=FeatureObservationStatus.VALID,
            provenance=f_prov,
        )
        o_r = FeatureObservation(
            feature_id="ret_log_1p",
            version="1.0.0",
            canonical_instrument_id=_NIFTY_ID,
            observation_timestamp_utc=obs_ts,
            available_at_utc=avail_ts,
            prediction_timestamp_utc=issue_ts,
            computed_at_utc=issue_ts,
            value=0.005 * ((i % 5) - 2),
            unit=FeatureUnit.LOG_RETURN,
            status=FeatureObservationStatus.VALID,
            provenance=f_prov,
        )
        fv = FeatureVector(
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=issue_ts,
            computed_at_utc=issue_ts,
            observations=(o_v, o_r),
        )
        tgt = TargetObservation(
            target_id=spec.target_id,
            version=spec.version,
            canonical_instrument_id=_NIFTY_ID,
            observation_timestamp_utc=obs_ts,
            issue_timestamp_utc=issue_ts,
            target_start_utc=obs_ts + timedelta(days=1),
            target_end_utc=t_end,
            label_available_at_utc=t_end + timedelta(hours=1),
            value=0.15 + 0.003 * (i % 6),
            unit=TargetUnit.ANNUALIZED_VOLATILITY,
            status=TargetObservationStatus.VALID,
            provenance=TargetProvenance(
                source_dataset_ids=("synth",),
                source_names=("SYNTHETIC",),
                source_record_count=2,
                is_synthetic_source=True,
                corporate_action_policy_checked=True,
                input_checksum_sha256="b" * 64,
            ),
        )
        samples.append(
            AlignedTrainingSample(sample_id=f"s_{i:02d}", feature_vector=fv, target_observation=tgt)
        )
    return cfg, samples


def _dummy_validation_report(
    cfg: ForecastModelConfig,
    *,
    is_synthetic: bool,
    verdict: ValidationVerdict,
    empirical_status: EmpiricalValidationStatus,
    eval_id: str = "eval_mock",
    model_id_override: str | None = None,
) -> ComprehensiveWalkForwardReport:
    # Minimal mock report strictly verified with SHA-256
    target_mid = model_id_override or cfg.model_id
    elig = DataEligibilitySummary(
        total_input_samples=40,
        eligible_sample_count=40,
        excluded_count=0,
        source_data_origins=(DataOrigin.SYNTHETIC if is_synthetic else DataOrigin.OBSERVED,),
        is_synthetic_source=is_synthetic,
        eligibility_checksum_sha256="e" * 64,
    )
    settings = WalkForwardEvaluationSettings(evaluation_id=eval_id, benchmark_model_id=target_mid)
    chk = compute_ml_validation_sha256(
        {"schema": "1.0.0", "eval_id": eval_id, "elig": "e" * 64, "folds": {target_mid: []}}
    )
    return ComprehensiveWalkForwardReport(
        evaluation_id=eval_id,
        canonical_instrument_id=_NIFTY_ID,
        target_spec=cfg.target_spec,
        feature_ids=cfg.feature_ids,
        feature_versions=dict.fromkeys(cfg.feature_ids, "1.0.0"),
        walk_forward_mode=WalkForwardMode.EXPANDING,
        benchmark_model_id=target_mid,
        settings=settings,
        eligibility_summary=elig,
        fold_records_by_model={target_mid: ()},
        aggregations_by_model={},
        benchmark_comparisons=(),
        diebold_mariano_results=(),
        multiple_comparison_report=None,
        leakage_clean=True,
        leakage_findings_count=0,
        verdict=verdict,
        verdict_rationale="Test report rationale.",
        empirical_validation_status=empirical_status,
        is_synthetic_data=is_synthetic,
        holdout_touched=False,
        report_checksum_sha256=chk,
    )


class TestGovernanceLineageAndReproducibility:
    def test_lifecycle_transitions_reject_synthetic_and_unvalidated_promotion(
        self, tmp_path: Path
    ) -> None:
        reg = open_local_model_registry(tmp_path / "reg_gov")
        cfg, samples = _make_training_samples(24)
        cutoff = samples[-4].target_observation.issue_timestamp_utc
        train_slice_init = [
            s
            for s in samples[:-3]
            if s.target_observation.label_available_at_utc is not None
            and s.target_observation.label_available_at_utc <= cutoff
        ]
        art_synth = fit_forecast_model(train_slice_init, config=cfg, training_cutoff_utc=cutoff)

        reg.register_model(
            model_id="ridge_gov",
            model_config=cfg,
            prediction_task="volatility",
            description="Governed ridge volatility estimator",
            creation_provenance="test",
        )
        run_synth = reg.register_training_run(
            run_id="run_synth",
            model_id="ridge_gov",
            model_config=cfg,
            training_start_utc=art_synth.metadata.training_start_utc,
            training_cutoff_utc=cutoff,
            label_availability_cutoff_utc=art_synth.metadata.training_max_label_available_at_utc,
            training_observation_count=art_synth.metadata.training_sample_count,
            training_data_provenance_sha256="c" * 64,
            feature_versions={"vol_realized_ann_20p": "1.0.0", "ret_log_1p": "1.0.0"},
            outcome=TrainingRunOutcome.SUCCEEDED,
            source_data_origins=(DataOrigin.SYNTHETIC,),
            is_synthetic_data=True,
            output_artifact_hashes={
                art_synth.metadata.artifact_id: art_synth.metadata.artifact_checksum_sha256
            },
        )
        v_synth = reg.register_model_version(
            model_id="ridge_gov",
            version_id="v1.0.0",
            training_run_id=run_synth.run_id,
            forecast_artifact=art_synth,
        )
        assert v_synth.is_live_trading_authorized is False

        # Cannot jump straight from TRAINED to VALIDATED or PROMOTED without validation report
        with pytest.raises(MLRegistryGovernanceError, match="Illegal transition"):
            reg.transition_lifecycle(
                model_id="ridge_gov",
                version_id="v1.0.0",
                to_state=ModelLifecycleState.PROMOTED,
                reason="Skip",
                actor="tester",
            )
        reg.transition_lifecycle(
            model_id="ridge_gov",
            version_id="v1.0.0",
            to_state=ModelLifecycleState.VALIDATION_PENDING,
            reason="Submitted for WF audit",
            actor="tester",
        )
        with pytest.raises(
            MLRegistryGovernanceError, match="requires associated validation report"
        ):
            reg.transition_lifecycle(
                model_id="ridge_gov",
                version_id="v1.0.0",
                to_state=ModelLifecycleState.VALIDATED,
                reason="No report",
                actor="tester",
            )

        # Synthetic validation report blocks PROMOTED even after VALIDATED -> CANDIDATE
        rep_synth = _dummy_validation_report(
            cfg,
            is_synthetic=True,
            verdict=ValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
            empirical_status=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY,
            eval_id="eval_synth",
        )
        reg.associate_validation_report(model_id="ridge_gov", version_id="v1.0.0", report=rep_synth)
        reg.transition_lifecycle(
            model_id="ridge_gov",
            version_id="v1.0.0",
            to_state=ModelLifecycleState.VALIDATED,
            reason="Validated on synthetic fixture",
            actor="tester",
        )
        reg.transition_lifecycle(
            model_id="ridge_gov",
            version_id="v1.0.0",
            to_state=ModelLifecycleState.CANDIDATE,
            reason="Staging synthetic pipeline test",
            actor="tester",
        )
        with pytest.raises(MLRegistryGovernanceError, match="Synthetic-fixture-only"):
            reg.transition_lifecycle(
                model_id="ridge_gov",
                version_id="v1.0.0",
                to_state=ModelLifecycleState.PROMOTED,
                reason="Should fail synthetic block",
                actor="tester",
            )

        # Mismatched validation report model_id rejected
        wrong_rep = _dummy_validation_report(
            cfg,
            is_synthetic=False,
            verdict=ValidationVerdict.PASS,
            empirical_status=EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED,
            eval_id="eval_wrong",
            model_id_override="other_model",
        )
        with pytest.raises(MLRegistryLineageError, match="no folds for"):
            reg.associate_validation_report(
                model_id="ridge_gov", version_id="v1.0.0", report=wrong_rep
            )

        # Historical-data PASS versions v1.0.1 and v1.0.2 promote & rollback cleanly
        reg.register_training_run(
            run_id="run_hist",
            model_id="ridge_gov",
            model_config=cfg,
            training_start_utc=art_synth.metadata.training_start_utc,
            training_cutoff_utc=cutoff,
            label_availability_cutoff_utc=art_synth.metadata.training_max_label_available_at_utc,
            training_observation_count=art_synth.metadata.training_sample_count,
            training_data_provenance_sha256="d" * 64,
            feature_versions={"vol_realized_ann_20p": "1.0.0", "ret_log_1p": "1.0.0"},
            outcome=TrainingRunOutcome.SUCCEEDED,
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_data=False,
            output_artifact_hashes={
                art_synth.metadata.artifact_id: art_synth.metadata.artifact_checksum_sha256
            },
        )
        reg.register_model_version(
            model_id="ridge_gov",
            version_id="v1.0.1",
            training_run_id="run_hist",
            forecast_artifact=art_synth,
            parent_version_id="v1.0.0",
        )
        reg.register_model_version(
            model_id="ridge_gov",
            version_id="v1.0.2",
            training_run_id="run_hist",
            forecast_artifact=art_synth,
            parent_version_id="v1.0.1",
        )
        rep_pass = _dummy_validation_report(
            cfg,
            is_synthetic=False,
            verdict=ValidationVerdict.PASS,
            empirical_status=EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED,
            eval_id="eval_hist_pass",
        )
        for vid in ("v1.0.1", "v1.0.2"):
            reg.associate_validation_report(model_id="ridge_gov", version_id=vid, report=rep_pass)
            reg.transition_lifecycle(
                model_id="ridge_gov",
                version_id=vid,
                to_state=ModelLifecycleState.VALIDATION_PENDING,
                reason="WF queued",
                actor="tester",
            )
            reg.transition_lifecycle(
                model_id="ridge_gov",
                version_id=vid,
                to_state=ModelLifecycleState.VALIDATED,
                reason="WF passed",
                actor="tester",
            )
            reg.transition_lifecycle(
                model_id="ridge_gov",
                version_id=vid,
                to_state=ModelLifecycleState.CANDIDATE,
                reason="Candidate ready",
                actor="tester",
            )

        p2 = reg.transition_lifecycle(
            model_id="ridge_gov",
            version_id="v1.0.2",
            to_state=ModelLifecycleState.PROMOTED,
            reason="Research registry promotion",
            actor="reviewer",
        )
        assert p2.is_live_trading_authorized is False

        # Rollback from v1.0.2 -> v1.0.1 suspends v1.0.2 cleanly and promotes v1.0.1
        reinstated = reg.rollback_to_version(
            model_id="ridge_gov",
            target_version_id="v1.0.1",
            reason="Revert calibration drift investigation",
            actor="reviewer",
        )
        assert reinstated.lifecycle_state == ModelLifecycleState.PROMOTED
        assert (
            reg.get_model_version("ridge_gov", "v1.0.2").lifecycle_state
            == ModelLifecycleState.SUSPENDED
        )
        assert reinstated.transition_history[-1].rollback_from_version_id == "v1.0.1"

        # Lineage & missing provenance transparency
        lin = reg.query_model_lineage("ridge_gov", "v1.0.1")
        assert lin.has_cycle is False
        assert "code_commit_sha" in lin.missing_provenance_fields
        assert "calibration_or_interval_artifact_id" in lin.missing_provenance_fields
        assert [v.version_id for v in reg.get_downstream_versions("ridge_gov", "v1.0.0")] == [
            "v1.0.1"
        ]
        assert (
            reg.get_validation_report_for_version("ridge_gov", "v1.0.1").evaluation_id
            == "eval_hist_pass"
        )

        # Cycle check on ModelLineageGraph
        with pytest.raises(MLRegistryLineageError, match="Cycle detected"):
            ModelLineageGraph(
                model_id="ridge_gov",
                version_id="v1.0.2",
                edges=(
                    LineageEdge(
                        edge_id="e1",
                        source_node_id="nA",
                        target_node_id="nB",
                        edge_kind=LineageEdgeKind.DERIVED_FROM_PARENT,
                    ),
                    LineageEdge(
                        edge_id="e2",
                        source_node_id="nB",
                        target_node_id="nA",
                        edge_kind=LineageEdgeKind.DERIVED_FROM_PARENT,
                    ),
                ),
            )

        # Bitwise reproducibility false claims rejected by contract
        v_repro = reg.get_model_version("ridge_gov", "v1.0.1").reproducibility
        with pytest.raises(Exception, match="bitwise_reproducibility_claimed"):
            ReproducibilityMetadata(
                **{**v_repro.model_dump(mode="python"), "bitwise_reproducibility_claimed": True}
            )

        # Deterministic repeatability & prediction equivalence check on training samples
        train_slice = [
            s
            for s in samples[:-3]
            if s.target_observation.label_available_at_utc is not None
            and s.target_observation.label_available_at_utc <= cutoff
        ]
        rep_chk = reg.verify_version_reproducibility(
            reference_model_id="ridge_gov",
            reference_version_id="v1.0.0",
            check_level=ReproducibilityCheckLevel.PREDICTION_EQUIVALENCE,
            training_samples=train_slice,
            evaluation_feature_vectors=[s.feature_vector for s in samples[-3:]],
            prediction_tolerance=1e-12,
        )
        assert rep_chk.passed is True
        assert (rep_chk.max_prediction_abs_diff or 0.0) <= 1e-12

        # Audit 1 regression guards: artifact-hash parity & immutable report after PROMOTED
        with pytest.raises(MLRegistryGovernanceError, match="PROMOTED"):
            reg.associate_validation_report(
                model_id="ridge_gov", version_id="v1.0.1", report=rep_pass
            )
        tampered_art = art_synth.model_copy(
            update={
                "metadata": art_synth.metadata.model_copy(
                    update={"artifact_checksum_sha256": "0" * 64}
                )
            }
        )
        with pytest.raises(MLRegistryLineageError, match="checksum mismatches"):
            reg.register_model_version(
                model_id="ridge_gov",
                version_id="v1.0.3",
                training_run_id="run_hist",
                forecast_artifact=tampered_art,
            )


def test_ml_registry_and_monitoring_ast_purity() -> None:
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
    }
    for subpkg in ("registry", "monitoring"):
        pkg_dir = _ROOT / "ml" / subpkg
        py_files = sorted(pkg_dir.glob("*.py"))
        assert len(py_files) >= 5
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_roots
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert node.module.split(".")[0] not in forbidden_roots
                elif (
                    isinstance(node, ast.Attribute)
                    and node.attr in ("now", "utcnow", "today")
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "datetime"
                ):
                    raise AssertionError(f"{path.name} calls datetime.{node.attr}")

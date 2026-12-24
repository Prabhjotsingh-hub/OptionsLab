"""Unit tests for Phase 11.7 eligibility, equivalence & extended metrics."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from market_data.historical.enums import DataOrigin
from ml.calibration.enums import CalibrationAvailabilityStatus, RegressionUncertaintyMethod
from ml.calibration.models import PredictionIntervalOutput
from ml.features.enums import FeatureObservationStatus, FeatureUnit
from ml.features.models import FeatureObservation, FeatureProvenance, FeatureVector
from ml.forecasting import (
    AlignedTrainingSample,
    ForecastDataset,
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastOutput,
    ForecastProvenance,
    ForecastStatus,
)
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus, RegimeModelFamily
from ml.regimes.models import RegimeInferenceResult, RegimeProvenance
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservation,
    TargetObservationStatus,
    TargetProvenance,
    TargetSpecification,
    TargetUnit,
)
from ml.validation import (
    MLExclusionReason,
    MLValidationCausalityError,
    MLValidationConfigError,
    MLValidationDataQualityError,
    aggregate_cross_fold_metrics,
    compute_extended_classification_metrics,
    compute_extended_regression_metrics,
    compute_regime_and_transition_metrics,
    compute_roc_auc_tie_aware,
    validate_and_filter_dataset,
    verify_benchmark_sample_equivalence,
)

_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _make_sample(
    idx: int,
    *,
    ret_val: float = 0.01,
    vol_val: float = 0.16,
    target_val: float = 0.18,
    unit: TargetUnit = TargetUnit.ANNUALIZED_VOLATILITY,
    target_id: str = "fwd_rv_ann_5p",
    horizon_days: int = 5,
    feat_status: FeatureObservationStatus = FeatureObservationStatus.VALID,
    tgt_status: TargetObservationStatus = TargetObservationStatus.VALID,
    feature_delay_min: int = 60,
    is_synthetic: bool = True,
    regime_result: RegimeInferenceResult | None = None,
    sample_id_override: str | None = None,
    issue_ts_override: datetime | None = None,
    label_avail_override: datetime | None = None,
    bypass_feature_validation: bool = False,
) -> AlignedTrainingSample:
    obs_ts = datetime(2024, 1, 1, 10, 0, tzinfo=UTC) + timedelta(days=idx)
    avail_ts = obs_ts + timedelta(minutes=feature_delay_min)
    issue_ts = issue_ts_override or (obs_ts + timedelta(hours=2))
    t_start = obs_ts + timedelta(days=1)
    t_end = obs_ts + timedelta(days=1 + horizon_days)
    lbl_avail = label_avail_override or (t_end + timedelta(hours=2))

    f_prov = FeatureProvenance(
        source_dataset_ids=("synth_val",),
        source_names=("SYNTHETIC",),
        source_data_origins=((DataOrigin.SYNTHETIC,) if is_synthetic else (DataOrigin.OBSERVED,)),
        source_record_count=1,
        earliest_observation_utc=obs_ts,
        latest_observation_utc=obs_ts,
        max_available_at_utc=avail_ts,
        is_synthetic_source=is_synthetic,
        input_checksum_sha256="b" * 64,
    )
    obs_ctor = (
        FeatureObservation.model_construct if bypass_feature_validation else FeatureObservation
    )
    fv_ctor = FeatureVector.model_construct if bypass_feature_validation else FeatureVector
    o_ret = obs_ctor(
        feature_id="ret_log_1p",
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        value=ret_val if feat_status == FeatureObservationStatus.VALID else None,
        unit=FeatureUnit.LOG_RETURN,
        status=feat_status,
        provenance=f_prov,
    )
    o_vol = obs_ctor(
        feature_id="vol_realized_ann_20p",
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        value=vol_val if feat_status == FeatureObservationStatus.VALID else None,
        unit=FeatureUnit.ANNUALIZED_VOLATILITY,
        status=feat_status,
        provenance=f_prov,
    )
    fv = fv_ctor(
        canonical_instrument_id=_NIFTY_ID,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        observations=(o_ret, o_vol),
    )
    t_prov = TargetProvenance(
        source_dataset_ids=("synth_val",),
        source_names=("SYNTHETIC",),
        source_record_count=2,
        is_synthetic_source=is_synthetic,
        corporate_action_policy_checked=True,
        input_checksum_sha256="c" * 64,
    )
    tgt = TargetObservation(
        target_id=target_id,
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        issue_timestamp_utc=issue_ts,
        target_start_utc=t_start,
        target_end_utc=t_end,
        label_available_at_utc=lbl_avail,
        value=target_val if tgt_status == TargetObservationStatus.VALID else None,
        unit=unit,
        status=tgt_status,
        provenance=t_prov,
    )
    sample_ctor = (
        AlignedTrainingSample.model_construct
        if bypass_feature_validation
        else AlignedTrainingSample
    )
    return sample_ctor(
        sample_id=sample_id_override or f"smp_{idx:03d}",
        feature_vector=fv,
        target_observation=tgt,
        regime_result=regime_result,
    )


def _make_dataset(
    samples: list[AlignedTrainingSample], *, construct: bool = False
) -> ForecastDataset:
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
    ctor = ForecastDataset.model_construct if construct else ForecastDataset
    return ctor(
        dataset_id="ds_unit_val",
        canonical_instrument_id=_NIFTY_ID,
        target_spec=spec,
        feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
        samples=tuple(samples),
    )


class TestEligibilityAndEquivalence:
    def test_eligibility_audit_accounts_for_exclusions_duplicates_and_holdout(self) -> None:
        holdout_dt = datetime(2024, 1, 12, 0, 0, tzinfo=UTC)
        samples = [
            _make_sample(0),
            _make_sample(0, sample_id_override="smp_dup"),  # duplicate ts
            _make_sample(1, feat_status=FeatureObservationStatus.WARMUP_INCOMPLETE),
            _make_sample(2, tgt_status=TargetObservationStatus.MISSING_ENDPOINT_BAR),
            _make_sample(3),
            _make_sample(8),  # obs on Jan 9, horizon reaches Jan 15 >= holdout_dt -> quarantined
        ]
        ds = _make_dataset(samples, construct=True)
        cfgs = [
            ForecastModelConfig(
                model_id="hv_b",
                model_family=ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
                target_spec=ds.target_spec,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                min_training_samples=2,
            )
        ]
        elig, summary = validate_and_filter_dataset(
            ds, model_configs=cfgs, holdout_start_utc=holdout_dt
        )
        assert len(elig) == 2
        assert summary.total_input_samples == 6
        assert summary.eligible_sample_count == 2
        assert summary.excluded_count == 4
        assert summary.duplicate_samples_detected == 1
        assert summary.counts_by_reason[MLExclusionReason.DUPLICATE_TIMESTAMP_OR_SAMPLE.value] == 1
        assert summary.counts_by_reason[MLExclusionReason.MISSING_FEATURE.value] == 1
        assert summary.counts_by_reason[MLExclusionReason.NON_VALID_TARGET.value] == 1
        assert summary.counts_by_reason[MLExclusionReason.HOLDOUT_QUARANTINED.value] == 1
        assert summary.is_synthetic_source is True

    def test_eligibility_rejects_lookahead_backward_regime_and_fake_non_synthetic(self) -> None:
        # 1. Lookahead feature
        ds_la = _make_dataset(
            [_make_sample(0, feature_delay_min=180, bypass_feature_validation=True)],
            construct=True,
        )
        m_cfg = [
            ForecastModelConfig(
                model_id="hv_b",
                model_family=ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
                target_spec=ds_la.target_spec,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                min_training_samples=1,
            )
        ]
        with pytest.raises(MLValidationCausalityError, match="feature availability"):
            validate_and_filter_dataset(ds_la, model_configs=m_cfg)

        # 2. Backward-smoothed regime
        ts0 = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
        bad_reg = RegimeInferenceResult.model_construct(
            canonical_instrument_id=_NIFTY_ID,
            inference_timestamp_utc=ts0,
            model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
            model_version="1.0.0",
            artifact_id="hmm_t",
            status=RegimeInferenceStatus.VALID,
            is_forward_filtered=False,
            canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
            transition_occurred=False,
            provenance=RegimeProvenance.model_construct(
                feature_versions={"vol_realized_ann_20p": "1.0.0"},
                model_artifact_id="hmm_t",
            ),
        )
        ds_reg = _make_dataset(
            [_make_sample(0, regime_result=bad_reg, bypass_feature_validation=True)],
            construct=True,
        )
        with pytest.raises(MLValidationCausalityError, match="Backward-smoothed"):
            validate_and_filter_dataset(ds_reg, model_configs=m_cfg)

        # 3. Synthetic dataset cannot lie about empirical provenance
        ds_ok = _make_dataset([_make_sample(0, is_synthetic=True)])
        with pytest.raises(MLValidationDataQualityError, match="synthetic sources"):
            validate_and_filter_dataset(ds_ok, model_configs=m_cfg, expected_is_synthetic=False)

    def test_verify_benchmark_sample_equivalence_enforces_exact_alignment(self) -> None:
        ts0 = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
        prov = ForecastProvenance(
            input_feature_versions={"ret_log_1p": "1.0.0"},
            training_start_utc=ts0 - timedelta(days=30),
            training_cutoff_utc=ts0 - timedelta(days=1),
            model_artifact_id="art_1",
        )
        o0 = ForecastOutput(
            canonical_instrument_id=_NIFTY_ID,
            target_id="fwd_rv_ann_5p",
            target_version="1.0.0",
            horizon_bars=5,
            issue_timestamp_utc=ts0,
            feature_availability_cutoff_utc=ts0,
            model_id="m_a",
            model_family=ForecastModelFamily.EWMA_VOLATILITY,
            model_version="1.0.0",
            artifact_id="art_1",
            status=ForecastStatus.VALID,
            point_prediction=0.15,
            prediction_unit=TargetUnit.ANNUALIZED_VOLATILITY,
            provenance=prov,
        )
        o1 = o0.model_copy(update={"issue_timestamp_utc": ts0 + timedelta(days=1)})
        b0 = o0.model_copy(update={"model_id": "m_b"})
        b1 = o1.model_copy(update={"model_id": "m_b"})

        matched = verify_benchmark_sample_equivalence({"m_a": [o0, o1], "m_b": [b0, b1]})
        assert matched == (ts0, ts0 + timedelta(days=1))

        # Length mismatch
        with pytest.raises(MLValidationConfigError, match="evaluated 1 observations"):
            verify_benchmark_sample_equivalence({"m_a": [o0, o1], "m_b": [b0]})
        # Abstention mask mismatch
        b1_abs = b1.model_copy(
            update={"status": ForecastStatus.ABSTAINED_MISSING_FEATURE, "point_prediction": None}
        )
        with pytest.raises(MLValidationConfigError, match="abstention mask"):
            verify_benchmark_sample_equivalence({"m_a": [o0, o1], "m_b": [b0, b1_abs]})


class TestExtendedMetricsAndRegimeStratification:
    def test_tie_aware_roc_auc_and_single_class_classification(self) -> None:
        # Probs=[0.2, 0.5, 0.5, 0.8], labels=[0, 1, 0, 1] -> U = 3.5 / 4 = 0.875
        auc = compute_roc_auc_tie_aware([0.2, 0.5, 0.5, 0.8], [0.0, 1.0, 0.0, 1.0])
        assert math.isclose(auc or 0.0, 0.875, abs_tol=1e-12)

        # Single-class slice returns None cleanly and populates undefined_metrics_notes
        assert compute_roc_auc_tie_aware([0.3, 0.7], [1.0, 1.0]) is None
        sc = compute_extended_classification_metrics(
            [0.2, 0.6, 0.8], [1.0, 1.0, 1.0], calibrated_probabilities=[0.4, 0.7, 0.9]
        )
        assert sc.is_single_class is True
        assert sc.roc_auc is None
        assert sc.balanced_accuracy is None
        assert "roc_auc" in sc.undefined_metrics_notes
        assert "balanced_accuracy" in sc.undefined_metrics_notes
        assert sc.delta_log_loss_vs_raw is not None

    def test_extended_regression_regime_transition_and_cross_fold_aggregation(self) -> None:
        samples = [_make_sample(i, target_val=0.20 if i % 2 == 0 else 0.30) for i in range(6)]
        tgts = [s.target_observation for s in samples]
        preds = [0.20 if i % 2 == 0 else 0.29 for i in range(6)]
        bench = [0.25] * 6
        ivs = [
            PredictionIntervalOutput(
                nominal_coverage=0.90,
                point_prediction=p,
                lower_bound=0.15,
                upper_bound=0.32,
                interval_width=0.17,
                requires_central_containment=True,
                method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
                calibration_artifact_id="iv_c",
                model_id="m_iv",
                model_version="1.0.0",
                target_id="fwd_rv_ann_5p",
                target_version="1.0.0",
                horizon_bars=5,
                prediction_unit=TargetUnit.ANNUALIZED_VOLATILITY,
                calibration_start_utc=tgts[0].issue_timestamp_utc - timedelta(days=20),
                calibration_end_utc=tgts[0].issue_timestamp_utc - timedelta(days=1),
                calibration_sample_count=20,
                status=CalibrationAvailabilityStatus.AVAILABLE,
                assumptions_disclosure="Synthetic unit fixture interval.",
            )
            for p in preds
        ]
        regs = [
            RegimeInferenceResult.model_construct(
                canonical_instrument_id=_NIFTY_ID,
                inference_timestamp_utc=t.issue_timestamp_utc,
                model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
                model_version="1.0.0",
                artifact_id="hmm_1",
                status=RegimeInferenceStatus.VALID,
                is_forward_filtered=True,
                canonical_label=(
                    CanonicalRegimeLabel.LOW_VOLATILITY
                    if i < 3
                    else CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS
                ),
                transition_occurred=(i == 3),
                provenance=RegimeProvenance.model_construct(
                    feature_versions={"vol_realized_ann_20p": "1.0.0"},
                    model_artifact_id="hmm_1",
                ),
            )
            for i, t in enumerate(tgts)
        ]
        reg_m = compute_extended_regression_metrics(
            preds,
            tgts,
            benchmark_predictions=bench,
            train_target_mean=0.24,
            intervals=ivs,
            regime_results=regs,
            min_marginal_samples=5,
            min_subgroup_samples=2,
        )
        assert reg_m.sample_count == 6
        assert reg_m.oos_r2_vs_benchmark is not None and reg_m.oos_r2_vs_benchmark > 0.0
        assert reg_m.qlike is not None and reg_m.qlike_invalid_count == 0
        assert reg_m.uncertainty_summary is not None
        assert math.isclose(reg_m.uncertainty_summary.empirical_coverage or 0.0, 1.0, abs_tol=1e-12)

        splits, trans_m = compute_regime_and_transition_metrics(
            raw_predictions=preds,
            target_observations=tgts,
            regime_results=regs,
            intervals=ivs,
            min_subgroup_samples=2,
        )
        assert len(splits) == 2
        assert all(sp.is_sufficient_sample for sp in splits)
        assert trans_m is not None
        assert trans_m.transition_sample_count == 1
        assert trans_m.is_sufficient_sample is False  # 1 < 2

        agg = aggregate_cross_fold_metrics(
            model_id="cand",
            metric_name="rmse",
            higher_is_better=False,
            fold_values=[0.10, 0.08, 0.06],
            fold_sample_counts=[20, 20, 20],
            pooled_value=0.0816,
            benchmark_fold_values=[0.11, 0.09, 0.05],
        )
        assert agg.valid_fold_count == 3
        assert math.isclose(agg.fold_mean or 0.0, 0.08, abs_tol=1e-12)
        assert math.isclose(agg.fold_median or 0.0, 0.08, abs_tol=1e-12)
        assert math.isclose(agg.chronological_slope_per_fold or 0.0, -0.02, abs_tol=1e-12)
        assert agg.beats_benchmark_fold_count == 2
        assert math.isclose(agg.beats_benchmark_fraction or 0.0, 2.0 / 3.0, abs_tol=1e-12)

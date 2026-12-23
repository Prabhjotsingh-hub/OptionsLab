"""Unit tests for Phase 11.4 forecasting domain contracts, slicing, and naive baselines."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from ml.features.enums import FeatureObservationStatus, FeatureUnit
from ml.features.models import FeatureObservation, FeatureProvenance, FeatureVector
from ml.forecasting import (
    AlignedTrainingSample,
    ForecastCausalityError,
    ForecastDataset,
    ForecastFitError,
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastOutput,
    ForecastProvenance,
    ForecastSchemaMismatchError,
    ForecastSeriesStatus,
    ForecastStatus,
    assemble_aligned_forecast_dataset,
    fit_forecast_model,
    predict_forecast_series,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservation,
    TargetObservationStatus,
    TargetProvenance,
    TargetSeries,
    TargetSpecification,
    TargetUnit,
)

_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _make_sample(
    idx: int,
    *,
    ret_1p: float,
    vol_20p: float,
    target_val: float,
    horizon_days: int = 5,
    feature_status: FeatureObservationStatus = FeatureObservationStatus.VALID,
    target_status: TargetObservationStatus = TargetObservationStatus.VALID,
    unit: TargetUnit = TargetUnit.LOG_RETURN,
    target_id: str = "fwd_log_ret_5p",
    feature_delay_min: int = 90,
) -> AlignedTrainingSample:
    obs_ts = datetime(2024, 1, 1, 10, 0, tzinfo=UTC) + timedelta(days=idx)
    avail_ts = obs_ts + timedelta(minutes=feature_delay_min)
    issue_ts = obs_ts + timedelta(hours=2)
    t_start = obs_ts + timedelta(days=1)
    t_end = obs_ts + timedelta(days=1 + horizon_days)
    lbl_avail = t_end + timedelta(hours=2)

    f_prov = FeatureProvenance(
        source_dataset_ids=("synth_fc",),
        source_names=("SYNTHETIC",),
        source_record_count=1,
        earliest_observation_utc=obs_ts,
        latest_observation_utc=obs_ts,
        max_available_at_utc=avail_ts,
        is_synthetic_source=True,
        input_checksum_sha256="b" * 64,
    )
    o_ret = FeatureObservation(
        feature_id="ret_log_1p",
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        value=ret_1p if feature_status == FeatureObservationStatus.VALID else None,
        unit=FeatureUnit.LOG_RETURN,
        status=feature_status,
        provenance=f_prov,
    )
    o_vol = FeatureObservation(
        feature_id="vol_realized_ann_20p",
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        value=vol_20p if feature_status == FeatureObservationStatus.VALID else None,
        unit=FeatureUnit.ANNUALIZED_VOLATILITY,
        status=feature_status,
        provenance=f_prov,
    )
    fv = FeatureVector(
        canonical_instrument_id=_NIFTY_ID,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        observations=(o_ret, o_vol),
    )
    t_prov = TargetProvenance(
        source_dataset_ids=("synth_fc",),
        source_names=("SYNTHETIC",),
        source_record_count=2,
        is_synthetic_source=True,
        corporate_action_policy_checked=True,
        input_checksum_sha256="c" * 64,
    )
    tgt = TargetObservation(
        target_id=target_id,
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        issue_timestamp_utc=issue_ts,
        target_start_utc=t_start if target_status == TargetObservationStatus.VALID else None,
        target_end_utc=t_end if target_status == TargetObservationStatus.VALID else None,
        label_available_at_utc=(
            lbl_avail if target_status == TargetObservationStatus.VALID else None
        ),
        value=target_val if target_status == TargetObservationStatus.VALID else None,
        unit=unit,
        status=target_status,
        provenance=t_prov,
    )
    return AlignedTrainingSample(
        sample_id=f"s_{idx:03d}",
        feature_vector=fv,
        target_observation=tgt,
    )


class TestForecastContractsAndCausality:
    def test_dataset_slice_blocks_unreleased_multi_day_horizon_labels(self) -> None:
        # 5-day ahead target: samples near cutoff have labels released AFTER cutoff!
        samples = [
            _make_sample(
                i, ret_1p=0.002 * ((i % 3) - 1), vol_20p=0.15, target_val=0.01 * i, horizon_days=5
            )
            for i in range(15)
        ]
        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_5p"))
        t_series = TargetSeries.from_observations(
            spec=spec, observations=[s.target_observation for s in samples]
        )
        ds = assemble_aligned_forecast_dataset(
            dataset_id="ds_5p",
            feature_vectors=[s.feature_vector for s in samples],
            target_series=t_series,
            target_spec=spec,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
        )
        cutoff = samples[10].target_observation.issue_timestamp_utc
        eligible = ds.slice_training_samples(
            training_start_utc=samples[0].target_observation.issue_timestamp_utc,
            training_cutoff_utc=cutoff,
        )
        # issue at day i has label_available_at_utc = day (i + 6) + 2h > day 10 + 2h when i > 4!
        assert len(eligible) == 5
        assert all(
            s.target_observation.label_available_at_utc is not None
            and s.target_observation.label_available_at_utc <= cutoff
            for s in eligible
        )

    def test_forecast_output_guards_probabilities_and_abstained_fields(self) -> None:
        t0 = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
        prov = ForecastProvenance(
            input_feature_versions={"ret_log_1p": "1.0.0"},
            training_start_utc=t0 - timedelta(days=10),
            training_cutoff_utc=t0 - timedelta(days=1),
            model_artifact_id="fc_m_clf_001",
        )
        # Valid probability [0, 1] accepted and quantized
        ok = ForecastOutput(
            canonical_instrument_id=_NIFTY_ID,
            target_id="fwd_dir_up_1p",
            target_version="1.0.0",
            horizon_bars=1,
            issue_timestamp_utc=t0,
            feature_availability_cutoff_utc=t0,
            model_id="m_clf",
            model_family=ForecastModelFamily.CLASSIFICATION_BASE_RATE,
            model_version="1.0.0",
            artifact_id="fc_m_clf_001",
            status=ForecastStatus.VALID,
            point_prediction=0.625,
            prediction_unit=TargetUnit.BINARY_CLASS,
            provenance=prov,
        )
        assert str(ok.to_bounded_decimal(decimal_places=4)) == "0.6250"
        with pytest.raises(ValidationError):
            ok.point_prediction = 0.5  # type: ignore[misc]

        # Probability outside [0, 1] rejected
        with pytest.raises(ValidationError, match="BINARY_CLASS"):
            ForecastOutput(
                canonical_instrument_id=_NIFTY_ID,
                target_id="fwd_dir_up_1p",
                target_version="1.0.0",
                horizon_bars=1,
                issue_timestamp_utc=t0,
                feature_availability_cutoff_utc=t0,
                model_id="m_clf",
                model_family=ForecastModelFamily.CLASSIFICATION_BASE_RATE,
                model_version="1.0.0",
                artifact_id="fc_m_clf_001",
                status=ForecastStatus.VALID,
                point_prediction=1.05,
                prediction_unit=TargetUnit.BINARY_CLASS,
                provenance=prov,
            )

        # Future feature availability > issue_timestamp rejected
        with pytest.raises(ForecastCausalityError, match="feature_availability_cutoff_utc"):
            ForecastOutput(
                canonical_instrument_id=_NIFTY_ID,
                target_id="fwd_dir_up_1p",
                target_version="1.0.0",
                horizon_bars=1,
                issue_timestamp_utc=t0,
                feature_availability_cutoff_utc=t0 + timedelta(seconds=1),
                model_id="m_clf",
                model_family=ForecastModelFamily.CLASSIFICATION_BASE_RATE,
                model_version="1.0.0",
                artifact_id="fc_m_clf_001",
                status=ForecastStatus.VALID,
                point_prediction=0.5,
                prediction_unit=TargetUnit.BINARY_CLASS,
                provenance=prov,
            )

        # Invalid config combinations rejected
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        with pytest.raises(ValidationError, match="BINARY_CLASS"):
            ForecastModelConfig(
                model_id="bad_log",
                model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p",),
            )
        with pytest.raises(ValidationError, match="persistence_feature_id"):
            ForecastModelConfig(
                model_id="bad_pers",
                model_family=ForecastModelFamily.NAIVE_PERSISTENCE,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p",),
            )


class TestNaiveBaselinesAndExactOracles:
    def test_naive_mean_median_zero_persistence_and_base_rate_oracles(self) -> None:
        # Train targets [0.01, 0.02, 0.02, 0.05, 0.10] -> mean=0.04, median=0.02
        vals = [0.01, 0.02, 0.02, 0.05, 0.10]
        train_samples = [
            _make_sample(
                i,
                ret_1p=0.005 * (i + 1),
                vol_20p=0.14,
                target_val=v,
                horizon_days=1,
                target_id="fwd_log_ret_1p",
            )
            for i, v in enumerate(vals)
        ]
        # OOS test samples: post-cutoff (idx 10, 11) with 1 valid + 1 WARMUP_INCOMPLETE
        test_ok = _make_sample(
            10,
            ret_1p=-0.015,
            vol_20p=0.16,
            target_val=0.0,
            horizon_days=1,
            target_id="fwd_log_ret_1p",
        )
        test_bad = _make_sample(
            11,
            ret_1p=0.0,
            vol_20p=0.0,
            target_val=0.0,
            horizon_days=1,
            target_id="fwd_log_ret_1p",
            feature_status=FeatureObservationStatus.WARMUP_INCOMPLETE,
        )
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )

        configs_and_expected = [
            (
                ForecastModelConfig(
                    model_id="m_zero",
                    model_family=ForecastModelFamily.NAIVE_ZERO,
                    target_spec=spec_ret,
                    feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                    min_training_samples=5,
                ),
                0.0,
            ),
            (
                ForecastModelConfig(
                    model_id="m_mean",
                    model_family=ForecastModelFamily.NAIVE_HISTORICAL_MEAN,
                    target_spec=spec_ret,
                    feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                    min_training_samples=5,
                ),
                0.04,
            ),
            (
                ForecastModelConfig(
                    model_id="m_median",
                    model_family=ForecastModelFamily.NAIVE_HISTORICAL_MEDIAN,
                    target_spec=spec_ret,
                    feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                    min_training_samples=5,
                ),
                0.02,
            ),
            (
                ForecastModelConfig(
                    model_id="m_pers",
                    model_family=ForecastModelFamily.NAIVE_PERSISTENCE,
                    target_spec=spec_ret,
                    feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                    persistence_feature_id="ret_log_1p",
                    min_training_samples=5,
                ),
                -0.015,
            ),
        ]
        for cfg, expected_val in configs_and_expected:
            art = fit_forecast_model(train_samples, config=cfg)
            ser = predict_forecast_series(art, [test_ok.feature_vector, test_bad.feature_vector])
            assert ser.status == ForecastSeriesStatus.PARTIAL_ABSTAINED
            assert ser.valid_count == 1
            assert ser.abstained_count == 1
            assert math.isclose(ser.outputs[0].point_prediction or 0.0, expected_val, abs_tol=1e-14)
            assert ser.outputs[1].status == ForecastStatus.ABSTAINED_MISSING_FEATURE
            assert ser.outputs[1].point_prediction is None

        # Base rate on binary labels [1, 0, 1, 1] -> p=0.75
        bin_vals = [1.0, 0.0, 1.0, 1.0]
        bin_train = [
            _make_sample(
                i,
                ret_1p=0.01,
                vol_20p=0.12,
                target_val=v,
                horizon_days=1,
                unit=TargetUnit.BINARY_CLASS,
                target_id="fwd_dir_up_1p",
            )
            for i, v in enumerate(bin_vals)
        ]
        spec_dir = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p")
        )
        cfg_br = ForecastModelConfig(
            model_id="m_br",
            model_family=ForecastModelFamily.CLASSIFICATION_BASE_RATE,
            target_spec=spec_dir,
            feature_ids=("ret_log_1p",),
            min_training_samples=4,
        )
        art_br = fit_forecast_model(bin_train, config=cfg_br)
        ser_br = predict_forecast_series(art_br, [test_ok.feature_vector])
        assert math.isclose(ser_br.outputs[0].point_prediction or 0.0, 0.75, abs_tol=1e-14)

    def test_schema_mismatch_and_causal_cutoff_violations_raise(self) -> None:
        train_samples = [
            _make_sample(
                i,
                ret_1p=0.01,
                vol_20p=0.15,
                target_val=0.01,
                horizon_days=1,
                target_id="fwd_log_ret_1p",
            )
            for i in range(6)
        ]
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        cfg = ForecastModelConfig(
            model_id="m_mean",
            model_family=ForecastModelFamily.NAIVE_HISTORICAL_MEAN,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            min_training_samples=5,
        )
        # Future training cutoff breach
        with pytest.raises(ForecastCausalityError, match="exceeds training cutoff"):
            fit_forecast_model(
                train_samples,
                config=cfg,
                training_cutoff_utc=train_samples[2].target_observation.issue_timestamp_utc,
            )

        art = fit_forecast_model(train_samples, config=cfg)

        # Predict on timestamp <= training_cutoff_utc blocked when causal boundary enforced
        with pytest.raises(ForecastCausalityError, match="must postdate"):
            predict_forecast_series(art, [train_samples[-1].feature_vector])

        # Feature vector version mismatch rejected
        bad_fv = train_samples[-1].feature_vector.model_copy(
            update={
                "prediction_timestamp_utc": datetime(2024, 2, 1, 12, 0, tzinfo=UTC),
                "computed_at_utc": datetime(2024, 2, 1, 12, 0, tzinfo=UTC),
                "observations": (
                    train_samples[-1]
                    .feature_vector.observations[0]
                    .model_copy(update={"version": "2.0.0"}),
                    train_samples[-1].feature_vector.observations[1],
                ),
            }
        )
        with pytest.raises(ForecastSchemaMismatchError, match="version"):
            predict_forecast_series(art, [bad_fv])

        # Dataset rejects empty features and insufficient samples raise ForecastFitError
        with pytest.raises(ValidationError, match="non-empty"):
            ForecastDataset(
                dataset_id="empty_f",
                canonical_instrument_id=_NIFTY_ID,
                target_spec=spec_ret,
                feature_ids=(),
                samples=tuple(train_samples),
            )
        with pytest.raises(ForecastFitError, match="at least 10 samples"):
            fit_forecast_model(
                train_samples,
                config=cfg.model_copy(update={"min_training_samples": 10}),
            )

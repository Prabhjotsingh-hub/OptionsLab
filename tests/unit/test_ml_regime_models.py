"""Unit tests for Phase 11.3 regime domain contracts, probabilities, and artifacts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from ml.regimes import (
    CanonicalizationBasis,
    CanonicalRegimeLabel,
    FittedGMMArtifact,
    FittedHMMArtifact,
    FittedPreprocessingArtifact,
    FittedRegimeModelMetadata,
    GaussianEmissionParams,
    GMMRegimeConfig,
    HMMRegimeConfig,
    PreprocessingMethod,
    RegimeCausalityError,
    RegimeInferenceResult,
    RegimeInferenceStatus,
    RegimeModelFamily,
    RegimeProbabilityVector,
    RegimeProvenance,
    RegimeStateDefinition,
    RegimeTransitionEvent,
    RuleHysteresisConfig,
)

_IST = timezone(timedelta(hours=5, minutes=30))


def _valid_preproc() -> FittedPreprocessingArtifact:
    t0 = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    t1 = datetime(2024, 6, 30, 10, 0, tzinfo=UTC)
    return FittedPreprocessingArtifact(
        artifact_id="prep_test_01",
        method=PreprocessingMethod.STANDARD_ZSCORE,
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        feature_ids=("vol_realized_ann_20p", "vol_ratio_5p_20p"),
        feature_versions={"vol_realized_ann_20p": "1.0.0", "vol_ratio_5p_20p": "1.0.0"},
        training_start_utc=t0,
        training_end_utc=t1,
        training_max_available_at_utc=t1,
        sample_count=100,
        centers=(0.15, 1.0),
        scales=(0.05, 0.2),
        min_scale_floor=1e-8,
        training_data_fingerprint_sha256="a" * 64,
    )


def _valid_emissions_2() -> tuple[GaussianEmissionParams, GaussianEmissionParams]:
    return (
        GaussianEmissionParams(
            raw_index=1,
            canonical_index=0,
            canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
            occupancy_weight=0.6,
            mean_vector=(-0.5, -0.2),
            covariance_matrix=((1.0, 0.0), (0.0, 1.0)),
            min_eigenvalue=1.0,
            condition_number=1.0,
            expected_occupancy_count=60.0,
        ),
        GaussianEmissionParams(
            raw_index=0,
            canonical_index=1,
            canonical_label=CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
            occupancy_weight=0.4,
            mean_vector=(0.8, 0.5),
            covariance_matrix=((1.2, 0.1), (0.1, 1.2)),
            min_eigenvalue=1.1,
            condition_number=1.18,
            expected_occupancy_count=40.0,
        ),
    )


def _valid_meta(family: RegimeModelFamily, pre_id: str | None) -> FittedRegimeModelMetadata:
    t0 = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    t1 = datetime(2024, 6, 30, 10, 0, tzinfo=UTC)
    return FittedRegimeModelMetadata(
        artifact_id="art_01",
        model_family=family,
        model_version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        feature_ids=("vol_realized_ann_20p", "vol_ratio_5p_20p"),
        feature_versions={"vol_realized_ann_20p": "1.0.0", "vol_ratio_5p_20p": "1.0.0"},
        training_start_utc=t0,
        training_end_utc=t1,
        training_max_available_at_utc=t1,
        training_sample_count=100,
        preprocessing_artifact_id=pre_id,
        canonicalization_basis=CanonicalizationBasis.ASCENDING_VOLATILITY_CENTROID,
        state_definitions=(
            RegimeStateDefinition(
                raw_state_index=1,
                canonical_state_index=0,
                canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
                economic_interpretation="Low-vol state",
            ),
            RegimeStateDefinition(
                raw_state_index=0,
                canonical_state_index=1,
                canonical_label=CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
                economic_interpretation="Stress state",
            ),
        ),
        converged=True,
        n_iterations_executed=12,
        training_log_likelihood=-120.0,
        aic=260.0,
        bic=280.0,
        max_covariance_condition_number=1.18,
        min_covariance_eigenvalue=1.0,
        artifact_checksum_sha256="b" * 64,
    )


class TestRegimeDomainContracts:
    def test_invalid_configurations_rejected(self) -> None:
        with pytest.raises(ValidationError, match="hysteresis gap"):
            RuleHysteresisConfig(low_vol_enter_threshold=0.15, low_vol_exit_threshold=0.12)
        with pytest.raises(ValidationError, match="strictly exceed"):
            RuleHysteresisConfig(low_vol_exit_threshold=0.20, stress_vol_exit_threshold=0.19)
        with pytest.raises(ValidationError, match="strictly < 1"):
            GMMRegimeConfig(n_components=4, min_component_occupancy_ratio=0.26)
        with pytest.raises(ValidationError, match=r"in \["):
            HMMRegimeConfig(n_states=6)
        with pytest.raises(ValidationError, match="finite"):
            GMMRegimeConfig(covariance_regularization=float("nan"))

    def test_probability_vector_simplex_validation_and_bounded_decimals(self) -> None:
        pv = RegimeProbabilityVector(
            canonical_labels=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.NORMAL_VOLATILITY,
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
            ),
            probabilities=(0.2, 0.5, 0.3),
        )
        decs = pv.to_bounded_decimals(decimal_places=8)
        assert len(decs) == 3
        assert sum(decs, Decimal("0")) == Decimal("1.00000000")
        assert pv.normalized_entropy() > 0.8

        with pytest.raises(ValidationError, match=r"differs from 1\.0"):
            RegimeProbabilityVector(
                canonical_labels=(
                    CanonicalRegimeLabel.LOW_VOLATILITY,
                    CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
                ),
                probabilities=(0.6, 0.5),
            )
        with pytest.raises(ValidationError, match=r">= 0\.0"):
            RegimeProbabilityVector(
                canonical_labels=(
                    CanonicalRegimeLabel.LOW_VOLATILITY,
                    CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
                ),
                probabilities=(-0.1, 1.1),
            )

    def test_invalid_transition_matrices_and_artifacts_rejected(self) -> None:
        pre = _valid_preproc()
        ems = _valid_emissions_2()
        meta_hmm = _valid_meta(RegimeModelFamily.FORWARD_FILTERED_HMM, pre.artifact_id)
        cfg_hmm = HMMRegimeConfig(n_states=2)

        with pytest.raises(ValidationError, match=r"must equal 1\.0"):
            FittedHMMArtifact(
                metadata=meta_hmm,
                config=cfg_hmm,
                preprocessing=pre,
                emissions=ems,
                initial_distribution=(0.5, 0.5),
                stationary_distribution=(0.5, 0.5),
                transition_matrix=((0.8, 0.1), (0.2, 0.8)),
            )

        # Mismatched feature dimensions on FittedPreprocessingArtifact
        with pytest.raises(ValidationError, match="match len"):
            FittedPreprocessingArtifact(
                artifact_id="p_bad",
                method=PreprocessingMethod.ROBUST_MEDIAN_IQR,
                canonical_instrument_id="NSE_INDEX:NIFTY 50",
                feature_ids=("vol_realized_ann_20p", "vol_ratio_5p_20p"),
                feature_versions={"vol_realized_ann_20p": "1.0.0", "vol_ratio_5p_20p": "1.0.0"},
                training_start_utc=pre.training_start_utc,
                training_end_utc=pre.training_end_utc,
                training_max_available_at_utc=pre.training_end_utc,
                sample_count=10,
                centers=(0.1,),
                scales=(0.2, 0.3),
                min_scale_floor=1e-8,
                training_data_fingerprint_sha256="c" * 64,
            )

        # Valid GMM artifact round-trips JSON cleanly and is immutable
        gmm_meta = _valid_meta(RegimeModelFamily.REGULARIZED_GMM, pre.artifact_id)
        art = FittedGMMArtifact(
            metadata=gmm_meta,
            config=GMMRegimeConfig(n_components=2),
            preprocessing=pre,
            emissions=ems,
        )
        rt = FittedGMMArtifact.model_validate_json(art.model_dump_json())
        assert rt.metadata.artifact_checksum_sha256 == gmm_meta.artifact_checksum_sha256
        with pytest.raises(ValidationError):
            art.config = GMMRegimeConfig(n_components=3)  # type: ignore[misc]

    def test_causal_timestamp_guards_and_normalization(self) -> None:
        prov = RegimeProvenance(
            feature_versions={"vol_realized_ann_20p": "1.0.0"},
            model_artifact_id="r1_rule_test",
        )
        ts_ist = datetime(2025, 1, 10, 15, 30, tzinfo=_IST)
        inf_utc = datetime(2025, 1, 10, 13, 0, tzinfo=UTC)
        pv = RegimeProbabilityVector(
            canonical_labels=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
            ),
            probabilities=(1.0, 0.0),
        )
        res = RegimeInferenceResult(
            canonical_instrument_id="NSE_INDEX:NIFTY 50",
            observation_timestamp_utc=ts_ist,
            available_at_utc=inf_utc,
            inference_timestamp_utc=inf_utc,
            model_family=RegimeModelFamily.RULE_HYSTERESIS,
            model_version="1.0.0",
            artifact_id="r1_rule_test",
            status=RegimeInferenceStatus.VALID,
            raw_state_id="RULE_LOW_VOL",
            canonical_state_id=0,
            canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
            probability_vector=pv,
            most_likely_regime=CanonicalRegimeLabel.LOW_VOLATILITY,
            model_reported_max_probability=1.0,
            posterior_entropy=0.0,
            provenance=prov,
        )
        assert res.observation_timestamp_utc == datetime(2025, 1, 10, 10, 0, tzinfo=UTC)

        # Reject future available_at_utc > inference_timestamp_utc
        with pytest.raises(RegimeCausalityError, match="Causal leakage"):
            RegimeInferenceResult(
                canonical_instrument_id="NSE_INDEX:NIFTY 50",
                observation_timestamp_utc=ts_ist,
                available_at_utc=datetime(2025, 1, 10, 14, 0, tzinfo=UTC),
                inference_timestamp_utc=inf_utc,
                model_family=RegimeModelFamily.RULE_HYSTERESIS,
                model_version="1.0.0",
                artifact_id="r1_rule_test",
                status=RegimeInferenceStatus.VALID,
                raw_state_id="RULE_LOW_VOL",
                canonical_state_id=0,
                canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
                probability_vector=pv,
                most_likely_regime=CanonicalRegimeLabel.LOW_VOLATILITY,
                provenance=prov,
            )

        # Reject naive timestamp and same-regime transitions
        naive_ts = datetime(2025, 1, 10, 13, 0, tzinfo=UTC).replace(tzinfo=None)
        with pytest.raises(ValidationError, match="timezone-aware"):
            RegimeTransitionEvent(
                canonical_instrument_id="NSE_INDEX:NIFTY 50",
                transition_timestamp_utc=naive_ts,
                available_at_utc=inf_utc,
                from_raw_state_id="A",
                to_raw_state_id="B",
                from_regime=CanonicalRegimeLabel.LOW_VOLATILITY,
                to_regime=CanonicalRegimeLabel.NORMAL_VOLATILITY,
                prior_dwell_bars=3,
                post_transition_probability=0.9,
            )
        with pytest.raises(ValidationError, match="distinct regimes"):
            RegimeTransitionEvent(
                canonical_instrument_id="NSE_INDEX:NIFTY 50",
                transition_timestamp_utc=inf_utc,
                available_at_utc=inf_utc,
                from_raw_state_id="A",
                to_raw_state_id="A",
                from_regime=CanonicalRegimeLabel.LOW_VOLATILITY,
                to_regime=CanonicalRegimeLabel.LOW_VOLATILITY,
                prior_dwell_bars=3,
                post_transition_probability=0.9,
            )

"""Unit tests for R3 Forward-Filtered Gaussian HMM & prefix-invariance safeguards."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from ml.features.enums import FeatureObservationStatus, FeatureUnit
from ml.features.models import FeatureObservation, FeatureProvenance, FeatureVector
from ml.regimes import (
    CanonicalizationBasis,
    CanonicalRegimeLabel,
    FittedHMMArtifact,
    FittedPreprocessingArtifact,
    FittedRegimeModelMetadata,
    GaussianEmissionParams,
    HMMInitDistributionMode,
    HMMRegimeConfig,
    PreprocessingMethod,
    RegimeCausalityError,
    RegimeFitError,
    RegimeInferenceError,
    RegimeModelFamily,
    RegimeStateDefinition,
    compute_stationary_distribution,
    fit_hmm_regime_model,
    infer_hmm_series,
    infer_hmm_step,
)

_FEATURE_IDS = ("vol_realized_ann_20p", "vol_ratio_5p_20p")


def _make_hmm_vector(
    step_idx: int,
    *,
    vol20: float,
    ratio: float,
    avail_delay_min: int = 120,
) -> FeatureVector:
    base = datetime(2024, 1, 1, 10, 0, tzinfo=UTC) + timedelta(days=step_idx)
    pred_ts = base + timedelta(hours=3)
    avail_ts = base + timedelta(minutes=avail_delay_min)
    prov = FeatureProvenance(
        source_dataset_ids=("synth_hmm",),
        source_names=("SYNTHETIC",),
        source_record_count=1,
        earliest_observation_utc=base,
        latest_observation_utc=base,
        max_available_at_utc=avail_ts,
        is_synthetic_source=True,
        input_checksum_sha256="f" * 64,
    )
    obs1 = FeatureObservation(
        feature_id="vol_realized_ann_20p",
        version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        observation_timestamp_utc=base,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        value=vol20,
        unit=FeatureUnit.ANNUALIZED_VOLATILITY,
        status=FeatureObservationStatus.VALID,
        provenance=prov,
    )
    obs2 = FeatureObservation(
        feature_id="vol_ratio_5p_20p",
        version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        observation_timestamp_utc=base,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        value=ratio,
        unit=FeatureUnit.VOLATILITY_RATIO,
        status=FeatureObservationStatus.VALID,
        provenance=prov,
    )
    return FeatureVector(
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        observations=(obs1, obs2),
    )


def _known_2state_hmm_artifact(
    *,
    transition_matrix: tuple[tuple[float, float], tuple[float, float]] = (
        (0.90, 0.10),
        (0.15, 0.85),
    ),
    init_dist: tuple[float, float] = (0.70, 0.30),
    init_mode: HMMInitDistributionMode = HMMInitDistributionMode.FITTED_INITIAL_PI,
) -> FittedHMMArtifact:
    t0 = datetime(2023, 1, 1, 10, 0, tzinfo=UTC)
    t1 = datetime(2023, 12, 31, 13, 0, tzinfo=UTC)
    pre = FittedPreprocessingArtifact(
        artifact_id="prep_oracle_hmm",
        method=PreprocessingMethod.STANDARD_ZSCORE,
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        feature_ids=_FEATURE_IDS,
        feature_versions={"vol_realized_ann_20p": "1.0.0", "vol_ratio_5p_20p": "1.0.0"},
        training_start_utc=t0,
        training_end_utc=t1,
        training_max_available_at_utc=t1,
        sample_count=100,
        centers=(0.0, 0.0),  # identity standardization for crisp oracle math
        scales=(1.0, 1.0),
        min_scale_floor=1e-8,
        training_data_fingerprint_sha256="1" * 64,
    )
    emissions = (
        GaussianEmissionParams(
            raw_index=0,
            canonical_index=0,
            canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
            occupancy_weight=0.6,
            mean_vector=(-1.0, 0.0),
            covariance_matrix=((1.0, 0.0), (0.0, 1.0)),
            min_eigenvalue=1.0,
            condition_number=1.0,
            expected_occupancy_count=60.0,
        ),
        GaussianEmissionParams(
            raw_index=1,
            canonical_index=1,
            canonical_label=CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
            occupancy_weight=0.4,
            mean_vector=(2.0, 1.0),
            covariance_matrix=((1.0, 0.0), (0.0, 1.0)),
            min_eigenvalue=1.0,
            condition_number=1.0,
            expected_occupancy_count=40.0,
        ),
    )
    cfg = HMMRegimeConfig(n_states=2, init_distribution_mode=init_mode)
    meta = FittedRegimeModelMetadata(
        artifact_id="r3_hmm_oracle",
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        feature_ids=_FEATURE_IDS,
        feature_versions={"vol_realized_ann_20p": "1.0.0", "vol_ratio_5p_20p": "1.0.0"},
        training_start_utc=t0,
        training_end_utc=t1,
        training_max_available_at_utc=t1,
        training_sample_count=100,
        preprocessing_artifact_id=pre.artifact_id,
        canonicalization_basis=CanonicalizationBasis.ASCENDING_VOLATILITY_CENTROID,
        state_definitions=(
            RegimeStateDefinition(
                raw_state_index=0,
                canonical_state_index=0,
                canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
                economic_interpretation="Low-vol",
            ),
            RegimeStateDefinition(
                raw_state_index=1,
                canonical_state_index=1,
                canonical_label=CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
                economic_interpretation="Stress",
            ),
        ),
        converged=True,
        n_iterations_executed=1,
        artifact_checksum_sha256="2" * 64,
    )
    pi_stat = compute_stationary_distribution(np.asarray(transition_matrix, dtype=np.float64))
    return FittedHMMArtifact(
        metadata=meta,
        config=cfg,
        preprocessing=pre,
        emissions=emissions,
        initial_distribution=init_dist,
        stationary_distribution=tuple(float(x) for x in pi_stat),
        transition_matrix=transition_matrix,
    )


def _scalar_2d_iso_pdf(x0: float, x1: float, m0: float, m1: float) -> float:
    return math.exp(-0.5 * ((x0 - m0) ** 2 + (x1 - m1) ** 2)) / (2.0 * math.pi)


class TestForwardFilteredHMM:
    def test_forward_filter_matches_independent_hand_calculated_oracle(self) -> None:
        art = _known_2state_hmm_artifact(
            transition_matrix=((0.90, 0.10), (0.15, 0.85)),
            init_dist=(0.70, 0.30),
            init_mode=HMMInitDistributionMode.FITTED_INITIAL_PI,
        )
        obs_pts = [(-0.8, 0.1), (0.4, 0.3), (2.1, 1.2)]
        vecs = [_make_hmm_vector(i, vol20=x0, ratio=x1) for i, (x0, x1) in enumerate(obs_pts)]
        series = infer_hmm_series(art, vecs, enforce_causal_training_boundary=True)

        # Independent plain-scalar forward recursion
        a_mat = ((0.90, 0.10), (0.15, 0.85))
        mu0, mu1 = (-1.0, 0.0), (2.0, 1.0)
        alpha = (0.70, 0.30)
        for t, (x0, x1) in enumerate(obs_pts):
            if t == 0:
                pred = alpha
            else:
                pred = (
                    alpha[0] * a_mat[0][0] + alpha[1] * a_mat[1][0],
                    alpha[0] * a_mat[0][1] + alpha[1] * a_mat[1][1],
                )
            b0 = _scalar_2d_iso_pdf(x0, x1, *mu0)
            b1 = _scalar_2d_iso_pdf(x0, x1, *mu1)
            unnorm = (pred[0] * b0, pred[1] * b1)
            z = unnorm[0] + unnorm[1]
            alpha = (unnorm[0] / z, unnorm[1] / z)
            got_pv = series.results[t].probability_vector
            assert got_pv is not None
            assert got_pv.probabilities[0] == pytest.approx(alpha[0], abs=1e-13)
            assert got_pv.probabilities[1] == pytest.approx(alpha[1], abs=1e-13)
            assert series.results[t].log_predictive_likelihood == pytest.approx(
                math.log(z), abs=1e-12
            )

    def test_mandatory_prefix_vs_prefix_plus_future_suffix_invariance(self) -> None:
        """Causal guarantee: future observations NEVER change any past filtered probability."""
        art = _known_2state_hmm_artifact(init_mode=HMMInitDistributionMode.STATIONARY_DISTRIBUTION)
        prefix = [_make_hmm_vector(i, vol20=-0.9 + 0.15 * i, ratio=0.05 * i) for i in range(10)]
        # Append extreme wild future crash shock immediately after prefix
        suffix = [
            _make_hmm_vector(10 + j, vol20=8.0 if j % 2 == 0 else -5.0, ratio=4.0)
            for j in range(15)
        ]

        res_prefix = infer_hmm_series(art, prefix, enforce_causal_training_boundary=True)
        res_full = infer_hmm_series(art, prefix + suffix, enforce_causal_training_boundary=True)
        sliced_prefix = res_full.slice_prefix_results(len(prefix))

        for t in range(len(prefix)):
            p_only = res_prefix.results[t]
            p_full = sliced_prefix[t]
            assert p_only.canonical_label == p_full.canonical_label
            assert p_only.dwell_bars == p_full.dwell_bars
            assert p_only.posterior_entropy == pytest.approx(
                p_full.posterior_entropy or 0.0, abs=1e-15
            )
            assert p_only.probability_vector is not None and p_full.probability_vector is not None
            np.testing.assert_allclose(
                p_only.probability_vector.probabilities,
                p_full.probability_vector.probabilities,
                rtol=0.0,
                atol=1e-15,
            )

    def test_extreme_10sigma_observations_zero_transitions_and_burn_in(self) -> None:
        # Test log-space stability at 12-sigma extreme tail event (would underflow prob space)
        art = _known_2state_hmm_artifact()
        extreme_vec = _make_hmm_vector(0, vol20=18.0, ratio=12.0)
        res, _ = infer_hmm_step(art, extreme_vec, enforce_causal_training_boundary=True)
        assert res.probability_vector is not None
        assert all(math.isfinite(p) for p in res.probability_vector.probabilities)
        assert res.canonical_label == CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS

        # Deterministic zero-probability transition edge case: impossible start path
        # State 1 cannot be entered if pi0=(1.0, 0.0) and A[0]=(1.0, 0.0)
        # State 1 unreachable when pi0=(1.0, 0.0) and A[0]=(1.0, 0.0); log-space stays finite
        zero_art = _known_2state_hmm_artifact(
            transition_matrix=((1.0, 0.0), (0.0, 1.0)),
            init_dist=(1.0, 0.0),
            init_mode=HMMInitDistributionMode.FITTED_INITIAL_PI,
        )
        # Even at extreme observation in state 0, Gaussian log-pdf is finite (~ -500)
        ok_res, _ = infer_hmm_step(zero_art, _make_hmm_vector(1, vol20=0.0, ratio=0.0))
        assert ok_res.probability_vector is not None
        assert ok_res.probability_vector.probabilities == pytest.approx((1.0, 0.0), abs=1e-14)

        # Stationary distribution check pi A = pi
        a_np = np.asarray([[0.9, 0.1], [0.15, 0.85]], dtype=np.float64)
        pi_s = compute_stationary_distribution(a_np)
        np.testing.assert_allclose(pi_s @ a_np, pi_s, atol=1e-11)
        # Analytic stationary for 2x2: (0.15/0.25, 0.10/0.25) = (0.6, 0.4)
        np.testing.assert_allclose(pi_s, [0.6, 0.4], atol=1e-11)

        # Reject zero-mass impossible transition inside HMM inference by passing -inf prior vector
        from ml.regimes.hmm import HMMFilterState

        impossible_state = HMMFilterState(
            prior_log_alpha=(-math.inf, -math.inf),
            active_canonical_idx=None,
            dwell_bars=0,
            initialized=True,
        )
        with pytest.raises(RegimeInferenceError, match="zero-probability support"):
            infer_hmm_step(
                art, _make_hmm_vector(2, vol20=0.0, ratio=0.0), prior_state=impossible_state
            )

    def test_fit_hmm_synthetic_regime_switching_and_causal_gates(self) -> None:
        rng = np.random.Generator(np.random.PCG64(77))
        # Generate sticky 2-state regime-switching synthetic sequence (60 calm, 60 stress, 30 eval)
        vols: list[float] = []
        ratios: list[float] = []
        for t in range(150):
            in_stress = (45 <= t < 95) or (t >= 130)
            if in_stress:
                vols.append(float(max(0.05, rng.normal(0.32, 0.02))))
                ratios.append(float(max(0.2, rng.normal(1.45, 0.12))))
            else:
                vols.append(float(max(0.05, rng.normal(0.10, 0.01))))
                ratios.append(float(max(0.2, rng.normal(0.95, 0.08))))

        vecs = [_make_hmm_vector(i, vol20=vols[i], ratio=ratios[i]) for i in range(150)]
        train_vecs = vecs[:110]
        burn_in = vecs[110:120]
        eval_vecs = vecs[120:]

        art1 = fit_hmm_regime_model(
            train_vecs,
            feature_ids=_FEATURE_IDS,
            config=HMMRegimeConfig(n_states=2, random_seed=12, n_init=3),
        )
        art2 = fit_hmm_regime_model(
            train_vecs,
            feature_ids=_FEATURE_IDS,
            config=HMMRegimeConfig(n_states=2, random_seed=12, n_init=3),
        )
        assert art1.metadata.artifact_checksum_sha256 == art2.metadata.artifact_checksum_sha256
        # Canonical ordering guarantees state 0 centroid vol < state 1 centroid vol
        v0 = (
            art1.preprocessing.centers[0]
            + art1.preprocessing.scales[0] * art1.emissions[0].mean_vector[0]
        )
        v1 = (
            art1.preprocessing.centers[0]
            + art1.preprocessing.scales[0] * art1.emissions[1].mean_vector[0]
        )
        assert v0 < v1

        # Burn-in + strictly OOS evaluation
        oos = infer_hmm_series(
            art1,
            eval_vecs,
            burn_in_vectors=burn_in,
            enforce_causal_training_boundary=True,
        )
        assert oos.diagnostics.valid_observations == len(eval_vecs)
        # Late stress segment (eval idx >= 10 -> t >= 130) detects HIGH_VOLATILITY_STRESS
        assert oos.results[-1].canonical_label == CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS

        # Out-of-time causal trap
        with pytest.raises(RegimeCausalityError, match="postdate"):
            infer_hmm_step(art1, train_vecs[5], enforce_causal_training_boundary=True)

        # Insufficient samples fail cleanly
        with pytest.raises(RegimeFitError, match="requires >="):
            fit_hmm_regime_model(train_vecs[:10], feature_ids=_FEATURE_IDS)

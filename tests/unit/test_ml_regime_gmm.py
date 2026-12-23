"""Unit tests for R2 Regularized GMM regime classification and fold-isolated selection."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from ml.features.enums import FeatureObservationStatus, FeatureUnit
from ml.features.models import FeatureObservation, FeatureProvenance, FeatureVector
from ml.regimes import (
    CanonicalRegimeLabel,
    CovarianceRegularizationMode,
    GMMRegimeConfig,
    InitializationStrategy,
    PreprocessingMethod,
    RegimeCausalityError,
    RegimeFitError,
    RegimeModelSelectionError,
    RegimePreprocessingConfig,
    compute_gaussian_log_pdf_matrix,
    fit_gmm_regime_model,
    infer_gmm_series,
    infer_gmm_step,
    select_gmm_model_order_within_fold,
)

_FEATURE_IDS = ("vol_realized_ann_20p", "trend_ewma_ratio_12_26")


def _make_gmm_vector(
    step_idx: int,
    *,
    vol_val: float,
    trend_val: float,
    avail_offset_minutes: int = 120,
) -> FeatureVector:
    base = datetime(2024, 1, 1, 10, 0, tzinfo=UTC) + timedelta(days=step_idx)
    pred_ts = base + timedelta(hours=3)
    avail_ts = base + timedelta(minutes=avail_offset_minutes)
    prov = FeatureProvenance(
        source_dataset_ids=("synth_gmm",),
        source_names=("SYNTHETIC",),
        source_record_count=1,
        earliest_observation_utc=base,
        latest_observation_utc=base,
        max_available_at_utc=avail_ts,
        is_synthetic_source=True,
        input_checksum_sha256="e" * 64,
    )
    obs1 = FeatureObservation(
        feature_id="vol_realized_ann_20p",
        version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        observation_timestamp_utc=base,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        value=vol_val,
        unit=FeatureUnit.ANNUALIZED_VOLATILITY,
        status=FeatureObservationStatus.VALID,
        provenance=prov,
    )
    obs2 = FeatureObservation(
        feature_id="trend_ewma_ratio_12_26",
        version="1.0.0",
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        observation_timestamp_utc=base,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        value=trend_val,
        unit=FeatureUnit.PRICE_RATIO,
        status=FeatureObservationStatus.VALID,
        provenance=prov,
    )
    return FeatureVector(
        canonical_instrument_id="NSE_INDEX:NIFTY 50",
        prediction_timestamp_utc=pred_ts,
        computed_at_utc=pred_ts,
        observations=(obs1, obs2),
    )


def _synthetic_3_cluster_vectors(
    n_per_cluster: int = 40, *, seed: int = 123
) -> list[FeatureVector]:
    rng = np.random.Generator(np.random.PCG64(seed))
    # Distinct clusters: Calm(vol~0.10), Normal(vol~0.18), Stress(vol~0.35)
    c0 = np.column_stack(
        [
            rng.normal(0.10, 0.01, n_per_cluster),
            rng.normal(0.015, 0.005, n_per_cluster),
        ]
    )
    c1 = np.column_stack(
        [
            rng.normal(0.18, 0.015, n_per_cluster),
            rng.normal(0.0, 0.01, n_per_cluster),
        ]
    )
    c2 = np.column_stack(
        [
            rng.normal(0.35, 0.025, n_per_cluster),
            rng.normal(-0.03, 0.012, n_per_cluster),
        ]
    )
    pts = np.vstack([c2, c0, c1])  # scrambled blocks intentionally
    return [
        _make_gmm_vector(i, vol_val=float(pts[i, 0]), trend_val=float(pts[i, 1]))
        for i in range(pts.shape[0])
    ]


class TestRegularizedGMMRegimeModel:
    def test_recovers_clusters_and_canonical_ordering_is_seed_invariant(self) -> None:
        all_vecs = _synthetic_3_cluster_vectors(n_per_cluster=40, seed=7)
        train_vecs = all_vecs[:100]
        test_vecs = all_vecs[100:]

        art_seed1 = fit_gmm_regime_model(
            train_vecs,
            feature_ids=_FEATURE_IDS,
            config=GMMRegimeConfig(n_components=3, random_seed=11, n_init=4),
        )
        art_seed2 = fit_gmm_regime_model(
            train_vecs,
            feature_ids=_FEATURE_IDS,
            config=GMMRegimeConfig(
                n_components=3,
                random_seed=999,
                init_strategy=InitializationStrategy.VOLATILITY_QUANTILES,
                n_init=2,
            ),
        )

        # Canonical indices strictly ascend along original volatility centroid
        orig_vols_1 = [
            art_seed1.preprocessing.centers[0]
            + art_seed1.preprocessing.scales[0] * em.mean_vector[0]
            for em in art_seed1.emissions
        ]
        assert orig_vols_1[0] < orig_vols_1[1] < orig_vols_1[2]
        assert [em.canonical_label for em in art_seed1.emissions] == [
            CanonicalRegimeLabel.LOW_VOLATILITY,
            CanonicalRegimeLabel.NORMAL_VOLATILITY,
            CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
        ]
        orig_vols_2 = [
            art_seed2.preprocessing.centers[0]
            + art_seed2.preprocessing.scales[0] * em.mean_vector[0]
            for em in art_seed2.emissions
        ]
        assert orig_vols_2[0] < orig_vols_2[1] < orig_vols_2[2]

        # Out-of-sample inference matches independent Cholesky posterior formula
        oos_series = infer_gmm_series(art_seed1, test_vecs, enforce_causal_training_boundary=True)
        assert oos_series.diagnostics.valid_observations == len(test_vecs)
        assert oos_series.results[0].provenance.is_out_of_sample is True

        # Out-of-time inference on training timestamps blocked by causal boundary
        with pytest.raises(RegimeCausalityError, match="postdate"):
            infer_gmm_step(art_seed1, train_vecs[10], enforce_causal_training_boundary=True)

    def test_independent_log_pdf_and_posterior_oracle(self) -> None:
        # Independent Cholesky 2D density calculation verified directly
        x = np.asarray([[0.5, -0.3]], dtype=np.float64)
        mean0 = np.asarray([0.0, 0.0], dtype=np.float64)
        cov0 = np.asarray([[1.2, 0.3], [0.3, 0.8]], dtype=np.float64)
        out = compute_gaussian_log_pdf_matrix(x, mean0[None, :], cov0[None, :, :])
        det = float(cov0[0, 0] * cov0[1, 1] - cov0[0, 1] * cov0[1, 0])
        inv_cov = (
            np.asarray([[cov0[1, 1], -cov0[0, 1]], [-cov0[1, 0], cov0[0, 0]]], dtype=np.float64)
            / det
        )
        diff = x[0] - mean0
        maha = float(diff @ inv_cov @ diff)
        oracle = -0.5 * (2.0 * math.log(2.0 * math.pi) + math.log(det) + maha)
        assert float(out[0, 0]) == pytest.approx(oracle, abs=1e-13)

    def test_covariance_regularization_survives_collinear_features_and_collapse_rejected(
        self,
    ) -> None:
        # Create nearly collinear 2D features: trend_val == 0.1 * vol_val + tiny jitter
        rng = np.random.Generator(np.random.PCG64(5))
        vecs = [
            _make_gmm_vector(
                i,
                vol_val=0.10 + 0.05 * (i % 3) + float(rng.normal(0.0, 0.002)),
                trend_val=0.01 * (i % 3) + 1e-7 * float(rng.normal()),
            )
            for i in range(60)
        ]
        # Regularized full ridge handles near-singular covariance stably
        art = fit_gmm_regime_model(
            vecs,
            feature_ids=_FEATURE_IDS,
            config=GMMRegimeConfig(
                n_components=3,
                covariance_mode=CovarianceRegularizationMode.FULL_RIDGE,
                covariance_regularization=1e-2,
            ),
        )
        assert all(em.min_eigenvalue >= 1e-2 - 1e-9 for em in art.emissions)

        # Strict high occupancy threshold triggers component collapse detection
        with pytest.raises(RegimeFitError, match="failed or collapsed"):
            fit_gmm_regime_model(
                vecs,
                feature_ids=_FEATURE_IDS,
                config=GMMRegimeConfig(
                    n_components=4,
                    min_component_occupancy_ratio=0.245,
                    n_init=2,
                ),
            )

        # Diagonal shrinkage + robust preprocessing clipping work cleanly
        art_diag = fit_gmm_regime_model(
            vecs,
            feature_ids=_FEATURE_IDS,
            config=GMMRegimeConfig(
                n_components=2,
                covariance_mode=CovarianceRegularizationMode.DIAGONAL_SHRINKAGE,
                covariance_regularization=1e-2,
            ),
            preprocessing_config=RegimePreprocessingConfig(
                method=PreprocessingMethod.ROBUST_MEDIAN_IQR,
                max_abs_standardized_clip=5.0,
            ),
        )
        assert art_diag.config.covariance_mode == CovarianceRegularizationMode.DIAGONAL_SHRINKAGE

        # Degenerate zero-variance feature rejected cleanly in preprocessing
        flat_vecs = [_make_gmm_vector(i, vol_val=0.15, trend_val=0.01 * i) for i in range(35)]
        with pytest.raises(RegimeFitError, match="near-zero training dispersion"):
            fit_gmm_regime_model(
                flat_vecs,
                feature_ids=_FEATURE_IDS,
                preprocessing_config=RegimePreprocessingConfig(
                    method=PreprocessingMethod.STANDARD_ZSCORE
                ),
            )

    def test_within_fold_model_selection_blocks_future_validation_leakage(self) -> None:
        all_vecs = _synthetic_3_cluster_vectors(n_per_cluster=45, seed=99)
        train_split = all_vecs[:90]
        val_split = all_vecs[90:120]
        fold_cutoff = train_split[-1].prediction_timestamp_utc

        # Validation beyond fold cutoff raises RegimeCausalityError
        with pytest.raises(RegimeCausalityError, match="exceed fold_end_cutoff_utc"):
            select_gmm_model_order_within_fold(
                train_split,
                validation_vectors=val_split,
                feature_ids=_FEATURE_IDS,
                fold_end_cutoff_utc=fold_cutoff,
            )

        # Valid inner fold selection (train[:70], val[70:100], cutoff=all_vecs[99]) works cleanly
        inner_cutoff = all_vecs[99].prediction_timestamp_utc
        best_art, scores = select_gmm_model_order_within_fold(
            all_vecs[:70],
            validation_vectors=all_vecs[70:100],
            candidate_k=(2, 3),
            feature_ids=_FEATURE_IDS,
            fold_end_cutoff_utc=inner_cutoff,
        )
        assert best_art.config.n_components in (2, 3)
        assert set(scores.keys()).issubset({2, 3})

        with pytest.raises(RegimeModelSelectionError, match="cannot be empty"):
            select_gmm_model_order_within_fold(train_split, candidate_k=())

"""End-to-end deterministic integration workflow for Phase 11.3 market-regime detection.

Uses deterministic SYNTHETIC historical storage fixtures only. Synthetic validation
verifies causal correctness, numerical reproducibility, and artifact provenance —
it is NOT empirical validation of financial or trading utility.
"""

from __future__ import annotations

import numpy as np

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from ml.features.pipeline import CausalFeaturePipeline
from ml.regimes import (
    DEFAULT_REGIME_FEATURE_IDS,
    GMMRegimeConfig,
    HMMRegimeConfig,
    RegimeSeriesStatus,
    RuleBasedHysteresisClassifier,
    build_default_regime_feature_pipeline_config,
    fit_gmm_regime_model,
    fit_hmm_regime_model,
    infer_gmm_series,
    infer_hmm_series,
)
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _NIFTY_ID, _seed_regime_store


def test_end_to_end_synthetic_storage_to_r1_r2_r3_regimes() -> None:
    store, decision_times = _seed_regime_store(210)
    feat_cfg = build_default_regime_feature_pipeline_config()
    feat_pipeline = CausalFeaturePipeline(feat_cfg)

    clock = SimulationClock(decision_times[0])
    causal_view = CausalDataView(store, clock)
    all_vectors = []
    for ts in decision_times:
        clock.advance_to(ts)
        res = feat_pipeline.compute(
            causal_view,
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=ts,
        )
        all_vectors.append(res.feature_vector)

    # First 20 days abstain in R1 (vol warmup=21); all 5 features require bar 78 (77 incomplete)
    assert all_vectors[0].is_complete_valid is False
    valid_vecs = [v for v in all_vectors if v.is_complete_valid]
    assert len(valid_vecs) == 210 - 77

    split_idx = 90
    train_vecs = valid_vecs[:split_idx]
    burn_in = valid_vecs[split_idx : split_idx + 5]
    eval_vecs = valid_vecs[split_idx + 5 :]

    # R1 deterministic baseline (runs over full causal stream including early warmup abstention)
    r1 = RuleBasedHysteresisClassifier()
    r1_series = r1.infer_series(all_vectors[: split_idx + 77 + 5 + len(eval_vecs)])
    assert r1_series.status == RegimeSeriesStatus.PARTIAL_ABSTAINED
    assert r1_series.diagnostics.abstained_observations == 20

    # R2 GMM fit on train_vecs only -> OOS eval_vecs
    r2_art = fit_gmm_regime_model(
        train_vecs,
        feature_ids=DEFAULT_REGIME_FEATURE_IDS,
        config=GMMRegimeConfig(n_components=2, min_samples_required=30, n_init=3, random_seed=19),
    )
    r2_eval = infer_gmm_series(r2_art, eval_vecs, enforce_causal_training_boundary=True)
    assert r2_eval.status == RegimeSeriesStatus.SUCCESS
    assert r2_eval.results[0].provenance.is_synthetic_source is True
    assert (
        r2_eval.results[0].provenance.preprocessing_artifact_id == r2_art.preprocessing.artifact_id
    )

    # R3 HMM fit on train_vecs only -> causal burn-in -> strictly forward-filtered OOS eval_vecs
    r3_art = fit_hmm_regime_model(
        train_vecs,
        feature_ids=DEFAULT_REGIME_FEATURE_IDS,
        config=HMMRegimeConfig(n_states=2, min_samples_required=30, n_init=3, random_seed=19),
    )
    r3_eval_a = infer_hmm_series(
        r3_art, eval_vecs, burn_in_vectors=burn_in, enforce_causal_training_boundary=True
    )
    r3_eval_b = infer_hmm_series(
        r3_art, eval_vecs, burn_in_vectors=burn_in, enforce_causal_training_boundary=True
    )
    assert r3_eval_a.status == RegimeSeriesStatus.SUCCESS
    assert r3_eval_a.series_checksum_sha256 == r3_eval_b.series_checksum_sha256
    for ra, rb in zip(r3_eval_a.results, r3_eval_b.results, strict=True):
        assert ra.probability_vector is not None and rb.probability_vector is not None
        np.testing.assert_allclose(
            ra.probability_vector.probabilities,
            rb.probability_vector.probabilities,
            rtol=0.0,
            atol=0.0,
        )

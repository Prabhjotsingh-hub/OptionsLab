"""End-to-end causal regime feature generation & walk-forward orchestration pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.models import (
    InformationInterval,
    TemporalObservation,
    WalkForwardConfig,
)
from core.enums import BarInterval
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.storage import HistoricalRepository
from ml.features.catalog import DEFAULT_FEATURE_CATALOG
from ml.features.enums import (
    FeatureObservationStatus,
    MissingDataPolicy,
    VolatilityAnnualizationBasis,
    WarmupPolicy,
)
from ml.features.models import FeaturePipelineConfig, FeatureVector
from ml.features.pipeline import CausalFeaturePipeline
from ml.regimes.diagnostics import compute_regime_distribution_shift
from ml.regimes.exceptions import RegimeCausalityError, RegimeValidationError
from ml.regimes.features import (
    DEFAULT_REGIME_FEATURE_IDS,
    default_regime_feature_specs,
    extract_feature_vector_availability_utc,
)
from ml.regimes.gmm import fit_gmm_regime_model, infer_gmm_series
from ml.regimes.hmm import fit_hmm_regime_model, infer_hmm_series
from ml.regimes.models import (
    FittedGMMArtifact,
    FittedHMMArtifact,
    GMMRegimeConfig,
    HMMRegimeConfig,
    RegimeInferenceSeries,
    RegimePreprocessingConfig,
    RuleHysteresisConfig,
)
from ml.regimes.rules import RuleBasedHysteresisClassifier

__all__ = [
    "WalkForwardRegimeFoldEvaluation",
    "build_default_regime_feature_pipeline_config",
    "evaluate_in_sample_gmm_diagnostics",
    "evaluate_in_sample_hmm_diagnostics",
    "generate_causal_regime_feature_vectors",
    "run_purged_walk_forward_regime_evaluation",
]


@dataclass(frozen=True, slots=True)
class WalkForwardRegimeFoldEvaluation:
    """Out-of-sample regime evaluation outputs for a single purged walk-forward fold."""

    fold_index: int
    train_start_utc: datetime
    train_end_utc: datetime
    test_start_utc: datetime
    test_end_utc: datetime
    r1_test_series: RegimeInferenceSeries
    r2_artifact: FittedGMMArtifact
    r2_test_series: RegimeInferenceSeries
    r2_train_vs_test_shift: dict[str, float]
    r3_artifact: FittedHMMArtifact
    r3_test_series: RegimeInferenceSeries
    r3_train_vs_test_shift: dict[str, float]


def build_default_regime_feature_pipeline_config(
    *,
    feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    sampling_interval: BarInterval = BarInterval.ONE_DAY,
    pipeline_id: str = "regime_features_v1",
) -> FeaturePipelineConfig:
    """Build causal Phase 11.2 FeaturePipelineConfig aligned for Phase 11.3 regimes."""
    specs = default_regime_feature_specs(feature_ids)
    adjusted_specs = tuple(
        s.model_copy(
            update={
                "sampling_interval": sampling_interval,
                "missing_data_policy": MissingDataPolicy.ABSTAIN_ON_GAP,
                "warmup_policy": WarmupPolicy.ABSTAIN_UNTIL_READY,
            }
        )
        for s in specs
    )
    ann_map = {
        BarInterval.ONE_DAY: (VolatilityAnnualizationBasis.TRADING_DAYS_252, 252.0),
        BarInterval.ONE_WEEK: (VolatilityAnnualizationBasis.WEEKLY_52, 52.0),
        BarInterval.ONE_MONTH: (VolatilityAnnualizationBasis.MONTHLY_12, 12.0),
    }
    ann_basis, ann_factor = ann_map.get(
        sampling_interval, (VolatilityAnnualizationBasis.CUSTOM, 252.0)
    )
    return FeaturePipelineConfig(
        pipeline_id=pipeline_id,
        pipeline_version="1.0.0",
        sampling_interval=sampling_interval,
        annualization_basis=ann_basis,
        annualization_factor=ann_factor,
        feature_specs=adjusted_specs,
    )


def generate_causal_regime_feature_vectors(
    repository: HistoricalRepository,
    *,
    canonical_instrument_id: str,
    decision_timestamps_utc: Sequence[datetime],
    feature_config: FeaturePipelineConfig | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
) -> tuple[FeatureVector, ...]:
    """Generate chronologically causal FeatureVectors via SimulationClock + CausalDataView."""
    if not decision_timestamps_utc:
        raise RegimeValidationError("decision_timestamps_utc cannot be empty.")
    sorted_ts = tuple(sorted(decision_timestamps_utc))
    for idx in range(1, len(sorted_ts)):
        if sorted_ts[idx] <= sorted_ts[idx - 1]:
            raise RegimeCausalityError("decision_timestamps_utc cannot contain duplicate instants.")

    cfg = feature_config or build_default_regime_feature_pipeline_config()
    feat_pipeline = CausalFeaturePipeline(cfg, catalog=DEFAULT_FEATURE_CATALOG)
    clock = SimulationClock(sorted_ts[0])
    causal_view = CausalDataView(repository, clock)

    vectors: list[FeatureVector] = []
    for ts in sorted_ts:
        clock.advance_to(ts)
        res = feat_pipeline.compute(
            causal_view,
            canonical_instrument_id=canonical_instrument_id,
            prediction_timestamp_utc=ts,
            calendar=calendar,
        )
        vectors.append(res.feature_vector)
    return tuple(vectors)


def evaluate_in_sample_gmm_diagnostics(
    artifact: FittedGMMArtifact,
    training_vectors: Sequence[FeatureVector],
) -> RegimeInferenceSeries:
    """Explicit IN-SAMPLE evaluation on training observations for distribution-shift comparison."""
    return infer_gmm_series(artifact, training_vectors, enforce_causal_training_boundary=False)


def evaluate_in_sample_hmm_diagnostics(
    artifact: FittedHMMArtifact,
    training_vectors: Sequence[FeatureVector],
) -> RegimeInferenceSeries:
    """Explicit IN-SAMPLE filtered evaluation on training split for baseline shift comparison."""
    return infer_hmm_series(artifact, training_vectors, enforce_causal_training_boundary=False)


def _has_valid_features(vec: FeatureVector, feature_ids: Sequence[str]) -> bool:
    for fid in feature_ids:
        try:
            obs = vec.get(fid)
        except Exception:
            return False
        if obs.status != FeatureObservationStatus.VALID or obs.value is None:
            return False
    return True


def run_purged_walk_forward_regime_evaluation(
    feature_vectors: Sequence[FeatureVector],
    *,
    walk_forward_config: WalkForwardConfig,
    feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    r1_config: RuleHysteresisConfig | None = None,
    r2_config: GMMRegimeConfig | None = None,
    r3_config: HMMRegimeConfig | None = None,
    preprocessing_config: RegimePreprocessingConfig | None = None,
) -> tuple[WalkForwardRegimeFoldEvaluation, ...]:
    """Evaluate R1, R2, and R3 strictly OOS across Phase 10.8 purged walk-forward folds."""
    if not feature_vectors:
        raise RegimeValidationError("feature_vectors cannot be empty.")

    ordered_all = sorted(feature_vectors, key=lambda v: v.prediction_timestamp_utc)
    r1_cfg_eff = r1_config or RuleHysteresisConfig()
    required_fids = set(feature_ids) | {
        r1_cfg_eff.vol_feature_id,
        r1_cfg_eff.vol_ratio_feature_id,
    }
    valid_vectors = [v for v in ordered_all if _has_valid_features(v, tuple(sorted(required_fids)))]
    if not valid_vectors:
        raise RegimeValidationError("No complete VALID FeatureVectors available for walk-forward.")

    vec_by_id: dict[str, FeatureVector] = {}
    temporal_obs: list[TemporalObservation] = []
    for idx, vec in enumerate(valid_vectors):
        sid = f"reg_obs_{idx:06d}"
        avail = extract_feature_vector_availability_utc(vec)
        if avail > vec.prediction_timestamp_utc:
            raise RegimeCausalityError(
                f"FeatureVector {sid} availability exceeds prediction_timestamp_utc."
            )
        vec_by_id[sid] = vec
        temporal_obs.append(
            TemporalObservation(
                sample_id=sid,
                observation_timestamp_utc=vec.prediction_timestamp_utc,
                signal_timestamp_utc=vec.prediction_timestamp_utc,
                decision_timestamp_utc=vec.prediction_timestamp_utc,
                label_available_at_utc=vec.prediction_timestamp_utc,
                information_interval=InformationInterval(
                    start_utc=vec.prediction_timestamp_utc,
                    end_utc=vec.prediction_timestamp_utc,
                ),
            )
        )

    schedule = generate_walk_forward_folds(
        observations=temporal_obs,
        config=walk_forward_config,
    )
    if not schedule.folds:
        raise RegimeValidationError("WalkForwardConfig produced zero active folds.")

    r1_clf = RuleBasedHysteresisClassifier(r1_config)
    evaluations: list[WalkForwardRegimeFoldEvaluation] = []

    for fold in schedule.folds:
        train_vecs = tuple(vec_by_id[sid] for sid in fold.train_sample_ids)
        test_vecs = tuple(vec_by_id[sid] for sid in fold.test_sample_ids)
        if not train_vecs or not test_vecs:
            continue

        # Causal burn-in context strictly from observations in (last_train_ts, first_test_ts)
        first_test_ts = test_vecs[0].prediction_timestamp_utc
        last_train_ts = train_vecs[-1].prediction_timestamp_utc
        burn_in_vecs = tuple(
            v for v in valid_vectors if last_train_ts < v.prediction_timestamp_utc < first_test_ts
        )

        # R1 causal rule series carries causal state strictly from observations < first_test_ts
        r1_state = r1_clf.initial_state()
        for b_vec in valid_vectors:
            if b_vec.prediction_timestamp_utc >= first_test_ts:
                break
            _, r1_state = r1_clf.infer_step(b_vec, prior_state=r1_state, is_burn_in=True)
        r1_test = r1_clf.infer_series(test_vecs, initial_state=r1_state)

        # R2 fit strictly on train_vecs -> evaluate strictly OOS on test_vecs
        # Use train_vecs[-1] timestamp so default pre_eval_purge_gap_seconds=0 doesn't collide
        # with test_vecs[0] == fold.boundary.train_end_utc.
        r2_art = fit_gmm_regime_model(
            train_vecs,
            feature_ids=feature_ids,
            config=r2_config,
            preprocessing_config=preprocessing_config,
            training_start_utc=train_vecs[0].prediction_timestamp_utc,
            training_end_utc=last_train_ts,
        )
        r2_train_diag = evaluate_in_sample_gmm_diagnostics(r2_art, train_vecs)
        r2_test = infer_gmm_series(r2_art, test_vecs, enforce_causal_training_boundary=True)
        r2_shift = dict(
            compute_regime_distribution_shift(r2_train_diag.diagnostics, r2_test.diagnostics)
        )

        # R3 fit strictly on train_vecs -> causal burn-in + strictly forward-filtered OOS test_vecs
        r3_art = fit_hmm_regime_model(
            train_vecs,
            feature_ids=feature_ids,
            config=r3_config,
            preprocessing_config=preprocessing_config,
            training_start_utc=train_vecs[0].prediction_timestamp_utc,
            training_end_utc=last_train_ts,
        )
        r3_train_diag = evaluate_in_sample_hmm_diagnostics(r3_art, train_vecs)
        r3_test = infer_hmm_series(
            r3_art,
            test_vecs,
            burn_in_vectors=burn_in_vecs,
            enforce_causal_training_boundary=True,
        )
        r3_shift = dict(
            compute_regime_distribution_shift(r3_train_diag.diagnostics, r3_test.diagnostics)
        )

        evaluations.append(
            WalkForwardRegimeFoldEvaluation(
                fold_index=fold.boundary.fold_index,
                train_start_utc=fold.boundary.train_start_utc,
                train_end_utc=fold.boundary.train_end_utc,
                test_start_utc=fold.boundary.test_start_utc,
                test_end_utc=fold.boundary.test_end_utc,
                r1_test_series=r1_test,
                r2_artifact=r2_art,
                r2_test_series=r2_test,
                r2_train_vs_test_shift=r2_shift,
                r3_artifact=r3_art,
                r3_test_series=r3_test,
                r3_train_vs_test_shift=r3_shift,
            )
        )

    return tuple(evaluations)

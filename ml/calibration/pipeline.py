"""Calibrator selection, regime-conditional calibration & Phase 11.4/11.5 workflow integration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict, field_validator

from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.models import (
    InformationInterval,
    TemporalObservation,
    WalkForwardConfig,
)
from ml.calibration.classification import (
    apply_classification_calibration_step,
    fit_classification_calibrator,
)
from ml.calibration.enums import (
    CalibrationAvailabilityStatus,
    CalibrationPartitionRole,
    CalibrationSelectionCriterion,
    ClassificationCalibrationMethod,
    RegressionUncertaintyMethod,
)
from ml.calibration.exceptions import (
    CalibrationCausalityError,
    CalibrationSchemaMismatchError,
    CalibrationValidationError,
)
from ml.calibration.metrics import (
    compare_raw_vs_calibrated,
    compute_classification_calibration_metrics,
    evaluate_uncertainty_intervals,
)
from ml.calibration.models import (
    CALIBRATION_ARTIFACT_SCHEMA_VERSION,
    DEFAULT_CALIBRATION_RANDOM_SEED,
    DEFAULT_METRIC_PROB_CLIP_EPS,
    DEFAULT_PROBABILITY_CLIP_EPS,
    CalibratedForecastOutput,
    CalibratedForecastSeries,
    CalibrationPartitionMetadata,
    CalibrationProvenance,
    CalibratorSelectionCandidateResult,
    CalibratorSelectionResult,
    FittedClassificationCalibrator,
    FittedIntervalCalibrator,
    ModelDisagreementEstimate,
    PredictionIntervalOutput,
    RawVsCalibratedComparison,
    RegimeCalibratedClassifierArtifact,
    RegimeIntervalCalibratorArtifact,
    UncertaintyEvaluationSummary,
)
from ml.calibration.partitions import build_calibration_partition_metadata
from ml.calibration.provenance import compute_calibration_sha256
from ml.calibration.uncertainty import (
    apply_interval_calibration_step,
    compute_model_disagreement,
    fit_interval_calibrator,
)
from ml.features.enums import FeatureObservationStatus
from ml.features.models import FeatureVector
from ml.forecasting.enums import ForecastStatus
from ml.forecasting.hyperparameters import HyperparameterSearchGrid
from ml.forecasting.model_selection import select_hyperparameters_within_training_fold
from ml.forecasting.models import (
    AlignedTrainingSample,
    FittedForecastArtifact,
    FittedForecastModelMetadata,
    ForecastDataset,
    ForecastModelConfig,
    ForecastOutput,
)
from ml.forecasting.pipeline import fit_forecast_model, predict_forecast_series
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.regimes.features import DEFAULT_REGIME_FEATURE_IDS
from ml.regimes.hmm import fit_hmm_regime_model, infer_hmm_series
from ml.regimes.models import HMMRegimeConfig, RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus, TargetUnit
from ml.targets.models import TargetObservation

__all__ = [
    "CalibratedWalkForwardFoldResult",
    "CalibratedWalkForwardReport",
    "fit_regime_conditioned_classification_calibrator",
    "fit_regime_conditioned_interval_calibrator",
    "predict_calibrated_forecast_series",
    "predict_calibrated_forecast_step",
    "run_calibrated_walk_forward_evaluation",
    "select_classification_calibrator",
]


class CalibratedWalkForwardFoldResult(BaseModel):
    """Out-of-sample calibrated & uncertainty result for a single outer walk-forward fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_index: int
    train_fit_count: int
    calibration_fit_count: int
    calibration_select_count: int
    outer_test_count: int
    base_artifact_id: str
    classifier_method_selected: ClassificationCalibrationMethod | None = None
    classifier_calibration_status: CalibrationAvailabilityStatus | None = None
    interval_method: RegressionUncertaintyMethod | None = None
    interval_calibration_status: CalibrationAvailabilityStatus | None = None
    calibrated_series: CalibratedForecastSeries


class CalibratedWalkForwardReport(BaseModel):
    """Pooled out-of-sample walk-forward calibration & prediction-interval reliability report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_id: str
    canonical_instrument_id: str
    target_id: str
    target_version: str
    model_id: str
    fold_results: tuple[CalibratedWalkForwardFoldResult, ...]
    classification_comparison: RawVsCalibratedComparison | None = None
    uncertainty_evaluation: UncertaintyEvaluationSummary | None = None
    holdout_touched: bool = False
    is_synthetic_data: bool = True
    report_checksum_sha256: str

    @field_validator("holdout_touched", mode="before")
    @classmethod
    def _v_holdout(cls, value: object) -> bool:
        if value is not False:
            raise CalibrationCausalityError(
                "CalibratedWalkForwardReport must always preserve holdout_touched=False."
            )
        return False


def select_classification_calibrator(
    *,
    fit_raw_probabilities: Sequence[float],
    fit_true_labels: Sequence[float],
    fit_partition_metadata: CalibrationPartitionMetadata,
    select_raw_probabilities: Sequence[float],
    select_true_labels: Sequence[float],
    select_partition_metadata: CalibrationPartitionMetadata,
    model_metadata: FittedForecastModelMetadata,
    candidate_methods: Sequence[ClassificationCalibrationMethod] = (
        ClassificationCalibrationMethod.IDENTITY,
        ClassificationCalibrationMethod.SIGMOID_PLATT,
        ClassificationCalibrationMethod.ISOTONIC_PAV,
    ),
    selection_criterion: CalibrationSelectionCriterion = CalibrationSelectionCriterion.LOG_LOSS,
    min_improvement_threshold: float = 1e-3,
    min_select_samples: int = 15,
    reject_non_positive_platt_slope: bool = True,
    clip_eps: float = DEFAULT_PROBABILITY_CLIP_EPS,
    metric_clip_eps: float = DEFAULT_METRIC_PROB_CLIP_EPS,
    random_seed: int = DEFAULT_CALIBRATION_RANDOM_SEED,
) -> CalibratorSelectionResult:
    """Compare Identity, Sigmoid Platt & Isotonic PAV on disjoint `CALIBRATION_SELECT` data.

    Fits all candidates strictly on `CALIBRATION_FIT`. Retains `IDENTITY` whenever selection
    sample support is insufficient, only a single class is present in selection, or no
    fitted calibrator beats `IDENTITY` on `CALIBRATION_SELECT` by `>= min_improvement_threshold`.
    """
    if fit_partition_metadata.role != CalibrationPartitionRole.CALIBRATION_FIT:
        raise CalibrationCausalityError("fit_partition_metadata.role must be CALIBRATION_FIT.")
    if select_partition_metadata.role != CalibrationPartitionRole.CALIBRATION_SELECT:
        raise CalibrationCausalityError(
            "select_partition_metadata.role must be CALIBRATION_SELECT."
        )
    if (
        select_partition_metadata.calibration_start_utc
        < fit_partition_metadata.label_availability_cutoff_utc
    ):
        raise CalibrationCausalityError(
            "CALIBRATION_SELECT start precedes CALIBRATION_FIT label availability cutoff."
        )
    if (
        fit_partition_metadata.partition_checksum_sha256
        == select_partition_metadata.partition_checksum_sha256
    ):
        raise CalibrationCausalityError(
            "CALIBRATION_SELECT must not reuse identical CALIBRATION_FIT observations."
        )
    if fit_partition_metadata.base_artifact_id != select_partition_metadata.base_artifact_id:
        raise CalibrationSchemaMismatchError(
            "CALIBRATION_FIT and CALIBRATION_SELECT reference different base artifacts."
        )

    methods = tuple(dict.fromkeys(candidate_methods))
    if ClassificationCalibrationMethod.IDENTITY not in methods:
        methods = (ClassificationCalibrationMethod.IDENTITY, *methods)

    fitted_by_method: dict[ClassificationCalibrationMethod, FittedClassificationCalibrator] = {}
    for meth in methods:
        fitted_by_method[meth] = fit_classification_calibrator(
            raw_probabilities=fit_raw_probabilities,
            true_labels=fit_true_labels,
            model_metadata=model_metadata,
            partition_metadata=fit_partition_metadata,
            method=meth,
            clip_eps=clip_eps,
            random_seed=random_seed,
        )

    identity_art = fitted_by_method[ClassificationCalibrationMethod.IDENTITY]
    sel_id = compute_calibration_sha256(
        {
            "fit": fit_partition_metadata.partition_checksum_sha256,
            "sel": select_partition_metadata.partition_checksum_sha256,
            "crit": selection_criterion.value,
            "methods": [m.value for m in methods],
        }
    )

    n_sel = len(select_raw_probabilities)
    if n_sel != len(select_true_labels):
        raise CalibrationValidationError(
            "select_raw_probabilities length must equal select_true_labels length."
        )
    sel_pos = sum(1 for y in select_true_labels if y == 1.0)
    sel_neg = n_sel - sel_pos

    if n_sel < min_select_samples or sel_pos == 0 or sel_neg == 0:
        reason = (
            f"CALIBRATION_SELECT unsupported (n={n_sel}, pos={sel_pos}, neg={sel_neg}); "
            "retaining IDENTITY baseline safely."
        )
        cands = tuple(
            CalibratorSelectionCandidateResult(
                method=m,
                fit_status=fitted_by_method[m].status,
                reason=fitted_by_method[m].reason,
            )
            for m in methods
        )
        return CalibratorSelectionResult(
            selection_id=f"calsel_{sel_id[:16]}",
            selection_criterion=selection_criterion,
            min_improvement_threshold=min_improvement_threshold,
            cal_fit_count=len(fit_raw_probabilities),
            cal_select_count=n_sel,
            winning_method=ClassificationCalibrationMethod.IDENTITY,
            identity_retained=True,
            selection_reason=reason,
            candidate_results=cands,
            selected_calibrator=identity_art,
            selection_checksum_sha256=sel_id,
        )

    # Evaluate Identity on CALIBRATION_SELECT
    id_metrics = compute_classification_calibration_metrics(
        select_raw_probabilities, select_true_labels, prob_clip_eps=metric_clip_eps
    )
    id_obj = (
        id_metrics.log_loss
        if selection_criterion == CalibrationSelectionCriterion.LOG_LOSS
        else id_metrics.brier_score
    )

    best_meth = ClassificationCalibrationMethod.IDENTITY
    best_obj = id_obj
    cand_results: list[CalibratorSelectionCandidateResult] = []

    for meth in methods:
        art = fitted_by_method[meth]
        if meth == ClassificationCalibrationMethod.IDENTITY:
            cand_results.append(
                CalibratorSelectionCandidateResult(
                    method=meth,
                    fit_status=art.status,
                    reason=art.reason,
                    selection_metrics=id_metrics,
                    objective_value=id_obj,
                    delta_vs_identity=0.0,
                )
            )
            continue
        if art.status != CalibrationAvailabilityStatus.AVAILABLE:
            cand_results.append(
                CalibratorSelectionCandidateResult(
                    method=meth,
                    fit_status=art.status,
                    reason=art.reason,
                )
            )
            continue
        if (
            reject_non_positive_platt_slope
            and art.sigmoid_params is not None
            and art.sigmoid_params.non_positive_slope_warning
        ):
            cand_results.append(
                CalibratorSelectionCandidateResult(
                    method=meth,
                    fit_status=art.status,
                    reason="Rejected Sigmoid Platt fit due to non-positive slope (rank inversion).",
                )
            )
            continue

        cal_probs: list[float] = []
        for p in select_raw_probabilities:
            cp, _, _ = apply_classification_calibration_step(art, p)
            assert cp is not None
            cal_probs.append(cp)

        m_eval = compute_classification_calibration_metrics(
            cal_probs, select_true_labels, prob_clip_eps=metric_clip_eps
        )
        obj = (
            m_eval.log_loss
            if selection_criterion == CalibrationSelectionCriterion.LOG_LOSS
            else m_eval.brier_score
        )
        delta = obj - id_obj
        cand_results.append(
            CalibratorSelectionCandidateResult(
                method=meth,
                fit_status=art.status,
                reason=art.reason,
                selection_metrics=m_eval,
                objective_value=obj,
                delta_vs_identity=delta,
            )
        )
        # Strictly improve over Identity by at least min_improvement_threshold
        if delta <= -abs(min_improvement_threshold) and obj < best_obj - 1e-12:
            best_obj = obj
            best_meth = meth

    winning_art = fitted_by_method[best_meth]
    identity_retained = best_meth == ClassificationCalibrationMethod.IDENTITY
    sel_reason = (
        f"Retained IDENTITY ({selection_criterion.value}={id_obj:.6f}); no fitted candidate "
        f"improved by >= {min_improvement_threshold:.6f} on CALIBRATION_SELECT."
        if identity_retained
        else f"Selected {best_meth.value} reducing {selection_criterion.value} from "
        f"{id_obj:.6f} to {best_obj:.6f} on CALIBRATION_SELECT."
    )
    return CalibratorSelectionResult(
        selection_id=f"calsel_{sel_id[:16]}",
        selection_criterion=selection_criterion,
        min_improvement_threshold=min_improvement_threshold,
        cal_fit_count=len(fit_raw_probabilities),
        cal_select_count=n_sel,
        winning_method=best_meth,
        identity_retained=identity_retained,
        selection_reason=sel_reason,
        candidate_results=tuple(cand_results),
        selected_calibrator=winning_art,
        selection_checksum_sha256=sel_id,
    )


def _validate_forward_filtered_regimes(
    samples: Sequence[AlignedTrainingSample],
    regime_results: Sequence[RegimeInferenceResult],
) -> tuple[str | None, list[tuple[int, CanonicalRegimeLabel]]]:
    if len(regime_results) != len(samples):
        raise CalibrationValidationError("regime_results length must match calibration samples.")
    art_ids: set[str] = set()
    usable: list[tuple[int, CanonicalRegimeLabel]] = []
    for idx, (s, rr) in enumerate(zip(samples, regime_results, strict=True)):
        if not rr.is_forward_filtered:
            raise CalibrationCausalityError(
                "Regime-conditional calibration forbids backward-smoothed regime inputs."
            )
        if rr.inference_timestamp_utc > s.target_observation.issue_timestamp_utc:
            raise CalibrationCausalityError(
                f"Regime timestamp ({rr.inference_timestamp_utc.isoformat()}) exceeds "
                f"sample issue time ({s.target_observation.issue_timestamp_utc.isoformat()})."
            )
        if (
            rr.available_at_utc is not None
            and rr.available_at_utc > s.target_observation.issue_timestamp_utc
        ):
            raise CalibrationCausalityError("Regime availability exceeds sample issue timestamp.")
        if (
            rr.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN)
            and rr.canonical_label is not None
        ):
            art_ids.add(rr.artifact_id)
            usable.append((idx, rr.canonical_label))
    if len(art_ids) > 1:
        raise CalibrationValidationError(
            f"Mixed regime model artifacts in calibration fit: {sorted(art_ids)}."
        )
    return next(iter(art_ids), None), usable


def fit_regime_conditioned_classification_calibrator(
    *,
    samples: Sequence[AlignedTrainingSample],
    raw_probabilities: Sequence[float],
    regime_results: Sequence[RegimeInferenceResult],
    model_metadata: FittedForecastModelMetadata,
    partition_metadata: CalibrationPartitionMetadata,
    method: ClassificationCalibrationMethod,
    min_regime_samples: int | None = None,
    min_regime_minority_class: int = 5,
    fallback_to_unconditional_allowed: bool = True,
    random_seed: int = DEFAULT_CALIBRATION_RANDOM_SEED,
) -> RegimeCalibratedClassifierArtifact:
    """Fit unconditional + causal forward-filtered regime-stratified classifier calibrators."""
    if len(samples) != len(raw_probabilities):
        raise CalibrationValidationError("samples length must equal raw_probabilities length.")
    y_vals: list[float] = []
    for i, s in enumerate(samples):
        val = s.target_observation.value
        if val is None or s.target_observation.status != TargetObservationStatus.VALID:
            raise CalibrationValidationError(
                f"Sample at index {i} lacks VALID numeric target value."
            )
        y_vals.append(float(val))
    uncond = fit_classification_calibrator(
        raw_probabilities=raw_probabilities,
        true_labels=y_vals,
        model_metadata=model_metadata,
        partition_metadata=partition_metadata,
        method=method,
        calibrator_role_label="UNCONDITIONAL",
        random_seed=random_seed,
    )
    reg_art_id, usable = _validate_forward_filtered_regimes(samples, regime_results)
    eff_min = (
        min_regime_samples
        if min_regime_samples is not None
        else (60 if method == ClassificationCalibrationMethod.ISOTONIC_PAV else 20)
    )

    by_lbl: dict[CanonicalRegimeLabel, list[int]] = {}
    for idx, lbl in usable:
        by_lbl.setdefault(lbl, []).append(idx)

    reg_cals: dict[str, FittedClassificationCalibrator] = {}
    reg_stats: dict[str, CalibrationAvailabilityStatus] = {}
    for lbl in sorted(by_lbl.keys(), key=lambda x: x.value):
        idxs = by_lbl[lbl]
        sub_samples = [samples[i] for i in idxs]
        sub_probs = [raw_probabilities[i] for i in idxs]
        sub_ys = [y_vals[i] for i in idxs]
        sub_part = build_calibration_partition_metadata(
            partition_id=f"{partition_metadata.partition_id}_{lbl.value.lower()}",
            role=partition_metadata.role,
            samples=sub_samples,
            model_metadata=model_metadata,
            dataset_target_spec=partition_metadata.target_spec,
        )
        cal_k = fit_classification_calibrator(
            raw_probabilities=sub_probs,
            true_labels=sub_ys,
            model_metadata=model_metadata,
            partition_metadata=sub_part,
            method=method,
            calibrator_role_label=lbl.value,
            min_samples=eff_min,
            min_minority_class=min_regime_minority_class,
            random_seed=random_seed,
        )
        reg_cals[lbl.value] = cal_k
        reg_stats[lbl.value] = cal_k.status

    chk = compute_calibration_sha256(
        {
            "schema": CALIBRATION_ARTIFACT_SCHEMA_VERSION,
            "uncond": uncond.artifact_checksum_sha256,
            "reg": {k: v.artifact_checksum_sha256 for k, v in reg_cals.items()},
        }
    )
    return RegimeCalibratedClassifierArtifact(
        schema_version=CALIBRATION_ARTIFACT_SCHEMA_VERSION,
        artifact_id=f"regcal_cls_{chk[:16]}",
        base_artifact_id=model_metadata.artifact_id,
        model_id=model_metadata.model_id,
        target_spec=partition_metadata.target_spec,
        unconditional_calibrator=uncond,
        regime_calibrators=reg_cals,
        regime_status_by_label=reg_stats,
        regime_model_artifact_id=reg_art_id,
        min_regime_samples_required=eff_min,
        min_minority_class_samples=min_regime_minority_class,
        fallback_to_unconditional_allowed=fallback_to_unconditional_allowed,
        artifact_checksum_sha256=chk,
    )


def fit_regime_conditioned_interval_calibrator(
    *,
    samples: Sequence[AlignedTrainingSample],
    raw_predictions: Sequence[float],
    regime_results: Sequence[RegimeInferenceResult],
    model_metadata: FittedForecastModelMetadata,
    partition_metadata: CalibrationPartitionMetadata,
    method: RegressionUncertaintyMethod,
    nominal_coverage: float = 0.90,
    local_scales: Sequence[float] | None = None,
    min_regime_samples: int = 20,
    fallback_to_unconditional_allowed: bool = True,
    random_seed: int = DEFAULT_CALIBRATION_RANDOM_SEED,
) -> RegimeIntervalCalibratorArtifact:
    """Fit unconditional + causal forward-filtered regime-stratified interval calibrators."""
    if len(samples) != len(raw_predictions):
        raise CalibrationValidationError("samples length must equal raw_predictions length.")
    y_vals: list[float] = []
    for i, s in enumerate(samples):
        val = s.target_observation.value
        if val is None or s.target_observation.status != TargetObservationStatus.VALID:
            raise CalibrationValidationError(
                f"Sample at index {i} lacks VALID numeric target value."
            )
        y_vals.append(float(val))
    uncond = fit_interval_calibrator(
        raw_predictions=raw_predictions,
        true_targets=y_vals,
        model_metadata=model_metadata,
        partition_metadata=partition_metadata,
        method=method,
        nominal_coverage=nominal_coverage,
        calibrator_role_label="UNCONDITIONAL",
        local_scales=local_scales,
        random_seed=random_seed,
    )
    reg_art_id, usable = _validate_forward_filtered_regimes(samples, regime_results)

    by_lbl: dict[CanonicalRegimeLabel, list[int]] = {}
    for idx, lbl in usable:
        by_lbl.setdefault(lbl, []).append(idx)

    reg_cals: dict[str, FittedIntervalCalibrator] = {}
    reg_stats: dict[str, CalibrationAvailabilityStatus] = {}
    for lbl in sorted(by_lbl.keys(), key=lambda x: x.value):
        idxs = by_lbl[lbl]
        sub_samples = [samples[i] for i in idxs]
        sub_preds = [raw_predictions[i] for i in idxs]
        sub_ys = [y_vals[i] for i in idxs]
        sub_scales = [local_scales[i] for i in idxs] if local_scales is not None else None
        sub_part = build_calibration_partition_metadata(
            partition_id=f"{partition_metadata.partition_id}_{lbl.value.lower()}",
            role=partition_metadata.role,
            samples=sub_samples,
            model_metadata=model_metadata,
            dataset_target_spec=partition_metadata.target_spec,
        )
        cal_k = fit_interval_calibrator(
            raw_predictions=sub_preds,
            true_targets=sub_ys,
            model_metadata=model_metadata,
            partition_metadata=sub_part,
            method=method,
            nominal_coverage=nominal_coverage,
            calibrator_role_label=lbl.value,
            local_scales=sub_scales,
            min_samples=min_regime_samples,
            random_seed=random_seed,
        )
        reg_cals[lbl.value] = cal_k
        reg_stats[lbl.value] = cal_k.status

    chk = compute_calibration_sha256(
        {
            "schema": CALIBRATION_ARTIFACT_SCHEMA_VERSION,
            "uncond": uncond.artifact_checksum_sha256,
            "reg": {k: v.artifact_checksum_sha256 for k, v in reg_cals.items()},
        }
    )
    return RegimeIntervalCalibratorArtifact(
        schema_version=CALIBRATION_ARTIFACT_SCHEMA_VERSION,
        artifact_id=f"regcal_int_{chk[:16]}",
        base_artifact_id=model_metadata.artifact_id,
        model_id=model_metadata.model_id,
        target_spec=partition_metadata.target_spec,
        nominal_coverage=nominal_coverage,
        unconditional_calibrator=uncond,
        regime_calibrators=reg_cals,
        regime_status_by_label=reg_stats,
        regime_model_artifact_id=reg_art_id,
        min_regime_samples_required=min_regime_samples,
        fallback_to_unconditional_allowed=fallback_to_unconditional_allowed,
        artifact_checksum_sha256=chk,
    )


def predict_calibrated_forecast_step(
    raw_output: ForecastOutput,
    *,
    classifier_calibrator: FittedClassificationCalibrator | None = None,
    regime_classifier_calibrator: RegimeCalibratedClassifierArtifact | None = None,
    interval_calibrator: FittedIntervalCalibrator | None = None,
    regime_interval_calibrator: RegimeIntervalCalibratorArtifact | None = None,
    regime_result: RegimeInferenceResult | None = None,
    local_scale: float | None = None,
    ensemble_peer_outputs: Sequence[ForecastOutput] = (),
) -> CalibratedForecastOutput:
    """Attach calibrated probability, interval & disagreement onto a `ForecastOutput`."""
    if regime_result is not None:
        if not regime_result.is_forward_filtered:
            raise CalibrationCausalityError(
                "Calibrated prediction forbids backward-smoothed regime inputs."
            )
        if regime_result.inference_timestamp_utc > raw_output.issue_timestamp_utc:
            raise CalibrationCausalityError(
                "Regime inference timestamp exceeds forecast issue_timestamp_utc."
            )
        if (
            regime_result.available_at_utc is not None
            and regime_result.available_at_utc > raw_output.issue_timestamp_utc
        ):
            raise CalibrationCausalityError("Regime availability exceeds forecast issue time.")

    eff_lbl = (
        regime_result.canonical_label
        if regime_result is not None
        else raw_output.regime_context_label
    )
    eff_st = (
        regime_result.status if regime_result is not None else raw_output.regime_inference_status
    )
    regime_fb = False
    reason: str | None = raw_output.reason

    disagreement: ModelDisagreementEstimate | None = None
    if raw_output.status == ForecastStatus.VALID and ensemble_peer_outputs:
        valid_peers = [p for p in ensemble_peer_outputs if p.status == ForecastStatus.VALID]
        if valid_peers:
            disagreement = compute_model_disagreement([raw_output, *valid_peers])

    if raw_output.status != ForecastStatus.VALID or raw_output.point_prediction is None:
        return CalibratedForecastOutput(
            raw_forecast=raw_output,
            calibration_status=CalibrationAvailabilityStatus.ABSTAINED_RAW_FORECAST,
            calibrated_probability=None,
            calibration_method=None,
            prediction_interval=None,
            model_disagreement=disagreement,
            effective_regime_label=eff_lbl,
            regime_inference_status=eff_st,
            regime_fallback_used=False,
            reason=reason or "Raw forecast abstained or blocked.",
            provenance=CalibrationProvenance(
                base_model_artifact_id=raw_output.artifact_id,
                regime_model_artifact_id=raw_output.provenance.regime_model_artifact_id,
                is_synthetic_source=raw_output.provenance.is_synthetic_source,
            ),
        )

    if raw_output.prediction_unit == TargetUnit.BINARY_CLASS:
        if interval_calibrator is not None or regime_interval_calibrator is not None:
            raise CalibrationSchemaMismatchError(
                "Cannot attach regression interval calibrator to BINARY_CLASS forecast."
            )
        chosen_cls: FittedClassificationCalibrator | None = classifier_calibrator
        if regime_classifier_calibrator is not None:
            if regime_classifier_calibrator.base_artifact_id != raw_output.artifact_id:
                raise CalibrationSchemaMismatchError(
                    "Regime classification calibrator base_artifact_id mismatches raw forecast."
                )
            reg_cals_map = regime_classifier_calibrator.regime_calibrators
            if eff_lbl is not None and eff_lbl.value in reg_cals_map:
                cand_cal = reg_cals_map[eff_lbl.value]
                if cand_cal.status == CalibrationAvailabilityStatus.AVAILABLE:
                    chosen_cls = cand_cal
                elif regime_classifier_calibrator.fallback_to_unconditional_allowed:
                    chosen_cls = regime_classifier_calibrator.unconditional_calibrator
                    regime_fb = True
                else:
                    chosen_cls = cand_cal
            elif regime_classifier_calibrator.fallback_to_unconditional_allowed:
                chosen_cls = regime_classifier_calibrator.unconditional_calibrator
                regime_fb = True
            else:
                chosen_cls = None

        if chosen_cls is None:
            return CalibratedForecastOutput(
                raw_forecast=raw_output,
                calibration_status=CalibrationAvailabilityStatus.IDENTITY_FALLBACK,
                calibrated_probability=None,
                calibration_method=None,
                model_disagreement=disagreement,
                effective_regime_label=eff_lbl,
                regime_inference_status=eff_st,
                regime_fallback_used=regime_fb,
                reason=(
                    "No classification calibrator supplied; calibrated_probability remains None."
                ),
                provenance=CalibrationProvenance(
                    base_model_artifact_id=raw_output.artifact_id,
                    regime_model_artifact_id=raw_output.provenance.regime_model_artifact_id,
                    regime_fallback_used=regime_fb,
                    is_synthetic_source=raw_output.provenance.is_synthetic_source,
                ),
            )

        if chosen_cls.base_artifact_id != raw_output.artifact_id:
            raise CalibrationSchemaMismatchError(
                "Classification calibrator base_artifact_id mismatches raw forecast artifact_id."
            )
        cal_p, cal_st, cal_rsn = apply_classification_calibration_step(
            chosen_cls, raw_output.point_prediction
        )
        return CalibratedForecastOutput(
            raw_forecast=raw_output,
            calibration_status=cal_st,
            calibrated_probability=cal_p,
            calibration_method=chosen_cls.method,
            model_disagreement=disagreement,
            effective_regime_label=eff_lbl,
            regime_inference_status=eff_st,
            regime_fallback_used=regime_fb,
            reason=cal_rsn,
            provenance=CalibrationProvenance(
                base_model_artifact_id=raw_output.artifact_id,
                classifier_calibrator_artifact_id=chosen_cls.artifact_id,
                classifier_method=chosen_cls.method,
                calibration_start_utc=chosen_cls.partition_metadata.calibration_start_utc,
                calibration_end_utc=chosen_cls.partition_metadata.calibration_end_utc,
                calibration_sample_count=chosen_cls.partition_metadata.sample_count,
                regime_model_artifact_id=(
                    regime_result.artifact_id
                    if regime_result is not None
                    else raw_output.provenance.regime_model_artifact_id
                ),
                regime_fallback_used=regime_fb,
                is_synthetic_source=chosen_cls.partition_metadata.is_synthetic_source,
            ),
        )

    # Continuous regression / volatility forecast
    if classifier_calibrator is not None or regime_classifier_calibrator is not None:
        raise CalibrationSchemaMismatchError(
            "Cannot attach classification calibrator to continuous regression forecast."
        )

    chosen_int: FittedIntervalCalibrator | None = interval_calibrator
    if regime_interval_calibrator is not None:
        if regime_interval_calibrator.base_artifact_id != raw_output.artifact_id:
            raise CalibrationSchemaMismatchError(
                "Regime interval calibrator base_artifact_id mismatches raw forecast."
            )
        if eff_lbl is not None and eff_lbl.value in regime_interval_calibrator.regime_calibrators:
            cand_int = regime_interval_calibrator.regime_calibrators[eff_lbl.value]
            if cand_int.status == CalibrationAvailabilityStatus.AVAILABLE:
                chosen_int = cand_int
            elif regime_interval_calibrator.fallback_to_unconditional_allowed:
                chosen_int = regime_interval_calibrator.unconditional_calibrator
                regime_fb = True
            else:
                chosen_int = cand_int
        elif regime_interval_calibrator.fallback_to_unconditional_allowed:
            chosen_int = regime_interval_calibrator.unconditional_calibrator
            regime_fb = True
        else:
            chosen_int = None

    if chosen_int is None:
        return CalibratedForecastOutput(
            raw_forecast=raw_output,
            calibration_status=CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA,
            prediction_interval=None,
            model_disagreement=disagreement,
            effective_regime_label=eff_lbl,
            regime_inference_status=eff_st,
            regime_fallback_used=regime_fb,
            reason="No interval calibrator available.",
            provenance=CalibrationProvenance(
                base_model_artifact_id=raw_output.artifact_id,
                regime_model_artifact_id=raw_output.provenance.regime_model_artifact_id,
                regime_fallback_used=regime_fb,
                is_synthetic_source=raw_output.provenance.is_synthetic_source,
            ),
        )

    iv_out, iv_st, iv_rsn = apply_interval_calibration_step(
        chosen_int, raw_output, local_scale=local_scale
    )
    return CalibratedForecastOutput(
        raw_forecast=raw_output,
        calibration_status=iv_st,
        prediction_interval=iv_out,
        model_disagreement=disagreement,
        effective_regime_label=eff_lbl,
        regime_inference_status=eff_st,
        regime_fallback_used=regime_fb,
        reason=iv_rsn,
        provenance=CalibrationProvenance(
            base_model_artifact_id=raw_output.artifact_id,
            interval_calibrator_artifact_id=chosen_int.artifact_id,
            interval_method=chosen_int.method,
            calibration_start_utc=chosen_int.partition_metadata.calibration_start_utc,
            calibration_end_utc=chosen_int.partition_metadata.calibration_end_utc,
            calibration_sample_count=chosen_int.partition_metadata.sample_count,
            regime_model_artifact_id=(
                regime_result.artifact_id
                if regime_result is not None
                else raw_output.provenance.regime_model_artifact_id
            ),
            regime_fallback_used=regime_fb,
            is_synthetic_source=chosen_int.partition_metadata.is_synthetic_source,
        ),
    )


def predict_calibrated_forecast_series(
    artifact: FittedForecastArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    classifier_calibrator: FittedClassificationCalibrator | None = None,
    regime_classifier_calibrator: RegimeCalibratedClassifierArtifact | None = None,
    interval_calibrator: FittedIntervalCalibrator | None = None,
    regime_interval_calibrator: RegimeIntervalCalibratorArtifact | None = None,
    regime_results: Sequence[RegimeInferenceResult] | None = None,
    local_scales: Sequence[float] | None = None,
    ensemble_peer_artifacts: Sequence[FittedForecastArtifact] = (),
    ewma_burn_in_vectors: Sequence[FeatureVector] = (),
    enforce_causal_training_boundary: bool = True,
) -> CalibratedForecastSeries:
    """Wrap raw Phase 11.4/11.5 batch inference cleanly with calibration & uncertainty."""
    if regime_results is not None:
        for rr in regime_results:
            if not rr.is_forward_filtered:
                raise CalibrationCausalityError(
                    "Calibrated prediction forbids backward-smoothed regime inputs."
                )
    raw_series = predict_forecast_series(
        artifact,
        feature_vectors,
        regime_results=regime_results,
        ewma_burn_in_vectors=ewma_burn_in_vectors,
        enforce_causal_training_boundary=enforce_causal_training_boundary,
    )
    if local_scales is not None and len(local_scales) != len(raw_series.outputs):
        raise CalibrationValidationError("local_scales length must match feature_vectors length.")

    peer_series = [
        predict_forecast_series(
            peer,
            feature_vectors,
            regime_results=regime_results,
            ewma_burn_in_vectors=ewma_burn_in_vectors,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
        for peer in ensemble_peer_artifacts
    ]

    out_items: list[CalibratedForecastOutput] = []
    for i, raw_out in enumerate(raw_series.outputs):
        peers_i = [ps.outputs[i] for ps in peer_series]
        out_items.append(
            predict_calibrated_forecast_step(
                raw_out,
                classifier_calibrator=classifier_calibrator,
                regime_classifier_calibrator=regime_classifier_calibrator,
                interval_calibrator=interval_calibrator,
                regime_interval_calibrator=regime_interval_calibrator,
                regime_result=regime_results[i] if regime_results is not None else None,
                local_scale=local_scales[i] if local_scales is not None else None,
                ensemble_peer_outputs=peers_i,
            )
        )

    valid_raw = sum(1 for o in out_items if o.raw_forecast.status == ForecastStatus.VALID)
    cal_cnt = sum(1 for o in out_items if o.calibrated_probability is not None)
    iv_cnt = sum(1 for o in out_items if o.prediction_interval is not None)
    chk = compute_calibration_sha256(
        {
            "base": artifact.metadata.artifact_id,
            "outs": [
                {
                    "ts": o.raw_forecast.issue_timestamp_utc.isoformat(),
                    "cp": repr(o.calibrated_probability),
                    "iv": (
                        [
                            repr(o.prediction_interval.lower_bound),
                            repr(o.prediction_interval.upper_bound),
                        ]
                        if o.prediction_interval is not None
                        else None
                    ),
                }
                for o in out_items
            ],
        }
    )
    return CalibratedForecastSeries(
        canonical_instrument_id=artifact.metadata.canonical_instrument_id,
        target_id=artifact.metadata.target_id,
        model_id=artifact.metadata.model_id,
        base_artifact_id=artifact.metadata.artifact_id,
        outputs=tuple(out_items),
        valid_raw_count=valid_raw,
        calibrated_count=cal_cnt,
        interval_count=iv_cnt,
        series_checksum_sha256=chk,
    )


def run_calibrated_walk_forward_evaluation(
    dataset: ForecastDataset,
    *,
    evaluation_id: str,
    walk_forward_config: WalkForwardConfig,
    model_config: ForecastModelConfig,
    search_grid: HyperparameterSearchGrid | None = None,
    candidate_classifier_methods: Sequence[ClassificationCalibrationMethod] = (
        ClassificationCalibrationMethod.IDENTITY,
        ClassificationCalibrationMethod.SIGMOID_PLATT,
        ClassificationCalibrationMethod.ISOTONIC_PAV,
    ),
    interval_method: RegressionUncertaintyMethod = (
        RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC
    ),
    nominal_coverage: float = 0.90,
    local_scale_feature_id: str | None = None,
    train_fit_fraction_within_fold: float = 0.62,
    cal_fit_fraction_within_fold: float = 0.23,
    in_fold_hmm_config: HMMRegimeConfig | None = None,
    regime_feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    use_regime_conditional_calibration: bool = False,
    min_regime_samples: int = 20,
    is_synthetic_data: bool = True,
) -> CalibratedWalkForwardReport:
    """Execute end-to-end purged walk-forward training, chronological calibration & OOS scoring."""
    if model_config.target_spec != dataset.target_spec:
        raise CalibrationSchemaMismatchError("model_config.target_spec mismatches dataset.")

    eligible: list[AlignedTrainingSample] = []
    by_id: dict[str, AlignedTrainingSample] = {}
    t_obs: list[TemporalObservation] = []
    detected_synth = False

    for s in dataset.samples:
        tgt = s.target_observation
        for fid in dataset.feature_ids:
            if s.feature_vector.get(fid).provenance.is_synthetic_source:
                detected_synth = True
        if tgt.provenance.is_synthetic_source:
            detected_synth = True
        if s.regime_result is not None and s.regime_result.provenance.is_synthetic_source:
            detected_synth = True
        if tgt.status != TargetObservationStatus.VALID or tgt.label_available_at_utc is None:
            continue
        if not all(
            s.feature_vector.get(fid).status == FeatureObservationStatus.VALID
            for fid in dataset.feature_ids
        ):
            continue
        eligible.append(s)
        by_id[s.sample_id] = s
        t_obs.append(
            TemporalObservation(
                sample_id=s.sample_id,
                observation_timestamp_utc=tgt.observation_timestamp_utc,
                signal_timestamp_utc=tgt.issue_timestamp_utc,
                decision_timestamp_utc=tgt.issue_timestamp_utc,
                label_available_at_utc=tgt.label_available_at_utc,
                information_interval=InformationInterval(
                    start_utc=tgt.observation_timestamp_utc,
                    end_utc=tgt.label_available_at_utc,
                ),
            )
        )

    if is_synthetic_data is False and detected_synth:
        raise CalibrationValidationError(
            "Dataset provenance reports synthetic sources; cannot set is_synthetic_data=False."
        )
    eff_synth = detected_synth or is_synthetic_data

    schedule = generate_walk_forward_folds(observations=t_obs, config=walk_forward_config)
    is_binary = dataset.target_spec.unit == TargetUnit.BINARY_CLASS

    fold_results: list[CalibratedWalkForwardFoldResult] = []
    pooled_raw_probs: list[float] = []
    pooled_cal_probs: list[float] = []
    pooled_cls_ys: list[float] = []
    pooled_intervals: list[PredictionIntervalOutput] = []
    pooled_reg_tgts: list[TargetObservation] = []
    pooled_regimes: list[RegimeInferenceResult] = []
    seen_test_ts: set[datetime] = set()

    for fold in schedule.folds:
        fold_dev: list[AlignedTrainingSample] = []
        for sid in fold.train_sample_ids:
            cand_s = by_id[sid]
            lbl_ts = cand_s.target_observation.label_available_at_utc
            if lbl_ts is not None and lbl_ts <= fold.boundary.train_end_utc:
                fold_dev.append(cand_s)
        test_samples = [by_id[sid] for sid in fold.test_sample_ids]
        n_dev = len(fold_dev)
        if n_dev < 30 or not test_samples:
            continue
        fold_te_ts = {s.target_observation.issue_timestamp_utc for s in test_samples}
        if seen_test_ts & fold_te_ts:
            raise CalibrationValidationError(
                f"Overlapping outer test folds detected in fold '{fold.boundary.fold_id}'."
            )
        seen_test_ts.update(fold_te_ts)

        # Inside outer fold D_train, partition chronologically into:
        # T_fit (model training & inner tuning) -> Cal_fit -> Cal_select (binary)
        idx_fit_end = max(
            model_config.min_training_samples,
            math.floor(n_dev * train_fit_fraction_within_fold),
        )
        if is_binary:
            idx_cal_fit_end = max(
                idx_fit_end + 4,
                math.floor(n_dev * (train_fit_fraction_within_fold + cal_fit_fraction_within_fold)),
            )
        else:
            idx_cal_fit_end = n_dev
        if idx_fit_end >= n_dev - 4:
            continue

        t_fit_cutoff = fold_dev[idx_fit_end - 1].target_observation.issue_timestamp_utc
        # Double-enforce label availability before calibration partition begins
        t_fit_samples = [
            s
            for s in fold_dev[:idx_fit_end]
            if (
                s.target_observation.label_available_at_utc is not None
                and s.target_observation.label_available_at_utc <= t_fit_cutoff
            )
        ]
        if len(t_fit_samples) < model_config.min_training_samples:
            continue

        if is_binary and idx_cal_fit_end < n_dev:
            cf_cutoff = fold_dev[idx_cal_fit_end - 1].target_observation.issue_timestamp_utc
            cal_fit_samples = [
                s
                for s in fold_dev[idx_fit_end:idx_cal_fit_end]
                if s.target_observation.label_available_at_utc is not None
                and s.target_observation.label_available_at_utc <= cf_cutoff
                and s.target_observation.observation_timestamp_utc > t_fit_cutoff
                and s.target_observation.issue_timestamp_utc > t_fit_cutoff
            ]
            cal_sel_samples = [
                s
                for s in fold_dev[idx_cal_fit_end:]
                if s.target_observation.label_available_at_utc is not None
                and s.target_observation.label_available_at_utc <= fold.boundary.train_end_utc
                and s.target_observation.observation_timestamp_utc > cf_cutoff
                and s.target_observation.issue_timestamp_utc > cf_cutoff
            ]
        else:
            cal_fit_samples = [
                s
                for s in fold_dev[idx_fit_end:]
                if s.target_observation.label_available_at_utc is not None
                and s.target_observation.label_available_at_utc <= fold.boundary.train_end_utc
                and s.target_observation.observation_timestamp_utc > t_fit_cutoff
                and s.target_observation.issue_timestamp_utc > t_fit_cutoff
            ]
            cal_sel_samples = []

        if not cal_fit_samples:
            continue

        # In-fold causal HMM fit strictly on T_fit_samples (never cal/test)
        t_fit_fvs = [s.feature_vector for s in t_fit_samples]
        cf_fvs = [s.feature_vector for s in cal_fit_samples]
        cs_fvs = [s.feature_vector for s in cal_sel_samples]
        te_fvs = [s.feature_vector for s in test_samples]

        hmm_cf_regs: list[RegimeInferenceResult] | None = None
        hmm_cs_regs: list[RegimeInferenceResult] | None = None
        hmm_te_regs: list[RegimeInferenceResult] | None = None
        if (
            in_fold_hmm_config is not None
            and len(t_fit_fvs) >= in_fold_hmm_config.min_samples_required
        ):
            hmm_art = fit_hmm_regime_model(
                t_fit_fvs,
                feature_ids=regime_feature_ids,
                config=in_fold_hmm_config,
                training_start_utc=t_fit_fvs[0].prediction_timestamp_utc,
                training_end_utc=t_fit_cutoff,
            )
            tr_reg_ser = infer_hmm_series(
                hmm_art, t_fit_fvs, enforce_causal_training_boundary=False
            )
            t_fit_samples = [
                s.model_copy(update={"regime_result": tr_reg_ser.results[i]})
                for i, s in enumerate(t_fit_samples)
            ]
            cf_start_ts = cf_fvs[0].prediction_timestamp_utc
            post_tr_fvs = [
                s.feature_vector
                for s in eligible
                if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < cf_start_ts
            ]
            cf_reg_ser = infer_hmm_series(
                hmm_art, cf_fvs, burn_in_vectors=post_tr_fvs, enforce_causal_training_boundary=True
            )
            hmm_cf_regs = list(cf_reg_ser.results)

            if cs_fvs:
                cs_start_ts = cs_fvs[0].prediction_timestamp_utc
                post_cs_fvs = [
                    s.feature_vector
                    for s in eligible
                    if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < cs_start_ts
                ]
                cs_reg_ser = infer_hmm_series(
                    hmm_art,
                    cs_fvs,
                    burn_in_vectors=post_cs_fvs,
                    enforce_causal_training_boundary=True,
                )
                hmm_cs_regs = list(cs_reg_ser.results)

            te_start_ts = te_fvs[0].prediction_timestamp_utc
            post_cf_fvs = [
                s.feature_vector
                for s in eligible
                if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < te_start_ts
            ]
            te_reg_ser = infer_hmm_series(
                hmm_art, te_fvs, burn_in_vectors=post_cf_fvs, enforce_causal_training_boundary=True
            )
            hmm_te_regs = list(te_reg_ser.results)
        elif use_regime_conditional_calibration or all(
            s.regime_result is not None for s in test_samples
        ):

            def _checked_pre_regs(
                sub_samples: Sequence[AlignedTrainingSample],
                cutoff: datetime,
            ) -> list[RegimeInferenceResult]:
                out_r: list[RegimeInferenceResult] = []
                for s in sub_samples:
                    rr = s.regime_result
                    assert rr is not None
                    if not rr.is_forward_filtered:
                        raise CalibrationCausalityError(
                            "Precomputed regime input must be forward-filtered."
                        )
                    if (
                        rr.provenance.training_end_utc is not None
                        and rr.provenance.training_end_utc > cutoff
                    ):
                        raise CalibrationCausalityError(
                            "Precomputed regime training_end_utc exceeds fold cutoff."
                        )
                    out_r.append(rr)
                return out_r

            if all(s.regime_result is not None for s in test_samples):
                hmm_te_regs = _checked_pre_regs(test_samples, t_fit_cutoff)
            if all(s.regime_result is not None for s in cal_fit_samples):
                hmm_cf_regs = _checked_pre_regs(cal_fit_samples, t_fit_cutoff)
            if cs_fvs and all(s.regime_result is not None for s in cal_sel_samples):
                hmm_cs_regs = _checked_pre_regs(cal_sel_samples, t_fit_cutoff)

        chosen_cfg = model_config
        if search_grid is not None:
            sel_res = select_hyperparameters_within_training_fold(
                t_fit_samples,
                fold_index=fold.boundary.fold_index,
                train_start_utc=t_fit_samples[0].target_observation.issue_timestamp_utc,
                train_cutoff_utc=t_fit_cutoff,
                grid=search_grid,
                embargo=walk_forward_config.embargo,
                pre_eval_purge_gap_seconds=walk_forward_config.pre_eval_purge_gap_seconds,
            )
            chosen_cfg = sel_res.selected_config
        elif chosen_cfg.min_training_samples > len(t_fit_samples):
            chosen_cfg = chosen_cfg.model_copy(update={"min_training_samples": len(t_fit_samples)})

        base_art = fit_forecast_model(
            t_fit_samples, config=chosen_cfg, training_cutoff_utc=t_fit_cutoff
        )

        cf_first_ts = cf_fvs[0].prediction_timestamp_utc
        ewma_burn_cf = [
            s.feature_vector
            for s in eligible
            if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < cf_first_ts
        ]
        te_first_ts = te_fvs[0].prediction_timestamp_utc
        ewma_burn = [
            s.feature_vector
            for s in eligible
            if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < te_first_ts
        ]
        cf_ser = predict_forecast_series(
            base_art,
            cf_fvs,
            regime_results=hmm_cf_regs,
            ewma_burn_in_vectors=ewma_burn_cf,
            enforce_causal_training_boundary=True,
        )
        cf_valid_idx = [
            i
            for i, o in enumerate(cf_ser.outputs)
            if o.status == ForecastStatus.VALID and o.point_prediction is not None
        ]
        if not cf_valid_idx:
            raise CalibrationValidationError(
                f"Zero VALID calibration-fit outputs in fold '{fold.boundary.fold_id}'."
            )
        cf_samples_v = [cal_fit_samples[i] for i in cf_valid_idx]
        cf_regs_v = [hmm_cf_regs[i] for i in cf_valid_idx] if hmm_cf_regs is not None else None
        cf_preds = [
            float(cf_ser.outputs[i].point_prediction)  # type: ignore[arg-type]
            for i in cf_valid_idx
        ]
        cf_ys = [
            float(val)
            for i in cf_valid_idx
            if (val := cal_fit_samples[i].target_observation.value) is not None
        ]
        cf_meta = build_calibration_partition_metadata(
            partition_id=f"{evaluation_id}_f{fold.boundary.fold_index}_cal_fit",
            role=CalibrationPartitionRole.CALIBRATION_FIT,
            samples=cf_samples_v,
            model_metadata=base_art.metadata,
            dataset_target_spec=dataset.target_spec,
        )

        cls_cal: FittedClassificationCalibrator | None = None
        reg_cls_cal: RegimeCalibratedClassifierArtifact | None = None
        int_cal: FittedIntervalCalibrator | None = None
        reg_int_cal: RegimeIntervalCalibratorArtifact | None = None

        if is_binary:
            if cs_fvs and len(cal_sel_samples) >= 12:
                cs_first_ts = cs_fvs[0].prediction_timestamp_utc
                ewma_burn_cs = [
                    s.feature_vector
                    for s in eligible
                    if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < cs_first_ts
                ]
                cs_ser = predict_forecast_series(
                    base_art,
                    cs_fvs,
                    regime_results=hmm_cs_regs,
                    ewma_burn_in_vectors=ewma_burn_cs,
                    enforce_causal_training_boundary=True,
                )
                cs_valid_idx = [
                    i
                    for i, o in enumerate(cs_ser.outputs)
                    if o.status == ForecastStatus.VALID and o.point_prediction is not None
                ]
                if not cs_valid_idx:
                    raise CalibrationValidationError(
                        f"Zero VALID calibration-select outputs in fold '{fold.boundary.fold_id}'."
                    )
                cs_samples_v = [cal_sel_samples[i] for i in cs_valid_idx]
                cs_preds = [
                    float(cs_ser.outputs[i].point_prediction)  # type: ignore[arg-type]
                    for i in cs_valid_idx
                ]
                cs_ys = [
                    float(val)
                    for i in cs_valid_idx
                    if (val := cal_sel_samples[i].target_observation.value) is not None
                ]
                cs_meta = build_calibration_partition_metadata(
                    partition_id=f"{evaluation_id}_f{fold.boundary.fold_index}_cal_sel",
                    role=CalibrationPartitionRole.CALIBRATION_SELECT,
                    samples=cs_samples_v,
                    model_metadata=base_art.metadata,
                    dataset_target_spec=dataset.target_spec,
                )
                sel_cal = select_classification_calibrator(
                    fit_raw_probabilities=cf_preds,
                    fit_true_labels=cf_ys,
                    fit_partition_metadata=cf_meta,
                    select_raw_probabilities=cs_preds,
                    select_true_labels=cs_ys,
                    select_partition_metadata=cs_meta,
                    model_metadata=base_art.metadata,
                    candidate_methods=candidate_classifier_methods,
                )
                cls_cal = sel_cal.selected_calibrator
            else:
                # Directly fit first non-identity or Identity without peeking outer test
                fallback_m = (
                    ClassificationCalibrationMethod.SIGMOID_PLATT
                    if ClassificationCalibrationMethod.SIGMOID_PLATT in candidate_classifier_methods
                    else ClassificationCalibrationMethod.IDENTITY
                )
                cls_cal = fit_classification_calibrator(
                    raw_probabilities=cf_preds,
                    true_labels=cf_ys,
                    model_metadata=base_art.metadata,
                    partition_metadata=cf_meta,
                    method=fallback_m,
                )
                if (
                    cls_cal.method == ClassificationCalibrationMethod.SIGMOID_PLATT
                    and cls_cal.sigmoid_params is not None
                    and cls_cal.sigmoid_params.non_positive_slope_warning
                    and ClassificationCalibrationMethod.IDENTITY in candidate_classifier_methods
                ):
                    cls_cal = fit_classification_calibrator(
                        raw_probabilities=cf_preds,
                        true_labels=cf_ys,
                        model_metadata=base_art.metadata,
                        partition_metadata=cf_meta,
                        method=ClassificationCalibrationMethod.IDENTITY,
                    )
            if use_regime_conditional_calibration and cf_regs_v is not None:
                reg_cls_cal = fit_regime_conditioned_classification_calibrator(
                    samples=cf_samples_v,
                    raw_probabilities=cf_preds,
                    regime_results=cf_regs_v,
                    model_metadata=base_art.metadata,
                    partition_metadata=cf_meta,
                    method=cls_cal.method,
                    min_regime_samples=min_regime_samples,
                )
        else:
            if (
                local_scale_feature_id is not None
                and interval_method == RegressionUncertaintyMethod.SPLIT_CONFORMAL_LOCALLY_WEIGHTED
            ):
                cf_scales_list: list[float] = []
                for s in cf_samples_v:
                    fval = s.feature_vector.get(local_scale_feature_id).value
                    if fval is None:
                        raise CalibrationValidationError(
                            f"Missing numeric local_scale feature '{local_scale_feature_id}'."
                        )
                    cf_scales_list.append(float(fval))
                cf_scales: list[float] | None = cf_scales_list
            else:
                cf_scales = None
            int_cal = fit_interval_calibrator(
                raw_predictions=cf_preds,
                true_targets=cf_ys,
                model_metadata=base_art.metadata,
                partition_metadata=cf_meta,
                method=interval_method,
                nominal_coverage=nominal_coverage,
                local_scales=cf_scales,
            )
            if use_regime_conditional_calibration and cf_regs_v is not None:
                reg_int_cal = fit_regime_conditioned_interval_calibrator(
                    samples=cf_samples_v,
                    raw_predictions=cf_preds,
                    regime_results=cf_regs_v,
                    model_metadata=base_art.metadata,
                    partition_metadata=cf_meta,
                    method=interval_method,
                    nominal_coverage=nominal_coverage,
                    local_scales=cf_scales,
                    min_regime_samples=min_regime_samples,
                )

        if (
            local_scale_feature_id is not None
            and interval_method == RegressionUncertaintyMethod.SPLIT_CONFORMAL_LOCALLY_WEIGHTED
        ):
            te_scales_list: list[float] = []
            for s in test_samples:
                fval = s.feature_vector.get(local_scale_feature_id).value
                if fval is None:
                    raise CalibrationValidationError(
                        f"Missing numeric local_scale feature '{local_scale_feature_id}'."
                    )
                te_scales_list.append(float(fval))
            te_scales: list[float] | None = te_scales_list
        else:
            te_scales = None
        cal_te_ser = predict_calibrated_forecast_series(
            base_art,
            te_fvs,
            classifier_calibrator=cls_cal,
            regime_classifier_calibrator=reg_cls_cal,
            interval_calibrator=int_cal,
            regime_interval_calibrator=reg_int_cal,
            regime_results=hmm_te_regs,
            local_scales=te_scales,
            ewma_burn_in_vectors=ewma_burn,
            enforce_causal_training_boundary=True,
        )

        if is_binary:
            for out, samp in zip(cal_te_ser.outputs, test_samples, strict=True):
                if (
                    out.raw_forecast.status == ForecastStatus.VALID
                    and out.raw_forecast.point_prediction is not None
                    and out.calibrated_probability is not None
                    and samp.target_observation.value is not None
                ):
                    pooled_raw_probs.append(out.raw_forecast.point_prediction)
                    pooled_cal_probs.append(out.calibrated_probability)
                    pooled_cls_ys.append(float(samp.target_observation.value))
        else:
            for idx_o, (out, samp) in enumerate(zip(cal_te_ser.outputs, test_samples, strict=True)):
                if out.prediction_interval is not None:
                    pooled_intervals.append(out.prediction_interval)
                    pooled_reg_tgts.append(samp.target_observation)
                    if hmm_te_regs is not None:
                        pooled_regimes.append(hmm_te_regs[idx_o])
                    elif samp.regime_result is not None:
                        pooled_regimes.append(samp.regime_result)

        fold_results.append(
            CalibratedWalkForwardFoldResult(
                fold_index=fold.boundary.fold_index,
                train_fit_count=len(t_fit_samples),
                calibration_fit_count=len(cal_fit_samples),
                calibration_select_count=len(cal_sel_samples),
                outer_test_count=len(test_samples),
                base_artifact_id=base_art.metadata.artifact_id,
                classifier_method_selected=cls_cal.method if cls_cal is not None else None,
                classifier_calibration_status=cls_cal.status if cls_cal is not None else None,
                interval_method=int_cal.method if int_cal is not None else None,
                interval_calibration_status=int_cal.status if int_cal is not None else None,
                calibrated_series=cal_te_ser,
            )
        )

    cls_comp: RawVsCalibratedComparison | None = None
    if is_binary and pooled_raw_probs:
        cls_comp = compare_raw_vs_calibrated(
            partition_role=CalibrationPartitionRole.FINAL_EVALUATION,
            raw_probabilities=pooled_raw_probs,
            calibrated_probabilities=pooled_cal_probs,
            true_labels=pooled_cls_ys,
        )

    unc_eval: UncertaintyEvaluationSummary | None = None
    if not is_binary and pooled_intervals:
        unc_eval = evaluate_uncertainty_intervals(
            pooled_intervals,
            pooled_reg_tgts,
            regime_results=pooled_regimes if pooled_regimes else None,
            min_marginal_samples=max(8, min(20, len(pooled_intervals))),
            min_subgroup_samples=max(8, min(12, min_regime_samples)),
        )

    rep_chk = compute_calibration_sha256(
        {
            "eval_id": evaluation_id,
            "model_id": model_config.model_id,
            "folds": [f.fold_index for f in fold_results],
            "arts": [f.base_artifact_id for f in fold_results],
        }
    )
    return CalibratedWalkForwardReport(
        evaluation_id=evaluation_id,
        canonical_instrument_id=dataset.canonical_instrument_id,
        target_id=dataset.target_spec.target_id,
        target_version=dataset.target_spec.version,
        model_id=model_config.model_id,
        fold_results=tuple(fold_results),
        classification_comparison=cls_comp,
        uncertainty_evaluation=unc_eval,
        holdout_touched=False,
        is_synthetic_data=eff_synth,
        report_checksum_sha256=rep_chk,
    )

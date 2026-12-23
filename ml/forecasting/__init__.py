"""Forecasting models, benchmarks, evaluation & pipelines for OptionsLab Phases 11.4-11.5."""

from __future__ import annotations

from ml.forecasting.advanced_models import (
    MAX_EXACT_KRR_SAMPLES,
    MAX_TREE_ESTIMATORS,
    DecisionTreeNodeRecord,
    DecisionTreeRecord,
    FeatureImportanceEntry,
    FeatureImportanceReport,
    KernelRidgePayload,
    ModelTimingSummary,
    TreeEnsemblePayload,
)
from ml.forecasting.advanced_pipeline import (
    AdvancedComparisonReport,
    run_advanced_model_benchmark_comparison,
)
from ml.forecasting.baselines import (
    extract_valid_training_arrays,
    fit_naive_baseline,
    predict_naive_series,
    predict_naive_step,
    validate_inference_compatibility,
)
from ml.forecasting.enums import (
    FeatureImportanceMethod,
    ForecastEvaluationStatus,
    ForecastModelFamily,
    ForecastSeriesStatus,
    ForecastStatus,
    HyperparameterMetric,
    RegimeConditioningMode,
)
from ml.forecasting.evaluation import evaluate_forecast_outputs, evaluate_forecast_series
from ml.forecasting.exceptions import (
    ForecastCausalityError,
    ForecastError,
    ForecastEvaluationError,
    ForecastFitError,
    ForecastInferenceError,
    ForecastSchemaMismatchError,
    ForecastValidationError,
)
from ml.forecasting.feature_importance import (
    compute_permutation_feature_importance,
    compute_training_impurity_importance,
)
from ml.forecasting.hyperparameters import (
    MAX_HYPERPARAMETER_CANDIDATES,
    FoldModelSelectionResult,
    HyperparameterSearchGrid,
    HyperparameterTrialSummary,
    build_candidate_complexity_score,
    default_bounded_search_grid,
    to_parameter_candidate_spec,
)
from ml.forecasting.kernel_models import (
    fit_kernel_ridge,
    predict_kernel_ridge_series,
    predict_kernel_ridge_step,
)
from ml.forecasting.linear import fit_linear_baseline, predict_linear_series, predict_linear_step
from ml.forecasting.model_selection import (
    extract_selection_metric_value,
    select_hyperparameters_within_training_fold,
)
from ml.forecasting.models import (
    MAX_FORECAST_FEATURES,
    MAX_FORECAST_SAMPLES,
    AlignedTrainingSample,
    BenchmarkComparisonResult,
    FittedForecastArtifact,
    FittedForecastModelMetadata,
    FoldForecastEvaluation,
    ForecastDataset,
    ForecastMetricsSummary,
    ForecastModelConfig,
    ForecastOutput,
    ForecastProvenance,
    ForecastSeries,
    RegimeStratifiedMetrics,
)
from ml.forecasting.pipeline import (
    assemble_aligned_forecast_dataset,
    fit_forecast_model,
    predict_forecast_series,
    run_purged_walk_forward_forecast_comparison,
)
from ml.forecasting.provenance import (
    compute_forecast_dataset_fingerprint,
    compute_forecast_sha256,
)
from ml.forecasting.tree_models import (
    fit_tree_ensemble,
    predict_tree_ensemble_series,
    predict_tree_ensemble_step,
)
from ml.forecasting.volatility import (
    EWMAVolatilityState,
    fit_volatility_baseline,
    initial_ewma_volatility_state,
    predict_volatility_series,
    predict_volatility_step,
)

__all__ = [
    "MAX_EXACT_KRR_SAMPLES",
    "MAX_FORECAST_FEATURES",
    "MAX_FORECAST_SAMPLES",
    "MAX_HYPERPARAMETER_CANDIDATES",
    "MAX_TREE_ESTIMATORS",
    "AdvancedComparisonReport",
    "AlignedTrainingSample",
    "BenchmarkComparisonResult",
    "DecisionTreeNodeRecord",
    "DecisionTreeRecord",
    "EWMAVolatilityState",
    "FeatureImportanceEntry",
    "FeatureImportanceMethod",
    "FeatureImportanceReport",
    "FittedForecastArtifact",
    "FittedForecastModelMetadata",
    "FoldForecastEvaluation",
    "FoldModelSelectionResult",
    "ForecastCausalityError",
    "ForecastDataset",
    "ForecastError",
    "ForecastEvaluationError",
    "ForecastEvaluationStatus",
    "ForecastFitError",
    "ForecastInferenceError",
    "ForecastMetricsSummary",
    "ForecastModelConfig",
    "ForecastModelFamily",
    "ForecastOutput",
    "ForecastProvenance",
    "ForecastSchemaMismatchError",
    "ForecastSeries",
    "ForecastSeriesStatus",
    "ForecastStatus",
    "ForecastValidationError",
    "HyperparameterMetric",
    "HyperparameterSearchGrid",
    "HyperparameterTrialSummary",
    "KernelRidgePayload",
    "ModelTimingSummary",
    "RegimeConditioningMode",
    "RegimeStratifiedMetrics",
    "TreeEnsemblePayload",
    "assemble_aligned_forecast_dataset",
    "build_candidate_complexity_score",
    "compute_forecast_dataset_fingerprint",
    "compute_forecast_sha256",
    "compute_permutation_feature_importance",
    "compute_training_impurity_importance",
    "default_bounded_search_grid",
    "evaluate_forecast_outputs",
    "evaluate_forecast_series",
    "extract_selection_metric_value",
    "extract_valid_training_arrays",
    "fit_forecast_model",
    "fit_kernel_ridge",
    "fit_linear_baseline",
    "fit_naive_baseline",
    "fit_tree_ensemble",
    "fit_volatility_baseline",
    "initial_ewma_volatility_state",
    "predict_forecast_series",
    "predict_kernel_ridge_series",
    "predict_kernel_ridge_step",
    "predict_linear_series",
    "predict_linear_step",
    "predict_naive_series",
    "predict_naive_step",
    "predict_tree_ensemble_series",
    "predict_tree_ensemble_step",
    "predict_volatility_series",
    "predict_volatility_step",
    "run_advanced_model_benchmark_comparison",
    "run_purged_walk_forward_forecast_comparison",
    "select_hyperparameters_within_training_fold",
    "to_parameter_candidate_spec",
    "validate_inference_compatibility",
]

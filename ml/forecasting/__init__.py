"""Baseline forecasting models, benchmarks, evaluation & pipeline for OptionsLab Phase 11.4."""

from __future__ import annotations

from ml.forecasting.baselines import (
    extract_valid_training_arrays,
    fit_naive_baseline,
    predict_naive_series,
    predict_naive_step,
    validate_inference_compatibility,
)
from ml.forecasting.enums import (
    ForecastEvaluationStatus,
    ForecastModelFamily,
    ForecastSeriesStatus,
    ForecastStatus,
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
from ml.forecasting.linear import fit_linear_baseline, predict_linear_series, predict_linear_step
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
from ml.forecasting.volatility import (
    EWMAVolatilityState,
    fit_volatility_baseline,
    initial_ewma_volatility_state,
    predict_volatility_series,
    predict_volatility_step,
)

__all__ = [
    "MAX_FORECAST_FEATURES",
    "MAX_FORECAST_SAMPLES",
    "AlignedTrainingSample",
    "BenchmarkComparisonResult",
    "EWMAVolatilityState",
    "FittedForecastArtifact",
    "FittedForecastModelMetadata",
    "FoldForecastEvaluation",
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
    "RegimeConditioningMode",
    "RegimeStratifiedMetrics",
    "assemble_aligned_forecast_dataset",
    "compute_forecast_dataset_fingerprint",
    "compute_forecast_sha256",
    "evaluate_forecast_outputs",
    "evaluate_forecast_series",
    "extract_valid_training_arrays",
    "fit_forecast_model",
    "fit_linear_baseline",
    "fit_naive_baseline",
    "fit_volatility_baseline",
    "initial_ewma_volatility_state",
    "predict_forecast_series",
    "predict_linear_series",
    "predict_linear_step",
    "predict_naive_series",
    "predict_naive_step",
    "predict_volatility_series",
    "predict_volatility_step",
    "run_purged_walk_forward_forecast_comparison",
    "validate_inference_compatibility",
]

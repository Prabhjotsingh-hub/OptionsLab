"""Immutable Pydantic v2 contracts for Phase 11.7 comprehensive walk-forward validation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import Enum
from types import MappingProxyType
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from backtesting.validation.enums import MultipleTestingDependenceMode, WalkForwardMode
from core.validators import validate_non_blank_text, validate_utc_timestamp
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import _validate_data_origin
from ml.calibration.enums import (
    ClassificationCalibrationMethod,
    RegressionUncertaintyMethod,
)
from ml.calibration.models import ClassificationCalibrationMetrics, UncertaintyEvaluationSummary
from ml.features.exceptions import FeatureCalculationError, MLValidationError
from ml.features.models import validate_finite_float
from ml.forecasting.enums import ForecastModelFamily
from ml.regimes.enums import CanonicalRegimeLabel
from ml.targets.models import TargetSpecification
from ml.validation.enums import (
    EmpiricalValidationStatus,
    HACWeightingKernel,
    LossDifferentialFunction,
    MLExclusionReason,
    RobustnessAnalysisCategory,
    RobustnessDimension,
    ValidationVerdict,
)
from ml.validation.exceptions import MLValidationCausalityError, MLValidationConfigError

__all__ = [
    "MAX_EXCLUSION_RECORDS",
    "MAX_VALIDATION_FOLDS",
    "MAX_VALIDATION_MODELS",
    "ML_VALIDATION_SCHEMA_VERSION",
    "BenchmarkRelativeDifference",
    "ComprehensiveWalkForwardReport",
    "CrossFoldAggregationSummary",
    "DataEligibilitySummary",
    "DieboldMarianoComparisonResult",
    "ExcludedSampleRecord",
    "ExtendedClassificationMetrics",
    "ExtendedRegressionMetrics",
    "IntegratedFoldMetricsRecord",
    "IntegratedFoldSpecification",
    "MultipleComparisonReport",
    "RegimeSplitMetrics",
    "RegimeTransitionMetrics",
    "RobustnessCheckPoint",
    "RobustnessSweepSummary",
    "WalkForwardEvaluationSettings",
    "validate_ml_val_float",
]

ML_VALIDATION_SCHEMA_VERSION: str = "1.0.0"
MAX_VALIDATION_MODELS: int = 24
MAX_VALIDATION_FOLDS: int = 128
MAX_EXCLUSION_RECORDS: int = 50_000

_MIN_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC = datetime(2100, 1, 1, tzinfo=UTC)
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")


def validate_ml_val_float(value: object, field_name: str, *, positive: bool = False) -> float:
    """Validate IEEE-754 float64 cleanly raising MLValidationConfigError."""
    try:
        return validate_finite_float(value, field_name, positive=positive)
    except (FeatureCalculationError, MLValidationError) as exc:
        raise MLValidationConfigError(str(exc)) from exc


def _v_text(value: object, field_name: str, *, max_len: int = 256) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise MLValidationConfigError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise MLValidationConfigError(f"{field_name} exceeds maximum length {max_len}.")
    return cleaned


def _v_semver(value: object, field_name: str) -> str:
    cleaned = _v_text(value, field_name, max_len=32)
    if not _SEMVER_RE.match(cleaned):
        raise MLValidationConfigError(f"{field_name} '{cleaned}' must match MAJOR.MINOR.PATCH.")
    return cleaned


def _v_sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise MLValidationConfigError(f"{field_name} must be 64-character lowercase SHA-256 hex.")
    return value


def _v_utc(value: object, field_name: str) -> datetime:
    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise MLValidationConfigError(str(exc)) from exc
    if dt < _MIN_UTC or dt > _MAX_UTC:
        raise MLValidationConfigError(f"{field_name} out of supported UTC range.")
    return dt


def _v_int(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MLValidationConfigError(f"{field_name} must be int, not {type(value).__name__}.")
    if value < minimum or value > maximum:
        raise MLValidationConfigError(f"{field_name} ({value}) must lie in [{minimum}, {maximum}].")
    return value


def _v_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = _v_text(value, field_name, max_len=64).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise MLValidationConfigError(f"Unsupported {enum_cls.__name__}: '{value}'.") from exc
    raise MLValidationConfigError(f"{field_name} must be a {enum_cls.__name__} or string.")


def _freeze_str_map(value: object, field_name: str) -> Mapping[str, str]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLValidationConfigError(f"{field_name} must be mapping.")
    return MappingProxyType(
        {
            _v_text(k, f"{field_name}.k", max_len=128): _v_text(
                v, f"{field_name}[{k!r}]", max_len=256
            )
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _freeze_int_map(value: object, field_name: str) -> Mapping[str, int]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLValidationConfigError(f"{field_name} must be mapping.")
    return MappingProxyType(
        {
            _v_text(k, f"{field_name}.k", max_len=128): _v_int(
                v, f"{field_name}[{k!r}]", minimum=0, maximum=1_000_000
            )
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _freeze_origins(value: object) -> tuple[DataOrigin, ...]:
    if not isinstance(value, (list, tuple)):
        raise MLValidationConfigError("source_data_origins must be sequence.")
    return tuple(sorted({_validate_data_origin(x) for x in value}, key=lambda o: o.value))


class ExcludedSampleRecord(BaseModel):
    """Explicit record explaining why a sample was excluded from validation evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    issue_timestamp_utc: datetime | None = None
    reason: MLExclusionReason
    detail: str


class DataEligibilitySummary(BaseModel):
    """Comprehensive pre-evaluation sample audit & exclusion accounting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_input_samples: int
    eligible_sample_count: int
    excluded_count: int
    counts_by_reason: Mapping[str, int] = Field(default_factory=lambda: MappingProxyType({}))
    excluded_records_sample: tuple[ExcludedSampleRecord, ...] = ()
    duplicate_samples_detected: int = 0
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_source: bool = True
    eligibility_checksum_sha256: str

    @field_validator("counts_by_reason", mode="before")
    @classmethod
    def _v_cbr(cls, value: object) -> Mapping[str, int]:
        return _freeze_int_map(value, "counts_by_reason")

    @field_serializer("counts_by_reason")
    def _s_cbr(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        return _freeze_origins(value)

    @model_validator(mode="after")
    def _v_tot(self) -> DataEligibilitySummary:
        if self.eligible_sample_count + self.excluded_count != self.total_input_samples:
            raise MLValidationConfigError(
                "eligible_sample_count + excluded_count must equal total_input_samples."
            )
        return self


class IntegratedFoldSpecification(BaseModel):
    """Immutable partition specification & lineage for a single outer walk-forward fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_id: str
    fold_index: int
    mode: WalkForwardMode
    train_start_utc: datetime
    train_end_utc: datetime
    train_observation_count: int
    validation_start_utc: datetime | None = None
    validation_end_utc: datetime | None = None
    validation_observation_count: int = 0
    calibration_fit_start_utc: datetime
    calibration_fit_end_utc: datetime
    calibration_fit_observation_count: int
    calibration_select_start_utc: datetime | None = None
    calibration_select_end_utc: datetime | None = None
    calibration_select_observation_count: int = 0
    evaluation_start_utc: datetime
    evaluation_end_utc: datetime
    evaluation_observation_count: int
    train_label_availability_cutoff_utc: datetime
    calibration_label_availability_cutoff_utc: datetime
    purged_train_count: int
    embargoed_count: int
    holdout_start_utc: datetime | None = None
    holdout_touched: bool = False
    target_spec: TargetSpecification
    horizon_bars: int
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    model_id: str
    model_family: ForecastModelFamily
    model_version: str
    base_artifact_id: str
    hyperparameter_tuning_deferred: bool = False
    selected_candidate_id: str | None = None
    classifier_calibrator_id: str | None = None
    classifier_calibration_method: ClassificationCalibrationMethod | None = None
    interval_calibrator_id: str | None = None
    interval_calibration_method: RegressionUncertaintyMethod | None = None
    regime_model_artifact_id: str | None = None
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_data: bool = True
    random_seed: int = 42

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvers(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        return _freeze_origins(value)

    @model_validator(mode="after")
    def _v_fold(self) -> IntegratedFoldSpecification:
        if self.holdout_touched is not False:
            raise MLValidationCausalityError(
                "IntegratedFoldSpecification must keep holdout untouched."
            )
        if self.horizon_bars != self.target_spec.horizon_bars:
            raise MLValidationConfigError("horizon_bars mismatches target_spec.horizon_bars.")
        if self.train_end_utc < self.train_start_utc:
            raise MLValidationCausalityError("train_end_utc precedes train_start_utc.")
        if self.train_label_availability_cutoff_utc > self.train_end_utc:
            raise MLValidationCausalityError(
                "train_label_availability_cutoff_utc exceeds train_end_utc."
            )
        if self.calibration_fit_start_utc <= self.train_end_utc:
            raise MLValidationCausalityError(
                "calibration_fit_start_utc must strictly postdate train_end_utc."
            )
        if self.calibration_fit_end_utc < self.calibration_fit_start_utc:
            raise MLValidationCausalityError(
                "calibration_fit_end_utc precedes calibration_fit_start_utc."
            )
        if self.calibration_select_start_utc is not None:
            if self.calibration_select_end_utc is None:
                raise MLValidationConfigError("calibration_select_end_utc required when start set.")
            if self.calibration_select_start_utc < self.calibration_fit_end_utc:
                raise MLValidationCausalityError(
                    "calibration_select_start_utc overlaps calibration_fit window."
                )
            if self.calibration_select_end_utc < self.calibration_select_start_utc:
                raise MLValidationCausalityError("calibration_select_end_utc precedes start.")
        if self.evaluation_start_utc < self.calibration_label_availability_cutoff_utc:
            raise MLValidationCausalityError(
                "evaluation_start_utc precedes calibration_label_availability_cutoff_utc."
            )
        if self.evaluation_end_utc < self.evaluation_start_utc:
            raise MLValidationCausalityError("evaluation_end_utc precedes evaluation_start_utc.")
        if self.holdout_start_utc is not None and self.evaluation_end_utc > self.holdout_start_utc:
            raise MLValidationCausalityError("evaluation_end_utc crosses holdout_start_utc.")
        return self


class ExtendedClassificationMetrics(BaseModel):
    """Task-complete binary classification & calibration diagnostics handling single-class splits."""  # noqa: E501

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int
    positive_count: int
    negative_count: int
    base_rate: float
    is_single_class: bool
    accuracy: float
    balanced_accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    roc_auc: float | None = None
    raw_calibration: ClassificationCalibrationMetrics
    calibrated_calibration: ClassificationCalibrationMetrics | None = None
    delta_log_loss_vs_raw: float | None = None
    delta_brier_vs_raw: float | None = None
    delta_ece_vs_raw: float | None = None
    undefined_metrics_notes: Mapping[str, str] = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("undefined_metrics_notes", mode="before")
    @classmethod
    def _v_umn(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "undefined_metrics_notes")

    @field_serializer("undefined_metrics_notes")
    def _s_umn(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)


class ExtendedRegressionMetrics(BaseModel):
    """Task-complete regression, volatility QLIKE & prediction-interval reliability metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int
    mae: float
    rmse: float
    bias: float
    oos_r2_vs_zero: float | None = None
    oos_r2_vs_train_mean: float | None = None
    oos_r2_vs_benchmark: float | None = None
    qlike: float | None = None
    qlike_invalid_count: int = 0
    uncertainty_summary: UncertaintyEvaluationSummary | None = None


class RegimeSplitMetrics(BaseModel):
    """Regime-stratified out-of-sample classification or regression validation slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    regime_label: CanonicalRegimeLabel
    sample_count: int
    sufficient_sample_threshold: int
    is_sufficient_sample: bool
    regression_metrics: ExtendedRegressionMetrics | None = None
    classification_metrics: ExtendedClassificationMetrics | None = None
    status_note: str | None = None


class RegimeTransitionMetrics(BaseModel):
    """Performance evaluated specifically on causal Phase 11.3 regime-transition bars."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transition_sample_count: int
    non_transition_sample_count: int
    sufficient_sample_threshold: int
    is_sufficient_sample: bool
    transition_mae: float | None = None
    non_transition_mae: float | None = None
    transition_log_loss: float | None = None
    non_transition_log_loss: float | None = None
    transition_interval_coverage: float | None = None
    non_transition_interval_coverage: float | None = None
    status_note: str


class IntegratedFoldMetricsRecord(BaseModel):
    """Complete evaluation artifact for one outer walk-forward fold & model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_spec: IntegratedFoldSpecification
    regression_metrics: ExtendedRegressionMetrics | None = None
    classification_metrics: ExtendedClassificationMetrics | None = None
    regime_splits: tuple[RegimeSplitMetrics, ...] = ()
    regime_transition_metrics: RegimeTransitionMetrics | None = None
    fold_leakage_clean: bool = True


class CrossFoldAggregationSummary(BaseModel):
    """Aggregates distinguishing pooled sample-weighted metrics vs fold-level distributions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    metric_name: str
    higher_is_better: bool
    fold_count: int
    valid_fold_count: int
    effective_total_samples: int
    pooled_metric_value: float | None = None
    fold_mean: float | None = None
    fold_median: float | None = None
    fold_std: float | None = None
    fold_min_worst: float | None = None
    fold_max_best: float | None = None
    chronological_slope_per_fold: float | None = None
    chronological_trend_note: str
    beats_benchmark_fold_count: int = 0
    beats_benchmark_fraction: float | None = None


class BenchmarkRelativeDifference(BaseModel):
    """Exact same-sample comparison of a candidate model against a baseline benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    benchmark_model_id: str
    metric_name: str
    higher_is_better: bool
    identical_timestamps_verified: bool
    identical_sample_count: int
    model_pooled_value: float | None = None
    benchmark_pooled_value: float | None = None
    absolute_difference: float | None = None
    improvement_magnitude: float | None = None
    relative_improvement_pct: float | None = None


class DieboldMarianoComparisonResult(BaseModel):
    """HAC-adjusted Diebold-Mariano + HLN comparison with explicit assumptions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hypothesis_id: str
    model_id: str
    benchmark_model_id: str
    target_id: str
    horizon_bars: int
    loss_function: LossDifferentialFunction
    loss_differential_definition: str
    null_hypothesis: str
    hac_kernel: HACWeightingKernel
    hac_lag_truncation: int
    sample_count: int
    mean_loss_differential: float
    hac_long_run_variance: float
    harvey_small_sample_factor: float
    dm_statistic: float | None = None
    two_sided_p_value: float | None = None
    one_sided_improvement_p_value: float | None = None
    block_bootstrap_ci_lower: float | None = None
    block_bootstrap_ci_upper: float | None = None
    adjusted_q_value: float | None = None
    rejected_fdr: bool | None = None
    is_valid_test: bool
    status_note: str
    assumptions_and_limitations: str
    synthetic_data_warning: str


class MultipleComparisonReport(BaseModel):
    """Benjamini-Yekutieli / Benjamini-Hochberg summary across pairwise benchmark comparisons."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fdr_alpha: float
    dependence_mode: MultipleTestingDependenceMode
    total_comparisons: int
    rejected_count: int
    q_values_by_hypothesis_id: Mapping[str, float] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    rejected_by_hypothesis_id: Mapping[str, bool] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    multiple_testing_disclosure: str

    @field_validator("q_values_by_hypothesis_id", mode="before")
    @classmethod
    def _v_qv(cls, value: object) -> Mapping[str, float]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise MLValidationConfigError("q_values_by_hypothesis_id must be mapping.")
        return MappingProxyType(
            {
                _v_text(k, "qv.k", max_len=128): validate_ml_val_float(v, f"qv[{k!r}]")
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )

    @field_serializer("q_values_by_hypothesis_id")
    def _s_qv(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @field_validator("rejected_by_hypothesis_id", mode="before")
    @classmethod
    def _v_rb(cls, value: object) -> Mapping[str, bool]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise MLValidationConfigError("rejected_by_hypothesis_id must be mapping.")
        return MappingProxyType(
            {
                _v_text(k, "rb.k", max_len=128): bool(v)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )

    @field_serializer("rejected_by_hypothesis_id")
    def _s_rb(self, value: Mapping[str, bool]) -> dict[str, bool]:
        return dict(value)


class WalkForwardEvaluationSettings(BaseModel):
    """Explicit pre-registered settings for integrated walk-forward validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_id: str
    benchmark_model_id: str
    train_fit_fraction: float = 0.62
    calibration_fit_fraction: float = 0.23
    use_calibration_selection: bool = True
    candidate_classifier_methods: tuple[ClassificationCalibrationMethod, ...] = (
        ClassificationCalibrationMethod.IDENTITY,
        ClassificationCalibrationMethod.SIGMOID_PLATT,
        ClassificationCalibrationMethod.ISOTONIC_PAV,
    )
    interval_method: RegressionUncertaintyMethod = (
        RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC
    )
    nominal_coverage: float = 0.90
    local_scale_feature_id: str | None = None
    min_regime_subgroup_samples: int = 12
    min_marginal_coverage_samples: int = 15
    coverage_tolerance: float = 0.12
    fdr_alpha: float = 0.05
    fdr_dependence_mode: MultipleTestingDependenceMode = (
        MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE
    )
    bootstrap_resamples: int = 200
    bootstrap_block_length: int | None = None
    min_fold_dominance_fraction: float = 0.60
    random_seed: int = 42

    @field_validator("evaluation_id", "benchmark_model_id", mode="before")
    @classmethod
    def _v_eval_ids(cls, value: object, info: Any) -> str:
        return _v_text(value, str(info.field_name), max_len=128)

    @model_validator(mode="after")
    def _v_settings_bounds(self) -> WalkForwardEvaluationSettings:
        tf = validate_ml_val_float(self.train_fit_fraction, "train_fit_fraction")
        cf = validate_ml_val_float(self.calibration_fit_fraction, "calibration_fit_fraction")
        if not (0.10 <= tf <= 0.90):
            raise MLValidationConfigError("train_fit_fraction must lie in [0.10, 0.90].")
        if not (0.05 <= cf <= 0.85):
            raise MLValidationConfigError("calibration_fit_fraction must lie in [0.05, 0.85].")
        if self.use_calibration_selection and (tf + cf) > 0.95:
            raise MLValidationConfigError(
                "train_fit_fraction + calibration_fit_fraction must be <= 0.95 "
                "when use_calibration_selection=True."
            )
        ncov = validate_ml_val_float(self.nominal_coverage, "nominal_coverage")
        if not (0.05 <= ncov <= 0.999):
            raise MLValidationConfigError("nominal_coverage must lie in [0.05, 0.999].")
        tol = validate_ml_val_float(self.coverage_tolerance, "coverage_tolerance")
        if not (0.0 < tol < 1.0):
            raise MLValidationConfigError("coverage_tolerance must lie strictly in (0, 1).")
        alpha = validate_ml_val_float(self.fdr_alpha, "fdr_alpha")
        if not (0.0 < alpha < 1.0):
            raise MLValidationConfigError("fdr_alpha must lie strictly in (0, 1).")
        dom = validate_ml_val_float(self.min_fold_dominance_fraction, "min_fold_dominance_fraction")
        if not (0.0 <= dom <= 1.0):
            raise MLValidationConfigError("min_fold_dominance_fraction must lie in [0, 1].")
        if self.bootstrap_resamples < 10:
            raise MLValidationConfigError("bootstrap_resamples must be >= 10.")
        if self.bootstrap_block_length is not None and self.bootstrap_block_length < 1:
            raise MLValidationConfigError("bootstrap_block_length must be >= 1.")
        if self.min_regime_subgroup_samples < 1 or self.min_marginal_coverage_samples < 1:
            raise MLValidationConfigError("Sample thresholds must be >= 1.")
        return self


class RobustnessCheckPoint(BaseModel):
    """One controlled sensitivity slice evaluated without mutating model selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check_id: str
    label: str
    dimension: RobustnessDimension
    category: RobustnessAnalysisCategory
    pooled_primary_metric: float | None = None
    fold_count: int
    effective_samples: int
    verdict: ValidationVerdict
    feeds_back_into_selection: bool = False

    @model_validator(mode="after")
    def _v_no_sel(self) -> RobustnessCheckPoint:
        if self.feeds_back_into_selection is not False:
            raise MLValidationCausalityError(
                "Robustness sweeps must never feed back into model selection."
            )
        return self


class RobustnessSweepSummary(BaseModel):
    """Controlled sensitivity comparison across predeclared robustness variations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sweep_id: str
    model_id: str
    dimension: RobustnessDimension
    category: RobustnessAnalysisCategory
    metric_name: str
    checkpoints: tuple[RobustnessCheckPoint, ...]
    metric_range_max_minus_min: float | None = None
    is_stable_across_checks: bool
    robustness_note: str


class ComprehensiveWalkForwardReport(BaseModel):
    """Immutable audited Phase 11.7 walk-forward validation report & provenance record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = ML_VALIDATION_SCHEMA_VERSION
    evaluation_id: str
    repository_commit_sha: str | None = None
    canonical_instrument_id: str
    target_spec: TargetSpecification
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    walk_forward_mode: WalkForwardMode
    benchmark_model_id: str
    settings: WalkForwardEvaluationSettings
    eligibility_summary: DataEligibilitySummary
    fold_records_by_model: Mapping[str, tuple[IntegratedFoldMetricsRecord, ...]]
    aggregations_by_model: Mapping[str, CrossFoldAggregationSummary]
    benchmark_comparisons: tuple[BenchmarkRelativeDifference, ...]
    diebold_mariano_results: tuple[DieboldMarianoComparisonResult, ...]
    multiple_comparison_report: MultipleComparisonReport | None = None
    leakage_clean: bool
    leakage_findings_count: int = 0
    robustness_summaries: tuple[RobustnessSweepSummary, ...] = ()
    verdict: ValidationVerdict
    verdict_rationale: str
    empirical_validation_status: EmpiricalValidationStatus
    is_synthetic_data: bool
    holdout_touched: bool = False
    random_seed: int = 42
    report_checksum_sha256: str

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fv(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fv(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_serializer("fold_records_by_model")
    def _s_fr(
        self, value: Mapping[str, tuple[IntegratedFoldMetricsRecord, ...]]
    ) -> dict[str, list[dict[str, Any]]]:
        return {k: [x.model_dump(mode="json") for x in v] for k, v in value.items()}

    @field_serializer("aggregations_by_model")
    def _s_agg(self, value: Mapping[str, CrossFoldAggregationSummary]) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @model_validator(mode="after")
    def _v_rep(self) -> ComprehensiveWalkForwardReport:
        if self.holdout_touched is not False:
            raise MLValidationCausalityError(
                "ComprehensiveWalkForwardReport must always maintain holdout_touched=False."
            )
        if not self.leakage_clean:
            raise MLValidationCausalityError(
                "Cannot finalize valid report while leakage findings remain active."
            )
        if self.is_synthetic_data and (
            self.empirical_validation_status != EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        ):
            raise MLValidationConfigError(
                "Synthetic runs must keep empirical_validation_status=SYNTHETIC_FIXTURE_ONLY."
            )
        return self

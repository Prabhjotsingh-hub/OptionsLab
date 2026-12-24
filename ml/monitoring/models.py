"""Immutable Pydantic v2 contracts for Phase 11.8 monitoring baselines, alerts & reports."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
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

from core.validators import validate_non_blank_text, validate_utc_timestamp
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import _validate_data_origin
from ml.calibration.models import PredictionIntervalOutput
from ml.features.exceptions import FeatureCalculationError
from ml.features.models import FeatureVector, validate_finite_float
from ml.forecasting.models import ForecastOutput
from ml.monitoring.enums import (
    DriftBinningMethod,
    MonitoringAlertSeverity,
    MonitoringCategory,
    MonitoringRecommendation,
)
from ml.monitoring.exceptions import MLMonitoringConfigError
from ml.monitoring.provenance import MONITORING_SCHEMA_VERSION
from ml.regimes.models import RegimeInferenceResult
from ml.registry.models import validate_registry_identifier
from ml.targets.models import TargetObservation, TargetSpecification

__all__ = [
    "CalibrationMonitoringReport",
    "DataQualityReport",
    "FeatureBaselineStats",
    "FeatureDriftMetric",
    "FeatureDriftReport",
    "MonitoringAlert",
    "MonitoringBaseline",
    "MonitoringObservationInput",
    "MonitoringReport",
    "MonitoringThresholdConfig",
    "PerformanceBaselineStats",
    "PerformanceMonitoringReport",
    "PredictionBaselineStats",
    "PredictionDriftReport",
    "UncertaintyMonitoringReport",
]

_MIN_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC = datetime(2100, 1, 1, tzinfo=UTC)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _m_sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise MLMonitoringConfigError(
            f"{field_name} must be a 64-character lowercase SHA-256 hex digest."
        )
    return value


def _m_text(value: object, field_name: str, *, max_len: int = 512) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise MLMonitoringConfigError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise MLMonitoringConfigError(f"{field_name} exceeds max length {max_len}.")
    return cleaned


def _m_float(value: object, field_name: str) -> float:
    try:
        out = validate_finite_float(value, field_name)
    except FeatureCalculationError as exc:
        raise MLMonitoringConfigError(str(exc)) from exc
    return float(out)


def _m_utc(value: object, field_name: str) -> datetime:
    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise MLMonitoringConfigError(str(exc)) from exc
    if dt < _MIN_UTC or dt > _MAX_UTC:
        raise MLMonitoringConfigError(f"{field_name} outside supported UTC range.")
    return dt


def _freeze_str_map(value: object, field_name: str) -> Mapping[str, str]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLMonitoringConfigError(f"{field_name} must be mapping.")
    return MappingProxyType(
        {
            _m_text(k, f"{field_name}.k", max_len=128): _m_text(v, f"{field_name}[{k!r}]")
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _freeze_int_map(value: object, field_name: str) -> Mapping[str, int]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLMonitoringConfigError(f"{field_name} must be mapping.")
    cleaned: dict[str, int] = {}
    for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise MLMonitoringConfigError(f"{field_name}[{k!r}] must be non-negative int.")
        cleaned[_m_text(k, f"{field_name}.k", max_len=128)] = v
    return MappingProxyType(cleaned)


def _freeze_float_map(value: object, field_name: str) -> Mapping[str, float]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLMonitoringConfigError(f"{field_name} must be mapping.")
    return MappingProxyType(
        {
            _m_text(k, f"{field_name}.k", max_len=128): _m_float(v, f"{field_name}[{k!r}]")
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _freeze_origins(value: object) -> tuple[DataOrigin, ...]:
    if not isinstance(value, (list, tuple)):
        raise MLMonitoringConfigError("source_data_origins must be a sequence.")
    return tuple(sorted({_validate_data_origin(x) for x in value}, key=lambda o: o.value))


class MonitoringThresholdConfig(BaseModel):
    """Validated statistical drift, performance & calibration alert thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    psi_warning: float = 0.10
    psi_critical: float = 0.25
    mean_shift_z_warning: float = 1.50
    mean_shift_z_critical: float = 2.50
    missingness_increase_warning: float = 0.05
    missingness_increase_critical: float = 0.15
    prediction_mean_shift_z_warning: float = 1.50
    prediction_mean_shift_z_critical: float = 2.50
    abstention_rate_warning: float = 0.05
    abstention_rate_critical: float = 0.15
    perf_relative_degradation_warning: float = 0.15
    perf_relative_degradation_critical: float = 0.30
    ece_warning: float = 0.05
    ece_critical: float = 0.10
    coverage_error_warning: float = 0.08
    coverage_error_critical: float = 0.15
    min_drift_samples: int = 20
    min_performance_samples: int = 20
    min_calibration_samples: int = 20
    min_uncertainty_samples: int = 20
    n_bins: int = 10
    psi_smoothing_eps: float = 1e-4

    @model_validator(mode="after")
    def _v_thresh(self) -> MonitoringThresholdConfig:
        pairs = (
            ("psi_warning", self.psi_warning, "psi_critical", self.psi_critical),
            (
                "mean_shift_z_warning",
                self.mean_shift_z_warning,
                "mean_shift_z_critical",
                self.mean_shift_z_critical,
            ),
            (
                "missingness_increase_warning",
                self.missingness_increase_warning,
                "missingness_increase_critical",
                self.missingness_increase_critical,
            ),
            (
                "prediction_mean_shift_z_warning",
                self.prediction_mean_shift_z_warning,
                "prediction_mean_shift_z_critical",
                self.prediction_mean_shift_z_critical,
            ),
            (
                "abstention_rate_warning",
                self.abstention_rate_warning,
                "abstention_rate_critical",
                self.abstention_rate_critical,
            ),
            (
                "perf_relative_degradation_warning",
                self.perf_relative_degradation_warning,
                "perf_relative_degradation_critical",
                self.perf_relative_degradation_critical,
            ),
            ("ece_warning", self.ece_warning, "ece_critical", self.ece_critical),
            (
                "coverage_error_warning",
                self.coverage_error_warning,
                "coverage_error_critical",
                self.coverage_error_critical,
            ),
        )
        for wn, wv, cn, cv in pairs:
            wf = _m_float(wv, wn)
            cf = _m_float(cv, cn)
            if wf <= 0.0 or cf <= 0.0 or wf >= cf:
                raise MLMonitoringConfigError(f"Thresholds must satisfy 0 < {wn} < {cn}.")
        if (
            self.min_drift_samples < 5
            or self.min_performance_samples < 5
            or self.min_calibration_samples < 5
            or self.min_uncertainty_samples < 5
        ):
            raise MLMonitoringConfigError("Minimum sample thresholds must be >= 5.")
        if self.n_bins < 2 or self.n_bins > 50:
            raise MLMonitoringConfigError("n_bins must lie in [2, 50].")
        eps = _m_float(self.psi_smoothing_eps, "psi_smoothing_eps")
        if not (0.0 < eps <= 0.05):
            raise MLMonitoringConfigError("psi_smoothing_eps must lie in (0, 0.05].")
        return self


class FeatureBaselineStats(BaseModel):
    """Reference statistical summary & fixed bin edges for one feature."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_id: str
    feature_version: str
    sample_count: int
    valid_count: int
    missing_rate: float
    mean: float
    std: float
    q10: float
    q50: float
    q90: float
    bin_edges: tuple[float, ...]
    reference_bin_proportions: tuple[float, ...]


class PredictionBaselineStats(BaseModel):
    """Reference prediction distribution summary anchored on training/validation baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int
    valid_count: int
    abstention_rate: float
    mean: float
    std: float
    q10: float
    q50: float
    q90: float
    mean_interval_width: float | None = None
    mean_disagreement: float | None = None


class PerformanceBaselineStats(BaseModel):
    """Reference performance, calibration & uncertainty baseline values."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int
    mae: float | None = None
    rmse: float | None = None
    brier_score: float | None = None
    log_loss: float | None = None
    ece: float | None = None
    empirical_coverage: float | None = None
    nominal_coverage: float | None = None


class MonitoringBaseline(BaseModel):
    """Immutable versioned reference baseline artifact protecting window & version parity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = MONITORING_SCHEMA_VERSION
    baseline_id: str
    baseline_version: str
    model_id: str
    model_version_id: str
    target_spec: TargetSpecification
    horizon_bars: int
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    reference_start_utc: datetime
    reference_end_utc: datetime
    reference_sample_count: int
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_data: bool = True
    binning_method: DriftBinningMethod
    threshold_config: MonitoringThresholdConfig
    feature_stats: Mapping[str, FeatureBaselineStats]
    prediction_stats: PredictionBaselineStats
    performance_stats: PerformanceBaselineStats | None = None
    replaces_baseline_id: str | None = None
    baseline_checksum_sha256: str

    @field_validator("baseline_id", "model_id", "model_version_id", mode="before")
    @classmethod
    def _v_bids(cls, value: object, info: Any) -> str:
        return validate_registry_identifier(value, str(info.field_name))

    @field_validator("baseline_version", mode="before")
    @classmethod
    def _v_bver(cls, value: object) -> str:
        return _m_text(value, "baseline_version", max_len=64)

    @field_validator("baseline_checksum_sha256", mode="before")
    @classmethod
    def _v_bsha(cls, value: object) -> str:
        return _m_sha256(value, "baseline_checksum_sha256")

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvs(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvs(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("feature_stats", mode="before")
    @classmethod
    def _v_fstats(cls, value: object) -> Mapping[str, FeatureBaselineStats]:
        if not isinstance(value, Mapping) or not value:
            raise MLMonitoringConfigError("feature_stats must be a non-empty mapping.")
        return MappingProxyType(
            {
                _m_text(k, "fs.k", max_len=128): (
                    v
                    if isinstance(v, FeatureBaselineStats)
                    else FeatureBaselineStats.model_validate(v)
                )
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )

    @field_serializer("feature_stats")
    def _s_fstats(self, value: Mapping[str, FeatureBaselineStats]) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        return _freeze_origins(value)

    @field_validator("reference_start_utc", "reference_end_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _m_utc(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_base(self) -> MonitoringBaseline:
        if self.reference_end_utc < self.reference_start_utc:
            raise MLMonitoringConfigError("reference_end_utc precedes reference_start_utc.")
        if self.horizon_bars != self.target_spec.horizon_bars:
            raise MLMonitoringConfigError("horizon_bars mismatches target_spec.horizon_bars.")
        if self.reference_sample_count < 5:
            raise MLMonitoringConfigError("reference_sample_count must be >= 5.")
        if set(self.feature_versions.keys()) != set(self.feature_ids):
            raise MLMonitoringConfigError(
                "feature_versions keys must match MonitoringBaseline feature_ids."
            )
        if set(self.feature_stats.keys()) != set(self.feature_ids):
            raise MLMonitoringConfigError(
                "feature_stats keys must match MonitoringBaseline feature_ids."
            )
        if DataOrigin.SYNTHETIC in self.source_data_origins and not self.is_synthetic_data:
            raise MLMonitoringConfigError(
                "MonitoringBaseline with DataOrigin.SYNTHETIC must keep is_synthetic_data=True."
            )
        return self


class MonitoringObservationInput(BaseModel):
    """External caller-supplied observation & prediction record for offline monitoring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_id: str
    model_id: str
    model_version_id: str
    target_id: str
    target_version: str
    horizon_bars: int
    feature_vector: FeatureVector | None = None
    forecast_output: ForecastOutput | None = None
    calibrated_probability: float | None = None
    prediction_interval: PredictionIntervalOutput | None = None
    target_observation: TargetObservation | None = None
    ensemble_disagreement: float | None = None
    regime_result: RegimeInferenceResult | None = None


class DataQualityReport(BaseModel):
    """Explicit data-quality and causal-availability audit counts across batch inputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_observations: int
    valid_feature_observations: int
    valid_prediction_observations: int
    released_label_observations: int
    duplicate_count: int
    issue_counts: Mapping[str, int] = Field(default_factory=lambda: MappingProxyType({}))
    status: MonitoringAlertSeverity

    @field_validator("issue_counts", mode="before")
    @classmethod
    def _v_ic(cls, value: object) -> Mapping[str, int]:
        return _freeze_int_map(value, "issue_counts")

    @field_serializer("issue_counts")
    def _s_ic(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)


class FeatureDriftMetric(BaseModel):
    """Distribution shift diagnostics for one monitored feature (never implies failure alone)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_id: str
    feature_version: str
    reference_count: int
    current_count: int
    psi: float | None = None
    zero_count_bins_smoothed: int = 0
    standardized_mean_shift: float | None = None
    variance_ratio: float | None = None
    q10_delta: float | None = None
    q50_delta: float | None = None
    q90_delta: float | None = None
    missingness_delta: float
    status: MonitoringAlertSeverity
    caution_note: str = (
        "Feature drift indicates input shift only; never infer failure without OOS labels."
    )


class FeatureDriftReport(BaseModel):
    """Batch covariate shift diagnostics across all compatible monitored features."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    overall_status: MonitoringAlertSeverity
    per_feature: tuple[FeatureDriftMetric, ...]
    insufficient_data_note: str | None = None


class PredictionDriftReport(BaseModel):
    """Unlabeled output distribution diagnostics distinct from labeled performance drift."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    current_count: int
    valid_prediction_count: int
    abstention_rate: float
    mean_prediction: float | None = None
    std_prediction: float | None = None
    q10: float | None = None
    q50: float | None = None
    q90: float | None = None
    mean_shift_z: float | None = None
    predicted_positive_rate: float | None = None
    mean_interval_width: float | None = None
    mean_disagreement: float | None = None
    status: MonitoringAlertSeverity
    note: str


class PerformanceMonitoringReport(BaseModel):
    """Label-gated out-of-sample predictive accuracy evaluation (never precedes label release)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    labeled_sample_count: int
    premature_labels_excluded_count: int
    mae: float | None = None
    rmse: float | None = None
    bias: float | None = None
    brier_score: float | None = None
    log_loss: float | None = None
    baseline_primary_metric: float | None = None
    current_primary_metric: float | None = None
    relative_degradation: float | None = None
    metrics_by_regime: Mapping[str, float] = Field(default_factory=lambda: MappingProxyType({}))
    metrics_by_horizon: Mapping[str, float] = Field(default_factory=lambda: MappingProxyType({}))
    status: MonitoringAlertSeverity
    note: str

    @field_validator("metrics_by_regime", "metrics_by_horizon", mode="before")
    @classmethod
    def _v_mmaps(cls, value: object, info: Any) -> Mapping[str, float]:
        return _freeze_float_map(value, str(info.field_name))

    @field_serializer("metrics_by_regime")
    def _s_mr(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @field_serializer("metrics_by_horizon")
    def _s_mh(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)


class CalibrationMonitoringReport(BaseModel):
    """Label-gated probabilistic calibration diagnostics vs baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    labeled_sample_count: int
    brier_score: float | None = None
    log_loss: float | None = None
    ece: float | None = None
    mce: float | None = None
    calibration_slope: float | None = None
    calibration_intercept: float | None = None
    mean_bin_abs_gap_delta: float | None = None
    status: MonitoringAlertSeverity
    note: str


class UncertaintyMonitoringReport(BaseModel):
    """Label-gated prediction interval coverage vs sharpness diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    labeled_sample_count: int
    nominal_coverage: float | None = None
    empirical_coverage: float | None = None
    coverage_error: float | None = None
    mean_interval_width: float | None = None
    mean_winkler_score: float | None = None
    unavailable_interval_rate: float | None = None
    coverage_by_regime: Mapping[str, float] = Field(default_factory=lambda: MappingProxyType({}))
    coverage_by_horizon: Mapping[str, float] = Field(default_factory=lambda: MappingProxyType({}))
    status: MonitoringAlertSeverity
    note: str

    @field_validator("coverage_by_regime", "coverage_by_horizon", mode="before")
    @classmethod
    def _v_cmaps(cls, value: object, info: Any) -> Mapping[str, float]:
        return _freeze_float_map(value, str(info.field_name))

    @field_serializer("coverage_by_regime")
    def _s_cr(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @field_serializer("coverage_by_horizon")
    def _s_ch(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)


class MonitoringAlert(BaseModel):
    """Evidentiary alert produced by monitoring checks (never auto-promotes/demotes/retrains)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alert_id: str
    category: MonitoringCategory
    severity: MonitoringAlertSeverity
    metric: str
    observed_value: float
    threshold: float
    reference_period: str
    current_period: str
    sample_count: int
    model_version: str
    supporting_monitoring_report_id: str
    recommended_investigation: MonitoringRecommendation
    automatically_mutates_lifecycle: bool = False
    description: str

    @model_validator(mode="after")
    def _v_alert(self) -> MonitoringAlert:
        if self.automatically_mutates_lifecycle:
            raise MLMonitoringConfigError(
                "Monitoring alerts produce evidence only and never mutate lifecycle state."
            )
        return self


class MonitoringReport(BaseModel):
    """Immutable deterministic offline monitoring summary with SHA-256 verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = MONITORING_SCHEMA_VERSION
    report_id: str
    model_id: str
    model_version_id: str
    baseline_id: str
    baseline_checksum_sha256: str
    threshold_config: MonitoringThresholdConfig
    evaluation_as_of_utc: datetime
    current_window_start_utc: datetime
    current_window_end_utc: datetime
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_data: bool = True
    is_offline_batch_only: bool = True
    observation_count: int
    excluded_count: int
    data_quality: DataQualityReport
    feature_drift: FeatureDriftReport
    prediction_drift: PredictionDriftReport
    performance: PerformanceMonitoringReport
    calibration: CalibrationMonitoringReport
    uncertainty: UncertaintyMonitoringReport
    alerts: tuple[MonitoringAlert, ...]
    overall_status: MonitoringAlertSeverity
    summary_note: str
    report_checksum_sha256: str

    @field_validator("report_id", "model_id", "model_version_id", "baseline_id", mode="before")
    @classmethod
    def _v_rids(cls, value: object, info: Any) -> str:
        return validate_registry_identifier(value, str(info.field_name))

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        return _freeze_origins(value)

    @field_validator(
        "evaluation_as_of_utc",
        "current_window_start_utc",
        "current_window_end_utc",
        mode="before",
    )
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _m_utc(value, str(info.field_name))

    @field_validator("baseline_checksum_sha256", "report_checksum_sha256", mode="before")
    @classmethod
    def _v_rshas(cls, value: object, info: Any) -> str:
        return _m_sha256(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_rep(self) -> MonitoringReport:
        if self.current_window_end_utc < self.current_window_start_utc:
            raise MLMonitoringConfigError(
                "current_window_end_utc cannot precede current_window_start_utc."
            )
        if DataOrigin.SYNTHETIC in self.source_data_origins and not self.is_synthetic_data:
            raise MLMonitoringConfigError(
                "MonitoringReport with DataOrigin.SYNTHETIC must keep is_synthetic_data=True."
            )
        return self

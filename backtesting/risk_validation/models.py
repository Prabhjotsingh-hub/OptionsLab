"""Immutable Pydantic v2 domain models for Phase 10.9 empirical VaR & ES backtesting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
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

from backtesting.analytics.models import MetricValue
from backtesting.risk_validation._common import (
    MAX_CONFIDENCE_LEVELS,
    MAX_MODEL_COMPARISONS,
    MAX_RISK_FOLDS,
    MAX_RISK_OBSERVATIONS,
    freeze_risk_metadata,
    isolated_risk_backtest_decimal_context,
    validate_risk_bool,
    validate_risk_confidence,
    validate_risk_currency,
    validate_risk_decimal,
    validate_risk_id,
    validate_risk_int,
    validate_risk_optional_id,
    validate_risk_positive_decimal,
    validate_risk_utc,
)
from backtesting.risk_validation.enums import (
    BaselTrafficLightZone,
    CalibrationVerdict,
    OverlappingHorizonPolicy,
    RealizedLossBasis,
    RiskBacktestWarningCode,
    RiskExclusionReason,
)
from backtesting.risk_validation.exceptions import (
    RiskBacktestResourceLimitError,
    RiskBacktestValidationError,
)
from backtesting.validation.models import MultipleTestingSummary
from core.enums import DataQualityStatus, RiskMethodology
from core.models.risk import RiskHorizon

__all__ = [
    "AcerbiSzekelyZ1Result",
    "AcerbiSzekelyZ2Result",
    "AlignedRiskSeries",
    "BaselTrafficLightResult",
    "BreachClusteringSummary",
    "ChristoffersenIndependenceResult",
    "ConditionalCoverageResult",
    "ESCalibrationResult",
    "EmpiricalRiskValidationReport",
    "ExcludedRiskObservation",
    "FoldRiskValidationResult",
    "KupiecPOFResult",
    "McNeilFreyResult",
    "ModelComparisonResult",
    "ModelComparisonRow",
    "RealizedLossRecord",
    "RiskForecastRecord",
    "RiskObservationPair",
    "RollingBreachWindowPoint",
    "VaRBacktestResult",
    "WalkForwardRiskEvaluationResult",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")


def _empty_meta() -> Mapping[str, str]:
    return MappingProxyType({})


def _validate_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = validate_risk_id(value, field_name).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise RiskBacktestValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise RiskBacktestValidationError(f"{field_name} must be a {enum_cls.__name__} enum or str.")


class RiskForecastRecord(BaseModel):
    """Canonical finite-horizon VaR & ES forecast point recorded prior to outcome realization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    forecast_id: str
    model_id: str
    methodology: RiskMethodology
    currency: str
    confidence_level: Decimal
    horizon: RiskHorizon
    forecast_timestamp_utc: datetime
    target_start_utc: datetime
    target_end_utc: datetime
    available_at_utc: datetime
    var_loss: Decimal
    expected_shortfall_loss: Decimal
    baseline_portfolio_value: Decimal | None = None
    predictive_std_dev: Decimal | None = None
    horizon_pnl_basis: RealizedLossBasis = RealizedLossBasis.HYPOTHETICAL_CLEAN
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    source_artifact_id: str | None = None
    metadata: Mapping[str, str] = Field(default_factory=_empty_meta)

    @field_validator("forecast_id", "model_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_risk_id(value, str(info.field_name))

    @field_validator("source_artifact_id", mode="before")
    @classmethod
    def _val_opt_id(cls, value: object) -> str | None:
        return validate_risk_optional_id(value, "source_artifact_id")

    @field_validator("methodology", mode="before")
    @classmethod
    def _val_method(cls, value: object) -> RiskMethodology:
        return _validate_enum(value, RiskMethodology, "methodology")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_risk_currency(value, "currency")

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _val_alpha(cls, value: object) -> Decimal:
        return validate_risk_confidence(value, "confidence_level")

    @field_validator("horizon", mode="before")
    @classmethod
    def _val_horizon(cls, value: object) -> RiskHorizon:
        if not isinstance(value, RiskHorizon):
            raise RiskBacktestValidationError("horizon must be RiskHorizon.")
        return value

    @field_validator(
        "forecast_timestamp_utc",
        "target_start_utc",
        "target_end_utc",
        "available_at_utc",
        mode="before",
    )
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_risk_utc(value, str(info.field_name))

    @field_validator("var_loss", "expected_shortfall_loss", mode="before")
    @classmethod
    def _val_signed(cls, value: object, info: Any) -> Decimal:
        return validate_risk_decimal(value, str(info.field_name))

    @field_validator("baseline_portfolio_value", mode="before")
    @classmethod
    def _val_opt_dec(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_risk_decimal(value, "baseline_portfolio_value")

    @field_validator("predictive_std_dev", mode="before")
    @classmethod
    def _val_opt_pos(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_risk_positive_decimal(value, "predictive_std_dev")

    @field_validator("horizon_pnl_basis", mode="before")
    @classmethod
    def _val_basis(cls, value: object) -> RealizedLossBasis:
        return _validate_enum(value, RealizedLossBasis, "horizon_pnl_basis")

    @field_validator("quality_status", mode="before")
    @classmethod
    def _val_qual(cls, value: object) -> DataQualityStatus:
        return _validate_enum(value, DataQualityStatus, "quality_status")

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta(cls, value: object) -> Mapping[str, str]:
        return freeze_risk_metadata(value, "metadata")

    @field_serializer("metadata")
    def _ser_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _val_forecast_invariants(self) -> RiskForecastRecord:
        if self.target_end_utc <= self.target_start_utc:
            raise RiskBacktestValidationError(
                f"Forecast '{self.forecast_id}': target_end_utc must be strictly > "
                "target_start_utc."
            )
        if self.available_at_utc > self.forecast_timestamp_utc:
            raise RiskBacktestValidationError(
                f"Forecast '{self.forecast_id}': input data available_at_utc "
                "cannot post-date forecast_timestamp_utc."
            )
        if self.forecast_timestamp_utc > self.target_start_utc:
            raise RiskBacktestValidationError(
                f"Forecast '{self.forecast_id}': forecast_timestamp_utc cannot post-date "
                "target_start_utc."
            )
        if self.expected_shortfall_loss < self.var_loss:
            raise RiskBacktestValidationError(
                f"Forecast '{self.forecast_id}': expected_shortfall_loss "
                f"({self.expected_shortfall_loss}) cannot be less than var_loss ({self.var_loss})."
            )
        object.__setattr__(self, "metadata", freeze_risk_metadata(self.metadata, "metadata"))
        return self


class RealizedLossRecord(BaseModel):
    """Canonical realized horizon loss observation (`loss = -pnl`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_id: str
    currency: str
    target_start_utc: datetime
    target_end_utc: datetime
    outcome_available_at_utc: datetime
    realized_pnl: Decimal
    realized_loss: Decimal
    loss_basis: RealizedLossBasis = RealizedLossBasis.HYPOTHETICAL_CLEAN
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    source_artifact_id: str | None = None
    metadata: Mapping[str, str] = Field(default_factory=_empty_meta)

    @field_validator("observation_id", mode="before")
    @classmethod
    def _val_oid(cls, value: object) -> str:
        return validate_risk_id(value, "observation_id")

    @field_validator("source_artifact_id", mode="before")
    @classmethod
    def _val_src(cls, value: object) -> str | None:
        return validate_risk_optional_id(value, "source_artifact_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_risk_currency(value, "currency")

    @field_validator(
        "target_start_utc", "target_end_utc", "outcome_available_at_utc", mode="before"
    )
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_risk_utc(value, str(info.field_name))

    @field_validator("realized_pnl", "realized_loss", mode="before")
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_risk_decimal(value, str(info.field_name))

    @field_validator("loss_basis", mode="before")
    @classmethod
    def _val_basis(cls, value: object) -> RealizedLossBasis:
        return _validate_enum(value, RealizedLossBasis, "loss_basis")

    @field_validator("quality_status", mode="before")
    @classmethod
    def _val_qual(cls, value: object) -> DataQualityStatus:
        return _validate_enum(value, DataQualityStatus, "quality_status")

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta(cls, value: object) -> Mapping[str, str]:
        return freeze_risk_metadata(value, "metadata")

    @field_serializer("metadata")
    def _ser_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _val_outcome_invariants(self) -> RealizedLossRecord:
        if self.target_end_utc <= self.target_start_utc:
            raise RiskBacktestValidationError(
                f"RealizedLossRecord '{self.observation_id}': target_end_utc must be > "
                "target_start_utc."
            )
        if self.outcome_available_at_utc < self.target_end_utc:
            raise RiskBacktestValidationError(
                f"RealizedLossRecord '{self.observation_id}': outcome_available_at_utc "
                "cannot precede target_end_utc."
            )
        with isolated_risk_backtest_decimal_context():
            if self.realized_loss != -self.realized_pnl:
                raise RiskBacktestValidationError(
                    f"RealizedLossRecord '{self.observation_id}': realized_loss "
                    f"({self.realized_loss}) must equal -realized_pnl ({-self.realized_pnl})."
                )
        object.__setattr__(self, "metadata", freeze_risk_metadata(self.metadata, "metadata"))
        return self


class RiskObservationPair(BaseModel):
    """Causally aligned forecast-vs-realized-loss pair with deterministic breach flags."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    forecast: RiskForecastRecord
    outcome: RealizedLossRecord
    is_breach: bool
    is_boundary_equality: bool
    exceedance_over_var: Decimal
    loss_minus_es: Decimal

    @field_validator("is_breach", "is_boundary_equality", mode="before")
    @classmethod
    def _val_flags(cls, value: object, info: Any) -> bool:
        return validate_risk_bool(value, str(info.field_name))

    @field_validator("exceedance_over_var", "loss_minus_es", mode="before")
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_risk_decimal(value, str(info.field_name))

    @model_validator(mode="after")
    def _val_pair(self) -> RiskObservationPair:
        if self.forecast.currency != self.outcome.currency:
            raise RiskBacktestValidationError("Paired forecast and outcome currencies differ.")
        if self.forecast.horizon_pnl_basis != self.outcome.loss_basis:
            raise RiskBacktestValidationError(
                "Paired forecast horizon_pnl_basis and outcome loss_basis differ."
            )
        if (
            self.forecast.target_start_utc != self.outcome.target_start_utc
            or self.forecast.target_end_utc != self.outcome.target_end_utc
        ):
            raise RiskBacktestValidationError("Paired forecast and outcome horizons differ.")
        expected_breach = self.outcome.realized_loss > self.forecast.var_loss
        expected_eq = self.outcome.realized_loss == self.forecast.var_loss
        if self.is_breach != expected_breach:
            raise RiskBacktestValidationError("is_breach disagrees with realized_loss > var_loss.")
        if self.is_boundary_equality != expected_eq:
            raise RiskBacktestValidationError("is_boundary_equality disagrees with ==.")
        return self


class ExcludedRiskObservation(BaseModel):
    """Audit record documenting an excluded forecast or outcome during alignment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_id: str
    reason: RiskExclusionReason
    detail: str

    @field_validator("record_id", "detail", mode="before")
    @classmethod
    def _val_text(cls, value: object, info: Any) -> str:
        return validate_risk_id(value, str(info.field_name), max_length=512)

    @field_validator("reason", mode="before")
    @classmethod
    def _val_reason(cls, value: object) -> RiskExclusionReason:
        return _validate_enum(value, RiskExclusionReason, "reason")


class AlignedRiskSeries(BaseModel):
    """Chronologically ordered, causally aligned `(forecast, outcome)` evaluation series."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    methodology: RiskMethodology
    currency: str
    confidence_level: Decimal
    horizon: RiskHorizon
    horizon_pnl_basis: RealizedLossBasis
    overlapping_policy: OverlappingHorizonPolicy
    has_overlapping_horizons: bool
    overlap_pair_count: int
    retained_pairs: tuple[RiskObservationPair, ...]
    excluded_records: tuple[ExcludedRiskObservation, ...] = ()
    warnings: tuple[RiskBacktestWarningCode, ...] = ()
    series_sha256: str

    @field_validator("model_id", "series_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_risk_id(value, str(info.field_name))

    @field_validator("methodology", mode="before")
    @classmethod
    def _val_method(cls, value: object) -> RiskMethodology:
        return _validate_enum(value, RiskMethodology, "methodology")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_risk_currency(value, "currency")

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _val_alpha(cls, value: object) -> Decimal:
        return validate_risk_confidence(value, "confidence_level")

    @field_validator("horizon", mode="before")
    @classmethod
    def _val_horizon(cls, value: object) -> RiskHorizon:
        if not isinstance(value, RiskHorizon):
            raise RiskBacktestValidationError("horizon must be RiskHorizon.")
        return value

    @field_validator("horizon_pnl_basis", mode="before")
    @classmethod
    def _val_basis(cls, value: object) -> RealizedLossBasis:
        return _validate_enum(value, RealizedLossBasis, "horizon_pnl_basis")

    @field_validator("overlapping_policy", mode="before")
    @classmethod
    def _val_ov_pol(cls, value: object) -> OverlappingHorizonPolicy:
        return _validate_enum(value, OverlappingHorizonPolicy, "overlapping_policy")

    @field_validator("has_overlapping_horizons", mode="before")
    @classmethod
    def _val_ov_flag(cls, value: object) -> bool:
        return validate_risk_bool(value, "has_overlapping_horizons")

    @field_validator("overlap_pair_count", mode="before")
    @classmethod
    def _val_ov_cnt(cls, value: object) -> int:
        return validate_risk_int(value, "overlap_pair_count", minimum=0)

    @field_validator("retained_pairs", mode="before")
    @classmethod
    def _val_pairs(cls, value: object) -> tuple[RiskObservationPair, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskBacktestValidationError("retained_pairs must be a sequence.")
        raw = tuple(value)
        if len(raw) > MAX_RISK_OBSERVATIONS:
            raise RiskBacktestResourceLimitError(
                f"retained_pairs ({len(raw)}) exceeds max ({MAX_RISK_OBSERVATIONS})."
            )
        return raw


class KupiecPOFResult(BaseModel):
    """Kupiec Proportion of Failures (unconditional coverage) likelihood-ratio result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int
    breach_count: int
    expected_breach_count: Decimal
    expected_breach_rate: Decimal
    empirical_breach_rate: Decimal
    wilson_ci_low: Decimal
    wilson_ci_high: Decimal
    binomial_two_sided_pvalue: MetricValue
    lr_uc: MetricValue
    p_value: MetricValue
    significance_level: Decimal
    rejected_null: bool | None = None
    low_power_warning: bool = False


class ChristoffersenIndependenceResult(BaseModel):
    """Christoffersen first-order Markov transition independence test result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transition_count: int
    n00: int
    n01: int
    n10: int
    n11: int
    pi_0: MetricValue
    pi_1: MetricValue
    pi_unconditional: MetricValue
    lr_ind: MetricValue
    p_value: MetricValue
    significance_level: Decimal
    rejected_null: bool | None = None


class ConditionalCoverageResult(BaseModel):
    """Christoffersen joint Conditional Coverage (`LR_cc = LR_uc + LR_ind`) result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lr_cc: MetricValue
    p_value: MetricValue
    significance_level: Decimal
    rejected_null: bool | None = None
    used_unconditional_fallback: bool = False
    active_p_value: Decimal | None = None


class BaselTrafficLightResult(BaseModel):
    """Basel market-risk exception traffic light classification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int
    breach_count: int
    confidence_level: Decimal
    zone: BaselTrafficLightZone
    cumulative_probability_lt_breach: Decimal
    cumulative_probability_le_breach: Decimal
    is_standard_250_99_rule: bool
    green_max_breaches: int
    yellow_max_breaches: int


class BreachClusteringSummary(BaseModel):
    """Inter-exceedance duration & breach clustering diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    breach_count: int
    consecutive_breach_pairs: int
    max_consecutive_breaches: int
    inter_breach_durations: tuple[int, ...] = ()
    mean_inter_breach_duration: MetricValue
    min_inter_breach_duration: int | None = None
    max_inter_breach_duration: int | None = None
    breach_cluster_ratio: MetricValue


class RollingBreachWindowPoint(BaseModel):
    """Single rolling-window breach rate snapshot along the evaluation timeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_end_utc: datetime
    window_observations: int
    window_breaches: int
    rolling_breach_rate: Decimal
    expected_breach_rate: Decimal


class VaRBacktestResult(BaseModel):
    """Complete VaR backtesting evaluation suite at a single confidence/horizon."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    methodology: RiskMethodology
    currency: str
    confidence_level: Decimal
    horizon: RiskHorizon
    horizon_pnl_basis: RealizedLossBasis
    sample_count: int
    non_overlapping_sample_count: int
    breach_count: int
    boundary_equality_count: int
    mean_var_loss: Decimal
    mean_realized_loss: Decimal
    mean_quantile_tick_loss: Decimal
    kupiec: KupiecPOFResult
    christoffersen_ind: ChristoffersenIndependenceResult
    conditional_coverage: ConditionalCoverageResult
    traffic_light: BaselTrafficLightResult
    clustering: BreachClusteringSummary
    rolling_windows: tuple[RollingBreachWindowPoint, ...] = ()
    inference_suppressed_due_to_overlap: bool = False
    verdict: CalibrationVerdict
    warnings: tuple[RiskBacktestWarningCode, ...] = ()


class McNeilFreyResult(BaseModel):
    """McNeil-Frey (2000) standardized tail exceedance residual calibration test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exceedance_count: int
    min_exceedances_required: int
    used_fallback_scale: bool
    mean_raw_residual: MetricValue
    mean_standardized_residual: MetricValue
    std_standardized_residual: MetricValue
    t_statistic: MetricValue
    two_sided_normal_pvalue: MetricValue
    one_sided_underestimation_pvalue: MetricValue
    bootstrap_two_sided_pvalue: MetricValue
    bootstrap_one_sided_pvalue: MetricValue
    bootstrap_resamples: int
    significance_level: Decimal
    rejected_null: bool | None = None


class AcerbiSzekelyZ1Result(BaseModel):
    """Acerbi-Szekely (2014) conditional Expected Shortfall direct test `Z_1`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exceedance_count: int
    z1_statistic: MetricValue
    bootstrap_one_sided_pvalue: MetricValue
    significance_level: Decimal
    non_positive_es_exceedances: int
    mean_residual_fallback: MetricValue
    rejected_null: bool | None = None


class AcerbiSzekelyZ2Result(BaseModel):
    """Acerbi-Szekely (2014) unconditional Expected Shortfall direct test `Z_2`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int
    exceedance_count: int
    z2_statistic: MetricValue
    bootstrap_one_sided_pvalue: MetricValue
    significance_level: Decimal
    non_positive_es_forecasts: int
    unconditional_residual_fallback: MetricValue
    rejected_null: bool | None = None


class ESCalibrationResult(BaseModel):
    """Combined Expected Shortfall validation & tail-severity calibration summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    methodology: RiskMethodology
    currency: str
    confidence_level: Decimal
    horizon: RiskHorizon
    sample_count: int
    exceedance_count: int
    mean_es_loss: Decimal
    mean_tail_loss_given_breach: MetricValue
    mean_es_given_breach: MetricValue
    mean_tail_excess_over_es: MetricValue
    tail_severity_ratio_es: MetricValue
    tail_severity_ratio_var: MetricValue
    mcneil_frey: McNeilFreyResult
    acerbi_szekely_z1: AcerbiSzekelyZ1Result
    acerbi_szekely_z2: AcerbiSzekelyZ2Result
    verdict: CalibrationVerdict
    warnings: tuple[RiskBacktestWarningCode, ...] = ()


class ModelComparisonRow(BaseModel):
    """Single candidate risk model evaluation summary row inside a model comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int
    model_id: str
    methodology: RiskMethodology
    confidence_level: Decimal
    sample_count: int
    breach_count: int
    empirical_breach_rate: Decimal
    expected_breach_rate: Decimal
    mean_var_loss: Decimal
    mean_es_loss: Decimal
    mean_quantile_tick_loss: Decimal
    conservatism_excess_ratio: MetricValue
    var_verdict: CalibrationVerdict
    es_verdict: CalibrationVerdict
    kupiec_pvalue: Decimal | None = None
    cc_pvalue: Decimal | None = None
    fdr_adjusted_cc_pvalue: Decimal | None = None
    es_z2_statistic: Decimal | None = None
    traffic_light_zone: BaselTrafficLightZone
    is_statistically_calibrated: bool
    is_overconservative_zero_breach: bool
    composite_calibration_score: Decimal

    @field_validator("rank", "sample_count", "breach_count", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_risk_int(value, str(info.field_name), minimum=0)


class ModelComparisonResult(BaseModel):
    """Fair statistical & scoring comparison across competing VaR/ES methodologies."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    confidence_level: Decimal
    horizon: RiskHorizon
    horizon_pnl_basis: RealizedLossBasis
    aligned_observation_count: int
    significance_level: Decimal
    rows: tuple[ModelComparisonRow, ...]
    fdr_summary: MultipleTestingSummary
    top_calibrated_model_id: str | None = None
    warnings: tuple[RiskBacktestWarningCode, ...] = ()

    @field_validator("rows", mode="before")
    @classmethod
    def _val_rows(cls, value: object) -> tuple[ModelComparisonRow, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskBacktestValidationError("rows must be a sequence of ModelComparisonRow.")
        raw = tuple(value)
        if len(raw) == 0:
            raise RiskBacktestValidationError("rows cannot be empty.")
        if len(raw) > MAX_MODEL_COMPARISONS:
            raise RiskBacktestResourceLimitError(
                f"rows count ({len(raw)}) exceeds max ({MAX_MODEL_COMPARISONS})."
            )
        return raw


class FoldRiskValidationResult(BaseModel):
    """Strictly out-of-sample VaR & ES validation summary for one Phase 10.8 fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_index: int
    fold_id: str
    test_start_utc: datetime
    test_end_utc: datetime
    sample_count: int
    breach_count: int
    empirical_breach_rate: Decimal
    kupiec_pvalue: Decimal | None = None
    cc_pvalue: Decimal | None = None
    es_z2_statistic: Decimal | None = None
    var_verdict: CalibrationVerdict
    es_verdict: CalibrationVerdict

    @field_validator("fold_index", "sample_count", "breach_count", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_risk_int(value, str(info.field_name), minimum=0)


class WalkForwardRiskEvaluationResult(BaseModel):
    """Aggregate out-of-sample VaR & ES validation across Phase 10.8 walk-forward folds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    methodology: RiskMethodology
    currency: str
    confidence_level: Decimal
    horizon: RiskHorizon
    fold_results: tuple[FoldRiskValidationResult, ...]
    pooled_unique_sample_count: int
    pooled_unique_var_result: VaRBacktestResult
    pooled_unique_es_result: ESCalibrationResult
    fold_cc_fdr_summary: MultipleTestingSummary
    folds_rejected_raw: int
    folds_rejected_fdr: int
    excluded_overlap_observations: int
    warnings: tuple[RiskBacktestWarningCode, ...] = ()

    @field_validator("fold_results", mode="before")
    @classmethod
    def _val_folds(cls, value: object) -> tuple[FoldRiskValidationResult, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskBacktestValidationError("fold_results must be a sequence.")
        raw = tuple(value)
        if len(raw) == 0:
            raise RiskBacktestValidationError("fold_results cannot be empty.")
        if len(raw) > MAX_RISK_FOLDS:
            raise RiskBacktestResourceLimitError(
                f"fold_results ({len(raw)}) exceeds max ({MAX_RISK_FOLDS})."
            )
        return raw


class EmpiricalRiskValidationReport(BaseModel):
    """Top-level auditable Phase 10.9 empirical risk validation report with SHA-256 checksum."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_id: str
    schema_version: str
    created_at_utc: datetime
    model_id: str
    currency: str
    confidence_levels: tuple[Decimal, ...]
    horizon: RiskHorizon
    var_results: tuple[VaRBacktestResult, ...]
    es_results: tuple[ESCalibrationResult, ...]
    model_comparison: ModelComparisonResult | None = None
    walk_forward_results: tuple[WalkForwardRiskEvaluationResult, ...] = ()
    excluded_records: tuple[ExcludedRiskObservation, ...] = ()
    overall_verdict: CalibrationVerdict
    warnings: tuple[RiskBacktestWarningCode, ...] = ()
    known_limitations: tuple[str, ...]
    report_sha256: str = ""
    metadata: Mapping[str, str] = Field(default_factory=_empty_meta)

    @field_validator("report_id", "schema_version", "model_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_risk_id(value, str(info.field_name))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_risk_currency(value, "currency")

    @field_validator("created_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_risk_utc(value, "created_at_utc")

    @field_validator("confidence_levels", mode="before")
    @classmethod
    def _val_alphas(cls, value: object) -> tuple[Decimal, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskBacktestValidationError("confidence_levels must be a sequence.")
        raw = tuple(validate_risk_confidence(v, "confidence_level") for v in value)
        if not raw:
            raise RiskBacktestValidationError("confidence_levels cannot be empty.")
        if len(raw) > MAX_CONFIDENCE_LEVELS:
            raise RiskBacktestResourceLimitError(
                f"confidence_levels ({len(raw)}) exceeds max ({MAX_CONFIDENCE_LEVELS})."
            )
        return raw

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta(cls, value: object) -> Mapping[str, str]:
        return freeze_risk_metadata(value, "metadata")

    @field_serializer("metadata")
    def _ser_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

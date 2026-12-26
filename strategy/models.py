"""Immutable Pydantic v2 domain contracts for Phase 12.2 Strategy Engine & Market Context."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    FloatOperation,
    InvalidOperation,
    Overflow,
    localcontext,
)
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginRequirementSnapshot, MarginScheduleConfig
from backtesting.analytics.models import FrictionSweepComparisonResult, PerformanceAnalyticsReport
from backtesting.events.causal_view import CausalDataView
from backtesting.execution.enums import FreezeQuantityPolicy, OrderSide
from backtesting.execution.fees import TransactionCostBreakdown, VersionedFeeScheduleRegistry
from backtesting.execution.models import (
    ExecutionPolicyConfig,
    FillPricingBreakdown,
    LiquidityEvaluation,
)
from backtesting.risk_validation.models import (
    AlignedRiskSeries,
    ESCalibrationResult,
    VaRBacktestResult,
)
from backtesting.validation.enums import FoldPartitionRole
from backtesting.validation.models import (
    BlockBootstrapSummary,
    DeflatedSharpeResult,
    LeakageDiagnosticReport,
    LockedHoldoutReceipt,
    MultipleTestingSummary,
    ParameterSelectionHistory,
    TemporalObservation,
    WalkForwardSchedule,
)
from core.enums import (
    AssetCategory,
    BoundStatus,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    PositionDirection,
    ProbabilityMeasure,
    RiskMethodology,
    SettlementType,
    TradingSessionStatus,
)
from core.exceptions import DomainValidationError
from core.models.asset import UnderlyingAsset
from core.models.covariance import AlignedFactorReturns, CovarianceMatrixSpec
from core.models.market_data import HistoricalOHLCVSeries, OptionChainSnapshot, UnderlyingQuote
from core.models.option import OptionContract
from core.models.portfolio import Portfolio
from core.models.portfolio_risk import (
    PortfolioHistoricalVarConfig,
    PortfolioMonteCarloConfig,
    PortfolioParametricVarConfig,
)
from core.models.portfolio_stress import PortfolioStressScenario, StressScenarioSet
from core.models.portfolio_valuation import PortfolioMarketSnapshot
from core.models.risk import RiskHorizon, StrategyGreeksSummary
from core.models.scenario import ScenarioGridResult
from core.models.strategy import Strategy
from core.models.strategy_payoff import StrategyPayoffReport
from core.models.volatility import VolatilitySkewResult, VolatilitySurface
from core.validators import (
    calculation_decimal_context,
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_optional_non_negative_decimal,
    validate_positive_decimal,
    validate_strict_date,
    validate_utc_timestamp,
)
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import (
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.historical.storage import HistoricalRepository
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentRegistry
from market_data.policies import StalenessPolicy
from ml.calibration.models import CalibratedForecastOutput
from ml.forecasting.enums import ForecastStatus
from ml.monitoring.enums import MonitoringAlertSeverity
from ml.monitoring.models import MonitoringReport
from ml.regimes.enums import CanonicalRegimeLabel
from ml.regimes.models import RegimeInferenceResult
from ml.registry.enums import ModelLifecycleState
from ml.registry.models import ModelVersionRecord
from ml.targets.enums import TargetUnit
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from ml.validation.models import ComprehensiveWalkForwardReport, RobustnessSweepSummary
from strategy.enums import (
    CalibrationAvailabilityStatus,
    DecisionRootCauseCategory,
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    ExpirySelectionMode,
    ExplanationCompletenessStatus,
    LiquidityAssessmentStatus,
    MarginAssessmentStatus,
    MarketContextStatus,
    ObjectiveOptimizationDirection,
    OperatingMode,
    PayoffRiskProfile,
    PhysicalDistributionSource,
    PipelineOutcomeStatus,
    PipelineStageName,
    PipelineStageStatus,
    PortfolioBreachTransition,
    PortfolioCompatibilityStatus,
    PortfolioConstraintStatus,
    RecommendationStatus,
    RejectionReasonCode,
    StrategyBenchmarkRole,
    StrategyFamily,
    StrategySupportLevel,
    StrategyValidationVerdict,
    StrikeSelectionMode,
    TriggerComparisonOperator,
    ValidationDimension,
    ValidationEvidenceStatus,
    WeightCalibrationStatus,
)
from strategy.exceptions import (
    StrategyConstructionError,
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyEvaluationError,
    StrategyPortfolioError,
    StrategyRankingError,
    StrategyResourceLimitError,
    StrategyValidationError,
)

MAX_CHAIN_QUOTES_PER_UNIVERSE: int = 5_000
MAX_MODEL_PROVENANCE_ENTRIES: int = 32
MAX_STRATEGY_TEXT_LENGTH: int = 512
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_ZERO = Decimal("0")
_ONE = Decimal("1")

__all__ = [
    "MAX_CHAIN_QUOTES_PER_UNIVERSE",
    "MAX_MODEL_PROVENANCE_ENTRIES",
    "MAX_STRATEGY_TEXT_LENGTH",
    "STRATEGY_SCHEMA_VERSION",
    "BenchmarkDifferentialResult",
    "CalibrationEvidenceSpec",
    "CandidateEligibilityDecision",
    "CandidateGenerationResult",
    "CapitalAndRiskSummary",
    "CashSecuredPutCollateralSpec",
    "ChainContractQuote",
    "ChainQuoteUniverse",
    "CostAndFrictionSummary",
    "EligibilityExplanationSection",
    "EvaluationExplanationSection",
    "ExpirySelectionConfig",
    "ForecastDistributionInput",
    "IncrementalExposureDelta",
    "InvalidationTrigger",
    "MarketContextSnapshot",
    "MeasuredMetricValue",
    "ModelProvenanceSummary",
    "ObjectiveValueRecord",
    "ParetoObjectiveVector",
    "ParetoRankingExplanationSection",
    "PortfolioCapitalMarginImpact",
    "PortfolioExposureSummary",
    "PortfolioImpactAssessment",
    "PortfolioImpactBatchResult",
    "PortfolioLimitCheckRecord",
    "PortfolioOverlayConfig",
    "PortfolioOverlayExplanationSection",
    "PortfolioStressImpactSummary",
    "PortfolioTailRiskMethodImpact",
    "ProbabilityMeasureMetadata",
    "ProvenanceAttestation",
    "RankedStrategyEntry",
    "RankingWeightSpec",
    "RecommendationEligibilityResult",
    "RepositoryDataAvailabilityReport",
    "RiskNeutralBenchmarkProxy",
    "SpreadStressScenarioRecord",
    "StrategyArchetypeSpec",
    "StrategyCandidateExplanation",
    "StrategyCandidateSpec",
    "StrategyEngineConfig",
    "StrategyEvaluationBatchResult",
    "StrategyEvaluationConfig",
    "StrategyEvaluationMetrics",
    "StrategyExplanationConfig",
    "StrategyExplanationReport",
    "StrategyFreshnessConfig",
    "StrategyGenerationConfig",
    "StrategyLegSpec",
    "StrategyLegTemplate",
    "StrategyPipelineRequest",
    "StrategyPipelineResult",
    "StrategyPipelineStageRecord",
    "StrategyRankingAndSelectionResult",
    "StrategyRankingConfig",
    "StrategyRejectionExplanation",
    "StrategyRejectionRecord",
    "StrategyScoreBreakdown",
    "StrategyValidationConfig",
    "StrategyValidationReport",
    "StrategyValidationRequest",
    "StrikeSelectionConfig",
    "ValidationDimensionRecord",
    "VolatilitySurfaceSummary",
    "canonical_strategy_json_dumps",
    "compute_strategy_pipeline_result_checksum",
    "compute_strategy_sha256",
    "compute_strategy_validation_report_checksum",
]

STRATEGY_SCHEMA_VERSION: str = "1.0.0"

_BLOCKED_CONTEXT_STATUSES: frozenset[MarketContextStatus] = frozenset(
    {
        MarketContextStatus.BLOCKED_STALE_DATA,
        MarketContextStatus.BLOCKED_MISSING_CHAIN,
        MarketContextStatus.BLOCKED_CAUSALITY,
        MarketContextStatus.BLOCKED_SESSION_HALTED,
    }
)


def _s_text(value: object, field_name: str, *, max_len: int = MAX_STRATEGY_TEXT_LENGTH) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except DomainValidationError as exc:
        raise StrategyValidationError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise StrategyValidationError(
            f"{field_name} length ({len(cleaned)}) exceeds maximum ({max_len})."
        )
    return cleaned


def _s_opt_text(
    value: object,
    field_name: str,
    *,
    max_len: int = MAX_STRATEGY_TEXT_LENGTH,
) -> str | None:
    if value is None:
        return None
    return _s_text(value, field_name, max_len=max_len)


def _s_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise StrategyValidationError(f"{field_name} must be a bool.")
    return value


def _s_int(value: object, field_name: str, *, minimum: int = 0, maximum: int = 10_000_000) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise StrategyValidationError(f"{field_name} must be an integer.")
    if value < minimum or value > maximum:
        raise StrategyValidationError(
            f"{field_name} must lie in [{minimum}, {maximum}]; got {value}."
        )
    return value


def _s_dec(value: object, field_name: str) -> Decimal:
    try:
        return coerce_strict_decimal(value, field_name)
    except DomainValidationError as exc:
        raise StrategyValidationError(str(exc)) from exc


def _s_pos_dec(value: object, field_name: str) -> Decimal:
    try:
        return validate_positive_decimal(value, field_name)
    except DomainValidationError as exc:
        raise StrategyValidationError(str(exc)) from exc


def _s_non_neg_dec(value: object, field_name: str) -> Decimal:
    try:
        return validate_non_negative_decimal(value, field_name)
    except DomainValidationError as exc:
        raise StrategyValidationError(str(exc)) from exc


def _s_opt_non_neg_dec(value: object, field_name: str) -> Decimal | None:
    try:
        return validate_optional_non_negative_decimal(value, field_name)
    except DomainValidationError as exc:
        raise StrategyValidationError(str(exc)) from exc


def _s_utc(value: object, field_name: str) -> datetime:
    try:
        return validate_utc_timestamp(value, field_name)
    except DomainValidationError as exc:
        raise StrategyValidationError(str(exc)) from exc


def _s_opt_utc(value: object, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _s_utc(value, field_name)


def _s_sha256(value: object, field_name: str) -> str:
    cleaned = _s_text(value, field_name, max_len=64)
    if not _SHA256_PATTERN.match(cleaned):
        raise StrategyValidationError(f"{field_name} must be a 64-character lowercase SHA-256 hex.")
    return cleaned


def _s_enum[StrEnumT: StrEnum](
    value: object, enum_cls: type[StrEnumT], field_name: str
) -> StrEnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, Enum):
        raise StrategyValidationError(
            f"{field_name} must be {enum_cls.__name__}, not {type(value).__name__}."
        )
    if isinstance(value, str):
        cleaned = _s_text(value, field_name, max_len=96).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise StrategyValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise StrategyValidationError(f"{field_name} must be {enum_cls.__name__}.")


def _s_currency(value: object, field_name: str) -> str:
    try:
        return validate_currency_code(value, field_name)
    except DomainValidationError as exc:
        raise StrategyValidationError(str(exc)) from exc


def _s_seq(value: object, field_name: str, *, max_items: int) -> tuple[object, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise StrategyValidationError(f"{field_name} must be a sequence.")
    items = tuple(value)
    if len(items) > max_items:
        raise StrategyResourceLimitError(
            f"{field_name} length ({len(items)}) exceeds maximum ({max_items})."
        )
    return items


def _json_default(obj: object) -> Any:
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise StrategyValidationError(
                f"Cannot serialize non-finite Decimal '{obj}' to canonical JSON."
            )
        return "0" if obj == _ZERO else str(obj)
    if isinstance(obj, datetime):
        if obj.tzinfo is None or obj.tzinfo.utcoffset(obj) is None:
            raise StrategyValidationError(
                "Canonical strategy JSON serialization forbids naive datetimes."
            )
        return obj.astimezone(UTC).isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, StrEnum):
        return obj.value
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    raise TypeError(f"Unsupported JSON serialization type: {type(obj).__name__}.")


def canonical_strategy_json_dumps(payload: object) -> str:
    """Serialize validated strategy metadata into canonical deterministic JSON."""
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=_json_default,
        )
    except ValueError as exc:
        raise StrategyValidationError(
            f"Canonical strategy JSON serialization rejected non-finite or invalid value: {exc}"
        ) from exc


def compute_strategy_sha256(payload: object) -> str:
    """Compute canonical SHA-256 hex digest over normalized immutable payloads."""
    raw = canonical_strategy_json_dumps(payload).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class StrategyFreshnessConfig(BaseModel):
    """Dual-feed quote staleness, forecast age, and session enforcement policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying_staleness: StalenessPolicy
    chain_staleness: StalenessPolicy
    max_forecast_age_seconds: int = 86_400
    max_monitoring_age_seconds: int = 604_800
    require_regular_session_for_live: bool = True
    require_two_sided_l1_for_live: bool = True

    @field_validator("max_forecast_age_seconds", "max_monitoring_age_seconds", mode="before")
    @classmethod
    def _v_mfa(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=1, maximum=31_536_000)

    @field_validator(
        "require_regular_session_for_live",
        "require_two_sided_l1_for_live",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))


class ModelProvenanceSummary(BaseModel):
    """Governance & empirical validation summary for one ML model consumed by strategy/."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_key: str
    model_id: str
    version_id: str
    lifecycle_state: ModelLifecycleState
    is_synthetic_data: bool
    source_data_origins: tuple[DataOrigin, ...] = ()
    validation_report_id: str | None = None
    validation_verdict: ValidationVerdict | None = None
    empirical_status: EmpiricalValidationStatus | None = None
    monitoring_report_id: str | None = None
    monitoring_status: MonitoringAlertSeverity | None = None
    monitoring_as_of_utc: datetime | None = None
    is_live_trading_authorized: bool = False

    @field_validator("target_key", "model_id", "version_id", mode="before")
    @classmethod
    def _v_req_ids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=128)

    @field_validator("validation_report_id", "monitoring_report_id", mode="before")
    @classmethod
    def _v_opt_ids(cls, value: object, info: Any) -> str | None:
        return _s_opt_text(value, str(info.field_name), max_len=128)

    @field_validator("lifecycle_state", mode="before")
    @classmethod
    def _v_lc(cls, value: object) -> ModelLifecycleState:
        return _s_enum(value, ModelLifecycleState, "lifecycle_state")

    @field_validator("is_synthetic_data", "is_live_trading_authorized", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_origs(cls, value: object) -> tuple[DataOrigin, ...]:
        raw = _s_seq(value, "source_data_origins", max_items=16)
        deduped = {_s_enum(item, DataOrigin, "source_data_origins") for item in raw}
        return tuple(sorted(deduped, key=lambda o: o.value))

    @field_validator("validation_verdict", mode="before")
    @classmethod
    def _v_verdict(cls, value: object) -> ValidationVerdict | None:
        if value is None:
            return None
        return _s_enum(value, ValidationVerdict, "validation_verdict")

    @field_validator("empirical_status", mode="before")
    @classmethod
    def _v_emp(cls, value: object) -> EmpiricalValidationStatus | None:
        if value is None:
            return None
        return _s_enum(value, EmpiricalValidationStatus, "empirical_status")

    @field_validator("monitoring_status", mode="before")
    @classmethod
    def _v_mon(cls, value: object) -> MonitoringAlertSeverity | None:
        if value is None:
            return None
        return _s_enum(value, MonitoringAlertSeverity, "monitoring_status")

    @field_validator("monitoring_as_of_utc", mode="before")
    @classmethod
    def _v_mts(cls, value: object) -> datetime | None:
        return _s_opt_utc(value, "monitoring_as_of_utc")

    @model_validator(mode="after")
    def _v_provenance_invariants(self) -> ModelProvenanceSummary:
        if self.is_live_trading_authorized:
            raise StrategyDataProvenanceError(
                "Phase 12 ModelProvenanceSummary never authorizes live trading."
            )
        if DataOrigin.SYNTHETIC in self.source_data_origins and not self.is_synthetic_data:
            raise StrategyDataProvenanceError(
                "ModelProvenanceSummary with DataOrigin.SYNTHETIC must keep is_synthetic_data=True."
            )
        if not self.is_synthetic_data and DataOrigin.OBSERVED not in self.source_data_origins:
            raise StrategyDataProvenanceError(
                "Non-synthetic ModelProvenanceSummary requires DataOrigin.OBSERVED provenance."
            )
        if self.is_synthetic_data and (
            self.empirical_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            or self.validation_verdict == ValidationVerdict.PASS
        ):
            raise StrategyDataProvenanceError(
                "Synthetic model provenance cannot claim empirical validation or PASS verdict."
            )
        if not self.is_synthetic_data and (
            self.validation_verdict == ValidationVerdict.SYNTHETIC_FIXTURE_ONLY
            or self.empirical_status == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        ):
            raise StrategyDataProvenanceError(
                "Non-synthetic ModelProvenanceSummary conflicts with SYNTHETIC_FIXTURE_ONLY status."
            )
        if self.validation_verdict is not None and self.validation_report_id is None:
            raise StrategyDataProvenanceError(
                "validation_verdict requires non-None validation_report_id."
            )
        mon_flags = (
            self.monitoring_report_id is None,
            self.monitoring_status is None,
            self.monitoring_as_of_utc is None,
        )
        if not all(mon_flags) and any(mon_flags):
            raise StrategyValidationError(
                "monitoring_report_id, monitoring_status, and monitoring_as_of_utc must "
                "either all be populated or all be None."
            )
        return self


class ProvenanceAttestation(BaseModel):
    """Weakest-link provenance attestation propagated across every MarketContextSnapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    empirical_validation_status: EmpiricalValidationStatus
    model_provenance_by_target: Mapping[str, ModelProvenanceSummary] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    observed_at_utc: datetime
    available_at_utc: datetime
    as_of_utc: datetime
    staleness_seconds: Decimal
    is_live_trading_authorized: bool = False

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        items = _s_seq(value, "data_origins", max_items=16)
        if not items:
            raise StrategyDataProvenanceError(
                "ProvenanceAttestation requires at least one EpistemicOriginTag."
            )
        unique = {_s_enum(x, EpistemicOriginTag, "data_origins") for x in items}
        return tuple(sorted(unique, key=lambda o: o.value))

    @field_validator("empirical_validation_status", mode="before")
    @classmethod
    def _v_emp_stat(cls, value: object) -> EmpiricalValidationStatus:
        return _s_enum(value, EmpiricalValidationStatus, "empirical_validation_status")

    @field_validator("is_synthetic", "is_live_trading_authorized", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("model_provenance_by_target", mode="before")
    @classmethod
    def _v_mp_before(cls, value: object) -> dict[str, ModelProvenanceSummary]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise StrategyValidationError("model_provenance_by_target must be a mapping.")
        if len(value) > MAX_MODEL_PROVENANCE_ENTRIES:
            raise StrategyResourceLimitError(
                f"model_provenance_by_target exceeds max entries ({MAX_MODEL_PROVENANCE_ENTRIES})."
            )
        out: dict[str, ModelProvenanceSummary] = {}
        for key, item in sorted(value.items(), key=lambda kv: str(kv[0])):
            ck = _s_text(key, "model_provenance_by_target key", max_len=128)
            mod = (
                item
                if isinstance(item, ModelProvenanceSummary)
                else ModelProvenanceSummary.model_validate(item)
            )
            if ck != mod.target_key:
                raise StrategyValidationError(
                    f"model_provenance_by_target key '{ck}' mismatches target_key "
                    f"'{mod.target_key}'."
                )
            out[ck] = mod
        return out

    @field_validator("model_provenance_by_target", mode="after")
    @classmethod
    def _v_mp_after(
        cls, value: Mapping[str, ModelProvenanceSummary]
    ) -> Mapping[str, ModelProvenanceSummary]:
        return MappingProxyType(dict(value))

    @field_serializer("model_provenance_by_target")
    def _s_mp(self, value: Mapping[str, ModelProvenanceSummary]) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @field_validator("observed_at_utc", "available_at_utc", "as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _s_utc(value, str(info.field_name))

    @field_validator("staleness_seconds", mode="before")
    @classmethod
    def _v_stale(cls, value: object) -> Decimal:
        return _s_non_neg_dec(value, "staleness_seconds")

    @model_validator(mode="after")
    def _v_attestation_invariants(self) -> ProvenanceAttestation:
        if self.is_live_trading_authorized:
            raise StrategyDataProvenanceError(
                "ProvenanceAttestation must maintain is_live_trading_authorized=False."
            )
        if self.available_at_utc > self.as_of_utc:
            raise StrategyContextError(
                f"available_at_utc ({self.available_at_utc.isoformat()}) cannot follow "
                f"as_of_utc ({self.as_of_utc.isoformat()})."
            )
        if self.observed_at_utc > self.available_at_utc:
            raise StrategyContextError(
                f"observed_at_utc ({self.observed_at_utc.isoformat()}) cannot follow "
                f"available_at_utc ({self.available_at_utc.isoformat()})."
            )
        weakest_synthetic = EpistemicOriginTag.SYNTHETIC_TEST in self.data_origins or any(
            m.is_synthetic_data for m in self.model_provenance_by_target.values()
        )
        if weakest_synthetic and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Weakest-link provenance rule violated: SYNTHETIC_TEST origin or synthetic ML "
                "dependency requires is_synthetic=True."
            )
        if self.is_synthetic and not weakest_synthetic:
            raise StrategyDataProvenanceError(
                "ProvenanceAttestation with is_synthetic=True requires SYNTHETIC_TEST origin or "
                "a synthetic model dependency."
            )
        if (
            self.is_synthetic
            and self.empirical_validation_status
            == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        ):
            raise StrategyDataProvenanceError(
                "Synthetic ProvenanceAttestation cannot assert HISTORICAL_MARKET_DATA_EVALUATED."
            )
        if (
            not self.is_synthetic
            and self.empirical_validation_status == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        ):
            raise StrategyDataProvenanceError(
                "Non-synthetic ProvenanceAttestation cannot carry SYNTHETIC_FIXTURE_ONLY status."
            )
        if self.empirical_validation_status == (
            EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        ) and (
            not self.model_provenance_by_target
            or any(
                m.empirical_status != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
                or m.validation_verdict != ValidationVerdict.PASS
                or m.monitoring_status
                in (MonitoringAlertSeverity.CRITICAL, MonitoringAlertSeverity.UNAVAILABLE)
                for m in self.model_provenance_by_target.values()
            )
        ):
            raise StrategyDataProvenanceError(
                "ProvenanceAttestation cannot assert HISTORICAL_MARKET_DATA_EVALUATED while "
                "model_provenance_by_target is empty or any dependency lacks PASS empirical "
                "validation or healthy monitoring."
            )
        return self


class ChainContractQuote(BaseModel):
    """Normalized bridge pairing core OptionContract with Phase 10 HistoricalOptionQuote."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract: OptionContract
    canonical_record: CanonicalInstrumentRecord | None = None
    historical_quote: HistoricalOptionQuote
    quote_grade: HistoricalDataGrade
    data_quality: DataQualityStatus
    bsm_implied_vol: Decimal | None = None
    bsm_delta: Decimal | None = None

    @field_validator("quote_grade", mode="before")
    @classmethod
    def _v_grade(cls, value: object) -> HistoricalDataGrade:
        return _s_enum(value, HistoricalDataGrade, "quote_grade")

    @field_validator("data_quality", mode="before")
    @classmethod
    def _v_qual(cls, value: object) -> DataQualityStatus:
        return _s_enum(value, DataQualityStatus, "data_quality")

    @field_validator("bsm_implied_vol", mode="before")
    @classmethod
    def _v_iv(cls, value: object) -> Decimal | None:
        return _s_opt_non_neg_dec(value, "bsm_implied_vol")

    @field_validator("bsm_delta", mode="before")
    @classmethod
    def _v_delta(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        d = _s_dec(value, "bsm_delta")
        if d < Decimal("-1") or d > _ONE:
            raise StrategyValidationError(f"bsm_delta must lie in [-1, 1]; received {d}.")
        return d

    @model_validator(mode="after")
    def _v_quote_bridge(self) -> ChainContractQuote:
        if self.historical_quote.canonical_instrument_id != self.contract.contract_id:
            raise StrategyValidationError(
                "historical_quote.canonical_instrument_id does not match contract.contract_id."
            )
        if self.historical_quote.currency != self.contract.currency:
            raise StrategyValidationError(
                "historical_quote.currency does not match contract.currency."
            )
        if self.data_quality != self.historical_quote.quality_status:
            raise StrategyValidationError(
                "ChainContractQuote data_quality must match historical_quote.quality_status."
            )
        if self.bsm_delta is not None:
            if self.contract.option_type == OptionType.CALL and self.bsm_delta < _ZERO:
                raise StrategyValidationError(
                    f"CALL option bsm_delta must be in [0, 1]; received {self.bsm_delta}."
                )
            if self.contract.option_type == OptionType.PUT and self.bsm_delta > _ZERO:
                raise StrategyValidationError(
                    f"PUT option bsm_delta must be in [-1, 0]; received {self.bsm_delta}."
                )
        if self.canonical_record is not None:
            rec = self.canonical_record
            if rec.instrument_kind != InstrumentKind.OPTION:
                raise StrategyValidationError(
                    f"ChainContractQuote canonical_record must be InstrumentKind.OPTION; "
                    f"got '{rec.instrument_kind.value}'."
                )
            if rec.instrument_key != self.contract.contract_id:
                raise StrategyValidationError(
                    "canonical_record.instrument_key does not match contract.contract_id."
                )
            if rec.option_type is not None and rec.option_type != self.contract.option_type:
                raise StrategyValidationError(
                    "canonical_record.option_type conflicts with contract.option_type."
                )
            if rec.strike_price is not None and rec.strike_price != self.contract.strike_price:
                raise StrategyValidationError(
                    "canonical_record.strike_price conflicts with contract.strike_price."
                )
            if (
                rec.expiration_date is not None
                and rec.expiration_date != self.contract.expiration_date
            ):
                raise StrategyValidationError(
                    "canonical_record.expiration_date conflicts with contract.expiration_date."
                )
            if rec.multiplier is not None and rec.multiplier != self.contract.multiplier:
                raise StrategyValidationError(
                    "canonical_record.multiplier conflicts with contract.multiplier."
                )
            if rec.currency is not None and rec.currency != self.contract.currency:
                raise StrategyValidationError(
                    "canonical_record.currency conflicts with contract.currency."
                )
        return self


class ChainQuoteUniverse(BaseModel):
    """Canonical sorted quote universe derived from an option chain snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying_asset: UnderlyingAsset
    valuation_timestamp: datetime
    retrieved_at: datetime
    risk_free_rate: Decimal
    entries: tuple[ChainContractQuote, ...]
    universe_checksum_sha256: str

    @field_validator("valuation_timestamp", "retrieved_at", mode="before")
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _s_utc(value, str(info.field_name))

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _v_rate(cls, value: object) -> Decimal:
        return _s_dec(value, "risk_free_rate")

    @field_validator("entries", mode="before")
    @classmethod
    def _v_entries(cls, value: object) -> tuple[object, ...]:
        items = _s_seq(value, "entries", max_items=MAX_CHAIN_QUOTES_PER_UNIVERSE)
        if not items:
            raise StrategyValidationError("ChainQuoteUniverse requires at least one entry.")
        return items

    @field_validator("universe_checksum_sha256", mode="before")
    @classmethod
    def _v_sha(cls, value: object) -> str:
        return _s_sha256(value, "universe_checksum_sha256")

    @model_validator(mode="after")
    def _v_universe_invariants(self) -> ChainQuoteUniverse:
        if self.valuation_timestamp > self.retrieved_at:
            raise StrategyContextError("ChainQuoteUniverse valuation_timestamp > retrieved_at.")
        seen: set[str] = set()
        for entry in self.entries:
            c = entry.contract
            if c.underlying_asset_id != self.underlying_asset.asset_id:
                raise StrategyValidationError(
                    f"Entry contract '{c.contract_id}' underlying '{c.underlying_asset_id}' "
                    f"conflicts with universe '{self.underlying_asset.asset_id}'."
                )
            if c.currency != self.underlying_asset.currency:
                raise StrategyValidationError(
                    f"Entry contract '{c.contract_id}' currency '{c.currency}' conflicts with "
                    f"'{self.underlying_asset.currency}'."
                )
            if c.contract_id in seen:
                raise StrategyValidationError(
                    f"Duplicate contract_id '{c.contract_id}' in ChainQuoteUniverse."
                )
            if entry.historical_quote.available_at_utc > self.retrieved_at:
                raise StrategyContextError(
                    f"Entry quote '{c.contract_id}' available_at_utc exceeds retrieved_at."
                )
            if entry.historical_quote.observation_timestamp_utc > self.valuation_timestamp:
                raise StrategyContextError(
                    f"Entry quote '{c.contract_id}' observation_timestamp_utc exceeds "
                    "valuation_timestamp."
                )
            seen.add(c.contract_id)
        ordered = tuple(
            sorted(
                self.entries,
                key=lambda e: (
                    e.contract.expiration_date,
                    e.contract.option_type.value,
                    e.contract.strike_price,
                    e.contract.contract_id,
                ),
            )
        )
        object.__setattr__(self, "entries", ordered)
        return self


class ForecastDistributionInput(BaseModel):
    """Disambiguated Phase 11 calibrated forecast outputs routed strictly by target family."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    direction_forecast: CalibratedForecastOutput | None = None
    return_forecast: CalibratedForecastOutput | None = None
    volatility_forecast: CalibratedForecastOutput | None = None

    @model_validator(mode="after")
    def _v_routed_targets(self) -> ForecastDistributionInput:
        if (
            self.direction_forecast is None
            and self.return_forecast is None
            and self.volatility_forecast is None
        ):
            raise StrategyValidationError(
                "ForecastDistributionInput requires at least one calibrated forecast output."
            )
        inst_ids: set[str] = set()
        if self.direction_forecast is not None:
            raw = self.direction_forecast.raw_forecast
            inst_ids.add(raw.canonical_instrument_id)
            if raw.status != ForecastStatus.VALID:
                raise StrategyValidationError(
                    f"direction_forecast raw_forecast status must be VALID; got {raw.status.value}."
                )
            if raw.prediction_unit != TargetUnit.BINARY_CLASS:
                raise StrategyValidationError(
                    "direction_forecast must use TargetUnit.BINARY_CLASS."
                )
        if self.return_forecast is not None:
            raw = self.return_forecast.raw_forecast
            inst_ids.add(raw.canonical_instrument_id)
            if raw.status != ForecastStatus.VALID or raw.point_prediction is None:
                raise StrategyValidationError(
                    "return_forecast must have status=VALID and non-None point_prediction."
                )
            if raw.prediction_unit != TargetUnit.LOG_RETURN:
                raise StrategyValidationError("return_forecast must use TargetUnit.LOG_RETURN.")
        if self.volatility_forecast is not None:
            raw = self.volatility_forecast.raw_forecast
            inst_ids.add(raw.canonical_instrument_id)
            if raw.status != ForecastStatus.VALID or raw.point_prediction is None:
                raise StrategyValidationError(
                    "volatility_forecast must have status=VALID and non-None point_prediction."
                )
            if raw.prediction_unit not in (
                TargetUnit.ANNUALIZED_VOLATILITY,
                TargetUnit.LOG_VARIANCE,
                TargetUnit.ANNUALIZED_VARIANCE,
            ):
                raise StrategyValidationError(
                    "volatility_forecast must use volatility/variance TargetUnit."
                )
        if len(inst_ids) > 1:
            raise StrategyValidationError(
                "ForecastDistributionInput forecasts must share identical canonical_instrument_id."
            )
        return self


class VolatilitySurfaceSummary(BaseModel):
    """Separately computed Call and Put Phase 6 volatility summaries plus trailing HV."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying_asset_id: str
    spot_price: Decimal
    currency: str
    call_surface: VolatilitySurface | None = None
    put_surface: VolatilitySurface | None = None
    call_skew: VolatilitySkewResult | None = None
    put_skew: VolatilitySkewResult | None = None
    atm_iv_call: Decimal | None = None
    atm_iv_put: Decimal | None = None
    matched_delta_risk_reversal_25d: Decimal | None = None
    trailing_hv_20d: Decimal | None = None
    iv_minus_hv_spread: Decimal | None = None

    @field_validator("underlying_asset_id", mode="before")
    @classmethod
    def _v_txt(cls, value: object) -> str:
        return _s_text(value, "underlying_asset_id", max_len=128)

    @field_validator("currency", mode="before")
    @classmethod
    def _v_ccy(cls, value: object) -> str:
        return _s_currency(value, "currency")

    @field_validator("spot_price", mode="before")
    @classmethod
    def _v_spot(cls, value: object) -> Decimal:
        return _s_pos_dec(value, "spot_price")

    @field_validator("atm_iv_call", "atm_iv_put", "trailing_hv_20d", mode="before")
    @classmethod
    def _v_opt_non_neg(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_non_neg_dec(value, str(info.field_name))

    @field_validator("matched_delta_risk_reversal_25d", "iv_minus_hv_spread", mode="before")
    @classmethod
    def _v_opt_signed(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _s_dec(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_surface_consistency(self) -> VolatilitySurfaceSummary:
        if self.call_surface is not None:
            if self.call_surface.option_type != OptionType.CALL:
                raise StrategyValidationError("call_surface must have option_type=CALL.")
            if self.call_surface.underlying_asset_id != self.underlying_asset_id:
                raise StrategyValidationError("call_surface underlying_asset_id mismatch.")
            if self.call_surface.currency != self.currency:
                raise StrategyValidationError("call_surface currency mismatch.")
            if self.call_surface.spot_price != self.spot_price:
                raise StrategyValidationError("call_surface spot_price mismatch.")
        if self.put_surface is not None:
            if self.put_surface.option_type != OptionType.PUT:
                raise StrategyValidationError("put_surface must have option_type=PUT.")
            if self.put_surface.underlying_asset_id != self.underlying_asset_id:
                raise StrategyValidationError("put_surface underlying_asset_id mismatch.")
            if self.put_surface.currency != self.currency:
                raise StrategyValidationError("put_surface currency mismatch.")
            if self.put_surface.spot_price != self.spot_price:
                raise StrategyValidationError("put_surface spot_price mismatch.")
        if (
            self.call_surface is not None
            and self.put_surface is not None
            and self.call_surface.valuation_timestamp != self.put_surface.valuation_timestamp
        ):
            raise StrategyValidationError(
                "call_surface and put_surface must share identical valuation_timestamp."
            )
        if self.call_skew is not None:
            if self.call_skew.option_type != OptionType.CALL:
                raise StrategyValidationError("call_skew must have option_type=CALL.")
            if self.call_skew.underlying_asset_id != self.underlying_asset_id:
                raise StrategyValidationError("call_skew underlying_asset_id mismatch.")
            if self.call_skew.currency != self.currency:
                raise StrategyValidationError("call_skew currency mismatch.")
        if self.put_skew is not None:
            if self.put_skew.option_type != OptionType.PUT:
                raise StrategyValidationError("put_skew must have option_type=PUT.")
            if self.put_skew.underlying_asset_id != self.underlying_asset_id:
                raise StrategyValidationError("put_skew underlying_asset_id mismatch.")
            if self.put_skew.currency != self.currency:
                raise StrategyValidationError("put_skew currency mismatch.")
        return self


class StrategyRejectionRecord(BaseModel):
    """Structured rejection record surfacing why a context or candidate was disqualified."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    family: StrategyFamily | None = None
    reason_code: RejectionReasonCode
    detail: str
    observed_value: str | None = None
    threshold_value: str | None = None

    @field_validator("candidate_id", "detail", mode="before")
    @classmethod
    def _v_req(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=512)

    @field_validator("observed_value", "threshold_value", mode="before")
    @classmethod
    def _v_opt(cls, value: object, info: Any) -> str | None:
        return _s_opt_text(value, str(info.field_name), max_len=256)

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily | None:
        if value is None:
            return None
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("reason_code", mode="before")
    @classmethod
    def _v_code(cls, value: object) -> RejectionReasonCode:
        return _s_enum(value, RejectionReasonCode, "reason_code")


class RecommendationEligibilityResult(BaseModel):
    """Explicit gatekeeping assessment dictating whether downstream recommendations may run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_eligible_for_recommendation_generation: bool
    is_eligible_for_live_mode: bool
    research_only: bool = True
    live_trading_authorized: bool = False
    rejection_reasons: tuple[RejectionReasonCode, ...] = ()
    missing_prerequisites: tuple[str, ...] = ()
    model_evidence_notes: tuple[str, ...] = ()

    @field_validator(
        "is_eligible_for_recommendation_generation",
        "is_eligible_for_live_mode",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("rejection_reasons", mode="before")
    @classmethod
    def _v_rejs(cls, value: object) -> tuple[RejectionReasonCode, ...]:
        raw = _s_seq(value, "rejection_reasons", max_items=64)
        unique = {_s_enum(item, RejectionReasonCode, "rejection_reasons") for item in raw}
        return tuple(sorted(unique, key=lambda r: r.value))

    @field_validator("missing_prerequisites", "model_evidence_notes", mode="before")
    @classmethod
    def _v_notes(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=256) for x in raw)

    @model_validator(mode="after")
    def _v_elig_invariants(self) -> RecommendationEligibilityResult:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "Market Context Engine never authorizes live trading "
                "(live_trading_authorized=False)."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError("Phase 12 outputs must preserve research_only=True.")
        if self.rejection_reasons and self.is_eligible_for_recommendation_generation:
            raise StrategyValidationError(
                "is_eligible_for_recommendation_generation cannot be True while rejection_reasons "
                "are present."
            )
        if self.is_eligible_for_live_mode and not self.is_eligible_for_recommendation_generation:
            raise StrategyValidationError(
                "is_eligible_for_live_mode cannot be True when generation itself is ineligible."
            )
        return self


class MarketContextSnapshot(BaseModel):
    """Immutable, provenance-verified market, volatility, regime & forecast snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = STRATEGY_SCHEMA_VERSION
    context_id: str
    as_of_utc: datetime
    observed_at_utc: datetime
    available_at_utc: datetime
    operating_mode: OperatingMode
    underlying_asset: UnderlyingAsset
    spot_price: Decimal
    risk_free_rate: Decimal
    session_status: TradingSessionStatus
    underlying_quality_status: DataQualityStatus
    option_chain_digest_sha256: str | None = None
    volatility_summary: VolatilitySurfaceSummary | None = None
    regime_result: RegimeInferenceResult | None = None
    forecasts: ForecastDistributionInput | None = None
    context_status: MarketContextStatus
    eligibility: RecommendationEligibilityResult
    provenance: ProvenanceAttestation
    context_checksum_sha256: str

    @field_validator("context_id", "schema_version", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=128)

    @field_validator("as_of_utc", "observed_at_utc", "available_at_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _s_utc(value, str(info.field_name))

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator("spot_price", mode="before")
    @classmethod
    def _v_spot(cls, value: object) -> Decimal:
        return _s_pos_dec(value, "spot_price")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _v_rate(cls, value: object) -> Decimal:
        return _s_dec(value, "risk_free_rate")

    @field_validator("session_status", mode="before")
    @classmethod
    def _v_sess(cls, value: object) -> TradingSessionStatus:
        return _s_enum(value, TradingSessionStatus, "session_status")

    @field_validator("underlying_quality_status", mode="before")
    @classmethod
    def _v_uqual(cls, value: object) -> DataQualityStatus:
        return _s_enum(value, DataQualityStatus, "underlying_quality_status")

    @field_validator("option_chain_digest_sha256", mode="before")
    @classmethod
    def _v_opt_sha(cls, value: object) -> str | None:
        if value is None:
            return None
        return _s_sha256(value, "option_chain_digest_sha256")

    @field_validator("context_status", mode="before")
    @classmethod
    def _v_cstat(cls, value: object) -> MarketContextStatus:
        return _s_enum(value, MarketContextStatus, "context_status")

    @field_validator("context_checksum_sha256", mode="before")
    @classmethod
    def _v_csha(cls, value: object) -> str:
        return _s_sha256(value, "context_checksum_sha256")

    @model_validator(mode="after")
    def _v_context_invariants(self) -> MarketContextSnapshot:
        if self.observed_at_utc > self.available_at_utc:
            raise StrategyContextError("observed_at_utc cannot follow available_at_utc.")
        if self.available_at_utc > self.as_of_utc:
            raise StrategyContextError("available_at_utc cannot follow as_of_utc.")
        if (
            self.provenance.as_of_utc != self.as_of_utc
            or self.provenance.observed_at_utc != self.observed_at_utc
            or self.provenance.available_at_utc != self.available_at_utc
        ):
            raise StrategyContextError(
                "MarketContextSnapshot timestamps must match ProvenanceAttestation timestamps."
            )
        if self.volatility_summary is not None:
            vs = self.volatility_summary
            if vs.underlying_asset_id != self.underlying_asset.asset_id:
                raise StrategyContextError(
                    "volatility_summary.underlying_asset_id mismatches snapshot underlying_asset."
                )
            if vs.currency != self.underlying_asset.currency:
                raise StrategyContextError(
                    "volatility_summary.currency mismatches snapshot underlying_asset.currency."
                )
            if vs.spot_price != self.spot_price:
                raise StrategyContextError(
                    "volatility_summary.spot_price mismatches snapshot spot_price."
                )
            if vs.call_surface is not None and vs.call_surface.valuation_timestamp > self.as_of_utc:
                raise StrategyContextError(
                    "volatility_summary.call_surface.valuation_timestamp exceeds "
                    "snapshot as_of_utc."
                )
            if vs.put_surface is not None and vs.put_surface.valuation_timestamp > self.as_of_utc:
                raise StrategyContextError(
                    "volatility_summary.put_surface.valuation_timestamp exceeds snapshot as_of_utc."
                )

        ml_synth = False
        if self.regime_result is not None:
            rr = self.regime_result
            if rr.canonical_instrument_id != self.underlying_asset.asset_id:
                raise StrategyContextError(
                    "regime_result.canonical_instrument_id mismatches snapshot underlying_asset."
                )
            if not rr.is_forward_filtered:
                raise StrategyContextError(
                    "MarketContextSnapshot forbids backward-smoothed regime inferences."
                )
            if rr.inference_timestamp_utc > self.as_of_utc:
                raise StrategyContextError(
                    "Regime inference_timestamp_utc cannot exceed snapshot as_of_utc."
                )
            if rr.available_at_utc is not None and rr.available_at_utc > self.as_of_utc:
                raise StrategyContextError(
                    "Regime available_at_utc cannot exceed snapshot as_of_utc."
                )
            if (
                rr.provenance.is_synthetic_source
                or DataOrigin.SYNTHETIC in rr.provenance.source_data_origins
            ):
                ml_synth = True

        if self.forecasts is not None:
            for slot in (
                self.forecasts.direction_forecast,
                self.forecasts.return_forecast,
                self.forecasts.volatility_forecast,
            ):
                if slot is None:
                    continue
                rf = slot.raw_forecast
                if rf.canonical_instrument_id != self.underlying_asset.asset_id:
                    raise StrategyContextError(
                        f"Forecast '{rf.model_id}' instrument '{rf.canonical_instrument_id}' "
                        "mismatches snapshot underlying_asset."
                    )
                if rf.issue_timestamp_utc > self.as_of_utc:
                    raise StrategyContextError(
                        f"Forecast '{rf.model_id}' issue_timestamp_utc exceeds snapshot as_of_utc."
                    )
                if rf.feature_availability_cutoff_utc > self.as_of_utc:
                    raise StrategyContextError(
                        f"Forecast '{rf.model_id}' feature cutoff exceeds snapshot as_of_utc."
                    )
                if rf.provenance.training_cutoff_utc > self.as_of_utc:
                    raise StrategyContextError(
                        f"Forecast '{rf.model_id}' training_cutoff_utc exceeds snapshot as_of_utc."
                    )
                if slot.prediction_interval is not None and (
                    slot.prediction_interval.calibration_end_utc > self.as_of_utc
                ):
                    raise StrategyContextError(
                        f"Forecast '{rf.model_id}' calibration_end_utc exceeds snapshot as_of_utc."
                    )
                if (
                    slot.provenance.calibration_end_utc is not None
                    and slot.provenance.calibration_end_utc > self.as_of_utc
                ):
                    raise StrategyContextError(
                        f"Forecast '{rf.model_id}' provenance.calibration_end_utc exceeds "
                        "snapshot as_of_utc."
                    )
                if (
                    rf.provenance.is_synthetic_source
                    or DataOrigin.SYNTHETIC in rf.provenance.source_data_origins
                    or slot.provenance.is_synthetic_source
                    or (
                        slot.prediction_interval is not None
                        and (
                            slot.prediction_interval.is_synthetic_source
                            or DataOrigin.SYNTHETIC in slot.prediction_interval.source_data_origins
                        )
                    )
                ):
                    ml_synth = True

        if ml_synth and not self.provenance.is_synthetic:
            raise StrategyDataProvenanceError(
                "MarketContextSnapshot carries synthetic regime/forecast inputs with "
                "provenance.is_synthetic=False."
            )
        if self.operating_mode == OperatingMode.LIVE_ANALYTICAL and (
            self.provenance.is_synthetic or ml_synth
        ):
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL MarketContextSnapshot forbids synthetic data or models."
            )
        if (
            self.context_status in _BLOCKED_CONTEXT_STATUSES
            and self.eligibility.is_eligible_for_recommendation_generation
        ):
            raise StrategyValidationError(
                f"Blocked context_status '{self.context_status.value}' cannot be eligible."
            )
        if (
            self.context_status == MarketContextStatus.VALID_OBSERVED
            and self.provenance.is_synthetic
        ):
            raise StrategyDataProvenanceError(
                "VALID_OBSERVED MarketContextSnapshot cannot carry provenance.is_synthetic=True."
            )
        if (
            self.context_status == MarketContextStatus.VALID_SYNTHETIC_RESEARCH
            and not self.provenance.is_synthetic
        ):
            raise StrategyDataProvenanceError(
                "VALID_SYNTHETIC_RESEARCH requires provenance.is_synthetic=True."
            )
        if self.context_status == MarketContextStatus.VALID_OBSERVED and (
            self.option_chain_digest_sha256 is None
            or self.underlying_quality_status != DataQualityStatus.VALID
        ):
            raise StrategyValidationError(
                "VALID_OBSERVED requires non-None option_chain_digest_sha256 and VALID underlying."
            )
        if self.eligibility.is_eligible_for_live_mode and (
            self.operating_mode != OperatingMode.LIVE_ANALYTICAL
            or self.provenance.is_synthetic
            or self.context_status != MarketContextStatus.VALID_OBSERVED
            or self.underlying_quality_status != DataQualityStatus.VALID
            or self.option_chain_digest_sha256 is None
        ):
            raise StrategyDataProvenanceError(
                "is_eligible_for_live_mode=True requires LIVE_ANALYTICAL, VALID_OBSERVED, "
                "non-synthetic provenance, valid underlying quality, and option chain."
            )
        return self


class InvalidationTrigger(BaseModel):
    """Structured machine-checkable condition invalidating a recommendation or regime."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trigger_id: str
    metric_name: str
    operator: TriggerComparisonOperator
    threshold_lower: Decimal | None = None
    threshold_upper: Decimal | None = None
    expected_direction_description: str

    @field_validator("trigger_id", "metric_name", "expected_direction_description", mode="before")
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("operator", mode="before")
    @classmethod
    def _v_op(cls, value: object) -> TriggerComparisonOperator:
        return _s_enum(value, TriggerComparisonOperator, "operator")

    @field_validator("threshold_lower", "threshold_upper", mode="before")
    @classmethod
    def _v_thresh(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _s_dec(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_bounds(self) -> InvalidationTrigger:
        if self.operator in (
            TriggerComparisonOperator.OUTSIDE_RANGE,
            TriggerComparisonOperator.INSIDE_RANGE,
        ):
            if self.threshold_lower is None or self.threshold_upper is None:
                raise StrategyValidationError(
                    f"{self.operator.value} trigger requires both threshold_lower and "
                    "threshold_upper."
                )
            if self.threshold_lower >= self.threshold_upper:
                raise StrategyValidationError(
                    "Invalid range trigger: threshold_lower must be < threshold_upper."
                )
        elif (self.threshold_lower is not None) == (self.threshold_upper is not None):
            raise StrategyValidationError(
                f"{self.operator.value} trigger requires exactly one threshold bound."
            )
        return self


class RankingWeightSpec(BaseModel):
    """Explicit simplex-constrained utility weight configuration (research-traceable)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    weight_calibration_id: str
    calibration_status: WeightCalibrationStatus
    w_net_roc: Decimal
    w_tail_es: Decimal
    w_model_uncertainty: Decimal
    w_liquidity_drag: Decimal
    w_portfolio_es: Decimal

    @field_validator("weight_calibration_id", mode="before")
    @classmethod
    def _v_wid(cls, value: object) -> str:
        return _s_text(value, "weight_calibration_id", max_len=128)

    @field_validator("calibration_status", mode="before")
    @classmethod
    def _v_cs(cls, value: object) -> WeightCalibrationStatus:
        return _s_enum(value, WeightCalibrationStatus, "calibration_status")

    @field_validator(
        "w_net_roc",
        "w_tail_es",
        "w_model_uncertainty",
        "w_liquidity_drag",
        "w_portfolio_es",
        mode="before",
    )
    @classmethod
    def _v_weights(cls, value: object, info: Any) -> Decimal:
        return _s_dec(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_simplex(self) -> RankingWeightSpec:
        weights = (
            ("w_net_roc", self.w_net_roc),
            ("w_tail_es", self.w_tail_es),
            ("w_model_uncertainty", self.w_model_uncertainty),
            ("w_liquidity_drag", self.w_liquidity_drag),
            ("w_portfolio_es", self.w_portfolio_es),
        )
        for fname, w in weights:
            if w < _ZERO or w > _ONE:
                raise StrategyRankingError(
                    f"Ranking weight {fname} must lie in [0, 1]; received {w}."
                )
        if self.calibration_status == WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED:
            expected_eq = Decimal("0.20")
            if any(w != expected_eq for _, w in weights):
                raise StrategyRankingError(
                    "EQUAL_WEIGHT_UNOPTIMIZED requires all five weights equal to Decimal('0.20')."
                )
        elif self.calibration_status == WeightCalibrationStatus.SINGLE_RATIO_SORT:
            ones = sum(1 for _, w in weights if w == _ONE)
            zeros = sum(1 for _, w in weights if w == _ZERO)
            if ones != 1 or zeros != 4:
                raise StrategyRankingError(
                    "SINGLE_RATIO_SORT requires one weight == 1 and remaining four == 0."
                )
        else:
            for fname, w in weights:
                if w < Decimal("0.05"):
                    raise StrategyRankingError(
                        f"WALK_FORWARD_CALIBRATED weight {fname} must be >= 0.05; received {w}."
                    )
        with calculation_decimal_context():
            total = sum((w for _, w in weights), _ZERO)
        if abs(total - _ONE) > Decimal("1e-9"):
            raise StrategyRankingError(f"RankingWeightSpec weights must sum to 1; got {total}.")
        return self


class StrategyLegTemplate(BaseModel):
    """Canonical role specification for a single leg within a strategy family."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str
    option_type: OptionType | None = None
    direction: PositionDirection
    quantity_ratio: int = 1
    strike_slot: int = 0
    expiry_slot: int = 0

    @field_validator("role", mode="before")
    @classmethod
    def _v_role(cls, value: object) -> str:
        return _s_text(value, "role", max_len=64)

    @field_validator("option_type", mode="before")
    @classmethod
    def _v_ot(cls, value: object) -> OptionType | None:
        if value is None:
            return None
        return _s_enum(value, OptionType, "option_type")

    @field_validator("direction", mode="before")
    @classmethod
    def _v_dir(cls, value: object) -> PositionDirection:
        return _s_enum(value, PositionDirection, "direction")

    @field_validator("quantity_ratio", "strike_slot", "expiry_slot", mode="before")
    @classmethod
    def _v_ints(cls, value: object, info: Any) -> int:
        fname = str(info.field_name)
        min_val = 1 if fname == "quantity_ratio" else 0
        return _s_int(value, fname, minimum=min_val, maximum=16)


_FAMILY_STRUCTURAL_TRUTH: Mapping[
    StrategyFamily,
    tuple[StrategySupportLevel, PayoffRiskProfile, int, int, bool],
] = MappingProxyType(
    {
        StrategyFamily.LONG_CALL: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            1,
            1,
            True,
        ),
        StrategyFamily.LONG_PUT: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            1,
            1,
            True,
        ),
        StrategyFamily.CASH_SECURED_PUT: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.CASH_SECURED_DOWNSIDE,
            1,
            1,
            True,
        ),
        StrategyFamily.BULL_CALL_SPREAD: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.DEFINED_RISK_DEBIT,
            2,
            2,
            True,
        ),
        StrategyFamily.BEAR_PUT_SPREAD: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.DEFINED_RISK_DEBIT,
            2,
            2,
            True,
        ),
        StrategyFamily.BULL_PUT_SPREAD: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.DEFINED_RISK_CREDIT,
            2,
            2,
            True,
        ),
        StrategyFamily.BEAR_CALL_SPREAD: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.DEFINED_RISK_CREDIT,
            2,
            2,
            True,
        ),
        StrategyFamily.LONG_STRADDLE: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            2,
            2,
            True,
        ),
        StrategyFamily.SHORT_STRADDLE: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.UNDEFINED_TWO_SIDED_TAIL_EXPOSED,
            2,
            2,
            True,
        ),
        StrategyFamily.LONG_STRANGLE: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            2,
            2,
            True,
        ),
        StrategyFamily.SHORT_STRANGLE: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.UNDEFINED_TWO_SIDED_TAIL_EXPOSED,
            2,
            2,
            True,
        ),
        StrategyFamily.IRON_CONDOR: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.DEFINED_RISK_CREDIT,
            4,
            4,
            True,
        ),
        StrategyFamily.IRON_BUTTERFLY: (
            StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
            PayoffRiskProfile.DEFINED_RISK_CREDIT,
            4,
            4,
            True,
        ),
        StrategyFamily.CALENDAR_SPREAD: (
            StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY,
            PayoffRiskProfile.DEFINED_RISK_DEBIT,
            2,
            2,
            False,
        ),
        StrategyFamily.DIAGONAL_SPREAD: (
            StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY,
            PayoffRiskProfile.DEFINED_RISK_DEBIT,
            2,
            2,
            False,
        ),
        StrategyFamily.COVERED_CALL: (
            StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG,
            PayoffRiskProfile.CASH_SECURED_DOWNSIDE,
            2,
            2,
            True,
        ),
        StrategyFamily.PROTECTIVE_PUT: (
            StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG,
            PayoffRiskProfile.ASYMMETRIC_LONG_OPTIONALITY,
            2,
            2,
            True,
        ),
    }
)


class StrategyArchetypeSpec(BaseModel):
    """Authoritative capability and structural truth specification for one strategy family."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family: StrategyFamily
    support_level: StrategySupportLevel
    risk_profile: PayoffRiskProfile
    leg_templates: tuple[StrategyLegTemplate, ...] = ()
    min_legs: int
    max_legs: int
    requires_same_expiry: bool
    requires_same_option_type: bool = True
    requires_same_underlying: bool = True
    requires_underlying_leg: bool = False
    requires_margin_model: bool = True
    strike_relationship: str
    expiry_relationship: str
    required_exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN
    requires_explicit_settlement_type: bool = True
    supported_settlement_types: tuple[SettlementType, ...] = (
        SettlementType.CASH,
        SettlementType.PHYSICAL,
    )
    required_underlying_fields: tuple[str, ...] = ("spot_price", "currency", "asset_id")
    required_chain_fields: tuple[str, ...] = (
        "bid",
        "ask",
        "strike_price",
        "expiration_date",
        "multiplier",
        "settlement_type",
    )
    requires_volatility_summary: bool = False
    required_volatility_fields: tuple[str, ...] = ()
    min_dte_days: int = 1
    supported_asset_categories: tuple[AssetCategory, ...]
    compatible_regimes: tuple[CanonicalRegimeLabel, ...]
    rejection_conditions: tuple[RejectionReasonCode, ...]
    limitations: tuple[str, ...] = ()

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("support_level", mode="before")
    @classmethod
    def _v_sup(cls, value: object) -> StrategySupportLevel:
        return _s_enum(value, StrategySupportLevel, "support_level")

    @field_validator("risk_profile", mode="before")
    @classmethod
    def _v_rp(cls, value: object) -> PayoffRiskProfile:
        return _s_enum(value, PayoffRiskProfile, "risk_profile")

    @field_validator("leg_templates", mode="before")
    @classmethod
    def _v_leg_tmpls(cls, value: object) -> tuple[StrategyLegTemplate, ...]:
        raw = _s_seq(value, "leg_templates", max_items=8)
        items: list[StrategyLegTemplate] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, StrategyLegTemplate):
                raise StrategyValidationError(
                    f"leg_templates[{idx}] must be a StrategyLegTemplate instance."
                )
            items.append(item)
        return tuple(items)

    @field_validator("required_exercise_style", mode="before")
    @classmethod
    def _v_es(cls, value: object) -> ExerciseStyle:
        return _s_enum(value, ExerciseStyle, "required_exercise_style")

    @field_validator(
        "requires_same_expiry",
        "requires_same_option_type",
        "requires_same_underlying",
        "requires_underlying_leg",
        "requires_margin_model",
        "requires_explicit_settlement_type",
        "requires_volatility_summary",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("min_legs", "max_legs", "min_dte_days", mode="before")
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=3650)

    @field_validator("strike_relationship", "expiry_relationship", mode="before")
    @classmethod
    def _v_rels(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator(
        "required_underlying_fields",
        "required_chain_fields",
        "required_volatility_fields",
        "limitations",
        mode="before",
    )
    @classmethod
    def _v_strs(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=32)
        return tuple(_s_text(x, str(info.field_name), max_len=256) for x in raw)

    @field_validator("supported_settlement_types", mode="before")
    @classmethod
    def _v_setts(cls, value: object) -> tuple[SettlementType, ...]:
        raw = _s_seq(value, "supported_settlement_types", max_items=4)
        if not raw:
            raise StrategyValidationError(
                "StrategyArchetypeSpec requires non-empty supported_settlement_types."
            )
        return tuple(_s_enum(x, SettlementType, "supported_settlement_types") for x in raw)

    @field_validator("supported_asset_categories", mode="before")
    @classmethod
    def _v_cats(cls, value: object) -> tuple[AssetCategory, ...]:
        raw = _s_seq(value, "supported_asset_categories", max_items=16)
        if not raw:
            raise StrategyValidationError(
                "StrategyArchetypeSpec requires non-empty supported_asset_categories."
            )
        return tuple(_s_enum(x, AssetCategory, "supported_asset_categories") for x in raw)

    @field_validator("compatible_regimes", mode="before")
    @classmethod
    def _v_regs(cls, value: object) -> tuple[CanonicalRegimeLabel, ...]:
        raw = _s_seq(value, "compatible_regimes", max_items=16)
        return tuple(_s_enum(x, CanonicalRegimeLabel, "compatible_regimes") for x in raw)

    @field_validator("rejection_conditions", mode="before")
    @classmethod
    def _v_rejs(cls, value: object) -> tuple[RejectionReasonCode, ...]:
        raw = _s_seq(value, "rejection_conditions", max_items=32)
        return tuple(_s_enum(x, RejectionReasonCode, "rejection_conditions") for x in raw)

    @model_validator(mode="after")
    def _v_archetype_invariants(self) -> StrategyArchetypeSpec:
        if self.min_legs > self.max_legs:
            raise StrategyValidationError("min_legs cannot exceed max_legs.")
        exp_sup, exp_rp, exp_min_l, exp_max_l, exp_same_exp = _FAMILY_STRUCTURAL_TRUTH[self.family]
        if (
            self.support_level != exp_sup
            or self.risk_profile != exp_rp
            or self.min_legs != exp_min_l
            or self.max_legs != exp_max_l
            or self.requires_same_expiry != exp_same_exp
        ):
            raise StrategyValidationError(
                f"StrategyArchetypeSpec for '{self.family.value}' contradicts structural truth."
            )
        if self.support_level == StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG:
            if not self.requires_underlying_leg:
                raise StrategyValidationError(
                    "UNSUPPORTED_REQUIRES_UNDERLYING_LEG requires requires_underlying_leg=True."
                )
            if not self.limitations:
                raise StrategyValidationError(
                    "Unsupported strategy archetypes must state explicit limitations."
                )
        else:
            if self.requires_underlying_leg:
                raise StrategyValidationError(
                    "Supported option strategies cannot require an unmodeled underlying leg."
                )
            if len(self.leg_templates) < 1:
                raise StrategyValidationError(
                    "Supported strategy archetypes require at least one leg template."
                )
            if not (self.min_legs <= len(self.leg_templates) <= self.max_legs):
                raise StrategyValidationError(
                    "len(leg_templates) must lie within [min_legs, max_legs]."
                )
        if self.leg_templates:
            roles = [t.role for t in self.leg_templates]
            if len(set(roles)) != len(roles):
                raise StrategyValidationError(
                    "StrategyArchetypeSpec leg_templates roles must be distinct."
                )
            exp_slots = {t.expiry_slot for t in self.leg_templates}
            if self.requires_same_expiry and len(exp_slots) != 1:
                raise StrategyValidationError(
                    "requires_same_expiry=True requires a single shared expiry_slot across legs."
                )
            if not self.requires_same_expiry and len(exp_slots) < 2:
                raise StrategyValidationError(
                    "requires_same_expiry=False requires at least two distinct expiry_slots."
                )
            opt_types = {t.option_type for t in self.leg_templates}
            if self.requires_same_option_type and len(opt_types) != 1:
                raise StrategyValidationError(
                    "requires_same_option_type=True requires uniform option_type in leg_templates."
                )
        if self.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY:
            if self.requires_same_expiry:
                raise StrategyValidationError(
                    "CONDITIONALLY_SUPPORTED_HORIZON_ONLY strategies require differing expiries."
                )
            if not self.limitations:
                raise StrategyValidationError(
                    "Conditionally supported strategies must state explicit limitations."
                )
        if (
            self.support_level == StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY
            and not self.requires_same_expiry
        ):
            raise StrategyValidationError(
                "FULLY_SUPPORTED_SAME_EXPIRY requires requires_same_expiry=True."
            )
        return self


class StrikeSelectionConfig(BaseModel):
    """Deterministic strike selection and distance constraints for candidate construction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: StrikeSelectionMode = StrikeSelectionMode.NEAREST_ELIGIBLE
    exact_strikes: tuple[Decimal, ...] = ()
    target_spot_offsets_pct: tuple[Decimal, ...] = (
        Decimal("-0.05"),
        Decimal("0"),
        Decimal("0.05"),
    )
    min_moneyness_ratio: Decimal | None = None
    max_moneyness_ratio: Decimal | None = None
    max_strike_distance_pct: Decimal = Decimal("0.20")
    require_two_sided_l1: bool = True
    min_quote_grade: HistoricalDataGrade = HistoricalDataGrade.GOLD

    @field_validator("mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> StrikeSelectionMode:
        return _s_enum(value, StrikeSelectionMode, "mode")

    @field_validator("min_quote_grade", mode="before")
    @classmethod
    def _v_grade(cls, value: object) -> HistoricalDataGrade:
        g = _s_enum(value, HistoricalDataGrade, "min_quote_grade")
        if g == HistoricalDataGrade.REJECTED:
            raise StrategyValidationError("min_quote_grade cannot be REJECTED.")
        return g

    @field_validator("require_two_sided_l1", mode="before")
    @classmethod
    def _v_req_l1(cls, value: object) -> bool:
        return _s_bool(value, "require_two_sided_l1")

    @field_validator("exact_strikes", mode="before")
    @classmethod
    def _v_ex_strikes(cls, value: object) -> tuple[Decimal, ...]:
        raw = _s_seq(value, "exact_strikes", max_items=64)
        cleaned = sorted({_s_pos_dec(x, "exact_strikes[]") for x in raw})
        return tuple(cleaned)

    @field_validator("target_spot_offsets_pct", mode="before")
    @classmethod
    def _v_offsets(cls, value: object) -> tuple[Decimal, ...]:
        raw = _s_seq(value, "target_spot_offsets_pct", max_items=32)
        cleaned: set[Decimal] = set()
        for item in raw:
            d = _s_dec(item, "target_spot_offsets_pct[]")
            if d <= Decimal("-1") or d > Decimal("5"):
                raise StrategyValidationError(
                    f"target_spot_offsets_pct entry {d} must lie in (-1, 5]."
                )
            cleaned.add(d)
        return tuple(sorted(cleaned))

    @field_validator(
        "min_moneyness_ratio",
        "max_moneyness_ratio",
        "max_strike_distance_pct",
        mode="before",
    )
    @classmethod
    def _v_ratios(cls, value: object, info: Any) -> Decimal | None:
        fname = str(info.field_name)
        if value is None and fname != "max_strike_distance_pct":
            return None
        return _s_pos_dec(value, fname)

    @model_validator(mode="after")
    def _v_strike_cfg(self) -> StrikeSelectionConfig:
        if self.max_strike_distance_pct > _ONE:
            raise StrategyValidationError("max_strike_distance_pct cannot exceed 1.0 (100%).")
        if self.mode == StrikeSelectionMode.EXACT_STRIKE and not self.exact_strikes:
            raise StrategyValidationError("EXACT_STRIKE mode requires non-empty exact_strikes.")
        if (
            self.mode == StrikeSelectionMode.RELATIVE_TO_SPOT_PCT
            and not self.target_spot_offsets_pct
        ):
            raise StrategyValidationError(
                "RELATIVE_TO_SPOT_PCT mode requires non-empty target_spot_offsets_pct."
            )
        if (
            self.min_moneyness_ratio is not None
            and self.max_moneyness_ratio is not None
            and self.min_moneyness_ratio > self.max_moneyness_ratio
        ):
            raise StrategyValidationError("min_moneyness_ratio cannot exceed max_moneyness_ratio.")
        if (
            self.mode == StrikeSelectionMode.MONEYNESS_BAND
            and self.min_moneyness_ratio is None
            and self.max_moneyness_ratio is None
        ):
            raise StrategyValidationError(
                "MONEYNESS_BAND mode requires min_moneyness_ratio and/or max_moneyness_ratio."
            )
        return self


class ExpirySelectionConfig(BaseModel):
    """Deterministic expiration and DTE horizon filtering configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: ExpirySelectionMode = ExpirySelectionMode.DTE_RANGE
    exact_expiries: tuple[date, ...] = ()
    min_dte_days: int = 5
    max_dte_days: int = 45
    min_calendar_leg_gap_days: int = 7
    max_horizon_days: int | None = None
    physical_expiry_week_min_dte: int = 5

    @field_validator("mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> ExpirySelectionMode:
        return _s_enum(value, ExpirySelectionMode, "mode")

    @field_validator("exact_expiries", mode="before")
    @classmethod
    def _v_ex_exp(cls, value: object) -> tuple[date, ...]:
        raw = _s_seq(value, "exact_expiries", max_items=32)
        cleaned: set[date] = set()
        for item in raw:
            try:
                cleaned.add(validate_strict_date(item, "exact_expiries[]"))
            except DomainValidationError as exc:
                raise StrategyValidationError(str(exc)) from exc
        return tuple(sorted(cleaned))

    @field_validator(
        "min_dte_days",
        "max_dte_days",
        "min_calendar_leg_gap_days",
        "physical_expiry_week_min_dte",
        mode="before",
    )
    @classmethod
    def _v_dtes(cls, value: object, info: Any) -> int:
        fname = str(info.field_name)
        min_v = 1 if fname in ("min_dte_days", "min_calendar_leg_gap_days") else 0
        return _s_int(value, fname, minimum=min_v, maximum=3650)

    @field_validator("max_horizon_days", mode="before")
    @classmethod
    def _v_horiz(cls, value: object) -> int | None:
        if value is None:
            return None
        return _s_int(value, "max_horizon_days", minimum=1, maximum=3650)

    @model_validator(mode="after")
    def _v_exp_cfg(self) -> ExpirySelectionConfig:
        if self.min_dte_days > self.max_dte_days:
            raise StrategyValidationError("min_dte_days cannot exceed max_dte_days.")
        if self.mode == ExpirySelectionMode.EXACT_EXPIRY and not self.exact_expiries:
            raise StrategyValidationError("EXACT_EXPIRY mode requires non-empty exact_expiries.")
        if self.mode == ExpirySelectionMode.HORIZON_BOUNDED and self.max_horizon_days is None:
            raise StrategyValidationError(
                "HORIZON_BOUNDED mode requires explicit max_horizon_days."
            )
        return self


class StrategyGenerationConfig(BaseModel):
    """Explicit generation, liquidity, risk budget, and resource-cap configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_families: tuple[StrategyFamily, ...]
    allow_undefined_risk: bool = False
    allow_conditional_horizon_strategies: bool = True
    strike_selection: StrikeSelectionConfig = Field(default_factory=StrikeSelectionConfig)
    expiry_selection: ExpirySelectionConfig = Field(default_factory=ExpirySelectionConfig)
    max_relative_bid_ask_spread: Decimal = Decimal("0.15")
    execution_policy: ExecutionPolicyConfig = Field(default_factory=ExecutionPolicyConfig)
    contract_quantity: Decimal = Decimal("1")
    available_capital_budget: Decimal
    existing_reserved_cash: Decimal = Decimal("0")
    max_risk_per_trade: Decimal
    default_segment: str | None = None
    default_tick_size: Decimal | None = None
    allow_physical_expiry_week: bool = False
    allow_synthetic_in_backtest: bool = False
    fail_on_ineligible_context: bool = False
    fail_on_resource_limit: bool = False
    max_candidates_per_family: int = 25
    max_generated_candidates: int = 100
    max_combinations_examined: int = 2_000

    @field_validator("allowed_families", mode="before")
    @classmethod
    def _v_fams(cls, value: object) -> tuple[StrategyFamily, ...]:
        raw = _s_seq(value, "allowed_families", max_items=32)
        if not raw:
            raise StrategyValidationError("allowed_families must contain at least one family.")
        deduped: list[StrategyFamily] = []
        seen: set[StrategyFamily] = set()
        for item in raw:
            fam = _s_enum(item, StrategyFamily, "allowed_families")
            if fam not in seen:
                seen.add(fam)
                deduped.append(fam)
        return tuple(deduped)

    @field_validator(
        "allow_undefined_risk",
        "allow_conditional_horizon_strategies",
        "allow_physical_expiry_week",
        "allow_synthetic_in_backtest",
        "fail_on_ineligible_context",
        "fail_on_resource_limit",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("max_relative_bid_ask_spread", "existing_reserved_cash", mode="before")
    @classmethod
    def _v_nonneg(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator(
        "contract_quantity",
        "available_capital_budget",
        "max_risk_per_trade",
        mode="before",
    )
    @classmethod
    def _v_pos(cls, value: object, info: Any) -> Decimal:
        return _s_pos_dec(value, str(info.field_name))

    @field_validator("default_tick_size", mode="before")
    @classmethod
    def _v_tick(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _s_pos_dec(value, "default_tick_size")

    @field_validator("default_segment", mode="before")
    @classmethod
    def _v_seg(cls, value: object) -> str | None:
        cleaned = _s_opt_text(value, "default_segment", max_len=64)
        return cleaned.upper() if cleaned is not None else None

    @field_validator(
        "max_candidates_per_family",
        "max_generated_candidates",
        "max_combinations_examined",
        mode="before",
    )
    @classmethod
    def _v_limits(cls, value: object, info: Any) -> int:
        fname = str(info.field_name)
        max_lim = 50_000 if fname == "max_combinations_examined" else 2_000
        return _s_int(value, fname, minimum=1, maximum=max_lim)

    @model_validator(mode="after")
    def _v_gen_cfg(self) -> StrategyGenerationConfig:
        if self.max_relative_bid_ask_spread > _ONE:
            raise StrategyValidationError("max_relative_bid_ask_spread cannot exceed 1.0.")
        if self.contract_quantity != self.contract_quantity.to_integral_value():
            raise StrategyValidationError("contract_quantity must be an integer contract count.")
        if self.max_candidates_per_family > self.max_generated_candidates:
            raise StrategyValidationError(
                "max_candidates_per_family cannot exceed max_generated_candidates."
            )
        if self.existing_reserved_cash > self.available_capital_budget:
            raise StrategyConstructionError(
                "existing_reserved_cash cannot exceed available_capital_budget."
            )
        return self


class StrategyLegSpec(BaseModel):
    """Immutable economic, contract, and execution-quote provenance specification per leg."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str
    instrument_id: str
    contract_id: str
    underlying_asset_id: str
    option_type: OptionType
    direction: PositionDirection
    strike_price: Decimal
    expiration_date: date
    quantity: Decimal
    multiplier: Decimal
    lot_size: Decimal | None = None
    exercise_style: ExerciseStyle
    settlement_type: SettlementType
    currency: str
    contract: OptionContract
    quote_source: str
    quote_origin: DataOrigin
    epistemic_origin: EpistemicOriginTag
    quote_grade: HistoricalDataGrade
    data_quality: DataQualityStatus
    bid: Decimal | None = None
    ask: Decimal | None = None
    mid_price: Decimal | None = None
    last_price: Decimal | None = None
    quote_timestamp_utc: datetime
    liquidity_evaluation: LiquidityEvaluation
    entry_pricing: FillPricingBreakdown
    entry_transaction_cost: TransactionCostBreakdown
    executable_entry_price: Decimal

    @field_validator(
        "role", "instrument_id", "contract_id", "underlying_asset_id", "quote_source", mode="before"
    )
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=128)

    @field_validator("option_type", mode="before")
    @classmethod
    def _v_ot(cls, value: object) -> OptionType:
        return _s_enum(value, OptionType, "option_type")

    @field_validator("direction", mode="before")
    @classmethod
    def _v_dir(cls, value: object) -> PositionDirection:
        return _s_enum(value, PositionDirection, "direction")

    @field_validator("exercise_style", mode="before")
    @classmethod
    def _v_es(cls, value: object) -> ExerciseStyle:
        return _s_enum(value, ExerciseStyle, "exercise_style")

    @field_validator("settlement_type", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> SettlementType:
        return _s_enum(value, SettlementType, "settlement_type")

    @field_validator("quote_origin", mode="before")
    @classmethod
    def _v_qo(cls, value: object) -> DataOrigin:
        return _s_enum(value, DataOrigin, "quote_origin")

    @field_validator("epistemic_origin", mode="before")
    @classmethod
    def _v_eo(cls, value: object) -> EpistemicOriginTag:
        return _s_enum(value, EpistemicOriginTag, "epistemic_origin")

    @field_validator("quote_grade", mode="before")
    @classmethod
    def _v_qg(cls, value: object) -> HistoricalDataGrade:
        return _s_enum(value, HistoricalDataGrade, "quote_grade")

    @field_validator("data_quality", mode="before")
    @classmethod
    def _v_dq(cls, value: object) -> DataQualityStatus:
        return _s_enum(value, DataQualityStatus, "data_quality")

    @field_validator("currency", mode="before")
    @classmethod
    def _v_ccy(cls, value: object) -> str:
        return _s_currency(value, "currency")

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _v_exp(cls, value: object) -> date:
        try:
            return validate_strict_date(value, "expiration_date")
        except DomainValidationError as exc:
            raise StrategyValidationError(str(exc)) from exc

    @field_validator("quote_timestamp_utc", mode="before")
    @classmethod
    def _v_qts(cls, value: object) -> datetime:
        return _s_utc(value, "quote_timestamp_utc")

    @field_validator(
        "strike_price",
        "quantity",
        "multiplier",
        "executable_entry_price",
        mode="before",
    )
    @classmethod
    def _v_pos_decs(cls, value: object, info: Any) -> Decimal:
        return _s_pos_dec(value, str(info.field_name))

    @field_validator("lot_size", mode="before")
    @classmethod
    def _v_lot(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _s_pos_dec(value, "lot_size")

    @field_validator("bid", "ask", "mid_price", "last_price", mode="before")
    @classmethod
    def _v_opt_px(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_non_neg_dec(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_leg_spec_invariants(self) -> StrategyLegSpec:
        c = self.contract
        if c.contract_id != self.contract_id or self.instrument_id != self.contract_id:
            raise StrategyConstructionError(
                "StrategyLegSpec contract_id, instrument_id, and contract.contract_id must match."
            )
        if c.underlying_asset_id != self.underlying_asset_id:
            raise StrategyConstructionError(
                "StrategyLegSpec underlying_asset_id mismatches contract.underlying_asset_id."
            )
        if c.option_type != self.option_type:
            raise StrategyConstructionError("StrategyLegSpec option_type mismatches contract.")
        if c.strike_price != self.strike_price:
            raise StrategyConstructionError("StrategyLegSpec strike_price mismatches contract.")
        if c.expiration_date != self.expiration_date:
            raise StrategyConstructionError("StrategyLegSpec expiration_date mismatches contract.")
        if c.multiplier != self.multiplier:
            raise StrategyConstructionError("StrategyLegSpec multiplier mismatches contract.")
        if c.currency != self.currency:
            raise StrategyConstructionError("StrategyLegSpec currency mismatches contract.")
        if c.exercise_style != self.exercise_style:
            raise StrategyConstructionError("StrategyLegSpec exercise_style mismatches contract.")
        if c.settlement_type != self.settlement_type:
            raise StrategyConstructionError(
                "StrategyLegSpec settlement_type mismatches contract.settlement_type."
            )
        if self.bid is not None and self.ask is not None and self.bid > self.ask:
            raise StrategyConstructionError(
                f"StrategyLegSpec bid ({self.bid}) cannot exceed ask ({self.ask})."
            )
        if (
            self.bid is not None
            and self.ask is not None
            and self.mid_price is not None
            and not (self.bid <= self.mid_price <= self.ask)
        ):
            raise StrategyConstructionError(
                f"StrategyLegSpec mid_price ({self.mid_price}) must lie within "
                f"[bid={self.bid}, ask={self.ask}]."
            )
        expected_side = (
            OrderSide.BUY if self.direction == PositionDirection.LONG else OrderSide.SELL
        )
        if self.entry_transaction_cost.side != expected_side:
            raise StrategyConstructionError(
                f"entry_transaction_cost.side ({self.entry_transaction_cost.side.value}) "
                f"mismatches leg direction '{self.direction.value}'."
            )
        if self.entry_transaction_cost.currency != self.currency:
            raise StrategyConstructionError(
                "entry_transaction_cost.currency mismatches StrategyLegSpec currency."
            )
        if self.executable_entry_price != self.entry_pricing.rounded_fill_price:
            raise StrategyConstructionError(
                "executable_entry_price must match entry_pricing.rounded_fill_price."
            )
        if self.entry_pricing.liquidity_source != self.liquidity_evaluation.source_kind:
            raise StrategyConstructionError(
                "entry_pricing.liquidity_source mismatches liquidity_evaluation.source_kind."
            )
        if self.entry_pricing.quote_grade != self.quote_grade:
            raise StrategyConstructionError(
                "entry_pricing.quote_grade mismatches StrategyLegSpec.quote_grade."
            )
        if self.entry_pricing.quote_origin != self.quote_origin:
            raise StrategyConstructionError(
                "entry_pricing.quote_origin mismatches StrategyLegSpec.quote_origin."
            )
        if self.entry_pricing.quote_timestamp_utc != self.quote_timestamp_utc:
            raise StrategyConstructionError(
                "entry_pricing.quote_timestamp_utc mismatches StrategyLegSpec.quote_timestamp_utc."
            )
        if self.entry_pricing.bid_at_exec != self.bid or self.entry_pricing.ask_at_exec != self.ask:
            raise StrategyConstructionError(
                "entry_pricing bid/ask snapshots mismatch StrategyLegSpec bid/ask."
            )
        if self.liquidity_evaluation.available_quantity < self.quantity:
            raise StrategyConstructionError(
                "liquidity_evaluation.available_quantity is insufficient for leg quantity."
            )
        return self


class CashSecuredPutCollateralSpec(BaseModel):
    """Explicit Cash-Secured Put cash-lock, notional, and capital decomposition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_id: str
    strike_price: Decimal
    quantity: Decimal
    multiplier: Decimal
    contract_notional: Decimal
    gross_collateral_required: Decimal
    existing_reserved_cash: Decimal
    available_eligible_cash: Decimal
    net_entry_cash_flow: Decimal
    capital_required: Decimal
    max_loss_at_zero: Decimal
    collateral_sufficiency_verified: bool

    @field_validator("contract_id", mode="before")
    @classmethod
    def _v_cid(cls, value: object) -> str:
        return _s_text(value, "contract_id", max_len=128)

    @field_validator(
        "strike_price",
        "quantity",
        "multiplier",
        "contract_notional",
        "gross_collateral_required",
        mode="before",
    )
    @classmethod
    def _v_pos(cls, value: object, info: Any) -> Decimal:
        return _s_pos_dec(value, str(info.field_name))

    @field_validator(
        "existing_reserved_cash",
        "available_eligible_cash",
        "capital_required",
        "max_loss_at_zero",
        mode="before",
    )
    @classmethod
    def _v_nonneg(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator("net_entry_cash_flow", mode="before")
    @classmethod
    def _v_signed(cls, value: object) -> Decimal:
        return _s_dec(value, "net_entry_cash_flow")

    @field_validator("collateral_sufficiency_verified", mode="before")
    @classmethod
    def _v_bool(cls, value: object) -> bool:
        return _s_bool(value, "collateral_sufficiency_verified")

    @model_validator(mode="after")
    def _v_csp_math(self) -> CashSecuredPutCollateralSpec:
        with calculation_decimal_context():
            expected_notional = self.strike_price * self.quantity * self.multiplier
            expected_zero_loss = max(
                _ZERO, self.gross_collateral_required - self.net_entry_cash_flow
            )
        if self.contract_notional != expected_notional:
            raise StrategyConstructionError(
                f"CSP contract_notional ({self.contract_notional}) != {expected_notional}."
            )
        if self.gross_collateral_required != self.contract_notional:
            raise StrategyConstructionError(
                "CSP gross_collateral_required must equal contract_notional (K * q * m)."
            )
        if self.capital_required < expected_zero_loss:
            raise StrategyConstructionError(
                "CSP capital_required cannot be less than K*q*m - net_entry_cash_flow "
                "(no hidden naked margin)."
            )
        if self.max_loss_at_zero != expected_zero_loss:
            raise StrategyConstructionError(
                f"CSP max_loss_at_zero ({self.max_loss_at_zero}) != {expected_zero_loss}."
            )
        if self.collateral_sufficiency_verified != (
            self.capital_required <= self.available_eligible_cash
        ):
            raise StrategyConstructionError(
                "CSP collateral_sufficiency_verified conflicts with capital_required vs "
                "available_eligible_cash."
            )
        return self


class StrategyCandidateSpec(BaseModel):
    """Validated, executable-priced candidate option strategy ready for evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    family: StrategyFamily
    support_level: StrategySupportLevel
    risk_profile: PayoffRiskProfile
    strategy: Strategy
    leg_specs: tuple[StrategyLegSpec, ...]
    csp_collateral: CashSecuredPutCollateralSpec | None = None
    evaluation_horizon_days: int
    liquidity_status: LiquidityAssessmentStatus
    margin_status: MarginAssessmentStatus
    net_initial_cash_flow: Decimal
    total_entry_transaction_cost: Decimal
    estimated_entry_slippage_cost: Decimal
    initial_margin_required: Decimal
    capital_required: Decimal
    spread_groups: tuple[tuple[tuple[str, ...], Decimal], ...] = ()
    margin_snapshot: MarginRequirementSnapshot
    selection_method: str
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    research_only: bool = True
    live_trading_authorized: bool = False

    @field_validator("candidate_id", "selection_method", mode="before")
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("support_level", mode="before")
    @classmethod
    def _v_sup(cls, value: object) -> StrategySupportLevel:
        return _s_enum(value, StrategySupportLevel, "support_level")

    @field_validator("risk_profile", mode="before")
    @classmethod
    def _v_rp(cls, value: object) -> PayoffRiskProfile:
        return _s_enum(value, PayoffRiskProfile, "risk_profile")

    @field_validator("liquidity_status", mode="before")
    @classmethod
    def _v_liq(cls, value: object) -> LiquidityAssessmentStatus:
        return _s_enum(value, LiquidityAssessmentStatus, "liquidity_status")

    @field_validator("margin_status", mode="before")
    @classmethod
    def _v_mar(cls, value: object) -> MarginAssessmentStatus:
        return _s_enum(value, MarginAssessmentStatus, "margin_status")

    @field_validator("evaluation_horizon_days", mode="before")
    @classmethod
    def _v_hd(cls, value: object) -> int:
        return _s_int(value, "evaluation_horizon_days", minimum=0, maximum=3650)

    @field_validator("net_initial_cash_flow", mode="before")
    @classmethod
    def _v_ncf(cls, value: object) -> Decimal:
        return _s_dec(value, "net_initial_cash_flow")

    @field_validator(
        "total_entry_transaction_cost",
        "estimated_entry_slippage_cost",
        "initial_margin_required",
        "capital_required",
        mode="before",
    )
    @classmethod
    def _v_nonneg_costs(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError(
                "StrategyCandidateSpec requires non-empty data_origins."
            )
        deduped = {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw}
        return tuple(sorted(deduped, key=lambda o: o.value))

    @field_validator("spread_groups", mode="before")
    @classmethod
    def _v_spread_groups(cls, value: object) -> tuple[tuple[tuple[str, ...], Decimal], ...]:
        raw_groups = _s_seq(value, "spread_groups", max_items=16)
        cleaned_groups: list[tuple[tuple[str, ...], Decimal]] = []
        for idx, grp in enumerate(raw_groups):
            if isinstance(grp, (str, bytes, Mapping)) or not isinstance(grp, Sequence):
                raise StrategyValidationError(
                    f"spread_groups[{idx}] must be a (contract_ids, max_loss_cap) tuple."
                )
            if len(grp) != 2:
                raise StrategyValidationError(
                    f"spread_groups[{idx}] must contain exactly 2 items: (contract_ids, cap)."
                )
            raw_cids = _s_seq(grp[0], f"spread_groups[{idx}].contract_ids", max_items=8)
            cleaned_cids = tuple(
                _s_text(cid, f"spread_groups[{idx}].contract_ids", max_len=128) for cid in raw_cids
            )
            cleaned_cap = _s_non_neg_dec(grp[1], f"spread_groups[{idx}].cap")
            cleaned_groups.append((cleaned_cids, cleaned_cap))
        return tuple(cleaned_groups)

    @field_validator("is_synthetic", "research_only", "live_trading_authorized", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_candidate_invariants(self) -> StrategyCandidateSpec:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyCandidateSpec never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError("StrategyCandidateSpec must keep research_only=True.")
        if self.support_level == StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG:
            raise StrategyConstructionError(
                f"Unsupported family '{self.family.value}' cannot form a StrategyCandidateSpec."
            )
        exp_sup, exp_rp, exp_min_l, exp_max_l, exp_same_exp = _FAMILY_STRUCTURAL_TRUTH[self.family]
        if self.support_level != exp_sup or self.risk_profile != exp_rp:
            raise StrategyConstructionError(
                f"StrategyCandidateSpec '{self.family.value}' mismatches structural support/risk."
            )
        if not (exp_min_l <= len(self.leg_specs) <= exp_max_l):
            raise StrategyConstructionError(
                f"StrategyCandidateSpec '{self.family.value}' leg count {len(self.leg_specs)} "
                f"outside [{exp_min_l}, {exp_max_l}]."
            )
        distinct_expiries = {ls.expiration_date for ls in self.leg_specs}
        if exp_same_exp and len(distinct_expiries) != 1:
            raise StrategyConstructionError(
                f"Same-expiry family '{self.family.value}' cannot span multiple expiries."
            )
        if not exp_same_exp and len(distinct_expiries) < 2:
            raise StrategyConstructionError(
                f"Horizon-only family '{self.family.value}' requires distinct expiries."
            )
        if len(self.leg_specs) != len(self.strategy.legs):
            raise StrategyConstructionError(
                "StrategyCandidateSpec leg_specs count must match strategy.legs count."
            )
        seen_cids: set[str] = set()
        multipliers: set[Decimal] = set()
        for spec, sleg in zip(self.leg_specs, self.strategy.legs, strict=True):
            if spec.contract != sleg.contract:
                raise StrategyConstructionError("leg_specs contract mismatches strategy.legs.")
            if spec.direction != sleg.direction or spec.quantity != sleg.quantity:
                raise StrategyConstructionError(
                    "leg_specs direction/quantity mismatches strategy.legs."
                )
            if (
                sleg.entry_premium != spec.executable_entry_price
                or sleg.transaction_cost != spec.entry_transaction_cost.total_charges
            ):
                raise StrategyConstructionError(
                    "leg_specs executable price/fee mismatches strategy.legs."
                )
            if spec.contract_id in seen_cids:
                raise StrategyConstructionError(
                    f"Duplicate/contradictory contract_id '{spec.contract_id}' within candidate."
                )
            seen_cids.add(spec.contract_id)
            multipliers.add(spec.multiplier)
        if len(multipliers) != 1:
            raise StrategyConstructionError(
                "All legs within a StrategyCandidateSpec must share an identical multiplier."
            )
        if self.net_initial_cash_flow != self.strategy.net_initial_cash_flow:
            raise StrategyConstructionError(
                "net_initial_cash_flow mismatches strategy.net_initial_cash_flow."
            )
        if self.total_entry_transaction_cost != self.strategy.total_transaction_cost:
            raise StrategyConstructionError(
                "total_entry_transaction_cost mismatches strategy.total_transaction_cost."
            )
        if self.initial_margin_required != self.margin_snapshot.initial_margin:
            raise StrategyConstructionError(
                "initial_margin_required mismatches margin_snapshot.initial_margin."
            )
        if self.margin_snapshot.currency != self.strategy.currency:
            raise StrategyConstructionError(
                "margin_snapshot.currency mismatches strategy.currency."
            )
        if not set(self.margin_snapshot.per_instrument_initial_margin).issubset(seen_cids):
            raise StrategyConstructionError(
                "margin_snapshot contains unknown contract IDs not present in leg_specs."
            )
        grouped_cids: set[str] = set()
        for grp_cids, _ in self.spread_groups:
            if len(grp_cids) < 2 or len(set(grp_cids)) != len(grp_cids):
                raise StrategyConstructionError(
                    "Each spread_group requires at least 2 unique contract IDs."
                )
            if not set(grp_cids).issubset(seen_cids):
                raise StrategyConstructionError(
                    "spread_groups contains contract IDs not present in candidate leg_specs."
                )
            if grouped_cids & set(grp_cids):
                raise StrategyConstructionError(
                    "spread_groups cannot assign the same contract ID to multiple groups."
                )
            grouped_cids.update(grp_cids)
        if self.family in (
            StrategyFamily.BULL_CALL_SPREAD,
            StrategyFamily.BEAR_PUT_SPREAD,
            StrategyFamily.BULL_PUT_SPREAD,
            StrategyFamily.BEAR_CALL_SPREAD,
            StrategyFamily.IRON_CONDOR,
            StrategyFamily.IRON_BUTTERFLY,
        ) and (len(self.spread_groups) != 1 or set(self.spread_groups[0][0]) != seen_cids):
            raise StrategyConstructionError(
                f"Defined-risk family '{self.family.value}' requires one full-leg spread_group."
            )
        if self.family == StrategyFamily.CASH_SECURED_PUT:
            if self.csp_collateral is None or len(self.leg_specs) != 1:
                raise StrategyConstructionError(
                    "CASH_SECURED_PUT candidate requires 1 leg and CashSecuredPutCollateralSpec."
                )
            only_leg = self.leg_specs[0]
            csp = self.csp_collateral
            if (
                csp.contract_id != only_leg.contract_id
                or csp.strike_price != only_leg.strike_price
                or csp.quantity != only_leg.quantity
                or csp.multiplier != only_leg.multiplier
                or csp.net_entry_cash_flow != self.net_initial_cash_flow
                or csp.capital_required != self.capital_required
            ):
                raise StrategyConstructionError(
                    "csp_collateral fields mismatch CASH_SECURED_PUT candidate summary/leg."
                )
            if self.capital_required < (
                self.initial_margin_required + self.total_entry_transaction_cost
            ):
                raise StrategyConstructionError(
                    "CASH_SECURED_PUT capital_required cannot fall below margin + open fees."
                )
        elif self.csp_collateral is not None:
            raise StrategyConstructionError(
                "csp_collateral may only be attached to CASH_SECURED_PUT candidates."
            )
        has_synth_origin = EpistemicOriginTag.SYNTHETIC_TEST in self.data_origins or any(
            ls.epistemic_origin == EpistemicOriginTag.SYNTHETIC_TEST
            or ls.quote_origin == DataOrigin.SYNTHETIC
            for ls in self.leg_specs
        )
        if has_synth_origin and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Synthetic leg origin requires StrategyCandidateSpec.is_synthetic=True."
            )
        return self


class CandidateGenerationResult(BaseModel):
    """Reproducible output of Stage 12.3 candidate generation with resource & provenance audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generation_id: str
    universe_version: str
    as_of_utc: datetime
    operating_mode: OperatingMode
    market_context_id: str
    market_context_checksum_sha256: str
    option_chain_checksum_sha256: str
    generation_config_checksum_sha256: str
    result_checksum_sha256: str
    selection_method: str
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    candidates: tuple[StrategyCandidateSpec, ...] = ()
    rejections: tuple[StrategyRejectionRecord, ...] = ()
    combinations_examined: int = 0
    generated_candidate_count: int = 0
    rejection_count: int = 0
    is_complete: bool = True
    was_truncated_by_resource_limit: bool = False
    resource_limit_reason: str | None = None
    research_only: bool = True
    live_trading_authorized: bool = False

    @field_validator(
        "generation_id", "universe_version", "market_context_id", "selection_method", mode="before"
    )
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("resource_limit_reason", mode="before")
    @classmethod
    def _v_rlim(cls, value: object) -> str | None:
        return _s_opt_text(value, "resource_limit_reason", max_len=512)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator(
        "market_context_checksum_sha256",
        "option_chain_checksum_sha256",
        "generation_config_checksum_sha256",
        "result_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("CandidateGenerationResult requires data_origins.")
        deduped = {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw}
        return tuple(sorted(deduped, key=lambda o: o.value))

    @field_validator("candidates", mode="before")
    @classmethod
    def _v_candidates(cls, value: object) -> tuple[StrategyCandidateSpec, ...]:
        raw = _s_seq(value, "candidates", max_items=5_000)
        items: list[StrategyCandidateSpec] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, StrategyCandidateSpec):
                raise StrategyValidationError(
                    f"candidates[{idx}] must be a StrategyCandidateSpec instance."
                )
            items.append(item)
        return tuple(items)

    @field_validator("rejections", mode="before")
    @classmethod
    def _v_rejections(cls, value: object) -> tuple[StrategyRejectionRecord, ...]:
        raw = _s_seq(value, "rejections", max_items=50_000)
        items: list[StrategyRejectionRecord] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, StrategyRejectionRecord):
                raise StrategyValidationError(
                    f"rejections[{idx}] must be a StrategyRejectionRecord instance."
                )
            items.append(item)
        return tuple(items)

    @field_validator(
        "combinations_examined",
        "generated_candidate_count",
        "rejection_count",
        mode="before",
    )
    @classmethod
    def _v_counts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=1_000_000)

    @field_validator(
        "is_synthetic",
        "is_complete",
        "was_truncated_by_resource_limit",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_res_invariants(self) -> CandidateGenerationResult:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "CandidateGenerationResult never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "CandidateGenerationResult must keep research_only=True."
            )
        if self.generated_candidate_count != len(self.candidates):
            raise StrategyValidationError("generated_candidate_count must match len(candidates).")
        if self.rejection_count != len(self.rejections):
            raise StrategyValidationError("rejection_count must match len(rejections).")
        if len({c.candidate_id for c in self.candidates}) != len(self.candidates):
            raise StrategyValidationError(
                "CandidateGenerationResult candidates must have distinct candidate_ids."
            )
        if self.combinations_examined < self.generated_candidate_count:
            raise StrategyValidationError(
                "combinations_examined cannot be less than generated_candidate_count."
            )
        has_synth = EpistemicOriginTag.SYNTHETIC_TEST in self.data_origins or any(
            c.is_synthetic for c in self.candidates
        )
        if has_synth and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Synthetic candidate or origin requires CandidateGenerationResult.is_synthetic."
            )
        if self.operating_mode == OperatingMode.LIVE_ANALYTICAL and (
            self.is_synthetic or has_synth
        ):
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL CandidateGenerationResult cannot contain synthetic data."
            )
        if self.is_complete == self.was_truncated_by_resource_limit:
            raise StrategyValidationError(
                "is_complete and was_truncated_by_resource_limit must be complementary booleans."
            )
        if self.was_truncated_by_resource_limit and self.resource_limit_reason is None:
            raise StrategyValidationError(
                "was_truncated_by_resource_limit=True requires resource_limit_reason."
            )
        return self


class StrategyEvaluationConfig(BaseModel):
    """Configuration controlling Stage 12.4 physical, BSM, friction & stress evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_horizon_days: int | None = None
    allow_horizon_scaling: bool = False
    allow_theoretical_gbm_fallback: bool = False
    allow_empirical_historical_distribution: bool = True
    min_historical_return_observations: int = 30
    physical_tail_student_t_df: int = 5
    mc_paths: int = 2_000
    random_seed: int = 42
    leverage_beta: Decimal = Decimal("-0.50")
    vol_floor: Decimal = Decimal("0.01")
    vol_cap: Decimal = Decimal("3.00")
    include_long_itm_exercise_stt: bool = True
    physical_delivery_fee_rate: Decimal = Decimal("0")
    require_dividend_free_window: bool = True
    has_known_ex_dividend_in_window: bool = False
    gap_spot_shocks_pct: tuple[Decimal, ...] = (
        Decimal("-0.20"),
        Decimal("-0.15"),
        Decimal("-0.10"),
        Decimal("0.10"),
        Decimal("0.15"),
        Decimal("0.20"),
    )
    gap_vol_shocks_rel: tuple[Decimal, ...] = (Decimal("-0.35"), Decimal("0.50"))
    max_candidates_per_batch: int = 500
    fail_on_invalid_candidate: bool = False
    exit_freeze_policy: FreezeQuantityPolicy = FreezeQuantityPolicy.REJECT_ABOVE_FREEZE

    @field_validator("evaluation_horizon_days", mode="before")
    @classmethod
    def _v_eval_h(cls, value: object) -> int | None:
        if value is None:
            return None
        return _s_int(value, "evaluation_horizon_days", minimum=1, maximum=3650)

    @field_validator("min_historical_return_observations", mode="before")
    @classmethod
    def _v_min_hist(cls, value: object) -> int:
        return _s_int(value, "min_historical_return_observations", minimum=5, maximum=5_000)

    @field_validator("physical_tail_student_t_df", mode="before")
    @classmethod
    def _v_df(cls, value: object) -> int:
        return _s_int(value, "physical_tail_student_t_df", minimum=3, maximum=100)

    @field_validator("mc_paths", mode="before")
    @classmethod
    def _v_mc(cls, value: object) -> int:
        return _s_int(value, "mc_paths", minimum=100, maximum=10_000)

    @field_validator("random_seed", mode="before")
    @classmethod
    def _v_seed(cls, value: object) -> int:
        return _s_int(value, "random_seed", minimum=0, maximum=2_147_483_647)

    @field_validator("max_candidates_per_batch", mode="before")
    @classmethod
    def _v_max_cands(cls, value: object) -> int:
        return _s_int(value, "max_candidates_per_batch", minimum=1, maximum=5_000)

    @field_validator(
        "allow_horizon_scaling",
        "allow_theoretical_gbm_fallback",
        "allow_empirical_historical_distribution",
        "include_long_itm_exercise_stt",
        "require_dividend_free_window",
        "has_known_ex_dividend_in_window",
        "fail_on_invalid_candidate",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("exit_freeze_policy", mode="before")
    @classmethod
    def _v_efreeze(cls, value: object) -> FreezeQuantityPolicy:
        return _s_enum(value, FreezeQuantityPolicy, "exit_freeze_policy")

    @field_validator("leverage_beta", mode="before")
    @classmethod
    def _v_lev(cls, value: object) -> Decimal:
        val = _s_dec(value, "leverage_beta")
        if val < Decimal("-5") or val > _ZERO:
            raise StrategyValidationError(f"leverage_beta must lie in [-5, 0]; received {val}.")
        return val

    @field_validator("vol_floor", "vol_cap", mode="before")
    @classmethod
    def _v_vols(cls, value: object, info: Any) -> Decimal:
        val = _s_pos_dec(value, str(info.field_name))
        if val > Decimal("10"):
            raise StrategyValidationError(f"{info.field_name} cannot exceed 10.0; received {val}.")
        return val

    @field_validator("physical_delivery_fee_rate", mode="before")
    @classmethod
    def _v_pdeliv(cls, value: object) -> Decimal:
        val = _s_non_neg_dec(value, "physical_delivery_fee_rate")
        if val > Decimal("0.05"):
            raise StrategyValidationError("physical_delivery_fee_rate cannot exceed 0.05 (5%).")
        return val

    @field_validator("gap_spot_shocks_pct", mode="before")
    @classmethod
    def _v_spot_shocks(cls, value: object) -> tuple[Decimal, ...]:
        raw = _s_seq(value, "gap_spot_shocks_pct", max_items=25)
        if not raw:
            raise StrategyValidationError("gap_spot_shocks_pct cannot be empty.")
        cleaned = [_s_dec(x, "gap_spot_shocks_pct") for x in raw]
        for x in cleaned:
            if x <= Decimal("-1") or x > Decimal("5"):
                raise StrategyValidationError(f"gap_spot_shocks_pct entry {x} must lie in (-1, 5].")
        if len(set(cleaned)) != len(cleaned):
            raise StrategyValidationError("gap_spot_shocks_pct entries must be distinct.")
        return tuple(cleaned)

    @field_validator("gap_vol_shocks_rel", mode="before")
    @classmethod
    def _v_vol_shocks(cls, value: object) -> tuple[Decimal, ...]:
        raw = _s_seq(value, "gap_vol_shocks_rel", max_items=10)
        if not raw:
            raise StrategyValidationError("gap_vol_shocks_rel cannot be empty.")
        cleaned = [_s_dec(x, "gap_vol_shocks_rel") for x in raw]
        for x in cleaned:
            if x < Decimal("-0.99") or x > Decimal("5"):
                raise StrategyValidationError(
                    f"gap_vol_shocks_rel entry {x} must lie in [-0.99, 5]."
                )
        if len(set(cleaned)) != len(cleaned):
            raise StrategyValidationError("gap_vol_shocks_rel entries must be distinct.")
        return tuple(cleaned)

    @model_validator(mode="after")
    def _v_eval_cfg(self) -> StrategyEvaluationConfig:
        if self.vol_floor >= self.vol_cap:
            raise StrategyValidationError("vol_floor must be strictly less than vol_cap.")
        return self


class MeasuredMetricValue(BaseModel):
    """Explicit metric container pairing value, availability status, units & measure."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: EvaluationMetricStatus
    value: Decimal | None = None
    unit: str
    currency: str | None = None
    probability_measure: ProbabilityMeasure | None = None
    note: str | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> EvaluationMetricStatus:
        return _s_enum(value, EvaluationMetricStatus, "status")

    @field_validator("value", mode="before")
    @classmethod
    def _v_val(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _s_dec(value, "value")

    @field_validator("unit", mode="before")
    @classmethod
    def _v_unit(cls, value: object) -> str:
        return _s_text(value, "unit", max_len=64)

    @field_validator("currency", mode="before")
    @classmethod
    def _v_ccy(cls, value: object) -> str | None:
        if value is None:
            return None
        return _s_currency(value, "currency")

    @field_validator("probability_measure", mode="before")
    @classmethod
    def _v_pm(cls, value: object) -> ProbabilityMeasure | None:
        if value is None:
            return None
        return _s_enum(value, ProbabilityMeasure, "probability_measure")

    @field_validator("note", mode="before")
    @classmethod
    def _v_note(cls, value: object) -> str | None:
        return _s_opt_text(value, "note", max_len=512)

    @model_validator(mode="after")
    def _v_metric_status_value(self) -> MeasuredMetricValue:
        if self.status in (EvaluationMetricStatus.AVAILABLE, EvaluationMetricStatus.DEGRADED_PROXY):
            if self.value is None:
                raise StrategyValidationError(
                    f"MeasuredMetricValue status '{self.status.value}' requires non-None value."
                )
        elif self.value is not None:
            raise StrategyValidationError(
                f"MeasuredMetricValue with status '{self.status.value}' must have value=None."
            )
        return self


class ProbabilityMeasureMetadata(BaseModel):
    """Explicit physical distribution construction, sample, horizon, and provenance metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    measure: ProbabilityMeasure
    distribution_source: PhysicalDistributionSource
    sample_count: int
    student_t_df: int | None = None
    horizon_days: int
    horizon_scaled_proxy: bool = False
    target_unit: TargetUnit | None = None
    forecast_issue_utc: datetime | None = None
    provenance_origins: tuple[EpistemicOriginTag, ...]
    note: str

    @field_validator("measure", mode="before")
    @classmethod
    def _v_m(cls, value: object) -> ProbabilityMeasure:
        return _s_enum(value, ProbabilityMeasure, "measure")

    @field_validator("distribution_source", mode="before")
    @classmethod
    def _v_ds(cls, value: object) -> PhysicalDistributionSource:
        return _s_enum(value, PhysicalDistributionSource, "distribution_source")

    @field_validator("sample_count", mode="before")
    @classmethod
    def _v_sc(cls, value: object) -> int:
        return _s_int(value, "sample_count", minimum=0, maximum=10_000)

    @field_validator("student_t_df", mode="before")
    @classmethod
    def _v_df(cls, value: object) -> int | None:
        if value is None:
            return None
        return _s_int(value, "student_t_df", minimum=3, maximum=100)

    @field_validator("horizon_days", mode="before")
    @classmethod
    def _v_hd(cls, value: object) -> int:
        return _s_int(value, "horizon_days", minimum=1, maximum=3650)

    @field_validator("horizon_scaled_proxy", mode="before")
    @classmethod
    def _v_hsp(cls, value: object) -> bool:
        return _s_bool(value, "horizon_scaled_proxy")

    @field_validator("target_unit", mode="before")
    @classmethod
    def _v_tu(cls, value: object) -> TargetUnit | None:
        if value is None:
            return None
        return _s_enum(value, TargetUnit, "target_unit")

    @field_validator("forecast_issue_utc", mode="before")
    @classmethod
    def _v_fts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _s_utc(value, "forecast_issue_utc")

    @field_validator("provenance_origins", mode="before")
    @classmethod
    def _v_po(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "provenance_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("provenance_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "provenance_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator("note", mode="before")
    @classmethod
    def _v_note(cls, value: object) -> str:
        return _s_text(value, "note", max_len=512)

    @model_validator(mode="after")
    def _v_meta_invariants(self) -> ProbabilityMeasureMetadata:
        if self.measure != ProbabilityMeasure.PHYSICAL:
            raise StrategyEvaluationError(
                "ProbabilityMeasureMetadata must use ProbabilityMeasure.PHYSICAL."
            )
        if self.distribution_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE:
            if self.sample_count != 0:
                raise StrategyEvaluationError(
                    "DEGRADED_UNAVAILABLE distribution must report sample_count=0."
                )
        elif self.sample_count < 1:
            raise StrategyEvaluationError(
                "Non-unavailable physical distribution requires positive sample_count."
            )
        if (
            self.distribution_source == PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T
            and self.student_t_df is None
        ):
            raise StrategyEvaluationError("ML_CALIBRATED_STUDENT_T requires student_t_df.")
        return self


class RiskNeutralBenchmarkProxy(BaseModel):
    """Strictly isolated Q-measure ITM proxy (never conflated with physical POP)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    probability_measure: ProbabilityMeasure = ProbabilityMeasure.RISK_NEUTRAL
    metric_tag: str = "RISK_NEUTRAL_ITM_PROXY"
    status: EvaluationMetricStatus
    proxy_probability: Decimal | None = None
    note: str

    @field_validator("probability_measure", mode="before")
    @classmethod
    def _v_pm(cls, value: object) -> ProbabilityMeasure:
        return _s_enum(value, ProbabilityMeasure, "probability_measure")

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> EvaluationMetricStatus:
        return _s_enum(value, EvaluationMetricStatus, "status")

    @field_validator("metric_tag", "note", mode="before")
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=512)

    @field_validator("proxy_probability", mode="before")
    @classmethod
    def _v_prob(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        val = _s_dec(value, "proxy_probability")
        if val < _ZERO or val > _ONE:
            raise StrategyEvaluationError(
                f"risk_neutral proxy_probability must lie in [0, 1]; received {val}."
            )
        return val

    @model_validator(mode="after")
    def _v_q_proxy(self) -> RiskNeutralBenchmarkProxy:
        if self.probability_measure != ProbabilityMeasure.RISK_NEUTRAL:
            raise StrategyEvaluationError(
                "RiskNeutralBenchmarkProxy must use ProbabilityMeasure.RISK_NEUTRAL."
            )
        if self.metric_tag != "RISK_NEUTRAL_ITM_PROXY":
            raise StrategyEvaluationError(
                "RiskNeutralBenchmarkProxy.metric_tag must be 'RISK_NEUTRAL_ITM_PROXY'."
            )
        if self.status in (EvaluationMetricStatus.AVAILABLE, EvaluationMetricStatus.DEGRADED_PROXY):
            if self.proxy_probability is None:
                raise StrategyEvaluationError(
                    "Available RiskNeutralBenchmarkProxy requires proxy_probability."
                )
        elif self.proxy_probability is not None:
            raise StrategyEvaluationError(
                "Unavailable RiskNeutralBenchmarkProxy must keep proxy_probability=None."
            )
        return self


class CostAndFrictionSummary(BaseModel):
    """Explicit separation of known entry fees, entry/exit slippage & exercise STT."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    entry_gross_premium_cash_flow: Decimal
    net_initial_cash_flow: Decimal
    known_entry_transaction_cost: Decimal
    estimated_entry_slippage_cost: Decimal
    expected_exit_transaction_cost: Decimal | None = None
    expected_long_itm_exercise_stt: Decimal | None = None
    expected_physical_delivery_fee: Decimal | None = None
    estimated_exit_slippage_cost: Decimal | None = None
    expected_total_round_trip_cost: Decimal | None = None
    stress_15x_friction_cost: Decimal | None = None

    @field_validator("currency", mode="before")
    @classmethod
    def _v_ccy(cls, value: object) -> str:
        return _s_currency(value, "currency")

    @field_validator("entry_gross_premium_cash_flow", "net_initial_cash_flow", mode="before")
    @classmethod
    def _v_signed(cls, value: object, info: Any) -> Decimal:
        return _s_dec(value, str(info.field_name))

    @field_validator(
        "known_entry_transaction_cost",
        "estimated_entry_slippage_cost",
        mode="before",
    )
    @classmethod
    def _v_nonneg_req(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator(
        "expected_exit_transaction_cost",
        "expected_long_itm_exercise_stt",
        "expected_physical_delivery_fee",
        "estimated_exit_slippage_cost",
        "expected_total_round_trip_cost",
        "stress_15x_friction_cost",
        mode="before",
    )
    @classmethod
    def _v_nonneg_opt(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_non_neg_dec(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_costs(self) -> CostAndFrictionSummary:
        with calculation_decimal_context():
            expected_cf0 = self.entry_gross_premium_cash_flow - self.known_entry_transaction_cost
            if abs(self.net_initial_cash_flow - expected_cf0) > Decimal("1e-18"):
                raise StrategyEvaluationError(
                    "net_initial_cash_flow mismatches entry_gross_premium_cash_flow - "
                    "known_entry_transaction_cost."
                )
            if self.expected_total_round_trip_cost is not None:
                if (
                    self.expected_exit_transaction_cost is None
                    or self.estimated_exit_slippage_cost is None
                    or self.stress_15x_friction_cost is None
                ):
                    raise StrategyEvaluationError(
                        "expected_total_round_trip_cost requires exit cost components and "
                        "stress_15x_friction_cost."
                    )
                expected_rt = (
                    self.known_entry_transaction_cost
                    + self.estimated_entry_slippage_cost
                    + self.expected_exit_transaction_cost
                    + self.estimated_exit_slippage_cost
                )
                if abs(self.expected_total_round_trip_cost - expected_rt) > Decimal("1e-12"):
                    raise StrategyEvaluationError(
                        "expected_total_round_trip_cost mismatches component sum."
                    )
                if abs(self.stress_15x_friction_cost - (Decimal("1.5") * expected_rt)) > Decimal(
                    "1e-12"
                ):
                    raise StrategyEvaluationError(
                        "stress_15x_friction_cost must equal 1.5x expected_total_round_trip_cost."
                    )
                stt_val = self.expected_long_itm_exercise_stt or _ZERO
                deliv_val = self.expected_physical_delivery_fee or _ZERO
                if stt_val + deliv_val > self.expected_exit_transaction_cost + Decimal("0.01"):
                    raise StrategyEvaluationError(
                        "Exercise STT + physical delivery fee cannot exceed exit transaction cost."
                    )
            elif (
                self.expected_exit_transaction_cost is not None
                or self.expected_long_itm_exercise_stt is not None
                or self.expected_physical_delivery_fee is not None
                or self.estimated_exit_slippage_cost is not None
                or self.stress_15x_friction_cost is not None
            ):
                raise StrategyEvaluationError(
                    "Exit friction components require non-None expected_total_round_trip_cost."
                )
        return self


class CapitalAndRiskSummary(BaseModel):
    """Explicit separation of margin, CSP collateral, capital usage, max loss & gap loss."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    initial_margin_required: Decimal
    csp_gross_collateral: Decimal | None = None
    capital_required: Decimal
    max_profit_bound: BoundStatus
    max_profit_amount: Decimal | None = None
    max_loss_bound: BoundStatus
    max_loss_magnitude: Decimal | None = None
    practical_gap_loss_magnitude: Decimal

    @field_validator("currency", mode="before")
    @classmethod
    def _v_ccy(cls, value: object) -> str:
        return _s_currency(value, "currency")

    @field_validator("max_profit_bound", "max_loss_bound", mode="before")
    @classmethod
    def _v_bounds(cls, value: object, info: Any) -> BoundStatus:
        return _s_enum(value, BoundStatus, str(info.field_name))

    @field_validator(
        "initial_margin_required",
        "capital_required",
        "practical_gap_loss_magnitude",
        mode="before",
    )
    @classmethod
    def _v_req_nonneg(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator("csp_gross_collateral", "max_loss_magnitude", mode="before")
    @classmethod
    def _v_opt_nonneg(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_non_neg_dec(value, str(info.field_name))

    @field_validator("max_profit_amount", mode="before")
    @classmethod
    def _v_opt_signed(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _s_dec(value, "max_profit_amount")

    @model_validator(mode="after")
    def _v_cap_risk(self) -> CapitalAndRiskSummary:
        if self.max_profit_bound == BoundStatus.UNLIMITED and self.max_profit_amount is not None:
            raise StrategyEvaluationError(
                "UNLIMITED max_profit_bound must have max_profit_amount=None."
            )
        if self.max_loss_bound == BoundStatus.UNLIMITED and self.max_loss_magnitude is not None:
            raise StrategyEvaluationError(
                "UNLIMITED max_loss_bound must have max_loss_magnitude=None."
            )
        return self


def _empty_metric_records() -> Mapping[str, MeasuredMetricValue]:
    return MappingProxyType({})


class StrategyEvaluationMetrics(BaseModel):
    """Immutable per-candidate Stage 12.4 quantitative evaluation result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    family: StrategyFamily
    support_level: StrategySupportLevel
    risk_profile: PayoffRiskProfile
    currency: str
    as_of_utc: datetime
    market_context_id: str
    market_context_checksum_sha256: str
    evaluation_config_checksum_sha256: str
    metrics_checksum_sha256: str
    evaluation_horizon_days: int
    is_terminal_expiry_evaluation: bool
    evaluation_status: EvaluationStatus
    physical_status: EvaluationMetricStatus
    physical_source: PhysicalDistributionSource
    physical_metadata: ProbabilityMeasureMetadata
    physical_expected_net_pnl: Decimal | None = None
    physical_return_on_capital: Decimal | None = None
    physical_probability_of_profit: Decimal | None = None
    physical_var_95: Decimal | None = None
    physical_es_95: Decimal | None = None
    physical_var_99: Decimal | None = None
    physical_es_99: Decimal | None = None
    forecast_uncertainty_pnl_band: Decimal | None = None
    model_disagreement_pnl_impact: Decimal | None = None
    theoretical_mid_ev: Decimal | None = None
    net_ev_under_15x_friction: Decimal | None = None
    risk_neutral_itm_proxy: Decimal | None = None
    risk_neutral_metadata: RiskNeutralBenchmarkProxy
    costs: CostAndFrictionSummary
    capital_and_risk: CapitalAndRiskSummary
    theoretical_baseline_value: Decimal
    inception_mtm_minus_entry_pnl: Decimal
    payoff_report: StrategyPayoffReport | None = None
    greeks: StrategyGreeksSummary
    scenario_grid: ScenarioGridResult
    metric_records: Mapping[str, MeasuredMetricValue] = Field(default_factory=_empty_metric_records)
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    warnings: tuple[str, ...] = ()
    assumptions_notes: tuple[str, ...] = ()
    research_only: bool = True
    live_trading_authorized: bool = False

    @field_validator("candidate_id", "market_context_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("currency", mode="before")
    @classmethod
    def _v_ccy(cls, value: object) -> str:
        return _s_currency(value, "currency")

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("support_level", mode="before")
    @classmethod
    def _v_sup(cls, value: object) -> StrategySupportLevel:
        return _s_enum(value, StrategySupportLevel, "support_level")

    @field_validator("risk_profile", mode="before")
    @classmethod
    def _v_rp(cls, value: object) -> PayoffRiskProfile:
        return _s_enum(value, PayoffRiskProfile, "risk_profile")

    @field_validator("evaluation_status", mode="before")
    @classmethod
    def _v_es(cls, value: object) -> EvaluationStatus:
        return _s_enum(value, EvaluationStatus, "evaluation_status")

    @field_validator("physical_status", mode="before")
    @classmethod
    def _v_ps(cls, value: object) -> EvaluationMetricStatus:
        return _s_enum(value, EvaluationMetricStatus, "physical_status")

    @field_validator("physical_source", mode="before")
    @classmethod
    def _v_psrc(cls, value: object) -> PhysicalDistributionSource:
        return _s_enum(value, PhysicalDistributionSource, "physical_source")

    @field_validator(
        "market_context_checksum_sha256",
        "evaluation_config_checksum_sha256",
        "metrics_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator("evaluation_horizon_days", mode="before")
    @classmethod
    def _v_ehd(cls, value: object) -> int:
        return _s_int(value, "evaluation_horizon_days", minimum=1, maximum=3650)

    @field_validator(
        "is_terminal_expiry_evaluation",
        "is_synthetic",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator(
        "physical_expected_net_pnl",
        "physical_return_on_capital",
        "theoretical_mid_ev",
        "net_ev_under_15x_friction",
        "theoretical_baseline_value",
        "inception_mtm_minus_entry_pnl",
        mode="before",
    )
    @classmethod
    def _v_opt_signed(cls, value: object, info: Any) -> Decimal | None:
        fname = str(info.field_name)
        if fname in ("theoretical_baseline_value", "inception_mtm_minus_entry_pnl"):
            return _s_dec(value, fname)
        if value is None:
            return None
        return _s_dec(value, fname)

    @field_validator("physical_probability_of_profit", "risk_neutral_itm_proxy", mode="before")
    @classmethod
    def _v_opt_prob(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        val = _s_dec(value, str(info.field_name))
        if val < _ZERO or val > _ONE:
            raise StrategyEvaluationError(f"{info.field_name} must lie in [0, 1]; received {val}.")
        return val

    @field_validator(
        "physical_var_95",
        "physical_es_95",
        "physical_var_99",
        "physical_es_99",
        "forecast_uncertainty_pnl_band",
        "model_disagreement_pnl_impact",
        mode="before",
    )
    @classmethod
    def _v_opt_nonneg(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_non_neg_dec(value, str(info.field_name))

    @field_validator("metric_records", mode="before")
    @classmethod
    def _v_mrecs(cls, value: object) -> Mapping[str, MeasuredMetricValue]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("metric_records must be a mapping.")
        items = list(value.items())
        if len(items) > 64:
            raise StrategyResourceLimitError("metric_records exceeds limit of 64 entries.")
        cleaned: dict[str, MeasuredMetricValue] = {}
        for k, v in sorted(items, key=lambda kv: str(kv[0])):
            ck = _s_text(k, "metric_records.key", max_len=128)
            if isinstance(v, MeasuredMetricValue):
                cleaned[ck] = v
            elif isinstance(v, Mapping):
                cleaned[ck] = MeasuredMetricValue.model_validate(v)
            else:
                raise StrategyValidationError(
                    f"metric_records['{ck}'] must be a MeasuredMetricValue instance."
                )
        return MappingProxyType(cleaned)

    @field_serializer("metric_records")
    def _s_mrecs(
        self, value: Mapping[str, MeasuredMetricValue], info: SerializationInfo
    ) -> dict[str, Any]:
        mode = "json" if info.mode == "json" else "python"
        return {k: v.model_dump(mode=mode) for k, v in value.items()}

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw}, key=lambda o: o.value
            )
        )

    @field_validator("warnings", "assumptions_notes", mode="before")
    @classmethod
    def _v_str_tuples(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @model_validator(mode="after")
    def _v_eval_invariants(self) -> StrategyEvaluationMetrics:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyEvaluationMetrics never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "StrategyEvaluationMetrics must keep research_only=True."
            )
        exp_sup, exp_rp, _, _, exp_same_exp = _FAMILY_STRUCTURAL_TRUTH[self.family]
        if self.support_level != exp_sup or self.risk_profile != exp_rp:
            raise StrategyEvaluationError(
                f"Evaluation metrics '{self.family.value}' mismatch structural support/risk."
            )
        if self.support_level == StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG:
            raise StrategyEvaluationError(
                f"Unsupported family '{self.family.value}' cannot form evaluation metrics."
            )
        if self.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY:
            if self.payoff_report is not None:
                raise StrategyEvaluationError(
                    "Horizon-only family cannot attach same-expiry StrategyPayoffReport."
                )
            if self.is_terminal_expiry_evaluation:
                raise StrategyEvaluationError(
                    "Horizon-only family cannot report is_terminal_expiry_evaluation=True."
                )
        elif exp_same_exp and self.payoff_report is None:
            raise StrategyEvaluationError(
                "FULLY_SUPPORTED_SAME_EXPIRY evaluation requires non-None StrategyPayoffReport."
            )
        if self.costs.currency != self.currency or self.capital_and_risk.currency != self.currency:
            raise StrategyEvaluationError("costs and capital_and_risk currencies must match.")
        if self.greeks.currency != self.currency or self.scenario_grid.currency != self.currency:
            raise StrategyEvaluationError("greeks and scenario_grid currencies must match.")
        if self.payoff_report is not None and self.payoff_report.currency != self.currency:
            raise StrategyEvaluationError("payoff_report currency mismatch.")
        if self.risk_neutral_itm_proxy != self.risk_neutral_metadata.proxy_probability:
            raise StrategyEvaluationError(
                "risk_neutral_itm_proxy must match risk_neutral_metadata.proxy_probability."
            )
        if self.physical_source != self.physical_metadata.distribution_source:
            raise StrategyEvaluationError(
                "physical_source must match physical_metadata.distribution_source."
            )
        if self.physical_metadata.horizon_days != self.evaluation_horizon_days:
            raise StrategyEvaluationError(
                "physical_metadata.horizon_days must match evaluation_horizon_days."
            )
        object.__setattr__(self, "metric_records", MappingProxyType(dict(self.metric_records)))

        phys_fields = (
            self.physical_expected_net_pnl,
            self.physical_return_on_capital,
            self.physical_probability_of_profit,
            self.physical_var_95,
            self.physical_es_95,
            self.physical_var_99,
            self.physical_es_99,
            self.forecast_uncertainty_pnl_band,
            self.theoretical_mid_ev,
            self.net_ev_under_15x_friction,
        )
        if self.physical_status in (
            EvaluationMetricStatus.AVAILABLE,
            EvaluationMetricStatus.DEGRADED_PROXY,
        ):
            if self.physical_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE:
                raise StrategyEvaluationError(
                    "DEGRADED_UNAVAILABLE physical_source cannot pair with AVAILABLE status."
                )
            if any(val is None for val in phys_fields):
                raise StrategyEvaluationError(
                    "Available physical evaluation status requires all core physical metrics."
                )
            assert self.physical_var_95 is not None
            assert self.physical_es_95 is not None
            assert self.physical_var_99 is not None
            assert self.physical_es_99 is not None
            if self.physical_es_95 < self.physical_var_95:
                raise StrategyEvaluationError("physical_es_95 cannot be less than physical_var_95.")
            if self.physical_var_99 < self.physical_var_95:
                raise StrategyEvaluationError(
                    "physical_var_99 cannot be less than physical_var_95."
                )
            if self.physical_es_99 < self.physical_var_99:
                raise StrategyEvaluationError("physical_es_99 cannot be less than physical_var_99.")
            if self.physical_es_99 < self.physical_es_95:
                raise StrategyEvaluationError("physical_es_99 cannot be less than physical_es_95.")
        else:
            if any(val is not None for val in phys_fields) or (
                self.model_disagreement_pnl_impact is not None
            ):
                raise StrategyEvaluationError(
                    f"Unavailable/unsupported physical_status '{self.physical_status.value}' "
                    "must keep all physical metrics as None (never substitute zero)."
                )
        if (
            EpistemicOriginTag.SYNTHETIC_TEST in self.data_origins
            or EpistemicOriginTag.SYNTHETIC_TEST in self.physical_metadata.provenance_origins
        ) and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Synthetic provenance requires StrategyEvaluationMetrics.is_synthetic=True."
            )
        return self


class StrategyEvaluationBatchResult(BaseModel):
    """Immutable deterministic output of batch candidate evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_id: str
    as_of_utc: datetime
    operating_mode: OperatingMode
    market_context_id: str
    market_context_checksum_sha256: str
    evaluation_config_checksum_sha256: str
    batch_checksum_sha256: str
    evaluated: tuple[StrategyEvaluationMetrics, ...] = ()
    rejections: tuple[StrategyRejectionRecord, ...] = ()
    evaluated_count: int = 0
    rejection_count: int = 0
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    research_only: bool = True
    live_trading_authorized: bool = False

    @field_validator("batch_id", "market_context_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator(
        "market_context_checksum_sha256",
        "evaluation_config_checksum_sha256",
        "batch_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator("evaluated", mode="before")
    @classmethod
    def _v_evals(cls, value: object) -> tuple[StrategyEvaluationMetrics, ...]:
        raw = _s_seq(value, "evaluated", max_items=5_000)
        items: list[StrategyEvaluationMetrics] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, StrategyEvaluationMetrics):
                raise StrategyValidationError(
                    f"evaluated[{idx}] must be a StrategyEvaluationMetrics instance."
                )
            items.append(item)
        return tuple(items)

    @field_validator("rejections", mode="before")
    @classmethod
    def _v_rejs(cls, value: object) -> tuple[StrategyRejectionRecord, ...]:
        raw = _s_seq(value, "rejections", max_items=50_000)
        items: list[StrategyRejectionRecord] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, StrategyRejectionRecord):
                raise StrategyValidationError(
                    f"rejections[{idx}] must be a StrategyRejectionRecord instance."
                )
            items.append(item)
        return tuple(items)

    @field_validator("evaluated_count", "rejection_count", mode="before")
    @classmethod
    def _v_counts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=1_000_000)

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw}, key=lambda o: o.value
            )
        )

    @field_validator("is_synthetic", "research_only", "live_trading_authorized", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_batch(self) -> StrategyEvaluationBatchResult:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyEvaluationBatchResult never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "StrategyEvaluationBatchResult must keep research_only=True."
            )
        if self.evaluated_count != len(self.evaluated):
            raise StrategyValidationError("evaluated_count must match len(evaluated).")
        if self.rejection_count != len(self.rejections):
            raise StrategyValidationError("rejection_count must match len(rejections).")
        if len({e.candidate_id for e in self.evaluated}) != len(self.evaluated):
            raise StrategyValidationError(
                "StrategyEvaluationBatchResult cannot contain duplicate candidate_ids."
            )
        has_synth = EpistemicOriginTag.SYNTHETIC_TEST in self.data_origins or any(
            e.is_synthetic for e in self.evaluated
        )
        if has_synth and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Synthetic candidate/origin requires batch is_synthetic=True."
            )
        if self.operating_mode == OperatingMode.LIVE_ANALYTICAL and (
            self.is_synthetic or has_synth
        ):
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL StrategyEvaluationBatchResult cannot contain synthetic data."
            )
        batch_origins = set(self.data_origins)
        for ev in self.evaluated:
            if ev.as_of_utc != self.as_of_utc:
                raise StrategyContextError(
                    f"Evaluated item '{ev.candidate_id}' as_of_utc mismatches batch."
                )
            if (
                ev.market_context_id != self.market_context_id
                or ev.market_context_checksum_sha256 != self.market_context_checksum_sha256
            ):
                raise StrategyDataProvenanceError(
                    f"Evaluated item '{ev.candidate_id}' mismatches batch context identity."
                )
            if ev.evaluation_config_checksum_sha256 != self.evaluation_config_checksum_sha256:
                raise StrategyDataProvenanceError(
                    f"Evaluated item '{ev.candidate_id}' mismatches batch config checksum."
                )
            if not set(ev.data_origins).issubset(batch_origins):
                raise StrategyDataProvenanceError(
                    f"Evaluated item '{ev.candidate_id}' origins missing from batch data_origins."
                )
        return self


@contextmanager
def _isolated_stage125_decimal_context() -> Iterator[None]:
    ctx = Context(
        prec=50,
        rounding=ROUND_HALF_EVEN,
        traps=[DivisionByZero, FloatOperation, InvalidOperation, Overflow],
    )
    with localcontext(ctx):
        yield


def _empty_dec_map() -> Mapping[str, Decimal]:
    return MappingProxyType({})


def _empty_str_map() -> Mapping[str, str]:
    return MappingProxyType({})


def _empty_tail_method_map() -> Mapping[RiskMethodology, PortfolioTailRiskMethodImpact]:
    return MappingProxyType({})


def _empty_margin_sched_map() -> Mapping[str, MarginScheduleConfig]:
    return MappingProxyType({})


def _v_str_dec_mapping(
    value: object,
    field_name: str,
    *,
    non_negative: bool = False,
    currency_keys: bool = False,
    max_items: int = 256,
) -> Mapping[str, Decimal]:
    if not isinstance(value, Mapping):
        raise StrategyValidationError(f"{field_name} must be a mapping.")
    if len(value) > max_items:
        raise StrategyResourceLimitError(
            f"{field_name} entries ({len(value)}) exceed limit ({max_items})."
        )
    out: dict[str, Decimal] = {}
    for k, v in value.items():
        clean_k = (
            _s_currency(k, f"{field_name}.key")
            if currency_keys
            else _s_text(k, f"{field_name}.key", max_len=128)
        )
        clean_v = (
            _s_non_neg_dec(v, f"{field_name}[{clean_k}]")
            if non_negative
            else _s_dec(v, f"{field_name}[{clean_k}]")
        )
        out[clean_k] = clean_v
    return MappingProxyType({k: out[k] for k in sorted(out.keys())})


class PortfolioOverlayConfig(BaseModel):
    """Explicit institutional risk limits and overlay policies for Stage 12.5 assessment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    warning_utilization_ratio: Decimal = Decimal("0.85")
    preferred_risk_methodology: RiskMethodology | None = None
    use_conservative_max_tail_risk: bool = False
    require_portfolio_assessment: bool = False
    require_tail_risk_when_limits_configured: bool = True
    allow_stale_portfolio_inputs: bool = False
    allow_cross_currency_cash_pooling: bool = False
    exempt_single_asset_hhi_when_hedging: bool = True
    block_on_concentration_breach: bool = True
    block_on_unchanged_existing_breach: bool = False

    # Cash, collateral, and margin limits
    min_free_cash_base: Decimal = Decimal("0")
    min_free_cash_ratio_to_equity: Decimal | None = None
    max_margin_to_equity_ratio: Decimal | None = None
    max_incremental_margin_to_equity_ratio: Decimal | None = None
    existing_reserved_cash_by_currency: Mapping[str, Decimal] = Field(
        default_factory=_empty_dec_map
    )
    margin_schedules_by_currency: Mapping[str, MarginScheduleConfig] = Field(
        default_factory=_empty_margin_sched_map
    )
    existing_spread_groups: tuple[tuple[tuple[str, ...], Decimal], ...] = ()
    existing_csp_contract_ids: tuple[str, ...] = ()

    # Exposure & concentration limits
    max_single_underlying_notional_share: Decimal | None = None
    max_portfolio_hhi_concentration: Decimal | None = None
    max_single_underlying_es_share: Decimal | None = None
    max_sector_notional_share: Decimal | None = None
    max_currency_exposure_share: Decimal | None = None
    max_expiry_bucket_notional_share: Decimal | None = None
    max_gross_notional_to_equity_ratio: Decimal | None = None
    asset_sectors: Mapping[str, str] = Field(default_factory=_empty_str_map)

    # Base-currency portfolio Greek limits
    max_abs_dollar_delta_base: Decimal | None = None
    max_abs_vega_base: Decimal | None = None
    max_abs_theta_base: Decimal | None = None
    max_abs_rho_base: Decimal | None = None
    max_negative_net_delta_base: Decimal | None = None
    max_positive_net_delta_base: Decimal | None = None
    max_abs_dollar_delta_to_equity_ratio: Decimal | None = None
    max_abs_vega_to_equity_ratio: Decimal | None = None

    # Portfolio VaR / Expected Shortfall limits (base currency positive loss magnitudes)
    max_portfolio_var_base: Decimal | None = None
    max_portfolio_es_base: Decimal | None = None
    max_incremental_var_base: Decimal | None = None
    max_incremental_es_base: Decimal | None = None
    max_var_to_equity_ratio: Decimal | None = None
    max_es_to_equity_ratio: Decimal | None = None

    # Stress loss limits (base currency positive loss magnitudes)
    max_portfolio_stress_loss_base: Decimal | None = None
    max_incremental_stress_loss_base: Decimal | None = None
    max_stress_loss_to_equity_ratio: Decimal | None = None

    # Resource cap for batch evaluation
    max_batch_candidates: int = 500

    @field_validator("warning_utilization_ratio", mode="before")
    @classmethod
    def _v_warn_ratio(cls, value: object) -> Decimal:
        val = _s_pos_dec(value, "warning_utilization_ratio")
        if val >= _ONE:
            raise StrategyValidationError(
                "warning_utilization_ratio must be strictly inside (0, 1)."
            )
        return val

    @field_validator("preferred_risk_methodology", mode="before")
    @classmethod
    def _v_pref_meth(cls, value: object) -> RiskMethodology | None:
        if value is None:
            return None
        return _s_enum(value, RiskMethodology, "preferred_risk_methodology")

    @field_validator(
        "use_conservative_max_tail_risk",
        "require_portfolio_assessment",
        "require_tail_risk_when_limits_configured",
        "allow_stale_portfolio_inputs",
        "allow_cross_currency_cash_pooling",
        "exempt_single_asset_hhi_when_hedging",
        "block_on_concentration_breach",
        "block_on_unchanged_existing_breach",
        mode="before",
    )
    @classmethod
    def _v_bool_flags(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("min_free_cash_base", mode="before")
    @classmethod
    def _v_min_free(cls, value: object) -> Decimal:
        return _s_non_neg_dec(value, "min_free_cash_base")

    @field_validator(
        "min_free_cash_ratio_to_equity",
        "max_single_underlying_notional_share",
        "max_portfolio_hhi_concentration",
        "max_single_underlying_es_share",
        "max_sector_notional_share",
        "max_currency_exposure_share",
        "max_expiry_bucket_notional_share",
        mode="before",
    )
    @classmethod
    def _v_unit_shares(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        fname = str(info.field_name)
        val = (
            _s_non_neg_dec(value, fname)
            if fname == "min_free_cash_ratio_to_equity"
            else _s_pos_dec(value, fname)
        )
        if val > _ONE:
            raise StrategyValidationError(f"{fname} cannot exceed 1 (received {val}).")
        return val

    @field_validator(
        "max_margin_to_equity_ratio",
        "max_incremental_margin_to_equity_ratio",
        "max_gross_notional_to_equity_ratio",
        "max_abs_dollar_delta_to_equity_ratio",
        "max_abs_vega_to_equity_ratio",
        "max_var_to_equity_ratio",
        "max_es_to_equity_ratio",
        "max_stress_loss_to_equity_ratio",
        mode="before",
    )
    @classmethod
    def _v_pos_ratios(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _s_pos_dec(value, str(info.field_name))

    @field_validator(
        "max_abs_dollar_delta_base",
        "max_abs_vega_base",
        "max_abs_theta_base",
        "max_abs_rho_base",
        "max_negative_net_delta_base",
        "max_positive_net_delta_base",
        "max_portfolio_var_base",
        "max_portfolio_es_base",
        "max_incremental_var_base",
        "max_incremental_es_base",
        "max_portfolio_stress_loss_base",
        "max_incremental_stress_loss_base",
        mode="before",
    )
    @classmethod
    def _v_nonneg_caps(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_non_neg_dec(value, str(info.field_name))

    @field_validator("existing_reserved_cash_by_currency", mode="before")
    @classmethod
    def _v_reserved_cash(cls, value: object) -> Mapping[str, Decimal]:
        return _v_str_dec_mapping(
            value,
            "existing_reserved_cash_by_currency",
            non_negative=True,
            currency_keys=True,
            max_items=64,
        )

    @field_validator("margin_schedules_by_currency", mode="before")
    @classmethod
    def _v_margin_scheds(cls, value: object) -> Mapping[str, MarginScheduleConfig]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("margin_schedules_by_currency must be a mapping.")
        if len(value) > 64:
            raise StrategyResourceLimitError("margin_schedules_by_currency exceeds 64 entries.")
        out: dict[str, MarginScheduleConfig] = {}
        for k, v in value.items():
            ccy = _s_currency(k, "margin_schedules_by_currency.key")
            sched = (
                v
                if isinstance(v, MarginScheduleConfig)
                else MarginScheduleConfig.model_validate(v)
                if isinstance(v, Mapping)
                else None
            )
            if sched is None:
                raise StrategyValidationError(
                    f"margin_schedules_by_currency[{ccy}] must be MarginScheduleConfig."
                )
            if sched.currency != ccy:
                raise StrategyPortfolioError(
                    f"margin_schedules_by_currency[{ccy}] schedule currency '{sched.currency}' "
                    f"mismatches key '{ccy}'."
                )
            out[ccy] = sched
        return MappingProxyType({k: out[k] for k in sorted(out.keys())})

    @field_validator("existing_spread_groups", mode="before")
    @classmethod
    def _v_ex_spreads(cls, value: object) -> tuple[tuple[tuple[str, ...], Decimal], ...]:
        raw = _s_seq(value, "existing_spread_groups", max_items=128)
        out: list[tuple[tuple[str, ...], Decimal]] = []
        seen_cids: set[str] = set()
        for idx, entry in enumerate(raw):
            if (
                isinstance(entry, (str, bytes))
                or not isinstance(entry, Sequence)
                or len(entry) != 2
            ):
                raise StrategyValidationError(
                    f"existing_spread_groups[{idx}] must be a 2-tuple (contract_ids, max_loss)."
                )
            raw_cids = _s_seq(entry[0], f"existing_spread_groups[{idx}][0]", max_items=16)
            cids = tuple(
                _s_text(c, f"existing_spread_groups[{idx}][0][]", max_len=128) for c in raw_cids
            )
            if len(cids) < 2 or len(set(cids)) != len(cids):
                raise StrategyValidationError(
                    f"existing_spread_groups[{idx}] requires at least 2 unique contract IDs."
                )
            if seen_cids & set(cids):
                raise StrategyPortfolioError(
                    "existing_spread_groups cannot assign a contract ID to multiple groups."
                )
            seen_cids.update(cids)
            cap_val = _s_non_neg_dec(entry[1], f"existing_spread_groups[{idx}][1]")
            out.append((cids, cap_val))
        return tuple(out)

    @field_validator("existing_csp_contract_ids", mode="before")
    @classmethod
    def _v_ex_csps(cls, value: object) -> tuple[str, ...]:
        raw = _s_seq(value, "existing_csp_contract_ids", max_items=256)
        cleaned = {_s_text(x, "existing_csp_contract_ids[]", max_len=128) for x in raw}
        return tuple(sorted(cleaned))

    @field_validator("asset_sectors", mode="before")
    @classmethod
    def _v_sectors(cls, value: object) -> Mapping[str, str]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("asset_sectors must be a mapping.")
        if len(value) > 256:
            raise StrategyResourceLimitError("asset_sectors exceeds 256 entries.")
        out: dict[str, str] = {}
        for k, v in value.items():
            aid = _s_text(k, "asset_sectors.key", max_len=128)
            sec = _s_text(v, f"asset_sectors[{aid}]", max_len=64)
            out[aid] = sec
        return MappingProxyType({k: out[k] for k in sorted(out.keys())})

    @field_validator("max_batch_candidates", mode="before")
    @classmethod
    def _v_max_batch(cls, value: object) -> int:
        return _s_int(value, "max_batch_candidates", minimum=1, maximum=5_000)

    @field_serializer(
        "existing_reserved_cash_by_currency", "asset_sectors", "margin_schedules_by_currency"
    )
    def _ser_maps(self, value: Mapping[str, Any], info: SerializationInfo) -> dict[str, Any]:
        mode = "json" if info.mode == "json" else "python"
        out: dict[str, Any] = {}
        for k, v in value.items():
            if isinstance(v, Decimal):
                out[k] = str(v)
            elif isinstance(v, MarginScheduleConfig):
                out[k] = v.model_dump(mode=mode)
            else:
                out[k] = v
        return out

    @model_validator(mode="after")
    def _v_overlay_cfg(self) -> PortfolioOverlayConfig:
        object.__setattr__(
            self,
            "existing_reserved_cash_by_currency",
            MappingProxyType(dict(self.existing_reserved_cash_by_currency)),
        )
        object.__setattr__(
            self,
            "margin_schedules_by_currency",
            MappingProxyType(dict(self.margin_schedules_by_currency)),
        )
        object.__setattr__(self, "asset_sectors", MappingProxyType(dict(self.asset_sectors)))
        if (
            self.max_portfolio_var_base is not None
            and self.max_portfolio_es_base is not None
            and self.max_portfolio_es_base < self.max_portfolio_var_base
        ):
            raise StrategyValidationError(
                "max_portfolio_es_base cannot be smaller than max_portfolio_var_base."
            )
        if (
            self.max_var_to_equity_ratio is not None
            and self.max_es_to_equity_ratio is not None
            and self.max_es_to_equity_ratio < self.max_var_to_equity_ratio
        ):
            raise StrategyValidationError(
                "max_es_to_equity_ratio cannot be smaller than max_var_to_equity_ratio."
            )
        return self


class PortfolioExposureSummary(BaseModel):
    """Snapshot of base-currency portfolio valuation, Greeks, and concentration metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_currency: str
    portfolio_equity_base: Decimal
    option_market_value_base: Decimal
    cash_balance_base: Decimal
    total_gross_notional_base: Decimal
    dollar_delta_base: Decimal
    vega_base: Decimal
    theta_base: Decimal
    rho_base: Decimal
    active_asset_count: int
    active_strategy_count: int
    active_position_count: int
    hhi_notional_concentration: Decimal
    max_single_underlying_notional_share: Decimal
    max_single_underlying_asset_id: str | None = None
    asset_notional_shares: Mapping[str, Decimal] = Field(default_factory=_empty_dec_map)
    asset_dollar_deltas_base: Mapping[str, Decimal] = Field(default_factory=_empty_dec_map)
    currency_exposure_shares: Mapping[str, Decimal] = Field(default_factory=_empty_dec_map)
    foreign_currency_exposure_shares: Mapping[str, Decimal] = Field(default_factory=_empty_dec_map)
    expiry_bucket_shares: Mapping[str, Decimal] = Field(default_factory=_empty_dec_map)
    sector_notional_shares: Mapping[str, Decimal] | None = None

    @field_validator("base_currency", mode="before")
    @classmethod
    def _v_ccy(cls, value: object) -> str:
        return _s_currency(value, "base_currency")

    @field_validator(
        "portfolio_equity_base",
        "option_market_value_base",
        "cash_balance_base",
        "dollar_delta_base",
        "vega_base",
        "theta_base",
        "rho_base",
        mode="before",
    )
    @classmethod
    def _v_signed(cls, value: object, info: Any) -> Decimal:
        return _s_dec(value, str(info.field_name))

    @field_validator(
        "total_gross_notional_base",
        "hhi_notional_concentration",
        "max_single_underlying_notional_share",
        mode="before",
    )
    @classmethod
    def _v_nonneg(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator(
        "active_asset_count",
        "active_strategy_count",
        "active_position_count",
        mode="before",
    )
    @classmethod
    def _v_counts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=100_000)

    @field_validator("max_single_underlying_asset_id", mode="before")
    @classmethod
    def _v_max_aid(cls, value: object) -> str | None:
        return _s_opt_text(value, "max_single_underlying_asset_id", max_len=128)

    @field_validator(
        "asset_notional_shares",
        "asset_dollar_deltas_base",
        "currency_exposure_shares",
        "foreign_currency_exposure_shares",
        "expiry_bucket_shares",
        mode="before",
    )
    @classmethod
    def _v_maps(cls, value: object, info: Any) -> Mapping[str, Decimal]:
        fname = str(info.field_name)
        return _v_str_dec_mapping(
            value,
            fname,
            non_negative=(fname != "asset_dollar_deltas_base"),
            currency_keys=fname.endswith("currency_exposure_shares"),
            max_items=512,
        )

    @field_validator("sector_notional_shares", mode="before")
    @classmethod
    def _v_sec_map(cls, value: object) -> Mapping[str, Decimal] | None:
        if value is None:
            return None
        return _v_str_dec_mapping(
            value,
            "sector_notional_shares",
            non_negative=True,
            currency_keys=False,
            max_items=256,
        )

    @field_serializer(
        "asset_notional_shares",
        "asset_dollar_deltas_base",
        "currency_exposure_shares",
        "foreign_currency_exposure_shares",
        "expiry_bucket_shares",
        "sector_notional_shares",
    )
    def _ser_dec_maps(self, value: Mapping[str, Decimal] | None) -> dict[str, str] | None:
        if value is None:
            return None
        return {k: str(v) for k, v in value.items()}

    @model_validator(mode="after")
    def _v_summary(self) -> PortfolioExposureSummary:
        upper_bound = Decimal("1.000000000000000001")
        if (
            self.hhi_notional_concentration > upper_bound
            or self.max_single_underlying_notional_share > upper_bound
        ):
            raise StrategyPortfolioError("Concentration metrics cannot exceed 1.")
        for fname in (
            "asset_notional_shares",
            "asset_dollar_deltas_base",
            "currency_exposure_shares",
            "foreign_currency_exposure_shares",
            "expiry_bucket_shares",
        ):
            object.__setattr__(self, fname, MappingProxyType(dict(getattr(self, fname))))
        if self.sector_notional_shares is not None:
            object.__setattr__(
                self, "sector_notional_shares", MappingProxyType(dict(self.sector_notional_shares))
            )
        return self


class IncrementalExposureDelta(BaseModel):
    """Exact difference `pro_forma - baseline` across base-currency valuation and Greeks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    delta_option_market_value_base: Decimal
    delta_cash_balance_base: Decimal
    delta_equity_base: Decimal
    delta_gross_notional_base: Decimal
    delta_dollar_delta_base: Decimal
    delta_vega_base: Decimal
    delta_theta_base: Decimal
    delta_rho_base: Decimal
    delta_hhi_notional: Decimal
    delta_max_single_underlying_share: Decimal
    candidate_inception_mtm_pnl_base: Decimal
    candidate_asset_before_notional_share: Decimal
    candidate_asset_after_notional_share: Decimal

    @field_validator(
        "delta_option_market_value_base",
        "delta_cash_balance_base",
        "delta_equity_base",
        "delta_gross_notional_base",
        "delta_dollar_delta_base",
        "delta_vega_base",
        "delta_theta_base",
        "delta_rho_base",
        "delta_hhi_notional",
        "delta_max_single_underlying_share",
        "candidate_inception_mtm_pnl_base",
        mode="before",
    )
    @classmethod
    def _v_signed(cls, value: object, info: Any) -> Decimal:
        return _s_dec(value, str(info.field_name))

    @field_validator(
        "candidate_asset_before_notional_share",
        "candidate_asset_after_notional_share",
        mode="before",
    )
    @classmethod
    def _v_shares(cls, value: object, info: Any) -> Decimal:
        val = _s_non_neg_dec(value, str(info.field_name))
        if val > Decimal("1.000000000000000001"):
            raise StrategyPortfolioError(f"{info.field_name} cannot exceed 1.")
        return val


class PortfolioCapitalMarginImpact(BaseModel):
    """Cash, locked CSP collateral, and portfolio-recomputed margin impact (no double count)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_currency: str
    candidate_currency: str
    fx_rate_to_base: Decimal
    margin_basis: str
    baseline_cash_cand_ccy: Decimal
    pro_forma_cash_cand_ccy: Decimal
    candidate_cf0_local: Decimal
    baseline_locked_cash_cand_ccy: Decimal
    incremental_locked_cash_cand_ccy: Decimal
    pro_forma_locked_cash_cand_ccy: Decimal
    baseline_free_cash_cand_ccy: Decimal
    pro_forma_free_cash_cand_ccy: Decimal
    baseline_cash_base: Decimal
    pro_forma_cash_base: Decimal
    baseline_locked_cash_base: Decimal
    incremental_locked_cash_base: Decimal
    pro_forma_locked_cash_base: Decimal
    baseline_free_cash_base: Decimal
    pro_forma_free_cash_base: Decimal
    baseline_margin_cand_ccy: Decimal | None = None
    pro_forma_margin_cand_ccy: Decimal | None = None
    incremental_margin_cand_ccy: Decimal
    portfolio_margin_offset_cand_ccy: Decimal
    csp_gross_collateral_cand_ccy: Decimal | None = None
    pro_forma_equity_base: Decimal
    margin_to_equity_ratio: Decimal | None = None
    free_cash_to_equity_ratio: Decimal | None = None
    cash_sufficient: bool
    sufficient_local_cash: bool
    sufficient_base_cash: bool
    margin_status: PortfolioConstraintStatus

    @field_validator("base_currency", "candidate_currency", mode="before")
    @classmethod
    def _v_ccys(cls, value: object, info: Any) -> str:
        return _s_currency(value, str(info.field_name))

    @field_validator("fx_rate_to_base", mode="before")
    @classmethod
    def _v_fx(cls, value: object) -> Decimal:
        return _s_pos_dec(value, "fx_rate_to_base")

    @field_validator("margin_basis", mode="before")
    @classmethod
    def _v_basis(cls, value: object) -> str:
        return _s_text(value, "margin_basis", max_len=64)

    @field_validator(
        "baseline_cash_cand_ccy",
        "pro_forma_cash_cand_ccy",
        "candidate_cf0_local",
        "incremental_locked_cash_cand_ccy",
        "baseline_free_cash_cand_ccy",
        "pro_forma_free_cash_cand_ccy",
        "baseline_cash_base",
        "pro_forma_cash_base",
        "incremental_locked_cash_base",
        "baseline_free_cash_base",
        "pro_forma_free_cash_base",
        "incremental_margin_cand_ccy",
        "portfolio_margin_offset_cand_ccy",
        "pro_forma_equity_base",
        mode="before",
    )
    @classmethod
    def _v_req_signed(cls, value: object, info: Any) -> Decimal:
        return _s_dec(value, str(info.field_name))

    @field_validator("free_cash_to_equity_ratio", mode="before")
    @classmethod
    def _v_opt_signed_ratio(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _s_dec(value, "free_cash_to_equity_ratio")

    @field_validator(
        "baseline_locked_cash_cand_ccy",
        "pro_forma_locked_cash_cand_ccy",
        "baseline_locked_cash_base",
        "pro_forma_locked_cash_base",
        "baseline_margin_cand_ccy",
        "pro_forma_margin_cand_ccy",
        "csp_gross_collateral_cand_ccy",
        "margin_to_equity_ratio",
        mode="before",
    )
    @classmethod
    def _v_opt_nonneg(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_non_neg_dec(value, str(info.field_name))

    @field_validator(
        "cash_sufficient", "sufficient_local_cash", "sufficient_base_cash", mode="before"
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("margin_status", mode="before")
    @classmethod
    def _v_status(cls, value: object) -> PortfolioConstraintStatus:
        return _s_enum(value, PortfolioConstraintStatus, "margin_status")

    @model_validator(mode="after")
    def _v_cap_margin(self) -> PortfolioCapitalMarginImpact:
        if self.cash_sufficient != (self.sufficient_local_cash and self.sufficient_base_cash):
            raise StrategyPortfolioError(
                "cash_sufficient must equal sufficient_local_cash and sufficient_base_cash."
            )
        if not self.cash_sufficient and self.margin_status != PortfolioConstraintStatus.BREACH:
            raise StrategyPortfolioError(
                "Insufficient cash requires margin_status=PortfolioConstraintStatus.BREACH."
            )
        if self.pro_forma_equity_base <= _ZERO and (
            self.margin_to_equity_ratio is not None or self.free_cash_to_equity_ratio is not None
        ):
            raise StrategyPortfolioError(
                "Non-positive pro_forma_equity_base cannot report equity ratios."
            )
        with _isolated_stage125_decimal_context():
            scale = max(
                Decimal("1"),
                abs(self.baseline_cash_cand_ccy),
                abs(self.baseline_locked_cash_cand_ccy),
                abs(self.pro_forma_cash_cand_ccy),
                abs(self.pro_forma_locked_cash_cand_ccy),
                abs(self.baseline_cash_base),
                abs(self.baseline_locked_cash_base),
                abs(self.pro_forma_cash_base),
                abs(self.pro_forma_locked_cash_base),
            )
            tol = max(Decimal("1e-18"), Decimal("1e-24") * scale)
            exp_base_free_loc = self.baseline_cash_cand_ccy - self.baseline_locked_cash_cand_ccy
            exp_pro_free_loc = self.pro_forma_cash_cand_ccy - self.pro_forma_locked_cash_cand_ccy
            exp_base_free_b = self.baseline_cash_base - self.baseline_locked_cash_base
            exp_pro_free_b = self.pro_forma_cash_base - self.pro_forma_locked_cash_base
            bad_math = (
                abs(self.baseline_free_cash_cand_ccy - exp_base_free_loc) > tol
                or abs(self.pro_forma_free_cash_cand_ccy - exp_pro_free_loc) > tol
                or abs(self.baseline_free_cash_base - exp_base_free_b) > tol
                or abs(self.pro_forma_free_cash_base - exp_pro_free_b) > tol
            )
        if bad_math:
            raise StrategyPortfolioError(
                "Capital margin free-cash fields mismatch cash minus locked collateral."
            )
        return self


class PortfolioTailRiskMethodImpact(BaseModel):
    """Tail risk comparison (baseline vs pro-forma) for a single Phase 9 methodology."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    methodology: RiskMethodology
    confidence_level: Decimal
    horizon: RiskHorizon
    baseline_var_base: Decimal
    pro_forma_var_base: Decimal
    incremental_var_base: Decimal
    baseline_es_base: Decimal
    pro_forma_es_base: Decimal
    incremental_es_base: Decimal
    baseline_diversification_ratio: Decimal | None = None
    pro_forma_diversification_ratio: Decimal | None = None
    baseline_diversification_benefit_es: Decimal | None = None
    pro_forma_diversification_benefit_es: Decimal | None = None
    candidate_asset_baseline_component_es: Decimal | None = None
    candidate_asset_pro_forma_component_es: Decimal | None = None
    candidate_asset_es_share: Decimal | None = None
    is_risk_reducing_on_es: bool
    warnings: tuple[str, ...] = ()

    @field_validator("methodology", mode="before")
    @classmethod
    def _v_meth(cls, value: object) -> RiskMethodology:
        return _s_enum(value, RiskMethodology, "methodology")

    @field_validator("horizon", mode="before")
    @classmethod
    def _v_hor(cls, value: object) -> RiskHorizon:
        if isinstance(value, RiskHorizon):
            return value
        if isinstance(value, Mapping):
            try:
                return RiskHorizon.model_validate(value)
            except DomainValidationError as exc:
                raise StrategyValidationError(str(exc)) from exc
        raise StrategyValidationError("horizon must be a RiskHorizon instance or mapping.")

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _v_conf(cls, value: object) -> Decimal:
        val = _s_pos_dec(value, "confidence_level")
        if val >= _ONE:
            raise StrategyValidationError("confidence_level must lie in (0, 1).")
        return val

    @field_validator(
        "baseline_var_base",
        "pro_forma_var_base",
        "baseline_es_base",
        "pro_forma_es_base",
        mode="before",
    )
    @classmethod
    def _v_req_nonneg(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator(
        "incremental_var_base",
        "incremental_es_base",
        "baseline_diversification_ratio",
        "pro_forma_diversification_ratio",
        "baseline_diversification_benefit_es",
        "pro_forma_diversification_benefit_es",
        "candidate_asset_baseline_component_es",
        "candidate_asset_pro_forma_component_es",
        "candidate_asset_es_share",
        mode="before",
    )
    @classmethod
    def _v_opt_signed(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _s_dec(value, str(info.field_name))

    @field_validator("is_risk_reducing_on_es", mode="before")
    @classmethod
    def _v_rr(cls, value: object) -> bool:
        return _s_bool(value, "is_risk_reducing_on_es")

    @field_validator("warnings", mode="before")
    @classmethod
    def _v_warns(cls, value: object) -> tuple[str, ...]:
        raw = _s_seq(value, "warnings", max_items=64)
        return tuple(_s_text(x, "warnings[]", max_len=512) for x in raw)

    @model_validator(mode="after")
    def _v_tail(self) -> PortfolioTailRiskMethodImpact:
        with _isolated_stage125_decimal_context():
            scale = max(
                Decimal("1"),
                abs(self.baseline_var_base),
                abs(self.baseline_es_base),
                abs(self.pro_forma_var_base),
                abs(self.pro_forma_es_base),
            )
            tol = max(Decimal("1e-18"), Decimal("1e-24") * scale)
            b_bad = self.baseline_es_base < (self.baseline_var_base - tol)
            p_bad = self.pro_forma_es_base < (self.pro_forma_var_base - tol)
        if b_bad:
            raise StrategyPortfolioError("baseline_es_base cannot be less than baseline_var_base.")
        if p_bad:
            raise StrategyPortfolioError(
                "pro_forma_es_base cannot be less than pro_forma_var_base."
            )
        return self


class PortfolioStressImpactSummary(BaseModel):
    """Portfolio stress scenario comparison between baseline and pro-forma holdings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_count: int
    baseline_worst_stress_loss_base: Decimal
    pro_forma_worst_stress_loss_base: Decimal
    incremental_worst_stress_loss_base: Decimal
    baseline_worst_scenario_id: str
    pro_forma_worst_scenario_id: str
    per_scenario_loss_deltas_base: Mapping[str, Decimal] = Field(default_factory=_empty_dec_map)
    stress_loss_to_equity_ratio: Decimal | None = None

    @field_validator("scenario_count", mode="before")
    @classmethod
    def _v_cnt(cls, value: object) -> int:
        return _s_int(value, "scenario_count", minimum=1, maximum=1_000)

    @field_validator(
        "baseline_worst_stress_loss_base", "pro_forma_worst_stress_loss_base", mode="before"
    )
    @classmethod
    def _v_req_nonneg(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator("stress_loss_to_equity_ratio", mode="before")
    @classmethod
    def _v_opt_nonneg_stress(cls, value: object) -> Decimal | None:
        return _s_opt_non_neg_dec(value, "stress_loss_to_equity_ratio")

    @field_validator("incremental_worst_stress_loss_base", mode="before")
    @classmethod
    def _v_inc(cls, value: object) -> Decimal:
        return _s_dec(value, "incremental_worst_stress_loss_base")

    @field_validator("baseline_worst_scenario_id", "pro_forma_worst_scenario_id", mode="before")
    @classmethod
    def _v_sids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=128)

    @field_validator("per_scenario_loss_deltas_base", mode="before")
    @classmethod
    def _v_pdl(cls, value: object) -> Mapping[str, Decimal]:
        return _v_str_dec_mapping(
            value,
            "per_scenario_loss_deltas_base",
            non_negative=False,
            currency_keys=False,
            max_items=1_000,
        )

    @field_serializer("per_scenario_loss_deltas_base")
    def _ser_pdl(self, value: Mapping[str, Decimal]) -> dict[str, str]:
        return {k: str(v) for k, v in value.items()}

    @model_validator(mode="after")
    def _v_stress(self) -> PortfolioStressImpactSummary:
        if len(self.per_scenario_loss_deltas_base) != self.scenario_count:
            raise StrategyPortfolioError(
                "per_scenario_loss_deltas_base length must match scenario_count."
            )
        object.__setattr__(
            self,
            "per_scenario_loss_deltas_base",
            MappingProxyType(dict(self.per_scenario_loss_deltas_base)),
        )
        return self


class PortfolioLimitCheckRecord(BaseModel):
    """Explicit single constraint evaluation separating pre-existing vs incremental impact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    limit_name: str
    category: str
    status: PortfolioConstraintStatus
    transition: PortfolioBreachTransition
    limit_value: Decimal | None = None
    baseline_value: Decimal | None = None
    pro_forma_value: Decimal | None = None
    incremental_delta: Decimal | None = None
    utilization_ratio: Decimal | None = None
    baseline_breached: bool = False
    pro_forma_breached: bool = False
    blocks_candidate: bool = False
    hedging_exemption_applied: bool = False
    rejection_code: RejectionReasonCode | None = None
    detail: str

    @field_validator("limit_name", "category", "detail", mode="before")
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=512)

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> PortfolioConstraintStatus:
        return _s_enum(value, PortfolioConstraintStatus, "status")

    @field_validator("transition", mode="before")
    @classmethod
    def _v_tr(cls, value: object) -> PortfolioBreachTransition:
        return _s_enum(value, PortfolioBreachTransition, "transition")

    @field_validator("rejection_code", mode="before")
    @classmethod
    def _v_rc(cls, value: object) -> RejectionReasonCode | None:
        if value is None:
            return None
        return _s_enum(value, RejectionReasonCode, "rejection_code")

    @field_validator(
        "limit_value",
        "baseline_value",
        "pro_forma_value",
        "incremental_delta",
        "utilization_ratio",
        mode="before",
    )
    @classmethod
    def _v_opt_decs(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _s_dec(value, str(info.field_name))

    @field_validator(
        "baseline_breached",
        "pro_forma_breached",
        "blocks_candidate",
        "hedging_exemption_applied",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_rec(self) -> PortfolioLimitCheckRecord:
        allowed_cats = {"CASH_MARGIN", "CONCENTRATION", "GREEK", "TAIL_RISK", "STRESS"}
        if self.category not in allowed_cats:
            raise StrategyValidationError(
                f"Unsupported limit category '{self.category}'; "
                f"expected one of {sorted(allowed_cats)}."
            )
        if self.blocks_candidate and self.rejection_code is None:
            raise StrategyValidationError(
                "Blocking PortfolioLimitCheckRecord requires a RejectionReasonCode."
            )
        if self.hedging_exemption_applied and self.blocks_candidate:
            raise StrategyPortfolioError(
                "Hedging-exempted constraint check cannot block candidate."
            )
        if self.transition == PortfolioBreachTransition.WITHIN_LIMIT:
            if (
                self.baseline_breached
                or self.pro_forma_breached
                or self.blocks_candidate
                or self.status
                not in (PortfolioConstraintStatus.PASS, PortfolioConstraintStatus.WARNING)
            ):
                raise StrategyPortfolioError("WITHIN_LIMIT transition inconsistent with flags.")
        elif self.transition == PortfolioBreachTransition.NEW_BREACH:
            if (
                self.baseline_breached
                or not self.pro_forma_breached
                or self.status
                not in (PortfolioConstraintStatus.BREACH, PortfolioConstraintStatus.WARNING)
            ):
                raise StrategyPortfolioError("NEW_BREACH transition inconsistent with flags.")
        elif self.transition in (
            PortfolioBreachTransition.WORSENS_EXISTING_BREACH,
            PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH,
            PortfolioBreachTransition.REDUCES_EXISTING_BREACH,
        ):
            if not self.baseline_breached or not self.pro_forma_breached:
                raise StrategyPortfolioError(
                    f"{self.transition.value} requires both baseline_breached "
                    "and pro_forma_breached."
                )
            if (
                self.transition == PortfolioBreachTransition.REDUCES_EXISTING_BREACH
                and self.blocks_candidate
            ):
                raise StrategyPortfolioError("REDUCES_EXISTING_BREACH cannot block candidate.")
        elif self.transition == PortfolioBreachTransition.RESOLVED_EXISTING_BREACH:
            if (
                not self.baseline_breached
                or self.pro_forma_breached
                or self.blocks_candidate
                or self.status
                not in (PortfolioConstraintStatus.PASS, PortfolioConstraintStatus.WARNING)
            ):
                raise StrategyPortfolioError("RESOLVED_EXISTING_BREACH inconsistent with flags.")
        elif self.status not in (
            PortfolioConstraintStatus.UNAVAILABLE,
            PortfolioConstraintStatus.NOT_APPLICABLE,
        ):
            raise StrategyPortfolioError(
                "NOT_APPLICABLE transition requires UNAVAILABLE or NOT_APPLICABLE status."
            )
        return self


class PortfolioImpactAssessment(BaseModel):
    """Authoritative Stage 12.5 portfolio-level risk overlay output (research-only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assessment_id: str
    candidate_id: str
    family: StrategyFamily
    portfolio_id: str | None = None
    as_of_utc: datetime
    portfolio_valuation_timestamp: datetime | None = None
    market_context_id: str
    market_context_checksum_sha256: str
    overlay_config_checksum_sha256: str
    assessment_checksum_sha256: str
    portfolio_assessed: bool
    compatibility_status: PortfolioCompatibilityStatus
    overall_limit_status: PortfolioConstraintStatus
    is_blocking: bool
    rejection_reasons: tuple[RejectionReasonCode, ...] = ()
    baseline_exposure: PortfolioExposureSummary | None = None
    pro_forma_exposure: PortfolioExposureSummary | None = None
    exposure_delta: IncrementalExposureDelta | None = None
    capital_margin_impact: PortfolioCapitalMarginImpact | None = None
    primary_tail_risk_methodology: RiskMethodology | None = None
    tail_risk_by_method: Mapping[RiskMethodology, PortfolioTailRiskMethodImpact] = Field(
        default_factory=_empty_tail_method_map
    )
    stress_impact: PortfolioStressImpactSummary | None = None
    limit_checks: tuple[PortfolioLimitCheckRecord, ...] = ()
    has_preexisting_breaches: bool = False
    has_new_breaches: bool = False
    has_worsened_breaches: bool = False
    has_mitigated_breaches: bool = False
    unavailable_checks: tuple[str, ...] = ()
    unsupported_checks: tuple[str, ...] = ()
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    warnings: tuple[str, ...] = ()
    assumptions_notes: tuple[str, ...] = ()
    research_only: bool = True
    live_trading_authorized: bool = False

    @field_validator(
        "assessment_id",
        "candidate_id",
        "market_context_id",
        mode="before",
    )
    @classmethod
    def _v_req_ids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("portfolio_id", mode="before")
    @classmethod
    def _v_pid(cls, value: object) -> str | None:
        return _s_opt_text(value, "portfolio_id", max_len=128)

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_as_of(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("portfolio_valuation_timestamp", mode="before")
    @classmethod
    def _v_pv_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _s_utc(value, "portfolio_valuation_timestamp")

    @field_validator(
        "market_context_checksum_sha256",
        "overlay_config_checksum_sha256",
        "assessment_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator(
        "portfolio_assessed",
        "is_blocking",
        "has_preexisting_breaches",
        "has_new_breaches",
        "has_worsened_breaches",
        "has_mitigated_breaches",
        "is_synthetic",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("compatibility_status", mode="before")
    @classmethod
    def _v_comp(cls, value: object) -> PortfolioCompatibilityStatus:
        return _s_enum(value, PortfolioCompatibilityStatus, "compatibility_status")

    @field_validator("overall_limit_status", mode="before")
    @classmethod
    def _v_ols(cls, value: object) -> PortfolioConstraintStatus:
        return _s_enum(value, PortfolioConstraintStatus, "overall_limit_status")

    @field_validator("primary_tail_risk_methodology", mode="before")
    @classmethod
    def _v_prim_meth(cls, value: object) -> RiskMethodology | None:
        if value is None:
            return None
        return _s_enum(value, RiskMethodology, "primary_tail_risk_methodology")

    @field_validator("rejection_reasons", mode="before")
    @classmethod
    def _v_rejs(cls, value: object) -> tuple[RejectionReasonCode, ...]:
        raw = _s_seq(value, "rejection_reasons", max_items=32)
        seen: set[RejectionReasonCode] = set()
        out: list[RejectionReasonCode] = []
        for x in raw:
            rc = _s_enum(x, RejectionReasonCode, "rejection_reasons")
            if rc not in seen:
                seen.add(rc)
                out.append(rc)
        return tuple(out)

    @field_validator("limit_checks", mode="before")
    @classmethod
    def _v_limit_checks(cls, value: object) -> tuple[PortfolioLimitCheckRecord, ...]:
        raw = _s_seq(value, "limit_checks", max_items=256)
        out: list[PortfolioLimitCheckRecord] = []
        for idx, item in enumerate(raw):
            if isinstance(item, PortfolioLimitCheckRecord):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(PortfolioLimitCheckRecord.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"limit_checks[{idx}] must be PortfolioLimitCheckRecord."
                )
        return tuple(out)

    @field_validator("tail_risk_by_method", mode="before")
    @classmethod
    def _v_trm(cls, value: object) -> Mapping[RiskMethodology, PortfolioTailRiskMethodImpact]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("tail_risk_by_method must be a mapping.")
        out: dict[RiskMethodology, PortfolioTailRiskMethodImpact] = {}
        for k, v in value.items():
            meth = _s_enum(k, RiskMethodology, "tail_risk_by_method.key")
            if isinstance(v, PortfolioTailRiskMethodImpact):
                item = v
            elif isinstance(v, Mapping):
                item = PortfolioTailRiskMethodImpact.model_validate(v)
            else:
                raise StrategyValidationError(
                    "tail_risk_by_method values must be PortfolioTailRiskMethodImpact instances."
                )
            if item.methodology != meth:
                raise StrategyPortfolioError(
                    f"tail_risk_by_method key '{meth.value}' mismatches '{item.methodology.value}'."
                )
            out[meth] = item
        return MappingProxyType({m: out[m] for m in sorted(out.keys(), key=lambda x: x.value)})

    @field_validator(
        "unavailable_checks",
        "unsupported_checks",
        "warnings",
        "assumptions_notes",
        mode="before",
    )
    @classmethod
    def _v_strs(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_serializer("tail_risk_by_method")
    def _ser_trm(
        self,
        value: Mapping[RiskMethodology, PortfolioTailRiskMethodImpact],
        info: SerializationInfo,
    ) -> dict[str, Any]:
        mode = "json" if info.mode == "json" else "python"
        return {k.value: v.model_dump(mode=mode) for k, v in value.items()}

    @model_validator(mode="after")
    def _v_assessment(self) -> PortfolioImpactAssessment:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "PortfolioImpactAssessment never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "PortfolioImpactAssessment must keep research_only=True."
            )
        object.__setattr__(
            self,
            "tail_risk_by_method",
            MappingProxyType(dict(self.tail_risk_by_method)),
        )
        if not self.portfolio_assessed:
            if self.compatibility_status != PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO:
                raise StrategyPortfolioError(
                    "Unassessed assessment must have NOT_ASSESSED_NO_PORTFOLIO."
                )
            if self.is_blocking:
                raise StrategyPortfolioError(
                    "NOT_ASSESSED_NO_PORTFOLIO cannot set is_blocking=True."
                )
        else:
            if self.portfolio_id is None or self.portfolio_valuation_timestamp is None:
                raise StrategyPortfolioError(
                    "Assessed portfolio impact requires portfolio_id and "
                    "portfolio_valuation_timestamp."
                )
            if (
                self.baseline_exposure is None
                or self.pro_forma_exposure is None
                or self.exposure_delta is None
                or self.capital_margin_impact is None
            ):
                raise StrategyPortfolioError(
                    "Assessed portfolio impact requires baseline, pro_forma, delta, "
                    "and capital summaries."
                )
            if self.compatibility_status == PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO:
                raise StrategyPortfolioError(
                    "Assessed portfolio impact cannot report NOT_ASSESSED_NO_PORTFOLIO."
                )
        if (
            self.primary_tail_risk_methodology is not None
            and self.primary_tail_risk_methodology not in self.tail_risk_by_method
        ):
            raise StrategyPortfolioError(
                "primary_tail_risk_methodology missing from tail_risk_by_method."
            )
        if self.is_blocking != any(c.blocks_candidate for c in self.limit_checks):
            raise StrategyPortfolioError(
                "is_blocking must match whether any limit_checks item has blocks_candidate=True."
            )
        return self


class PortfolioImpactBatchResult(BaseModel):
    """Deterministic batch result for Stage 12.5 portfolio overlay across candidates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_id: str
    portfolio_id: str | None = None
    as_of_utc: datetime
    market_context_id: str
    market_context_checksum_sha256: str
    overlay_config_checksum_sha256: str
    batch_checksum_sha256: str
    assessments: tuple[PortfolioImpactAssessment, ...] = ()
    assessed_count: int = 0
    blocked_count: int = 0
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    research_only: bool = True
    live_trading_authorized: bool = False

    @field_validator("batch_id", "market_context_id", mode="before")
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("portfolio_id", mode="before")
    @classmethod
    def _v_pid(cls, value: object) -> str | None:
        return _s_opt_text(value, "portfolio_id", max_len=128)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator(
        "market_context_checksum_sha256",
        "overlay_config_checksum_sha256",
        "batch_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator("assessments", mode="before")
    @classmethod
    def _v_assessments_seq(cls, value: object) -> tuple[PortfolioImpactAssessment, ...]:
        raw = _s_seq(value, "assessments", max_items=5_000)
        out: list[PortfolioImpactAssessment] = []
        for idx, item in enumerate(raw):
            if isinstance(item, PortfolioImpactAssessment):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(PortfolioImpactAssessment.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"assessments[{idx}] must be PortfolioImpactAssessment."
                )
        return tuple(out)

    @field_validator("assessed_count", "blocked_count", mode="before")
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=1_000_000)

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator("is_synthetic", "research_only", "live_trading_authorized", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_batch(self) -> PortfolioImpactBatchResult:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "PortfolioImpactBatchResult never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "PortfolioImpactBatchResult must keep research_only=True."
            )
        if self.assessed_count != len(self.assessments):
            raise StrategyValidationError("assessed_count must match len(assessments).")
        if self.blocked_count != sum(1 for a in self.assessments if a.is_blocking):
            raise StrategyValidationError("blocked_count mismatches blocking assessments.")
        if len({a.candidate_id for a in self.assessments}) != len(self.assessments):
            raise StrategyValidationError(
                "PortfolioImpactBatchResult cannot contain duplicate candidate_ids."
            )
        batch_origins = set(self.data_origins)
        has_synth = EpistemicOriginTag.SYNTHETIC_TEST in self.data_origins or any(
            a.is_synthetic for a in self.assessments
        )
        if has_synth and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Synthetic origin/assessment requires batch is_synthetic=True."
            )
        for a in self.assessments:
            if a.portfolio_id != self.portfolio_id:
                raise StrategyPortfolioError(
                    f"Assessment '{a.candidate_id}' portfolio_id mismatches batch."
                )
            if a.as_of_utc != self.as_of_utc:
                raise StrategyContextError(
                    f"Assessment '{a.candidate_id}' as_of_utc mismatches batch."
                )
            if (
                a.market_context_id != self.market_context_id
                or a.market_context_checksum_sha256 != self.market_context_checksum_sha256
            ):
                raise StrategyDataProvenanceError(
                    f"Assessment '{a.candidate_id}' mismatches batch context identity."
                )
            if a.overlay_config_checksum_sha256 != self.overlay_config_checksum_sha256:
                raise StrategyDataProvenanceError(
                    f"Assessment '{a.candidate_id}' mismatches batch overlay config checksum."
                )
            if not set(a.data_origins).issubset(batch_origins):
                raise StrategyDataProvenanceError(
                    f"Assessment '{a.candidate_id}' data_origins missing from batch data_origins."
                )
        return self


_CANONICAL_RANKING_OBJECTIVE_NAMES: tuple[str, ...] = (
    "net_roc_norm",
    "tail_es_norm",
    "model_uncertainty_norm",
    "liquidity_drag_norm",
    "portfolio_es_norm",
)

_RANKING_WEIGHT_KEYS: tuple[str, ...] = (
    "w_net_roc",
    "w_tail_es",
    "w_model_uncertainty",
    "w_liquidity_drag",
    "w_portfolio_es",
)


def _default_equal_weight_spec() -> RankingWeightSpec:
    eq = Decimal("0.20")
    return RankingWeightSpec(
        weight_calibration_id="default_equal_weight_unoptimized",
        calibration_status=WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED,
        w_net_roc=eq,
        w_tail_es=eq,
        w_model_uncertainty=eq,
        w_liquidity_drag=eq,
        w_portfolio_es=eq,
    )


class CalibrationEvidenceSpec(BaseModel):
    """Explicit empirical walk-forward calibration provenance for ranking weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str
    as_of_utc: datetime
    selection_history: ParameterSelectionHistory | None = None
    empirical_status: EmpiricalValidationStatus
    validation_verdict: ValidationVerdict | None = None
    eval_partition_role: FoldPartitionRole = FoldPartitionRole.VALIDATION
    is_synthetic_data: bool = True
    observed_data_origins: tuple[EpistemicOriginTag, ...]
    calibrated_weights_reference: Mapping[str, Decimal] = Field(default_factory=_empty_dec_map)
    notes: tuple[str, ...] = ()

    @field_validator("evidence_id", mode="before")
    @classmethod
    def _v_eid(cls, value: object) -> str:
        return _s_text(value, "evidence_id", max_len=128)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("selection_history", mode="before")
    @classmethod
    def _v_sel_hist(cls, value: object) -> ParameterSelectionHistory | None:
        if value is None:
            return None
        if isinstance(value, ParameterSelectionHistory):
            return value
        if isinstance(value, Mapping):
            return ParameterSelectionHistory.model_validate(value)
        raise StrategyValidationError(
            "selection_history must be a ParameterSelectionHistory instance or None."
        )

    @field_validator("empirical_status", mode="before")
    @classmethod
    def _v_emp(cls, value: object) -> EmpiricalValidationStatus:
        return _s_enum(value, EmpiricalValidationStatus, "empirical_status")

    @field_validator("validation_verdict", mode="before")
    @classmethod
    def _v_verdict(cls, value: object) -> ValidationVerdict | None:
        if value is None:
            return None
        return _s_enum(value, ValidationVerdict, "validation_verdict")

    @field_validator("eval_partition_role", mode="before")
    @classmethod
    def _v_role(cls, value: object) -> FoldPartitionRole:
        return _s_enum(value, FoldPartitionRole, "eval_partition_role")

    @field_validator("is_synthetic_data", mode="before")
    @classmethod
    def _v_synth(cls, value: object) -> bool:
        return _s_bool(value, "is_synthetic_data")

    @field_validator("observed_data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "observed_data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("observed_data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "observed_data_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator("calibrated_weights_reference", mode="before")
    @classmethod
    def _v_wref(cls, value: object) -> Mapping[str, Decimal]:
        return _v_str_dec_mapping(
            value,
            "calibrated_weights_reference",
            non_negative=True,
            currency_keys=False,
            max_items=16,
        )

    @field_serializer("calibrated_weights_reference")
    def _ser_wref(self, value: Mapping[str, Decimal]) -> dict[str, str]:
        return {k: str(v) for k, v in value.items()}

    @field_validator("notes", mode="before")
    @classmethod
    def _v_notes(cls, value: object) -> tuple[str, ...]:
        raw = _s_seq(value, "notes", max_items=32)
        return tuple(_s_text(x, "notes[]", max_len=512) for x in raw)

    @model_validator(mode="after")
    def _v_cal_ev(self) -> CalibrationEvidenceSpec:
        object.__setattr__(
            self,
            "calibrated_weights_reference",
            MappingProxyType(dict(self.calibrated_weights_reference)),
        )
        has_synth_origin = EpistemicOriginTag.SYNTHETIC_TEST in self.observed_data_origins
        if has_synth_origin and not self.is_synthetic_data:
            raise StrategyDataProvenanceError(
                "SYNTHETIC_TEST origin in observed_data_origins requires is_synthetic_data=True."
            )
        if self.is_synthetic_data and (
            self.empirical_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            or self.validation_verdict == ValidationVerdict.PASS
        ):
            raise StrategyDataProvenanceError(
                "Synthetic CalibrationEvidenceSpec cannot assert HISTORICAL_MARKET_DATA_EVALUATED "
                "or ValidationVerdict.PASS."
            )
        for k, w in self.calibrated_weights_reference.items():
            if k not in _RANKING_WEIGHT_KEYS:
                raise StrategyRankingError(
                    f"Unknown calibrated_weights_reference key '{k}'; "
                    f"expected subset of {_RANKING_WEIGHT_KEYS}."
                )
            if w > _ONE:
                raise StrategyRankingError(
                    f"calibrated_weights_reference['{k}'] must lie in [0, 1]; got {w}."
                )
        return self


class StrategyRankingConfig(BaseModel):
    """Configuration governing Stage 12.6 gates, Pareto ranking, calibration & selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    weight_spec: RankingWeightSpec = Field(default_factory=_default_equal_weight_spec)
    calibration_evidence: CalibrationEvidenceSpec | None = None
    allow_provisional_fallback_when_calibration_unavailable: bool = True
    fail_on_invalid_calibration_evidence: bool = True
    top_k: int = 5
    select_only_pareto_efficient: bool = True
    min_expected_roc: Decimal = _ZERO
    min_pop_p: Decimal | None = None
    require_positive_15x_friction_ev: bool = True
    allow_undefined_risk: bool = False
    allow_degraded_proxy_evaluation: bool = True
    require_uniform_evaluation_horizon: bool = True
    max_evaluation_horizon_days: int | None = None
    require_portfolio_assessment: bool = False
    require_portfolio_es_when_assessed: bool = False
    block_when_preexisting_portfolio_breach: bool = False
    require_non_synthetic_in_live: bool = True
    pareto_dominance_tolerance: Decimal = _ZERO
    utility_tie_tolerance: Decimal = Decimal("1e-12")
    weight_perturbation_pct: Decimal = Decimal("0.20")
    low_separation_threshold: Decimal = Decimal("1e-4")
    max_candidates: int = 5_000

    @field_validator("weight_spec", mode="before")
    @classmethod
    def _v_ws(cls, value: object) -> RankingWeightSpec:
        if isinstance(value, RankingWeightSpec):
            return value
        if isinstance(value, Mapping):
            return RankingWeightSpec.model_validate(value)
        raise StrategyRankingError("weight_spec must be a RankingWeightSpec instance.")

    @field_validator("calibration_evidence", mode="before")
    @classmethod
    def _v_ce(cls, value: object) -> CalibrationEvidenceSpec | None:
        if value is None:
            return None
        if isinstance(value, CalibrationEvidenceSpec):
            return value
        if isinstance(value, Mapping):
            return CalibrationEvidenceSpec.model_validate(value)
        raise StrategyValidationError(
            "calibration_evidence must be a CalibrationEvidenceSpec instance or None."
        )

    @field_validator(
        "allow_provisional_fallback_when_calibration_unavailable",
        "fail_on_invalid_calibration_evidence",
        "select_only_pareto_efficient",
        "require_positive_15x_friction_ev",
        "allow_undefined_risk",
        "allow_degraded_proxy_evaluation",
        "require_uniform_evaluation_horizon",
        "require_portfolio_assessment",
        "require_portfolio_es_when_assessed",
        "block_when_preexisting_portfolio_breach",
        "require_non_synthetic_in_live",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("top_k", mode="before")
    @classmethod
    def _v_topk(cls, value: object) -> int:
        return _s_int(value, "top_k", minimum=1, maximum=100)

    @field_validator("max_evaluation_horizon_days", mode="before")
    @classmethod
    def _v_max_h(cls, value: object) -> int | None:
        if value is None:
            return None
        return _s_int(value, "max_evaluation_horizon_days", minimum=1, maximum=3650)

    @field_validator("max_candidates", mode="before")
    @classmethod
    def _v_max_c(cls, value: object) -> int:
        return _s_int(value, "max_candidates", minimum=1, maximum=10_000)

    @field_validator("min_expected_roc", mode="before")
    @classmethod
    def _v_min_roc(cls, value: object) -> Decimal:
        return _s_dec(value, "min_expected_roc")

    @field_validator("min_pop_p", mode="before")
    @classmethod
    def _v_min_pop(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        val = _s_dec(value, "min_pop_p")
        if val < _ZERO or val > _ONE:
            raise StrategyRankingError(f"min_pop_p must lie in [0, 1]; received {val}.")
        return val

    @field_validator(
        "pareto_dominance_tolerance",
        "utility_tie_tolerance",
        "low_separation_threshold",
        mode="before",
    )
    @classmethod
    def _v_tols(cls, value: object, info: Any) -> Decimal:
        return _s_non_neg_dec(value, str(info.field_name))

    @field_validator("weight_perturbation_pct", mode="before")
    @classmethod
    def _v_wpct(cls, value: object) -> Decimal:
        val = _s_pos_dec(value, "weight_perturbation_pct")
        if val > Decimal("0.50"):
            raise StrategyRankingError(
                f"weight_perturbation_pct must lie in (0, 0.50]; received {val}."
            )
        return val

    @model_validator(mode="after")
    def _v_cfg_bounds(self) -> StrategyRankingConfig:
        if self.pareto_dominance_tolerance > Decimal("1e-3"):
            raise StrategyRankingError("pareto_dominance_tolerance cannot exceed Decimal('1e-3').")
        if self.utility_tie_tolerance > Decimal("1e-3"):
            raise StrategyRankingError("utility_tie_tolerance cannot exceed Decimal('1e-3').")
        if self.low_separation_threshold > _ONE:
            raise StrategyRankingError("low_separation_threshold cannot exceed 1.")
        return self


class ObjectiveValueRecord(BaseModel):
    """Explicit single-objective measurement, direction, domain & availability trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    objective_name: str
    direction: ObjectiveOptimizationDirection
    status: EvaluationMetricStatus
    raw_value: Decimal | None = None
    normalized_value: Decimal | None = None
    pareto_coordinate: Decimal | None = None
    weight: Decimal
    unit: str
    comparable: bool
    note: str

    @field_validator("objective_name", "unit", "note", mode="before")
    @classmethod
    def _v_txts(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("direction", mode="before")
    @classmethod
    def _v_dir(cls, value: object) -> ObjectiveOptimizationDirection:
        return _s_enum(value, ObjectiveOptimizationDirection, "direction")

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> EvaluationMetricStatus:
        return _s_enum(value, EvaluationMetricStatus, "status")

    @field_validator("raw_value", "normalized_value", "pareto_coordinate", mode="before")
    @classmethod
    def _v_opt_dec(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _s_dec(value, str(info.field_name))

    @field_validator("weight", mode="before")
    @classmethod
    def _v_w(cls, value: object) -> Decimal:
        val = _s_non_neg_dec(value, "weight")
        if val > _ONE:
            raise StrategyRankingError(f"Objective weight must lie in [0, 1]; got {val}.")
        return val

    @field_validator("comparable", mode="before")
    @classmethod
    def _v_cmp(cls, value: object) -> bool:
        return _s_bool(value, "comparable")

    @model_validator(mode="after")
    def _v_obj_invariants(self) -> ObjectiveValueRecord:
        if self.objective_name not in _CANONICAL_RANKING_OBJECTIVE_NAMES:
            raise StrategyRankingError(
                f"Unknown objective_name '{self.objective_name}'; "
                f"expected one of {_CANONICAL_RANKING_OBJECTIVE_NAMES}."
            )
        expected_dir = (
            ObjectiveOptimizationDirection.MAXIMIZE
            if self.objective_name == "net_roc_norm"
            else ObjectiveOptimizationDirection.MINIMIZE
        )
        if self.direction != expected_dir:
            raise StrategyRankingError(
                f"Objective '{self.objective_name}' requires direction '{expected_dir.value}'; "
                f"got '{self.direction.value}'."
            )
        if self.status in (EvaluationMetricStatus.AVAILABLE, EvaluationMetricStatus.DEGRADED_PROXY):
            if (
                self.raw_value is None
                or self.normalized_value is None
                or self.pareto_coordinate is None
            ):
                raise StrategyRankingError(
                    f"Available objective '{self.objective_name}' requires raw, normalized, "
                    "and pareto_coordinate values."
                )
            with _isolated_stage125_decimal_context():
                expected_coord = (
                    self.normalized_value
                    if self.direction == ObjectiveOptimizationDirection.MAXIMIZE
                    else self.normalized_value.copy_negate()
                )
                if self.pareto_coordinate != expected_coord:
                    raise StrategyRankingError(
                        f"pareto_coordinate mismatch for '{self.objective_name}': "
                        f"expected {expected_coord}, got {self.pareto_coordinate}."
                    )
        elif (
            self.raw_value is not None
            or self.normalized_value is not None
            or self.pareto_coordinate is not None
        ):
            raise StrategyRankingError(
                f"Unavailable objective '{self.objective_name}' must keep raw_value, "
                "normalized_value, and pareto_coordinate as None."
            )
        return self


class ParetoObjectiveVector(BaseModel):
    """Canonical candidate-independent 5-objective dimensionless vector & trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    net_roc_norm: Decimal
    tail_es_norm: Decimal
    model_uncertainty_norm: Decimal
    liquidity_drag_norm: Decimal
    portfolio_es_norm: Decimal
    portfolio_es_evaluated: bool
    comparable_domain_key: str
    objective_records: tuple[ObjectiveValueRecord, ...]

    @field_validator(
        "net_roc_norm",
        "tail_es_norm",
        "model_uncertainty_norm",
        "liquidity_drag_norm",
        "portfolio_es_norm",
        mode="before",
    )
    @classmethod
    def _v_vals(cls, value: object, info: Any) -> Decimal:
        return _s_dec(value, str(info.field_name))

    @field_validator("portfolio_es_evaluated", mode="before")
    @classmethod
    def _v_pe_flag(cls, value: object) -> bool:
        return _s_bool(value, "portfolio_es_evaluated")

    @field_validator("comparable_domain_key", mode="before")
    @classmethod
    def _v_domain_key(cls, value: object) -> str:
        return _s_text(value, "comparable_domain_key", max_len=256)

    @field_validator("objective_records", mode="before")
    @classmethod
    def _v_obj_recs(cls, value: object) -> tuple[ObjectiveValueRecord, ...]:
        raw = _s_seq(value, "objective_records", max_items=8)
        out: list[ObjectiveValueRecord] = []
        for idx, item in enumerate(raw):
            if isinstance(item, ObjectiveValueRecord):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(ObjectiveValueRecord.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"objective_records[{idx}] must be an ObjectiveValueRecord instance."
                )
        return tuple(out)

    @model_validator(mode="after")
    def _v_vector_bounds(self) -> ParetoObjectiveVector:
        if not (Decimal("-1") <= self.net_roc_norm <= Decimal("2")):
            raise StrategyRankingError("net_roc_norm must lie within [-1, 2].")
        if not (_ZERO <= self.tail_es_norm <= Decimal("5")):
            raise StrategyRankingError("tail_es_norm must lie within [0, 5].")
        if not (_ZERO <= self.model_uncertainty_norm <= Decimal("5")):
            raise StrategyRankingError("model_uncertainty_norm must lie within [0, 5].")
        if not (_ZERO <= self.liquidity_drag_norm <= Decimal("2")):
            raise StrategyRankingError("liquidity_drag_norm must lie within [0, 2].")
        if not (Decimal("-2") <= self.portfolio_es_norm <= Decimal("5")):
            raise StrategyRankingError("portfolio_es_norm must lie within [-2, 5].")
        if not self.portfolio_es_evaluated and self.portfolio_es_norm != _ZERO:
            raise StrategyRankingError(
                "Unevaluated portfolio ES objective must report neutral portfolio_es_norm=0."
            )
        names = tuple(rec.objective_name for rec in self.objective_records)
        if names != _CANONICAL_RANKING_OBJECTIVE_NAMES:
            raise StrategyRankingError(
                "objective_records must contain the 5 canonical objectives in order."
            )
        vec_vals = (
            self.net_roc_norm,
            self.tail_es_norm,
            self.model_uncertainty_norm,
            self.liquidity_drag_norm,
        )
        for rec, vec_v in zip(self.objective_records[:4], vec_vals, strict=True):
            if rec.status not in (
                EvaluationMetricStatus.AVAILABLE,
                EvaluationMetricStatus.DEGRADED_PROXY,
            ):
                raise StrategyRankingError(
                    f"Core objective '{rec.objective_name}' must be AVAILABLE or DEGRADED_PROXY."
                )
            if rec.normalized_value != vec_v:
                raise StrategyRankingError(
                    f"ParetoObjectiveVector.{rec.objective_name} ({vec_v}) mismatches "
                    f"objective_records normalized_value ({rec.normalized_value})."
                )
        port_rec = self.objective_records[4]
        port_rec_avail = port_rec.status in (
            EvaluationMetricStatus.AVAILABLE,
            EvaluationMetricStatus.DEGRADED_PROXY,
        )
        if self.portfolio_es_evaluated != port_rec_avail:
            raise StrategyRankingError(
                "portfolio_es_evaluated must match availability of portfolio_es_norm record."
            )
        if self.portfolio_es_evaluated and port_rec.normalized_value != self.portfolio_es_norm:
            raise StrategyRankingError(
                "portfolio_es_norm mismatches objective_records[4].normalized_value."
            )
        if not self.portfolio_es_evaluated and port_rec.normalized_value is not None:
            raise StrategyRankingError(
                "Unevaluated portfolio_es_norm record must keep normalized_value=None."
            )
        return self

    def maximizing_tuple(self) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
        """Return 5D maximization coordinate vector z(c) used by both Pareto & utility."""
        return (
            self.net_roc_norm,
            self.tail_es_norm.copy_negate(),
            self.model_uncertainty_norm.copy_negate(),
            self.liquidity_drag_norm.copy_negate(),
            self.portfolio_es_norm.copy_negate(),
        )


class CandidateEligibilityDecision(BaseModel):
    """Explicit separation of hard upstream/evaluation eligibility and portfolio compatibility."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    family: StrategyFamily
    hard_eligible: bool
    portfolio_compatible: bool
    overall_eligible: bool
    eligibility_reasons: tuple[RejectionReasonCode, ...] = ()
    portfolio_reasons: tuple[RejectionReasonCode, ...] = ()
    notes: tuple[str, ...] = ()

    @field_validator("candidate_id", mode="before")
    @classmethod
    def _v_cid(cls, value: object) -> str:
        return _s_text(value, "candidate_id", max_len=256)

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("hard_eligible", "portfolio_compatible", "overall_eligible", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("eligibility_reasons", "portfolio_reasons", mode="before")
    @classmethod
    def _v_rejs(cls, value: object, info: Any) -> tuple[RejectionReasonCode, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=32)
        seen: set[RejectionReasonCode] = set()
        out: list[RejectionReasonCode] = []
        for x in raw:
            rc = _s_enum(x, RejectionReasonCode, str(info.field_name))
            if rc not in seen:
                seen.add(rc)
                out.append(rc)
        return tuple(out)

    @field_validator("notes", mode="before")
    @classmethod
    def _v_notes(cls, value: object) -> tuple[str, ...]:
        raw = _s_seq(value, "notes", max_items=64)
        return tuple(_s_text(x, "notes[]", max_len=512) for x in raw)

    @model_validator(mode="after")
    def _v_dec(self) -> CandidateEligibilityDecision:
        if self.overall_eligible != (self.hard_eligible and self.portfolio_compatible):
            raise StrategyRankingError(
                "overall_eligible must equal (hard_eligible and portfolio_compatible)."
            )
        if not self.hard_eligible and not self.eligibility_reasons:
            raise StrategyRankingError(
                "Ineligible candidate with hard_eligible=False requires eligibility_reasons."
            )
        if not self.portfolio_compatible and not self.portfolio_reasons:
            raise StrategyRankingError(
                "Portfolio-blocked candidate requires non-empty portfolio_reasons."
            )
        return self


class StrategyScoreBreakdown(BaseModel):
    """Unified Pareto frontier, utility, calibration & sensitivity breakdown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    family: StrategyFamily
    effective_weight_spec: RankingWeightSpec
    calibration_availability: CalibrationAvailabilityStatus
    is_empirically_calibrated: bool
    is_provisional: bool
    objectives: ParetoObjectiveVector
    pareto_front_rank: int
    is_pareto_efficient: bool
    dominated_by_ids: tuple[str, ...] = ()
    dominates_ids: tuple[str, ...] = ()
    composite_utility: Decimal
    utility_rank: int
    weight_sensitivity_rank_spread: int
    low_rank_separation: bool
    tie_break_applied: bool = False

    @field_validator("candidate_id", mode="before")
    @classmethod
    def _v_cid(cls, value: object) -> str:
        return _s_text(value, "candidate_id", max_len=256)

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("effective_weight_spec", mode="before")
    @classmethod
    def _v_ews(cls, value: object) -> RankingWeightSpec:
        if isinstance(value, RankingWeightSpec):
            return value
        if isinstance(value, Mapping):
            return RankingWeightSpec.model_validate(value)
        raise StrategyRankingError("effective_weight_spec must be a RankingWeightSpec.")

    @field_validator("calibration_availability", mode="before")
    @classmethod
    def _v_ca(cls, value: object) -> CalibrationAvailabilityStatus:
        return _s_enum(value, CalibrationAvailabilityStatus, "calibration_availability")

    @field_validator("objectives", mode="before")
    @classmethod
    def _v_obj(cls, value: object) -> ParetoObjectiveVector:
        if isinstance(value, ParetoObjectiveVector):
            return value
        if isinstance(value, Mapping):
            return ParetoObjectiveVector.model_validate(value)
        raise StrategyValidationError("objectives must be a ParetoObjectiveVector.")

    @field_validator(
        "is_empirically_calibrated",
        "is_provisional",
        "is_pareto_efficient",
        "low_rank_separation",
        "tie_break_applied",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("pareto_front_rank", "utility_rank", mode="before")
    @classmethod
    def _v_ranks(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=1, maximum=1_000_000)

    @field_validator("weight_sensitivity_rank_spread", mode="before")
    @classmethod
    def _v_spread(cls, value: object) -> int:
        return _s_int(value, "weight_sensitivity_rank_spread", minimum=0, maximum=1_000_000)

    @field_validator("dominated_by_ids", "dominates_ids", mode="before")
    @classmethod
    def _v_dom_ids(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=10_000)
        return tuple(_s_text(x, str(info.field_name), max_len=256) for x in raw)

    @field_validator("composite_utility", mode="before")
    @classmethod
    def _v_util(cls, value: object) -> Decimal:
        return _s_dec(value, "composite_utility")

    @model_validator(mode="after")
    def _v_score_invariants(self) -> StrategyScoreBreakdown:
        if self.is_empirically_calibrated and self.is_provisional:
            raise StrategyRankingError(
                "Score cannot be both empirically calibrated and provisional."
            )
        if (
            self.calibration_availability == CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
            and (
                not self.is_empirically_calibrated
                or self.is_provisional
                or self.effective_weight_spec.calibration_status
                != WeightCalibrationStatus.WALK_FORWARD_CALIBRATED
            )
        ):
            raise StrategyRankingError(
                "EMPIRICALLY_CALIBRATED requires is_empirically_calibrated=True, "
                "is_provisional=False, and WALK_FORWARD_CALIBRATED weights."
            )
        if self.calibration_availability != CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED:
            if self.is_empirically_calibrated or not self.is_provisional:
                raise StrategyRankingError(
                    "Non-calibrated score must set is_empirically_calibrated=False and "
                    "is_provisional=True."
                )
            exp_w_status = (
                WeightCalibrationStatus.SINGLE_RATIO_SORT
                if self.calibration_availability
                == CalibrationAvailabilityStatus.UNAVAILABLE_SINGLE_RATIO_SORT
                else WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED
            )
            if self.effective_weight_spec.calibration_status != exp_w_status:
                raise StrategyRankingError(
                    f"calibration_availability '{self.calibration_availability.value}' requires "
                    f"weight calibration_status '{exp_w_status.value}'."
                )
        if self.is_pareto_efficient != (self.pareto_front_rank == 1):
            raise StrategyRankingError("is_pareto_efficient must match pareto_front_rank == 1.")
        if (self.pareto_front_rank == 1) != (len(self.dominated_by_ids) == 0):
            raise StrategyRankingError(
                "Front-1 candidates cannot be dominated and higher-front candidates must have "
                "non-empty dominated_by_ids."
            )
        return self


class RankedStrategyEntry(BaseModel):
    """Eligible, scored candidate pairing full upstream artifacts & selection decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate: StrategyCandidateSpec
    evaluation: StrategyEvaluationMetrics
    portfolio_impact: PortfolioImpactAssessment | None = None
    eligibility: CandidateEligibilityDecision
    score: StrategyScoreBreakdown
    recommendation_status: RecommendationStatus
    selection_rank: int | None = None
    overall_eligible_rank: int
    selection_reason: str
    exclusion_reason_code: RejectionReasonCode | None = None
    warnings: tuple[str, ...] = ()
    research_only: bool = True
    live_trading_authorized: bool = False

    @field_validator("recommendation_status", mode="before")
    @classmethod
    def _v_rs(cls, value: object) -> RecommendationStatus:
        return _s_enum(value, RecommendationStatus, "recommendation_status")

    @field_validator("selection_rank", mode="before")
    @classmethod
    def _v_sr(cls, value: object) -> int | None:
        if value is None:
            return None
        return _s_int(value, "selection_rank", minimum=1, maximum=100)

    @field_validator("overall_eligible_rank", mode="before")
    @classmethod
    def _v_oer(cls, value: object) -> int:
        return _s_int(value, "overall_eligible_rank", minimum=1, maximum=1_000_000)

    @field_validator("selection_reason", mode="before")
    @classmethod
    def _v_sreas(cls, value: object) -> str:
        return _s_text(value, "selection_reason", max_len=512)

    @field_validator("exclusion_reason_code", mode="before")
    @classmethod
    def _v_erc(cls, value: object) -> RejectionReasonCode | None:
        if value is None:
            return None
        return _s_enum(value, RejectionReasonCode, "exclusion_reason_code")

    @field_validator("warnings", mode="before")
    @classmethod
    def _v_warns(cls, value: object) -> tuple[str, ...]:
        raw = _s_seq(value, "warnings", max_items=64)
        return tuple(_s_text(x, "warnings[]", max_len=512) for x in raw)

    @field_validator("research_only", "live_trading_authorized", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_entry_invariants(self) -> RankedStrategyEntry:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError("RankedStrategyEntry never authorizes live trading.")
        if not self.research_only:
            raise StrategyDataProvenanceError("RankedStrategyEntry must keep research_only=True.")
        cid = self.candidate.candidate_id
        if (
            self.evaluation.candidate_id != cid
            or self.eligibility.candidate_id != cid
            or self.score.candidate_id != cid
            or (self.portfolio_impact is not None and self.portfolio_impact.candidate_id != cid)
        ):
            raise StrategyRankingError(f"RankedStrategyEntry candidate_id mismatch around '{cid}'.")
        fam = self.candidate.family
        if (
            self.evaluation.family != fam
            or self.eligibility.family != fam
            or self.score.family != fam
            or (self.portfolio_impact is not None and self.portfolio_impact.family != fam)
        ):
            raise StrategyRankingError(f"RankedStrategyEntry family mismatch around '{cid}'.")
        if not self.eligibility.overall_eligible:
            raise StrategyRankingError(
                f"Ineligible candidate '{cid}' cannot appear in RankedStrategyEntry."
            )
        if self.recommendation_status not in (
            RecommendationStatus.RECOMMENDED_ANALYTICAL,
            RecommendationStatus.ALTERNATIVE_ELIGIBLE,
        ):
            raise StrategyRankingError(
                f"Eligible RankedStrategyEntry '{cid}' cannot carry status "
                f"'{self.recommendation_status.value}'."
            )
        if self.recommendation_status == RecommendationStatus.RECOMMENDED_ANALYTICAL:
            if self.selection_rank is None:
                raise StrategyRankingError(
                    "RECOMMENDED_ANALYTICAL entry requires non-None selection_rank."
                )
            if self.exclusion_reason_code is not None:
                raise StrategyRankingError(
                    "RECOMMENDED_ANALYTICAL entry cannot carry exclusion_reason_code."
                )
        elif self.selection_rank is not None:
            raise StrategyRankingError(
                f"Non-selected status '{self.recommendation_status.value}' must keep "
                "selection_rank=None."
            )
        return self


class StrategyRankingAndSelectionResult(BaseModel):
    """Authoritative, deterministic Stage 12.6 ranking and selection output (research-only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ranking_id: str
    as_of_utc: datetime
    operating_mode: OperatingMode
    market_context_id: str
    market_context_checksum_sha256: str
    ranking_config_checksum_sha256: str
    result_checksum_sha256: str
    effective_weight_spec: RankingWeightSpec
    calibration_availability: CalibrationAvailabilityStatus
    is_empirically_calibrated: bool
    is_provisional: bool
    calibration_disclosure: str
    portfolio_assessed: bool
    total_candidates_input: int
    eligible_count: int
    pareto_front_1_count: int
    selected_count: int
    rejected_count: int
    selected: tuple[RankedStrategyEntry, ...] = ()
    alternatives: tuple[RankedStrategyEntry, ...] = ()
    ranked_entries: tuple[RankedStrategyEntry, ...] = ()
    eligibility_decisions: tuple[CandidateEligibilityDecision, ...] = ()
    rejections: tuple[StrategyRejectionRecord, ...] = ()
    prior_rejections: tuple[StrategyRejectionRecord, ...] = ()
    frontiers: tuple[tuple[str, ...], ...] = ()
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    warnings: tuple[str, ...] = ()
    assumptions_notes: tuple[str, ...] = ()
    research_only: bool = True
    live_trading_authorized: bool = False

    @field_validator("ranking_id", "market_context_id", "calibration_disclosure", mode="before")
    @classmethod
    def _v_txts(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=512)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator(
        "market_context_checksum_sha256",
        "ranking_config_checksum_sha256",
        "result_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator("effective_weight_spec", mode="before")
    @classmethod
    def _v_ews(cls, value: object) -> RankingWeightSpec:
        if isinstance(value, RankingWeightSpec):
            return value
        if isinstance(value, Mapping):
            return RankingWeightSpec.model_validate(value)
        raise StrategyRankingError("effective_weight_spec must be a RankingWeightSpec.")

    @field_validator("calibration_availability", mode="before")
    @classmethod
    def _v_ca(cls, value: object) -> CalibrationAvailabilityStatus:
        return _s_enum(value, CalibrationAvailabilityStatus, "calibration_availability")

    @field_validator(
        "is_empirically_calibrated",
        "is_provisional",
        "portfolio_assessed",
        "is_synthetic",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator(
        "total_candidates_input",
        "eligible_count",
        "pareto_front_1_count",
        "selected_count",
        "rejected_count",
        mode="before",
    )
    @classmethod
    def _v_counts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=1_000_000)

    @field_validator("selected", "alternatives", "ranked_entries", mode="before")
    @classmethod
    def _v_entries(cls, value: object, info: Any) -> tuple[RankedStrategyEntry, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=10_000)
        out: list[RankedStrategyEntry] = []
        for idx, item in enumerate(raw):
            if isinstance(item, RankedStrategyEntry):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(RankedStrategyEntry.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"{info.field_name}[{idx}] must be RankedStrategyEntry."
                )
        return tuple(out)

    @field_validator("eligibility_decisions", mode="before")
    @classmethod
    def _v_eligs(cls, value: object) -> tuple[CandidateEligibilityDecision, ...]:
        raw = _s_seq(value, "eligibility_decisions", max_items=10_000)
        out: list[CandidateEligibilityDecision] = []
        for idx, item in enumerate(raw):
            if isinstance(item, CandidateEligibilityDecision):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(CandidateEligibilityDecision.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"eligibility_decisions[{idx}] must be CandidateEligibilityDecision."
                )
        return tuple(out)

    @field_validator("rejections", "prior_rejections", mode="before")
    @classmethod
    def _v_rejs(cls, value: object, info: Any) -> tuple[StrategyRejectionRecord, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=50_000)
        out: list[StrategyRejectionRecord] = []
        for idx, item in enumerate(raw):
            if isinstance(item, StrategyRejectionRecord):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(StrategyRejectionRecord.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"{info.field_name}[{idx}] must be StrategyRejectionRecord."
                )
        return tuple(out)

    @field_validator("frontiers", mode="before")
    @classmethod
    def _v_frontiers(cls, value: object) -> tuple[tuple[str, ...], ...]:
        raw = _s_seq(value, "frontiers", max_items=10_000)
        out: list[tuple[str, ...]] = []
        for idx, front in enumerate(raw):
            raw_ids = _s_seq(front, f"frontiers[{idx}]", max_items=10_000)
            if not raw_ids:
                raise StrategyRankingError(f"frontiers[{idx}] cannot be empty.")
            out.append(tuple(_s_text(cid, f"frontiers[{idx}][]", max_len=256) for cid in raw_ids))
        return tuple(out)

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator("warnings", "assumptions_notes", mode="before")
    @classmethod
    def _v_strs(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=128)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @model_validator(mode="after")
    def _v_result_invariants(self) -> StrategyRankingAndSelectionResult:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyRankingAndSelectionResult never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "StrategyRankingAndSelectionResult must keep research_only=True."
            )
        if self.is_empirically_calibrated and self.is_provisional:
            raise StrategyRankingError(
                "Result cannot be both empirically calibrated and provisional."
            )
        if (
            self.calibration_availability == CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
            and (
                not self.is_empirically_calibrated
                or self.is_provisional
                or self.effective_weight_spec.calibration_status
                != WeightCalibrationStatus.WALK_FORWARD_CALIBRATED
            )
        ):
            raise StrategyRankingError(
                "EMPIRICALLY_CALIBRATED status requires is_empirically_calibrated=True, "
                "is_provisional=False, and WALK_FORWARD_CALIBRATED weights."
            )
        if self.calibration_availability != CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED:
            if self.is_empirically_calibrated or not self.is_provisional:
                raise StrategyRankingError(
                    "Non-calibrated result must set is_empirically_calibrated=False and "
                    "is_provisional=True."
                )
            exp_w_status = (
                WeightCalibrationStatus.SINGLE_RATIO_SORT
                if self.calibration_availability
                == CalibrationAvailabilityStatus.UNAVAILABLE_SINGLE_RATIO_SORT
                else WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED
            )
            if self.effective_weight_spec.calibration_status != exp_w_status:
                raise StrategyRankingError(
                    f"calibration_availability '{self.calibration_availability.value}' requires "
                    f"weight calibration_status '{exp_w_status.value}'."
                )
        if self.eligible_count != len(self.ranked_entries):
            raise StrategyRankingError("eligible_count must match len(ranked_entries).")
        if self.selected_count != len(self.selected):
            raise StrategyRankingError("selected_count must match len(selected).")
        if self.rejected_count != len(self.rejections):
            raise StrategyRankingError("rejected_count must match len(rejections).")
        if (
            self.total_candidates_input != len(self.eligibility_decisions)
            or self.total_candidates_input != self.eligible_count + self.rejected_count
        ):
            raise StrategyRankingError(
                "total_candidates_input must equal len(eligibility_decisions) and "
                "eligible_count + rejected_count."
            )
        if self.ranked_entries != (*self.selected, *self.alternatives):
            raise StrategyRankingError(
                "ranked_entries must equal selected followed by alternatives."
            )
        ranked_cids = [e.candidate.candidate_id for e in self.ranked_entries]
        if len(set(ranked_cids)) != len(ranked_cids):
            raise StrategyRankingError("Duplicate candidate_id in ranked_entries.")
        result_origins = set(self.data_origins)
        has_synth = EpistemicOriginTag.SYNTHETIC_TEST in result_origins
        for e in self.ranked_entries:
            if (
                e.score.effective_weight_spec != self.effective_weight_spec
                or e.score.calibration_availability != self.calibration_availability
            ):
                raise StrategyRankingError(
                    f"Entry '{e.candidate.candidate_id}' score weights/calibration mismatch result."
                )
            if (
                e.evaluation.as_of_utc != self.as_of_utc
                or e.evaluation.market_context_id != self.market_context_id
                or e.evaluation.market_context_checksum_sha256
                != self.market_context_checksum_sha256
            ):
                raise StrategyContextError(
                    f"Entry '{e.candidate.candidate_id}' evaluation context mismatches result."
                )
            if not set(e.candidate.data_origins).issubset(result_origins) or not set(
                e.evaluation.data_origins
            ).issubset(result_origins):
                raise StrategyDataProvenanceError(
                    f"Entry '{e.candidate.candidate_id}' data_origins missing from result."
                )
            if e.candidate.is_synthetic or e.evaluation.is_synthetic:
                has_synth = True
            if e.portfolio_impact is not None:
                p_imp = e.portfolio_impact
                if (
                    p_imp.as_of_utc != self.as_of_utc
                    or p_imp.market_context_id != self.market_context_id
                    or p_imp.market_context_checksum_sha256 != self.market_context_checksum_sha256
                ):
                    raise StrategyContextError(
                        f"Entry '{e.candidate.candidate_id}' portfolio assessment context "
                        "mismatches result."
                    )
                if not set(p_imp.data_origins).issubset(result_origins):
                    raise StrategyDataProvenanceError(
                        f"Entry '{e.candidate.candidate_id}' portfolio origins missing from result."
                    )
                if p_imp.is_synthetic:
                    has_synth = True
        if has_synth and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Synthetic origin/entry provenance requires result is_synthetic=True."
            )
        for idx, sel in enumerate(self.selected, start=1):
            if sel.recommendation_status != RecommendationStatus.RECOMMENDED_ANALYTICAL:
                raise StrategyRankingError(
                    "All selected entries must carry RECOMMENDED_ANALYTICAL status."
                )
            if sel.selection_rank != idx:
                raise StrategyRankingError(
                    f"selected[{idx - 1}].selection_rank expected {idx}, got {sel.selection_rank}."
                )
        for alt in self.alternatives:
            if alt.recommendation_status == RecommendationStatus.RECOMMENDED_ANALYTICAL:
                raise StrategyRankingError(
                    "alternatives cannot carry RECOMMENDED_ANALYTICAL status."
                )
        flattened_frontiers = [cid for f in self.frontiers for cid in f]
        if len(set(flattened_frontiers)) != len(flattened_frontiers):
            raise StrategyRankingError("Duplicate candidate_id across Pareto frontiers.")
        if set(flattened_frontiers) != set(ranked_cids):
            raise StrategyRankingError(
                "Pareto frontiers must partition the exact set of ranked eligible candidates."
            )
        exp_f1 = len(self.frontiers[0]) if self.frontiers else 0
        if self.pareto_front_1_count != exp_f1:
            raise StrategyRankingError(
                "pareto_front_1_count must equal cardinality of the first Pareto frontier."
            )
        if self.operating_mode == OperatingMode.LIVE_ANALYTICAL and self.is_synthetic:
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL ranking result cannot contain synthetic data."
            )
        return self


# ---------------------------------------------------------------------------
# Phase 12.7 — Explanation Engine & Validation Foundation Contracts
# ---------------------------------------------------------------------------


def _s_opt_signed_dec(value: object, field_name: str) -> Decimal | None:
    if value is None:
        return None
    return _s_dec(value, field_name)


def _s_opt_prob_dec(value: object, field_name: str) -> Decimal | None:
    if value is None:
        return None
    val = _s_dec(value, field_name)
    if val < _ZERO or val > _ONE:
        raise StrategyValidationError(f"{field_name} must lie in [0, 1]; received {val}.")
    return val


@contextmanager
def _isolated_stage127_decimal_context() -> Iterator[None]:
    with localcontext(Context(prec=50, rounding=ROUND_HALF_EVEN)) as ctx:
        ctx.traps[FloatOperation] = True
        ctx.traps[InvalidOperation] = False
        ctx.traps[DivisionByZero] = False
        ctx.traps[Overflow] = False
        yield


class StrategyExplanationConfig(BaseModel):
    """Configuration governing Stage 12.7 structured explanation generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    include_alternative_entries: bool = True
    include_prior_rejections: bool = True
    max_supporting_facts: int = 32
    max_assumptions: int = 32
    max_risk_factors: int = 32
    max_triggers: int = 16

    @field_validator("include_alternative_entries", "include_prior_rejections", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator(
        "max_supporting_facts",
        "max_assumptions",
        "max_risk_factors",
        "max_triggers",
        mode="before",
    )
    @classmethod
    def _v_caps(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=1, maximum=128)


class EligibilityExplanationSection(BaseModel):
    """Structured trace of hard gates, root cause, and missing prerequisites."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hard_eligible: bool
    portfolio_compatible: bool
    overall_eligible: bool
    decision_root_cause: DecisionRootCauseCategory
    gates_evaluated: tuple[str, ...] = ()
    triggered_rejection_codes: tuple[RejectionReasonCode, ...] = ()
    missing_or_unavailable_inputs: tuple[str, ...] = ()
    summary: str

    @field_validator("hard_eligible", "portfolio_compatible", "overall_eligible", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("decision_root_cause", mode="before")
    @classmethod
    def _v_rc_cat(cls, value: object) -> DecisionRootCauseCategory:
        return _s_enum(value, DecisionRootCauseCategory, "decision_root_cause")

    @field_validator("triggered_rejection_codes", mode="before")
    @classmethod
    def _v_codes(cls, value: object) -> tuple[RejectionReasonCode, ...]:
        raw = _s_seq(value, "triggered_rejection_codes", max_items=64)
        seen: set[RejectionReasonCode] = set()
        out: list[RejectionReasonCode] = []
        for x in raw:
            rc = _s_enum(x, RejectionReasonCode, "triggered_rejection_codes")
            if rc not in seen:
                seen.add(rc)
                out.append(rc)
        return tuple(out)

    @field_validator("gates_evaluated", "missing_or_unavailable_inputs", mode="before")
    @classmethod
    def _v_strs(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=256) for x in raw)

    @field_validator("summary", mode="before")
    @classmethod
    def _v_sum(cls, value: object) -> str:
        return _s_text(value, "summary", max_len=512)

    @model_validator(mode="after")
    def _v_elig_sec(self) -> EligibilityExplanationSection:
        if self.overall_eligible != (self.hard_eligible and self.portfolio_compatible):
            raise StrategyValidationError(
                "EligibilityExplanationSection.overall_eligible must equal "
                "(hard_eligible and portfolio_compatible)."
            )
        if not self.overall_eligible and (
            not self.triggered_rejection_codes and not self.missing_or_unavailable_inputs
        ):
            raise StrategyValidationError(
                "Ineligible explanation requires triggered_rejection_codes or "
                "missing_or_unavailable_inputs."
            )
        if self.overall_eligible and self.triggered_rejection_codes:
            raise StrategyValidationError(
                "Eligible explanation cannot carry triggered_rejection_codes."
            )
        return self


class EvaluationExplanationSection(BaseModel):
    """Structured explanation of quantitative evaluation separating P and Q measures."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ExplanationCompletenessStatus
    physical_status: EvaluationMetricStatus | None = None
    physical_source: PhysicalDistributionSource | None = None
    evaluation_horizon_days: int | None = None
    is_terminal_expiry_evaluation: bool | None = None
    currency: str | None = None
    expected_net_pnl: Decimal | None = None
    expected_return_on_capital: Decimal | None = None
    probability_of_profit_p: Decimal | None = None
    risk_neutral_itm_proxy: Decimal | None = None
    measure_distinction_statement: str
    max_profit_description: str | None = None
    max_loss_description: str | None = None
    var_95: Decimal | None = None
    es_95: Decimal | None = None
    var_99: Decimal | None = None
    es_99: Decimal | None = None
    model_uncertainty_band: Decimal | None = None
    expected_round_trip_cost: Decimal | None = None
    stress_15x_friction_cost: Decimal | None = None
    capital_required: Decimal | None = None
    initial_margin_required: Decimal | None = None
    practical_gap_loss_magnitude: Decimal | None = None
    greeks_summary_note: str | None = None
    stress_scenario_note: str | None = None
    unavailable_fields: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    summary: str

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> ExplanationCompletenessStatus:
        return _s_enum(value, ExplanationCompletenessStatus, "status")

    @field_validator("physical_status", mode="before")
    @classmethod
    def _v_ps(cls, value: object) -> EvaluationMetricStatus | None:
        if value is None:
            return None
        return _s_enum(value, EvaluationMetricStatus, "physical_status")

    @field_validator("physical_source", mode="before")
    @classmethod
    def _v_psrc(cls, value: object) -> PhysicalDistributionSource | None:
        if value is None:
            return None
        return _s_enum(value, PhysicalDistributionSource, "physical_source")

    @field_validator("evaluation_horizon_days", mode="before")
    @classmethod
    def _v_ehd(cls, value: object) -> int | None:
        if value is None:
            return None
        return _s_int(value, "evaluation_horizon_days", minimum=1, maximum=3650)

    @field_validator("is_terminal_expiry_evaluation", mode="before")
    @classmethod
    def _v_term(cls, value: object) -> bool | None:
        if value is None:
            return None
        return _s_bool(value, "is_terminal_expiry_evaluation")

    @field_validator("currency", mode="before")
    @classmethod
    def _v_ccy(cls, value: object) -> str | None:
        if value is None:
            return None
        return _s_currency(value, "currency")

    @field_validator("expected_net_pnl", "expected_return_on_capital", mode="before")
    @classmethod
    def _v_signed(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_signed_dec(value, str(info.field_name))

    @field_validator("probability_of_profit_p", "risk_neutral_itm_proxy", mode="before")
    @classmethod
    def _v_probs(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_prob_dec(value, str(info.field_name))

    @field_validator(
        "var_95",
        "es_95",
        "var_99",
        "es_99",
        "model_uncertainty_band",
        "expected_round_trip_cost",
        "stress_15x_friction_cost",
        "capital_required",
        "initial_margin_required",
        "practical_gap_loss_magnitude",
        mode="before",
    )
    @classmethod
    def _v_nonneg(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_non_neg_dec(value, str(info.field_name))

    @field_validator("measure_distinction_statement", "summary", mode="before")
    @classmethod
    def _v_req_txt(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=512)

    @field_validator(
        "max_profit_description",
        "max_loss_description",
        "greeks_summary_note",
        "stress_scenario_note",
        mode="before",
    )
    @classmethod
    def _v_opt_txt(cls, value: object, info: Any) -> str | None:
        return _s_opt_text(value, str(info.field_name), max_len=512)

    @field_validator("unavailable_fields", "limitations", mode="before")
    @classmethod
    def _v_lists(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @model_validator(mode="after")
    def _v_eval_sec(self) -> EvaluationExplanationSection:
        if self.es_95 is not None and self.var_95 is not None and self.es_95 < self.var_95:
            raise StrategyEvaluationError("es_95 cannot be less than var_95.")
        if self.var_99 is not None and self.var_95 is not None and self.var_99 < self.var_95:
            raise StrategyEvaluationError("var_99 cannot be less than var_95.")
        if self.es_99 is not None and self.var_99 is not None and self.es_99 < self.var_99:
            raise StrategyEvaluationError("es_99 cannot be less than var_99.")
        if self.es_99 is not None and self.es_95 is not None and self.es_99 < self.es_95:
            raise StrategyEvaluationError("es_99 cannot be less than es_95.")
        phys_vals = (
            self.expected_net_pnl,
            self.expected_return_on_capital,
            self.probability_of_profit_p,
            self.var_95,
            self.es_95,
            self.var_99,
            self.es_99,
            self.model_uncertainty_band,
        )
        if (
            self.physical_status
            not in (EvaluationMetricStatus.AVAILABLE, EvaluationMetricStatus.DEGRADED_PROXY)
            or self.physical_source is None
            or self.physical_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE
        ) and any(v is not None for v in phys_vals):
            raise StrategyEvaluationError(
                "Unavailable physical evaluation status/source cannot populate physical P&L, "
                "POP, VaR/ES, or uncertainty values."
            )
        if self.status == ExplanationCompletenessStatus.COMPLETE:
            if self.physical_status not in (
                EvaluationMetricStatus.AVAILABLE,
                EvaluationMetricStatus.DEGRADED_PROXY,
            ):
                raise StrategyValidationError(
                    "COMPLETE evaluation explanation requires AVAILABLE or DEGRADED_PROXY "
                    "physical_status."
                )
            if (
                self.physical_source is None
                or self.physical_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE
            ):
                raise StrategyValidationError(
                    "COMPLETE evaluation explanation cannot have DEGRADED_UNAVAILABLE source."
                )
            req = (
                self.evaluation_horizon_days,
                self.currency,
                self.expected_net_pnl,
                self.expected_return_on_capital,
                self.probability_of_profit_p,
                self.var_95,
                self.es_95,
                self.expected_round_trip_cost,
                self.stress_15x_friction_cost,
                self.capital_required,
                self.practical_gap_loss_magnitude,
            )
            if any(x is None for x in req) or self.unavailable_fields:
                raise StrategyValidationError(
                    "COMPLETE evaluation explanation cannot omit core metrics or report "
                    "unavailable_fields."
                )
        return self


class PortfolioOverlayExplanationSection(BaseModel):
    """Structured explanation of Stage 12.5 portfolio exposure, limits & breach deltas."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ExplanationCompletenessStatus
    portfolio_assessed: bool
    compatibility_status: PortfolioCompatibilityStatus
    overall_limit_status: PortfolioConstraintStatus
    portfolio_id: str | None = None
    baseline_equity_base: Decimal | None = None
    pro_forma_equity_base: Decimal | None = None
    delta_dollar_delta_base: Decimal | None = None
    delta_vega_base: Decimal | None = None
    primary_tail_risk_methodology: RiskMethodology | None = None
    incremental_es_base: Decimal | None = None
    risk_direction_summary: str
    breached_limits: tuple[str, ...] = ()
    mitigated_or_resolved_breaches: tuple[str, ...] = ()
    unavailable_checks: tuple[str, ...] = ()
    summary: str

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> ExplanationCompletenessStatus:
        return _s_enum(value, ExplanationCompletenessStatus, "status")

    @field_validator("portfolio_assessed", mode="before")
    @classmethod
    def _v_pa(cls, value: object) -> bool:
        return _s_bool(value, "portfolio_assessed")

    @field_validator("compatibility_status", mode="before")
    @classmethod
    def _v_comp(cls, value: object) -> PortfolioCompatibilityStatus:
        return _s_enum(value, PortfolioCompatibilityStatus, "compatibility_status")

    @field_validator("overall_limit_status", mode="before")
    @classmethod
    def _v_ols(cls, value: object) -> PortfolioConstraintStatus:
        return _s_enum(value, PortfolioConstraintStatus, "overall_limit_status")

    @field_validator("portfolio_id", mode="before")
    @classmethod
    def _v_pid(cls, value: object) -> str | None:
        return _s_opt_text(value, "portfolio_id", max_len=128)

    @field_validator("primary_tail_risk_methodology", mode="before")
    @classmethod
    def _v_pm(cls, value: object) -> RiskMethodology | None:
        if value is None:
            return None
        return _s_enum(value, RiskMethodology, "primary_tail_risk_methodology")

    @field_validator(
        "baseline_equity_base",
        "pro_forma_equity_base",
        "delta_dollar_delta_base",
        "delta_vega_base",
        "incremental_es_base",
        mode="before",
    )
    @classmethod
    def _v_signed(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_signed_dec(value, str(info.field_name))

    @field_validator("risk_direction_summary", "summary", mode="before")
    @classmethod
    def _v_req_txt(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=512)

    @field_validator(
        "breached_limits",
        "mitigated_or_resolved_breaches",
        "unavailable_checks",
        mode="before",
    )
    @classmethod
    def _v_lists(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @model_validator(mode="after")
    def _v_port_sec(self) -> PortfolioOverlayExplanationSection:
        if not self.portfolio_assessed:
            if self.status == ExplanationCompletenessStatus.COMPLETE:
                raise StrategyValidationError(
                    "Unassessed portfolio overlay cannot claim COMPLETE explanation status."
                )
            if self.compatibility_status != PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO:
                raise StrategyPortfolioError(
                    "Unassessed portfolio explanation must keep NOT_ASSESSED_NO_PORTFOLIO."
                )
            if self.overall_limit_status != PortfolioConstraintStatus.NOT_APPLICABLE:
                raise StrategyPortfolioError(
                    "Unassessed portfolio explanation must keep NOT_APPLICABLE limit status."
                )
            if any(
                x is not None
                for x in (
                    self.baseline_equity_base,
                    self.pro_forma_equity_base,
                    self.delta_dollar_delta_base,
                    self.delta_vega_base,
                    self.primary_tail_risk_methodology,
                    self.incremental_es_base,
                )
            ):
                raise StrategyPortfolioError(
                    "Unassessed portfolio explanation cannot report assessed exposure or ES deltas."
                )
        else:
            if self.compatibility_status == PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO:
                raise StrategyPortfolioError(
                    "Assessed portfolio explanation cannot report NOT_ASSESSED_NO_PORTFOLIO."
                )
        if self.unavailable_checks and self.status == ExplanationCompletenessStatus.COMPLETE:
            raise StrategyValidationError(
                "Portfolio overlay with unavailable_checks cannot claim COMPLETE status."
            )
        return self


class ParetoRankingExplanationSection(BaseModel):
    """Structured explanation of 5-objective Pareto placement, calibration & tie-breaking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ExplanationCompletenessStatus
    recommendation_status: RecommendationStatus
    pareto_front_rank: int | None = None
    is_pareto_efficient: bool | None = None
    selection_rank: int | None = None
    overall_eligible_rank: int | None = None
    composite_utility: Decimal | None = None
    comparable_domain_key: str | None = None
    calibration_availability: CalibrationAvailabilityStatus
    is_empirically_calibrated: bool
    is_provisional: bool
    tie_break_applied: bool = False
    weight_sensitivity_rank_spread: int | None = None
    low_rank_separation: bool | None = None
    objective_explanations: tuple[str, ...] = ()
    dominance_notes: tuple[str, ...] = ()
    summary: str

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> ExplanationCompletenessStatus:
        return _s_enum(value, ExplanationCompletenessStatus, "status")

    @field_validator("recommendation_status", mode="before")
    @classmethod
    def _v_rs(cls, value: object) -> RecommendationStatus:
        return _s_enum(value, RecommendationStatus, "recommendation_status")

    @field_validator("calibration_availability", mode="before")
    @classmethod
    def _v_ca(cls, value: object) -> CalibrationAvailabilityStatus:
        return _s_enum(value, CalibrationAvailabilityStatus, "calibration_availability")

    @field_validator(
        "is_empirically_calibrated",
        "is_provisional",
        "tie_break_applied",
        mode="before",
    )
    @classmethod
    def _v_req_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("is_pareto_efficient", "low_rank_separation", mode="before")
    @classmethod
    def _v_opt_bools(cls, value: object, info: Any) -> bool | None:
        if value is None:
            return None
        return _s_bool(value, str(info.field_name))

    @field_validator("pareto_front_rank", "selection_rank", "overall_eligible_rank", mode="before")
    @classmethod
    def _v_opt_pos_ints(cls, value: object, info: Any) -> int | None:
        if value is None:
            return None
        return _s_int(value, str(info.field_name), minimum=1, maximum=1_000_000)

    @field_validator("weight_sensitivity_rank_spread", mode="before")
    @classmethod
    def _v_spread(cls, value: object) -> int | None:
        if value is None:
            return None
        return _s_int(value, "weight_sensitivity_rank_spread", minimum=0, maximum=1_000_000)

    @field_validator("composite_utility", mode="before")
    @classmethod
    def _v_util(cls, value: object) -> Decimal | None:
        return _s_opt_signed_dec(value, "composite_utility")

    @field_validator("comparable_domain_key", mode="before")
    @classmethod
    def _v_dk(cls, value: object) -> str | None:
        return _s_opt_text(value, "comparable_domain_key", max_len=256)

    @field_validator("objective_explanations", "dominance_notes", mode="before")
    @classmethod
    def _v_lists(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @field_validator("summary", mode="before")
    @classmethod
    def _v_sum(cls, value: object) -> str:
        return _s_text(value, "summary", max_len=512)

    @model_validator(mode="after")
    def _v_rank_sec(self) -> ParetoRankingExplanationSection:
        if self.is_empirically_calibrated and self.is_provisional:
            raise StrategyRankingError(
                "ParetoRankingExplanationSection cannot be both calibrated and provisional."
            )
        if self.calibration_availability == CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED:
            if not self.is_empirically_calibrated or self.is_provisional:
                raise StrategyRankingError(
                    "EMPIRICALLY_CALIBRATED ranking explanation requires "
                    "is_empirically_calibrated=True and is_provisional=False."
                )
        elif self.is_empirically_calibrated or not self.is_provisional:
            raise StrategyRankingError(
                "Non-calibrated ranking explanation must keep is_empirically_calibrated=False "
                "and is_provisional=True."
            )
        if (
            self.is_pareto_efficient is not None
            and self.pareto_front_rank is not None
            and self.is_pareto_efficient != (self.pareto_front_rank == 1)
        ):
            raise StrategyRankingError("is_pareto_efficient must match pareto_front_rank == 1.")
        if self.recommendation_status == RecommendationStatus.RECOMMENDED_ANALYTICAL:
            if (
                self.status == ExplanationCompletenessStatus.COMPLETE
                and self.selection_rank is None
            ):
                raise StrategyRankingError(
                    "RECOMMENDED_ANALYTICAL complete ranking explanation requires selection_rank."
                )
        elif self.selection_rank is not None:
            raise StrategyRankingError(
                f"Non-selected status '{self.recommendation_status.value}' cannot set "
                "selection_rank."
            )
        if self.status == ExplanationCompletenessStatus.COMPLETE and (
            self.pareto_front_rank is None
            or self.is_pareto_efficient is None
            or self.composite_utility is None
            or self.overall_eligible_rank is None
            or len(self.objective_explanations) != 5
        ):
            raise StrategyValidationError(
                "COMPLETE ranking explanation requires frontier rank, utility, overall rank, "
                "and all 5 objective explanations."
            )
        return self


class StrategyCandidateExplanation(BaseModel):
    """Complete deterministic Stage 12.7 explanation of one strategy decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    explanation_id: str
    candidate_id: str
    family: StrategyFamily
    as_of_utc: datetime
    market_context_id: str
    market_context_checksum_sha256: str
    completeness_status: ExplanationCompletenessStatus
    recommendation_status: RecommendationStatus
    eligibility_section: EligibilityExplanationSection
    evaluation_section: EvaluationExplanationSection
    portfolio_section: PortfolioOverlayExplanationSection
    ranking_section: ParetoRankingExplanationSection
    selection_summary: str
    supporting_evidence: tuple[str, ...] = ()
    key_assumptions: tuple[str, ...] = ()
    primary_risk_factors: tuple[str, ...] = ()
    cost_and_liquidity_notes: tuple[str, ...] = ()
    invalidation_triggers: tuple[InvalidationTrigger, ...] = ()
    epistemic_warnings: tuple[str, ...] = ()
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    is_empirically_calibrated: bool
    is_provisional: bool
    research_only: bool = True
    live_trading_authorized: bool = False
    explanation_checksum_sha256: str

    @field_validator(
        "explanation_id",
        "candidate_id",
        "market_context_id",
        mode="before",
    )
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator(
        "market_context_checksum_sha256",
        "explanation_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator("completeness_status", mode="before")
    @classmethod
    def _v_cs(cls, value: object) -> ExplanationCompletenessStatus:
        return _s_enum(value, ExplanationCompletenessStatus, "completeness_status")

    @field_validator("recommendation_status", mode="before")
    @classmethod
    def _v_rs(cls, value: object) -> RecommendationStatus:
        return _s_enum(value, RecommendationStatus, "recommendation_status")

    @field_validator("selection_summary", mode="before")
    @classmethod
    def _v_sum(cls, value: object) -> str:
        return _s_text(value, "selection_summary", max_len=512)

    @field_validator(
        "supporting_evidence",
        "key_assumptions",
        "primary_risk_factors",
        "cost_and_liquidity_notes",
        "epistemic_warnings",
        mode="before",
    )
    @classmethod
    def _v_lists(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=128)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @field_validator("invalidation_triggers", mode="before")
    @classmethod
    def _v_trigs(cls, value: object) -> tuple[InvalidationTrigger, ...]:
        raw = _s_seq(value, "invalidation_triggers", max_items=64)
        out: list[InvalidationTrigger] = []
        for idx, item in enumerate(raw):
            if isinstance(item, InvalidationTrigger):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(InvalidationTrigger.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"invalidation_triggers[{idx}] must be InvalidationTrigger."
                )
        return tuple(out)

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator(
        "is_synthetic",
        "is_empirically_calibrated",
        "is_provisional",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_cand_expl(self) -> StrategyCandidateExplanation:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyCandidateExplanation never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "StrategyCandidateExplanation must keep research_only=True."
            )
        if EpistemicOriginTag.SYNTHETIC_TEST in self.data_origins and not self.is_synthetic:
            raise StrategyDataProvenanceError("SYNTHETIC_TEST origin requires is_synthetic=True.")
        if self.is_empirically_calibrated != self.ranking_section.is_empirically_calibrated:
            raise StrategyRankingError(
                "Explanation is_empirically_calibrated mismatches ranking_section."
            )
        if self.is_provisional != self.ranking_section.is_provisional:
            raise StrategyRankingError("Explanation is_provisional mismatches ranking_section.")
        if self.recommendation_status != self.ranking_section.recommendation_status:
            raise StrategyValidationError(
                "Explanation recommendation_status mismatches ranking_section."
            )
        if not self.eligibility_section.overall_eligible and self.recommendation_status in (
            RecommendationStatus.RECOMMENDED_ANALYTICAL,
            RecommendationStatus.ALTERNATIVE_ELIGIBLE,
        ):
            raise StrategyValidationError(
                "Ineligible candidate cannot claim RECOMMENDED_ANALYTICAL or ALTERNATIVE_ELIGIBLE."
            )
        if self.completeness_status == ExplanationCompletenessStatus.COMPLETE and (
            self.evaluation_section.status != ExplanationCompletenessStatus.COMPLETE
            or self.ranking_section.status != ExplanationCompletenessStatus.COMPLETE
            or (
                self.portfolio_section.portfolio_assessed
                and self.portfolio_section.status != ExplanationCompletenessStatus.COMPLETE
            )
        ):
            raise StrategyValidationError(
                "COMPLETE StrategyCandidateExplanation requires COMPLETE evaluation, "
                "ranking, and assessed portfolio sections."
            )
        return self


class StrategyRejectionExplanation(BaseModel):
    """Structured explanation of an upstream or ranking rejection record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rejection_id: str
    candidate_id: str
    family: StrategyFamily | None = None
    as_of_utc: datetime
    completeness_status: ExplanationCompletenessStatus
    decision_root_cause: DecisionRootCauseCategory
    triggered_codes: tuple[RejectionReasonCode, ...]
    observed_value: str | None = None
    threshold_value: str | None = None
    missing_or_unavailable_inputs: tuple[str, ...] = ()
    summary: str
    remediation_requirements: tuple[str, ...] = ()
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    research_only: bool = True
    live_trading_authorized: bool = False
    explanation_checksum_sha256: str

    @field_validator("rejection_id", "candidate_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily | None:
        if value is None:
            return None
        return _s_enum(value, StrategyFamily, "family")

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("completeness_status", mode="before")
    @classmethod
    def _v_cs(cls, value: object) -> ExplanationCompletenessStatus:
        return _s_enum(value, ExplanationCompletenessStatus, "completeness_status")

    @field_validator("decision_root_cause", mode="before")
    @classmethod
    def _v_rc_cat(cls, value: object) -> DecisionRootCauseCategory:
        return _s_enum(value, DecisionRootCauseCategory, "decision_root_cause")

    @field_validator("triggered_codes", mode="before")
    @classmethod
    def _v_codes(cls, value: object) -> tuple[RejectionReasonCode, ...]:
        raw = _s_seq(value, "triggered_codes", max_items=64)
        if not raw:
            raise StrategyValidationError(
                "StrategyRejectionExplanation requires non-empty triggered_codes."
            )
        seen: set[RejectionReasonCode] = set()
        out: list[RejectionReasonCode] = []
        for x in raw:
            rc = _s_enum(x, RejectionReasonCode, "triggered_codes")
            if rc not in seen:
                seen.add(rc)
                out.append(rc)
        return tuple(out)

    @field_validator("observed_value", "threshold_value", mode="before")
    @classmethod
    def _v_opt_vals(cls, value: object, info: Any) -> str | None:
        return _s_opt_text(value, str(info.field_name), max_len=128)

    @field_validator("summary", mode="before")
    @classmethod
    def _v_sum(cls, value: object) -> str:
        return _s_text(value, "summary", max_len=512)

    @field_validator("missing_or_unavailable_inputs", "remediation_requirements", mode="before")
    @classmethod
    def _v_lists(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator("is_synthetic", "research_only", "live_trading_authorized", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("explanation_checksum_sha256", mode="before")
    @classmethod
    def _v_sha(cls, value: object) -> str:
        return _s_sha256(value, "explanation_checksum_sha256")

    @model_validator(mode="after")
    def _v_rej_expl(self) -> StrategyRejectionExplanation:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyRejectionExplanation never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "StrategyRejectionExplanation must keep research_only=True."
            )
        if EpistemicOriginTag.SYNTHETIC_TEST in self.data_origins and not self.is_synthetic:
            raise StrategyDataProvenanceError("SYNTHETIC_TEST origin requires is_synthetic=True.")
        return self


class StrategyExplanationReport(BaseModel):
    """Complete deterministic Stage 12.7 explanation report across ranking and rejections."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_id: str
    ranking_id: str
    ranking_checksum_sha256: str
    as_of_utc: datetime
    operating_mode: OperatingMode
    market_context_id: str
    market_context_checksum_sha256: str
    overall_completeness: ExplanationCompletenessStatus
    calibration_availability: CalibrationAvailabilityStatus
    is_empirically_calibrated: bool
    is_provisional: bool
    calibration_disclosure: str
    selected_explanations: tuple[StrategyCandidateExplanation, ...] = ()
    alternative_explanations: tuple[StrategyCandidateExplanation, ...] = ()
    rejection_explanations: tuple[StrategyRejectionExplanation, ...] = ()
    system_assumptions_and_limitations: tuple[str, ...] = ()
    epistemic_warnings: tuple[str, ...] = ()
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    research_only: bool = True
    live_trading_authorized: bool = False
    report_checksum_sha256: str

    @field_validator(
        "report_id",
        "ranking_id",
        "market_context_id",
        "calibration_disclosure",
        mode="before",
    )
    @classmethod
    def _v_txts(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=512)

    @field_validator(
        "ranking_checksum_sha256",
        "market_context_checksum_sha256",
        "report_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator("overall_completeness", mode="before")
    @classmethod
    def _v_oc(cls, value: object) -> ExplanationCompletenessStatus:
        return _s_enum(value, ExplanationCompletenessStatus, "overall_completeness")

    @field_validator("calibration_availability", mode="before")
    @classmethod
    def _v_ca(cls, value: object) -> CalibrationAvailabilityStatus:
        return _s_enum(value, CalibrationAvailabilityStatus, "calibration_availability")

    @field_validator(
        "is_empirically_calibrated",
        "is_provisional",
        "is_synthetic",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("selected_explanations", "alternative_explanations", mode="before")
    @classmethod
    def _v_cand_list(cls, value: object, info: Any) -> tuple[StrategyCandidateExplanation, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=10_000)
        out: list[StrategyCandidateExplanation] = []
        for idx, item in enumerate(raw):
            if isinstance(item, StrategyCandidateExplanation):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(StrategyCandidateExplanation.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"{info.field_name}[{idx}] must be StrategyCandidateExplanation."
                )
        return tuple(out)

    @field_validator("rejection_explanations", mode="before")
    @classmethod
    def _v_rej_list(cls, value: object) -> tuple[StrategyRejectionExplanation, ...]:
        raw = _s_seq(value, "rejection_explanations", max_items=50_000)
        out: list[StrategyRejectionExplanation] = []
        for idx, item in enumerate(raw):
            if isinstance(item, StrategyRejectionExplanation):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(StrategyRejectionExplanation.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"rejection_explanations[{idx}] must be StrategyRejectionExplanation."
                )
        return tuple(out)

    @field_validator("system_assumptions_and_limitations", "epistemic_warnings", mode="before")
    @classmethod
    def _v_strs(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=128)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @model_validator(mode="after")
    def _v_report_invs(self) -> StrategyExplanationReport:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyExplanationReport never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "StrategyExplanationReport must keep research_only=True."
            )
        if self.is_empirically_calibrated and self.is_provisional:
            raise StrategyRankingError(
                "StrategyExplanationReport cannot be both calibrated and provisional."
            )
        if (
            self.calibration_availability == CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
            and (not self.is_empirically_calibrated or self.is_provisional)
        ) or (
            self.calibration_availability != CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
            and (self.is_empirically_calibrated or not self.is_provisional)
        ):
            raise StrategyRankingError(
                "StrategyExplanationReport calibration_availability mismatches flags."
            )
        report_origins = set(self.data_origins)
        has_synth = EpistemicOriginTag.SYNTHETIC_TEST in report_origins
        for expl in (*self.selected_explanations, *self.alternative_explanations):
            if (
                expl.market_context_id != self.market_context_id
                or expl.market_context_checksum_sha256 != self.market_context_checksum_sha256
            ):
                raise StrategyContextError(
                    f"Explanation '{expl.candidate_id}' context mismatches report."
                )
            if not set(expl.data_origins).issubset(report_origins):
                raise StrategyDataProvenanceError(
                    f"Explanation '{expl.candidate_id}' data_origins missing from report."
                )
            if expl.is_synthetic:
                has_synth = True
        for rex in self.rejection_explanations:
            if not set(rex.data_origins).issubset(report_origins):
                raise StrategyDataProvenanceError(
                    f"Rejection explanation '{rex.candidate_id}' data_origins missing."
                )
            if rex.is_synthetic:
                has_synth = True
        if has_synth and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Synthetic origin or child explanation requires report is_synthetic=True."
            )
        if self.operating_mode == OperatingMode.LIVE_ANALYTICAL and self.is_synthetic:
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL explanation report cannot contain synthetic data."
            )
        if self.overall_completeness == ExplanationCompletenessStatus.COMPLETE and not (
            self.selected_explanations
            or self.alternative_explanations
            or self.rejection_explanations
        ):
            raise StrategyValidationError(
                "Empty StrategyExplanationReport cannot claim COMPLETE overall_completeness."
            )
        for expl in self.selected_explanations:
            if expl.recommendation_status != RecommendationStatus.RECOMMENDED_ANALYTICAL:
                raise StrategyRankingError(
                    "selected_explanations must carry RECOMMENDED_ANALYTICAL status."
                )
        for expl in self.alternative_explanations:
            if expl.recommendation_status != RecommendationStatus.ALTERNATIVE_ELIGIBLE:
                raise StrategyRankingError(
                    "alternative_explanations must carry ALTERNATIVE_ELIGIBLE status."
                )
        for expl in (*self.selected_explanations, *self.alternative_explanations):
            if expl.as_of_utc != self.as_of_utc:
                raise StrategyContextError(
                    f"Explanation '{expl.candidate_id}' as_of_utc mismatches report."
                )
            if (
                expl.is_empirically_calibrated != self.is_empirically_calibrated
                or expl.is_provisional != self.is_provisional
            ):
                raise StrategyRankingError(
                    f"Explanation '{expl.candidate_id}' calibration flags mismatch report."
                )
        if self.overall_completeness == ExplanationCompletenessStatus.COMPLETE:
            for expl in self.selected_explanations:
                if expl.completeness_status != ExplanationCompletenessStatus.COMPLETE:
                    raise StrategyValidationError(
                        "COMPLETE report cannot contain non-COMPLETE selected explanation."
                    )
        return self


class StrategyValidationConfig(BaseModel):
    """Thresholds & governance policies for Phase 12.7 strategy empirical validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_sample_days: int = 500
    min_non_overlapping_cycles: int = 60
    min_oos_folds: int = 4
    min_distinct_regimes: int = 2
    min_dsr_probability: Decimal = Decimal("0.95")
    max_by_fdr_q: Decimal = Decimal("0.05")
    bootstrap_resamples: int = 200
    bootstrap_block_length: int = 5
    bootstrap_seed: int = 42
    min_fold_positive_fraction: Decimal = Decimal("0.65")
    max_drawdown_ceiling: Decimal = Decimal("0.35")
    min_spread_stress_multiplier: Decimal = Decimal("1.5")
    min_friction_sweep_multiplier: Decimal = Decimal("1.5")
    require_non_synthetic_for_empirical: bool = True
    require_locked_holdout: bool = True
    require_var_es_calibration: bool = True
    require_ml_provenance_pass: bool = True
    max_validation_window_reuse_count: int = 25

    @field_validator("min_sample_days", "min_non_overlapping_cycles", mode="before")
    @classmethod
    def _v_counts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=1, maximum=100_000)

    @field_validator(
        "min_oos_folds",
        "min_distinct_regimes",
        "bootstrap_block_length",
        mode="before",
    )
    @classmethod
    def _v_small_ints(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=1, maximum=250)

    @field_validator("bootstrap_resamples", mode="before")
    @classmethod
    def _v_boot_rep(cls, value: object) -> int:
        return _s_int(value, "bootstrap_resamples", minimum=10, maximum=2_000)

    @field_validator("bootstrap_seed", mode="before")
    @classmethod
    def _v_seed(cls, value: object) -> int:
        return _s_int(value, "bootstrap_seed", minimum=0, maximum=2_147_483_647)

    @field_validator("max_validation_window_reuse_count", mode="before")
    @classmethod
    def _v_reuse(cls, value: object) -> int:
        return _s_int(value, "max_validation_window_reuse_count", minimum=1, maximum=25)

    @field_validator("min_dsr_probability", "min_fold_positive_fraction", mode="before")
    @classmethod
    def _v_high_probs(cls, value: object, info: Any) -> Decimal:
        val = _s_dec(value, str(info.field_name))
        if val < Decimal("0.50") or val > _ONE:
            raise StrategyValidationError(
                f"{info.field_name} must lie in [0.50, 1]; received {val}."
            )
        return val

    @field_validator("max_by_fdr_q", "max_drawdown_ceiling", mode="before")
    @classmethod
    def _v_pos_probs(cls, value: object, info: Any) -> Decimal:
        val = _s_pos_dec(value, str(info.field_name))
        if val > _ONE:
            raise StrategyValidationError(f"{info.field_name} must lie in (0, 1]; received {val}.")
        return val

    @field_validator("min_spread_stress_multiplier", "min_friction_sweep_multiplier", mode="before")
    @classmethod
    def _v_mults(cls, value: object, info: Any) -> Decimal:
        val = _s_pos_dec(value, str(info.field_name))
        if val < _ONE:
            raise StrategyValidationError(f"{info.field_name} cannot be < 1; received {val}.")
        return val

    @field_validator(
        "require_non_synthetic_for_empirical",
        "require_locked_holdout",
        "require_var_es_calibration",
        "require_ml_provenance_pass",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))


class SpreadStressScenarioRecord(BaseModel):
    """Counterfactual L1 spread-widening survival measurement at candidate generation/eval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_label: str
    spread_multiplier: Decimal
    candidate_count_generated: int
    eligible_count: int
    mean_net_ev: Decimal | None = None
    mean_net_roc: Decimal | None = None
    is_counterfactual: bool = True
    note: str = ""

    @field_validator("scenario_label", mode="before")
    @classmethod
    def _v_lbl(cls, value: object) -> str:
        return _s_text(value, "scenario_label", max_len=128)

    @field_validator("spread_multiplier", mode="before")
    @classmethod
    def _v_mult(cls, value: object) -> Decimal:
        val = _s_pos_dec(value, "spread_multiplier")
        if val < _ONE:
            raise StrategyValidationError("spread_multiplier cannot be < 1.")
        return val

    @field_validator("candidate_count_generated", "eligible_count", mode="before")
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=100_000)

    @field_validator("mean_net_ev", "mean_net_roc", mode="before")
    @classmethod
    def _v_signed(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_signed_dec(value, str(info.field_name))

    @field_validator("is_counterfactual", mode="before")
    @classmethod
    def _v_cf(cls, value: object) -> bool:
        return _s_bool(value, "is_counterfactual")

    @field_validator("note", mode="before")
    @classmethod
    def _v_note(cls, value: object) -> str:
        if value == "":
            return ""
        return _s_text(value, "note", max_len=512)

    @model_validator(mode="after")
    def _v_spread_rec(self) -> SpreadStressScenarioRecord:
        if self.eligible_count > self.candidate_count_generated:
            raise StrategyValidationError("eligible_count cannot exceed candidate_count_generated.")
        if self.eligible_count == 0 and (
            self.mean_net_ev is not None or self.mean_net_roc is not None
        ):
            raise StrategyValidationError(
                "Zero eligible candidates cannot report non-None mean_net_ev or mean_net_roc."
            )
        return self


class BenchmarkDifferentialResult(BaseModel):
    """Calendar-aligned OOS daily return differential & bootstrap test against a benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark_role: StrategyBenchmarkRole
    aligned_day_count: int
    abstained_day_count: int = 0
    mean_excess_daily_return: Decimal | None = None
    annualized_excess_return: Decimal | None = None
    block_bootstrap_summary: BlockBootstrapSummary | None = None
    one_sided_p_value: Decimal | None = None
    outperforms_point_estimate: bool | None = None
    insufficient_sample_reason: str | None = None

    @field_validator("benchmark_role", mode="before")
    @classmethod
    def _v_role(cls, value: object) -> StrategyBenchmarkRole:
        return _s_enum(value, StrategyBenchmarkRole, "benchmark_role")

    @field_validator("aligned_day_count", "abstained_day_count", mode="before")
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=1_000_000)

    @field_validator("mean_excess_daily_return", "annualized_excess_return", mode="before")
    @classmethod
    def _v_signed(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_signed_dec(value, str(info.field_name))

    @field_validator("one_sided_p_value", mode="before")
    @classmethod
    def _v_pv(cls, value: object) -> Decimal | None:
        return _s_opt_prob_dec(value, "one_sided_p_value")

    @field_validator("outperforms_point_estimate", mode="before")
    @classmethod
    def _v_outp(cls, value: object) -> bool | None:
        if value is None:
            return None
        return _s_bool(value, "outperforms_point_estimate")

    @field_validator("insufficient_sample_reason", mode="before")
    @classmethod
    def _v_reas(cls, value: object) -> str | None:
        return _s_opt_text(value, "insufficient_sample_reason", max_len=256)

    @model_validator(mode="after")
    def _v_diff(self) -> BenchmarkDifferentialResult:
        if self.abstained_day_count > self.aligned_day_count:
            raise StrategyValidationError("abstained_day_count cannot exceed aligned_day_count.")
        if self.aligned_day_count < 20 and self.one_sided_p_value is not None:
            raise StrategyValidationError(
                "Cannot assign statistical significance p-value with fewer than 20 aligned days."
            )
        return self


class ValidationDimensionRecord(BaseModel):
    """Non-conflatable assessment of one validation dimension."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dimension: ValidationDimension
    status: ValidationEvidenceStatus
    summary: str
    checks_passed: tuple[str, ...] = ()
    checks_failed: tuple[str, ...] = ()
    missing_evidence: tuple[str, ...] = ()
    disclaimer: str

    @field_validator("dimension", mode="before")
    @classmethod
    def _v_dim(cls, value: object) -> ValidationDimension:
        return _s_enum(value, ValidationDimension, "dimension")

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> ValidationEvidenceStatus:
        return _s_enum(value, ValidationEvidenceStatus, "status")

    @field_validator("summary", "disclaimer", mode="before")
    @classmethod
    def _v_txts(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=512)

    @field_validator("checks_passed", "checks_failed", "missing_evidence", mode="before")
    @classmethod
    def _v_lists(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=256) for x in raw)

    @model_validator(mode="after")
    def _v_dim_rec(self) -> ValidationDimensionRecord:
        if (
            self.dimension == ValidationDimension.REAL_WORLD_PROFITABILITY
            and self.status == ValidationEvidenceStatus.VERIFIED_PASSED
        ):
            raise StrategyValidationError(
                "Static analytics and historical validation never certify "
                "REAL_WORLD_PROFITABILITY as VERIFIED_PASSED."
            )
        if self.status == ValidationEvidenceStatus.VERIFIED_PASSED and (
            self.checks_failed or self.missing_evidence
        ):
            raise StrategyValidationError(
                f"Dimension '{self.dimension.value}' cannot be VERIFIED_PASSED while "
                "checks_failed or missing_evidence exist."
            )
        return self


class RepositoryDataAvailabilityReport(BaseModel):
    """Truthful disclosure of observed historical data & calibration evidence availability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assessment_timestamp_utc: datetime
    has_observed_underlying_bars: bool
    observed_underlying_bar_count: int
    has_observed_option_chains: bool
    observed_option_chain_count: int
    has_fee_schedules: bool
    has_margin_schedules: bool
    has_valid_empirical_calibration: bool
    has_valid_ml_artifacts: bool
    is_empirical_ready: bool
    available_sources: tuple[str, ...] = ()
    missing_datasets: tuple[str, ...] = ()
    disclosure: str

    @field_validator("assessment_timestamp_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "assessment_timestamp_utc")

    @field_validator(
        "has_observed_underlying_bars",
        "has_observed_option_chains",
        "has_fee_schedules",
        "has_margin_schedules",
        "has_valid_empirical_calibration",
        "has_valid_ml_artifacts",
        "is_empirical_ready",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator(
        "observed_underlying_bar_count",
        "observed_option_chain_count",
        mode="before",
    )
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _s_int(value, str(info.field_name), minimum=0, maximum=100_000_000)

    @field_validator("available_sources", "missing_datasets", mode="before")
    @classmethod
    def _v_lists(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=64)
        return tuple(_s_text(x, str(info.field_name), max_len=256) for x in raw)

    @field_validator("disclosure", mode="before")
    @classmethod
    def _v_disc(cls, value: object) -> str:
        return _s_text(value, "disclosure", max_len=512)

    @model_validator(mode="after")
    def _v_avail(self) -> RepositoryDataAvailabilityReport:
        if self.has_observed_underlying_bars != (self.observed_underlying_bar_count > 0):
            raise StrategyValidationError(
                "has_observed_underlying_bars must match observed_underlying_bar_count > 0."
            )
        if self.has_observed_option_chains != (self.observed_option_chain_count > 0):
            raise StrategyValidationError(
                "has_observed_option_chains must match observed_option_chain_count > 0."
            )
        expected_ready = (
            self.has_observed_underlying_bars
            and self.has_observed_option_chains
            and self.has_fee_schedules
            and self.has_margin_schedules
            and not self.missing_datasets
        )
        if self.is_empirical_ready != expected_ready:
            raise StrategyValidationError(
                "is_empirical_ready must match observed market data, schedule availability, and "
                "empty missing_datasets."
            )
        return self


def _empty_bench_series_map() -> Mapping[StrategyBenchmarkRole, tuple[tuple[date, Decimal], ...]]:
    return MappingProxyType({})


def _empty_fold_ret_map() -> Mapping[str, Decimal]:
    return MappingProxyType({})


def _empty_regime_ret_map() -> Mapping[CanonicalRegimeLabel, tuple[Decimal, ...]]:
    return MappingProxyType({})


def _empty_dim_map() -> Mapping[ValidationDimension, ValidationDimensionRecord]:
    return MappingProxyType({})


def _empty_fdr_q_map() -> Mapping[str, Decimal]:
    return MappingProxyType({})


def _empty_bench_diff_map() -> Mapping[StrategyBenchmarkRole, BenchmarkDifferentialResult]:
    return MappingProxyType({})


def _empty_regime_report_map() -> Mapping[CanonicalRegimeLabel, PerformanceAnalyticsReport]:
    return MappingProxyType({})


class StrategyValidationRequest(BaseModel):
    """Structured chronological evidence bundle submitted for Phase 12.7 validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    validation_id: str
    strategy_family: StrategyFamily
    operating_mode: OperatingMode
    as_of_utc: datetime
    validation_config: StrategyValidationConfig = Field(default_factory=StrategyValidationConfig)
    data_availability: RepositoryDataAvailabilityReport
    walk_forward_schedule: WalkForwardSchedule | None = None
    observations: tuple[TemporalObservation, ...] = ()
    oos_daily_returns: tuple[tuple[date, Decimal], ...] = ()
    benchmark_daily_returns: Mapping[StrategyBenchmarkRole, tuple[tuple[date, Decimal], ...]] = (
        Field(default_factory=_empty_bench_series_map)
    )
    oos_cycle_returns: tuple[Decimal, ...] = ()
    fold_oos_returns: Mapping[str, Decimal] = Field(default_factory=_empty_fold_ret_map)
    regime_oos_returns: Mapping[CanonicalRegimeLabel, tuple[Decimal, ...]] = Field(
        default_factory=_empty_regime_ret_map
    )
    regime_reports: Mapping[CanonicalRegimeLabel, PerformanceAnalyticsReport] = Field(
        default_factory=_empty_regime_report_map
    )
    var_backtest_result: VaRBacktestResult | None = None
    es_calibration_result: ESCalibrationResult | None = None
    spread_stress_results: tuple[SpreadStressScenarioRecord, ...] = ()
    friction_sweep_result: FrictionSweepComparisonResult | None = None
    selection_history: ParameterSelectionHistory | None = None
    calibration_evidence: CalibrationEvidenceSpec | None = None
    robustness_summary: RobustnessSweepSummary | None = None
    holdout_receipt: LockedHoldoutReceipt | None = None
    holdout_net_return: Decimal | None = None
    holdout_sharpe: Decimal | None = None
    ml_provenance: tuple[ModelProvenanceSummary, ...] = ()
    data_origins: tuple[DataOrigin, ...]
    epistemic_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic_data: bool
    num_trials_tested: int = 1
    trial_sharpe_variance: Decimal = _ZERO
    average_trial_correlation: Decimal | None = None
    extra_hypothesis_p_values: tuple[tuple[str, Decimal], ...] = ()
    max_drawdown_observed: Decimal | None = None
    causal_clock_utc: datetime | None = None
    expected_causal_cutoff_utc: datetime | None = None

    @field_validator("validation_id", mode="before")
    @classmethod
    def _v_vid(cls, value: object) -> str:
        return _s_text(value, "validation_id", max_len=128)

    @field_validator("strategy_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "strategy_family")

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator("as_of_utc", "causal_clock_utc", "expected_causal_cutoff_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime | None:
        if str(info.field_name) == "as_of_utc":
            return _s_utc(value, "as_of_utc")
        return _s_opt_utc(value, str(info.field_name))

    @field_validator("oos_daily_returns", mode="before")
    @classmethod
    def _v_daily(cls, value: object) -> tuple[tuple[date, Decimal], ...]:
        raw = _s_seq(value, "oos_daily_returns", max_items=100_000)
        out: list[tuple[date, Decimal]] = []
        seen_dates: set[date] = set()
        for idx, pair in enumerate(raw):
            if isinstance(pair, (str, bytes, Mapping)) or not isinstance(pair, Sequence):
                raise StrategyValidationError(f"oos_daily_returns[{idx}] must be (date, Decimal).")
            if len(pair) != 2:
                raise StrategyValidationError(f"oos_daily_returns[{idx}] must have 2 elements.")
            try:
                d = validate_strict_date(pair[0], f"oos_daily_returns[{idx}].date")
            except DomainValidationError as exc:
                raise StrategyValidationError(str(exc)) from exc
            if d in seen_dates:
                raise StrategyValidationError(f"Duplicate date {d.isoformat()} in daily returns.")
            seen_dates.add(d)
            r = _s_dec(pair[1], f"oos_daily_returns[{idx}].return")
            out.append((d, r))
        return tuple(out)

    @field_validator("benchmark_daily_returns", mode="before")
    @classmethod
    def _v_bmap(
        cls, value: object
    ) -> Mapping[StrategyBenchmarkRole, tuple[tuple[date, Decimal], ...]]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("benchmark_daily_returns must be a mapping.")
        cleaned: dict[StrategyBenchmarkRole, tuple[tuple[date, Decimal], ...]] = {}
        for k, seq in value.items():
            role = _s_enum(k, StrategyBenchmarkRole, "benchmark_daily_returns.key")
            raw = _s_seq(seq, f"benchmark_daily_returns['{role.value}']", max_items=100_000)
            out: list[tuple[date, Decimal]] = []
            seen: set[date] = set()
            for idx, pair in enumerate(raw):
                if isinstance(pair, (str, bytes, Mapping)) or not isinstance(pair, Sequence):
                    raise StrategyValidationError(
                        f"benchmark_daily_returns[{idx}] must be (date, Decimal)."
                    )
                if len(pair) != 2:
                    raise StrategyValidationError("benchmark pair must have 2 elements.")
                try:
                    d = validate_strict_date(pair[0], "benchmark.date")
                except DomainValidationError as exc:
                    raise StrategyValidationError(str(exc)) from exc
                if d in seen:
                    raise StrategyValidationError(f"Duplicate date {d.isoformat()} in benchmark.")
                seen.add(d)
                out.append((d, _s_dec(pair[1], "benchmark.return")))
            cleaned[role] = tuple(out)
        return MappingProxyType({r: cleaned[r] for r in sorted(cleaned, key=lambda x: x.value)})

    @field_validator("oos_cycle_returns", mode="before")
    @classmethod
    def _v_cycles(cls, value: object) -> tuple[Decimal, ...]:
        raw = _s_seq(value, "oos_cycle_returns", max_items=100_000)
        return tuple(_s_dec(x, f"oos_cycle_returns[{i}]") for i, x in enumerate(raw))

    @field_validator("fold_oos_returns", mode="before")
    @classmethod
    def _v_folds_map(cls, value: object) -> Mapping[str, Decimal]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("fold_oos_returns must be a mapping.")
        cleaned = {
            _s_text(k, "fold_id", max_len=128): _s_dec(v, f"fold_oos_returns['{k}']")
            for k, v in value.items()
        }
        return MappingProxyType(dict(sorted(cleaned.items())))

    @field_validator("regime_oos_returns", mode="before")
    @classmethod
    def _v_reg_map(cls, value: object) -> Mapping[CanonicalRegimeLabel, tuple[Decimal, ...]]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("regime_oos_returns must be a mapping.")
        cleaned: dict[CanonicalRegimeLabel, tuple[Decimal, ...]] = {}
        for k, v in value.items():
            lbl = _s_enum(k, CanonicalRegimeLabel, "regime_oos_returns.key")
            raw = _s_seq(v, f"regime_oos_returns['{lbl.value}']", max_items=100_000)
            cleaned[lbl] = tuple(_s_dec(x, f"regime_ret[{i}]") for i, x in enumerate(raw))
        return MappingProxyType({r: cleaned[r] for r in sorted(cleaned, key=lambda x: x.value)})

    @field_validator("regime_reports", mode="before")
    @classmethod
    def _v_rreps(cls, value: object) -> Mapping[CanonicalRegimeLabel, PerformanceAnalyticsReport]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("regime_reports must be a mapping.")
        cleaned: dict[CanonicalRegimeLabel, PerformanceAnalyticsReport] = {}
        for k, v in value.items():
            lbl = _s_enum(k, CanonicalRegimeLabel, "regime_reports.key")
            if not isinstance(v, PerformanceAnalyticsReport):
                raise StrategyValidationError(
                    "regime_reports values must be PerformanceAnalyticsReport."
                )
            cleaned[lbl] = v
        return MappingProxyType({r: cleaned[r] for r in sorted(cleaned, key=lambda x: x.value)})

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_dorig(cls, value: object) -> tuple[DataOrigin, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted({_s_enum(x, DataOrigin, "data_origins") for x in raw}, key=lambda d: d.value)
        )

    @field_validator("epistemic_origins", mode="before")
    @classmethod
    def _v_eorig(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "epistemic_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("epistemic_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "epistemic_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator("is_synthetic_data", mode="before")
    @classmethod
    def _v_synth(cls, value: object) -> bool:
        return _s_bool(value, "is_synthetic_data")

    @field_validator("num_trials_tested", mode="before")
    @classmethod
    def _v_ntrials(cls, value: object) -> int:
        return _s_int(value, "num_trials_tested", minimum=1, maximum=100_000)

    @field_validator("trial_sharpe_variance", "max_drawdown_observed", mode="before")
    @classmethod
    def _v_nn(cls, value: object, info: Any) -> Decimal | None:
        if str(info.field_name) == "max_drawdown_observed":
            return _s_opt_non_neg_dec(value, "max_drawdown_observed")
        return _s_non_neg_dec(value, "trial_sharpe_variance")

    @field_validator(
        "holdout_net_return", "holdout_sharpe", "average_trial_correlation", mode="before"
    )
    @classmethod
    def _v_optsigned(cls, value: object, info: Any) -> Decimal | None:
        val = _s_opt_signed_dec(value, str(info.field_name))
        if (
            str(info.field_name) == "average_trial_correlation"
            and val is not None
            and (val < Decimal("-1") or val > _ONE)
        ):
            raise StrategyValidationError("average_trial_correlation must lie in [-1, 1].")
        return val

    @field_validator("extra_hypothesis_p_values", mode="before")
    @classmethod
    def _v_pvs(cls, value: object) -> tuple[tuple[str, Decimal], ...]:
        raw = _s_seq(value, "extra_hypothesis_p_values", max_items=10_000)
        out: list[tuple[str, Decimal]] = []
        seen: set[str] = set()
        for idx, pair in enumerate(raw):
            if isinstance(pair, (str, bytes, Mapping)) or not isinstance(pair, Sequence):
                raise StrategyValidationError(
                    f"extra_hypothesis_p_values[{idx}] must be (id, p_value)."
                )
            if len(pair) != 2:
                raise StrategyValidationError("Hypothesis p-value pair must have 2 elements.")
            hid = _s_text(pair[0], f"extra_hypothesis_p_values[{idx}].id", max_len=128)
            if hid in ("vs_B1_UNCONDITIONAL_RULE", "vs_B2_REGIME_HYSTERESIS_RULE"):
                raise StrategyValidationError(
                    f"extra_hypothesis_p_values cannot use reserved benchmark ID '{hid}'."
                )
            if hid in seen:
                raise StrategyValidationError(f"Duplicate hypothesis_id '{hid}'.")
            seen.add(hid)
            pv = _s_non_neg_dec(pair[1], f"extra_hypothesis_p_values[{idx}].p")
            if pv > _ONE:
                raise StrategyValidationError(f"Hypothesis '{hid}' p-value exceeds 1: {pv}.")
            out.append((hid, pv))
        return tuple(out)

    @field_serializer("benchmark_daily_returns")
    def _ser_bench_rets(
        self,
        value: Mapping[StrategyBenchmarkRole, tuple[tuple[date, Decimal], ...]],
        info: SerializationInfo,
    ) -> dict[Any, Any]:
        if info.mode == "json":
            return {
                k.value: [[d.isoformat(), str(r)] for d, r in pairs] for k, pairs in value.items()
            }
        return {k: list(pairs) for k, pairs in value.items()}

    @field_serializer("fold_oos_returns")
    def _ser_fold_rets(
        self,
        value: Mapping[str, Decimal],
        info: SerializationInfo,
    ) -> dict[str, Any]:
        return {k: (str(v) if info.mode == "json" else v) for k, v in value.items()}

    @field_serializer("regime_oos_returns")
    def _ser_reg_rets(
        self,
        value: Mapping[CanonicalRegimeLabel, tuple[Decimal, ...]],
        info: SerializationInfo,
    ) -> dict[Any, Any]:
        if info.mode == "json":
            return {k.value: [str(r) for r in rets] for k, rets in value.items()}
        return {k: list(rets) for k, rets in value.items()}

    @field_serializer("regime_reports")
    def _ser_req_rreps(
        self,
        value: Mapping[CanonicalRegimeLabel, PerformanceAnalyticsReport],
        info: SerializationInfo,
    ) -> dict[Any, Any]:
        mode = "json" if info.mode == "json" else "python"
        return {
            (k.value if info.mode == "json" else k): v.model_dump(mode=mode)
            for k, v in value.items()
        }

    @model_validator(mode="after")
    def _v_req_freeze(self) -> StrategyValidationRequest:
        object.__setattr__(
            self, "benchmark_daily_returns", MappingProxyType(dict(self.benchmark_daily_returns))
        )
        object.__setattr__(self, "fold_oos_returns", MappingProxyType(dict(self.fold_oos_returns)))
        object.__setattr__(
            self, "regime_oos_returns", MappingProxyType(dict(self.regime_oos_returns))
        )
        object.__setattr__(self, "regime_reports", MappingProxyType(dict(self.regime_reports)))
        return self


class StrategyValidationReport(BaseModel):
    """Complete, tamper-resistant Phase 12.7 strategy validation report (research-only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    validation_id: str
    strategy_family: StrategyFamily
    operating_mode: OperatingMode
    as_of_utc: datetime
    validation_config_checksum_sha256: str
    verdict: StrategyValidationVerdict
    empirical_status: EmpiricalValidationStatus
    dimension_assessments: Mapping[ValidationDimension, ValidationDimensionRecord] = Field(
        default_factory=_empty_dim_map
    )
    missing_evidence_items: tuple[str, ...] = ()
    data_availability: RepositoryDataAvailabilityReport
    leakage_report: LeakageDiagnosticReport | None = None
    leakage_detected: bool
    deflated_sharpe_result: DeflatedSharpeResult | None = None
    deflated_sharpe_probability: Decimal | None = None
    multiple_testing_summary: MultipleTestingSummary | None = None
    by_fdr_q_values: Mapping[str, Decimal] = Field(default_factory=_empty_fdr_q_map)
    benchmark_differentials: Mapping[StrategyBenchmarkRole, BenchmarkDifferentialResult] = Field(
        default_factory=_empty_bench_diff_map
    )
    spread_stress_results: tuple[SpreadStressScenarioRecord, ...] = ()
    friction_sweep_result: FrictionSweepComparisonResult | None = None
    var_backtest_result: VaRBacktestResult | None = None
    es_calibration_result: ESCalibrationResult | None = None
    regime_oos_reports: Mapping[CanonicalRegimeLabel, PerformanceAnalyticsReport] = Field(
        default_factory=_empty_regime_report_map
    )
    robustness_summary: RobustnessSweepSummary | None = None
    fold_positive_fraction: Decimal | None = None
    max_drawdown_observed: Decimal | None = None
    holdout_touched: bool
    holdout_evaluation_count: int
    holdout_degradation_detected: bool
    data_origins: tuple[DataOrigin, ...]
    epistemic_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    assumptions_and_limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    research_only: bool = True
    live_trading_authorized: bool = False
    report_checksum_sha256: str

    @field_validator("validation_id", mode="before")
    @classmethod
    def _v_vid(cls, value: object) -> str:
        return _s_text(value, "validation_id", max_len=128)

    @field_validator("strategy_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> StrategyFamily:
        return _s_enum(value, StrategyFamily, "strategy_family")

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("validation_config_checksum_sha256", "report_checksum_sha256", mode="before")
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _s_sha256(value, str(info.field_name))

    @field_validator("verdict", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> StrategyValidationVerdict:
        return _s_enum(value, StrategyValidationVerdict, "verdict")

    @field_validator("empirical_status", mode="before")
    @classmethod
    def _v_emp(cls, value: object) -> EmpiricalValidationStatus:
        return _s_enum(value, EmpiricalValidationStatus, "empirical_status")

    @field_validator("dimension_assessments", mode="before")
    @classmethod
    def _v_dims(cls, value: object) -> Mapping[ValidationDimension, ValidationDimensionRecord]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("dimension_assessments must be a mapping.")
        cleaned: dict[ValidationDimension, ValidationDimensionRecord] = {}
        for k, v in value.items():
            dim = _s_enum(k, ValidationDimension, "dimension_assessments.key")
            rec = (
                v
                if isinstance(v, ValidationDimensionRecord)
                else ValidationDimensionRecord.model_validate(v)
            )
            if rec.dimension != dim:
                raise StrategyValidationError(
                    f"dimension_assessments key '{dim.value}' mismatches '{rec.dimension.value}'."
                )
            cleaned[dim] = rec
        return MappingProxyType({d: cleaned[d] for d in sorted(cleaned, key=lambda x: x.value)})

    @field_validator("by_fdr_q_values", mode="before")
    @classmethod
    def _v_fdr_q(cls, value: object) -> Mapping[str, Decimal]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("by_fdr_q_values must be a mapping.")
        cleaned: dict[str, Decimal] = {}
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            hk = _s_text(k, "by_fdr_q_values.key", max_len=128)
            qv = _s_non_neg_dec(v, f"by_fdr_q_values['{hk}']")
            if qv > _ONE:
                raise StrategyValidationError(f"by_fdr_q_values['{hk}'] exceeds 1: {qv}.")
            cleaned[hk] = qv
        return MappingProxyType(cleaned)

    @field_validator("benchmark_differentials", mode="before")
    @classmethod
    def _v_bdiffs(
        cls, value: object
    ) -> Mapping[StrategyBenchmarkRole, BenchmarkDifferentialResult]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("benchmark_differentials must be a mapping.")
        cleaned: dict[StrategyBenchmarkRole, BenchmarkDifferentialResult] = {}
        for k, v in value.items():
            role = _s_enum(k, StrategyBenchmarkRole, "benchmark_differentials.key")
            item = (
                v
                if isinstance(v, BenchmarkDifferentialResult)
                else BenchmarkDifferentialResult.model_validate(v)
            )
            if item.benchmark_role != role:
                raise StrategyValidationError(
                    f"benchmark_differentials key '{role.value}' mismatches item."
                )
            cleaned[role] = item
        return MappingProxyType({r: cleaned[r] for r in sorted(cleaned, key=lambda x: x.value)})

    @field_validator("regime_oos_reports", mode="before")
    @classmethod
    def _v_rreps(cls, value: object) -> Mapping[CanonicalRegimeLabel, PerformanceAnalyticsReport]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("regime_oos_reports must be a mapping.")
        cleaned: dict[CanonicalRegimeLabel, PerformanceAnalyticsReport] = {}
        for k, v in value.items():
            lbl = _s_enum(k, CanonicalRegimeLabel, "regime_oos_reports.key")
            if not isinstance(v, PerformanceAnalyticsReport):
                raise StrategyValidationError(
                    "regime_oos_reports values must be PerformanceAnalyticsReport."
                )
            cleaned[lbl] = v
        return MappingProxyType({r: cleaned[r] for r in sorted(cleaned, key=lambda x: x.value)})

    @field_validator("deflated_sharpe_probability", "fold_positive_fraction", mode="before")
    @classmethod
    def _v_opt_prob(cls, value: object, info: Any) -> Decimal | None:
        return _s_opt_prob_dec(value, str(info.field_name))

    @field_validator("max_drawdown_observed", mode="before")
    @classmethod
    def _v_mdd(cls, value: object) -> Decimal | None:
        return _s_opt_non_neg_dec(value, "max_drawdown_observed")

    @field_validator("holdout_evaluation_count", mode="before")
    @classmethod
    def _v_hcnt(cls, value: object) -> int:
        return _s_int(value, "holdout_evaluation_count", minimum=0, maximum=100_000)

    @field_validator(
        "leakage_detected",
        "holdout_touched",
        "holdout_degradation_detected",
        "is_synthetic",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_dorig(cls, value: object) -> tuple[DataOrigin, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted({_s_enum(x, DataOrigin, "data_origins") for x in raw}, key=lambda d: d.value)
        )

    @field_validator("epistemic_origins", mode="before")
    @classmethod
    def _v_eorig(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "epistemic_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("epistemic_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "epistemic_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator(
        "missing_evidence_items",
        "assumptions_and_limitations",
        "warnings",
        mode="before",
    )
    @classmethod
    def _v_strs(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=128)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @field_serializer("dimension_assessments")
    def _ser_dims(
        self,
        value: Mapping[ValidationDimension, ValidationDimensionRecord],
        info: SerializationInfo,
    ) -> dict[str, Any]:
        mode = "json" if info.mode == "json" else "python"
        return {k.value: v.model_dump(mode=mode) for k, v in value.items()}

    @field_serializer("by_fdr_q_values")
    def _ser_fdr_q(self, value: Mapping[str, Decimal], info: SerializationInfo) -> dict[str, Any]:
        return {k: (str(v) if info.mode == "json" else v) for k, v in value.items()}

    @field_serializer("benchmark_differentials")
    def _ser_bdiffs(
        self,
        value: Mapping[StrategyBenchmarkRole, BenchmarkDifferentialResult],
        info: SerializationInfo,
    ) -> dict[str, Any]:
        mode = "json" if info.mode == "json" else "python"
        return {k.value: v.model_dump(mode=mode) for k, v in value.items()}

    @field_serializer("regime_oos_reports")
    def _ser_rreps(
        self,
        value: Mapping[CanonicalRegimeLabel, PerformanceAnalyticsReport],
        info: SerializationInfo,
    ) -> dict[str, Any]:
        mode = "json" if info.mode == "json" else "python"
        return {k.value: v.model_dump(mode=mode) for k, v in value.items()}

    @model_validator(mode="after")
    def _v_validation_report(self) -> StrategyValidationReport:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyValidationReport never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "StrategyValidationReport must keep research_only=True."
            )
        object.__setattr__(
            self, "dimension_assessments", MappingProxyType(dict(self.dimension_assessments))
        )
        object.__setattr__(self, "by_fdr_q_values", MappingProxyType(dict(self.by_fdr_q_values)))
        object.__setattr__(
            self,
            "benchmark_differentials",
            MappingProxyType(dict(self.benchmark_differentials)),
        )
        object.__setattr__(
            self, "regime_oos_reports", MappingProxyType(dict(self.regime_oos_reports))
        )

        missing_dims = set(ValidationDimension) - set(self.dimension_assessments.keys())
        if missing_dims:
            raise StrategyValidationError(
                f"StrategyValidationReport must assess all 7 ValidationDimensions; missing "
                f"{sorted(d.value for d in missing_dims)}."
            )
        has_synth_origin = (
            DataOrigin.SYNTHETIC in self.data_origins
            or EpistemicOriginTag.SYNTHETIC_TEST in self.epistemic_origins
        )
        if has_synth_origin and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "SYNTHETIC data or epistemic origin requires is_synthetic=True."
            )
        if self.is_synthetic:
            if self.verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED:
                raise StrategyDataProvenanceError(
                    "Synthetic evidence cannot claim EMPIRICALLY_VALIDATED."
                )
            if self.empirical_status != EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY:
                raise StrategyDataProvenanceError(
                    "Synthetic validation report must carry "
                    "EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY."
                )
        else:
            if self.verdict == StrategyValidationVerdict.SYNTHETIC_FIXTURE_ONLY:
                raise StrategyDataProvenanceError(
                    "Non-synthetic validation report cannot carry SYNTHETIC_FIXTURE_ONLY verdict."
                )
            if self.empirical_status == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY:
                raise StrategyDataProvenanceError(
                    "Non-synthetic validation report cannot carry SYNTHETIC_FIXTURE_ONLY status."
                )
        if (
            self.empirical_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            and not self.data_availability.is_empirical_ready
        ):
            raise StrategyDataProvenanceError(
                "HISTORICAL_MARKET_DATA_EVALUATED requires "
                "data_availability.is_empirical_ready=True."
            )
        if (
            self.leakage_report is not None
            and (not self.leakage_report.passed or self.leakage_report.critical_or_high_count > 0)
            and not self.leakage_detected
        ):
            raise StrategyValidationError(
                "leakage_detected must be True when leakage_report indicates leakage findings."
            )
        if self.holdout_evaluation_count > 1 and not self.leakage_detected:
            raise StrategyValidationError(
                "holdout_evaluation_count > 1 constitutes holdout leakage "
                "(leakage_detected=True required)."
            )
        if self.leakage_detected:
            if self.verdict != StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED:
                raise StrategyValidationError(
                    "leakage_detected=True requires verdict == FAIL_LEAKAGE_DETECTED."
                )
            if (
                self.dimension_assessments[ValidationDimension.SOFTWARE_IMPLEMENTATION].status
                == ValidationEvidenceStatus.VERIFIED_PASSED
            ):
                raise StrategyValidationError(
                    "leakage_detected=True cannot mark SOFTWARE_IMPLEMENTATION as VERIFIED_PASSED."
                )
            if (
                self.dimension_assessments[
                    ValidationDimension.OUT_OF_SAMPLE_PREDICTIVE_VALIDITY
                ].status
                != ValidationEvidenceStatus.FAILED_CRITERION
            ):
                raise StrategyValidationError(
                    "leakage_detected=True requires OUT_OF_SAMPLE_PREDICTIVE_VALIDITY == "
                    "FAILED_CRITERION."
                )
        if self.holdout_degradation_detected and not self.leakage_detected:
            if self.verdict not in (
                StrategyValidationVerdict.FAIL_HOLDOUT_DEGRADATION,
                StrategyValidationVerdict.FAIL_UNVALIDATED_ML_DEPENDENCY,
            ):
                raise StrategyValidationError(
                    "holdout_degradation_detected=True requires failure verdict."
                )
            if (
                self.dimension_assessments[
                    ValidationDimension.OUT_OF_SAMPLE_PREDICTIVE_VALIDITY
                ].status
                != ValidationEvidenceStatus.FAILED_CRITERION
            ):
                raise StrategyValidationError(
                    "holdout_degradation_detected=True requires "
                    "OUT_OF_SAMPLE_PREDICTIVE_VALIDITY == FAILED_CRITERION."
                )
        if (
            self.deflated_sharpe_result is not None
            and self.deflated_sharpe_result.deflated_sharpe_probability.value
            != self.deflated_sharpe_probability
        ):
            raise StrategyValidationError(
                "deflated_sharpe_probability mismatches deflated_sharpe_result."
            )
        if self.multiple_testing_summary is not None:
            expected_q = {
                r.hypothesis_id: r.adjusted_q_value for r in self.multiple_testing_summary.results
            }
            if dict(self.by_fdr_q_values) != expected_q:
                raise StrategyValidationError(
                    "by_fdr_q_values mismatches multiple_testing_summary.results."
                )
        if self.verdict == StrategyValidationVerdict.EMPIRICALLY_VALIDATED:
            if (
                self.is_synthetic
                or self.empirical_status
                != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
                or self.leakage_detected
                or self.holdout_degradation_detected
                or not self.data_availability.is_empirical_ready
            ):
                raise StrategyDataProvenanceError(
                    "EMPIRICALLY_VALIDATED verdict requires non-synthetic observed empirical "
                    "readiness, zero leakage, and zero holdout degradation."
                )
            if self.missing_evidence_items:
                raise StrategyValidationError(
                    "EMPIRICALLY_VALIDATED verdict cannot carry non-empty missing_evidence_items."
                )
            if (
                self.leakage_report is None
                or not self.leakage_report.passed
                or self.leakage_report.critical_or_high_count > 0
            ):
                raise StrategyValidationError(
                    "EMPIRICALLY_VALIDATED requires a passing non-None leakage_report."
                )
            if not self.holdout_touched or self.holdout_evaluation_count != 1:
                raise StrategyValidationError(
                    "EMPIRICALLY_VALIDATED requires holdout_touched=True and "
                    "holdout_evaluation_count == 1."
                )
            for req_dim in (
                ValidationDimension.HISTORICAL_EMPIRICAL_PERFORMANCE,
                ValidationDimension.OUT_OF_SAMPLE_PREDICTIVE_VALIDITY,
                ValidationDimension.STATISTICAL_RELIABILITY,
                ValidationDimension.OPERATIONAL_READINESS,
            ):
                if (
                    self.dimension_assessments[req_dim].status
                    != ValidationEvidenceStatus.VERIFIED_PASSED
                ):
                    raise StrategyValidationError(
                        f"EMPIRICALLY_VALIDATED requires {req_dim.value} == VERIFIED_PASSED."
                    )
            if (
                self.deflated_sharpe_probability is None
                or self.deflated_sharpe_probability < Decimal("0.95")
            ):
                raise StrategyValidationError(
                    "EMPIRICALLY_VALIDATED requires deflated_sharpe_probability >= 0.95."
                )
            if (
                "vs_B1_UNCONDITIONAL_RULE" not in self.by_fdr_q_values
                or "vs_B2_REGIME_HYSTERESIS_RULE" not in self.by_fdr_q_values
                or any(q > Decimal("0.05") for q in self.by_fdr_q_values.values())
            ):
                raise StrategyValidationError(
                    "EMPIRICALLY_VALIDATED requires BY FDR q <= 0.05 covering B1 and B2."
                )
            if self.var_backtest_result is None or self.es_calibration_result is None:
                raise StrategyValidationError(
                    "EMPIRICALLY_VALIDATED requires both var_backtest_result and "
                    "es_calibration_result."
                )
            if (
                self.friction_sweep_result is None
                or self.friction_sweep_result.fragile_to_execution_costs
            ):
                raise StrategyValidationError(
                    "EMPIRICALLY_VALIDATED requires non-fragile friction_sweep_result."
                )
            if self.fold_positive_fraction is None or self.fold_positive_fraction < Decimal("0.65"):
                raise StrategyValidationError(
                    "EMPIRICALLY_VALIDATED requires fold_positive_fraction >= 0.65."
                )
        if (
            self.verdict
            in (
                StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA,
                StrategyValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
            )
            and self.empirical_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            and not self.missing_evidence_items
        ):
            raise StrategyValidationError(
                "Inconclusive or synthetic validation verdict must report "
                "missing_evidence_items or non-evaluated empirical_status."
            )
        expected_chk = compute_strategy_validation_report_checksum(self)
        if self.report_checksum_sha256 != expected_chk:
            raise StrategyValidationError(
                "StrategyValidationReport report_checksum_sha256 does not match canonical payload."
            )
        return self


def compute_strategy_validation_report_checksum(report: StrategyValidationReport) -> str:
    """Compute canonical SHA-256 checksum over all non-checksum fields of a validation report."""
    payload = report.model_dump(mode="json")
    payload.pop("report_checksum_sha256", None)
    return compute_strategy_sha256(payload)


def _empty_stage_records_map() -> Mapping[PipelineStageName, StrategyPipelineStageRecord]:
    return MappingProxyType({})


class StrategyEngineConfig(BaseModel):
    """Composite immutable configuration for the unified Phase 12 strategy pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    operating_mode: OperatingMode
    freshness_config: StrategyFreshnessConfig
    generation_config: StrategyGenerationConfig
    evaluation_config: StrategyEvaluationConfig = Field(default_factory=StrategyEvaluationConfig)
    portfolio_config: PortfolioOverlayConfig = Field(default_factory=PortfolioOverlayConfig)
    ranking_config: StrategyRankingConfig = Field(default_factory=StrategyRankingConfig)
    explanation_config: StrategyExplanationConfig = Field(default_factory=StrategyExplanationConfig)
    validation_config: StrategyValidationConfig = Field(default_factory=StrategyValidationConfig)
    allow_partial_results: bool = True
    fail_on_ineligible_context: bool = False
    require_empirical_validation: bool = False

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator(
        "allow_partial_results",
        "fail_on_ineligible_context",
        "require_empirical_validation",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_engine_cfg(self) -> StrategyEngineConfig:
        if (
            self.operating_mode == OperatingMode.LIVE_ANALYTICAL
            and not self.ranking_config.require_non_synthetic_in_live
        ):
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL mode forbids disabling "
                "ranking_config.require_non_synthetic_in_live."
            )
        return self


class StrategyPipelineStageRecord(BaseModel):
    """Explicit execution status and provenance record for a single pipeline stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: PipelineStageName
    status: PipelineStageStatus
    artifact_id: str | None = None
    artifact_checksum_sha256: str | None = None
    summary: str
    warnings: tuple[str, ...] = ()

    @field_validator("stage", mode="before")
    @classmethod
    def _v_stage(cls, value: object) -> PipelineStageName:
        return _s_enum(value, PipelineStageName, "stage")

    @field_validator("status", mode="before")
    @classmethod
    def _v_status(cls, value: object) -> PipelineStageStatus:
        return _s_enum(value, PipelineStageStatus, "status")

    @field_validator("artifact_id", mode="before")
    @classmethod
    def _v_aid(cls, value: object) -> str | None:
        return _s_opt_text(value, "artifact_id", max_len=256)

    @field_validator("artifact_checksum_sha256", mode="before")
    @classmethod
    def _v_achk(cls, value: object) -> str | None:
        if value is None:
            return None
        return _s_sha256(value, "artifact_checksum_sha256")

    @field_validator("summary", mode="before")
    @classmethod
    def _v_summary(cls, value: object) -> str:
        return _s_text(value, "summary", max_len=512)

    @field_validator("warnings", mode="before")
    @classmethod
    def _v_warnings(cls, value: object) -> tuple[str, ...]:
        raw = _s_seq(value, "warnings", max_items=64)
        return tuple(_s_text(x, "warnings", max_len=512) for x in raw)


class StrategyPipelineRequest(BaseModel):
    """Typed, immutable request contract for unified Phase 12 pipeline execution."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    request_id: str | None = None
    as_of_utc: datetime
    risk_free_rate: Decimal
    engine_config: StrategyEngineConfig
    fee_registry: VersionedFeeScheduleRegistry
    margin_registry: VersionedMarginScheduleRegistry
    underlying_quote: UnderlyingQuote | HistoricalUnderlyingObservation
    option_chain: OptionChainSnapshot | HistoricalOptionChainSnapshot | None = None
    underlying_asset: UnderlyingAsset | None = None
    market_data_origin: DataOrigin | None = None
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None = None
    option_contracts: Mapping[str, OptionContract] | None = None
    historical_contracts: Mapping[str, HistoricalOptionContract] | None = None
    settlement_types_by_contract: Mapping[str, SettlementType] | None = None
    regime_result: RegimeInferenceResult | None = None
    forecast_outputs: Sequence[CalibratedForecastOutput] | None = None
    model_versions: Mapping[str, ModelVersionRecord] | None = None
    validation_reports: Mapping[str, ComprehensiveWalkForwardReport] | None = None
    monitoring_reports: Mapping[str, MonitoringReport] | None = None
    instrument_registry: InstrumentRegistry | None = None
    calendar: HistoricalExchangeCalendar | None = None
    context_id: str | None = None
    portfolio: Portfolio | None = None
    portfolio_market_snapshot: PortfolioMarketSnapshot | None = None
    aligned_returns: AlignedFactorReturns | None = None
    covariance_spec: CovarianceMatrixSpec | None = None
    historical_var_config: PortfolioHistoricalVarConfig | None = None
    parametric_var_config: PortfolioParametricVarConfig | None = None
    monte_carlo_config: PortfolioMonteCarloConfig | None = None
    stress_scenarios: StressScenarioSet | Sequence[PortfolioStressScenario] | None = None
    portfolio_margin_schedule: MarginScheduleConfig | VersionedMarginScheduleRegistry | None = None
    contract_tenor_buckets: Mapping[str, str] | None = None
    candidate_assets: Mapping[str, UnderlyingAsset] | None = None
    validation_request: StrategyValidationRequest | None = None
    historical_repository: HistoricalRepository | None = None
    raw_risk_series: AlignedRiskSeries | None = None
    causal_view: CausalDataView | None = None

    @field_validator("request_id", "context_id", mode="before")
    @classmethod
    def _v_opt_ids(cls, value: object, info: Any) -> str | None:
        return _s_opt_text(value, str(info.field_name), max_len=128)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_as_of(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _v_rfr(cls, value: object) -> Decimal:
        return _s_dec(value, "risk_free_rate")

    @field_validator("market_data_origin", mode="before")
    @classmethod
    def _v_md_orig(cls, value: object) -> DataOrigin | None:
        if value is None:
            return None
        return _s_enum(value, DataOrigin, "market_data_origin")

    @field_validator("underlying_quote", mode="before")
    @classmethod
    def _v_uquote(cls, value: object) -> UnderlyingQuote | HistoricalUnderlyingObservation:
        if not isinstance(value, (UnderlyingQuote, HistoricalUnderlyingObservation)):
            raise StrategyValidationError(
                "underlying_quote must be UnderlyingQuote or HistoricalUnderlyingObservation."
            )
        return value

    @field_validator("option_chain", mode="before")
    @classmethod
    def _v_ochain(cls, value: object) -> OptionChainSnapshot | HistoricalOptionChainSnapshot | None:
        if value is None:
            return None
        if not isinstance(value, (OptionChainSnapshot, HistoricalOptionChainSnapshot)):
            raise StrategyValidationError(
                "option_chain must be OptionChainSnapshot, HistoricalOptionChainSnapshot, or None."
            )
        return value

    @field_validator("historical_bars", mode="before")
    @classmethod
    def _v_hbars(
        cls, value: object
    ) -> HistoricalOHLCVSeries | tuple[HistoricalPriceBar, ...] | None:
        if value is None:
            return None
        if isinstance(value, HistoricalOHLCVSeries):
            return value
        raw = _s_seq(value, "historical_bars", max_items=50_000)
        bars: list[HistoricalPriceBar] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, HistoricalPriceBar):
                raise StrategyValidationError(f"historical_bars[{idx}] must be HistoricalPriceBar.")
            bars.append(item)
        return tuple(bars)

    @field_validator("forecast_outputs", mode="before")
    @classmethod
    def _v_fcs(cls, value: object) -> tuple[CalibratedForecastOutput, ...] | None:
        if value is None:
            return None
        raw = _s_seq(value, "forecast_outputs", max_items=32)
        out: list[CalibratedForecastOutput] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, CalibratedForecastOutput):
                raise StrategyValidationError(
                    f"forecast_outputs[{idx}] must be CalibratedForecastOutput."
                )
            out.append(item)
        return tuple(out)

    @field_validator("stress_scenarios", mode="before")
    @classmethod
    def _v_stress(
        cls, value: object
    ) -> StressScenarioSet | tuple[PortfolioStressScenario, ...] | None:
        if value is None or isinstance(value, StressScenarioSet):
            return value
        raw = _s_seq(value, "stress_scenarios", max_items=256)
        out: list[PortfolioStressScenario] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, PortfolioStressScenario):
                raise StrategyValidationError(
                    f"stress_scenarios[{idx}] must be PortfolioStressScenario."
                )
            out.append(item)
        return tuple(out)

    @field_validator("fee_registry", mode="before")
    @classmethod
    def _v_freg(cls, value: object) -> VersionedFeeScheduleRegistry:
        if not isinstance(value, VersionedFeeScheduleRegistry):
            raise StrategyValidationError("fee_registry must be VersionedFeeScheduleRegistry.")
        return value

    @field_validator("margin_registry", mode="before")
    @classmethod
    def _v_mreg(cls, value: object) -> VersionedMarginScheduleRegistry:
        if not isinstance(value, VersionedMarginScheduleRegistry):
            raise StrategyValidationError(
                "margin_registry must be VersionedMarginScheduleRegistry."
            )
        return value

    @field_validator("historical_repository", mode="before")
    @classmethod
    def _v_hrepo(cls, value: object) -> HistoricalRepository | None:
        if value is not None and not isinstance(value, HistoricalRepository):
            raise StrategyValidationError(
                "historical_repository must implement HistoricalRepository protocol."
            )
        return value

    @field_validator("causal_view", mode="before")
    @classmethod
    def _v_cview(cls, value: object) -> CausalDataView | None:
        if value is not None and not isinstance(value, CausalDataView):
            raise StrategyValidationError("causal_view must be CausalDataView or None.")
        return value

    @field_validator("underlying_asset", mode="before")
    @classmethod
    def _v_uasset(cls, value: object) -> UnderlyingAsset | None:
        if value is not None and not isinstance(value, UnderlyingAsset):
            raise StrategyValidationError("underlying_asset must be UnderlyingAsset or None.")
        return value

    @field_validator("regime_result", mode="before")
    @classmethod
    def _v_reg_res(cls, value: object) -> RegimeInferenceResult | None:
        if value is not None and not isinstance(value, RegimeInferenceResult):
            raise StrategyValidationError("regime_result must be RegimeInferenceResult or None.")
        return value

    @field_validator("instrument_registry", mode="before")
    @classmethod
    def _v_inst_reg(cls, value: object) -> InstrumentRegistry | None:
        if value is not None and not isinstance(value, InstrumentRegistry):
            raise StrategyValidationError("instrument_registry must be InstrumentRegistry or None.")
        return value

    @field_validator("calendar", mode="before")
    @classmethod
    def _v_cal(cls, value: object) -> HistoricalExchangeCalendar | None:
        if value is not None and not isinstance(value, HistoricalExchangeCalendar):
            raise StrategyValidationError("calendar must be HistoricalExchangeCalendar or None.")
        return value

    @field_validator("portfolio", mode="before")
    @classmethod
    def _v_pf(cls, value: object) -> Portfolio | None:
        if value is not None and not isinstance(value, Portfolio):
            raise StrategyValidationError("portfolio must be Portfolio or None.")
        return value

    @field_validator("portfolio_market_snapshot", mode="before")
    @classmethod
    def _v_pms(cls, value: object) -> PortfolioMarketSnapshot | None:
        if value is not None and not isinstance(value, PortfolioMarketSnapshot):
            raise StrategyValidationError(
                "portfolio_market_snapshot must be PortfolioMarketSnapshot or None."
            )
        return value

    @field_validator("aligned_returns", mode="before")
    @classmethod
    def _v_aret(cls, value: object) -> AlignedFactorReturns | None:
        if value is not None and not isinstance(value, AlignedFactorReturns):
            raise StrategyValidationError("aligned_returns must be AlignedFactorReturns or None.")
        return value

    @field_validator("covariance_spec", mode="before")
    @classmethod
    def _v_cov(cls, value: object) -> CovarianceMatrixSpec | None:
        if value is not None and not isinstance(value, CovarianceMatrixSpec):
            raise StrategyValidationError("covariance_spec must be CovarianceMatrixSpec or None.")
        return value

    @field_validator("historical_var_config", mode="before")
    @classmethod
    def _v_hvar(cls, value: object) -> PortfolioHistoricalVarConfig | None:
        if value is not None and not isinstance(value, PortfolioHistoricalVarConfig):
            raise StrategyValidationError(
                "historical_var_config must be PortfolioHistoricalVarConfig or None."
            )
        return value

    @field_validator("parametric_var_config", mode="before")
    @classmethod
    def _v_pvar(cls, value: object) -> PortfolioParametricVarConfig | None:
        if value is not None and not isinstance(value, PortfolioParametricVarConfig):
            raise StrategyValidationError(
                "parametric_var_config must be PortfolioParametricVarConfig or None."
            )
        return value

    @field_validator("monte_carlo_config", mode="before")
    @classmethod
    def _v_mc_cfg(cls, value: object) -> PortfolioMonteCarloConfig | None:
        if value is not None and not isinstance(value, PortfolioMonteCarloConfig):
            raise StrategyValidationError(
                "monte_carlo_config must be PortfolioMonteCarloConfig or None."
            )
        return value

    @field_validator("portfolio_margin_schedule", mode="before")
    @classmethod
    def _v_p_msched(
        cls, value: object
    ) -> MarginScheduleConfig | VersionedMarginScheduleRegistry | None:
        if value is not None and not isinstance(
            value, (MarginScheduleConfig, VersionedMarginScheduleRegistry)
        ):
            raise StrategyValidationError(
                "portfolio_margin_schedule must be MarginScheduleConfig, "
                "VersionedMarginScheduleRegistry, or None."
            )
        return value

    @field_validator("raw_risk_series", mode="before")
    @classmethod
    def _v_raw_risk(cls, value: object) -> AlignedRiskSeries | None:
        if value is not None and not isinstance(value, AlignedRiskSeries):
            raise StrategyValidationError("raw_risk_series must be AlignedRiskSeries or None.")
        return value

    @field_validator(
        "option_contracts",
        "historical_contracts",
        "settlement_types_by_contract",
        "model_versions",
        "validation_reports",
        "monitoring_reports",
        "contract_tenor_buckets",
        "candidate_assets",
        mode="before",
    )
    @classmethod
    def _v_opt_maps(cls, value: object, info: Any) -> Mapping[str, Any] | None:
        if value is None:
            return None
        fname = str(info.field_name)
        if not isinstance(value, Mapping):
            raise StrategyValidationError(f"{fname} must be a mapping or None.")
        type_map: dict[str, type[Any]] = {
            "option_contracts": OptionContract,
            "historical_contracts": HistoricalOptionContract,
            "settlement_types_by_contract": SettlementType,
            "model_versions": ModelVersionRecord,
            "validation_reports": ComprehensiveWalkForwardReport,
            "monitoring_reports": MonitoringReport,
            "contract_tenor_buckets": str,
            "candidate_assets": UnderlyingAsset,
        }
        expected_t = type_map[fname]
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            ck = _s_text(k, f"{fname}.key", max_len=256)
            if fname == "settlement_types_by_contract":
                cleaned[ck] = _s_enum(v, SettlementType, f"{fname}[{ck}]")
            elif fname == "contract_tenor_buckets":
                cleaned[ck] = _s_text(v, f"{fname}[{ck}]", max_len=64)
            elif not isinstance(v, expected_t):
                raise StrategyValidationError(
                    f"{fname}[{ck}] must be {expected_t.__name__}, got {type(v).__name__}."
                )
            else:
                cleaned[ck] = v
        return MappingProxyType(dict(sorted(cleaned.items())))

    @model_validator(mode="after")
    def _v_req_invariants(self) -> StrategyPipelineRequest:
        for attr in (
            "option_contracts",
            "historical_contracts",
            "settlement_types_by_contract",
            "model_versions",
            "validation_reports",
            "monitoring_reports",
            "contract_tenor_buckets",
            "candidate_assets",
        ):
            val = getattr(self, attr)
            if val is not None:
                object.__setattr__(self, attr, MappingProxyType(dict(val)))
        if self.portfolio is not None and self.portfolio_market_snapshot is None:
            raise StrategyPortfolioError(
                "portfolio_market_snapshot is required when portfolio is supplied."
            )
        if self.portfolio is None and self.portfolio_market_snapshot is not None:
            raise StrategyPortfolioError(
                "portfolio_market_snapshot cannot be supplied when portfolio is None."
            )
        if self.portfolio is not None and self.portfolio.as_of > self.as_of_utc:
            raise StrategyContextError("portfolio.as_of cannot exceed pipeline request as_of_utc.")
        if (
            self.portfolio_market_snapshot is not None
            and self.portfolio_market_snapshot.valuation_timestamp > self.as_of_utc
        ):
            raise StrategyContextError(
                "portfolio_market_snapshot.valuation_timestamp cannot exceed "
                "pipeline request as_of_utc."
            )
        if (
            self.aligned_returns is not None
            and self.aligned_returns.period_end_timestamps[-1] > self.as_of_utc
        ):
            raise StrategyContextError(
                "aligned_returns.period_end_timestamps[-1] cannot exceed "
                "pipeline request as_of_utc."
            )
        if self.validation_request is not None:
            if self.validation_request.operating_mode != self.engine_config.operating_mode:
                raise StrategyDataProvenanceError(
                    "validation_request.operating_mode mismatches engine_config.operating_mode."
                )
            if self.validation_request.as_of_utc > self.as_of_utc:
                raise StrategyContextError(
                    "validation_request.as_of_utc cannot exceed pipeline request as_of_utc."
                )
            if self.validation_request.validation_config != self.engine_config.validation_config:
                raise StrategyValidationError(
                    "validation_request.validation_config mismatches "
                    "engine_config.validation_config."
                )
            if (
                self.validation_request.strategy_family
                not in self.engine_config.generation_config.allowed_families
            ):
                raise StrategyValidationError(
                    f"validation_request.strategy_family "
                    f"'{self.validation_request.strategy_family.value}' is not in "
                    "engine_config.generation_config.allowed_families."
                )
        return self


class StrategyPipelineResult(BaseModel):
    """Immutable, auditable, research-only output of the unified Phase 12 pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pipeline_id: str
    request_id: str | None = None
    schema_version: str = STRATEGY_SCHEMA_VERSION
    as_of_utc: datetime
    operating_mode: OperatingMode
    outcome_status: PipelineOutcomeStatus
    is_partial: bool
    market_context: MarketContextSnapshot
    chain_universe_checksum_sha256: str | None = None
    generation_id: str | None = None
    generation_result_checksum_sha256: str | None = None
    evaluation_batch_id: str | None = None
    evaluation_batch_checksum_sha256: str | None = None
    portfolio_batch_id: str | None = None
    portfolio_batch_checksum_sha256: str | None = None
    portfolio_assessed: bool = False
    ranking_id: str | None = None
    ranking_result_checksum_sha256: str | None = None
    calibration_availability: CalibrationAvailabilityStatus | None = None
    is_empirically_calibrated_ranking: bool = False
    is_provisional_ranking: bool = True
    recommendations: tuple[RankedStrategyEntry, ...] = ()
    alternatives: tuple[RankedStrategyEntry, ...] = ()
    rejections: tuple[StrategyRejectionRecord, ...] = ()
    explanation_report: StrategyExplanationReport | None = None
    data_availability: RepositoryDataAvailabilityReport | None = None
    validation_report: StrategyValidationReport | None = None
    stage_records: Mapping[PipelineStageName, StrategyPipelineStageRecord] = Field(
        default_factory=_empty_stage_records_map
    )
    data_origins: tuple[EpistemicOriginTag, ...]
    is_synthetic: bool
    empirical_validation_status: EmpiricalValidationStatus
    is_empirically_validated: bool = False
    assumptions_and_disclosures: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    research_only: bool = True
    live_trading_authorized: bool = False
    pipeline_checksum_sha256: str

    @field_validator(
        "pipeline_id",
        "schema_version",
        mode="before",
    )
    @classmethod
    def _v_req_txts(cls, value: object, info: Any) -> str:
        return _s_text(value, str(info.field_name), max_len=256)

    @field_validator(
        "request_id",
        "generation_id",
        "evaluation_batch_id",
        "portfolio_batch_id",
        "ranking_id",
        mode="before",
    )
    @classmethod
    def _v_opt_txts(cls, value: object, info: Any) -> str | None:
        return _s_opt_text(value, str(info.field_name), max_len=256)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object) -> datetime:
        return _s_utc(value, "as_of_utc")

    @field_validator("operating_mode", mode="before")
    @classmethod
    def _v_mode(cls, value: object) -> OperatingMode:
        return _s_enum(value, OperatingMode, "operating_mode")

    @field_validator("outcome_status", mode="before")
    @classmethod
    def _v_out_stat(cls, value: object) -> PipelineOutcomeStatus:
        return _s_enum(value, PipelineOutcomeStatus, "outcome_status")

    @field_validator("empirical_validation_status", mode="before")
    @classmethod
    def _v_emp_stat(cls, value: object) -> EmpiricalValidationStatus:
        return _s_enum(value, EmpiricalValidationStatus, "empirical_validation_status")

    @field_validator("calibration_availability", mode="before")
    @classmethod
    def _v_cal_av(cls, value: object) -> CalibrationAvailabilityStatus | None:
        if value is None:
            return None
        return _s_enum(value, CalibrationAvailabilityStatus, "calibration_availability")

    @field_validator(
        "chain_universe_checksum_sha256",
        "generation_result_checksum_sha256",
        "evaluation_batch_checksum_sha256",
        "portfolio_batch_checksum_sha256",
        "ranking_result_checksum_sha256",
        mode="before",
    )
    @classmethod
    def _v_opt_shas(cls, value: object, info: Any) -> str | None:
        if value is None:
            return None
        return _s_sha256(value, str(info.field_name))

    @field_validator("pipeline_checksum_sha256", mode="before")
    @classmethod
    def _v_pchk(cls, value: object) -> str:
        return _s_sha256(value, "pipeline_checksum_sha256")

    @field_validator(
        "is_partial",
        "portfolio_assessed",
        "is_empirically_calibrated_ranking",
        "is_provisional_ranking",
        "is_synthetic",
        "is_empirically_validated",
        "research_only",
        "live_trading_authorized",
        mode="before",
    )
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _s_bool(value, str(info.field_name))

    @field_validator("recommendations", "alternatives", mode="before")
    @classmethod
    def _v_entries(cls, value: object, info: Any) -> tuple[RankedStrategyEntry, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=10_000)
        out: list[RankedStrategyEntry] = []
        for idx, item in enumerate(raw):
            if isinstance(item, RankedStrategyEntry):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(RankedStrategyEntry.model_validate(item))
            else:
                raise StrategyValidationError(
                    f"{info.field_name}[{idx}] must be RankedStrategyEntry."
                )
        return tuple(out)

    @field_validator("rejections", mode="before")
    @classmethod
    def _v_rejs(cls, value: object) -> tuple[StrategyRejectionRecord, ...]:
        raw = _s_seq(value, "rejections", max_items=50_000)
        out: list[StrategyRejectionRecord] = []
        for idx, item in enumerate(raw):
            if isinstance(item, StrategyRejectionRecord):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(StrategyRejectionRecord.model_validate(item))
            else:
                raise StrategyValidationError(f"rejections[{idx}] must be StrategyRejectionRecord.")
        return tuple(out)

    @field_validator("stage_records", mode="before")
    @classmethod
    def _v_stages(cls, value: object) -> Mapping[PipelineStageName, StrategyPipelineStageRecord]:
        if not isinstance(value, Mapping):
            raise StrategyValidationError("stage_records must be a mapping.")
        cleaned: dict[PipelineStageName, StrategyPipelineStageRecord] = {}
        for k, v in value.items():
            st = _s_enum(k, PipelineStageName, "stage_records.key")
            rec = (
                v
                if isinstance(v, StrategyPipelineStageRecord)
                else StrategyPipelineStageRecord.model_validate(v)
            )
            if rec.stage != st:
                raise StrategyValidationError(
                    f"stage_records key '{st.value}' mismatches '{rec.stage.value}'."
                )
            cleaned[st] = rec
        return MappingProxyType({st: cleaned[st] for st in PipelineStageName if st in cleaned})

    @field_validator("data_origins", mode="before")
    @classmethod
    def _v_origins(cls, value: object) -> tuple[EpistemicOriginTag, ...]:
        raw = _s_seq(value, "data_origins", max_items=16)
        if not raw:
            raise StrategyDataProvenanceError("data_origins cannot be empty.")
        return tuple(
            sorted(
                {_s_enum(x, EpistemicOriginTag, "data_origins") for x in raw},
                key=lambda o: o.value,
            )
        )

    @field_validator("assumptions_and_disclosures", "warnings", mode="before")
    @classmethod
    def _v_strs(cls, value: object, info: Any) -> tuple[str, ...]:
        raw = _s_seq(value, str(info.field_name), max_items=128)
        return tuple(_s_text(x, str(info.field_name), max_len=512) for x in raw)

    @field_serializer("stage_records")
    def _ser_stages(
        self,
        value: Mapping[PipelineStageName, StrategyPipelineStageRecord],
        info: SerializationInfo,
    ) -> dict[Any, Any]:
        mode = "json" if info.mode == "json" else "python"
        return {
            (k.value if info.mode == "json" else k): v.model_dump(mode=mode)
            for k, v in value.items()
        }

    @model_validator(mode="after")
    def _v_pipeline_invariants(self) -> StrategyPipelineResult:
        if self.live_trading_authorized:
            raise StrategyDataProvenanceError(
                "StrategyPipelineResult never authorizes live trading."
            )
        if not self.research_only:
            raise StrategyDataProvenanceError(
                "StrategyPipelineResult must keep research_only=True."
            )
        object.__setattr__(
            self,
            "stage_records",
            MappingProxyType(
                {st: self.stage_records[st] for st in PipelineStageName if st in self.stage_records}
            ),
        )
        missing_stages = set(PipelineStageName) - set(self.stage_records.keys())
        if missing_stages:
            raise StrategyValidationError(
                f"StrategyPipelineResult missing stage_records for "
                f"{sorted(s.value for s in missing_stages)}."
            )

        if (
            self.market_context.as_of_utc != self.as_of_utc
            or self.market_context.operating_mode != self.operating_mode
        ):
            raise StrategyContextError(
                "StrategyPipelineResult as_of_utc/operating_mode mismatches market_context."
            )
        if self.chain_universe_checksum_sha256 != self.market_context.option_chain_digest_sha256:
            raise StrategyDataProvenanceError(
                "chain_universe_checksum_sha256 mismatches "
                "market_context.option_chain_digest_sha256."
            )

        result_origins = set(self.data_origins)
        if not set(self.market_context.provenance.data_origins).issubset(result_origins):
            raise StrategyDataProvenanceError(
                "market_context data_origins missing from pipeline data_origins."
            )

        has_synth = (
            EpistemicOriginTag.SYNTHETIC_TEST in result_origins
            or self.market_context.provenance.is_synthetic
            or (self.explanation_report is not None and self.explanation_report.is_synthetic)
            or (self.validation_report is not None and self.validation_report.is_synthetic)
        )
        seen_cids: set[str] = set()
        for idx, rec in enumerate(self.recommendations, start=1):
            if rec.recommendation_status != RecommendationStatus.RECOMMENDED_ANALYTICAL:
                raise StrategyRankingError(
                    "recommendations entries must carry RECOMMENDED_ANALYTICAL status."
                )
            if rec.selection_rank != idx:
                raise StrategyRankingError(
                    f"recommendations[{idx - 1}].selection_rank expected {idx}, "
                    f"got {rec.selection_rank}."
                )
            if rec.candidate.candidate_id in seen_cids:
                raise StrategyRankingError(
                    f"Duplicate candidate_id '{rec.candidate.candidate_id}' in pipeline result."
                )
            seen_cids.add(rec.candidate.candidate_id)
            if (
                rec.evaluation.as_of_utc != self.as_of_utc
                or rec.evaluation.market_context_id != self.market_context.context_id
                or rec.evaluation.market_context_checksum_sha256
                != self.market_context.context_checksum_sha256
            ):
                raise StrategyContextError(
                    f"Recommendation '{rec.candidate.candidate_id}' context mismatches pipeline."
                )
            if not set(rec.candidate.data_origins).issubset(result_origins) or not set(
                rec.evaluation.data_origins
            ).issubset(result_origins):
                raise StrategyDataProvenanceError(
                    f"Recommendation '{rec.candidate.candidate_id}' origins missing from pipeline."
                )
            if rec.portfolio_impact is not None:
                if rec.portfolio_impact.is_blocking:
                    raise StrategyPortfolioError(
                        f"Recommendation '{rec.candidate.candidate_id}' carries a blocking "
                        "portfolio_impact."
                    )
                if not set(rec.portfolio_impact.data_origins).issubset(result_origins):
                    raise StrategyDataProvenanceError(
                        f"Recommendation '{rec.candidate.candidate_id}' portfolio origins "
                        "missing from pipeline."
                    )
                if rec.portfolio_impact.is_synthetic:
                    has_synth = True
            if rec.candidate.is_synthetic or rec.evaluation.is_synthetic:
                has_synth = True

        for alt in self.alternatives:
            if alt.recommendation_status != RecommendationStatus.ALTERNATIVE_ELIGIBLE:
                raise StrategyRankingError(
                    "alternatives entries must carry ALTERNATIVE_ELIGIBLE status."
                )
            if alt.candidate.candidate_id in seen_cids:
                raise StrategyRankingError(
                    f"Duplicate candidate_id '{alt.candidate.candidate_id}' in pipeline result."
                )
            seen_cids.add(alt.candidate.candidate_id)
            if (
                alt.evaluation.as_of_utc != self.as_of_utc
                or alt.evaluation.market_context_id != self.market_context.context_id
                or alt.evaluation.market_context_checksum_sha256
                != self.market_context.context_checksum_sha256
            ):
                raise StrategyContextError(
                    f"Alternative '{alt.candidate.candidate_id}' context mismatches pipeline."
                )
            if not set(alt.candidate.data_origins).issubset(result_origins) or not set(
                alt.evaluation.data_origins
            ).issubset(result_origins):
                raise StrategyDataProvenanceError(
                    f"Alternative '{alt.candidate.candidate_id}' origins missing from pipeline."
                )
            if alt.portfolio_impact is not None:
                if not set(alt.portfolio_impact.data_origins).issubset(result_origins):
                    raise StrategyDataProvenanceError(
                        f"Alternative '{alt.candidate.candidate_id}' portfolio origins "
                        "missing from pipeline."
                    )
                if alt.portfolio_impact.is_synthetic:
                    has_synth = True
            if alt.candidate.is_synthetic or alt.evaluation.is_synthetic:
                has_synth = True

        if self.explanation_report is not None:
            expl = self.explanation_report
            if (
                expl.as_of_utc != self.as_of_utc
                or expl.operating_mode != self.operating_mode
                or expl.market_context_id != self.market_context.context_id
                or expl.market_context_checksum_sha256
                != self.market_context.context_checksum_sha256
            ):
                raise StrategyContextError(
                    "explanation_report context/timestamp/mode mismatches pipeline result."
                )
            if self.ranking_id is not None and (
                expl.ranking_id != self.ranking_id
                or expl.ranking_checksum_sha256 != self.ranking_result_checksum_sha256
            ):
                raise StrategyRankingError(
                    "explanation_report ranking_id/checksum mismatches pipeline result."
                )
            if not set(expl.data_origins).issubset(result_origins):
                raise StrategyDataProvenanceError(
                    "explanation_report data_origins missing from pipeline data_origins."
                )
            if self.calibration_availability is not None and (
                expl.calibration_availability != self.calibration_availability
                or expl.is_empirically_calibrated != self.is_empirically_calibrated_ranking
                or expl.is_provisional != self.is_provisional_ranking
            ):
                raise StrategyRankingError(
                    "explanation_report calibration flags mismatch pipeline result."
                )

        if self.validation_report is not None:
            val_rep = self.validation_report
            if val_rep.operating_mode != self.operating_mode:
                raise StrategyDataProvenanceError(
                    "validation_report.operating_mode mismatches pipeline operating_mode."
                )
            if val_rep.as_of_utc > self.as_of_utc:
                raise StrategyContextError(
                    "validation_report.as_of_utc cannot exceed pipeline as_of_utc."
                )
            if not set(val_rep.epistemic_origins).issubset(result_origins):
                raise StrategyDataProvenanceError(
                    "validation_report.epistemic_origins missing from pipeline data_origins."
                )
            if (
                self.data_availability is not None
                and val_rep.data_availability != self.data_availability
            ):
                raise StrategyDataProvenanceError(
                    "validation_report.data_availability mismatches pipeline data_availability."
                )

        # Stage record artifact cross-checks
        ctx_stage = self.stage_records[PipelineStageName.MARKET_CONTEXT]
        if (
            ctx_stage.artifact_id != self.market_context.context_id
            or ctx_stage.artifact_checksum_sha256 != self.market_context.context_checksum_sha256
        ):
            raise StrategyContextError(
                "MARKET_CONTEXT stage_record artifact identity mismatches market_context."
            )
        stage_pairs: tuple[tuple[PipelineStageName, str | None, str | None, str], ...] = (
            (
                PipelineStageName.CANDIDATE_GENERATION,
                self.generation_id,
                self.generation_result_checksum_sha256,
                "generation",
            ),
            (
                PipelineStageName.QUANTITATIVE_EVALUATION,
                self.evaluation_batch_id,
                self.evaluation_batch_checksum_sha256,
                "evaluation_batch",
            ),
            (
                PipelineStageName.PORTFOLIO_OVERLAY,
                self.portfolio_batch_id,
                self.portfolio_batch_checksum_sha256,
                "portfolio_batch",
            ),
            (
                PipelineStageName.RANKING_AND_SELECTION,
                self.ranking_id,
                self.ranking_result_checksum_sha256,
                "ranking",
            ),
            (
                PipelineStageName.EXPLANATION,
                self.explanation_report.report_id if self.explanation_report is not None else None,
                (
                    self.explanation_report.report_checksum_sha256
                    if self.explanation_report is not None
                    else None
                ),
                "explanation_report",
            ),
            (
                PipelineStageName.EMPIRICAL_VALIDATION,
                self.validation_report.validation_id
                if self.validation_report is not None
                else None,
                (
                    self.validation_report.report_checksum_sha256
                    if self.validation_report is not None
                    else None
                ),
                "validation_report",
            ),
        )
        for st_name, exp_id, exp_chk, label in stage_pairs:
            st_rec = self.stage_records[st_name]
            if exp_id is not None and (
                st_rec.artifact_id != exp_id or st_rec.artifact_checksum_sha256 != exp_chk
            ):
                raise StrategyValidationError(
                    f"{st_name.value} stage_record artifact identity mismatches {label}."
                )

        if self.portfolio_assessed and self.portfolio_batch_id is None:
            raise StrategyPortfolioError(
                "portfolio_assessed=True requires non-None portfolio_batch_id."
            )

        if has_synth and not self.is_synthetic:
            raise StrategyDataProvenanceError(
                "Synthetic upstream artifact requires StrategyPipelineResult.is_synthetic=True."
            )
        if self.operating_mode == OperatingMode.LIVE_ANALYTICAL and self.is_synthetic:
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL StrategyPipelineResult cannot contain synthetic data."
            )

        if self.is_empirically_calibrated_ranking and self.is_provisional_ranking:
            raise StrategyRankingError(
                "Pipeline result cannot mark ranking both calibrated and provisional."
            )
        if (
            self.calibration_availability == CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
            and (not self.is_empirically_calibrated_ranking or self.is_provisional_ranking)
        ):
            raise StrategyRankingError(
                "EMPIRICALLY_CALIBRATED calibration_availability mismatches ranking flags."
            )
        if (
            self.calibration_availability is not None
            and self.calibration_availability
            != CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
            and (self.is_empirically_calibrated_ranking or not self.is_provisional_ranking)
        ):
            raise StrategyRankingError(
                f"Non-calibrated availability '{self.calibration_availability.value}' "
                "requires is_empirically_calibrated_ranking=False and is_provisional_ranking=True."
            )

        if self.is_empirically_validated and (
            self.is_synthetic
            or self.validation_report is None
            or self.validation_report.verdict != StrategyValidationVerdict.EMPIRICALLY_VALIDATED
            or self.empirical_validation_status
            != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            or not self.recommendations
            or any(
                r.candidate.family != self.validation_report.strategy_family
                for r in self.recommendations
            )
        ):
            raise StrategyDataProvenanceError(
                "is_empirically_validated=True requires a non-synthetic "
                "EMPIRICALLY_VALIDATED StrategyValidationReport matching all recommendations."
            )
        if (
            not self.is_synthetic
            and self.validation_report is not None
            and self.empirical_validation_status != self.validation_report.empirical_status
        ):
            raise StrategyDataProvenanceError(
                "Pipeline empirical_validation_status mismatches "
                "validation_report.empirical_status."
            )
        if self.is_synthetic and (
            self.empirical_validation_status != EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        ):
            raise StrategyDataProvenanceError(
                "Synthetic StrategyPipelineResult must carry "
                "EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY."
            )
        if (
            self.validation_report is None
            and self.empirical_validation_status
            == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        ):
            raise StrategyDataProvenanceError(
                "Cannot claim HISTORICAL_MARKET_DATA_EVALUATED on StrategyPipelineResult "
                "without an executed StrategyValidationReport."
            )

        if self.outcome_status in (
            PipelineOutcomeStatus.BLOCKED_INVALID_CONTEXT,
            PipelineOutcomeStatus.NO_ELIGIBLE_CANDIDATES,
            PipelineOutcomeStatus.FAILED_UPSTREAM_UNAVAILABLE,
        ) and (self.recommendations or self.alternatives):
            raise StrategyValidationError(
                f"Outcome '{self.outcome_status.value}' cannot carry recommendations or "
                "alternatives."
            )
        if self.outcome_status == PipelineOutcomeStatus.BLOCKED_INVALID_CONTEXT and (
            self.stage_records[PipelineStageName.MARKET_CONTEXT].status
            != PipelineStageStatus.BLOCKED
        ):
            raise StrategyContextError(
                "BLOCKED_INVALID_CONTEXT outcome requires MARKET_CONTEXT stage status == BLOCKED."
            )
        if (
            self.outcome_status
            in (
                PipelineOutcomeStatus.RECOMMENDATIONS_PRODUCED,
                PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED,
            )
            and not self.recommendations
        ):
            raise StrategyValidationError(
                f"Outcome '{self.outcome_status.value}' requires >= 1 recommendation."
            )
        if (
            self.outcome_status == PipelineOutcomeStatus.RECOMMENDATIONS_PRODUCED
            and self.is_partial
        ):
            raise StrategyValidationError(
                "RECOMMENDATIONS_PRODUCED outcome cannot have is_partial=True."
            )
        if (
            self.outcome_status == PipelineOutcomeStatus.PARTIAL_RECOMMENDATIONS_PRODUCED
            and not self.is_partial
        ):
            raise StrategyValidationError(
                "PARTIAL_RECOMMENDATIONS_PRODUCED outcome requires is_partial=True."
            )

        expected_chk = compute_strategy_pipeline_result_checksum(self)
        if self.pipeline_checksum_sha256 != expected_chk:
            raise StrategyValidationError(
                "StrategyPipelineResult pipeline_checksum_sha256 mismatches canonical payload."
            )
        return self


def compute_strategy_pipeline_result_checksum(result: StrategyPipelineResult) -> str:
    """Compute canonical SHA-256 checksum over all non-checksum fields of a pipeline result."""
    payload = result.model_dump(mode="json")
    payload.pop("pipeline_checksum_sha256", None)
    return compute_strategy_sha256(payload)

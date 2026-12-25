"""Immutable Pydantic v2 domain contracts for Phase 12.2 Strategy Engine & Market Context."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum, StrEnum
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

from core.enums import DataQualityStatus, OptionType, TradingSessionStatus
from core.exceptions import DomainValidationError
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.models.volatility import VolatilitySkewResult, VolatilitySurface
from core.validators import (
    calculation_decimal_context,
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_optional_non_negative_decimal,
    validate_positive_decimal,
    validate_utc_timestamp,
)
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import HistoricalOptionQuote
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind
from market_data.policies import StalenessPolicy
from ml.calibration.models import CalibratedForecastOutput
from ml.forecasting.enums import ForecastStatus
from ml.monitoring.enums import MonitoringAlertSeverity
from ml.regimes.models import RegimeInferenceResult
from ml.registry.enums import ModelLifecycleState
from ml.targets.enums import TargetUnit
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from strategy.enums import (
    EpistemicOriginTag,
    MarketContextStatus,
    OperatingMode,
    RejectionReasonCode,
    StrategyFamily,
    TriggerComparisonOperator,
    WeightCalibrationStatus,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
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
    "ChainContractQuote",
    "ChainQuoteUniverse",
    "ForecastDistributionInput",
    "InvalidationTrigger",
    "MarketContextSnapshot",
    "ModelProvenanceSummary",
    "ProvenanceAttestation",
    "RankingWeightSpec",
    "RecommendationEligibilityResult",
    "StrategyFreshnessConfig",
    "StrategyRejectionRecord",
    "VolatilitySurfaceSummary",
    "canonical_strategy_json_dumps",
    "compute_strategy_sha256",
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

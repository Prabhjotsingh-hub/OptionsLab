"""Immutable Pydantic v2 domain models for Phase 10.8 purged walk-forward validation."""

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

from backtesting.analytics.models import (
    MetricValue,
)
from backtesting.validation._common import (
    MAX_HOLDING_AUDIT_RECORDS,
    MAX_LEAKAGE_FINDINGS,
    MAX_NESTED_OUTER_FOLDS,
    MAX_PARAMETER_CANDIDATES,
    MAX_VALIDATION_OBSERVATIONS,
    MAX_WALK_FORWARD_FOLDS,
    freeze_validation_metadata,
    validate_validation_bool,
    validate_validation_decimal,
    validate_validation_id,
    validate_validation_int,
    validate_validation_non_negative_decimal,
    validate_validation_optional_id,
    validate_validation_positive_decimal,
    validate_validation_utc,
)
from backtesting.validation.enums import (
    BootstrapMethod,
    EmbargoMode,
    ExclusionReason,
    FoldPartitionRole,
    HoldoutLifecycleState,
    LeakageSeverity,
    LeakageType,
    MultipleTestingDependenceMode,
    OverlapBoundaryMode,
    SelectionTieBreakPolicy,
    ValidationWarningCode,
    WalkForwardMode,
)
from backtesting.validation.exceptions import (
    PurgingEmbargoError,
    ValidationError,
    ValidationResourceLimitError,
)
from core.enums import DataQualityStatus

__all__ = [
    "BlockBootstrapInterval",
    "BlockBootstrapSummary",
    "DeflatedSharpeResult",
    "EmbargoConfig",
    "FDRHypothesisResult",
    "FoldBoundary",
    "FoldExclusionRecord",
    "FoldValidationSummary",
    "HoldoutAuditEntry",
    "HoldoutSpecification",
    "InformationInterval",
    "LeakageDiagnosticReport",
    "LeakageFinding",
    "LockedHoldoutReceipt",
    "MultipleTestingSummary",
    "NestedOuterFoldResult",
    "NestedWalkForwardResult",
    "ParameterCandidateSpec",
    "ParameterSelectionHistory",
    "PreprocessingFitRecord",
    "PurgedFold",
    "SelectionCriterionConfig",
    "SelectionTrialRecord",
    "TemporalObservation",
    "WalkForwardConfig",
    "WalkForwardSchedule",
    "WalkForwardValidationReport",
]

_ZERO = Decimal("0")


def _empty_meta() -> Mapping[str, str]:
    return MappingProxyType({})


def _validate_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = validate_validation_id(value, field_name).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise ValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise ValidationError(f"{field_name} must be a {enum_cls.__name__} or string.")


class InformationInterval(BaseModel):
    """Explicit causal knowledge span `[start_utc, end_utc]` for an observation or strategy leg."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_utc: datetime
    end_utc: datetime
    interval_label: str = "primary"

    @field_validator("start_utc", "end_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_validation_utc(value, str(info.field_name))

    @field_validator("interval_label", mode="before")
    @classmethod
    def _val_lbl(cls, value: object) -> str:
        return validate_validation_id(value, "interval_label")

    @model_validator(mode="after")
    def _validate_order(self) -> InformationInterval:
        if self.end_utc < self.start_utc:
            raise PurgingEmbargoError(
                f"InformationInterval end_utc ({self.end_utc.isoformat()}) precedes "
                f"start_utc ({self.start_utc.isoformat()})."
            )
        return self


class TemporalObservation(BaseModel):
    """Chronological observation with strict decision, execution & label availability semantics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    observation_timestamp_utc: datetime
    signal_timestamp_utc: datetime
    decision_timestamp_utc: datetime
    entry_timestamp_utc: datetime | None = None
    exit_timestamp_utc: datetime | None = None
    label_available_at_utc: datetime
    information_interval: InformationInterval
    leg_intervals: tuple[InformationInterval, ...] = ()
    underlying_id: str | None = None
    strategy_id: str | None = None
    periodic_return: Decimal | None = None
    net_pnl: Decimal | None = None
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    data_source: str = "historical_backtest"
    metadata: Mapping[str, str] = Field(default_factory=_empty_meta)

    @field_validator("sample_id", "data_source", mode="before")
    @classmethod
    def _val_req_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("underlying_id", "strategy_id", mode="before")
    @classmethod
    def _val_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_validation_optional_id(value, str(info.field_name))

    @field_validator(
        "observation_timestamp_utc",
        "signal_timestamp_utc",
        "decision_timestamp_utc",
        "label_available_at_utc",
        mode="before",
    )
    @classmethod
    def _val_req_ts(cls, value: object, info: Any) -> datetime:
        return validate_validation_utc(value, str(info.field_name))

    @field_validator("entry_timestamp_utc", "exit_timestamp_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_validation_utc(value, str(info.field_name))

    @field_validator("periodic_return", "net_pnl", mode="before")
    @classmethod
    def _val_opt_decs(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_validation_decimal(value, str(info.field_name))

    @field_validator("quality_status", mode="before")
    @classmethod
    def _val_qs(cls, value: object) -> DataQualityStatus:
        return _validate_enum(value, DataQualityStatus, "quality_status")

    @field_validator("leg_intervals", mode="before")
    @classmethod
    def _val_legs(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValidationError("leg_intervals must be a sequence of InformationInterval.")
        if len(value) > 64:
            raise ValidationResourceLimitError("leg_intervals count exceeds max (64).")
        return tuple(value)

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta(cls, value: object) -> Mapping[str, str]:
        return freeze_validation_metadata(value, "metadata")

    @field_serializer("metadata")
    def _ser_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_temporal_chain(self) -> TemporalObservation:
        if self.signal_timestamp_utc < self.observation_timestamp_utc:
            raise ValidationError(
                f"Sample '{self.sample_id}': signal_timestamp_utc precedes observation time."
            )
        if self.decision_timestamp_utc < self.signal_timestamp_utc:
            raise ValidationError(
                f"Sample '{self.sample_id}': decision_timestamp_utc precedes signal_timestamp_utc."
            )
        if (
            self.entry_timestamp_utc is not None
            and self.entry_timestamp_utc < self.decision_timestamp_utc
        ):
            raise ValidationError(
                f"Sample '{self.sample_id}': entry_timestamp_utc precedes decision_timestamp_utc."
            )
        if self.exit_timestamp_utc is not None:
            anchor = (
                self.entry_timestamp_utc
                if self.entry_timestamp_utc is not None
                else self.decision_timestamp_utc
            )
            if self.exit_timestamp_utc < anchor:
                raise ValidationError(
                    f"Sample '{self.sample_id}': exit_timestamp_utc precedes entry/decision time."
                )
            if self.label_available_at_utc < self.exit_timestamp_utc:
                raise ValidationError(
                    f"Sample '{self.sample_id}': label_available_at_utc precedes exit time."
                )
        if self.label_available_at_utc < self.decision_timestamp_utc:
            raise ValidationError(
                f"Sample '{self.sample_id}': label_available_at_utc precedes decision time."
            )
        if self.information_interval.start_utc > self.observation_timestamp_utc:
            raise PurgingEmbargoError(
                f"Sample '{self.sample_id}': information_interval.start_utc must be "
                "<= observation_timestamp_utc."
            )
        if self.information_interval.end_utc < self.label_available_at_utc:
            raise PurgingEmbargoError(
                f"Sample '{self.sample_id}': information_interval.end_utc cannot end "
                "before label_available_at_utc."
            )
        for idx, leg in enumerate(self.leg_intervals):
            if leg.start_utc < self.information_interval.start_utc:
                raise PurgingEmbargoError(
                    f"Sample '{self.sample_id}': leg_intervals[{idx}].start_utc precedes "
                    "envelope information_interval.start_utc."
                )
            if leg.end_utc > self.information_interval.end_utc:
                raise PurgingEmbargoError(
                    f"Sample '{self.sample_id}': leg_intervals[{idx}].end_utc exceeds "
                    "envelope information_interval.end_utc."
                )
        object.__setattr__(self, "metadata", freeze_validation_metadata(self.metadata, "metadata"))
        return self


class EmbargoConfig(BaseModel):
    """Explicit post-evaluation embargo configuration without ambiguous percentage heuristics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: EmbargoMode = EmbargoMode.NONE
    embargo_duration_seconds: int = 0
    embargo_observation_count: int = 0

    @field_validator("mode", mode="before")
    @classmethod
    def _val_mode(cls, value: object) -> EmbargoMode:
        return _validate_enum(value, EmbargoMode, "mode")

    @field_validator("embargo_duration_seconds", "embargo_observation_count", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_validation_int(value, str(info.field_name), minimum=0, maximum=366 * 86_400)

    @model_validator(mode="after")
    def _val_coherence(self) -> EmbargoConfig:
        if self.mode == EmbargoMode.NONE and (
            self.embargo_duration_seconds != 0 or self.embargo_observation_count != 0
        ):
            raise PurgingEmbargoError(
                "EmbargoMode.NONE requires zero duration and observation count."
            )
        if self.mode == EmbargoMode.FIXED_DURATION:
            if self.embargo_duration_seconds <= 0:
                raise PurgingEmbargoError(
                    "EmbargoMode.FIXED_DURATION requires embargo_duration_seconds > 0."
                )
            if self.embargo_observation_count != 0:
                raise PurgingEmbargoError(
                    "EmbargoMode.FIXED_DURATION cannot set embargo_observation_count."
                )
        if self.mode == EmbargoMode.OBSERVATION_COUNT:
            if self.embargo_observation_count <= 0:
                raise PurgingEmbargoError(
                    "EmbargoMode.OBSERVATION_COUNT requires embargo_observation_count > 0."
                )
            if self.embargo_duration_seconds != 0:
                raise PurgingEmbargoError(
                    "EmbargoMode.OBSERVATION_COUNT cannot set embargo_duration_seconds."
                )
        return self


class WalkForwardConfig(BaseModel):
    """Deterministic rolling or expanding walk-forward partitioning configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    validation_id: str
    mode: WalkForwardMode = WalkForwardMode.ROLLING
    train_window_seconds: int
    validation_window_seconds: int | None = None
    test_window_seconds: int
    step_seconds: int
    pre_eval_purge_gap_seconds: int = 0
    overlap_boundary_mode: OverlapBoundaryMode = OverlapBoundaryMode.INCLUSIVE_ENDPOINTS
    embargo: EmbargoConfig = Field(default_factory=EmbargoConfig)
    min_train_observations: int = 1
    min_validation_observations: int = 0
    min_test_observations: int = 1
    allow_empty_folds: bool = False
    max_folds: int = MAX_WALK_FORWARD_FOLDS
    holdout_start_utc: datetime | None = None
    dataset_anchor_utc: datetime | None = None

    @field_validator("validation_id", mode="before")
    @classmethod
    def _val_vid(cls, value: object) -> str:
        return validate_validation_id(value, "validation_id")

    @field_validator("mode", mode="before")
    @classmethod
    def _val_mode(cls, value: object) -> WalkForwardMode:
        return _validate_enum(value, WalkForwardMode, "mode")

    @field_validator("overlap_boundary_mode", mode="before")
    @classmethod
    def _val_obm(cls, value: object) -> OverlapBoundaryMode:
        return _validate_enum(value, OverlapBoundaryMode, "overlap_boundary_mode")

    @field_validator("train_window_seconds", "test_window_seconds", "step_seconds", mode="before")
    @classmethod
    def _val_pos_secs(cls, value: object, info: Any) -> int:
        return validate_validation_int(
            value, str(info.field_name), minimum=1, maximum=10 * 366 * 86_400
        )

    @field_validator("validation_window_seconds", mode="before")
    @classmethod
    def _val_opt_pos_secs(cls, value: object) -> int | None:
        if value is None:
            return None
        return validate_validation_int(
            value, "validation_window_seconds", minimum=1, maximum=10 * 366 * 86_400
        )

    @field_validator("pre_eval_purge_gap_seconds", mode="before")
    @classmethod
    def _val_gap(cls, value: object) -> int:
        return validate_validation_int(
            value, "pre_eval_purge_gap_seconds", minimum=0, maximum=366 * 86_400
        )

    @field_validator("min_train_observations", "min_test_observations", mode="before")
    @classmethod
    def _val_mins(cls, value: object, info: Any) -> int:
        return validate_validation_int(
            value, str(info.field_name), minimum=0, maximum=MAX_VALIDATION_OBSERVATIONS
        )

    @field_validator("min_validation_observations", mode="before")
    @classmethod
    def _val_min_val(cls, value: object) -> int:
        return validate_validation_int(
            value, "min_validation_observations", minimum=0, maximum=MAX_VALIDATION_OBSERVATIONS
        )

    @field_validator("max_folds", mode="before")
    @classmethod
    def _val_mf(cls, value: object) -> int:
        return validate_validation_int(
            value, "max_folds", minimum=1, maximum=MAX_WALK_FORWARD_FOLDS
        )

    @field_validator("allow_empty_folds", mode="before")
    @classmethod
    def _val_aef(cls, value: object) -> bool:
        return validate_validation_bool(value, "allow_empty_folds")

    @field_validator("holdout_start_utc", "dataset_anchor_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_validation_utc(value, str(info.field_name))


class FoldBoundary(BaseModel):
    """Exact chronological half-open partition bounds for one walk-forward fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_index: int
    fold_id: str
    mode: WalkForwardMode
    train_start_utc: datetime
    train_end_utc: datetime
    validation_start_utc: datetime | None = None
    validation_end_utc: datetime | None = None
    test_start_utc: datetime
    test_end_utc: datetime
    embargo_start_utc: datetime | None = None
    embargo_end_utc: datetime | None = None

    @field_validator("fold_index", mode="before")
    @classmethod
    def _val_fidx(cls, value: object) -> int:
        return validate_validation_int(
            value, "fold_index", minimum=0, maximum=MAX_WALK_FORWARD_FOLDS
        )

    @field_validator("fold_id", mode="before")
    @classmethod
    def _val_fid(cls, value: object) -> str:
        return validate_validation_id(value, "fold_id")

    @field_validator("mode", mode="before")
    @classmethod
    def _val_mode(cls, value: object) -> WalkForwardMode:
        return _validate_enum(value, WalkForwardMode, "mode")

    @field_validator(
        "train_start_utc", "train_end_utc", "test_start_utc", "test_end_utc", mode="before"
    )
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_validation_utc(value, str(info.field_name))

    @field_validator(
        "validation_start_utc",
        "validation_end_utc",
        "embargo_start_utc",
        "embargo_end_utc",
        mode="before",
    )
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_validation_utc(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_chronology(self) -> FoldBoundary:
        if self.train_end_utc <= self.train_start_utc:
            raise ValidationError("train_end_utc must be strictly > train_start_utc.")
        if (self.validation_start_utc is None) != (self.validation_end_utc is None):
            raise ValidationError(
                "validation_start_utc and validation_end_utc must both be set or both None."
            )
        if self.validation_start_utc is not None and self.validation_end_utc is not None:
            if self.validation_start_utc < self.train_end_utc:
                raise ValidationError("validation_start_utc cannot precede train_end_utc.")
            if self.validation_end_utc <= self.validation_start_utc:
                raise ValidationError("validation_end_utc must be strictly > validation_start_utc.")
            if self.test_start_utc < self.validation_end_utc:
                raise ValidationError("test_start_utc cannot precede validation_end_utc.")
        elif self.test_start_utc < self.train_end_utc:
            raise ValidationError("test_start_utc cannot precede train_end_utc.")
        if self.test_end_utc <= self.test_start_utc:
            raise ValidationError("test_end_utc must be strictly > test_start_utc.")
        return self


class FoldExclusionRecord(BaseModel):
    """Per-observation audit trail stating partition assignment and exact exclusion reason."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    fold_id: str
    partition_role: FoldPartitionRole
    reason: ExclusionReason
    overlapping_sample_ids: tuple[str, ...] = ()
    detail: str

    @field_validator("sample_id", "fold_id", "detail", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name), max_length=512)

    @field_validator("partition_role", mode="before")
    @classmethod
    def _val_role(cls, value: object) -> FoldPartitionRole:
        return _validate_enum(value, FoldPartitionRole, "partition_role")

    @field_validator("reason", mode="before")
    @classmethod
    def _val_reason(cls, value: object) -> ExclusionReason:
        return _validate_enum(value, ExclusionReason, "reason")


class PurgedFold(BaseModel):
    """Result of purging and embargo controls for one walk-forward fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    boundary: FoldBoundary
    train_sample_ids: tuple[str, ...]
    validation_sample_ids: tuple[str, ...] = ()
    test_sample_ids: tuple[str, ...]
    purged_train_sample_ids: tuple[str, ...] = ()
    embargoed_sample_ids: tuple[str, ...] = ()
    future_label_excluded_sample_ids: tuple[str, ...] = ()
    exclusion_records: tuple[FoldExclusionRecord, ...] = ()
    is_valid_fold: bool = True
    warnings: tuple[ValidationWarningCode, ...] = ()

    @field_validator("is_valid_fold", mode="before")
    @classmethod
    def _val_valid(cls, value: object) -> bool:
        return validate_validation_bool(value, "is_valid_fold")


class WalkForwardSchedule(BaseModel):
    """Complete deterministic fold schedule with holdout quarantine ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    validation_id: str
    config: WalkForwardConfig
    total_input_observations: int
    development_observation_ids: tuple[str, ...]
    holdout_quarantined_sample_ids: tuple[str, ...] = ()
    folds: tuple[PurgedFold, ...]
    skipped_fold_count: int = 0
    warnings: tuple[ValidationWarningCode, ...] = ()
    schedule_sha256: str

    @field_validator("validation_id", "schedule_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("total_input_observations", "skipped_fold_count", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_validation_int(value, str(info.field_name), minimum=0)


class ParameterCandidateSpec(BaseModel):
    """Immutable candidate strategy configuration for controlled in-development selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    parameters: Mapping[str, str]
    complexity_score: int = 0

    @field_validator("candidate_id", mode="before")
    @classmethod
    def _val_cid(cls, value: object) -> str:
        return validate_validation_id(value, "candidate_id")

    @field_validator("complexity_score", mode="before")
    @classmethod
    def _val_comp(cls, value: object) -> int:
        return validate_validation_int(value, "complexity_score", minimum=0, maximum=10_000)

    @field_validator("parameters", mode="before")
    @classmethod
    def _val_params(cls, value: object) -> Mapping[str, str]:
        return freeze_validation_metadata(value, "parameters")

    @field_serializer("parameters")
    def _ser_params(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _freeze_after(self) -> ParameterCandidateSpec:
        object.__setattr__(
            self, "parameters", freeze_validation_metadata(self.parameters, "parameters")
        )
        return self


class SelectionCriterionConfig(BaseModel):
    """Controlled parameter-selection rules, tie-breakers & reuse budget."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_name: str
    higher_is_better: bool = True
    tie_break_policy: SelectionTieBreakPolicy = SelectionTieBreakPolicy.FIRST_LEXICOGRAPHIC_ID
    max_evaluations_per_validation_window: int = 25
    strict_reject_validation_reuse_overflow: bool = True

    @field_validator("metric_name", mode="before")
    @classmethod
    def _val_mn(cls, value: object) -> str:
        return validate_validation_id(value, "metric_name")

    @field_validator("tie_break_policy", mode="before")
    @classmethod
    def _val_tb(cls, value: object) -> SelectionTieBreakPolicy:
        return _validate_enum(value, SelectionTieBreakPolicy, "tie_break_policy")

    @field_validator("higher_is_better", "strict_reject_validation_reuse_overflow", mode="before")
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_validation_bool(value, str(info.field_name))

    @field_validator("max_evaluations_per_validation_window", mode="before")
    @classmethod
    def _val_mev(cls, value: object) -> int:
        return validate_validation_int(
            value,
            "max_evaluations_per_validation_window",
            minimum=1,
            maximum=MAX_PARAMETER_CANDIDATES,
        )


class SelectionTrialRecord(BaseModel):
    """Immutable audit record of one candidate parameter evaluation on development/validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trial_index: int
    fold_id: str
    candidate_id: str
    eval_partition_role: FoldPartitionRole
    eval_window_key: str
    score: Decimal
    observation_count: int
    accepted: bool = True
    notes: str | None = None

    @field_validator("trial_index", "observation_count", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_validation_int(value, str(info.field_name), minimum=0)

    @field_validator("fold_id", "candidate_id", "eval_window_key", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name), max_length=256)

    @field_validator("eval_partition_role", mode="before")
    @classmethod
    def _val_role(cls, value: object) -> FoldPartitionRole:
        return _validate_enum(value, FoldPartitionRole, "eval_partition_role")

    @field_validator("score", mode="before")
    @classmethod
    def _val_sc(cls, value: object) -> Decimal:
        return validate_validation_decimal(value, "score")

    @field_validator("accepted", mode="before")
    @classmethod
    def _val_acc(cls, value: object) -> bool:
        return validate_validation_bool(value, "accepted")

    @field_validator("notes", mode="before")
    @classmethod
    def _val_notes(cls, value: object) -> str | None:
        return validate_validation_optional_id(value, "notes", max_length=512)


class ParameterSelectionHistory(BaseModel):
    """Complete record of all parameter trials & winner selection inside development data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selection_id: str
    total_candidates_tested: int
    validation_window_eval_counts: Mapping[str, int]
    trials: tuple[SelectionTrialRecord, ...]
    winning_candidate_id: str
    winning_score: Decimal
    criterion: SelectionCriterionConfig
    warnings: tuple[ValidationWarningCode, ...] = ()
    selection_sha256: str

    @field_validator("selection_id", "winning_candidate_id", "selection_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("total_candidates_tested", mode="before")
    @classmethod
    def _val_tct(cls, value: object) -> int:
        return validate_validation_int(
            value, "total_candidates_tested", minimum=1, maximum=MAX_PARAMETER_CANDIDATES
        )

    @field_validator("winning_score", mode="before")
    @classmethod
    def _val_ws(cls, value: object) -> Decimal:
        return validate_validation_decimal(value, "winning_score")

    @field_validator("validation_window_eval_counts", mode="before")
    @classmethod
    def _val_wmap(cls, value: object) -> Mapping[str, int]:
        if not isinstance(value, Mapping):
            raise ValidationError("validation_window_eval_counts must be mapping.")
        cleaned = {
            validate_validation_id(k, "window_key"): validate_validation_int(v, "count", minimum=0)
            for k, v in sorted(value.items(), key=lambda p: str(p[0]))
        }
        return MappingProxyType(cleaned)

    @field_serializer("validation_window_eval_counts")
    def _ser_wmap(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)


class NestedOuterFoldResult(BaseModel):
    """True out-of-sample outer test score decoupled from inner validation winner selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outer_fold_id: str
    selected_candidate_id: str
    inner_selection_history: ParameterSelectionHistory
    inner_validation_score: Decimal
    outer_test_score: Decimal
    outer_test_observation_count: int

    @field_validator("outer_fold_id", "selected_candidate_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("inner_validation_score", "outer_test_score", mode="before")
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_validation_decimal(value, str(info.field_name))

    @field_validator("outer_test_observation_count", mode="before")
    @classmethod
    def _val_cnt(cls, value: object) -> int:
        return validate_validation_int(value, "outer_test_observation_count", minimum=1)


class NestedWalkForwardResult(BaseModel):
    """Nested walk-forward evaluation separating inner selection from outer OOS scores."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nested_id: str
    criterion: SelectionCriterionConfig
    outer_fold_results: tuple[NestedOuterFoldResult, ...]
    distinct_selected_candidates: tuple[str, ...]
    total_inner_trials: int
    warnings: tuple[ValidationWarningCode, ...] = ()
    nested_sha256: str

    @field_validator("nested_id", "nested_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("total_inner_trials", mode="before")
    @classmethod
    def _val_tit(cls, value: object) -> int:
        return validate_validation_int(value, "total_inner_trials", minimum=1)

    @field_validator("outer_fold_results", mode="before")
    @classmethod
    def _val_ofr(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValidationError("outer_fold_results must be a sequence.")
        if len(value) > MAX_NESTED_OUTER_FOLDS:
            raise ValidationResourceLimitError(
                f"Nested outer folds ({len(value)}) exceeds MAX_NESTED_OUTER_FOLDS "
                f"({MAX_NESTED_OUTER_FOLDS})."
            )
        return tuple(value)


class HoldoutSpecification(BaseModel):
    """Frozen holdout boundary and candidate specification sealed prior to final evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    holdout_id: str
    dataset_version: str
    dev_cutoff_utc: datetime
    holdout_start_utc: datetime
    holdout_end_utc: datetime
    selected_candidate_id: str
    selected_parameters: Mapping[str, str]
    frozen_protocol_sha256: str
    holdout_data_sha256: str

    @field_validator(
        "holdout_id",
        "dataset_version",
        "selected_candidate_id",
        "frozen_protocol_sha256",
        "holdout_data_sha256",
        mode="before",
    )
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("dev_cutoff_utc", "holdout_start_utc", "holdout_end_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_validation_utc(value, str(info.field_name))

    @field_validator("selected_parameters", mode="before")
    @classmethod
    def _val_params(cls, value: object) -> Mapping[str, str]:
        return freeze_validation_metadata(value, "selected_parameters")

    @field_serializer("selected_parameters")
    def _ser_params(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_holdout_chronology(self) -> HoldoutSpecification:
        if self.holdout_start_utc < self.dev_cutoff_utc:
            raise ValidationError(
                "holdout_start_utc must be >= dev_cutoff_utc (strictly after development)."
            )
        if self.holdout_end_utc <= self.holdout_start_utc:
            raise ValidationError("holdout_end_utc must be strictly > holdout_start_utc.")
        object.__setattr__(
            self,
            "selected_parameters",
            freeze_validation_metadata(self.selected_parameters, "selected_parameters"),
        )
        return self


class HoldoutAuditEntry(BaseModel):
    """Append-only auditable access event recorded by `HoldoutRegistry`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_sequence: int
    event_type: str
    recorded_clock_utc: datetime
    actor_label: str
    detail: str

    @field_validator("event_sequence", mode="before")
    @classmethod
    def _val_seq(cls, value: object) -> int:
        return validate_validation_int(
            value, "event_sequence", minimum=0, maximum=MAX_HOLDING_AUDIT_RECORDS
        )

    @field_validator("event_type", "actor_label", "detail", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name), max_length=512)

    @field_validator("recorded_clock_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_validation_utc(value, "recorded_clock_utc")


class LockedHoldoutReceipt(BaseModel):
    """Auditable governance receipt explicitly disclosing process-level lock boundaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    holdout_id: str
    dataset_version: str
    state: HoldoutLifecycleState
    dev_cutoff_utc: datetime
    holdout_start_utc: datetime
    holdout_end_utc: datetime
    frozen_protocol_sha256: str
    holdout_data_sha256: str
    evaluated_candidate_id: str | None = None
    evaluation_count: int = 0
    contamination_detected: bool = False
    security_boundary_disclosure: str
    audit_trail: tuple[HoldoutAuditEntry, ...] = ()
    receipt_sha256: str

    @field_validator(
        "holdout_id",
        "dataset_version",
        "frozen_protocol_sha256",
        "holdout_data_sha256",
        "receipt_sha256",
        mode="before",
    )
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("evaluated_candidate_id", mode="before")
    @classmethod
    def _val_ecid(cls, value: object) -> str | None:
        return validate_validation_optional_id(value, "evaluated_candidate_id")

    @field_validator("security_boundary_disclosure", mode="before")
    @classmethod
    def _val_disc(cls, value: object) -> str:
        return validate_validation_id(value, "security_boundary_disclosure", max_length=1024)

    @field_validator("state", mode="before")
    @classmethod
    def _val_state(cls, value: object) -> HoldoutLifecycleState:
        return _validate_enum(value, HoldoutLifecycleState, "state")

    @field_validator("dev_cutoff_utc", "holdout_start_utc", "holdout_end_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_validation_utc(value, str(info.field_name))

    @field_validator("evaluation_count", mode="before")
    @classmethod
    def _val_cnt(cls, value: object) -> int:
        return validate_validation_int(value, "evaluation_count", minimum=0)

    @field_validator("contamination_detected", mode="before")
    @classmethod
    def _val_cd(cls, value: object) -> bool:
        return validate_validation_bool(value, "contamination_detected")


class PreprocessingFitRecord(BaseModel):
    """Provenance metadata checking preprocessing/normalization stays inside train bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transform_id: str
    transform_kind: str
    fitted_on_partition: FoldPartitionRole
    fold_id: str | None = None
    fitted_start_utc: datetime
    fitted_end_utc: datetime
    data_max_available_at_utc: datetime
    feature_names: tuple[str, ...] = ()

    @field_validator("transform_id", "transform_kind", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("fold_id", mode="before")
    @classmethod
    def _val_fid(cls, value: object) -> str | None:
        return validate_validation_optional_id(value, "fold_id")

    @field_validator("fitted_on_partition", mode="before")
    @classmethod
    def _val_fop(cls, value: object) -> FoldPartitionRole:
        return _validate_enum(value, FoldPartitionRole, "fitted_on_partition")

    @field_validator(
        "fitted_start_utc", "fitted_end_utc", "data_max_available_at_utc", mode="before"
    )
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_validation_utc(value, str(info.field_name))

    @model_validator(mode="after")
    def _val_fit_dates(self) -> PreprocessingFitRecord:
        if self.fitted_end_utc < self.fitted_start_utc:
            raise ValidationError("fitted_end_utc cannot precede fitted_start_utc.")
        return self


class LeakageFinding(BaseModel):
    """Explicit machine-readable finding emitted by `detect_validation_leakage()`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str
    leakage_type: LeakageType
    severity: LeakageSeverity
    fold_id: str | None = None
    sample_ids: tuple[str, ...] = ()
    message: str
    detected_timestamp_utc: datetime | None = None

    @field_validator("finding_id", "message", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name), max_length=512)

    @field_validator("fold_id", mode="before")
    @classmethod
    def _val_fid(cls, value: object) -> str | None:
        return validate_validation_optional_id(value, "fold_id")

    @field_validator("leakage_type", mode="before")
    @classmethod
    def _val_lt(cls, value: object) -> LeakageType:
        return _validate_enum(value, LeakageType, "leakage_type")

    @field_validator("severity", mode="before")
    @classmethod
    def _val_sev(cls, value: object) -> LeakageSeverity:
        return _validate_enum(value, LeakageSeverity, "severity")

    @field_validator("detected_timestamp_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_validation_utc(value, "detected_timestamp_utc")


class LeakageDiagnosticReport(BaseModel):
    """Complete deterministic leakage audit summary across partitions, intervals & caches."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    audit_id: str
    total_findings: int
    critical_or_high_count: int
    passed: bool
    findings: tuple[LeakageFinding, ...]
    checks_executed: tuple[str, ...]
    report_sha256: str

    @field_validator("audit_id", "report_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("total_findings", "critical_or_high_count", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_validation_int(
            value, str(info.field_name), minimum=0, maximum=MAX_LEAKAGE_FINDINGS
        )

    @field_validator("passed", mode="before")
    @classmethod
    def _val_passed(cls, value: object) -> bool:
        return validate_validation_bool(value, "passed")


class DeflatedSharpeResult(BaseModel):
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio correcting selection bias."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    deflated_sharpe_probability: MetricValue
    expected_max_null_sharpe: MetricValue
    observed_periodic_sharpe: Decimal
    sample_size: int
    num_trials: int
    effective_num_trials: Decimal | None = None
    trial_sharpe_variance: Decimal
    sample_skewness: Decimal
    sample_excess_kurtosis: Decimal
    dependence_assumption: str
    statistical_limitations: tuple[str, ...] = ()

    @field_validator(
        "observed_periodic_sharpe",
        "sample_skewness",
        "sample_excess_kurtosis",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: Any) -> Decimal:
        return validate_validation_decimal(value, str(info.field_name))

    @field_validator("trial_sharpe_variance", mode="before")
    @classmethod
    def _val_tsv(cls, value: object) -> Decimal:
        return validate_validation_non_negative_decimal(value, "trial_sharpe_variance")

    @field_validator("effective_num_trials", mode="before")
    @classmethod
    def _val_ent(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_validation_positive_decimal(value, "effective_num_trials")

    @field_validator("sample_size", "num_trials", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_validation_int(value, str(info.field_name), minimum=1)

    @field_validator("dependence_assumption", mode="before")
    @classmethod
    def _val_da(cls, value: object) -> str:
        return validate_validation_id(value, "dependence_assumption", max_length=512)


class FDRHypothesisResult(BaseModel):
    """Single strategy/parameter hypothesis with raw p-value and BH/BY adjusted q-value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hypothesis_id: str
    raw_p_value: Decimal
    adjusted_q_value: Decimal
    rank: int
    rejected_null: bool

    @field_validator("hypothesis_id", mode="before")
    @classmethod
    def _val_hid(cls, value: object) -> str:
        return validate_validation_id(value, "hypothesis_id")

    @field_validator("raw_p_value", "adjusted_q_value", mode="before")
    @classmethod
    def _val_pvals(cls, value: object, info: Any) -> Decimal:
        dec = validate_validation_non_negative_decimal(value, str(info.field_name))
        if dec > Decimal("1"):
            raise ValidationError(f"{info.field_name} must be <= 1; got {dec}.")
        return dec

    @field_validator("rank", mode="before")
    @classmethod
    def _val_r(cls, value: object) -> int:
        return validate_validation_int(value, "rank", minimum=1)

    @field_validator("rejected_null", mode="before")
    @classmethod
    def _val_rn(cls, value: object) -> bool:
        return validate_validation_bool(value, "rejected_null")


class MultipleTestingSummary(BaseModel):
    """Benjamini-Hochberg / Benjamini-Yekutieli FDR multiple-testing summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: Decimal
    dependence_mode: MultipleTestingDependenceMode
    total_hypotheses: int
    rejected_count: int
    results: tuple[FDRHypothesisResult, ...]
    limitations: tuple[str, ...] = ()

    @field_validator("alpha", mode="before")
    @classmethod
    def _val_a(cls, value: object) -> Decimal:
        dec = validate_validation_positive_decimal(value, "alpha")
        if dec > Decimal("1"):
            raise ValidationError("alpha must be <= 1.")
        return dec

    @field_validator("dependence_mode", mode="before")
    @classmethod
    def _val_dm(cls, value: object) -> MultipleTestingDependenceMode:
        return _validate_enum(value, MultipleTestingDependenceMode, "dependence_mode")

    @field_validator("total_hypotheses", "rejected_count", mode="before")
    @classmethod
    def _val_cnts(cls, value: object, info: Any) -> int:
        return validate_validation_int(value, str(info.field_name), minimum=0)


class BlockBootstrapInterval(BaseModel):
    """Empirical quantile confidence interval produced from block-bootstrap resamples."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_name: str
    point_estimate: MetricValue
    lower_bound: MetricValue
    upper_bound: MetricValue
    confidence_level: Decimal

    @field_validator("metric_name", mode="before")
    @classmethod
    def _val_mn(cls, value: object) -> str:
        return validate_validation_id(value, "metric_name")

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _val_cl(cls, value: object) -> Decimal:
        dec = validate_validation_positive_decimal(value, "confidence_level")
        if dec >= Decimal("1"):
            raise ValidationError("confidence_level must be strictly < 1.")
        return dec


class BlockBootstrapSummary(BaseModel):
    """Deterministic stationary/circular block bootstrap confidence summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: BootstrapMethod
    seed: int
    num_resamples: int
    mean_block_length: int
    sample_size: int
    mean_return_ci: BlockBootstrapInterval
    periodic_sharpe_ci: BlockBootstrapInterval
    max_drawdown_ci: BlockBootstrapInterval
    dependence_assumption: str

    @field_validator("method", mode="before")
    @classmethod
    def _val_m(cls, value: object) -> BootstrapMethod:
        return _validate_enum(value, BootstrapMethod, "method")

    @field_validator("seed", "num_resamples", "mean_block_length", "sample_size", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_validation_int(value, str(info.field_name), minimum=0)

    @field_validator("dependence_assumption", mode="before")
    @classmethod
    def _val_da(cls, value: object) -> str:
        return validate_validation_id(value, "dependence_assumption", max_length=512)


class FoldValidationSummary(BaseModel):
    """Preserved Phase 10.7 performance, risk, friction, trade & provenance summary per fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_id: str
    fold_index: int
    test_start_utc: datetime
    test_end_utc: datetime
    observation_count: int
    cumulative_twr_return: MetricValue
    net_realized_pnl: Decimal
    total_pnl: Decimal
    total_fees_and_taxes: Decimal
    max_drawdown_fraction: MetricValue
    sharpe_ratio: MetricValue
    sortino_ratio: MetricValue
    total_closed_trades: int
    win_rate: MetricValue
    benchmark_cumulative_active_return: MetricValue | None = None
    friction_assumption_summary: str
    data_quality_warnings: tuple[str, ...] = ()
    data_sources: tuple[str, ...] = ()
    source_report_sha256: str | None = None

    @field_validator("fold_id", "friction_assumption_summary", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name), max_length=512)

    @field_validator("source_report_sha256", mode="before")
    @classmethod
    def _val_sra(cls, value: object) -> str | None:
        return validate_validation_optional_id(value, "source_report_sha256")

    @field_validator("fold_index", "observation_count", "total_closed_trades", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_validation_int(value, str(info.field_name), minimum=0)

    @field_validator("test_start_utc", "test_end_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_validation_utc(value, str(info.field_name))

    @field_validator("net_realized_pnl", "total_pnl", "total_fees_and_taxes", mode="before")
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_validation_decimal(value, str(info.field_name))


class WalkForwardValidationReport(BaseModel):
    """Master reproducible walk-forward validation, statistical & holdout report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_id: str
    schedule_sha256: str
    fold_count: int
    fold_summaries: tuple[FoldValidationSummary, ...]
    stitched_oos_cumulative_twr: MetricValue
    stitched_oos_max_drawdown: MetricValue
    stitched_oos_sharpe: MetricValue
    stitched_oos_sortino: MetricValue
    worst_fold_twr_return: MetricValue
    median_fold_twr_return: MetricValue
    best_fold_twr_return: MetricValue
    worst_fold_max_drawdown: MetricValue
    aggregate_total_pnl: Decimal
    aggregate_net_realized_pnl: Decimal
    aggregate_total_fees_and_taxes: Decimal
    aggregate_closed_trades: int
    selection_history: ParameterSelectionHistory | None = None
    nested_result: NestedWalkForwardResult | None = None
    leakage_report: LeakageDiagnosticReport
    deflated_sharpe: DeflatedSharpeResult | None = None
    multiple_testing: MultipleTestingSummary | None = None
    block_bootstrap: BlockBootstrapSummary | None = None
    holdout_receipt: LockedHoldoutReceipt | None = None
    warnings: tuple[ValidationWarningCode, ...] = ()
    limitations: tuple[str, ...] = ()
    report_sha256: str

    @field_validator("report_id", "schedule_sha256", "report_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_validation_id(value, str(info.field_name))

    @field_validator("fold_count", "aggregate_closed_trades", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_validation_int(value, str(info.field_name), minimum=0)

    @field_validator(
        "aggregate_total_pnl",
        "aggregate_net_realized_pnl",
        "aggregate_total_fees_and_taxes",
        mode="before",
    )
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_validation_decimal(value, str(info.field_name))

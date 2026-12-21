"""Explainable quality grading, validation findings, and policy configuration models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from market_data.historical._common import (
    MAX_BATCH_OBSERVATIONS,
    MAX_IDENTIFIER_LENGTH,
    MAX_TEXT_LENGTH,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_text,
    validate_sequence_input,
    validate_strict_bool,
    validate_strict_int,
)
from market_data.historical.enums import (
    DataOrigin,
    HistoricalDataGrade,
    HistoricalValidationCode,
    ValidationSeverity,
)
from market_data.historical.exceptions import HistoricalValidationError
from market_data.historical.quotes import _validate_data_origin

__all__ = [
    "BatchValidationReport",
    "HistoricalQualityAssessment",
    "HistoricalValidationFinding",
    "QualityPolicyConfig",
]

_NON_SILVER_ORIGINS = frozenset(
    {
        DataOrigin.INTERPOLATED,
        DataOrigin.ESTIMATED,
        DataOrigin.SYNTHETIC,
    }
)


def _validate_grade(value: object) -> HistoricalDataGrade:
    if isinstance(value, HistoricalDataGrade):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "grade", uppercase=True)
        try:
            return HistoricalDataGrade(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(f"Unsupported HistoricalDataGrade: '{value}'.") from exc
    raise HistoricalValidationError("grade must be a HistoricalDataGrade enum.")


def _validate_severity(value: object) -> ValidationSeverity:
    if isinstance(value, ValidationSeverity):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "severity", uppercase=True)
        try:
            return ValidationSeverity(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(f"Unsupported ValidationSeverity: '{value}'.") from exc
    raise HistoricalValidationError("severity must be a ValidationSeverity enum.")


def _validate_code(value: object) -> HistoricalValidationCode:
    if isinstance(value, HistoricalValidationCode):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "code", uppercase=True)
        try:
            return HistoricalValidationCode(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(
                f"Unsupported HistoricalValidationCode: '{value}'."
            ) from exc
    raise HistoricalValidationError("code must be a HistoricalValidationCode enum.")


class HistoricalValidationFinding(BaseModel):
    """Single deterministic explainable finding produced during historical validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: HistoricalValidationCode
    severity: ValidationSeverity
    message: str
    field_name: str | None = None
    instrument_id: str | None = None
    observation_timestamp_utc: datetime | None = None

    @field_validator("code", mode="before")
    @classmethod
    def _val_code(cls, value: object) -> HistoricalValidationCode:
        return _validate_code(value)

    @field_validator("severity", mode="before")
    @classmethod
    def _val_severity(cls, value: object) -> ValidationSeverity:
        return _validate_severity(value)

    @field_validator("message", mode="before")
    @classmethod
    def _val_msg(cls, value: object) -> str:
        return validate_bounded_text(value, "message", max_length=MAX_TEXT_LENGTH)

    @field_validator("field_name", "instrument_id", mode="before")
    @classmethod
    def _val_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_optional_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("observation_timestamp_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, "observation_timestamp_utc")


class QualityPolicyConfig(BaseModel):
    """Configurable deterministic policy thresholds for quality grading & rejection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_staleness_seconds: int = 300
    max_spot_async_lag_seconds: int = 10
    locked_market_is_warning: bool = True
    reject_zero_price_options: bool = True
    require_regular_session_for_execution: bool = True
    reject_expired_contract_quotes: bool = True
    enforce_tick_size_alignment: bool = False

    @field_validator("max_staleness_seconds", "max_spot_async_lag_seconds", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_strict_int(value, str(info.field_name), minimum=0, maximum=86_400 * 30)

    @field_validator(
        "locked_market_is_warning",
        "reject_zero_price_options",
        "require_regular_session_for_execution",
        "reject_expired_contract_quotes",
        "enforce_tick_size_alignment",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))


class HistoricalQualityAssessment(BaseModel):
    """Explainable quality verdict with anti-upgrade invariants for provenance integrity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grade: HistoricalDataGrade
    data_origin: DataOrigin
    findings: tuple[HistoricalValidationFinding, ...] = ()
    is_accepted_for_execution: bool
    is_accepted_for_mark: bool
    is_rejected: bool
    assessed_at_utc: datetime | None = None

    @field_validator("grade", mode="before")
    @classmethod
    def _val_grade(cls, value: object) -> HistoricalDataGrade:
        return _validate_grade(value)

    @field_validator("data_origin", mode="before")
    @classmethod
    def _val_origin(cls, value: object) -> DataOrigin:
        return _validate_data_origin(value)

    @field_validator("findings", mode="before")
    @classmethod
    def _val_findings(cls, value: object) -> tuple[object, ...]:
        return validate_sequence_input(value, "findings", max_items=128)

    @field_validator(
        "is_accepted_for_execution",
        "is_accepted_for_mark",
        "is_rejected",
        mode="before",
    )
    @classmethod
    def _val_flags(cls, value: object, info: Any) -> bool:
        return validate_strict_bool(value, str(info.field_name))

    @field_validator("assessed_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, "assessed_at_utc")

    @model_validator(mode="after")
    def _validate_assessment_invariants(self) -> HistoricalQualityAssessment:
        has_error = any(f.severity == ValidationSeverity.ERROR for f in self.findings)
        if has_error and self.grade != HistoricalDataGrade.REJECTED:
            raise HistoricalValidationError(
                "Assessment with ERROR findings must carry grade='REJECTED'."
            )
        if self.grade == HistoricalDataGrade.GOLD and self.data_origin != DataOrigin.OBSERVED:
            raise HistoricalValidationError(
                f"Non-OBSERVED DataOrigin '{self.data_origin.value}' cannot be graded GOLD."
            )
        if self.data_origin in _NON_SILVER_ORIGINS and self.grade in (
            HistoricalDataGrade.GOLD,
            HistoricalDataGrade.SILVER,
        ):
            raise HistoricalValidationError(
                f"DataOrigin '{self.data_origin.value}' cannot exceed BRONZE quality grade."
            )
        if self.grade == HistoricalDataGrade.REJECTED:
            if not self.is_rejected or self.is_accepted_for_execution or self.is_accepted_for_mark:
                raise HistoricalValidationError(
                    "REJECTED grade must set is_rejected=True and disable execution/mark use."
                )
        elif self.is_rejected:
            raise HistoricalValidationError("Non-REJECTED grade cannot set is_rejected=True.")
        return self


class BatchValidationReport(BaseModel):
    """Deterministic summary over a validated batch of historical quotes without silent drops."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_count: int
    gold_count: int
    silver_count: int
    bronze_count: int
    rejected_count: int
    assessments: tuple[HistoricalQualityAssessment, ...]
    duplicate_findings: tuple[HistoricalValidationFinding, ...] = ()
    rejected_indices: tuple[int, ...] = ()

    @field_validator(
        "total_count",
        "gold_count",
        "silver_count",
        "bronze_count",
        "rejected_count",
        mode="before",
    )
    @classmethod
    def _val_counts(cls, value: object, info: Any) -> int:
        return validate_strict_int(
            value, str(info.field_name), minimum=0, maximum=MAX_BATCH_OBSERVATIONS
        )

    @field_validator("assessments", mode="before")
    @classmethod
    def _val_assessments(cls, value: object) -> tuple[object, ...]:
        return validate_sequence_input(value, "assessments", max_items=MAX_BATCH_OBSERVATIONS)

    @field_validator("duplicate_findings", mode="before")
    @classmethod
    def _val_dups(cls, value: object) -> tuple[object, ...]:
        return validate_sequence_input(
            value, "duplicate_findings", max_items=MAX_BATCH_OBSERVATIONS
        )

    @field_validator("rejected_indices", mode="before")
    @classmethod
    def _val_rej_idx(cls, value: object) -> tuple[int, ...]:
        raw = validate_sequence_input(value, "rejected_indices", max_items=MAX_BATCH_OBSERVATIONS)
        return tuple(validate_strict_int(v, "rejected_indices[]", minimum=0) for v in raw)

    @model_validator(mode="after")
    def _validate_batch_counts(self) -> BatchValidationReport:
        if len(self.assessments) != self.total_count:
            raise HistoricalValidationError(
                f"total_count ({self.total_count}) mismatches assessments length "
                f"({len(self.assessments)})."
            )
        grade_sum = self.gold_count + self.silver_count + self.bronze_count + self.rejected_count
        if grade_sum != self.total_count:
            raise HistoricalValidationError(
                f"Grade counts sum ({grade_sum}) mismatches total_count ({self.total_count})."
            )
        if len(self.rejected_indices) != self.rejected_count:
            raise HistoricalValidationError("rejected_indices length must equal rejected_count.")
        return self

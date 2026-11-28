"""Calculation result and reproducibility metadata domain models."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import CalculationStatus, CalculationType
from core.exceptions import DomainValidationError
from core.validators import (
    coerce_strict_decimal,
    validate_non_blank_text,
    validate_utc_timestamp,
)


class CalculationInputReference(BaseModel):
    """Typed reference to an input entity used in a quantitative calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reference_type: str
    reference_id: str

    @field_validator("reference_type", mode="before")
    @classmethod
    def _validate_reference_type(cls, value: object) -> str:
        return validate_non_blank_text(value, "reference_type")

    @field_validator("reference_id", mode="before")
    @classmethod
    def _validate_reference_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "reference_id")


class CalculationAssumptions(BaseModel):
    """Structured record of mathematical and market conventions used in a calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str
    day_count_convention: str = "ACT/365"
    compounding_convention: str = "CONTINUOUS"
    volatility_convention: str = "DECIMAL_ANNUALIZED"
    notes: tuple[str, ...] = ()

    @field_validator("model_name", mode="before")
    @classmethod
    def _validate_model_name(cls, value: object) -> str:
        return validate_non_blank_text(value, "model_name")

    @field_validator("day_count_convention", mode="before")
    @classmethod
    def _validate_day_count(cls, value: object) -> str:
        return validate_non_blank_text(value, "day_count_convention")

    @field_validator("compounding_convention", mode="before")
    @classmethod
    def _validate_compounding(cls, value: object) -> str:
        return validate_non_blank_text(value, "compounding_convention")

    @field_validator("volatility_convention", mode="before")
    @classmethod
    def _validate_volatility(cls, value: object) -> str:
        return validate_non_blank_text(value, "volatility_convention")

    @field_validator("notes", mode="before")
    @classmethod
    def _validate_notes(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError("notes must be a sequence of strings.")
        return tuple(validate_non_blank_text(item, "notes item") for item in value)


class CalculationWarning(BaseModel):
    """Structured warning emitted during a quantitative calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    warning_code: str
    message: str

    @field_validator("warning_code", mode="before")
    @classmethod
    def _validate_warning_code(cls, value: object) -> str:
        return validate_non_blank_text(value, "warning_code")

    @field_validator("message", mode="before")
    @classmethod
    def _validate_message(cls, value: object) -> str:
        return validate_non_blank_text(value, "message")


class CalculationErrorDetail(BaseModel):
    """Structured error diagnosis when a calculation fails (e.g., solver non-convergence)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error_code: str
    message: str
    component: str | None = None

    @field_validator("error_code", mode="before")
    @classmethod
    def _validate_error_code(cls, value: object) -> str:
        return validate_non_blank_text(value, "error_code")

    @field_validator("message", mode="before")
    @classmethod
    def _validate_message(cls, value: object) -> str:
        return validate_non_blank_text(value, "message")

    @field_validator("component", mode="before")
    @classmethod
    def _validate_component(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_non_blank_text(value, "component")


class MetricValue(BaseModel):
    """Typed numerical metric within a calculation result payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    value: Decimal
    unit: str

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: object) -> str:
        return validate_non_blank_text(value, "name")

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "value")

    @field_validator("unit", mode="before")
    @classmethod
    def _validate_unit(cls, value: object) -> str:
        return validate_non_blank_text(value, "unit")


class CalculationPayload(BaseModel):
    """Typed output payload produced by a successful or warning-state calculation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metrics: tuple[MetricValue, ...]
    summary: str | None = None

    @field_validator("metrics", mode="before")
    @classmethod
    def _validate_metrics(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError("metrics must be a sequence of MetricValue items.")
        items = tuple(value)
        if len(items) == 0:
            raise DomainValidationError("CalculationPayload must contain at least one MetricValue.")
        return items

    @field_validator("summary", mode="before")
    @classmethod
    def _validate_summary(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_non_blank_text(value, "summary")


class CalculationResult(BaseModel):
    """Envelope representing the outcome and reproducibility context of a calculation.

    State invariants:
    - `SUCCESS`: `payload` is required (`not None`), `error` must be `None`,
      and `warnings` must be empty (`()`).
    - `WARNING`: `payload` is required (`not None`), `error` must be `None`,
      and `warnings` must contain at least one `CalculationWarning`.
    - `FAILED`: `payload` must be `None` (a failed calculation is never represented
      as a valid numerical output), and `error` must be provided (`not None`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    calculation_id: str
    calculation_type: CalculationType
    status: CalculationStatus
    calculated_at: datetime
    assumptions: CalculationAssumptions
    input_references: tuple[CalculationInputReference, ...] = Field(default=())
    payload: CalculationPayload | None = None
    warnings: tuple[CalculationWarning, ...] = Field(default=())
    error: CalculationErrorDetail | None = None

    @field_validator("calculation_id", mode="before")
    @classmethod
    def _validate_calculation_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "calculation_id")

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calculated_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "calculated_at")

    @field_validator("input_references", mode="before")
    @classmethod
    def _validate_input_references(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError(
                "input_references must be a sequence of CalculationInputReference items."
            )
        return tuple(value)

    @field_validator("warnings", mode="before")
    @classmethod
    def _validate_warnings(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError("warnings must be a sequence of CalculationWarning items.")
        return tuple(value)

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> CalculationResult:
        if self.status == CalculationStatus.FAILED:
            if self.payload is not None:
                raise DomainValidationError(
                    "A FAILED CalculationResult must not carry a numerical payload."
                )
            if self.error is None:
                raise DomainValidationError(
                    "A FAILED CalculationResult must provide error details."
                )
        elif self.status == CalculationStatus.SUCCESS:
            if self.payload is None:
                raise DomainValidationError(
                    "A SUCCESS CalculationResult must include a non-null payload."
                )
            if self.error is not None:
                raise DomainValidationError(
                    "A SUCCESS CalculationResult cannot include error details."
                )
            if len(self.warnings) > 0:
                raise DomainValidationError(
                    "A CalculationResult with warnings must use CalculationStatus.WARNING, "
                    "not CalculationStatus.SUCCESS."
                )
        else:
            # Exhaustive branch for CalculationStatus.WARNING
            if self.payload is None:
                raise DomainValidationError(
                    "A WARNING CalculationResult must include a non-null payload."
                )
            if self.error is not None:
                raise DomainValidationError(
                    "A WARNING CalculationResult cannot include error details."
                )
            if len(self.warnings) == 0:
                raise DomainValidationError(
                    "A WARNING CalculationResult must include at least one CalculationWarning."
                )
        return self

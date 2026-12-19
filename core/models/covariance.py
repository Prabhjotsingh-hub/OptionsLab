"""Immutable Phase 9.3 risk-factor, alignment, covariance, and factorization models."""

from __future__ import annotations

from datetime import datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import (
    AlignmentPolicy,
    CovarianceEstimatorKind,
    DataQualityStatus,
    RiskEstimationFlag,
    RiskFactorType,
)
from core.exceptions import (
    MissingRiskMarketDataError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
)
from core.models.greeks import (
    _input_working_bound,
    _invariant_precision,
    _invariant_validation_context,
    _output_rounding_bound,
    _safe_upper_add,
)
from core.models.portfolio import (
    MAX_PORTFOLIO_SIGNIFICAND_DIGITS,
    _validate_flag_tuple,
    _validate_sequence_input,
    _validate_strict_bool,
    _validate_strict_int,
)
from core.models.result import CalculationAssumptions, CalculationWarning
from core.validators import (
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_positive_decimal,
    validate_utc_timestamp,
)

MAX_RISK_FACTORS: int = 100
MAX_SPECTRAL_DIAG_FACTORS: int = 60
MAX_ALIGNED_OBSERVATIONS: int = 25_000
MAX_JACOBI_SWEEPS: int = 100
MAX_COVARIANCE_SIGNIFICAND_DIGITS: int = MAX_PORTFOLIO_SIGNIFICAND_DIGITS

DEFAULT_EWMA_LAMBDA = Decimal("0.94")
DEFAULT_MIN_COVARIANCE_OBSERVATIONS: int = 60


def _normalize_signed_zero(value: Decimal) -> Decimal:
    return value.copy_abs() if value == Decimal("0") else value


def _check_significand(value: Decimal, field_name: str) -> Decimal:
    digits = len(value.as_tuple().digits)
    if digits > MAX_COVARIANCE_SIGNIFICAND_DIGITS:
        raise RiskResourceLimitError(
            f"{field_name} significand length ({digits} digits) exceeds maximum "
            f"({MAX_COVARIANCE_SIGNIFICAND_DIGITS} digits)."
        )
    return value


def _val_strict_dec(value: object, field_name: str) -> Decimal:
    try:
        dec = coerce_strict_decimal(value, field_name)
    except ValueError as exc:
        raise RiskValidationError(str(exc)) from exc
    return _check_significand(dec, field_name)


def _val_pos_dec(value: object, field_name: str) -> Decimal:
    try:
        dec = validate_positive_decimal(value, field_name)
    except ValueError as exc:
        raise RiskValidationError(str(exc)) from exc
    return _check_significand(dec, field_name)


def _val_non_neg_dec(value: object, field_name: str) -> Decimal:
    try:
        dec = validate_non_negative_decimal(value, field_name)
    except ValueError as exc:
        raise RiskValidationError(str(exc)) from exc
    return _check_significand(dec, field_name)


def _val_text(value: object, field_name: str) -> str:
    try:
        return validate_non_blank_text(value, field_name)
    except ValueError as exc:
        raise RiskValidationError(str(exc)) from exc


def _val_curr(value: object, field_name: str) -> str:
    try:
        return validate_currency_code(value, field_name)
    except ValueError as exc:
        raise RiskValidationError(str(exc)) from exc


def _val_ts(value: object, field_name: str) -> datetime:
    try:
        return validate_utc_timestamp(value, field_name)
    except ValueError as exc:
        raise RiskValidationError(str(exc)) from exc


def _val_zone(value: object, field_name: str) -> str:
    tz_name = _val_text(value, field_name)
    try:
        ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise RiskValidationError(
            f"{field_name} '{tz_name}' is not a valid IANA timezone."
        ) from exc
    return tz_name


class RiskFactorKey(BaseModel):
    """Canonical typed multi-asset risk-factor identifier with deterministic sort order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor_type: RiskFactorType
    target_id: str
    quote_currency: str | None = None
    tenor_bucket: str | None = None

    @field_validator("factor_type", mode="before")
    @classmethod
    def _validate_ft(cls, value: object) -> RiskFactorType:
        if isinstance(value, RiskFactorType):
            return value
        if isinstance(value, str):
            try:
                return RiskFactorType(value.strip().upper())
            except ValueError as exc:
                raise RiskValidationError(
                    f"factor_type must be a valid RiskFactorType; received {value!r}."
                ) from exc
        raise RiskValidationError("factor_type must be a RiskFactorType enum member.")

    @field_validator("target_id", "tenor_bucket", mode="before")
    @classmethod
    def _validate_texts(cls, value: object, info: object) -> str | None:
        field_name = getattr(info, "field_name", "text")
        if value is None:
            if field_name == "target_id":
                raise RiskValidationError("target_id cannot be None.")
            return None
        return _val_text(value, field_name)

    @field_validator("quote_currency", mode="before")
    @classmethod
    def _validate_q_curr(cls, value: object) -> str | None:
        if value is None:
            return None
        return _val_curr(value, "quote_currency")

    @model_validator(mode="after")
    def _validate_factor_semantics(self) -> RiskFactorKey:
        if self.factor_type == RiskFactorType.FX_LOG_RETURN:
            base_ccy = _val_curr(self.target_id, "target_id")
            if base_ccy != self.target_id:
                object.__setattr__(self, "target_id", base_ccy)
            if self.quote_currency is None:
                raise RiskConsistencyError(
                    "FX_LOG_RETURN risk factor requires explicit quote_currency (portfolio base)."
                )
            if self.target_id == self.quote_currency:
                raise RiskConsistencyError(
                    f"Self-currency FX_LOG_RETURN factor '{self.target_id}/{self.quote_currency}' "
                    "is identically zero and must not be modeled as a stochastic factor."
                )
            if self.tenor_bucket is not None:
                raise RiskConsistencyError("FX_LOG_RETURN factor cannot specify tenor_bucket.")
        elif self.factor_type == RiskFactorType.SPOT_LOG_RETURN:
            if self.tenor_bucket is not None:
                raise RiskConsistencyError("SPOT_LOG_RETURN factor cannot specify tenor_bucket.")
        elif self.factor_type == RiskFactorType.INTEREST_RATE_CHANGE:
            ccy = _val_curr(self.target_id, "target_id")
            if ccy != self.target_id:
                object.__setattr__(self, "target_id", ccy)
            if self.quote_currency is not None:
                raise RiskConsistencyError(
                    "INTEREST_RATE_CHANGE factor cannot specify quote_currency."
                )
        elif (
            self.factor_type == RiskFactorType.IMPLIED_VOL_CHANGE
            and self.quote_currency is not None
        ):
            raise RiskConsistencyError("IMPLIED_VOL_CHANGE factor cannot specify quote_currency.")
        return self

    @property
    def sort_key(self) -> tuple[str, str, str, str]:
        """Return canonical lexicographic sort tuple."""
        return (
            self.factor_type.value,
            self.target_id,
            self.quote_currency or "",
            self.tenor_bucket or "",
        )

    @property
    def canonical_unit(self) -> str:
        """Return documented mathematical unit for factor transformations."""
        if self.factor_type in (
            RiskFactorType.SPOT_LOG_RETURN,
            RiskFactorType.FX_LOG_RETURN,
        ):
            return "LOG_RETURN"
        if self.factor_type == RiskFactorType.IMPLIED_VOL_CHANGE:
            return "DECIMAL_VOL_DIFF"
        return "DECIMAL_RATE_DIFF"

    @property
    def label(self) -> str:
        """Return human-readable canonical factor identifier."""
        parts = [self.factor_type.value, self.target_id]
        if self.quote_currency is not None:
            parts.append(self.quote_currency)
        if self.tenor_bucket is not None:
            parts.append(self.tenor_bucket)
        return ":".join(parts)


class RiskFactorObservation(BaseModel):
    """Single UTC-timestamped level observation for one market risk factor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_at: datetime
    value: Decimal
    quality_status: DataQualityStatus = DataQualityStatus.VALID

    @field_validator("observed_at", mode="before")
    @classmethod
    def _validate_obs_ts(cls, value: object) -> datetime:
        return _val_ts(value, "observed_at")

    @field_validator("value", mode="before")
    @classmethod
    def _validate_val(cls, value: object) -> Decimal:
        return _normalize_signed_zero(_val_strict_dec(value, "value"))

    @field_validator("quality_status", mode="before")
    @classmethod
    def _validate_quality(cls, value: object) -> DataQualityStatus:
        if isinstance(value, DataQualityStatus):
            return value
        if isinstance(value, str):
            try:
                return DataQualityStatus(value.strip().upper())
            except ValueError as exc:
                raise RiskValidationError(
                    f"quality_status must be a valid DataQualityStatus; received {value!r}."
                ) from exc
        raise RiskValidationError("quality_status must be a DataQualityStatus enum member.")


class RiskFactorObservationSeries(BaseModel):
    """Strictly time-ordered level history for a single typed RiskFactorKey."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor_key: RiskFactorKey
    observations: tuple[RiskFactorObservation, ...]
    trading_timezone: str | None = None
    source: str

    @field_validator("observations", mode="before")
    @classmethod
    def _validate_obs_seq(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence_input(value, "observations")
        if len(items) < 2:
            raise RiskValidationError(
                f"RiskFactorObservationSeries requires >= 2 observations; received {len(items)}."
            )
        if len(items) > MAX_ALIGNED_OBSERVATIONS + 1:
            raise RiskResourceLimitError(
                f"observations length ({len(items)}) exceeds maximum "
                f"({MAX_ALIGNED_OBSERVATIONS + 1})."
            )
        return items

    @field_validator("trading_timezone", mode="before")
    @classmethod
    def _validate_tz(cls, value: object) -> str | None:
        if value is None:
            return None
        return _val_zone(value, "trading_timezone")

    @field_validator("source", mode="before")
    @classmethod
    def _validate_src(cls, value: object) -> str:
        return _val_text(value, "source")

    @model_validator(mode="after")
    def _validate_series_order_and_domain(self) -> RiskFactorObservationSeries:
        prev_ts: datetime | None = None
        for idx, obs in enumerate(self.observations):
            if prev_ts is not None:
                if obs.observed_at == prev_ts:
                    raise RiskConsistencyError(
                        f"Duplicate observed_at timestamp {obs.observed_at.isoformat()} at "
                        f"observations[{idx}] for factor '{self.factor_key.label}'."
                    )
                if obs.observed_at < prev_ts:
                    raise RiskConsistencyError(
                        f"observations[{idx}].observed_at ({obs.observed_at.isoformat()}) is out "
                        f"of chronological order relative to {prev_ts.isoformat()}."
                    )
            if self.factor_key.factor_type in (
                RiskFactorType.SPOT_LOG_RETURN,
                RiskFactorType.FX_LOG_RETURN,
            ):
                if obs.value <= Decimal("0"):
                    raise RiskValidationError(
                        f"{self.factor_key.factor_type.value} requires strictly positive level "
                        f"values; observations[{idx}].value={obs.value}."
                    )
            elif (
                self.factor_key.factor_type == RiskFactorType.IMPLIED_VOL_CHANGE
                and obs.value < Decimal("0")
            ):
                raise RiskValidationError(
                    f"IMPLIED_VOL_CHANGE requires non-negative vol levels; "
                    f"observations[{idx}].value={obs.value}."
                )
            prev_ts = obs.observed_at
        return self


class AlignmentDiagnostics(BaseModel):
    """Explicit diagnostics reporting aligned period counts and discarded observations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alignment_policy: AlignmentPolicy
    factor_count: int
    aligned_level_count: int
    aligned_return_count: int
    discarded_observations_by_factor: tuple[tuple[str, int], ...]
    cutoff_time_utc: time | None = None
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())

    @field_validator("factor_count", "aligned_level_count", "aligned_return_count", mode="before")
    @classmethod
    def _validate_counts(cls, value: object, info: object) -> int:
        return _validate_strict_int(value, getattr(info, "field_name", "count"), minimum=0)

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)


class AlignedFactorReturns(BaseModel):
    """Synchronized pure-Decimal factor return/change matrix with zero lookahead."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factors: tuple[RiskFactorKey, ...]
    period_start_timestamp: datetime
    period_end_timestamps: tuple[datetime, ...]
    returns_by_period: tuple[tuple[Decimal, ...], ...]
    diagnostics: AlignmentDiagnostics
    assumptions: CalculationAssumptions

    @field_validator("factors", mode="before")
    @classmethod
    def _validate_factors_seq(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence_input(value, "factors")
        if not items:
            raise RiskValidationError("AlignedFactorReturns requires >= 1 factor.")
        if len(items) > MAX_RISK_FACTORS:
            raise RiskResourceLimitError(
                f"Factor count ({len(items)}) exceeds MAX_RISK_FACTORS ({MAX_RISK_FACTORS})."
            )
        return items

    @field_validator("period_start_timestamp", mode="before")
    @classmethod
    def _validate_start_ts(cls, value: object) -> datetime:
        return _val_ts(value, "period_start_timestamp")

    @field_validator("period_end_timestamps", mode="before")
    @classmethod
    def _validate_end_ts(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence_input(value, "period_end_timestamps")
        if not items:
            raise RiskValidationError("AlignedFactorReturns requires >= 1 return period.")
        if len(items) > MAX_ALIGNED_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"Aligned return count ({len(items)}) exceeds MAX_ALIGNED_OBSERVATIONS "
                f"({MAX_ALIGNED_OBSERVATIONS})."
            )
        return items

    @field_validator("returns_by_period", mode="before")
    @classmethod
    def _validate_matrix_rows(cls, value: object) -> tuple[tuple[Decimal, ...], ...]:
        rows = _validate_sequence_input(value, "returns_by_period")
        if len(rows) > MAX_ALIGNED_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"returns_by_period length ({len(rows)}) exceeds MAX_ALIGNED_OBSERVATIONS "
                f"({MAX_ALIGNED_OBSERVATIONS})."
            )
        out: list[tuple[Decimal, ...]] = []
        for r_idx, row in enumerate(rows):
            cols = _validate_sequence_input(row, f"returns_by_period[{r_idx}]")
            out.append(
                tuple(
                    _normalize_signed_zero(
                        _val_strict_dec(val, f"returns_by_period[{r_idx}][{c_idx}]")
                    )
                    for c_idx, val in enumerate(cols)
                )
            )
        return tuple(out)

    @model_validator(mode="after")
    def _validate_panel_invariants(self) -> AlignedFactorReturns:
        k = len(self.factors)
        if self.factors != tuple(sorted(self.factors, key=lambda fk: fk.sort_key)):
            raise RiskConsistencyError(
                "AlignedFactorReturns.factors must be sorted in canonical RiskFactorKey order."
            )
        if len(set(self.factors)) != k:
            raise RiskConsistencyError("AlignedFactorReturns.factors cannot contain duplicates.")

        t_obs = len(self.period_end_timestamps)
        if len(self.returns_by_period) != t_obs:
            raise RiskConsistencyError(
                f"returns_by_period row count ({len(self.returns_by_period)}) must match "
                f"period_end_timestamps length ({t_obs})."
            )
        prev = self.period_start_timestamp
        for idx, ts in enumerate(self.period_end_timestamps):
            if ts <= prev:
                raise RiskConsistencyError(
                    f"period_end_timestamps[{idx}] ({ts.isoformat()}) must strictly follow "
                    f"{prev.isoformat()}."
                )
            if len(self.returns_by_period[idx]) != k:
                raise RiskConsistencyError(
                    f"returns_by_period[{idx}] column count ({len(self.returns_by_period[idx])}) "
                    f"must equal factor count ({k})."
                )
            prev = ts

        if self.diagnostics.factor_count != k:
            raise RiskConsistencyError("diagnostics.factor_count mismatches factor count.")
        if self.diagnostics.aligned_return_count != t_obs:
            raise RiskConsistencyError("diagnostics.aligned_return_count mismatches return count.")
        return self


class CovarianceConfig(BaseModel):
    """Configuration governing multi-asset covariance & correlation estimation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    estimator: CovarianceEstimatorKind = CovarianceEstimatorKind.SAMPLE_UNBIASED
    ewma_lambda: Decimal | None = None
    demean_ewma: bool = True
    min_observations: int = DEFAULT_MIN_COVARIANCE_OBSERVATIONS
    allow_stale_quotes: bool = False
    validate_spectrum: bool = False

    @field_validator("estimator", mode="before")
    @classmethod
    def _validate_estimator(cls, value: object) -> CovarianceEstimatorKind:
        if isinstance(value, CovarianceEstimatorKind):
            return value
        if isinstance(value, str):
            try:
                return CovarianceEstimatorKind(value.strip().upper())
            except ValueError as exc:
                raise RiskValidationError(
                    f"estimator must be a valid CovarianceEstimatorKind; received {value!r}."
                ) from exc
        raise RiskValidationError("estimator must be a CovarianceEstimatorKind enum member.")

    @field_validator("ewma_lambda", mode="before")
    @classmethod
    def _validate_lambda(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        lam = _val_strict_dec(value, "ewma_lambda")
        if lam <= Decimal("0") or lam >= Decimal("1"):
            raise RiskValidationError(f"ewma_lambda must lie strictly in (0, 1); received {lam}.")
        return lam

    @field_validator("demean_ewma", "allow_stale_quotes", "validate_spectrum", mode="before")
    @classmethod
    def _validate_bools(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("min_observations", mode="before")
    @classmethod
    def _validate_min_obs(cls, value: object) -> int:
        val = _validate_strict_int(value, "min_observations", minimum=2)
        if val > MAX_ALIGNED_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"min_observations ({val}) exceeds MAX_ALIGNED_OBSERVATIONS "
                f"({MAX_ALIGNED_OBSERVATIONS})."
            )
        return val

    @model_validator(mode="after")
    def _validate_config_consistency(self) -> CovarianceConfig:
        if self.estimator == CovarianceEstimatorKind.EWMA:
            if self.ewma_lambda is None:
                object.__setattr__(self, "ewma_lambda", DEFAULT_EWMA_LAMBDA)
        elif self.ewma_lambda is not None:
            raise RiskConsistencyError(
                f"ewma_lambda cannot be supplied when estimator='{self.estimator.value}'."
            )
        return self


class CovarianceDiagnostics(BaseModel):
    """Numerical conditioning, rank, variance, and spectral diagnostics for CovarianceMatrixSpec."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor_count: int
    observation_count: int | None = None
    rank: int | None = None
    min_variance: Decimal
    max_variance: Decimal
    zero_variance_factor_count: int
    symmetry_max_abs_diff: Decimal
    spectral_min_eigenvalue: Decimal | None = None
    spectral_max_eigenvalue: Decimal | None = None
    condition_number: Decimal | None = None
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())

    @field_validator("factor_count", "zero_variance_factor_count", mode="before")
    @classmethod
    def _validate_non_neg_ints(cls, value: object, info: object) -> int:
        min_v = 1 if getattr(info, "field_name", "") == "factor_count" else 0
        return _validate_strict_int(value, getattr(info, "field_name", "int"), minimum=min_v)

    @field_validator("observation_count", "rank", mode="before")
    @classmethod
    def _validate_opt_ints(cls, value: object, info: object) -> int | None:
        if value is None:
            return None
        min_v = 0 if getattr(info, "field_name", "") == "rank" else 2
        return _validate_strict_int(value, getattr(info, "field_name", "int"), minimum=min_v)

    @field_validator("min_variance", "max_variance", "symmetry_max_abs_diff", mode="before")
    @classmethod
    def _validate_non_neg_decs(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(_val_non_neg_dec(value, getattr(info, "field_name", "value")))

    @field_validator("spectral_min_eigenvalue", "spectral_max_eigenvalue", mode="before")
    @classmethod
    def _validate_opt_eigs(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_signed_zero(_val_strict_dec(value, getattr(info, "field_name", "eig")))

    @field_validator("condition_number", mode="before")
    @classmethod
    def _validate_cond(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        cond = _val_pos_dec(value, "condition_number")
        if cond < Decimal("1"):
            raise RiskConsistencyError(f"condition_number must be >= 1; received {cond}.")
        return cond

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)


class CovarianceMatrixSpec(BaseModel):
    """Canonical K x K pure-Decimal multi-asset covariance & correlation matrix contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factors: tuple[RiskFactorKey, ...]
    mean_vector: tuple[Decimal, ...]
    covariance_matrix: tuple[tuple[Decimal, ...], ...]
    correlation_matrix: tuple[tuple[Decimal | None, ...], ...]
    estimator: CovarianceEstimatorKind | None = None
    diagnostics: CovarianceDiagnostics
    warnings: tuple[CalculationWarning, ...] = Field(default=())
    assumptions: CalculationAssumptions

    @field_validator("factors", mode="before")
    @classmethod
    def _validate_factors(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence_input(value, "factors")
        if not items:
            raise RiskValidationError("CovarianceMatrixSpec requires >= 1 risk factor.")
        if len(items) > MAX_RISK_FACTORS:
            raise RiskResourceLimitError(
                f"Factor count ({len(items)}) exceeds MAX_RISK_FACTORS ({MAX_RISK_FACTORS})."
            )
        return items

    @field_validator("mean_vector", mode="before")
    @classmethod
    def _validate_means(cls, value: object) -> tuple[Decimal, ...]:
        items = _validate_sequence_input(value, "mean_vector")
        return tuple(
            _normalize_signed_zero(_val_strict_dec(v, f"mean_vector[{i}]"))
            for i, v in enumerate(items)
        )

    @field_validator("covariance_matrix", mode="before")
    @classmethod
    def _validate_cov_entries(cls, value: object) -> tuple[tuple[Decimal, ...], ...]:
        rows = _validate_sequence_input(value, "covariance_matrix")
        if len(rows) > MAX_RISK_FACTORS:
            raise RiskResourceLimitError(
                f"covariance_matrix dimension ({len(rows)}) exceeds MAX_RISK_FACTORS "
                f"({MAX_RISK_FACTORS})."
            )
        out: list[tuple[Decimal, ...]] = []
        for i, row in enumerate(rows):
            cols = _validate_sequence_input(row, f"covariance_matrix[{i}]")
            if len(cols) > MAX_RISK_FACTORS:
                raise RiskResourceLimitError(
                    f"covariance_matrix[{i}] length ({len(cols)}) exceeds MAX_RISK_FACTORS."
                )
            row_vals: list[Decimal] = []
            for j, val in enumerate(cols):
                if val is None:
                    raise MissingRiskMarketDataError(
                        f"Missing covariance_matrix[{i}][{j}] entry; "
                        "silent zero-fill is disallowed."
                    )
                row_vals.append(
                    _normalize_signed_zero(_val_strict_dec(val, f"covariance_matrix[{i}][{j}]"))
                )
            out.append(tuple(row_vals))
        return tuple(out)

    @field_validator("correlation_matrix", mode="before")
    @classmethod
    def _validate_corr_entries(cls, value: object) -> tuple[tuple[Decimal | None, ...], ...]:
        rows = _validate_sequence_input(value, "correlation_matrix")
        out: list[tuple[Decimal | None, ...]] = []
        for i, row in enumerate(rows):
            cols = _validate_sequence_input(row, f"correlation_matrix[{i}]")
            row_vals: list[Decimal | None] = []
            for j, val in enumerate(cols):
                if val is None:
                    row_vals.append(None)
                else:
                    dec = _normalize_signed_zero(
                        _val_strict_dec(val, f"correlation_matrix[{i}][{j}]")
                    )
                    if dec < Decimal("-1") or dec > Decimal("1"):
                        raise RiskConsistencyError(
                            f"correlation_matrix[{i}][{j}] ({dec}) lies outside [-1, 1]."
                        )
                    row_vals.append(dec)
            out.append(tuple(row_vals))
        return tuple(out)

    @model_validator(mode="after")
    def _validate_matrix_structure(self) -> CovarianceMatrixSpec:
        k = len(self.factors)
        if self.factors != tuple(sorted(self.factors, key=lambda fk: fk.sort_key)):
            raise RiskConsistencyError(
                "CovarianceMatrixSpec.factors must be sorted in canonical RiskFactorKey order."
            )
        if len(set(self.factors)) != k:
            raise RiskConsistencyError("CovarianceMatrixSpec.factors cannot contain duplicates.")
        if len(self.mean_vector) != k:
            raise RiskConsistencyError(
                f"mean_vector length ({len(self.mean_vector)}) must equal factor count ({k})."
            )
        if len(self.covariance_matrix) != k:
            raise RiskConsistencyError(
                f"covariance_matrix row count ({len(self.covariance_matrix)}) != {k}."
            )
        if len(self.correlation_matrix) != k:
            raise RiskConsistencyError(
                f"correlation_matrix row count ({len(self.correlation_matrix)}) != {k}."
            )

        for i in range(k):
            if len(self.covariance_matrix[i]) != k:
                raise RiskConsistencyError(f"covariance_matrix[{i}] length != {k}.")
            if len(self.correlation_matrix[i]) != k:
                raise RiskConsistencyError(f"correlation_matrix[{i}] length != {k}.")
            var_i = self.covariance_matrix[i][i]
            if var_i < Decimal("0"):
                raise RiskValidationError(
                    f"Negative diagonal variance covariance_matrix[{i}][{i}]={var_i}."
                )

        # Symmetry, Cauchy-Schwarz off-diagonal consistency & correlation coherence
        for i in range(k):
            var_i = self.covariance_matrix[i][i]
            for j in range(i, k):
                cov_ij = self.covariance_matrix[i][j]
                cov_ji = self.covariance_matrix[j][i]
                sym_prec = _invariant_precision(cov_ij, cov_ji)
                with _invariant_validation_context(sym_prec):
                    sym_tol = _invariant_scale_tol(cov_ij, cov_ji)
                    if (cov_ij - cov_ji).copy_abs() > sym_tol:
                        raise RiskConsistencyError(
                            f"covariance_matrix asymmetric at ({i}, {j}): {cov_ij} != {cov_ji}."
                        )
                var_j = self.covariance_matrix[j][j]
                corr_ij = self.correlation_matrix[i][j]
                corr_ji = self.correlation_matrix[j][i]
                if corr_ij != corr_ji:
                    if corr_ij is None or corr_ji is None:
                        raise RiskConsistencyError(
                            f"correlation_matrix asymmetric at ({i}, {j}): {corr_ij} != {corr_ji}."
                        )
                    corr_sym_prec = _invariant_precision(corr_ij, corr_ji)
                    with _invariant_validation_context(corr_sym_prec):
                        corr_sym_tol = _invariant_scale_tol(corr_ij, corr_ji)
                        if (corr_ij - corr_ji).copy_abs() > corr_sym_tol:
                            raise RiskConsistencyError(
                                f"correlation_matrix asymmetric at ({i}, {j}): "
                                f"{corr_ij} != {corr_ji}."
                            )

                if var_i == Decimal("0") or var_j == Decimal("0"):
                    if cov_ij != Decimal("0"):
                        raise RiskConsistencyError(
                            f"Zero-variance factor at ({i}, {j}) cannot have non-zero covariance "
                            f"({cov_ij})."
                        )
                    if corr_ij is not None:
                        raise RiskConsistencyError(
                            f"Zero-variance factor correlation at ({i}, {j}) must be None "
                            "(undefined), not fabricated."
                        )
                else:
                    if corr_ij is None:
                        raise MissingRiskMarketDataError(
                            f"Missing correlation_matrix[{i}][{j}] for positive-variance factors."
                        )
                    if i == j:
                        diag_prec = _invariant_precision(corr_ij, Decimal("1"))
                        with _invariant_validation_context(diag_prec):
                            if (corr_ij - Decimal("1")).copy_abs() > Decimal("1e-22"):
                                raise RiskConsistencyError(
                                    f"Positive-variance diagonal correlation[{i}][{i}] must "
                                    f"equal 1; got {corr_ij}."
                                )
                    else:
                        prec = _invariant_precision(var_i, var_j, cov_ij, corr_ij)
                        with _invariant_validation_context(prec):
                            denom = (var_i * var_j).sqrt()
                            expected_cov = corr_ij * denom
                            tol = _safe_upper_add(
                                _input_working_bound(expected_cov, prec),
                                _output_rounding_bound(cov_ij),
                            ) + Decimal("1e-20")
                            cov_diff = (cov_ij - expected_cov).copy_abs()
                        if cov_diff > tol:
                            raise RiskConsistencyError(
                                f"Inconsistent covariance/correlation at ({i}, {j}): "
                                f"cov={cov_ij}, corr*sqrt(v_i*v_j)={expected_cov}."
                            )

        if self.diagnostics.factor_count != k:
            raise RiskConsistencyError("diagnostics.factor_count mismatches factor count.")
        return self


class CholeskyFactorResult(BaseModel):
    """Result of Complete-Pivoted Cholesky PSD factorization (`B @ B^T == Sigma`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factors: tuple[RiskFactorKey, ...]
    dimension: int
    rank: int
    factor_matrix: tuple[tuple[Decimal, ...], ...]
    pivot_order: tuple[int, ...]
    reconstruction_max_abs_error: Decimal
    is_singular_psd: bool
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    assumptions: CalculationAssumptions

    @field_validator("dimension", "rank", mode="before")
    @classmethod
    def _validate_dims(cls, value: object, info: object) -> int:
        min_v = 1 if getattr(info, "field_name", "") == "dimension" else 0
        return _validate_strict_int(value, getattr(info, "field_name", "dim"), minimum=min_v)

    @field_validator("factor_matrix", mode="before")
    @classmethod
    def _validate_factor_mat(cls, value: object) -> tuple[tuple[Decimal, ...], ...]:
        rows = _validate_sequence_input(value, "factor_matrix")
        out: list[tuple[Decimal, ...]] = []
        for i, row in enumerate(rows):
            cols = _validate_sequence_input(row, f"factor_matrix[{i}]")
            out.append(
                tuple(
                    _normalize_signed_zero(_val_strict_dec(v, f"factor_matrix[{i}][{j}]"))
                    for j, v in enumerate(cols)
                )
            )
        return tuple(out)

    @field_validator("pivot_order", mode="before")
    @classmethod
    def _validate_pivots(cls, value: object) -> tuple[int, ...]:
        items = _validate_sequence_input(value, "pivot_order")
        return tuple(
            _validate_strict_int(v, f"pivot_order[{i}]", minimum=0) for i, v in enumerate(items)
        )

    @field_validator("reconstruction_max_abs_error", mode="before")
    @classmethod
    def _validate_err(cls, value: object) -> Decimal:
        return _normalize_signed_zero(_val_non_neg_dec(value, "reconstruction_max_abs_error"))

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)

    @model_validator(mode="after")
    def _validate_factor_dims(self) -> CholeskyFactorResult:
        if len(self.factors) != self.dimension:
            raise RiskConsistencyError("dimension must match len(factors).")
        if self.rank > self.dimension:
            raise RiskConsistencyError(
                f"rank ({self.rank}) cannot exceed dimension ({self.dimension})."
            )
        if len(self.factor_matrix) != self.dimension:
            raise RiskConsistencyError("factor_matrix row count must equal dimension.")
        for i, row in enumerate(self.factor_matrix):
            if len(row) != self.rank:
                raise RiskConsistencyError(
                    f"factor_matrix[{i}] column count must equal rank ({self.rank})."
                )
        if sorted(self.pivot_order) != list(range(self.dimension)):
            raise RiskConsistencyError("pivot_order must be a permutation of 0..dimension-1.")
        return self


class JacobiEigenResult(BaseModel):
    """Symmetric Jacobi eigendecomposition (`Q @ diag(lambda) @ Q^T == Sigma`, `K <= 60`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factors: tuple[RiskFactorKey, ...]
    dimension: int
    eigenvalues: tuple[Decimal, ...]
    eigenvectors: tuple[tuple[Decimal, ...], ...]
    effective_rank: int
    condition_number: Decimal | None = None
    sweeps_completed: int
    orthogonality_max_abs_error: Decimal
    reconstruction_max_abs_error: Decimal
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    assumptions: CalculationAssumptions

    @field_validator("dimension", "effective_rank", "sweeps_completed", mode="before")
    @classmethod
    def _validate_ints(cls, value: object, info: object) -> int:
        name = getattr(info, "field_name", "int")
        min_v = 1 if name == "dimension" else 0
        val = _validate_strict_int(value, name, minimum=min_v)
        if name == "dimension" and val > MAX_SPECTRAL_DIAG_FACTORS:
            raise RiskResourceLimitError(
                f"Jacobi eigendecomposition dimension ({val}) exceeds MAX_SPECTRAL_DIAG_FACTORS "
                f"({MAX_SPECTRAL_DIAG_FACTORS})."
            )
        return val

    @field_validator("eigenvalues", mode="before")
    @classmethod
    def _validate_eigs(cls, value: object) -> tuple[Decimal, ...]:
        items = _validate_sequence_input(value, "eigenvalues")
        return tuple(
            _normalize_signed_zero(_val_strict_dec(v, f"eigenvalues[{i}]"))
            for i, v in enumerate(items)
        )

    @field_validator("eigenvectors", mode="before")
    @classmethod
    def _validate_vecs(cls, value: object) -> tuple[tuple[Decimal, ...], ...]:
        rows = _validate_sequence_input(value, "eigenvectors")
        out: list[tuple[Decimal, ...]] = []
        for i, row in enumerate(rows):
            cols = _validate_sequence_input(row, f"eigenvectors[{i}]")
            out.append(
                tuple(
                    _normalize_signed_zero(_val_strict_dec(v, f"eigenvectors[{i}][{j}]"))
                    for j, v in enumerate(cols)
                )
            )
        return tuple(out)

    @field_validator("condition_number", mode="before")
    @classmethod
    def _validate_cond(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _val_pos_dec(value, "condition_number")

    @field_validator("orthogonality_max_abs_error", "reconstruction_max_abs_error", mode="before")
    @classmethod
    def _validate_errs(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(_val_non_neg_dec(value, getattr(info, "field_name", "err")))

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)

    @model_validator(mode="after")
    def _validate_jacobi_dims(self) -> JacobiEigenResult:
        if len(self.factors) != self.dimension or len(self.eigenvalues) != self.dimension:
            raise RiskConsistencyError("eigenvalues length must match dimension.")
        if self.effective_rank > self.dimension:
            raise RiskConsistencyError("effective_rank cannot exceed dimension.")
        if len(self.eigenvectors) != self.dimension:
            raise RiskConsistencyError("eigenvectors row count must equal dimension.")
        for i, row in enumerate(self.eigenvectors):
            if len(row) != self.dimension:
                raise RiskConsistencyError(f"eigenvectors[{i}] length must equal dimension.")
        for idx in range(1, self.dimension):
            if self.eigenvalues[idx] > self.eigenvalues[idx - 1]:
                raise RiskConsistencyError("eigenvalues must be ordered descending.")
        return self


def _invariant_scale_tol(a: Decimal, b: Decimal) -> Decimal:
    scale = max(Decimal("1"), a.copy_abs(), b.copy_abs())
    return scale * Decimal("1e-18")


__all__ = [
    "DEFAULT_EWMA_LAMBDA",
    "DEFAULT_MIN_COVARIANCE_OBSERVATIONS",
    "MAX_ALIGNED_OBSERVATIONS",
    "MAX_COVARIANCE_SIGNIFICAND_DIGITS",
    "MAX_JACOBI_SWEEPS",
    "MAX_RISK_FACTORS",
    "MAX_SPECTRAL_DIAG_FACTORS",
    "AlignedFactorReturns",
    "AlignmentDiagnostics",
    "CholeskyFactorResult",
    "CovarianceConfig",
    "CovarianceDiagnostics",
    "CovarianceMatrixSpec",
    "JacobiEigenResult",
    "RiskFactorKey",
    "RiskFactorObservation",
    "RiskFactorObservationSeries",
]

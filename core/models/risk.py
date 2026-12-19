"""Immutable domain models for risk, scenario metadata, and strategy Greeks (Stage 8.2)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    InvalidOperation,
    Overflow,
    localcontext,
)

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import (
    CalculationStatus,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    HorizonDayCount,
    MultiPeriodReturnMode,
    OptionType,
    PositionDirection,
    ProbabilityMeasure,
    RiskEstimationFlag,
    RiskMeasure,
    RiskMethodology,
)
from core.exceptions import (
    CurrencyMismatchError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
)
from core.models.greeks import (
    _CALENDAR_DAYS_PER_YEAR,
    _PERCENT_DIVISOR,
    _PUBLIC_DECIMAL_EMAX,
    _PUBLIC_DECIMAL_EMIN,
    _PUBLIC_PRECISION,
    _PUBLIC_PROPERTY_TRAPS,
    _ZERO,
    MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS,
    BsmGreeksResult,
    _input_working_bound,
    _invariant_precision,
    _invariant_validation_context,
    _output_rounding_bound,
    _safe_upper_add,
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

MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS: int = MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS
MAX_STRATEGY_RISK_LEGS: int = 1_000
MAX_MONTE_CARLO_SAMPLE_SIZE: int = 50_000
MAX_MC_EXPIRY_PATHS: int = MAX_MONTE_CARLO_SAMPLE_SIZE
MAX_MC_HORIZON_PATHS: int = 20_000
MAX_MC_TIME_STEPS: int = 1_000
MAX_MC_COMPUTE_OPS: int = 2_000_000
MAX_MC_CONFIDENCE_LEVELS: int = 50
MAX_HISTORICAL_LOSS_OBSERVATIONS: int = 25_000

_TRADING_DAYS_PER_YEAR = Decimal("252")
_MIN_CONFIDENCE = Decimal("0")
_MAX_CONFIDENCE = Decimal("1")


def _enforce_risk_significand_limit(value: Decimal, field_name: str) -> Decimal:
    """Reject Decimals exceeding the configured maximum significand digit bound."""
    digit_count = len(value.as_tuple().digits)
    if digit_count > MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS:
        raise RiskResourceLimitError(
            f"{field_name} significand length ({digit_count} digits) exceeds maximum supported "
            f"risk precision ({MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS} digits)."
        )
    return value


def _validate_strict_risk_decimal(value: object, field_name: str) -> Decimal:
    return _enforce_risk_significand_limit(coerce_strict_decimal(value, field_name), field_name)


def _validate_positive_risk_decimal(value: object, field_name: str) -> Decimal:
    return _enforce_risk_significand_limit(validate_positive_decimal(value, field_name), field_name)


def _validate_non_negative_risk_decimal(value: object, field_name: str) -> Decimal:
    return _enforce_risk_significand_limit(
        validate_non_negative_decimal(value, field_name), field_name
    )


def _validate_strict_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise RiskValidationError(f"{field_name} must be a boolean.")
    return value


def _scale_risk_property(value: Decimal, divisor: Decimal) -> Decimal:
    """Scale a risk metric deterministically at 28 significant digits (ROUND_HALF_EVEN)."""
    ctx = Context(
        prec=_PUBLIC_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=_PUBLIC_DECIMAL_EMIN,
        Emax=_PUBLIC_DECIMAL_EMAX,
        traps=_PUBLIC_PROPERTY_TRAPS,
    )
    try:
        with localcontext(ctx):
            scaled = value / divisor
            if scaled == Decimal("0"):
                return _ZERO
            return scaled
    except (Overflow, InvalidOperation) as exc:
        raise RiskCalculationError(
            "Scaled risk property overflows supported public Decimal range."
        ) from exc


class LegMarketContext(BaseModel):
    """Validated per-leg market inputs bound to a specific option contract.

    Zero implicit defaults are fabricated for volatility, risk-free rate, or maturity.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_id: str
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    volatility: Decimal
    data_quality: DataQualityStatus = DataQualityStatus.VALID
    source: str | None = None

    @field_validator("contract_id", mode="before")
    @classmethod
    def _validate_contract_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "contract_id")

    @field_validator("time_to_expiration", mode="before")
    @classmethod
    def _validate_time_to_expiration(cls, value: object) -> Decimal:
        return _validate_non_negative_risk_decimal(value, "time_to_expiration")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _validate_risk_free_rate(cls, value: object) -> Decimal:
        return _validate_strict_risk_decimal(value, "risk_free_rate")

    @field_validator("volatility", mode="before")
    @classmethod
    def _validate_volatility(cls, value: object) -> Decimal:
        return _validate_non_negative_risk_decimal(value, "volatility")

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_non_blank_text(value, "source")


class RiskHorizon(BaseModel):
    """Validated risk horizon separating volatility scaling from ACT/365 calendar carry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: Decimal
    day_count: HorizonDayCount = HorizonDayCount.TRADING_252
    calendar_days: Decimal | None = None
    include_theta_carry: bool = False

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "value")

    @field_validator("calendar_days", mode="before")
    @classmethod
    def _validate_calendar_days(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _validate_non_negative_risk_decimal(value, "calendar_days")

    @field_validator("include_theta_carry", mode="before")
    @classmethod
    def _validate_include_theta_carry(cls, value: object) -> bool:
        return _validate_strict_bool(value, "include_theta_carry")

    @model_validator(mode="after")
    def _validate_horizon_consistency(self) -> RiskHorizon:
        if self.include_theta_carry:
            if self.day_count == HorizonDayCount.TRADING_252 and self.calendar_days is None:
                raise RiskConsistencyError(
                    "RiskHorizon with include_theta_carry=True and day_count=TRADING_252 requires "
                    "explicit calendar_days under ACT/365 to prevent trading/calendar mixing."
                )
            if (
                self.day_count == HorizonDayCount.ACT_365
                and self.calendar_days is not None
                and self.calendar_days != self.value
            ):
                raise RiskConsistencyError(
                    f"RiskHorizon with day_count=ACT_365 requires calendar_days "
                    f"({self.calendar_days}) to match value ({self.value}) when provided."
                )
        elif self.calendar_days is not None and self.calendar_days > Decimal("0"):
            raise RiskConsistencyError(
                "RiskHorizon cannot specify positive calendar_days when include_theta_carry=False."
            )
        return self

    @property
    def volatility_years(self) -> Decimal:
        """Return annualized horizon for return/volatility scaling at 28 significant digits."""
        divisor = (
            _CALENDAR_DAYS_PER_YEAR
            if self.day_count == HorizonDayCount.ACT_365
            else _TRADING_DAYS_PER_YEAR
        )
        return _scale_risk_property(self.value, divisor)

    @property
    def calendar_years(self) -> Decimal:
        """Return ACT/365 calendar year fraction for theta carry (zero when disabled)."""
        if not self.include_theta_carry:
            return _ZERO
        days = self.calendar_days if self.calendar_days is not None else self.value
        return _scale_risk_property(days, _CALENDAR_DAYS_PER_YEAR)


class RiskCalculationMetadata(BaseModel):
    """Methodology, parameter, and reproducibility metadata for a risk computation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    methodology: RiskMethodology
    risk_measure: RiskMeasure
    probability_measure: ProbabilityMeasure | None = None
    confidence_level: Decimal | None = None
    horizon: RiskHorizon | None = None
    quantile_method: EmpiricalQuantileMethod | None = None
    sample_size: int | None = None
    seed: int | None = None
    calculated_at: datetime
    assumptions: CalculationAssumptions
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_confidence_level(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        alpha = _validate_strict_risk_decimal(value, "confidence_level")
        if alpha <= _MIN_CONFIDENCE or alpha >= _MAX_CONFIDENCE:
            raise RiskValidationError(
                f"confidence_level must satisfy 0 < confidence_level < 1; received {alpha}."
            )
        return alpha

    @field_validator("sample_size", mode="before")
    @classmethod
    def _validate_sample_size(cls, value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise RiskValidationError("sample_size must be an integer.")
        if value < 1:
            raise RiskValidationError(f"sample_size must be positive (>= 1); received {value}.")
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise RiskValidationError("seed must be an integer.")
        return value

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calculated_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "calculated_at")

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_estimation_flags(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise RiskValidationError(
                "estimation_flags must be a sequence of RiskEstimationFlag items."
            )
        return tuple(value)

    @model_validator(mode="after")
    def _validate_metadata_invariants(self) -> RiskCalculationMetadata:
        if len(set(self.estimation_flags)) != len(self.estimation_flags):
            raise RiskConsistencyError("estimation_flags cannot contain duplicate entries.")

        if self.risk_measure in (RiskMeasure.VALUE_AT_RISK, RiskMeasure.EXPECTED_SHORTFALL):
            if self.confidence_level is None:
                raise RiskConsistencyError(
                    f"risk_measure='{self.risk_measure}' requires confidence_level in (0, 1)."
                )
            if self.horizon is None:
                raise RiskConsistencyError(
                    f"risk_measure='{self.risk_measure}' requires an explicit RiskHorizon."
                )

        if self.methodology == RiskMethodology.ANALYTICAL_GREEKS:
            if self.risk_measure != RiskMeasure.GREEK_EXPOSURE:
                raise RiskConsistencyError(
                    "methodology='ANALYTICAL_GREEKS' requires risk_measure='GREEK_EXPOSURE'."
                )
        elif self.risk_measure == RiskMeasure.GREEK_EXPOSURE:
            raise RiskConsistencyError(
                "risk_measure='GREEK_EXPOSURE' requires methodology='ANALYTICAL_GREEKS'."
            )

        if self.methodology == RiskMethodology.HISTORICAL_SIMULATION:
            if self.quantile_method is None:
                raise RiskConsistencyError(
                    "HISTORICAL_SIMULATION requires an explicit EmpiricalQuantileMethod."
                )
            if self.sample_size is not None and self.sample_size < 2:
                raise RiskValidationError(
                    f"HISTORICAL_SIMULATION requires sample_size >= 2; received {self.sample_size}."
                )
            if self.probability_measure is not None:
                raise RiskConsistencyError(
                    "HISTORICAL_SIMULATION is non-parametric and cannot set probability_measure."
                )

        if self.methodology == RiskMethodology.MONTE_CARLO:
            if self.probability_measure is None:
                raise RiskConsistencyError("MONTE_CARLO requires an explicit probability_measure.")
            if self.seed is None:
                raise RiskConsistencyError("MONTE_CARLO requires an explicit integer seed.")
            if self.sample_size is not None:
                if self.sample_size < 100:
                    raise RiskValidationError(
                        f"MONTE_CARLO requires sample_size >= 100; received {self.sample_size}."
                    )
                if self.sample_size > MAX_MONTE_CARLO_SAMPLE_SIZE:
                    raise RiskResourceLimitError(
                        f"MONTE_CARLO sample_size ({self.sample_size}) exceeds maximum "
                        f"({MAX_MONTE_CARLO_SAMPLE_SIZE})."
                    )

        if self.methodology in (
            RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            RiskMethodology.PARAMETRIC_DELTA_GAMMA,
        ) and (self.sample_size is not None or self.quantile_method is not None):
            raise RiskConsistencyError(
                f"{self.methodology} cannot specify empirical sample_size or quantile_method."
            )

        return self


class RiskResultMetadata(BaseModel):
    """Audit and status envelope metadata attached to risk calculation outputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    result_id: str
    currency: str
    status: CalculationStatus
    data_quality: DataQualityStatus = DataQualityStatus.VALID
    calculation: RiskCalculationMetadata
    warnings: tuple[CalculationWarning, ...] = Field(default=())

    @field_validator("result_id", mode="before")
    @classmethod
    def _validate_result_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "result_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("warnings", mode="before")
    @classmethod
    def _validate_warnings(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise RiskValidationError("warnings must be a sequence of CalculationWarning items.")
        return tuple(value)

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> RiskResultMetadata:
        if self.status == CalculationStatus.SUCCESS and len(self.warnings) > 0:
            raise RiskConsistencyError(
                "RiskResultMetadata with status=SUCCESS cannot contain warnings; "
                "use CalculationStatus.WARNING."
            )
        if self.status == CalculationStatus.WARNING and len(self.warnings) == 0:
            raise RiskConsistencyError(
                "RiskResultMetadata with status=WARNING must contain at least one warning."
            )
        if self.status == CalculationStatus.FAILED and len(self.warnings) == 0:
            raise RiskConsistencyError(
                "RiskResultMetadata with status=FAILED must record at least one diagnostic warning."
            )
        return self


class LegGreeksContribution(BaseModel):
    """Per-leg analytical BSM Greeks contribution within a multi-leg Strategy.

    Distinguishes unit Greeks (`unit_greeks`) from scaled leg exposures:
    `signed_exposure_units = direction_sign * quantity * multiplier` is applied once
    and entry premiums / transaction costs are excluded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    leg_index: int
    contract_id: str
    option_type: OptionType
    direction: PositionDirection
    quantity: Decimal
    multiplier: Decimal
    currency: str
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    volatility: Decimal
    signed_exposure_units: Decimal
    unit_greeks: BsmGreeksResult
    delta: Decimal
    gamma: Decimal
    theta: Decimal
    vega: Decimal
    rho: Decimal

    @field_validator("leg_index", mode="before")
    @classmethod
    def _validate_leg_index(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise RiskValidationError("leg_index must be an integer.")
        if value < 0:
            raise RiskValidationError(f"leg_index must be non-negative (>= 0); received {value}.")
        return value

    @field_validator("contract_id", mode="before")
    @classmethod
    def _validate_contract_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "contract_id")

    @field_validator("quantity", mode="before")
    @classmethod
    def _validate_quantity(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "quantity")

    @field_validator("multiplier", mode="before")
    @classmethod
    def _validate_multiplier(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "multiplier")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("time_to_expiration", mode="before")
    @classmethod
    def _validate_time_to_expiration(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "time_to_expiration")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _validate_risk_free_rate(cls, value: object) -> Decimal:
        return _validate_strict_risk_decimal(value, "risk_free_rate")

    @field_validator("volatility", mode="before")
    @classmethod
    def _validate_volatility(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "volatility")

    @field_validator(
        "signed_exposure_units", "delta", "gamma", "theta", "vega", "rho", mode="before"
    )
    @classmethod
    def _validate_signed_risk_decimals(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "value")
        return _validate_strict_risk_decimal(value, field_name)

    @model_validator(mode="after")
    def _validate_leg_invariants(self) -> LegGreeksContribution:
        if self.option_type != self.unit_greeks.option_type:
            raise RiskConsistencyError(
                f"LegGreeksContribution option_type '{self.option_type}' conflicts with "
                f"unit_greeks.option_type '{self.unit_greeks.option_type}'."
            )
        if self.time_to_expiration != self.unit_greeks.time_to_expiration:
            raise RiskConsistencyError(
                "LegGreeksContribution time_to_expiration must match "
                "unit_greeks.time_to_expiration."
            )
        if self.risk_free_rate != self.unit_greeks.risk_free_rate:
            raise RiskConsistencyError(
                "LegGreeksContribution risk_free_rate must match unit_greeks.risk_free_rate."
            )
        if self.volatility != self.unit_greeks.volatility:
            raise RiskConsistencyError(
                "LegGreeksContribution volatility must match unit_greeks.volatility."
            )

        if self.direction == PositionDirection.LONG and self.signed_exposure_units <= Decimal("0"):
            raise RiskConsistencyError(
                "LegGreeksContribution LONG signed_exposure_units must be strictly positive (> 0)."
            )
        if self.direction == PositionDirection.SHORT and self.signed_exposure_units >= Decimal("0"):
            raise RiskConsistencyError(
                "LegGreeksContribution SHORT signed_exposure_units must be strictly negative (< 0)."
            )

        dir_sign = Decimal("1") if self.direction == PositionDirection.LONG else Decimal("-1")
        prec = _invariant_precision(
            self.quantity,
            self.multiplier,
            self.signed_exposure_units,
            self.unit_greeks.delta,
            self.unit_greeks.gamma,
            self.unit_greeks.theta,
            self.unit_greeks.vega,
            self.unit_greeks.rho,
            self.delta,
            self.gamma,
            self.theta,
            self.vega,
            self.rho,
        )
        with _invariant_validation_context(prec):
            expected_exposure = dir_sign * self.quantity * self.multiplier
            exposure_gap = (expected_exposure - self.signed_exposure_units).copy_abs()
            exposure_bound = _safe_upper_add(
                _output_rounding_bound(self.signed_exposure_units),
                _input_working_bound(expected_exposure, prec),
            )
            if not (
                exposure_gap.is_finite()
                and exposure_bound.is_finite()
                and exposure_gap <= exposure_bound
            ):
                raise RiskConsistencyError(
                    "LegGreeksContribution signed_exposure_units conflicts with "
                    f"direction_sign * quantity * multiplier (gap={exposure_gap}, "
                    f"bound={exposure_bound})."
                )

            abs_exposure = expected_exposure.copy_abs()
            for field_name, unit_val, leg_val in (
                ("delta", self.unit_greeks.delta, self.delta),
                ("gamma", self.unit_greeks.gamma, self.gamma),
                ("theta", self.unit_greeks.theta, self.theta),
                ("vega", self.unit_greeks.vega, self.vega),
                ("rho", self.unit_greeks.rho, self.rho),
            ):
                scaled_expected = expected_exposure * unit_val
                gap = (scaled_expected - leg_val).copy_abs()
                bound = _safe_upper_add(
                    abs_exposure * _output_rounding_bound(unit_val),
                    _output_rounding_bound(leg_val),
                    _input_working_bound(scaled_expected, prec),
                )
                if not (gap.is_finite() and bound.is_finite() and gap <= bound):
                    raise RiskConsistencyError(
                        f"LegGreeksContribution {field_name} conflicts with "
                        f"signed_exposure_units * unit_greeks.{field_name} "
                        f"(gap={gap}, bound={bound})."
                    )
        return self

    @property
    def theta_per_calendar_day(self) -> Decimal:
        """Return leg theta scaled to 1 calendar day (`theta / 365`, ACT/365)."""
        return _scale_risk_property(self.theta, _CALENDAR_DAYS_PER_YEAR)

    @property
    def vega_per_one_pct(self) -> Decimal:
        """Return leg vega scaled per +1 percentage-point volatility move (`vega / 100`)."""
        return _scale_risk_property(self.vega, _PERCENT_DIVISOR)

    @property
    def rho_per_one_pct(self) -> Decimal:
        """Return leg rho scaled per +1 percentage-point rate move (`rho / 100`)."""
        return _scale_risk_property(self.rho, _PERCENT_DIVISOR)


class StrategyGreeksSummary(BaseModel):
    """Aggregate analytical BSM Greeks across all legs of a European Strategy.

    Output conventions:
    - `leg_greeks[i].unit_greeks`: Per-underlying-unit analytical BSM Greeks.
    - `leg_greeks[i].delta/gamma/theta/vega/rho`: Signed leg exposure scaled once by
      `direction_sign * quantity * multiplier`.
    - `net_delta`, `net_gamma`, `net_theta`, `net_vega`, `net_rho`: Total strategy-level
      exposures summed deterministically over all legs (`0..n-1`) in strategy `currency`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_id: str
    underlying_asset_id: str
    currency: str
    spot_price: Decimal
    leg_greeks: tuple[LegGreeksContribution, ...]
    has_uniform_expiration: bool
    has_uniform_multiplier: bool
    net_delta: Decimal
    net_gamma: Decimal
    net_theta: Decimal
    net_vega: Decimal
    net_rho: Decimal
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())

    @field_validator("strategy_id", "underlying_asset_id", mode="before")
    @classmethod
    def _validate_identifiers(cls, value: object, info: object) -> str:
        return validate_non_blank_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("spot_price", mode="before")
    @classmethod
    def _validate_spot_price(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "spot_price")

    @field_validator("has_uniform_expiration", "has_uniform_multiplier", mode="before")
    @classmethod
    def _validate_uniform_flags(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("net_delta", "net_gamma", "net_theta", "net_vega", "net_rho", mode="before")
    @classmethod
    def _validate_net_greeks(cls, value: object, info: object) -> Decimal:
        return _validate_strict_risk_decimal(value, getattr(info, "field_name", "net_greek"))

    @field_validator("leg_greeks", mode="before")
    @classmethod
    def _validate_leg_greeks_seq(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise RiskValidationError(
                "leg_greeks must be a non-empty sequence of LegGreeksContribution items."
            )
        items = tuple(value)
        if len(items) == 0:
            raise RiskConsistencyError(
                "StrategyGreeksSummary must contain at least one leg contribution."
            )
        if len(items) > MAX_STRATEGY_RISK_LEGS:
            raise RiskResourceLimitError(
                f"StrategyGreeksSummary leg count ({len(items)}) exceeds maximum "
                f"({MAX_STRATEGY_RISK_LEGS})."
            )
        return items

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags_seq(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise RiskValidationError(
                "estimation_flags must be a sequence of RiskEstimationFlag items."
            )
        return tuple(value)

    @model_validator(mode="after")
    def _validate_summary_invariants(self) -> StrategyGreeksSummary:
        if len(set(self.estimation_flags)) != len(self.estimation_flags):
            raise RiskConsistencyError("estimation_flags cannot contain duplicate entries.")

        observed_multipliers: set[Decimal] = set()

        for expected_idx, leg in enumerate(self.leg_greeks):
            if leg.leg_index != expected_idx:
                raise RiskConsistencyError(
                    f"StrategyGreeksSummary leg_greeks must have sequential indices "
                    f"(expected {expected_idx}, got {leg.leg_index})."
                )
            if leg.currency != self.currency:
                raise CurrencyMismatchError(
                    f"Leg {expected_idx} currency '{leg.currency}' conflicts with "
                    f"strategy currency '{self.currency}'."
                )
            if leg.unit_greeks.spot_price != self.spot_price:
                raise RiskConsistencyError(
                    f"Leg {expected_idx} unit_greeks.spot_price ({leg.unit_greeks.spot_price}) "
                    f"conflicts with strategy spot_price ({self.spot_price})."
                )
            observed_multipliers.add(leg.multiplier)

        if self.has_uniform_multiplier and len(observed_multipliers) > 1:
            raise RiskConsistencyError(
                "has_uniform_multiplier=True conflicts with distinct leg multipliers."
            )
        if not self.has_uniform_multiplier and len(observed_multipliers) <= 1:
            raise RiskConsistencyError(
                "has_uniform_multiplier=False conflicts with identical leg multipliers."
            )

        all_decimals: list[Decimal] = [
            self.net_delta,
            self.net_gamma,
            self.net_theta,
            self.net_vega,
            self.net_rho,
        ]
        for leg in self.leg_greeks:
            all_decimals.extend((leg.delta, leg.gamma, leg.theta, leg.vega, leg.rho))
        prec = _invariant_precision(*all_decimals)

        with _invariant_validation_context(prec):
            for net_field, net_val, attr in (
                ("net_delta", self.net_delta, "delta"),
                ("net_gamma", self.net_gamma, "gamma"),
                ("net_theta", self.net_theta, "theta"),
                ("net_vega", self.net_vega, "vega"),
                ("net_rho", self.net_rho, "rho"),
            ):
                leg_vals = [getattr(leg, attr) for leg in self.leg_greeks]
                total = Decimal("0")
                add_bounds: list[Decimal] = [_output_rounding_bound(net_val)]
                for lv in leg_vals:
                    total = total + lv
                    add_bounds.append(_output_rounding_bound(lv))
                    add_bounds.append(_input_working_bound(total, prec))

                gap = (total - net_val).copy_abs()
                bound = _safe_upper_add(*add_bounds)
                if not (gap.is_finite() and bound.is_finite() and gap <= bound):
                    raise RiskConsistencyError(
                        f"StrategyGreeksSummary {net_field} ({net_val}) conflicts with "
                        f"leg summation ({total}); discrepancy {gap} exceeds bound {bound}."
                    )

        return self

    @property
    def leg_count(self) -> int:
        """Return total number of aggregated strategy legs."""
        return len(self.leg_greeks)

    @property
    def net_theta_per_calendar_day(self) -> Decimal:
        """Return strategy net theta scaled to 1 calendar day (`net_theta / 365`, ACT/365)."""
        return _scale_risk_property(self.net_theta, _CALENDAR_DAYS_PER_YEAR)

    @property
    def net_vega_per_one_pct(self) -> Decimal:
        """Return strategy net vega scaled per +1 percentage-point vol move (`net_vega / 100`)."""
        return _scale_risk_property(self.net_vega, _PERCENT_DIVISOR)

    @property
    def net_rho_per_one_pct(self) -> Decimal:
        """Return strategy net rho scaled per +1 percentage-point rate move (`net_rho / 100`)."""
        return _scale_risk_property(self.net_rho, _PERCENT_DIVISOR)


def _normalize_risk_zero(value: Decimal) -> Decimal:
    return value.copy_abs() if value == Decimal("0") else value


def _validate_confidence_decimal(value: object) -> Decimal:
    alpha = _validate_strict_risk_decimal(value, "confidence_level")
    if alpha <= _MIN_CONFIDENCE or alpha >= _MAX_CONFIDENCE:
        raise RiskValidationError(
            f"confidence_level must satisfy 0 < confidence_level < 1; received {alpha}."
        )
    return alpha


class EmpiricalVarEsResult(BaseModel):
    """Result returned by `compute_empirical_var_es` on a discrete sample of losses."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    quantile_method: EmpiricalQuantileMethod
    confidence_level: Decimal
    sample_size: int
    tail_order_index: int | None = None
    tail_effective_weight: Decimal
    var_loss: Decimal
    expected_shortfall_loss: Decimal
    min_loss: Decimal
    max_loss: Decimal

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_alpha(cls, value: object) -> Decimal:
        return _validate_confidence_decimal(value)

    @field_validator("sample_size", mode="before")
    @classmethod
    def _validate_n(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RiskValidationError("sample_size must be a positive integer (>= 1).")
        if value > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"sample_size ({value}) exceeds maximum ({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
            )
        return value

    @field_validator("tail_order_index", mode="before")
    @classmethod
    def _validate_k_star(cls, value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RiskValidationError("tail_order_index must be >= 1 when present.")
        return value

    @field_validator("tail_effective_weight", mode="before")
    @classmethod
    def _validate_weight(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "tail_effective_weight")

    @field_validator("var_loss", "expected_shortfall_loss", "min_loss", "max_loss", mode="before")
    @classmethod
    def _validate_losses(cls, value: object, info: object) -> Decimal:
        return _normalize_risk_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "loss"))
        )

    @model_validator(mode="after")
    def _validate_empirical_invariants(self) -> EmpiricalVarEsResult:
        if self.quantile_method == EmpiricalQuantileMethod.EMPIRICAL_LOWER:
            if self.tail_order_index is None or self.tail_order_index > self.sample_size:
                raise RiskConsistencyError(
                    "EMPIRICAL_LOWER requires tail_order_index in [1, sample_size]."
                )
        elif self.tail_order_index is not None:
            raise RiskConsistencyError(
                "LINEAR_TYPE_7 cannot specify discrete order-statistic tail_order_index."
            )

        if self.min_loss > self.max_loss:
            raise RiskConsistencyError("min_loss cannot exceed max_loss.")

        prec = _invariant_precision(
            self.var_loss, self.expected_shortfall_loss, self.min_loss, self.max_loss
        )
        with _invariant_validation_context(prec):
            ulp_tol = _safe_upper_add(
                _output_rounding_bound(self.expected_shortfall_loss),
                _output_rounding_bound(self.var_loss),
            )
            if self.expected_shortfall_loss + ulp_tol < self.var_loss:
                raise RiskConsistencyError(
                    f"expected_shortfall_loss ({self.expected_shortfall_loss}) cannot be less "
                    f"than var_loss ({self.var_loss})."
                )
            min_tol = _safe_upper_add(
                _output_rounding_bound(self.min_loss), _output_rounding_bound(self.var_loss)
            )
            if self.var_loss + min_tol < self.min_loss:
                raise RiskConsistencyError("var_loss cannot lie below min_loss.")
            max_tol = _safe_upper_add(
                _output_rounding_bound(self.expected_shortfall_loss),
                _output_rounding_bound(self.max_loss),
            )
            if self.expected_shortfall_loss > self.max_loss + max_tol:
                raise RiskConsistencyError("expected_shortfall_loss cannot exceed max_loss.")
        return self


class HistoricalPriceSeriesInput(BaseModel):
    """Explicit positive equally spaced historical price series wrapper."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prices: tuple[Decimal, ...]
    equally_spaced_confirmed: bool

    @field_validator("equally_spaced_confirmed", mode="before")
    @classmethod
    def _validate_spacing_confirmed(cls, value: object) -> bool:
        flag = _validate_strict_bool(value, "equally_spaced_confirmed")
        if not flag:
            raise RiskValidationError(
                "equally_spaced_confirmed must be True; Historical Simulation requires equally "
                "spaced chronological prices."
            )
        return flag

    @field_validator("prices", mode="before")
    @classmethod
    def _validate_prices_seq(cls, value: object) -> tuple[Decimal, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("prices must be a sequence of positive Decimal values.")
        raw = tuple(value)
        if len(raw) < 2:
            raise RiskValidationError(
                f"HistoricalPriceSeriesInput requires >= 2 prices; received {len(raw)}."
            )
        if len(raw) > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"Price series length ({len(raw)}) exceeds maximum "
                f"({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
            )
        return tuple(_validate_positive_risk_decimal(v, f"prices[{i}]") for i, v in enumerate(raw))


class HistoricalReturnSeriesInput(BaseModel):
    """Explicit chronological single-period continuously compounded log-return series wrapper."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    log_returns: tuple[Decimal, ...]

    @field_validator("log_returns", mode="before")
    @classmethod
    def _validate_returns_seq(cls, value: object) -> tuple[Decimal, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("log_returns must be a sequence of Decimal values.")
        raw = tuple(value)
        if len(raw) < 1:
            raise RiskValidationError("HistoricalReturnSeriesInput requires >= 1 log return.")
        if len(raw) > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"log_returns length ({len(raw)}) exceeds maximum "
                f"({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
            )
        return tuple(
            _normalize_risk_zero(_validate_strict_risk_decimal(v, f"log_returns[{i}]"))
            for i, v in enumerate(raw)
        )


class HistoricalVarConfig(BaseModel):
    """Validated configuration for Historical Simulation full-revaluation VaR & ES."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    confidence_level: Decimal
    horizon: RiskHorizon
    bar_horizon_steps: int = 1
    return_mode: MultiPeriodReturnMode = MultiPeriodReturnMode.NON_OVERLAPPING
    quantile_method: EmpiricalQuantileMethod = EmpiricalQuantileMethod.EMPIRICAL_LOWER
    min_return_observations: int = 20
    calculated_at: datetime | None = None

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_alpha(cls, value: object) -> Decimal:
        return _validate_confidence_decimal(value)

    @field_validator("bar_horizon_steps", mode="before")
    @classmethod
    def _validate_steps(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RiskValidationError("bar_horizon_steps must be a positive integer (>= 1).")
        if value > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"bar_horizon_steps ({value}) exceeds maximum ({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
            )
        return value

    @field_validator("min_return_observations", mode="before")
    @classmethod
    def _validate_min_obs(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise RiskValidationError(
                "min_return_observations must be an integer >= 2 for historical VaR."
            )
        if value > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"min_return_observations ({value}) exceeds maximum "
                f"({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
            )
        return value

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calc_at(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_utc_timestamp(value, "calculated_at")


class ParametricVarConfig(BaseModel):
    """Validated configuration for Parametric Delta-Normal and Exact Delta-Gamma VaR & ES."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    confidence_level: Decimal
    horizon: RiskHorizon
    underlying_volatility: Decimal
    underlying_drift: Decimal
    calculated_at: datetime | None = None

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_alpha(cls, value: object) -> Decimal:
        return _validate_confidence_decimal(value)

    @field_validator("underlying_volatility", mode="before")
    @classmethod
    def _validate_vol(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "underlying_volatility")

    @field_validator("underlying_drift", mode="before")
    @classmethod
    def _validate_drift(cls, value: object) -> Decimal:
        return _normalize_risk_zero(_validate_strict_risk_decimal(value, "underlying_drift"))

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calc_at(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_utc_timestamp(value, "calculated_at")


class VarEsResult(BaseModel):
    """Unified finite-horizon Value at Risk and Expected Shortfall result model.

    Loss sign convention: `L = V_0 - V_future = -PnL_MTM`. Positive values represent
    mark-to-model tail losses in `currency`; negative values represent tail gains without
    silent clamping. Distinct from deterministic stress loss and Phase 2/3 expiry max loss.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    methodology: RiskMethodology
    currency: str
    confidence_level: Decimal
    horizon: RiskHorizon
    horizon_years_vol: Decimal
    horizon_years_calendar: Decimal
    spot_price: Decimal
    baseline_theoretical_value: Decimal
    var_loss: Decimal
    expected_shortfall_loss: Decimal
    quantile_method: EmpiricalQuantileMethod | None = None
    sample_size: int | None = None
    tail_effective_weight: Decimal | None = None
    historical_losses: tuple[Decimal, ...] | None = None
    probability_measure: ProbabilityMeasure | None = None
    baseline_greeks: StrategyGreeksSummary | None = None
    metadata: RiskResultMetadata

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_ccy(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_alpha(cls, value: object) -> Decimal:
        return _validate_confidence_decimal(value)

    @field_validator("horizon_years_vol", "spot_price", mode="before")
    @classmethod
    def _validate_pos_fields(cls, value: object, info: object) -> Decimal:
        return _validate_positive_risk_decimal(value, getattr(info, "field_name", "value"))

    @field_validator("horizon_years_calendar", mode="before")
    @classmethod
    def _validate_non_neg_hcal(cls, value: object) -> Decimal:
        return _normalize_risk_zero(
            _validate_non_negative_risk_decimal(value, "horizon_years_calendar")
        )

    @field_validator(
        "baseline_theoretical_value",
        "var_loss",
        "expected_shortfall_loss",
        mode="before",
    )
    @classmethod
    def _validate_signed_fields(cls, value: object, info: object) -> Decimal:
        return _normalize_risk_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("tail_effective_weight", mode="before")
    @classmethod
    def _validate_weight(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _validate_positive_risk_decimal(value, "tail_effective_weight")

    @field_validator("sample_size", mode="before")
    @classmethod
    def _validate_n(cls, value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise RiskValidationError("sample_size must be an integer >= 2 when populated.")
        if value > MAX_MONTE_CARLO_SAMPLE_SIZE:
            raise RiskResourceLimitError(
                f"sample_size ({value}) exceeds maximum ({MAX_MONTE_CARLO_SAMPLE_SIZE})."
            )
        return value

    @field_validator("historical_losses", mode="before")
    @classmethod
    def _validate_hist_losses(cls, value: object) -> tuple[Decimal, ...] | None:
        if value is None:
            return None
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("historical_losses must be a sequence of Decimal losses.")
        raw = tuple(value)
        if len(raw) > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"historical_losses length ({len(raw)}) exceeds maximum "
                f"({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
            )
        return tuple(
            _normalize_risk_zero(_validate_strict_risk_decimal(v, f"historical_losses[{i}]"))
            for i, v in enumerate(raw)
        )

    @model_validator(mode="after")
    def _validate_var_es_invariants(self) -> VarEsResult:
        if self.metadata.currency != self.currency:
            raise CurrencyMismatchError(
                f"VarEsResult metadata currency '{self.metadata.currency}' conflicts with "
                f"'{self.currency}'."
            )
        if self.metadata.calculation.methodology != self.methodology:
            raise RiskConsistencyError("VarEsResult methodology conflicts with metadata.")
        if self.metadata.calculation.confidence_level != self.confidence_level:
            raise RiskConsistencyError("VarEsResult confidence_level conflicts with metadata.")
        if self.metadata.calculation.horizon != self.horizon:
            raise RiskConsistencyError("VarEsResult horizon conflicts with metadata.")
        if self.horizon_years_vol != self.horizon.volatility_years:
            raise RiskConsistencyError(
                "VarEsResult horizon_years_vol must equal horizon.volatility_years."
            )
        if self.horizon_years_calendar != self.horizon.calendar_years:
            raise RiskConsistencyError(
                "VarEsResult horizon_years_calendar must equal horizon.calendar_years."
            )

        prec = _invariant_precision(self.var_loss, self.expected_shortfall_loss)
        with _invariant_validation_context(prec):
            tol = _safe_upper_add(
                _output_rounding_bound(self.expected_shortfall_loss),
                _output_rounding_bound(self.var_loss),
            )
            if self.expected_shortfall_loss + tol < self.var_loss:
                raise RiskConsistencyError(
                    f"expected_shortfall_loss ({self.expected_shortfall_loss}) cannot be less "
                    f"than var_loss ({self.var_loss})."
                )

        if self.methodology == RiskMethodology.HISTORICAL_SIMULATION:
            if (
                self.quantile_method is None
                or self.sample_size is None
                or self.tail_effective_weight is None
                or self.historical_losses is None
            ):
                raise RiskConsistencyError(
                    "HISTORICAL_SIMULATION VarEsResult requires quantile_method, sample_size, "
                    "tail_effective_weight, and historical_losses."
                )
            if len(self.historical_losses) != self.sample_size:
                raise RiskConsistencyError("historical_losses length must match sample_size.")
            if self.probability_measure is not None or self.baseline_greeks is not None:
                raise RiskConsistencyError(
                    "HISTORICAL_SIMULATION cannot populate probability_measure or baseline_greeks."
                )
        elif self.methodology in (
            RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            RiskMethodology.PARAMETRIC_DELTA_GAMMA,
        ):
            if (
                self.quantile_method is not None
                or self.sample_size is not None
                or self.tail_effective_weight is not None
                or self.historical_losses is not None
            ):
                raise RiskConsistencyError(
                    f"{self.methodology} cannot populate empirical quantile/sample fields."
                )
            if self.probability_measure != ProbabilityMeasure.PHYSICAL:
                raise RiskConsistencyError(
                    f"{self.methodology} requires probability_measure=PHYSICAL."
                )
            if self.baseline_greeks is None:
                raise RiskConsistencyError(f"{self.methodology} requires baseline_greeks.")
            if self.baseline_greeks.currency != self.currency:
                raise CurrencyMismatchError("baseline_greeks currency mismatch in VarEsResult.")
            if self.baseline_greeks.spot_price != self.spot_price:
                raise RiskConsistencyError("baseline_greeks spot_price mismatch in VarEsResult.")
        else:
            raise RiskConsistencyError(
                f"Unsupported VarEsResult methodology '{self.methodology}' for VaR/ES engine."
            )
        return self


class MonteCarloConfig(BaseModel):
    """Validated configuration for pure-Decimal GBM Monte Carlo pricing and risk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_paths: int
    seed: int
    probability_measure: ProbabilityMeasure
    antithetic: bool = True
    annualized_drift: Decimal | None = None
    underlying_volatility: Decimal | None = None
    horizon: RiskHorizon | None = None
    quantile_method: EmpiricalQuantileMethod = EmpiricalQuantileMethod.EMPIRICAL_LOWER
    max_time_steps: int = 252
    calculated_at: datetime | None = None

    @field_validator("num_paths", mode="before")
    @classmethod
    def _validate_num_paths(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise RiskValidationError("num_paths must be an integer (bool is disallowed).")
        if value < 100:
            raise RiskValidationError(
                f"Monte Carlo simulation requires num_paths >= 100; received {value}."
            )
        if value > MAX_MC_EXPIRY_PATHS:
            raise RiskResourceLimitError(
                f"num_paths ({value}) exceeds maximum ({MAX_MC_EXPIRY_PATHS})."
            )
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise RiskValidationError("seed must be an explicit integer (bool is disallowed).")
        return value

    @field_validator("antithetic", mode="before")
    @classmethod
    def _validate_antithetic(cls, value: object) -> bool:
        return _validate_strict_bool(value, "antithetic")

    @field_validator("annualized_drift", mode="before")
    @classmethod
    def _validate_annualized_drift(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_risk_zero(_validate_strict_risk_decimal(value, "annualized_drift"))

    @field_validator("underlying_volatility", mode="before")
    @classmethod
    def _validate_underlying_vol(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_risk_zero(
            _validate_non_negative_risk_decimal(value, "underlying_volatility")
        )

    @field_validator("max_time_steps", mode="before")
    @classmethod
    def _validate_max_steps(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RiskValidationError("max_time_steps must be an integer >= 1.")
        if value > MAX_MC_TIME_STEPS:
            raise RiskResourceLimitError(
                f"max_time_steps ({value}) exceeds maximum ({MAX_MC_TIME_STEPS})."
            )
        return value

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calculated_at(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_utc_timestamp(value, "calculated_at")

    @model_validator(mode="after")
    def _validate_mc_config_invariants(self) -> MonteCarloConfig:
        if self.antithetic and self.num_paths % 2 != 0:
            raise RiskConsistencyError(
                f"antithetic=True requires an even num_paths; received {self.num_paths}. "
                "Odd counts are rejected rather than silently altered."
            )
        if (
            self.probability_measure == ProbabilityMeasure.PHYSICAL
            and self.annualized_drift is None
        ):
            raise RiskConsistencyError(
                "PHYSICAL Monte Carlo configuration requires explicit annualized_drift."
            )
        return self


class MonteCarloValuationResult(BaseModel):
    """Diagnostic risk-neutral Monte Carlo option price and analytical BSM comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_id: str
    option_type: OptionType
    currency: str
    methodology: RiskMethodology = RiskMethodology.MONTE_CARLO
    probability_measure: ProbabilityMeasure = ProbabilityMeasure.RISK_NEUTRAL
    spot_price: Decimal
    strike_price: Decimal
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    volatility: Decimal
    seed: int
    requested_paths: int
    effective_paths: int
    antithetic: bool
    independent_sample_units: int
    estimated_price: Decimal
    standard_error: Decimal
    ci_95_lower: Decimal
    ci_95_upper: Decimal
    bsm_analytical_price: Decimal
    abs_diff_vs_bsm: Decimal
    z_score_vs_bsm: Decimal | None = None
    calculated_at: datetime
    assumptions: CalculationAssumptions
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    warnings: tuple[CalculationWarning, ...] = Field(default=())

    @field_validator("contract_id", mode="before")
    @classmethod
    def _validate_contract_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "contract_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("spot_price", "strike_price", mode="before")
    @classmethod
    def _validate_pos_prices(cls, value: object, info: object) -> Decimal:
        return _validate_positive_risk_decimal(value, getattr(info, "field_name", "value"))

    @field_validator(
        "time_to_expiration",
        "volatility",
        "estimated_price",
        "standard_error",
        "bsm_analytical_price",
        "abs_diff_vs_bsm",
        mode="before",
    )
    @classmethod
    def _validate_non_neg_decimals(cls, value: object, info: object) -> Decimal:
        return _normalize_risk_zero(
            _validate_non_negative_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("risk_free_rate", "ci_95_lower", "ci_95_upper", mode="before")
    @classmethod
    def _validate_signed_decimals(cls, value: object, info: object) -> Decimal:
        return _normalize_risk_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("z_score_vs_bsm", mode="before")
    @classmethod
    def _validate_z_score(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_risk_zero(_validate_non_negative_risk_decimal(value, "z_score_vs_bsm"))

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise RiskValidationError("seed must be an integer.")
        return value

    @field_validator(
        "requested_paths", "effective_paths", "independent_sample_units", mode="before"
    )
    @classmethod
    def _validate_path_counts(cls, value: object, info: object) -> int:
        name = getattr(info, "field_name", "paths")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RiskValidationError(f"{name} must be a positive integer.")
        if value > MAX_MC_EXPIRY_PATHS:
            raise RiskResourceLimitError(f"{name} ({value}) exceeds {MAX_MC_EXPIRY_PATHS}.")
        return value

    @field_validator("antithetic", mode="before")
    @classmethod
    def _validate_antithetic(cls, value: object) -> bool:
        return _validate_strict_bool(value, "antithetic")

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calculated_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "calculated_at")

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags_seq(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("estimation_flags must be a sequence of flags.")
        return tuple(value)

    @field_validator("warnings", mode="before")
    @classmethod
    def _validate_warnings_seq(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("warnings must be a sequence of CalculationWarning.")
        return tuple(value)

    @model_validator(mode="after")
    def _validate_mc_valuation_invariants(self) -> MonteCarloValuationResult:
        if self.methodology != RiskMethodology.MONTE_CARLO:
            raise RiskConsistencyError(
                "MonteCarloValuationResult requires methodology=MONTE_CARLO."
            )
        if self.probability_measure != ProbabilityMeasure.RISK_NEUTRAL:
            raise RiskConsistencyError(
                "MonteCarloValuationResult requires probability_measure=RISK_NEUTRAL."
            )
        if self.requested_paths < 100 or self.effective_paths != self.requested_paths:
            raise RiskConsistencyError("effective_paths must match requested_paths and be >= 100.")
        expected_units = self.effective_paths // 2 if self.antithetic else self.effective_paths
        if self.antithetic and self.effective_paths % 2 != 0:
            raise RiskConsistencyError("antithetic valuation requires even effective_paths.")
        if self.independent_sample_units != expected_units:
            raise RiskConsistencyError(
                f"independent_sample_units ({self.independent_sample_units}) must equal "
                f"{expected_units}."
            )
        if self.standard_error == Decimal("0") and self.z_score_vs_bsm is not None:
            raise RiskConsistencyError("z_score_vs_bsm must be None when standard_error == 0.")
        if self.standard_error > Decimal("0") and self.z_score_vs_bsm is None:
            raise RiskConsistencyError("z_score_vs_bsm must be populated when standard_error > 0.")
        if len(set(self.estimation_flags)) != len(self.estimation_flags):
            raise RiskConsistencyError("estimation_flags cannot contain duplicates.")

        prec = _invariant_precision(
            self.estimated_price,
            self.standard_error,
            self.ci_95_lower,
            self.ci_95_upper,
            self.bsm_analytical_price,
            self.abs_diff_vs_bsm,
        )
        with _invariant_validation_context(prec):
            tol_ci = _safe_upper_add(
                _output_rounding_bound(self.estimated_price),
                _output_rounding_bound(self.ci_95_lower),
            )
            if self.ci_95_lower > self.estimated_price + tol_ci:
                raise RiskConsistencyError("ci_95_lower cannot exceed estimated_price.")
            tol_hi = _safe_upper_add(
                _output_rounding_bound(self.ci_95_upper),
                _output_rounding_bound(self.estimated_price),
            )
            if self.estimated_price > self.ci_95_upper + tol_hi:
                raise RiskConsistencyError("ci_95_upper cannot lie below estimated_price.")
            diff_exact = (self.estimated_price - self.bsm_analytical_price).copy_abs()
            diff_tol = _safe_upper_add(
                _output_rounding_bound(self.abs_diff_vs_bsm),
                _safe_upper_add(
                    _output_rounding_bound(self.estimated_price),
                    _output_rounding_bound(self.bsm_analytical_price),
                ),
            )
            if (self.abs_diff_vs_bsm - diff_exact).copy_abs() > diff_tol:
                raise RiskConsistencyError(
                    "abs_diff_vs_bsm conflicts with |estimated_price - bsm_analytical_price|."
                )
        return self


class MonteCarloRiskResult(BaseModel):
    """Immutable physical-measure Monte Carlo MTM VaR, ES & path diagnostics result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_id: str
    underlying_asset_id: str
    currency: str
    methodology: RiskMethodology = RiskMethodology.MONTE_CARLO
    probability_measure: ProbabilityMeasure = ProbabilityMeasure.PHYSICAL
    spot_price: Decimal
    baseline_theoretical_value: Decimal
    annualized_drift: Decimal
    underlying_volatility: Decimal
    horizon: RiskHorizon
    horizon_years_vol: Decimal
    horizon_years_calendar: Decimal
    seed: int
    requested_paths: int
    effective_paths: int
    antithetic: bool
    independent_sample_units: int
    quantile_method: EmpiricalQuantileMethod
    confidence_levels: tuple[Decimal, ...]
    var_es_results: tuple[EmpiricalVarEsResult, ...]
    mean_mtm_pnl: Decimal
    pnl_std_dev: Decimal
    standard_error_mean: Decimal
    has_multi_expiry_events: bool
    event_times_calendar_years: tuple[Decimal, ...]
    settled_leg_count: int
    active_horizon_leg_count: int
    metadata: RiskResultMetadata

    @field_validator("strategy_id", "underlying_asset_id", mode="before")
    @classmethod
    def _validate_texts(cls, value: object, info: object) -> str:
        return validate_non_blank_text(value, getattr(info, "field_name", "value"))

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("spot_price", "horizon_years_vol", mode="before")
    @classmethod
    def _validate_pos_decimals(cls, value: object, info: object) -> Decimal:
        return _validate_positive_risk_decimal(value, getattr(info, "field_name", "value"))

    @field_validator(
        "underlying_volatility",
        "horizon_years_calendar",
        "pnl_std_dev",
        "standard_error_mean",
        mode="before",
    )
    @classmethod
    def _validate_non_neg_decimals(cls, value: object, info: object) -> Decimal:
        return _normalize_risk_zero(
            _validate_non_negative_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator(
        "baseline_theoretical_value", "annualized_drift", "mean_mtm_pnl", mode="before"
    )
    @classmethod
    def _validate_signed_decimals(cls, value: object, info: object) -> Decimal:
        return _normalize_risk_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise RiskValidationError("seed must be an integer.")
        return value

    @field_validator(
        "requested_paths", "effective_paths", "independent_sample_units", mode="before"
    )
    @classmethod
    def _validate_path_counts(cls, value: object, info: object) -> int:
        name = getattr(info, "field_name", "paths")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RiskValidationError(f"{name} must be a positive integer.")
        if value > MAX_MC_EXPIRY_PATHS:
            raise RiskResourceLimitError(f"{name} ({value}) exceeds {MAX_MC_EXPIRY_PATHS}.")
        return value

    @field_validator("antithetic", "has_multi_expiry_events", mode="before")
    @classmethod
    def _validate_bools(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("settled_leg_count", "active_horizon_leg_count", mode="before")
    @classmethod
    def _validate_leg_counts(cls, value: object, info: object) -> int:
        name = getattr(info, "field_name", "count")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RiskValidationError(f"{name} must be a non-negative integer.")
        if value > MAX_STRATEGY_RISK_LEGS:
            raise RiskResourceLimitError(f"{name} ({value}) exceeds {MAX_STRATEGY_RISK_LEGS}.")
        return value

    @field_validator("confidence_levels", mode="before")
    @classmethod
    def _validate_alphas(cls, value: object) -> tuple[Decimal, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("confidence_levels must be a non-empty sequence.")
        raw = tuple(value)
        if len(raw) == 0:
            raise RiskValidationError("confidence_levels must contain at least 1 confidence level.")
        if len(raw) > MAX_MC_CONFIDENCE_LEVELS:
            raise RiskResourceLimitError(
                f"confidence_levels count ({len(raw)}) exceeds {MAX_MC_CONFIDENCE_LEVELS}."
            )
        return tuple(_validate_confidence_decimal(item) for item in raw)

    @field_validator("var_es_results", mode="before")
    @classmethod
    def _validate_var_es_seq(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("var_es_results must be a sequence of EmpiricalVarEsResult.")
        return tuple(value)

    @field_validator("event_times_calendar_years", mode="before")
    @classmethod
    def _validate_event_times(cls, value: object) -> tuple[Decimal, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("event_times_calendar_years must be a sequence of Decimals.")
        raw = tuple(value)
        if len(raw) > MAX_MC_TIME_STEPS:
            raise RiskResourceLimitError(
                f"event_times_calendar_years length ({len(raw)}) exceeds {MAX_MC_TIME_STEPS}."
            )
        return tuple(
            _validate_positive_risk_decimal(item, f"event_times[{i}]") for i, item in enumerate(raw)
        )

    @model_validator(mode="after")
    def _validate_mc_risk_invariants(self) -> MonteCarloRiskResult:
        if self.methodology != RiskMethodology.MONTE_CARLO:
            raise RiskConsistencyError("MonteCarloRiskResult requires methodology=MONTE_CARLO.")
        if self.probability_measure != ProbabilityMeasure.PHYSICAL:
            raise RiskConsistencyError(
                "MonteCarloRiskResult requires probability_measure=PHYSICAL."
            )
        if self.requested_paths < 100 or self.effective_paths != self.requested_paths:
            raise RiskConsistencyError("effective_paths must equal requested_paths and be >= 100.")
        if self.antithetic and self.effective_paths % 2 != 0:
            raise RiskConsistencyError("antithetic simulation requires even effective_paths.")
        expected_units = self.effective_paths // 2 if self.antithetic else self.effective_paths
        if self.independent_sample_units != expected_units:
            raise RiskConsistencyError(f"independent_sample_units must equal {expected_units}.")
        if self.horizon_years_vol != self.horizon.volatility_years:
            raise RiskConsistencyError("horizon_years_vol must equal horizon.volatility_years.")
        if self.horizon_years_calendar != self.horizon.calendar_years:
            raise RiskConsistencyError("horizon_years_calendar must equal horizon.calendar_years.")
        if len(set(self.confidence_levels)) != len(self.confidence_levels):
            raise RiskConsistencyError("confidence_levels cannot contain duplicates.")
        if tuple(sorted(self.confidence_levels)) != self.confidence_levels:
            raise RiskConsistencyError("confidence_levels must be strictly ascending.")
        if len(self.var_es_results) != len(self.confidence_levels):
            raise RiskConsistencyError("var_es_results length must match confidence_levels length.")
        for idx, (alpha, res_item) in enumerate(
            zip(self.confidence_levels, self.var_es_results, strict=True)
        ):
            if res_item.confidence_level != alpha:
                raise RiskConsistencyError(
                    f"var_es_results[{idx}].confidence_level ({res_item.confidence_level}) "
                    f"does not match confidence_levels[{idx}] ({alpha})."
                )
            if res_item.quantile_method != self.quantile_method:
                raise RiskConsistencyError(
                    f"var_es_results[{idx}].quantile_method conflicts with result quantile_method."
                )
            if res_item.sample_size != self.effective_paths:
                raise RiskConsistencyError(
                    f"var_es_results[{idx}].sample_size ({res_item.sample_size}) conflicts with "
                    f"effective_paths ({self.effective_paths})."
                )

        if self.settled_leg_count + self.active_horizon_leg_count < 1:
            raise RiskConsistencyError(
                "MonteCarloRiskResult must cover at least 1 settled or active leg."
            )
        for idx in range(1, len(self.event_times_calendar_years)):
            if self.event_times_calendar_years[idx] <= self.event_times_calendar_years[idx - 1]:
                raise RiskConsistencyError("event_times_calendar_years must be strictly ascending.")
        if self.has_multi_expiry_events and len(self.event_times_calendar_years) < 2:
            raise RiskConsistencyError(
                "has_multi_expiry_events=True requires >= 2 distinct calendar event times."
            )
        if not self.has_multi_expiry_events and len(self.event_times_calendar_years) > 1:
            raise RiskConsistencyError(
                "Multiple calendar event times require has_multi_expiry_events=True."
            )

        if self.metadata.currency != self.currency:
            raise CurrencyMismatchError("MonteCarloRiskResult metadata currency mismatch.")
        calc = self.metadata.calculation
        if calc.methodology != RiskMethodology.MONTE_CARLO:
            raise RiskConsistencyError("metadata.calculation.methodology must be MONTE_CARLO.")
        if calc.probability_measure != ProbabilityMeasure.PHYSICAL:
            raise RiskConsistencyError("metadata.calculation.probability_measure must be PHYSICAL.")
        if calc.sample_size != self.effective_paths:
            raise RiskConsistencyError(
                "metadata.calculation.sample_size must match effective_paths."
            )
        if calc.seed != self.seed:
            raise RiskConsistencyError("metadata.calculation.seed must match result seed.")
        if calc.quantile_method != self.quantile_method:
            raise RiskConsistencyError("metadata.calculation.quantile_method mismatch.")
        if calc.horizon != self.horizon:
            raise RiskConsistencyError("metadata.calculation.horizon mismatch.")
        if calc.confidence_level != self.confidence_levels[-1]:
            raise RiskConsistencyError(
                "metadata.calculation.confidence_level must match highest confidence level."
            )
        return self


__all__ = [
    "MAX_HISTORICAL_LOSS_OBSERVATIONS",
    "MAX_MC_COMPUTE_OPS",
    "MAX_MC_CONFIDENCE_LEVELS",
    "MAX_MC_EXPIRY_PATHS",
    "MAX_MC_HORIZON_PATHS",
    "MAX_MC_TIME_STEPS",
    "MAX_MONTE_CARLO_SAMPLE_SIZE",
    "MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS",
    "MAX_STRATEGY_RISK_LEGS",
    "EmpiricalVarEsResult",
    "HistoricalPriceSeriesInput",
    "HistoricalReturnSeriesInput",
    "HistoricalVarConfig",
    "LegGreeksContribution",
    "LegMarketContext",
    "MonteCarloConfig",
    "MonteCarloRiskResult",
    "MonteCarloValuationResult",
    "ParametricVarConfig",
    "RiskCalculationMetadata",
    "RiskHorizon",
    "RiskResultMetadata",
    "StrategyGreeksSummary",
    "VarEsResult",
]

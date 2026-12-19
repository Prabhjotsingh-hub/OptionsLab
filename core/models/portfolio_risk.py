"""Immutable domain models and resource bounds for Phase 9.5 portfolio risk & attribution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import (
    EmpiricalQuantileMethod,
    MultiPeriodReturnMode,
    PortfolioComponentKind,
    ProbabilityMeasure,
)
from core.exceptions import (
    PortfolioConsistencyError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
    UnsupportedRiskMethodologyError,
)
from core.models.covariance import MAX_ALIGNED_OBSERVATIONS, RiskFactorKey
from core.models.greeks import _invariant_precision, _invariant_validation_context
from core.models.portfolio import (
    MAX_PORTFOLIO_SIGNIFICAND_DIGITS,
    PortfolioRiskSummary,
    PortfolioValuation,
    _exposure_math_tolerance,
    _validate_strict_bool,
    _validate_strict_int,
)
from core.models.risk import (
    MAX_HISTORICAL_LOSS_OBSERVATIONS,
    RiskHorizon,
)
from core.validators import (
    coerce_strict_decimal,
    validate_non_negative_decimal,
    validate_positive_decimal,
    validate_utc_timestamp,
)

MAX_PORTFOLIO_MC_PATHS: int = 10_000
MAX_PORTFOLIO_MC_OP_BUDGET: int = 2_000_000
MAX_PORTFOLIO_MC_REVAL_OPS: int = 200_000
MAX_PORTFOLIO_MC_TIME_STEPS: int = 1_000
MAX_PORTFOLIO_HISTORICAL_REVAL_OPS: int = 500_000
MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS: int = 500

_ZERO = Decimal("0")
_ONE = Decimal("1")

_SUPPORTED_EMPIRICAL_GRANULARITIES: frozenset[PortfolioComponentKind] = frozenset(
    {
        PortfolioComponentKind.ASSET,
        PortfolioComponentKind.STRATEGY,
        PortfolioComponentKind.POSITION,
        PortfolioComponentKind.CURRENCY,
    }
)


def _normalize_zero(value: Decimal) -> Decimal:
    return _ZERO if value == _ZERO else value


def _check_significand(value: Decimal, field_name: str) -> Decimal:
    digits = len(value.as_tuple().digits)
    if digits > MAX_PORTFOLIO_SIGNIFICAND_DIGITS:
        raise PortfolioResourceLimitError(
            f"{field_name} significand length ({digits} digits) exceeds maximum supported "
            f"precision ({MAX_PORTFOLIO_SIGNIFICAND_DIGITS} digits)."
        )
    return value


def _val_strict_dec(value: object, field_name: str) -> Decimal:
    return _normalize_zero(_check_significand(coerce_strict_decimal(value, field_name), field_name))


def _val_pos_dec(value: object, field_name: str) -> Decimal:
    return _normalize_zero(
        _check_significand(validate_positive_decimal(value, field_name), field_name)
    )


def _val_non_neg_dec(value: object, field_name: str) -> Decimal:
    return _normalize_zero(
        _check_significand(validate_non_negative_decimal(value, field_name), field_name)
    )


def _val_confidence(value: object) -> Decimal:
    alpha = _val_strict_dec(value, "confidence_level")
    if alpha <= _ZERO or alpha >= _ONE:
        raise RiskValidationError(
            f"confidence_level must satisfy 0 < confidence_level < 1; received {alpha}."
        )
    return alpha


def _val_seq(value: object, field_name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise PortfolioValidationError(f"{field_name} must be a sequence.")
    return tuple(value)


def _val_component_kind(value: object) -> PortfolioComponentKind:
    if isinstance(value, PortfolioComponentKind):
        return value
    if isinstance(value, str):
        try:
            return PortfolioComponentKind(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"component_kind must be a valid PortfolioComponentKind; received {value!r}."
            ) from exc
    raise PortfolioValidationError("component_kind must be a PortfolioComponentKind enum member.")


def _val_return_mode(value: object) -> MultiPeriodReturnMode:
    if isinstance(value, MultiPeriodReturnMode):
        return value
    if isinstance(value, str):
        try:
            return MultiPeriodReturnMode(value.strip().upper())
        except ValueError as exc:
            raise RiskValidationError(
                f"return_mode must be a valid MultiPeriodReturnMode; received {value!r}."
            ) from exc
    raise RiskValidationError("return_mode must be a MultiPeriodReturnMode enum member.")


def _val_quantile_method(value: object) -> EmpiricalQuantileMethod:
    if isinstance(value, EmpiricalQuantileMethod):
        return value
    if isinstance(value, str):
        try:
            return EmpiricalQuantileMethod(value.strip().upper())
        except ValueError as exc:
            raise RiskValidationError(
                f"quantile_method must be a valid EmpiricalQuantileMethod; received {value!r}."
            ) from exc
    raise RiskValidationError("quantile_method must be an EmpiricalQuantileMethod enum member.")


def _val_prob_measure(value: object) -> ProbabilityMeasure:
    if isinstance(value, ProbabilityMeasure):
        return value
    if isinstance(value, str):
        try:
            return ProbabilityMeasure(value.strip().upper())
        except ValueError as exc:
            raise RiskValidationError(
                f"probability_measure must be a valid ProbabilityMeasure; received {value!r}."
            ) from exc
    raise RiskValidationError("probability_measure must be a ProbabilityMeasure enum member.")


class PortfolioAttributionConfig(BaseModel):
    """Configuration controlling portfolio risk attribution & decomposition outputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    granularities: tuple[PortfolioComponentKind, ...] = (
        PortfolioComponentKind.ASSET,
        PortfolioComponentKind.STRATEGY,
        PortfolioComponentKind.POSITION,
        PortfolioComponentKind.CURRENCY,
    )
    include_standalone_risk: bool = True
    include_component_attribution: bool = True
    include_incremental_risk: bool = True
    include_marginal_risk: bool = True

    @field_validator("granularities", mode="before")
    @classmethod
    def _validate_granularities(cls, value: object) -> tuple[PortfolioComponentKind, ...]:
        items = _val_seq(value, "granularities")
        if len(items) == 0:
            raise PortfolioValidationError(
                "granularities must contain at least one PortfolioComponentKind."
            )
        parsed = tuple(_val_component_kind(item) for item in items)
        if len(set(parsed)) != len(parsed):
            raise PortfolioConsistencyError("granularities cannot contain duplicate kinds.")
        return parsed

    @field_validator(
        "include_standalone_risk",
        "include_component_attribution",
        "include_incremental_risk",
        "include_marginal_risk",
        mode="before",
    )
    @classmethod
    def _validate_bool_flags(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @model_validator(mode="after")
    def _validate_marginal_requires_component(self) -> PortfolioAttributionConfig:
        if self.include_marginal_risk and not self.include_component_attribution:
            raise PortfolioConsistencyError(
                "include_marginal_risk=True requires include_component_attribution=True."
            )
        return self


class PortfolioFactorDriftOverride(BaseModel):
    """Explicit annualized physical drift override bound to one RiskFactorKey."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor: RiskFactorKey
    annualized_drift: Decimal

    @field_validator("annualized_drift", mode="before")
    @classmethod
    def _validate_drift(cls, value: object) -> Decimal:
        return _val_strict_dec(value, "annualized_drift")


class PortfolioHistoricalVarConfig(BaseModel):
    """Validated configuration for multi-asset Historical Simulation portfolio VaR & ES."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    confidence_level: Decimal
    horizon: RiskHorizon
    bar_horizon_steps: int = 1
    return_mode: MultiPeriodReturnMode = MultiPeriodReturnMode.NON_OVERLAPPING
    quantile_method: EmpiricalQuantileMethod = EmpiricalQuantileMethod.EMPIRICAL_LOWER
    min_return_observations: int = 20
    include_cash_in_fx_risk: bool = True
    attribution: PortfolioAttributionConfig = Field(default_factory=PortfolioAttributionConfig)
    calculated_at: datetime | None = None

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_alpha(cls, value: object) -> Decimal:
        return _val_confidence(value)

    @field_validator("bar_horizon_steps", mode="before")
    @classmethod
    def _validate_steps(cls, value: object) -> int:
        steps = _validate_strict_int(value, "bar_horizon_steps", minimum=1)
        if steps > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"bar_horizon_steps ({steps}) exceeds maximum ({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
            )
        return steps

    @field_validator("return_mode", mode="before")
    @classmethod
    def _validate_mode(cls, value: object) -> MultiPeriodReturnMode:
        return _val_return_mode(value)

    @field_validator("quantile_method", mode="before")
    @classmethod
    def _validate_q_method(cls, value: object) -> EmpiricalQuantileMethod:
        return _val_quantile_method(value)

    @field_validator("min_return_observations", mode="before")
    @classmethod
    def _validate_min_obs(cls, value: object) -> int:
        val = _validate_strict_int(value, "min_return_observations", minimum=2)
        if val > MAX_HISTORICAL_LOSS_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"min_return_observations ({val}) exceeds maximum "
                f"({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
            )
        return val

    @field_validator("include_cash_in_fx_risk", mode="before")
    @classmethod
    def _validate_cash_fx(cls, value: object) -> bool:
        return _validate_strict_bool(value, "include_cash_in_fx_risk")

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calc_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_utc_timestamp(value, "calculated_at")

    @model_validator(mode="after")
    def _validate_empirical_granularities(self) -> PortfolioHistoricalVarConfig:
        unsupported = set(self.attribution.granularities) - _SUPPORTED_EMPIRICAL_GRANULARITIES
        if unsupported:
            raise UnsupportedRiskMethodologyError(
                "Historical Simulation attribution supports ASSET, STRATEGY, POSITION, and "
                f"CURRENCY granularities only; unsupported: {sorted(g.value for g in unsupported)}."
            )
        return self


class PortfolioParametricVarConfig(BaseModel):
    """Validated configuration for multi-factor Parametric Delta-Normal portfolio VaR & ES."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    confidence_level: Decimal
    horizon: RiskHorizon
    covariance_is_annualized: bool = True
    bars_per_year: Decimal | None = None
    include_cash_in_fx_risk: bool = True
    attribution: PortfolioAttributionConfig = Field(default_factory=PortfolioAttributionConfig)
    calculated_at: datetime | None = None

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_alpha(cls, value: object) -> Decimal:
        return _val_confidence(value)

    @field_validator("covariance_is_annualized", "include_cash_in_fx_risk", mode="before")
    @classmethod
    def _validate_bools(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("bars_per_year", mode="before")
    @classmethod
    def _validate_bars_per_year(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _val_pos_dec(value, "bars_per_year")

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calc_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_utc_timestamp(value, "calculated_at")

    @model_validator(mode="after")
    def _validate_scaling_config(self) -> PortfolioParametricVarConfig:
        if self.covariance_is_annualized and self.bars_per_year is not None:
            raise RiskConsistencyError(
                "bars_per_year must be omitted when covariance_is_annualized=True."
            )
        if not self.covariance_is_annualized and self.bars_per_year is None:
            raise RiskConsistencyError(
                "bars_per_year is strictly required when covariance_is_annualized=False."
            )
        return self


class PortfolioMonteCarloConfig(BaseModel):
    """Validated configuration for correlated multi-factor Portfolio Monte Carlo VaR & ES."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_paths: int
    seed: int
    confidence_level: Decimal
    horizon: RiskHorizon
    antithetic: bool = True
    probability_measure: ProbabilityMeasure = ProbabilityMeasure.PHYSICAL
    covariance_is_annualized: bool = True
    bars_per_year: Decimal | None = None
    physical_drift_overrides: tuple[PortfolioFactorDriftOverride, ...] = ()
    quantile_method: EmpiricalQuantileMethod = EmpiricalQuantileMethod.EMPIRICAL_LOWER
    max_time_steps: int = 252
    include_cash_in_fx_risk: bool = True
    attribution: PortfolioAttributionConfig = Field(default_factory=PortfolioAttributionConfig)
    calculated_at: datetime | None = None

    @field_validator("num_paths", mode="before")
    @classmethod
    def _validate_paths(cls, value: object) -> int:
        paths = _validate_strict_int(value, "num_paths", minimum=1)
        if paths < 100:
            raise RiskValidationError(
                f"Portfolio Monte Carlo requires num_paths >= 100; received {paths}."
            )
        if paths > MAX_PORTFOLIO_MC_PATHS:
            raise RiskResourceLimitError(
                f"num_paths ({paths}) exceeds MAX_PORTFOLIO_MC_PATHS ({MAX_PORTFOLIO_MC_PATHS})."
            )
        return paths

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: object) -> int:
        return _validate_strict_int(value, "seed")

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_alpha(cls, value: object) -> Decimal:
        return _val_confidence(value)

    @field_validator(
        "antithetic", "covariance_is_annualized", "include_cash_in_fx_risk", mode="before"
    )
    @classmethod
    def _validate_bools(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("probability_measure", mode="before")
    @classmethod
    def _validate_measure(cls, value: object) -> ProbabilityMeasure:
        return _val_prob_measure(value)

    @field_validator("bars_per_year", mode="before")
    @classmethod
    def _validate_bars(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _val_pos_dec(value, "bars_per_year")

    @field_validator("physical_drift_overrides", mode="before")
    @classmethod
    def _validate_drift_overrides(
        cls, value: object
    ) -> tuple[PortfolioFactorDriftOverride | Mapping[str, object], ...]:
        if isinstance(value, Mapping):
            converted: list[PortfolioFactorDriftOverride] = []
            for fk, drift in value.items():
                if not isinstance(fk, RiskFactorKey):
                    raise RiskValidationError(
                        "physical_drift_overrides mapping keys must be RiskFactorKey instances."
                    )
                converted.append(PortfolioFactorDriftOverride(factor=fk, annualized_drift=drift))
            return tuple(converted)
        return _val_seq(value, "physical_drift_overrides")  # type: ignore[return-value]

    @field_validator("quantile_method", mode="before")
    @classmethod
    def _validate_q_method(cls, value: object) -> EmpiricalQuantileMethod:
        return _val_quantile_method(value)

    @field_validator("max_time_steps", mode="before")
    @classmethod
    def _validate_max_steps(cls, value: object) -> int:
        steps = _validate_strict_int(value, "max_time_steps", minimum=1)
        if steps > MAX_PORTFOLIO_MC_TIME_STEPS:
            raise RiskResourceLimitError(
                f"max_time_steps ({steps}) exceeds MAX_PORTFOLIO_MC_TIME_STEPS "
                f"({MAX_PORTFOLIO_MC_TIME_STEPS})."
            )
        return steps

    @field_validator("calculated_at", mode="before")
    @classmethod
    def _validate_calc_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_utc_timestamp(value, "calculated_at")

    @model_validator(mode="after")
    def _validate_mc_config_invariants(self) -> PortfolioMonteCarloConfig:
        if self.probability_measure != ProbabilityMeasure.PHYSICAL:
            raise RiskConsistencyError(
                "Portfolio Monte Carlo VaR/ES requires probability_measure=PHYSICAL; "
                "risk-neutral drift cannot be substituted silently for real-world risk."
            )
        if self.antithetic and self.num_paths % 2 != 0:
            raise RiskConsistencyError(
                f"antithetic=True requires an even num_paths; received {self.num_paths}."
            )
        if self.covariance_is_annualized and self.bars_per_year is not None:
            raise RiskConsistencyError(
                "bars_per_year must be omitted when covariance_is_annualized=True."
            )
        if not self.covariance_is_annualized and self.bars_per_year is None:
            raise RiskConsistencyError(
                "bars_per_year is strictly required when covariance_is_annualized=False."
            )
        seen_factors: set[RiskFactorKey] = set()
        for item in self.physical_drift_overrides:
            if item.factor in seen_factors:
                raise RiskConsistencyError(
                    f"Duplicate physical_drift_overrides factor '{item.factor.label}'."
                )
            seen_factors.add(item.factor)
        unsupported = set(self.attribution.granularities) - _SUPPORTED_EMPIRICAL_GRANULARITIES
        if unsupported:
            raise UnsupportedRiskMethodologyError(
                "Monte Carlo attribution supports ASSET, STRATEGY, POSITION, and "
                f"CURRENCY granularities only; unsupported: {sorted(g.value for g in unsupported)}."
            )
        return self


class PortfolioFactorSensitivity(BaseModel):
    """Per-risk-factor sensitivity, drift, variance, and Euler risk attribution record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor: RiskFactorKey
    sensitivity_base: Decimal
    annualized_drift: Decimal
    annualized_variance: Decimal
    marginal_var_per_unit_sensitivity: Decimal | None = None
    marginal_es_per_unit_sensitivity: Decimal | None = None
    component_var_base: Decimal | None = None
    component_es_base: Decimal | None = None

    @field_validator("sensitivity_base", "annualized_drift", mode="before")
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "value"))

    @field_validator("annualized_variance", mode="before")
    @classmethod
    def _val_var(cls, value: object) -> Decimal:
        return _val_non_neg_dec(value, "annualized_variance")

    @field_validator(
        "marginal_var_per_unit_sensitivity",
        "marginal_es_per_unit_sensitivity",
        "component_var_base",
        "component_es_base",
        mode="before",
    )
    @classmethod
    def _val_opt_signed(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _val_strict_dec(value, getattr(info, "field_name", "value"))


class PartitionAllocationResidual(BaseModel):
    """Reconciliation diagnostic showing Component VaR/ES sum vs portfolio risk per granularity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    component_kind: PortfolioComponentKind
    component_count: int
    component_es_sum: Decimal | None = None
    es_residual: Decimal | None = None
    component_var_sum: Decimal | None = None
    var_residual: Decimal | None = None
    is_exhaustive_partition: bool

    @field_validator("component_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> PortfolioComponentKind:
        return _val_component_kind(value)

    @field_validator("component_count", mode="before")
    @classmethod
    def _val_count(cls, value: object) -> int:
        return _validate_strict_int(value, "component_count", minimum=0)

    @field_validator("component_es_sum", "component_var_sum", mode="before")
    @classmethod
    def _val_opt_signed(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _val_strict_dec(value, getattr(info, "field_name", "value"))

    @field_validator("es_residual", "var_residual", mode="before")
    @classmethod
    def _val_opt_non_neg(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _val_non_neg_dec(value, getattr(info, "field_name", "value"))

    @field_validator("is_exhaustive_partition", mode="before")
    @classmethod
    def _val_exh(cls, value: object) -> bool:
        return _validate_strict_bool(value, "is_exhaustive_partition")


class PortfolioRiskRunResult(BaseModel):
    """Comprehensive Phase 9.5 portfolio VaR, Expected Shortfall, and attribution output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: PortfolioRiskSummary
    baseline_valuation: PortfolioValuation
    baseline_theoretical_total_base: Decimal
    horizon_years_vol: Decimal
    horizon_years_calendar: Decimal
    quantile_method: EmpiricalQuantileMethod | None = None
    sample_size: int | None = None
    tail_effective_weight: Decimal | None = None
    scenario_losses_base: tuple[Decimal, ...] | None = None
    mc_mean_pnl_base: Decimal | None = None
    mc_standard_error_base: Decimal | None = None
    mc_effective_paths: int | None = None
    mc_independent_units: int | None = None
    mc_event_times_years: tuple[Decimal, ...] | None = None
    mc_factor_rank: int | None = None
    factor_sensitivities: tuple[PortfolioFactorSensitivity, ...] = ()
    partition_residuals: tuple[PartitionAllocationResidual, ...] = ()
    primary_attribution_kind: PortfolioComponentKind

    @field_validator("baseline_theoretical_total_base", "mc_mean_pnl_base", mode="before")
    @classmethod
    def _val_signed_opt(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _val_strict_dec(value, getattr(info, "field_name", "value"))

    @field_validator("horizon_years_vol", "horizon_years_calendar", mode="before")
    @classmethod
    def _val_non_neg_req(cls, value: object, info: object) -> Decimal:
        return _val_non_neg_dec(value, getattr(info, "field_name", "value"))

    @field_validator("tail_effective_weight", "mc_standard_error_base", mode="before")
    @classmethod
    def _val_non_neg_opt(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _val_non_neg_dec(value, getattr(info, "field_name", "value"))

    @field_validator("quantile_method", mode="before")
    @classmethod
    def _val_qm_opt(cls, value: object) -> EmpiricalQuantileMethod | None:
        if value is None:
            return None
        return _val_quantile_method(value)

    @field_validator(
        "sample_size",
        "mc_effective_paths",
        "mc_independent_units",
        "mc_factor_rank",
        mode="before",
    )
    @classmethod
    def _val_opt_ints(cls, value: object, info: object) -> int | None:
        if value is None:
            return None
        min_v = 0 if getattr(info, "field_name", "") == "mc_factor_rank" else 1
        return _validate_strict_int(value, getattr(info, "field_name", "int"), minimum=min_v)

    @field_validator("scenario_losses_base", mode="before")
    @classmethod
    def _val_losses_opt(cls, value: object) -> tuple[Decimal, ...] | None:
        if value is None:
            return None
        items = _val_seq(value, "scenario_losses_base")
        if len(items) > MAX_ALIGNED_OBSERVATIONS:
            raise RiskResourceLimitError(
                f"scenario_losses_base length ({len(items)}) exceeds maximum "
                f"({MAX_ALIGNED_OBSERVATIONS})."
            )
        return tuple(_val_strict_dec(v, f"scenario_losses_base[{i}]") for i, v in enumerate(items))

    @field_validator("mc_event_times_years", mode="before")
    @classmethod
    def _val_mc_times_opt(cls, value: object) -> tuple[Decimal, ...] | None:
        if value is None:
            return None
        items = _val_seq(value, "mc_event_times_years")
        return tuple(_val_pos_dec(v, f"mc_event_times_years[{i}]") for i, v in enumerate(items))

    @field_validator("primary_attribution_kind", mode="before")
    @classmethod
    def _val_primary_kind(cls, value: object) -> PortfolioComponentKind:
        return _val_component_kind(value)

    @model_validator(mode="after")
    def _validate_run_invariants(self) -> PortfolioRiskRunResult:
        if self.summary.portfolio_id != self.baseline_valuation.portfolio_id:
            raise PortfolioConsistencyError(
                "summary.portfolio_id conflicts with baseline_valuation.portfolio_id."
            )
        if self.summary.base_currency != self.baseline_valuation.base_currency:
            raise PortfolioConsistencyError(
                "summary.base_currency conflicts with baseline_valuation.base_currency."
            )
        if (
            self.scenario_losses_base is not None
            and self.sample_size is not None
            and len(self.scenario_losses_base) != self.sample_size
        ):
            raise RiskConsistencyError(
                f"scenario_losses_base length ({len(self.scenario_losses_base)}) does not "
                f"match sample_size ({self.sample_size})."
            )
        if (
            self.mc_effective_paths is not None
            and self.sample_size is not None
            and self.mc_effective_paths != self.sample_size
        ):
            raise RiskConsistencyError(
                f"mc_effective_paths ({self.mc_effective_paths}) must equal sample_size "
                f"({self.sample_size})."
            )
        prec = _invariant_precision(self.horizon_years_vol, self.summary.horizon.volatility_years)
        with _invariant_validation_context(prec):
            tol = _exposure_math_tolerance(
                self.horizon_years_vol, reported_output=self.summary.horizon.volatility_years
            )
            if (self.horizon_years_vol - self.summary.horizon.volatility_years).copy_abs() > tol:
                raise RiskConsistencyError(
                    "horizon_years_vol disagrees with summary.horizon.volatility_years."
                )
        return self


__all__ = [
    "MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS",
    "MAX_PORTFOLIO_HISTORICAL_REVAL_OPS",
    "MAX_PORTFOLIO_MC_OP_BUDGET",
    "MAX_PORTFOLIO_MC_PATHS",
    "MAX_PORTFOLIO_MC_REVAL_OPS",
    "MAX_PORTFOLIO_MC_TIME_STEPS",
    "PartitionAllocationResidual",
    "PortfolioAttributionConfig",
    "PortfolioFactorDriftOverride",
    "PortfolioFactorSensitivity",
    "PortfolioHistoricalVarConfig",
    "PortfolioMonteCarloConfig",
    "PortfolioParametricVarConfig",
    "PortfolioRiskRunResult",
]

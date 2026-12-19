"""Immutable domain models for deterministic scenario analysis and Taylor P&L attribution."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import (
    OptionType,
    PositionDirection,
    RateShockUnit,
    RiskEstimationFlag,
    ShockMode,
)
from core.exceptions import (
    CurrencyMismatchError,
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
from core.models.result import CalculationAssumptions
from core.models.risk import (
    MAX_STRATEGY_RISK_LEGS,
    StrategyGreeksSummary,
    _validate_non_negative_risk_decimal,
    _validate_positive_risk_decimal,
    _validate_strict_bool,
    _validate_strict_risk_decimal,
)
from core.validators import validate_currency_code, validate_non_blank_text

MAX_SCENARIO_GRID_POINTS: int = 10_000
MAX_SCENARIO_AXIS_LENGTH: int = 10_000

CANONICAL_OMITTED_CROSS_TERMS: tuple[str, ...] = (
    "VANNA (d2V / dS dsigma)",
    "VOLGA (0.5 * d2V / dsigma2 * dsigma^2)",
    "CHARM (d2V / dS dt)",
    "VETA (d2V / dsigma dt)",
    "VERA (d2V / dr dsigma)",
    "SPEED_AND_HIGHER_ORDER_TERMS",
)


def _normalize_signed_zero(value: Decimal) -> Decimal:
    """Normalize signed zero Decimal('-0') into unsigned zero preserving scale."""
    return value.copy_abs() if value == Decimal("0") else value


def _validate_flag_sequence(value: object) -> tuple[object, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise RiskValidationError(
            "estimation_flags must be a sequence of RiskEstimationFlag items."
        )
    return tuple(value)


def _validate_shock_axis(
    value: object,
    field_name: str,
    *,
    min_exclusive: Decimal | None = None,
    min_inclusive: Decimal | None = None,
) -> tuple[Decimal, ...]:
    """Validate a non-empty, duplicate-free sequence of bounded shock axis Decimal values."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise RiskValidationError(f"{field_name} must be a non-empty sequence of Decimal values.")
    raw_items = tuple(value)
    if len(raw_items) == 0:
        raise RiskConsistencyError(f"{field_name} cannot be empty; at least 1 shock is required.")
    if len(raw_items) > MAX_SCENARIO_AXIS_LENGTH:
        raise RiskResourceLimitError(
            f"{field_name} length ({len(raw_items)}) exceeds maximum axis length "
            f"({MAX_SCENARIO_AXIS_LENGTH})."
        )

    validated: list[Decimal] = []
    seen: set[Decimal] = set()
    for idx, item in enumerate(raw_items):
        dec = _normalize_signed_zero(_validate_strict_risk_decimal(item, f"{field_name}[{idx}]"))
        if min_exclusive is not None and dec <= min_exclusive:
            raise RiskValidationError(
                f"{field_name}[{idx}] must be > {min_exclusive}; received {dec}."
            )
        if min_inclusive is not None and dec < min_inclusive:
            raise RiskValidationError(
                f"{field_name}[{idx}] must be >= {min_inclusive}; received {dec}."
            )
        if dec in seen:
            raise RiskConsistencyError(
                f"{field_name} contains duplicate shock value ({dec}); "
                "all scenario axis values must be distinct."
            )
        seen.add(dec)
        validated.append(dec)
    return tuple(validated)


class ScenarioShockSpec(BaseModel):
    """Explicit single-scenario multi-factor market shock specification.

    Unit & sign semantics:
    - `spot_shock_mode == ABSOLUTE`: additive currency change in underlying spot
      ($S_0 + \\Delta S$).
    - `spot_shock_mode == RELATIVE`: decimal fractional change ($S_0 (1 + \\delta_S)$, e.g.
      `-0.10` represents `-10%`; strictly `> -1` so shocked spot remains positive).
    - `vol_shock_mode == ABSOLUTE`: additive volatility shift ($\\sigma_0 + \\Delta \\sigma$,
      e.g. `0.05` means +5 percentage points of implied volatility).
    - `vol_shock_mode == RELATIVE`: proportional scaling ($\\sigma_0 (1 + \\delta_\\sigma)$,
      `>= -1`).
    - `rate_shock_unit == BASIS_POINTS`: rate shift in basis points (`dr = value / 10_000`).
    - `rate_shock_unit == DECIMAL`: direct decimal annual rate shift (`dr = value`).
    - `horizon_calendar_days`: non-negative forward calendar-time advancement in days under
      `ACT/365` (`dt = horizon_calendar_days / 365 >= 0`, decreasing `T_rem = T_0 - dt`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str = "scenario-custom"
    spot_shock_value: Decimal = Decimal("0")
    spot_shock_mode: ShockMode = ShockMode.ABSOLUTE
    vol_shock_value: Decimal = Decimal("0")
    vol_shock_mode: ShockMode = ShockMode.ABSOLUTE
    rate_shock_value: Decimal = Decimal("0")
    rate_shock_unit: RateShockUnit = RateShockUnit.BASIS_POINTS
    horizon_calendar_days: Decimal = Decimal("0")

    @field_validator("scenario_id", mode="before")
    @classmethod
    def _validate_scenario_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "scenario_id")

    @field_validator("spot_shock_value", "vol_shock_value", "rate_shock_value", mode="before")
    @classmethod
    def _validate_shock_values(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "shock_value")
        return _normalize_signed_zero(_validate_strict_risk_decimal(value, field_name))

    @field_validator("horizon_calendar_days", mode="before")
    @classmethod
    def _validate_horizon_days(cls, value: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_non_negative_risk_decimal(value, "horizon_calendar_days")
        )

    @model_validator(mode="after")
    def _validate_shock_mode_bounds(self) -> ScenarioShockSpec:
        if self.spot_shock_mode == ShockMode.RELATIVE and self.spot_shock_value <= Decimal("-1"):
            raise RiskValidationError(
                "Relative spot_shock_value must be strictly > -1 so shocked spot > 0; "
                f"received {self.spot_shock_value}."
            )
        if self.vol_shock_mode == ShockMode.RELATIVE and self.vol_shock_value < Decimal("-1"):
            raise RiskValidationError(
                "Relative vol_shock_value must be >= -1 so shocked volatility >= 0; "
                f"received {self.vol_shock_value}."
            )
        return self


class ShockedMarketAssumptions(BaseModel):
    """Explicit baseline and shocked market-state record across all strategy legs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_spot: Decimal
    shocked_spot: Decimal
    spot_delta: Decimal
    volatilities_baseline: tuple[Decimal, ...]
    volatilities_shocked: tuple[Decimal, ...]
    volatility_deltas: tuple[Decimal, ...]
    risk_free_rates_baseline: tuple[Decimal, ...]
    risk_free_rates_shocked: tuple[Decimal, ...]
    rate_delta: Decimal
    times_to_expiration_baseline: tuple[Decimal, ...]
    times_to_expiration_shocked: tuple[Decimal, ...]
    horizon_calendar_days: Decimal
    time_advancement_years: Decimal

    @field_validator("baseline_spot", "shocked_spot", mode="before")
    @classmethod
    def _validate_positive_spots(cls, value: object, info: object) -> Decimal:
        return _validate_positive_risk_decimal(value, getattr(info, "field_name", "spot"))

    @field_validator("spot_delta", "rate_delta", mode="before")
    @classmethod
    def _validate_signed_deltas(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "delta"))
        )

    @field_validator("horizon_calendar_days", "time_advancement_years", mode="before")
    @classmethod
    def _validate_non_negative_time(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_non_negative_risk_decimal(value, getattr(info, "field_name", "time"))
        )

    @field_validator(
        "volatilities_baseline",
        "volatilities_shocked",
        "times_to_expiration_baseline",
        "times_to_expiration_shocked",
        mode="before",
    )
    @classmethod
    def _validate_non_negative_tuple(cls, value: object, info: object) -> tuple[Decimal, ...]:
        field_name = getattr(info, "field_name", "values")
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError(f"{field_name} must be a non-empty sequence.")
        items = tuple(
            _normalize_signed_zero(_validate_non_negative_risk_decimal(v, f"{field_name}[{i}]"))
            for i, v in enumerate(value)
        )
        if len(items) == 0:
            raise RiskConsistencyError(f"{field_name} cannot be empty.")
        if len(items) > MAX_STRATEGY_RISK_LEGS:
            raise RiskResourceLimitError(
                f"{field_name} length ({len(items)}) exceeds maximum legs "
                f"({MAX_STRATEGY_RISK_LEGS})."
            )
        return items

    @field_validator(
        "volatility_deltas",
        "risk_free_rates_baseline",
        "risk_free_rates_shocked",
        mode="before",
    )
    @classmethod
    def _validate_signed_tuple(cls, value: object, info: object) -> tuple[Decimal, ...]:
        field_name = getattr(info, "field_name", "values")
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError(f"{field_name} must be a non-empty sequence.")
        items = tuple(
            _normalize_signed_zero(_validate_strict_risk_decimal(v, f"{field_name}[{i}]"))
            for i, v in enumerate(value)
        )
        if len(items) == 0:
            raise RiskConsistencyError(f"{field_name} cannot be empty.")
        if len(items) > MAX_STRATEGY_RISK_LEGS:
            raise RiskResourceLimitError(
                f"{field_name} length ({len(items)}) exceeds maximum legs "
                f"({MAX_STRATEGY_RISK_LEGS})."
            )
        return items

    @model_validator(mode="after")
    def _validate_assumptions_consistency(self) -> ShockedMarketAssumptions:
        n = len(self.volatilities_baseline)
        for name, seq in (
            ("volatilities_shocked", self.volatilities_shocked),
            ("volatility_deltas", self.volatility_deltas),
            ("risk_free_rates_baseline", self.risk_free_rates_baseline),
            ("risk_free_rates_shocked", self.risk_free_rates_shocked),
            ("times_to_expiration_baseline", self.times_to_expiration_baseline),
            ("times_to_expiration_shocked", self.times_to_expiration_shocked),
        ):
            if len(seq) != n:
                raise RiskConsistencyError(
                    f"ShockedMarketAssumptions length mismatch on '{name}': expected {n}, "
                    f"got {len(seq)}."
                )

        all_vals = [
            self.baseline_spot,
            self.shocked_spot,
            self.spot_delta,
            self.rate_delta,
            self.horizon_calendar_days,
            self.time_advancement_years,
            *self.volatilities_baseline,
            *self.volatilities_shocked,
            *self.volatility_deltas,
            *self.risk_free_rates_baseline,
            *self.risk_free_rates_shocked,
            *self.times_to_expiration_baseline,
            *self.times_to_expiration_shocked,
        ]
        prec = _invariant_precision(*all_vals)

        with _invariant_validation_context(prec):
            spot_expected = self.shocked_spot - self.baseline_spot
            spot_gap = (spot_expected - self.spot_delta).copy_abs()
            spot_bound = _safe_upper_add(
                _output_rounding_bound(self.shocked_spot),
                _output_rounding_bound(self.baseline_spot),
                _output_rounding_bound(self.spot_delta),
                _input_working_bound(spot_expected, prec),
            )
            if not (spot_gap.is_finite() and spot_bound.is_finite() and spot_gap <= spot_bound):
                raise RiskConsistencyError(
                    f"ShockedMarketAssumptions spot_delta ({self.spot_delta}) conflicts with "
                    f"shocked_spot - baseline_spot ({spot_expected})."
                )

            dt_expected = self.horizon_calendar_days / Decimal("365")
            dt_gap = (dt_expected - self.time_advancement_years).copy_abs()
            dt_bound = _safe_upper_add(
                _output_rounding_bound(self.time_advancement_years),
                _input_working_bound(dt_expected, prec),
                _input_working_bound(self.horizon_calendar_days, prec),
            )
            if not (dt_gap.is_finite() and dt_bound.is_finite() and dt_gap <= dt_bound):
                raise RiskConsistencyError(
                    f"ShockedMarketAssumptions time_advancement_years "
                    f"({self.time_advancement_years}) conflicts with horizon_calendar_days / 365."
                )

            for i in range(n):
                if self.times_to_expiration_shocked[i] > self.times_to_expiration_baseline[i]:
                    raise RiskConsistencyError(
                        f"Leg {i} shocked time_to_expiration "
                        f"({self.times_to_expiration_shocked[i]}) cannot exceed baseline "
                        f"({self.times_to_expiration_baseline[i]})."
                    )

                v_exp = self.volatilities_shocked[i] - self.volatilities_baseline[i]
                v_gap = (v_exp - self.volatility_deltas[i]).copy_abs()
                v_bound = _safe_upper_add(
                    _output_rounding_bound(self.volatilities_shocked[i]),
                    _output_rounding_bound(self.volatilities_baseline[i]),
                    _output_rounding_bound(self.volatility_deltas[i]),
                    _input_working_bound(v_exp, prec),
                )
                if not (v_gap.is_finite() and v_bound.is_finite() and v_gap <= v_bound):
                    raise RiskConsistencyError(
                        f"ShockedMarketAssumptions leg {i} volatility_deltas conflicts with "
                        "volatilities_shocked - volatilities_baseline."
                    )

                r_exp = self.risk_free_rates_shocked[i] - self.risk_free_rates_baseline[i]
                r_gap = (r_exp - self.rate_delta).copy_abs()
                r_bound = _safe_upper_add(
                    _output_rounding_bound(self.risk_free_rates_shocked[i]),
                    _output_rounding_bound(self.risk_free_rates_baseline[i]),
                    _output_rounding_bound(self.rate_delta),
                    _input_working_bound(r_exp, prec),
                )
                if not (r_gap.is_finite() and r_bound.is_finite() and r_gap <= r_bound):
                    raise RiskConsistencyError(
                        f"ShockedMarketAssumptions leg {i} rate_delta conflicts with "
                        "risk_free_rates_shocked - risk_free_rates_baseline."
                    )
        return self


class TaylorPnlAttributionResult(BaseModel):
    """Second-order Taylor P&L attribution derived from `StrategyGreeksSummary`.

    Formula & unit conventions:
    `estimated_pnl = delta_pnl + gamma_pnl + vega_pnl + theta_pnl + rho_pnl`, where:
    - `delta_pnl = net_delta * dS`
    - `gamma_pnl = 0.5 * net_gamma * (dS)^2`
    - `vega_pnl = sum_i(leg_i.vega * d_vol_i)` (`d_vol_i` in 1.00 decimal volatility units)
    - `theta_pnl = net_theta * (+dt)` (`dt = horizon_calendar_days / 365`, positive calendar shift)
    - `rho_pnl = net_rho * dr` (`dr` in 1.00 decimal rate units)
    All cross terms (Vanna, Volga, Charm, Veta, Vera) and higher-order derivatives are omitted.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_id: str
    underlying_asset_id: str
    currency: str
    scenario_id: str
    baseline_greeks: StrategyGreeksSummary
    shock: ScenarioShockSpec
    shocked_assumptions: ShockedMarketAssumptions
    delta_pnl: Decimal
    gamma_pnl: Decimal
    vega_pnl: Decimal
    theta_pnl: Decimal
    rho_pnl: Decimal
    total_estimated_pnl: Decimal
    omitted_cross_terms: tuple[str, ...] = CANONICAL_OMITTED_CROSS_TERMS
    approximation_limitations: str
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    assumptions: CalculationAssumptions

    @field_validator("strategy_id", "underlying_asset_id", "scenario_id", mode="before")
    @classmethod
    def _validate_texts(cls, value: object, info: object) -> str:
        return validate_non_blank_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("approximation_limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: object) -> str:
        return validate_non_blank_text(value, "approximation_limitations")

    @field_validator(
        "delta_pnl",
        "gamma_pnl",
        "vega_pnl",
        "theta_pnl",
        "rho_pnl",
        "total_estimated_pnl",
        mode="before",
    )
    @classmethod
    def _validate_pnl_decimals(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "pnl"))
        )

    @field_validator("omitted_cross_terms", mode="before")
    @classmethod
    def _validate_omitted_terms(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("omitted_cross_terms must be a non-empty sequence.")
        terms = tuple(validate_non_blank_text(item, "omitted_cross_term") for item in value)
        if len(terms) == 0:
            raise RiskConsistencyError(
                "omitted_cross_terms cannot be empty for Taylor P&L approximations."
            )
        return terms

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[object, ...]:
        return _validate_flag_sequence(value)

    @model_validator(mode="after")
    def _validate_attribution_invariants(self) -> TaylorPnlAttributionResult:
        if len(set(self.estimation_flags)) != len(self.estimation_flags):
            raise RiskConsistencyError("estimation_flags cannot contain duplicate entries.")
        if self.baseline_greeks.currency != self.currency:
            raise CurrencyMismatchError(
                f"baseline_greeks currency '{self.baseline_greeks.currency}' conflicts with "
                f"'{self.currency}'."
            )
        if self.baseline_greeks.strategy_id != self.strategy_id:
            raise RiskConsistencyError("TaylorPnlAttributionResult strategy_id mismatch.")
        if self.baseline_greeks.underlying_asset_id != self.underlying_asset_id:
            raise RiskConsistencyError("TaylorPnlAttributionResult underlying_asset_id mismatch.")

        terms = (self.delta_pnl, self.gamma_pnl, self.vega_pnl, self.theta_pnl, self.rho_pnl)
        prec = _invariant_precision(self.total_estimated_pnl, *terms)
        with _invariant_validation_context(prec):
            running = Decimal("0")
            bounds: list[Decimal] = [_output_rounding_bound(self.total_estimated_pnl)]
            for term in terms:
                running = running + term
                bounds.append(_output_rounding_bound(term))
                bounds.append(_input_working_bound(running, prec))
            gap = (running - self.total_estimated_pnl).copy_abs()
            bound = _safe_upper_add(*bounds)
            if not (gap.is_finite() and bound.is_finite() and gap <= bound):
                raise RiskConsistencyError(
                    f"Taylor total_estimated_pnl ({self.total_estimated_pnl}) conflicts with sum "
                    f"of components ({running}); gap={gap}, bound={bound}."
                )
        return self


class LegScenarioValuation(BaseModel):
    """Deterministic baseline and shocked valuation breakdown for one strategy leg."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    leg_index: int
    contract_id: str
    option_type: OptionType
    direction: PositionDirection
    quantity: Decimal
    multiplier: Decimal
    currency: str
    baseline_unit_price: Decimal
    shocked_unit_price: Decimal
    baseline_signed_value: Decimal
    shocked_signed_value: Decimal
    mark_to_model_pnl: Decimal
    baseline_time_to_expiration: Decimal
    remaining_time_to_expiration: Decimal
    settled_at_expiry: bool

    @field_validator("leg_index", mode="before")
    @classmethod
    def _validate_leg_index(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RiskValidationError("leg_index must be a non-negative integer (>= 0).")
        return value

    @field_validator("contract_id", mode="before")
    @classmethod
    def _validate_contract_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "contract_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("quantity", "multiplier", mode="before")
    @classmethod
    def _validate_pos(cls, value: object, info: object) -> Decimal:
        return _validate_positive_risk_decimal(value, getattr(info, "field_name", "value"))

    @field_validator(
        "baseline_unit_price",
        "shocked_unit_price",
        "baseline_time_to_expiration",
        "remaining_time_to_expiration",
        mode="before",
    )
    @classmethod
    def _validate_non_neg(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_non_negative_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator(
        "baseline_signed_value", "shocked_signed_value", "mark_to_model_pnl", mode="before"
    )
    @classmethod
    def _validate_signed(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("settled_at_expiry", mode="before")
    @classmethod
    def _validate_settled(cls, value: object) -> bool:
        return _validate_strict_bool(value, "settled_at_expiry")

    @model_validator(mode="after")
    def _validate_leg_scenario_invariants(self) -> LegScenarioValuation:
        if self.settled_at_expiry and self.remaining_time_to_expiration != Decimal("0"):
            raise RiskConsistencyError(
                "LegScenarioValuation with settled_at_expiry=True requires "
                "remaining_time_to_expiration == 0."
            )
        if not self.settled_at_expiry and self.remaining_time_to_expiration == Decimal("0"):
            raise RiskConsistencyError(
                "LegScenarioValuation with remaining_time_to_expiration == 0 must set "
                "settled_at_expiry=True."
            )
        if self.remaining_time_to_expiration > self.baseline_time_to_expiration:
            raise RiskConsistencyError(
                "Leg remaining_time_to_expiration cannot exceed baseline_time_to_expiration."
            )

        prec = _invariant_precision(
            self.baseline_signed_value, self.shocked_signed_value, self.mark_to_model_pnl
        )
        with _invariant_validation_context(prec):
            expected_pnl = self.shocked_signed_value - self.baseline_signed_value
            gap = (expected_pnl - self.mark_to_model_pnl).copy_abs()
            bound = _safe_upper_add(
                _output_rounding_bound(self.shocked_signed_value),
                _output_rounding_bound(self.baseline_signed_value),
                _output_rounding_bound(self.mark_to_model_pnl),
                _input_working_bound(expected_pnl, prec),
            )
            if not (gap.is_finite() and bound.is_finite() and gap <= bound):
                raise RiskConsistencyError(
                    f"Leg {self.leg_index} mark_to_model_pnl ({self.mark_to_model_pnl}) conflicts "
                    f"with shocked - baseline ({expected_pnl}); gap={gap}, bound={bound}."
                )
        return self


class ScenarioEvaluationResult(BaseModel):
    """Complete deterministic single-scenario valuation and optional Taylor attribution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    strategy_id: str
    underlying_asset_id: str
    currency: str
    shock: ScenarioShockSpec
    shocked_assumptions: ShockedMarketAssumptions
    baseline_theoretical_value: Decimal
    shocked_theoretical_value: Decimal
    mark_to_model_pnl: Decimal
    net_initial_cash_flow: Decimal
    inception_net_pnl: Decimal
    leg_valuations: tuple[LegScenarioValuation, ...]
    taylor_attribution: TaylorPnlAttributionResult | None = None
    higher_order_residual: Decimal | None = None
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    assumptions: CalculationAssumptions

    @field_validator("scenario_id", "strategy_id", "underlying_asset_id", mode="before")
    @classmethod
    def _validate_ids(cls, value: object, info: object) -> str:
        return validate_non_blank_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator(
        "baseline_theoretical_value",
        "shocked_theoretical_value",
        "mark_to_model_pnl",
        "net_initial_cash_flow",
        "inception_net_pnl",
        mode="before",
    )
    @classmethod
    def _validate_signed_totals(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("higher_order_residual", mode="before")
    @classmethod
    def _validate_optional_residual(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_signed_zero(_validate_strict_risk_decimal(value, "higher_order_residual"))

    @field_validator("leg_valuations", mode="before")
    @classmethod
    def _validate_legs(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("leg_valuations must be a non-empty sequence.")
        items = tuple(value)
        if len(items) == 0:
            raise RiskConsistencyError("ScenarioEvaluationResult must contain at least one leg.")
        if len(items) > MAX_STRATEGY_RISK_LEGS:
            raise RiskResourceLimitError(
                f"Scenario leg count ({len(items)}) exceeds maximum ({MAX_STRATEGY_RISK_LEGS})."
            )
        return items

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[object, ...]:
        return _validate_flag_sequence(value)

    @model_validator(mode="after")
    def _validate_scenario_invariants(self) -> ScenarioEvaluationResult:
        if len(set(self.estimation_flags)) != len(self.estimation_flags):
            raise RiskConsistencyError("estimation_flags cannot contain duplicate entries.")
        for idx, leg in enumerate(self.leg_valuations):
            if leg.leg_index != idx:
                raise RiskConsistencyError(
                    f"leg_valuations must have sequential indices (expected {idx}, "
                    f"got {leg.leg_index})."
                )
            if leg.currency != self.currency:
                raise CurrencyMismatchError(
                    f"Leg {idx} currency '{leg.currency}' conflicts with '{self.currency}'."
                )
        if len(self.shocked_assumptions.volatilities_baseline) != len(self.leg_valuations):
            raise RiskConsistencyError(
                "shocked_assumptions leg count must match leg_valuations count."
            )
        if (self.taylor_attribution is None) != (self.higher_order_residual is None):
            raise RiskConsistencyError(
                "higher_order_residual must be populated if and only if taylor_attribution is set."
            )
        if self.taylor_attribution is not None:
            if self.taylor_attribution.strategy_id != self.strategy_id:
                raise RiskConsistencyError(
                    "taylor_attribution.strategy_id conflicts with "
                    "ScenarioEvaluationResult.strategy_id."
                )
            if self.taylor_attribution.currency != self.currency:
                raise CurrencyMismatchError(
                    "taylor_attribution.currency conflicts with ScenarioEvaluationResult.currency."
                )
            if self.taylor_attribution.scenario_id != self.scenario_id:
                raise RiskConsistencyError(
                    "taylor_attribution.scenario_id conflicts with "
                    "ScenarioEvaluationResult.scenario_id."
                )
            if self.taylor_attribution.shock != self.shock:
                raise RiskConsistencyError(
                    "taylor_attribution.shock must match ScenarioEvaluationResult.shock."
                )
            if (
                self.taylor_attribution.baseline_greeks.spot_price
                != self.shocked_assumptions.baseline_spot
            ):
                raise RiskConsistencyError(
                    "taylor_attribution baseline spot_price conflicts with shocked_assumptions."
                )

        vals = [
            self.baseline_theoretical_value,
            self.shocked_theoretical_value,
            self.mark_to_model_pnl,
            self.net_initial_cash_flow,
            self.inception_net_pnl,
        ]
        if self.taylor_attribution is not None and self.higher_order_residual is not None:
            vals.extend((self.taylor_attribution.total_estimated_pnl, self.higher_order_residual))
        prec = _invariant_precision(*vals)

        with _invariant_validation_context(prec):
            mtm_expected = self.shocked_theoretical_value - self.baseline_theoretical_value
            mtm_gap = (mtm_expected - self.mark_to_model_pnl).copy_abs()
            mtm_bound = _safe_upper_add(
                _output_rounding_bound(self.shocked_theoretical_value),
                _output_rounding_bound(self.baseline_theoretical_value),
                _output_rounding_bound(self.mark_to_model_pnl),
                _input_working_bound(mtm_expected, prec),
            )
            if not (mtm_gap.is_finite() and mtm_bound.is_finite() and mtm_gap <= mtm_bound):
                raise RiskConsistencyError(
                    f"mark_to_model_pnl ({self.mark_to_model_pnl}) conflicts with "
                    f"shocked - baseline ({mtm_expected})."
                )

            inc_expected = self.shocked_theoretical_value + self.net_initial_cash_flow
            inc_gap = (inc_expected - self.inception_net_pnl).copy_abs()
            inc_bound = _safe_upper_add(
                _output_rounding_bound(self.shocked_theoretical_value),
                _output_rounding_bound(self.net_initial_cash_flow),
                _output_rounding_bound(self.inception_net_pnl),
                _input_working_bound(inc_expected, prec),
            )
            if not (inc_gap.is_finite() and inc_bound.is_finite() and inc_gap <= inc_bound):
                raise RiskConsistencyError(
                    f"inception_net_pnl ({self.inception_net_pnl}) conflicts with "
                    f"shocked + CF0 ({inc_expected})."
                )

            if self.taylor_attribution is not None and self.higher_order_residual is not None:
                res_expected = self.mark_to_model_pnl - self.taylor_attribution.total_estimated_pnl
                res_gap = (res_expected - self.higher_order_residual).copy_abs()
                res_bound = _safe_upper_add(
                    _output_rounding_bound(self.mark_to_model_pnl),
                    _output_rounding_bound(self.taylor_attribution.total_estimated_pnl),
                    _output_rounding_bound(self.higher_order_residual),
                    _input_working_bound(res_expected, prec),
                )
                if not (res_gap.is_finite() and res_bound.is_finite() and res_gap <= res_bound):
                    raise RiskConsistencyError(
                        "higher_order_residual conflicts with mark_to_model_pnl - "
                        "taylor_attribution.total_estimated_pnl."
                    )
        return self


class ScenarioGridSpec(BaseModel):
    """Multi-factor deterministic scenario grid specification with pre-allocation bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grid_id: str = "scenario-grid"
    spot_shocks: tuple[Decimal, ...]
    spot_shock_mode: ShockMode = ShockMode.RELATIVE
    vol_shocks: tuple[Decimal, ...] = (Decimal("0"),)
    vol_shock_mode: ShockMode = ShockMode.ABSOLUTE
    rate_shocks: tuple[Decimal, ...] = (Decimal("0"),)
    rate_shock_unit: RateShockUnit = RateShockUnit.BASIS_POINTS
    horizon_calendar_days_list: tuple[Decimal, ...] = (Decimal("0"),)

    @field_validator("grid_id", mode="before")
    @classmethod
    def _validate_grid_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "grid_id")

    @field_validator("spot_shocks", "vol_shocks", "rate_shocks", mode="before")
    @classmethod
    def _validate_axes_basic(cls, value: object, info: object) -> tuple[Decimal, ...]:
        return _validate_shock_axis(value, getattr(info, "field_name", "axis"))

    @field_validator("horizon_calendar_days_list", mode="before")
    @classmethod
    def _validate_horizon_axis(cls, value: object) -> tuple[Decimal, ...]:
        return _validate_shock_axis(value, "horizon_calendar_days_list", min_inclusive=Decimal("0"))

    @model_validator(mode="after")
    def _validate_grid_bounds(self) -> ScenarioGridSpec:
        if self.spot_shock_mode == ShockMode.RELATIVE:
            for idx, val in enumerate(self.spot_shocks):
                if val <= Decimal("-1"):
                    raise RiskValidationError(
                        f"Relative spot_shocks[{idx}] must be > -1; received {val}."
                    )
        if self.vol_shock_mode == ShockMode.RELATIVE:
            for idx, val in enumerate(self.vol_shocks):
                if val < Decimal("-1"):
                    raise RiskValidationError(
                        f"Relative vol_shocks[{idx}] must be >= -1; received {val}."
                    )

        total = (
            len(self.spot_shocks)
            * len(self.vol_shocks)
            * len(self.rate_shocks)
            * len(self.horizon_calendar_days_list)
        )
        if total > MAX_SCENARIO_GRID_POINTS:
            raise RiskResourceLimitError(
                f"ScenarioGridSpec Cartesian product ({total} scenarios) exceeds maximum "
                f"supported grid limit ({MAX_SCENARIO_GRID_POINTS})."
            )
        return self

    @property
    def total_points(self) -> int:
        """Return exact Cartesian combination count across all four factor axes."""
        return (
            len(self.spot_shocks)
            * len(self.vol_shocks)
            * len(self.rate_shocks)
            * len(self.horizon_calendar_days_list)
        )


class ScenarioGridResult(BaseModel):
    """Immutable multi-factor scenario grid valuation envelope and extrema summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grid_id: str
    strategy_id: str
    underlying_asset_id: str
    currency: str
    grid_spec: ScenarioGridSpec
    baseline_spot: Decimal
    baseline_theoretical_value: Decimal
    net_initial_cash_flow: Decimal
    point_count: int
    points: tuple[ScenarioEvaluationResult, ...]
    worst_case_scenario_id: str
    worst_case_mtm_pnl: Decimal
    best_case_scenario_id: str
    best_case_mtm_pnl: Decimal
    assumptions: CalculationAssumptions
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())

    @field_validator(
        "grid_id",
        "strategy_id",
        "underlying_asset_id",
        "worst_case_scenario_id",
        "best_case_scenario_id",
        mode="before",
    )
    @classmethod
    def _validate_texts(cls, value: object, info: object) -> str:
        return validate_non_blank_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("baseline_spot", mode="before")
    @classmethod
    def _validate_spot(cls, value: object) -> Decimal:
        return _validate_positive_risk_decimal(value, "baseline_spot")

    @field_validator(
        "baseline_theoretical_value",
        "net_initial_cash_flow",
        "worst_case_mtm_pnl",
        "best_case_mtm_pnl",
        mode="before",
    )
    @classmethod
    def _validate_decimals(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_risk_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("point_count", mode="before")
    @classmethod
    def _validate_point_count(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RiskValidationError("point_count must be a positive integer (>= 1).")
        if value > MAX_SCENARIO_GRID_POINTS:
            raise RiskResourceLimitError(
                f"point_count ({value}) exceeds maximum grid limit ({MAX_SCENARIO_GRID_POINTS})."
            )
        return value

    @field_validator("points", mode="before")
    @classmethod
    def _validate_points_seq(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise RiskValidationError("points must be a non-empty sequence.")
        items = tuple(value)
        if len(items) == 0:
            raise RiskConsistencyError("ScenarioGridResult must contain at least one point.")
        if len(items) > MAX_SCENARIO_GRID_POINTS:
            raise RiskResourceLimitError(
                f"points length ({len(items)}) exceeds maximum grid limit "
                f"({MAX_SCENARIO_GRID_POINTS})."
            )
        return items

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[object, ...]:
        return _validate_flag_sequence(value)

    @model_validator(mode="after")
    def _validate_grid_result_invariants(self) -> ScenarioGridResult:
        if len(set(self.estimation_flags)) != len(self.estimation_flags):
            raise RiskConsistencyError("estimation_flags cannot contain duplicate entries.")
        if self.point_count != len(self.points) or self.point_count != self.grid_spec.total_points:
            raise RiskConsistencyError(
                f"point_count ({self.point_count}) must match len(points) ({len(self.points)}) "
                f"and grid_spec.total_points ({self.grid_spec.total_points})."
            )

        seen_ids: set[str] = set()
        worst_pt = min(self.points, key=lambda p: p.mark_to_model_pnl)
        best_pt = max(self.points, key=lambda p: p.mark_to_model_pnl)

        for pt in self.points:
            if pt.scenario_id in seen_ids:
                raise RiskConsistencyError(
                    f"Duplicate scenario_id '{pt.scenario_id}' in ScenarioGridResult."
                )
            seen_ids.add(pt.scenario_id)
            if pt.currency != self.currency:
                raise CurrencyMismatchError(
                    f"Point '{pt.scenario_id}' currency '{pt.currency}' conflicts with "
                    f"'{self.currency}'."
                )
            if pt.strategy_id != self.strategy_id:
                raise RiskConsistencyError(
                    f"Point '{pt.scenario_id}' strategy_id '{pt.strategy_id}' conflicts with "
                    f"'{self.strategy_id}'."
                )

        if (
            self.worst_case_scenario_id != worst_pt.scenario_id
            or self.worst_case_mtm_pnl != worst_pt.mark_to_model_pnl
        ):
            raise RiskConsistencyError(
                "ScenarioGridResult worst-case summary conflicts with minimum mark_to_model_pnl."
            )
        if (
            self.best_case_scenario_id != best_pt.scenario_id
            or self.best_case_mtm_pnl != best_pt.mark_to_model_pnl
        ):
            raise RiskConsistencyError(
                "ScenarioGridResult best-case summary conflicts with maximum mark_to_model_pnl."
            )
        return self


__all__ = [
    "CANONICAL_OMITTED_CROSS_TERMS",
    "MAX_SCENARIO_AXIS_LENGTH",
    "MAX_SCENARIO_GRID_POINTS",
    "LegScenarioValuation",
    "ScenarioEvaluationResult",
    "ScenarioGridResult",
    "ScenarioGridSpec",
    "ScenarioShockSpec",
    "ShockedMarketAssumptions",
    "TaylorPnlAttributionResult",
]

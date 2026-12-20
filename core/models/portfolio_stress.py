"""Immutable domain models and resource bounds for Phase 9.6 portfolio stress testing."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import (
    DataQualityStatus,
    HistoricalReplayCoverage,
    OptionType,
    PortfolioValuationMethod,
    PositionDirection,
    ReverseStressStatus,
    RiskEstimationFlag,
    RiskFactorType,
    StressScenarioCategory,
)
from core.exceptions import (
    PortfolioConsistencyError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
    RiskConsistencyError,
)
from core.models.covariance import RiskFactorKey
from core.models.greeks import _invariant_precision, _invariant_validation_context
from core.models.portfolio import (
    MAX_PORTFOLIO_SIGNIFICAND_DIGITS,
    PortfolioScenarioResult,
    _assert_close_decimal,
    _exposure_math_tolerance,
    _normalize_signed_zero,
    _validate_currency,
    _validate_flag_tuple,
    _validate_strict_bool,
    _validate_strict_int,
    _validate_text,
    _validate_ts,
)
from core.models.result import CalculationAssumptions
from core.validators import (
    coerce_strict_decimal,
    validate_non_negative_decimal,
    validate_positive_decimal,
)

MAX_STRESS_SCENARIOS_PER_BATCH: int = 100
MAX_STRESS_SHOCKS_PER_SCENARIO: int = 250
MAX_STRESS_REVALUATIONS: int = 50_000
MAX_STRESS_SENSITIVITY_GRID_POINTS: int = 25
MAX_REVERSE_STRESS_ITERATIONS: int = 80
MAX_REVERSE_STRESS_SCAN_POINTS: int = 41
MAX_STRESS_COMPUTE_OPS: int = 100_000

_ZERO = Decimal("0")
_ONE = Decimal("1")
_MAX_ABS_LOG_RETURN_SHOCK = Decimal("20")
_MIN_IV_CHANGE_SHOCK = Decimal("-5")
_MAX_IV_CHANGE_SHOCK = Decimal("10")
_MIN_RATE_CHANGE_SHOCK = Decimal("-1")
_MAX_RATE_CHANGE_SHOCK = Decimal("2")


def _check_sig(value: Decimal, field_name: str) -> Decimal:
    digits = len(value.as_tuple().digits)
    if digits > MAX_PORTFOLIO_SIGNIFICAND_DIGITS:
        raise PortfolioResourceLimitError(
            f"{field_name} significand length ({digits} digits) exceeds maximum supported "
            f"precision ({MAX_PORTFOLIO_SIGNIFICAND_DIGITS} digits)."
        )
    return value


def _val_strict_dec(value: object, field_name: str) -> Decimal:
    return _normalize_signed_zero(_check_sig(coerce_strict_decimal(value, field_name), field_name))


def _val_pos_dec(value: object, field_name: str) -> Decimal:
    return _normalize_signed_zero(
        _check_sig(validate_positive_decimal(value, field_name), field_name)
    )


def _val_non_neg_dec(value: object, field_name: str) -> Decimal:
    return _normalize_signed_zero(
        _check_sig(validate_non_negative_decimal(value, field_name), field_name)
    )


def _val_seq(value: object, field_name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise PortfolioValidationError(f"{field_name} must be a sequence.")
    return tuple(value)


def _val_category_enum(value: object) -> StressScenarioCategory:
    if isinstance(value, StressScenarioCategory):
        return value
    if isinstance(value, str):
        try:
            return StressScenarioCategory(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"category must be a valid StressScenarioCategory; received {value!r}."
            ) from exc
    raise PortfolioValidationError("category must be a StressScenarioCategory enum member.")


def _val_method_enum(value: object) -> PortfolioValuationMethod:
    if isinstance(value, PortfolioValuationMethod):
        return value
    if isinstance(value, str):
        try:
            return PortfolioValuationMethod(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"valuation_method must be a valid PortfolioValuationMethod; received {value!r}."
            ) from exc
    raise PortfolioValidationError(
        "valuation_method must be a PortfolioValuationMethod enum member."
    )


def _val_quality_enum(value: object, field_name: str = "data_quality") -> DataQualityStatus:
    if isinstance(value, DataQualityStatus):
        return value
    if isinstance(value, str):
        try:
            return DataQualityStatus(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"{field_name} must be a valid DataQualityStatus; received {value!r}."
            ) from exc
    raise PortfolioValidationError(f"{field_name} must be a DataQualityStatus enum member.")


def _val_replay_coverage_enum(value: object) -> HistoricalReplayCoverage:
    if isinstance(value, HistoricalReplayCoverage):
        return value
    if isinstance(value, str):
        try:
            return HistoricalReplayCoverage(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"replay_coverage must be a valid HistoricalReplayCoverage; received {value!r}."
            ) from exc
    raise PortfolioValidationError(
        "replay_coverage must be a HistoricalReplayCoverage enum member."
    )


def _val_reverse_status_enum(value: object) -> ReverseStressStatus:
    if isinstance(value, ReverseStressStatus):
        return value
    if isinstance(value, str):
        try:
            return ReverseStressStatus(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"status must be a valid ReverseStressStatus; received {value!r}."
            ) from exc
    raise PortfolioValidationError("status must be a ReverseStressStatus enum member.")


class StressFactorShock(BaseModel):
    """Canonical risk-factor stress shock preserving exact Phase 9.3 units and target identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    factor: RiskFactorKey
    shock_value: Decimal
    contract_id: str | None = None
    description: str | None = None

    @field_validator("shock_value", mode="before")
    @classmethod
    def _val_shock(cls, value: object) -> Decimal:
        return _val_strict_dec(value, "shock_value")

    @field_validator("contract_id", "description", mode="before")
    @classmethod
    def _val_opt_texts(cls, value: object, info: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, getattr(info, "field_name", "text"))

    @model_validator(mode="after")
    def _val_units_and_bounds(self) -> StressFactorShock:
        ft = self.factor.factor_type
        if self.contract_id is not None and ft != RiskFactorType.IMPLIED_VOL_CHANGE:
            raise PortfolioConsistencyError(
                "contract_id override on StressFactorShock is supported only for "
                f"IMPLIED_VOL_CHANGE factors; received '{ft.value}'."
            )
        if ft in (RiskFactorType.SPOT_LOG_RETURN, RiskFactorType.FX_LOG_RETURN):
            if self.shock_value.copy_abs() > _MAX_ABS_LOG_RETURN_SHOCK:
                raise PortfolioValidationError(
                    f"{ft.value} shock_value ({self.shock_value}) exceeds defensible log-return "
                    f"bound [-{_MAX_ABS_LOG_RETURN_SHOCK}, +{_MAX_ABS_LOG_RETURN_SHOCK}]."
                )
        elif ft == RiskFactorType.IMPLIED_VOL_CHANGE:
            if self.shock_value < _MIN_IV_CHANGE_SHOCK or self.shock_value > _MAX_IV_CHANGE_SHOCK:
                raise PortfolioValidationError(
                    f"IMPLIED_VOL_CHANGE shock_value ({self.shock_value}) must lie within "
                    f"[{_MIN_IV_CHANGE_SHOCK}, +{_MAX_IV_CHANGE_SHOCK}]."
                )
        else:
            # INTEREST_RATE_CHANGE
            if (
                self.shock_value < _MIN_RATE_CHANGE_SHOCK
                or self.shock_value > _MAX_RATE_CHANGE_SHOCK
            ):
                raise PortfolioValidationError(
                    f"INTEREST_RATE_CHANGE shock_value ({self.shock_value}) must lie within "
                    f"[{_MIN_RATE_CHANGE_SHOCK}, +{_MAX_RATE_CHANGE_SHOCK}]."
                )
        return self


class StressScenarioAssumptions(BaseModel):
    """Explicit valuation, cash, horizon, factor-handling, and liquidity assumptions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valuation_method: PortfolioValuationMethod = PortfolioValuationMethod.FULL_REVALUATION
    horizon_calendar_days: Decimal = _ZERO
    liquidity_slippage_penalty_base: Decimal = Decimal("0.00")
    include_cash_in_fx_risk: bool = True
    allow_unused_factors: bool = False
    allow_approximate_reference: bool = False
    notes: tuple[str, ...] = ()

    @field_validator("valuation_method", mode="before")
    @classmethod
    def _val_vm(cls, value: object) -> PortfolioValuationMethod:
        return _val_method_enum(value)

    @field_validator("horizon_calendar_days", "liquidity_slippage_penalty_base", mode="before")
    @classmethod
    def _val_non_neg(cls, value: object, info: object) -> Decimal:
        return _val_non_neg_dec(value, getattr(info, "field_name", "value"))

    @field_validator(
        "include_cash_in_fx_risk",
        "allow_unused_factors",
        "allow_approximate_reference",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("notes", mode="before")
    @classmethod
    def _val_notes(cls, value: object) -> tuple[str, ...]:
        items = _val_seq(value, "notes")
        return tuple(_validate_text(item, f"notes[{i}]") for i, item in enumerate(items))


class HistoricalCrisisMetadata(BaseModel):
    """Provenance, date window, and factor-completeness record for historical replay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    crisis_name: str
    crisis_start_date: date
    crisis_end_date: date
    source: str
    source_data_quality: DataQualityStatus = DataQualityStatus.VALID
    omitted_market_factors: tuple[RiskFactorKey, ...] = ()

    @field_validator("crisis_name", "source", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "text"))

    @field_validator("crisis_start_date", "crisis_end_date", mode="before")
    @classmethod
    def _val_dates(cls, value: object, info: object) -> date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            try:
                return date.fromisoformat(value.strip())
            except ValueError as exc:
                raise PortfolioValidationError(
                    f"{getattr(info, 'field_name', 'date')} must be a valid ISO date."
                ) from exc
        raise PortfolioValidationError(f"{getattr(info, 'field_name', 'date')} must be a date.")

    @field_validator("source_data_quality", mode="before")
    @classmethod
    def _val_q(cls, value: object) -> DataQualityStatus:
        return _val_quality_enum(value, "source_data_quality")

    @field_validator("omitted_market_factors", mode="before")
    @classmethod
    def _val_omitted(cls, value: object) -> tuple[object, ...]:
        return _val_seq(value, "omitted_market_factors")

    @model_validator(mode="after")
    def _val_historical_invariants(self) -> HistoricalCrisisMetadata:
        if self.crisis_end_date < self.crisis_start_date:
            raise PortfolioConsistencyError(
                f"crisis_end_date ({self.crisis_end_date}) cannot precede "
                f"crisis_start_date ({self.crisis_start_date})."
            )
        if len(set(self.omitted_market_factors)) != len(self.omitted_market_factors):
            raise PortfolioConsistencyError(
                "omitted_market_factors cannot contain duplicate RiskFactorKey entries."
            )
        return self


class PortfolioStressScenario(BaseModel):
    """Deterministic multi-factor portfolio stress scenario definition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    name: str
    category: StressScenarioCategory
    factor_shocks: tuple[StressFactorShock, ...] = ()
    assumptions: StressScenarioAssumptions = Field(default_factory=StressScenarioAssumptions)
    historical_metadata: HistoricalCrisisMetadata | None = None
    has_statistical_probability: bool = False

    @field_validator("scenario_id", "name", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("category", mode="before")
    @classmethod
    def _val_cat(cls, value: object) -> StressScenarioCategory:
        return _val_category_enum(value)

    @field_validator("has_statistical_probability", mode="before")
    @classmethod
    def _val_prob(cls, value: object) -> bool:
        return _validate_strict_bool(value, "has_statistical_probability")

    @field_validator("factor_shocks", mode="before")
    @classmethod
    def _val_shocks_seq(cls, value: object) -> tuple[object, ...]:
        items = _val_seq(value, "factor_shocks")
        if len(items) > MAX_STRESS_SHOCKS_PER_SCENARIO:
            raise PortfolioResourceLimitError(
                f"factor_shocks count ({len(items)}) exceeds MAX_STRESS_SHOCKS_PER_SCENARIO "
                f"({MAX_STRESS_SHOCKS_PER_SCENARIO})."
            )
        return items

    @model_validator(mode="after")
    def _val_scenario_invariants(self) -> PortfolioStressScenario:
        if self.has_statistical_probability:
            raise PortfolioConsistencyError(
                "Deterministic stress scenarios do not have calibrated statistical probabilities; "
                "has_statistical_probability must remain False."
            )
        if self.assumptions.valuation_method != PortfolioValuationMethod.FULL_REVALUATION:
            raise RiskConsistencyError(
                "PortfolioStressScenario primary evaluation requires valuation_method="
                "FULL_REVALUATION; enable allow_approximate_reference=True for an explicit "
                "auxiliary Taylor comparison alongside full revaluation."
            )
        if self.category == StressScenarioCategory.HISTORICAL:
            if self.historical_metadata is None:
                raise PortfolioConsistencyError(
                    "HISTORICAL stress scenario requires explicit historical_metadata."
                )
            if len(self.factor_shocks) == 0:
                raise PortfolioValidationError(
                    "HISTORICAL stress scenario requires at least 1 observed factor shock."
                )
        elif self.historical_metadata is not None:
            raise PortfolioConsistencyError(
                f"historical_metadata is only permitted for category='HISTORICAL', not "
                f"'{self.category.value}'."
            )

        if self.category == StressScenarioCategory.COMBINED and len(self.factor_shocks) < 2:
            raise PortfolioConsistencyError(
                "COMBINED stress scenario requires at least 2 factor shocks."
            )

        seen_keys: set[tuple[RiskFactorKey, str | None]] = set()
        for idx, sh in enumerate(self.factor_shocks):
            key = (sh.factor, sh.contract_id)
            if key in seen_keys:
                raise PortfolioConsistencyError(
                    f"Duplicate/contradictory StressFactorShock for ({sh.factor.label}, "
                    f"contract_id={sh.contract_id!r}) at factor_shocks[{idx}]."
                )
            seen_keys.add(key)

        if self.historical_metadata is not None and {sh.factor for sh in self.factor_shocks} & set(
            self.historical_metadata.omitted_market_factors
        ):
            raise PortfolioConsistencyError(
                "historical_metadata.omitted_market_factors cannot overlap factor_shocks."
            )
        return self


class StressScenarioSet(BaseModel):
    """Bounded, duplicate-free batch of portfolio stress scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    set_id: str
    scenarios: tuple[PortfolioStressScenario, ...]

    @field_validator("set_id", mode="before")
    @classmethod
    def _val_sid(cls, value: object) -> str:
        return _validate_text(value, "set_id")

    @field_validator("scenarios", mode="before")
    @classmethod
    def _val_seq_scens(cls, value: object) -> tuple[object, ...]:
        items = _val_seq(value, "scenarios")
        if len(items) == 0:
            raise PortfolioValidationError("StressScenarioSet requires at least 1 scenario.")
        if len(items) > MAX_STRESS_SCENARIOS_PER_BATCH:
            raise PortfolioResourceLimitError(
                f"Scenario count ({len(items)}) exceeds MAX_STRESS_SCENARIOS_PER_BATCH "
                f"({MAX_STRESS_SCENARIOS_PER_BATCH})."
            )
        return items

    @model_validator(mode="after")
    def _val_unique_ids(self) -> StressScenarioSet:
        seen: set[str] = set()
        for sc in self.scenarios:
            if sc.scenario_id in seen:
                raise PortfolioConsistencyError(
                    f"Duplicate scenario_id '{sc.scenario_id}' in StressScenarioSet "
                    f"'{self.set_id}'."
                )
            seen.add(sc.scenario_id)
        return self


class StressPositionOutcome(BaseModel):
    """Per-position full-revaluation stress outcome distinguishing MTM and unrealized P&L."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_position_id: str
    option_position_id: str
    parent_strategy_id: str | None = None
    contract_id: str
    underlying_asset_id: str
    currency: str
    option_type: OptionType
    direction: PositionDirection
    quantity: Decimal
    multiplier: Decimal
    settled_at_expiry: bool
    applied_vol_shock: Decimal
    net_initial_cash_flow_local: Decimal
    current_market_value_local: Decimal
    baseline_theoretical_value_local: Decimal
    stressed_value_local: Decimal
    stress_mtm_pnl_local: Decimal
    unrealized_pnl_baseline_local: Decimal
    unrealized_pnl_stressed_local: Decimal
    fx_rate_baseline: Decimal
    fx_rate_shocked: Decimal
    baseline_theoretical_value_base: Decimal
    stressed_value_base: Decimal
    stress_mtm_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal
    linear_delta_taylor_pnl_base: Decimal | None = None
    nonlinear_convexity_impact_base: Decimal | None = None

    @field_validator(
        "portfolio_position_id",
        "option_position_id",
        "contract_id",
        "underlying_asset_id",
        mode="before",
    )
    @classmethod
    def _val_req_texts(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "text"))

    @field_validator("parent_strategy_id", mode="before")
    @classmethod
    def _val_opt_parent(cls, value: object) -> str | None:
        return None if value is None else _validate_text(value, "parent_strategy_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("quantity", "multiplier", "fx_rate_baseline", "fx_rate_shocked", mode="before")
    @classmethod
    def _val_pos_fields(cls, value: object, info: object) -> Decimal:
        return _val_pos_dec(value, getattr(info, "field_name", "value"))

    @field_validator(
        "applied_vol_shock",
        "net_initial_cash_flow_local",
        "current_market_value_local",
        "baseline_theoretical_value_local",
        "stressed_value_local",
        "stress_mtm_pnl_local",
        "unrealized_pnl_baseline_local",
        "unrealized_pnl_stressed_local",
        "baseline_theoretical_value_base",
        "stressed_value_base",
        "stress_mtm_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_signed_fields(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "value"))

    @field_validator(
        "linear_delta_taylor_pnl_base", "nonlinear_convexity_impact_base", mode="before"
    )
    @classmethod
    def _val_opt_signed(cls, value: object, info: object) -> Decimal | None:
        return (
            None if value is None else _val_strict_dec(value, getattr(info, "field_name", "value"))
        )

    @field_validator("settled_at_expiry", mode="before")
    @classmethod
    def _val_settled(cls, value: object) -> bool:
        return _validate_strict_bool(value, "settled_at_expiry")

    @model_validator(mode="after")
    def _val_pos_decomp(self) -> StressPositionOutcome:
        prec = _invariant_precision(
            self.local_mtm_pnl_in_base,
            self.fx_translation_pnl_base,
            self.fx_mtm_cross_pnl_base,
            self.stress_mtm_pnl_base,
        )
        with _invariant_validation_context(prec):
            exp_tot = (
                self.local_mtm_pnl_in_base
                + self.fx_translation_pnl_base
                + self.fx_mtm_cross_pnl_base
            )
        _assert_close_decimal(
            self.stress_mtm_pnl_base,
            exp_tot,
            _exposure_math_tolerance(
                self.local_mtm_pnl_in_base,
                self.fx_translation_pnl_base,
                self.fx_mtm_cross_pnl_base,
                reported_output=self.stress_mtm_pnl_base,
            ),
            "StressPositionOutcome local+FX+cross decomposition",
        )
        return self


class StressStrategyOutcome(BaseModel):
    """Per-strategy stress outcome aggregating active member legs without double counting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_strategy_id: str
    strategy_id: str
    underlying_asset_id: str
    currency: str
    leg_outcomes: tuple[StressPositionOutcome, ...]
    baseline_theoretical_value_local: Decimal
    stressed_value_local: Decimal
    stress_mtm_pnl_local: Decimal
    fx_rate_baseline: Decimal
    fx_rate_shocked: Decimal
    baseline_theoretical_value_base: Decimal
    stressed_value_base: Decimal
    stress_mtm_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal
    linear_delta_taylor_pnl_base: Decimal | None = None
    nonlinear_convexity_impact_base: Decimal | None = None

    @field_validator("portfolio_strategy_id", "strategy_id", "underlying_asset_id", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "text"))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("fx_rate_baseline", "fx_rate_shocked", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: object) -> Decimal:
        return _val_pos_dec(value, getattr(info, "field_name", "fx"))

    @field_validator(
        "baseline_theoretical_value_local",
        "stressed_value_local",
        "stress_mtm_pnl_local",
        "baseline_theoretical_value_base",
        "stressed_value_base",
        "stress_mtm_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "value"))

    @field_validator(
        "linear_delta_taylor_pnl_base", "nonlinear_convexity_impact_base", mode="before"
    )
    @classmethod
    def _val_opt_signed(cls, value: object, info: object) -> Decimal | None:
        return (
            None if value is None else _val_strict_dec(value, getattr(info, "field_name", "value"))
        )

    @model_validator(mode="after")
    def _val_strat_sum(self) -> StressStrategyOutcome:
        if not self.leg_outcomes:
            raise PortfolioConsistencyError(
                "StressStrategyOutcome requires >= 1 active leg_outcome."
            )
        prec = _invariant_precision(
            self.stress_mtm_pnl_base, *(leg.stress_mtm_pnl_base for leg in self.leg_outcomes)
        )
        with _invariant_validation_context(prec):
            exp = sum((leg.stress_mtm_pnl_base for leg in self.leg_outcomes), _ZERO)
        _assert_close_decimal(
            self.stress_mtm_pnl_base,
            exp,
            _exposure_math_tolerance(
                *(leg.stress_mtm_pnl_base for leg in self.leg_outcomes),
                reported_output=self.stress_mtm_pnl_base,
            ),
            "StressStrategyOutcome.stress_mtm_pnl_base vs sum(leg_outcomes)",
        )
        return self


class StressAssetOutcome(BaseModel):
    """Per-underlying asset aggregated stress valuation outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset_id: str
    symbol: str
    local_currency: str
    baseline_spot: Decimal
    shocked_spot: Decimal
    spot_log_return_applied: Decimal
    fx_rate_baseline: Decimal
    fx_rate_shocked: Decimal
    baseline_theoretical_value_local: Decimal
    stressed_value_local: Decimal
    stress_mtm_pnl_local: Decimal
    baseline_theoretical_value_base: Decimal
    stressed_value_base: Decimal
    stress_mtm_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal

    @field_validator("asset_id", "symbol", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "text"))

    @field_validator("local_currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return _validate_currency(value, "local_currency")

    @field_validator(
        "baseline_spot", "shocked_spot", "fx_rate_baseline", "fx_rate_shocked", mode="before"
    )
    @classmethod
    def _val_pos(cls, value: object, info: object) -> Decimal:
        return _val_pos_dec(value, getattr(info, "field_name", "val"))

    @field_validator(
        "spot_log_return_applied",
        "baseline_theoretical_value_local",
        "stressed_value_local",
        "stress_mtm_pnl_local",
        "baseline_theoretical_value_base",
        "stressed_value_base",
        "stress_mtm_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "val"))


class StressCurrencyOutcome(BaseModel):
    """Per-currency aggregated stress valuation distinguishing options and cash FX effects."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    fx_rate_baseline: Decimal
    fx_rate_shocked: Decimal
    option_baseline_local: Decimal
    option_stressed_local: Decimal
    cash_balance_local: Decimal
    cash_fx_included: bool
    cash_fx_pnl_base: Decimal
    total_baseline_base: Decimal
    total_stressed_base: Decimal
    total_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("fx_rate_baseline", "fx_rate_shocked", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: object) -> Decimal:
        return _val_pos_dec(value, getattr(info, "field_name", "fx"))

    @field_validator("cash_fx_included", mode="before")
    @classmethod
    def _val_cfx(cls, value: object) -> bool:
        return _validate_strict_bool(value, "cash_fx_included")

    @field_validator(
        "option_baseline_local",
        "option_stressed_local",
        "cash_balance_local",
        "cash_fx_pnl_base",
        "total_baseline_base",
        "total_stressed_base",
        "total_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "val"))


class StressPortfolioSummary(BaseModel):
    """Top-level reconciled portfolio stress P&L and valuation comparison summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    scenario_name: str
    portfolio_id: str
    base_currency: str
    category: StressScenarioCategory
    valuation_method: PortfolioValuationMethod
    valuation_timestamp: datetime
    has_statistical_probability: bool = False
    baseline_current_market_equity_base: Decimal
    baseline_theoretical_total_base: Decimal
    stressed_total_base: Decimal
    portfolio_mtm_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal
    cash_fx_pnl_base: Decimal
    liquidity_slippage_penalty_base: Decimal
    total_stressed_pnl_base: Decimal
    percentage_change_on_theoretical_baseline: Decimal | None = None
    approximate_taylor_pnl_base: Decimal | None = None
    omitted_cross_terms: tuple[str, ...] = ()
    replay_coverage: HistoricalReplayCoverage | None = None
    unshocked_active_factors: tuple[RiskFactorKey, ...] = ()
    ignored_unheld_factors: tuple[RiskFactorKey, ...] = ()
    covariance_z_scores: tuple[tuple[str, Decimal | None], ...] = ()
    scenario_result: PortfolioScenarioResult | None = None
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    assumptions: CalculationAssumptions

    @field_validator("scenario_id", "scenario_name", "portfolio_id", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "text"))

    @field_validator("base_currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return _validate_currency(value, "base_currency")

    @field_validator("category", mode="before")
    @classmethod
    def _val_cat(cls, value: object) -> StressScenarioCategory:
        return _val_category_enum(value)

    @field_validator("valuation_method", mode="before")
    @classmethod
    def _val_vm(cls, value: object) -> PortfolioValuationMethod:
        return _val_method_enum(value)

    @field_validator("valuation_timestamp", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return _validate_ts(value, "valuation_timestamp")

    @field_validator("has_statistical_probability", mode="before")
    @classmethod
    def _val_prob(cls, value: object) -> bool:
        return _validate_strict_bool(value, "has_statistical_probability")

    @field_validator(
        "baseline_current_market_equity_base",
        "baseline_theoretical_total_base",
        "stressed_total_base",
        "portfolio_mtm_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        "cash_fx_pnl_base",
        "total_stressed_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "val"))

    @field_validator("liquidity_slippage_penalty_base", mode="before")
    @classmethod
    def _val_non_neg(cls, value: object) -> Decimal:
        return _val_non_neg_dec(value, "liquidity_slippage_penalty_base")

    @field_validator(
        "percentage_change_on_theoretical_baseline", "approximate_taylor_pnl_base", mode="before"
    )
    @classmethod
    def _val_opt_signed(cls, value: object, info: object) -> Decimal | None:
        return None if value is None else _val_strict_dec(value, getattr(info, "field_name", "val"))

    @field_validator("replay_coverage", mode="before")
    @classmethod
    def _val_cov(cls, value: object) -> HistoricalReplayCoverage | None:
        return None if value is None else _val_replay_coverage_enum(value)

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _val_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)

    @model_validator(mode="after")
    def _val_summary_invariants(self) -> StressPortfolioSummary:
        if self.has_statistical_probability:
            raise PortfolioConsistencyError(
                "StressPortfolioSummary cannot assert has_statistical_probability=True."
            )
        prec = _invariant_precision(
            self.local_mtm_pnl_in_base,
            self.fx_translation_pnl_base,
            self.fx_mtm_cross_pnl_base,
            self.portfolio_mtm_pnl_base,
            self.liquidity_slippage_penalty_base,
            self.total_stressed_pnl_base,
        )
        with _invariant_validation_context(prec):
            exp_mtm = (
                self.local_mtm_pnl_in_base
                + self.fx_translation_pnl_base
                + self.fx_mtm_cross_pnl_base
            )
            exp_stressed = self.portfolio_mtm_pnl_base - self.liquidity_slippage_penalty_base

        _assert_close_decimal(
            self.portfolio_mtm_pnl_base,
            exp_mtm,
            _exposure_math_tolerance(
                self.local_mtm_pnl_in_base,
                self.fx_translation_pnl_base,
                self.fx_mtm_cross_pnl_base,
                reported_output=self.portfolio_mtm_pnl_base,
            ),
            "StressPortfolioSummary.portfolio_mtm_pnl_base",
        )
        _assert_close_decimal(
            self.total_stressed_pnl_base,
            exp_stressed,
            _exposure_math_tolerance(
                self.portfolio_mtm_pnl_base,
                self.liquidity_slippage_penalty_base,
                reported_output=self.total_stressed_pnl_base,
            ),
            "StressPortfolioSummary.total_stressed_pnl_base",
        )
        return self


class StressAttributionResult(BaseModel):
    """Exact additive reconciliation of stressed P&L across holdings, assets, and currencies."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_portfolio_mtm_pnl_base: Decimal
    holdings_pnl_sum_base: Decimal
    cash_fx_pnl_sum_base: Decimal
    reconciliation_residual_base: Decimal
    linear_delta_taylor_pnl_base: Decimal | None = None
    nonlinear_convexity_impact_base: Decimal | None = None
    largest_loss_driver_holding_id: str | None = None
    largest_gain_or_hedge_holding_id: str | None = None
    largest_loss_driver_asset_id: str | None = None
    largest_gain_or_hedge_asset_id: str | None = None
    largest_loss_driver_currency: str | None = None
    largest_gain_or_hedge_currency: str | None = None

    @field_validator(
        "total_portfolio_mtm_pnl_base",
        "holdings_pnl_sum_base",
        "cash_fx_pnl_sum_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "val"))

    @field_validator("reconciliation_residual_base", mode="before")
    @classmethod
    def _val_res(cls, value: object) -> Decimal:
        return _val_non_neg_dec(value, "reconciliation_residual_base")

    @field_validator(
        "linear_delta_taylor_pnl_base", "nonlinear_convexity_impact_base", mode="before"
    )
    @classmethod
    def _val_opt_signed(cls, value: object, info: object) -> Decimal | None:
        return None if value is None else _val_strict_dec(value, getattr(info, "field_name", "val"))


class StressScenarioEvaluation(BaseModel):
    """Complete Phase 9.6 full-revaluation stress result with multi-level attribution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: PortfolioStressScenario
    summary: StressPortfolioSummary
    attribution: StressAttributionResult
    position_outcomes: tuple[StressPositionOutcome, ...] = ()
    strategy_outcomes: tuple[StressStrategyOutcome, ...] = ()
    asset_outcomes: tuple[StressAssetOutcome, ...] = ()
    currency_outcomes: tuple[StressCurrencyOutcome, ...] = ()


class StressComparisonEntry(BaseModel):
    """Normalized comparison row for one stress scenario in a batch comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank_worst_to_best: int
    scenario_id: str
    scenario_name: str
    category: StressScenarioCategory
    portfolio_mtm_pnl_base: Decimal
    total_stressed_pnl_base: Decimal
    percentage_change_on_theoretical_baseline: Decimal | None = None
    largest_loss_driver_asset_id: str | None = None
    largest_gain_or_hedge_asset_id: str | None = None
    largest_loss_driver_currency: str | None = None

    @field_validator("rank_worst_to_best", mode="before")
    @classmethod
    def _val_rank(cls, value: object) -> int:
        return _validate_strict_int(value, "rank_worst_to_best", minimum=1)

    @field_validator("portfolio_mtm_pnl_base", "total_stressed_pnl_base", mode="before")
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "val"))

    @field_validator("percentage_change_on_theoretical_baseline", mode="before")
    @classmethod
    def _val_pct(cls, value: object) -> Decimal | None:
        return None if value is None else _val_strict_dec(value, "pct")


class StressComparisonResult(BaseModel):
    """Side-by-side comparison of multiple stress scenarios over one shared baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_id: str
    base_currency: str
    valuation_timestamp: datetime
    baseline_theoretical_total_base: Decimal
    worst_scenario_id: str
    best_scenario_id: str
    entries: tuple[StressComparisonEntry, ...]
    evaluations: tuple[StressScenarioEvaluation, ...]


class StressSensitivityPoint(BaseModel):
    """One grid point on a bounded stress factor sensitivity sweep."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shock_value: Decimal
    portfolio_mtm_pnl_base: Decimal
    total_stressed_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal
    settled_leg_count: int

    @field_validator(
        "shock_value",
        "portfolio_mtm_pnl_base",
        "total_stressed_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "val"))

    @field_validator("settled_leg_count", mode="before")
    @classmethod
    def _val_cnt(cls, value: object) -> int:
        return _validate_strict_int(value, "settled_leg_count", minimum=0)


class StressSensitivityResult(BaseModel):
    """Bounded 1D sensitivity curve around a base stress scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_id: str
    base_scenario_id: str
    target_factor: RiskFactorKey
    contract_id: str | None = None
    points: tuple[StressSensitivityPoint, ...]
    min_stressed_pnl_base: Decimal
    max_stressed_pnl_base: Decimal


class ReverseStressResult(BaseModel):
    """Bounded deterministic 1D-ray reverse stress search result with explicit limitations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    portfolio_id: str
    base_currency: str
    target_loss_base: Decimal
    status: ReverseStressStatus
    has_statistical_probability: bool = False
    is_globally_unique: bool
    has_discontinuity_near_solution: bool
    iterations_used: int
    revaluations_performed: int
    direction_shocks: tuple[StressFactorShock, ...]
    min_scale: Decimal
    max_scale: Decimal
    solved_scale: Decimal | None = None
    achieved_loss_base: Decimal
    residual_loss_error_base: Decimal
    alternate_crossing_intervals: tuple[tuple[Decimal, Decimal], ...] = ()
    winning_scenario: PortfolioStressScenario | None = None
    winning_evaluation: StressScenarioEvaluation | None = None
    limitations: tuple[str, ...]

    @field_validator("target_loss_base", mode="before")
    @classmethod
    def _val_target(cls, value: object) -> Decimal:
        return _val_pos_dec(value, "target_loss_base")

    @field_validator("status", mode="before")
    @classmethod
    def _val_stat(cls, value: object) -> ReverseStressStatus:
        return _val_reverse_status_enum(value)

    @field_validator(
        "has_statistical_probability",
        "is_globally_unique",
        "has_discontinuity_near_solution",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("iterations_used", "revaluations_performed", mode="before")
    @classmethod
    def _val_counts(cls, value: object, info: object) -> int:
        return _validate_strict_int(value, getattr(info, "field_name", "count"), minimum=0)

    @field_validator(
        "min_scale",
        "max_scale",
        "achieved_loss_base",
        "residual_loss_error_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _val_strict_dec(value, getattr(info, "field_name", "val"))

    @field_validator("solved_scale", mode="before")
    @classmethod
    def _val_opt_scale(cls, value: object) -> Decimal | None:
        return None if value is None else _val_strict_dec(value, "solved_scale")

    @model_validator(mode="after")
    def _val_reverse_invariants(self) -> ReverseStressResult:
        if self.has_statistical_probability:
            raise PortfolioConsistencyError(
                "ReverseStressResult cannot claim statistical probabilities."
            )
        if self.max_scale <= self.min_scale:
            raise RiskConsistencyError("max_scale must be strictly greater than min_scale.")
        if not self.limitations:
            raise RiskConsistencyError(
                "ReverseStressResult must explicitly disclose directional search limitations."
            )
        return self


__all__ = [
    "MAX_REVERSE_STRESS_ITERATIONS",
    "MAX_REVERSE_STRESS_SCAN_POINTS",
    "MAX_STRESS_COMPUTE_OPS",
    "MAX_STRESS_REVALUATIONS",
    "MAX_STRESS_SCENARIOS_PER_BATCH",
    "MAX_STRESS_SENSITIVITY_GRID_POINTS",
    "MAX_STRESS_SHOCKS_PER_SCENARIO",
    "HistoricalCrisisMetadata",
    "PortfolioStressScenario",
    "ReverseStressResult",
    "StressAssetOutcome",
    "StressAttributionResult",
    "StressComparisonEntry",
    "StressComparisonResult",
    "StressCurrencyOutcome",
    "StressFactorShock",
    "StressPortfolioSummary",
    "StressPositionOutcome",
    "StressScenarioAssumptions",
    "StressScenarioEvaluation",
    "StressScenarioSet",
    "StressSensitivityPoint",
    "StressSensitivityResult",
    "StressStrategyOutcome",
]

"""Immutable Pydantic v2 domain models for Phase 10.7 performance analytics & sweeps."""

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

from backtesting.accounting.enums import MarginBreachState
from backtesting.analytics._common import (
    MAX_ANALYTICS_EQUITY_POINTS,
    MAX_DRAWDOWN_EPISODES,
    MAX_FRICTION_SCENARIOS,
    MAX_REPORT_WARNINGS,
    freeze_analytics_metadata,
    validate_analytics_bool,
    validate_analytics_currency,
    validate_analytics_decimal,
    validate_analytics_id,
    validate_analytics_int,
    validate_analytics_non_negative_decimal,
    validate_analytics_optional_id,
    validate_analytics_positive_decimal,
    validate_analytics_utc,
)
from backtesting.analytics.enums import (
    AnalyticsWarningCode,
    AnnualizationConvention,
    BenchmarkAlignmentPolicy,
    BenchmarkReturnKind,
    FlowTimingAssumption,
    FrictionSweepMode,
    MetricAvailabilityStatus,
    SampleVarianceMethod,
    TradeAggregationLevel,
)
from backtesting.analytics.exceptions import (
    AnalyticsResourceLimitError,
    AnalyticsValidationError,
)
from backtesting.execution.enums import (
    DepthOverflowPolicy,
    FallbackQuoteMode,
    OHLCVAmbiguousLimitPolicy,
)
from core.enums import DataQualityStatus
from market_data.historical.enums import DataOrigin, HistoricalDataGrade

__all__ = [
    "AnalyticsConfig",
    "BenchmarkComparisonPoint",
    "BenchmarkComparisonResult",
    "BenchmarkConfig",
    "BenchmarkObservation",
    "CashFlowAwarePeriodReturn",
    "DrawdownEpisode",
    "DrawdownPoint",
    "DrawdownSummary",
    "FrictionScenarioResult",
    "FrictionScenarioSpec",
    "FrictionSweepComparisonResult",
    "FrictionSweepConfig",
    "MetricValue",
    "MoneyWeightedReturnResult",
    "PerformanceAnalyticsReport",
    "ReturnSeriesSummary",
    "RiskAdjustedPerformanceSummary",
    "RollingDrawdownPoint",
    "TradeStatisticsSummary",
]

_ZERO = Decimal("0")


def _empty_meta() -> Mapping[str, str]:
    return MappingProxyType({})


def _validate_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = validate_analytics_id(value, field_name).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise AnalyticsValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise AnalyticsValidationError(f"{field_name} must be a {enum_cls.__name__} enum or string.")


class MetricValue(BaseModel):
    """Structured quantitative metric preserving explicit undefined states instead of fake zero."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_name: str
    value: Decimal | None
    status: MetricAvailabilityStatus
    reason: str | None = None
    unit: str
    formula: str
    annualization: str | None = None

    @field_validator("metric_name", "unit", "formula", mode="before")
    @classmethod
    def _val_texts(cls, value: object, info: Any) -> str:
        return validate_analytics_id(value, str(info.field_name), max_length=256)

    @field_validator("reason", "annualization", mode="before")
    @classmethod
    def _val_opts(cls, value: object, info: Any) -> str | None:
        return validate_analytics_optional_id(value, str(info.field_name), max_length=512)

    @field_validator("value", mode="before")
    @classmethod
    def _val_val(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_decimal(value, "value")

    @field_validator("status", mode="before")
    @classmethod
    def _val_stat(cls, value: object) -> MetricAvailabilityStatus:
        return _validate_enum(value, MetricAvailabilityStatus, "status")

    @model_validator(mode="after")
    def _validate_availability_invariants(self) -> MetricValue:
        if self.status == MetricAvailabilityStatus.COMPUTED and self.value is None:
            raise AnalyticsValidationError("COMPUTED MetricValue must provide non-None value.")
        if self.status != MetricAvailabilityStatus.COMPUTED:
            if self.value is not None:
                raise AnalyticsValidationError(
                    f"Undefined MetricValue status {self.status.value} cannot hold numeric value."
                )
            if self.reason is None:
                raise AnalyticsValidationError(
                    f"Undefined MetricValue status {self.status.value} requires explicit reason."
                )
        return self


class AnalyticsConfig(BaseModel):
    """Explicit reproducibility configuration governing returns, annualization & risk ratios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    annualization_convention: AnnualizationConvention = AnnualizationConvention.TRADING_252
    custom_periods_per_year: Decimal | None = None
    flow_timing_assumption: FlowTimingAssumption = (
        FlowTimingAssumption.TIME_PROPORTIONAL_MODIFIED_DIETZ
    )
    variance_method: SampleVarianceMethod = SampleVarianceMethod.SAMPLE_N_MINUS_1
    trade_aggregation_level: TradeAggregationLevel = TradeAggregationLevel.LOT_CLOSE_CYCLE
    min_annualization_calendar_days: int = 90
    min_calmar_calendar_days: int = 365
    min_annualization_observations: int = 30
    min_downside_observations_for_sortino: int = 10
    min_benchmark_observations_for_beta_alpha: int = 20
    enforce_regular_cadence_for_annualization: bool = True
    irregular_spacing_max_ratio: Decimal = Decimal("5")
    risk_free_annual_rate: Decimal = Decimal("0")
    idle_cash_yield_included: bool = False
    downside_mar_periodic: Decimal = Decimal("0")
    rolling_drawdown_window_points: int = 20
    require_reconciled_accounting: bool = True

    @field_validator("annualization_convention", mode="before")
    @classmethod
    def _val_ann(cls, value: object) -> AnnualizationConvention:
        return _validate_enum(value, AnnualizationConvention, "annualization_convention")

    @field_validator("flow_timing_assumption", mode="before")
    @classmethod
    def _val_ft(cls, value: object) -> FlowTimingAssumption:
        return _validate_enum(value, FlowTimingAssumption, "flow_timing_assumption")

    @field_validator("variance_method", mode="before")
    @classmethod
    def _val_vm(cls, value: object) -> SampleVarianceMethod:
        return _validate_enum(value, SampleVarianceMethod, "variance_method")

    @field_validator("trade_aggregation_level", mode="before")
    @classmethod
    def _val_tal(cls, value: object) -> TradeAggregationLevel:
        return _validate_enum(value, TradeAggregationLevel, "trade_aggregation_level")

    @field_validator("custom_periods_per_year", mode="before")
    @classmethod
    def _val_cust_ann(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_positive_decimal(value, "custom_periods_per_year")

    @field_validator(
        "min_annualization_calendar_days",
        "min_calmar_calendar_days",
        "min_annualization_observations",
        "min_downside_observations_for_sortino",
        "min_benchmark_observations_for_beta_alpha",
        "rolling_drawdown_window_points",
        mode="before",
    )
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        min_v = 2 if str(info.field_name) == "rolling_drawdown_window_points" else 0
        return validate_analytics_int(value, str(info.field_name), minimum=min_v, maximum=50_000)

    @field_validator(
        "enforce_regular_cadence_for_annualization",
        "idle_cash_yield_included",
        "require_reconciled_accounting",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_analytics_bool(value, str(info.field_name))

    @field_validator("irregular_spacing_max_ratio", mode="before")
    @classmethod
    def _val_irreg(cls, value: object) -> Decimal:
        dec = validate_analytics_positive_decimal(value, "irregular_spacing_max_ratio")
        if dec < Decimal("1"):
            raise AnalyticsValidationError("irregular_spacing_max_ratio must be >= 1.")
        return dec

    @field_validator("risk_free_annual_rate", "downside_mar_periodic", mode="before")
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))

    @model_validator(mode="after")
    def _val_config_coherence(self) -> AnalyticsConfig:
        if (
            self.annualization_convention == AnnualizationConvention.CUSTOM_PERIODS_PER_YEAR
            and self.custom_periods_per_year is None
        ):
            raise AnalyticsValidationError(
                "CUSTOM_PERIODS_PER_YEAR requires explicit custom_periods_per_year."
            )
        if (
            self.annualization_convention != AnnualizationConvention.CUSTOM_PERIODS_PER_YEAR
            and self.custom_periods_per_year is not None
        ):
            raise AnalyticsValidationError(
                "custom_periods_per_year is only valid with CUSTOM_PERIODS_PER_YEAR."
            )
        return self


class CashFlowAwarePeriodReturn(BaseModel):
    """Single cash-flow-adjusted sub-period return linking consecutive equity marks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_index: int
    start_utc: datetime
    end_utc: datetime
    elapsed_seconds: Decimal
    start_equity: Decimal
    end_equity: Decimal
    net_external_flow: Decimal
    dietz_capital_base: Decimal
    investment_gain: Decimal
    period_return: Decimal | None
    cumulative_wealth_index: Decimal | None
    cumulative_investment_pnl: Decimal
    unvalued_position_count: int = 0
    ruin_event: bool = False
    warnings: tuple[str, ...] = ()

    @field_validator("period_index", mode="before")
    @classmethod
    def _val_pidx(cls, value: object) -> int:
        return validate_analytics_int(value, "period_index", minimum=1)

    @field_validator("unvalued_position_count", mode="before")
    @classmethod
    def _val_unval(cls, value: object) -> int:
        return validate_analytics_int(value, "unvalued_position_count", minimum=0)

    @field_validator("start_utc", "end_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_analytics_utc(value, str(info.field_name))

    @field_validator("elapsed_seconds", mode="before")
    @classmethod
    def _val_el(cls, value: object) -> Decimal:
        return validate_analytics_non_negative_decimal(value, "elapsed_seconds")

    @field_validator(
        "start_equity",
        "end_equity",
        "net_external_flow",
        "dietz_capital_base",
        "investment_gain",
        "cumulative_investment_pnl",
        mode="before",
    )
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))

    @field_validator("period_return", "cumulative_wealth_index", mode="before")
    @classmethod
    def _val_opt_decs(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_decimal(value, str(info.field_name))

    @field_validator("ruin_event", mode="before")
    @classmethod
    def _val_ruin(cls, value: object) -> bool:
        return validate_analytics_bool(value, "ruin_event")


class MoneyWeightedReturnResult(BaseModel):
    """Money-weighted IRR summary with cash-flow timing disclosure."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    annualized_irr: MetricValue
    cash_flow_count: int
    net_external_flows: Decimal
    total_investment_profit: Decimal
    solver_iterations: int = 0
    residual_at_root: Decimal | None = None

    @field_validator("cash_flow_count", "solver_iterations", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_analytics_int(value, str(info.field_name), minimum=0)

    @field_validator("net_external_flows", "total_investment_profit", mode="before")
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))

    @field_validator("residual_at_root", mode="before")
    @classmethod
    def _val_res(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_decimal(value, "residual_at_root")


class ReturnSeriesSummary(BaseModel):
    """Cash-flow-aware TWR, MWR, periodicity & cumulative return summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_count: int
    period_count: int
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    calendar_days: Decimal
    initial_equity: Decimal | None = None
    final_equity: Decimal | None = None
    total_net_external_flows: Decimal
    total_investment_pnl: Decimal
    cumulative_twr_return: MetricValue
    annualized_twr_return: MetricValue
    mean_periodic_return: MetricValue
    best_period_return: MetricValue
    worst_period_return: MetricValue
    money_weighted_return: MoneyWeightedReturnResult
    periods: tuple[CashFlowAwarePeriodReturn, ...]
    annualization_suppressed: bool
    suppression_reason: str | None = None
    spacing_regular: bool
    ruin_reached: bool
    warnings: tuple[AnalyticsWarningCode, ...] = ()

    @field_validator("observation_count", "period_count", mode="before")
    @classmethod
    def _val_cnts(cls, value: object, info: Any) -> int:
        return validate_analytics_int(
            value, str(info.field_name), minimum=0, maximum=MAX_ANALYTICS_EQUITY_POINTS
        )

    @field_validator("start_utc", "end_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_analytics_utc(value, str(info.field_name))

    @field_validator("calendar_days", mode="before")
    @classmethod
    def _val_cdays(cls, value: object) -> Decimal:
        return validate_analytics_non_negative_decimal(value, "calendar_days")

    @field_validator("total_net_external_flows", "total_investment_pnl", mode="before")
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))

    @field_validator("initial_equity", "final_equity", mode="before")
    @classmethod
    def _val_opt_eq(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_decimal(value, str(info.field_name))

    @field_validator("annualization_suppressed", "spacing_regular", "ruin_reached", mode="before")
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_analytics_bool(value, str(info.field_name))


class DrawdownPoint(BaseModel):
    """Per-mark cash-flow-neutral wealth, high-water mark & drawdown telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    point_index: int
    as_of_utc: datetime
    wealth_index: Decimal
    high_water_mark_wealth: Decimal
    drawdown_fraction: Decimal
    cumulative_investment_pnl: Decimal
    high_water_mark_pnl: Decimal
    monetary_drawdown: Decimal
    unvalued_position_count: int = 0

    @field_validator("point_index", "unvalued_position_count", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_analytics_int(value, str(info.field_name), minimum=0)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_analytics_utc(value, "as_of_utc")

    @field_validator("drawdown_fraction", "monetary_drawdown", mode="before")
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_non_negative_decimal(value, str(info.field_name))

    @field_validator(
        "wealth_index",
        "high_water_mark_wealth",
        "cumulative_investment_pnl",
        "high_water_mark_pnl",
        mode="before",
    )
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))


class DrawdownEpisode(BaseModel):
    """Bounded peak-to-trough-to-recovery episode derived from flow-neutral wealth index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    episode_id: int
    peak_utc: datetime
    trough_utc: datetime
    recovery_utc: datetime | None = None
    peak_wealth: Decimal
    trough_wealth: Decimal
    max_depth_fraction: Decimal
    max_monetary_drawdown: Decimal
    time_to_trough_days: Decimal
    recovery_duration_days: Decimal | None = None
    total_duration_days: Decimal
    observation_count_under_water: int
    is_recovered: bool

    @field_validator("episode_id", "observation_count_under_water", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_analytics_int(value, str(info.field_name), minimum=1)

    @field_validator("peak_utc", "trough_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_analytics_utc(value, str(info.field_name))

    @field_validator("recovery_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_analytics_utc(value, "recovery_utc")

    @field_validator(
        "max_depth_fraction",
        "max_monetary_drawdown",
        "time_to_trough_days",
        "total_duration_days",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_non_negative_decimal(value, str(info.field_name))

    @field_validator("recovery_duration_days", mode="before")
    @classmethod
    def _val_opt_rec_days(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_non_negative_decimal(value, "recovery_duration_days")

    @field_validator("peak_wealth", "trough_wealth", mode="before")
    @classmethod
    def _val_wealth(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))

    @field_validator("is_recovered", mode="before")
    @classmethod
    def _val_bool(cls, value: object) -> bool:
        return validate_analytics_bool(value, "is_recovered")


class RollingDrawdownPoint(BaseModel):
    """Trailing window maximum drawdown point."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of_utc: datetime
    window_points: int
    rolling_max_drawdown_fraction: Decimal

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_analytics_utc(value, "as_of_utc")

    @field_validator("window_points", mode="before")
    @classmethod
    def _val_wp(cls, value: object) -> int:
        return validate_analytics_int(value, "window_points", minimum=1)

    @field_validator("rolling_max_drawdown_fraction", mode="before")
    @classmethod
    def _val_dd(cls, value: object) -> Decimal:
        return validate_analytics_non_negative_decimal(value, "rolling_max_drawdown_fraction")


class DrawdownSummary(BaseModel):
    """Complete drawdown, duration, recovery & time-under-water summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_drawdown_fraction: MetricValue
    max_monetary_drawdown: MetricValue
    max_drawdown_peak_utc: datetime | None = None
    max_drawdown_trough_utc: datetime | None = None
    max_drawdown_recovery_utc: datetime | None = None
    max_drawdown_duration_days: Decimal
    max_recovery_duration_days: Decimal | None = None
    total_time_under_water_days: Decimal
    time_under_water_ratio: MetricValue
    current_drawdown_fraction: MetricValue
    is_currently_under_water: bool
    episode_count: int
    episodes: tuple[DrawdownEpisode, ...]
    points: tuple[DrawdownPoint, ...]
    rolling_drawdowns: tuple[RollingDrawdownPoint, ...]
    warnings: tuple[AnalyticsWarningCode, ...] = ()

    @field_validator(
        "max_drawdown_peak_utc",
        "max_drawdown_trough_utc",
        "max_drawdown_recovery_utc",
        mode="before",
    )
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_analytics_utc(value, str(info.field_name))

    @field_validator("max_drawdown_duration_days", "total_time_under_water_days", mode="before")
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_non_negative_decimal(value, str(info.field_name))

    @field_validator("max_recovery_duration_days", mode="before")
    @classmethod
    def _val_opt_rec(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_non_negative_decimal(value, "max_recovery_duration_days")

    @field_validator("is_currently_under_water", mode="before")
    @classmethod
    def _val_uw(cls, value: object) -> bool:
        return validate_analytics_bool(value, "is_currently_under_water")

    @field_validator("episode_count", mode="before")
    @classmethod
    def _val_epc(cls, value: object) -> int:
        return validate_analytics_int(
            value, "episode_count", minimum=0, maximum=MAX_DRAWDOWN_EPISODES
        )


class TradeStatisticsSummary(BaseModel):
    """P&L attribution, transaction charges, expiry outcomes & trade expectancy summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    aggregation_level: TradeAggregationLevel
    total_order_fill_events: int
    total_closed_trades: int
    open_lot_count: int
    winning_trades: int
    losing_trades: int
    breakeven_trades: int
    gross_realized_pnl: Decimal
    net_realized_pnl: Decimal
    unrealized_gross_pnl: Decimal
    total_pnl: Decimal
    total_fees_and_taxes: Decimal
    realized_fees_allocated: Decimal
    open_lot_fees_unallocated: Decimal
    cumulative_financing_net: Decimal
    total_gross_turnover: Decimal
    expiry_cash_settlement_net: Decimal
    expired_worthless_count: int
    cash_settled_exercised_count: int
    cash_settled_assigned_count: int
    physical_delivery_liquidated_count: int
    auto_squared_off_count: int
    unsettled_expiry_count: int
    win_rate: MetricValue
    loss_rate: MetricValue
    average_winner: MetricValue
    average_loser: MetricValue
    payoff_ratio: MetricValue
    expectancy_per_trade: MetricValue
    profit_factor: MetricValue
    largest_win: Decimal | None = None
    largest_loss: Decimal | None = None
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    fee_drag_on_gross_realized_pnl: MetricValue

    @field_validator(
        "total_order_fill_events",
        "total_closed_trades",
        "open_lot_count",
        "winning_trades",
        "losing_trades",
        "breakeven_trades",
        "expired_worthless_count",
        "cash_settled_exercised_count",
        "cash_settled_assigned_count",
        "physical_delivery_liquidated_count",
        "auto_squared_off_count",
        "unsettled_expiry_count",
        "max_consecutive_wins",
        "max_consecutive_losses",
        mode="before",
    )
    @classmethod
    def _val_counts(cls, value: object, info: Any) -> int:
        return validate_analytics_int(value, str(info.field_name), minimum=0)

    @field_validator(
        "gross_realized_pnl",
        "net_realized_pnl",
        "unrealized_gross_pnl",
        "total_pnl",
        "cumulative_financing_net",
        "expiry_cash_settlement_net",
        mode="before",
    )
    @classmethod
    def _val_signed_decs(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))

    @field_validator(
        "total_fees_and_taxes",
        "realized_fees_allocated",
        "open_lot_fees_unallocated",
        "total_gross_turnover",
        mode="before",
    )
    @classmethod
    def _val_nonneg_decs(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_non_negative_decimal(value, str(info.field_name))

    @field_validator("largest_win", "largest_loss", mode="before")
    @classmethod
    def _val_opt_decs(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_decimal(value, str(info.field_name))


class RiskAdjustedPerformanceSummary(BaseModel):
    """Volatility, downside risk, Sharpe/Sortino/Calmar, higher moments & margin exposure."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    periodic_volatility: MetricValue
    annualized_volatility: MetricValue
    periodic_downside_deviation: MetricValue
    annualized_downside_deviation: MetricValue
    sharpe_ratio: MetricValue
    sortino_ratio: MetricValue
    calmar_ratio: MetricValue
    sample_skewness: MetricValue
    excess_kurtosis: MetricValue
    empirical_var_95_loss: MetricValue
    empirical_es_95_loss: MetricValue
    empirical_var_99_loss: MetricValue
    empirical_es_99_loss: MetricValue
    mean_collateral_utilization_ratio: MetricValue
    max_collateral_utilization_ratio: MetricValue
    worst_margin_breach_state: MarginBreachState = MarginBreachState.NORMAL
    warnings: tuple[AnalyticsWarningCode, ...] = ()

    @field_validator("worst_margin_breach_state", mode="before")
    @classmethod
    def _val_mbs(cls, value: object) -> MarginBreachState:
        return _validate_enum(value, MarginBreachState, "worst_margin_breach_state")


class BenchmarkObservation(BaseModel):
    """Causal historical benchmark level retaining return basis and provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp_utc: datetime
    available_at_utc: datetime
    level: Decimal
    currency: str
    return_kind: BenchmarkReturnKind = BenchmarkReturnKind.TOTAL_RETURN
    source: str
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    data_origin: DataOrigin = DataOrigin.OBSERVED

    @field_validator("timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_analytics_utc(value, str(info.field_name))

    @field_validator("level", mode="before")
    @classmethod
    def _val_lvl(cls, value: object) -> Decimal:
        return validate_analytics_positive_decimal(value, "level")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_analytics_currency(value, "currency")

    @field_validator("source", mode="before")
    @classmethod
    def _val_src(cls, value: object) -> str:
        return validate_analytics_id(value, "source", max_length=256)

    @field_validator("return_kind", mode="before")
    @classmethod
    def _val_rk(cls, value: object) -> BenchmarkReturnKind:
        return _validate_enum(value, BenchmarkReturnKind, "return_kind")

    @field_validator("quality_status", mode="before")
    @classmethod
    def _val_qs(cls, value: object) -> DataQualityStatus:
        return _validate_enum(value, DataQualityStatus, "quality_status")

    @field_validator("data_origin", mode="before")
    @classmethod
    def _val_orig(cls, value: object) -> DataOrigin:
        return _validate_enum(value, DataOrigin, "data_origin")

    @model_validator(mode="after")
    def _validate_causality(self) -> BenchmarkObservation:
        if self.available_at_utc < self.timestamp_utc:
            raise AnalyticsValidationError(
                "BenchmarkObservation available_at_utc cannot precede timestamp_utc."
            )
        return self


class BenchmarkConfig(BaseModel):
    """Benchmark alignment & return comparison parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark_id: str
    return_kind: BenchmarkReturnKind = BenchmarkReturnKind.TOTAL_RETURN
    currency: str
    alignment_policy: BenchmarkAlignmentPolicy = BenchmarkAlignmentPolicy.EXACT_TIMESTAMP
    max_backward_tolerance_seconds: int = 0
    reject_degraded_quality: bool = True

    @field_validator("benchmark_id", mode="before")
    @classmethod
    def _val_bid(cls, value: object) -> str:
        return validate_analytics_id(value, "benchmark_id", max_length=128)

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_analytics_currency(value, "currency")

    @field_validator("return_kind", mode="before")
    @classmethod
    def _val_rk(cls, value: object) -> BenchmarkReturnKind:
        return _validate_enum(value, BenchmarkReturnKind, "return_kind")

    @field_validator("alignment_policy", mode="before")
    @classmethod
    def _val_ap(cls, value: object) -> BenchmarkAlignmentPolicy:
        return _validate_enum(value, BenchmarkAlignmentPolicy, "alignment_policy")

    @field_validator("max_backward_tolerance_seconds", mode="before")
    @classmethod
    def _val_tol(cls, value: object) -> int:
        return validate_analytics_int(
            value, "max_backward_tolerance_seconds", minimum=0, maximum=7 * 86_400
        )

    @field_validator("reject_degraded_quality", mode="before")
    @classmethod
    def _val_dq(cls, value: object) -> bool:
        return validate_analytics_bool(value, "reject_degraded_quality")


class BenchmarkComparisonPoint(BaseModel):
    """Single timestamp-aligned strategy vs benchmark period observation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_utc: datetime
    end_utc: datetime
    benchmark_obs_timestamp_utc: datetime
    strategy_return: Decimal
    benchmark_return: Decimal
    active_return: Decimal
    strategy_wealth_index: Decimal
    benchmark_wealth_index: Decimal
    relative_wealth_index: Decimal

    @field_validator("start_utc", "end_utc", "benchmark_obs_timestamp_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return validate_analytics_utc(value, str(info.field_name))

    @field_validator(
        "strategy_return",
        "benchmark_return",
        "active_return",
        "strategy_wealth_index",
        "benchmark_wealth_index",
        "relative_wealth_index",
        mode="before",
    )
    @classmethod
    def _val_decs(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))


class BenchmarkComparisonResult(BaseModel):
    """Aligned benchmark return, active return, TE, IR, Beta/Alpha & relative drawdown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark_id: str
    return_kind: BenchmarkReturnKind
    currency: str
    alignment_policy: BenchmarkAlignmentPolicy
    aligned_period_count: int
    unaligned_portfolio_period_count: int
    strategy_cumulative_aligned_return: MetricValue
    benchmark_cumulative_return: MetricValue
    cumulative_active_return: MetricValue
    tracking_error_annualized: MetricValue
    information_ratio: MetricValue
    beta: MetricValue
    alpha_annualized: MetricValue
    benchmark_max_drawdown: MetricValue
    relative_max_drawdown: MetricValue
    points: tuple[BenchmarkComparisonPoint, ...]
    data_sources: tuple[str, ...] = ()
    warnings: tuple[AnalyticsWarningCode, ...] = ()

    @field_validator("benchmark_id", mode="before")
    @classmethod
    def _val_bid(cls, value: object) -> str:
        return validate_analytics_id(value, "benchmark_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_analytics_currency(value, "currency")

    @field_validator("aligned_period_count", "unaligned_portfolio_period_count", mode="before")
    @classmethod
    def _val_cnts(cls, value: object, info: Any) -> int:
        return validate_analytics_int(value, str(info.field_name), minimum=0)


class FrictionScenarioSpec(BaseModel):
    """Immutable override specification for one deterministic execution-friction stress scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    description: str
    slippage_multiplier: Decimal = Decimal("1")
    eod_half_spread_bps_override: Decimal | None = None
    latency_multiplier: Decimal = Decimal("1")
    max_volume_participation_ratio_override: Decimal | None = None
    depth_overflow_policy_override: DepthOverflowPolicy | None = None
    fallback_quote_mode_override: FallbackQuoteMode | None = None
    ohlcv_ambiguous_limit_policy_override: OHLCVAmbiguousLimitPolicy | None = None
    fee_multiplier: Decimal = Decimal("1")
    fee_schedule_id_override: str | None = None
    min_execution_grade_override: HistoricalDataGrade | None = None
    metadata: Mapping[str, str] = Field(default_factory=_empty_meta)

    @field_validator("scenario_id", "description", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_analytics_id(value, str(info.field_name), max_length=256)

    @field_validator("fee_schedule_id_override", mode="before")
    @classmethod
    def _val_opt_fsid(cls, value: object) -> str | None:
        return validate_analytics_optional_id(value, "fee_schedule_id_override")

    @field_validator("slippage_multiplier", "latency_multiplier", "fee_multiplier", mode="before")
    @classmethod
    def _val_mults(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_non_negative_decimal(value, str(info.field_name))

    @field_validator("eod_half_spread_bps_override", mode="before")
    @classmethod
    def _val_eod(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_analytics_non_negative_decimal(value, "eod_half_spread_bps_override")

    @field_validator("max_volume_participation_ratio_override", mode="before")
    @classmethod
    def _val_part(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        dec = validate_analytics_positive_decimal(value, "max_volume_participation_ratio_override")
        if dec > Decimal("1"):
            raise AnalyticsValidationError("max_volume_participation_ratio_override must be <= 1.")
        return dec

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta_b(cls, value: object) -> Mapping[str, str]:
        return freeze_analytics_metadata(value, "metadata")

    @field_serializer("metadata")
    def _ser_meta(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _freeze_meta_after(self) -> FrictionScenarioSpec:
        object.__setattr__(self, "metadata", freeze_analytics_metadata(self.metadata, "metadata"))
        return self


class FrictionSweepConfig(BaseModel):
    """Bounded batch of execution-friction scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sweep_id: str
    baseline_scenario_id: str
    scenarios: tuple[FrictionScenarioSpec, ...]

    @field_validator("sweep_id", "baseline_scenario_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_analytics_id(value, str(info.field_name))

    @field_validator("scenarios", mode="before")
    @classmethod
    def _val_scens(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise AnalyticsValidationError("scenarios must be a sequence.")
        if not value:
            raise AnalyticsValidationError("FrictionSweepConfig requires at least 1 scenario.")
        if len(value) > MAX_FRICTION_SCENARIOS:
            raise AnalyticsResourceLimitError(
                f"Scenario count ({len(value)}) exceeds MAX_FRICTION_SCENARIOS "
                f"({MAX_FRICTION_SCENARIOS})."
            )
        return tuple(value)

    @model_validator(mode="after")
    def _validate_unique_and_baseline(self) -> FrictionSweepConfig:
        seen = {s.scenario_id for s in self.scenarios}
        if len(seen) != len(self.scenarios):
            raise AnalyticsValidationError("Duplicate scenario_id in FrictionSweepConfig.")
        if self.baseline_scenario_id not in seen:
            raise AnalyticsValidationError(
                f"baseline_scenario_id '{self.baseline_scenario_id}' missing from scenarios."
            )
        return self


class FrictionScenarioResult(BaseModel):
    """Outcome of one deterministic friction scenario comparing against baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    spec_sha256: str
    sweep_mode: FrictionSweepMode
    filled_orders: int
    unfilled_or_rejected_orders: int
    total_gross_turnover: Decimal
    total_fees_and_taxes: Decimal
    total_slippage_and_impact_cost: Decimal
    net_realized_pnl: Decimal
    total_pnl: Decimal
    cumulative_twr_return: MetricValue
    max_drawdown_fraction: MetricValue
    delta_total_pnl_vs_baseline: Decimal
    delta_fees_vs_baseline: Decimal
    delta_turnover_vs_baseline: Decimal
    account_sha256: str
    warnings: tuple[AnalyticsWarningCode, ...] = ()

    @field_validator("scenario_id", "spec_sha256", "account_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_analytics_id(value, str(info.field_name), max_length=256)

    @field_validator("filled_orders", "unfilled_or_rejected_orders", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_analytics_int(value, str(info.field_name), minimum=0)

    @field_validator(
        "total_gross_turnover",
        "total_fees_and_taxes",
        "total_slippage_and_impact_cost",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_non_negative_decimal(value, str(info.field_name))

    @field_validator(
        "net_realized_pnl",
        "total_pnl",
        "delta_total_pnl_vs_baseline",
        "delta_fees_vs_baseline",
        "delta_turnover_vs_baseline",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: Any) -> Decimal:
        return validate_analytics_decimal(value, str(info.field_name))


class FrictionSweepComparisonResult(BaseModel):
    """Complete reproducible comparison matrix across execution-friction scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sweep_id: str
    baseline_scenario_id: str
    sweep_mode: FrictionSweepMode
    scenario_results: tuple[FrictionScenarioResult, ...]
    fragile_to_execution_costs: bool
    warnings: tuple[AnalyticsWarningCode, ...] = ()
    comparison_sha256: str

    @field_validator("sweep_id", "baseline_scenario_id", "comparison_sha256", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_analytics_id(value, str(info.field_name))

    @field_validator("fragile_to_execution_costs", mode="before")
    @classmethod
    def _val_bool(cls, value: object) -> bool:
        return validate_analytics_bool(value, "fragile_to_execution_costs")


class PerformanceAnalyticsReport(BaseModel):
    """Top-level canonical, hashed Phase 10.7 performance analytics & provenance report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_id: str
    strategy_or_account_id: str
    base_currency: str
    config: AnalyticsConfig
    accounting_snapshot_sha256: str
    data_start_utc: datetime | None = None
    data_end_utc: datetime | None = None
    fee_schedule_ids: tuple[str, ...] = ()
    margin_schedule_id: str | None = None
    return_summary: ReturnSeriesSummary
    drawdown_summary: DrawdownSummary
    trade_statistics: TradeStatisticsSummary
    risk_adjusted: RiskAdjustedPerformanceSummary
    benchmark_comparison: BenchmarkComparisonResult | None = None
    friction_sweep: FrictionSweepComparisonResult | None = None
    warnings: tuple[AnalyticsWarningCode, ...] = ()
    limitations: tuple[str, ...] = ()
    report_sha256: str

    @field_validator(
        "report_id",
        "strategy_or_account_id",
        "accounting_snapshot_sha256",
        "report_sha256",
        mode="before",
    )
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_analytics_id(value, str(info.field_name), max_length=256)

    @field_validator("margin_schedule_id", mode="before")
    @classmethod
    def _val_msid(cls, value: object) -> str | None:
        return validate_analytics_optional_id(value, "margin_schedule_id")

    @field_validator("base_currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_analytics_currency(value, "base_currency")

    @field_validator("data_start_utc", "data_end_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_analytics_utc(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_report_bounds(self) -> PerformanceAnalyticsReport:
        if len(self.warnings) > MAX_REPORT_WARNINGS:
            raise AnalyticsResourceLimitError("warnings exceeds MAX_REPORT_WARNINGS.")
        return self

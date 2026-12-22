"""Immutable domain models for orders, policies, fills, lifecycle events, and reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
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

from backtesting.events.models import SimulationEvent
from backtesting.execution._common import (
    MAX_FILLS_PER_ORDER,
    MAX_ORDER_EVENTS_IN_LEDGER,
    MAX_SENSITIVITY_MULTIPLIERS,
    freeze_string_mapping,
    isolated_execution_decimal_context,
    validate_execution_bool,
    validate_execution_currency,
    validate_execution_decimal_bounds,
    validate_execution_id,
    validate_execution_int,
    validate_execution_non_negative_decimal,
    validate_execution_optional_id,
    validate_execution_positive_decimal,
    validate_execution_unit_interval_decimal,
    validate_execution_utc,
)
from backtesting.execution.enums import (
    CancelFillRacePolicy,
    DepthOverflowPolicy,
    ExecutionProvenanceFlag,
    ExecutionQuoteBasis,
    FallbackQuoteMode,
    FreezeQuantityPolicy,
    LiquiditySourceKind,
    OHLCVAmbiguousLimitPolicy,
    OrderPositionIntent,
    OrderRejectionReason,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
)
from backtesting.execution.exceptions import (
    ExecutionResourceLimitError,
    ExecutionValidationError,
)
from backtesting.execution.fees import TransactionCostBreakdown
from market_data.historical.enums import DataOrigin, HistoricalDataGrade

__all__ = [
    "CancelOrderRequest",
    "ExecutionPolicyConfig",
    "ExecutionReport",
    "FillPricingBreakdown",
    "FillRecord",
    "FrictionSensitivityPoint",
    "LatencyModelConfig",
    "LiquidityEvaluation",
    "OrderLifecycleEvent",
    "OrderRequest",
    "OrderStateSnapshot",
    "SlippageAndImpactConfig",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_MAX_LATENCY_MS: int = 86_400_000


def _empty_str_map() -> Mapping[str, str]:
    return MappingProxyType({})


def _validate_str_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = validate_execution_id(value, field_name).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise ExecutionValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise ExecutionValidationError(f"{field_name} must be a {enum_cls.__name__} enum or string.")


class LatencyModelConfig(BaseModel):
    """Deterministic submission, broker acceptance, and queue-eligibility delay model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_latency_ms: int = 0
    acceptance_latency_ms: int = 0
    execution_delay_ms: int = 0

    @field_validator(
        "submission_latency_ms",
        "acceptance_latency_ms",
        "execution_delay_ms",
        mode="before",
    )
    @classmethod
    def _val_ms(cls, value: object, info: Any) -> int:
        return validate_execution_int(
            value, str(info.field_name), minimum=0, maximum=_MAX_LATENCY_MS
        )

    @property
    def total_min_delay_ms(self) -> int:
        """Total elapsed milliseconds from decision timestamp to earliest execution check."""
        return self.submission_latency_ms + self.acceptance_latency_ms + self.execution_delay_ms

    def compute_timeline(self, decision_utc: datetime) -> tuple[datetime, datetime, datetime]:
        """Compute deterministic `(submitted_at, accepted_at, eligible_execution_at)` UTC tuple."""
        base = validate_execution_utc(decision_utc, "decision_utc")
        submitted = base + timedelta(milliseconds=self.submission_latency_ms)
        accepted = submitted + timedelta(milliseconds=self.acceptance_latency_ms)
        eligible = accepted + timedelta(milliseconds=self.execution_delay_ms)
        return submitted, accepted, eligible


class SlippageAndImpactConfig(BaseModel):
    """Pure-Decimal slippage, depth impact, participation, and fallback spread parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    latency_slippage_bps: Decimal = Decimal("0")
    base_overflow_slippage_bps: Decimal = Decimal("0")
    impact_coefficient: Decimal = Decimal("0")
    impact_exponent: Decimal = Decimal("0.5")
    assumed_volatility_proxy: Decimal = Decimal("0")
    max_volume_participation_ratio: Decimal = Decimal("0.10")
    fallback_max_contracts_per_bar: Decimal = Decimal("1")
    missing_depth_slippage_bps: Decimal = Decimal("0")
    eod_fallback_half_spread_bps: Decimal = Decimal("50")
    eod_min_spread_ticks: int = 1
    one_sided_sell_haircut_ratio: Decimal | None = None

    @field_validator(
        "latency_slippage_bps",
        "base_overflow_slippage_bps",
        "impact_coefficient",
        "assumed_volatility_proxy",
        "missing_depth_slippage_bps",
        "eod_fallback_half_spread_bps",
        mode="before",
    )
    @classmethod
    def _val_nonneg_bps(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("impact_exponent", mode="before")
    @classmethod
    def _val_exp(cls, value: object) -> Decimal:
        dec = validate_execution_non_negative_decimal(value, "impact_exponent")
        if dec > Decimal("2"):
            raise ExecutionValidationError("impact_exponent cannot exceed 2.")
        return dec

    @field_validator("max_volume_participation_ratio", mode="before")
    @classmethod
    def _val_part(cls, value: object) -> Decimal:
        return validate_execution_unit_interval_decimal(
            value, "max_volume_participation_ratio", allow_zero=False
        )

    @field_validator("fallback_max_contracts_per_bar", mode="before")
    @classmethod
    def _val_fallback_cap(cls, value: object) -> Decimal:
        dec = validate_execution_positive_decimal(value, "fallback_max_contracts_per_bar")
        if dec != dec.to_integral_value():
            raise ExecutionValidationError(
                "fallback_max_contracts_per_bar must be an exact positive integer Decimal."
            )
        return dec

    @field_validator("eod_min_spread_ticks", mode="before")
    @classmethod
    def _val_min_ticks(cls, value: object) -> int:
        return validate_execution_int(value, "eod_min_spread_ticks", minimum=0, maximum=1_000)

    @field_validator("one_sided_sell_haircut_ratio", mode="before")
    @classmethod
    def _val_haircut(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_execution_unit_interval_decimal(
            value, "one_sided_sell_haircut_ratio", allow_zero=False
        )


class ExecutionPolicyConfig(BaseModel):
    """Comprehensive execution policy gating causality, quality, depth, limits, and races."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_execution_grade: HistoricalDataGrade = HistoricalDataGrade.GOLD
    fallback_quote_mode: FallbackQuoteMode = FallbackQuoteMode.STRICT_OBSERVED_ONLY
    allow_estimated_liquidity: bool = False
    allow_assumed_liquidity: bool = False
    allow_one_sided_sell_haircut: bool = False
    allow_non_observed_origin: bool = False
    require_regular_trading_session: bool = True
    reject_inactive_or_expired_contract: bool = True
    require_tick_alignment: bool = True
    freeze_policy: FreezeQuantityPolicy = FreezeQuantityPolicy.REJECT_ABOVE_FREEZE
    depth_overflow_policy: DepthOverflowPolicy = (
        DepthOverflowPolicy.PARTIAL_FILL_AND_CARRY_OR_CANCEL
    )
    ohlcv_ambiguous_limit_policy: OHLCVAmbiguousLimitPolicy = (
        OHLCVAmbiguousLimitPolicy.CONSERVATIVE_REJECT
    )
    cancel_fill_race_policy: CancelFillRacePolicy = CancelFillRacePolicy.CANCEL_WINS
    latency: LatencyModelConfig = Field(default_factory=LatencyModelConfig)
    slippage: SlippageAndImpactConfig = Field(default_factory=SlippageAndImpactConfig)
    friction_sensitivity_multipliers: tuple[Decimal, ...] = (
        Decimal("1"),
        Decimal("1.5"),
        Decimal("2"),
        Decimal("3"),
    )

    @field_validator("min_execution_grade", mode="before")
    @classmethod
    def _val_grade(cls, value: object) -> HistoricalDataGrade:
        grade = _validate_str_enum(value, HistoricalDataGrade, "min_execution_grade")
        if grade == HistoricalDataGrade.REJECTED:
            raise ExecutionValidationError("min_execution_grade cannot be REJECTED.")
        return grade

    @field_validator("fallback_quote_mode", mode="before")
    @classmethod
    def _val_fb_mode(cls, value: object) -> FallbackQuoteMode:
        return _validate_str_enum(value, FallbackQuoteMode, "fallback_quote_mode")

    @field_validator(
        "allow_estimated_liquidity",
        "allow_assumed_liquidity",
        "allow_one_sided_sell_haircut",
        "allow_non_observed_origin",
        "require_regular_trading_session",
        "reject_inactive_or_expired_contract",
        "require_tick_alignment",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_execution_bool(value, str(info.field_name))

    @field_validator("freeze_policy", mode="before")
    @classmethod
    def _val_freeze_pol(cls, value: object) -> FreezeQuantityPolicy:
        return _validate_str_enum(value, FreezeQuantityPolicy, "freeze_policy")

    @field_validator("depth_overflow_policy", mode="before")
    @classmethod
    def _val_depth_pol(cls, value: object) -> DepthOverflowPolicy:
        return _validate_str_enum(value, DepthOverflowPolicy, "depth_overflow_policy")

    @field_validator("ohlcv_ambiguous_limit_policy", mode="before")
    @classmethod
    def _val_ohlcv_pol(cls, value: object) -> OHLCVAmbiguousLimitPolicy:
        return _validate_str_enum(value, OHLCVAmbiguousLimitPolicy, "ohlcv_ambiguous_limit_policy")

    @field_validator("cancel_fill_race_policy", mode="before")
    @classmethod
    def _val_race_pol(cls, value: object) -> CancelFillRacePolicy:
        return _validate_str_enum(value, CancelFillRacePolicy, "cancel_fill_race_policy")

    @field_validator("friction_sensitivity_multipliers", mode="before")
    @classmethod
    def _val_mults(cls, value: object) -> tuple[Decimal, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ExecutionValidationError("friction_sensitivity_multipliers must be a sequence.")
        if len(value) > MAX_SENSITIVITY_MULTIPLIERS:
            raise ExecutionResourceLimitError(
                f"friction_sensitivity_multipliers exceeds maximum ({MAX_SENSITIVITY_MULTIPLIERS})."
            )
        if not value:
            raise ExecutionValidationError("friction_sensitivity_multipliers cannot be empty.")
        cleaned = tuple(
            validate_execution_positive_decimal(item, f"multiplier[{idx}]")
            for idx, item in enumerate(value)
        )
        return tuple(sorted(set(cleaned)))

    @model_validator(mode="after")
    def _validate_policy_coherence(self) -> ExecutionPolicyConfig:
        if self.allow_one_sided_sell_haircut and self.slippage.one_sided_sell_haircut_ratio is None:
            raise ExecutionValidationError(
                "allow_one_sided_sell_haircut=True requires slippage.one_sided_sell_haircut_ratio."
            )
        return self


class OrderRequest(BaseModel):
    """Immutable simulation order instruction with strict quantity and limit invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_id: str
    client_order_id: str | None = None
    parent_package_id: str | None = None
    leg_index: int | None = None
    canonical_instrument_id: str
    side: OrderSide
    order_type: OrderType
    time_in_force: TimeInForce = TimeInForce.DAY
    quantity: Decimal
    limit_price: Decimal | None = None
    decision_timestamp_utc: datetime
    position_intent: OrderPositionIntent = OrderPositionIntent.UNSPECIFIED
    expires_at_utc: datetime | None = None
    currency: str
    allow_fractional_quantity: bool = False
    metadata: Mapping[str, str] = Field(default_factory=_empty_str_map)

    @field_validator("order_id", "canonical_instrument_id", mode="before")
    @classmethod
    def _val_req_ids(cls, value: object, info: Any) -> str:
        return validate_execution_id(value, str(info.field_name))

    @field_validator("client_order_id", "parent_package_id", mode="before")
    @classmethod
    def _val_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_execution_optional_id(value, str(info.field_name))

    @field_validator("leg_index", mode="before")
    @classmethod
    def _val_leg_idx(cls, value: object) -> int | None:
        if value is None:
            return None
        return validate_execution_int(value, "leg_index", minimum=0, maximum=1_000)

    @field_validator("side", mode="before")
    @classmethod
    def _val_side(cls, value: object) -> OrderSide:
        return _validate_str_enum(value, OrderSide, "side")

    @field_validator("order_type", mode="before")
    @classmethod
    def _val_otype(cls, value: object) -> OrderType:
        return _validate_str_enum(value, OrderType, "order_type")

    @field_validator("time_in_force", mode="before")
    @classmethod
    def _val_tif(cls, value: object) -> TimeInForce:
        return _validate_str_enum(value, TimeInForce, "time_in_force")

    @field_validator("position_intent", mode="before")
    @classmethod
    def _val_intent(cls, value: object) -> OrderPositionIntent:
        return _validate_str_enum(value, OrderPositionIntent, "position_intent")

    @field_validator("quantity", mode="before")
    @classmethod
    def _val_qty(cls, value: object) -> Decimal:
        return validate_execution_positive_decimal(value, "quantity")

    @field_validator("limit_price", mode="before")
    @classmethod
    def _val_limit(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_execution_positive_decimal(value, "limit_price")

    @field_validator("decision_timestamp_utc", mode="before")
    @classmethod
    def _val_dec_ts(cls, value: object) -> datetime:
        return validate_execution_utc(value, "decision_timestamp_utc")

    @field_validator("expires_at_utc", mode="before")
    @classmethod
    def _val_exp_ts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_execution_utc(value, "expires_at_utc")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_execution_currency(value, "currency")

    @field_validator("allow_fractional_quantity", mode="before")
    @classmethod
    def _val_frac(cls, value: object) -> bool:
        return validate_execution_bool(value, "allow_fractional_quantity")

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta_before(cls, value: object) -> Mapping[str, str]:
        return freeze_string_mapping(value, "metadata")

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_order_invariants(self) -> OrderRequest:
        object.__setattr__(self, "metadata", freeze_string_mapping(self.metadata, "metadata"))
        if (
            not self.allow_fractional_quantity
            and self.quantity != self.quantity.to_integral_value()
        ):
            raise ExecutionValidationError(
                f"quantity ({self.quantity}) must be an exact integer contract count unless "
                "allow_fractional_quantity=True."
            )
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ExecutionValidationError("LIMIT order must specify positive limit_price.")
        if self.order_type == OrderType.MARKET and self.limit_price is not None:
            raise ExecutionValidationError("MARKET order cannot specify limit_price.")
        if self.expires_at_utc is not None and self.expires_at_utc < self.decision_timestamp_utc:
            raise ExecutionValidationError("expires_at_utc cannot precede decision_timestamp_utc.")
        return self


class CancelOrderRequest(BaseModel):
    """Immutable cancellation instruction with explicit latency and effective timestamp."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cancel_request_id: str
    order_id: str
    requested_at_utc: datetime
    cancel_latency_ms: int = 0
    reason: str | None = None

    @field_validator("cancel_request_id", "order_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_execution_id(value, str(info.field_name))

    @field_validator("requested_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_execution_utc(value, "requested_at_utc")

    @field_validator("cancel_latency_ms", mode="before")
    @classmethod
    def _val_ms(cls, value: object) -> int:
        return validate_execution_int(
            value, "cancel_latency_ms", minimum=0, maximum=_MAX_LATENCY_MS
        )

    @field_validator("reason", mode="before")
    @classmethod
    def _val_reason(cls, value: object) -> str | None:
        return validate_execution_optional_id(value, "reason", max_length=256)

    @property
    def effective_cancel_utc(self) -> datetime:
        """Earliest UTC timestamp at which the exchange cancellation takes effect."""
        return self.requested_at_utc + timedelta(milliseconds=self.cancel_latency_ms)


class OrderLifecycleEvent(BaseModel):
    """Immutable state-transition record in an order's complete causal history."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_index: int
    order_id: str
    from_status: OrderStatus | None
    to_status: OrderStatus
    timestamp_utc: datetime
    reason: str | None = None
    fill_id: str | None = None

    @field_validator("event_index", mode="before")
    @classmethod
    def _val_idx(cls, value: object) -> int:
        return validate_execution_int(value, "event_index", minimum=0, maximum=1_000_000)

    @field_validator("order_id", mode="before")
    @classmethod
    def _val_oid(cls, value: object) -> str:
        return validate_execution_id(value, "order_id")

    @field_validator("from_status", mode="before")
    @classmethod
    def _val_from(cls, value: object) -> OrderStatus | None:
        if value is None:
            return None
        return _validate_str_enum(value, OrderStatus, "from_status")

    @field_validator("to_status", mode="before")
    @classmethod
    def _val_to(cls, value: object) -> OrderStatus:
        return _validate_str_enum(value, OrderStatus, "to_status")

    @field_validator("timestamp_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_execution_utc(value, "timestamp_utc")

    @field_validator("reason", "fill_id", mode="before")
    @classmethod
    def _val_opts(cls, value: object, info: Any) -> str | None:
        return validate_execution_optional_id(value, str(info.field_name), max_length=256)


class LiquidityEvaluation(BaseModel):
    """Transparent provenance classification of available fillable quantity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_kind: LiquiditySourceKind
    available_quantity: Decimal
    l1_depth_quantity: Decimal | None = None
    volume_cap_quantity: Decimal | None = None
    reason: str
    provenance_flags: tuple[ExecutionProvenanceFlag, ...] = ()

    @field_validator("source_kind", mode="before")
    @classmethod
    def _val_sk(cls, value: object) -> LiquiditySourceKind:
        return _validate_str_enum(value, LiquiditySourceKind, "source_kind")

    @field_validator("available_quantity", mode="before")
    @classmethod
    def _val_aq(cls, value: object) -> Decimal:
        return validate_execution_non_negative_decimal(value, "available_quantity")

    @field_validator("l1_depth_quantity", "volume_cap_quantity", mode="before")
    @classmethod
    def _val_opt_qty(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("reason", mode="before")
    @classmethod
    def _val_reason(cls, value: object) -> str:
        return validate_execution_id(value, "reason", max_length=512)

    @model_validator(mode="after")
    def _validate_liq_invariants(self) -> LiquidityEvaluation:
        if self.source_kind == LiquiditySourceKind.UNAVAILABLE and self.available_quantity != _ZERO:
            raise ExecutionValidationError(
                "UNAVAILABLE liquidity evaluation must have available_quantity == 0."
            )
        if (
            self.source_kind == LiquiditySourceKind.OBSERVED_L1_SIZE
            and self.l1_depth_quantity is None
        ):
            raise ExecutionValidationError(
                "OBSERVED_L1_SIZE liquidity requires non-None l1_depth_quantity."
            )
        return self


class FillPricingBreakdown(BaseModel):
    """Transparent decomposition of anchor, slippage, market impact, and tick rounding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    quote_basis: ExecutionQuoteBasis
    anchor_price: Decimal
    latency_slippage_per_unit: Decimal
    depth_impact_per_unit: Decimal
    fallback_spread_per_unit: Decimal
    raw_execution_price: Decimal
    tick_size: Decimal
    rounded_fill_price: Decimal
    rounding_adjustment_per_unit: Decimal
    bid_at_exec: Decimal | None = None
    ask_at_exec: Decimal | None = None
    observed_l1_depth: Decimal | None = None
    liquidity_source: LiquiditySourceKind
    quote_timestamp_utc: datetime | None = None
    quote_available_at_utc: datetime | None = None
    quote_grade: HistoricalDataGrade | None = None
    quote_origin: DataOrigin | None = None
    quote_source: str | None = None

    @field_validator("quote_basis", mode="before")
    @classmethod
    def _val_qb(cls, value: object) -> ExecutionQuoteBasis:
        return _validate_str_enum(value, ExecutionQuoteBasis, "quote_basis")

    @field_validator("liquidity_source", mode="before")
    @classmethod
    def _val_ls(cls, value: object) -> LiquiditySourceKind:
        return _validate_str_enum(value, LiquiditySourceKind, "liquidity_source")

    @field_validator(
        "anchor_price",
        "raw_execution_price",
        "tick_size",
        "rounded_fill_price",
        mode="before",
    )
    @classmethod
    def _val_pos_px(cls, value: object, info: Any) -> Decimal:
        return validate_execution_positive_decimal(value, str(info.field_name))

    @field_validator(
        "latency_slippage_per_unit",
        "depth_impact_per_unit",
        "fallback_spread_per_unit",
        "rounding_adjustment_per_unit",
        mode="before",
    )
    @classmethod
    def _val_nonneg_slip(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("bid_at_exec", "ask_at_exec", "observed_l1_depth", mode="before")
    @classmethod
    def _val_opt_nonneg(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("quote_timestamp_utc", "quote_available_at_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_execution_utc(value, str(info.field_name))

    @field_validator("quote_grade", mode="before")
    @classmethod
    def _val_opt_grade(cls, value: object) -> HistoricalDataGrade | None:
        if value is None:
            return None
        return _validate_str_enum(value, HistoricalDataGrade, "quote_grade")

    @field_validator("quote_origin", mode="before")
    @classmethod
    def _val_opt_orig(cls, value: object) -> DataOrigin | None:
        if value is None:
            return None
        return _validate_str_enum(value, DataOrigin, "quote_origin")

    @field_validator("quote_source", mode="before")
    @classmethod
    def _val_qsrc(cls, value: object) -> str | None:
        return validate_execution_optional_id(value, "quote_source")


class FrictionSensitivityPoint(BaseModel):
    """Counterfactual fill price sensitivity across scaled friction multipliers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    multiplier: Decimal
    modeled_slippage_per_unit: Decimal
    fill_price: Decimal
    gross_notional_delta_vs_base: Decimal

    @field_validator("multiplier", "fill_price", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: Any) -> Decimal:
        return validate_execution_positive_decimal(value, str(info.field_name))

    @field_validator("modeled_slippage_per_unit", mode="before")
    @classmethod
    def _val_nonneg(cls, value: object) -> Decimal:
        return validate_execution_non_negative_decimal(value, "modeled_slippage_per_unit")

    @field_validator("gross_notional_delta_vs_base", mode="before")
    @classmethod
    def _val_signed(cls, value: object) -> Decimal:
        return validate_execution_decimal_bounds(value, "gross_notional_delta_vs_base")


class FillRecord(BaseModel):
    """Immutable deterministic partial or complete fill event with fee & pricing audit trail."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fill_id: str
    order_id: str
    slice_index: int = 0
    total_slices: int = 1
    canonical_instrument_id: str
    side: OrderSide
    filled_quantity: Decimal
    contract_multiplier: Decimal
    fill_price: Decimal
    gross_notional_value: Decimal
    currency: str
    executed_at_utc: datetime
    pricing: FillPricingBreakdown
    fee_breakdown: TransactionCostBreakdown
    net_cash_impact: Decimal
    provenance_flags: tuple[ExecutionProvenanceFlag, ...] = ()
    friction_sensitivity: tuple[FrictionSensitivityPoint, ...] = ()

    @field_validator("fill_id", "order_id", "canonical_instrument_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_execution_id(value, str(info.field_name))

    @field_validator("slice_index", mode="before")
    @classmethod
    def _val_sidx(cls, value: object) -> int:
        return validate_execution_int(value, "slice_index", minimum=0, maximum=1_000)

    @field_validator("total_slices", mode="before")
    @classmethod
    def _val_tslices(cls, value: object) -> int:
        return validate_execution_int(value, "total_slices", minimum=1, maximum=1_000)

    @field_validator("side", mode="before")
    @classmethod
    def _val_side(cls, value: object) -> OrderSide:
        return _validate_str_enum(value, OrderSide, "side")

    @field_validator(
        "filled_quantity",
        "contract_multiplier",
        "fill_price",
        "gross_notional_value",
        mode="before",
    )
    @classmethod
    def _val_pos_dec(cls, value: object, info: Any) -> Decimal:
        return validate_execution_positive_decimal(value, str(info.field_name))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_execution_currency(value, "currency")

    @field_validator("executed_at_utc", mode="before")
    @classmethod
    def _val_exec_ts(cls, value: object) -> datetime:
        return validate_execution_utc(value, "executed_at_utc")

    @field_validator("net_cash_impact", mode="before")
    @classmethod
    def _val_cash(cls, value: object) -> Decimal:
        return validate_execution_decimal_bounds(value, "net_cash_impact")

    @model_validator(mode="after")
    def _validate_fill_invariants(self) -> FillRecord:
        if self.slice_index >= self.total_slices:
            raise ExecutionValidationError("slice_index must be strictly < total_slices.")
        if self.currency != self.fee_breakdown.currency:
            raise ExecutionValidationError("Fill currency disagrees with fee_breakdown currency.")
        if self.side != self.fee_breakdown.side:
            raise ExecutionValidationError("Fill side disagrees with fee_breakdown side.")
        with isolated_execution_decimal_context():
            expected_gross = self.fill_price * self.contract_multiplier * self.filled_quantity
            if self.gross_notional_value != expected_gross:
                raise ExecutionValidationError(
                    f"gross_notional_value ({self.gross_notional_value}) != "
                    f"fill_price * multiplier * qty ({expected_gross})."
                )
            expected_cash = (
                -(expected_gross + self.fee_breakdown.total_charges)
                if self.side == OrderSide.BUY
                else (expected_gross - self.fee_breakdown.total_charges)
            )
            if self.net_cash_impact != expected_cash:
                raise ExecutionValidationError(
                    f"net_cash_impact ({self.net_cash_impact}) mismatches expected {expected_cash}."
                )
        return self


class OrderStateSnapshot(BaseModel):
    """Immutable point-in-time snapshot of an order's lifecycle and cumulative execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order: OrderRequest
    status: OrderStatus
    submitted_at_utc: datetime | None = None
    accepted_at_utc: datetime | None = None
    eligible_execution_at_utc: datetime | None = None
    terminal_at_utc: datetime | None = None
    requested_quantity: Decimal
    cumulative_filled_quantity: Decimal
    remaining_quantity: Decimal
    average_fill_price: Decimal | None = None
    fills: tuple[FillRecord, ...] = ()
    transitions: tuple[OrderLifecycleEvent, ...] = ()
    rejection_reason: OrderRejectionReason | None = None
    provenance_flags: tuple[ExecutionProvenanceFlag, ...] = ()
    cancel_request: CancelOrderRequest | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _val_status(cls, value: object) -> OrderStatus:
        return _validate_str_enum(value, OrderStatus, "status")

    @field_validator("rejection_reason", mode="before")
    @classmethod
    def _val_rej(cls, value: object) -> OrderRejectionReason | None:
        if value is None:
            return None
        return _validate_str_enum(value, OrderRejectionReason, "rejection_reason")

    @field_validator(
        "submitted_at_utc",
        "accepted_at_utc",
        "eligible_execution_at_utc",
        "terminal_at_utc",
        mode="before",
    )
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_execution_utc(value, str(info.field_name))

    @field_validator("requested_quantity", mode="before")
    @classmethod
    def _val_req_q(cls, value: object) -> Decimal:
        return validate_execution_positive_decimal(value, "requested_quantity")

    @field_validator("cumulative_filled_quantity", "remaining_quantity", mode="before")
    @classmethod
    def _val_nonneg_q(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("average_fill_price", mode="before")
    @classmethod
    def _val_avg_px(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_execution_positive_decimal(value, "average_fill_price")

    @model_validator(mode="after")
    def _validate_snapshot_invariants(self) -> OrderStateSnapshot:
        if len(self.fills) > MAX_FILLS_PER_ORDER:
            raise ExecutionResourceLimitError(
                f"Order fill count ({len(self.fills)}) exceeds maximum ({MAX_FILLS_PER_ORDER})."
            )
        if len(self.transitions) > MAX_ORDER_EVENTS_IN_LEDGER:
            raise ExecutionResourceLimitError(
                f"Order transition count ({len(self.transitions)}) exceeds maximum."
            )
        if self.requested_quantity != self.order.quantity:
            raise ExecutionValidationError("requested_quantity must equal order.quantity.")

        seen_fill_ids: set[str] = set()
        sum_qty = _ZERO
        sum_notional_unit = _ZERO
        for idx, fill in enumerate(self.fills):
            if fill.order_id != self.order.order_id:
                raise ExecutionValidationError("Fill order_id mismatches OrderStateSnapshot.")
            if fill.fill_id in seen_fill_ids:
                raise ExecutionValidationError(f"Duplicate fill_id '{fill.fill_id}' on order.")
            seen_fill_ids.add(fill.fill_id)
            if idx > 0 and fill.executed_at_utc < self.fills[idx - 1].executed_at_utc:
                raise ExecutionValidationError("Fills must have non-decreasing executed_at_utc.")
            sum_qty += fill.filled_quantity
            sum_notional_unit += fill.fill_price * fill.filled_quantity

        with isolated_execution_decimal_context():
            if sum_qty != self.cumulative_filled_quantity:
                raise ExecutionValidationError(
                    "cumulative_filled_quantity must equal sum of fills.filled_quantity."
                )
            if self.cumulative_filled_quantity > self.requested_quantity:
                raise ExecutionValidationError("Overfill invariant violated.")
            if self.cumulative_filled_quantity + self.remaining_quantity != self.requested_quantity:
                raise ExecutionValidationError(
                    "cumulative_filled_quantity + remaining_quantity must equal requested_quantity."
                )
            if sum_qty > _ZERO:
                if self.average_fill_price is None:
                    raise ExecutionValidationError(
                        "average_fill_price required when cumulative_filled_quantity > 0."
                    )
                expected_vwap = sum_notional_unit / sum_qty
                if abs(self.average_fill_price - expected_vwap) > Decimal("1E-18"):
                    raise ExecutionValidationError(
                        "average_fill_price must equal weighted fill VWAP."
                    )
            elif self.average_fill_price is not None:
                raise ExecutionValidationError(
                    "average_fill_price must be None when zero quantity is filled."
                )
        return self


class ExecutionReport(BaseModel):
    """Immutable audited execution report for one order simulation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_state: OrderStateSnapshot
    fills: tuple[FillRecord, ...]
    total_gross_notional: Decimal = Decimal("0")
    total_fees: Decimal = Decimal("0")
    total_net_cash_impact: Decimal = Decimal("0")
    total_slippage_and_impact_cost: Decimal = Decimal("0")
    warnings: tuple[str, ...] = ()
    emitted_events: tuple[SimulationEvent, ...] = ()
    report_sha256: str = ""

    @field_validator(
        "total_gross_notional",
        "total_fees",
        "total_slippage_and_impact_cost",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("total_net_cash_impact", mode="before")
    @classmethod
    def _val_cash(cls, value: object) -> Decimal:
        return validate_execution_decimal_bounds(value, "total_net_cash_impact")

    @model_validator(mode="after")
    def _validate_report_invariants(self) -> ExecutionReport:
        if self.fills != self.order_state.fills:
            raise ExecutionValidationError("ExecutionReport.fills must match order_state.fills.")
        with isolated_execution_decimal_context():
            exp_gross = sum((f.gross_notional_value for f in self.fills), _ZERO)
            exp_fees = sum((f.fee_breakdown.total_charges for f in self.fills), _ZERO)
            exp_cash = sum((f.net_cash_impact for f in self.fills), _ZERO)
            if self.total_gross_notional != exp_gross:
                raise ExecutionValidationError("total_gross_notional disagrees with fills.")
            if self.total_fees != exp_fees:
                raise ExecutionValidationError("total_fees disagrees with fills.")
            if self.total_net_cash_impact != exp_cash:
                raise ExecutionValidationError("total_net_cash_impact disagrees with fills.")
        return self

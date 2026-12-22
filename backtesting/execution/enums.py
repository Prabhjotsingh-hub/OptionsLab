"""Enumerations for Phase 10.5 historical execution simulator and versioned fees."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "BrokeragePricingKind",
    "CancelFillRacePolicy",
    "ChargeRoundingRule",
    "DepthOverflowPolicy",
    "ExecutionProvenanceFlag",
    "ExecutionQuoteBasis",
    "FallbackQuoteMode",
    "FeeChargeBasis",
    "FreezeQuantityPolicy",
    "LiquiditySourceKind",
    "MultiLegExecutionMode",
    "OHLCVAmbiguousLimitPolicy",
    "OrderPositionIntent",
    "OrderRejectionReason",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "SequentialLegOrdering",
    "SimultaneousFillPolicy",
    "StatutoryFeeComponentStatus",
    "TimeInForce",
    "UnhedgedExposureStatus",
]


class OrderSide(StrEnum):
    """Execution trade side (`BUY` crosses ask; `SELL` crosses bid)."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    """Supported historical order instruction types."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"


class TimeInForce(StrEnum):
    """Order lifetime and fill-or-cancel execution instruction."""

    DAY = "DAY"
    IOC = "IOC"
    FOK = "FOK"
    GTC = "GTC"


class OrderPositionIntent(StrEnum):
    """Caller intent metadata attached to an execution order request."""

    OPEN = "OPEN"
    CLOSE = "CLOSE"
    UNWIND_LEGGED = "UNWIND_LEGGED"
    UNSPECIFIED = "UNSPECIFIED"


class OrderStatus(StrEnum):
    """Canonical finite state machine states for simulated order lifecycle tracking."""

    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"
    ACCEPTED = "ACCEPTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    REJECTED = "REJECTED"


class OrderRejectionReason(StrEnum):
    """Deterministic machine-readable rejection reason codes."""

    CAUSAL_LOOKAHEAD_VIOLATION = "CAUSAL_LOOKAHEAD_VIOLATION"
    INACTIVE_OR_SUSPENDED_INSTRUMENT = "INACTIVE_OR_SUSPENDED_INSTRUMENT"
    EXPIRED_CONTRACT = "EXPIRED_CONTRACT"
    OUTSIDE_REGULAR_SESSION = "OUTSIDE_REGULAR_SESSION"
    QUOTE_UNAVAILABLE = "QUOTE_UNAVAILABLE"
    QUALITY_GRADE_REJECTED = "QUALITY_GRADE_REJECTED"
    NON_OBSERVABLE_ORIGIN_REJECTED = "NON_OBSERVABLE_ORIGIN_REJECTED"
    MISSING_TWO_SIDED_QUOTE = "MISSING_TWO_SIDED_QUOTE"
    ONE_SIDED_BOOK_UNFILLABLE = "ONE_SIDED_BOOK_UNFILLABLE"
    EOD_SETTLEMENT_NOT_L1 = "EOD_SETTLEMENT_NOT_L1"
    NON_MARKETABLE_LIMIT = "NON_MARKETABLE_LIMIT"
    OHLCV_AMBIGUOUS_LIMIT = "OHLCV_AMBIGUOUS_LIMIT"
    ZERO_OR_INSUFFICIENT_LIQUIDITY = "ZERO_OR_INSUFFICIENT_LIQUIDITY"
    VOLUME_PARTICIPATION_EXCEEDED = "VOLUME_PARTICIPATION_EXCEEDED"
    FREEZE_QUANTITY_EXCEEDED = "FREEZE_QUANTITY_EXCEEDED"
    INVALID_LOT_OR_TICK = "INVALID_LOT_OR_TICK"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    ALL_OR_NONE_UNSATISFIED = "ALL_OR_NONE_UNSATISFIED"
    INVALID_ORDER_STATE = "INVALID_ORDER_STATE"


class CancelFillRacePolicy(StrEnum):
    """Explicit deterministic tie-breaker when cancel effective timestamp equals fill timestamp."""

    CANCEL_WINS = "CANCEL_WINS"
    FILL_IF_ELIGIBLE = "FILL_IF_ELIGIBLE"


class LiquiditySourceKind(StrEnum):
    """Explicit provenance of available quantity limiting simulated execution size."""

    OBSERVED_L1_SIZE = "OBSERVED_L1_SIZE"
    ESTIMATED_VOLUME_PARTICIPATION = "ESTIMATED_VOLUME_PARTICIPATION"
    ASSUMED_FALLBACK_CAP = "ASSUMED_FALLBACK_CAP"
    UNAVAILABLE = "UNAVAILABLE"


class ExecutionQuoteBasis(StrEnum):
    """Market quote or bar anchor basis used to price an execution evaluation."""

    OBSERVED_TWO_SIDED_L1 = "OBSERVED_TWO_SIDED_L1"
    OBSERVED_TWO_SIDED_NO_DEPTH = "OBSERVED_TWO_SIDED_NO_DEPTH"
    EOD_SETTLEMENT_FALLBACK = "EOD_SETTLEMENT_FALLBACK"
    ONE_SIDED_HAIRCUT_FALLBACK = "ONE_SIDED_HAIRCUT_FALLBACK"
    OHLCV_BAR_ENVELOPE = "OHLCV_BAR_ENVELOPE"
    UNAVAILABLE = "UNAVAILABLE"


class ExecutionProvenanceFlag(StrEnum):
    """Audit flags attached to fills, orders, and execution reports."""

    EXECUTION_L1_QUOTE = "EXECUTION_L1_QUOTE"
    EXECUTION_NO_DEPTH_CAP = "EXECUTION_NO_DEPTH_CAP"
    FALLBACK_SYNTHETIC_SPREAD_USED = "FALLBACK_SYNTHETIC_SPREAD_USED"
    ONE_SIDED_BOOK_REJECTION = "ONE_SIDED_BOOK_REJECTION"
    ONE_SIDED_HAIRCUT_FILL = "ONE_SIDED_HAIRCUT_FILL"
    OHLCV_BAR_CONSERVATIVE_FILL = "OHLCV_BAR_CONSERVATIVE_FILL"
    OHLCV_AMBIGUOUS_LIMIT_REJECTED = "OHLCV_AMBIGUOUS_LIMIT_REJECTED"
    FREEZE_SLICED_EXECUTION = "FREEZE_SLICED_EXECUTION"
    ORDER_REJECTED = "ORDER_REJECTED"
    ORDER_CANCELLED = "ORDER_CANCELLED"
    ORDER_EXPIRED = "ORDER_EXPIRED"
    PARTIAL_FILL_UNFILLED_REMAINDER = "PARTIAL_FILL_UNFILLED_REMAINDER"
    UNHEDGED_LEGGING_EXPOSURE = "UNHEDGED_LEGGING_EXPOSURE"


class FallbackQuoteMode(StrEnum):
    """Gating policy controlling non-L1 quote fallbacks."""

    STRICT_OBSERVED_ONLY = "STRICT_OBSERVED_ONLY"
    ALLOW_SYNTHETIC_SPREAD_FALLBACK = "ALLOW_SYNTHETIC_SPREAD_FALLBACK"
    ALLOW_OHLCV_BAR_CONSERVATIVE = "ALLOW_OHLCV_BAR_CONSERVATIVE"


class FreezeQuantityPolicy(StrEnum):
    """Policy when an order quantity exceeds exchange contract freeze quantity."""

    REJECT_ABOVE_FREEZE = "REJECT_ABOVE_FREEZE"
    SLICE_INTO_CHILD_ORDERS = "SLICE_INTO_CHILD_ORDERS"


class DepthOverflowPolicy(StrEnum):
    """Policy when requested order quantity exceeds visible L1 depth."""

    PARTIAL_FILL_AND_CARRY_OR_CANCEL = "PARTIAL_FILL_AND_CARRY_OR_CANCEL"
    WALK_DEPTH_IMPACT = "WALK_DEPTH_IMPACT"


class OHLCVAmbiguousLimitPolicy(StrEnum):
    """Handling policy when an intraday/daily OHLCV bar makes limit queue fill ambiguous."""

    CONSERVATIVE_REJECT = "CONSERVATIVE_REJECT"
    PESSIMISTIC_TOUCH_FILL = "PESSIMISTIC_TOUCH_FILL"


class MultiLegExecutionMode(StrEnum):
    """Supported execution regimes for multi-leg option packages."""

    SIMULTANEOUS_PACKAGE = "SIMULTANEOUS_PACKAGE"
    SEQUENTIAL_LEG = "SEQUENTIAL_LEG"
    INDEPENDENT_LEG = "INDEPENDENT_LEG"


class SequentialLegOrdering(StrEnum):
    """Leg scheduling sequence for `MultiLegExecutionMode.SEQUENTIAL_LEG`."""

    LONG_HEDGE_FIRST = "LONG_HEDGE_FIRST"
    SHORT_FIRST = "SHORT_FIRST"
    ILLIQUID_FIRST = "ILLIQUID_FIRST"
    LEG_INDEX_ORDER = "LEG_INDEX_ORDER"


class SimultaneousFillPolicy(StrEnum):
    """Ratio-preservation handling under `MultiLegExecutionMode.SIMULTANEOUS_PACKAGE`."""

    ALL_OR_NONE = "ALL_OR_NONE"
    COMMON_RATIO_PRO_RATA = "COMMON_RATIO_PRO_RATA"


class UnhedgedExposureStatus(StrEnum):
    """Classification of residual unhedged leg exposure after multi-leg execution."""

    NONE = "NONE"
    PARTIAL_PACKAGE_UNHEDGED = "PARTIAL_PACKAGE_UNHEDGED"
    LEGGING_GAP_UNHEDGED = "LEGGING_GAP_UNHEDGED"
    ALL_LEGS_UNFILLED = "ALL_LEGS_UNFILLED"


class FeeChargeBasis(StrEnum):
    """Distinguishes option market trades from ITM expiry/exercise settlements."""

    OPTION_TURNOVER_TRADE = "OPTION_TURNOVER_TRADE"
    OPTION_EXERCISE_SETTLEMENT = "OPTION_EXERCISE_SETTLEMENT"


class BrokeragePricingKind(StrEnum):
    """Supported parameterized brokerage fee structures."""

    FLAT_PER_ORDER = "FLAT_PER_ORDER"
    FLAT_PER_CONTRACT = "FLAT_PER_CONTRACT"
    PERCENT_OF_PREMIUM_CAPPED = "PERCENT_OF_PREMIUM_CAPPED"


class ChargeRoundingRule(StrEnum):
    """Explicit Decimal rounding quantization rule for transaction fee components."""

    HALF_EVEN_PAISE = "HALF_EVEN_PAISE"
    HALF_UP_PAISE = "HALF_UP_PAISE"
    HALF_EVEN_RUPEE = "HALF_EVEN_RUPEE"
    HALF_UP_RUPEE = "HALF_UP_RUPEE"
    UNROUNDED = "UNROUNDED"


class StatutoryFeeComponentStatus(StrEnum):
    """Explicit accounting status for each fee/tax component (never silent zeroing)."""

    COMPUTED = "COMPUTED"
    EXPLICITLY_EXEMPT_OR_ZERO = "EXPLICITLY_EXEMPT_OR_ZERO"
    UNCONFIGURED_UNAVAILABLE = "UNCONFIGURED_UNAVAILABLE"

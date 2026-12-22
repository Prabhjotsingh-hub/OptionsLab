"""Pure-Decimal liquidity provenance & capacity evaluation for historical quotes/bars."""

from __future__ import annotations

from decimal import ROUND_FLOOR, Decimal

from backtesting.execution._common import (
    isolated_execution_decimal_context,
    validate_execution_positive_decimal,
)
from backtesting.execution.enums import (
    DepthOverflowPolicy,
    ExecutionProvenanceFlag,
    FallbackQuoteMode,
    LiquiditySourceKind,
    OrderSide,
)
from backtesting.execution.exceptions import ExecutionValidationError
from backtesting.execution.models import ExecutionPolicyConfig, LiquidityEvaluation
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import HistoricalOptionQuote, HistoricalPriceBar

__all__ = [
    "evaluate_bar_liquidity",
    "evaluate_quote_liquidity",
]

_ZERO = Decimal("0")


def _floor_whole_contracts(raw_qty: Decimal, *, allow_fractional: bool) -> Decimal:
    if raw_qty <= _ZERO:
        return _ZERO
    if allow_fractional:
        return raw_qty
    with isolated_execution_decimal_context():
        return raw_qty.to_integral_value(rounding=ROUND_FLOOR)


def evaluate_quote_liquidity(
    *,
    quote: HistoricalOptionQuote,
    quote_grade: HistoricalDataGrade,
    side: OrderSide,
    requested_quantity: Decimal,
    policy: ExecutionPolicyConfig,
    allow_fractional_quantity: bool = False,
) -> LiquidityEvaluation:
    """Classify and quantify fillable contracts on an observed/EOD `HistoricalOptionQuote`.

    Strict non-fabrication guarantees:
    - EOD Bhavcopy (`DataOrigin.EXCHANGE_SETTLEMENT` with missing bid/ask/sizes) is NEVER
      classified as `OBSERVED_L1_SIZE`.
    - `ESTIMATED_VOLUME_PARTICIPATION` requires `policy.allow_estimated_liquidity=True` and
      observed `quote.volume > 0`.
    - `ASSUMED_FALLBACK_CAP` requires `policy.allow_assumed_liquidity=True`.
    """
    if not isinstance(quote, HistoricalOptionQuote):
        raise ExecutionValidationError("quote must be HistoricalOptionQuote.")
    req_qty = validate_execution_positive_decimal(requested_quantity, "requested_quantity")

    is_eod_settlement = (
        quote.provenance.data_origin == DataOrigin.EXCHANGE_SETTLEMENT
        and quote.bid is None
        and quote.ask is None
    )

    if quote_grade == HistoricalDataGrade.REJECTED:
        return LiquidityEvaluation(
            source_kind=LiquiditySourceKind.UNAVAILABLE,
            available_quantity=_ZERO,
            l1_depth_quantity=None,
            volume_cap_quantity=None,
            reason="Quote graded REJECTED cannot supply execution liquidity.",
            provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
        )

    l1_size = quote.ask_size if side == OrderSide.BUY else quote.bid_size
    volume_cap: Decimal | None = None
    if quote.volume is not None and quote.volume > _ZERO:
        with isolated_execution_decimal_context():
            raw_cap = quote.volume * policy.slippage.max_volume_participation_ratio
            volume_cap = _floor_whole_contracts(raw_cap, allow_fractional=allow_fractional_quantity)

    # 1. Observed L1 size path (strictly non-EOD two-sided book depth)
    if (
        not is_eod_settlement
        and l1_size is not None
        and l1_size > _ZERO
        and (quote.ask if side == OrderSide.BUY else quote.bid) is not None
    ):
        # Optional participation cap check when volume is reported
        flags: list[ExecutionProvenanceFlag] = [ExecutionProvenanceFlag.EXECUTION_L1_QUOTE]
        eff_l1 = l1_size
        if not allow_fractional_quantity:
            eff_l1 = _floor_whole_contracts(l1_size, allow_fractional=False)
        if (
            req_qty > eff_l1
            and policy.depth_overflow_policy == DepthOverflowPolicy.WALK_DEPTH_IMPACT
            and policy.allow_estimated_liquidity
            and volume_cap is not None
            and volume_cap > eff_l1
        ):
            # Depth walk accesses additional estimated participation volume up to volume_cap
            return LiquidityEvaluation(
                source_kind=LiquiditySourceKind.ESTIMATED_VOLUME_PARTICIPATION,
                available_quantity=volume_cap,
                l1_depth_quantity=eff_l1,
                volume_cap_quantity=volume_cap,
                reason=("Observed L1 depth walked with estimated volume participation cap."),
                provenance_flags=tuple(flags),
            )
        avail = eff_l1
        if volume_cap is not None and volume_cap > _ZERO:
            avail = min(eff_l1, volume_cap) if req_qty > eff_l1 else eff_l1
        return LiquidityEvaluation(
            source_kind=LiquiditySourceKind.OBSERVED_L1_SIZE,
            available_quantity=avail,
            l1_depth_quantity=eff_l1,
            volume_cap_quantity=volume_cap,
            reason="Observed L1 top-of-book depth from historical quote.",
            provenance_flags=tuple(flags),
        )

    # 2. Explicit EOD / No-Depth observed quotes: MUST NOT claim OBSERVED_L1_SIZE
    if policy.allow_estimated_liquidity and volume_cap is not None and volume_cap > _ZERO:
        flags = [ExecutionProvenanceFlag.EXECUTION_NO_DEPTH_CAP]
        if is_eod_settlement:
            flags.append(ExecutionProvenanceFlag.FALLBACK_SYNTHETIC_SPREAD_USED)
        return LiquidityEvaluation(
            source_kind=LiquiditySourceKind.ESTIMATED_VOLUME_PARTICIPATION,
            available_quantity=volume_cap,
            l1_depth_quantity=None,
            volume_cap_quantity=volume_cap,
            reason="Estimated execution capacity from observed volume * max_participation_ratio.",
            provenance_flags=tuple(flags),
        )

    is_one_sided_sell_haircut = (
        side == OrderSide.SELL
        and quote.bid is None
        and quote.ask is not None
        and policy.allow_one_sided_sell_haircut
    )
    can_use_assumed_cap = policy.allow_assumed_liquidity and (
        policy.fallback_quote_mode == FallbackQuoteMode.ALLOW_SYNTHETIC_SPREAD_FALLBACK
        or (quote.bid is not None and quote.ask is not None)
        or is_one_sided_sell_haircut
    )
    if can_use_assumed_cap:
        assumed_cap = _floor_whole_contracts(
            policy.slippage.fallback_max_contracts_per_bar,
            allow_fractional=allow_fractional_quantity,
        )
        if assumed_cap > _ZERO:
            flags = [ExecutionProvenanceFlag.EXECUTION_NO_DEPTH_CAP]
            if is_eod_settlement:
                flags.append(ExecutionProvenanceFlag.FALLBACK_SYNTHETIC_SPREAD_USED)
            return LiquidityEvaluation(
                source_kind=LiquiditySourceKind.ASSUMED_FALLBACK_CAP,
                available_quantity=assumed_cap,
                l1_depth_quantity=None,
                volume_cap_quantity=None,
                reason="Assumed conservative fallback contracts/bar cap applied without L1 depth.",
                provenance_flags=tuple(flags),
            )

    return LiquidityEvaluation(
        source_kind=LiquiditySourceKind.UNAVAILABLE,
        available_quantity=_ZERO,
        l1_depth_quantity=l1_size,
        volume_cap_quantity=volume_cap,
        reason=(
            "No observed L1 depth available (EOD settlement or missing quote size) and "
            "estimated/assumed fallback liquidity is disabled."
        ),
        provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
    )


def evaluate_bar_liquidity(
    *,
    bar: HistoricalPriceBar,
    policy: ExecutionPolicyConfig,
    allow_fractional_quantity: bool = False,
) -> LiquidityEvaluation:
    """Estimate conservative capacity strictly from an OHLCV bar (never labeled L1 depth)."""
    if not isinstance(bar, HistoricalPriceBar):
        raise ExecutionValidationError("bar must be HistoricalPriceBar.")
    if policy.fallback_quote_mode != FallbackQuoteMode.ALLOW_OHLCV_BAR_CONSERVATIVE:
        return LiquidityEvaluation(
            source_kind=LiquiditySourceKind.UNAVAILABLE,
            available_quantity=_ZERO,
            l1_depth_quantity=None,
            volume_cap_quantity=None,
            reason="OHLCV bar liquidity disabled under current fallback_quote_mode.",
            provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
        )

    if bar.volume is not None and bar.volume > _ZERO and policy.allow_estimated_liquidity:
        with isolated_execution_decimal_context():
            cap = _floor_whole_contracts(
                bar.volume * policy.slippage.max_volume_participation_ratio,
                allow_fractional=allow_fractional_quantity,
            )
        if cap > _ZERO:
            return LiquidityEvaluation(
                source_kind=LiquiditySourceKind.ESTIMATED_VOLUME_PARTICIPATION,
                available_quantity=cap,
                l1_depth_quantity=None,
                volume_cap_quantity=cap,
                reason="OHLCV bar estimated capacity from bar.volume * max_participation_ratio.",
                provenance_flags=(ExecutionProvenanceFlag.OHLCV_BAR_CONSERVATIVE_FILL,),
            )

    if policy.allow_assumed_liquidity and bar.volume != _ZERO:
        assumed_cap = _floor_whole_contracts(
            policy.slippage.fallback_max_contracts_per_bar,
            allow_fractional=allow_fractional_quantity,
        )
        return LiquidityEvaluation(
            source_kind=LiquiditySourceKind.ASSUMED_FALLBACK_CAP,
            available_quantity=assumed_cap,
            l1_depth_quantity=None,
            volume_cap_quantity=None,
            reason="Assumed conservative OHLCV fallback contract cap.",
            provenance_flags=(ExecutionProvenanceFlag.OHLCV_BAR_CONSERVATIVE_FILL,),
        )

    return LiquidityEvaluation(
        source_kind=LiquiditySourceKind.UNAVAILABLE,
        available_quantity=_ZERO,
        l1_depth_quantity=None,
        volume_cap_quantity=_ZERO if bar.volume == _ZERO else None,
        reason="OHLCV bar has zero volume or estimated/assumed liquidity disabled.",
        provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
    )

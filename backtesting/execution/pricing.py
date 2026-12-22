"""Pure-Decimal execution anchor, slippage, market impact, limit & tick pricing."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, Overflow

from backtesting.execution._common import (
    isolated_execution_decimal_context,
    round_price_to_tick_against_trader,
)
from backtesting.execution.enums import (
    ExecutionProvenanceFlag,
    ExecutionQuoteBasis,
    FallbackQuoteMode,
    LiquiditySourceKind,
    OHLCVAmbiguousLimitPolicy,
    OrderRejectionReason,
    OrderSide,
    OrderType,
)
from backtesting.execution.exceptions import ExecutionPricingError, ExecutionValidationError
from backtesting.execution.models import (
    ExecutionPolicyConfig,
    FillPricingBreakdown,
    FrictionSensitivityPoint,
    LiquidityEvaluation,
)
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import HistoricalOptionQuote, HistoricalPriceBar

__all__ = [
    "QuotePriceOutcome",
    "compute_friction_sensitivity",
    "price_order_against_bar",
    "price_order_against_quote",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TEN_THOUSAND = Decimal("10000")
_HALF = Decimal("0.5")


@dataclass(frozen=True)
class QuotePriceOutcome:
    """Deterministic pricing evaluation outcome (either priced fill details or explicit reject)."""

    accepted: bool
    pricing: FillPricingBreakdown | None = None
    rejection_reason: OrderRejectionReason | None = None
    provenance_flags: tuple[ExecutionProvenanceFlag, ...] = ()
    warnings: tuple[str, ...] = ()


def _decimal_power_unit_ratio(ratio: Decimal, exponent: Decimal) -> Decimal:
    """Compute `ratio ** exponent` strictly in isolated Decimal for `ratio in [0, 1]`."""
    if ratio <= _ZERO:
        return _ZERO
    if exponent == _ZERO:
        return _ONE
    if exponent == _HALF:
        return ratio.sqrt()
    if exponent == _ONE:
        return ratio
    return ratio**exponent


def _compute_slippage_and_impact(
    *,
    anchor: Decimal,
    fill_quantity: Decimal,
    liquidity: LiquidityEvaluation,
    observed_volatility: Decimal | None,
    policy: ExecutionPolicyConfig,
    has_missing_depth: bool,
) -> tuple[Decimal, Decimal]:
    """Compute `(latency_slippage_per_unit, depth_impact_per_unit)` strictly >= 0."""
    slip_cfg = policy.slippage
    try:
        with isolated_execution_decimal_context():
            latency_slip = anchor * (slip_cfg.latency_slippage_bps / _TEN_THOUSAND)
            missing_depth_slip = (
                anchor * (slip_cfg.missing_depth_slippage_bps / _TEN_THOUSAND)
                if has_missing_depth
                else _ZERO
            )
            overflowed = (
                liquidity.l1_depth_quantity is not None
                and fill_quantity > liquidity.l1_depth_quantity
            )
            base_overflow = (
                anchor * (slip_cfg.base_overflow_slippage_bps / _TEN_THOUSAND)
                if overflowed
                else _ZERO
            )
            vol = (
                observed_volatility
                if observed_volatility is not None
                else slip_cfg.assumed_volatility_proxy
            )
            concavity_impact = _ZERO
            if (
                slip_cfg.impact_coefficient > _ZERO
                and vol > _ZERO
                and liquidity.volume_cap_quantity is not None
                and liquidity.volume_cap_quantity > _ZERO
            ):
                max_part = slip_cfg.max_volume_participation_ratio
                # Volume cap already multiplied bar_vol * max_part; recover bar_vol exactly
                est_bar_vol = liquidity.volume_cap_quantity / max_part
                if est_bar_vol > _ZERO:
                    part_ratio = min(_ONE, fill_quantity / est_bar_vol)
                    scaled_pow = _decimal_power_unit_ratio(part_ratio, slip_cfg.impact_exponent)
                    concavity_impact = anchor * slip_cfg.impact_coefficient * vol * scaled_pow

            return latency_slip, missing_depth_slip + base_overflow + concavity_impact
    except (InvalidOperation, Overflow) as exc:
        raise ExecutionPricingError(f"Decimal error computing slippage/impact: {exc}") from exc


def _finalize_fill_price(
    *,
    side: OrderSide,
    order_type: OrderType,
    limit_price: Decimal | None,
    quote_basis: ExecutionQuoteBasis,
    anchor_price: Decimal,
    latency_slippage: Decimal,
    depth_impact: Decimal,
    fallback_spread: Decimal,
    tick_size: Decimal,
    require_tick_alignment: bool,
    liquidity_source: LiquiditySourceKind,
    bid_at_exec: Decimal | None = None,
    ask_at_exec: Decimal | None = None,
    observed_l1_depth: Decimal | None = None,
    quote_ts: HistoricalOptionQuote | None = None,
    quote_grade: HistoricalDataGrade | None = None,
    bar_ts: HistoricalPriceBar | None = None,
    flags: tuple[ExecutionProvenanceFlag, ...],
    warnings: tuple[str, ...] = (),
) -> QuotePriceOutcome:
    try:
        with isolated_execution_decimal_context():
            total_adverse = latency_slippage + depth_impact + fallback_spread
            if side == OrderSide.BUY:
                raw_price = anchor_price + total_adverse
            else:
                raw_price = anchor_price - total_adverse
                if raw_price < tick_size:
                    raw_price = tick_size

            rounded_price = (
                round_price_to_tick_against_trader(raw_price, tick_size, side)
                if require_tick_alignment
                else raw_price
            )

            # Enforce limit boundary strictly: never fill worse than limit_price
            if order_type == OrderType.LIMIT:
                if limit_price is None:
                    raise ExecutionValidationError("LIMIT order missing limit_price.")
                if side == OrderSide.BUY and rounded_price > limit_price:
                    return QuotePriceOutcome(
                        accepted=False,
                        rejection_reason=OrderRejectionReason.NON_MARKETABLE_LIMIT,
                        provenance_flags=(*flags, ExecutionProvenanceFlag.ORDER_REJECTED),
                        warnings=warnings,
                    )
                if side == OrderSide.SELL and rounded_price < limit_price:
                    return QuotePriceOutcome(
                        accepted=False,
                        rejection_reason=OrderRejectionReason.NON_MARKETABLE_LIMIT,
                        provenance_flags=(*flags, ExecutionProvenanceFlag.ORDER_REJECTED),
                        warnings=warnings,
                    )

            rounding_adj = abs(rounded_price - raw_price)
            q_ts = (
                quote_ts.quote_timestamp_utc
                if quote_ts is not None
                else (bar_ts.observation_timestamp_utc if bar_ts is not None else None)
            )
            q_avail = (
                quote_ts.available_at_utc
                if quote_ts is not None
                else (bar_ts.available_at_utc if bar_ts is not None else None)
            )
            q_orig = (
                quote_ts.provenance.data_origin
                if quote_ts is not None
                else (bar_ts.provenance.data_origin if bar_ts is not None else None)
            )
            q_src = (
                quote_ts.provenance.source
                if quote_ts is not None
                else (bar_ts.provenance.source if bar_ts is not None else None)
            )

            breakdown = FillPricingBreakdown(
                quote_basis=quote_basis,
                anchor_price=anchor_price,
                latency_slippage_per_unit=latency_slippage,
                depth_impact_per_unit=depth_impact,
                fallback_spread_per_unit=fallback_spread,
                raw_execution_price=raw_price,
                tick_size=tick_size,
                rounded_fill_price=rounded_price,
                rounding_adjustment_per_unit=rounding_adj,
                bid_at_exec=bid_at_exec,
                ask_at_exec=ask_at_exec,
                observed_l1_depth=observed_l1_depth,
                liquidity_source=liquidity_source,
                quote_timestamp_utc=q_ts,
                quote_available_at_utc=q_avail,
                quote_grade=quote_grade,
                quote_origin=q_orig,
                quote_source=q_src,
            )
            return QuotePriceOutcome(
                accepted=True,
                pricing=breakdown,
                provenance_flags=flags,
                warnings=warnings,
            )
    except (InvalidOperation, Overflow) as exc:
        raise ExecutionPricingError(f"Decimal error finalizing fill price: {exc}") from exc


def price_order_against_quote(
    *,
    quote: HistoricalOptionQuote,
    quote_grade: HistoricalDataGrade,
    side: OrderSide,
    order_type: OrderType,
    limit_price: Decimal | None,
    fill_quantity: Decimal,
    liquidity: LiquidityEvaluation,
    tick_size: Decimal,
    policy: ExecutionPolicyConfig,
) -> QuotePriceOutcome:
    """Compute realistic spread-crossing / fallback execution pricing from a historical quote."""
    if not isinstance(quote, HistoricalOptionQuote):
        raise ExecutionValidationError("quote must be HistoricalOptionQuote.")
    if liquidity.available_quantity <= _ZERO or fill_quantity <= _ZERO:
        return QuotePriceOutcome(
            accepted=False,
            rejection_reason=OrderRejectionReason.ZERO_OR_INSUFFICIENT_LIQUIDITY,
            provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
        )

    is_eod = (
        quote.provenance.data_origin == DataOrigin.EXCHANGE_SETTLEMENT
        and quote.bid is None
        and quote.ask is None
    )
    warnings: list[str] = []

    # 1. Observed two-sided quote (`BUY -> ask`, `SELL -> bid`)
    if quote.bid is not None and quote.ask is not None:
        anchor = quote.ask if side == OrderSide.BUY else quote.bid
        if anchor <= _ZERO:
            return QuotePriceOutcome(
                accepted=False,
                rejection_reason=OrderRejectionReason.ONE_SIDED_BOOK_UNFILLABLE,
                provenance_flags=(
                    ExecutionProvenanceFlag.ONE_SIDED_BOOK_REJECTION,
                    ExecutionProvenanceFlag.ORDER_REJECTED,
                ),
            )
        l1_depth = quote.ask_size if side == OrderSide.BUY else quote.bid_size
        has_missing_depth = l1_depth is None or l1_depth <= _ZERO
        basis = (
            ExecutionQuoteBasis.OBSERVED_TWO_SIDED_NO_DEPTH
            if has_missing_depth
            else ExecutionQuoteBasis.OBSERVED_TWO_SIDED_L1
        )
        flags = list(liquidity.provenance_flags)
        if has_missing_depth and ExecutionProvenanceFlag.EXECUTION_NO_DEPTH_CAP not in flags:
            flags.append(ExecutionProvenanceFlag.EXECUTION_NO_DEPTH_CAP)
        elif not has_missing_depth and ExecutionProvenanceFlag.EXECUTION_L1_QUOTE not in flags:
            flags.append(ExecutionProvenanceFlag.EXECUTION_L1_QUOTE)

        lat_slip, dep_impact = _compute_slippage_and_impact(
            anchor=anchor,
            fill_quantity=fill_quantity,
            liquidity=liquidity,
            observed_volatility=quote.observed_implied_volatility,
            policy=policy,
            has_missing_depth=has_missing_depth,
        )
        return _finalize_fill_price(
            side=side,
            order_type=order_type,
            limit_price=limit_price,
            quote_basis=basis,
            anchor_price=anchor,
            latency_slippage=lat_slip,
            depth_impact=dep_impact,
            fallback_spread=_ZERO,
            tick_size=tick_size,
            require_tick_alignment=policy.require_tick_alignment,
            liquidity_source=liquidity.source_kind,
            bid_at_exec=quote.bid,
            ask_at_exec=quote.ask,
            observed_l1_depth=l1_depth,
            quote_ts=quote,
            quote_grade=quote_grade,
            flags=tuple(flags),
            warnings=tuple(warnings),
        )

    # 2. One-sided book protection (never fall back to LTP/mid when counterparty side missing)
    if (quote.bid is None) != (quote.ask is None):
        target_side_px = quote.ask if side == OrderSide.BUY else quote.bid
        if target_side_px is not None and target_side_px > _ZERO:
            lat_slip, dep_impact = _compute_slippage_and_impact(
                anchor=target_side_px,
                fill_quantity=fill_quantity,
                liquidity=liquidity,
                observed_volatility=quote.observed_implied_volatility,
                policy=policy,
                has_missing_depth=(
                    (quote.ask_size if side == OrderSide.BUY else quote.bid_size) is None
                ),
            )
            return _finalize_fill_price(
                side=side,
                order_type=order_type,
                limit_price=limit_price,
                quote_basis=ExecutionQuoteBasis.OBSERVED_TWO_SIDED_NO_DEPTH,
                anchor_price=target_side_px,
                latency_slippage=lat_slip,
                depth_impact=dep_impact,
                fallback_spread=_ZERO,
                tick_size=tick_size,
                require_tick_alignment=policy.require_tick_alignment,
                liquidity_source=liquidity.source_kind,
                bid_at_exec=quote.bid,
                ask_at_exec=quote.ask,
                observed_l1_depth=quote.ask_size if side == OrderSide.BUY else quote.bid_size,
                quote_ts=quote,
                quote_grade=quote_grade,
                flags=liquidity.provenance_flags,
            )

        if (
            side == OrderSide.SELL
            and quote.ask is not None
            and quote.ask > _ZERO
            and policy.allow_one_sided_sell_haircut
            and policy.slippage.one_sided_sell_haircut_ratio is not None
        ):
            with isolated_execution_decimal_context():
                anchor = max(tick_size, quote.ask * policy.slippage.one_sided_sell_haircut_ratio)
            warnings.append("ONE_SIDED_SELL_HAIRCUT_APPLIED: missing bid replaced conservatively.")
            lat_slip, dep_impact = _compute_slippage_and_impact(
                anchor=anchor,
                fill_quantity=fill_quantity,
                liquidity=liquidity,
                observed_volatility=quote.observed_implied_volatility,
                policy=policy,
                has_missing_depth=True,
            )
            return _finalize_fill_price(
                side=side,
                order_type=order_type,
                limit_price=limit_price,
                quote_basis=ExecutionQuoteBasis.ONE_SIDED_HAIRCUT_FALLBACK,
                anchor_price=anchor,
                latency_slippage=lat_slip,
                depth_impact=dep_impact,
                fallback_spread=_ZERO,
                tick_size=tick_size,
                require_tick_alignment=policy.require_tick_alignment,
                liquidity_source=liquidity.source_kind,
                bid_at_exec=quote.bid,
                ask_at_exec=quote.ask,
                observed_l1_depth=None,
                quote_ts=quote,
                quote_grade=quote_grade,
                flags=(*liquidity.provenance_flags, ExecutionProvenanceFlag.ONE_SIDED_HAIRCUT_FILL),
                warnings=tuple(warnings),
            )

        return QuotePriceOutcome(
            accepted=False,
            rejection_reason=OrderRejectionReason.ONE_SIDED_BOOK_UNFILLABLE,
            provenance_flags=(
                ExecutionProvenanceFlag.ONE_SIDED_BOOK_REJECTION,
                ExecutionProvenanceFlag.ORDER_REJECTED,
            ),
        )

    # 3. Missing both bid and ask (e.g., EOD Bhavcopy settlement / last_price only)
    if is_eod and policy.fallback_quote_mode == FallbackQuoteMode.STRICT_OBSERVED_ONLY:
        return QuotePriceOutcome(
            accepted=False,
            rejection_reason=OrderRejectionReason.EOD_SETTLEMENT_NOT_L1,
            provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
        )

    if policy.fallback_quote_mode != FallbackQuoteMode.ALLOW_SYNTHETIC_SPREAD_FALLBACK:
        return QuotePriceOutcome(
            accepted=False,
            rejection_reason=OrderRejectionReason.MISSING_TWO_SIDED_QUOTE,
            provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
        )

    ref_px = quote.closing_settlement_price or quote.last_price
    if ref_px is None or ref_px <= _ZERO:
        return QuotePriceOutcome(
            accepted=False,
            rejection_reason=OrderRejectionReason.MISSING_TWO_SIDED_QUOTE,
            provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
        )

    with isolated_execution_decimal_context():
        tick_spread = Decimal(policy.slippage.eod_min_spread_ticks) * tick_size
        rel_spread = ref_px * (policy.slippage.eod_fallback_half_spread_bps / _TEN_THOUSAND)
        half_spread = max(tick_spread, rel_spread)

    warnings.append(
        "EOD_SYNTHETIC_SPREAD_FALLBACK_USED: quote lacked L1 bid/ask; conservative spread added."
    )
    lat_slip, dep_impact = _compute_slippage_and_impact(
        anchor=ref_px,
        fill_quantity=fill_quantity,
        liquidity=liquidity,
        observed_volatility=quote.observed_implied_volatility,
        policy=policy,
        has_missing_depth=True,
    )
    fallback_flags = (
        *liquidity.provenance_flags,
        ExecutionProvenanceFlag.FALLBACK_SYNTHETIC_SPREAD_USED,
    )
    return _finalize_fill_price(
        side=side,
        order_type=order_type,
        limit_price=limit_price,
        quote_basis=ExecutionQuoteBasis.EOD_SETTLEMENT_FALLBACK,
        anchor_price=ref_px,
        latency_slippage=lat_slip,
        depth_impact=dep_impact,
        fallback_spread=half_spread,
        tick_size=tick_size,
        require_tick_alignment=policy.require_tick_alignment,
        liquidity_source=liquidity.source_kind,
        bid_at_exec=None,
        ask_at_exec=None,
        observed_l1_depth=None,
        quote_ts=quote,
        quote_grade=quote_grade,
        flags=fallback_flags,
        warnings=tuple(warnings),
    )


def price_order_against_bar(
    *,
    bar: HistoricalPriceBar,
    side: OrderSide,
    order_type: OrderType,
    limit_price: Decimal | None,
    fill_quantity: Decimal,
    liquidity: LiquidityEvaluation,
    tick_size: Decimal,
    policy: ExecutionPolicyConfig,
) -> QuotePriceOutcome:
    """Conservatively price execution against an OHLCV bar without inventing queue priority."""
    if not isinstance(bar, HistoricalPriceBar):
        raise ExecutionValidationError("bar must be HistoricalPriceBar.")
    if policy.fallback_quote_mode != FallbackQuoteMode.ALLOW_OHLCV_BAR_CONSERVATIVE:
        return QuotePriceOutcome(
            accepted=False,
            rejection_reason=OrderRejectionReason.MISSING_TWO_SIDED_QUOTE,
            provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
        )
    if liquidity.available_quantity <= _ZERO or fill_quantity <= _ZERO:
        return QuotePriceOutcome(
            accepted=False,
            rejection_reason=OrderRejectionReason.ZERO_OR_INSUFFICIENT_LIQUIDITY,
            provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
        )

    warnings: list[str] = ["OHLCV_BAR_EXECUTION: lacks L1 bid/ask tick order book."]
    if order_type == OrderType.MARKET:
        anchor = bar.high if side == OrderSide.BUY else bar.low
    else:
        if limit_price is None:
            raise ExecutionValidationError("LIMIT order requires limit_price.")
        if side == OrderSide.BUY:
            if limit_price < bar.low:
                return QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.NON_MARKETABLE_LIMIT,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                )
            if bar.low <= limit_price < bar.high:
                if (
                    policy.ohlcv_ambiguous_limit_policy
                    == OHLCVAmbiguousLimitPolicy.CONSERVATIVE_REJECT
                ):
                    return QuotePriceOutcome(
                        accepted=False,
                        rejection_reason=OrderRejectionReason.OHLCV_AMBIGUOUS_LIMIT,
                        provenance_flags=(
                            ExecutionProvenanceFlag.OHLCV_AMBIGUOUS_LIMIT_REJECTED,
                            ExecutionProvenanceFlag.ORDER_REJECTED,
                        ),
                        warnings=(
                            "OHLCV limit inside [low, high) rejected under conservative policy.",
                        ),
                    )
                anchor = limit_price
                warnings.append(
                    "OHLCV_PESSIMISTIC_TOUCH_FILL: filled conservatively at limit_price."
                )
                # No extra positive slippage added above limit or it breaches limit
                return _finalize_fill_price(
                    side=side,
                    order_type=order_type,
                    limit_price=limit_price,
                    quote_basis=ExecutionQuoteBasis.OHLCV_BAR_ENVELOPE,
                    anchor_price=anchor,
                    latency_slippage=_ZERO,
                    depth_impact=_ZERO,
                    fallback_spread=_ZERO,
                    tick_size=tick_size,
                    require_tick_alignment=policy.require_tick_alignment,
                    liquidity_source=liquidity.source_kind,
                    bar_ts=bar,
                    flags=(
                        *liquidity.provenance_flags,
                        ExecutionProvenanceFlag.OHLCV_BAR_CONSERVATIVE_FILL,
                    ),
                    warnings=tuple(warnings),
                )
            # limit_price >= bar.high: crosses entire bar envelope unambiguously
            anchor = bar.high
        else:
            if limit_price > bar.high:
                return QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.NON_MARKETABLE_LIMIT,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                )
            if bar.low < limit_price <= bar.high:
                if (
                    policy.ohlcv_ambiguous_limit_policy
                    == OHLCVAmbiguousLimitPolicy.CONSERVATIVE_REJECT
                ):
                    return QuotePriceOutcome(
                        accepted=False,
                        rejection_reason=OrderRejectionReason.OHLCV_AMBIGUOUS_LIMIT,
                        provenance_flags=(
                            ExecutionProvenanceFlag.OHLCV_AMBIGUOUS_LIMIT_REJECTED,
                            ExecutionProvenanceFlag.ORDER_REJECTED,
                        ),
                        warnings=(
                            "OHLCV limit inside (low, high] rejected under conservative policy.",
                        ),
                    )
                anchor = limit_price
                warnings.append(
                    "OHLCV_PESSIMISTIC_TOUCH_FILL: filled conservatively at limit_price."
                )
                return _finalize_fill_price(
                    side=side,
                    order_type=order_type,
                    limit_price=limit_price,
                    quote_basis=ExecutionQuoteBasis.OHLCV_BAR_ENVELOPE,
                    anchor_price=anchor,
                    latency_slippage=_ZERO,
                    depth_impact=_ZERO,
                    fallback_spread=_ZERO,
                    tick_size=tick_size,
                    require_tick_alignment=policy.require_tick_alignment,
                    liquidity_source=liquidity.source_kind,
                    bar_ts=bar,
                    flags=(
                        *liquidity.provenance_flags,
                        ExecutionProvenanceFlag.OHLCV_BAR_CONSERVATIVE_FILL,
                    ),
                    warnings=tuple(warnings),
                )
            # limit_price <= bar.low: crosses entire bar low unambiguously
            anchor = bar.low

    lat_slip, dep_impact = _compute_slippage_and_impact(
        anchor=anchor,
        fill_quantity=fill_quantity,
        liquidity=liquidity,
        observed_volatility=None,
        policy=policy,
        has_missing_depth=True,
    )
    return _finalize_fill_price(
        side=side,
        order_type=order_type,
        limit_price=limit_price,
        quote_basis=ExecutionQuoteBasis.OHLCV_BAR_ENVELOPE,
        anchor_price=anchor,
        latency_slippage=lat_slip,
        depth_impact=dep_impact,
        fallback_spread=_ZERO,
        tick_size=tick_size,
        require_tick_alignment=policy.require_tick_alignment,
        liquidity_source=liquidity.source_kind,
        bar_ts=bar,
        flags=(
            *liquidity.provenance_flags,
            ExecutionProvenanceFlag.OHLCV_BAR_CONSERVATIVE_FILL,
        ),
        warnings=tuple(warnings),
    )


def compute_friction_sensitivity(
    *,
    pricing: FillPricingBreakdown,
    side: OrderSide,
    filled_quantity: Decimal,
    contract_multiplier: Decimal,
    multipliers: tuple[Decimal, ...],
    require_tick_alignment: bool,
) -> tuple[FrictionSensitivityPoint, ...]:
    """Compute counterfactual fill price and gross cost deltas for `[1x, 1.5x, 2x, 3x]` friction."""
    with isolated_execution_decimal_context():
        base_friction = (
            pricing.latency_slippage_per_unit
            + pricing.depth_impact_per_unit
            + pricing.fallback_spread_per_unit
        )
        base_gross = pricing.rounded_fill_price * contract_multiplier * filled_quantity
        points: list[FrictionSensitivityPoint] = []
        for mult in multipliers:
            scaled_slip = base_friction * mult
            if side == OrderSide.BUY:
                raw_px = pricing.anchor_price + scaled_slip
            else:
                raw_px = max(pricing.tick_size, pricing.anchor_price - scaled_slip)
            px = (
                round_price_to_tick_against_trader(raw_px, pricing.tick_size, side)
                if require_tick_alignment
                else raw_px
            )
            gross_delta = abs(px * contract_multiplier * filled_quantity - base_gross)
            points.append(
                FrictionSensitivityPoint(
                    multiplier=mult,
                    modeled_slippage_per_unit=scaled_slip,
                    fill_price=px,
                    gross_notional_delta_vs_base=gross_delta,
                )
            )
        return tuple(points)

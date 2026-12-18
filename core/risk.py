"""Pure-Decimal Strategy Greeks Aggregation Engine (Stage 8.2).

Reuses Phase 5 analytical BSM contract Greeks (`core.greeks.calculate_bsm_contract_greeks`)
inside isolated Decimal contexts without mutating global Decimal state, duplicating
BSM formulas, or mixing binary floating-point arithmetic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_HALF_EVEN,
    Clamped,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    FloatOperation,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)

from core.enums import DataQualityStatus, RiskEstimationFlag
from core.exceptions import (
    CurrencyMismatchError,
    MissingRiskMarketDataError,
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
)
from core.greeks import calculate_position_greeks
from core.models.greeks import (
    _PUBLIC_DECIMAL_EMAX,
    _PUBLIC_DECIMAL_EMIN,
    _PUBLIC_PRECISION,
    _ZERO,
    _invariant_precision,
)
from core.models.position import OptionPosition
from core.models.risk import (
    MAX_STRATEGY_RISK_LEGS,
    LegGreeksContribution,
    LegMarketContext,
    StrategyGreeksSummary,
    _enforce_risk_significand_limit,
    _validate_positive_risk_decimal,
    _validate_strict_bool,
)
from core.models.strategy import Strategy
from core.payoff import validate_european_contract

__all__ = [
    "calculate_strategy_greeks",
]

_WORKING_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: False,
    DivisionByZero: True,
    Overflow: True,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}

_GREEK_FIELDS: tuple[str, ...] = ("delta", "gamma", "theta", "vega", "rho")


def _round_public_28(value: Decimal) -> Decimal:
    """Round a working-precision Decimal once to 28 significant digits (ROUND_HALF_EVEN)."""
    ctx = Context(
        prec=_PUBLIC_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=_PUBLIC_DECIMAL_EMIN,
        Emax=_PUBLIC_DECIMAL_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        with localcontext(ctx):
            rounded = +value
            if rounded == Decimal("0"):
                return _ZERO
            return rounded
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Strategy Greek value overflows supported public 28-digit Decimal range."
        ) from exc


def _resolve_leg_contexts(
    strategy: Strategy,
    leg_contexts: Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
) -> tuple[LegMarketContext, ...]:
    """Resolve and validate explicit per-leg market contexts without silent substitution."""
    if leg_contexts is None:
        raise MissingRiskMarketDataError(
            "leg_contexts must be provided explicitly for every strategy leg."
        )

    legs = strategy.legs
    if isinstance(leg_contexts, Mapping):
        strategy_contract_ids = {leg.contract.contract_id for leg in legs}
        resolved: list[LegMarketContext] = []

        for key, raw_ctx in leg_contexts.items():
            if not isinstance(key, str) or not isinstance(raw_ctx, LegMarketContext):
                raise RiskValidationError(
                    "leg_contexts mapping must map string contract_id keys to "
                    "LegMarketContext instances."
                )
            if raw_ctx.contract_id != key:
                raise RiskConsistencyError(
                    f"leg_contexts key '{key}' does not match LegMarketContext.contract_id "
                    f"'{raw_ctx.contract_id}'."
                )
            if key not in strategy_contract_ids:
                raise RiskConsistencyError(
                    f"leg_contexts contains unexpected contract_id '{key}' not present in strategy."
                )

        for idx, leg in enumerate(legs):
            contract_id = leg.contract.contract_id
            if contract_id not in leg_contexts:
                raise MissingRiskMarketDataError(
                    f"Missing LegMarketContext for strategy leg {idx} contract '{contract_id}'."
                )
            resolved.append(leg_contexts[contract_id])
        return tuple(resolved)

    if isinstance(leg_contexts, (str, bytes)) or not isinstance(leg_contexts, Sequence):
        raise RiskValidationError(
            "leg_contexts must be a Sequence[LegMarketContext] or Mapping[str, LegMarketContext]."
        )

    if len(leg_contexts) < len(legs):
        raise MissingRiskMarketDataError(
            f"Missing market contexts: strategy has {len(legs)} legs, "
            f"received {len(leg_contexts)} contexts."
        )
    if len(leg_contexts) > len(legs):
        raise RiskConsistencyError(
            f"Too many market contexts: strategy has {len(legs)} legs, "
            f"received {len(leg_contexts)} contexts."
        )

    seq_resolved: list[LegMarketContext] = []
    for idx, (leg, ctx) in enumerate(zip(legs, leg_contexts, strict=True)):
        if not isinstance(ctx, LegMarketContext):
            raise RiskValidationError(f"leg_contexts[{idx}] must be a LegMarketContext instance.")
        if ctx.contract_id != leg.contract.contract_id:
            raise RiskConsistencyError(
                f"leg_contexts[{idx}] references contract_id '{ctx.contract_id}', "
                f"which does not match leg {idx} contract '{leg.contract.contract_id}'."
            )
        seq_resolved.append(ctx)

    return tuple(seq_resolved)


def calculate_strategy_greeks(
    strategy: Strategy,
    spot_price: Decimal | int | str,
    leg_contexts: Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    *,
    allow_stale_contexts: bool = False,
) -> StrategyGreeksSummary:
    """Calculate aggregated analytical BSM Greeks across all legs of a European Strategy.

    Scaling & Aggregation Semantics:
    - Delegates each leg to Phase 5 `calculate_position_greeks` (which scales at internal
      interval precision `(200..2200)` before rounding once to 28 significant digits), ensuring
      exact bit-for-bit agreement with standalone `OptionPosition` Greeks.
    - Applies `signed_exposure_units = direction_sign * quantity * multiplier` strictly once
      (`+1` for `LONG`, `-1` for `SHORT`), excluding `entry_premium` and `transaction_cost`.
    - Sums certified leg Greeks deterministically across all legs (`0..n-1`) inside an
      isolated high-precision Decimal context before 28-digit rounding on strategy totals.
    """
    if not isinstance(strategy, Strategy):
        raise RiskValidationError("strategy must be a Strategy instance.")
    _validate_strict_bool(allow_stale_contexts, "allow_stale_contexts")

    legs = strategy.legs
    if len(legs) == 0:
        raise RiskConsistencyError("Strategy must contain at least one StrategyLeg.")
    if len(legs) > MAX_STRATEGY_RISK_LEGS:
        raise RiskResourceLimitError(
            f"Strategy leg count ({len(legs)}) exceeds maximum supported limit "
            f"({MAX_STRATEGY_RISK_LEGS})."
        )

    spot = _validate_positive_risk_decimal(spot_price, "spot_price")

    first_contract = legs[0].contract
    base_underlying = first_contract.underlying_asset_id
    base_currency = first_contract.currency

    decimal_inputs: list[Decimal] = [spot]
    for idx, leg in enumerate(legs):
        contract = leg.contract
        if contract.underlying_asset_id != base_underlying:
            raise RiskConsistencyError(
                f"Strategy leg {idx} references underlying '{contract.underlying_asset_id}', "
                f"incompatible with strategy underlying '{base_underlying}'."
            )
        if contract.currency != base_currency:
            raise CurrencyMismatchError(
                f"Strategy leg {idx} uses currency '{contract.currency}', "
                f"incompatible with strategy currency '{base_currency}'."
            )
        validate_european_contract(contract)
        decimal_inputs.append(
            _enforce_risk_significand_limit(contract.strike_price, "strike_price")
        )
        decimal_inputs.append(_enforce_risk_significand_limit(leg.quantity, "quantity"))
        decimal_inputs.append(_enforce_risk_significand_limit(contract.multiplier, "multiplier"))

    resolved_contexts = _resolve_leg_contexts(strategy, leg_contexts)

    used_stale = False
    for idx, ctx in enumerate(resolved_contexts):
        if ctx.data_quality == DataQualityStatus.STALE:
            if not allow_stale_contexts:
                raise QuoteConsistencyError(
                    f"Leg {idx} market context for '{ctx.contract_id}' is STALE and "
                    "allow_stale_contexts is False."
                )
            used_stale = True
        elif ctx.data_quality != DataQualityStatus.VALID:
            raise QuoteConsistencyError(
                f"Leg {idx} market context for '{ctx.contract_id}' has unacceptable "
                f"data_quality='{ctx.data_quality}'."
            )

        if ctx.time_to_expiration <= Decimal("0"):
            raise RiskValidationError(
                f"Leg {idx} analytical Greeks require strictly positive time_to_expiration (> 0); "
                f"received {ctx.time_to_expiration}."
            )
        if ctx.volatility <= Decimal("0"):
            raise RiskValidationError(
                f"Leg {idx} analytical Greeks require strictly positive volatility (> 0); "
                f"received {ctx.volatility}."
            )
        decimal_inputs.extend((ctx.time_to_expiration, ctx.risk_free_rate, ctx.volatility))

    # Compute per-leg scaled Greeks directly via certified Phase 5 calculate_position_greeks
    pos_results = []
    for idx, (leg, ctx) in enumerate(zip(legs, resolved_contexts, strict=True)):
        leg_pos = OptionPosition(
            position_id=f"{strategy.strategy_id}-leg-{idx}",
            contract=leg.contract,
            direction=leg.direction,
            quantity=leg.quantity,
            entry_premium=leg.entry_premium,
            transaction_cost=leg.transaction_cost,
            currency=leg.contract.currency,
            created_at=strategy.created_at,
        )
        pos_res = calculate_position_greeks(
            position=leg_pos,
            spot_price=spot,
            time_to_expiration=ctx.time_to_expiration,
            risk_free_rate=ctx.risk_free_rate,
            volatility=ctx.volatility,
        )
        pos_results.append(pos_res)
        decimal_inputs.extend(
            (
                pos_res.signed_exposure_units,
                pos_res.delta,
                pos_res.gamma,
                pos_res.theta,
                pos_res.vega,
                pos_res.rho,
            )
        )

    work_prec = _invariant_precision(*decimal_inputs)
    work_ctx = Context(
        prec=work_prec,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )

    leg_contributions: list[LegGreeksContribution] = []
    net_accum: dict[str, Decimal] = {name: Decimal("0") for name in _GREEK_FIELDS}

    try:
        with localcontext(work_ctx):
            for idx, (leg, ctx, pos_res) in enumerate(
                zip(legs, resolved_contexts, pos_results, strict=True)
            ):
                for field_name in _GREEK_FIELDS:
                    leg_val: Decimal = getattr(pos_res, field_name)
                    net_accum[field_name] = net_accum[field_name] + leg_val

                leg_contributions.append(
                    LegGreeksContribution(
                        leg_index=idx,
                        contract_id=leg.contract.contract_id,
                        option_type=leg.contract.option_type,
                        direction=leg.direction,
                        quantity=leg.quantity,
                        multiplier=leg.contract.multiplier,
                        currency=leg.contract.currency,
                        time_to_expiration=ctx.time_to_expiration,
                        risk_free_rate=ctx.risk_free_rate,
                        volatility=ctx.volatility,
                        signed_exposure_units=pos_res.signed_exposure_units,
                        unit_greeks=pos_res.unit_greeks,
                        delta=pos_res.delta,
                        gamma=pos_res.gamma,
                        theta=pos_res.theta,
                        vega=pos_res.vega,
                        rho=pos_res.rho,
                    )
                )

            net_pub = {
                field_name: _round_public_28(net_accum[field_name]) for field_name in _GREEK_FIELDS
            }
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Strategy Greek aggregation encounters numerical overflow or domain failure."
        ) from exc

    flags: list[RiskEstimationFlag] = []
    if not strategy.has_uniform_expiration:
        flags.append(RiskEstimationFlag.NON_UNIFORM_EXPIRATION)
    if not strategy.has_uniform_multiplier:
        flags.append(RiskEstimationFlag.NON_UNIFORM_MULTIPLIER)
    if used_stale:
        flags.append(RiskEstimationFlag.STALE_INPUT_ALLOWED)

    return StrategyGreeksSummary(
        strategy_id=strategy.strategy_id,
        underlying_asset_id=base_underlying,
        currency=base_currency,
        spot_price=spot,
        leg_greeks=tuple(leg_contributions),
        has_uniform_expiration=strategy.has_uniform_expiration,
        has_uniform_multiplier=strategy.has_uniform_multiplier,
        net_delta=net_pub["delta"],
        net_gamma=net_pub["gamma"],
        net_theta=net_pub["theta"],
        net_vega=net_pub["vega"],
        net_rho=net_pub["rho"],
        estimation_flags=tuple(flags),
    )

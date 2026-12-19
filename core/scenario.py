"""Pure-Decimal Deterministic Scenario Analysis, Grids & Taylor Attribution (Stage 8.3).

Evaluates single-factor and multi-factor Cartesian scenario shocks for European
multi-leg strategies using Phase 2 expiry payoff, Phase 4 BSM theoretical pricing,
and Stage 8.2 StrategyGreeksSummary without duplicating pricing/Greeks math or
mutating caller Decimal state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)

from core.enums import (
    DataQualityStatus,
    PositionDirection,
    RateShockUnit,
    RiskEstimationFlag,
    ShockMode,
)
from core.exceptions import (
    CurrencyMismatchError,
    PricingCalculationError,
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
)
from core.models.greeks import _invariant_precision
from core.models.result import CalculationAssumptions
from core.models.risk import (
    MAX_STRATEGY_RISK_LEGS,
    LegMarketContext,
    StrategyGreeksSummary,
    _enforce_risk_significand_limit,
    _validate_positive_risk_decimal,
    _validate_strict_bool,
)
from core.models.scenario import (
    CANONICAL_OMITTED_CROSS_TERMS,
    MAX_SCENARIO_GRID_POINTS,
    LegScenarioValuation,
    ScenarioEvaluationResult,
    ScenarioGridResult,
    ScenarioGridSpec,
    ScenarioShockSpec,
    ShockedMarketAssumptions,
    TaylorPnlAttributionResult,
)
from core.models.strategy import Strategy
from core.payoff import (
    calculate_contract_expiry_payoff,
    calculate_intrinsic_value_per_unit,
    validate_european_contract,
)
from core.pricing import calculate_bsm_contract_price
from core.risk import (
    _WORKING_TRAPS,
    _resolve_leg_contexts,
    _round_public_28,
    calculate_strategy_greeks,
)

__all__ = [
    "build_scenario_grid_shocks",
    "calculate_taylor_pnl_attribution",
    "evaluate_strategy_scenario",
    "evaluate_strategy_scenario_grid",
]

_DAYS_PER_YEAR = Decimal("365")
_EXACT_COMPARE_PRECISION = 2_050
_BPS_DIVISOR = Decimal("10000")
_HALF = Decimal("0.5")
_ONE = Decimal("1")
_ZERO = Decimal("0.00")

_SCENARIO_ASSUMPTIONS = CalculationAssumptions(
    model_name="BSM_EUROPEAN_NO_DIVIDEND_DETERMINISTIC_SCENARIO",
    day_count_convention="ACT/365",
    compounding_convention="CONTINUOUS",
    volatility_convention="DECIMAL_ANNUALIZED",
    notes=(
        "Forward horizon valuation compares shocked portfolio value against baseline V0 "
        "(entry premiums and transaction costs are isolated in inception_net_pnl).",
        "Time advancement dt = horizon_calendar_days / 365 decreases remaining T_rem; "
        "scenarios beyond shortest leg T are rejected with RiskConsistencyError.",
    ),
)

_TAYLOR_ASSUMPTIONS = CalculationAssumptions(
    model_name="BSM_SECOND_ORDER_TAYLOR_ATTRIBUTION",
    day_count_convention="ACT/365",
    compounding_convention="CONTINUOUS",
    volatility_convention="DECIMAL_ANNUALIZED",
    notes=(
        "DeltaP approx Delta*dS + 0.5*Gamma*(dS)^2 + sum(Vega_i*dvol_i) + Theta*dt + Rho*dr.",
        "Theta uses positive calendar-time dt = horizon_calendar_days / 365 (Theta = -dV/dT).",
        "Cross-terms (Vanna, Volga, Charm, Veta, Vera) and higher-order terms are omitted.",
    ),
)

_TAYLOR_LIMITATION_TEXT = (
    "Second-order local Taylor approximation around baseline (S0, vol0, T0, r0); omits "
    "Vanna, Volga, Charm, Veta, Vera, third-order spot/vol curvature, and terminal expiry kinks."
)


def _compute_exact_strategy_cf0(strategy: Strategy, work_prec: int) -> Decimal:
    """Compute strategy net initial cash flow inside a bounded extended-precision context."""
    ctx = Context(
        prec=max(120, work_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        with localcontext(ctx):
            total = Decimal("0")
            for leg in strategy.legs:
                sign = Decimal("1") if leg.direction == PositionDirection.LONG else Decimal("-1")
                gross = leg.entry_premium * leg.quantity * leg.contract.multiplier
                cf_leg = (-sign * gross) - leg.transaction_cost
                total = total + cf_leg
            return _round_public_28(total)
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Strategy initial cash flow overflows supported numerical range."
        ) from exc


def _resolve_shocked_market_assumptions(
    *,
    spot: Decimal,
    base_vols: tuple[Decimal, ...],
    base_rates: tuple[Decimal, ...],
    base_times: tuple[Decimal, ...],
    shock: ScenarioShockSpec,
    work_prec: int,
) -> tuple[ShockedMarketAssumptions, tuple[Decimal, ...], tuple[bool, ...], bool]:
    """Compute validated baseline->shocked factor vectors and expiry boundary flags.

    Compares `horizon_calendar_days` against exact `365 * T_i` inside a 2,050-digit bounded
    extended-exponent context so boundary equality `days / 365 == T_i` is exact for all
    validated 1,000-digit inputs without Fraction integer allocation blowups.
    """
    exact_ctx = Context(
        prec=_EXACT_COMPARE_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    days = shock.horizon_calendar_days
    try:
        with localcontext(exact_ctx):
            for idx, t0 in enumerate(base_times):
                max_days_exact = _DAYS_PER_YEAR * t0
                if days > max_days_exact:
                    dt_pub = _round_public_28(days / _DAYS_PER_YEAR)
                    raise RiskConsistencyError(
                        f"Scenario horizon ({days} calendar days = {dt_pub} yr) exceeds "
                        f"leg {idx} baseline time_to_expiration ({t0})."
                    )
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Scenario horizon expiration boundary check overflows supported range."
        ) from exc

    ctx = Context(
        prec=max(50, work_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        with localcontext(ctx):
            if shock.spot_shock_mode == ShockMode.ABSOLUTE:
                spot_delta_w = shock.spot_shock_value
                spot_shocked_w = spot + spot_delta_w
            else:
                spot_delta_w = spot * shock.spot_shock_value
                spot_shocked_w = spot * (_ONE + shock.spot_shock_value)

            if spot_shocked_w <= Decimal("0"):
                raise RiskValidationError(
                    f"Scenario '{shock.scenario_id}' produces non-positive underlying spot "
                    f"({spot_shocked_w}); shocked spot must be strictly positive (> 0)."
                )

            if shock.rate_shock_unit == RateShockUnit.BASIS_POINTS:
                rate_delta_w = shock.rate_shock_value / _BPS_DIVISOR
            else:
                rate_delta_w = shock.rate_shock_value

            dt_w = days / _DAYS_PER_YEAR

            shocked_vols_pub: list[Decimal] = []
            vol_deltas_pub: list[Decimal] = []
            shocked_rates_pub: list[Decimal] = []
            shocked_times_work: list[Decimal] = []
            shocked_times_pub: list[Decimal] = []
            settled_flags: list[bool] = []
            at_boundary = False

            for idx, (vol0, r0, t0) in enumerate(
                zip(base_vols, base_rates, base_times, strict=True)
            ):
                if shock.vol_shock_mode == ShockMode.ABSOLUTE:
                    vol_delta_w = shock.vol_shock_value
                    vol_s_w = vol0 + vol_delta_w
                else:
                    vol_delta_w = vol0 * shock.vol_shock_value
                    vol_s_w = vol0 * (_ONE + shock.vol_shock_value)

                if vol_s_w < Decimal("0"):
                    raise RiskValidationError(
                        f"Scenario '{shock.scenario_id}' produces negative volatility ({vol_s_w}) "
                        f"on leg {idx}."
                    )

                r_s_w = r0 + rate_delta_w
                with localcontext(exact_ctx):
                    rem_days_exact = (_DAYS_PER_YEAR * t0) - days
                if rem_days_exact == Decimal("0"):
                    settled_flags.append(True)
                    at_boundary = True
                    shocked_times_work.append(_ZERO)
                    shocked_times_pub.append(_ZERO)
                else:
                    t_rem_w = rem_days_exact / _DAYS_PER_YEAR
                    t_rem_p = _round_public_28(t_rem_w)
                    if t_rem_p == Decimal("0"):
                        raise RiskCalculationError(
                            f"Leg {idx} positive remaining time underflows public Decimal range."
                        )
                    settled_flags.append(False)
                    shocked_times_work.append(t_rem_w)
                    shocked_times_pub.append(t_rem_p)

                shocked_vols_pub.append(_round_public_28(vol_s_w))
                vol_deltas_pub.append(_round_public_28(vol_delta_w))
                shocked_rates_pub.append(_round_public_28(r_s_w))

            shocked_spot_pub = _round_public_28(spot_shocked_w)
            if shocked_spot_pub <= Decimal("0"):
                raise RiskValidationError(
                    "Scenario produces shocked spot that rounds to non-positive range."
                )

            assumptions_model = ShockedMarketAssumptions(
                baseline_spot=spot,
                shocked_spot=shocked_spot_pub,
                spot_delta=_round_public_28(spot_delta_w),
                volatilities_baseline=base_vols,
                volatilities_shocked=tuple(shocked_vols_pub),
                volatility_deltas=tuple(vol_deltas_pub),
                risk_free_rates_baseline=base_rates,
                risk_free_rates_shocked=tuple(shocked_rates_pub),
                rate_delta=_round_public_28(rate_delta_w),
                times_to_expiration_baseline=base_times,
                times_to_expiration_shocked=tuple(shocked_times_pub),
                horizon_calendar_days=days,
                time_advancement_years=_round_public_28(dt_w),
            )
            return assumptions_model, tuple(shocked_times_work), tuple(settled_flags), at_boundary
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Shocked market-parameter transformation overflows supported numerical range."
        ) from exc


def build_scenario_grid_shocks(grid_spec: ScenarioGridSpec) -> tuple[ScenarioShockSpec, ...]:
    """Generate deterministic Cartesian ScenarioShockSpecs respecting grid size bounds.

    Iteration order is strictly fixed (outer-to-inner):
    `(spot_shocks, vol_shocks, rate_shocks, horizon_calendar_days_list)`.
    Checks exact product against `MAX_SCENARIO_GRID_POINTS` prior to allocation.
    """
    if not isinstance(grid_spec, ScenarioGridSpec):
        raise RiskValidationError("grid_spec must be a ScenarioGridSpec instance.")

    total = grid_spec.total_points
    if total > MAX_SCENARIO_GRID_POINTS:
        raise RiskResourceLimitError(
            f"Scenario grid point count ({total}) exceeds maximum ({MAX_SCENARIO_GRID_POINTS})."
        )

    return tuple(
        ScenarioShockSpec(
            scenario_id=f"{grid_spec.grid_id}__s{si}_v{vi}_r{ri}_t{ti}",
            spot_shock_value=spot_s,
            spot_shock_mode=grid_spec.spot_shock_mode,
            vol_shock_value=vol_s,
            vol_shock_mode=grid_spec.vol_shock_mode,
            rate_shock_value=rate_s,
            rate_shock_unit=grid_spec.rate_shock_unit,
            horizon_calendar_days=days_s,
        )
        for si, spot_s in enumerate(grid_spec.spot_shocks)
        for vi, vol_s in enumerate(grid_spec.vol_shocks)
        for ri, rate_s in enumerate(grid_spec.rate_shocks)
        for ti, days_s in enumerate(grid_spec.horizon_calendar_days_list)
    )


def _compute_taylor_attribution_internal(
    greeks_summary: StrategyGreeksSummary,
    shock: ScenarioShockSpec,
    shocked_assumptions: ShockedMarketAssumptions,
    at_boundary: bool,
    work_prec: int,
    baseline_assumptions: CalculationAssumptions | None,
) -> tuple[TaylorPnlAttributionResult, Decimal]:
    """Compute Taylor P&L attribution returning both public model and working-precision total."""
    ctx = Context(
        prec=max(50, work_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        with localcontext(ctx):
            spot0 = greeks_summary.spot_price
            d_s_w = (
                shock.spot_shock_value
                if shock.spot_shock_mode == ShockMode.ABSOLUTE
                else spot0 * shock.spot_shock_value
            )
            delta_pnl_w = greeks_summary.net_delta * d_s_w
            gamma_pnl_w = _HALF * greeks_summary.net_gamma * d_s_w * d_s_w

            vega_pnl_w = Decimal("0")
            for leg in greeks_summary.leg_greeks:
                d_vol_i = (
                    shock.vol_shock_value
                    if shock.vol_shock_mode == ShockMode.ABSOLUTE
                    else leg.volatility * shock.vol_shock_value
                )
                vega_pnl_w = vega_pnl_w + (leg.vega * d_vol_i)

            dt_w = shock.horizon_calendar_days / _DAYS_PER_YEAR
            theta_pnl_w = greeks_summary.net_theta * dt_w

            dr_w = (
                shock.rate_shock_value / _BPS_DIVISOR
                if shock.rate_shock_unit == RateShockUnit.BASIS_POINTS
                else shock.rate_shock_value
            )
            rho_pnl_w = greeks_summary.net_rho * dr_w

            total_w = delta_pnl_w + gamma_pnl_w + vega_pnl_w + theta_pnl_w + rho_pnl_w
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Taylor P&L attribution encounters numerical overflow or domain failure."
        ) from exc

    flags: list[RiskEstimationFlag] = list(greeks_summary.estimation_flags)
    if RiskEstimationFlag.TAYLOR_CROSS_TERMS_OMITTED not in flags:
        flags.append(RiskEstimationFlag.TAYLOR_CROSS_TERMS_OMITTED)
    if at_boundary and RiskEstimationFlag.AT_EXPIRATION_BOUNDARY not in flags:
        flags.append(RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)
    unique_vols = {leg.volatility for leg in greeks_summary.leg_greeks}
    if (
        shock.vol_shock_mode == ShockMode.RELATIVE
        and shock.vol_shock_value != Decimal("0")
        and len(unique_vols) > 1
        and RiskEstimationFlag.HETEROGENEOUS_VOLATILITY_SHOCK not in flags
    ):
        flags.append(RiskEstimationFlag.HETEROGENEOUS_VOLATILITY_SHOCK)

    model = TaylorPnlAttributionResult(
        strategy_id=greeks_summary.strategy_id,
        underlying_asset_id=greeks_summary.underlying_asset_id,
        currency=greeks_summary.currency,
        scenario_id=shock.scenario_id,
        baseline_greeks=greeks_summary,
        shock=shock,
        shocked_assumptions=shocked_assumptions,
        delta_pnl=_round_public_28(delta_pnl_w),
        gamma_pnl=_round_public_28(gamma_pnl_w),
        vega_pnl=_round_public_28(vega_pnl_w),
        theta_pnl=_round_public_28(theta_pnl_w),
        rho_pnl=_round_public_28(rho_pnl_w),
        total_estimated_pnl=_round_public_28(total_w),
        omitted_cross_terms=CANONICAL_OMITTED_CROSS_TERMS,
        approximation_limitations=_TAYLOR_LIMITATION_TEXT,
        estimation_flags=tuple(flags),
        assumptions=baseline_assumptions
        if baseline_assumptions is not None
        else _TAYLOR_ASSUMPTIONS,
    )
    return model, total_w


def calculate_taylor_pnl_attribution(
    greeks_summary: StrategyGreeksSummary,
    shock: ScenarioShockSpec,
    *,
    baseline_assumptions: CalculationAssumptions | None = None,
) -> TaylorPnlAttributionResult:
    """Estimate scenario P&L breakdown via second-order Taylor series on `StrategyGreeksSummary`.

    Formula:
        `delta_pnl = net_delta * dS`
        `gamma_pnl = 0.5 * net_gamma * (dS)^2`
        `vega_pnl = sum_i(leg_i.vega * dvol_i)` (`dvol_i` per 1.00 decimal volatility unit)
        `theta_pnl = net_theta * (+horizon_calendar_days / 365)` (`Theta = -dV/dT = dV/dt`)
        `rho_pnl = net_rho * dr` (`dr` in decimal rate units; `bps / 10_000` when `BASIS_POINTS`)

    Rejects `horizon_calendar_days / 365 > min(leg.time_to_expiration)` with
    `RiskConsistencyError` and rejects invalid resulting states (`shocked_spot <= 0` or
    negative shocked volatility).
    """
    if not isinstance(greeks_summary, StrategyGreeksSummary):
        raise RiskValidationError("greeks_summary must be a StrategyGreeksSummary instance.")
    if not isinstance(shock, ScenarioShockSpec):
        raise RiskValidationError("shock must be a ScenarioShockSpec instance.")
    if baseline_assumptions is not None and not isinstance(
        baseline_assumptions, CalculationAssumptions
    ):
        raise RiskValidationError(
            "baseline_assumptions must be a CalculationAssumptions instance or None."
        )

    base_vols = tuple(leg.volatility for leg in greeks_summary.leg_greeks)
    base_rates = tuple(leg.risk_free_rate for leg in greeks_summary.leg_greeks)
    base_times = tuple(leg.time_to_expiration for leg in greeks_summary.leg_greeks)

    all_inputs: list[Decimal] = [
        greeks_summary.spot_price,
        greeks_summary.net_delta,
        greeks_summary.net_gamma,
        greeks_summary.net_theta,
        greeks_summary.net_rho,
        shock.spot_shock_value,
        shock.vol_shock_value,
        shock.rate_shock_value,
        shock.horizon_calendar_days,
        *base_vols,
        *base_rates,
        *base_times,
    ]
    for leg in greeks_summary.leg_greeks:
        all_inputs.append(leg.vega)

    work_prec = _invariant_precision(*all_inputs)
    shocked_assumptions, _, _, at_boundary = _resolve_shocked_market_assumptions(
        spot=greeks_summary.spot_price,
        base_vols=base_vols,
        base_rates=base_rates,
        base_times=base_times,
        shock=shock,
        work_prec=work_prec,
    )
    model, _ = _compute_taylor_attribution_internal(
        greeks_summary=greeks_summary,
        shock=shock,
        shocked_assumptions=shocked_assumptions,
        at_boundary=at_boundary,
        work_prec=work_prec,
        baseline_assumptions=baseline_assumptions,
    )
    return model


def _validate_and_prepare_strategy_inputs(
    strategy: Strategy,
    spot_price: Decimal | int | str,
    leg_contexts: Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    allow_stale_contexts: bool,
) -> tuple[Decimal, tuple[LegMarketContext, ...], bool, int]:
    """Validate European Strategy compatibility, spot, contexts, and resource limits."""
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
    base_underlying = legs[0].contract.underlying_asset_id
    base_currency = legs[0].contract.currency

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
        decimal_inputs.extend((ctx.time_to_expiration, ctx.risk_free_rate, ctx.volatility))

    work_prec = _invariant_precision(*decimal_inputs)
    return spot, resolved_contexts, used_stale, work_prec


def _evaluate_single_scenario_from_baseline(
    *,
    strategy: Strategy,
    spot: Decimal,
    resolved_contexts: tuple[LegMarketContext, ...],
    base_unit_prices: tuple[Decimal, ...],
    base_signed_values_w: tuple[Decimal, ...],
    base_total_w: Decimal,
    cf0_pub: Decimal,
    baseline_greeks: StrategyGreeksSummary | None,
    used_stale: bool,
    work_prec: int,
    shock: ScenarioShockSpec,
) -> ScenarioEvaluationResult:
    """Evaluate one ScenarioShockSpec reusing precomputed baseline leg values & Greeks."""
    base_vols = tuple(ctx.volatility for ctx in resolved_contexts)
    base_rates = tuple(ctx.risk_free_rate for ctx in resolved_contexts)
    base_times = tuple(ctx.time_to_expiration for ctx in resolved_contexts)

    shock_prec = max(
        work_prec,
        _invariant_precision(
            spot,
            shock.spot_shock_value,
            shock.vol_shock_value,
            shock.rate_shock_value,
            shock.horizon_calendar_days,
            *base_vols,
            *base_rates,
            *base_times,
        ),
    )
    shocked_assumptions, t_rem_work, settled_flags, at_boundary = (
        _resolve_shocked_market_assumptions(
            spot=spot,
            base_vols=base_vols,
            base_rates=base_rates,
            base_times=base_times,
            shock=shock,
            work_prec=shock_prec,
        )
    )

    s_shocked = shocked_assumptions.shocked_spot
    rate_delta = shocked_assumptions.rate_delta

    ctx = Context(
        prec=max(50, shock_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )

    leg_vals: list[LegScenarioValuation] = []
    shocked_total_w = Decimal("0")

    try:
        with localcontext(ctx):
            for idx, (leg, ctx_in, u0_i, v0_w, t_rem_w, is_settled) in enumerate(
                zip(
                    strategy.legs,
                    resolved_contexts,
                    base_unit_prices,
                    base_signed_values_w,
                    t_rem_work,
                    settled_flags,
                    strict=True,
                )
            ):
                if shock.vol_shock_mode == ShockMode.ABSOLUTE:
                    vol_s_w = ctx_in.volatility + shock.vol_shock_value
                else:
                    vol_s_w = ctx_in.volatility * (_ONE + shock.vol_shock_value)

                if shock.rate_shock_unit == RateShockUnit.BASIS_POINTS:
                    r_s_w = ctx_in.risk_free_rate + (shock.rate_shock_value / _BPS_DIVISOR)
                else:
                    r_s_w = ctx_in.risk_free_rate + rate_delta

                if is_settled:
                    u1_i = calculate_intrinsic_value_per_unit(
                        option_type=leg.contract.option_type,
                        strike_price=leg.contract.strike_price,
                        expiry_price=s_shocked,
                    )
                    v1_w = calculate_contract_expiry_payoff(
                        contract=leg.contract,
                        expiry_price=s_shocked,
                        quantity=leg.quantity,
                        direction=leg.direction,
                    )
                else:
                    u1_i = calculate_bsm_contract_price(
                        contract=leg.contract,
                        spot_price=s_shocked,
                        time_to_expiration=t_rem_w,
                        risk_free_rate=r_s_w,
                        volatility=vol_s_w,
                    ).theoretical_price
                    dir_sign = (
                        Decimal("1") if leg.direction == PositionDirection.LONG else Decimal("-1")
                    )
                    v1_w = dir_sign * leg.quantity * leg.contract.multiplier * u1_i

                shocked_total_w = shocked_total_w + v1_w
                pnl_w = v1_w - v0_w

                leg_vals.append(
                    LegScenarioValuation(
                        leg_index=idx,
                        contract_id=leg.contract.contract_id,
                        option_type=leg.contract.option_type,
                        direction=leg.direction,
                        quantity=leg.quantity,
                        multiplier=leg.contract.multiplier,
                        currency=leg.contract.currency,
                        baseline_unit_price=u0_i,
                        shocked_unit_price=_round_public_28(u1_i),
                        baseline_signed_value=_round_public_28(v0_w),
                        shocked_signed_value=_round_public_28(v1_w),
                        mark_to_model_pnl=_round_public_28(pnl_w),
                        baseline_time_to_expiration=ctx_in.time_to_expiration,
                        remaining_time_to_expiration=(
                            _ZERO if is_settled else _round_public_28(t_rem_w)
                        ),
                        settled_at_expiry=is_settled,
                    )
                )

            mtm_total_w = shocked_total_w - base_total_w
            inception_total_w = shocked_total_w + cf0_pub
    except PricingCalculationError:
        raise
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Scenario valuation encounters numerical overflow or domain failure."
        ) from exc

    taylor_model: TaylorPnlAttributionResult | None = None
    residual_pub: Decimal | None = None
    flags: list[RiskEstimationFlag] = []
    if not strategy.has_uniform_expiration:
        flags.append(RiskEstimationFlag.NON_UNIFORM_EXPIRATION)
    if not strategy.has_uniform_multiplier:
        flags.append(RiskEstimationFlag.NON_UNIFORM_MULTIPLIER)
    if used_stale:
        flags.append(RiskEstimationFlag.STALE_INPUT_ALLOWED)
    if at_boundary:
        flags.append(RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)

    if baseline_greeks is not None:
        taylor_model, taylor_total_w = _compute_taylor_attribution_internal(
            greeks_summary=baseline_greeks,
            shock=shock,
            shocked_assumptions=shocked_assumptions,
            at_boundary=at_boundary,
            work_prec=shock_prec,
            baseline_assumptions=_TAYLOR_ASSUMPTIONS,
        )
        for flag in taylor_model.estimation_flags:
            if flag not in flags:
                flags.append(flag)
        with localcontext(ctx):
            residual_pub = _round_public_28(mtm_total_w - taylor_total_w)

    return ScenarioEvaluationResult(
        scenario_id=shock.scenario_id,
        strategy_id=strategy.strategy_id,
        underlying_asset_id=strategy.legs[0].contract.underlying_asset_id,
        currency=strategy.legs[0].contract.currency,
        shock=shock,
        shocked_assumptions=shocked_assumptions,
        baseline_theoretical_value=_round_public_28(base_total_w),
        shocked_theoretical_value=_round_public_28(shocked_total_w),
        mark_to_model_pnl=_round_public_28(mtm_total_w),
        net_initial_cash_flow=cf0_pub,
        inception_net_pnl=_round_public_28(inception_total_w),
        leg_valuations=tuple(leg_vals),
        taylor_attribution=taylor_model,
        higher_order_residual=residual_pub,
        estimation_flags=tuple(flags),
        assumptions=_SCENARIO_ASSUMPTIONS,
    )


def _compute_baseline_valuations(
    strategy: Strategy,
    spot: Decimal,
    resolved_contexts: tuple[LegMarketContext, ...],
    work_prec: int,
) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...], Decimal]:
    """Evaluate baseline per-unit and signed leg BSM values once."""
    ctx = Context(
        prec=max(50, work_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    unit_prices: list[Decimal] = []
    signed_values_w: list[Decimal] = []
    total_w = Decimal("0")
    try:
        with localcontext(ctx):
            for leg, l_ctx in zip(strategy.legs, resolved_contexts, strict=True):
                u0_i = calculate_bsm_contract_price(
                    contract=leg.contract,
                    spot_price=spot,
                    time_to_expiration=l_ctx.time_to_expiration,
                    risk_free_rate=l_ctx.risk_free_rate,
                    volatility=l_ctx.volatility,
                ).theoretical_price
                dir_sign = (
                    Decimal("1") if leg.direction == PositionDirection.LONG else Decimal("-1")
                )
                v0_w = dir_sign * leg.quantity * leg.contract.multiplier * u0_i
                unit_prices.append(u0_i)
                signed_values_w.append(v0_w)
                total_w = total_w + v0_w
    except PricingCalculationError:
        raise
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Baseline scenario valuation encounters numerical overflow or domain failure."
        ) from exc

    return tuple(unit_prices), tuple(signed_values_w), total_w


def evaluate_strategy_scenario(
    strategy: Strategy,
    spot_price: Decimal | int | str,
    leg_contexts: Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    shock: ScenarioShockSpec,
    *,
    allow_stale_contexts: bool = False,
    include_taylor_attribution: bool = True,
) -> ScenarioEvaluationResult:
    """Evaluate one deterministic multi-factor scenario on a European `Strategy`.

    Distinguishes forward mark-to-model scenario P&L (`shocked - baseline`) from
    inception P&L (`shocked + net_initial_cash_flow`). Rejects horizons strictly past
    any leg's expiration (`horizon_calendar_days / 365 > min_leg_T`) with
    `RiskConsistencyError`, while settling legs deterministically at exact `T_rem == 0`.
    """
    if not isinstance(shock, ScenarioShockSpec):
        raise RiskValidationError("shock must be a ScenarioShockSpec instance.")
    _validate_strict_bool(include_taylor_attribution, "include_taylor_attribution")

    spot, resolved_contexts, used_stale, work_prec = _validate_and_prepare_strategy_inputs(
        strategy=strategy,
        spot_price=spot_price,
        leg_contexts=leg_contexts,
        allow_stale_contexts=allow_stale_contexts,
    )

    # Pre-check exact expiration boundary and market state before expensive Greek/BSM calls
    base_vols = tuple(l_ctx.volatility for l_ctx in resolved_contexts)
    base_rates = tuple(l_ctx.risk_free_rate for l_ctx in resolved_contexts)
    base_times = tuple(l_ctx.time_to_expiration for l_ctx in resolved_contexts)
    precheck_prec = max(
        work_prec,
        _invariant_precision(
            spot,
            shock.spot_shock_value,
            shock.vol_shock_value,
            shock.rate_shock_value,
            shock.horizon_calendar_days,
            *base_vols,
            *base_rates,
            *base_times,
        ),
    )
    _resolve_shocked_market_assumptions(
        spot=spot,
        base_vols=base_vols,
        base_rates=base_rates,
        base_times=base_times,
        shock=shock,
        work_prec=precheck_prec,
    )

    baseline_greeks: StrategyGreeksSummary | None = None
    if include_taylor_attribution:
        baseline_greeks = calculate_strategy_greeks(
            strategy,
            spot_price=spot,
            leg_contexts=resolved_contexts,
            allow_stale_contexts=allow_stale_contexts,
        )

    base_u, base_v, base_total_w = _compute_baseline_valuations(
        strategy, spot, resolved_contexts, work_prec
    )
    cf0_pub = _compute_exact_strategy_cf0(strategy, work_prec)

    return _evaluate_single_scenario_from_baseline(
        strategy=strategy,
        spot=spot,
        resolved_contexts=resolved_contexts,
        base_unit_prices=base_u,
        base_signed_values_w=base_v,
        base_total_w=base_total_w,
        cf0_pub=cf0_pub,
        baseline_greeks=baseline_greeks,
        used_stale=used_stale,
        work_prec=work_prec,
        shock=shock,
    )


def evaluate_strategy_scenario_grid(
    strategy: Strategy,
    spot_price: Decimal | int | str,
    leg_contexts: Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    grid_spec: ScenarioGridSpec,
    *,
    allow_stale_contexts: bool = False,
    include_taylor_attribution: bool = False,
) -> ScenarioGridResult:
    """Evaluate a multi-factor deterministic Cartesian `ScenarioGridSpec` on a Strategy.

    Validates grid size, worst-case horizon against shortest leg expiration, and
    baseline Greeks once prior to iterating over scenarios. Preserves fixed Cartesian
    ordering (`spot -> vol -> rate -> time`).
    """
    if not isinstance(grid_spec, ScenarioGridSpec):
        raise RiskValidationError("grid_spec must be a ScenarioGridSpec instance.")
    _validate_strict_bool(include_taylor_attribution, "include_taylor_attribution")

    spot, resolved_contexts, used_stale, work_prec = _validate_and_prepare_strategy_inputs(
        strategy=strategy,
        spot_price=spot_price,
        leg_contexts=leg_contexts,
        allow_stale_contexts=allow_stale_contexts,
    )

    # Pre-check maximum calendar horizon against shortest leg BEFORE allocating grid shocks
    max_days = max(grid_spec.horizon_calendar_days_list)
    exact_ctx = Context(
        prec=_EXACT_COMPARE_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        with localcontext(exact_ctx):
            for idx, l_ctx in enumerate(resolved_contexts):
                if max_days > (_DAYS_PER_YEAR * l_ctx.time_to_expiration):
                    raise RiskConsistencyError(
                        f"Scenario grid maximum horizon ({max_days} calendar days) exceeds "
                        f"leg {idx} baseline time_to_expiration ({l_ctx.time_to_expiration})."
                    )
    except (Overflow, InvalidOperation) as exc:
        raise RiskCalculationError(
            "Scenario grid horizon expiration check overflows supported range."
        ) from exc

    shocks = build_scenario_grid_shocks(grid_spec)

    baseline_greeks: StrategyGreeksSummary | None = None
    if include_taylor_attribution:
        baseline_greeks = calculate_strategy_greeks(
            strategy,
            spot_price=spot,
            leg_contexts=resolved_contexts,
            allow_stale_contexts=allow_stale_contexts,
        )

    base_u, base_v, base_total_w = _compute_baseline_valuations(
        strategy, spot, resolved_contexts, work_prec
    )
    cf0_pub = _compute_exact_strategy_cf0(strategy, work_prec)

    points = tuple(
        _evaluate_single_scenario_from_baseline(
            strategy=strategy,
            spot=spot,
            resolved_contexts=resolved_contexts,
            base_unit_prices=base_u,
            base_signed_values_w=base_v,
            base_total_w=base_total_w,
            cf0_pub=cf0_pub,
            baseline_greeks=baseline_greeks,
            used_stale=used_stale,
            work_prec=work_prec,
            shock=shock,
        )
        for shock in shocks
    )

    worst_pt = min(points, key=lambda p: p.mark_to_model_pnl)
    best_pt = max(points, key=lambda p: p.mark_to_model_pnl)

    flags_set: list[RiskEstimationFlag] = []
    for pt in points:
        for flag in pt.estimation_flags:
            if flag not in flags_set:
                flags_set.append(flag)

    return ScenarioGridResult(
        grid_id=grid_spec.grid_id,
        strategy_id=strategy.strategy_id,
        underlying_asset_id=strategy.legs[0].contract.underlying_asset_id,
        currency=strategy.legs[0].contract.currency,
        grid_spec=grid_spec,
        baseline_spot=spot,
        baseline_theoretical_value=_round_public_28(base_total_w),
        net_initial_cash_flow=cf0_pub,
        point_count=len(points),
        points=points,
        worst_case_scenario_id=worst_pt.scenario_id,
        worst_case_mtm_pnl=worst_pt.mark_to_model_pnl,
        best_case_scenario_id=best_pt.scenario_id,
        best_case_mtm_pnl=best_pt.mark_to_model_pnl,
        assumptions=_SCENARIO_ASSUMPTIONS,
        estimation_flags=tuple(flags_set),
    )

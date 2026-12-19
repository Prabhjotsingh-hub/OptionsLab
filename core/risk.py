"""Pure-Decimal Strategy Greeks & VaR / Expected Shortfall Engine (Stages 8.2 & 8.4).

Reuses Phase 2 expiry payoff, Phase 4 BSM pricing, Phase 5 analytical BSM Greeks
(`core.greeks`), and Phase 6 pure-Decimal logarithm primitives inside isolated Decimal
contexts without mutating global Decimal state or using binary floating-point arithmetic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_CEILING,
    ROUND_FLOOR,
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

from core.enums import (
    CalculationStatus,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    HorizonDayCount,
    MultiPeriodReturnMode,
    PositionDirection,
    ProbabilityMeasure,
    RiskEstimationFlag,
    RiskMeasure,
    RiskMethodology,
)
from core.exceptions import (
    CurrencyMismatchError,
    MissingRiskMarketDataError,
    PricingCalculationError,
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
from core.models.result import CalculationAssumptions, CalculationWarning
from core.models.risk import (
    MAX_HISTORICAL_LOSS_OBSERVATIONS,
    MAX_STRATEGY_RISK_LEGS,
    EmpiricalVarEsResult,
    HistoricalPriceSeriesInput,
    HistoricalReturnSeriesInput,
    HistoricalVarConfig,
    LegGreeksContribution,
    LegMarketContext,
    ParametricVarConfig,
    RiskCalculationMetadata,
    RiskHorizon,
    RiskResultMetadata,
    StrategyGreeksSummary,
    VarEsResult,
    _enforce_risk_significand_limit,
    _normalize_risk_zero,
    _validate_confidence_decimal,
    _validate_positive_risk_decimal,
    _validate_strict_bool,
    _validate_strict_risk_decimal,
)
from core.models.strategy import Strategy, StrategyLeg
from core.payoff import calculate_contract_expiry_payoff, validate_european_contract
from core.pricing import _norm_cdf_working, _normal_constants_55, calculate_bsm_contract_price
from core.volatility import _ln_ratio_working

__all__ = [
    "calculate_historical_var_es",
    "calculate_parametric_delta_gamma_var_es",
    "calculate_parametric_delta_normal_var_es",
    "calculate_strategy_greeks",
    "compute_empirical_var_es",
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


# ---------------------------------------------------------------------------
# Stage 8.4: Empirical, Historical & Parametric VaR / Expected Shortfall Engine
# ---------------------------------------------------------------------------

_EXACT_COMPARE_PRECISION = 2_050
_MATH_WORK_PRECISION = 55
_HALF = Decimal("0.5")
_ONE = Decimal("1")
_TWO = Decimal("2")
_TRADING_DAYS_PER_YEAR = Decimal("252")
_CALENDAR_DAYS_PER_YEAR = Decimal("365")
_TAIL_MIN_EFFECTIVE_OBS = Decimal("5")
_Z_VERTEX_LINEAR_LIMIT = Decimal("50")
_PARABOLA_LOCAL_VERTEX_LIMIT = Decimal("5")
_MAX_GAUSSIAN_SEARCH_Z = Decimal("2200")
_SOLVER_XTOL = Decimal("1e-44")
_SOLVER_PTOL_FACTOR = Decimal("1e-28")
_SOLVER_MAX_ITERS = 250

_HISTORICAL_ASSUMPTIONS = CalculationAssumptions(
    model_name="HISTORICAL_SIMULATION_FULL_REVALUATION",
    day_count_convention="ACT/365",
    compounding_convention="CONTINUOUS",
    volatility_convention="DECIMAL_ANNUALIZED",
    notes=(
        "Loss convention: L = V_0 - V_future = -PnL_MTM (entry premiums & fees excluded).",
        "Raw historical prices use exact ratio shocks S_0 * (P_end / P_start); log returns "
        "use S_0 * exp(sum_returns) in 55-digit Decimal arithmetic.",
        "Volatility and interest rates remain fixed at baseline market context; calendar time "
        "advancement applies ACT/365 when horizon.include_theta_carry=True.",
    ),
)

_DELTA_NORMAL_ASSUMPTIONS = CalculationAssumptions(
    model_name="PARAMETRIC_DELTA_NORMAL_GAUSSIAN",
    day_count_convention="ACT/365_AND_TRADING_252",
    compounding_convention="CONTINUOUS",
    volatility_convention="DECIMAL_ANNUALIZED",
    notes=(
        "Linearized Gaussian spot shock dS ~ N(S_0 * mu * h_vol, (S_0 * sigma * sqrt(h_vol))^2) "
        "under PHYSICAL measure with L = q_0 + q_1 * Z.",
        "Strict interior horizon requirement: horizon < min(leg.time_to_expiration).",
    ),
)

_DELTA_GAMMA_ASSUMPTIONS = CalculationAssumptions(
    model_name="PARAMETRIC_EXACT_1D_QUADRATIC_DELTA_GAMMA",
    day_count_convention="ACT/365_AND_TRADING_252",
    compounding_convention="CONTINUOUS",
    volatility_convention="DECIMAL_ANNUALIZED",
    notes=(
        "Exact quadratic loss distribution L(Z) = q_0 + q_1 * Z + q_2 * Z^2 under 1D Gaussian "
        "factor without Gaussian moment matching or silent fallback to Delta-Normal.",
        "Strict interior horizon requirement: horizon < min(leg.time_to_expiration).",
    ),
)


def _math_work_context(prec: int = _MATH_WORK_PRECISION) -> Context:
    return Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )


def _norm_pdf_working(z: Decimal) -> Decimal:
    """Evaluate standard normal PDF phi(z) in isolated high-precision Decimal context."""
    with localcontext(_math_work_context(60)):
        sqrt2, sqrt_pi = _normal_constants_55()
        exponent = -(z * z) / _TWO
        try:
            exp_val = exponent.exp()
        except Overflow as exc:
            raise RiskCalculationError("Standard normal PDF exponent overflows.") from exc
        if exp_val == Decimal("0"):
            return Decimal("0")
        return exp_val / (sqrt2 * sqrt_pi)


def _cdf_interval_probs_working(z_lo: Decimal, z_hi: Decimal) -> tuple[Decimal, Decimal]:
    """Return `(P(z_lo <= Z <= z_hi), P(Z < z_lo or Z > z_hi))` avoiding 1-p cancellation."""
    if z_lo > z_hi:
        raise RiskCalculationError("Interval endpoint inversion in Gaussian tail integration.")
    if z_lo == z_hi:
        return Decimal("0"), _ONE

    with localcontext(_math_work_context(60)):
        if z_lo >= Decimal("0"):
            p_in = _norm_cdf_working(-z_lo) - _norm_cdf_working(-z_hi)
            if p_in < Decimal("0"):
                p_in = Decimal("0")
            p_out = _ONE - p_in
        elif z_hi <= Decimal("0"):
            p_in = _norm_cdf_working(z_hi) - _norm_cdf_working(z_lo)
            if p_in < Decimal("0"):
                p_in = Decimal("0")
            p_out = _ONE - p_in
        else:
            p_out = _norm_cdf_working(z_lo) + _norm_cdf_working(-z_hi)
            if p_out > _ONE:
                p_out = _ONE
            if p_out <= _HALF:
                p_in = _ONE - p_out
            else:
                p_in = _norm_cdf_working(z_hi) - _norm_cdf_working(z_lo)
                if p_in < Decimal("0"):
                    p_in = Decimal("0")
                p_out = _ONE - p_in
        return p_in, p_out


def _as241_seed_lower_tail(q: Decimal) -> Decimal:
    """Compute pure-Decimal initial approximation z0 > 0 for Phi(-z0) ~= q on q in (0, 0.5)."""
    with localcontext(_math_work_context(55)):
        # For tail probabilities, use pure-Decimal _ln_ratio_working(1, q) -> t = sqrt(-2*ln(q))
        if q < Decimal("0.075"):
            neg_ln_q = _ln_ratio_working(_ONE, q, 55)
            two_neg_ln_q = _TWO * neg_ln_q
            if two_neg_ln_q <= Decimal("0"):
                raise RiskCalculationError("Invalid tail probability logarithm in inverse normal.")
            sqrt_2_pi_val = _normal_constants_55()[0] * _normal_constants_55()[1]
            t = two_neg_ln_q.sqrt()
            if q >= Decimal("1e-25"):
                # Wichura AS 241 intermediate tail rational seed in pure Decimal (r = sqrt(-ln(q)))
                r = neg_ln_q.sqrt()
                if r <= Decimal("5"):
                    s = r - Decimal("1.6")
                    num = (
                        (
                            (
                                (
                                    (
                                        (
                                            Decimal("7.74545014278341407640e-4") * s
                                            + Decimal("0.0227238449892691845833")
                                        )
                                        * s
                                        + Decimal("0.241780725177450611770")
                                    )
                                    * s
                                    + Decimal("1.27045825245236838258")
                                )
                                * s
                                + Decimal("3.64784832476320460504")
                            )
                            * s
                            + Decimal("5.76949722146069140550")
                        )
                        * s
                        + Decimal("4.63033784615654529590")
                    ) * s + Decimal("1.42343711074968357734")
                    den = (
                        (
                            (
                                (
                                    (
                                        (
                                            Decimal("1.05075007164441684324e-9") * s
                                            + Decimal("5.47593808499534494600e-4")
                                        )
                                        * s
                                        + Decimal("0.0151986665636164571966")
                                    )
                                    * s
                                    + Decimal("0.163103878926890567154")
                                )
                                * s
                                + Decimal("0.885792079430363042862")
                            )
                            * s
                            + Decimal("2.49000018083987879660")
                        )
                        * s
                        + Decimal("3.14998253437959224148")
                    ) * s + Decimal("1")
                    return num / den
                s = r - Decimal("5")
                num = (
                    (
                        (
                            (
                                (
                                    (
                                        Decimal("2.01033439929228813265e-7") * s
                                        + Decimal("2.71155556874348757815e-5")
                                    )
                                    * s
                                    + Decimal("1.24266094738807843860e-3")
                                )
                                * s
                                + Decimal("0.0265321895265761230930")
                            )
                            * s
                            + Decimal("0.296560571828504891230")
                        )
                        * s
                        + Decimal("1.78482653991729133582")
                    )
                    * s
                    + Decimal("5.46378491116411436990")
                ) * s + Decimal("6.65790464350110377720")
                den = (
                    (
                        (
                            (
                                (
                                    (
                                        Decimal("2.04426310338993978564e-15") * s
                                        + Decimal("1.42151175831644588870e-7")
                                    )
                                    * s
                                    + Decimal("1.84631831751005468180e-5")
                                )
                                * s
                                + Decimal("7.86869131144416889100e-4")
                            )
                            * s
                            + Decimal("0.0148753612908506148525")
                        )
                        * s
                        + Decimal("0.136929880922735805310")
                    )
                    * s
                    + Decimal("0.599832206555887937690")
                ) * s + Decimal("1")
                return num / den
            # Extreme asymptotic seed for q < 1e-25: Phi(-z) ~ exp(-z^2/2)/(sqrt(2*pi)*z)
            ln_term = _ln_ratio_working(sqrt_2_pi_val * t, _ONE, 55)
            z_seed = t - ln_term / t
            return z_seed if z_seed > _ONE else _ONE

        # Central rational seed (0.075 <= q < 0.5): AS 241 polynomial in p - 0.5
        d = _HALF - q
        r = Decimal("0.180625") - d * d
        num = (
            (
                (
                    (
                        (
                            (
                                Decimal("2509.0809287301226727") * r
                                + Decimal("33430.575583588128105")
                            )
                            * r
                            + Decimal("67265.770927008700853")
                        )
                        * r
                        + Decimal("45921.953931549871457")
                    )
                    * r
                    + Decimal("13731.693765509461125")
                )
                * r
                + Decimal("1971.5909503065514427")
            )
            * r
            + Decimal("133.14166789178437745")
        ) * r + Decimal("3.3871328727963666080")
        den = (
            (
                (
                    (
                        (
                            (
                                Decimal("5226.4952788528545610") * r
                                + Decimal("28729.085735721942674")
                            )
                            * r
                            + Decimal("39307.895800092710610")
                        )
                        * r
                        + Decimal("21213.794301586595867")
                    )
                    * r
                    + Decimal("5394.1960214247511077")
                )
                * r
                + Decimal("687.18700749205790830")
            )
            * r
            + Decimal("42.313330701600911252")
        ) * r + Decimal("1")
        return d * num / den


def _inv_norm_cdf_working(prob: Decimal) -> Decimal:
    """Compute Phi^{-1}(prob) in pure 55-digit Decimal using Halley + bisection safeguard."""
    if prob <= Decimal("0") or prob >= _ONE:
        raise RiskCalculationError("Inverse normal CDF requires 0 < probability < 1.")
    if prob == _HALF:
        return Decimal("0")

    with localcontext(_math_work_context(60)):
        sign = _ONE if prob > _HALF else -_ONE
        q = _ONE - prob if prob > _HALF else prob

        z0 = _as241_seed_lower_tail(q)
        if z0 <= Decimal("0"):
            z0 = Decimal("0.01")

        # Establish strict lower/upper bracket: Phi(-z_lo) >= q >= Phi(-z_hi)
        delta = max(Decimal("0.05"), z0 * Decimal("0.05"))
        z_lo = max(Decimal("0"), z0 - delta)
        z_hi = min(_MAX_GAUSSIAN_SEARCH_Z, z0 + delta)

        expand_step = delta
        while _norm_cdf_working(-z_lo) < q:
            if z_lo == Decimal("0"):
                break
            expand_step *= _TWO
            z_lo = max(Decimal("0"), z_lo - expand_step)

        expand_step = delta
        while _norm_cdf_working(-z_hi) > q:
            if z_hi >= _MAX_GAUSSIAN_SEARCH_Z:
                raise RiskCalculationError(
                    "Tail probability falls below representable Gaussian inverse quantile range."
                )
            expand_step *= _TWO
            z_hi = min(_MAX_GAUSSIAN_SEARCH_Z, z_hi + expand_step)

        z = min(max(z0, z_lo), z_hi)
        sqrt2, sqrt_pi = _normal_constants_55()
        sqrt_2_pi = sqrt2 * sqrt_pi

        for _ in range(_SOLVER_MAX_ITERS):
            cdf_neg_z = _norm_cdf_working(-z)
            err = cdf_neg_z - q
            if err > Decimal("0") and z > z_lo:
                z_lo = z
            elif err < Decimal("0") and z < z_hi:
                z_hi = z
            elif err == Decimal("0"):
                return sign * z

            if (z_hi - z_lo) <= _SOLVER_XTOL * max(_ONE, z) and (
                err.copy_abs() <= q * _SOLVER_PTOL_FACTOR
            ):
                return sign * z

            exp_term = (-(z * z) / _TWO).exp()
            if exp_term > Decimal("0"):
                pdf_z = exp_term / sqrt_2_pi
                u_n = err / pdf_z
                denom = _ONE - _HALF * z * u_n
                step = u_n / denom if denom > Decimal("0.1") else u_n
                candidate = z + step
            else:
                step = Decimal("0")
                candidate = _HALF * (z_lo + z_hi)

            if candidate <= z_lo or candidate >= z_hi:
                z = _HALF * (z_lo + z_hi)
            else:
                z = candidate
                if step.copy_abs() <= _SOLVER_XTOL * max(_ONE, z) and (
                    err.copy_abs() <= q * _SOLVER_PTOL_FACTOR
                ):
                    return sign * z

        final_err = (_norm_cdf_working(-z) - q).copy_abs()
        if final_err <= q * Decimal("1e-26"):
            return sign * z
        raise RiskCalculationError("Inverse normal CDF Halley-bisection solver failed to converge.")


def _coerce_target_strategy_and_contexts(
    target: OptionPosition | Strategy,
    leg_contexts: LegMarketContext | Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
) -> tuple[Strategy, Sequence[LegMarketContext] | Mapping[str, LegMarketContext]]:
    """Adapt single OptionPosition or Strategy and single/sequence/mapping contexts."""
    if isinstance(target, Strategy):
        if isinstance(leg_contexts, LegMarketContext):
            if len(target.legs) != 1:
                raise MissingRiskMarketDataError(
                    f"Single LegMarketContext cannot satisfy multi-leg strategy with "
                    f"{len(target.legs)} legs."
                )
            return target, (leg_contexts,)
        return target, leg_contexts

    if isinstance(target, OptionPosition):
        adapted_strategy = Strategy(
            strategy_id=target.position_id,
            name=f"Position {target.position_id}",
            legs=(StrategyLeg.from_position(target),),
            created_at=target.created_at,
        )
        if isinstance(leg_contexts, LegMarketContext):
            return adapted_strategy, (leg_contexts,)
        return adapted_strategy, leg_contexts

    raise RiskValidationError("target must be an OptionPosition or Strategy instance.")


def _compute_empirical_var_es_core(
    *,
    cleaned_losses: list[Decimal],
    alpha: Decimal,
    method: EmpiricalQuantileMethod,
) -> EmpiricalVarEsResult:
    """Core discrete sample VaR/ES engine on pre-validated normalized finite Decimals."""
    n = len(cleaned_losses)
    exact_ctx = Context(
        prec=_EXACT_COMPARE_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )

    try:
        with localcontext(exact_ctx):
            sorted_losses = sorted(cleaned_losses)
            min_loss = sorted_losses[0]
            max_loss = sorted_losses[-1]
            n_dec = Decimal(n)
            one_minus_alpha = _ONE - alpha
            tail_weight_w = one_minus_alpha * n_dec
            if tail_weight_w <= Decimal("0"):
                raise RiskCalculationError("Effective tail weight must be strictly positive.")

            if method == EmpiricalQuantileMethod.EMPIRICAL_LOWER:
                alpha_n = alpha * n_dec
                k_star = int(alpha_n.to_integral_value(rounding=ROUND_CEILING))
                if k_star < 1:
                    k_star = 1
                elif k_star > n:
                    k_star = n

                var_w = sorted_losses[k_star - 1]
                anchor_weight = Decimal(k_star) - alpha_n
                tail_sum = anchor_weight * var_w
                for loss_val in sorted_losses[k_star:]:
                    tail_sum = tail_sum + loss_val
                es_w = tail_sum / tail_weight_w
                k_star_out: int | None = k_star
            else:
                k_star_out = None
                if n == 1:
                    var_w = sorted_losses[0]
                    es_w = sorted_losses[0]
                else:
                    n_minus_1 = Decimal(n - 1)
                    pos = alpha * n_minus_1
                    m_idx = int(pos.to_integral_value(rounding=ROUND_FLOOR))
                    if m_idx >= n - 1:
                        m_idx = n - 2
                        g = _ONE
                    else:
                        g = pos - Decimal(m_idx)

                    left_val = sorted_losses[m_idx]
                    right_val = sorted_losses[m_idx + 1]
                    var_w = (_ONE - g) * left_val + g * right_val

                    first_width = (_ONE - g) / n_minus_1
                    integral_val = _HALF * (var_w + right_val) * first_width
                    seg_width = _ONE / n_minus_1
                    for seg_idx in range(m_idx + 1, n - 1):
                        avg_val = _HALF * (sorted_losses[seg_idx] + sorted_losses[seg_idx + 1])
                        integral_val = integral_val + avg_val * seg_width
                    es_w = integral_val / one_minus_alpha

            var_pub = _normalize_risk_zero(_round_public_28(var_w))
            es_pub = _normalize_risk_zero(_round_public_28(es_w))
            min_pub = _normalize_risk_zero(_round_public_28(min_loss))
            max_pub = _normalize_risk_zero(_round_public_28(max_loss))
            tail_weight_pub = _round_public_28(tail_weight_w)
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Empirical VaR/ES calculation overflows supported Decimal range."
        ) from exc

    return EmpiricalVarEsResult(
        quantile_method=method,
        confidence_level=alpha,
        sample_size=n,
        tail_order_index=k_star_out,
        tail_effective_weight=tail_weight_pub,
        var_loss=var_pub,
        expected_shortfall_loss=es_pub,
        min_loss=min_pub,
        max_loss=max_pub,
    )


def compute_empirical_var_es(
    losses: Sequence[Decimal | int | str],
    confidence_level: Decimal | int | str,
    method: EmpiricalQuantileMethod = EmpiricalQuantileMethod.EMPIRICAL_LOWER,
) -> EmpiricalVarEsResult:
    """Compute discrete sample empirical VaR and coherent Expected Shortfall from losses.

    - `EMPIRICAL_LOWER`: order statistic `k* = ceil(alpha * N)` with exact Acerbi-Tasche
      convex tail weighting ensuring `ES >= VaR` even when `(1 - alpha) * N` is fractional.
    - `LINEAR_TYPE_7`: Hyndman-Fan Type 7 piecewise-linear quantile `1 + alpha * (N - 1)`
      paired with the exact integral of the piecewise-linear empirical quantile over `[alpha, 1]`.
    """
    if not isinstance(method, EmpiricalQuantileMethod):
        raise RiskValidationError("method must be an EmpiricalQuantileMethod enum member.")
    alpha = _validate_confidence_decimal(confidence_level)

    if isinstance(losses, (str, bytes)) or not isinstance(losses, Sequence):
        raise RiskValidationError("losses must be a non-empty sequence of numeric values.")
    raw_seq = tuple(losses)
    n = len(raw_seq)
    if n < 1:
        raise RiskValidationError("losses must contain at least 1 observation.")
    if n > MAX_HISTORICAL_LOSS_OBSERVATIONS:
        raise RiskResourceLimitError(
            f"losses count ({n}) exceeds maximum ({MAX_HISTORICAL_LOSS_OBSERVATIONS})."
        )

    cleaned_losses = [
        _normalize_risk_zero(_validate_strict_risk_decimal(item, f"losses[{idx}]"))
        for idx, item in enumerate(raw_seq)
    ]
    return _compute_empirical_var_es_core(
        cleaned_losses=cleaned_losses,
        alpha=alpha,
        method=method,
    )


def _prepare_strategy_contexts_for_var(
    target: OptionPosition | Strategy,
    spot_price: Decimal | int | str,
    leg_contexts: LegMarketContext | Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    allow_stale_contexts: bool,
) -> tuple[Strategy, Decimal, tuple[LegMarketContext, ...], bool, int]:
    """Validate target strategy/position, spot, contexts, and precision without stale leakage."""
    strategy, adapted_contexts = _coerce_target_strategy_and_contexts(target, leg_contexts)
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
        decimal_inputs.extend(
            (
                _enforce_risk_significand_limit(contract.strike_price, "strike_price"),
                _enforce_risk_significand_limit(leg.quantity, "quantity"),
                _enforce_risk_significand_limit(contract.multiplier, "multiplier"),
            )
        )

    resolved_contexts = _resolve_leg_contexts(strategy, adapted_contexts)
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
    return strategy, spot, resolved_contexts, used_stale, work_prec


def _evaluate_strategy_mtm_value_working(
    *,
    strategy: Strategy,
    spot: Decimal,
    resolved_contexts: tuple[LegMarketContext, ...],
    times_work: tuple[Decimal, ...],
    settled_flags: tuple[bool, ...],
    work_prec: int,
) -> Decimal:
    """Compute mark-to-model signed portfolio value V in working precision (no CF0/fees)."""
    ctx = Context(
        prec=max(50, work_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    total_w = Decimal("0")
    try:
        with localcontext(ctx):
            for leg, l_ctx, t_rem_w, is_settled in zip(
                strategy.legs, resolved_contexts, times_work, settled_flags, strict=True
            ):
                if is_settled or t_rem_w == Decimal("0"):
                    leg_val_w = calculate_contract_expiry_payoff(
                        contract=leg.contract,
                        expiry_price=spot,
                        quantity=leg.quantity,
                        direction=leg.direction,
                    )
                else:
                    unit_price = calculate_bsm_contract_price(
                        contract=leg.contract,
                        spot_price=spot,
                        time_to_expiration=t_rem_w,
                        risk_free_rate=l_ctx.risk_free_rate,
                        volatility=l_ctx.volatility,
                    ).theoretical_price
                    dir_sign = _ONE if leg.direction == PositionDirection.LONG else -_ONE
                    leg_val_w = dir_sign * leg.quantity * leg.contract.multiplier * unit_price
                total_w = total_w + leg_val_w
    except PricingCalculationError:
        raise
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Mark-to-model portfolio revaluation overflows supported numerical range."
        ) from exc
    return total_w


def _resolve_historical_spot_shocks(
    *,
    spot: Decimal,
    historical_prices_or_returns: HistoricalPriceSeriesInput | HistoricalReturnSeriesInput,
    config: HistoricalVarConfig,
    work_prec: int,
) -> tuple[tuple[Decimal, ...], bool]:
    """Build exact or high-precision shocked underlying spots from historical inputs."""
    k = config.bar_horizon_steps
    used_overlapping = False
    spots_out: list[Decimal] = []

    work_ctx = Context(
        prec=max(55, work_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )

    if isinstance(historical_prices_or_returns, HistoricalPriceSeriesInput):
        prices = historical_prices_or_returns.prices
        m = len(prices)
        if config.return_mode == MultiPeriodReturnMode.NON_OVERLAPPING or k == 1:
            n_obs = (m - 1) // k
            if n_obs < config.min_return_observations:
                raise RiskValidationError(
                    f"Non-overlapping {k}-bar historical window yields {n_obs} observations, "
                    f"below required min_return_observations ({config.min_return_observations})."
                )
            indices = range(0, n_obs * k, k)
        else:
            used_overlapping = True
            n_obs = m - k
            if n_obs < config.min_return_observations:
                raise RiskValidationError(
                    f"Rolling {k}-bar historical window yields {n_obs} observations, "
                    f"below required min_return_observations ({config.min_return_observations})."
                )
            indices = range(0, n_obs)

        try:
            with localcontext(work_ctx):
                for idx in indices:
                    shocked = spot * (prices[idx + k] / prices[idx])
                    if shocked <= Decimal("0"):
                        raise RiskCalculationError(
                            "Historical price shock produced non-positive underlying spot."
                        )
                    # Cap extreme significand expansion while keeping >= 55 digits of resolution
                    spots_out.append(+shocked if len(shocked.as_tuple().digits) > 80 else shocked)
        except (Overflow, InvalidOperation, DivisionByZero) as exc:
            raise RiskCalculationError(
                "Historical spot ratio calculation overflows supported numerical range."
            ) from exc
        return tuple(spots_out), used_overlapping

    if isinstance(historical_prices_or_returns, HistoricalReturnSeriesInput):
        rets = historical_prices_or_returns.log_returns
        n_rets = len(rets)
        if config.return_mode == MultiPeriodReturnMode.NON_OVERLAPPING or k == 1:
            n_obs = n_rets // k
            if n_obs < config.min_return_observations:
                raise RiskValidationError(
                    f"Non-overlapping {k}-bar historical returns yield {n_obs} observations, "
                    f"below required min_return_observations ({config.min_return_observations})."
                )
        else:
            used_overlapping = True
            n_obs = n_rets - k + 1
            if n_obs < config.min_return_observations:
                raise RiskValidationError(
                    f"Rolling {k}-bar historical returns yield {n_obs} observations, "
                    f"below required min_return_observations ({config.min_return_observations})."
                )

        try:
            with localcontext(work_ctx):
                prefix: list[Decimal] = [Decimal("0")]
                running = Decimal("0")
                for ret in rets:
                    running = running + ret
                    prefix.append(running)

                if config.return_mode == MultiPeriodReturnMode.NON_OVERLAPPING or k == 1:
                    block_returns = [
                        prefix[(m_idx + 1) * k] - prefix[m_idx * k] for m_idx in range(n_obs)
                    ]
                else:
                    block_returns = [prefix[j + k] - prefix[j] for j in range(n_obs)]

                for r_block in block_returns:
                    shock_factor = r_block.exp()
                    shocked = spot * shock_factor
                    if shocked <= Decimal("0"):
                        raise RiskCalculationError(
                            "Historical return shock exp(r) underflowed to non-positive spot."
                        )
                    spots_out.append(+shocked if len(shocked.as_tuple().digits) > 80 else shocked)
        except (Overflow, InvalidOperation, DivisionByZero) as exc:
            raise RiskCalculationError(
                "Historical return exponential shock overflows supported numerical range."
            ) from exc
        return tuple(spots_out), used_overlapping

    raise RiskValidationError(
        "historical_prices_or_returns must be a HistoricalPriceSeriesInput or "
        "HistoricalReturnSeriesInput instance."
    )


def calculate_historical_var_es(
    target: OptionPosition | Strategy,
    *,
    spot_price: Decimal | int | str,
    leg_contexts: LegMarketContext | Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    historical_prices_or_returns: HistoricalPriceSeriesInput | HistoricalReturnSeriesInput,
    config: HistoricalVarConfig,
    allow_stale_contexts: bool = False,
) -> VarEsResult:
    """Calculate full-revaluation Historical Simulation VaR and Expected Shortfall.

    Evaluates exact forward mark-to-model losses `L_j = V_0 - V(S_j, T_rem, r_0, vol_0)` across
    either exact historical price ratios or compounded log-return shocks. Strictly excludes
    entry premiums and transaction costs from MTM loss (`L_j`), rejects `h_cal > min_leg_T`
    with `RiskConsistencyError`, and settles legs cleanly at `h_cal == T_leg`.
    """
    if not isinstance(config, HistoricalVarConfig):
        raise RiskValidationError("config must be a HistoricalVarConfig instance.")

    strategy, spot, resolved_contexts, used_stale, work_prec = _prepare_strategy_contexts_for_var(
        target=target,
        spot_price=spot_price,
        leg_contexts=leg_contexts,
        allow_stale_contexts=allow_stale_contexts,
    )

    extra_inputs: list[Decimal] = [config.confidence_level, config.horizon.value]
    if config.horizon.calendar_days is not None:
        extra_inputs.append(config.horizon.calendar_days)
    if isinstance(historical_prices_or_returns, HistoricalPriceSeriesInput):
        extra_inputs.append(
            max(historical_prices_or_returns.prices, key=lambda d: len(d.as_tuple().digits))
        )
    elif isinstance(historical_prices_or_returns, HistoricalReturnSeriesInput):
        extra_inputs.append(
            max(historical_prices_or_returns.log_returns, key=lambda d: len(d.as_tuple().digits))
        )
    full_prec = max(work_prec, _invariant_precision(*extra_inputs))

    # Resolve calendar decay times and exact ACT/365 expiry boundaries before revaluation
    horizon = config.horizon
    cal_days = horizon.calendar_days if horizon.calendar_days is not None else horizon.value
    exact_ctx = Context(
        prec=_EXACT_COMPARE_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    work_ctx = Context(
        prec=max(55, full_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )

    rem_times_work: list[Decimal] = []
    settled_flags: list[bool] = []
    at_boundary = False
    try:
        with localcontext(exact_ctx):
            for idx, l_ctx in enumerate(resolved_contexts):
                if horizon.include_theta_carry:
                    max_days = _CALENDAR_DAYS_PER_YEAR * l_ctx.time_to_expiration
                    if cal_days > max_days:
                        raise RiskConsistencyError(
                            f"Historical VaR calendar horizon ({cal_days} days) exceeds leg {idx} "
                            f"time_to_expiration ({l_ctx.time_to_expiration} yr)."
                        )
                    if cal_days == max_days:
                        at_boundary = True
                        settled_flags.append(True)
                        rem_times_work.append(Decimal("0"))
                    else:
                        settled_flags.append(False)
                        rem_times_work.append(
                            l_ctx.time_to_expiration - (cal_days / _CALENDAR_DAYS_PER_YEAR)
                        )
                else:
                    if l_ctx.time_to_expiration == Decimal("0"):
                        at_boundary = True
                        settled_flags.append(True)
                        rem_times_work.append(Decimal("0"))
                    else:
                        settled_flags.append(False)
                        rem_times_work.append(l_ctx.time_to_expiration)
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Historical horizon expiration comparison overflows supported Decimal range."
        ) from exc

    base_times = tuple(l_ctx.time_to_expiration for l_ctx in resolved_contexts)
    base_settled = tuple(t == Decimal("0") for t in base_times)
    v0_w = _evaluate_strategy_mtm_value_working(
        strategy=strategy,
        spot=spot,
        resolved_contexts=resolved_contexts,
        times_work=base_times,
        settled_flags=base_settled,
        work_prec=full_prec,
    )

    shocked_spots, used_overlapping = _resolve_historical_spot_shocks(
        spot=spot,
        historical_prices_or_returns=historical_prices_or_returns,
        config=config,
        work_prec=full_prec,
    )

    losses_pub: list[Decimal] = []
    losses_work: list[Decimal] = []
    rem_times_tuple = tuple(rem_times_work)
    settled_tuple = tuple(settled_flags)
    try:
        with localcontext(work_ctx):
            for shocked_spot in shocked_spots:
                v_future_w = _evaluate_strategy_mtm_value_working(
                    strategy=strategy,
                    spot=shocked_spot,
                    resolved_contexts=resolved_contexts,
                    times_work=rem_times_tuple,
                    settled_flags=settled_tuple,
                    work_prec=full_prec,
                )
                loss_w = v0_w - v_future_w
                losses_work.append(loss_w)
                losses_pub.append(_normalize_risk_zero(_round_public_28(loss_w)))
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Historical revaluation loss calculation overflows supported numerical range."
        ) from exc

    # Compute empirical VaR & ES directly from internal working-precision losses
    empirical = _compute_empirical_var_es_core(
        cleaned_losses=[_normalize_risk_zero(loss_w) for loss_w in losses_work],
        alpha=config.confidence_level,
        method=config.quantile_method,
    )

    flags: list[RiskEstimationFlag] = []
    warnings: list[CalculationWarning] = []
    if not strategy.has_uniform_expiration:
        flags.append(RiskEstimationFlag.NON_UNIFORM_EXPIRATION)
    if not strategy.has_uniform_multiplier:
        flags.append(RiskEstimationFlag.NON_UNIFORM_MULTIPLIER)
    if at_boundary:
        flags.append(RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)
    if used_stale:
        flags.append(RiskEstimationFlag.STALE_INPUT_ALLOWED)
        warnings.append(
            CalculationWarning(
                warning_code="STALE_MARKET_CONTEXT_ALLOWED",
                message="Historical VaR evaluated with one or more STALE leg market contexts.",
            )
        )
    if used_overlapping:
        flags.append(RiskEstimationFlag.OVERLAPPING_HORIZON_RETURNS)
        warnings.append(
            CalculationWarning(
                warning_code="OVERLAPPING_HORIZON_RETURNS_AUTOCORRELATED",
                message=(
                    f"Multi-period rolling {config.bar_horizon_steps}-bar returns overlap and "
                    "induce serial autocorrelation in historical scenarios."
                ),
            )
        )
    if empirical.tail_effective_weight < _TAIL_MIN_EFFECTIVE_OBS:
        flags.append(RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS)
        warnings.append(
            CalculationWarning(
                warning_code="INSUFFICIENT_TAIL_OBSERVATIONS",
                message=(
                    f"Effective tail sample count ((1 - alpha) * N = "
                    f"{empirical.tail_effective_weight}) is below 5."
                ),
            )
        )

    calc_at = config.calculated_at if config.calculated_at is not None else datetime.now(UTC)
    status = CalculationStatus.WARNING if warnings else CalculationStatus.SUCCESS
    data_quality = DataQualityStatus.STALE if used_stale else DataQualityStatus.VALID

    metadata = RiskResultMetadata(
        result_id=f"hist-var-{strategy.strategy_id}",
        currency=strategy.legs[0].contract.currency,
        status=status,
        data_quality=data_quality,
        calculation=RiskCalculationMetadata(
            methodology=RiskMethodology.HISTORICAL_SIMULATION,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            probability_measure=None,
            confidence_level=config.confidence_level,
            horizon=config.horizon,
            quantile_method=config.quantile_method,
            sample_size=empirical.sample_size,
            seed=None,
            calculated_at=calc_at,
            assumptions=_HISTORICAL_ASSUMPTIONS,
            estimation_flags=tuple(flags),
        ),
        warnings=tuple(warnings),
    )

    return VarEsResult(
        methodology=RiskMethodology.HISTORICAL_SIMULATION,
        currency=strategy.legs[0].contract.currency,
        confidence_level=config.confidence_level,
        horizon=config.horizon,
        horizon_years_vol=config.horizon.volatility_years,
        horizon_years_calendar=config.horizon.calendar_years,
        spot_price=spot,
        baseline_theoretical_value=_normalize_risk_zero(_round_public_28(v0_w)),
        var_loss=empirical.var_loss,
        expected_shortfall_loss=empirical.expected_shortfall_loss,
        quantile_method=config.quantile_method,
        sample_size=empirical.sample_size,
        tail_effective_weight=empirical.tail_effective_weight,
        historical_losses=tuple(losses_pub),
        probability_measure=None,
        baseline_greeks=None,
        metadata=metadata,
    )


def _enforce_parametric_strict_horizon_bounds(
    horizon: RiskHorizon,
    resolved_contexts: tuple[LegMarketContext, ...],
) -> None:
    """Enforce strict interior horizon `horizon < min(leg.time_to_expiration)` for Taylor VaR."""
    vol_divisor = (
        _CALENDAR_DAYS_PER_YEAR
        if horizon.day_count == HorizonDayCount.ACT_365
        else _TRADING_DAYS_PER_YEAR
    )
    cal_days = horizon.calendar_days if horizon.calendar_days is not None else horizon.value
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
                if horizon.value >= vol_divisor * l_ctx.time_to_expiration:
                    raise RiskConsistencyError(
                        f"Parametric VaR volatility horizon ({horizon.value}/{vol_divisor} yr) "
                        f"must be strictly less than leg {idx} time_to_expiration "
                        f"({l_ctx.time_to_expiration} yr)."
                    )
                if horizon.include_theta_carry and (
                    cal_days >= _CALENDAR_DAYS_PER_YEAR * l_ctx.time_to_expiration
                ):
                    raise RiskConsistencyError(
                        f"Parametric VaR calendar horizon ({cal_days}/365 yr) must be strictly "
                        f"less than leg {idx} time_to_expiration ({l_ctx.time_to_expiration} yr)."
                    )
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Parametric horizon expiration comparison overflows supported Decimal range."
        ) from exc


def _prepare_parametric_baseline(
    *,
    target: OptionPosition | Strategy,
    spot_price: Decimal | int | str,
    leg_contexts: LegMarketContext | Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    config: ParametricVarConfig,
    allow_stale_contexts: bool,
) -> tuple[Strategy, Decimal, tuple[LegMarketContext, ...], StrategyGreeksSummary, Decimal, int]:
    """Validate inputs, enforce strict horizon < min_T, compute Greeks & baseline value."""
    if not isinstance(config, ParametricVarConfig):
        raise RiskValidationError("config must be a ParametricVarConfig instance.")

    strategy, spot, resolved_contexts, _, work_prec = _prepare_strategy_contexts_for_var(
        target=target,
        spot_price=spot_price,
        leg_contexts=leg_contexts,
        allow_stale_contexts=allow_stale_contexts,
    )
    _enforce_parametric_strict_horizon_bounds(config.horizon, resolved_contexts)

    # Calculate StrategyGreeksSummary (enforces T > 0, vol > 0 across all legs)
    _, adapted_contexts = _coerce_target_strategy_and_contexts(target, leg_contexts)
    greeks_summary = calculate_strategy_greeks(
        strategy=strategy,
        spot_price=spot,
        leg_contexts=adapted_contexts,
        allow_stale_contexts=allow_stale_contexts,
    )

    extra_inputs: list[Decimal] = [
        config.confidence_level,
        config.underlying_volatility,
        config.underlying_drift,
        config.horizon.value,
        greeks_summary.net_delta,
        greeks_summary.net_gamma,
        greeks_summary.net_theta,
    ]
    if config.horizon.calendar_days is not None:
        extra_inputs.append(config.horizon.calendar_days)
    full_prec = max(work_prec, _invariant_precision(*extra_inputs))

    base_times = tuple(l_ctx.time_to_expiration for l_ctx in resolved_contexts)
    v0_w = _evaluate_strategy_mtm_value_working(
        strategy=strategy,
        spot=spot,
        resolved_contexts=resolved_contexts,
        times_work=base_times,
        settled_flags=(False,) * len(resolved_contexts),
        work_prec=full_prec,
    )
    return strategy, spot, resolved_contexts, greeks_summary, v0_w, full_prec


def calculate_parametric_delta_normal_var_es(
    target: OptionPosition | Strategy,
    *,
    spot_price: Decimal | int | str,
    leg_contexts: LegMarketContext | Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    config: ParametricVarConfig,
    allow_stale_contexts: bool = False,
) -> VarEsResult:
    """Calculate first-order Parametric Delta-Normal VaR and Expected Shortfall.

    Models `dS ~ N(S_0 * mu * h_vol, (S_0 * sigma * sqrt(h_vol))^2)` under `PHYSICAL`
    measure using Stage 8.2 `StrategyGreeksSummary`. Rejects `horizon >= min_leg_T` with
    `RiskConsistencyError` and emits `ZERO_DELTA_GAMMA_WARNING` when `net_delta == 0`.
    """
    strategy, spot, _, greeks_summary, v0_w, full_prec = _prepare_parametric_baseline(
        target=target,
        spot_price=spot_price,
        leg_contexts=leg_contexts,
        config=config,
        allow_stale_contexts=allow_stale_contexts,
    )

    h_vol_w_ctx = Context(
        prec=max(55, full_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )

    try:
        with localcontext(h_vol_w_ctx):
            vol_divisor = (
                _CALENDAR_DAYS_PER_YEAR
                if config.horizon.day_count == HorizonDayCount.ACT_365
                else _TRADING_DAYS_PER_YEAR
            )
            h_vol_w = config.horizon.value / vol_divisor
            if config.horizon.include_theta_carry:
                cal_days = (
                    config.horizon.calendar_days
                    if config.horizon.calendar_days is not None
                    else config.horizon.value
                )
                h_cal_w = cal_days / _CALENDAR_DAYS_PER_YEAR
            else:
                h_cal_w = Decimal("0")

            m_s = spot * config.underlying_drift * h_vol_w
            s_s = spot * config.underlying_volatility * h_vol_w.sqrt()

            delta_net = greeks_summary.net_delta
            theta_net = greeks_summary.net_theta
            q0 = -(delta_net * m_s + theta_net * h_cal_w)
            sigma_l = delta_net.copy_abs() * s_s

            if sigma_l == Decimal("0"):
                var_w = q0
                es_w = q0
            else:
                alpha = config.confidence_level
                z_alpha = _inv_norm_cdf_working(alpha)
                phi_z = _norm_pdf_working(z_alpha)
                var_w = q0 + sigma_l * z_alpha
                es_w = q0 + sigma_l * (phi_z / (_ONE - alpha))
    except RiskCalculationError:
        raise
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Parametric Delta-Normal VaR/ES overflows supported numerical range."
        ) from exc

    flags = list(greeks_summary.estimation_flags)
    warnings: list[CalculationWarning] = []
    if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags:
        warnings.append(
            CalculationWarning(
                warning_code="STALE_MARKET_CONTEXT_ALLOWED",
                message="Parametric Delta-Normal VaR evaluated with STALE market context(s).",
            )
        )
    if config.underlying_drift == Decimal("0"):
        flags.append(RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO)
    if greeks_summary.net_delta == Decimal("0"):
        flags.append(RiskEstimationFlag.ZERO_DELTA_GAMMA_WARNING)
        warnings.append(
            CalculationWarning(
                warning_code="ZERO_DELTA_SENSITIVITY",
                message=(
                    "Net portfolio Delta is zero; Delta-Normal VaR/ES collapses to deterministic "
                    "drift/theta carry and omits Gamma convexity risk."
                ),
            )
        )

    calc_at = config.calculated_at if config.calculated_at is not None else datetime.now(UTC)
    status = CalculationStatus.WARNING if warnings else CalculationStatus.SUCCESS
    data_quality = (
        DataQualityStatus.STALE
        if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags
        else DataQualityStatus.VALID
    )

    metadata = RiskResultMetadata(
        result_id=f"dn-var-{strategy.strategy_id}",
        currency=strategy.legs[0].contract.currency,
        status=status,
        data_quality=data_quality,
        calculation=RiskCalculationMetadata(
            methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            confidence_level=config.confidence_level,
            horizon=config.horizon,
            quantile_method=None,
            sample_size=None,
            seed=None,
            calculated_at=calc_at,
            assumptions=_DELTA_NORMAL_ASSUMPTIONS,
            estimation_flags=tuple(flags),
        ),
        warnings=tuple(warnings),
    )

    return VarEsResult(
        methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
        currency=strategy.legs[0].contract.currency,
        confidence_level=config.confidence_level,
        horizon=config.horizon,
        horizon_years_vol=config.horizon.volatility_years,
        horizon_years_calendar=config.horizon.calendar_years,
        spot_price=spot,
        baseline_theoretical_value=_normalize_risk_zero(_round_public_28(v0_w)),
        var_loss=_normalize_risk_zero(_round_public_28(var_w)),
        expected_shortfall_loss=_normalize_risk_zero(_round_public_28(es_w)),
        quantile_method=None,
        sample_size=None,
        tail_effective_weight=None,
        historical_losses=None,
        probability_measure=ProbabilityMeasure.PHYSICAL,
        baseline_greeks=greeks_summary,
        metadata=metadata,
    )


def _solve_quadratic_gaussian_var_es(
    *,
    q0: Decimal,
    q1: Decimal,
    q2: Decimal,
    alpha: Decimal,
) -> tuple[Decimal, Decimal, tuple[Decimal, ...], Decimal | None]:
    """Solve exact 1D quadratic L(Z) = q0 + q1*Z + q2*Z^2 for (VaR, ES, tail_zs, z_star)."""
    one_minus_alpha = _ONE - alpha

    # Case 0: zero Gamma -> exact linear Gaussian distribution
    if q2 == Decimal("0"):
        if q1 == Decimal("0"):
            return q0, q0, (Decimal("0"),), None
        z_alpha = _inv_norm_cdf_working(alpha)
        phi_z = _norm_pdf_working(z_alpha)
        var_w = q0 + q1.copy_abs() * z_alpha
        es_w = q0 + q1.copy_abs() * (phi_z / one_minus_alpha)
        z_root = z_alpha if q1 > Decimal("0") else -z_alpha
        return var_w, es_w, (z_root,), None

    z_star = -q1 / (_TWO * q2)
    z_alpha = _inv_norm_cdf_working(alpha)

    # Near-linear limit |Z*| > 50 when standard normal quantile is strictly interior vs 2*Z*
    # Preserves q2 * z^2 curvature without silent fallback to Delta-Normal!
    if z_star.copy_abs() > _Z_VERTEX_LINEAR_LIMIT and z_alpha.copy_abs() < (
        z_star.copy_abs() / _TWO
    ):
        if q1 > Decimal("0"):
            z1 = z_alpha
            phi_z1 = _norm_pdf_working(z1)
            e_z = phi_z1 / one_minus_alpha
            e_z2 = _ONE + z1 * e_z
            var_w = q0 + q1 * z1 + q2 * z1 * z1
            es_w = q0 + q1 * e_z + q2 * e_z2
            return var_w, es_w, (z1,), z_star
        if q1 < Decimal("0"):
            z1 = -z_alpha
            phi_z1 = _norm_pdf_working(z1)
            e_z = -phi_z1 / one_minus_alpha
            e_z2 = _ONE - z1 * (phi_z1 / one_minus_alpha)
            var_w = q0 + q1 * z1 + q2 * z1 * z1
            es_w = q0 + q1 * e_z + q2 * e_z2
            return var_w, es_w, (z1,), z_star

    # Exact vertex representation: L(Z) = l_vertex + q2 * (Z - z_star)^2
    l_vertex = q0 - (q1 * q1) / (Decimal("4") * q2)

    if q2 > Decimal("0"):
        # Short-gamma convex parabola: P(|Z - z_star| <= r) = alpha
        r_lo = _inv_norm_cdf_working((_ONE + alpha) / _TWO)
        r_hi = z_star.copy_abs() + r_lo
        target_p_out = one_minus_alpha
        p_ref = min(alpha, one_minus_alpha)

        if z_star == Decimal("0"):
            r_star = r_lo
            p_in, p_out = _cdf_interval_probs_working(-r_star, r_star)
        else:
            r = _HALF * (r_lo + r_hi)
            # Ensure initial bracket validity before Newton/bisection
            _, p_out_lo = _cdf_interval_probs_working(z_star - r_lo, z_star + r_lo)
            _, p_out_hi = _cdf_interval_probs_working(z_star - r_hi, z_star + r_hi)
            if p_out_lo < target_p_out - p_ref * Decimal("1e-26"):
                raise RiskCalculationError(
                    "Invalid Case B lower radial bracket for Delta-Gamma VaR solver."
                )
            if p_out_hi > target_p_out + p_ref * Decimal("1e-26"):
                raise RiskCalculationError(
                    "Invalid Case B upper radial bracket for Delta-Gamma VaR solver."
                )

            converged = False
            for _ in range(_SOLVER_MAX_ITERS):
                z_m = z_star - r
                z_p = z_star + r
                p_in, p_out = _cdf_interval_probs_working(z_m, z_p)
                err_out = p_out - target_p_out  # strictly decreasing in r

                if err_out > Decimal("0") and r > r_lo:
                    r_lo = r
                elif err_out < Decimal("0") and r < r_hi:
                    r_hi = r
                elif err_out == Decimal("0"):
                    converged = True
                    break

                if err_out.copy_abs() <= p_ref * _SOLVER_PTOL_FACTOR and (
                    r_hi - r_lo
                ) <= _SOLVER_XTOL * max(_ONE, r):
                    converged = True
                    break

                deriv = _norm_pdf_working(z_p) + _norm_pdf_working(z_m)
                if deriv > Decimal("0"):
                    step = err_out / deriv
                    cand = r + step
                else:
                    step = Decimal("0")
                    cand = _HALF * (r_lo + r_hi)

                if cand <= r_lo or cand >= r_hi:
                    r = _HALF * (r_lo + r_hi)
                else:
                    r = cand
                    if (
                        step.copy_abs() <= _SOLVER_XTOL * max(_ONE, r)
                        and err_out.copy_abs() <= p_ref * _SOLVER_PTOL_FACTOR
                    ):
                        converged = True
                        break

            r_star = r
            z_m = z_star - r_star
            z_p = z_star + r_star
            p_in, p_out = _cdf_interval_probs_working(z_m, z_p)
            if not converged and (p_out - target_p_out).copy_abs() > p_ref * Decimal("1e-24"):
                raise RiskCalculationError(
                    "Delta-Gamma Case B radial solver failed convergence verification."
                )

        if p_out <= Decimal("0"):
            raise RiskCalculationError("Delta-Gamma Case B disconnected tail probability <= 0.")

        z_m = z_star - r_star
        z_p = z_star + r_star
        phi_m = _norm_pdf_working(z_m)
        phi_p = _norm_pdf_working(z_p)
        var_w = l_vertex + q2 * r_star * r_star
        es_w = ((q0 + q2) * p_out + q1 * (phi_p - phi_m) + q2 * (z_p * phi_p - z_m * phi_m)) / p_out
        return var_w, es_w, (z_m, z_p), z_star

    # Case C: q2 < 0 (long-gamma concave parabola): P(|Z - z_star| < r) = 1 - alpha
    target_p_in = one_minus_alpha
    r_lo = _inv_norm_cdf_working(_ONE - alpha / _TWO)
    r_hi = z_star.copy_abs() + r_lo
    p_ref = min(alpha, one_minus_alpha)

    if z_star == Decimal("0"):
        r_star = r_lo
        p_in, p_out = _cdf_interval_probs_working(-r_star, r_star)
    else:
        r = _HALF * (r_lo + r_hi)
        p_in_lo, _ = _cdf_interval_probs_working(z_star - r_lo, z_star + r_lo)
        p_in_hi, _ = _cdf_interval_probs_working(z_star - r_hi, z_star + r_hi)
        if p_in_lo > target_p_in + p_ref * Decimal("1e-26"):
            raise RiskCalculationError(
                "Invalid Case C lower radial bracket for Delta-Gamma VaR solver."
            )
        if p_in_hi < target_p_in - p_ref * Decimal("1e-26"):
            raise RiskCalculationError(
                "Invalid Case C upper radial bracket for Delta-Gamma VaR solver."
            )

        converged = False
        for _ in range(_SOLVER_MAX_ITERS):
            z_m = z_star - r
            z_p = z_star + r
            p_in, _ = _cdf_interval_probs_working(z_m, z_p)
            err_in = p_in - target_p_in  # strictly increasing in r

            if err_in < Decimal("0") and r > r_lo:
                r_lo = r
            elif err_in > Decimal("0") and r < r_hi:
                r_hi = r
            elif err_in == Decimal("0"):
                converged = True
                break

            if err_in.copy_abs() <= p_ref * _SOLVER_PTOL_FACTOR and (
                r_hi - r_lo
            ) <= _SOLVER_XTOL * max(_ONE, r):
                converged = True
                break

            deriv = _norm_pdf_working(z_p) + _norm_pdf_working(z_m)
            if deriv > Decimal("0"):
                step = -err_in / deriv
                cand = r + step
            else:
                step = Decimal("0")
                cand = _HALF * (r_lo + r_hi)

            if cand <= r_lo or cand >= r_hi:
                r = _HALF * (r_lo + r_hi)
            else:
                r = cand
                if (
                    step.copy_abs() <= _SOLVER_XTOL * max(_ONE, r)
                    and err_in.copy_abs() <= p_ref * _SOLVER_PTOL_FACTOR
                ):
                    converged = True
                    break

        r_star = r
        z_m = z_star - r_star
        z_p = z_star + r_star
        p_in, _ = _cdf_interval_probs_working(z_m, z_p)
        if not converged and (p_in - target_p_in).copy_abs() > p_ref * Decimal("1e-24"):
            raise RiskCalculationError(
                "Delta-Gamma Case C radial solver failed convergence verification."
            )

    if p_in <= Decimal("0"):
        raise RiskCalculationError("Delta-Gamma Case C bounded tail probability <= 0.")

    z_m = z_star - r_star
    z_p = z_star + r_star
    phi_m = _norm_pdf_working(z_m)
    phi_p = _norm_pdf_working(z_p)
    var_w = l_vertex + q2 * r_star * r_star
    es_w = ((q0 + q2) * p_in + q1 * (phi_m - phi_p) + q2 * (z_m * phi_m - z_p * phi_p)) / p_in
    return var_w, es_w, (z_m, z_p), z_star


def calculate_parametric_delta_gamma_var_es(
    target: OptionPosition | Strategy,
    *,
    spot_price: Decimal | int | str,
    leg_contexts: LegMarketContext | Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    config: ParametricVarConfig,
    allow_stale_contexts: bool = False,
) -> VarEsResult:
    """Calculate exact 1D quadratic Delta-Gamma VaR and Expected Shortfall.

    Models `L(Z) = q_0 + q_1 * Z + q_2 * Z^2` directly from `StrategyGreeksSummary`
    under `Z ~ N(0, 1)` without Gaussian moment matching or silent fallback to
    Delta-Normal. Rejects `horizon >= min_leg_T` with `RiskConsistencyError`.
    """
    strategy, spot, _, greeks_summary, v0_w, full_prec = _prepare_parametric_baseline(
        target=target,
        spot_price=spot_price,
        leg_contexts=leg_contexts,
        config=config,
        allow_stale_contexts=allow_stale_contexts,
    )

    work_ctx = Context(
        prec=max(60, full_prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )

    try:
        with localcontext(work_ctx):
            vol_divisor = (
                _CALENDAR_DAYS_PER_YEAR
                if config.horizon.day_count == HorizonDayCount.ACT_365
                else _TRADING_DAYS_PER_YEAR
            )
            h_vol_w = config.horizon.value / vol_divisor
            if config.horizon.include_theta_carry:
                cal_days = (
                    config.horizon.calendar_days
                    if config.horizon.calendar_days is not None
                    else config.horizon.value
                )
                h_cal_w = cal_days / _CALENDAR_DAYS_PER_YEAR
            else:
                h_cal_w = Decimal("0")

            m_s = spot * config.underlying_drift * h_vol_w
            s_s = spot * config.underlying_volatility * h_vol_w.sqrt()

            delta_net = greeks_summary.net_delta
            gamma_net = greeks_summary.net_gamma
            theta_net = greeks_summary.net_theta

            q0 = -(theta_net * h_cal_w + delta_net * m_s + _HALF * gamma_net * m_s * m_s)
            q1 = -(delta_net + gamma_net * m_s) * s_s
            q2 = -_HALF * gamma_net * s_s * s_s

            var_w, es_w, tail_zs, z_star = _solve_quadratic_gaussian_var_es(
                q0=q0,
                q1=q1,
                q2=q2,
                alpha=config.confidence_level,
            )

            non_positive_spot = any((spot + m_s + s_s * z_val) <= Decimal("0") for z_val in tail_zs)
            near_vertex = (
                q2 != Decimal("0")
                and z_star is not None
                and z_star.copy_abs() < _PARABOLA_LOCAL_VERTEX_LIMIT
            )
    except RiskCalculationError:
        raise
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Parametric Delta-Gamma VaR/ES overflows supported numerical range."
        ) from exc

    flags = list(greeks_summary.estimation_flags)
    warnings: list[CalculationWarning] = []
    if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags:
        warnings.append(
            CalculationWarning(
                warning_code="STALE_MARKET_CONTEXT_ALLOWED",
                message="Parametric Delta-Gamma VaR evaluated with STALE market context(s).",
            )
        )
    if config.underlying_drift == Decimal("0"):
        flags.append(RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO)
    if greeks_summary.net_delta == Decimal("0") and greeks_summary.net_gamma == Decimal("0"):
        flags.append(RiskEstimationFlag.ZERO_DELTA_GAMMA_WARNING)
        warnings.append(
            CalculationWarning(
                warning_code="ZERO_DELTA_GAMMA_SENSITIVITY",
                message=(
                    "Both net portfolio Delta and Gamma are zero; Delta-Gamma VaR/ES reduces "
                    "to deterministic theta carry."
                ),
            )
        )
    if near_vertex or non_positive_spot:
        flags.append(RiskEstimationFlag.PARABOLA_EXTRAPOLATION_WARNING)
        warnings.append(
            CalculationWarning(
                warning_code="PARABOLA_EXTRAPOLATION_BEYOND_LOCAL_REGION",
                message=(
                    "Quadratic Delta-Gamma approximation reaches turn-around vertex or "
                    "non-positive implied spot across tail quantiles; consider full revaluation."
                ),
            )
        )

    calc_at = config.calculated_at if config.calculated_at is not None else datetime.now(UTC)
    status = CalculationStatus.WARNING if warnings else CalculationStatus.SUCCESS
    data_quality = (
        DataQualityStatus.STALE
        if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags
        else DataQualityStatus.VALID
    )

    metadata = RiskResultMetadata(
        result_id=f"dg-var-{strategy.strategy_id}",
        currency=strategy.legs[0].contract.currency,
        status=status,
        data_quality=data_quality,
        calculation=RiskCalculationMetadata(
            methodology=RiskMethodology.PARAMETRIC_DELTA_GAMMA,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            confidence_level=config.confidence_level,
            horizon=config.horizon,
            quantile_method=None,
            sample_size=None,
            seed=None,
            calculated_at=calc_at,
            assumptions=_DELTA_GAMMA_ASSUMPTIONS,
            estimation_flags=tuple(flags),
        ),
        warnings=tuple(warnings),
    )

    return VarEsResult(
        methodology=RiskMethodology.PARAMETRIC_DELTA_GAMMA,
        currency=strategy.legs[0].contract.currency,
        confidence_level=config.confidence_level,
        horizon=config.horizon,
        horizon_years_vol=config.horizon.volatility_years,
        horizon_years_calendar=config.horizon.calendar_years,
        spot_price=spot,
        baseline_theoretical_value=_normalize_risk_zero(_round_public_28(v0_w)),
        var_loss=_normalize_risk_zero(_round_public_28(var_w)),
        expected_shortfall_loss=_normalize_risk_zero(_round_public_28(es_w)),
        quantile_method=None,
        sample_size=None,
        tail_effective_weight=None,
        historical_losses=None,
        probability_measure=ProbabilityMeasure.PHYSICAL,
        baseline_greeks=greeks_summary,
        metadata=metadata,
    )

"""Pure-Decimal Strategy Greeks, VaR / ES & Monte Carlo Engine (Stages 8.2, 8.4 & 8.5).

Reuses Phase 2 expiry payoff, Phase 4 BSM pricing, Phase 5 analytical BSM Greeks
(`core.greeks`), and Phase 6 pure-Decimal logarithm primitives inside isolated Decimal
contexts without mutating global Decimal state, calling `random.random()`, or using
binary floating-point arithmetic.
"""

from __future__ import annotations

import random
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
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions, CalculationWarning
from core.models.risk import (
    MAX_HISTORICAL_LOSS_OBSERVATIONS,
    MAX_MC_COMPUTE_OPS,
    MAX_MC_CONFIDENCE_LEVELS,
    MAX_MC_EXPIRY_PATHS,
    MAX_MC_HORIZON_PATHS,
    MAX_STRATEGY_RISK_LEGS,
    EmpiricalVarEsResult,
    HistoricalPriceSeriesInput,
    HistoricalReturnSeriesInput,
    HistoricalVarConfig,
    LegGreeksContribution,
    LegMarketContext,
    MonteCarloConfig,
    MonteCarloRiskResult,
    MonteCarloValuationResult,
    ParametricVarConfig,
    RiskCalculationMetadata,
    RiskHorizon,
    RiskResultMetadata,
    StrategyGreeksSummary,
    VarEsResult,
    _enforce_risk_significand_limit,
    _normalize_risk_zero,
    _validate_confidence_decimal,
    _validate_non_negative_risk_decimal,
    _validate_positive_risk_decimal,
    _validate_strict_bool,
    _validate_strict_risk_decimal,
)
from core.models.strategy import Strategy, StrategyLeg
from core.payoff import (
    calculate_contract_expiry_payoff,
    calculate_intrinsic_value_per_unit,
    validate_european_contract,
)
from core.pricing import _norm_cdf_working, _normal_constants_55, calculate_bsm_contract_price
from core.volatility import _ln_ratio_working

__all__ = [
    "calculate_historical_var_es",
    "calculate_monte_carlo_price",
    "calculate_monte_carlo_var_es",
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


_AS241_SPLIT_CENT = Decimal("0.075")
_AS241_TAIL_CUTOFF = Decimal("1e-25")
_AS241_CENT_R0 = Decimal("0.180625")
_AS241_TAIL1_OFFSET = Decimal("1.6")
_AS241_TAIL_SPLIT_R = Decimal("5")

_AS241_CENT_NUM: tuple[Decimal, ...] = (
    Decimal("2509.0809287301226727"),
    Decimal("33430.575583588128105"),
    Decimal("67265.770927008700853"),
    Decimal("45921.953931549871457"),
    Decimal("13731.693765509461125"),
    Decimal("1971.5909503065514427"),
    Decimal("133.14166789178437745"),
    Decimal("3.3871328727963666080"),
)
_AS241_CENT_DEN: tuple[Decimal, ...] = (
    Decimal("5226.4952788528545610"),
    Decimal("28729.085735721942674"),
    Decimal("39307.895800092710610"),
    Decimal("21213.794301586595867"),
    Decimal("5394.1960214247511077"),
    Decimal("687.18700749205790830"),
    Decimal("42.313330701600911252"),
    Decimal("1"),
)
_AS241_TAIL1_NUM: tuple[Decimal, ...] = (
    Decimal("7.74545014278341407640e-4"),
    Decimal("0.0227238449892691845833"),
    Decimal("0.241780725177450611770"),
    Decimal("1.27045825245236838258"),
    Decimal("3.64784832476320460504"),
    Decimal("5.76949722146069140550"),
    Decimal("4.63033784615654529590"),
    Decimal("1.42343711074968357734"),
)
_AS241_TAIL1_DEN: tuple[Decimal, ...] = (
    Decimal("1.05075007164441684324e-9"),
    Decimal("5.47593808499534494600e-4"),
    Decimal("0.0151986665636164571966"),
    Decimal("0.163103878926890567154"),
    Decimal("0.885792079430363042862"),
    Decimal("2.49000018083987879660"),
    Decimal("3.14998253437959224148"),
    Decimal("1"),
)
_AS241_TAIL2_NUM: tuple[Decimal, ...] = (
    Decimal("2.01033439929228813265e-7"),
    Decimal("2.71155556874348757815e-5"),
    Decimal("1.24266094738807843860e-3"),
    Decimal("0.0265321895265761230930"),
    Decimal("0.296560571828504891230"),
    Decimal("1.78482653991729133582"),
    Decimal("5.46378491116411436990"),
    Decimal("6.65790464350110377720"),
)
_AS241_TAIL2_DEN: tuple[Decimal, ...] = (
    Decimal("2.04426310338993978564e-15"),
    Decimal("1.42151175831644588870e-7"),
    Decimal("1.84631831751005468180e-5"),
    Decimal("7.86869131144416889100e-4"),
    Decimal("0.0148753612908506148525"),
    Decimal("0.136929880922735805310"),
    Decimal("0.599832206555887937690"),
    Decimal("1"),
)
_FAST_ICDF_STEP_TOL = Decimal("1e-5")
_FAST_ICDF_PTOL = Decimal("1e-42")
_TWO_POW_65 = Decimal(1 << 65)
_MC_Z_975_PROB = Decimal("0.975")


def _horner_eval(coeffs: tuple[Decimal, ...], x: Decimal) -> Decimal:
    acc = coeffs[0]
    for coeff in coeffs[1:]:
        acc = acc * x + coeff
    return acc


def _as241_seed_lower_tail(q: Decimal, sqrt_2_pi_val: Decimal) -> Decimal:
    """Compute pure-Decimal initial approximation z0 > 0 for Phi(-z0) ~= q on q in (0, 0.5)."""
    if q < _AS241_SPLIT_CENT:
        neg_ln_q = _ln_ratio_working(_ONE, q, 55)
        two_neg_ln_q = _TWO * neg_ln_q
        if two_neg_ln_q <= Decimal("0"):
            raise RiskCalculationError("Invalid tail probability logarithm in inverse normal.")
        t = two_neg_ln_q.sqrt()
        if q >= _AS241_TAIL_CUTOFF:
            r = neg_ln_q.sqrt()
            if r <= _AS241_TAIL_SPLIT_R:
                s = r - _AS241_TAIL1_OFFSET
                return _horner_eval(_AS241_TAIL1_NUM, s) / _horner_eval(_AS241_TAIL1_DEN, s)
            s = r - _AS241_TAIL_SPLIT_R
            return _horner_eval(_AS241_TAIL2_NUM, s) / _horner_eval(_AS241_TAIL2_DEN, s)
        ln_term = _ln_ratio_working(sqrt_2_pi_val * t, _ONE, 55)
        z_seed = t - ln_term / t
        return z_seed if z_seed > _ONE else _ONE

    d = _HALF - q
    r = _AS241_CENT_R0 - d * d
    return d * _horner_eval(_AS241_CENT_NUM, r) / _horner_eval(_AS241_CENT_DEN, r)


def _inv_norm_cdf_working(prob: Decimal) -> Decimal:
    """Compute Phi^{-1}(prob) in pure 58-digit Decimal using Halley + bisection safeguard."""
    if prob <= Decimal("0") or prob >= _ONE:
        raise RiskCalculationError("Inverse normal CDF requires 0 < probability < 1.")
    if prob == _HALF:
        return Decimal("0")

    with localcontext(_math_work_context(58)):
        sign = _ONE if prob > _HALF else -_ONE
        q = _ONE - prob if prob > _HALF else prob

        sqrt2, sqrt_pi = _normal_constants_55()
        sqrt_2_pi = sqrt2 * sqrt_pi
        z0 = _as241_seed_lower_tail(q, sqrt_2_pi)
        if z0 <= Decimal("0"):
            z0 = Decimal("0.01")

        # Fast-path cubic Halley refinement: 2 CDF evaluations suffice for ~48 digits from AS 241
        z_fast = z0
        for _ in range(2):
            err_fast = _norm_cdf_working(-z_fast) - q
            if err_fast.copy_abs() <= q * _FAST_ICDF_PTOL:
                return sign * z_fast
            exp_fast = (-(z_fast * z_fast) / _TWO).exp()
            if exp_fast <= Decimal("0"):
                break
            pdf_fast = exp_fast / sqrt_2_pi
            u_fast = err_fast / pdf_fast
            if u_fast.copy_abs() > _FAST_ICDF_STEP_TOL * max(_ONE, z_fast):
                break
            denom_fast = _ONE - _HALF * z_fast * u_fast
            if denom_fast <= Decimal("0.1"):
                break
            z_fast = z_fast + u_fast / denom_fast
            if z_fast <= Decimal("0"):
                break

        if (
            z_fast > Decimal("0")
            and (_norm_cdf_working(-z_fast) - q).copy_abs() <= q * _FAST_ICDF_PTOL
        ):
            return sign * z_fast

        # Fallback: strictly bracketed Halley + bisection for extreme tails (e.g. q < 1e-25)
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


_FAST_ICDF_TAIL_CUTOFF = Decimal("1e-5")


def _inv_norm_cdf_mc(prob: Decimal) -> Decimal:
    """Fast >=36-digit Decimal inverse normal CDF for bulk Monte Carlo draws with full fallback."""
    if prob <= Decimal("0") or prob >= _ONE:
        raise RiskCalculationError("Inverse normal CDF requires 0 < probability < 1.")
    if prob == _HALF:
        return Decimal("0")

    with localcontext(_math_work_context(38)):
        sign = _ONE if prob > _HALF else -_ONE
        q = _ONE - prob if prob > _HALF else prob
        if q >= _FAST_ICDF_TAIL_CUTOFF:
            sqrt2, sqrt_pi = _normal_constants_55()
            sqrt_2_pi = sqrt2 * sqrt_pi
            z0 = _as241_seed_lower_tail(q, sqrt_2_pi)
            if z0 > Decimal("0"):
                err = _norm_cdf_working(-z0) - q
                exp_val = (-(z0 * z0) / _TWO).exp()
                if exp_val > Decimal("0"):
                    u_n = err / (exp_val / sqrt_2_pi)
                    denom = _ONE - _HALF * z0 * u_n
                    if denom > Decimal("0.1") and u_n.copy_abs() <= _FAST_ICDF_STEP_TOL * max(
                        _ONE, z0
                    ):
                        z_refined = z0 + u_n / denom
                        if z_refined > Decimal("0"):
                            return sign * z_refined
    return _inv_norm_cdf_working(prob)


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


def _compute_empirical_var_es_from_sorted(
    *,
    sorted_losses: list[Decimal],
    alpha: Decimal,
    method: EmpiricalQuantileMethod,
) -> EmpiricalVarEsResult:
    """Evaluate empirical VaR/ES from already sorted ascending clean Decimals."""
    n = len(sorted_losses)
    exact_ctx = Context(
        prec=_EXACT_COMPARE_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )

    try:
        with localcontext(exact_ctx):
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


def _compute_empirical_var_es_core(
    *,
    cleaned_losses: list[Decimal],
    alpha: Decimal,
    method: EmpiricalQuantileMethod,
) -> EmpiricalVarEsResult:
    """Sort cleaned internal/external losses inside an isolated context and evaluate VaR/ES."""
    exact_ctx = Context(
        prec=_EXACT_COMPARE_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    with localcontext(exact_ctx):
        sorted_losses = sorted(cleaned_losses)
    return _compute_empirical_var_es_from_sorted(
        sorted_losses=sorted_losses,
        alpha=alpha,
        method=method,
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


# ---------------------------------------------------------------------------
# Stage 8.5: Pure-Decimal Monte Carlo Simulation Engine
# ---------------------------------------------------------------------------

_MC_VALUATION_ASSUMPTIONS = CalculationAssumptions(
    model_name="MONTE_CARLO_RISK_NEUTRAL_GBM",
    day_count_convention="CONTINUOUS_TIME_YEARS",
    compounding_convention="CONTINUOUS",
    volatility_convention="DECIMAL_ANNUALIZED",
    notes=(
        "Risk-neutral GBM simulation uses random.Random(seed).getrandbits(64) mapped "
        "onto the open dyadic grid (2*b + 1) / 2^65 in (0, 1); never calls random.random() "
        "or binary float.",
        "Antithetic pairs share one pure-Decimal Wichura AS 241 + Halley inverse-normal evaluation "
        "and compute standard error across independent pair averages.",
    ),
)

_MC_RISK_ASSUMPTIONS = CalculationAssumptions(
    model_name="MONTE_CARLO_PHYSICAL_GBM_FULL_REVALUATION",
    day_count_convention="ACT/365_AND_TRADING_252",
    compounding_convention="CONTINUOUS",
    volatility_convention="DECIMAL_ANNUALIZED",
    notes=(
        "Loss convention: L = V_0 - V_h = -PnL_MTM (entry premiums & fees excluded).",
        "Multi-expiry calendar/diagonal strategies step chronologically through sorted unique "
        "expirations T_i <= h_cal, settle matured legs via Phase 2 expiry payoff, compound "
        "cash flows from T_i to h_cal via exp(r_i * (h_cal - T_i)), and revalue active legs "
        "via Phase 4 BSM at horizon h_cal without funding charge on V_0.",
        "VaR and Expected Shortfall reuse Stage 8.4 empirical estimators over all simulated path "
        "losses, while standard_error_mean accounts for independent antithetic pair correlation.",
    ),
)


def _exp_working(exponent: Decimal, prec: int = 58) -> Decimal:
    """Evaluate pure-Decimal exp(x) inside an isolated context with explicit range guards."""
    try:
        with localcontext(_math_work_context(prec)):
            result = exponent.exp()
    except (Overflow, InvalidOperation) as exc:
        raise RiskCalculationError(
            "Monte Carlo exponential factor overflows supported Decimal range."
        ) from exc
    if result <= Decimal("0"):
        raise RiskCalculationError(
            "Monte Carlo exponential factor underflowed to non-positive range."
        )
    return result


def _generate_dyadic_uniforms(seed: int, count: int) -> tuple[Decimal, ...]:
    """Generate count deterministic Decimal variates strictly in (0, 1) without float."""
    if count < 0:
        raise RiskValidationError("Uniform sample count must be non-negative.")
    if count == 0:
        return ()
    rng = random.Random(seed)
    with localcontext(_math_work_context(58)):
        return tuple((Decimal((rng.getrandbits(64) << 1) + 1)) / _TWO_POW_65 for _ in range(count))


def _scaled_two_pass_mean_std_se(values: Sequence[Decimal]) -> tuple[Decimal, Decimal, Decimal]:
    """Compute (mean, sample_std_dev, standard_error) via scaled two-pass centered variance."""
    m = len(values)
    if m == 0:
        raise RiskCalculationError("Cannot compute moments of empty sample sequence.")
    work_prec = max(
        58,
        min(2_050, max(len(val.as_tuple().digits) for val in values) + 50),
    )
    with localcontext(_math_work_context(work_prec)):
        m_dec = Decimal(m)
        mean_val = sum(values, Decimal("0")) / m_dec
        if m == 1:
            return mean_val, Decimal("0"), Decimal("0")

        scale = Decimal("0")
        for val in values:
            diff_abs = (val - mean_val).copy_abs()
            if diff_abs > scale:
                scale = diff_abs
        if scale == Decimal("0"):
            return mean_val, Decimal("0"), Decimal("0")

        sum_sq = Decimal("0")
        for val in values:
            normalized = (val - mean_val) / scale
            sum_sq = sum_sq + normalized * normalized

        sample_var = (scale * scale) * (sum_sq / Decimal(m - 1))
        sample_std = sample_var.sqrt() if sample_var > Decimal("0") else Decimal("0")
        se_val = (sample_var / m_dec).sqrt() if sample_var > Decimal("0") else Decimal("0")
        return mean_val, sample_std, se_val


def calculate_monte_carlo_price(
    contract: OptionContract,
    *,
    spot_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
    config: MonteCarloConfig,
) -> MonteCarloValuationResult:
    """Compute diagnostic risk-neutral Monte Carlo option price and analytical BSM comparison.

    Uses `ProbabilityMeasure.RISK_NEUTRAL` with effective drift `risk_free_rate`. Strictly
    prohibits interpreting physical drift as risk-neutral drift, reuses `getrandbits(64)` dyadic
    grid + pure-Decimal AS 241 / Halley ICDF, and computes pair-aware scaled two-pass SE.
    """
    validate_european_contract(contract)
    spot = _validate_positive_risk_decimal(spot_price, "spot_price")
    t_exp = _normalize_risk_zero(
        _validate_non_negative_risk_decimal(time_to_expiration, "time_to_expiration")
    )
    rate = _normalize_risk_zero(_validate_strict_risk_decimal(risk_free_rate, "risk_free_rate"))
    vol = _normalize_risk_zero(_validate_non_negative_risk_decimal(volatility, "volatility"))

    if not isinstance(config, MonteCarloConfig):
        raise RiskValidationError("config must be a MonteCarloConfig instance.")
    if config.probability_measure != ProbabilityMeasure.RISK_NEUTRAL:
        raise RiskConsistencyError(
            "calculate_monte_carlo_price requires probability_measure=RISK_NEUTRAL; "
            "physical drift cannot price risk-neutral claims."
        )
    if config.annualized_drift is not None and config.annualized_drift != rate:
        raise RiskConsistencyError(
            f"RISK_NEUTRAL config.annualized_drift ({config.annualized_drift}) conflicts with "
            f"risk_free_rate ({rate})."
        )
    if config.underlying_volatility is not None and config.underlying_volatility != vol:
        raise RiskConsistencyError(
            f"config.underlying_volatility ({config.underlying_volatility}) conflicts with "
            f"volatility ({vol})."
        )
    if config.horizon is not None:
        raise RiskConsistencyError(
            "calculate_monte_carlo_price uses explicit time_to_expiration and cannot accept "
            "a RiskHorizon in config."
        )
    if config.num_paths > MAX_MC_EXPIRY_PATHS:
        raise RiskResourceLimitError(
            f"num_paths ({config.num_paths}) exceeds expiry simulation limit "
            f"({MAX_MC_EXPIRY_PATHS})."
        )

    flags: list[RiskEstimationFlag] = []
    if t_exp == Decimal("0"):
        flags.append(RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)
        bsm_bench = calculate_intrinsic_value_per_unit(
            option_type=contract.option_type,
            strike_price=contract.strike_price,
            expiry_price=spot,
        )
    else:
        bsm_bench = calculate_bsm_contract_price(
            contract=contract,
            spot_price=spot,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
            volatility=vol,
        ).theoretical_price

    n_paths = config.num_paths
    n_units = n_paths // 2 if config.antithetic else n_paths

    work_prec = max(58, _invariant_precision(spot, contract.strike_price, t_exp, rate, vol))
    try:
        with localcontext(_math_work_context(work_prec)):
            if t_exp == Decimal("0") or vol == Decimal("0"):
                df = _ONE if t_exp == Decimal("0") else _exp_working(-(rate * t_exp), work_prec)
                s_det = spot * (
                    _ONE if t_exp == Decimal("0") else _exp_working(rate * t_exp, work_prec)
                )
                payoff_det = df * calculate_intrinsic_value_per_unit(
                    option_type=contract.option_type,
                    strike_price=contract.strike_price,
                    expiry_price=s_det,
                )
                mean_w = payoff_det
                se_w = Decimal("0")
            else:
                df = _exp_working(-(rate * t_exp), work_prec)
                drift_dt = (rate - _HALF * vol * vol) * t_exp
                diff_dt = vol * t_exp.sqrt()
                uniforms = _generate_dyadic_uniforms(config.seed, n_units)
                unit_payoffs: list[Decimal] = []
                if config.antithetic:
                    for u_val in uniforms:
                        z_val = _inv_norm_cdf_mc(u_val)
                        s_plus = spot * _exp_working(drift_dt + diff_dt * z_val, work_prec)
                        s_minus = spot * _exp_working(drift_dt - diff_dt * z_val, work_prec)
                        p_plus = df * calculate_intrinsic_value_per_unit(
                            option_type=contract.option_type,
                            strike_price=contract.strike_price,
                            expiry_price=s_plus,
                        )
                        p_minus = df * calculate_intrinsic_value_per_unit(
                            option_type=contract.option_type,
                            strike_price=contract.strike_price,
                            expiry_price=s_minus,
                        )
                        unit_payoffs.append(_HALF * (p_plus + p_minus))
                else:
                    for u_val in uniforms:
                        z_val = _inv_norm_cdf_mc(u_val)
                        s_term = spot * _exp_working(drift_dt + diff_dt * z_val, work_prec)
                        unit_payoffs.append(
                            df
                            * calculate_intrinsic_value_per_unit(
                                option_type=contract.option_type,
                                strike_price=contract.strike_price,
                                expiry_price=s_term,
                            )
                        )
                mean_w, _, se_w = _scaled_two_pass_mean_std_se(unit_payoffs)

            z_975 = _inv_norm_cdf_working(_MC_Z_975_PROB)
            ci_lo_w = mean_w - z_975 * se_w
            ci_hi_w = mean_w + z_975 * se_w

            est_pub = _normalize_risk_zero(_round_public_28(mean_w))
            se_pub = _normalize_risk_zero(_round_public_28(se_w))
            ci_lo_pub = _normalize_risk_zero(_round_public_28(ci_lo_w))
            ci_hi_pub = _normalize_risk_zero(_round_public_28(ci_hi_w))
            abs_diff_pub = _normalize_risk_zero(_round_public_28((est_pub - bsm_bench).copy_abs()))
            z_score_pub = (
                _normalize_risk_zero(_round_public_28(abs_diff_pub / se_pub))
                if se_pub > Decimal("0")
                else None
            )
    except PricingCalculationError:
        raise
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Monte Carlo valuation overflows supported numerical range."
        ) from exc

    calc_at = config.calculated_at if config.calculated_at is not None else datetime.now(UTC)
    return MonteCarloValuationResult(
        contract_id=contract.contract_id,
        option_type=contract.option_type,
        currency=contract.currency,
        methodology=RiskMethodology.MONTE_CARLO,
        probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
        spot_price=spot,
        strike_price=contract.strike_price,
        time_to_expiration=t_exp,
        risk_free_rate=rate,
        volatility=vol,
        seed=config.seed,
        requested_paths=n_paths,
        effective_paths=n_paths,
        antithetic=config.antithetic,
        independent_sample_units=n_units,
        estimated_price=est_pub,
        standard_error=se_pub,
        ci_95_lower=ci_lo_pub,
        ci_95_upper=ci_hi_pub,
        bsm_analytical_price=bsm_bench,
        abs_diff_vs_bsm=abs_diff_pub,
        z_score_vs_bsm=z_score_pub,
        calculated_at=calc_at,
        assumptions=_MC_VALUATION_ASSUMPTIONS,
        estimation_flags=tuple(flags),
        warnings=(),
    )


def _validate_and_prepare_mc_confidence_levels(
    confidence_levels: Sequence[Decimal | int | str],
) -> tuple[Decimal, ...]:
    """Validate, deduplicate, and ascend-sort requested MC VaR/ES confidence levels."""
    if isinstance(confidence_levels, (str, bytes)) or not isinstance(confidence_levels, Sequence):
        raise RiskValidationError("confidence_levels must be a non-empty sequence.")
    raw = tuple(confidence_levels)
    if len(raw) == 0:
        raise RiskValidationError("confidence_levels must contain at least 1 confidence level.")
    if len(raw) > MAX_MC_CONFIDENCE_LEVELS:
        raise RiskResourceLimitError(
            f"confidence_levels count ({len(raw)}) exceeds {MAX_MC_CONFIDENCE_LEVELS}."
        )
    validated = [_validate_confidence_decimal(item) for item in raw]
    if len(set(validated)) != len(validated):
        raise RiskConsistencyError("confidence_levels cannot contain duplicate values.")
    return tuple(sorted(validated))


def _build_mc_event_schedule(
    *,
    resolved_contexts: tuple[LegMarketContext, ...],
    horizon: RiskHorizon,
    max_time_steps: int,
    work_prec: int,
) -> tuple[
    tuple[Decimal, ...],
    tuple[Decimal, ...],
    list[int],
    dict[int, list[tuple[int, Decimal]]],
    list[tuple[int, Decimal]],
    bool,
]:
    """Construct chronological event times & partition strategy legs without double-counting."""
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

    t0_settled: list[int] = []
    event_settled_raw: list[tuple[int, Decimal]] = []  # (leg_idx, T_i_cal)
    active_legs: list[tuple[int, Decimal]] = []  # (leg_idx, T_rem_cal)

    try:
        with localcontext(exact_ctx):
            h_vol_w = horizon.value / vol_divisor
            if horizon.include_theta_carry and cal_days > Decimal("0"):
                h_cal_w = cal_days / _CALENDAR_DAYS_PER_YEAR
                unique_event_times_set: set[Decimal] = {h_cal_w}
                for idx, l_ctx in enumerate(resolved_contexts):
                    t0 = l_ctx.time_to_expiration
                    if t0 == Decimal("0"):
                        t0_settled.append(idx)
                    elif _CALENDAR_DAYS_PER_YEAR * t0 <= cal_days:
                        unique_event_times_set.add(t0)
                        event_settled_raw.append((idx, t0))
                    else:
                        active_legs.append((idx, t0 - h_cal_w))

                sorted_events = tuple(sorted(unique_event_times_set))
                if len(sorted_events) > max_time_steps:
                    raise RiskResourceLimitError(
                        f"Multi-expiry event step count ({len(sorted_events)}) exceeds "
                        f"max_time_steps ({max_time_steps})."
                    )
                event_index_by_time = {t_val: e_idx for e_idx, t_val in enumerate(sorted_events)}
                dt_vols: list[Decimal] = []
                prev_t = Decimal("0")
                for t_val in sorted_events:
                    dt_cal = t_val - prev_t
                    dt_vols.append(h_vol_w * (dt_cal / h_cal_w))
                    prev_t = t_val

                settled_at_event: dict[int, list[tuple[int, Decimal]]] = {
                    e_idx: [] for e_idx in range(len(sorted_events))
                }
                for leg_idx, t0 in event_settled_raw:
                    e_idx = event_index_by_time[t0]
                    carry_dt = h_cal_w - t0
                    r_i = resolved_contexts[leg_idx].risk_free_rate
                    carry_factor = (
                        _ONE
                        if carry_dt == Decimal("0")
                        else _exp_working(r_i * carry_dt, work_prec)
                    )
                    settled_at_event[e_idx].append((leg_idx, carry_factor))

                return (
                    sorted_events,
                    tuple(dt_vols),
                    t0_settled,
                    settled_at_event,
                    active_legs,
                    False,
                )

            # Instantaneous volatility horizon (include_theta_carry=False or calendar_days == 0)
            for idx, l_ctx in enumerate(resolved_contexts):
                t0 = l_ctx.time_to_expiration
                if t0 == Decimal("0"):
                    t0_settled.append(idx)
                elif not horizon.include_theta_carry and horizon.value >= vol_divisor * t0:
                    raise RiskConsistencyError(
                        f"Monte Carlo horizon ({horizon.value}/{vol_divisor} yr) meets or exceeds "
                        f"leg {idx} time_to_expiration ({t0} yr) with include_theta_carry=False; "
                        "enable include_theta_carry=True with calendar_days for expiry settlement."
                    )
                else:
                    active_legs.append((idx, t0))

            return (
                (),
                (h_vol_w,),
                t0_settled,
                {},
                active_legs,
                True,
            )
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Monte Carlo event schedule construction overflows supported Decimal range."
        ) from exc


def calculate_monte_carlo_var_es(
    target: OptionPosition | Strategy,
    *,
    spot_price: Decimal | int | str,
    leg_contexts: LegMarketContext | Sequence[LegMarketContext] | Mapping[str, LegMarketContext],
    mc_config: MonteCarloConfig,
    confidence_levels: Sequence[Decimal | int | str],
    allow_stale_contexts: bool = False,
) -> MonteCarloRiskResult:
    """Calculate physical-measure Monte Carlo MTM VaR, ES, and path diagnostics.

    Requires `ProbabilityMeasure.PHYSICAL` with explicit `mc_config.annualized_drift`,
    `mc_config.underlying_volatility`, and `mc_config.horizon`. Supports multi-expiry calendar
    and diagonal strategies via chronological event stepping with Phase 2 expiry settlement
    compounded forward to `horizon.calendar_years` and Phase 4 BSM horizon revaluation for active
    legs. Enforces bounded compute/path resource limits prior to simulation.
    """
    if not isinstance(mc_config, MonteCarloConfig):
        raise RiskValidationError("mc_config must be a MonteCarloConfig instance.")
    if mc_config.probability_measure != ProbabilityMeasure.PHYSICAL:
        raise RiskConsistencyError(
            "calculate_monte_carlo_var_es requires probability_measure=PHYSICAL; "
            "risk-neutral drift cannot be substituted silently for real-world VaR/ES."
        )
    if mc_config.annualized_drift is None:
        raise RiskConsistencyError(
            "PHYSICAL Monte Carlo VaR/ES requires explicit annualized_drift."
        )
    if mc_config.underlying_volatility is None:
        raise RiskConsistencyError(
            "Monte Carlo VaR/ES requires explicit mc_config.underlying_volatility."
        )
    if mc_config.horizon is None:
        raise RiskConsistencyError("Monte Carlo VaR/ES requires explicit mc_config.horizon.")

    sorted_alphas = _validate_and_prepare_mc_confidence_levels(confidence_levels)
    strategy, spot, resolved_contexts, used_stale, base_prec = _prepare_strategy_contexts_for_var(
        target=target,
        spot_price=spot_price,
        leg_contexts=leg_contexts,
        allow_stale_contexts=allow_stale_contexts,
    )

    mu = mc_config.annualized_drift
    sigma_s = mc_config.underlying_volatility
    horizon = mc_config.horizon
    extra_dec: list[Decimal] = [mu, sigma_s, horizon.value, *sorted_alphas]
    if horizon.calendar_days is not None:
        extra_dec.append(horizon.calendar_days)
    work_prec = max(58, base_prec, _invariant_precision(*extra_dec))

    event_times_cal, dt_vols, t0_settled, settled_at_event, active_legs, is_instant = (
        _build_mc_event_schedule(
            resolved_contexts=resolved_contexts,
            horizon=horizon,
            max_time_steps=mc_config.max_time_steps,
            work_prec=work_prec,
        )
    )

    # Resource cap check strictly BEFORE allocation or RNG generation
    n_paths = mc_config.num_paths
    n_steps = len(dt_vols)
    expiry_only_single_step = not is_instant and len(active_legs) == 0 and len(event_times_cal) == 1
    path_limit = MAX_MC_EXPIRY_PATHS if expiry_only_single_step else MAX_MC_HORIZON_PATHS
    if n_paths > path_limit:
        raise RiskResourceLimitError(
            f"num_paths ({n_paths}) exceeds Monte Carlo simulation limit ({path_limit})."
        )
    compute_ops = n_paths * max(1, n_steps) * len(strategy.legs)
    if compute_ops > MAX_MC_COMPUTE_OPS:
        raise RiskResourceLimitError(
            f"Monte Carlo compute budget ({compute_ops} leg-step evaluations) exceeds "
            f"maximum ({MAX_MC_COMPUTE_OPS})."
        )

    base_times = tuple(l_ctx.time_to_expiration for l_ctx in resolved_contexts)
    base_settled = tuple(t == Decimal("0") for t in base_times)
    v0_w = _evaluate_strategy_mtm_value_working(
        strategy=strategy,
        spot=spot,
        resolved_contexts=resolved_contexts,
        times_work=base_times,
        settled_flags=base_settled,
        work_prec=work_prec,
    )

    n_units = n_paths // 2 if mc_config.antithetic else n_paths
    cal_days = horizon.calendar_days if horizon.calendar_days is not None else horizon.value
    h_cal_w = (
        Decimal("0")
        if (not horizon.include_theta_carry or cal_days == Decimal("0"))
        else cal_days / _CALENDAR_DAYS_PER_YEAR
    )

    try:
        with localcontext(_math_work_context(work_prec)):
            # Precompute constant t0 settled value compounded forward if any leg began at T=0
            t0_compounded_val = Decimal("0")
            for idx in t0_settled:
                leg = strategy.legs[idx]
                l_ctx = resolved_contexts[idx]
                pay0 = calculate_contract_expiry_payoff(
                    contract=leg.contract,
                    expiry_price=spot,
                    quantity=leg.quantity,
                    direction=leg.direction,
                )
                cf_mult = (
                    _ONE
                    if h_cal_w == Decimal("0")
                    else _exp_working(l_ctx.risk_free_rate * h_cal_w, work_prec)
                )
                t0_compounded_val = t0_compounded_val + pay0 * cf_mult

            drift_steps = [(mu - _HALF * sigma_s * sigma_s) * dt_v for dt_v in dt_vols]
            diff_steps = [
                Decimal("0") if sigma_s == Decimal("0") else sigma_s * dt_v.sqrt()
                for dt_v in dt_vols
            ]

            def _eval_active_horizon_bsm(spot_h: Decimal) -> Decimal:
                total_act = Decimal("0")
                for leg_idx, rem_t in active_legs:
                    leg = strategy.legs[leg_idx]
                    l_ctx = resolved_contexts[leg_idx]
                    u_h = calculate_bsm_contract_price(
                        contract=leg.contract,
                        spot_price=spot_h,
                        time_to_expiration=rem_t,
                        risk_free_rate=l_ctx.risk_free_rate,
                        volatility=l_ctx.volatility,
                    ).theoretical_price
                    dir_sign = _ONE if leg.direction == PositionDirection.LONG else -_ONE
                    total_act = total_act + dir_sign * leg.quantity * leg.contract.multiplier * u_h
                return total_act

            losses_work: list[Decimal] = []
            unit_pnls: list[Decimal] = []

            if sigma_s == Decimal("0"):
                s_det = spot
                v_h_det = t0_compounded_val
                for step_idx, d_step in enumerate(drift_steps):
                    s_det = s_det * _exp_working(d_step, work_prec)
                    for leg_idx, carry_f in settled_at_event.get(step_idx, ()):
                        leg = strategy.legs[leg_idx]
                        v_h_det = v_h_det + carry_f * calculate_contract_expiry_payoff(
                            contract=leg.contract,
                            expiry_price=s_det,
                            quantity=leg.quantity,
                            direction=leg.direction,
                        )
                v_h_det = v_h_det + _eval_active_horizon_bsm(s_det)
                pnl_det = v_h_det - v0_w
                loss_det = -pnl_det
                losses_work = [loss_det] * n_paths
                unit_pnls = [pnl_det] * n_units
            else:
                uniforms = _generate_dyadic_uniforms(mc_config.seed, n_units * n_steps)
                u_idx = 0
                for _ in range(n_units):
                    if mc_config.antithetic:
                        s_p = spot
                        s_m = spot
                        v_p = t0_compounded_val
                        v_m = t0_compounded_val
                        for step_idx in range(n_steps):
                            z_step = _inv_norm_cdf_mc(uniforms[u_idx])
                            u_idx += 1
                            d_s = drift_steps[step_idx]
                            v_s = diff_steps[step_idx] * z_step
                            s_p = s_p * _exp_working(d_s + v_s, work_prec)
                            s_m = s_m * _exp_working(d_s - v_s, work_prec)
                            for leg_idx, carry_f in settled_at_event.get(step_idx, ()):
                                leg = strategy.legs[leg_idx]
                                v_p = v_p + carry_f * calculate_contract_expiry_payoff(
                                    contract=leg.contract,
                                    expiry_price=s_p,
                                    quantity=leg.quantity,
                                    direction=leg.direction,
                                )
                                v_m = v_m + carry_f * calculate_contract_expiry_payoff(
                                    contract=leg.contract,
                                    expiry_price=s_m,
                                    quantity=leg.quantity,
                                    direction=leg.direction,
                                )
                        v_p = v_p + _eval_active_horizon_bsm(s_p)
                        v_m = v_m + _eval_active_horizon_bsm(s_m)
                        pnl_p = v_p - v0_w
                        pnl_m = v_m - v0_w
                        losses_work.append(-pnl_p)
                        losses_work.append(-pnl_m)
                        unit_pnls.append(_HALF * (pnl_p + pnl_m))
                    else:
                        s_p = spot
                        v_p = t0_compounded_val
                        for step_idx in range(n_steps):
                            z_step = _inv_norm_cdf_mc(uniforms[u_idx])
                            u_idx += 1
                            s_p = s_p * _exp_working(
                                drift_steps[step_idx] + diff_steps[step_idx] * z_step,
                                work_prec,
                            )
                            for leg_idx, carry_f in settled_at_event.get(step_idx, ()):
                                leg = strategy.legs[leg_idx]
                                v_p = v_p + carry_f * calculate_contract_expiry_payoff(
                                    contract=leg.contract,
                                    expiry_price=s_p,
                                    quantity=leg.quantity,
                                    direction=leg.direction,
                                )
                        v_p = v_p + _eval_active_horizon_bsm(s_p)
                        pnl_p = v_p - v0_w
                        losses_work.append(-pnl_p)
                        unit_pnls.append(pnl_p)

            mean_pnl_w, _, se_mean_w = _scaled_two_pass_mean_std_se(unit_pnls)
            path_pnls_w = [-loss_val for loss_val in losses_work]
            _, path_std_w, _ = _scaled_two_pass_mean_std_se(path_pnls_w)
    except PricingCalculationError:
        raise
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Monte Carlo horizon risk simulation overflows supported numerical range."
        ) from exc

    # Reuse Stage 8.4 sorted empirical quantile & ES calculations without retaining raw path lists
    with localcontext(
        Context(
            prec=_EXACT_COMPARE_PRECISION,
            rounding=ROUND_HALF_EVEN,
            Emin=MIN_EMIN,
            Emax=MAX_EMAX,
            traps=_WORKING_TRAPS,
        )
    ):
        sorted_clean_losses = sorted(_normalize_risk_zero(l_val) for l_val in losses_work)

    var_es_items = tuple(
        _compute_empirical_var_es_from_sorted(
            sorted_losses=sorted_clean_losses,
            alpha=alpha,
            method=mc_config.quantile_method,
        )
        for alpha in sorted_alphas
    )

    settled_count = len(t0_settled) + sum(len(items) for items in settled_at_event.values())
    active_count = len(active_legs)
    event_times_pub = tuple(
        _normalize_risk_zero(_round_public_28(t_ev)) for t_ev in event_times_cal
    )
    has_multi_expiry = len(event_times_pub) > 1

    flags: list[RiskEstimationFlag] = []
    warnings: list[CalculationWarning] = []
    if not strategy.has_uniform_expiration:
        flags.append(RiskEstimationFlag.NON_UNIFORM_EXPIRATION)
    if not strategy.has_uniform_multiplier:
        flags.append(RiskEstimationFlag.NON_UNIFORM_MULTIPLIER)
    if settled_count > 0:
        flags.append(RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)
    if mu == Decimal("0"):
        flags.append(RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO)
    if used_stale:
        flags.append(RiskEstimationFlag.STALE_INPUT_ALLOWED)
        warnings.append(
            CalculationWarning(
                warning_code="STALE_MARKET_CONTEXT_ALLOWED",
                message="Monte Carlo VaR evaluated with one or more STALE leg market contexts.",
            )
        )
    min_tail_weight = min(item.tail_effective_weight for item in var_es_items)
    if min_tail_weight < _TAIL_MIN_EFFECTIVE_OBS:
        flags.append(RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS)
        warnings.append(
            CalculationWarning(
                warning_code="INSUFFICIENT_TAIL_OBSERVATIONS",
                message=(
                    f"Effective tail sample count ((1 - alpha) * N = {min_tail_weight}) is below 5."
                ),
            )
        )

    calc_at = mc_config.calculated_at if mc_config.calculated_at is not None else datetime.now(UTC)
    status = CalculationStatus.WARNING if warnings else CalculationStatus.SUCCESS
    data_quality = DataQualityStatus.STALE if used_stale else DataQualityStatus.VALID

    metadata = RiskResultMetadata(
        result_id=f"mc-var-{strategy.strategy_id}",
        currency=strategy.legs[0].contract.currency,
        status=status,
        data_quality=data_quality,
        calculation=RiskCalculationMetadata(
            methodology=RiskMethodology.MONTE_CARLO,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            confidence_level=sorted_alphas[-1],
            horizon=horizon,
            quantile_method=mc_config.quantile_method,
            sample_size=n_paths,
            seed=mc_config.seed,
            calculated_at=calc_at,
            assumptions=_MC_RISK_ASSUMPTIONS,
            estimation_flags=tuple(flags),
        ),
        warnings=tuple(warnings),
    )

    return MonteCarloRiskResult(
        strategy_id=strategy.strategy_id,
        underlying_asset_id=strategy.legs[0].contract.underlying_asset_id,
        currency=strategy.legs[0].contract.currency,
        methodology=RiskMethodology.MONTE_CARLO,
        probability_measure=ProbabilityMeasure.PHYSICAL,
        spot_price=spot,
        baseline_theoretical_value=_normalize_risk_zero(_round_public_28(v0_w)),
        annualized_drift=mu,
        underlying_volatility=sigma_s,
        horizon=horizon,
        horizon_years_vol=horizon.volatility_years,
        horizon_years_calendar=horizon.calendar_years,
        seed=mc_config.seed,
        requested_paths=n_paths,
        effective_paths=n_paths,
        antithetic=mc_config.antithetic,
        independent_sample_units=n_units,
        quantile_method=mc_config.quantile_method,
        confidence_levels=sorted_alphas,
        var_es_results=var_es_items,
        mean_mtm_pnl=_normalize_risk_zero(_round_public_28(mean_pnl_w)),
        pnl_std_dev=_normalize_risk_zero(_round_public_28(path_std_w)),
        standard_error_mean=_normalize_risk_zero(_round_public_28(se_mean_w)),
        has_multi_expiry_events=has_multi_expiry,
        event_times_calendar_years=event_times_pub,
        settled_leg_count=settled_count,
        active_horizon_leg_count=active_count,
        metadata=metadata,
    )

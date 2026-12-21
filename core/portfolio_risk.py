"""Pure-Decimal Phase 9.4 Portfolio Valuation & Multi-Asset Deterministic Scenario Engine.

Implements deterministic, pure-Decimal multi-asset and multi-currency portfolio valuation and
scenario aggregation reusing Phase 2 expiry payoff, Phase 4 BSM pricing, Phase 5 analytical
Greeks, Phase 8 scenario conventions, Phase 9.2 ownership/lifecycle models, and Phase 9.3
RiskFactorKey definitions:
- Evaluates active `OPEN` standalone positions and `OPEN` strategies without leg double counting.
- Separates current market value, theoretical BSM value, expiry payoff, initial cash flows,
  transaction costs, unrealized P&L, and explicit currency cash/margin balances.
- Enforces strictly local-before-FX option valuation and preserves the exact decomposition:
  `delta_V_base = sum_c [FX_{c,0} * dV_c + dFX_c * V_{c,0} + dFX_c * dV_c]`.
- Distinguishes full BSM/expiry repricing (`FULL_REVALUATION`) from second-order Taylor
  approximation (`APPROXIMATE_TAYLOR`) with explicit flags and omitted cross-term disclosure.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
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

from core._portfolio_attribution import attribute_portfolio_scenario_losses
from core._portfolio_stress import (
    _evaluate_portfolio_stress_internal,
    run_build_historical_crisis_scenario_from_returns,
    run_reverse_stress_search,
    run_stress_batch_comparison,
    run_stress_sensitivity,
)
from core._portfolio_var_engines import (
    run_portfolio_historical_var_es,
    run_portfolio_monte_carlo_var_es,
    run_portfolio_parametric_delta_normal_var_es,
)
from core.enums import (
    DataQualityStatus,
    OptionMarkBasis,
    PortfolioPositionStatus,
    PortfolioScenarioKind,
    PortfolioValuationMethod,
    PositionDirection,
    QuotePriceSource,
    RateShockUnit,
    RiskEstimationFlag,
    RiskFactorType,
    ShockMode,
    StressScenarioCategory,
)
from core.exceptions import (
    CurrencyMismatchError,
    MissingRiskMarketDataError,
    PortfolioConsistencyError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskValidationError,
)
from core.greeks import calculate_position_greeks
from core.models.covariance import (
    AlignedFactorReturns,
    CovarianceMatrixSpec,
    RiskFactorKey,
)
from core.models.greeks import _invariant_precision
from core.models.market import MarketQuote
from core.models.portfolio import (
    MAX_PORTFOLIO_ASSETS,
    MAX_PORTFOLIO_CURRENCIES,
    MAX_PORTFOLIO_POSITIONS,
    MAX_PORTFOLIO_SIGNIFICAND_DIGITS,
    FxRateQuote,
    Portfolio,
    PortfolioAssetExposure,
    PortfolioCurrencyExposure,
    PortfolioPosition,
    PortfolioScenarioResult,
    PortfolioValuation,
)
from core.models.portfolio_risk import (
    PortfolioHistoricalVarConfig,
    PortfolioMonteCarloConfig,
    PortfolioParametricVarConfig,
    PortfolioRiskRunResult,
)
from core.models.portfolio_stress import (
    HistoricalCrisisMetadata,
    PortfolioStressScenario,
    ReverseStressResult,
    StressComparisonResult,
    StressFactorShock,
    StressScenarioAssumptions,
    StressScenarioEvaluation,
    StressScenarioSet,
    StressSensitivityResult,
)
from core.models.portfolio_valuation import (
    CANONICAL_OMITTED_CROSS_TERMS,
    MAX_PORTFOLIO_SCENARIO_POINTS,
    MAX_PORTFOLIO_SCENARIO_REVAL_OPS,
    AssetScenarioShock,
    CurrencyRateScenarioShock,
    FxScenarioShock,
    InactiveHoldingRecord,
    PortfolioAssetMarketInput,
    PortfolioMarketSnapshot,
    PortfolioScenarioAssetOutcome,
    PortfolioScenarioCurrencyOutcome,
    PortfolioScenarioEvaluation,
    PortfolioScenarioPositionOutcome,
    PortfolioScenarioSpec,
    PortfolioScenarioStrategyOutcome,
    PortfolioValuationResult,
    PositionValuationDetail,
    StrategyValuationDetail,
)
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions
from core.models.risk import LegMarketContext
from core.payoff import (
    calculate_contract_expiry_payoff,
    calculate_intrinsic_value_per_unit,
    validate_european_contract,
)
from core.pricing import calculate_bsm_contract_price
from core.risk import _exp_working
from core.validators import CALCULATION_DECIMAL_PRECISION, coerce_strict_decimal

__all__ = [
    "attribute_portfolio_scenario_losses",
    "build_historical_crisis_scenario",
    "build_historical_crisis_scenario_from_returns",
    "build_portfolio_scenario_from_factor_shocks",
    "calculate_portfolio_historical_var_es",
    "calculate_portfolio_monte_carlo_var_es",
    "calculate_portfolio_parametric_delta_normal_var_es",
    "evaluate_portfolio_scenario",
    "evaluate_portfolio_scenario_batch",
    "evaluate_portfolio_stress_batch",
    "evaluate_portfolio_stress_scenario",
    "evaluate_portfolio_stress_sensitivity",
    "find_reverse_stress_scenario",
    "value_portfolio",
]

_PUBLIC_PRECISION: int = CALCULATION_DECIMAL_PRECISION
_WORK_PRECISION_FLOOR: int = 80
_EXACT_COMPARE_PRECISION: int = 2_050
_ZERO = Decimal("0")
_ONE = Decimal("1")
_HALF = Decimal("0.5")
_HUNDREDTH = Decimal("0.01")
_DAYS_PER_YEAR = Decimal("365")
_BPS_DIVISOR = Decimal("10000")
_US_PER_SECOND = Decimal("1000000")

_INACTIVE_PAYOFF_STATUSES: frozenset[PortfolioPositionStatus] = frozenset(
    {
        PortfolioPositionStatus.EXPIRED,
        PortfolioPositionStatus.EXERCISED,
        PortfolioPositionStatus.ASSIGNED,
    }
)

_WORKING_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: True,
    DivisionByZero: True,
    Overflow: True,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}

_TAYLOR_APPROX_NOTE = (
    "Second-order local Taylor approximation (Delta, Gamma, Vega, Theta, Rho) combined with "
    "FX translation; higher-order and cross partial derivatives (Vanna, Volga, Charm, Veta, "
    "Vera) are omitted. Do not equate with exact full revaluation under large shocks."
)


def _work_ctx(prec: int = _WORK_PRECISION_FLOOR) -> Context:
    return Context(
        prec=max(_WORK_PRECISION_FLOOR, prec),
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )


@contextmanager
def _isolated_work_ctx(
    prec: int = _WORK_PRECISION_FLOOR,
    *,
    operation: str = "Portfolio valuation calculation",
) -> Iterator[Context]:
    try:
        with localcontext(_work_ctx(prec)) as ctx:
            yield ctx
    except DecimalException as exc:
        raise RiskCalculationError(f"{operation} numerical failure: {exc}") from exc


def _round_public_28(value: Decimal) -> Decimal:
    ctx = Context(
        prec=_PUBLIC_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        rounded = ctx.plus(value)
    except (Overflow, InvalidOperation) as exc:
        raise RiskCalculationError(
            "Calculated portfolio value overflows supported 28-digit public Decimal range."
        ) from exc
    if not rounded.is_finite():
        raise RiskCalculationError("Calculated portfolio value is not finite.")
    return _ZERO if rounded == _ZERO else rounded


def _elapsed_us(later: datetime, earlier: datetime) -> int:
    delta = later - earlier
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _validate_age_and_timestamp(
    *,
    item_ts: datetime,
    valuation_ts: datetime,
    max_age_seconds: Decimal | None,
    label: str,
) -> None:
    if item_ts > valuation_ts:
        raise PortfolioConsistencyError(
            f"{label} timestamp ({item_ts.isoformat()}) cannot be after valuation_timestamp "
            f"({valuation_ts.isoformat()})."
        )
    if max_age_seconds is not None:
        age_us = Decimal(_elapsed_us(valuation_ts, item_ts))
        with _isolated_work_ctx(operation=f"Age check for {label}") as ctx:
            max_us = ctx.multiply(max_age_seconds, _US_PER_SECOND)
        if age_us > max_us:
            raise QuoteConsistencyError(
                f"{label} age exceeds max_quote_age_seconds={max_age_seconds}."
            )


def _check_quality(
    *,
    quality: DataQualityStatus,
    allow_stale: bool,
    label: str,
) -> bool:
    if quality == DataQualityStatus.STALE:
        if not allow_stale:
            raise QuoteConsistencyError(
                f"{label} has quality_status=STALE while allow_stale_inputs=False."
            )
        return True
    if quality != DataQualityStatus.VALID:
        raise QuoteConsistencyError(f"{label} has disallowed quality_status='{quality.value}'.")
    return False


def _extract_quote_price(
    quote: MarketQuote,
    price_source: QuotePriceSource,
    *,
    label: str,
    allow_zero: bool = False,
) -> Decimal:
    if price_source == QuotePriceSource.MID:
        val = quote.mid_price
    elif price_source == QuotePriceSource.BID:
        val = quote.bid
    elif price_source == QuotePriceSource.ASK:
        val = quote.ask
    elif price_source == QuotePriceSource.LAST:
        val = quote.last_price
    else:
        raise QuoteConsistencyError(f"{label} cannot use price_source='{price_source.value}'.")

    if val is None:
        raise MissingRiskMarketDataError(
            f"{label} lacks {price_source.value} price in MarketQuote '{quote.instrument_id}'."
        )
    if not allow_zero and val <= _ZERO:
        raise QuoteConsistencyError(
            f"{label} resolved non-positive price ({val}) from MarketQuote '{quote.instrument_id}'."
        )
    return val


def _resolve_asset_spots(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    active_asset_ids: set[str],
    used_flags: list[RiskEstimationFlag],
) -> dict[str, Decimal]:
    portfolio_assets_by_id = {a.asset_id: a for a in portfolio.assets}
    input_by_asset: dict[str, PortfolioAssetMarketInput] = {}
    for item in snapshot.asset_inputs:
        if item.asset_id not in portfolio_assets_by_id:
            raise PortfolioConsistencyError(
                f"PortfolioMarketSnapshot references unregistered asset_id '{item.asset_id}'."
            )
        input_by_asset[item.asset_id] = item

    resolved: dict[str, Decimal] = {}
    for asset_id in sorted(active_asset_ids):
        asset_def = portfolio_assets_by_id[asset_id]
        item_opt = input_by_asset.get(asset_id)
        if item_opt is None:
            raise MissingRiskMarketDataError(
                f"Missing underlying spot market input for active asset '{asset_id}'."
            )
        if item_opt.underlying_quote is not None:
            uq = item_opt.underlying_quote
            if uq.asset.currency != asset_def.currency:
                raise CurrencyMismatchError(
                    f"UnderlyingQuote currency '{uq.asset.currency}' for asset '{asset_id}' "
                    f"conflicts with registered portfolio asset currency '{asset_def.currency}'."
                )
            _validate_age_and_timestamp(
                item_ts=uq.quote.quote_timestamp,
                valuation_ts=snapshot.valuation_timestamp,
                max_age_seconds=snapshot.max_quote_age_seconds,
                label=f"Asset '{asset_id}' UnderlyingQuote",
            )
            _validate_age_and_timestamp(
                item_ts=uq.retrieved_at,
                valuation_ts=snapshot.valuation_timestamp,
                max_age_seconds=None,
                label=f"Asset '{asset_id}' UnderlyingQuote retrieved_at",
            )
            if _check_quality(
                quality=uq.quote.quality_status,
                allow_stale=snapshot.allow_stale_inputs,
                label=f"Asset '{asset_id}' UnderlyingQuote",
            ):
                _append_unique_flag(used_flags, RiskEstimationFlag.STALE_INPUT_ALLOWED)
            resolved[asset_id] = _extract_quote_price(
                uq.quote,
                snapshot.quote_price_source,
                label=f"Asset '{asset_id}'",
                allow_zero=False,
            )
        else:
            assert item_opt.spot_price is not None
            if item_opt.as_of is not None:
                _validate_age_and_timestamp(
                    item_ts=item_opt.as_of,
                    valuation_ts=snapshot.valuation_timestamp,
                    max_age_seconds=snapshot.max_quote_age_seconds,
                    label=f"Asset '{asset_id}' spot input",
                )
            if _check_quality(
                quality=item_opt.data_quality,
                allow_stale=snapshot.allow_stale_inputs,
                label=f"Asset '{asset_id}' spot input",
            ):
                _append_unique_flag(used_flags, RiskEstimationFlag.STALE_INPUT_ALLOWED)
            resolved[asset_id] = item_opt.spot_price
    return resolved


def _resolve_settlement_spots(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    used_flags: list[RiskEstimationFlag],
) -> dict[str, Decimal]:
    portfolio_assets_by_id = {a.asset_id: a for a in portfolio.assets}
    out: dict[str, Decimal] = {}
    for item in snapshot.settlement_spot_prices:
        if item.asset_id not in portfolio_assets_by_id:
            raise PortfolioConsistencyError(
                f"settlement_spot_prices references unregistered asset_id '{item.asset_id}'."
            )
        if item.underlying_quote is not None:
            uq = item.underlying_quote
            if uq.asset.currency != portfolio_assets_by_id[item.asset_id].currency:
                raise CurrencyMismatchError(
                    f"Settlement UnderlyingQuote currency '{uq.asset.currency}' conflicts "
                    f"with asset '{item.asset_id}'."
                )
            if _check_quality(
                quality=uq.quote.quality_status,
                allow_stale=snapshot.allow_stale_inputs,
                label=f"Settlement quote '{item.asset_id}'",
            ):
                _append_unique_flag(used_flags, RiskEstimationFlag.STALE_INPUT_ALLOWED)
            out[item.asset_id] = _extract_quote_price(
                uq.quote,
                snapshot.quote_price_source,
                label=f"Settlement quote '{item.asset_id}'",
                allow_zero=False,
            )
        else:
            assert item.spot_price is not None
            if _check_quality(
                quality=item.data_quality,
                allow_stale=snapshot.allow_stale_inputs,
                label=f"Settlement spot '{item.asset_id}'",
            ):
                _append_unique_flag(used_flags, RiskEstimationFlag.STALE_INPUT_ALLOWED)
            out[item.asset_id] = item.spot_price
    return out


def _resolve_fx_rates(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    used_flags: list[RiskEstimationFlag],
) -> tuple[dict[str, Decimal], tuple[FxRateQuote, ...]]:
    fx_map: dict[str, FxRateQuote] = {}
    for fx in snapshot.fx_quotes:
        if fx.quote_currency != portfolio.base_currency:
            raise CurrencyMismatchError(
                f"FX quote '{fx.pair_code}' quotes currency '{fx.quote_currency}', which does "
                f"not match portfolio base_currency '{portfolio.base_currency}'; inverted FX "
                "quotes are never silently reversed."
            )
        _validate_age_and_timestamp(
            item_ts=fx.as_of,
            valuation_ts=snapshot.valuation_timestamp,
            max_age_seconds=snapshot.max_quote_age_seconds,
            label=f"FxRateQuote '{fx.pair_code}'",
        )
        if _check_quality(
            quality=fx.quality_status,
            allow_stale=snapshot.allow_stale_inputs,
            label=f"FxRateQuote '{fx.pair_code}'",
        ):
            _append_unique_flag(used_flags, RiskEstimationFlag.STALE_INPUT_ALLOWED)
        fx_map[fx.base_currency] = fx

    rates: dict[str, Decimal] = {portfolio.base_currency: _ONE}
    quotes_used: list[FxRateQuote] = []
    for curr in portfolio.active_currencies:
        if curr == portfolio.base_currency:
            continue
        fx_opt = fx_map.get(curr)
        if fx_opt is None:
            raise MissingRiskMarketDataError(
                f"Missing FxRateQuote for non-base currency pair "
                f"'{curr}/{portfolio.base_currency}'."
            )
        rates[curr] = fx_opt.rate
        quotes_used.append(fx_opt)
    return rates, tuple(quotes_used)


def _append_unique_flag(flags: list[RiskEstimationFlag], flag: RiskEstimationFlag) -> None:
    if flag not in flags:
        flags.append(flag)


def _evaluate_active_position(
    *,
    p_pos: PortfolioPosition,
    spot: Decimal,
    leg_ctx: LegMarketContext,
    fx_rate: Decimal,
    opt_quote: MarketQuote | None,
    use_observed_quotes: bool,
    price_source: QuotePriceSource,
    allow_stale: bool,
    max_age_seconds: Decimal | None,
    valuation_ts: datetime,
    work_prec: int,
) -> tuple[PositionValuationDetail, dict[str, Decimal]]:
    """Value one active PortfolioPosition returning detail model and exact working sums."""
    opt_pos: OptionPosition = p_pos.position
    contract = opt_pos.contract
    validate_european_contract(contract)

    pos_flags: list[RiskEstimationFlag] = []
    if _check_quality(
        quality=leg_ctx.data_quality,
        allow_stale=allow_stale,
        label=f"LegMarketContext '{contract.contract_id}'",
    ):
        _append_unique_flag(pos_flags, RiskEstimationFlag.STALE_INPUT_ALLOWED)

    t_exp = leg_ctx.time_to_expiration
    r_rate = leg_ctx.risk_free_rate
    vol = leg_ctx.volatility
    is_at_exp = t_exp == _ZERO
    if is_at_exp:
        _append_unique_flag(pos_flags, RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)

    bsm_res = calculate_bsm_contract_price(
        contract=contract,
        spot_price=spot,
        time_to_expiration=t_exp,
        risk_free_rate=r_rate,
        volatility=vol,
    )
    unit_theo = bsm_res.theoretical_price
    unit_intrinsic = calculate_intrinsic_value_per_unit(
        option_type=contract.option_type,
        strike_price=contract.strike_price,
        expiry_price=spot,
    )
    signed_expiry = calculate_contract_expiry_payoff(
        contract=contract,
        expiry_price=spot,
        quantity=opt_pos.quantity,
        direction=opt_pos.direction,
    )

    if use_observed_quotes:
        if opt_quote is None:
            raise MissingRiskMarketDataError(
                f"Missing option MarketQuote for active contract '{contract.contract_id}' "
                f"(position '{p_pos.portfolio_position_id}') when use_observed_option_quotes=True."
            )
        if opt_quote.currency != contract.currency:
            raise CurrencyMismatchError(
                f"Option MarketQuote '{opt_quote.instrument_id}' currency '{opt_quote.currency}' "
                f"conflicts with contract currency '{contract.currency}'."
            )
        _validate_age_and_timestamp(
            item_ts=opt_quote.quote_timestamp,
            valuation_ts=valuation_ts,
            max_age_seconds=max_age_seconds,
            label=f"Option MarketQuote '{contract.contract_id}'",
        )
        if _check_quality(
            quality=opt_quote.quality_status,
            allow_stale=allow_stale,
            label=f"Option MarketQuote '{contract.contract_id}'",
        ):
            _append_unique_flag(pos_flags, RiskEstimationFlag.STALE_INPUT_ALLOWED)
        unit_mark = _extract_quote_price(
            opt_quote,
            price_source,
            label=f"Option MarketQuote '{contract.contract_id}'",
            allow_zero=True,
        )
        mark_basis = OptionMarkBasis.OBSERVED_MARKET_QUOTE
    elif is_at_exp:
        unit_mark = unit_intrinsic
        mark_basis = OptionMarkBasis.EXPIRY_SETTLEMENT
    else:
        unit_mark = unit_theo
        mark_basis = OptionMarkBasis.THEORETICAL_BSM

    dir_sign = Decimal("1") if opt_pos.direction == PositionDirection.LONG else Decimal("-1")

    if not is_at_exp and vol > _ZERO:
        greeks_res = calculate_position_greeks(
            position=opt_pos,
            spot_price=spot,
            time_to_expiration=t_exp,
            risk_free_rate=r_rate,
            volatility=vol,
        )
        d_loc, g_loc, t_loc, v_loc, rho_loc = (
            greeks_res.delta,
            greeks_res.gamma,
            greeks_res.theta,
            greeks_res.vega,
            greeks_res.rho,
        )
    elif is_at_exp:
        if spot == contract.strike_price:
            raise RiskValidationError(
                f"Analytical Greeks at expiration boundary (T == 0) are undefined at the "
                f"strike kink S == K ({spot}) for contract '{contract.contract_id}'."
            )
        with _isolated_work_ctx(work_prec, operation="Expiry boundary delta") as ctx:
            exp_units = ctx.multiply(dir_sign, ctx.multiply(opt_pos.quantity, contract.multiplier))
            if contract.option_type.value == "CALL":
                d_w = exp_units if spot > contract.strike_price else _ZERO
            else:
                d_w = ctx.minus(exp_units) if spot < contract.strike_price else _ZERO
        d_loc, g_loc, t_loc, v_loc, rho_loc = (
            _round_public_28(d_w),
            _ZERO,
            _ZERO,
            _ZERO,
            _ZERO,
        )
    else:
        raise RiskValidationError(
            f"Analytical Greeks for position '{p_pos.portfolio_position_id}' require strictly "
            f"positive volatility (> 0); received volatility={vol}."
        )

    gross_cf_loc = opt_pos.signed_premium_cash_flow
    tx_cost_loc = opt_pos.transaction_cost
    net_cf0_loc = opt_pos.net_initial_cash_flow

    with _isolated_work_ctx(work_prec, operation="Position valuation aggregation") as ctx:
        signed_qty_w = ctx.multiply(dir_sign, opt_pos.quantity)
        signed_units = ctx.multiply(dir_sign, ctx.multiply(opt_pos.quantity, contract.multiplier))
        theo_loc_w = ctx.multiply(signed_units, unit_theo)
        mv_loc_w = ctx.multiply(signed_units, unit_mark)
        unr_loc_w = ctx.add(mv_loc_w, net_cf0_loc)
        mv_base_w = ctx.multiply(mv_loc_w, fx_rate)
        unr_base_w = ctx.multiply(unr_loc_w, fx_rate)
        gross_notional_base_w = ctx.multiply(
            ctx.multiply(opt_pos.quantity, contract.multiplier),
            ctx.multiply(spot, fx_rate),
        )

    detail = PositionValuationDetail(
        portfolio_position_id=p_pos.portfolio_position_id,
        option_position_id=opt_pos.position_id,
        parent_strategy_id=p_pos.parent_strategy_id,
        contract_id=contract.contract_id,
        underlying_asset_id=contract.underlying_asset_id,
        currency=contract.currency,
        option_type=contract.option_type,
        direction=opt_pos.direction,
        quantity=opt_pos.quantity,
        multiplier=contract.multiplier,
        mark_basis=mark_basis,
        is_at_expiration=is_at_exp,
        unit_theoretical_value=_round_public_28(unit_theo),
        unit_expiry_intrinsic_value=_round_public_28(unit_intrinsic),
        unit_current_mark=_round_public_28(unit_mark),
        signed_theoretical_value_local=_round_public_28(theo_loc_w),
        signed_current_market_value_local=_round_public_28(mv_loc_w),
        signed_expiry_payoff_local=_round_public_28(signed_expiry),
        gross_signed_premium_cash_flow_local=_round_public_28(gross_cf_loc),
        transaction_cost_local=_round_public_28(tx_cost_loc),
        net_initial_cash_flow_local=_round_public_28(net_cf0_loc),
        unrealized_pnl_local=_round_public_28(unr_loc_w),
        fx_rate_to_base=fx_rate,
        current_market_value_base=_round_public_28(mv_base_w),
        unrealized_pnl_base=_round_public_28(unr_base_w),
        delta_local=d_loc,
        gamma_local=g_loc,
        theta_local=t_loc,
        vega_local=v_loc,
        rho_local=rho_loc,
        estimation_flags=tuple(pos_flags),
    )
    work_scalars = {
        "signed_qty": signed_qty_w,
        "gross_qty": opt_pos.quantity,
        "theo_loc": theo_loc_w,
        "mv_loc": mv_loc_w,
        "cf0_loc": net_cf0_loc,
        "gross_notional_base": gross_notional_base_w,
        "delta_loc": d_loc,
        "gamma_loc": g_loc,
        "theta_loc": t_loc,
        "vega_loc": v_loc,
        "rho_loc": rho_loc,
    }
    return detail, work_scalars


def _build_inactive_records(
    *,
    portfolio: Portfolio,
    settlement_spots: Mapping[str, Decimal],
    work_prec: int,
) -> tuple[InactiveHoldingRecord, ...]:
    records: list[InactiveHoldingRecord] = []

    def _convert(p_pos: PortfolioPosition) -> InactiveHoldingRecord:
        opt_pos = p_pos.position
        contract = opt_pos.contract
        settle_spot: Decimal | None = None
        realized_payoff: Decimal | None = None
        realized_pnl: Decimal | None = None
        if (
            p_pos.lifecycle_status in _INACTIVE_PAYOFF_STATUSES
            and contract.underlying_asset_id in settlement_spots
        ):
            settle_spot = settlement_spots[contract.underlying_asset_id]
            payoff_val = calculate_contract_expiry_payoff(
                contract=contract,
                expiry_price=settle_spot,
                quantity=opt_pos.quantity,
                direction=opt_pos.direction,
            )
            realized_payoff = _round_public_28(payoff_val)
            with _isolated_work_ctx(work_prec, operation="Inactive holding realized P&L") as ctx:
                realized_pnl = _round_public_28(ctx.add(payoff_val, opt_pos.net_initial_cash_flow))

        return InactiveHoldingRecord(
            portfolio_position_id=p_pos.portfolio_position_id,
            option_position_id=opt_pos.position_id,
            parent_strategy_id=p_pos.parent_strategy_id,
            contract_id=contract.contract_id,
            underlying_asset_id=contract.underlying_asset_id,
            currency=contract.currency,
            lifecycle_status=p_pos.lifecycle_status,
            included_in_active_mtm=False,
            opened_at=p_pos.opened_at,
            closed_at=p_pos.closed_at,
            gross_signed_premium_cash_flow_local=_round_public_28(opt_pos.signed_premium_cash_flow),
            transaction_cost_local=_round_public_28(opt_pos.transaction_cost),
            net_initial_cash_flow_local=_round_public_28(opt_pos.net_initial_cash_flow),
            settlement_spot_price=settle_spot,
            realized_settlement_payoff_local=realized_payoff,
            realized_total_pnl_local=realized_pnl,
        )

    for pos in portfolio.standalone_positions:
        if not pos.is_open:
            records.append(_convert(pos))
    for p_strat in portfolio.strategies:
        for member in p_strat.member_positions:
            if not member.is_open:
                records.append(_convert(member))
    return tuple(records)


def value_portfolio(
    portfolio: Portfolio,
    market_snapshot: PortfolioMarketSnapshot,
) -> PortfolioValuationResult:
    """Value a multi-asset, multi-currency Portfolio local-before-FX without double counting.

    - Active holdings are strictly `OPEN` standalone positions and `OPEN` strategies.
    - Strategy component legs are aggregated via their owning `PortfolioStrategy` and never
      recounted as standalone positions.
    - Options are valued strictly in their local contract currency via Phase 4 BSM or Phase 2
      expiry settlement, then translated once to `portfolio.base_currency` via explicit FX quotes.
    - Explicit cash balances are aggregated per currency separately from option initial premiums.
    """
    with _isolated_work_ctx(operation="Portfolio valuation"):
        return _value_portfolio_impl(portfolio, market_snapshot)


def _value_portfolio_impl(
    portfolio: Portfolio,
    market_snapshot: PortfolioMarketSnapshot,
) -> PortfolioValuationResult:
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if len(portfolio.assets) > MAX_PORTFOLIO_ASSETS:
        raise PortfolioResourceLimitError("Portfolio exceeds MAX_PORTFOLIO_ASSETS.")
    if portfolio.active_position_count > MAX_PORTFOLIO_POSITIONS:
        raise PortfolioResourceLimitError("Portfolio exceeds MAX_PORTFOLIO_POSITIONS.")
    if len(portfolio.active_currencies) > MAX_PORTFOLIO_CURRENCIES:
        raise PortfolioResourceLimitError("Portfolio exceeds MAX_PORTFOLIO_CURRENCIES.")

    if market_snapshot.valuation_timestamp < portfolio.as_of:
        raise PortfolioConsistencyError(
            f"valuation_timestamp ({market_snapshot.valuation_timestamp.isoformat()}) cannot "
            f"precede portfolio.as_of ({portfolio.as_of.isoformat()})."
        )

    for p_strat in portfolio.strategies:
        if not p_strat.is_open and any(m.is_open for m in p_strat.member_positions):
            raise PortfolioConsistencyError(
                f"PortfolioStrategy '{p_strat.portfolio_strategy_id}' has lifecycle_status="
                f"'{p_strat.lifecycle_status.value}' while containing OPEN member positions; "
                "transition strategy or member legs before valuation."
            )

    active_standalone = portfolio.active_standalone_positions
    active_strategies = portfolio.active_strategies

    active_asset_ids: set[str] = {pos.underlying_asset_id for pos in active_standalone}
    for strat in active_strategies:
        active_asset_ids.add(strat.underlying_asset_id)

    global_flags: list[RiskEstimationFlag] = []
    spots_by_asset = _resolve_asset_spots(
        portfolio=portfolio,
        snapshot=market_snapshot,
        active_asset_ids=active_asset_ids,
        used_flags=global_flags,
    )
    settlement_spots = _resolve_settlement_spots(
        portfolio=portfolio,
        snapshot=market_snapshot,
        used_flags=global_flags,
    )
    fx_rates_by_currency, fx_quotes_used = _resolve_fx_rates(
        portfolio=portfolio,
        snapshot=market_snapshot,
        used_flags=global_flags,
    )

    leg_ctx_map = {ctx.contract_id: ctx for ctx in market_snapshot.leg_contexts}
    opt_quote_map = {mq.instrument_id: mq for mq in market_snapshot.option_market_quotes}

    precision_samples: list[Decimal] = [
        *spots_by_asset.values(),
        *fx_rates_by_currency.values(),
        *(c.amount for c in portfolio.cash_balances),
    ]
    for l_ctx in leg_ctx_map.values():
        precision_samples.extend((l_ctx.time_to_expiration, l_ctx.risk_free_rate, l_ctx.volatility))
    work_prec = max(
        _WORK_PRECISION_FLOOR,
        _invariant_precision(*precision_samples) if precision_samples else _WORK_PRECISION_FLOOR,
    )
    for val in precision_samples:
        if len(val.as_tuple().digits) > MAX_PORTFOLIO_SIGNIFICAND_DIGITS:
            raise PortfolioResourceLimitError(
                "Market input decimal significand exceeds MAX_PORTFOLIO_SIGNIFICAND_DIGITS."
            )

    def _lookup_context(p_pos: PortfolioPosition) -> LegMarketContext:
        cid = p_pos.position.contract.contract_id
        l_ctx = leg_ctx_map.get(cid)
        if l_ctx is None:
            raise MissingRiskMarketDataError(
                f"Missing LegMarketContext for active contract '{cid}' "
                f"(position '{p_pos.portfolio_position_id}')."
            )
        return l_ctx

    position_details: list[PositionValuationDetail] = []
    strategy_details: list[StrategyValuationDetail] = []

    # Per-asset accumulation buckets (in ordered_asset_ids order for determinism)
    asset_acc: dict[str, dict[str, Decimal]] = {}
    asset_counts: dict[str, tuple[int, int]] = {}  # asset_id -> (strat_cnt, pos_cnt)

    def _init_asset_bucket(asset_id: str) -> None:
        if asset_id not in asset_acc:
            asset_acc[asset_id] = {
                "signed_qty": _ZERO,
                "gross_qty": _ZERO,
                "mv_loc": _ZERO,
                "cf0_loc": _ZERO,
                "gross_notional_base": _ZERO,
                "delta_loc": _ZERO,
                "gamma_loc": _ZERO,
                "theta_loc": _ZERO,
                "vega_loc": _ZERO,
                "rho_loc": _ZERO,
            }
            asset_counts[asset_id] = (0, 0)

    def _accumulate_asset(asset_id: str, scalars: dict[str, Decimal]) -> None:
        _init_asset_bucket(asset_id)
        with _isolated_work_ctx(work_prec, operation="Asset exposure accumulation") as ctx:
            b = asset_acc[asset_id]
            for key in b:
                b[key] = ctx.add(b[key], scalars[key])
        sc, pc = asset_counts[asset_id]
        asset_counts[asset_id] = (sc, pc + 1)

    for p_pos in sorted(active_standalone, key=lambda x: x.portfolio_position_id):
        aid = p_pos.underlying_asset_id
        detail, scalars = _evaluate_active_position(
            p_pos=p_pos,
            spot=spots_by_asset[aid],
            leg_ctx=_lookup_context(p_pos),
            fx_rate=fx_rates_by_currency[p_pos.currency],
            opt_quote=opt_quote_map.get(p_pos.position.contract.contract_id),
            use_observed_quotes=market_snapshot.use_observed_option_quotes,
            price_source=market_snapshot.quote_price_source,
            allow_stale=market_snapshot.allow_stale_inputs,
            max_age_seconds=market_snapshot.max_quote_age_seconds,
            valuation_ts=market_snapshot.valuation_timestamp,
            work_prec=work_prec,
        )
        for fl in detail.estimation_flags:
            _append_unique_flag(global_flags, fl)
        position_details.append(detail)
        _accumulate_asset(aid, scalars)

    for p_strat in sorted(active_strategies, key=lambda x: x.portfolio_strategy_id):
        aid = p_strat.underlying_asset_id
        ccy = p_strat.currency
        fx_rate = fx_rates_by_currency[ccy]
        spot = spots_by_asset[aid]
        leg_details: list[PositionValuationDetail] = []
        leg_scalars_list: list[dict[str, Decimal]] = []
        strat_flags: list[RiskEstimationFlag] = []
        if not p_strat.strategy.has_uniform_expiration:
            _append_unique_flag(strat_flags, RiskEstimationFlag.NON_UNIFORM_EXPIRATION)
        if not p_strat.strategy.has_uniform_multiplier:
            _append_unique_flag(strat_flags, RiskEstimationFlag.NON_UNIFORM_MULTIPLIER)

        for member in p_strat.member_positions:
            l_detail, l_scalars = _evaluate_active_position(
                p_pos=member,
                spot=spot,
                leg_ctx=_lookup_context(member),
                fx_rate=fx_rate,
                opt_quote=opt_quote_map.get(member.position.contract.contract_id),
                use_observed_quotes=market_snapshot.use_observed_option_quotes,
                price_source=market_snapshot.quote_price_source,
                allow_stale=market_snapshot.allow_stale_inputs,
                max_age_seconds=market_snapshot.max_quote_age_seconds,
                valuation_ts=market_snapshot.valuation_timestamp,
                work_prec=work_prec,
            )
            leg_details.append(l_detail)
            leg_scalars_list.append(l_scalars)
            for fl in l_detail.estimation_flags:
                _append_unique_flag(strat_flags, fl)
                _append_unique_flag(global_flags, fl)
            _accumulate_asset(aid, l_scalars)

        sc, pc = asset_counts[aid]
        asset_counts[aid] = (sc + 1, pc)

        with _isolated_work_ctx(work_prec, operation="Strategy valuation aggregation") as ctx:
            s_theo_loc = sum((ls["theo_loc"] for ls in leg_scalars_list), _ZERO)
            s_mv_loc = sum((ls["mv_loc"] for ls in leg_scalars_list), _ZERO)
            s_cf0_loc = sum((ls["cf0_loc"] for ls in leg_scalars_list), _ZERO)
            s_exp_loc = sum((ld.signed_expiry_payoff_local for ld in leg_details), _ZERO)
            s_unr_loc = ctx.add(s_mv_loc, s_cf0_loc)
            s_mv_base = ctx.multiply(s_mv_loc, fx_rate)
            s_unr_base = ctx.multiply(s_unr_loc, fx_rate)
            s_d = sum((ls["delta_loc"] for ls in leg_scalars_list), _ZERO)
            s_g = sum((ls["gamma_loc"] for ls in leg_scalars_list), _ZERO)
            s_t = sum((ls["theta_loc"] for ls in leg_scalars_list), _ZERO)
            s_v = sum((ls["vega_loc"] for ls in leg_scalars_list), _ZERO)
            s_r = sum((ls["rho_loc"] for ls in leg_scalars_list), _ZERO)

        for fl in strat_flags:
            _append_unique_flag(global_flags, fl)

        strategy_details.append(
            StrategyValuationDetail(
                portfolio_strategy_id=p_strat.portfolio_strategy_id,
                strategy_id=p_strat.strategy.strategy_id,
                underlying_asset_id=aid,
                currency=ccy,
                leg_details=tuple(leg_details),
                signed_theoretical_value_local=_round_public_28(s_theo_loc),
                signed_current_market_value_local=_round_public_28(s_mv_loc),
                signed_expiry_payoff_local=_round_public_28(s_exp_loc),
                net_initial_cash_flow_local=_round_public_28(s_cf0_loc),
                unrealized_pnl_local=_round_public_28(s_unr_loc),
                fx_rate_to_base=fx_rate,
                current_market_value_base=_round_public_28(s_mv_base),
                unrealized_pnl_base=_round_public_28(s_unr_base),
                net_delta_local=_round_public_28(s_d),
                net_gamma_local=_round_public_28(s_g),
                net_theta_local=_round_public_28(s_t),
                net_vega_local=_round_public_28(s_v),
                net_rho_local=_round_public_28(s_r),
                estimation_flags=tuple(strat_flags),
            )
        )

    asset_defs = {a.asset_id: a for a in portfolio.assets}
    with _isolated_work_ctx(work_prec, operation="Total gross notional") as ctx:
        total_gross_notional_base = _ZERO
        for b in asset_acc.values():
            total_gross_notional_base = ctx.add(total_gross_notional_base, b["gross_notional_base"])

    asset_exposures: list[PortfolioAssetExposure] = []
    for aid in portfolio.ordered_asset_ids:
        if aid not in asset_acc:
            continue
        b = asset_acc[aid]
        sc, pc = asset_counts[aid]
        asset_def = asset_defs[aid]
        fx_rate = fx_rates_by_currency[asset_def.currency]
        spot = spots_by_asset[aid]

        with _isolated_work_ctx(work_prec, operation=f"Asset '{aid}' base exposure") as ctx:
            mv_base = ctx.multiply(b["mv_loc"], fx_rate)
            unr_loc = ctx.add(b["mv_loc"], b["cf0_loc"])
            unr_base = ctx.multiply(unr_loc, fx_rate)
            dd_base = ctx.multiply(b["delta_loc"], ctx.multiply(spot, fx_rate))
            v_base = ctx.multiply(b["vega_loc"], fx_rate)
            t_base = ctx.multiply(b["theta_loc"], fx_rate)
            r_base = ctx.multiply(b["rho_loc"], fx_rate)
            share = (
                ctx.divide(b["gross_notional_base"], total_gross_notional_base)
                if total_gross_notional_base > _ZERO
                else _ZERO
            )

        asset_exposures.append(
            PortfolioAssetExposure(
                asset_id=aid,
                symbol=asset_def.symbol,
                local_currency=asset_def.currency,
                fx_rate_to_base=fx_rate,
                spot_price=spot,
                active_strategy_count=sc,
                active_position_count=pc,
                net_contract_quantity_signed=_round_public_28(b["signed_qty"]),
                gross_contract_quantity=_round_public_28(b["gross_qty"]),
                market_value_local=_round_public_28(b["mv_loc"]),
                market_value_base=_round_public_28(mv_base),
                net_initial_cash_flow_local=_round_public_28(b["cf0_loc"]),
                unrealized_pnl_base=_round_public_28(unr_base),
                net_delta_local=_round_public_28(b["delta_loc"]),
                net_gamma_local=_round_public_28(b["gamma_loc"]),
                net_theta_local=_round_public_28(b["theta_loc"]),
                net_vega_local=_round_public_28(b["vega_loc"]),
                net_rho_local=_round_public_28(b["rho_loc"]),
                dollar_delta_base=_round_public_28(dd_base),
                vega_base=_round_public_28(v_base),
                theta_base=_round_public_28(t_base),
                rho_base=_round_public_28(r_base),
                gross_notional_concentration_share=_round_public_28(share),
            )
        )

    # Cash & Currency exposures (strictly per unique currency)
    cash_by_currency: dict[str, Decimal] = {}
    with _isolated_work_ctx(work_prec, operation="Cash aggregation") as ctx:
        for cash in portfolio.cash_balances:
            prev = cash_by_currency.get(cash.currency, _ZERO)
            cash_by_currency[cash.currency] = ctx.add(prev, cash.amount)

    opt_loc_by_curr: dict[str, Decimal] = {}
    vega_base_by_curr: dict[str, Decimal] = {}
    theta_base_by_curr: dict[str, Decimal] = {}
    rho_base_by_curr: dict[str, Decimal] = {}
    with _isolated_work_ctx(work_prec, operation="Currency option aggregation") as ctx:
        for ae in asset_exposures:
            c = ae.local_currency
            opt_loc_by_curr[c] = ctx.add(opt_loc_by_curr.get(c, _ZERO), ae.market_value_local)
            vega_base_by_curr[c] = ctx.add(vega_base_by_curr.get(c, _ZERO), ae.vega_base)
            theta_base_by_curr[c] = ctx.add(theta_base_by_curr.get(c, _ZERO), ae.theta_base)
            rho_base_by_curr[c] = ctx.add(rho_base_by_curr.get(c, _ZERO), ae.rho_base)

    currency_exposures: list[PortfolioCurrencyExposure] = []
    for curr in portfolio.active_currencies:
        fx_rate = fx_rates_by_currency[curr]
        opt_loc = opt_loc_by_curr.get(curr, _ZERO)
        cash_loc = cash_by_currency.get(curr, _ZERO)
        with _isolated_work_ctx(work_prec, operation=f"Currency '{curr}' exposure") as ctx:
            tot_loc = ctx.add(opt_loc, cash_loc)
            opt_base = ctx.multiply(opt_loc, fx_rate)
            cash_base = ctx.multiply(cash_loc, fx_rate)
            tot_base = ctx.add(opt_base, cash_base)
            if curr == portfolio.base_currency:
                fx_delta = _ZERO
                fx_1pct = _ZERO
            else:
                fx_delta = tot_loc
                fx_1pct = ctx.multiply(tot_base, _HUNDREDTH)

        currency_exposures.append(
            PortfolioCurrencyExposure(
                currency=curr,
                fx_rate_to_base=fx_rate,
                option_market_value_local=_round_public_28(opt_loc),
                cash_balance_local=_round_public_28(cash_loc),
                total_exposure_local=_round_public_28(tot_loc),
                option_market_value_base=_round_public_28(opt_base),
                cash_balance_base=_round_public_28(cash_base),
                total_exposure_base=_round_public_28(tot_base),
                fx_delta_base_per_unit_fx=_round_public_28(fx_delta),
                fx_one_percent_sensitivity_base=_round_public_28(fx_1pct),
                vega_base=_round_public_28(vega_base_by_curr.get(curr, _ZERO)),
                theta_base=_round_public_28(theta_base_by_curr.get(curr, _ZERO)),
                rho_base=_round_public_28(rho_base_by_curr.get(curr, _ZERO)),
            )
        )

    with _isolated_work_ctx(work_prec, operation="Portfolio valuation totals") as ctx:
        opt_mv_base = sum((ae.market_value_base for ae in asset_exposures), _ZERO)
        cash_mv_base = sum((ce.cash_balance_base for ce in currency_exposures), _ZERO)
        total_equity_base = ctx.add(opt_mv_base, cash_mv_base)
        tot_cf0_base = sum(
            (
                ctx.multiply(ae.net_initial_cash_flow_local, ae.fx_rate_to_base)
                for ae in asset_exposures
            ),
            _ZERO,
        )
        tot_unr_base = ctx.add(opt_mv_base, tot_cf0_base)
        tot_dd = sum((ae.dollar_delta_base for ae in asset_exposures), _ZERO)
        tot_v = sum((ae.vega_base for ae in asset_exposures), _ZERO)
        tot_t = sum((ae.theta_base for ae in asset_exposures), _ZERO)
        tot_r = sum((ae.rho_base for ae in asset_exposures), _ZERO)

    inactive_records = _build_inactive_records(
        portfolio=portfolio,
        settlement_spots=settlement_spots,
        work_prec=work_prec,
    )

    if market_snapshot.use_observed_option_quotes:
        top_basis = OptionMarkBasis.OBSERVED_MARKET_QUOTE
    elif (
        (position_details or strategy_details)
        and RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in global_flags
        and all(
            pd.is_at_expiration
            for pd in [*position_details, *(ld for sd in strategy_details for ld in sd.leg_details)]
        )
    ):
        top_basis = OptionMarkBasis.EXPIRY_SETTLEMENT
    else:
        top_basis = OptionMarkBasis.THEORETICAL_BSM

    assumptions = CalculationAssumptions(
        model_name="PORTFOLIO_MULTI_ASSET_VALUATION",
        day_count_convention="ACT/365",
        compounding_convention="CONTINUOUS",
        volatility_convention="DECIMAL_ANNUALIZED",
        notes=(
            f"mark_basis={top_basis.value}",
            "local_valuation_before_fx=True",
            f"active_positions={portfolio.active_position_count}",
            f"inactive_positions={portfolio.inactive_position_count}",
        ),
    )

    valuation = PortfolioValuation(
        portfolio_id=portfolio.portfolio_id,
        base_currency=portfolio.base_currency,
        valuation_timestamp=market_snapshot.valuation_timestamp,
        active_position_count=portfolio.active_position_count,
        inactive_position_count=portfolio.inactive_position_count,
        option_market_value_base=_round_public_28(opt_mv_base),
        cash_balance_base=_round_public_28(cash_mv_base),
        total_equity_base=_round_public_28(total_equity_base),
        total_net_initial_cash_flow_base=_round_public_28(tot_cf0_base),
        total_unrealized_pnl_base=_round_public_28(tot_unr_base),
        asset_exposures=tuple(asset_exposures),
        currency_exposures=tuple(currency_exposures),
        total_dollar_delta_base=_round_public_28(tot_dd),
        total_vega_base=_round_public_28(tot_v),
        total_theta_base=_round_public_28(tot_t),
        total_rho_base=_round_public_28(tot_r),
        fx_quotes_used=fx_quotes_used,
        estimation_flags=tuple(global_flags),
        assumptions=assumptions,
    )
    return PortfolioValuationResult(
        valuation=valuation,
        option_mark_basis=top_basis,
        position_valuations=tuple(position_details),
        strategy_valuations=tuple(strategy_details),
        inactive_holdings=inactive_records,
        cash_balances=portfolio.cash_balances,
    )


def _check_exact_expiry_boundary(
    *,
    days: Decimal,
    base_time: Decimal,
    contract_id: str,
) -> bool:
    """Compare horizon_calendar_days against 365 * T_0 in 2,050-digit exact precision."""
    exact_ctx = Context(
        prec=_EXACT_COMPARE_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        with localcontext(exact_ctx):
            max_days = _DAYS_PER_YEAR * base_time
            if days > max_days:
                dt_pub = _round_public_28(days / _DAYS_PER_YEAR)
                raise RiskConsistencyError(
                    f"Scenario horizon ({days} calendar days = {dt_pub} yr) exceeds contract "
                    f"'{contract_id}' baseline time_to_expiration ({base_time})."
                )
            return days == max_days
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            "Scenario expiration horizon boundary comparison overflows supported range."
        ) from exc


def _resolve_shocked_spot(
    *,
    base_spot: Decimal,
    asset_shock: AssetScenarioShock | None,
    work_prec: int,
    scenario_id: str,
    asset_id: str,
) -> tuple[Decimal, Decimal]:
    if asset_shock is None:
        return base_spot, _ZERO
    with _isolated_work_ctx(work_prec, operation=f"Spot shock for '{asset_id}'") as ctx:
        if asset_shock.spot_shock_mode == ShockMode.ABSOLUTE:
            d_s = asset_shock.spot_shock_value
            s_new = ctx.add(base_spot, d_s)
        else:
            d_s = ctx.multiply(base_spot, asset_shock.spot_shock_value)
            s_new = ctx.multiply(base_spot, ctx.add(_ONE, asset_shock.spot_shock_value))
    if s_new <= _ZERO:
        raise RiskValidationError(
            f"Scenario '{scenario_id}' produces non-positive shocked spot ({s_new}) "
            f"for asset '{asset_id}'."
        )
    s_pub = _round_public_28(s_new)
    if s_pub <= _ZERO:
        raise RiskValidationError(
            f"Scenario '{scenario_id}' rounds shocked spot to non-positive for asset '{asset_id}'."
        )
    return s_pub, d_s


def _resolve_shocked_fx(
    *,
    base_fx: Decimal,
    fx_shock: FxScenarioShock | None,
    work_prec: int,
    scenario_id: str,
    currency: str,
) -> Decimal:
    if fx_shock is None:
        return base_fx
    with _isolated_work_ctx(work_prec, operation=f"FX shock for '{currency}'") as ctx:
        if fx_shock.fx_shock_mode == ShockMode.ABSOLUTE:
            fx_new = ctx.add(base_fx, fx_shock.fx_shock_value)
        else:
            fx_new = ctx.multiply(base_fx, ctx.add(_ONE, fx_shock.fx_shock_value))
    if fx_new <= _ZERO:
        raise RiskValidationError(
            f"Scenario '{scenario_id}' produces non-positive FX rate ({fx_new}) "
            f"for currency '{currency}'."
        )
    fx_pub = _round_public_28(fx_new)
    if fx_pub <= _ZERO:
        raise RiskValidationError(
            f"Scenario '{scenario_id}' rounds FX rate to non-positive for '{currency}'."
        )
    return fx_pub


def evaluate_portfolio_scenario(
    portfolio: Portfolio,
    market_snapshot: PortfolioMarketSnapshot,
    scenario: PortfolioScenarioSpec,
    *,
    baseline_valuation: PortfolioValuationResult | None = None,
) -> PortfolioScenarioEvaluation:
    """Evaluate a deterministic multi-asset, multi-currency scenario on an active Portfolio.

    Supports both `FULL_REVALUATION` (repricing every active holding in local currency via
    Phase 4 BSM / Phase 2 expiry settlement before FX conversion) and explicit
    `APPROXIMATE_TAYLOR` (second-order local Taylor expansion plus FX translation), preserving
    exact `local + FX + cross == portfolio_mtm_pnl_base` without omitting cross terms.
    """
    with _isolated_work_ctx(operation="Portfolio deterministic scenario evaluation"):
        return _evaluate_portfolio_scenario_impl(
            portfolio, market_snapshot, scenario, baseline_valuation=baseline_valuation
        )


def _evaluate_portfolio_scenario_impl(
    portfolio: Portfolio,
    market_snapshot: PortfolioMarketSnapshot,
    scenario: PortfolioScenarioSpec,
    *,
    baseline_valuation: PortfolioValuationResult | None = None,
) -> PortfolioScenarioEvaluation:
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if not isinstance(scenario, PortfolioScenarioSpec):
        raise PortfolioValidationError("scenario must be a PortfolioScenarioSpec instance.")

    registered_assets = {a.asset_id: a for a in portfolio.assets}
    for ashock in scenario.asset_shocks:
        if ashock.asset_id not in registered_assets:
            raise PortfolioConsistencyError(
                f"Scenario asset_shock references unregistered asset_id '{ashock.asset_id}'."
            )

    active_currencies_set = set(portfolio.active_currencies)
    known_currencies = active_currencies_set | {a.currency for a in portfolio.assets}
    for fshock in scenario.fx_shocks:
        if fshock.currency == portfolio.base_currency:
            raise PortfolioConsistencyError(
                f"Scenario '{scenario.scenario_id}' cannot apply FX shock to portfolio "
                f"base_currency '{portfolio.base_currency}'."
            )
        if fshock.currency not in active_currencies_set:
            raise PortfolioConsistencyError(
                f"Scenario '{scenario.scenario_id}' fx_shock references inactive currency "
                f"'{fshock.currency}'."
            )
    for rshock in scenario.rate_shocks:
        if rshock.currency not in known_currencies:
            raise PortfolioConsistencyError(
                f"Scenario '{scenario.scenario_id}' rate_shock references unused currency "
                f"'{rshock.currency}'."
            )

    base_res = (
        baseline_valuation
        if baseline_valuation is not None
        else value_portfolio(portfolio, market_snapshot)
    )
    if not isinstance(base_res, PortfolioValuationResult):
        raise PortfolioValidationError(
            "baseline_valuation must be a PortfolioValuationResult instance or None."
        )
    if base_res.valuation.portfolio_id != portfolio.portfolio_id:
        raise PortfolioConsistencyError(
            "baseline_valuation.valuation.portfolio_id does not match portfolio.portfolio_id."
        )
    if base_res.valuation.valuation_timestamp != market_snapshot.valuation_timestamp:
        raise PortfolioConsistencyError(
            "baseline_valuation timestamp conflicts with market_snapshot.valuation_timestamp."
        )
    if base_res.valuation.active_position_count != portfolio.active_position_count:
        raise PortfolioConsistencyError(
            "baseline_valuation active_position_count conflicts with portfolio."
        )

    asset_shock_map = {s.asset_id: s for s in scenario.asset_shocks}
    rate_shock_map = {s.currency: s for s in scenario.rate_shocks}
    fx_shock_map = {s.currency: s for s in scenario.fx_shocks}

    leg_ctx_map = {ctx.contract_id: ctx for ctx in market_snapshot.leg_contexts}
    asset_spots = {ae.asset_id: ae.spot_price for ae in base_res.valuation.asset_exposures}
    fx_base_map: dict[str, Decimal] = {portfolio.base_currency: _ONE}
    for fx_q in base_res.valuation.fx_quotes_used:
        fx_base_map[fx_q.base_currency] = fx_q.rate

    work_prec = max(
        _WORK_PRECISION_FLOOR,
        _invariant_precision(
            scenario.horizon_calendar_days,
            scenario.liquidity_slippage_penalty_base,
            *asset_spots.values(),
            *fx_base_map.values(),
        ),
    )

    shocked_spots: dict[str, Decimal] = {}
    spot_deltas: dict[str, Decimal] = {}
    for aid, base_spot in asset_spots.items():
        s_sh, d_s = _resolve_shocked_spot(
            base_spot=base_spot,
            asset_shock=asset_shock_map.get(aid),
            work_prec=work_prec,
            scenario_id=scenario.scenario_id,
            asset_id=aid,
        )
        shocked_spots[aid] = s_sh
        spot_deltas[aid] = d_s

    fx_shocked_map: dict[str, Decimal] = {portfolio.base_currency: _ONE}
    for curr in portfolio.active_currencies:
        if curr == portfolio.base_currency:
            continue
        fx_shocked_map[curr] = _resolve_shocked_fx(
            base_fx=fx_base_map[curr],
            fx_shock=fx_shock_map.get(curr),
            work_prec=work_prec,
            scenario_id=scenario.scenario_id,
            currency=curr,
        )

    scen_flags: list[RiskEstimationFlag] = list(base_res.valuation.estimation_flags)
    is_taylor = scenario.valuation_method == PortfolioValuationMethod.APPROXIMATE_TAYLOR
    if is_taylor:
        _append_unique_flag(scen_flags, RiskEstimationFlag.TAYLOR_CROSS_TERMS_OMITTED)

    def _eval_position_scenario(
        pos_detail: PositionValuationDetail,
        p_pos: PortfolioPosition,
    ) -> tuple[PortfolioScenarioPositionOutcome, dict[str, Decimal]]:
        aid = pos_detail.underlying_asset_id
        ccy = pos_detail.currency
        l_ctx = leg_ctx_map[pos_detail.contract_id]
        ashock = asset_shock_map.get(aid)
        rshock = rate_shock_map.get(ccy)

        days = scenario.horizon_calendar_days
        is_settled = _check_exact_expiry_boundary(
            days=days,
            base_time=l_ctx.time_to_expiration,
            contract_id=pos_detail.contract_id,
        )
        if is_settled:
            _append_unique_flag(scen_flags, RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)

        with _isolated_work_ctx(work_prec, operation="Scenario parameter transform") as ctx:
            if ashock is None:
                d_vol = _ZERO
                vol_s = l_ctx.volatility
            elif ashock.vol_shock_mode == ShockMode.ABSOLUTE:
                d_vol = ashock.vol_shock_value
                vol_s = ctx.add(l_ctx.volatility, d_vol)
            else:
                d_vol = ctx.multiply(l_ctx.volatility, ashock.vol_shock_value)
                vol_s = ctx.multiply(l_ctx.volatility, ctx.add(_ONE, ashock.vol_shock_value))

            if vol_s < _ZERO:
                raise RiskValidationError(
                    f"Scenario '{scenario.scenario_id}' produces negative volatility ({vol_s}) "
                    f"on contract '{pos_detail.contract_id}'."
                )

            if rshock is None:
                d_rate = _ZERO
                r_s = l_ctx.risk_free_rate
            elif rshock.rate_shock_unit == RateShockUnit.BASIS_POINTS:
                d_rate = ctx.divide(rshock.rate_shock_value, _BPS_DIVISOR)
                r_s = ctx.add(l_ctx.risk_free_rate, d_rate)
            else:
                d_rate = rshock.rate_shock_value
                r_s = ctx.add(l_ctx.risk_free_rate, d_rate)

            dt_yr = ctx.divide(days, _DAYS_PER_YEAR)
            t_rem = _ZERO if is_settled else ctx.subtract(l_ctx.time_to_expiration, dt_yr)

        v0_loc = pos_detail.signed_theoretical_value_local
        fx0 = pos_detail.fx_rate_to_base
        fxs = fx_shocked_map[ccy]

        if is_taylor:
            if l_ctx.time_to_expiration <= _ZERO or l_ctx.volatility <= _ZERO:
                raise RiskValidationError(
                    f"APPROXIMATE_TAYLOR scenario requires T > 0 and vol > 0 for contract "
                    f"'{pos_detail.contract_id}'."
                )
            with _isolated_work_ctx(work_prec, operation="Position Taylor P&L") as ctx:
                d_s = spot_deltas[aid]
                pnl_loc_w = ctx.add(
                    ctx.multiply(pos_detail.delta_local, d_s),
                    ctx.add(
                        ctx.multiply(
                            _HALF, ctx.multiply(pos_detail.gamma_local, ctx.multiply(d_s, d_s))
                        ),
                        ctx.add(
                            ctx.multiply(pos_detail.vega_local, d_vol),
                            ctx.add(
                                ctx.multiply(pos_detail.theta_local, dt_yr),
                                ctx.multiply(pos_detail.rho_local, d_rate),
                            ),
                        ),
                    ),
                )
                v1_loc_w = ctx.add(v0_loc, pnl_loc_w)
        else:
            opt_pos = p_pos.position
            dir_sign = (
                Decimal("1") if opt_pos.direction == PositionDirection.LONG else Decimal("-1")
            )
            if is_settled:
                v1_loc_w = calculate_contract_expiry_payoff(
                    contract=opt_pos.contract,
                    expiry_price=shocked_spots[aid],
                    quantity=opt_pos.quantity,
                    direction=opt_pos.direction,
                )
            else:
                u1 = calculate_bsm_contract_price(
                    contract=opt_pos.contract,
                    spot_price=shocked_spots[aid],
                    time_to_expiration=t_rem,
                    risk_free_rate=r_s,
                    volatility=vol_s,
                ).theoretical_price
                with _isolated_work_ctx(work_prec, operation="Position shocked BSM scaling") as ctx:
                    v1_loc_w = ctx.multiply(
                        dir_sign,
                        ctx.multiply(
                            opt_pos.quantity, ctx.multiply(opt_pos.contract.multiplier, u1)
                        ),
                    )
            with _isolated_work_ctx(work_prec, operation="Position local scenario P&L") as ctx:
                pnl_loc_w = ctx.subtract(v1_loc_w, v0_loc)

        with _isolated_work_ctx(work_prec, operation="Position FX translation") as ctx:
            v0_base_w = ctx.multiply(v0_loc, fx0)
            v1_base_w = ctx.multiply(v1_loc_w, fxs)
            tot_pnl_base_w = ctx.subtract(v1_base_w, v0_base_w)

        outcome = PortfolioScenarioPositionOutcome(
            portfolio_position_id=pos_detail.portfolio_position_id,
            option_position_id=pos_detail.option_position_id,
            parent_strategy_id=pos_detail.parent_strategy_id,
            contract_id=pos_detail.contract_id,
            underlying_asset_id=aid,
            currency=ccy,
            valuation_method=scenario.valuation_method,
            settled_at_expiry=is_settled,
            baseline_value_local=_round_public_28(v0_loc),
            shocked_value_local=_round_public_28(v1_loc_w),
            local_pnl=_round_public_28(pnl_loc_w),
            fx_rate_baseline=fx0,
            fx_rate_shocked=fxs,
            baseline_value_base=_round_public_28(v0_base_w),
            shocked_value_base=_round_public_28(v1_base_w),
            total_pnl_base=_round_public_28(tot_pnl_base_w),
        )
        return outcome, {
            "v0_loc": v0_loc,
            "v1_loc": v1_loc_w,
            "pnl_loc": pnl_loc_w,
            "v0_base": v0_base_w,
            "v1_base": v1_base_w,
            "tot_pnl_base": tot_pnl_base_w,
        }

    # Index active PortfolioPosition objects directly for O(1) lookup without double counting
    standalone_pos_map = {p.portfolio_position_id: p for p in portfolio.active_standalone_positions}
    strat_map = {s.portfolio_strategy_id: s for s in portfolio.active_strategies}

    pos_outcomes: list[PortfolioScenarioPositionOutcome] = []
    strat_outcomes: list[PortfolioScenarioStrategyOutcome] = []
    asset_scen_acc: dict[str, dict[str, Decimal]] = {}

    def _add_asset_scen(aid: str, sc_dict: dict[str, Decimal]) -> None:
        if aid not in asset_scen_acc:
            asset_scen_acc[aid] = dict.fromkeys(sc_dict, _ZERO)
        with _isolated_work_ctx(work_prec, operation="Asset scenario accumulation") as ctx:
            for k, val in sc_dict.items():
                asset_scen_acc[aid][k] = ctx.add(asset_scen_acc[aid][k], val)

    for pd in base_res.position_valuations:
        outcome, sc_w = _eval_position_scenario(pd, standalone_pos_map[pd.portfolio_position_id])
        pos_outcomes.append(outcome)
        _add_asset_scen(pd.underlying_asset_id, sc_w)

    for sd in base_res.strategy_valuations:
        p_strat = strat_map[sd.portfolio_strategy_id]
        member_by_id = {m.portfolio_position_id: m for m in p_strat.member_positions}
        leg_outs: list[PortfolioScenarioPositionOutcome] = []
        leg_sc_list: list[dict[str, Decimal]] = []
        for ld in sd.leg_details:
            l_out, l_sc = _eval_position_scenario(ld, member_by_id[ld.portfolio_position_id])
            leg_outs.append(l_out)
            leg_sc_list.append(l_sc)
            _add_asset_scen(ld.underlying_asset_id, l_sc)

        with _isolated_work_ctx(work_prec, operation="Strategy scenario sum") as ctx:
            sv0_loc = sum((x["v0_loc"] for x in leg_sc_list), _ZERO)
            sv1_loc = sum((x["v1_loc"] for x in leg_sc_list), _ZERO)
            spnl_loc = sum((x["pnl_loc"] for x in leg_sc_list), _ZERO)
            sv0_base = sum((x["v0_base"] for x in leg_sc_list), _ZERO)
            sv1_base = sum((x["v1_base"] for x in leg_sc_list), _ZERO)
            stot_base = ctx.subtract(sv1_base, sv0_base)

        strat_outcomes.append(
            PortfolioScenarioStrategyOutcome(
                portfolio_strategy_id=sd.portfolio_strategy_id,
                strategy_id=sd.strategy_id,
                underlying_asset_id=sd.underlying_asset_id,
                currency=sd.currency,
                valuation_method=scenario.valuation_method,
                leg_outcomes=tuple(leg_outs),
                baseline_value_local=_round_public_28(sv0_loc),
                shocked_value_local=_round_public_28(sv1_loc),
                local_pnl=_round_public_28(spnl_loc),
                fx_rate_baseline=sd.fx_rate_to_base,
                fx_rate_shocked=fx_shocked_map[sd.currency],
                baseline_value_base=_round_public_28(sv0_base),
                shocked_value_base=_round_public_28(sv1_base),
                total_pnl_base=_round_public_28(stot_base),
            )
        )

    asset_outcomes: list[PortfolioScenarioAssetOutcome] = []
    opt_v0_loc_by_curr: dict[str, Decimal] = {}
    opt_v1_loc_by_curr: dict[str, Decimal] = {}
    with _isolated_work_ctx(work_prec, operation="Asset scenario decomposition") as ctx:
        for ae in base_res.valuation.asset_exposures:
            aid = ae.asset_id
            b = asset_scen_acc[aid]
            fx0 = ae.fx_rate_to_base
            fxs = fx_shocked_map[ae.local_currency]
            dfx = ctx.subtract(fxs, fx0)
            v0_l = b["v0_loc"]
            v1_l = b["v1_loc"]
            dv_l = b["pnl_loc"]
            loc_in_base = ctx.multiply(fx0, dv_l)
            fx_tr = ctx.multiply(dfx, v0_l)
            fx_cr = ctx.multiply(dfx, dv_l)
            tot_b = ctx.add(loc_in_base, ctx.add(fx_tr, fx_cr))

            opt_v0_loc_by_curr[ae.local_currency] = ctx.add(
                opt_v0_loc_by_curr.get(ae.local_currency, _ZERO), v0_l
            )
            opt_v1_loc_by_curr[ae.local_currency] = ctx.add(
                opt_v1_loc_by_curr.get(ae.local_currency, _ZERO), v1_l
            )
            asset_outcomes.append(
                PortfolioScenarioAssetOutcome(
                    asset_id=aid,
                    symbol=ae.symbol,
                    local_currency=ae.local_currency,
                    valuation_method=scenario.valuation_method,
                    baseline_spot=ae.spot_price,
                    shocked_spot=shocked_spots[aid],
                    fx_rate_baseline=fx0,
                    fx_rate_shocked=fxs,
                    baseline_value_local=_round_public_28(v0_l),
                    shocked_value_local=_round_public_28(v1_l),
                    local_pnl=_round_public_28(dv_l),
                    baseline_value_base=_round_public_28(b["v0_base"]),
                    shocked_value_base=_round_public_28(b["v1_base"]),
                    total_pnl_base=_round_public_28(tot_b),
                    local_mtm_pnl_in_base=_round_public_28(loc_in_base),
                    fx_translation_pnl_base=_round_public_28(fx_tr),
                    fx_mtm_cross_pnl_base=_round_public_28(fx_cr),
                )
            )

    cash_by_curr: dict[str, Decimal] = {}
    with _isolated_work_ctx(work_prec, operation="Scenario cash lookup") as ctx:
        for cash in portfolio.cash_balances:
            cash_by_curr[cash.currency] = ctx.add(
                cash_by_curr.get(cash.currency, _ZERO), cash.amount
            )

    currency_outcomes: list[PortfolioScenarioCurrencyOutcome] = []
    tot_eq0_w = _ZERO
    tot_eq1_w = _ZERO
    tot_loc_base_w = _ZERO
    tot_fx_tr_w = _ZERO
    tot_fx_cr_w = _ZERO

    with _isolated_work_ctx(work_prec, operation="Currency scenario decomposition") as ctx:
        for c in portfolio.active_currencies:
            fx0 = fx_base_map[c]
            fxs = fx_shocked_map[c]
            dfx = ctx.subtract(fxs, fx0)
            o0 = opt_v0_loc_by_curr.get(c, _ZERO)
            o1 = opt_v1_loc_by_curr.get(c, _ZERO)
            cash_l = cash_by_curr.get(c, _ZERO)
            t0_l = ctx.add(o0, cash_l)
            t1_l = ctx.add(o1, cash_l)
            dv_l = ctx.subtract(t1_l, t0_l)

            t0_b = ctx.multiply(fx0, t0_l)
            t1_b = ctx.multiply(fxs, t1_l)
            loc_b = ctx.multiply(fx0, dv_l)
            fx_b = ctx.multiply(dfx, t0_l)
            cr_b = ctx.multiply(dfx, dv_l)
            pnl_b = ctx.add(loc_b, ctx.add(fx_b, cr_b))

            tot_eq0_w = ctx.add(tot_eq0_w, t0_b)
            tot_eq1_w = ctx.add(tot_eq1_w, t1_b)
            tot_loc_base_w = ctx.add(tot_loc_base_w, loc_b)
            tot_fx_tr_w = ctx.add(tot_fx_tr_w, fx_b)
            tot_fx_cr_w = ctx.add(tot_fx_cr_w, cr_b)

            currency_outcomes.append(
                PortfolioScenarioCurrencyOutcome(
                    currency=c,
                    fx_rate_baseline=fx0,
                    fx_rate_shocked=fxs,
                    option_baseline_local=_round_public_28(o0),
                    option_shocked_local=_round_public_28(o1),
                    cash_balance_local=_round_public_28(cash_l),
                    total_baseline_local=_round_public_28(t0_l),
                    total_shocked_local=_round_public_28(t1_l),
                    local_pnl=_round_public_28(dv_l),
                    total_baseline_base=_round_public_28(t0_b),
                    total_shocked_base=_round_public_28(t1_b),
                    total_pnl_base=_round_public_28(pnl_b),
                    local_mtm_pnl_in_base=_round_public_28(loc_b),
                    fx_translation_pnl_base=_round_public_28(fx_b),
                    fx_mtm_cross_pnl_base=_round_public_28(cr_b),
                )
            )

        mtm_pnl_w = ctx.add(tot_loc_base_w, ctx.add(tot_fx_tr_w, tot_fx_cr_w))
        stressed_pnl_w = ctx.subtract(mtm_pnl_w, scenario.liquidity_slippage_penalty_base)

    model_label = (
        "PORTFOLIO_SCENARIO_APPROXIMATE_TAYLOR"
        if is_taylor
        else "PORTFOLIO_SCENARIO_FULL_REVALUATION"
    )
    assumptions = CalculationAssumptions(
        model_name=model_label,
        day_count_convention="ACT/365",
        compounding_convention="CONTINUOUS",
        volatility_convention="DECIMAL_ANNUALIZED",
        notes=(
            f"valuation_method={scenario.valuation_method.value}",
            "local_valuation_before_fx=True",
            "fx_cross_term_preserved=True",
        ),
    )

    scenario_result = PortfolioScenarioResult(
        scenario_id=scenario.scenario_id,
        portfolio_id=portfolio.portfolio_id,
        base_currency=portfolio.base_currency,
        scenario_kind=scenario.scenario_kind,
        has_statistical_probability=scenario.has_statistical_probability,
        baseline_total_equity_base=_round_public_28(tot_eq0_w),
        shocked_total_equity_base=_round_public_28(tot_eq1_w),
        portfolio_mtm_pnl_base=_round_public_28(mtm_pnl_w),
        local_mtm_pnl_in_base=_round_public_28(tot_loc_base_w),
        fx_translation_pnl_base=_round_public_28(tot_fx_tr_w),
        fx_mtm_cross_pnl_base=_round_public_28(tot_fx_cr_w),
        liquidity_slippage_penalty_base=scenario.liquidity_slippage_penalty_base,
        total_stressed_pnl_base=_round_public_28(stressed_pnl_w),
        estimation_flags=tuple(scen_flags),
        assumptions=assumptions,
    )

    return PortfolioScenarioEvaluation(
        scenario_result=scenario_result,
        valuation_method=scenario.valuation_method,
        position_outcomes=tuple(pos_outcomes),
        strategy_outcomes=tuple(strat_outcomes),
        asset_outcomes=tuple(asset_outcomes),
        currency_outcomes=tuple(currency_outcomes),
        omitted_cross_terms=CANONICAL_OMITTED_CROSS_TERMS if is_taylor else (),
        approximation_note=_TAYLOR_APPROX_NOTE if is_taylor else None,
        estimation_flags=tuple(scen_flags),
        assumptions=assumptions,
    )


def evaluate_portfolio_scenario_batch(
    portfolio: Portfolio,
    market_snapshot: PortfolioMarketSnapshot,
    scenarios: Sequence[PortfolioScenarioSpec],
) -> tuple[PortfolioScenarioEvaluation, ...]:
    """Deterministically evaluate a bounded batch of multi-asset portfolio scenarios."""
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if isinstance(scenarios, (str, bytes, bytearray)) or not isinstance(scenarios, Sequence):
        raise PortfolioValidationError("scenarios must be a sequence of PortfolioScenarioSpec.")
    scen_list = tuple(scenarios)
    if not scen_list:
        raise PortfolioValidationError("scenarios sequence cannot be empty.")
    if len(scen_list) > MAX_PORTFOLIO_SCENARIO_POINTS:
        raise PortfolioResourceLimitError(
            f"Scenario count ({len(scen_list)}) exceeds MAX_PORTFOLIO_SCENARIO_POINTS "
            f"({MAX_PORTFOLIO_SCENARIO_POINTS})."
        )
    seen_ids: set[str] = set()
    for idx, sc in enumerate(scen_list):
        if not isinstance(sc, PortfolioScenarioSpec):
            raise PortfolioValidationError(
                f"scenarios[{idx}] must be a PortfolioScenarioSpec instance."
            )
        if sc.scenario_id in seen_ids:
            raise PortfolioConsistencyError(f"Duplicate scenario_id '{sc.scenario_id}' in batch.")
        seen_ids.add(sc.scenario_id)

    reval_ops = len(scen_list) * max(1, portfolio.active_position_count)
    if reval_ops > MAX_PORTFOLIO_SCENARIO_REVAL_OPS:
        raise PortfolioResourceLimitError(
            f"Batch scenario revaluation ops ({reval_ops}) exceeds "
            f"MAX_PORTFOLIO_SCENARIO_REVAL_OPS ({MAX_PORTFOLIO_SCENARIO_REVAL_OPS})."
        )

    with _isolated_work_ctx(operation="Portfolio scenario batch evaluation"):
        baseline = value_portfolio(portfolio, market_snapshot)
        return tuple(
            evaluate_portfolio_scenario(portfolio, market_snapshot, sc, baseline_valuation=baseline)
            for sc in scen_list
        )


def build_portfolio_scenario_from_factor_shocks(
    portfolio: Portfolio,
    *,
    scenario_id: str,
    factor_shocks: Mapping[RiskFactorKey, Decimal | int | str],
    scenario_kind: PortfolioScenarioKind = PortfolioScenarioKind.DETERMINISTIC_SHOCK,
    valuation_method: PortfolioValuationMethod = PortfolioValuationMethod.FULL_REVALUATION,
    horizon_calendar_days: Decimal | int | str = Decimal("0"),
    liquidity_slippage_penalty_base: Decimal | int | str = Decimal("0.00"),
) -> PortfolioScenarioSpec:
    """Convert Phase 9.3 `RiskFactorKey` shocks into a validated `PortfolioScenarioSpec`.

    Preserves exact Phase 9.3 units:
    - `SPOT_LOG_RETURN` ($r_S$) -> multiplicative spot change $e^{r_S} - 1$ (`ShockMode.RELATIVE`)
    - `IMPLIED_VOL_CHANGE` ($\\Delta\\sigma$) -> parallel additive shift (`ShockMode.ABSOLUTE`)
    - `INTEREST_RATE_CHANGE` ($\\Delta r$) -> additive decimal rate shift (`RateShockUnit.DECIMAL`)
    - `FX_LOG_RETURN` ($r_{FX}$) -> multiplicative FX change $e^{r_{FX}} - 1$ (`RELATIVE`),
      requiring `quote_currency == portfolio.base_currency`.
    """
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(factor_shocks, Mapping):
        raise PortfolioValidationError("factor_shocks must be a Mapping[RiskFactorKey, Decimal].")
    try:
        horizon_days_dec = coerce_strict_decimal(horizon_calendar_days, "horizon_calendar_days")
        slippage_dec = coerce_strict_decimal(
            liquidity_slippage_penalty_base, "liquidity_slippage_penalty_base"
        )
    except ValueError as exc:
        raise PortfolioValidationError(str(exc)) from exc

    spot_shocks: dict[str, Decimal] = {}
    vol_shocks: dict[str, Decimal] = {}
    rate_shocks: dict[str, Decimal] = {}
    fx_shocks: dict[str, Decimal] = {}

    for key, raw_val in factor_shocks.items():
        if not isinstance(key, RiskFactorKey):
            raise PortfolioValidationError("All keys in factor_shocks must be RiskFactorKey.")
        if key.tenor_bucket is not None:
            raise PortfolioValidationError(
                f"Term-structure factor '{key.label}' with tenor_bucket is not supported by "
                "parallel scenario mapping without explicit contract tenor routing."
            )
        try:
            val = coerce_strict_decimal(raw_val, key.label)
        except ValueError as exc:
            raise PortfolioValidationError(str(exc)) from exc
        if len(val.as_tuple().digits) > MAX_PORTFOLIO_SIGNIFICAND_DIGITS:
            raise PortfolioResourceLimitError(
                f"Factor shock '{key.label}' exceeds MAX_PORTFOLIO_SIGNIFICAND_DIGITS."
            )

        if key.factor_type == RiskFactorType.SPOT_LOG_RETURN:
            asset_ccys = {a.asset_id: a.currency for a in portfolio.assets}
            if (
                key.target_id in asset_ccys
                and key.quote_currency is not None
                and key.quote_currency != asset_ccys[key.target_id]
            ):
                raise CurrencyMismatchError(
                    f"Spot factor '{key.label}' quote_currency '{key.quote_currency}' conflicts "
                    f"with asset currency '{asset_ccys[key.target_id]}'."
                )
            if key.target_id in spot_shocks:
                raise PortfolioConsistencyError(f"Duplicate SPOT factor for '{key.target_id}'.")
            with _isolated_work_ctx(operation="Log-return spot conversion") as ctx:
                rel = _round_public_28(ctx.subtract(_exp_working(val), _ONE))
            spot_shocks[key.target_id] = rel
        elif key.factor_type == RiskFactorType.IMPLIED_VOL_CHANGE:
            if key.target_id in vol_shocks:
                raise PortfolioConsistencyError(f"Duplicate IV factor for '{key.target_id}'.")
            vol_shocks[key.target_id] = _round_public_28(val)
        elif key.factor_type == RiskFactorType.INTEREST_RATE_CHANGE:
            if key.target_id in rate_shocks:
                raise PortfolioConsistencyError(f"Duplicate RATE factor for '{key.target_id}'.")
            rate_shocks[key.target_id] = _round_public_28(val)
        else:
            # FX_LOG_RETURN
            if key.quote_currency != portfolio.base_currency:
                raise CurrencyMismatchError(
                    f"FX factor '{key.label}' quote_currency '{key.quote_currency}' does not "
                    f"match portfolio base_currency '{portfolio.base_currency}'."
                )
            if key.target_id in fx_shocks:
                raise PortfolioConsistencyError(f"Duplicate FX factor for '{key.target_id}'.")
            with _isolated_work_ctx(operation="Log-return FX conversion") as ctx:
                rel = _round_public_28(ctx.subtract(_exp_working(val), _ONE))
            fx_shocks[key.target_id] = rel

    asset_ids_to_build = sorted(set(spot_shocks.keys()) | set(vol_shocks.keys()))
    asset_shock_objs = tuple(
        AssetScenarioShock(
            asset_id=aid,
            spot_shock_value=spot_shocks.get(aid, _ZERO),
            spot_shock_mode=ShockMode.RELATIVE,
            vol_shock_value=vol_shocks.get(aid, _ZERO),
            vol_shock_mode=ShockMode.ABSOLUTE,
        )
        for aid in asset_ids_to_build
    )
    rate_shock_objs = tuple(
        CurrencyRateScenarioShock(
            currency=ccy,
            rate_shock_value=rate_shocks[ccy],
            rate_shock_unit=RateShockUnit.DECIMAL,
        )
        for ccy in sorted(rate_shocks.keys())
    )
    fx_shock_objs = tuple(
        FxScenarioShock(
            currency=ccy,
            fx_shock_value=fx_shocks[ccy],
            fx_shock_mode=ShockMode.RELATIVE,
        )
        for ccy in sorted(fx_shocks.keys())
    )

    return PortfolioScenarioSpec(
        scenario_id=scenario_id,
        scenario_kind=scenario_kind,
        has_statistical_probability=False,
        valuation_method=valuation_method,
        horizon_calendar_days=horizon_days_dec,
        asset_shocks=asset_shock_objs,
        rate_shocks=rate_shock_objs,
        fx_shocks=fx_shock_objs,
        liquidity_slippage_penalty_base=slippage_dec,
    )


def calculate_portfolio_historical_var_es(
    portfolio: Portfolio,
    *,
    market_snapshot: PortfolioMarketSnapshot,
    aligned_returns: AlignedFactorReturns,
    config: PortfolioHistoricalVarConfig,
) -> PortfolioRiskRunResult:
    """Calculate multi-asset, multi-currency Historical Simulation Portfolio VaR & ES.

    Evaluates exact forward MTM losses `L = V_0 - V_h` across aligned historical factor
    returns, translating local BSM / expiry-settlement values to `portfolio.base_currency`
    under scenario FX shocks and computing exact tie-averaged Euler Component ES,
    Component VaR, Incremental VaR/ES, and diversification analytics.
    """
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if not isinstance(aligned_returns, AlignedFactorReturns):
        raise RiskValidationError("aligned_returns must be an AlignedFactorReturns instance.")
    if not isinstance(config, PortfolioHistoricalVarConfig):
        raise RiskValidationError("config must be a PortfolioHistoricalVarConfig instance.")

    with _isolated_work_ctx(operation="Portfolio Historical VaR/ES calculation"):
        base_val_res = value_portfolio(portfolio, market_snapshot)
        return run_portfolio_historical_var_es(
            portfolio=portfolio,
            snapshot=market_snapshot,
            base_val_res=base_val_res,
            aligned_returns=aligned_returns,
            config=config,
        )


def calculate_portfolio_parametric_delta_normal_var_es(
    portfolio: Portfolio,
    *,
    market_snapshot: PortfolioMarketSnapshot,
    covariance_spec: CovarianceMatrixSpec,
    config: PortfolioParametricVarConfig,
) -> PortfolioRiskRunResult:
    """Calculate multi-factor Parametric Delta-Normal Portfolio VaR, ES, and Euler attribution.

    Constructs canonical factor sensitivities `g` in `portfolio.base_currency` (equity spot
    dollar-delta, foreign-currency FX delta, plus optional Vega/Rho exposures when included in
    `covariance_spec`), validates PSD covariance structure, and computes exact analytical
    Euler Component VaR/ES, marginal derivatives, standalone risk, and leave-one-out
    Incremental VaR/ES.
    """
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if not isinstance(covariance_spec, CovarianceMatrixSpec):
        raise RiskValidationError("covariance_spec must be a CovarianceMatrixSpec instance.")
    if not isinstance(config, PortfolioParametricVarConfig):
        raise RiskValidationError("config must be a PortfolioParametricVarConfig instance.")

    with _isolated_work_ctx(operation="Portfolio Parametric Delta-Normal VaR/ES calculation"):
        base_val_res = value_portfolio(portfolio, market_snapshot)
        return run_portfolio_parametric_delta_normal_var_es(
            portfolio=portfolio,
            snapshot=market_snapshot,
            base_val_res=base_val_res,
            covariance_spec=covariance_spec,
            config=config,
        )


def calculate_portfolio_monte_carlo_var_es(
    portfolio: Portfolio,
    *,
    market_snapshot: PortfolioMarketSnapshot,
    covariance_spec: CovarianceMatrixSpec,
    config: PortfolioMonteCarloConfig,
) -> PortfolioRiskRunResult:
    """Calculate correlated Multi-Factor GBM Portfolio Monte Carlo VaR, ES, and attribution.

    Uses Phase 9.3 Complete-Pivoted Cholesky (`B B^T == Sigma`), Phase 8.5 deterministic
    dyadic uniforms and antithetic variates, and chronological portfolio-wide expiry event
    stepping with local cash compounding prior to terminal FX translation.
    """
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if not isinstance(covariance_spec, CovarianceMatrixSpec):
        raise RiskValidationError("covariance_spec must be a CovarianceMatrixSpec instance.")
    if not isinstance(config, PortfolioMonteCarloConfig):
        raise RiskValidationError("config must be a PortfolioMonteCarloConfig instance.")

    with _isolated_work_ctx(operation="Portfolio Monte Carlo VaR/ES calculation"):
        base_val_res = value_portfolio(portfolio, market_snapshot)
        return run_portfolio_monte_carlo_var_es(
            portfolio=portfolio,
            snapshot=market_snapshot,
            base_val_res=base_val_res,
            covariance_spec=covariance_spec,
            config=config,
        )


def build_historical_crisis_scenario(
    *,
    scenario_id: str,
    name: str,
    crisis_name: str,
    crisis_start_date: object,
    crisis_end_date: object,
    source: str,
    factor_shocks: Sequence[StressFactorShock],
    source_data_quality: DataQualityStatus = DataQualityStatus.VALID,
    omitted_market_factors: Sequence[RiskFactorKey] = (),
    horizon_calendar_days: Decimal | int | str = Decimal("0"),
    liquidity_slippage_penalty_base: Decimal | int | str = Decimal("0.00"),
    include_cash_in_fx_risk: bool = True,
    allow_unused_factors: bool = True,
) -> PortfolioStressScenario:
    """Construct a validated HISTORICAL replay scenario from explicit observed factor shocks."""
    with _isolated_work_ctx(operation="Build historical crisis scenario"):
        if isinstance(factor_shocks, (str, bytes, bytearray)) or not isinstance(
            factor_shocks, Sequence
        ):
            raise PortfolioValidationError("factor_shocks must be a sequence of StressFactorShock.")
        metadata = HistoricalCrisisMetadata(
            crisis_name=crisis_name,
            crisis_start_date=crisis_start_date,  # type: ignore[arg-type]
            crisis_end_date=crisis_end_date,  # type: ignore[arg-type]
            source=source,
            source_data_quality=source_data_quality,
            omitted_market_factors=tuple(omitted_market_factors),
        )
        assumptions = StressScenarioAssumptions(
            valuation_method=PortfolioValuationMethod.FULL_REVALUATION,
            horizon_calendar_days=coerce_strict_decimal(
                horizon_calendar_days, "horizon_calendar_days"
            ),
            liquidity_slippage_penalty_base=coerce_strict_decimal(
                liquidity_slippage_penalty_base, "liquidity_slippage_penalty_base"
            ),
            include_cash_in_fx_risk=include_cash_in_fx_risk,
            allow_unused_factors=allow_unused_factors,
        )
        return PortfolioStressScenario(
            scenario_id=scenario_id,
            name=name,
            category=StressScenarioCategory.HISTORICAL,
            factor_shocks=tuple(factor_shocks),
            assumptions=assumptions,
            historical_metadata=metadata,
            has_statistical_probability=False,
        )


def build_historical_crisis_scenario_from_returns(
    aligned_returns: AlignedFactorReturns,
    *,
    scenario_id: str,
    name: str,
    crisis_name: str,
    source: str,
    start_period_index: int = 0,
    end_period_index: int | None = None,
    omitted_market_factors: Sequence[RiskFactorKey] = (),
    horizon_calendar_days: Decimal | int | str = Decimal("0"),
    liquidity_slippage_penalty_base: Decimal | int | str = Decimal("0.00"),
    include_cash_in_fx_risk: bool = True,
    allow_unused_factors: bool = True,
) -> PortfolioStressScenario:
    """Build a HISTORICAL stress scenario by accumulating real observed AlignedFactorReturns."""
    with _isolated_work_ctx(operation="Build historical crisis scenario from returns"):
        return run_build_historical_crisis_scenario_from_returns(
            aligned_returns,
            scenario_id=scenario_id,
            name=name,
            crisis_name=crisis_name,
            source=source,
            start_period_index=start_period_index,
            end_period_index=end_period_index,
            omitted_market_factors=omitted_market_factors,
            horizon_calendar_days=horizon_calendar_days,
            liquidity_slippage_penalty_base=liquidity_slippage_penalty_base,
            include_cash_in_fx_risk=include_cash_in_fx_risk,
            allow_unused_factors=allow_unused_factors,
        )


def evaluate_portfolio_stress_scenario(
    portfolio: Portfolio,
    *,
    market_snapshot: PortfolioMarketSnapshot,
    scenario: PortfolioStressScenario,
    baseline_valuation: PortfolioValuationResult | None = None,
    covariance_spec: CovarianceMatrixSpec | None = None,
    contract_tenor_buckets: Mapping[str, str] | None = None,
) -> StressScenarioEvaluation:
    """Evaluate a multi-factor portfolio stress scenario using full BSM/expiry revaluation."""
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if not isinstance(scenario, PortfolioStressScenario):
        raise PortfolioValidationError("scenario must be a PortfolioStressScenario instance.")
    if covariance_spec is not None and not isinstance(covariance_spec, CovarianceMatrixSpec):
        raise RiskValidationError("covariance_spec must be a CovarianceMatrixSpec or None.")

    with _isolated_work_ctx(operation="Portfolio stress scenario evaluation"):
        base_res = (
            baseline_valuation
            if baseline_valuation is not None
            else value_portfolio(portfolio, market_snapshot)
        )
        if not isinstance(base_res, PortfolioValuationResult):
            raise PortfolioValidationError(
                "baseline_valuation must be a PortfolioValuationResult or None."
            )
        if base_res.valuation.portfolio_id != portfolio.portfolio_id:
            raise PortfolioConsistencyError(
                "baseline_valuation.valuation.portfolio_id conflicts with portfolio.portfolio_id."
            )
        if base_res.valuation.valuation_timestamp != market_snapshot.valuation_timestamp:
            raise PortfolioConsistencyError(
                "baseline_valuation timestamp conflicts with market_snapshot.valuation_timestamp."
            )
        if base_res.valuation.active_position_count != portfolio.active_position_count:
            raise PortfolioConsistencyError(
                "baseline_valuation active_position_count conflicts with portfolio."
            )
        return _evaluate_portfolio_stress_internal(
            portfolio=portfolio,
            snapshot=market_snapshot,
            scenario=scenario,
            base_res=base_res,
            covariance_spec=covariance_spec,
            contract_tenor_buckets=contract_tenor_buckets,
            value_portfolio_fn=value_portfolio,
            eval_phase94_fn=evaluate_portfolio_scenario,
        )


def evaluate_portfolio_stress_batch(
    portfolio: Portfolio,
    *,
    market_snapshot: PortfolioMarketSnapshot,
    scenarios: StressScenarioSet | Sequence[PortfolioStressScenario],
    covariance_spec: CovarianceMatrixSpec | None = None,
    contract_tenor_buckets: Mapping[str, str] | None = None,
) -> StressComparisonResult:
    """Evaluate and rank a bounded batch of stress scenarios against one shared baseline."""
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if not isinstance(scenarios, StressScenarioSet) and (
        isinstance(scenarios, (str, bytes, bytearray)) or not isinstance(scenarios, Sequence)
    ):
        raise PortfolioValidationError(
            "scenarios must be a StressScenarioSet or sequence of PortfolioStressScenario."
        )
    if covariance_spec is not None and not isinstance(covariance_spec, CovarianceMatrixSpec):
        raise RiskValidationError("covariance_spec must be a CovarianceMatrixSpec or None.")

    with _isolated_work_ctx(operation="Portfolio stress batch comparison"):
        base_res = value_portfolio(portfolio, market_snapshot)
        return run_stress_batch_comparison(
            portfolio=portfolio,
            snapshot=market_snapshot,
            scenarios=scenarios,
            base_res=base_res,
            covariance_spec=covariance_spec,
            contract_tenor_buckets=contract_tenor_buckets,
            value_portfolio_fn=value_portfolio,
            eval_phase94_fn=evaluate_portfolio_scenario,
        )


def evaluate_portfolio_stress_sensitivity(
    portfolio: Portfolio,
    *,
    market_snapshot: PortfolioMarketSnapshot,
    base_scenario: PortfolioStressScenario,
    target_factor: RiskFactorKey,
    shock_values: Sequence[Decimal | int | str],
    contract_id: str | None = None,
    covariance_spec: CovarianceMatrixSpec | None = None,
    contract_tenor_buckets: Mapping[str, str] | None = None,
) -> StressSensitivityResult:
    """Evaluate a bounded 1D sensitivity curve by sweeping one risk factor around base_scenario."""
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if not isinstance(base_scenario, PortfolioStressScenario):
        raise PortfolioValidationError("base_scenario must be a PortfolioStressScenario instance.")
    if not isinstance(target_factor, RiskFactorKey):
        raise RiskValidationError("target_factor must be a RiskFactorKey instance.")
    if covariance_spec is not None and not isinstance(covariance_spec, CovarianceMatrixSpec):
        raise RiskValidationError("covariance_spec must be a CovarianceMatrixSpec or None.")

    with _isolated_work_ctx(operation="Portfolio stress sensitivity curve"):
        base_res = value_portfolio(portfolio, market_snapshot)
        return run_stress_sensitivity(
            portfolio=portfolio,
            snapshot=market_snapshot,
            base_scenario=base_scenario,
            target_factor=target_factor,
            shock_values=shock_values,
            contract_id=contract_id,
            base_res=base_res,
            covariance_spec=covariance_spec,
            contract_tenor_buckets=contract_tenor_buckets,
            value_portfolio_fn=value_portfolio,
            eval_phase94_fn=evaluate_portfolio_scenario,
        )


def find_reverse_stress_scenario(
    portfolio: Portfolio,
    *,
    market_snapshot: PortfolioMarketSnapshot,
    scenario_id: str,
    target_loss_base: Decimal | int | str,
    direction_shocks: Sequence[StressFactorShock],
    min_scale: Decimal | int | str = Decimal("0"),
    max_scale: Decimal | int | str = Decimal("1"),
    horizon_calendar_days: Decimal | int | str = Decimal("0"),
    liquidity_slippage_penalty_base: Decimal | int | str = Decimal("0.00"),
    include_cash_in_fx_risk: bool = True,
    allow_unused_factors: bool = False,
    scale_tolerance: Decimal | int | str = Decimal("1e-6"),
    loss_tolerance: Decimal | int | str = Decimal("0.01"),
    max_iterations: int = 40,
    scan_points: int = 21,
    contract_tenor_buckets: Mapping[str, str] | None = None,
) -> ReverseStressResult:
    """Search along a bounded 1D factor ray for the smallest stress hitting target_loss_base."""
    if not isinstance(portfolio, Portfolio):
        raise PortfolioValidationError("portfolio must be a Portfolio instance.")
    if not isinstance(market_snapshot, PortfolioMarketSnapshot):
        raise PortfolioValidationError(
            "market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    if isinstance(direction_shocks, (str, bytes, bytearray)) or not isinstance(
        direction_shocks, Sequence
    ):
        raise PortfolioValidationError("direction_shocks must be a sequence of StressFactorShock.")
    for idx, item in enumerate(direction_shocks):
        if not isinstance(item, StressFactorShock):
            raise PortfolioValidationError(
                f"direction_shocks[{idx}] must be a StressFactorShock instance."
            )

    with _isolated_work_ctx(operation="Reverse stress search"):
        t_loss = coerce_strict_decimal(target_loss_base, "target_loss_base")
        s_min = coerce_strict_decimal(min_scale, "min_scale")
        s_max = coerce_strict_decimal(max_scale, "max_scale")
        h_days = coerce_strict_decimal(horizon_calendar_days, "horizon_calendar_days")
        slippage = coerce_strict_decimal(
            liquidity_slippage_penalty_base, "liquidity_slippage_penalty_base"
        )
        s_tol = coerce_strict_decimal(scale_tolerance, "scale_tolerance")
        l_tol = coerce_strict_decimal(loss_tolerance, "loss_tolerance")
        if s_tol <= _ZERO:
            raise RiskValidationError("scale_tolerance must be strictly positive.")
        if l_tol <= _ZERO:
            raise RiskValidationError("loss_tolerance must be strictly positive.")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
            raise RiskValidationError("max_iterations must be an integer.")
        if isinstance(scan_points, bool) or not isinstance(scan_points, int):
            raise RiskValidationError("scan_points must be an integer.")

        base_res = value_portfolio(portfolio, market_snapshot)
        return run_reverse_stress_search(
            portfolio=portfolio,
            snapshot=market_snapshot,
            base_res=base_res,
            scenario_id=scenario_id,
            target_loss_base=t_loss,
            direction_shocks=direction_shocks,
            min_scale=s_min,
            max_scale=s_max,
            horizon_calendar_days=h_days,
            liquidity_slippage_penalty_base=slippage,
            include_cash_in_fx_risk=include_cash_in_fx_risk,
            allow_unused_factors=allow_unused_factors,
            scale_tolerance=s_tol,
            loss_tolerance=l_tol,
            max_iterations=max_iterations,
            scan_points=scan_points,
            contract_tenor_buckets=contract_tenor_buckets,
            value_portfolio_fn=value_portfolio,
            eval_phase94_fn=evaluate_portfolio_scenario,
        )

"""Pure-Decimal Phase 9.5 Multi-Asset Portfolio VaR & Expected Shortfall Engines.

Provides the three core portfolio risk computation backends invoked by `core.portfolio_risk`:
- Historical Simulation (`run_portfolio_historical_var_es`) over aligned multi-asset/FX
  `AlignedFactorReturns`.
- Parametric Delta-Normal (`run_portfolio_parametric_delta_normal_var_es`) with canonical
  sensitivity vector `g`, PSD verification via Phase 9.3 Cholesky, and exact Euler attribution.
- Multi-Factor Correlated Monte Carlo (`run_portfolio_monte_carlo_var_es`) using Phase 8
  dyadic uniforms + antithetic variates, Phase 9.3 Complete-Pivoted Cholesky factor `B`,
  multi-expiry settlement with local rate compounding, and local-before-FX revaluation.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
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

from core._portfolio_attribution import (
    _build_empirical_attribution_outputs,
    _compute_parametric_attribution_outputs,
)
from core.covariance import compute_pivoted_cholesky
from core.enums import (
    CalculationStatus,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    HorizonDayCount,
    MultiPeriodReturnMode,
    PortfolioComponentKind,
    PositionDirection,
    ProbabilityMeasure,
    RiskEstimationFlag,
    RiskFactorType,
    RiskMeasure,
    RiskMethodology,
)
from core.exceptions import (
    CurrencyMismatchError,
    MissingRiskMarketDataError,
    PortfolioResourceLimitError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
    UnsupportedRiskMethodologyError,
)
from core.models.covariance import AlignedFactorReturns, CovarianceMatrixSpec, RiskFactorKey
from core.models.greeks import _invariant_precision
from core.models.portfolio import (
    Portfolio,
    PortfolioPosition,
    PortfolioRiskContribution,
    PortfolioRiskSummary,
)
from core.models.portfolio_risk import (
    MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS,
    MAX_PORTFOLIO_HISTORICAL_REVAL_OPS,
    MAX_PORTFOLIO_MC_OP_BUDGET,
    MAX_PORTFOLIO_MC_PATHS,
    MAX_PORTFOLIO_MC_REVAL_OPS,
    PortfolioAttributionConfig,
    PortfolioFactorSensitivity,
    PortfolioHistoricalVarConfig,
    PortfolioMonteCarloConfig,
    PortfolioParametricVarConfig,
    PortfolioRiskRunResult,
)
from core.models.portfolio_valuation import (
    PortfolioMarketSnapshot,
    PortfolioValuationResult,
    PositionValuationDetail,
)
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions, CalculationWarning
from core.models.risk import (
    LegMarketContext,
    RiskCalculationMetadata,
    RiskHorizon,
    RiskResultMetadata,
)
from core.payoff import calculate_contract_expiry_payoff
from core.pricing import calculate_bsm_contract_price
from core.risk import (
    _exp_working,
    _generate_dyadic_uniforms,
    _inv_norm_cdf_mc,
    _inv_norm_cdf_working,
    _norm_pdf_working,
    _scaled_two_pass_mean_std_se,
)
from core.validators import CALCULATION_DECIMAL_PRECISION

_PUBLIC_PRECISION: int = CALCULATION_DECIMAL_PRECISION
_EXACT_COMPARE_PRECISION: int = 2_050
_WORK_PRECISION_FLOOR: int = 80
_ZERO = Decimal("0")
_ONE = Decimal("1")
_HALF = Decimal("0.5")
_DAYS_PER_YEAR = Decimal("365")
_TRADING_DAYS_PER_YEAR = Decimal("252")
_TAIL_SAMPLE_WARNING_THRESHOLD = Decimal("5")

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


@contextmanager
def _isolated_work_ctx(
    prec: int = _WORK_PRECISION_FLOOR,
    *,
    operation: str = "Portfolio risk calculation",
) -> Iterator[Context]:
    ctx = Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_WORKING_TRAPS,
    )
    try:
        with localcontext(ctx) as active_ctx:
            yield active_ctx
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise RiskCalculationError(
            f"{operation} failed due to Decimal arithmetic error: {exc}"
        ) from exc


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
            "Calculated portfolio risk value overflows supported 28-digit Decimal range."
        ) from exc
    if not rounded.is_finite():
        raise RiskCalculationError("Calculated portfolio risk value is not finite.")
    return _ZERO if rounded == _ZERO else rounded


def _normalize_zero(value: Decimal) -> Decimal:
    return _ZERO if value == _ZERO else value


def _append_unique_flag(flags: list[RiskEstimationFlag], flag: RiskEstimationFlag) -> None:
    if flag not in flags:
        flags.append(flag)


def _resolve_spot_factor_indices(
    *,
    asset_ids: Sequence[str],
    asset_currencies: Mapping[str, str],
    factor_idx_map: Mapping[RiskFactorKey, int],
    source_label: str,
) -> dict[str, int]:
    """Resolve `SPOT_LOG_RETURN` columns accepting unqualified or asset-currency keys."""
    for fk in factor_idx_map:
        if (
            fk.factor_type == RiskFactorType.SPOT_LOG_RETURN
            and fk.target_id in asset_currencies
            and fk.quote_currency is not None
            and fk.quote_currency != asset_currencies[fk.target_id]
        ):
            raise CurrencyMismatchError(
                f"{source_label} factor '{fk.label}' quotes currency '{fk.quote_currency}', "
                f"which conflicts with asset '{fk.target_id}' currency "
                f"'{asset_currencies[fk.target_id]}'."
            )

    resolved: dict[str, int] = {}
    for aid in sorted(asset_ids):
        k_plain = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id=aid)
        k_curr = RiskFactorKey(
            factor_type=RiskFactorType.SPOT_LOG_RETURN,
            target_id=aid,
            quote_currency=asset_currencies[aid],
        )
        has_plain = k_plain in factor_idx_map
        has_curr = k_curr in factor_idx_map
        if has_plain and has_curr:
            raise RiskConsistencyError(
                f"{source_label} contains ambiguous duplicate SPOT_LOG_RETURN factors for "
                f"asset '{aid}' (both unqualified and '{asset_currencies[aid]}' keys)."
            )
        if has_plain:
            resolved[aid] = factor_idx_map[k_plain]
        elif has_curr:
            resolved[aid] = factor_idx_map[k_curr]
        else:
            raise MissingRiskMarketDataError(
                f"{source_label} is missing required SPOT_LOG_RETURN factor for '{aid}'."
            )
    return resolved


class _HoldingUnitSpec:
    """Resolved active holding (standalone position or strategy) with leg market contexts."""

    __slots__ = (
        "asset_id",
        "base_theo_base",
        "base_theo_local",
        "currency",
        "fx0",
        "kind",
        "leg_contexts",
        "leg_details",
        "legs",
        "marginal_weight",
        "spot0",
        "unit_id",
    )

    def __init__(
        self,
        *,
        kind: PortfolioComponentKind,
        unit_id: str,
        asset_id: str,
        currency: str,
        marginal_weight: Decimal,
        fx0: Decimal,
        spot0: Decimal,
        base_theo_local: Decimal,
        base_theo_base: Decimal,
        legs: tuple[OptionPosition, ...],
        leg_details: tuple[PositionValuationDetail, ...],
        leg_contexts: tuple[LegMarketContext, ...],
    ) -> None:
        self.kind = kind
        self.unit_id = unit_id
        self.asset_id = asset_id
        self.currency = currency
        self.marginal_weight = marginal_weight
        self.fx0 = fx0
        self.spot0 = spot0
        self.base_theo_local = base_theo_local
        self.base_theo_base = base_theo_base
        self.legs = legs
        self.leg_details = leg_details
        self.leg_contexts = leg_contexts


class _PortfolioRiskBaseline:
    """Resolved portfolio baseline state shared across Historical, Parametric, and MC engines."""

    __slots__ = (
        "active_currencies_for_fx",
        "asset_currencies",
        "asset_spots0",
        "base_val_res",
        "baseline_theo_total_base",
        "cash_by_currency",
        "fx0_map",
        "has_nonzero_foreign_cash_fx",
        "holding_units",
        "non_uniform_expiry",
        "non_uniform_multiplier",
        "work_prec",
    )

    def __init__(
        self,
        *,
        base_val_res: PortfolioValuationResult,
        holding_units: tuple[_HoldingUnitSpec, ...],
        asset_spots0: dict[str, Decimal],
        asset_currencies: dict[str, str],
        fx0_map: dict[str, Decimal],
        cash_by_currency: dict[str, Decimal],
        active_currencies_for_fx: tuple[str, ...],
        has_nonzero_foreign_cash_fx: bool,
        baseline_theo_total_base: Decimal,
        non_uniform_expiry: bool,
        non_uniform_multiplier: bool,
        work_prec: int,
    ) -> None:
        self.base_val_res = base_val_res
        self.holding_units = holding_units
        self.asset_spots0 = asset_spots0
        self.asset_currencies = asset_currencies
        self.fx0_map = fx0_map
        self.cash_by_currency = cash_by_currency
        self.active_currencies_for_fx = active_currencies_for_fx
        self.has_nonzero_foreign_cash_fx = has_nonzero_foreign_cash_fx
        self.baseline_theo_total_base = baseline_theo_total_base
        self.non_uniform_expiry = non_uniform_expiry
        self.non_uniform_multiplier = non_uniform_multiplier
        self.work_prec = work_prec


def _extract_portfolio_baseline(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    base_val_res: PortfolioValuationResult,
    include_cash_in_fx_risk: bool,
    extra_decimals: Sequence[Decimal] = (),
) -> _PortfolioRiskBaseline:
    base_ccy = portfolio.base_currency
    asset_spots0: dict[str, Decimal] = {}
    asset_currencies: dict[str, str] = {}
    for ae in base_val_res.valuation.asset_exposures:
        asset_spots0[ae.asset_id] = ae.spot_price
        asset_currencies[ae.asset_id] = ae.local_currency

    fx0_map: dict[str, Decimal] = {base_ccy: _ONE}
    for fx in base_val_res.valuation.fx_quotes_used:
        fx0_map[fx.base_currency] = fx.rate
    for ce in base_val_res.valuation.currency_exposures:
        fx0_map[ce.currency] = ce.fx_rate_to_base

    ctx_by_contract = {ctx.contract_id: ctx for ctx in snapshot.leg_contexts}
    standalone_by_id: dict[str, PortfolioPosition] = {
        p.portfolio_position_id: p for p in portfolio.active_standalone_positions
    }
    strat_by_id = {s.portfolio_strategy_id: s for s in portfolio.active_strategies}

    dec_pool: list[Decimal] = [*extra_decimals, *asset_spots0.values(), *fx0_map.values()]
    holding_units: list[_HoldingUnitSpec] = []
    seen_expiries: set[Decimal] = set()
    seen_mults: set[Decimal] = set()

    for pd in base_val_res.position_valuations:
        p_pos = standalone_by_id[pd.portfolio_position_id]
        opt_pos = p_pos.position
        l_ctx = ctx_by_contract[opt_pos.contract.contract_id]
        seen_expiries.add(l_ctx.time_to_expiration)
        seen_mults.add(opt_pos.contract.multiplier)
        fx0 = fx0_map[pd.currency]
        spot0 = asset_spots0[pd.underlying_asset_id]
        with _isolated_work_ctx(_WORK_PRECISION_FLOOR, operation="Baseline unit valuation") as ctx:
            v0_base = ctx.multiply(pd.signed_theoretical_value_local, fx0)
        dec_pool.extend(
            (
                opt_pos.quantity,
                opt_pos.contract.strike_price,
                opt_pos.contract.multiplier,
                l_ctx.time_to_expiration,
                l_ctx.risk_free_rate,
                l_ctx.volatility,
                v0_base,
            )
        )
        holding_units.append(
            _HoldingUnitSpec(
                kind=PortfolioComponentKind.POSITION,
                unit_id=pd.portfolio_position_id,
                asset_id=pd.underlying_asset_id,
                currency=pd.currency,
                marginal_weight=opt_pos.quantity,
                fx0=fx0,
                spot0=spot0,
                base_theo_local=pd.signed_theoretical_value_local,
                base_theo_base=v0_base,
                legs=(opt_pos,),
                leg_details=(pd,),
                leg_contexts=(l_ctx,),
            )
        )

    for sd in base_val_res.strategy_valuations:
        p_strat = strat_by_id[sd.portfolio_strategy_id]
        member_map = {m.portfolio_position_id: m for m in p_strat.member_positions}
        leg_positions: list[OptionPosition] = []
        leg_ctxs: list[LegMarketContext] = []
        for ld in sd.leg_details:
            m_pos = member_map[ld.portfolio_position_id]
            opt_pos = m_pos.position
            l_ctx = ctx_by_contract[opt_pos.contract.contract_id]
            leg_positions.append(opt_pos)
            leg_ctxs.append(l_ctx)
            seen_expiries.add(l_ctx.time_to_expiration)
            seen_mults.add(opt_pos.contract.multiplier)
            dec_pool.extend(
                (
                    opt_pos.quantity,
                    opt_pos.contract.strike_price,
                    opt_pos.contract.multiplier,
                    l_ctx.time_to_expiration,
                    l_ctx.risk_free_rate,
                    l_ctx.volatility,
                )
            )
        fx0 = fx0_map[sd.currency]
        spot0 = asset_spots0[sd.underlying_asset_id]
        with _isolated_work_ctx(
            _WORK_PRECISION_FLOOR, operation="Baseline strategy valuation"
        ) as ctx:
            v0_base = ctx.multiply(sd.signed_theoretical_value_local, fx0)
        dec_pool.append(v0_base)
        holding_units.append(
            _HoldingUnitSpec(
                kind=PortfolioComponentKind.STRATEGY,
                unit_id=sd.portfolio_strategy_id,
                asset_id=sd.underlying_asset_id,
                currency=sd.currency,
                marginal_weight=_ONE,
                fx0=fx0,
                spot0=spot0,
                base_theo_local=sd.signed_theoretical_value_local,
                base_theo_base=v0_base,
                legs=tuple(leg_positions),
                leg_details=sd.leg_details,
                leg_contexts=tuple(leg_ctxs),
            )
        )

    cash_by_currency: dict[str, Decimal] = {}
    for cash in base_val_res.cash_balances:
        with _isolated_work_ctx(
            _WORK_PRECISION_FLOOR, operation="Baseline cash accumulation"
        ) as ctx:
            prev = cash_by_currency.get(cash.currency, _ZERO)
            cash_by_currency[cash.currency] = ctx.add(prev, cash.amount)
            dec_pool.append(cash.amount)

    fx_currencies_needed: set[str] = set()
    for unit in holding_units:
        if unit.currency != base_ccy:
            fx_currencies_needed.add(unit.currency)
    has_nonzero_foreign_cash_fx = False
    if include_cash_in_fx_risk:
        for ccy, amt in cash_by_currency.items():
            if ccy != base_ccy and amt != _ZERO:
                fx_currencies_needed.add(ccy)
                has_nonzero_foreign_cash_fx = True

    work_prec = max(_WORK_PRECISION_FLOOR, _invariant_precision(*dec_pool))
    with _isolated_work_ctx(work_prec, operation="Baseline theoretical portfolio total") as ctx:
        tot_base = _ZERO
        for unit in holding_units:
            tot_base = ctx.add(tot_base, unit.base_theo_base)
        if include_cash_in_fx_risk:
            for ccy, amt in cash_by_currency.items():
                tot_base = ctx.add(tot_base, ctx.multiply(amt, fx0_map[ccy]))

    return _PortfolioRiskBaseline(
        base_val_res=base_val_res,
        holding_units=tuple(holding_units),
        asset_spots0=asset_spots0,
        asset_currencies=asset_currencies,
        fx0_map=fx0_map,
        cash_by_currency=cash_by_currency,
        active_currencies_for_fx=tuple(sorted(fx_currencies_needed)),
        has_nonzero_foreign_cash_fx=has_nonzero_foreign_cash_fx,
        baseline_theo_total_base=tot_base,
        non_uniform_expiry=len(seen_expiries) > 1,
        non_uniform_multiplier=len(seen_mults) > 1,
        work_prec=work_prec,
    )


def _active_component_count_estimate(
    *,
    baseline: _PortfolioRiskBaseline,
    portfolio: Portfolio,
    attribution: PortfolioAttributionConfig,
    include_cash_in_fx_risk: bool,
    k_factors: int = 0,
) -> int:
    total = 0
    for g in attribution.granularities:
        if g == PortfolioComponentKind.ASSET:
            total += len(baseline.asset_spots0)
        elif g == PortfolioComponentKind.STRATEGY:
            total += sum(
                1 for u in baseline.holding_units if u.kind == PortfolioComponentKind.STRATEGY
            )
        elif g == PortfolioComponentKind.POSITION:
            total += sum(
                1 for u in baseline.holding_units if u.kind == PortfolioComponentKind.POSITION
            )
        elif g == PortfolioComponentKind.CURRENCY:
            ccys = {u.currency for u in baseline.holding_units}
            if include_cash_in_fx_risk:
                ccys.update(
                    c
                    for c, amt in baseline.cash_by_currency.items()
                    if amt != _ZERO or c == portfolio.base_currency
                )
            else:
                ccys.add(portfolio.base_currency)
            total += len(ccys)
        elif g == PortfolioComponentKind.RISK_FACTOR:
            total += k_factors
    return total


def _assemble_empty_risk_run_result(
    *,
    portfolio: Portfolio,
    baseline: _PortfolioRiskBaseline,
    methodology: RiskMethodology,
    probability_measure: ProbabilityMeasure | None,
    confidence_level: Decimal,
    horizon: RiskHorizon,
    quantile_method: EmpiricalQuantileMethod | None,
    sample_size: int | None,
    seed: int | None,
    tail_effective_weight: Decimal | None,
    scenario_losses_base: tuple[Decimal, ...] | None,
    mc_mean_pnl_base: Decimal | None,
    mc_standard_error_base: Decimal | None,
    mc_effective_paths: int | None,
    mc_independent_units: int | None,
    mc_event_times_years: tuple[Decimal, ...] | None,
    mc_factor_rank: int | None,
    include_cash_in_fx_risk: bool,
    attribution: PortfolioAttributionConfig,
    flags: list[RiskEstimationFlag],
    warnings: list[CalculationWarning],
    assumptions: CalculationAssumptions,
    calculated_at: datetime,
    result_prefix: str,
) -> PortfolioRiskRunResult:
    """Build zero-risk summary for a portfolio with zero active options & zero foreign cash."""
    ccy = portfolio.base_currency
    contributions: tuple[PortfolioRiskContribution, ...] = ()
    if PortfolioComponentKind.CURRENCY in attribution.granularities and (
        attribution.include_standalone_risk
        or attribution.include_component_attribution
        or attribution.include_incremental_risk
    ):
        contributions = (
            PortfolioRiskContribution(
                component_kind=PortfolioComponentKind.CURRENCY,
                component_id=ccy,
                currency=ccy,
                standalone_var=_ZERO if attribution.include_standalone_risk else None,
                standalone_es=_ZERO if attribution.include_standalone_risk else None,
                marginal_var=_ZERO if attribution.include_marginal_risk else None,
                marginal_es=_ZERO if attribution.include_marginal_risk else None,
                component_var=_ZERO if attribution.include_component_attribution else None,
                component_es=_ZERO if attribution.include_component_attribution else None,
                incremental_var=_ZERO if attribution.include_incremental_risk else None,
                incremental_es=_ZERO if attribution.include_incremental_risk else None,
                pct_of_portfolio_var=None,
                pct_of_portfolio_es=None,
                diversification_benefit_es=(
                    _ZERO
                    if (
                        attribution.include_standalone_risk
                        and attribution.include_component_attribution
                    )
                    else None
                ),
            ),
        )
    primary_kind = (
        PortfolioComponentKind.CURRENCY if contributions else attribution.granularities[0]
    )
    data_quality = (
        DataQualityStatus.STALE
        if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags
        else DataQualityStatus.VALID
    )
    metadata = RiskResultMetadata(
        result_id=f"{result_prefix}-{portfolio.portfolio_id}",
        currency=ccy,
        status=CalculationStatus.WARNING if warnings else CalculationStatus.SUCCESS,
        data_quality=data_quality,
        calculation=RiskCalculationMetadata(
            methodology=methodology,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            probability_measure=probability_measure,
            confidence_level=confidence_level,
            horizon=horizon,
            quantile_method=quantile_method,
            sample_size=sample_size,
            seed=seed,
            calculated_at=calculated_at,
            assumptions=assumptions,
            estimation_flags=tuple(flags),
        ),
        warnings=tuple(warnings),
    )
    summary = PortfolioRiskSummary(
        portfolio_id=portfolio.portfolio_id,
        base_currency=ccy,
        methodology=methodology,
        confidence_level=confidence_level,
        horizon=horizon,
        include_cash_in_fx_risk=include_cash_in_fx_risk,
        portfolio_var_loss=_ZERO,
        portfolio_es_loss=_ZERO,
        undiversified_asset_var_sum=_ZERO if attribution.include_standalone_risk else None,
        undiversified_asset_es_sum=_ZERO if attribution.include_standalone_risk else None,
        diversification_benefit_var=_ZERO if attribution.include_standalone_risk else None,
        diversification_benefit_es=_ZERO if attribution.include_standalone_risk else None,
        diversification_ratio=None,
        es_allocation_residual=_ZERO if attribution.include_component_attribution else None,
        var_allocation_residual=_ZERO if attribution.include_component_attribution else None,
        hhi_risk_concentration=_ZERO if attribution.include_component_attribution else None,
        contributions=contributions,
        metadata=metadata,
    )
    return PortfolioRiskRunResult(
        summary=summary,
        baseline_valuation=baseline.base_val_res.valuation,
        baseline_theoretical_total_base=_round_public_28(baseline.baseline_theo_total_base),
        horizon_years_vol=horizon.volatility_years,
        horizon_years_calendar=horizon.calendar_years,
        quantile_method=quantile_method,
        sample_size=sample_size,
        tail_effective_weight=tail_effective_weight,
        scenario_losses_base=scenario_losses_base,
        mc_mean_pnl_base=mc_mean_pnl_base,
        mc_standard_error_base=mc_standard_error_base,
        mc_effective_paths=mc_effective_paths,
        mc_independent_units=mc_independent_units,
        mc_event_times_years=mc_event_times_years,
        mc_factor_rank=mc_factor_rank,
        factor_sensitivities=(),
        partition_residuals=(),
        primary_attribution_kind=primary_kind,
    )


def _assemble_populated_empirical_result(
    *,
    portfolio: Portfolio,
    baseline: _PortfolioRiskBaseline,
    methodology: RiskMethodology,
    probability_measure: ProbabilityMeasure | None,
    confidence_level: Decimal,
    horizon: RiskHorizon,
    quantile_method: EmpiricalQuantileMethod,
    sample_size: int,
    seed: int | None,
    include_cash_in_fx_risk: bool,
    attribution: PortfolioAttributionConfig,
    portfolio_losses_work: Sequence[Decimal],
    unit_losses_map: dict[tuple[PortfolioComponentKind, str], list[Decimal]],
    asset_losses_map: dict[str, list[Decimal]],
    currency_losses_map: dict[str, list[Decimal]],
    mc_mean_pnl_base: Decimal | None,
    mc_standard_error_base: Decimal | None,
    mc_effective_paths: int | None,
    mc_independent_units: int | None,
    mc_event_times_years: tuple[Decimal, ...] | None,
    mc_factor_rank: int | None,
    flags: list[RiskEstimationFlag],
    warnings: list[CalculationWarning],
    assumptions: CalculationAssumptions,
    calculated_at: datetime,
    result_prefix: str,
) -> PortfolioRiskRunResult:
    ccy = portfolio.base_currency
    work_p = baseline.work_prec

    comp_records: list[
        tuple[PortfolioComponentKind, str, str, Decimal, Sequence[Decimal], bool]
    ] = []
    exhaustive_kinds: set[PortfolioComponentKind] = set()
    unit_by_key = {(u.kind, u.unit_id): u for u in baseline.holding_units}

    has_strategies = any(u.kind == PortfolioComponentKind.STRATEGY for u in baseline.holding_units)
    has_positions = any(u.kind == PortfolioComponentKind.POSITION for u in baseline.holding_units)
    holding_group_exhaustive = (
        not baseline.has_nonzero_foreign_cash_fx
        and (not has_strategies or PortfolioComponentKind.STRATEGY in attribution.granularities)
        and (not has_positions or PortfolioComponentKind.POSITION in attribution.granularities)
    )

    for g in attribution.granularities:
        if g == PortfolioComponentKind.ASSET:
            if not baseline.has_nonzero_foreign_cash_fx:
                exhaustive_kinds.add(PortfolioComponentKind.ASSET)
            for aid in sorted(asset_losses_map.keys()):
                comp_records.append(
                    (
                        PortfolioComponentKind.ASSET,
                        aid,
                        ccy,
                        _ONE,
                        asset_losses_map[aid],
                        not baseline.has_nonzero_foreign_cash_fx,
                    )
                )
        elif g in (PortfolioComponentKind.STRATEGY, PortfolioComponentKind.POSITION):
            if holding_group_exhaustive:
                exhaustive_kinds.add(g)
            for u in baseline.holding_units:
                if u.kind == g:
                    comp_records.append(
                        (
                            u.kind,
                            u.unit_id,
                            ccy,
                            unit_by_key[(u.kind, u.unit_id)].marginal_weight,
                            unit_losses_map[(u.kind, u.unit_id)],
                            holding_group_exhaustive,
                        )
                    )
        elif g == PortfolioComponentKind.CURRENCY:
            exhaustive_kinds.add(PortfolioComponentKind.CURRENCY)
            for curr_code in sorted(currency_losses_map.keys()):
                comp_records.append(
                    (
                        PortfolioComponentKind.CURRENCY,
                        curr_code,
                        ccy,
                        _ONE,
                        currency_losses_map[curr_code],
                        True,
                    )
                )

    (
        port_res,
        contributions,
        residuals,
        primary_kind,
        undiv_var,
        undiv_es,
        div_ben_var,
        div_ben_es,
        div_ratio,
        es_res_p,
        var_res_p,
        hhi_val,
        non_exact_var_alloc,
    ) = _build_empirical_attribution_outputs(
        portfolio_losses_work=portfolio_losses_work,
        component_records=comp_records,
        exhaustive_kinds=frozenset(exhaustive_kinds),
        has_nonzero_foreign_cash_fx=baseline.has_nonzero_foreign_cash_fx,
        base_currency=ccy,
        alpha=confidence_level,
        quantile_method=quantile_method,
        attribution_config=attribution,
        work_prec=work_p,
    )

    if non_exact_var_alloc:
        _append_unique_flag(flags, RiskEstimationFlag.NON_EXACT_EMPIRICAL_VAR_ALLOCATION)

    data_quality = (
        DataQualityStatus.STALE
        if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags
        else DataQualityStatus.VALID
    )
    metadata = RiskResultMetadata(
        result_id=f"{result_prefix}-{portfolio.portfolio_id}",
        currency=ccy,
        status=CalculationStatus.WARNING if warnings else CalculationStatus.SUCCESS,
        data_quality=data_quality,
        calculation=RiskCalculationMetadata(
            methodology=methodology,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            probability_measure=probability_measure,
            confidence_level=confidence_level,
            horizon=horizon,
            quantile_method=quantile_method,
            sample_size=sample_size,
            seed=seed,
            calculated_at=calculated_at,
            assumptions=assumptions,
            estimation_flags=tuple(flags),
        ),
        warnings=tuple(warnings),
    )
    summary = PortfolioRiskSummary(
        portfolio_id=portfolio.portfolio_id,
        base_currency=ccy,
        methodology=methodology,
        confidence_level=confidence_level,
        horizon=horizon,
        include_cash_in_fx_risk=include_cash_in_fx_risk,
        portfolio_var_loss=port_res.var_loss,
        portfolio_es_loss=port_res.expected_shortfall_loss,
        undiversified_asset_var_sum=undiv_var,
        undiversified_asset_es_sum=undiv_es,
        diversification_benefit_var=div_ben_var,
        diversification_benefit_es=div_ben_es,
        diversification_ratio=div_ratio,
        es_allocation_residual=es_res_p,
        var_allocation_residual=var_res_p,
        hhi_risk_concentration=hhi_val,
        contributions=contributions,
        metadata=metadata,
    )
    losses_pub = tuple(_round_public_28(loss_w) for loss_w in portfolio_losses_work)
    return PortfolioRiskRunResult(
        summary=summary,
        baseline_valuation=baseline.base_val_res.valuation,
        baseline_theoretical_total_base=_round_public_28(baseline.baseline_theo_total_base),
        horizon_years_vol=horizon.volatility_years,
        horizon_years_calendar=horizon.calendar_years,
        quantile_method=quantile_method,
        sample_size=sample_size,
        tail_effective_weight=port_res.tail_effective_weight,
        scenario_losses_base=losses_pub,
        mc_mean_pnl_base=mc_mean_pnl_base,
        mc_standard_error_base=mc_standard_error_base,
        mc_effective_paths=mc_effective_paths,
        mc_independent_units=mc_independent_units,
        mc_event_times_years=mc_event_times_years,
        mc_factor_rank=mc_factor_rank,
        factor_sensitivities=(),
        partition_residuals=residuals,
        primary_attribution_kind=primary_kind,
    )


def run_portfolio_historical_var_es(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    base_val_res: PortfolioValuationResult,
    aligned_returns: AlignedFactorReturns,
    config: PortfolioHistoricalVarConfig,
) -> PortfolioRiskRunResult:
    """Execute full-revaluation multi-asset Portfolio Historical Simulation VaR & ES."""
    if aligned_returns.period_end_timestamps[-1] > snapshot.valuation_timestamp:
        raise RiskConsistencyError(
            f"aligned_returns final period timestamp "
            f"({aligned_returns.period_end_timestamps[-1].isoformat()}) cannot follow "
            f"market_snapshot.valuation_timestamp ({snapshot.valuation_timestamp.isoformat()})."
        )

    baseline = _extract_portfolio_baseline(
        portfolio=portfolio,
        snapshot=snapshot,
        base_val_res=base_val_res,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
        extra_decimals=[config.confidence_level, config.horizon.value],
    )

    k_steps = config.bar_horizon_steps
    n_raw = len(aligned_returns.returns_by_period)
    used_overlapping = False
    if config.return_mode == MultiPeriodReturnMode.NON_OVERLAPPING or k_steps == 1:
        n_obs = n_raw // k_steps
        if n_obs < config.min_return_observations:
            raise RiskValidationError(
                f"Non-overlapping {k_steps}-bar historical returns yield {n_obs} observations, "
                f"below required min_return_observations ({config.min_return_observations})."
            )
    else:
        used_overlapping = True
        n_obs = n_raw - k_steps + 1
        if n_obs < config.min_return_observations:
            raise RiskValidationError(
                f"Rolling {k_steps}-bar historical returns yield {n_obs} observations, "
                f"below required min_return_observations ({config.min_return_observations})."
            )

    active_pos_cnt = max(1, base_val_res.valuation.active_position_count)
    if n_obs * active_pos_cnt > MAX_PORTFOLIO_HISTORICAL_REVAL_OPS:
        raise PortfolioResourceLimitError(
            f"Portfolio historical revaluation budget ({n_obs * active_pos_cnt} leg evaluations) "
            f"exceeds maximum ({MAX_PORTFOLIO_HISTORICAL_REVAL_OPS})."
        )

    comp_cnt = _active_component_count_estimate(
        baseline=baseline,
        portfolio=portfolio,
        attribution=config.attribution,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
    )
    if comp_cnt > MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS:
        raise PortfolioResourceLimitError(
            f"Attribution component count ({comp_cnt}) exceeds safety limit "
            f"({MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS})."
        )

    factor_idx_map = {fk: idx for idx, fk in enumerate(aligned_returns.factors)}
    base_ccy = portfolio.base_currency

    spot_col_by_asset = _resolve_spot_factor_indices(
        asset_ids=tuple(baseline.asset_spots0.keys()),
        asset_currencies=baseline.asset_currencies,
        factor_idx_map=factor_idx_map,
        source_label="aligned_returns",
    )
    iv_col_by_asset: dict[str, int] = {}
    for aid in sorted(baseline.asset_spots0.keys()):
        iv_key = RiskFactorKey(
            factor_type=RiskFactorType.IMPLIED_VOL_CHANGE, target_id=aid, tenor_bucket=None
        )
        if iv_key in factor_idx_map:
            iv_col_by_asset[aid] = factor_idx_map[iv_key]

    fx_col_by_ccy: dict[str, int] = {}
    for ccy in baseline.active_currencies_for_fx:
        fx_key = RiskFactorKey(
            factor_type=RiskFactorType.FX_LOG_RETURN, target_id=ccy, quote_currency=base_ccy
        )
        if fx_key not in factor_idx_map:
            raise MissingRiskMarketDataError(
                f"aligned_returns is missing required FX_LOG_RETURN factor for pair "
                f"'{ccy}/{base_ccy}'."
            )
        fx_col_by_ccy[ccy] = factor_idx_map[fx_key]

    ir_col_by_ccy: dict[str, int] = {}
    for ccy in {u.currency for u in baseline.holding_units}:
        ir_key = RiskFactorKey(
            factor_type=RiskFactorType.INTEREST_RATE_CHANGE, target_id=ccy, tenor_bucket=None
        )
        if ir_key in factor_idx_map:
            ir_col_by_ccy[ccy] = factor_idx_map[ir_key]

    horizon = config.horizon
    cal_days = horizon.calendar_days if horizon.calendar_days is not None else horizon.value
    at_boundary = False
    unit_leg_specs: list[list[tuple[OptionPosition, LegMarketContext, Decimal, bool]]] = []

    with _isolated_work_ctx(_EXACT_COMPARE_PRECISION, operation="Historical horizon check") as ctx:
        for unit in baseline.holding_units:
            legs_rem: list[tuple[OptionPosition, LegMarketContext, Decimal, bool]] = []
            for leg, l_ctx in zip(unit.legs, unit.leg_contexts, strict=True):
                if horizon.include_theta_carry:
                    max_days = ctx.multiply(_DAYS_PER_YEAR, l_ctx.time_to_expiration)
                    if cal_days > max_days:
                        raise RiskConsistencyError(
                            f"Historical VaR calendar horizon ({cal_days} days) exceeds contract "
                            f"'{leg.contract.contract_id}' time_to_expiration "
                            f"({l_ctx.time_to_expiration} yr)."
                        )
                    if cal_days == max_days:
                        at_boundary = True
                        legs_rem.append((leg, l_ctx, _ZERO, True))
                    else:
                        rem_t = ctx.subtract(
                            l_ctx.time_to_expiration, ctx.divide(cal_days, _DAYS_PER_YEAR)
                        )
                        legs_rem.append((leg, l_ctx, rem_t, False))
                else:
                    if l_ctx.time_to_expiration == _ZERO:
                        at_boundary = True
                        legs_rem.append((leg, l_ctx, _ZERO, True))
                    else:
                        legs_rem.append((leg, l_ctx, l_ctx.time_to_expiration, False))
            unit_leg_specs.append(legs_rem)

    flags = list(baseline.base_val_res.valuation.estimation_flags)
    for flg in aligned_returns.diagnostics.estimation_flags:
        _append_unique_flag(flags, flg)
    if used_overlapping:
        _append_unique_flag(flags, RiskEstimationFlag.OVERLAPPING_HORIZON_RETURNS)
    if at_boundary:
        _append_unique_flag(flags, RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)
    if baseline.non_uniform_expiry:
        _append_unique_flag(flags, RiskEstimationFlag.NON_UNIFORM_EXPIRATION)
    if baseline.non_uniform_multiplier:
        _append_unique_flag(flags, RiskEstimationFlag.NON_UNIFORM_MULTIPLIER)

    with _isolated_work_ctx(_EXACT_COMPARE_PRECISION, operation="Tail observation check") as ctx:
        eff_tail_obs = ctx.multiply(ctx.subtract(_ONE, config.confidence_level), Decimal(n_obs))
    if eff_tail_obs < _TAIL_SAMPLE_WARNING_THRESHOLD:
        _append_unique_flag(flags, RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS)

    warnings: list[CalculationWarning] = []
    if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags:
        warnings.append(
            CalculationWarning(
                warning_code="STALE_MARKET_CONTEXT_ALLOWED",
                message="Portfolio Historical Simulation evaluated with STALE market inputs.",
            )
        )
    if used_overlapping:
        warnings.append(
            CalculationWarning(
                warning_code="OVERLAPPING_HORIZON_RETURNS",
                message=(
                    f"Rolling {k_steps}-bar overlapping returns introduce serial dependence across "
                    f"{n_obs} empirical loss scenarios."
                ),
            )
        )
    if RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS in flags:
        warnings.append(
            CalculationWarning(
                warning_code="INSUFFICIENT_TAIL_OBSERVATIONS",
                message=(
                    f"Expected tail count (1 - alpha) * N = {eff_tail_obs} is below 5; "
                    "historical tail quantile and ES estimates carry high finite-sample variance."
                ),
            )
        )

    calc_at = config.calculated_at if config.calculated_at is not None else datetime.now(UTC)
    assumptions = CalculationAssumptions(
        model_name="PORTFOLIO_HISTORICAL_SIMULATION_FULL_REVALUATION",
        day_count_convention=horizon.day_count.value,
        compounding_convention="CONTINUOUS_LOCAL_BSM_BEFORE_FX",
        volatility_convention="BLACK_SCHOLES_MERTON_FIXED_OR_FACTOR_SHOCKED_IV",
        notes=(
            f"observations={n_obs}",
            f"bar_horizon_steps={k_steps}",
            f"return_mode={config.return_mode.value}",
            f"quantile_method={config.quantile_method.value}",
            f"include_cash_in_fx_risk={config.include_cash_in_fx_risk}",
        ),
    )

    if not baseline.holding_units and not baseline.has_nonzero_foreign_cash_fx:
        return _assemble_empty_risk_run_result(
            portfolio=portfolio,
            baseline=baseline,
            methodology=RiskMethodology.HISTORICAL_SIMULATION,
            probability_measure=None,
            confidence_level=config.confidence_level,
            horizon=horizon,
            quantile_method=config.quantile_method,
            sample_size=n_obs,
            seed=None,
            tail_effective_weight=_round_public_28(eff_tail_obs),
            scenario_losses_base=(_ZERO,) * n_obs,
            mc_mean_pnl_base=None,
            mc_standard_error_base=None,
            mc_effective_paths=None,
            mc_independent_units=None,
            mc_event_times_years=None,
            mc_factor_rank=None,
            include_cash_in_fx_risk=config.include_cash_in_fx_risk,
            attribution=config.attribution,
            flags=flags,
            warnings=warnings,
            assumptions=assumptions,
            calculated_at=calc_at,
            result_prefix="port-hist-var",
        )

    needed_cols = (
        set(spot_col_by_asset.values())
        | set(iv_col_by_asset.values())
        | set(fx_col_by_ccy.values())
        | set(ir_col_by_ccy.values())
    )
    block_by_col: dict[int, list[Decimal]] = {}
    ret_digits = [
        len(val.as_tuple().digits)
        for row in aligned_returns.returns_by_period
        for col_idx, val in enumerate(row)
        if col_idx in needed_cols
    ]
    work_prec = max(baseline.work_prec, *(ret_digits or [0]))

    with _isolated_work_ctx(work_prec, operation="Historical multi-period aggregation") as ctx:
        for col_idx in needed_cols:
            prefix = [_ZERO]
            run_sum = _ZERO
            for row in aligned_returns.returns_by_period:
                run_sum = ctx.add(run_sum, row[col_idx])
                prefix.append(run_sum)
            if not used_overlapping:
                block_by_col[col_idx] = [
                    ctx.subtract(prefix[(m_i + 1) * k_steps], prefix[m_i * k_steps])
                    for m_i in range(n_obs)
                ]
            else:
                block_by_col[col_idx] = [
                    ctx.subtract(prefix[j + k_steps], prefix[j]) for j in range(n_obs)
                ]

    portfolio_losses_work: list[Decimal] = [_ZERO] * n_obs
    unit_losses_map: dict[tuple[PortfolioComponentKind, str], list[Decimal]] = {
        (u.kind, u.unit_id): [_ZERO] * n_obs for u in baseline.holding_units
    }
    asset_losses_map: dict[str, list[Decimal]] = {
        aid: [_ZERO] * n_obs for aid in baseline.asset_spots0
    }
    all_curr_keys = set(baseline.active_currencies_for_fx) | {
        u.currency for u in baseline.holding_units
    }
    if config.include_cash_in_fx_risk:
        all_curr_keys.update(
            c for c, amt in baseline.cash_by_currency.items() if amt != _ZERO or c == base_ccy
        )
    elif baseline.holding_units or portfolio.cash_balances:
        all_curr_keys.add(base_ccy)
    currency_losses_map: dict[str, list[Decimal]] = {ccy: [_ZERO] * n_obs for ccy in all_curr_keys}

    for j in range(n_obs):
        with _isolated_work_ctx(work_prec, operation=f"Historical scenario {j}") as ctx:
            shocked_spots: dict[str, Decimal] = {}
            for aid, col_idx in spot_col_by_asset.items():
                mult = _exp_working(block_by_col[col_idx][j], work_prec)
                sp_j = ctx.multiply(baseline.asset_spots0[aid], mult)
                if sp_j <= _ZERO:
                    raise RiskCalculationError(
                        f"Historical shock produced non-positive spot for asset '{aid}'."
                    )
                shocked_spots[aid] = +sp_j if len(sp_j.as_tuple().digits) > 80 else sp_j

            shocked_fx: dict[str, Decimal] = {base_ccy: _ONE}
            for ccy, col_idx in fx_col_by_ccy.items():
                fx_mult = _exp_working(block_by_col[col_idx][j], work_prec)
                fx_j = ctx.multiply(baseline.fx0_map[ccy], fx_mult)
                if fx_j <= _ZERO:
                    raise RiskCalculationError(
                        f"Historical shock produced non-positive FX rate for '{ccy}/{base_ccy}'."
                    )
                shocked_fx[ccy] = +fx_j if len(fx_j.as_tuple().digits) > 80 else fx_j

            port_loss_j = _ZERO
            for u_idx, unit in enumerate(baseline.holding_units):
                aid = unit.asset_id
                ccy = unit.currency
                spot_j = shocked_spots[aid]
                fx_j = shocked_fx[ccy]
                d_vol = block_by_col[iv_col_by_asset[aid]][j] if aid in iv_col_by_asset else _ZERO
                d_rate = block_by_col[ir_col_by_ccy[ccy]][j] if ccy in ir_col_by_ccy else _ZERO

                v_loc_j = _ZERO
                for opt_pos, l_ctx, rem_t, is_settled in unit_leg_specs[u_idx]:
                    if is_settled:
                        leg_loc = calculate_contract_expiry_payoff(
                            contract=opt_pos.contract,
                            expiry_price=spot_j,
                            quantity=opt_pos.quantity,
                            direction=opt_pos.direction,
                        )
                    else:
                        vol_j = ctx.add(l_ctx.volatility, d_vol)
                        if vol_j < _ZERO:
                            raise RiskCalculationError(
                                f"Historical IV shock yielded negative volatility ({vol_j}) on "
                                f"contract '{opt_pos.contract.contract_id}'."
                            )
                        r_j = ctx.add(l_ctx.risk_free_rate, d_rate)
                        u_price = calculate_bsm_contract_price(
                            contract=opt_pos.contract,
                            spot_price=spot_j,
                            time_to_expiration=rem_t,
                            risk_free_rate=r_j,
                            volatility=vol_j,
                        ).theoretical_price
                        d_sign = _ONE if opt_pos.direction == PositionDirection.LONG else -_ONE
                        leg_loc = ctx.multiply(
                            d_sign,
                            ctx.multiply(
                                opt_pos.quantity,
                                ctx.multiply(opt_pos.contract.multiplier, u_price),
                            ),
                        )
                    v_loc_j = ctx.add(v_loc_j, leg_loc)

                v_base_j = ctx.multiply(v_loc_j, fx_j)
                u_loss_j = ctx.subtract(unit.base_theo_base, v_base_j)
                unit_losses_map[(unit.kind, unit.unit_id)][j] = u_loss_j
                asset_losses_map[aid][j] = ctx.add(asset_losses_map[aid][j], u_loss_j)
                currency_losses_map[ccy][j] = ctx.add(currency_losses_map[ccy][j], u_loss_j)
                port_loss_j = ctx.add(port_loss_j, u_loss_j)

            if config.include_cash_in_fx_risk:
                for ccy, amt in baseline.cash_by_currency.items():
                    if ccy != base_ccy and amt != _ZERO:
                        cash_loss_j = ctx.multiply(
                            amt, ctx.subtract(baseline.fx0_map[ccy], shocked_fx[ccy])
                        )
                        currency_losses_map[ccy][j] = ctx.add(
                            currency_losses_map[ccy][j], cash_loss_j
                        )
                        port_loss_j = ctx.add(port_loss_j, cash_loss_j)

            portfolio_losses_work[j] = port_loss_j

    return _assemble_populated_empirical_result(
        portfolio=portfolio,
        baseline=baseline,
        methodology=RiskMethodology.HISTORICAL_SIMULATION,
        probability_measure=None,
        confidence_level=config.confidence_level,
        horizon=horizon,
        quantile_method=config.quantile_method,
        sample_size=n_obs,
        seed=None,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
        attribution=config.attribution,
        portfolio_losses_work=portfolio_losses_work,
        unit_losses_map=unit_losses_map,
        asset_losses_map=asset_losses_map,
        currency_losses_map=currency_losses_map,
        mc_mean_pnl_base=None,
        mc_standard_error_base=None,
        mc_effective_paths=None,
        mc_independent_units=None,
        mc_event_times_years=None,
        mc_factor_rank=None,
        flags=flags,
        warnings=warnings,
        assumptions=assumptions,
        calculated_at=calc_at,
        result_prefix="port-hist-var",
    )


def run_portfolio_parametric_delta_normal_var_es(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    base_val_res: PortfolioValuationResult,
    covariance_spec: CovarianceMatrixSpec,
    config: PortfolioParametricVarConfig,
) -> PortfolioRiskRunResult:
    """Execute multi-factor Parametric Delta-Normal Portfolio VaR, ES, and Euler attribution."""
    baseline = _extract_portfolio_baseline(
        portfolio=portfolio,
        snapshot=snapshot,
        base_val_res=base_val_res,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
        extra_decimals=[
            config.confidence_level,
            config.horizon.value,
            *((config.bars_per_year,) if config.bars_per_year is not None else ()),
            *covariance_spec.mean_vector,
        ],
    )

    k_dim = len(covariance_spec.factors)
    comp_cnt = _active_component_count_estimate(
        baseline=baseline,
        portfolio=portfolio,
        attribution=config.attribution,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
        k_factors=k_dim,
    )
    if comp_cnt > MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS:
        raise PortfolioResourceLimitError(
            f"Attribution component count ({comp_cnt}) exceeds safety limit "
            f"({MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS})."
        )

    horizon = config.horizon
    vol_divisor = (
        _DAYS_PER_YEAR if horizon.day_count == HorizonDayCount.ACT_365 else _TRADING_DAYS_PER_YEAR
    )
    cal_days = horizon.calendar_days if horizon.calendar_days is not None else horizon.value

    # Strict interior horizon (horizon < min_leg T) and BSM differentiability (T > 0, vol > 0)
    with _isolated_work_ctx(
        _EXACT_COMPARE_PRECISION, operation="Parametric horizon validation"
    ) as ctx:
        for unit in baseline.holding_units:
            for leg, l_ctx in zip(unit.legs, unit.leg_contexts, strict=True):
                if l_ctx.time_to_expiration <= _ZERO or l_ctx.volatility <= _ZERO:
                    raise RiskValidationError(
                        f"Parametric Delta-Normal requires strictly positive T and volatility; "
                        f"contract '{leg.contract.contract_id}' has T={l_ctx.time_to_expiration}, "
                        f"vol={l_ctx.volatility}."
                    )
                if horizon.value >= ctx.multiply(vol_divisor, l_ctx.time_to_expiration):
                    raise RiskConsistencyError(
                        f"Parametric Delta-Normal volatility horizon "
                        f"({horizon.value}/{vol_divisor} yr) must be strictly less than contract "
                        f"'{leg.contract.contract_id}' T={l_ctx.time_to_expiration} yr."
                    )
                if horizon.include_theta_carry and (
                    cal_days >= ctx.multiply(_DAYS_PER_YEAR, l_ctx.time_to_expiration)
                ):
                    raise RiskConsistencyError(
                        f"Parametric Delta-Normal calendar horizon ({cal_days}/365 yr) must be "
                        f"strictly less than contract '{leg.contract.contract_id}' "
                        f"time_to_expiration ({l_ctx.time_to_expiration} yr)."
                    )

    # Validate global PSD covariance matrix before quadratic sensitivity multiplication
    chol = compute_pivoted_cholesky(covariance_spec)
    factor_idx_map = {fk: idx for idx, fk in enumerate(covariance_spec.factors)}
    base_ccy = portfolio.base_currency

    spot_idx_by_asset = _resolve_spot_factor_indices(
        asset_ids=tuple(baseline.asset_spots0.keys()),
        asset_currencies=baseline.asset_currencies,
        factor_idx_map=factor_idx_map,
        source_label="covariance_spec",
    )
    for ccy in baseline.active_currencies_for_fx:
        fk = RiskFactorKey(
            factor_type=RiskFactorType.FX_LOG_RETURN, target_id=ccy, quote_currency=base_ccy
        )
        if fk not in factor_idx_map:
            raise MissingRiskMarketDataError(
                f"covariance_spec is missing required FX_LOG_RETURN factor for '{ccy}/{base_ccy}'."
            )

    annual_scale = _ONE if config.covariance_is_annualized else config.bars_per_year
    assert annual_scale is not None
    cov_mat = covariance_spec.covariance_matrix
    mean_vec = covariance_spec.mean_vector

    cov_digits = [len(val.as_tuple().digits) for row in cov_mat for val in row]
    work_prec = max(baseline.work_prec, *(cov_digits or [0]))

    flags = list(baseline.base_val_res.valuation.estimation_flags)
    for flg in covariance_spec.diagnostics.estimation_flags:
        _append_unique_flag(flags, flg)
    for flg in chol.estimation_flags:
        _append_unique_flag(flags, flg)
    if baseline.non_uniform_expiry:
        _append_unique_flag(flags, RiskEstimationFlag.NON_UNIFORM_EXPIRATION)
    if baseline.non_uniform_multiplier:
        _append_unique_flag(flags, RiskEstimationFlag.NON_UNIFORM_MULTIPLIER)
    if baseline.holding_units:
        _append_unique_flag(flags, RiskEstimationFlag.NON_LINEAR_GAMMA_OMITTED)
    if len(portfolio.active_currencies) > 1 or baseline.active_currencies_for_fx:
        _append_unique_flag(flags, RiskEstimationFlag.FX_CROSS_TERM_OMITTED)
    if all(mu == _ZERO for mu in mean_vec):
        _append_unique_flag(flags, RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO)

    warnings: list[CalculationWarning] = []
    if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags:
        warnings.append(
            CalculationWarning(
                warning_code="STALE_MARKET_CONTEXT_ALLOWED",
                message="Parametric Delta-Normal portfolio VaR evaluated with STALE inputs.",
            )
        )

    calc_at = config.calculated_at if config.calculated_at is not None else datetime.now(UTC)
    assumptions = CalculationAssumptions(
        model_name="PORTFOLIO_PARAMETRIC_DELTA_NORMAL",
        day_count_convention=horizon.day_count.value,
        compounding_convention="LINEAR_LOG_RETURN_FIRST_ORDER_DELTA_FX",
        volatility_convention="FIRST_ORDER_GAUSSIAN_FACTOR_COVARIANCE",
        notes=(
            f"factors={k_dim}",
            f"covariance_is_annualized={config.covariance_is_annualized}",
            f"bars_per_year={annual_scale}",
            f"include_cash_in_fx_risk={config.include_cash_in_fx_risk}",
        ),
    )

    if not baseline.holding_units and not baseline.has_nonzero_foreign_cash_fx:
        return _assemble_empty_risk_run_result(
            portfolio=portfolio,
            baseline=baseline,
            methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            confidence_level=config.confidence_level,
            horizon=horizon,
            quantile_method=None,
            sample_size=None,
            seed=None,
            tail_effective_weight=None,
            scenario_losses_base=None,
            mc_mean_pnl_base=None,
            mc_standard_error_base=None,
            mc_effective_paths=None,
            mc_independent_units=None,
            mc_event_times_years=None,
            mc_factor_rank=None,
            include_cash_in_fx_risk=config.include_cash_in_fx_risk,
            attribution=config.attribution,
            flags=flags,
            warnings=warnings,
            assumptions=assumptions,
            calculated_at=calc_at,
            result_prefix="port-dn-var",
        )

    with _isolated_work_ctx(work_prec, operation="Parametric factor sensitivity build") as ctx:
        h_vol = ctx.divide(horizon.value, vol_divisor)
        h_eff = ctx.multiply(h_vol, annual_scale)
        h_cal = ctx.divide(cal_days, _DAYS_PER_YEAR) if horizon.include_theta_carry else _ZERO

        total_g: list[Decimal] = [_ZERO] * k_dim
        total_theta_base = _ZERO
        unit_sens_vecs: dict[tuple[PortfolioComponentKind, str], tuple[list[Decimal], Decimal]] = {}
        asset_sens_vecs: dict[str, tuple[list[Decimal], Decimal]] = {
            aid: ([_ZERO] * k_dim, _ZERO) for aid in baseline.asset_spots0
        }
        all_curr_keys = set(baseline.active_currencies_for_fx) | {
            u.currency for u in baseline.holding_units
        }
        if config.include_cash_in_fx_risk:
            all_curr_keys.update(
                c for c, amt in baseline.cash_by_currency.items() if amt != _ZERO or c == base_ccy
            )
        elif baseline.holding_units or portfolio.cash_balances:
            all_curr_keys.add(base_ccy)
        curr_sens_vecs: dict[str, tuple[list[Decimal], Decimal]] = {
            c: ([_ZERO] * k_dim, _ZERO) for c in all_curr_keys
        }

        for unit in baseline.holding_units:
            g_u = [_ZERO] * k_dim
            theta_u_base = _ZERO
            aid = unit.asset_id
            ccy = unit.currency
            fx0 = unit.fx0
            spot0 = unit.spot0
            spot_idx = spot_idx_by_asset[aid]
            fx_idx = (
                factor_idx_map[
                    RiskFactorKey(
                        factor_type=RiskFactorType.FX_LOG_RETURN,
                        target_id=ccy,
                        quote_currency=base_ccy,
                    )
                ]
                if ccy != base_ccy
                else None
            )
            iv_idx = factor_idx_map.get(
                RiskFactorKey(
                    factor_type=RiskFactorType.IMPLIED_VOL_CHANGE, target_id=aid, tenor_bucket=None
                )
            )
            ir_idx = factor_idx_map.get(
                RiskFactorKey(
                    factor_type=RiskFactorType.INTEREST_RATE_CHANGE,
                    target_id=ccy,
                    tenor_bucket=None,
                )
            )

            for ld in unit.leg_details:
                dollar_delta = ctx.multiply(fx0, ctx.multiply(spot0, ld.delta_local))
                g_u[spot_idx] = ctx.add(g_u[spot_idx], dollar_delta)
                if fx_idx is not None:
                    g_u[fx_idx] = ctx.add(
                        g_u[fx_idx], ctx.multiply(fx0, ld.signed_theoretical_value_local)
                    )
                if iv_idx is not None:
                    g_u[iv_idx] = ctx.add(g_u[iv_idx], ctx.multiply(fx0, ld.vega_local))
                if ir_idx is not None:
                    g_u[ir_idx] = ctx.add(g_u[ir_idx], ctx.multiply(fx0, ld.rho_local))
                theta_u_base = ctx.add(theta_u_base, ctx.multiply(fx0, ld.theta_local))

            unit_sens_vecs[(unit.kind, unit.unit_id)] = (g_u, theta_u_base)

            g_a, t_a = asset_sens_vecs[aid]
            asset_sens_vecs[aid] = (
                [ctx.add(g_a[k], g_u[k]) for k in range(k_dim)],
                ctx.add(t_a, theta_u_base),
            )
            g_c, t_c = curr_sens_vecs[ccy]
            curr_sens_vecs[ccy] = (
                [ctx.add(g_c[k], g_u[k]) for k in range(k_dim)],
                ctx.add(t_c, theta_u_base),
            )
            for k in range(k_dim):
                total_g[k] = ctx.add(total_g[k], g_u[k])
            total_theta_base = ctx.add(total_theta_base, theta_u_base)

        if config.include_cash_in_fx_risk:
            for ccy, amt in baseline.cash_by_currency.items():
                if ccy != base_ccy and amt != _ZERO:
                    fx_idx = factor_idx_map[
                        RiskFactorKey(
                            factor_type=RiskFactorType.FX_LOG_RETURN,
                            target_id=ccy,
                            quote_currency=base_ccy,
                        )
                    ]
                    cash_fx_sens = ctx.multiply(amt, baseline.fx0_map[ccy])
                    g_c, t_c = curr_sens_vecs[ccy]
                    g_c[fx_idx] = ctx.add(g_c[fx_idx], cash_fx_sens)
                    curr_sens_vecs[ccy] = (g_c, t_c)
                    total_g[fx_idx] = ctx.add(total_g[fx_idx], cash_fx_sens)

        quad_var = _ZERO
        mu_p = _ZERO
        for r_i in range(k_dim):
            g_r = total_g[r_i]
            if g_r != _ZERO:
                if mean_vec[r_i] != _ZERO:
                    mu_p = ctx.add(mu_p, ctx.multiply(g_r, mean_vec[r_i]))
                row_dot = _ZERO
                row = cov_mat[r_i]
                for c_i in range(k_dim):
                    g_col = total_g[c_i]
                    if g_col != _ZERO and row[c_i] != _ZERO:
                        row_dot = ctx.add(row_dot, ctx.multiply(row[c_i], g_col))
                quad_var = ctx.add(quad_var, ctx.multiply(g_r, row_dot))

        if quad_var < _ZERO:
            if quad_var.copy_abs() <= Decimal("1e-35"):
                quad_var = _ZERO
            else:
                raise RiskCalculationError(
                    f"Portfolio sensitivity covariance form is negative ({quad_var}); "
                    "matrix violates PSD consistency."
                )

        port_var_loss_w = ctx.multiply(h_eff, quad_var)
        port_sigma = ctx.sqrt(port_var_loss_w) if port_var_loss_w > _ZERO else _ZERO
        mu_loss_port = ctx.minus(
            ctx.add(ctx.multiply(total_theta_base, h_cal), ctx.multiply(h_eff, mu_p))
        )

        z_alpha = _inv_norm_cdf_working(config.confidence_level)
        phi_z = _norm_pdf_working(z_alpha)
        es_mult = ctx.divide(phi_z, ctx.subtract(_ONE, config.confidence_level))

        if port_sigma == _ZERO:
            port_var_pub = _round_public_28(mu_loss_port)
            port_es_pub = _round_public_28(mu_loss_port)
        else:
            port_var_pub = _round_public_28(
                ctx.add(mu_loss_port, ctx.multiply(port_sigma, z_alpha))
            )
            port_es_pub = _round_public_28(ctx.add(mu_loss_port, ctx.multiply(port_sigma, es_mult)))

    if port_sigma == _ZERO and baseline.holding_units:
        _append_unique_flag(flags, RiskEstimationFlag.ZERO_DELTA_GAMMA_WARNING)
        warnings.append(
            CalculationWarning(
                warning_code="ZERO_DELTA_SENSITIVITY",
                message=(
                    "Portfolio first-order factor variance is zero; Delta-Normal collapses to "
                    "deterministic drift/theta carry and omits Gamma convexity."
                ),
            )
        )

    component_specs: list[
        tuple[PortfolioComponentKind, str, str, Decimal, list[Decimal], Decimal, bool, int | None]
    ] = []
    exhaustive_kinds: set[PortfolioComponentKind] = set()
    unit_by_key = {(u.kind, u.unit_id): u for u in baseline.holding_units}
    has_strategies = any(u.kind == PortfolioComponentKind.STRATEGY for u in baseline.holding_units)
    has_positions = any(u.kind == PortfolioComponentKind.POSITION for u in baseline.holding_units)
    holding_group_exhaustive = (
        not baseline.has_nonzero_foreign_cash_fx
        and (
            not has_strategies
            or PortfolioComponentKind.STRATEGY in config.attribution.granularities
        )
        and (
            not has_positions or PortfolioComponentKind.POSITION in config.attribution.granularities
        )
    )

    for g_kind in config.attribution.granularities:
        if g_kind == PortfolioComponentKind.ASSET:
            if not baseline.has_nonzero_foreign_cash_fx:
                exhaustive_kinds.add(PortfolioComponentKind.ASSET)
            for aid in sorted(asset_sens_vecs.keys()):
                g_a, t_a = asset_sens_vecs[aid]
                component_specs.append(
                    (
                        PortfolioComponentKind.ASSET,
                        aid,
                        base_ccy,
                        _ONE,
                        g_a,
                        t_a,
                        not baseline.has_nonzero_foreign_cash_fx,
                        None,
                    )
                )
        elif g_kind in (PortfolioComponentKind.STRATEGY, PortfolioComponentKind.POSITION):
            if holding_group_exhaustive:
                exhaustive_kinds.add(g_kind)
            for u in baseline.holding_units:
                if u.kind == g_kind:
                    g_u, t_u = unit_sens_vecs[(u.kind, u.unit_id)]
                    component_specs.append(
                        (
                            u.kind,
                            u.unit_id,
                            base_ccy,
                            unit_by_key[(u.kind, u.unit_id)].marginal_weight,
                            g_u,
                            t_u,
                            holding_group_exhaustive,
                            None,
                        )
                    )
        elif g_kind == PortfolioComponentKind.CURRENCY:
            exhaustive_kinds.add(PortfolioComponentKind.CURRENCY)
            for curr_code in sorted(curr_sens_vecs.keys()):
                g_c, t_c = curr_sens_vecs[curr_code]
                component_specs.append(
                    (
                        PortfolioComponentKind.CURRENCY,
                        curr_code,
                        base_ccy,
                        _ONE,
                        g_c,
                        t_c,
                        True,
                        None,
                    )
                )
        elif g_kind == PortfolioComponentKind.RISK_FACTOR:
            is_exh_rf = total_theta_base == _ZERO or not horizon.include_theta_carry
            if is_exh_rf:
                exhaustive_kinds.add(PortfolioComponentKind.RISK_FACTOR)
            for k_idx, fk in enumerate(covariance_spec.factors):
                g_rf = [_ZERO] * k_dim
                g_rf[k_idx] = total_g[k_idx]
                component_specs.append(
                    (
                        PortfolioComponentKind.RISK_FACTOR,
                        fk.label,
                        base_ccy,
                        _ONE,
                        g_rf,
                        _ZERO,
                        is_exh_rf,
                        k_idx,
                    )
                )

    (
        contributions,
        residuals,
        primary_kind,
        undiv_var,
        undiv_es,
        div_ben_var,
        div_ben_es,
        div_ratio,
        es_res_p,
        var_res_p,
        hhi_val,
    ) = _compute_parametric_attribution_outputs(
        port_var=port_var_pub,
        port_es=port_es_pub,
        port_sigma=port_sigma,
        h_eff=h_eff,
        h_cal=h_cal,
        covariance_matrix=cov_mat,
        mean_vector=mean_vec,
        total_sensitivities=total_g,
        total_theta_base=total_theta_base,
        z_alpha=z_alpha,
        es_mult=es_mult,
        component_specs=component_specs,
        exhaustive_kinds=frozenset(exhaustive_kinds),
        has_nonzero_foreign_cash_fx=baseline.has_nonzero_foreign_cash_fx,
        base_currency=base_ccy,
        attribution_config=config.attribution,
        work_prec=work_prec,
    )

    # Factor sensitivity report
    factor_sens_out: list[PortfolioFactorSensitivity] = []
    with _isolated_work_ctx(work_prec, operation="Factor sensitivity diagnostics") as ctx:
        sigma_g: list[Decimal] = [_ZERO] * k_dim
        for row_i in range(k_dim):
            acc = _ZERO
            for col_j in range(k_dim):
                if total_g[col_j] != _ZERO and cov_mat[row_i][col_j] != _ZERO:
                    acc = ctx.add(acc, ctx.multiply(cov_mat[row_i][col_j], total_g[col_j]))
            sigma_g[row_i] = acc

        for k_idx, fk in enumerate(covariance_spec.factors):
            gk = total_g[k_idx]
            ann_mu = ctx.multiply(mean_vec[k_idx], annual_scale)
            ann_var = ctx.multiply(cov_mat[k_idx][k_idx], annual_scale)
            rf_mu_loss = ctx.minus(ctx.multiply(h_eff, mean_vec[k_idx]))
            cov_term = (
                _ZERO
                if port_sigma == _ZERO
                else ctx.divide(ctx.multiply(h_eff, sigma_g[k_idx]), port_sigma)
            )
            m_var = ctx.add(rf_mu_loss, ctx.multiply(z_alpha, cov_term))
            m_es = ctx.add(rf_mu_loss, ctx.multiply(es_mult, cov_term))
            factor_sens_out.append(
                PortfolioFactorSensitivity(
                    factor=fk,
                    sensitivity_base=_round_public_28(gk),
                    annualized_drift=_round_public_28(ann_mu),
                    annualized_variance=_round_public_28(ann_var),
                    marginal_var_per_unit_sensitivity=_round_public_28(m_var),
                    marginal_es_per_unit_sensitivity=_round_public_28(m_es),
                    component_var_base=_round_public_28(ctx.multiply(gk, m_var)),
                    component_es_base=_round_public_28(ctx.multiply(gk, m_es)),
                )
            )

    data_quality = (
        DataQualityStatus.STALE
        if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags
        else DataQualityStatus.VALID
    )
    metadata = RiskResultMetadata(
        result_id=f"port-dn-var-{portfolio.portfolio_id}",
        currency=base_ccy,
        status=CalculationStatus.WARNING if warnings else CalculationStatus.SUCCESS,
        data_quality=data_quality,
        calculation=RiskCalculationMetadata(
            methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            confidence_level=config.confidence_level,
            horizon=horizon,
            quantile_method=None,
            sample_size=None,
            seed=None,
            calculated_at=calc_at,
            assumptions=assumptions,
            estimation_flags=tuple(flags),
        ),
        warnings=tuple(warnings),
    )
    summary = PortfolioRiskSummary(
        portfolio_id=portfolio.portfolio_id,
        base_currency=base_ccy,
        methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
        confidence_level=config.confidence_level,
        horizon=horizon,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
        portfolio_var_loss=port_var_pub,
        portfolio_es_loss=port_es_pub,
        undiversified_asset_var_sum=undiv_var,
        undiversified_asset_es_sum=undiv_es,
        diversification_benefit_var=div_ben_var,
        diversification_benefit_es=div_ben_es,
        diversification_ratio=div_ratio,
        es_allocation_residual=es_res_p,
        var_allocation_residual=var_res_p,
        hhi_risk_concentration=hhi_val,
        contributions=contributions,
        metadata=metadata,
    )
    return PortfolioRiskRunResult(
        summary=summary,
        baseline_valuation=baseline.base_val_res.valuation,
        baseline_theoretical_total_base=_round_public_28(baseline.baseline_theo_total_base),
        horizon_years_vol=horizon.volatility_years,
        horizon_years_calendar=horizon.calendar_years,
        quantile_method=None,
        sample_size=None,
        tail_effective_weight=None,
        scenario_losses_base=None,
        mc_mean_pnl_base=None,
        mc_standard_error_base=None,
        mc_effective_paths=None,
        mc_independent_units=None,
        mc_event_times_years=None,
        mc_factor_rank=chol.rank,
        factor_sensitivities=tuple(factor_sens_out),
        partition_residuals=residuals,
        primary_attribution_kind=primary_kind,
    )


def _build_portfolio_mc_event_schedule(
    *,
    baseline: _PortfolioRiskBaseline,
    horizon: RiskHorizon,
    max_time_steps: int,
    work_prec: int,
) -> tuple[
    tuple[Decimal, ...],
    tuple[Decimal, ...],
    list[tuple[int, int, Decimal]],  # t0_settled: (unit_idx, leg_idx, carry_factor)
    dict[int, list[tuple[int, int, Decimal]]],  # event_idx -> [(unit_idx, leg_idx, carry_factor)]
    list[tuple[int, int, Decimal]],  # active_legs: [(unit_idx, leg_idx, rem_t)]
    bool,
]:
    """Construct chronological event times across all portfolio holdings without double-counting."""
    vol_divisor = (
        _DAYS_PER_YEAR if horizon.day_count == HorizonDayCount.ACT_365 else _TRADING_DAYS_PER_YEAR
    )
    cal_days = horizon.calendar_days if horizon.calendar_days is not None else horizon.value

    t0_settled: list[tuple[int, int, Decimal]] = []
    event_settled_raw: list[tuple[int, int, Decimal]] = []
    active_legs: list[tuple[int, int, Decimal]] = []

    with _isolated_work_ctx(
        _EXACT_COMPARE_PRECISION, operation="Portfolio MC event schedule"
    ) as ctx:
        h_vol_w = ctx.divide(horizon.value, vol_divisor)
        if horizon.include_theta_carry and cal_days > _ZERO:
            h_cal_w = ctx.divide(cal_days, _DAYS_PER_YEAR)
            unique_events_set: set[Decimal] = {h_cal_w}
            for u_idx, unit in enumerate(baseline.holding_units):
                for l_idx, l_ctx in enumerate(unit.leg_contexts):
                    t0 = l_ctx.time_to_expiration
                    if t0 == _ZERO:
                        t0_settled.append((u_idx, l_idx, l_ctx.risk_free_rate))
                    elif ctx.multiply(_DAYS_PER_YEAR, t0) <= cal_days:
                        unique_events_set.add(t0)
                        event_settled_raw.append((u_idx, l_idx, t0))
                    else:
                        active_legs.append((u_idx, l_idx, ctx.subtract(t0, h_cal_w)))

            sorted_events = tuple(sorted(unique_events_set))
            if len(sorted_events) > max_time_steps:
                raise RiskResourceLimitError(
                    f"Multi-expiry portfolio event step count ({len(sorted_events)}) exceeds "
                    f"max_time_steps ({max_time_steps})."
                )
            event_idx_by_time = {t_val: idx for idx, t_val in enumerate(sorted_events)}
            dt_vols: list[Decimal] = []
            prev_t = _ZERO
            for t_val in sorted_events:
                dt_cal = ctx.subtract(t_val, prev_t)
                dt_vols.append(ctx.multiply(h_vol_w, ctx.divide(dt_cal, h_cal_w)))
                prev_t = t_val

            t0_out: list[tuple[int, int, Decimal]] = []
            for u_idx, l_idx, r_rate in t0_settled:
                cf_0 = (
                    _ONE
                    if h_cal_w == _ZERO
                    else _exp_working(ctx.multiply(r_rate, h_cal_w), work_prec)
                )
                t0_out.append((u_idx, l_idx, cf_0))

            settled_at_event: dict[int, list[tuple[int, int, Decimal]]] = {
                e_i: [] for e_i in range(len(sorted_events))
            }
            for u_idx, l_idx, t0 in event_settled_raw:
                e_i = event_idx_by_time[t0]
                carry_dt = ctx.subtract(h_cal_w, t0)
                r_rate = baseline.holding_units[u_idx].leg_contexts[l_idx].risk_free_rate
                cf = (
                    _ONE
                    if carry_dt == _ZERO
                    else _exp_working(ctx.multiply(r_rate, carry_dt), work_prec)
                )
                settled_at_event[e_i].append((u_idx, l_idx, cf))

            return (
                sorted_events,
                tuple(dt_vols),
                t0_out,
                settled_at_event,
                active_legs,
                False,
            )

        # Instantaneous horizon (include_theta_carry=False or calendar_days == 0)
        for u_idx, unit in enumerate(baseline.holding_units):
            for l_idx, l_ctx in enumerate(unit.leg_contexts):
                t0 = l_ctx.time_to_expiration
                if t0 == _ZERO:
                    t0_settled.append((u_idx, l_idx, _ONE))
                elif not horizon.include_theta_carry and horizon.value >= ctx.multiply(
                    vol_divisor, t0
                ):
                    raise RiskConsistencyError(
                        f"Portfolio Monte Carlo horizon ({horizon.value}/{vol_divisor} yr) meets "
                        f"or exceeds contract '{unit.legs[l_idx].contract.contract_id}' T={t0} "
                        "with include_theta_carry=False; set include_theta_carry=True."
                    )
                else:
                    active_legs.append((u_idx, l_idx, t0))

        t0_inst = [(u_i, l_i, _ONE) for u_i, l_i, _ in t0_settled]
        return (
            (),
            (h_vol_w,),
            t0_inst,
            {},
            active_legs,
            True,
        )


def run_portfolio_monte_carlo_var_es(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    base_val_res: PortfolioValuationResult,
    covariance_spec: CovarianceMatrixSpec,
    config: PortfolioMonteCarloConfig,
) -> PortfolioRiskRunResult:
    """Execute correlated Multi-Factor Portfolio Monte Carlo simulation & Euler ES attribution."""
    unsupported_factors = [
        fk
        for fk in covariance_spec.factors
        if fk.factor_type not in (RiskFactorType.SPOT_LOG_RETURN, RiskFactorType.FX_LOG_RETURN)
    ]
    if unsupported_factors:
        raise UnsupportedRiskMethodologyError(
            "Multi-factor GBM Portfolio Monte Carlo supports SPOT_LOG_RETURN and FX_LOG_RETURN "
            f"factors only; received {[fk.label for fk in unsupported_factors]}."
        )

    factor_idx_map = {fk: idx for idx, fk in enumerate(covariance_spec.factors)}
    drift_override_map: dict[RiskFactorKey, Decimal] = {}
    for ov in config.physical_drift_overrides:
        if ov.factor not in factor_idx_map:
            raise RiskConsistencyError(
                f"physical_drift_overrides factor '{ov.factor.label}' does not exist in "
                "covariance_spec.factors."
            )
        drift_override_map[ov.factor] = ov.annualized_drift

    baseline = _extract_portfolio_baseline(
        portfolio=portfolio,
        snapshot=snapshot,
        base_val_res=base_val_res,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
        extra_decimals=[
            config.confidence_level,
            config.horizon.value,
            *((config.bars_per_year,) if config.bars_per_year is not None else ()),
            *covariance_spec.mean_vector,
            *drift_override_map.values(),
        ],
    )

    base_ccy = portfolio.base_currency
    spot_factor_by_asset = _resolve_spot_factor_indices(
        asset_ids=tuple(baseline.asset_spots0.keys()),
        asset_currencies=baseline.asset_currencies,
        factor_idx_map=factor_idx_map,
        source_label="covariance_spec",
    )

    fx_factor_by_ccy: dict[str, int] = {}
    for ccy in baseline.active_currencies_for_fx:
        fk = RiskFactorKey(
            factor_type=RiskFactorType.FX_LOG_RETURN, target_id=ccy, quote_currency=base_ccy
        )
        if fk not in factor_idx_map:
            raise MissingRiskMarketDataError(
                f"covariance_spec is missing required FX_LOG_RETURN factor for '{ccy}/{base_ccy}'."
            )
        fx_factor_by_ccy[ccy] = factor_idx_map[fk]

    cov_digits = [
        len(val.as_tuple().digits) for row in covariance_spec.covariance_matrix for val in row
    ]
    work_prec = max(baseline.work_prec, *(cov_digits or [0]))

    horizon = config.horizon
    event_times_cal, dt_vols, t0_settled, settled_at_event, active_legs, _is_instant = (
        _build_portfolio_mc_event_schedule(
            baseline=baseline,
            horizon=horizon,
            max_time_steps=config.max_time_steps,
            work_prec=work_prec,
        )
    )

    # Pre-execution resource caps before factorization or RNG allocation
    n_paths = config.num_paths
    if n_paths > MAX_PORTFOLIO_MC_PATHS:
        raise RiskResourceLimitError(
            f"num_paths ({n_paths}) exceeds MAX_PORTFOLIO_MC_PATHS ({MAX_PORTFOLIO_MC_PATHS})."
        )
    n_steps = len(dt_vols)
    k_dim = len(covariance_spec.factors)
    op_budget = n_paths * max(1, n_steps) * max(1, k_dim)
    if op_budget > MAX_PORTFOLIO_MC_OP_BUDGET:
        raise RiskResourceLimitError(
            f"Portfolio MC operation budget ({op_budget}) exceeds MAX_PORTFOLIO_MC_OP_BUDGET "
            f"({MAX_PORTFOLIO_MC_OP_BUDGET})."
        )
    active_pos_cnt = max(1, base_val_res.valuation.active_position_count)
    reval_ops = n_paths * active_pos_cnt
    if reval_ops > MAX_PORTFOLIO_MC_REVAL_OPS:
        raise RiskResourceLimitError(
            f"Portfolio MC revaluation budget ({reval_ops}) exceeds MAX_PORTFOLIO_MC_REVAL_OPS "
            f"({MAX_PORTFOLIO_MC_REVAL_OPS})."
        )
    comp_cnt = _active_component_count_estimate(
        baseline=baseline,
        portfolio=portfolio,
        attribution=config.attribution,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
    )
    if comp_cnt > MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS:
        raise PortfolioResourceLimitError(
            f"Attribution component count ({comp_cnt}) exceeds safety limit "
            f"({MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS})."
        )

    chol = compute_pivoted_cholesky(covariance_spec)
    rank = chol.rank
    b_mat = chol.factor_matrix
    annual_scale = _ONE if config.covariance_is_annualized else config.bars_per_year
    assert annual_scale is not None

    relevant_factor_indices = sorted(
        set(spot_factor_by_asset.values()) | set(fx_factor_by_ccy.values())
    )
    mu_ann_by_idx: list[Decimal] = []
    var_ann_by_idx: list[Decimal] = []
    with _isolated_work_ctx(work_prec, operation="Portfolio MC drift/variance setup") as ctx:
        sqrt_ann = ctx.sqrt(annual_scale)
        for f_idx, fk in enumerate(covariance_spec.factors):
            mu_val = (
                drift_override_map[fk]
                if fk in drift_override_map
                else ctx.multiply(covariance_spec.mean_vector[f_idx], annual_scale)
            )
            var_val = ctx.multiply(covariance_spec.covariance_matrix[f_idx][f_idx], annual_scale)
            mu_ann_by_idx.append(mu_val)
            var_ann_by_idx.append(var_val)

        b_eff: list[list[Decimal]] = [
            [ctx.multiply(b_mat[f_idx][m_i], sqrt_ann) for m_i in range(rank)]
            for f_idx in range(k_dim)
        ]
        sqrt_dt_vols = [ctx.sqrt(dt_v) for dt_v in dt_vols]
        drift_steps: list[list[Decimal]] = [
            [
                ctx.multiply(
                    ctx.subtract(mu_ann_by_idx[f_idx], ctx.multiply(_HALF, var_ann_by_idx[f_idx])),
                    dt_vols[step_i],
                )
                for step_i in range(n_steps)
            ]
            for f_idx in range(k_dim)
        ]

    flags = list(baseline.base_val_res.valuation.estimation_flags)
    for flg in covariance_spec.diagnostics.estimation_flags:
        _append_unique_flag(flags, flg)
    for flg in chol.estimation_flags:
        _append_unique_flag(flags, flg)
    if baseline.non_uniform_expiry:
        _append_unique_flag(flags, RiskEstimationFlag.NON_UNIFORM_EXPIRATION)
    if baseline.non_uniform_multiplier:
        _append_unique_flag(flags, RiskEstimationFlag.NON_UNIFORM_MULTIPLIER)
    if t0_settled or any(bool(v) for v in settled_at_event.values()):
        _append_unique_flag(flags, RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)
    if (
        relevant_factor_indices
        and all(mu_ann_by_idx[idx] == _ZERO for idx in relevant_factor_indices)
    ) or not relevant_factor_indices:
        _append_unique_flag(flags, RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO)

    with _isolated_work_ctx(_EXACT_COMPARE_PRECISION, operation="Tail observation check") as ctx:
        eff_tail_obs = ctx.multiply(ctx.subtract(_ONE, config.confidence_level), Decimal(n_paths))
    if eff_tail_obs < _TAIL_SAMPLE_WARNING_THRESHOLD:
        _append_unique_flag(flags, RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS)

    warnings: list[CalculationWarning] = []
    if RiskEstimationFlag.STALE_INPUT_ALLOWED in flags:
        warnings.append(
            CalculationWarning(
                warning_code="STALE_MARKET_CONTEXT_ALLOWED",
                message="Portfolio Monte Carlo simulation evaluated with STALE market inputs.",
            )
        )
    if RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS in flags:
        warnings.append(
            CalculationWarning(
                warning_code="INSUFFICIENT_TAIL_OBSERVATIONS",
                message=(
                    f"Expected tail count (1 - alpha) * N = {eff_tail_obs} is below 5; "
                    "Monte Carlo tail VaR/ES carry high finite-sample variance."
                ),
            )
        )

    calc_at = config.calculated_at if config.calculated_at is not None else datetime.now(UTC)
    assumptions = CalculationAssumptions(
        model_name="PORTFOLIO_MULTI_FACTOR_GBM_MONTE_CARLO",
        day_count_convention=horizon.day_count.value,
        compounding_convention="CONTINUOUS_LOCAL_SETTLEMENT_CARRY_BEFORE_FX",
        volatility_convention="BLACK_SCHOLES_MERTON_FIXED_VOLATILITY",
        notes=(
            f"num_paths={n_paths}",
            f"seed={config.seed}",
            f"antithetic={config.antithetic}",
            f"factor_dim={k_dim}",
            f"factor_rank={rank}",
            f"event_steps={n_steps}",
            f"include_cash_in_fx_risk={config.include_cash_in_fx_risk}",
        ),
    )

    n_units = n_paths // 2 if config.antithetic else n_paths

    if not baseline.holding_units and not baseline.has_nonzero_foreign_cash_fx:
        return _assemble_empty_risk_run_result(
            portfolio=portfolio,
            baseline=baseline,
            methodology=RiskMethodology.MONTE_CARLO,
            probability_measure=ProbabilityMeasure.PHYSICAL,
            confidence_level=config.confidence_level,
            horizon=horizon,
            quantile_method=config.quantile_method,
            sample_size=n_paths,
            seed=config.seed,
            tail_effective_weight=_round_public_28(eff_tail_obs),
            scenario_losses_base=(_ZERO,) * n_paths,
            mc_mean_pnl_base=_ZERO,
            mc_standard_error_base=_ZERO,
            mc_effective_paths=n_paths,
            mc_independent_units=n_units,
            mc_event_times_years=tuple(_round_public_28(t) for t in event_times_cal),
            mc_factor_rank=rank,
            include_cash_in_fx_risk=config.include_cash_in_fx_risk,
            attribution=config.attribution,
            flags=flags,
            warnings=warnings,
            assumptions=assumptions,
            calculated_at=calc_at,
            result_prefix="port-mc-var",
        )

    # Precompute t0 settled local cash compounded to h_cal per holding unit
    n_holdings = len(baseline.holding_units)
    t0_unit_local = [_ZERO] * n_holdings
    with _isolated_work_ctx(work_prec, operation="Portfolio MC t0 boundary carry") as ctx:
        for u_idx, l_idx, cf_0 in t0_settled:
            unit = baseline.holding_units[u_idx]
            leg = unit.legs[l_idx]
            pay0 = calculate_contract_expiry_payoff(
                contract=leg.contract,
                expiry_price=unit.spot0,
                quantity=leg.quantity,
                direction=leg.direction,
            )
            t0_unit_local[u_idx] = ctx.add(t0_unit_local[u_idx], ctx.multiply(pay0, cf_0))

    portfolio_losses_work: list[Decimal] = []
    unit_losses_map: dict[tuple[PortfolioComponentKind, str], list[Decimal]] = {
        (u.kind, u.unit_id): [] for u in baseline.holding_units
    }
    asset_losses_map: dict[str, list[Decimal]] = {aid: [] for aid in baseline.asset_spots0}
    all_curr_keys = set(baseline.active_currencies_for_fx) | {
        u.currency for u in baseline.holding_units
    }
    if config.include_cash_in_fx_risk:
        all_curr_keys.update(
            c for c, amt in baseline.cash_by_currency.items() if amt != _ZERO or c == base_ccy
        )
    elif baseline.holding_units or portfolio.cash_balances:
        all_curr_keys.add(base_ccy)
    currency_losses_map: dict[str, list[Decimal]] = {ccy: [] for ccy in all_curr_keys}
    unit_pnls: list[Decimal] = []

    def _record_terminal_path(
        *,
        spots_end: dict[str, Decimal],
        fx_end: dict[str, Decimal],
        settled_loc_by_unit: list[Decimal],
    ) -> Decimal:
        with _isolated_work_ctx(work_prec, operation="Portfolio MC path revaluation") as ctx:
            term_loc_by_unit = list(settled_loc_by_unit)
            for u_idx, l_idx, rem_t in active_legs:
                unit = baseline.holding_units[u_idx]
                leg = unit.legs[l_idx]
                l_ctx = unit.leg_contexts[l_idx]
                u_price = calculate_bsm_contract_price(
                    contract=leg.contract,
                    spot_price=spots_end[unit.asset_id],
                    time_to_expiration=rem_t,
                    risk_free_rate=l_ctx.risk_free_rate,
                    volatility=l_ctx.volatility,
                ).theoretical_price
                d_sign = _ONE if leg.direction == PositionDirection.LONG else -_ONE
                leg_loc = ctx.multiply(
                    d_sign,
                    ctx.multiply(leg.quantity, ctx.multiply(leg.contract.multiplier, u_price)),
                )
                term_loc_by_unit[u_idx] = ctx.add(term_loc_by_unit[u_idx], leg_loc)

            asset_acc = dict.fromkeys(asset_losses_map, _ZERO)
            curr_acc = dict.fromkeys(currency_losses_map, _ZERO)
            port_loss_p = _ZERO
            for u_idx, unit in enumerate(baseline.holding_units):
                v_base_p = ctx.multiply(term_loc_by_unit[u_idx], fx_end[unit.currency])
                loss_u = ctx.subtract(unit.base_theo_base, v_base_p)
                unit_losses_map[(unit.kind, unit.unit_id)].append(loss_u)
                asset_acc[unit.asset_id] = ctx.add(asset_acc[unit.asset_id], loss_u)
                curr_acc[unit.currency] = ctx.add(curr_acc[unit.currency], loss_u)
                port_loss_p = ctx.add(port_loss_p, loss_u)

            if config.include_cash_in_fx_risk:
                for ccy, amt in baseline.cash_by_currency.items():
                    if ccy != base_ccy and amt != _ZERO:
                        cash_loss = ctx.multiply(
                            amt, ctx.subtract(baseline.fx0_map[ccy], fx_end[ccy])
                        )
                        curr_acc[ccy] = ctx.add(curr_acc[ccy], cash_loss)
                        port_loss_p = ctx.add(port_loss_p, cash_loss)

            for aid, a_loss in asset_acc.items():
                asset_losses_map[aid].append(a_loss)
            for c_code, c_loss in curr_acc.items():
                currency_losses_map[c_code].append(c_loss)

            portfolio_losses_work.append(port_loss_p)
            return ctx.minus(port_loss_p)

    if rank == 0:
        # Pure deterministic evolution across all steps
        with _isolated_work_ctx(work_prec, operation="Portfolio MC deterministic rank-0") as ctx:
            spots_det = dict(baseline.asset_spots0)
            fx_det = {c: baseline.fx0_map[c] for c in baseline.active_currencies_for_fx}
            fx_det[base_ccy] = _ONE
            settled_det = list(t0_unit_local)
            for step_i in range(n_steps):
                for aid, f_idx in spot_factor_by_asset.items():
                    spots_det[aid] = ctx.multiply(
                        spots_det[aid], _exp_working(drift_steps[f_idx][step_i], work_prec)
                    )
                for ccy, f_idx in fx_factor_by_ccy.items():
                    fx_det[ccy] = ctx.multiply(
                        fx_det[ccy], _exp_working(drift_steps[f_idx][step_i], work_prec)
                    )
                for u_idx, l_idx, cf_step in settled_at_event.get(step_i, ()):
                    unit = baseline.holding_units[u_idx]
                    leg = unit.legs[l_idx]
                    pay = calculate_contract_expiry_payoff(
                        contract=leg.contract,
                        expiry_price=spots_det[unit.asset_id],
                        quantity=leg.quantity,
                        direction=leg.direction,
                    )
                    settled_det[u_idx] = ctx.add(settled_det[u_idx], ctx.multiply(pay, cf_step))

        for _ in range(n_units):
            if config.antithetic:
                pnl_p = _record_terminal_path(
                    spots_end=spots_det, fx_end=fx_det, settled_loc_by_unit=settled_det
                )
                pnl_m = _record_terminal_path(
                    spots_end=spots_det, fx_end=fx_det, settled_loc_by_unit=settled_det
                )
                with _isolated_work_ctx(
                    work_prec, operation="Antithetic deterministic mean"
                ) as ctx:
                    unit_pnls.append(ctx.multiply(_HALF, ctx.add(pnl_p, pnl_m)))
            else:
                pnl_p = _record_terminal_path(
                    spots_end=spots_det, fx_end=fx_det, settled_loc_by_unit=settled_det
                )
                unit_pnls.append(pnl_p)
    else:
        uniforms = _generate_dyadic_uniforms(config.seed, n_units * n_steps * rank)
        u_pos = 0
        for _ in range(n_units):
            with _isolated_work_ctx(work_prec, operation="Portfolio MC path stepping") as ctx:
                spots_p = dict(baseline.asset_spots0)
                fx_p = {c: baseline.fx0_map[c] for c in baseline.active_currencies_for_fx}
                fx_p[base_ccy] = _ONE
                settled_p = list(t0_unit_local)

                if config.antithetic:
                    spots_m = dict(baseline.asset_spots0)
                    fx_m = {c: baseline.fx0_map[c] for c in baseline.active_currencies_for_fx}
                    fx_m[base_ccy] = _ONE
                    settled_m = list(t0_unit_local)

                for step_i in range(n_steps):
                    z_indep = [_inv_norm_cdf_mc(uniforms[u_pos + m_i]) for m_i in range(rank)]
                    u_pos += rank
                    rt_dt = sqrt_dt_vols[step_i]

                    for aid, f_idx in spot_factor_by_asset.items():
                        corr_dot = _ZERO
                        row_b = b_eff[f_idx]
                        for m_i in range(rank):
                            if row_b[m_i] != _ZERO:
                                corr_dot = ctx.add(corr_dot, ctx.multiply(row_b[m_i], z_indep[m_i]))
                        dw = ctx.multiply(rt_dt, corr_dot)
                        d_f = drift_steps[f_idx][step_i]
                        spots_p[aid] = ctx.multiply(
                            spots_p[aid], _exp_working(ctx.add(d_f, dw), work_prec)
                        )
                        if config.antithetic:
                            spots_m[aid] = ctx.multiply(
                                spots_m[aid], _exp_working(ctx.subtract(d_f, dw), work_prec)
                            )

                    for ccy, f_idx in fx_factor_by_ccy.items():
                        corr_dot = _ZERO
                        row_b = b_eff[f_idx]
                        for m_i in range(rank):
                            if row_b[m_i] != _ZERO:
                                corr_dot = ctx.add(corr_dot, ctx.multiply(row_b[m_i], z_indep[m_i]))
                        dw = ctx.multiply(rt_dt, corr_dot)
                        d_f = drift_steps[f_idx][step_i]
                        fx_p[ccy] = ctx.multiply(
                            fx_p[ccy], _exp_working(ctx.add(d_f, dw), work_prec)
                        )
                        if config.antithetic:
                            fx_m[ccy] = ctx.multiply(
                                fx_m[ccy], _exp_working(ctx.subtract(d_f, dw), work_prec)
                            )

                    for u_idx, l_idx, cf_step in settled_at_event.get(step_i, ()):
                        unit = baseline.holding_units[u_idx]
                        leg = unit.legs[l_idx]
                        pay_p = calculate_contract_expiry_payoff(
                            contract=leg.contract,
                            expiry_price=spots_p[unit.asset_id],
                            quantity=leg.quantity,
                            direction=leg.direction,
                        )
                        settled_p[u_idx] = ctx.add(settled_p[u_idx], ctx.multiply(pay_p, cf_step))
                        if config.antithetic:
                            pay_m = calculate_contract_expiry_payoff(
                                contract=leg.contract,
                                expiry_price=spots_m[unit.asset_id],
                                quantity=leg.quantity,
                                direction=leg.direction,
                            )
                            settled_m[u_idx] = ctx.add(
                                settled_m[u_idx], ctx.multiply(pay_m, cf_step)
                            )

            if config.antithetic:
                pnl_p = _record_terminal_path(
                    spots_end=spots_p, fx_end=fx_p, settled_loc_by_unit=settled_p
                )
                pnl_m = _record_terminal_path(
                    spots_end=spots_m, fx_end=fx_m, settled_loc_by_unit=settled_m
                )
                with _isolated_work_ctx(work_prec, operation="Antithetic unit mean") as ctx:
                    unit_pnls.append(ctx.multiply(_HALF, ctx.add(pnl_p, pnl_m)))
            else:
                pnl_p = _record_terminal_path(
                    spots_end=spots_p, fx_end=fx_p, settled_loc_by_unit=settled_p
                )
                unit_pnls.append(pnl_p)

    mean_pnl_w, _, se_pnl_w = _scaled_two_pass_mean_std_se(unit_pnls)

    return _assemble_populated_empirical_result(
        portfolio=portfolio,
        baseline=baseline,
        methodology=RiskMethodology.MONTE_CARLO,
        probability_measure=ProbabilityMeasure.PHYSICAL,
        confidence_level=config.confidence_level,
        horizon=horizon,
        quantile_method=config.quantile_method,
        sample_size=n_paths,
        seed=config.seed,
        include_cash_in_fx_risk=config.include_cash_in_fx_risk,
        attribution=config.attribution,
        portfolio_losses_work=portfolio_losses_work,
        unit_losses_map=unit_losses_map,
        asset_losses_map=asset_losses_map,
        currency_losses_map=currency_losses_map,
        mc_mean_pnl_base=_round_public_28(mean_pnl_w),
        mc_standard_error_base=_round_public_28(se_pnl_w),
        mc_effective_paths=n_paths,
        mc_independent_units=n_units,
        mc_event_times_years=tuple(_round_public_28(t) for t in event_times_cal),
        mc_factor_rank=rank,
        flags=flags,
        warnings=warnings,
        assumptions=assumptions,
        calculated_at=calc_at,
        result_prefix="port-mc-var",
    )


__all__ = [
    "run_portfolio_historical_var_es",
    "run_portfolio_monte_carlo_var_es",
    "run_portfolio_parametric_delta_normal_var_es",
]

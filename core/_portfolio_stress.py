"""Pure-Decimal Phase 9.6 Portfolio Stress Testing, Replay, Comparison & Reverse Search."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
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

from core.enums import (
    DataQualityStatus,
    HistoricalReplayCoverage,
    PortfolioScenarioKind,
    PortfolioValuationMethod,
    PositionDirection,
    RateShockUnit,
    ReverseStressStatus,
    RiskEstimationFlag,
    RiskFactorType,
    ShockMode,
    StressScenarioCategory,
)
from core.exceptions import (
    CurrencyMismatchError,
    PortfolioConsistencyError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
)
from core.models.covariance import AlignedFactorReturns, CovarianceMatrixSpec, RiskFactorKey
from core.models.greeks import _invariant_precision
from core.models.portfolio import (
    Portfolio,
    PortfolioPosition,
    PortfolioScenarioResult,
)
from core.models.portfolio_stress import (
    MAX_REVERSE_STRESS_ITERATIONS,
    MAX_REVERSE_STRESS_SCAN_POINTS,
    MAX_STRESS_COMPUTE_OPS,
    MAX_STRESS_REVALUATIONS,
    MAX_STRESS_SCENARIOS_PER_BATCH,
    MAX_STRESS_SENSITIVITY_GRID_POINTS,
    MAX_STRESS_SHOCKS_PER_SCENARIO,
    HistoricalCrisisMetadata,
    PortfolioStressScenario,
    ReverseStressResult,
    StressAssetOutcome,
    StressAttributionResult,
    StressComparisonEntry,
    StressComparisonResult,
    StressCurrencyOutcome,
    StressFactorShock,
    StressPortfolioSummary,
    StressPositionOutcome,
    StressScenarioAssumptions,
    StressScenarioEvaluation,
    StressScenarioSet,
    StressSensitivityPoint,
    StressSensitivityResult,
    StressStrategyOutcome,
)
from core.models.portfolio_valuation import (
    CANONICAL_OMITTED_CROSS_TERMS,
    AssetScenarioShock,
    CurrencyRateScenarioShock,
    FxScenarioShock,
    PortfolioMarketSnapshot,
    PortfolioScenarioSpec,
    PortfolioValuationResult,
    PositionValuationDetail,
)
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions
from core.payoff import calculate_contract_expiry_payoff
from core.pricing import calculate_bsm_contract_price
from core.risk import _exp_working
from core.validators import CALCULATION_DECIMAL_PRECISION, coerce_strict_decimal

_PUBLIC_PRECISION: int = CALCULATION_DECIMAL_PRECISION
_EXACT_COMPARE_PRECISION: int = 2_050
_WORK_PRECISION_FLOOR: int = 80
_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_HALF = Decimal("0.5")
_DAYS_PER_YEAR = Decimal("365")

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
def _isolated_ctx(
    prec: int = _WORK_PRECISION_FLOOR,
    *,
    operation: str = "Portfolio stress calculation",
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
            "Calculated stress value overflows supported 28-digit public Decimal range."
        ) from exc
    if not rounded.is_finite():
        raise RiskCalculationError("Calculated stress value is not finite.")
    return _ZERO if rounded == _ZERO else rounded


def _normalize_zero(value: Decimal) -> Decimal:
    return _ZERO if value == _ZERO else value


def _append_flag(flags: list[RiskEstimationFlag], flag: RiskEstimationFlag) -> None:
    if flag not in flags:
        flags.append(flag)


def _map_to_portfolio_scenario_kind(category: StressScenarioCategory) -> PortfolioScenarioKind:
    if category == StressScenarioCategory.HISTORICAL:
        return PortfolioScenarioKind.HISTORICAL_CRISIS_REPLAY
    if category in (StressScenarioCategory.HYPOTHETICAL, StressScenarioCategory.COMBINED):
        return PortfolioScenarioKind.HYPOTHETICAL_STRESS
    return PortfolioScenarioKind.DETERMINISTIC_SHOCK


def _check_expiry_boundary(*, days: Decimal, base_time: Decimal, contract_id: str) -> bool:
    with _isolated_ctx(_EXACT_COMPARE_PRECISION, operation="Stress expiry boundary") as ctx:
        max_days = ctx.multiply(_DAYS_PER_YEAR, base_time)
        if days > max_days:
            dt_pub = _round_public_28(ctx.divide(days, _DAYS_PER_YEAR))
            raise RiskConsistencyError(
                f"Stress horizon ({days} calendar days = {dt_pub} yr) exceeds contract "
                f"'{contract_id}' baseline time_to_expiration ({base_time} yr)."
            )
        return days == max_days


def _resolve_active_contract_assets(
    portfolio: Portfolio,
) -> tuple[dict[str, str], dict[str, date]]:
    contract_asset: dict[str, str] = {}
    contract_exp: dict[str, date] = {}
    for p in portfolio.active_standalone_positions:
        c = p.position.contract
        contract_asset[c.contract_id] = c.underlying_asset_id
        contract_exp[c.contract_id] = c.expiration_date
    for s in portfolio.active_strategies:
        for m in s.member_positions:
            if m.is_open:
                c = m.position.contract
                contract_asset[c.contract_id] = c.underlying_asset_id
                contract_exp[c.contract_id] = c.expiration_date
    return contract_asset, contract_exp


def _resolve_stress_factor_maps(
    *,
    portfolio: Portfolio,
    base_res: PortfolioValuationResult,
    scenario: PortfolioStressScenario,
    contract_tenor_buckets: Mapping[str, str] | None,
) -> tuple[
    dict[str, Decimal],  # spot log-return by asset_id
    dict[str, Decimal],  # fx log-return by currency
    dict[str, Decimal],  # resolved vol change by contract_id
    dict[str, Decimal],  # resolved rate change by currency
    tuple[RiskFactorKey, ...],  # ignored unheld factors
    tuple[RiskFactorKey, ...],  # unshocked active factors
    bool,  # heterogeneous vol across legs of same asset
]:
    registered_assets_map = {a.asset_id: a.currency for a in portfolio.assets}
    registered_assets = set(registered_assets_map.keys())
    active_asset_ids = {ae.asset_id for ae in base_res.valuation.asset_exposures}
    active_currencies = set(portfolio.active_currencies)
    known_currencies = active_currencies | {a.currency for a in portfolio.assets}
    contract_asset, contract_exp = _resolve_active_contract_assets(portfolio)
    base_ccy = portfolio.base_currency
    allow_unused = scenario.assumptions.allow_unused_factors

    spot_shocks: dict[str, Decimal] = {}
    fx_shocks: dict[str, Decimal] = {}
    iv_base_asset: dict[str, Decimal] = {}
    iv_by_tenor: dict[tuple[str, str], Decimal] = {}
    iv_by_contract: dict[str, Decimal] = {}
    rate_base_curr: dict[str, Decimal] = {}
    rate_tenors_seen: dict[str, list[str]] = {}
    ignored_unheld: list[RiskFactorKey] = []

    for sh in scenario.factor_shocks:
        fk = sh.factor
        ft = fk.factor_type
        if ft == RiskFactorType.SPOT_LOG_RETURN:
            aid = fk.target_id
            if aid not in registered_assets:
                if not allow_unused:
                    raise PortfolioConsistencyError(
                        f"Scenario '{scenario.scenario_id}' references unregistered "
                        f"SPOT_LOG_RETURN asset '{aid}'."
                    )
                ignored_unheld.append(fk)
                continue
            if fk.quote_currency is not None and fk.quote_currency != registered_assets_map[aid]:
                raise CurrencyMismatchError(
                    f"Scenario '{scenario.scenario_id}' SPOT_LOG_RETURN factor '{fk.label}' "
                    f"quotes currency '{fk.quote_currency}', which conflicts with asset "
                    f"currency '{registered_assets_map[aid]}'."
                )
            if aid not in active_asset_ids:
                if not allow_unused:
                    raise PortfolioConsistencyError(
                        f"Scenario '{scenario.scenario_id}' references asset '{aid}' with no "
                        "active holdings."
                    )
                ignored_unheld.append(fk)
                continue
            if aid in spot_shocks:
                raise PortfolioConsistencyError(
                    f"Scenario '{scenario.scenario_id}' contains duplicate SPOT_LOG_RETURN shocks "
                    f"for asset '{aid}'."
                )
            spot_shocks[aid] = sh.shock_value

        elif ft == RiskFactorType.FX_LOG_RETURN:
            if fk.quote_currency != base_ccy:
                raise CurrencyMismatchError(
                    f"Scenario '{scenario.scenario_id}' FX factor '{fk.label}' quotes "
                    f"'{fk.quote_currency}', which conflicts with base_currency '{base_ccy}'."
                )
            ccy = fk.target_id
            if ccy not in active_currencies:
                if not allow_unused:
                    raise PortfolioConsistencyError(
                        f"Scenario '{scenario.scenario_id}' FX factor '{fk.label}' references "
                        f"inactive currency '{ccy}'."
                    )
                ignored_unheld.append(fk)
                continue
            fx_shocks[ccy] = sh.shock_value

        elif ft == RiskFactorType.IMPLIED_VOL_CHANGE:
            aid = fk.target_id
            if sh.contract_id is not None:
                if sh.contract_id not in contract_asset:
                    raise PortfolioConsistencyError(
                        f"Scenario '{scenario.scenario_id}' IMPLIED_VOL_CHANGE references unknown "
                        f"or inactive contract_id '{sh.contract_id}'."
                    )
                if contract_asset[sh.contract_id] != aid:
                    raise PortfolioConsistencyError(
                        f"Scenario '{scenario.scenario_id}' contract '{sh.contract_id}' belongs "
                        f"to asset '{contract_asset[sh.contract_id]}', not '{aid}'."
                    )
                iv_by_contract[sh.contract_id] = sh.shock_value
            elif fk.tenor_bucket is not None:
                if aid not in active_asset_ids:
                    if not allow_unused:
                        raise PortfolioConsistencyError(
                            f"Scenario '{scenario.scenario_id}' IMPLIED_VOL_CHANGE references "
                            f"asset '{aid}' with no active holdings."
                        )
                    ignored_unheld.append(fk)
                    continue
                iv_by_tenor[(aid, fk.tenor_bucket)] = sh.shock_value
            else:
                if aid not in active_asset_ids:
                    if not allow_unused:
                        raise PortfolioConsistencyError(
                            f"Scenario '{scenario.scenario_id}' IMPLIED_VOL_CHANGE references "
                            f"asset '{aid}' with no active holdings."
                        )
                    ignored_unheld.append(fk)
                    continue
                iv_base_asset[aid] = sh.shock_value

        else:
            # INTEREST_RATE_CHANGE
            ccy = fk.target_id
            if ccy not in known_currencies:
                if not allow_unused:
                    raise PortfolioConsistencyError(
                        f"Scenario '{scenario.scenario_id}' INTEREST_RATE_CHANGE references "
                        f"unused currency '{ccy}'."
                    )
                ignored_unheld.append(fk)
                continue
            if fk.tenor_bucket is not None:
                rate_tenors_seen.setdefault(ccy, []).append(fk.tenor_bucket)
                if len(rate_tenors_seen[ccy]) > 1:
                    raise PortfolioConsistencyError(
                        f"Ambiguous multiple tenor_bucket rate shocks on currency '{ccy}': "
                        f"{rate_tenors_seen[ccy]}."
                    )
            rate_base_curr[ccy] = sh.shock_value

    # Resolve per-contract implied volatility delta: contract_id > tenor_bucket > asset base > 0
    matched_tenors: set[tuple[str, str]] = set()
    iv_delta_by_contract: dict[str, Decimal] = {}
    vol_shocks_by_asset: dict[str, set[Decimal]] = {}
    for cid, aid in contract_asset.items():
        if cid in iv_by_contract:
            dv = iv_by_contract[cid]
        else:
            t_bucket: str = (
                contract_tenor_buckets[cid]
                if contract_tenor_buckets is not None and cid in contract_tenor_buckets
                else contract_exp[cid].isoformat()
            )
            if (aid, t_bucket) in iv_by_tenor:
                matched_tenors.add((aid, t_bucket))
                dv = iv_by_tenor[(aid, t_bucket)]
            elif aid in iv_base_asset:
                dv = iv_base_asset[aid]
            else:
                dv = _ZERO
        iv_delta_by_contract[cid] = dv
        vol_shocks_by_asset.setdefault(aid, set()).add(dv)

    for aid, t_bucket in iv_by_tenor:
        if (aid, t_bucket) not in matched_tenors:
            fk_unmatched = RiskFactorKey(
                factor_type=RiskFactorType.IMPLIED_VOL_CHANGE,
                target_id=aid,
                tenor_bucket=t_bucket,
            )
            if not allow_unused:
                raise PortfolioConsistencyError(
                    f"Scenario '{scenario.scenario_id}' tenor vol shock '{fk_unmatched.label}' "
                    "did not match any active contract."
                )
            ignored_unheld.append(fk_unmatched)

    hetero_vol = any(len(vals) > 1 for vals in vol_shocks_by_asset.values())

    # Identify active portfolio factors left unshocked (held at 0 shock)
    unshocked: list[RiskFactorKey] = []
    for aid in sorted(active_asset_ids):
        if aid not in spot_shocks:
            unshocked.append(
                RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id=aid)
            )

    cash_by_ccy: dict[str, Decimal] = {}
    for cb in portfolio.cash_balances:
        cash_by_ccy[cb.currency] = cash_by_ccy.get(cb.currency, _ZERO) + cb.amount

    fx_needed_ccys: set[str] = {
        pd.currency for pd in base_res.position_valuations if pd.currency != base_ccy
    } | {sd.currency for sd in base_res.strategy_valuations if sd.currency != base_ccy}
    if scenario.assumptions.include_cash_in_fx_risk:
        fx_needed_ccys.update(c for c, amt in cash_by_ccy.items() if c != base_ccy and amt != _ZERO)

    for ccy in sorted(fx_needed_ccys):
        if ccy not in fx_shocks:
            unshocked.append(
                RiskFactorKey(
                    factor_type=RiskFactorType.FX_LOG_RETURN,
                    target_id=ccy,
                    quote_currency=base_ccy,
                )
            )

    return (
        spot_shocks,
        fx_shocks,
        iv_delta_by_contract,
        rate_base_curr,
        tuple(ignored_unheld),
        tuple(unshocked),
        hetero_vol,
    )


def _evaluate_portfolio_stress_internal(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    scenario: PortfolioStressScenario,
    base_res: PortfolioValuationResult,
    covariance_spec: CovarianceMatrixSpec | None,
    contract_tenor_buckets: Mapping[str, str] | None,
    value_portfolio_fn: object,
    eval_phase94_fn: object,
) -> StressScenarioEvaluation:
    _ = value_portfolio_fn
    (
        spot_shocks,
        fx_shocks,
        iv_delta_by_contract,
        rate_shocks,
        ignored_unheld,
        unshocked_active,
        hetero_vol,
    ) = _resolve_stress_factor_maps(
        portfolio=portfolio,
        base_res=base_res,
        scenario=scenario,
        contract_tenor_buckets=contract_tenor_buckets,
    )

    base_ccy = portfolio.base_currency
    asset_spots = {ae.asset_id: ae.spot_price for ae in base_res.valuation.asset_exposures}
    asset_symbols = {ae.asset_id: ae.symbol for ae in base_res.valuation.asset_exposures}
    asset_currencies = {ae.asset_id: ae.local_currency for ae in base_res.valuation.asset_exposures}
    leg_ctx_map = {ctx.contract_id: ctx for ctx in snapshot.leg_contexts}

    fx_base_map: dict[str, Decimal] = {base_ccy: _ONE}
    for fx_q in base_res.valuation.fx_quotes_used:
        fx_base_map[fx_q.base_currency] = fx_q.rate
    for ce in base_res.valuation.currency_exposures:
        fx_base_map[ce.currency] = ce.fx_rate_to_base

    cash_by_curr: dict[str, Decimal] = {}
    with _isolated_ctx(_WORK_PRECISION_FLOOR, operation="Stress cash aggregation") as ctx:
        for cash in portfolio.cash_balances:
            cash_by_curr[cash.currency] = ctx.add(
                cash_by_curr.get(cash.currency, _ZERO), cash.amount
            )

    work_prec = max(
        _WORK_PRECISION_FLOOR,
        _invariant_precision(
            scenario.assumptions.horizon_calendar_days,
            scenario.assumptions.liquidity_slippage_penalty_base,
            *asset_spots.values(),
            *fx_base_map.values(),
            *(sh.shock_value for sh in scenario.factor_shocks),
            *(cash_by_curr.values()),
        ),
    )

    shocked_spots: dict[str, Decimal] = {}
    spot_deltas: dict[str, Decimal] = {}
    applied_spot_lr: dict[str, Decimal] = {}
    fx_shocked_map: dict[str, Decimal] = {base_ccy: _ONE}

    with _isolated_ctx(work_prec, operation="Stress spot and FX transforms") as ctx:
        for aid, s0 in asset_spots.items():
            lr = spot_shocks.get(aid, _ZERO)
            applied_spot_lr[aid] = lr
            if lr == _ZERO:
                shocked_spots[aid] = s0
                spot_deltas[aid] = _ZERO
            else:
                s_new = ctx.multiply(s0, _exp_working(lr, work_prec))
                if s_new <= _ZERO:
                    raise RiskValidationError(
                        f"Stress scenario '{scenario.scenario_id}' produced non-positive spot for "
                        f"asset '{aid}'."
                    )
                s_pub = _round_public_28(s_new)
                if s_pub <= _ZERO:
                    raise RiskValidationError(
                        f"Stress scenario '{scenario.scenario_id}' underflowed spot for '{aid}'."
                    )
                shocked_spots[aid] = s_pub
                spot_deltas[aid] = ctx.subtract(s_new, s0)

        for curr in portfolio.active_currencies:
            if curr == base_ccy:
                continue
            lr_fx = fx_shocks.get(curr, _ZERO)
            fx0 = fx_base_map[curr]
            if lr_fx == _ZERO:
                fx_shocked_map[curr] = fx0
            else:
                fx_new = ctx.multiply(fx0, _exp_working(lr_fx, work_prec))
                if fx_new <= _ZERO:
                    raise RiskValidationError(
                        f"Stress scenario '{scenario.scenario_id}' produced non-positive FX rate "
                        f"for currency '{curr}'."
                    )
                fx_pub = _round_public_28(fx_new)
                if fx_pub <= _ZERO:
                    raise RiskValidationError(
                        f"Stress scenario '{scenario.scenario_id}' underflowed FX rate "
                        f"for '{curr}'."
                    )
                fx_shocked_map[curr] = fx_pub

    scen_flags: list[RiskEstimationFlag] = list(base_res.valuation.estimation_flags)
    if hetero_vol:
        _append_flag(scen_flags, RiskEstimationFlag.HETEROGENEOUS_VOLATILITY_SHOCK)

    days = scenario.assumptions.horizon_calendar_days
    include_cash_fx = scenario.assumptions.include_cash_in_fx_risk

    def _eval_leg(
        pd: PositionValuationDetail,
        p_pos: PortfolioPosition,
    ) -> tuple[StressPositionOutcome, dict[str, Decimal]]:
        aid = pd.underlying_asset_id
        ccy = pd.currency
        l_ctx = leg_ctx_map[pd.contract_id]
        is_settled = _check_expiry_boundary(
            days=days,
            base_time=l_ctx.time_to_expiration,
            contract_id=pd.contract_id,
        )
        if is_settled:
            _append_flag(scen_flags, RiskEstimationFlag.AT_EXPIRATION_BOUNDARY)

        d_vol = iv_delta_by_contract.get(pd.contract_id, _ZERO)
        d_rate = rate_shocks.get(ccy, _ZERO)
        with _isolated_ctx(work_prec, operation="Stress leg parameter transform") as ctx:
            vol_s = ctx.add(l_ctx.volatility, d_vol)
            if vol_s < _ZERO:
                raise RiskValidationError(
                    f"Stress scenario '{scenario.scenario_id}' produces negative volatility "
                    f"({vol_s}) on contract '{pd.contract_id}'."
                )
            r_s = ctx.add(l_ctx.risk_free_rate, d_rate)
            dt_yr = ctx.divide(days, _DAYS_PER_YEAR)
            t_rem = _ZERO if is_settled else ctx.subtract(l_ctx.time_to_expiration, dt_yr)

        is_unshocked_leg = (
            shocked_spots[aid] == asset_spots[aid]
            and d_vol == _ZERO
            and d_rate == _ZERO
            and days == _ZERO
        )
        opt_pos: OptionPosition = p_pos.position
        dir_sign = _ONE if opt_pos.direction == PositionDirection.LONG else -_ONE
        if is_unshocked_leg:
            v1_loc_w = pd.signed_theoretical_value_local
        elif is_settled:
            v1_loc_w = calculate_contract_expiry_payoff(
                contract=opt_pos.contract,
                expiry_price=shocked_spots[aid],
                quantity=opt_pos.quantity,
                direction=opt_pos.direction,
            )
        else:
            unit1 = calculate_bsm_contract_price(
                contract=opt_pos.contract,
                spot_price=shocked_spots[aid],
                time_to_expiration=t_rem,
                risk_free_rate=r_s,
                volatility=vol_s,
            ).theoretical_price
            with _isolated_ctx(work_prec, operation="Stress BSM contract scaling") as ctx:
                v1_loc_w = ctx.multiply(
                    dir_sign,
                    ctx.multiply(
                        opt_pos.quantity, ctx.multiply(opt_pos.contract.multiplier, unit1)
                    ),
                )

        v0_loc = pd.signed_theoretical_value_local
        fx0 = pd.fx_rate_to_base
        fxs = fx_shocked_map[ccy]
        with _isolated_ctx(work_prec, operation="Stress position FX decomposition") as ctx:
            dfx = ctx.subtract(fxs, fx0)
            dv_loc = ctx.subtract(v1_loc_w, v0_loc)
            v0_base = ctx.multiply(fx0, v0_loc)
            v1_base = ctx.multiply(fxs, v1_loc_w)
            loc_in_base = ctx.multiply(fx0, dv_loc)
            fx_tr = ctx.multiply(dfx, v0_loc)
            fx_cr = ctx.multiply(dfx, dv_loc)
            tot_pnl_base = ctx.add(loc_in_base, ctx.add(fx_tr, fx_cr))
            unr_base = ctx.add(pd.net_initial_cash_flow_local, pd.signed_current_market_value_local)
            unr_stressed = ctx.add(pd.net_initial_cash_flow_local, v1_loc_w)

            # Linear first-order delta/vega/theta/rho + linear FX approximation diagnostic
            lin_base_w: Decimal | None = None
            nl_base_w: Decimal | None = None
            if l_ctx.time_to_expiration > _ZERO and l_ctx.volatility > _ZERO:
                d_s = spot_deltas[aid]
                lin_loc = ctx.add(
                    ctx.multiply(pd.delta_local, d_s),
                    ctx.add(
                        ctx.multiply(pd.vega_local, d_vol),
                        ctx.add(
                            ctx.multiply(pd.theta_local, dt_yr), ctx.multiply(pd.rho_local, d_rate)
                        ),
                    ),
                )
                lin_base_w = ctx.add(ctx.multiply(fx0, lin_loc), ctx.multiply(dfx, v0_loc))
                nl_base_w = ctx.subtract(tot_pnl_base, lin_base_w)

        out = StressPositionOutcome(
            portfolio_position_id=pd.portfolio_position_id,
            option_position_id=pd.option_position_id,
            parent_strategy_id=pd.parent_strategy_id,
            contract_id=pd.contract_id,
            underlying_asset_id=aid,
            currency=ccy,
            option_type=pd.option_type,
            direction=pd.direction,
            quantity=pd.quantity,
            multiplier=pd.multiplier,
            settled_at_expiry=is_settled,
            applied_vol_shock=_round_public_28(d_vol),
            net_initial_cash_flow_local=pd.net_initial_cash_flow_local,
            current_market_value_local=pd.signed_current_market_value_local,
            baseline_theoretical_value_local=_round_public_28(v0_loc),
            stressed_value_local=_round_public_28(v1_loc_w),
            stress_mtm_pnl_local=_round_public_28(dv_loc),
            unrealized_pnl_baseline_local=_round_public_28(unr_base),
            unrealized_pnl_stressed_local=_round_public_28(unr_stressed),
            fx_rate_baseline=fx0,
            fx_rate_shocked=fxs,
            baseline_theoretical_value_base=_round_public_28(v0_base),
            stressed_value_base=_round_public_28(v1_base),
            stress_mtm_pnl_base=_round_public_28(tot_pnl_base),
            local_mtm_pnl_in_base=_round_public_28(loc_in_base),
            fx_translation_pnl_base=_round_public_28(fx_tr),
            fx_mtm_cross_pnl_base=_round_public_28(fx_cr),
            linear_delta_taylor_pnl_base=_round_public_28(lin_base_w)
            if lin_base_w is not None
            else None,
            nonlinear_convexity_impact_base=_round_public_28(nl_base_w)
            if nl_base_w is not None
            else None,
        )
        return out, {
            "v0_loc": v0_loc,
            "v1_loc": v1_loc_w,
            "dv_loc": dv_loc,
            "v0_base": v0_base,
            "v1_base": v1_base,
            "loc_in_base": loc_in_base,
            "fx_tr": fx_tr,
            "fx_cr": fx_cr,
            "tot_base": tot_pnl_base,
            "lin_base": lin_base_w if lin_base_w is not None else _ZERO,
            "has_lin": _ONE if lin_base_w is not None else _ZERO,
        }

    standalone_map = {p.portfolio_position_id: p for p in portfolio.active_standalone_positions}
    strat_map = {s.portfolio_strategy_id: s for s in portfolio.active_strategies}

    pos_outcomes: list[StressPositionOutcome] = []
    strat_outcomes: list[StressStrategyOutcome] = []
    asset_acc: dict[str, dict[str, Decimal]] = {}
    holding_pnls: dict[str, Decimal] = {}
    tot_lin_w = _ZERO
    all_have_lin = True

    def _acc_asset(aid: str, d: dict[str, Decimal]) -> None:
        if aid not in asset_acc:
            asset_acc[aid] = dict.fromkeys(
                (
                    "v0_loc",
                    "v1_loc",
                    "dv_loc",
                    "v0_base",
                    "v1_base",
                    "loc_in_base",
                    "fx_tr",
                    "fx_cr",
                    "tot_base",
                ),
                _ZERO,
            )
        with _isolated_ctx(work_prec, operation="Stress asset accumulation") as ctx:
            for key in asset_acc[aid]:
                asset_acc[aid][key] = ctx.add(asset_acc[aid][key], d[key])

    for pd in base_res.position_valuations:
        out, sc_w = _eval_leg(pd, standalone_map[pd.portfolio_position_id])
        pos_outcomes.append(out)
        holding_pnls[pd.portfolio_position_id] = sc_w["tot_base"]
        _acc_asset(pd.underlying_asset_id, sc_w)
        with _isolated_ctx(work_prec, operation="Stress linear diagnostic sum") as ctx:
            if sc_w["has_lin"] == _ONE:
                tot_lin_w = ctx.add(tot_lin_w, sc_w["lin_base"])
            else:
                all_have_lin = False

    for sd in base_res.strategy_valuations:
        p_strat = strat_map[sd.portfolio_strategy_id]
        member_by_id = {m.portfolio_position_id: m for m in p_strat.member_positions}
        leg_outs: list[StressPositionOutcome] = []
        leg_scs: list[dict[str, Decimal]] = []
        for ld in sd.leg_details:
            l_out, l_sc = _eval_leg(ld, member_by_id[ld.portfolio_position_id])
            leg_outs.append(l_out)
            leg_scs.append(l_sc)
            _acc_asset(ld.underlying_asset_id, l_sc)

        with _isolated_ctx(work_prec, operation="Stress strategy aggregation") as ctx:
            sv0_loc = sum((x["v0_loc"] for x in leg_scs), _ZERO)
            sv1_loc = sum((x["v1_loc"] for x in leg_scs), _ZERO)
            sdv_loc = sum((x["dv_loc"] for x in leg_scs), _ZERO)
            sv0_base = sum((x["v0_base"] for x in leg_scs), _ZERO)
            sv1_base = sum((x["v1_base"] for x in leg_scs), _ZERO)
            sloc_b = sum((x["loc_in_base"] for x in leg_scs), _ZERO)
            sfx_tr = sum((x["fx_tr"] for x in leg_scs), _ZERO)
            sfx_cr = sum((x["fx_cr"] for x in leg_scs), _ZERO)
            stot_base = sum((x["tot_base"] for x in leg_scs), _ZERO)
            s_has_lin = all(x["has_lin"] == _ONE for x in leg_scs)
            slin = sum((x["lin_base"] for x in leg_scs), _ZERO) if s_has_lin else None
            snl = ctx.subtract(stot_base, slin) if slin is not None else None
            if slin is not None:
                tot_lin_w = ctx.add(tot_lin_w, slin)
            else:
                all_have_lin = False

        holding_pnls[sd.portfolio_strategy_id] = stot_base
        strat_outcomes.append(
            StressStrategyOutcome(
                portfolio_strategy_id=sd.portfolio_strategy_id,
                strategy_id=sd.strategy_id,
                underlying_asset_id=sd.underlying_asset_id,
                currency=sd.currency,
                leg_outcomes=tuple(leg_outs),
                baseline_theoretical_value_local=_round_public_28(sv0_loc),
                stressed_value_local=_round_public_28(sv1_loc),
                stress_mtm_pnl_local=_round_public_28(sdv_loc),
                fx_rate_baseline=sd.fx_rate_to_base,
                fx_rate_shocked=fx_shocked_map[sd.currency],
                baseline_theoretical_value_base=_round_public_28(sv0_base),
                stressed_value_base=_round_public_28(sv1_base),
                stress_mtm_pnl_base=_round_public_28(stot_base),
                local_mtm_pnl_in_base=_round_public_28(sloc_b),
                fx_translation_pnl_base=_round_public_28(sfx_tr),
                fx_mtm_cross_pnl_base=_round_public_28(sfx_cr),
                linear_delta_taylor_pnl_base=_round_public_28(slin) if slin is not None else None,
                nonlinear_convexity_impact_base=_round_public_28(snl) if snl is not None else None,
            )
        )

    asset_outcomes: list[StressAssetOutcome] = []
    opt_v0_by_curr: dict[str, Decimal] = {}
    opt_v1_by_curr: dict[str, Decimal] = {}
    with _isolated_ctx(work_prec, operation="Stress asset outcomes") as ctx:
        for aid in sorted(asset_acc.keys()):
            b = asset_acc[aid]
            ccy = asset_currencies[aid]
            fx0 = fx_base_map[ccy]
            fxs = fx_shocked_map[ccy]
            opt_v0_by_curr[ccy] = ctx.add(opt_v0_by_curr.get(ccy, _ZERO), b["v0_loc"])
            opt_v1_by_curr[ccy] = ctx.add(opt_v1_by_curr.get(ccy, _ZERO), b["v1_loc"])
            asset_outcomes.append(
                StressAssetOutcome(
                    asset_id=aid,
                    symbol=asset_symbols[aid],
                    local_currency=ccy,
                    baseline_spot=asset_spots[aid],
                    shocked_spot=shocked_spots[aid],
                    spot_log_return_applied=applied_spot_lr[aid],
                    fx_rate_baseline=fx0,
                    fx_rate_shocked=fxs,
                    baseline_theoretical_value_local=_round_public_28(b["v0_loc"]),
                    stressed_value_local=_round_public_28(b["v1_loc"]),
                    stress_mtm_pnl_local=_round_public_28(b["dv_loc"]),
                    baseline_theoretical_value_base=_round_public_28(b["v0_base"]),
                    stressed_value_base=_round_public_28(b["v1_base"]),
                    stress_mtm_pnl_base=_round_public_28(b["tot_base"]),
                    local_mtm_pnl_in_base=_round_public_28(b["loc_in_base"]),
                    fx_translation_pnl_base=_round_public_28(b["fx_tr"]),
                    fx_mtm_cross_pnl_base=_round_public_28(b["fx_cr"]),
                )
            )

    currency_outcomes: list[StressCurrencyOutcome] = []
    tot_theo0_w = _ZERO
    tot_stressed_w = _ZERO
    tot_loc_base_w = _ZERO
    tot_fx_tr_w = _ZERO
    tot_fx_cr_w = _ZERO
    tot_cash_fx_pnl_w = _ZERO

    with _isolated_ctx(work_prec, operation="Stress currency outcomes") as ctx:
        for curr in portfolio.active_currencies:
            fx0 = fx_base_map[curr]
            fxs = fx_shocked_map[curr]
            dfx = ctx.subtract(fxs, fx0)
            o0 = opt_v0_by_curr.get(curr, _ZERO)
            o1 = opt_v1_by_curr.get(curr, _ZERO)
            cash_l = cash_by_curr.get(curr, _ZERO)
            eff_cash_l = cash_l if include_cash_fx else _ZERO
            t0_l = ctx.add(o0, eff_cash_l)
            t1_l = ctx.add(o1, eff_cash_l)
            dv_l = ctx.subtract(t1_l, t0_l)

            t0_b = ctx.multiply(fx0, t0_l)
            t1_b = ctx.multiply(fxs, t1_l)
            loc_b = ctx.multiply(fx0, dv_l)
            fx_b = ctx.multiply(dfx, t0_l)
            cr_b = ctx.multiply(dfx, dv_l)
            pnl_b = ctx.add(loc_b, ctx.add(fx_b, cr_b))
            cash_fx_b = ctx.multiply(dfx, eff_cash_l)
            if include_cash_fx and curr != base_ccy and cash_l != _ZERO:
                tot_lin_w = ctx.add(tot_lin_w, cash_fx_b)

            tot_theo0_w = ctx.add(tot_theo0_w, t0_b)
            tot_stressed_w = ctx.add(tot_stressed_w, t1_b)
            tot_loc_base_w = ctx.add(tot_loc_base_w, loc_b)
            tot_fx_tr_w = ctx.add(tot_fx_tr_w, fx_b)
            tot_fx_cr_w = ctx.add(tot_fx_cr_w, cr_b)
            tot_cash_fx_pnl_w = ctx.add(tot_cash_fx_pnl_w, cash_fx_b)

            currency_outcomes.append(
                StressCurrencyOutcome(
                    currency=curr,
                    fx_rate_baseline=fx0,
                    fx_rate_shocked=fxs,
                    option_baseline_local=_round_public_28(o0),
                    option_stressed_local=_round_public_28(o1),
                    cash_balance_local=_round_public_28(cash_l),
                    cash_fx_included=include_cash_fx,
                    cash_fx_pnl_base=_round_public_28(cash_fx_b),
                    total_baseline_base=_round_public_28(t0_b),
                    total_stressed_base=_round_public_28(t1_b),
                    total_pnl_base=_round_public_28(pnl_b),
                    local_mtm_pnl_in_base=_round_public_28(loc_b),
                    fx_translation_pnl_base=_round_public_28(fx_b),
                    fx_mtm_cross_pnl_base=_round_public_28(cr_b),
                )
            )

        mtm_pnl_w = ctx.add(tot_loc_base_w, ctx.add(tot_fx_tr_w, tot_fx_cr_w))
        stressed_pnl_w = ctx.subtract(
            mtm_pnl_w, scenario.assumptions.liquidity_slippage_penalty_base
        )
        holdings_sum_w = sum(holding_pnls.values(), _ZERO)
        recon_res_w = ctx.subtract(mtm_pnl_w, ctx.add(holdings_sum_w, tot_cash_fx_pnl_w)).copy_abs()
        pct_change: Decimal | None = (
            _round_public_28(ctx.divide(stressed_pnl_w, tot_theo0_w))
            if tot_theo0_w > _ZERO
            else None
        )

    # Optional auxiliary approximate Taylor comparison via Phase 9.4 (explicitly labeled)
    approx_taylor_pnl: Decimal | None = None
    omitted_cross: tuple[str, ...] = ()
    scen_kind = _map_to_portfolio_scenario_kind(scenario.category)
    scen_res_p94: PortfolioScenarioResult | None = None

    # Pre-index contract->asset map once for Phase 9.4 auxiliary scenario build
    if not hetero_vol and include_cash_fx:
        contract_asset_map, _ = _resolve_active_contract_assets(portfolio)
        p94_asset_shocks = tuple(
            AssetScenarioShock(
                asset_id=aid,
                spot_shock_value=_round_public_28(
                    _exp_working(spot_shocks.get(aid, _ZERO), work_prec) - _ONE
                ),
                spot_shock_mode=ShockMode.RELATIVE,
                vol_shock_value=iv_delta_by_contract[
                    next(cid for cid, a_cid in contract_asset_map.items() if a_cid == aid)
                ],
                vol_shock_mode=ShockMode.ABSOLUTE,
            )
            for aid in sorted(asset_spots.keys())
        )
        p94_rate_shocks = tuple(
            CurrencyRateScenarioShock(
                currency=ccy,
                rate_shock_value=val,
                rate_shock_unit=RateShockUnit.DECIMAL,
            )
            for ccy, val in sorted(rate_shocks.items())
        )
        p94_fx_shocks = tuple(
            FxScenarioShock(
                currency=ccy,
                fx_shock_value=_round_public_28(_exp_working(val, work_prec) - _ONE),
                fx_shock_mode=ShockMode.RELATIVE,
            )
            for ccy, val in sorted(fx_shocks.items())
        )
        spec_full = PortfolioScenarioSpec(
            scenario_id=scenario.scenario_id,
            scenario_kind=scen_kind,
            has_statistical_probability=False,
            valuation_method=PortfolioValuationMethod.FULL_REVALUATION,
            horizon_calendar_days=days,
            asset_shocks=p94_asset_shocks,
            rate_shocks=p94_rate_shocks,
            fx_shocks=p94_fx_shocks,
            liquidity_slippage_penalty_base=scenario.assumptions.liquidity_slippage_penalty_base,
        )
        scen_res_p94 = eval_phase94_fn(
            portfolio, snapshot, spec_full, baseline_valuation=base_res
        ).scenario_result  # type: ignore[operator]

        if scenario.assumptions.allow_approximate_reference:
            spec_taylor = PortfolioScenarioSpec(
                scenario_id=f"{scenario.scenario_id}-taylor-ref",
                scenario_kind=scen_kind,
                has_statistical_probability=False,
                valuation_method=PortfolioValuationMethod.APPROXIMATE_TAYLOR,
                horizon_calendar_days=days,
                asset_shocks=p94_asset_shocks,
                rate_shocks=p94_rate_shocks,
                fx_shocks=p94_fx_shocks,
                liquidity_slippage_penalty_base=scenario.assumptions.liquidity_slippage_penalty_base,
            )
            t_eval = eval_phase94_fn(portfolio, snapshot, spec_taylor, baseline_valuation=base_res)  # type: ignore[operator]
            approx_taylor_pnl = t_eval.scenario_result.total_stressed_pnl_base
            omitted_cross = CANONICAL_OMITTED_CROSS_TERMS

    # Optional non-probabilistic reference z-scores when covariance_spec supplied
    cov_z_scores: list[tuple[str, Decimal | None]] = []
    if covariance_spec is not None:
        cov_idx = {fk: idx for idx, fk in enumerate(covariance_spec.factors)}
        with _isolated_ctx(work_prec, operation="Reference covariance shock z-score") as ctx:
            for sh in scenario.factor_shocks:
                if sh.factor in cov_idx:
                    idx = cov_idx[sh.factor]
                    var_i = covariance_spec.covariance_matrix[idx][idx]
                    if var_i > _ZERO:
                        z_ref = _round_public_28(ctx.divide(sh.shock_value, ctx.sqrt(var_i)))
                        cov_z_scores.append((sh.factor.label, z_ref))
                    else:
                        cov_z_scores.append((sh.factor.label, None))

    replay_coverage: HistoricalReplayCoverage | None = None
    warnings: list[str] = []
    limitations: list[str] = [
        "Deterministic stress evaluation is non-probabilistic (has_statistical_probability=False).",
    ]
    if tot_theo0_w <= _ZERO:
        limitations.append(
            "percentage_change_on_theoretical_baseline omitted when theoretical baseline is <= 0."
        )
    if scenario.category == StressScenarioCategory.HISTORICAL:
        assert scenario.historical_metadata is not None
        hm = scenario.historical_metadata
        if hm.source_data_quality != DataQualityStatus.VALID:
            _append_flag(scen_flags, RiskEstimationFlag.STALE_INPUT_ALLOWED)
            warnings.append(
                f"Historical crisis '{hm.crisis_name}' uses source_data_quality="
                f"'{hm.source_data_quality.value}'."
            )
        if unshocked_active or hm.omitted_market_factors:
            replay_coverage = HistoricalReplayCoverage.PARTIAL_FACTOR_REPLAY
            limitations.append(
                "Partial historical factor reconstruction: unshocked active or omitted factors "
                "were held fixed rather than fabricated."
            )
        else:
            replay_coverage = HistoricalReplayCoverage.FULL_FACTOR_REPLAY
    elif unshocked_active:
        limitations.append("Unshocked active portfolio factors were held fixed at baseline levels.")

    if ignored_unheld:
        warnings.append(
            f"{len(ignored_unheld)} scenario shock factor(s) did not map to active holdings "
            "(explicitly logged in ignored_unheld_factors)."
        )
    if scenario.assumptions.allow_approximate_reference and approx_taylor_pnl is None:
        limitations.append(
            "Auxiliary Phase 9.4 Taylor reference omitted because scenario uses heterogeneous "
            "per-contract/tenor volatility shifts or excludes cash FX."
        )

    loss_holding = (
        min(holding_pnls.items(), key=lambda kv: (kv[1], kv[0]))[0] if holding_pnls else None
    )
    gain_holding = (
        max(holding_pnls.items(), key=lambda kv: (kv[1], kv[0]))[0] if holding_pnls else None
    )
    asset_pnl_map = {aid: asset_acc[aid]["tot_base"] for aid in asset_acc}
    loss_asset = (
        min(asset_pnl_map.items(), key=lambda kv: (kv[1], kv[0]))[0] if asset_pnl_map else None
    )
    gain_asset = (
        max(asset_pnl_map.items(), key=lambda kv: (kv[1], kv[0]))[0] if asset_pnl_map else None
    )
    curr_pnl_map = {c.currency: c.total_pnl_base for c in currency_outcomes}
    loss_curr = (
        min(curr_pnl_map.items(), key=lambda kv: (kv[1], kv[0]))[0] if curr_pnl_map else None
    )
    gain_curr = (
        max(curr_pnl_map.items(), key=lambda kv: (kv[1], kv[0]))[0] if curr_pnl_map else None
    )

    assumptions_out = CalculationAssumptions(
        model_name="PORTFOLIO_STRESS_FULL_REVALUATION",
        day_count_convention="ACT/365",
        compounding_convention="CONTINUOUS",
        volatility_convention="DECIMAL_ANNUALIZED",
        notes=(
            f"category={scenario.category.value}",
            "local_valuation_before_fx=True",
            f"include_cash_in_fx_risk={include_cash_fx}",
            "has_statistical_probability=False",
        ),
    )

    summary = StressPortfolioSummary(
        scenario_id=scenario.scenario_id,
        scenario_name=scenario.name,
        portfolio_id=portfolio.portfolio_id,
        base_currency=base_ccy,
        category=scenario.category,
        valuation_method=PortfolioValuationMethod.FULL_REVALUATION,
        valuation_timestamp=snapshot.valuation_timestamp,
        has_statistical_probability=False,
        baseline_current_market_equity_base=base_res.valuation.total_equity_base,
        baseline_theoretical_total_base=_round_public_28(tot_theo0_w),
        stressed_total_base=_round_public_28(tot_stressed_w),
        portfolio_mtm_pnl_base=_round_public_28(mtm_pnl_w),
        local_mtm_pnl_in_base=_round_public_28(tot_loc_base_w),
        fx_translation_pnl_base=_round_public_28(tot_fx_tr_w),
        fx_mtm_cross_pnl_base=_round_public_28(tot_fx_cr_w),
        cash_fx_pnl_base=_round_public_28(tot_cash_fx_pnl_w),
        liquidity_slippage_penalty_base=scenario.assumptions.liquidity_slippage_penalty_base,
        total_stressed_pnl_base=_round_public_28(stressed_pnl_w),
        percentage_change_on_theoretical_baseline=pct_change,
        approximate_taylor_pnl_base=approx_taylor_pnl,
        omitted_cross_terms=omitted_cross,
        replay_coverage=replay_coverage,
        unshocked_active_factors=unshocked_active,
        ignored_unheld_factors=ignored_unheld,
        covariance_z_scores=tuple(cov_z_scores),
        scenario_result=scen_res_p94,
        estimation_flags=tuple(scen_flags),
        warnings=tuple(warnings),
        limitations=tuple(limitations),
        assumptions=assumptions_out,
    )

    lin_tot_out = _round_public_28(tot_lin_w) if all_have_lin else None
    with _isolated_ctx(work_prec, operation="Stress nonlinear impact") as ctx:
        nl_tot_out = (
            _round_public_28(ctx.subtract(mtm_pnl_w, tot_lin_w))
            if (all_have_lin and lin_tot_out is not None)
            else None
        )
    attribution = StressAttributionResult(
        total_portfolio_mtm_pnl_base=_round_public_28(mtm_pnl_w),
        holdings_pnl_sum_base=_round_public_28(holdings_sum_w),
        cash_fx_pnl_sum_base=_round_public_28(tot_cash_fx_pnl_w),
        reconciliation_residual_base=_round_public_28(recon_res_w),
        linear_delta_taylor_pnl_base=lin_tot_out,
        nonlinear_convexity_impact_base=nl_tot_out,
        largest_loss_driver_holding_id=loss_holding,
        largest_gain_or_hedge_holding_id=gain_holding,
        largest_loss_driver_asset_id=loss_asset,
        largest_gain_or_hedge_asset_id=gain_asset,
        largest_loss_driver_currency=loss_curr,
        largest_gain_or_hedge_currency=gain_curr,
    )

    return StressScenarioEvaluation(
        scenario=scenario,
        summary=summary,
        attribution=attribution,
        position_outcomes=tuple(pos_outcomes),
        strategy_outcomes=tuple(strat_outcomes),
        asset_outcomes=tuple(asset_outcomes),
        currency_outcomes=tuple(currency_outcomes),
    )


def run_build_historical_crisis_scenario_from_returns(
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
    """Build an explicit HISTORICAL stress scenario by compounding observed AlignedFactorReturns."""
    if not isinstance(aligned_returns, AlignedFactorReturns):
        raise RiskValidationError("aligned_returns must be an AlignedFactorReturns instance.")

    n_periods = len(aligned_returns.returns_by_period)
    if isinstance(start_period_index, bool) or not isinstance(start_period_index, int):
        raise PortfolioValidationError("start_period_index must be an integer.")
    eff_end = n_periods - 1 if end_period_index is None else end_period_index
    if isinstance(eff_end, bool) or not isinstance(eff_end, int):
        raise PortfolioValidationError("end_period_index must be an integer.")
    if start_period_index < 0 or eff_end >= n_periods or eff_end < start_period_index:
        raise PortfolioConsistencyError(
            f"Invalid historical replay window [{start_period_index}, {eff_end}] for "
            f"{n_periods} available periods."
        )

    with _isolated_ctx(_WORK_PRECISION_FLOOR, operation="Historical crisis accumulation") as ctx:
        shocks: list[StressFactorShock] = []
        for col_idx, fk in enumerate(aligned_returns.factors):
            acc = _ZERO
            for row_idx in range(start_period_index, eff_end + 1):
                acc = ctx.add(acc, aligned_returns.returns_by_period[row_idx][col_idx])
            shocks.append(
                StressFactorShock(
                    factor=fk,
                    shock_value=_round_public_28(acc),
                    description=(
                        f"Observed cumulative shock over periods [{start_period_index}..{eff_end}]"
                    ),
                )
            )

    start_dt = (
        aligned_returns.period_start_timestamp.date()
        if start_period_index == 0
        else aligned_returns.period_end_timestamps[start_period_index - 1].date()
    )
    end_dt = aligned_returns.period_end_timestamps[eff_end].date()
    dq = (
        DataQualityStatus.STALE
        if RiskEstimationFlag.STALE_INPUT_ALLOWED in aligned_returns.diagnostics.estimation_flags
        else DataQualityStatus.VALID
    )

    return PortfolioStressScenario(
        scenario_id=scenario_id,
        name=name,
        category=StressScenarioCategory.HISTORICAL,
        factor_shocks=tuple(shocks),
        assumptions=StressScenarioAssumptions(
            valuation_method=PortfolioValuationMethod.FULL_REVALUATION,
            horizon_calendar_days=coerce_strict_decimal(
                horizon_calendar_days, "horizon_calendar_days"
            ),
            liquidity_slippage_penalty_base=coerce_strict_decimal(
                liquidity_slippage_penalty_base, "liquidity_slippage_penalty_base"
            ),
            include_cash_in_fx_risk=include_cash_in_fx_risk,
            allow_unused_factors=allow_unused_factors,
            notes=(
                f"aligned_periods={start_period_index}..{eff_end}",
                f"alignment_policy={aligned_returns.diagnostics.alignment_policy.value}",
            ),
        ),
        historical_metadata=HistoricalCrisisMetadata(
            crisis_name=crisis_name,
            crisis_start_date=start_dt,
            crisis_end_date=end_dt,
            source=source,
            source_data_quality=dq,
            omitted_market_factors=tuple(omitted_market_factors),
        ),
        has_statistical_probability=False,
    )


def run_stress_batch_comparison(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    scenarios: StressScenarioSet | Sequence[PortfolioStressScenario],
    base_res: PortfolioValuationResult,
    covariance_spec: CovarianceMatrixSpec | None,
    contract_tenor_buckets: Mapping[str, str] | None,
    value_portfolio_fn: object,
    eval_phase94_fn: object,
) -> StressComparisonResult:
    """Evaluate and compare a bounded batch of stress scenarios on one shared baseline."""
    scen_list = (
        scenarios.scenarios if isinstance(scenarios, StressScenarioSet) else tuple(scenarios)
    )
    if not scen_list:
        raise PortfolioValidationError("scenarios sequence cannot be empty.")
    if len(scen_list) > MAX_STRESS_SCENARIOS_PER_BATCH:
        raise PortfolioResourceLimitError(
            f"Scenario count ({len(scen_list)}) exceeds MAX_STRESS_SCENARIOS_PER_BATCH "
            f"({MAX_STRESS_SCENARIOS_PER_BATCH})."
        )
    seen_ids: set[str] = set()
    for idx, sc in enumerate(scen_list):
        if not isinstance(sc, PortfolioStressScenario):
            raise PortfolioValidationError(
                f"scenarios[{idx}] must be a PortfolioStressScenario instance."
            )
        if sc.scenario_id in seen_ids:
            raise PortfolioConsistencyError(
                f"Duplicate scenario_id '{sc.scenario_id}' in stress comparison batch."
            )
        seen_ids.add(sc.scenario_id)

    reval_ops = len(scen_list) * max(1, portfolio.active_position_count)
    if reval_ops > MAX_STRESS_REVALUATIONS:
        raise PortfolioResourceLimitError(
            f"Batch stress revaluation budget ({reval_ops}) exceeds MAX_STRESS_REVALUATIONS "
            f"({MAX_STRESS_REVALUATIONS})."
        )

    evaluations = tuple(
        _evaluate_portfolio_stress_internal(
            portfolio=portfolio,
            snapshot=snapshot,
            scenario=sc,
            base_res=base_res,
            covariance_spec=covariance_spec,
            contract_tenor_buckets=contract_tenor_buckets,
            value_portfolio_fn=value_portfolio_fn,
            eval_phase94_fn=eval_phase94_fn,
        )
        for sc in scen_list
    )

    ranked = sorted(
        evaluations,
        key=lambda ev: (ev.summary.total_stressed_pnl_base, ev.scenario.scenario_id),
    )
    entries = tuple(
        StressComparisonEntry(
            rank_worst_to_best=idx + 1,
            scenario_id=ev.scenario.scenario_id,
            scenario_name=ev.scenario.name,
            category=ev.scenario.category,
            portfolio_mtm_pnl_base=ev.summary.portfolio_mtm_pnl_base,
            total_stressed_pnl_base=ev.summary.total_stressed_pnl_base,
            percentage_change_on_theoretical_baseline=ev.summary.percentage_change_on_theoretical_baseline,
            largest_loss_driver_asset_id=ev.attribution.largest_loss_driver_asset_id,
            largest_gain_or_hedge_asset_id=ev.attribution.largest_gain_or_hedge_asset_id,
            largest_loss_driver_currency=ev.attribution.largest_loss_driver_currency,
        )
        for idx, ev in enumerate(ranked)
    )

    return StressComparisonResult(
        portfolio_id=portfolio.portfolio_id,
        base_currency=portfolio.base_currency,
        valuation_timestamp=snapshot.valuation_timestamp,
        baseline_theoretical_total_base=evaluations[0].summary.baseline_theoretical_total_base,
        worst_scenario_id=ranked[0].scenario.scenario_id,
        best_scenario_id=ranked[-1].scenario.scenario_id,
        entries=entries,
        evaluations=evaluations,
    )


def run_stress_sensitivity(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    base_scenario: PortfolioStressScenario,
    target_factor: RiskFactorKey,
    shock_values: Sequence[Decimal | int | str],
    contract_id: str | None,
    base_res: PortfolioValuationResult,
    covariance_spec: CovarianceMatrixSpec | None,
    contract_tenor_buckets: Mapping[str, str] | None,
    value_portfolio_fn: object,
    eval_phase94_fn: object,
) -> StressSensitivityResult:
    """Evaluate bounded 1D sensitivity curve by sweeping one shock factor around base_scenario."""
    if isinstance(shock_values, (str, bytes, bytearray)) or not isinstance(shock_values, Sequence):
        raise PortfolioValidationError("shock_values must be a sequence of Decimal shock values.")
    raw_vals = tuple(shock_values)
    if not raw_vals:
        raise PortfolioValidationError("shock_values cannot be empty.")
    if len(raw_vals) > MAX_STRESS_SENSITIVITY_GRID_POINTS:
        raise PortfolioResourceLimitError(
            f"Sensitivity grid length ({len(raw_vals)}) exceeds "
            f"MAX_STRESS_SENSITIVITY_GRID_POINTS ({MAX_STRESS_SENSITIVITY_GRID_POINTS})."
        )
    reval_ops = len(raw_vals) * max(1, portfolio.active_position_count)
    if reval_ops > MAX_STRESS_REVALUATIONS:
        raise PortfolioResourceLimitError(
            f"Sensitivity revaluation ops ({reval_ops}) exceeds MAX_STRESS_REVALUATIONS "
            f"({MAX_STRESS_REVALUATIONS})."
        )
    cleaned_vals = [coerce_strict_decimal(v, f"shock_values[{i}]") for i, v in enumerate(raw_vals)]
    if len(set(cleaned_vals)) != len(cleaned_vals):
        raise PortfolioConsistencyError("shock_values cannot contain duplicate values.")
    sorted_vals = tuple(sorted(cleaned_vals))

    points: list[StressSensitivityPoint] = []
    other_shocks = [
        sh
        for sh in base_scenario.factor_shocks
        if not (sh.factor == target_factor and sh.contract_id == contract_id)
    ]

    for idx, sval in enumerate(sorted_vals):
        swapped_shock = StressFactorShock(
            factor=target_factor, shock_value=sval, contract_id=contract_id
        )
        shocks_i = (*other_shocks, swapped_shock)
        cat_i = (
            StressScenarioCategory.HYPOTHETICAL
            if len(shocks_i) < 2
            else StressScenarioCategory.COMBINED
        )
        scen_i = PortfolioStressScenario(
            scenario_id=f"{base_scenario.scenario_id}-sens-{idx}",
            name=f"{base_scenario.name} [{target_factor.label}={sval}]",
            category=cat_i,
            factor_shocks=shocks_i,
            assumptions=base_scenario.assumptions,
            historical_metadata=None,
            has_statistical_probability=False,
        )
        ev = _evaluate_portfolio_stress_internal(
            portfolio=portfolio,
            snapshot=snapshot,
            scenario=scen_i,
            base_res=base_res,
            covariance_spec=covariance_spec,
            contract_tenor_buckets=contract_tenor_buckets,
            value_portfolio_fn=value_portfolio_fn,
            eval_phase94_fn=eval_phase94_fn,
        )
        settled_cnt = sum(1 for p in ev.position_outcomes if p.settled_at_expiry) + sum(
            1 for s in ev.strategy_outcomes for leg in s.leg_outcomes if leg.settled_at_expiry
        )
        points.append(
            StressSensitivityPoint(
                shock_value=_normalize_zero(sval),
                portfolio_mtm_pnl_base=ev.summary.portfolio_mtm_pnl_base,
                total_stressed_pnl_base=ev.summary.total_stressed_pnl_base,
                local_mtm_pnl_in_base=ev.summary.local_mtm_pnl_in_base,
                fx_translation_pnl_base=ev.summary.fx_translation_pnl_base,
                fx_mtm_cross_pnl_base=ev.summary.fx_mtm_cross_pnl_base,
                settled_leg_count=settled_cnt,
            )
        )

    pnls = [pt.total_stressed_pnl_base for pt in points]
    return StressSensitivityResult(
        portfolio_id=portfolio.portfolio_id,
        base_scenario_id=base_scenario.scenario_id,
        target_factor=target_factor,
        contract_id=contract_id,
        points=tuple(points),
        min_stressed_pnl_base=min(pnls),
        max_stressed_pnl_base=max(pnls),
    )


def run_reverse_stress_search(
    *,
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
    base_res: PortfolioValuationResult,
    scenario_id: str,
    target_loss_base: Decimal,
    direction_shocks: Sequence[StressFactorShock],
    min_scale: Decimal,
    max_scale: Decimal,
    horizon_calendar_days: Decimal,
    liquidity_slippage_penalty_base: Decimal,
    include_cash_in_fx_risk: bool,
    allow_unused_factors: bool,
    scale_tolerance: Decimal,
    loss_tolerance: Decimal,
    max_iterations: int,
    scan_points: int,
    contract_tenor_buckets: Mapping[str, str] | None,
    value_portfolio_fn: object,
    eval_phase94_fn: object,
) -> ReverseStressResult:
    """Bounded deterministic 1D-ray reverse stress search via uniform scan + bisection."""
    if not direction_shocks:
        raise PortfolioValidationError("direction_shocks must contain at least 1 direction weight.")
    if len(direction_shocks) > MAX_STRESS_SHOCKS_PER_SCENARIO:
        raise PortfolioResourceLimitError(
            "direction_shocks exceeds MAX_STRESS_SHOCKS_PER_SCENARIO."
        )
    if target_loss_base <= _ZERO:
        raise PortfolioValidationError("target_loss_base must be strictly positive.")
    if min_scale < _ZERO or max_scale <= min_scale:
        raise RiskConsistencyError("Reverse stress bounds require 0 <= min_scale < max_scale.")
    if scale_tolerance <= _ZERO or loss_tolerance <= _ZERO:
        raise PortfolioValidationError(
            "scale_tolerance and loss_tolerance must be strictly positive."
        )
    if max_iterations < 1 or max_iterations > MAX_REVERSE_STRESS_ITERATIONS:
        raise RiskResourceLimitError(
            f"max_iterations ({max_iterations}) must lie in [1, {MAX_REVERSE_STRESS_ITERATIONS}]."
        )
    if scan_points < 2 or scan_points > MAX_REVERSE_STRESS_SCAN_POINTS:
        raise RiskResourceLimitError(
            f"scan_points ({scan_points}) must lie in [2, {MAX_REVERSE_STRESS_SCAN_POINTS}]."
        )

    worst_ops = (scan_points + max_iterations + 2) * max(1, portfolio.active_position_count)
    if worst_ops > MAX_STRESS_COMPUTE_OPS:
        raise PortfolioResourceLimitError(
            f"Reverse stress compute budget ({worst_ops}) exceeds MAX_STRESS_COMPUTE_OPS "
            f"({MAX_STRESS_COMPUTE_OPS})."
        )

    dir_tuple = tuple(direction_shocks)
    # Validate duplicate keys upfront via PortfolioStressScenario dry build at scale 1
    assumptions = StressScenarioAssumptions(
        valuation_method=PortfolioValuationMethod.FULL_REVALUATION,
        horizon_calendar_days=horizon_calendar_days,
        liquidity_slippage_penalty_base=liquidity_slippage_penalty_base,
        include_cash_in_fx_risk=include_cash_in_fx_risk,
        allow_unused_factors=allow_unused_factors,
    )
    eval_count = 0

    def _eval_at_scale(
        scale: Decimal, suffix: str
    ) -> tuple[Decimal, PortfolioStressScenario, StressScenarioEvaluation]:
        nonlocal eval_count
        with _isolated_ctx(_WORK_PRECISION_FLOOR, operation=f"Reverse stress scale={scale}") as ctx:
            scaled_shocks = tuple(
                StressFactorShock(
                    factor=sh.factor,
                    shock_value=_round_public_28(ctx.multiply(sh.shock_value, scale)),
                    contract_id=sh.contract_id,
                    description=sh.description,
                )
                for sh in dir_tuple
            )
        scen = PortfolioStressScenario(
            scenario_id=f"{scenario_id}-{suffix}",
            name=f"Reverse Stress ({scenario_id}, scale={_round_public_28(scale)})",
            category=StressScenarioCategory.REVERSE_STRESS,
            factor_shocks=scaled_shocks,
            assumptions=assumptions,
            historical_metadata=None,
            has_statistical_probability=False,
        )
        ev = _evaluate_portfolio_stress_internal(
            portfolio=portfolio,
            snapshot=snapshot,
            scenario=scen,
            base_res=base_res,
            covariance_spec=None,
            contract_tenor_buckets=contract_tenor_buckets,
            value_portfolio_fn=value_portfolio_fn,
            eval_phase94_fn=eval_phase94_fn,
        )
        eval_count += 1
        loss_val = -ev.summary.total_stressed_pnl_base
        return loss_val, scen, ev

    limitations = (
        "Search restricted strictly to 1D ray s * direction_shocks within [min_scale, max_scale].",
        "Does not claim global minimum-norm or joint worst-case stress across free factors.",
        "Deterministic search without statistical probabilities "
        "(has_statistical_probability=False).",
    )

    with _isolated_ctx(_WORK_PRECISION_FLOOR, operation="Reverse stress scan grid") as ctx:
        span = ctx.subtract(max_scale, min_scale)
        step = ctx.divide(span, Decimal(scan_points - 1))
        grid_scales = [
            min_scale
            if i == 0
            else (
                max_scale
                if i == scan_points - 1
                else ctx.add(min_scale, ctx.multiply(Decimal(i), step))
            )
            for i in range(scan_points)
        ]

    grid_results = [_eval_at_scale(sc_val, f"scan-{idx}") for idx, sc_val in enumerate(grid_scales)]

    # Identify all crossing brackets on the coarse scan
    crossings: list[tuple[Decimal, Decimal, Decimal, Decimal]] = []
    with _isolated_ctx(_WORK_PRECISION_FLOOR, operation="Reverse stress crossing scan") as ctx:
        for idx in range(scan_points - 1):
            f_a = ctx.subtract(grid_results[idx][0], target_loss_base)
            f_b = ctx.subtract(grid_results[idx + 1][0], target_loss_base)
            if (f_a < _ZERO and f_b >= _ZERO) or (f_a > _ZERO and f_b <= _ZERO):
                crossings.append((grid_scales[idx], grid_scales[idx + 1], f_a, f_b))

    # Check if min_scale already achieves target_loss_base
    if grid_results[0][0] >= target_loss_base:
        loss0, scen0, ev0 = grid_results[0]
        with _isolated_ctx(
            _WORK_PRECISION_FLOOR, operation="Reverse stress min_scale residual"
        ) as ctx:
            res0 = ctx.subtract(loss0, target_loss_base).copy_abs()
        has_later_crossings = len(crossings) > 0
        return ReverseStressResult(
            scenario_id=scenario_id,
            portfolio_id=portfolio.portfolio_id,
            base_currency=portfolio.base_currency,
            target_loss_base=target_loss_base,
            status=(
                ReverseStressStatus.MULTIPLE_SOLUTIONS
                if has_later_crossings
                else ReverseStressStatus.CONVERGED
            ),
            has_statistical_probability=False,
            is_globally_unique=not has_later_crossings,
            has_discontinuity_near_solution=(
                RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in ev0.summary.estimation_flags
            ),
            iterations_used=0,
            revaluations_performed=eval_count,
            direction_shocks=dir_tuple,
            min_scale=min_scale,
            max_scale=max_scale,
            solved_scale=_round_public_28(min_scale),
            achieved_loss_base=loss0,
            residual_loss_error_base=res0,
            alternate_crossing_intervals=tuple(
                (_round_public_28(a), _round_public_28(b)) for a, b, _, _ in crossings
            ),
            winning_scenario=scen0,
            winning_evaluation=ev0,
            limitations=limitations,
        )

    if not crossings:
        best_idx = max(range(scan_points), key=lambda i: grid_results[i][0])
        best_scale = grid_scales[best_idx]
        best_loss, best_scen, best_ev = grid_results[best_idx]
        with _isolated_ctx(
            _WORK_PRECISION_FLOOR, operation="Reverse stress boundary residual"
        ) as ctx:
            res_bnd = ctx.subtract(target_loss_base, best_loss).copy_abs()
        return ReverseStressResult(
            scenario_id=scenario_id,
            portfolio_id=portfolio.portfolio_id,
            base_currency=portfolio.base_currency,
            target_loss_base=target_loss_base,
            status=ReverseStressStatus.BOUNDARY_REACHED,
            has_statistical_probability=False,
            is_globally_unique=False,
            has_discontinuity_near_solution=(
                RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in best_ev.summary.estimation_flags
            ),
            iterations_used=0,
            revaluations_performed=eval_count,
            direction_shocks=dir_tuple,
            min_scale=min_scale,
            max_scale=max_scale,
            solved_scale=_round_public_28(best_scale),
            achieved_loss_base=best_loss,
            residual_loss_error_base=res_bnd,
            alternate_crossing_intervals=(),
            winning_scenario=best_scen,
            winning_evaluation=best_ev,
            limitations=limitations,
        )

    # Refine minimum-magnitude crossing bracket [s_a, s_b] with deterministic bisection
    s_lo, s_hi, f_lo, f_hi = crossings[0]
    best_mid_tuple: tuple[Decimal, PortfolioStressScenario, StressScenarioEvaluation] | None = None
    iters = 0
    converged = False
    if f_hi.copy_abs() <= loss_tolerance:
        converged = True
        s_sol = s_hi
        exact_idx = grid_scales.index(s_hi)
        best_mid_tuple = grid_results[exact_idx]
    else:
        for it in range(1, max_iterations + 1):
            iters = it
            with _isolated_ctx(
                _WORK_PRECISION_FLOOR, operation="Reverse stress bisection midpoint"
            ) as ctx:
                s_mid = ctx.multiply(_HALF, ctx.add(s_lo, s_hi))
            loss_mid, scen_mid, ev_mid = _eval_at_scale(s_mid, f"bisect-{it}")
            with _isolated_ctx(
                _WORK_PRECISION_FLOOR, operation="Reverse stress convergence check"
            ) as ctx:
                f_mid = ctx.subtract(loss_mid, target_loss_base)
                span_cur = ctx.subtract(s_hi, s_lo).copy_abs()
            best_mid_tuple = (loss_mid, scen_mid, ev_mid)

            if f_mid.copy_abs() <= loss_tolerance or span_cur <= scale_tolerance:
                converged = True
                s_sol = s_mid
                break

            if (f_lo < _ZERO and f_mid >= _ZERO) or (f_lo > _ZERO and f_mid <= _ZERO):
                s_hi, f_hi = s_mid, f_mid
            else:
                s_lo, f_lo = s_mid, f_mid
        else:
            s_sol = s_hi if f_hi.copy_abs() < f_lo.copy_abs() else s_lo

    assert best_mid_tuple is not None
    final_loss, final_scen, final_ev = (
        best_mid_tuple if converged else _eval_at_scale(s_sol, "final")
    )
    with _isolated_ctx(_WORK_PRECISION_FLOOR, operation="Reverse stress final residual") as ctx:
        residual = ctx.subtract(final_loss, target_loss_base).copy_abs()
        bracket_jump = ctx.subtract(f_hi, f_lo).copy_abs()
        discont_thresh = ctx.multiply(loss_tolerance, Decimal("10"))
    alt_intervals = tuple(
        (_round_public_28(a), _round_public_28(b)) for a, b, _, _ in crossings[1:]
    )
    if len(crossings) > 1:
        status_out = ReverseStressStatus.MULTIPLE_SOLUTIONS
        unique_flag = False
    elif converged:
        status_out = ReverseStressStatus.CONVERGED
        unique_flag = True
    else:
        status_out = ReverseStressStatus.FAILED_TO_CONVERGE
        unique_flag = True

    has_discont = (
        RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in final_ev.summary.estimation_flags
        or (residual > loss_tolerance and bracket_jump > discont_thresh)
    )

    return ReverseStressResult(
        scenario_id=scenario_id,
        portfolio_id=portfolio.portfolio_id,
        base_currency=portfolio.base_currency,
        target_loss_base=target_loss_base,
        status=status_out,
        has_statistical_probability=False,
        is_globally_unique=unique_flag,
        has_discontinuity_near_solution=has_discont,
        iterations_used=iters,
        revaluations_performed=eval_count,
        direction_shocks=dir_tuple,
        min_scale=min_scale,
        max_scale=max_scale,
        solved_scale=_round_public_28(s_sol),
        achieved_loss_base=final_loss,
        residual_loss_error_base=residual,
        alternate_crossing_intervals=alt_intervals,
        winning_scenario=final_scen,
        winning_evaluation=final_ev,
        limitations=limitations,
    )


__all__ = [
    "_evaluate_portfolio_stress_internal",
    "_isolated_ctx",
    "run_build_historical_crisis_scenario_from_returns",
    "run_reverse_stress_search",
    "run_stress_batch_comparison",
    "run_stress_sensitivity",
]

"""Stage 12.5 Portfolio-Level Risk Overlay integrating Phase 9 & Phase 10 margin."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    FloatOperation,
    InvalidOperation,
    Overflow,
    getcontext,
    localcontext,
)

from backtesting.accounting.enums import MarkFreshnessStatus, MarkPriceBasis
from backtesting.accounting.exceptions import AccountingError
from backtesting.accounting.margin import (
    VersionedMarginScheduleRegistry,
    compute_margin_requirement,
)
from backtesting.accounting.models import (
    MarginRequirementSnapshot,
    MarginScheduleConfig,
    PositionSnapshot,
)
from core.enums import (
    OptionMarkBasis,
    PortfolioComponentKind,
    PortfolioPositionStatus,
    PositionDirection,
    RiskEstimationFlag,
    RiskMethodology,
)
from core.exceptions import (
    DomainValidationError,
    PortfolioConsistencyError,
    PortfolioOwnershipError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
    RiskError,
)
from core.models.asset import UnderlyingAsset
from core.models.covariance import AlignedFactorReturns, CovarianceMatrixSpec
from core.models.option import OptionContract
from core.models.portfolio import (
    Portfolio,
    PortfolioCashBalance,
    PortfolioPosition,
    PortfolioStrategy,
)
from core.models.portfolio_risk import (
    PortfolioHistoricalVarConfig,
    PortfolioMonteCarloConfig,
    PortfolioParametricVarConfig,
    PortfolioRiskRunResult,
)
from core.models.portfolio_stress import (
    PortfolioStressScenario,
    StressComparisonResult,
    StressScenarioSet,
)
from core.models.portfolio_valuation import (
    PortfolioMarketSnapshot,
    PortfolioValuationResult,
    PositionValuationDetail,
)
from core.models.position import OptionPosition
from core.models.strategy import Strategy
from core.portfolio_risk import (
    calculate_portfolio_historical_var_es,
    calculate_portfolio_monte_carlo_var_es,
    calculate_portfolio_parametric_delta_normal_var_es,
    evaluate_portfolio_stress_batch,
    value_portfolio,
)
from strategy.enums import (
    EpistemicOriginTag,
    OperatingMode,
    PortfolioBreachTransition,
    PortfolioCompatibilityStatus,
    PortfolioConstraintStatus,
    RejectionReasonCode,
    StrategyFamily,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyPortfolioError,
    StrategyResourceLimitError,
    StrategyValidationError,
)
from strategy.models import (
    IncrementalExposureDelta,
    MarketContextSnapshot,
    PortfolioCapitalMarginImpact,
    PortfolioExposureSummary,
    PortfolioImpactAssessment,
    PortfolioImpactBatchResult,
    PortfolioLimitCheckRecord,
    PortfolioOverlayConfig,
    PortfolioStressImpactSummary,
    PortfolioTailRiskMethodImpact,
    StrategyCandidateSpec,
    StrategyEvaluationMetrics,
    compute_strategy_sha256,
)

__all__ = [
    "assess_portfolio_compatibility",
    "assess_portfolio_compatibility_batch",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_PORTFOLIO_ERRORS = (
    PortfolioValidationError,
    PortfolioOwnershipError,
    PortfolioConsistencyError,
    PortfolioResourceLimitError,
    RiskError,
    DomainValidationError,
)


@contextmanager
def calculation_decimal_context(prec: int = 50) -> Iterator[None]:
    """Isolated Decimal context immune to external Inexact/Rounded traps."""
    ctx = Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=[DivisionByZero, FloatOperation, InvalidOperation, Overflow],
    )
    with localcontext(ctx):
        yield


def _q28(value: Decimal) -> Decimal:
    """Round intermediate Decimal cleanly under standard 28-digit financial precision."""
    if not value.is_finite():
        raise StrategyPortfolioError("Portfolio overlay produced a non-finite Decimal value.")
    with calculation_decimal_context(prec=28):
        res = getcontext().plus(value)
    return _ZERO if res == _ZERO else res


def _unique_id(prefix: str, existing: set[str]) -> str:
    if prefix not in existing:
        existing.add(prefix)
        return prefix
    idx = 2
    while True:
        cand = f"{prefix}_{idx}"
        if cand not in existing:
            existing.add(cand)
            return cand
        idx += 1


def _validate_candidate_and_evaluation(
    *,
    candidate: StrategyCandidateSpec,
    evaluation: StrategyEvaluationMetrics,
    operating_mode: OperatingMode | None,
) -> tuple[tuple[EpistemicOriginTag, ...], bool]:
    if not isinstance(candidate, StrategyCandidateSpec):
        raise StrategyValidationError("candidate must be a StrategyCandidateSpec instance.")
    if not isinstance(evaluation, StrategyEvaluationMetrics):
        raise StrategyValidationError("evaluation must be a StrategyEvaluationMetrics instance.")
    if evaluation.candidate_id != candidate.candidate_id:
        raise StrategyPortfolioError(
            f"Evaluation candidate_id '{evaluation.candidate_id}' mismatches "
            f"candidate '{candidate.candidate_id}'."
        )
    if evaluation.currency != candidate.strategy.currency:
        raise StrategyPortfolioError(
            f"Evaluation currency '{evaluation.currency}' mismatches strategy currency "
            f"'{candidate.strategy.currency}'."
        )
    if evaluation.family != candidate.family:
        raise StrategyPortfolioError(
            f"Evaluation family '{evaluation.family.value}' mismatches candidate "
            f"'{candidate.family.value}'."
        )
    if candidate.is_synthetic and not evaluation.is_synthetic:
        raise StrategyDataProvenanceError(
            f"Synthetic candidate '{candidate.candidate_id}' paired with non-synthetic evaluation."
        )
    is_synth = candidate.is_synthetic or evaluation.is_synthetic
    origins = set(candidate.data_origins) | set(evaluation.data_origins)
    if is_synth:
        origins.add(EpistemicOriginTag.SYNTHETIC_TEST)
    if operating_mode is not None:
        if not isinstance(operating_mode, OperatingMode):
            raise StrategyValidationError("operating_mode must be an OperatingMode member.")
        if operating_mode == OperatingMode.LIVE_ANALYTICAL and (
            is_synth or EpistemicOriginTag.SYNTHETIC_TEST in origins
        ):
            raise StrategyDataProvenanceError(
                "LIVE_ANALYTICAL portfolio overlay prohibits synthetic candidates or evaluations."
            )
    sorted_origins = tuple(sorted(origins, key=lambda o: o.value))
    return sorted_origins, is_synth


def _resolve_candidate_asset(
    *,
    portfolio: Portfolio,
    candidate: StrategyCandidateSpec,
    market_context: MarketContextSnapshot | None,
    candidate_asset: UnderlyingAsset | None,
) -> list[UnderlyingAsset]:
    cand_aid = candidate.strategy.underlying_asset_id
    existing_assets: dict[str, UnderlyingAsset] = {a.asset_id: a for a in portfolio.assets}
    supplied_asset: UnderlyingAsset | None = candidate_asset
    if market_context is not None:
        if not isinstance(market_context, MarketContextSnapshot):
            raise StrategyValidationError(
                "market_context must be a MarketContextSnapshot instance."
            )
        if market_context.underlying_asset.asset_id != cand_aid:
            raise StrategyContextError(
                f"market_context underlying '{market_context.underlying_asset.asset_id}' "
                f"mismatches candidate '{cand_aid}'."
            )
        if supplied_asset is not None and supplied_asset != market_context.underlying_asset:
            raise StrategyPortfolioError(
                "candidate_asset conflicts with market_context.underlying_asset."
            )
        supplied_asset = market_context.underlying_asset

    pro_assets = list(portfolio.assets)
    if cand_aid in existing_assets:
        existing = existing_assets[cand_aid]
        if supplied_asset is not None and (
            existing.symbol != supplied_asset.symbol
            or existing.currency != supplied_asset.currency
            or existing.category != supplied_asset.category
        ):
            raise StrategyPortfolioError(
                f"Candidate underlying asset '{cand_aid}' metadata conflicts with existing "
                "Portfolio asset definition."
            )
    else:
        if supplied_asset is None:
            raise StrategyPortfolioError(
                f"Underlying asset '{cand_aid}' is not registered in portfolio.assets; "
                "supply candidate_asset or market_context to register it cleanly."
            )
        if supplied_asset.asset_id != cand_aid:
            raise StrategyPortfolioError(
                f"candidate_asset.asset_id '{supplied_asset.asset_id}' mismatches "
                f"candidate underlying '{cand_aid}'."
            )
        pro_assets.append(supplied_asset)
    return pro_assets


def _build_pro_forma_portfolio(
    *,
    portfolio: Portfolio,
    candidate: StrategyCandidateSpec,
    pro_assets: list[UnderlyingAsset],
    valuation_ts: datetime,
) -> tuple[Portfolio, str]:
    used_all_ids: set[str] = set()
    used_core_strat_ids: set[str] = set()
    for p in portfolio.standalone_positions:
        used_all_ids.add(p.portfolio_position_id)
        used_all_ids.add(p.position.position_id)
    for ps in portfolio.strategies:
        used_all_ids.add(ps.portfolio_strategy_id)
        used_all_ids.add(ps.strategy.strategy_id)
        used_core_strat_ids.add(ps.strategy.strategy_id)
        for mp in ps.member_positions:
            used_all_ids.add(mp.portfolio_position_id)
            used_all_ids.add(mp.position.position_id)
    for c in portfolio.cash_balances:
        if c.account_bucket is not None:
            used_all_ids.add(c.account_bucket)

    cand_strat = candidate.strategy
    if cand_strat.strategy_id in used_core_strat_ids or cand_strat.strategy_id in used_all_ids:
        new_sid = _unique_id(f"{cand_strat.strategy_id}_pf", used_all_ids)
        cand_strat_for_pf = Strategy(
            strategy_id=new_sid,
            name=cand_strat.name,
            description=cand_strat.description,
            legs=cand_strat.legs,
            created_at=cand_strat.created_at,
            metadata=cand_strat.metadata,
        )
    else:
        used_all_ids.add(cand_strat.strategy_id)
        cand_strat_for_pf = cand_strat

    pf_strat_id = _unique_id(f"pf_strat_{candidate.candidate_id}", used_all_ids)
    opened_ts = max(portfolio.as_of, cand_strat_for_pf.created_at)
    member_positions: list[PortfolioPosition] = []
    for idx, leg in enumerate(cand_strat_for_pf.legs):
        opt_pid = _unique_id(f"opt_{candidate.candidate_id}_{idx}", used_all_ids)
        opt_pos = OptionPosition(
            position_id=opt_pid,
            contract=leg.contract,
            direction=leg.direction,
            quantity=leg.quantity,
            entry_premium=leg.entry_premium,
            transaction_cost=leg.transaction_cost,
            currency=leg.contract.currency,
            created_at=cand_strat_for_pf.created_at,
        )
        pf_pos_id = _unique_id(f"pf_pos_{candidate.candidate_id}_{idx}", used_all_ids)
        member_positions.append(
            PortfolioPosition(
                portfolio_position_id=pf_pos_id,
                portfolio_id=portfolio.portfolio_id,
                position=opt_pos,
                parent_strategy_id=pf_strat_id,
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=opened_ts,
            )
        )

    new_pf_strat = PortfolioStrategy(
        portfolio_strategy_id=pf_strat_id,
        portfolio_id=portfolio.portfolio_id,
        strategy=cand_strat_for_pf,
        member_positions=tuple(member_positions),
        lifecycle_status=PortfolioPositionStatus.OPEN,
        opened_at=opened_ts,
    )

    cf0_bucket = _unique_id(f"cand_cf0_{candidate.candidate_id}", used_all_ids)
    cf0_cash = PortfolioCashBalance(
        currency=cand_strat_for_pf.currency,
        amount=candidate.net_initial_cash_flow,
        as_of=valuation_ts,
        account_bucket=cf0_bucket,
        source=f"CANDIDATE:{candidate.candidate_id}",
        is_margin_collateral=True,
    )

    try:
        pro_forma = Portfolio(
            portfolio_id=portfolio.portfolio_id,
            name=portfolio.name,
            base_currency=portfolio.base_currency,
            as_of=valuation_ts,
            assets=tuple(pro_assets),
            standalone_positions=portfolio.standalone_positions,
            strategies=(*portfolio.strategies, new_pf_strat),
            cash_balances=(*portfolio.cash_balances, cf0_cash),
            metadata=portfolio.metadata,
        )
    except _PORTFOLIO_ERRORS as exc:
        raise StrategyPortfolioError(f"Failed constructing pro-forma portfolio: {exc}") from exc
    return pro_forma, pf_strat_id


def _summarize_exposure(
    *,
    portfolio: Portfolio,
    val_res: PortfolioValuationResult,
    config: PortfolioOverlayConfig,
) -> tuple[PortfolioExposureSummary, tuple[str, ...]]:
    val = val_res.valuation
    asset_notional_map: dict[str, Decimal] = {}
    expiry_notional_map: dict[str, Decimal] = {}
    sector_notional_map: dict[str, Decimal] = {}
    missing_sectors: list[str] = []

    with calculation_decimal_context():
        total_gross = _ZERO
        for ae in val.asset_exposures:
            asset_gross = _ZERO
            for ps in portfolio.active_standalone_positions:
                if ps.underlying_asset_id == ae.asset_id:
                    c = ps.position.contract
                    leg_gn = (
                        ps.position.quantity * c.multiplier * ae.spot_price * ae.fx_rate_to_base
                    )
                    asset_gross += leg_gn
                    exp_key = c.expiration_date.isoformat()
                    expiry_notional_map[exp_key] = expiry_notional_map.get(exp_key, _ZERO) + leg_gn
            for pstrat in portfolio.active_strategies:
                if pstrat.underlying_asset_id == ae.asset_id:
                    for mp in pstrat.member_positions:
                        if mp.is_open:
                            c = mp.position.contract
                            leg_gn = (
                                mp.position.quantity
                                * c.multiplier
                                * ae.spot_price
                                * ae.fx_rate_to_base
                            )
                            asset_gross += leg_gn
                            exp_key = c.expiration_date.isoformat()
                            expiry_notional_map[exp_key] = (
                                expiry_notional_map.get(exp_key, _ZERO) + leg_gn
                            )
            asset_notional_map[ae.asset_id] = asset_gross
            total_gross += asset_gross
            sec = config.asset_sectors.get(ae.asset_id)
            if sec is not None:
                sector_notional_map[sec] = sector_notional_map.get(sec, _ZERO) + asset_gross
            elif config.max_sector_notional_share is not None:
                missing_sectors.append(ae.asset_id)

        asset_shares: dict[str, Decimal] = {}
        asset_dd: dict[str, Decimal] = {}
        hhi = _ZERO
        max_share = _ZERO
        max_aid: str | None = None
        for ae in sorted(val.asset_exposures, key=lambda item: item.asset_id):
            share = ae.gross_notional_concentration_share
            asset_shares[ae.asset_id] = share
            asset_dd[ae.asset_id] = ae.dollar_delta_base
            hhi += share * share
            if share > max_share:
                max_share = share
                max_aid = ae.asset_id

        expiry_shares: dict[str, Decimal] = {}
        if total_gross > _ZERO:
            for exp_k in sorted(expiry_notional_map.keys()):
                expiry_shares[exp_k] = _q28(expiry_notional_map[exp_k] / total_gross)
        else:
            for exp_k in sorted(expiry_notional_map.keys()):
                expiry_shares[exp_k] = _ZERO

        sector_shares: dict[str, Decimal] | None = None
        if val.asset_exposures and not missing_sectors and config.asset_sectors:
            all_covered = all(ae.asset_id in config.asset_sectors for ae in val.asset_exposures)
            if all_covered:
                sector_shares = {}
                for sec_k in sorted(sector_notional_map.keys()):
                    sector_shares[sec_k] = (
                        _q28(sector_notional_map[sec_k] / total_gross)
                        if total_gross > _ZERO
                        else _ZERO
                    )

        sum_abs_ccy_exp = sum(
            (ce.total_exposure_base.copy_abs() for ce in val.currency_exposures), _ZERO
        )
        ccy_shares: dict[str, Decimal] = {}
        foreign_ccy_shares: dict[str, Decimal] = {}
        for ce in sorted(val.currency_exposures, key=lambda item: item.currency):
            c_sh = (
                _q28(ce.total_exposure_base.copy_abs() / sum_abs_ccy_exp)
                if sum_abs_ccy_exp > _ZERO
                else _ZERO
            )
            ccy_shares[ce.currency] = c_sh
            if ce.currency != portfolio.base_currency:
                foreign_ccy_shares[ce.currency] = c_sh

    summary = PortfolioExposureSummary(
        base_currency=portfolio.base_currency,
        portfolio_equity_base=val.total_equity_base,
        option_market_value_base=val.option_market_value_base,
        cash_balance_base=val.cash_balance_base,
        total_gross_notional_base=_q28(total_gross),
        dollar_delta_base=val.total_dollar_delta_base,
        vega_base=val.total_vega_base,
        theta_base=val.total_theta_base,
        rho_base=val.total_rho_base,
        active_asset_count=len(val.asset_exposures),
        active_strategy_count=len(portfolio.active_strategies),
        active_position_count=portfolio.active_position_count,
        hhi_notional_concentration=_q28(min(_ONE, hhi)),
        max_single_underlying_notional_share=max_share,
        max_single_underlying_asset_id=max_aid,
        asset_notional_shares=asset_shares,
        asset_dollar_deltas_base=asset_dd,
        currency_exposure_shares=ccy_shares,
        foreign_currency_exposure_shares=foreign_ccy_shares,
        expiry_bucket_shares=expiry_shares,
        sector_notional_shares=sector_shares,
    )
    return summary, tuple(sorted(set(missing_sectors)))


def _resolve_currency_margin_schedule(
    *,
    margin_schedule: MarginScheduleConfig | VersionedMarginScheduleRegistry | None,
    config: PortfolioOverlayConfig,
    currency: str,
    as_of_date: datetime,
    preferred_schedule_id: str | None,
) -> MarginScheduleConfig | None:
    d = as_of_date.date()
    cfg_sched = config.margin_schedules_by_currency.get(currency)
    if cfg_sched is not None and cfg_sched.is_effective_on(d):
        return cfg_sched
    if margin_schedule is None:
        return None
    if isinstance(margin_schedule, VersionedMarginScheduleRegistry):
        matches = [
            s for s in margin_schedule.schedules if s.currency == currency and s.is_effective_on(d)
        ]
        if preferred_schedule_id is not None:
            for m in matches:
                if m.schedule_id == preferred_schedule_id:
                    return m
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        raise StrategyPortfolioError(
            f"Ambiguous multiple active MarginScheduleConfig entries for currency '{currency}' "
            f"on {d.isoformat()}; supply explicit MarginScheduleConfig in "
            "overlay_config.margin_schedules_by_currency."
        )
    if margin_schedule.currency == currency and margin_schedule.is_effective_on(d):
        return margin_schedule
    return None


def _map_mark_basis(basis: OptionMarkBasis) -> MarkPriceBasis:
    if basis == OptionMarkBasis.OBSERVED_MARKET_QUOTE:
        return MarkPriceBasis.OBSERVED_MID
    if basis == OptionMarkBasis.EXPIRY_SETTLEMENT:
        return MarkPriceBasis.EXCHANGE_SETTLEMENT
    return MarkPriceBasis.THEORETICAL_BSM


def _build_position_snapshots_for_currency(
    *,
    portfolio: Portfolio,
    val_res: PortfolioValuationResult,
    currency: str,
) -> tuple[list[PositionSnapshot], dict[str, Decimal], Decimal, dict[str, Decimal]]:
    """Aggregate open holdings in `currency` into netted PositionSnapshots, spots, & net map."""
    details_by_pf_pos: dict[str, PositionValuationDetail] = {
        pd.portfolio_position_id: pd for pd in val_res.position_valuations
    }
    for sd in val_res.strategy_valuations:
        for ld in sd.leg_details:
            details_by_pf_pos[ld.portfolio_position_id] = ld

    contract_by_id: dict[str, OptionContract] = {}
    signed_qty_by_cid: dict[str, Decimal] = {}
    lot_ids_by_cid: dict[str, list[str]] = {}
    mark_price_by_cid: dict[str, Decimal] = {}
    mark_basis_by_cid: dict[str, MarkPriceBasis] = {}
    stale_cids: set[str] = set()

    open_items: list[PortfolioPosition] = list(portfolio.active_standalone_positions)
    for ps in portfolio.active_strategies:
        for mp in ps.member_positions:
            if mp.is_open:
                open_items.append(mp)

    with calculation_decimal_context():
        for pp in open_items:
            if pp.currency != currency:
                continue
            pos = pp.position
            c = pos.contract
            cid = c.contract_id
            prev_contract = contract_by_id.get(cid)
            if prev_contract is not None and prev_contract != c:
                raise StrategyPortfolioError(
                    f"Conflicting OptionContract specifications share contract_id '{cid}'."
                )
            contract_by_id[cid] = c
            sign = _ONE if pos.direction == PositionDirection.LONG else Decimal("-1")
            signed_qty_by_cid[cid] = signed_qty_by_cid.get(cid, _ZERO) + sign * pos.quantity
            lot_ids_by_cid.setdefault(cid, []).append(pp.portfolio_position_id)
            detail = details_by_pf_pos.get(pp.portfolio_position_id)
            if detail is not None:
                mark_price_by_cid.setdefault(cid, _q28(detail.unit_current_mark))
                mark_basis_by_cid.setdefault(cid, _map_mark_basis(detail.mark_basis))
                if RiskEstimationFlag.STALE_INPUT_ALLOWED in detail.estimation_flags:
                    stale_cids.add(cid)
            else:
                mark_price_by_cid.setdefault(cid, pos.entry_premium)
                mark_basis_by_cid.setdefault(cid, MarkPriceBasis.THEORETICAL_BSM)

    spots: dict[str, Decimal] = {
        ae.asset_id: ae.spot_price
        for ae in val_res.valuation.asset_exposures
        if ae.local_currency == currency
    }
    snapshots: list[PositionSnapshot] = []
    cash_in_ccy = _ZERO
    for ce in val_res.valuation.currency_exposures:
        if ce.currency == currency:
            cash_in_ccy = ce.cash_balance_local
            break

    for cid in sorted(contract_by_id.keys()):
        net_q = signed_qty_by_cid[cid]
        if net_q == _ZERO:
            continue
        c = contract_by_id[cid]
        if c.settlement_type is None:
            raise StrategyPortfolioError(
                f"Contract '{cid}' requires explicit settlement_type for portfolio margin "
                "recomputation."
            )
        mp_val = _q28(mark_price_by_cid[cid])
        with calculation_decimal_context(prec=64):
            mv = net_q * mp_val * c.multiplier
        long_q = net_q if net_q > _ZERO else _ZERO
        short_q = net_q.copy_negate() if net_q < _ZERO else _ZERO
        snapshots.append(
            PositionSnapshot(
                canonical_instrument_id=cid,
                underlying_id=c.underlying_asset_id,
                currency=currency,
                option_type=c.option_type,
                strike_price=c.strike_price,
                expiration_date=c.expiration_date,
                settlement_type=c.settlement_type,
                contract_multiplier=c.multiplier,
                net_quantity=net_q,
                long_quantity=long_q,
                short_quantity=short_q,
                open_lot_ids=tuple(sorted(lot_ids_by_cid[cid])),
                mark_price=mp_val,
                mark_basis=mark_basis_by_cid[cid],
                mark_freshness=(
                    MarkFreshnessStatus.STALE_WITHIN_TOLERANCE
                    if cid in stale_cids
                    else MarkFreshnessStatus.CURRENT
                ),
                mark_timestamp_utc=val_res.valuation.valuation_timestamp,
                market_value=mv,
                status=PortfolioPositionStatus.OPEN,
            )
        )
    return snapshots, spots, cash_in_ccy, signed_qty_by_cid


def _detect_existing_csp_short_quantities(
    *,
    portfolio: Portfolio,
    config: PortfolioOverlayConfig,
    currency: str,
    net_map: Mapping[str, Decimal],
) -> dict[str, Decimal]:
    """Return baseline CSP short contract quantities per contract ID in `currency`."""
    qty_by_cid: dict[str, Decimal] = {}
    for ps in portfolio.active_strategies:
        if ps.strategy.metadata.get("family") == StrategyFamily.CASH_SECURED_PUT.value:
            for mp in ps.member_positions:
                if (
                    mp.is_open
                    and mp.currency == currency
                    and mp.position.direction == PositionDirection.SHORT
                ):
                    cid = mp.position.contract.contract_id
                    qty_by_cid[cid] = qty_by_cid.get(cid, _ZERO) + mp.position.quantity
    for cid in config.existing_csp_contract_ids:
        if cid not in qty_by_cid and net_map.get(cid, _ZERO) < _ZERO:
            qty_by_cid[cid] = net_map[cid].copy_negate()
    return qty_by_cid


def _strip_cash_backed_short_qty(
    snaps: Sequence[PositionSnapshot],
    backed_short_qty_by_cid: Mapping[str, Decimal],
) -> list[PositionSnapshot]:
    """Exclude cash-backed CSP short lots from PositionSnapshots before margin calculation."""
    if not backed_short_qty_by_cid:
        return list(snaps)
    filtered: list[PositionSnapshot] = []
    for snap in snaps:
        cid = snap.canonical_instrument_id
        backed = backed_short_qty_by_cid.get(cid, _ZERO)
        if backed <= _ZERO or snap.short_quantity <= _ZERO:
            filtered.append(snap)
            continue
        strip_q = min(snap.short_quantity, backed)
        rem_short = snap.short_quantity - strip_q
        if rem_short == _ZERO:
            continue
        rem_net = rem_short.copy_negate()
        with calculation_decimal_context(prec=64):
            mv = (
                rem_net * snap.mark_price * snap.contract_multiplier
                if snap.mark_price is not None
                else snap.market_value * (rem_net / snap.net_quantity)
            )
        filtered.append(
            PositionSnapshot(
                canonical_instrument_id=snap.canonical_instrument_id,
                underlying_id=snap.underlying_id,
                currency=snap.currency,
                option_type=snap.option_type,
                strike_price=snap.strike_price,
                expiration_date=snap.expiration_date,
                settlement_type=snap.settlement_type,
                contract_multiplier=snap.contract_multiplier,
                net_quantity=rem_net,
                long_quantity=_ZERO,
                short_quantity=rem_short,
                open_lot_ids=snap.open_lot_ids,
                mark_price=snap.mark_price,
                mark_basis=snap.mark_basis,
                mark_freshness=snap.mark_freshness,
                mark_timestamp_utc=snap.mark_timestamp_utc,
                market_value=mv,
                status=snap.status,
            )
        )
    return filtered


def _compute_capital_and_margin_impact(
    *,
    portfolio: Portfolio,
    pro_forma: Portfolio,
    base_val: PortfolioValuationResult,
    pro_val: PortfolioValuationResult,
    candidate: StrategyCandidateSpec,
    margin_schedule: MarginScheduleConfig | VersionedMarginScheduleRegistry | None,
    config: PortfolioOverlayConfig,
) -> tuple[PortfolioCapitalMarginImpact, list[str]]:
    cand_ccy = candidate.strategy.currency
    base_ccy = portfolio.base_currency
    valuation_ts = base_val.valuation.valuation_timestamp
    extra_warnings: list[str] = []

    fx_map: dict[str, Decimal] = {base_ccy: _ONE}
    base_cash_by_ccy: dict[str, Decimal] = {}
    pro_cash_by_ccy: dict[str, Decimal] = {}
    for ce in base_val.valuation.currency_exposures:
        fx_map[ce.currency] = ce.fx_rate_to_base
        base_cash_by_ccy[ce.currency] = ce.cash_balance_local
    for ce in pro_val.valuation.currency_exposures:
        fx_map[ce.currency] = ce.fx_rate_to_base
        pro_cash_by_ccy[ce.currency] = ce.cash_balance_local

    for ccy_k, amt_reserved in config.existing_reserved_cash_by_currency.items():
        if amt_reserved > _ZERO and ccy_k not in fx_map:
            raise StrategyPortfolioError(
                f"existing_reserved_cash_by_currency specifies non-zero reserve for currency "
                f"'{ccy_k}' without an FX rate in portfolio/snapshot."
            )

    fx_rate = fx_map[cand_ccy]
    base_cash_cand = base_cash_by_ccy.get(cand_ccy, _ZERO)
    pro_cash_cand = pro_cash_by_ccy.get(cand_ccy, _ZERO)
    cf0_local = candidate.net_initial_cash_flow

    sched_cand = _resolve_currency_margin_schedule(
        margin_schedule=margin_schedule,
        config=config,
        currency=cand_ccy,
        as_of_date=valuation_ts,
        preferred_schedule_id=candidate.margin_snapshot.schedule_id,
    )

    base_snaps, base_spots, _, base_net_map = _build_position_snapshots_for_currency(
        portfolio=portfolio, val_res=base_val, currency=cand_ccy
    )
    pro_snaps, pro_spots, _, pro_net_map = _build_position_snapshots_for_currency(
        portfolio=pro_forma, val_res=pro_val, currency=cand_ccy
    )
    reserved_cand = config.existing_reserved_cash_by_currency.get(cand_ccy, _ZERO)
    base_csp_qty_map = _detect_existing_csp_short_quantities(
        portfolio=portfolio, config=config, currency=cand_ccy, net_map=base_net_map
    )
    base_csp_stripped: dict[str, Decimal] = base_csp_qty_map if reserved_cand > _ZERO else {}

    csp_gross: Decimal | None = None
    cand_csp_stripped: dict[str, Decimal] = {}
    if candidate.family == StrategyFamily.CASH_SECURED_PUT and candidate.csp_collateral is not None:
        csp_cid = candidate.csp_collateral.contract_id
        with calculation_decimal_context():
            base_short_uncov = max(_ZERO, base_net_map.get(csp_cid, _ZERO).copy_negate())
            pro_short_uncov = max(_ZERO, pro_net_map.get(csp_cid, _ZERO).copy_negate())
            new_uncov_qty = max(_ZERO, pro_short_uncov - base_short_uncov)
            # CF0 (+credit - open_fee) is already in pro_cash_cand; lock only net uncovered K*q*m
            csp_gross = _q28(
                candidate.csp_collateral.strike_price
                * new_uncov_qty
                * candidate.csp_collateral.multiplier
            )
        if new_uncov_qty > _ZERO:
            cand_csp_stripped[csp_cid] = new_uncov_qty

    pro_csp_stripped: dict[str, Decimal] = {
        cid: base_csp_stripped.get(cid, _ZERO) + cand_csp_stripped.get(cid, _ZERO)
        for cid in (set(base_csp_stripped) | set(cand_csp_stripped))
    }

    base_margin_cand: Decimal | None = None
    pro_margin_cand: Decimal | None = None
    margin_basis = "STANDALONE_ADDITIVE_PROXY"

    if sched_cand is not None:
        base_snaps_margin = _strip_cash_backed_short_qty(base_snaps, base_csp_stripped)
        pro_snaps_margin = _strip_cash_backed_short_qty(pro_snaps, pro_csp_stripped)
        base_net_after_csp = {s.canonical_instrument_id: s.net_quantity for s in base_snaps_margin}
        pro_net_after_csp = {s.canonical_instrument_id: s.net_quantity for s in pro_snaps_margin}
        active_base_cids = set(base_net_after_csp.keys())
        active_pro_cids = set(pro_net_after_csp.keys())
        base_spreads = tuple(
            (grp_cids, max_loss)
            for grp_cids, max_loss in config.existing_spread_groups
            if set(grp_cids).issubset(active_base_cids)
        )
        base_spread_cids = {cid for grp, _ in base_spreads for cid in grp}
        cand_leg_cids = {ls.contract_id for ls in candidate.leg_specs}
        cand_spread_cids = {cid for grp, _ in candidate.spread_groups for cid in grp}

        # Isolate candidate margin whenever baseline and candidate share a spread contract
        # (prevents duplicate spread_group errors and prevents baseline spread caps from
        # absorbing newly added ungrouped short legs) or a candidate spread overlaps a short leg.
        overlap_cand_spread_on_base = any(
            (
                cid in active_base_cids
                and (base_net_after_csp[cid] < _ZERO or cid in base_spread_cids)
            )
            for cid in cand_spread_cids
        )
        overlap_cand_modifies_base_spread = any(
            (
                cid in base_spread_cids
                and pro_net_after_csp.get(cid, _ZERO) != base_net_after_csp.get(cid, _ZERO)
            )
            for cid in cand_leg_cids
        )
        isolate_cand_margin = overlap_cand_spread_on_base or overlap_cand_modifies_base_spread

        with calculation_decimal_context(prec=64):
            base_eq_local = base_val.valuation.total_equity_base / fx_rate
            pro_eq_local = pro_val.valuation.total_equity_base / fx_rate

        try:
            b_snap: MarginRequirementSnapshot = compute_margin_requirement(
                schedule=sched_cand,
                positions=base_snaps_margin,
                underlying_spots=base_spots,
                cash_balance=base_cash_cand,
                equity=base_eq_local,
                as_of_utc=valuation_ts,
                spread_groups=base_spreads,
            )
        except (AccountingError, DomainValidationError) as exc:
            raise StrategyPortfolioError(
                f"Baseline portfolio margin calculation failed: {exc}"
            ) from exc

        base_margin_cand = b_snap.initial_margin

        if isolate_cand_margin:
            extra_warnings.append(
                "SHARED_CONTRACT_SPREAD_CAP_ISOLATED: overlapping contract with existing spread "
                "or short position; candidate margin isolated from baseline spread caps."
            )
            cand_snaps_raw = [
                PositionSnapshot(
                    canonical_instrument_id=ls.contract_id,
                    underlying_id=ls.underlying_asset_id,
                    currency=cand_ccy,
                    option_type=ls.option_type,
                    strike_price=ls.strike_price,
                    expiration_date=ls.expiration_date,
                    settlement_type=ls.settlement_type,
                    contract_multiplier=ls.multiplier,
                    net_quantity=(
                        ls.quantity
                        if ls.direction == PositionDirection.LONG
                        else ls.quantity.copy_negate()
                    ),
                    long_quantity=(
                        ls.quantity if ls.direction == PositionDirection.LONG else _ZERO
                    ),
                    short_quantity=(
                        ls.quantity if ls.direction == PositionDirection.SHORT else _ZERO
                    ),
                    open_lot_ids=(f"cand_{ls.contract_id}",),
                    mark_price=ls.executable_entry_price,
                    market_value=(
                        (
                            ls.quantity
                            if ls.direction == PositionDirection.LONG
                            else ls.quantity.copy_negate()
                        )
                        * ls.executable_entry_price
                        * ls.multiplier
                    ),
                )
                for ls in candidate.leg_specs
            ]
            cand_snaps_margin = _strip_cash_backed_short_qty(cand_snaps_raw, cand_csp_stripped)
            active_cand_cids = {s.canonical_instrument_id for s in cand_snaps_margin}
            cand_spreads_iso = tuple(
                (grp_cids, max_loss)
                for grp_cids, max_loss in candidate.spread_groups
                if set(grp_cids).issubset(active_cand_cids)
            )
            try:
                c_snap = compute_margin_requirement(
                    schedule=sched_cand,
                    positions=cand_snaps_margin,
                    underlying_spots=pro_spots,
                    cash_balance=pro_cash_cand,
                    equity=pro_eq_local,
                    as_of_utc=valuation_ts,
                    spread_groups=cand_spreads_iso,
                )
            except (AccountingError, DomainValidationError) as exc:
                raise StrategyPortfolioError(
                    f"Isolated candidate margin calculation failed: {exc}"
                ) from exc
            with calculation_decimal_context():
                pro_margin_cand = base_margin_cand + c_snap.initial_margin
        else:
            combined_spreads = [
                *base_spreads,
                *(
                    (grp_cids, max_loss)
                    for grp_cids, max_loss in candidate.spread_groups
                    if set(grp_cids).issubset(active_pro_cids)
                ),
            ]
            try:
                p_snap: MarginRequirementSnapshot = compute_margin_requirement(
                    schedule=sched_cand,
                    positions=pro_snaps_margin,
                    underlying_spots=pro_spots,
                    cash_balance=pro_cash_cand,
                    equity=pro_eq_local,
                    as_of_utc=valuation_ts,
                    spread_groups=tuple(combined_spreads),
                )
            except (AccountingError, DomainValidationError) as exc:
                raise StrategyPortfolioError(
                    f"Pro-forma portfolio margin calculation failed: {exc}"
                ) from exc
            pro_margin_cand = p_snap.initial_margin

        margin_basis = "PORTFOLIO_RECOMPUTED_SCHEDULE"

    other_ccy_locked_base = _ZERO
    missing_foreign_schedule = False
    with calculation_decimal_context():
        for ccy_k, amt_reserved in config.existing_reserved_cash_by_currency.items():
            if ccy_k != cand_ccy:
                fx_k = fx_map[ccy_k]
                other_ccy_locked_base += amt_reserved * fx_k
        for ce in base_val.valuation.currency_exposures:
            if ce.currency != cand_ccy:
                o_snaps, o_spots, o_cash, o_net_map = _build_position_snapshots_for_currency(
                    portfolio=portfolio, val_res=base_val, currency=ce.currency
                )
                if o_snaps:
                    other_sched = _resolve_currency_margin_schedule(
                        margin_schedule=margin_schedule,
                        config=config,
                        currency=ce.currency,
                        as_of_date=valuation_ts,
                        preferred_schedule_id=None,
                    )
                    if other_sched is None:
                        missing_foreign_schedule = True
                        extra_warnings.append(
                            f"NO_MARGIN_SCHEDULE_FOR_FOREIGN_CURRENCY:{ce.currency}"
                        )
                    else:
                        o_reserved = config.existing_reserved_cash_by_currency.get(
                            ce.currency, _ZERO
                        )
                        o_csp_stripped = (
                            _detect_existing_csp_short_quantities(
                                portfolio=portfolio,
                                config=config,
                                currency=ce.currency,
                                net_map=o_net_map,
                            )
                            if o_reserved > _ZERO
                            else {}
                        )
                        o_snaps_margin = _strip_cash_backed_short_qty(o_snaps, o_csp_stripped)
                        o_active_cids = {s.canonical_instrument_id for s in o_snaps_margin}
                        o_spreads = tuple(
                            (grp_cids, max_loss)
                            for grp_cids, max_loss in config.existing_spread_groups
                            if set(grp_cids).issubset(o_active_cids)
                        )
                        try:
                            with calculation_decimal_context(prec=64):
                                o_eq_local = (
                                    base_val.valuation.total_equity_base / ce.fx_rate_to_base
                                )
                            o_margin = compute_margin_requirement(
                                schedule=other_sched,
                                positions=o_snaps_margin,
                                underlying_spots=o_spots,
                                cash_balance=o_cash,
                                equity=o_eq_local,
                                as_of_utc=valuation_ts,
                                spread_groups=o_spreads,
                            )
                        except (AccountingError, DomainValidationError) as exc:
                            raise StrategyPortfolioError(
                                f"Baseline margin calculation for currency '{ce.currency}' "
                                f"failed: {exc}"
                            ) from exc
                        other_ccy_locked_base += o_margin.initial_margin * ce.fx_rate_to_base

    if missing_foreign_schedule and margin_basis == "PORTFOLIO_RECOMPUTED_SCHEDULE":
        margin_basis = "PORTFOLIO_RECOMPUTED_PARTIAL_FOREIGN"

    with calculation_decimal_context():
        base_locked_cand = reserved_cand + (
            base_margin_cand if base_margin_cand is not None else _ZERO
        )

        if base_margin_cand is not None and pro_margin_cand is not None:
            inc_margin_cand = pro_margin_cand - base_margin_cand
            margin_offset_cand = candidate.initial_margin_required - inc_margin_cand
        else:
            # CSPs replace short-put initial margin with full 100% K*q*m cash lock.
            inc_margin_cand = (
                _ZERO
                if candidate.family == StrategyFamily.CASH_SECURED_PUT
                else candidate.initial_margin_required
            )
            margin_offset_cand = _ZERO

        inc_locked_cand = csp_gross + inc_margin_cand if csp_gross is not None else inc_margin_cand

        pro_locked_cand = max(_ZERO, base_locked_cand + inc_locked_cand)
        base_free_cand = base_cash_cand - base_locked_cand
        pro_free_cand = pro_cash_cand - pro_locked_cand

        base_cash_base = base_val.valuation.cash_balance_base
        pro_cash_base = pro_val.valuation.cash_balance_base
        base_locked_base = other_ccy_locked_base + base_locked_cand * fx_rate
        pro_locked_base = other_ccy_locked_base + pro_locked_cand * fx_rate
        inc_locked_base = pro_locked_base - base_locked_base
        base_free_base = base_cash_base - base_locked_base
        pro_free_base = pro_cash_base - pro_locked_base

        pro_eq_base = pro_val.valuation.total_equity_base
        margin_eq_ratio = _q28(pro_locked_base / pro_eq_base) if pro_eq_base > _ZERO else None
        free_cash_eq_ratio = _q28(pro_free_base / pro_eq_base) if pro_eq_base > _ZERO else None

        suff_base = pro_free_base >= config.min_free_cash_base
        if config.min_free_cash_ratio_to_equity is not None and (
            free_cash_eq_ratio is None or free_cash_eq_ratio < config.min_free_cash_ratio_to_equity
        ):
            suff_base = False
        suff_local = True if config.allow_cross_currency_cash_pooling else (pro_free_cand >= _ZERO)
        cash_suff = suff_base and suff_local

        if not cash_suff or (
            config.max_margin_to_equity_ratio is not None
            and (margin_eq_ratio is None or margin_eq_ratio > config.max_margin_to_equity_ratio)
        ):
            m_status = PortfolioConstraintStatus.BREACH
        else:
            m_status = PortfolioConstraintStatus.PASS

    return (
        PortfolioCapitalMarginImpact(
            base_currency=base_ccy,
            candidate_currency=cand_ccy,
            fx_rate_to_base=fx_rate,
            margin_basis=margin_basis,
            baseline_cash_cand_ccy=_q28(base_cash_cand),
            pro_forma_cash_cand_ccy=_q28(pro_cash_cand),
            candidate_cf0_local=_q28(cf0_local),
            baseline_locked_cash_cand_ccy=_q28(base_locked_cand),
            incremental_locked_cash_cand_ccy=_q28(inc_locked_cand),
            pro_forma_locked_cash_cand_ccy=_q28(pro_locked_cand),
            baseline_free_cash_cand_ccy=_q28(base_free_cand),
            pro_forma_free_cash_cand_ccy=_q28(pro_free_cand),
            baseline_cash_base=_q28(base_cash_base),
            pro_forma_cash_base=_q28(pro_cash_base),
            baseline_locked_cash_base=_q28(base_locked_base),
            incremental_locked_cash_base=_q28(inc_locked_base),
            pro_forma_locked_cash_base=_q28(pro_locked_base),
            baseline_free_cash_base=_q28(base_free_base),
            pro_forma_free_cash_base=_q28(pro_free_base),
            baseline_margin_cand_ccy=(
                _q28(base_margin_cand) if base_margin_cand is not None else None
            ),
            pro_forma_margin_cand_ccy=(
                _q28(pro_margin_cand) if pro_margin_cand is not None else None
            ),
            incremental_margin_cand_ccy=_q28(inc_margin_cand),
            portfolio_margin_offset_cand_ccy=_q28(margin_offset_cand),
            csp_gross_collateral_cand_ccy=csp_gross,
            pro_forma_equity_base=pro_eq_base,
            margin_to_equity_ratio=margin_eq_ratio,
            free_cash_to_equity_ratio=free_cash_eq_ratio,
            cash_sufficient=cash_suff,
            sufficient_local_cash=suff_local,
            sufficient_base_cash=suff_base,
            margin_status=m_status,
        ),
        extra_warnings,
    )


def _extract_tail_method_impact(
    *,
    base_res: PortfolioRiskRunResult,
    pro_res: PortfolioRiskRunResult,
    candidate_asset_id: str,
) -> PortfolioTailRiskMethodImpact:
    b_sum = base_res.summary
    p_sum = pro_res.summary
    with calculation_decimal_context():
        inc_var = _q28(p_sum.portfolio_var_loss - b_sum.portfolio_var_loss)
        inc_es = _q28(p_sum.portfolio_es_loss - b_sum.portfolio_es_loss)

        b_comp_es: Decimal | None = None
        for c in b_sum.contributions:
            if (
                c.component_kind == PortfolioComponentKind.ASSET
                and c.component_id == candidate_asset_id
                and c.component_es is not None
            ):
                b_comp_es = c.component_es
                break
        p_comp_es: Decimal | None = None
        for c in p_sum.contributions:
            if (
                c.component_kind == PortfolioComponentKind.ASSET
                and c.component_id == candidate_asset_id
                and c.component_es is not None
            ):
                p_comp_es = c.component_es
                break

        asset_es_share: Decimal | None = None
        if p_comp_es is not None:
            if p_sum.portfolio_es_loss > _ZERO:
                asset_es_share = _q28(p_comp_es / p_sum.portfolio_es_loss)
            elif p_comp_es == _ZERO:
                asset_es_share = _ZERO

    warns = tuple(
        dict.fromkeys(w.message for w in (*b_sum.metadata.warnings, *p_sum.metadata.warnings))
    )
    return PortfolioTailRiskMethodImpact(
        methodology=p_sum.methodology,
        confidence_level=p_sum.confidence_level,
        horizon=p_sum.horizon,
        baseline_var_base=b_sum.portfolio_var_loss,
        pro_forma_var_base=p_sum.portfolio_var_loss,
        incremental_var_base=inc_var,
        baseline_es_base=b_sum.portfolio_es_loss,
        pro_forma_es_base=p_sum.portfolio_es_loss,
        incremental_es_base=inc_es,
        baseline_diversification_ratio=b_sum.diversification_ratio,
        pro_forma_diversification_ratio=p_sum.diversification_ratio,
        baseline_diversification_benefit_es=b_sum.diversification_benefit_es,
        pro_forma_diversification_benefit_es=p_sum.diversification_benefit_es,
        candidate_asset_baseline_component_es=b_comp_es,
        candidate_asset_pro_forma_component_es=p_comp_es,
        candidate_asset_es_share=asset_es_share,
        is_risk_reducing_on_es=(inc_es < _ZERO),
        warnings=warns,
    )


def _evaluate_tail_risk_methods(
    *,
    portfolio: Portfolio,
    pro_forma: Portfolio,
    base_snapshot: PortfolioMarketSnapshot,
    pro_snapshot: PortfolioMarketSnapshot,
    candidate_asset_id: str,
    aligned_returns: AlignedFactorReturns | None,
    covariance_spec: CovarianceMatrixSpec | None,
    historical_var_config: PortfolioHistoricalVarConfig | None,
    parametric_var_config: PortfolioParametricVarConfig | None,
    monte_carlo_config: PortfolioMonteCarloConfig | None,
    config: PortfolioOverlayConfig,
) -> tuple[dict[RiskMethodology, PortfolioTailRiskMethodImpact], RiskMethodology | None, list[str]]:
    impacts: dict[RiskMethodology, PortfolioTailRiskMethodImpact] = {}
    notes: list[str] = []

    if historical_var_config is not None:
        if aligned_returns is None:
            notes.append(
                "HISTORICAL_SIMULATION requested via historical_var_config "
                "but aligned_returns is None."
            )
        else:
            try:
                b_hist = calculate_portfolio_historical_var_es(
                    portfolio,
                    market_snapshot=base_snapshot,
                    aligned_returns=aligned_returns,
                    config=historical_var_config,
                )
                p_hist = calculate_portfolio_historical_var_es(
                    pro_forma,
                    market_snapshot=pro_snapshot,
                    aligned_returns=aligned_returns,
                    config=historical_var_config,
                )
            except _PORTFOLIO_ERRORS as exc:
                raise StrategyPortfolioError(f"Historical VaR/ES evaluation failed: {exc}") from exc
            impacts[RiskMethodology.HISTORICAL_SIMULATION] = _extract_tail_method_impact(
                base_res=b_hist,
                pro_res=p_hist,
                candidate_asset_id=candidate_asset_id,
            )

    if parametric_var_config is not None:
        if covariance_spec is None:
            notes.append(
                "DELTA_NORMAL requested via parametric_var_config but covariance_spec is None."
            )
        else:
            try:
                b_param = calculate_portfolio_parametric_delta_normal_var_es(
                    portfolio,
                    market_snapshot=base_snapshot,
                    covariance_spec=covariance_spec,
                    config=parametric_var_config,
                )
                p_param = calculate_portfolio_parametric_delta_normal_var_es(
                    pro_forma,
                    market_snapshot=pro_snapshot,
                    covariance_spec=covariance_spec,
                    config=parametric_var_config,
                )
            except _PORTFOLIO_ERRORS as exc:
                raise StrategyPortfolioError(
                    f"Parametric Delta-Normal VaR/ES evaluation failed: {exc}"
                ) from exc
            impacts[RiskMethodology.PARAMETRIC_DELTA_NORMAL] = _extract_tail_method_impact(
                base_res=b_param,
                pro_res=p_param,
                candidate_asset_id=candidate_asset_id,
            )

    if monte_carlo_config is not None:
        if covariance_spec is None:
            notes.append(
                "MONTE_CARLO requested via monte_carlo_config but covariance_spec is None."
            )
        else:
            try:
                b_mc = calculate_portfolio_monte_carlo_var_es(
                    portfolio,
                    market_snapshot=base_snapshot,
                    covariance_spec=covariance_spec,
                    config=monte_carlo_config,
                )
                p_mc = calculate_portfolio_monte_carlo_var_es(
                    pro_forma,
                    market_snapshot=pro_snapshot,
                    covariance_spec=covariance_spec,
                    config=monte_carlo_config,
                )
            except _PORTFOLIO_ERRORS as exc:
                raise StrategyPortfolioError(
                    f"Monte Carlo VaR/ES evaluation failed: {exc}"
                ) from exc
            impacts[RiskMethodology.MONTE_CARLO] = _extract_tail_method_impact(
                base_res=b_mc,
                pro_res=p_mc,
                candidate_asset_id=candidate_asset_id,
            )

    primary: RiskMethodology | None = None
    if impacts:
        if config.preferred_risk_methodology is not None:
            if config.preferred_risk_methodology in impacts:
                primary = config.preferred_risk_methodology
            else:
                notes.append(
                    f"Requested preferred_risk_methodology "
                    f"'{config.preferred_risk_methodology.value}' was not evaluated; "
                    "using fallback."
                )
        if primary is None:
            if config.use_conservative_max_tail_risk:
                primary = max(
                    impacts.keys(),
                    key=lambda m: (
                        impacts[m].pro_forma_es_base,
                        impacts[m].pro_forma_var_base,
                        m.value,
                    ),
                )
            else:
                for m in (
                    RiskMethodology.HISTORICAL_SIMULATION,
                    RiskMethodology.MONTE_CARLO,
                    RiskMethodology.PARAMETRIC_DELTA_NORMAL,
                ):
                    if m in impacts:
                        primary = m
                        break
    return impacts, primary, notes


def _collect_active_contract_ids(portfolio: Portfolio) -> set[str]:
    active_cids: set[str] = {
        p.position.contract.contract_id for p in portfolio.active_standalone_positions
    }
    for ps in portfolio.active_strategies:
        for mp in ps.member_positions:
            if mp.is_open:
                active_cids.add(mp.position.contract.contract_id)
    return active_cids


def _baseline_market_snapshot(
    portfolio: Portfolio,
    snapshot: PortfolioMarketSnapshot,
) -> PortfolioMarketSnapshot:
    """Scope baseline asset/settlement spot inputs to assets registered on `portfolio`."""
    base_asset_ids = {asset.asset_id for asset in portfolio.assets}
    filtered_assets = tuple(
        item for item in snapshot.asset_inputs if item.asset_id in base_asset_ids
    )
    filtered_settlement = tuple(
        item for item in snapshot.settlement_spot_prices if item.asset_id in base_asset_ids
    )
    if len(filtered_assets) == len(snapshot.asset_inputs) and len(filtered_settlement) == len(
        snapshot.settlement_spot_prices
    ):
        return snapshot
    return snapshot.model_copy(
        update={
            "asset_inputs": filtered_assets,
            "settlement_spot_prices": filtered_settlement,
        }
    )


def _evaluate_stress_impact(
    *,
    portfolio: Portfolio,
    pro_forma: Portfolio,
    base_snapshot: PortfolioMarketSnapshot,
    pro_snapshot: PortfolioMarketSnapshot,
    stress_scenarios: StressScenarioSet | Sequence[PortfolioStressScenario] | None,
    covariance_spec: CovarianceMatrixSpec | None,
    contract_tenor_buckets: Mapping[str, str] | None,
    pro_forma_equity_base: Decimal,
) -> PortfolioStressImpactSummary | None:
    if stress_scenarios is None:
        return None
    scen_list: Sequence[PortfolioStressScenario]
    if isinstance(stress_scenarios, StressScenarioSet):
        scen_list = stress_scenarios.scenarios
    else:
        scen_list = tuple(stress_scenarios)
    if not scen_list:
        return None

    try:
        pro_cmp: StressComparisonResult = evaluate_portfolio_stress_batch(
            pro_forma,
            market_snapshot=pro_snapshot,
            scenarios=stress_scenarios,
            covariance_spec=covariance_spec,
            contract_tenor_buckets=contract_tenor_buckets,
        )
    except _PORTFOLIO_ERRORS as exc:
        raise StrategyPortfolioError(
            f"Pro-forma portfolio stress evaluation failed: {exc}"
        ) from exc

    try:
        base_cmp: StressComparisonResult = evaluate_portfolio_stress_batch(
            portfolio,
            market_snapshot=base_snapshot,
            scenarios=stress_scenarios,
            covariance_spec=covariance_spec,
            contract_tenor_buckets=contract_tenor_buckets,
        )
    except (PortfolioValidationError, PortfolioConsistencyError, PortfolioOwnershipError) as exc:
        # Pro-forma evaluation already validated strictness; retry baseline only with
        # allow_unused_factors=True and without shocks referencing candidate-only contracts.
        base_active_cids = _collect_active_contract_ids(portfolio)
        relaxed = [
            sc.model_copy(
                update={
                    "factor_shocks": tuple(
                        sh
                        for sh in sc.factor_shocks
                        if sh.contract_id is None or sh.contract_id in base_active_cids
                    ),
                    "assumptions": sc.assumptions.model_copy(update={"allow_unused_factors": True}),
                }
            )
            for sc in scen_list
        ]
        try:
            base_cmp = evaluate_portfolio_stress_batch(
                portfolio,
                market_snapshot=base_snapshot,
                scenarios=relaxed,
                covariance_spec=covariance_spec,
                contract_tenor_buckets=contract_tenor_buckets,
            )
        except _PORTFOLIO_ERRORS as exc2:
            raise StrategyPortfolioError(
                f"Baseline stress evaluation failed ({exc}; relaxed retry failed: {exc2})."
            ) from exc2
    except (PortfolioResourceLimitError, RiskError, DomainValidationError) as exc:
        raise StrategyPortfolioError(f"Baseline stress evaluation failed: {exc}") from exc

    deltas: dict[str, Decimal] = {}
    with calculation_decimal_context():
        base_by_id = {
            e.scenario_id: max(_ZERO, e.total_stressed_pnl_base.copy_negate())
            for e in base_cmp.entries
        }
        pro_by_id = {
            e.scenario_id: max(_ZERO, e.total_stressed_pnl_base.copy_negate())
            for e in pro_cmp.entries
        }
        for sid in sorted(pro_by_id.keys()):
            deltas[sid] = _q28(pro_by_id[sid] - base_by_id.get(sid, _ZERO))
        base_worst_sid = max(sorted(base_by_id.keys()), key=lambda s: base_by_id[s])
        pro_worst_sid = max(sorted(pro_by_id.keys()), key=lambda s: pro_by_id[s])
        base_worst = base_by_id[base_worst_sid]
        pro_worst = pro_by_id[pro_worst_sid]
        inc_worst = _q28(pro_worst - base_worst)
        stress_eq_ratio = (
            _q28(pro_worst / pro_forma_equity_base) if pro_forma_equity_base > _ZERO else None
        )

    return PortfolioStressImpactSummary(
        scenario_count=len(deltas),
        baseline_worst_stress_loss_base=_q28(base_worst),
        pro_forma_worst_stress_loss_base=_q28(pro_worst),
        incremental_worst_stress_loss_base=inc_worst,
        baseline_worst_scenario_id=base_worst_sid,
        pro_forma_worst_scenario_id=pro_worst_sid,
        per_scenario_loss_deltas_base=deltas,
        stress_loss_to_equity_ratio=stress_eq_ratio,
    )


def _evaluate_upper_bound_limit(
    *,
    limit_name: str,
    category: str,
    limit_value: Decimal,
    baseline_value: Decimal,
    pro_forma_value: Decimal,
    warning_ratio: Decimal,
    rejection_code: RejectionReasonCode,
    block_on_unchanged_existing_breach: bool,
    block_on_breach: bool = True,
    hedging_exemption_applied: bool = False,
) -> PortfolioLimitCheckRecord:
    with calculation_decimal_context():
        inc_delta = _q28(pro_forma_value - baseline_value)
        util = _q28(pro_forma_value / limit_value) if limit_value > _ZERO else None
        base_breached = baseline_value > limit_value
        pro_breached = pro_forma_value > limit_value
        warn_hit = limit_value > _ZERO and pro_forma_value >= (warning_ratio * limit_value)

    exemption_used = hedging_exemption_applied and pro_breached
    if not base_breached and not pro_breached:
        transition = PortfolioBreachTransition.WITHIN_LIMIT
        status = PortfolioConstraintStatus.WARNING if warn_hit else PortfolioConstraintStatus.PASS
        blocks = False
    elif not base_breached and pro_breached:
        transition = PortfolioBreachTransition.NEW_BREACH
        if exemption_used:
            status = PortfolioConstraintStatus.WARNING
            blocks = False
        else:
            status = PortfolioConstraintStatus.BREACH
            blocks = block_on_breach
    elif base_breached and not pro_breached:
        transition = PortfolioBreachTransition.RESOLVED_EXISTING_BREACH
        status = PortfolioConstraintStatus.WARNING if warn_hit else PortfolioConstraintStatus.PASS
        blocks = False
    else:
        if pro_forma_value < baseline_value:
            transition = PortfolioBreachTransition.REDUCES_EXISTING_BREACH
            status = (
                PortfolioConstraintStatus.WARNING
                if exemption_used
                else PortfolioConstraintStatus.BREACH
            )
            blocks = False
        elif pro_forma_value > baseline_value:
            transition = PortfolioBreachTransition.WORSENS_EXISTING_BREACH
            if exemption_used:
                status = PortfolioConstraintStatus.WARNING
                blocks = False
            else:
                status = PortfolioConstraintStatus.BREACH
                blocks = block_on_breach
        else:
            transition = PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH
            if exemption_used:
                status = PortfolioConstraintStatus.WARNING
                blocks = False
            else:
                status = PortfolioConstraintStatus.BREACH
                blocks = block_on_breach and block_on_unchanged_existing_breach

    detail = (
        f"{limit_name}: baseline={baseline_value}, pro_forma={pro_forma_value}, "
        f"limit={limit_value}, transition={transition.value}"
    )
    if exemption_used:
        detail += " [single-asset hedging exemption applied]"

    return PortfolioLimitCheckRecord(
        limit_name=limit_name,
        category=category,
        status=status,
        transition=transition,
        limit_value=_q28(limit_value),
        baseline_value=_q28(baseline_value),
        pro_forma_value=_q28(pro_forma_value),
        incremental_delta=inc_delta,
        utilization_ratio=util,
        baseline_breached=base_breached,
        pro_forma_breached=pro_breached,
        blocks_candidate=blocks,
        hedging_exemption_applied=exemption_used,
        rejection_code=rejection_code if pro_breached else None,
        detail=detail,
    )


def _evaluate_lower_bound_limit(
    *,
    limit_name: str,
    category: str,
    limit_value: Decimal,
    baseline_value: Decimal,
    pro_forma_value: Decimal,
    rejection_code: RejectionReasonCode,
    block_on_unchanged_existing_breach: bool,
    detail_label: str,
) -> PortfolioLimitCheckRecord:
    with calculation_decimal_context():
        inc_delta = _q28(pro_forma_value - baseline_value)
        base_breached = baseline_value < limit_value
        pro_breached = pro_forma_value < limit_value

    if not base_breached and not pro_breached:
        transition = PortfolioBreachTransition.WITHIN_LIMIT
        status = PortfolioConstraintStatus.PASS
        blocks = False
    elif not base_breached and pro_breached:
        transition = PortfolioBreachTransition.NEW_BREACH
        status = PortfolioConstraintStatus.BREACH
        blocks = True
    elif base_breached and not pro_breached:
        transition = PortfolioBreachTransition.RESOLVED_EXISTING_BREACH
        status = PortfolioConstraintStatus.PASS
        blocks = False
    elif pro_forma_value > baseline_value:
        transition = PortfolioBreachTransition.REDUCES_EXISTING_BREACH
        status = PortfolioConstraintStatus.BREACH
        blocks = False
    elif pro_forma_value < baseline_value:
        transition = PortfolioBreachTransition.WORSENS_EXISTING_BREACH
        status = PortfolioConstraintStatus.BREACH
        blocks = True
    else:
        transition = PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH
        status = PortfolioConstraintStatus.BREACH
        blocks = block_on_unchanged_existing_breach

    return PortfolioLimitCheckRecord(
        limit_name=limit_name,
        category=category,
        status=status,
        transition=transition,
        limit_value=_q28(limit_value),
        baseline_value=_q28(baseline_value),
        pro_forma_value=_q28(pro_forma_value),
        incremental_delta=inc_delta,
        baseline_breached=base_breached,
        pro_forma_breached=pro_breached,
        blocks_candidate=blocks,
        rejection_code=rejection_code if pro_breached else None,
        detail=(
            f"{detail_label}: baseline={baseline_value}, pro_forma={pro_forma_value}, "
            f"min={limit_value}, transition={transition.value}"
        ),
    )


def _evaluate_equity_ratio_limit(
    *,
    limit_name: str,
    category: str,
    limit_value: Decimal,
    baseline_numerator: Decimal,
    baseline_equity: Decimal,
    pro_forma_numerator: Decimal,
    pro_forma_equity: Decimal,
    warning_ratio: Decimal,
    rejection_code: RejectionReasonCode,
    block_on_unchanged_existing_breach: bool,
    block_on_breach: bool = True,
) -> PortfolioLimitCheckRecord:
    """Evaluate `numerator / equity <= limit_value` cleanly even when `equity <= 0`."""
    with calculation_decimal_context():
        base_r = _q28(baseline_numerator / baseline_equity) if baseline_equity > _ZERO else None
        pro_r = _q28(pro_forma_numerator / pro_forma_equity) if pro_forma_equity > _ZERO else None

    if base_r is not None and pro_r is not None:
        return _evaluate_upper_bound_limit(
            limit_name=limit_name,
            category=category,
            limit_value=limit_value,
            baseline_value=base_r,
            pro_forma_value=pro_r,
            warning_ratio=warning_ratio,
            rejection_code=rejection_code,
            block_on_unchanged_existing_breach=block_on_unchanged_existing_breach,
            block_on_breach=block_on_breach,
        )

    base_b = (
        (base_r > limit_value)
        if base_r is not None
        else (baseline_numerator != _ZERO or baseline_equity <= _ZERO)
    )
    pro_b = (pro_r > limit_value) if pro_r is not None else True
    if not base_b and pro_b:
        trans = PortfolioBreachTransition.NEW_BREACH
        blocks = block_on_breach
    elif base_b and not pro_b:
        trans = PortfolioBreachTransition.RESOLVED_EXISTING_BREACH
        blocks = False
    elif not base_b and not pro_b:
        trans = PortfolioBreachTransition.WITHIN_LIMIT
        blocks = False
    elif pro_r is not None and base_r is not None and pro_r < base_r:
        trans = PortfolioBreachTransition.REDUCES_EXISTING_BREACH
        blocks = False
    elif pro_forma_numerator > baseline_numerator or pro_forma_equity < baseline_equity:
        trans = PortfolioBreachTransition.WORSENS_EXISTING_BREACH
        blocks = block_on_breach
    elif pro_forma_numerator < baseline_numerator and pro_forma_equity >= baseline_equity:
        trans = PortfolioBreachTransition.REDUCES_EXISTING_BREACH
        blocks = False
    else:
        trans = PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH
        blocks = block_on_breach and block_on_unchanged_existing_breach

    return PortfolioLimitCheckRecord(
        limit_name=limit_name,
        category=category,
        status=PortfolioConstraintStatus.BREACH if pro_b else PortfolioConstraintStatus.PASS,
        transition=trans,
        limit_value=_q28(limit_value),
        baseline_value=base_r,
        pro_forma_value=pro_r,
        incremental_delta=None,
        baseline_breached=base_b,
        pro_forma_breached=pro_b,
        blocks_candidate=blocks,
        rejection_code=rejection_code if pro_b else None,
        detail=(
            f"{limit_name}: non-positive equity prevented positive ratio adequacy check "
            f"(base_eq={baseline_equity}, pro_eq={pro_forma_equity}, transition={trans.value})."
        ),
    )


def _evaluate_all_limits(
    *,
    base_exp: PortfolioExposureSummary,
    pro_exp: PortfolioExposureSummary,
    capital_impact: PortfolioCapitalMarginImpact,
    tail_impacts: Mapping[RiskMethodology, PortfolioTailRiskMethodImpact],
    primary_method: RiskMethodology | None,
    stress_impact: PortfolioStressImpactSummary | None,
    missing_sector_assets: tuple[str, ...],
    config: PortfolioOverlayConfig,
) -> tuple[tuple[PortfolioLimitCheckRecord, ...], tuple[str, ...], tuple[str, ...]]:
    checks: list[PortfolioLimitCheckRecord] = []
    unavailable: list[str] = []
    unsupported: list[str] = []
    wr = config.warning_utilization_ratio
    unchanged_blk = config.block_on_unchanged_existing_breach

    primary_tail = tail_impacts.get(primary_method) if primary_method is not None else None
    if primary_tail is not None:
        is_risk_reducing = primary_tail.is_risk_reducing_on_es and (
            stress_impact is None or stress_impact.incremental_worst_stress_loss_base <= _ZERO
        )
    elif stress_impact is not None:
        is_risk_reducing = stress_impact.incremental_worst_stress_loss_base < _ZERO
    else:
        is_risk_reducing = (
            pro_exp.dollar_delta_base.copy_abs() < base_exp.dollar_delta_base.copy_abs()
            and pro_exp.vega_base.copy_abs() <= base_exp.vega_base.copy_abs()
        )
    single_asset_hedging_exempt = (
        config.exempt_single_asset_hhi_when_hedging
        and pro_exp.active_asset_count == 1
        and is_risk_reducing
    )

    if not config.allow_cross_currency_cash_pooling:
        checks.append(
            _evaluate_lower_bound_limit(
                limit_name="local_currency_free_cash_non_negative",
                category="CASH_MARGIN",
                limit_value=_ZERO,
                baseline_value=capital_impact.baseline_free_cash_cand_ccy,
                pro_forma_value=capital_impact.pro_forma_free_cash_cand_ccy,
                rejection_code=RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL,
                block_on_unchanged_existing_breach=unchanged_blk,
                detail_label=f"Local cash ({capital_impact.candidate_currency})",
            )
        )

    checks.append(
        _evaluate_lower_bound_limit(
            limit_name="min_free_cash_base",
            category="CASH_MARGIN",
            limit_value=config.min_free_cash_base,
            baseline_value=capital_impact.baseline_free_cash_base,
            pro_forma_value=capital_impact.pro_forma_free_cash_base,
            rejection_code=RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL,
            block_on_unchanged_existing_breach=unchanged_blk,
            detail_label=f"Base free cash ({capital_impact.base_currency})",
        )
    )

    if config.min_free_cash_ratio_to_equity is not None:
        with calculation_decimal_context():
            base_r = (
                _q28(capital_impact.baseline_free_cash_base / base_exp.portfolio_equity_base)
                if base_exp.portfolio_equity_base > _ZERO
                else None
            )
            pro_r = capital_impact.free_cash_to_equity_ratio
            if base_r is not None and pro_r is not None:
                checks.append(
                    _evaluate_lower_bound_limit(
                        limit_name="min_free_cash_ratio_to_equity",
                        category="CASH_MARGIN",
                        limit_value=config.min_free_cash_ratio_to_equity,
                        baseline_value=base_r,
                        pro_forma_value=pro_r,
                        rejection_code=RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL,
                        block_on_unchanged_existing_breach=unchanged_blk,
                        detail_label="Free cash/equity ratio",
                    )
                )
            else:
                base_b = (
                    base_r < config.min_free_cash_ratio_to_equity if base_r is not None else True
                )
                pro_b = pro_r < config.min_free_cash_ratio_to_equity if pro_r is not None else True
                if not base_b and pro_b:
                    r_trans = PortfolioBreachTransition.NEW_BREACH
                    r_blocks = True
                elif base_b and not pro_b:
                    r_trans = PortfolioBreachTransition.RESOLVED_EXISTING_BREACH
                    r_blocks = False
                elif (
                    base_exp.portfolio_equity_base > _ZERO
                    and pro_exp.portfolio_equity_base <= _ZERO
                ):
                    r_trans = PortfolioBreachTransition.WORSENS_EXISTING_BREACH
                    r_blocks = True
                elif (
                    capital_impact.pro_forma_free_cash_base > capital_impact.baseline_free_cash_base
                    and pro_exp.portfolio_equity_base >= base_exp.portfolio_equity_base
                ):
                    r_trans = PortfolioBreachTransition.REDUCES_EXISTING_BREACH
                    r_blocks = False
                elif (
                    capital_impact.pro_forma_free_cash_base < capital_impact.baseline_free_cash_base
                    or pro_exp.portfolio_equity_base < base_exp.portfolio_equity_base
                ):
                    r_trans = PortfolioBreachTransition.WORSENS_EXISTING_BREACH
                    r_blocks = True
                else:
                    r_trans = PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH
                    r_blocks = unchanged_blk
                checks.append(
                    PortfolioLimitCheckRecord(
                        limit_name="min_free_cash_ratio_to_equity",
                        category="CASH_MARGIN",
                        status=(
                            PortfolioConstraintStatus.BREACH
                            if pro_b
                            else PortfolioConstraintStatus.PASS
                        ),
                        transition=r_trans,
                        limit_value=config.min_free_cash_ratio_to_equity,
                        baseline_value=base_r,
                        pro_forma_value=pro_r,
                        incremental_delta=(
                            _q28(pro_r - base_r)
                            if (base_r is not None and pro_r is not None)
                            else None
                        ),
                        baseline_breached=base_b,
                        pro_forma_breached=pro_b,
                        blocks_candidate=r_blocks,
                        rejection_code=(
                            RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL if pro_b else None
                        ),
                        detail=(
                            f"Free cash/equity ratio unavailable on non-positive equity "
                            f"(base_eq={base_exp.portfolio_equity_base}, "
                            f"pro_eq={pro_exp.portfolio_equity_base})"
                        ),
                    )
                )

    if config.max_margin_to_equity_ratio is not None:
        checks.append(
            _evaluate_equity_ratio_limit(
                limit_name="max_margin_to_equity_ratio",
                category="CASH_MARGIN",
                limit_value=config.max_margin_to_equity_ratio,
                baseline_numerator=capital_impact.baseline_locked_cash_base,
                baseline_equity=base_exp.portfolio_equity_base,
                pro_forma_numerator=capital_impact.pro_forma_locked_cash_base,
                pro_forma_equity=pro_exp.portfolio_equity_base,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL,
                block_on_unchanged_existing_breach=unchanged_blk,
            )
        )

    if config.max_incremental_margin_to_equity_ratio is not None:
        inc_num = max(_ZERO, capital_impact.incremental_locked_cash_base)
        checks.append(
            _evaluate_equity_ratio_limit(
                limit_name="max_incremental_margin_to_equity_ratio",
                category="CASH_MARGIN",
                limit_value=config.max_incremental_margin_to_equity_ratio,
                baseline_numerator=_ZERO,
                baseline_equity=base_exp.portfolio_equity_base
                if base_exp.portfolio_equity_base > _ZERO
                else _ONE,
                pro_forma_numerator=inc_num,
                pro_forma_equity=pro_exp.portfolio_equity_base,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL,
                block_on_unchanged_existing_breach=unchanged_blk,
            )
        )

    if config.max_single_underlying_notional_share is not None:
        checks.append(
            _evaluate_upper_bound_limit(
                limit_name="max_single_underlying_notional_share",
                category="CONCENTRATION",
                limit_value=config.max_single_underlying_notional_share,
                baseline_value=base_exp.max_single_underlying_notional_share,
                pro_forma_value=pro_exp.max_single_underlying_notional_share,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
                block_on_breach=config.block_on_concentration_breach,
                hedging_exemption_applied=single_asset_hedging_exempt,
            )
        )

    if config.max_portfolio_hhi_concentration is not None:
        checks.append(
            _evaluate_upper_bound_limit(
                limit_name="max_portfolio_hhi_concentration",
                category="CONCENTRATION",
                limit_value=config.max_portfolio_hhi_concentration,
                baseline_value=base_exp.hhi_notional_concentration,
                pro_forma_value=pro_exp.hhi_notional_concentration,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
                block_on_breach=config.block_on_concentration_breach,
                hedging_exemption_applied=single_asset_hedging_exempt,
            )
        )

    if config.max_expiry_bucket_notional_share is not None:
        base_exp_max = max(base_exp.expiry_bucket_shares.values(), default=_ZERO)
        pro_exp_max = max(pro_exp.expiry_bucket_shares.values(), default=_ZERO)
        checks.append(
            _evaluate_upper_bound_limit(
                limit_name="max_expiry_bucket_notional_share",
                category="CONCENTRATION",
                limit_value=config.max_expiry_bucket_notional_share,
                baseline_value=base_exp_max,
                pro_forma_value=pro_exp_max,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
                block_on_breach=config.block_on_concentration_breach,
            )
        )

    if config.max_currency_exposure_share is not None:
        base_fx_max = max(base_exp.foreign_currency_exposure_shares.values(), default=_ZERO)
        pro_fx_max = max(pro_exp.foreign_currency_exposure_shares.values(), default=_ZERO)
        checks.append(
            _evaluate_upper_bound_limit(
                limit_name="max_currency_exposure_share",
                category="CONCENTRATION",
                limit_value=config.max_currency_exposure_share,
                baseline_value=base_fx_max,
                pro_forma_value=pro_fx_max,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
                block_on_breach=config.block_on_concentration_breach,
            )
        )

    if config.max_gross_notional_to_equity_ratio is not None:
        checks.append(
            _evaluate_equity_ratio_limit(
                limit_name="max_gross_notional_to_equity_ratio",
                category="CONCENTRATION",
                limit_value=config.max_gross_notional_to_equity_ratio,
                baseline_numerator=base_exp.total_gross_notional_base,
                baseline_equity=base_exp.portfolio_equity_base,
                pro_forma_numerator=pro_exp.total_gross_notional_base,
                pro_forma_equity=pro_exp.portfolio_equity_base,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
                block_on_breach=config.block_on_concentration_breach,
            )
        )

    if config.max_sector_notional_share is not None:
        if pro_exp.sector_notional_shares is not None and not missing_sector_assets:
            base_sec_max = (
                max(base_exp.sector_notional_shares.values(), default=_ZERO)
                if base_exp.sector_notional_shares is not None
                else _ZERO
            )
            pro_sec_max = max(pro_exp.sector_notional_shares.values(), default=_ZERO)
            checks.append(
                _evaluate_upper_bound_limit(
                    limit_name="max_sector_notional_share",
                    category="CONCENTRATION",
                    limit_value=config.max_sector_notional_share,
                    baseline_value=base_sec_max,
                    pro_forma_value=pro_sec_max,
                    warning_ratio=wr,
                    rejection_code=RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH,
                    block_on_unchanged_existing_breach=unchanged_blk,
                    block_on_breach=config.block_on_concentration_breach,
                )
            )
        else:
            unavailable.append("max_sector_notional_share")
            checks.append(
                PortfolioLimitCheckRecord(
                    limit_name="max_sector_notional_share",
                    category="CONCENTRATION",
                    status=PortfolioConstraintStatus.UNAVAILABLE,
                    transition=PortfolioBreachTransition.NOT_APPLICABLE,
                    limit_value=config.max_sector_notional_share,
                    detail=(
                        "Sector taxonomy unavailable in UnderlyingAsset/asset_sectors for active "
                        f"assets {missing_sector_assets}; sector concentration not evaluated."
                    ),
                )
            )
    else:
        unsupported.append("sector_concentration_taxonomy_unconfigured")

    if config.max_single_underlying_es_share is not None:
        if primary_tail is not None and primary_tail.candidate_asset_es_share is not None:
            with calculation_decimal_context():
                b_es_sh = _ZERO
                if (
                    primary_tail.candidate_asset_baseline_component_es is not None
                    and primary_tail.baseline_es_base > _ZERO
                ):
                    b_es_sh = _q28(
                        max(_ZERO, primary_tail.candidate_asset_baseline_component_es)
                        / primary_tail.baseline_es_base
                    )
                p_es_sh = max(_ZERO, primary_tail.candidate_asset_es_share)
            checks.append(
                _evaluate_upper_bound_limit(
                    limit_name="max_single_underlying_es_share",
                    category="CONCENTRATION",
                    limit_value=config.max_single_underlying_es_share,
                    baseline_value=b_es_sh,
                    pro_forma_value=p_es_sh,
                    warning_ratio=wr,
                    rejection_code=RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH,
                    block_on_unchanged_existing_breach=unchanged_blk,
                    block_on_breach=config.block_on_concentration_breach,
                    hedging_exemption_applied=single_asset_hedging_exempt,
                )
            )
        else:
            unavailable.append("max_single_underlying_es_share")
            checks.append(
                PortfolioLimitCheckRecord(
                    limit_name="max_single_underlying_es_share",
                    category="CONCENTRATION",
                    status=PortfolioConstraintStatus.UNAVAILABLE,
                    transition=PortfolioBreachTransition.NOT_APPLICABLE,
                    limit_value=config.max_single_underlying_es_share,
                    blocks_candidate=config.require_tail_risk_when_limits_configured,
                    rejection_code=(
                        RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH
                        if config.require_tail_risk_when_limits_configured
                        else None
                    ),
                    detail=(
                        "Candidate underlying ES attribution share unavailable "
                        "without active VaR/ES run."
                    ),
                )
            )

    greek_abs_caps = (
        (
            "max_abs_dollar_delta_base",
            config.max_abs_dollar_delta_base,
            base_exp.dollar_delta_base.copy_abs(),
            pro_exp.dollar_delta_base.copy_abs(),
        ),
        (
            "max_abs_vega_base",
            config.max_abs_vega_base,
            base_exp.vega_base.copy_abs(),
            pro_exp.vega_base.copy_abs(),
        ),
        (
            "max_abs_theta_base",
            config.max_abs_theta_base,
            base_exp.theta_base.copy_abs(),
            pro_exp.theta_base.copy_abs(),
        ),
        (
            "max_abs_rho_base",
            config.max_abs_rho_base,
            base_exp.rho_base.copy_abs(),
            pro_exp.rho_base.copy_abs(),
        ),
    )
    for lname, lcap, bval, pval in greek_abs_caps:
        if lcap is not None:
            checks.append(
                _evaluate_upper_bound_limit(
                    limit_name=lname,
                    category="GREEK",
                    limit_value=lcap,
                    baseline_value=_q28(bval),
                    pro_forma_value=_q28(pval),
                    warning_ratio=wr,
                    rejection_code=RejectionReasonCode.PORTFOLIO_GREEK_BREACH,
                    block_on_unchanged_existing_breach=unchanged_blk,
                )
            )

    if config.max_positive_net_delta_base is not None:
        checks.append(
            _evaluate_upper_bound_limit(
                limit_name="max_positive_net_delta_base",
                category="GREEK",
                limit_value=config.max_positive_net_delta_base,
                baseline_value=max(_ZERO, base_exp.dollar_delta_base),
                pro_forma_value=max(_ZERO, pro_exp.dollar_delta_base),
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_GREEK_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
            )
        )

    if config.max_negative_net_delta_base is not None:
        checks.append(
            _evaluate_upper_bound_limit(
                limit_name="max_negative_net_delta_base",
                category="GREEK",
                limit_value=config.max_negative_net_delta_base,
                baseline_value=max(_ZERO, base_exp.dollar_delta_base.copy_negate()),
                pro_forma_value=max(_ZERO, pro_exp.dollar_delta_base.copy_negate()),
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_GREEK_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
            )
        )

    if config.max_abs_dollar_delta_to_equity_ratio is not None:
        checks.append(
            _evaluate_equity_ratio_limit(
                limit_name="max_abs_dollar_delta_to_equity_ratio",
                category="GREEK",
                limit_value=config.max_abs_dollar_delta_to_equity_ratio,
                baseline_numerator=base_exp.dollar_delta_base.copy_abs(),
                baseline_equity=base_exp.portfolio_equity_base,
                pro_forma_numerator=pro_exp.dollar_delta_base.copy_abs(),
                pro_forma_equity=pro_exp.portfolio_equity_base,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_GREEK_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
            )
        )

    if config.max_abs_vega_to_equity_ratio is not None:
        checks.append(
            _evaluate_equity_ratio_limit(
                limit_name="max_abs_vega_to_equity_ratio",
                category="GREEK",
                limit_value=config.max_abs_vega_to_equity_ratio,
                baseline_numerator=base_exp.vega_base.copy_abs(),
                baseline_equity=base_exp.portfolio_equity_base,
                pro_forma_numerator=pro_exp.vega_base.copy_abs(),
                pro_forma_equity=pro_exp.portfolio_equity_base,
                warning_ratio=wr,
                rejection_code=RejectionReasonCode.PORTFOLIO_GREEK_BREACH,
                block_on_unchanged_existing_breach=unchanged_blk,
            )
        )

    tail_abs_specs = (
        ("max_portfolio_var_base", config.max_portfolio_var_base),
        ("max_portfolio_es_base", config.max_portfolio_es_base),
        ("max_incremental_var_base", config.max_incremental_var_base),
        ("max_incremental_es_base", config.max_incremental_es_base),
    )
    if primary_tail is not None:
        tail_vals = {
            "max_portfolio_var_base": (
                primary_tail.baseline_var_base,
                primary_tail.pro_forma_var_base,
            ),
            "max_portfolio_es_base": (
                primary_tail.baseline_es_base,
                primary_tail.pro_forma_es_base,
            ),
            "max_incremental_var_base": (_ZERO, max(_ZERO, primary_tail.incremental_var_base)),
            "max_incremental_es_base": (_ZERO, max(_ZERO, primary_tail.incremental_es_base)),
        }
        for lname, lcap in tail_abs_specs:
            if lcap is not None:
                bv, pv = tail_vals[lname]
                checks.append(
                    _evaluate_upper_bound_limit(
                        limit_name=lname,
                        category="TAIL_RISK",
                        limit_value=lcap,
                        baseline_value=bv,
                        pro_forma_value=pv,
                        warning_ratio=wr,
                        rejection_code=RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH,
                        block_on_unchanged_existing_breach=unchanged_blk,
                    )
                )
        if config.max_var_to_equity_ratio is not None:
            checks.append(
                _evaluate_equity_ratio_limit(
                    limit_name="max_var_to_equity_ratio",
                    category="TAIL_RISK",
                    limit_value=config.max_var_to_equity_ratio,
                    baseline_numerator=primary_tail.baseline_var_base,
                    baseline_equity=base_exp.portfolio_equity_base,
                    pro_forma_numerator=primary_tail.pro_forma_var_base,
                    pro_forma_equity=pro_exp.portfolio_equity_base,
                    warning_ratio=wr,
                    rejection_code=RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH,
                    block_on_unchanged_existing_breach=unchanged_blk,
                )
            )
        if config.max_es_to_equity_ratio is not None:
            checks.append(
                _evaluate_equity_ratio_limit(
                    limit_name="max_es_to_equity_ratio",
                    category="TAIL_RISK",
                    limit_value=config.max_es_to_equity_ratio,
                    baseline_numerator=primary_tail.baseline_es_base,
                    baseline_equity=base_exp.portfolio_equity_base,
                    pro_forma_numerator=primary_tail.pro_forma_es_base,
                    pro_forma_equity=pro_exp.portfolio_equity_base,
                    warning_ratio=wr,
                    rejection_code=RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH,
                    block_on_unchanged_existing_breach=unchanged_blk,
                )
            )
    else:
        for lname, lcap in (
            *tail_abs_specs,
            ("max_var_to_equity_ratio", config.max_var_to_equity_ratio),
            ("max_es_to_equity_ratio", config.max_es_to_equity_ratio),
        ):
            if lcap is not None:
                unavailable.append(lname)
                checks.append(
                    PortfolioLimitCheckRecord(
                        limit_name=lname,
                        category="TAIL_RISK",
                        status=PortfolioConstraintStatus.UNAVAILABLE,
                        transition=PortfolioBreachTransition.NOT_APPLICABLE,
                        limit_value=lcap,
                        blocks_candidate=config.require_tail_risk_when_limits_configured,
                        rejection_code=(
                            RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH
                            if config.require_tail_risk_when_limits_configured
                            else None
                        ),
                        detail=f"{lname} unavailable without VaR/ES market inputs.",
                    )
                )

    stress_abs_specs = (
        ("max_portfolio_stress_loss_base", config.max_portfolio_stress_loss_base),
        ("max_incremental_stress_loss_base", config.max_incremental_stress_loss_base),
    )
    if stress_impact is not None:
        st_vals = {
            "max_portfolio_stress_loss_base": (
                stress_impact.baseline_worst_stress_loss_base,
                stress_impact.pro_forma_worst_stress_loss_base,
            ),
            "max_incremental_stress_loss_base": (
                _ZERO,
                max(_ZERO, stress_impact.incremental_worst_stress_loss_base),
            ),
        }
        for lname, lcap in stress_abs_specs:
            if lcap is not None:
                bv, pv = st_vals[lname]
                checks.append(
                    _evaluate_upper_bound_limit(
                        limit_name=lname,
                        category="STRESS",
                        limit_value=lcap,
                        baseline_value=bv,
                        pro_forma_value=pv,
                        warning_ratio=wr,
                        rejection_code=RejectionReasonCode.PORTFOLIO_STRESS_BREACH,
                        block_on_unchanged_existing_breach=unchanged_blk,
                    )
                )
        if config.max_stress_loss_to_equity_ratio is not None:
            checks.append(
                _evaluate_equity_ratio_limit(
                    limit_name="max_stress_loss_to_equity_ratio",
                    category="STRESS",
                    limit_value=config.max_stress_loss_to_equity_ratio,
                    baseline_numerator=stress_impact.baseline_worst_stress_loss_base,
                    baseline_equity=base_exp.portfolio_equity_base,
                    pro_forma_numerator=stress_impact.pro_forma_worst_stress_loss_base,
                    pro_forma_equity=pro_exp.portfolio_equity_base,
                    warning_ratio=wr,
                    rejection_code=RejectionReasonCode.PORTFOLIO_STRESS_BREACH,
                    block_on_unchanged_existing_breach=unchanged_blk,
                )
            )
    else:
        for lname, lcap in (
            *stress_abs_specs,
            ("max_stress_loss_to_equity_ratio", config.max_stress_loss_to_equity_ratio),
        ):
            if lcap is not None:
                unavailable.append(lname)
                checks.append(
                    PortfolioLimitCheckRecord(
                        limit_name=lname,
                        category="STRESS",
                        status=PortfolioConstraintStatus.UNAVAILABLE,
                        transition=PortfolioBreachTransition.NOT_APPLICABLE,
                        limit_value=lcap,
                        blocks_candidate=config.require_tail_risk_when_limits_configured,
                        rejection_code=(
                            RejectionReasonCode.PORTFOLIO_STRESS_BREACH
                            if config.require_tail_risk_when_limits_configured
                            else None
                        ),
                        detail=f"{lname} unavailable without PortfolioStressScenario inputs.",
                    )
                )

    return tuple(checks), tuple(dict.fromkeys(unavailable)), tuple(dict.fromkeys(unsupported))


def _resolve_compatibility_status(
    *,
    limit_checks: Sequence[PortfolioLimitCheckRecord],
    base_exp: PortfolioExposureSummary,
    pro_exp: PortfolioExposureSummary,
    primary_tail: PortfolioTailRiskMethodImpact | None,
    stress_impact: PortfolioStressImpactSummary | None,
) -> tuple[
    PortfolioCompatibilityStatus,
    PortfolioConstraintStatus,
    bool,
    tuple[RejectionReasonCode, ...],
]:
    blocking = [c for c in limit_checks if c.blocks_candidate]
    rejs = tuple(dict.fromkeys(c.rejection_code for c in blocking if c.rejection_code is not None))
    is_blocking = bool(blocking)

    if any(c.status == PortfolioConstraintStatus.BREACH for c in limit_checks):
        overall = PortfolioConstraintStatus.BREACH
    elif any(c.status == PortfolioConstraintStatus.WARNING for c in limit_checks):
        overall = PortfolioConstraintStatus.WARNING
    elif any(c.status == PortfolioConstraintStatus.UNAVAILABLE for c in limit_checks):
        overall = PortfolioConstraintStatus.UNAVAILABLE
    else:
        overall = PortfolioConstraintStatus.PASS

    for cat, compat in (
        ("CASH_MARGIN", PortfolioCompatibilityStatus.BLOCKED_CASH_SHORTFALL),
        ("TAIL_RISK", PortfolioCompatibilityStatus.BLOCKED_VAR_ES_LIMIT),
        ("STRESS", PortfolioCompatibilityStatus.BLOCKED_STRESS_LOSS),
        ("GREEK", PortfolioCompatibilityStatus.BLOCKED_GREEK_LIMIT),
        ("CONCENTRATION", PortfolioCompatibilityStatus.BLOCKED_CONCENTRATION_LIMIT),
    ):
        if any(c.category == cat and c.blocks_candidate for c in limit_checks):
            return compat, overall, is_blocking, rejs

    if any(
        c.category == "CONCENTRATION"
        and c.status in (PortfolioConstraintStatus.BREACH, PortfolioConstraintStatus.WARNING)
        for c in limit_checks
    ):
        return PortfolioCompatibilityStatus.CONCENTRATION_WARNING, overall, is_blocking, rejs

    worsens_tail = primary_tail is not None and primary_tail.incremental_es_base > _ZERO
    worsens_stress = (
        stress_impact is not None and stress_impact.incremental_worst_stress_loss_base > _ZERO
    )
    improves_es = primary_tail is not None and (
        primary_tail.incremental_es_base < _ZERO
        or (
            primary_tail.pro_forma_diversification_benefit_es is not None
            and primary_tail.baseline_diversification_benefit_es is not None
            and primary_tail.pro_forma_diversification_benefit_es
            > primary_tail.baseline_diversification_benefit_es
        )
    )
    reduces_hhi = pro_exp.hhi_notional_concentration < base_exp.hhi_notional_concentration
    reduces_delta = (
        pro_exp.dollar_delta_base.copy_abs() < base_exp.dollar_delta_base.copy_abs()
        and not worsens_tail
        and not worsens_stress
    )
    reduces_stress = (
        stress_impact is not None and stress_impact.incremental_worst_stress_loss_base < _ZERO
    )

    is_diversifying = (
        improves_es
        or reduces_stress
        or reduces_delta
        or (reduces_hhi and not worsens_tail and not worsens_stress)
    )
    compat = (
        PortfolioCompatibilityStatus.DIVERSIFYING_ACCEPTABLE
        if is_diversifying
        else PortfolioCompatibilityStatus.NEUTRAL_WITHIN_LIMITS
    )
    return compat, overall, is_blocking, rejs


def assess_portfolio_compatibility(
    candidate: StrategyCandidateSpec,
    evaluation: StrategyEvaluationMetrics,
    portfolio: Portfolio | None = None,
    portfolio_market_snapshot: PortfolioMarketSnapshot | None = None,
    overlay_config: PortfolioOverlayConfig | None = None,
    *,
    aligned_returns: AlignedFactorReturns | None = None,
    covariance_spec: CovarianceMatrixSpec | None = None,
    historical_var_config: PortfolioHistoricalVarConfig | None = None,
    parametric_var_config: PortfolioParametricVarConfig | None = None,
    monte_carlo_config: PortfolioMonteCarloConfig | None = None,
    stress_scenarios: StressScenarioSet | Sequence[PortfolioStressScenario] | None = None,
    margin_schedule: MarginScheduleConfig | VersionedMarginScheduleRegistry | None = None,
    contract_tenor_buckets: Mapping[str, str] | None = None,
    market_context: MarketContextSnapshot | None = None,
    candidate_asset: UnderlyingAsset | None = None,
    operating_mode: OperatingMode | None = None,
) -> PortfolioImpactAssessment:
    """Assess incremental portfolio risk, concentration, stress, and cash compatibility."""
    cfg = PortfolioOverlayConfig() if overlay_config is None else overlay_config
    if not isinstance(cfg, PortfolioOverlayConfig):
        raise StrategyValidationError("overlay_config must be a PortfolioOverlayConfig instance.")

    origins, is_synth = _validate_candidate_and_evaluation(
        candidate=candidate,
        evaluation=evaluation,
        operating_mode=operating_mode,
    )
    cfg_chk = compute_strategy_sha256(cfg.model_dump(mode="json"))

    if portfolio is None:
        if cfg.require_portfolio_assessment:
            raise StrategyPortfolioError(
                "overlay_config.require_portfolio_assessment=True but portfolio is None."
            )
        aid = (
            "povl_"
            + compute_strategy_sha256(
                {
                    "cid": candidate.candidate_id,
                    "ctx": evaluation.market_context_checksum_sha256,
                    "cfg": cfg_chk,
                    "portfolio": None,
                }
            )[:16]
        )
        a_chk = compute_strategy_sha256(
            {
                "aid": aid,
                "status": PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO.value,
                "cfg": cfg_chk,
            }
        )
        return PortfolioImpactAssessment(
            assessment_id=aid,
            candidate_id=candidate.candidate_id,
            family=candidate.family,
            portfolio_id=None,
            as_of_utc=evaluation.as_of_utc,
            portfolio_valuation_timestamp=None,
            market_context_id=evaluation.market_context_id,
            market_context_checksum_sha256=evaluation.market_context_checksum_sha256,
            overlay_config_checksum_sha256=cfg_chk,
            assessment_checksum_sha256=a_chk,
            portfolio_assessed=False,
            compatibility_status=PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO,
            overall_limit_status=PortfolioConstraintStatus.NOT_APPLICABLE,
            is_blocking=False,
            rejection_reasons=(),
            data_origins=origins,
            is_synthetic=is_synth,
            assumptions_notes=(
                "No baseline Portfolio supplied; returning explicit NOT_ASSESSED_NO_PORTFOLIO.",
            ),
        )

    if not isinstance(portfolio, Portfolio):
        raise StrategyValidationError("portfolio must be a Portfolio instance.")
    if portfolio_market_snapshot is None:
        raise StrategyPortfolioError(
            "portfolio_market_snapshot is required whenever portfolio is supplied."
        )
    if not isinstance(portfolio_market_snapshot, PortfolioMarketSnapshot):
        raise StrategyValidationError(
            "portfolio_market_snapshot must be a PortfolioMarketSnapshot instance."
        )
    val_ts = portfolio_market_snapshot.valuation_timestamp
    if val_ts < portfolio.as_of:
        raise StrategyContextError(
            f"portfolio_market_snapshot.valuation_timestamp ({val_ts.isoformat()}) precedes "
            f"portfolio.as_of ({portfolio.as_of.isoformat()})."
        )
    if val_ts < evaluation.as_of_utc or val_ts < candidate.strategy.created_at:
        raise StrategyContextError(
            f"portfolio_market_snapshot.valuation_timestamp ({val_ts.isoformat()}) precedes "
            f"candidate timestamps (as_of={evaluation.as_of_utc.isoformat()})."
        )
    if portfolio_market_snapshot.allow_stale_inputs and not cfg.allow_stale_portfolio_inputs:
        raise StrategyPortfolioError(
            "portfolio_market_snapshot allows stale inputs while "
            "overlay_config forbids stale inputs."
        )

    pro_assets = _resolve_candidate_asset(
        portfolio=portfolio,
        candidate=candidate,
        market_context=market_context,
        candidate_asset=candidate_asset,
    )
    pro_forma, _ = _build_pro_forma_portfolio(
        portfolio=portfolio,
        candidate=candidate,
        pro_assets=pro_assets,
        valuation_ts=val_ts,
    )

    base_snapshot = _baseline_market_snapshot(portfolio, portfolio_market_snapshot)
    try:
        base_val = value_portfolio(portfolio, base_snapshot)
        pro_val = value_portfolio(pro_forma, portfolio_market_snapshot)
    except _PORTFOLIO_ERRORS as exc:
        raise StrategyPortfolioError(f"Portfolio valuation failed: {exc}") from exc

    if not cfg.allow_stale_portfolio_inputs and (
        RiskEstimationFlag.STALE_INPUT_ALLOWED in base_val.valuation.estimation_flags
        or RiskEstimationFlag.STALE_INPUT_ALLOWED in pro_val.valuation.estimation_flags
    ):
        raise StrategyPortfolioError(
            "Stale market quote flagged during portfolio valuation while "
            "allow_stale_portfolio_inputs=False."
        )

    base_exp, base_missing_sec = _summarize_exposure(
        portfolio=portfolio, val_res=base_val, config=cfg
    )
    pro_exp, pro_missing_sec = _summarize_exposure(portfolio=pro_forma, val_res=pro_val, config=cfg)
    missing_sectors = tuple(sorted(set(base_missing_sec) | set(pro_missing_sec)))

    cand_aid = candidate.strategy.underlying_asset_id
    with calculation_decimal_context():
        d_mv = _q28(pro_exp.option_market_value_base - base_exp.option_market_value_base)
        d_cash = _q28(pro_exp.cash_balance_base - base_exp.cash_balance_base)
        d_eq = _q28(pro_exp.portfolio_equity_base - base_exp.portfolio_equity_base)
        d_gn = _q28(pro_exp.total_gross_notional_base - base_exp.total_gross_notional_base)
        d_dd = _q28(pro_exp.dollar_delta_base - base_exp.dollar_delta_base)
        d_vg = _q28(pro_exp.vega_base - base_exp.vega_base)
        d_th = _q28(pro_exp.theta_base - base_exp.theta_base)
        d_rh = _q28(pro_exp.rho_base - base_exp.rho_base)
        d_hhi = _q28(pro_exp.hhi_notional_concentration - base_exp.hhi_notional_concentration)
        d_max_sh = _q28(
            pro_exp.max_single_underlying_notional_share
            - base_exp.max_single_underlying_notional_share
        )
        inc_mtm = _q28(d_mv + d_cash)

    exp_delta = IncrementalExposureDelta(
        delta_option_market_value_base=d_mv,
        delta_cash_balance_base=d_cash,
        delta_equity_base=d_eq,
        delta_gross_notional_base=d_gn,
        delta_dollar_delta_base=d_dd,
        delta_vega_base=d_vg,
        delta_theta_base=d_th,
        delta_rho_base=d_rh,
        delta_hhi_notional=d_hhi,
        delta_max_single_underlying_share=d_max_sh,
        candidate_inception_mtm_pnl_base=inc_mtm,
        candidate_asset_before_notional_share=base_exp.asset_notional_shares.get(cand_aid, _ZERO),
        candidate_asset_after_notional_share=pro_exp.asset_notional_shares.get(cand_aid, _ZERO),
    )

    cap_impact, margin_warnings = _compute_capital_and_margin_impact(
        portfolio=portfolio,
        pro_forma=pro_forma,
        base_val=base_val,
        pro_val=pro_val,
        candidate=candidate,
        margin_schedule=margin_schedule,
        config=cfg,
    )

    tail_impacts, primary_meth, tail_notes = _evaluate_tail_risk_methods(
        portfolio=portfolio,
        pro_forma=pro_forma,
        base_snapshot=base_snapshot,
        pro_snapshot=portfolio_market_snapshot,
        candidate_asset_id=cand_aid,
        aligned_returns=aligned_returns,
        covariance_spec=covariance_spec,
        historical_var_config=historical_var_config,
        parametric_var_config=parametric_var_config,
        monte_carlo_config=monte_carlo_config,
        config=cfg,
    )

    stress_impact = _evaluate_stress_impact(
        portfolio=portfolio,
        pro_forma=pro_forma,
        base_snapshot=base_snapshot,
        pro_snapshot=portfolio_market_snapshot,
        stress_scenarios=stress_scenarios,
        covariance_spec=covariance_spec,
        contract_tenor_buckets=contract_tenor_buckets,
        pro_forma_equity_base=pro_exp.portfolio_equity_base,
    )

    limit_checks, unavail_checks, unsupp_checks = _evaluate_all_limits(
        base_exp=base_exp,
        pro_exp=pro_exp,
        capital_impact=cap_impact,
        tail_impacts=tail_impacts,
        primary_method=primary_meth,
        stress_impact=stress_impact,
        missing_sector_assets=missing_sectors,
        config=cfg,
    )

    primary_tail_obj = tail_impacts.get(primary_meth) if primary_meth is not None else None
    compat, overall_st, is_blocking, rejs = _resolve_compatibility_status(
        limit_checks=limit_checks,
        base_exp=base_exp,
        pro_exp=pro_exp,
        primary_tail=primary_tail_obj,
        stress_impact=stress_impact,
    )

    has_pre = any(c.baseline_breached for c in limit_checks)
    has_new = any(c.transition == PortfolioBreachTransition.NEW_BREACH for c in limit_checks)
    has_wors = any(
        c.transition == PortfolioBreachTransition.WORSENS_EXISTING_BREACH for c in limit_checks
    )
    has_mit = any(
        c.transition
        in (
            PortfolioBreachTransition.REDUCES_EXISTING_BREACH,
            PortfolioBreachTransition.RESOLVED_EXISTING_BREACH,
        )
        for c in limit_checks
    )

    warn_notes: list[str] = [*margin_warnings, *tail_notes]
    for m_imp in tail_impacts.values():
        warn_notes.extend(m_imp.warnings)
    if portfolio_market_snapshot.allow_stale_inputs:
        warn_notes.append("PortfolioMarketSnapshot executed with allow_stale_inputs=True.")
    if any(c.hedging_exemption_applied for c in limit_checks):
        warn_notes.append(
            "Single-asset concentration/HHI hedging exemption applied because candidate "
            "reduces portfolio risk."
        )
    dedup_warns = tuple(dict.fromkeys(warn_notes))

    aid = (
        "povl_"
        + compute_strategy_sha256(
            {
                "cid": candidate.candidate_id,
                "pid": portfolio.portfolio_id,
                "val_ts": val_ts.isoformat(),
                "ctx": evaluation.market_context_checksum_sha256,
                "cfg": cfg_chk,
            }
        )[:16]
    )
    a_chk = compute_strategy_sha256(
        {
            "aid": aid,
            "compat": compat.value,
            "overall": overall_st.value,
            "blocking": is_blocking,
            "rejs": [r.value for r in rejs],
            "pro_eq": str(pro_exp.portfolio_equity_base),
            "pro_dd": str(pro_exp.dollar_delta_base),
            "pro_free": str(cap_impact.pro_forma_free_cash_base),
            "prim_es": str(primary_tail_obj.pro_forma_es_base) if primary_tail_obj else None,
            "worst_st": (
                str(stress_impact.pro_forma_worst_stress_loss_base) if stress_impact else None
            ),
        }
    )

    assumptions = (
        f"margin_basis={cap_impact.margin_basis}",
        "Phase 9 local-before-FX valuation & CF0 cash adjustment without double-counting.",
        "Research-only analytical compatibility assessment; zero trading instructions.",
    )

    return PortfolioImpactAssessment(
        assessment_id=aid,
        candidate_id=candidate.candidate_id,
        family=candidate.family,
        portfolio_id=portfolio.portfolio_id,
        as_of_utc=evaluation.as_of_utc,
        portfolio_valuation_timestamp=val_ts,
        market_context_id=evaluation.market_context_id,
        market_context_checksum_sha256=evaluation.market_context_checksum_sha256,
        overlay_config_checksum_sha256=cfg_chk,
        assessment_checksum_sha256=a_chk,
        portfolio_assessed=True,
        compatibility_status=compat,
        overall_limit_status=overall_st,
        is_blocking=is_blocking,
        rejection_reasons=rejs,
        baseline_exposure=base_exp,
        pro_forma_exposure=pro_exp,
        exposure_delta=exp_delta,
        capital_margin_impact=cap_impact,
        primary_tail_risk_methodology=primary_meth,
        tail_risk_by_method=tail_impacts,
        stress_impact=stress_impact,
        limit_checks=limit_checks,
        has_preexisting_breaches=has_pre,
        has_new_breaches=has_new,
        has_worsened_breaches=has_wors,
        has_mitigated_breaches=has_mit,
        unavailable_checks=unavail_checks,
        unsupported_checks=unsupp_checks,
        data_origins=origins,
        is_synthetic=is_synth,
        warnings=dedup_warns,
        assumptions_notes=assumptions,
    )


def assess_portfolio_compatibility_batch(
    candidates: Sequence[StrategyCandidateSpec],
    evaluations: Sequence[StrategyEvaluationMetrics],
    portfolio: Portfolio | None = None,
    portfolio_market_snapshot: PortfolioMarketSnapshot | None = None,
    overlay_config: PortfolioOverlayConfig | None = None,
    *,
    aligned_returns: AlignedFactorReturns | None = None,
    covariance_spec: CovarianceMatrixSpec | None = None,
    historical_var_config: PortfolioHistoricalVarConfig | None = None,
    parametric_var_config: PortfolioParametricVarConfig | None = None,
    monte_carlo_config: PortfolioMonteCarloConfig | None = None,
    stress_scenarios: StressScenarioSet | Sequence[PortfolioStressScenario] | None = None,
    margin_schedule: MarginScheduleConfig | VersionedMarginScheduleRegistry | None = None,
    contract_tenor_buckets: Mapping[str, str] | None = None,
    market_context: MarketContextSnapshot | None = None,
    candidate_assets: Mapping[str, UnderlyingAsset] | None = None,
    operating_mode: OperatingMode | None = None,
) -> PortfolioImpactBatchResult:
    """Assess portfolio risk overlay across candidate-evaluation pairs deterministically."""
    cfg = PortfolioOverlayConfig() if overlay_config is None else overlay_config
    if not isinstance(cfg, PortfolioOverlayConfig):
        raise StrategyValidationError("overlay_config must be a PortfolioOverlayConfig instance.")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise StrategyValidationError("candidates must be a sequence of StrategyCandidateSpec.")
    if isinstance(evaluations, (str, bytes)) or not isinstance(evaluations, Sequence):
        raise StrategyValidationError(
            "evaluations must be a sequence of StrategyEvaluationMetrics."
        )
    if len(candidates) > cfg.max_batch_candidates:
        raise StrategyResourceLimitError(
            f"Candidate count ({len(candidates)}) exceeds max_batch_candidates "
            f"({cfg.max_batch_candidates})."
        )
    if not candidates:
        raise StrategyValidationError("candidates cannot be empty for batch overlay assessment.")

    eval_map: dict[str, StrategyEvaluationMetrics] = {}
    for ev in evaluations:
        if not isinstance(ev, StrategyEvaluationMetrics):
            raise StrategyValidationError(
                "evaluations entries must be StrategyEvaluationMetrics instances."
            )
        if ev.candidate_id in eval_map:
            raise StrategyValidationError(
                f"Duplicate evaluation entry for candidate_id '{ev.candidate_id}'."
            )
        eval_map[ev.candidate_id] = ev

    seen_cids: set[str] = set()
    ordered_pairs: list[tuple[StrategyCandidateSpec, StrategyEvaluationMetrics]] = []
    for cand in candidates:
        if not isinstance(cand, StrategyCandidateSpec):
            raise StrategyValidationError(
                "candidates entries must be StrategyCandidateSpec instances."
            )
        if cand.candidate_id in seen_cids:
            raise StrategyValidationError(
                f"Duplicate candidate_id '{cand.candidate_id}' in batch overlay."
            )
        seen_cids.add(cand.candidate_id)
        found_ev = eval_map.get(cand.candidate_id)
        if found_ev is None:
            raise StrategyPortfolioError(
                f"Missing StrategyEvaluationMetrics for candidate '{cand.candidate_id}'."
            )
        ordered_pairs.append((cand, found_ev))

    ordered_pairs.sort(key=lambda pair: pair[0].candidate_id)
    first_ev = ordered_pairs[0][1]
    for _, ev in ordered_pairs[1:]:
        if ev.as_of_utc != first_ev.as_of_utc:
            raise StrategyContextError(
                f"Evaluation '{ev.candidate_id}' as_of_utc mismatches batch context."
            )
        if (
            ev.market_context_id != first_ev.market_context_id
            or ev.market_context_checksum_sha256 != first_ev.market_context_checksum_sha256
        ):
            raise StrategyContextError(
                f"Evaluation '{ev.candidate_id}' market context checksum mismatches batch."
            )

    assets_map = {} if candidate_assets is None else candidate_assets
    results = tuple(
        assess_portfolio_compatibility(
            cand,
            ev,
            portfolio=portfolio,
            portfolio_market_snapshot=portfolio_market_snapshot,
            overlay_config=cfg,
            aligned_returns=aligned_returns,
            covariance_spec=covariance_spec,
            historical_var_config=historical_var_config,
            parametric_var_config=parametric_var_config,
            monte_carlo_config=monte_carlo_config,
            stress_scenarios=stress_scenarios,
            margin_schedule=margin_schedule,
            contract_tenor_buckets=contract_tenor_buckets,
            market_context=market_context,
            candidate_asset=assets_map.get(cand.strategy.underlying_asset_id),
            operating_mode=operating_mode,
        )
        for cand, ev in ordered_pairs
    )

    cfg_chk = compute_strategy_sha256(cfg.model_dump(mode="json"))
    origins_all = tuple(sorted({o for r in results for o in r.data_origins}, key=lambda o: o.value))
    is_synth = any(r.is_synthetic for r in results)
    bid = (
        "povb_"
        + compute_strategy_sha256(
            {
                "pid": portfolio.portfolio_id if portfolio is not None else None,
                "ctx": first_ev.market_context_checksum_sha256,
                "cfg": cfg_chk,
                "cids": [r.candidate_id for r in results],
            }
        )[:16]
    )
    b_chk = compute_strategy_sha256(
        {"bid": bid, "assessments": [r.assessment_checksum_sha256 for r in results]}
    )

    return PortfolioImpactBatchResult(
        batch_id=bid,
        portfolio_id=portfolio.portfolio_id if portfolio is not None else None,
        as_of_utc=first_ev.as_of_utc,
        market_context_id=first_ev.market_context_id,
        market_context_checksum_sha256=first_ev.market_context_checksum_sha256,
        overlay_config_checksum_sha256=cfg_chk,
        batch_checksum_sha256=b_chk,
        assessments=results,
        assessed_count=len(results),
        blocked_count=sum(1 for r in results if r.is_blocking),
        data_origins=origins_all,
        is_synthetic=is_synth,
    )

"""Deterministic Strategy Candidate Construction Engine (Component C, Phase 12.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal, DefaultContext, localcontext

from backtesting.accounting.exceptions import (
    AccountingValidationError,
    InsufficientCashOrMarginError,
)
from backtesting.accounting.margin import (
    VersionedMarginScheduleRegistry,
    compute_margin_requirement,
)
from backtesting.accounting.models import (
    MarginRequirementSnapshot,
    MarginScheduleConfig,
    PositionSnapshot,
)
from backtesting.execution.enums import (
    FeeChargeBasis,
    FreezeQuantityPolicy,
    LiquiditySourceKind,
    OrderSide,
    OrderType,
)
from backtesting.execution.exceptions import ExecutionValidationError, FeeScheduleError
from backtesting.execution.fees import (
    TransactionCostBreakdown,
    VersionedFeeSchedule,
    VersionedFeeScheduleRegistry,
    calculate_transaction_costs,
)
from backtesting.execution.liquidity import evaluate_quote_liquidity
from backtesting.execution.models import LiquidityEvaluation
from backtesting.execution.pricing import price_order_against_quote
from core.enums import (
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    PortfolioPositionStatus,
    PositionDirection,
    SettlementType,
    TradingSessionStatus,
)
from core.models.strategy import Strategy, StrategyLeg
from core.validators import CALCULATION_DECIMAL_PRECISION
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.instruments import InstrumentStatus
from strategy.enums import (
    EpistemicOriginTag,
    ExpirySelectionMode,
    LiquidityAssessmentStatus,
    MarginAssessmentStatus,
    MarketContextStatus,
    OperatingMode,
    RejectionReasonCode,
    StrategyFamily,
    StrategySupportLevel,
    StrikeSelectionMode,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyEligibilityError,
    StrategyResourceLimitError,
    StrategyValidationError,
)
from strategy.models import (
    MAX_CHAIN_QUOTES_PER_UNIVERSE,
    CandidateGenerationResult,
    CashSecuredPutCollateralSpec,
    ChainContractQuote,
    ChainQuoteUniverse,
    MarketContextSnapshot,
    StrategyArchetypeSpec,
    StrategyCandidateSpec,
    StrategyGenerationConfig,
    StrategyLegSpec,
    StrategyLegTemplate,
    StrategyRejectionRecord,
    StrikeSelectionConfig,
    compute_strategy_sha256,
)
from strategy.universe import (
    STRATEGY_UNIVERSE_VERSION,
    check_strategy_family_eligibility,
    get_strategy_archetype,
)

__all__ = [
    "generate_strategy_candidates",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_MAX_CHILD_SLICES_PER_LEG = 50
_GRADE_RANK: Mapping[HistoricalDataGrade, int] = {
    HistoricalDataGrade.REJECTED: 0,
    HistoricalDataGrade.BRONZE: 1,
    HistoricalDataGrade.SILVER: 2,
    HistoricalDataGrade.GOLD: 3,
}


@dataclass(frozen=True, slots=True)
class _QualifiedQuoteEntry:
    quote: ChainContractQuote
    settlement_type: SettlementType
    exchange: str
    segment: str
    tick_size: Decimal
    lot_size: Decimal | None
    freeze_quantity: Decimal | None
    fee_schedule: VersionedFeeSchedule
    margin_schedule: MarginScheduleConfig
    dte_days: int
    two_sided: bool
    mid_price: Decimal | None


def _validate_context_and_universe(
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    generation_config: StrategyGenerationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    margin_registry: VersionedMarginScheduleRegistry,
) -> tuple[bool, StrategyRejectionRecord | None]:
    if not isinstance(context, MarketContextSnapshot):
        raise StrategyValidationError("context must be MarketContextSnapshot.")
    if not isinstance(chain_universe, ChainQuoteUniverse):
        raise StrategyValidationError("chain_universe must be ChainQuoteUniverse.")
    if not isinstance(generation_config, StrategyGenerationConfig):
        raise StrategyValidationError("generation_config must be StrategyGenerationConfig.")
    if not isinstance(fee_registry, VersionedFeeScheduleRegistry):
        raise StrategyValidationError("fee_registry must be VersionedFeeScheduleRegistry.")
    if not isinstance(margin_registry, VersionedMarginScheduleRegistry):
        raise StrategyValidationError("margin_registry must be VersionedMarginScheduleRegistry.")

    if len(chain_universe.entries) > MAX_CHAIN_QUOTES_PER_UNIVERSE:
        raise StrategyResourceLimitError(
            f"chain_universe entries ({len(chain_universe.entries)}) exceed "
            f"MAX_CHAIN_QUOTES_PER_UNIVERSE ({MAX_CHAIN_QUOTES_PER_UNIVERSE})."
        )
    if chain_universe.underlying_asset != context.underlying_asset:
        raise StrategyContextError(
            "chain_universe.underlying_asset mismatches context.underlying_asset."
        )
    if chain_universe.risk_free_rate != context.risk_free_rate:
        raise StrategyContextError(
            "chain_universe.risk_free_rate mismatches context.risk_free_rate."
        )
    if chain_universe.valuation_timestamp > context.as_of_utc:
        raise StrategyContextError("chain_universe.valuation_timestamp exceeds context.as_of_utc.")
    if chain_universe.retrieved_at > context.as_of_utc:
        raise StrategyContextError("chain_universe.retrieved_at exceeds context.as_of_utc.")
    if (
        context.option_chain_digest_sha256 is None
        or chain_universe.universe_checksum_sha256 != context.option_chain_digest_sha256
    ):
        raise StrategyDataProvenanceError(
            "chain_universe.universe_checksum_sha256 mismatches context.option_chain_digest_sha256."
        )

    is_live = context.operating_mode == OperatingMode.LIVE_ANALYTICAL
    is_hist = context.operating_mode == OperatingMode.HISTORICAL_BACKTEST
    if is_live and (
        context.provenance.is_synthetic
        or EpistemicOriginTag.SYNTHETIC_TEST in context.provenance.data_origins
    ):
        raise StrategyDataProvenanceError(
            "LIVE_ANALYTICAL mode strictly prohibits synthetic context data."
        )
    if (
        is_hist
        and context.provenance.is_synthetic
        and not generation_config.allow_synthetic_in_backtest
    ):
        msg = (
            "HISTORICAL_BACKTEST blocked synthetic market context "
            "(allow_synthetic_in_backtest=False)."
        )
        if generation_config.fail_on_ineligible_context:
            raise StrategyDataProvenanceError(msg)
        return False, StrategyRejectionRecord(
            candidate_id=context.context_id,
            reason_code=RejectionReasonCode.SYNTHETIC_DATA_BLOCKED,
            detail=msg,
        )

    if not context.eligibility.is_eligible_for_recommendation_generation or (
        is_live and context.context_status != MarketContextStatus.VALID_OBSERVED
    ):
        msg = (
            f"MarketContext '{context.context_id}' is ineligible "
            f"(status={context.context_status.value})."
        )
        if generation_config.fail_on_ineligible_context:
            raise StrategyEligibilityError(msg)
        return False, StrategyRejectionRecord(
            candidate_id=context.context_id,
            reason_code=RejectionReasonCode.INVALID_MARKET_CONTEXT,
            detail=msg,
            observed_value=context.context_status.value,
            threshold_value="ELIGIBLE_CONTEXT",
        )

    return True, None


def _qualify_entry(
    q: ChainContractQuote,
    *,
    context: MarketContextSnapshot,
    gen_cfg: StrategyGenerationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    margin_registry: VersionedMarginScheduleRegistry,
    schedule_cache: dict[
        tuple[str, str, str], tuple[VersionedFeeSchedule, MarginScheduleConfig] | str
    ],
) -> tuple[_QualifiedQuoteEntry | None, StrategyRejectionRecord | None]:
    c = q.contract
    hq = q.historical_quote
    as_of = context.as_of_utc
    is_live = context.operating_mode == OperatingMode.LIVE_ANALYTICAL
    is_hist = context.operating_mode == OperatingMode.HISTORICAL_BACKTEST

    if (
        hq.available_at_utc > as_of
        or hq.observation_timestamp_utc > as_of
        or hq.quote_timestamp_utc > as_of
    ):
        raise StrategyContextError(
            f"Quote '{c.contract_id}' contains future timestamp beyond as_of_utc."
        )

    if (
        c.underlying_asset_id != context.underlying_asset.asset_id
        or c.currency != context.underlying_asset.currency
    ):
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY,
            detail=f"Contract '{c.contract_id}' underlying/currency mismatches snapshot asset.",
        )

    if c.exercise_style != ExerciseStyle.EUROPEAN:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY,
            detail=f"Unsupported exercise_style '{c.exercise_style.value}' for '{c.contract_id}'.",
            observed_value=c.exercise_style.value,
            threshold_value=ExerciseStyle.EUROPEAN.value,
        )

    if c.settlement_type is None:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.MISSING_SETTLEMENT_TYPE,
            detail=f"Contract '{c.contract_id}' lacks explicit settlement_type.",
        )

    rec = q.canonical_record
    if (
        gen_cfg.execution_policy.reject_inactive_or_expired_contract
        and rec is not None
        and rec.status != InstrumentStatus.ACTIVE
    ):
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.STALE_MARKET_DATA,
            detail=(f"Instrument '{c.contract_id}' status '{rec.status.value}' is not ACTIVE."),
            observed_value=rec.status.value,
            threshold_value=InstrumentStatus.ACTIVE.value,
        )

    if (
        gen_cfg.execution_policy.require_regular_trading_session
        and hq.session_status != TradingSessionStatus.REGULAR
    ):
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.STALE_MARKET_DATA,
            detail=(
                f"Quote '{c.contract_id}' session_status '{hq.session_status.value}' "
                "is outside REGULAR trading session."
            ),
            observed_value=hq.session_status.value,
            threshold_value=TradingSessionStatus.REGULAR.value,
        )

    src_upper = hq.provenance.source.strip().upper()
    is_synth_quote = hq.provenance.data_origin == DataOrigin.SYNTHETIC or any(
        tok in src_upper for tok in ("MOCK", "SYNTH")
    )
    if is_live and is_synth_quote:
        raise StrategyDataProvenanceError(
            f"LIVE_ANALYTICAL mode rejects synthetic option quote '{c.contract_id}'."
        )
    if is_hist and is_synth_quote and not gen_cfg.allow_synthetic_in_backtest:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.SYNTHETIC_DATA_BLOCKED,
            detail=f"Synthetic option quote '{c.contract_id}' blocked in HISTORICAL_BACKTEST.",
        )

    if q.data_quality != DataQualityStatus.VALID or q.quote_grade == HistoricalDataGrade.REJECTED:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.STALE_MARKET_DATA,
            detail=(
                f"Quote '{c.contract_id}' failed freshness/quality "
                f"(quality={q.data_quality.value}, grade={q.quote_grade.value})."
            ),
            observed_value=f"{q.data_quality.value}:{q.quote_grade.value}",
            threshold_value="VALID",
        )

    min_grade_rank = max(
        _GRADE_RANK[gen_cfg.strike_selection.min_quote_grade],
        _GRADE_RANK[gen_cfg.execution_policy.min_execution_grade],
    )
    if _GRADE_RANK[q.quote_grade] < min_grade_rank:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY,
            detail=(
                f"Quote '{c.contract_id}' grade '{q.quote_grade.value}' below required threshold."
            ),
            observed_value=q.quote_grade.value,
        )

    two_sided = hq.bid is not None and hq.ask is not None and hq.bid > _ZERO and hq.ask >= hq.bid
    if is_live and hq.provenance.data_origin != DataOrigin.OBSERVED:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY,
            detail=f"LIVE_ANALYTICAL requires OBSERVED quote origin on '{c.contract_id}'.",
            observed_value=hq.provenance.data_origin.value,
            threshold_value=DataOrigin.OBSERVED.value,
        )
    if (
        not is_live
        and is_hist
        and not gen_cfg.execution_policy.allow_non_observed_origin
        and hq.provenance.data_origin
        not in (DataOrigin.OBSERVED, DataOrigin.EXCHANGE_SETTLEMENT, DataOrigin.SYNTHETIC)
    ):
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY,
            detail=(
                f"Non-observed origin '{hq.provenance.data_origin.value}' blocked on "
                f"'{c.contract_id}'."
            ),
            observed_value=hq.provenance.data_origin.value,
            threshold_value=DataOrigin.OBSERVED.value,
        )

    if (gen_cfg.strike_selection.require_two_sided_l1 or is_live) and not two_sided:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE,
            detail=f"Contract '{c.contract_id}' lacks valid two-sided L1 bid/ask quotes.",
        )

    mid_px: Decimal | None = None
    if two_sided and hq.bid is not None and hq.ask is not None:
        mid_px = (hq.bid + hq.ask) / _TWO
        rel_spread = (hq.ask - hq.bid) / mid_px
        if rel_spread > gen_cfg.max_relative_bid_ask_spread:
            return None, StrategyRejectionRecord(
                candidate_id=c.contract_id,
                reason_code=RejectionReasonCode.SPREAD_EXCEEDS_THRESHOLD,
                detail=(
                    f"Relative bid-ask spread {rel_spread:.4f} exceeds cap "
                    f"{gen_cfg.max_relative_bid_ask_spread} on '{c.contract_id}'."
                ),
                observed_value=str(rel_spread),
                threshold_value=str(gen_cfg.max_relative_bid_ask_spread),
            )

    exp_sel = gen_cfg.expiry_selection
    dte = (c.expiration_date - as_of.date()).days
    if dte < 1:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.INVALID_EXPIRY_HORIZON,
            detail=f"Contract '{c.contract_id}' expired or expiring intraday (DTE={dte}).",
            observed_value=str(dte),
            threshold_value=">= 1",
        )
    if (
        exp_sel.mode == ExpirySelectionMode.EXACT_EXPIRY
        and c.expiration_date not in exp_sel.exact_expiries
    ):
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.INVALID_EXPIRY_HORIZON,
            detail=(f"Expiration {c.expiration_date.isoformat()} excluded by EXACT_EXPIRY filter."),
            observed_value=c.expiration_date.isoformat(),
        )
    if exp_sel.mode != ExpirySelectionMode.EXACT_EXPIRY and (
        dte < exp_sel.min_dte_days or dte > exp_sel.max_dte_days
    ):
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.INVALID_EXPIRY_HORIZON,
            detail=(
                f"Contract '{c.contract_id}' DTE={dte} outside configured "
                f"[{exp_sel.min_dte_days}, {exp_sel.max_dte_days}]."
            ),
            observed_value=str(dte),
            threshold_value=f"[{exp_sel.min_dte_days}, {exp_sel.max_dte_days}]",
        )
    if (
        c.settlement_type == SettlementType.PHYSICAL
        and dte < exp_sel.physical_expiry_week_min_dte
        and not gen_cfg.allow_physical_expiry_week
    ):
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.PHYSICAL_EXPIRY_WEEK_BLOCKED,
            detail=(
                f"Physical-settled option '{c.contract_id}' (DTE={dte}) blocked inside "
                f"expiry week (< {exp_sel.physical_expiry_week_min_dte} days)."
            ),
            observed_value=str(dte),
            threshold_value=str(exp_sel.physical_expiry_week_min_dte),
        )

    exchange = rec.exchange if rec is not None else context.underlying_asset.exchange
    segment = rec.segment if rec is not None else gen_cfg.default_segment
    if exchange is None or segment is None:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE,
            detail=(
                f"Missing exchange/segment for '{c.contract_id}'; supply "
                "CanonicalInstrumentRecord or default_segment."
            ),
        )

    tick_size = (
        rec.tick_size
        if (rec is not None and rec.tick_size is not None)
        else gen_cfg.default_tick_size
    )
    if tick_size is None:
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.MISSING_CONTRACT_SPECIFICATION,
            detail=(
                f"Missing tick_size for '{c.contract_id}'; supply "
                "CanonicalInstrumentRecord.tick_size or default_tick_size."
            ),
        )

    cache_key = (exchange, segment, c.currency)
    cached = schedule_cache.get(cache_key)
    if cached is None:
        try:
            f_sched = fee_registry.resolve_schedule(
                as_of_date=as_of.date(),
                exchange=exchange,
                segment=segment,
                currency=c.currency,
            )
            m_sched = margin_registry.resolve_schedule(
                as_of_date=as_of.date(),
                exchange=exchange,
                segment=segment,
                currency=c.currency,
            )
            cached = (f_sched, m_sched)
        except (FeeScheduleError, ExecutionValidationError, AccountingValidationError):
            cached = f"No effective fee/margin schedule for {exchange}:{segment} ({c.currency})."
        schedule_cache[cache_key] = cached

    if isinstance(cached, str):
        return None, StrategyRejectionRecord(
            candidate_id=c.contract_id,
            reason_code=RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE,
            detail=cached,
        )

    f_sched, m_sched = cached
    lot_size = rec.multiplier if (rec is not None and rec.multiplier is not None) else None
    freeze_qty = rec.freeze_quantity if rec is not None else None
    return (
        _QualifiedQuoteEntry(
            quote=q,
            settlement_type=c.settlement_type,
            exchange=exchange,
            segment=segment,
            tick_size=tick_size,
            lot_size=lot_size,
            freeze_quantity=freeze_qty,
            fee_schedule=f_sched,
            margin_schedule=m_sched,
            dte_days=dte,
            two_sided=two_sided,
            mid_price=mid_px,
        ),
        None,
    )


def _select_strikes_for_group(
    entries: Sequence[_QualifiedQuoteEntry],
    *,
    spot_price: Decimal,
    strike_sel: StrikeSelectionConfig,
    expiry: date,
    option_type: OptionType,
) -> tuple[tuple[_QualifiedQuoteEntry, ...], list[StrategyRejectionRecord]]:
    if not entries:
        return (), []

    rejects: list[StrategyRejectionRecord] = []
    by_strike = {e.quote.contract.strike_price: e for e in entries}

    if strike_sel.mode == StrikeSelectionMode.EXACT_STRIKE:
        matched: list[_QualifiedQuoteEntry] = []
        for target_k in strike_sel.exact_strikes:
            hit = by_strike.get(target_k)
            if hit is None:
                rejects.append(
                    StrategyRejectionRecord(
                        candidate_id=f"{expiry.isoformat()}_{option_type.value}_{target_k}",
                        reason_code=RejectionReasonCode.MISSING_CONTRACT_SPECIFICATION,
                        detail=(
                            f"Requested EXACT_STRIKE {target_k} absent for "
                            f"{option_type.value} {expiry.isoformat()}."
                        ),
                        observed_value="ABSENT",
                        threshold_value=str(target_k),
                    )
                )
            else:
                matched.append(hit)
        return tuple(sorted(matched, key=lambda x: x.quote.contract.strike_price)), rejects

    if strike_sel.mode == StrikeSelectionMode.RELATIVE_TO_SPOT_PCT:
        selected: dict[Decimal, _QualifiedQuoteEntry] = {}
        for off in strike_sel.target_spot_offsets_pct:
            target_k = spot_price * (_ONE + off)
            best = min(
                entries,
                key=lambda x: (
                    (x.quote.contract.strike_price - target_k).copy_abs(),
                    x.quote.contract.strike_price,
                ),
            )
            rel_dist = (best.quote.contract.strike_price - target_k).copy_abs() / spot_price
            if rel_dist <= strike_sel.max_strike_distance_pct:
                selected[best.quote.contract.strike_price] = best
            else:
                rejects.append(
                    StrategyRejectionRecord(
                        candidate_id=f"{expiry.isoformat()}_{option_type.value}_off_{off}",
                        reason_code=RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
                        detail=(
                            f"Nearest strike {best.quote.contract.strike_price} exceeds "
                            f"max_strike_distance_pct for target offset {off}."
                        ),
                        observed_value=str(rel_dist),
                        threshold_value=str(strike_sel.max_strike_distance_pct),
                    )
                )
        return tuple(
            sorted(selected.values(), key=lambda x: x.quote.contract.strike_price)
        ), rejects

    if strike_sel.mode == StrikeSelectionMode.MONEYNESS_BAND:
        kept: list[_QualifiedQuoteEntry] = []
        for entry in entries:
            ratio = entry.quote.contract.strike_price / spot_price
            if (
                strike_sel.min_moneyness_ratio is not None
                and ratio < strike_sel.min_moneyness_ratio
            ):
                continue
            if (
                strike_sel.max_moneyness_ratio is not None
                and ratio > strike_sel.max_moneyness_ratio
            ):
                continue
            kept.append(entry)
        if not kept:
            rejects.append(
                StrategyRejectionRecord(
                    candidate_id=f"{expiry.isoformat()}_{option_type.value}_moneyness",
                    reason_code=RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
                    detail=(
                        f"No eligible {option_type.value} strikes inside configured MONEYNESS_BAND."
                    ),
                )
            )
        return tuple(sorted(kept, key=lambda x: x.quote.contract.strike_price)), rejects

    # StrikeSelectionMode.NEAREST_ELIGIBLE
    within_dist = [
        e
        for e in entries
        if ((e.quote.contract.strike_price - spot_price).copy_abs() / spot_price)
        <= strike_sel.max_strike_distance_pct
    ]
    if not within_dist:
        rejects.append(
            StrategyRejectionRecord(
                candidate_id=f"{expiry.isoformat()}_{option_type.value}_nearest",
                reason_code=RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
                detail=(
                    f"No {option_type.value} strike within max_strike_distance_pct="
                    f"{strike_sel.max_strike_distance_pct} of spot {spot_price}."
                ),
            )
        )
        return (), rejects
    return tuple(sorted(within_dist, key=lambda x: x.quote.contract.strike_price)), rejects


def _enumerate_family_leg_sets(
    archetype: StrategyArchetypeSpec,
    *,
    by_exp_type: Mapping[tuple[date, OptionType], tuple[_QualifiedQuoteEntry, ...]],
    sorted_expiries: Sequence[date],
    min_calendar_gap_days: int,
) -> list[tuple[tuple[StrategyLegTemplate, _QualifiedQuoteEntry], ...]]:
    fam = archetype.family
    combos: list[tuple[tuple[StrategyLegTemplate, _QualifiedQuoteEntry], ...]] = []
    tmpls = archetype.leg_templates

    if fam in (StrategyFamily.LONG_CALL,):
        for exp in sorted_expiries:
            for item in by_exp_type.get((exp, OptionType.CALL), ()):
                combos.append(((tmpls[0], item),))
        return combos

    if fam in (StrategyFamily.LONG_PUT, StrategyFamily.CASH_SECURED_PUT):
        for exp in sorted_expiries:
            for item in by_exp_type.get((exp, OptionType.PUT), ()):
                combos.append(((tmpls[0], item),))
        return combos

    if fam in (StrategyFamily.BULL_CALL_SPREAD, StrategyFamily.BEAR_CALL_SPREAD):
        for exp in sorted_expiries:
            calls = by_exp_type.get((exp, OptionType.CALL), ())
            for i in range(len(calls)):
                for j in range(i + 1, len(calls)):
                    combos.append(((tmpls[0], calls[i]), (tmpls[1], calls[j])))
        return combos

    if fam in (StrategyFamily.BEAR_PUT_SPREAD, StrategyFamily.BULL_PUT_SPREAD):
        for exp in sorted_expiries:
            puts = by_exp_type.get((exp, OptionType.PUT), ())
            for i in range(len(puts)):
                for j in range(i + 1, len(puts)):
                    combos.append(((tmpls[0], puts[i]), (tmpls[1], puts[j])))
        return combos

    if fam in (StrategyFamily.LONG_STRADDLE, StrategyFamily.SHORT_STRADDLE):
        for exp in sorted_expiries:
            c_map = {
                e.quote.contract.strike_price: e
                for e in by_exp_type.get((exp, OptionType.CALL), ())
            }
            p_map = {
                e.quote.contract.strike_price: e for e in by_exp_type.get((exp, OptionType.PUT), ())
            }
            for k in sorted(set(c_map) & set(p_map)):
                combos.append(((tmpls[0], c_map[k]), (tmpls[1], p_map[k])))
        return combos

    if fam in (StrategyFamily.LONG_STRANGLE, StrategyFamily.SHORT_STRANGLE):
        for exp in sorted_expiries:
            puts = by_exp_type.get((exp, OptionType.PUT), ())
            calls = by_exp_type.get((exp, OptionType.CALL), ())
            for p_ent in puts:
                for c_ent in calls:
                    if p_ent.quote.contract.strike_price < c_ent.quote.contract.strike_price:
                        combos.append(((tmpls[0], p_ent), (tmpls[1], c_ent)))
        return combos

    if fam == StrategyFamily.IRON_CONDOR:
        for exp in sorted_expiries:
            puts = by_exp_type.get((exp, OptionType.PUT), ())
            calls = by_exp_type.get((exp, OptionType.CALL), ())
            for pi in range(len(puts)):
                for pj in range(pi + 1, len(puts)):
                    k_short_put = puts[pj].quote.contract.strike_price
                    for ci in range(len(calls)):
                        if calls[ci].quote.contract.strike_price <= k_short_put:
                            continue
                        for cj in range(ci + 1, len(calls)):
                            combos.append(
                                (
                                    (tmpls[0], puts[pi]),
                                    (tmpls[1], puts[pj]),
                                    (tmpls[2], calls[ci]),
                                    (tmpls[3], calls[cj]),
                                )
                            )
        return combos

    if fam == StrategyFamily.IRON_BUTTERFLY:
        for exp in sorted_expiries:
            puts = by_exp_type.get((exp, OptionType.PUT), ())
            calls = by_exp_type.get((exp, OptionType.CALL), ())
            c_map = {e.quote.contract.strike_price: e for e in calls}
            p_map = {e.quote.contract.strike_price: e for e in puts}
            for k_body in sorted(set(c_map) & set(p_map)):
                p_wings = [p for p in puts if p.quote.contract.strike_price < k_body]
                c_wings = [c for c in calls if c.quote.contract.strike_price > k_body]
                for pw in p_wings:
                    for cw in c_wings:
                        combos.append(
                            (
                                (tmpls[0], pw),
                                (tmpls[1], p_map[k_body]),
                                (tmpls[2], c_map[k_body]),
                                (tmpls[3], cw),
                            )
                        )
        return combos

    if fam == StrategyFamily.CALENDAR_SPREAD:
        for opt_type in (OptionType.CALL, OptionType.PUT):
            for i in range(len(sorted_expiries)):
                exp_front = sorted_expiries[i]
                f_map = {
                    e.quote.contract.strike_price: e
                    for e in by_exp_type.get((exp_front, opt_type), ())
                }
                if not f_map:
                    continue
                for j in range(i + 1, len(sorted_expiries)):
                    exp_back = sorted_expiries[j]
                    if (exp_back - exp_front).days < min_calendar_gap_days:
                        continue
                    b_map = {
                        e.quote.contract.strike_price: e
                        for e in by_exp_type.get((exp_back, opt_type), ())
                    }
                    for k in sorted(set(f_map) & set(b_map)):
                        combos.append(((tmpls[0], f_map[k]), (tmpls[1], b_map[k])))
        return combos

    if fam == StrategyFamily.DIAGONAL_SPREAD:
        for opt_type in (OptionType.CALL, OptionType.PUT):
            for i in range(len(sorted_expiries)):
                exp_front = sorted_expiries[i]
                fronts = by_exp_type.get((exp_front, opt_type), ())
                if not fronts:
                    continue
                for j in range(i + 1, len(sorted_expiries)):
                    exp_back = sorted_expiries[j]
                    if (exp_back - exp_front).days < min_calendar_gap_days:
                        continue
                    backs = by_exp_type.get((exp_back, opt_type), ())
                    for f_ent in fronts:
                        for b_ent in backs:
                            if (
                                f_ent.quote.contract.strike_price
                                != b_ent.quote.contract.strike_price
                            ):
                                combos.append(((tmpls[0], f_ent), (tmpls[1], b_ent)))
        return combos

    return combos


def _classify_liquidity_status(
    evals: Sequence[LiquidityEvaluation],
    entries: Sequence[_QualifiedQuoteEntry],
    has_wide_spread: bool,
) -> LiquidityAssessmentStatus:
    if any(
        ev.source_kind == LiquiditySourceKind.ASSUMED_FALLBACK_CAP
        or qe.quote.historical_quote.provenance.data_origin == DataOrigin.EXCHANGE_SETTLEMENT
        for ev, qe in zip(evals, entries, strict=True)
    ):
        return LiquidityAssessmentStatus.FAIL_EOD_NOT_L1
    if any(ev.source_kind == LiquiditySourceKind.ESTIMATED_VOLUME_PARTICIPATION for ev in evals):
        return LiquidityAssessmentStatus.PASS_ESTIMATED_VOLUME
    if has_wide_spread:
        return LiquidityAssessmentStatus.WARN_WIDE_SPREAD
    return LiquidityAssessmentStatus.PASS_L1_DEPTH


def _compute_spread_groups_and_capital(
    *,
    archetype: StrategyArchetypeSpec,
    strategy: Strategy,
    leg_specs: Sequence[StrategyLegSpec],
    margin_snapshot: MarginRequirementSnapshot,
    spread_groups: tuple[tuple[tuple[str, ...], Decimal], ...],
    available_eligible_cash: Decimal,
    existing_reserved_cash: Decimal,
) -> tuple[Decimal, CashSecuredPutCollateralSpec | None]:
    fam = archetype.family
    net_cf = strategy.net_initial_cash_flow
    init_margin = margin_snapshot.initial_margin
    open_fees = strategy.total_transaction_cost

    if fam == StrategyFamily.CASH_SECURED_PUT:
        only_leg = leg_specs[0]
        notional = only_leg.strike_price * only_leg.quantity * only_leg.multiplier
        gross_collat = notional
        zero_loss = max(_ZERO, gross_collat - net_cf)
        capital_req = max(zero_loss, init_margin + open_fees)
        csp_spec = CashSecuredPutCollateralSpec(
            contract_id=only_leg.contract_id,
            strike_price=only_leg.strike_price,
            quantity=only_leg.quantity,
            multiplier=only_leg.multiplier,
            contract_notional=notional,
            gross_collateral_required=gross_collat,
            existing_reserved_cash=existing_reserved_cash,
            available_eligible_cash=available_eligible_cash,
            net_entry_cash_flow=net_cf,
            capital_required=capital_req,
            max_loss_at_zero=zero_loss,
            collateral_sufficiency_verified=(capital_req <= available_eligible_cash),
        )
        return capital_req, csp_spec

    if fam in (
        StrategyFamily.LONG_CALL,
        StrategyFamily.LONG_PUT,
        StrategyFamily.LONG_STRADDLE,
        StrategyFamily.LONG_STRANGLE,
        StrategyFamily.BULL_CALL_SPREAD,
        StrategyFamily.BEAR_PUT_SPREAD,
    ):
        debit_outlay = max(_ZERO, -net_cf)
        return debit_outlay + init_margin, None

    if fam in (
        StrategyFamily.BULL_PUT_SPREAD,
        StrategyFamily.BEAR_CALL_SPREAD,
        StrategyFamily.IRON_CONDOR,
        StrategyFamily.IRON_BUTTERFLY,
    ):
        max_loss_cap = spread_groups[0][1] if spread_groups else _ZERO
        return max(init_margin, max_loss_cap), None

    # SHORT_STRADDLE, SHORT_STRANGLE, CALENDAR_SPREAD, DIAGONAL_SPREAD
    debit_outlay = max(_ZERO, -net_cf)
    return max(init_margin + open_fees, debit_outlay + init_margin), None


def _build_candidate_spread_groups(
    archetype: StrategyArchetypeSpec,
    strategy: Strategy,
    leg_specs: Sequence[StrategyLegSpec],
) -> tuple[tuple[tuple[str, ...], Decimal], ...]:
    fam = archetype.family
    long_cids = tuple(
        leg.contract_id for leg in leg_specs if leg.direction == PositionDirection.LONG
    )
    short_cids = tuple(
        leg.contract_id for leg in leg_specs if leg.direction == PositionDirection.SHORT
    )
    # Place long legs before short legs so proportional paise rounding in
    # compute_margin_requirement never leaves a negative remainder on a trailing
    # zero-margin long leg.
    ordered_cids = long_cids + short_cids
    net_cf = strategy.net_initial_cash_flow
    mult = leg_specs[0].multiplier
    qty = leg_specs[0].quantity

    def _quantize_cap(raw_cap: Decimal) -> Decimal:
        capped = max(_ZERO, raw_cap)
        if capped == _ZERO:
            return _ZERO
        return capped.quantize(Decimal("0.01"), rounding=ROUND_CEILING)

    if fam in (StrategyFamily.BULL_CALL_SPREAD, StrategyFamily.BEAR_PUT_SPREAD):
        return ((ordered_cids, _ZERO),)
    if fam in (StrategyFamily.BULL_PUT_SPREAD, StrategyFamily.BEAR_CALL_SPREAD):
        width = (leg_specs[1].strike_price - leg_specs[0].strike_price) * qty * mult
        return ((ordered_cids, _quantize_cap(width - net_cf)),)
    if fam in (StrategyFamily.IRON_CONDOR, StrategyFamily.IRON_BUTTERFLY):
        put_w = leg_specs[1].strike_price - leg_specs[0].strike_price
        call_w = leg_specs[3].strike_price - leg_specs[2].strike_price
        max_w = max(put_w, call_w) * qty * mult
        return ((ordered_cids, _quantize_cap(max_w - net_cf)),)
    return ()


def _calculate_leg_transaction_costs(
    *,
    qe: _QualifiedQuoteEntry,
    trade_date: date,
    side: OrderSide,
    fill_price: Decimal,
    leg_qty: Decimal,
    freeze_policy: FreezeQuantityPolicy,
) -> TransactionCostBreakdown:
    """Compute fees cleanly across either one order or freeze-quantity child order slices."""
    if (
        freeze_policy != FreezeQuantityPolicy.SLICE_INTO_CHILD_ORDERS
        or qe.freeze_quantity is None
        or leg_qty <= qe.freeze_quantity
    ):
        turnover = fill_price * qe.quote.contract.multiplier * leg_qty
        return calculate_transaction_costs(
            schedule=qe.fee_schedule,
            trade_date=trade_date,
            side=side,
            currency=qe.quote.contract.currency,
            premium_turnover=turnover,
            filled_quantity=leg_qty,
            fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
        )

    slice_qtys: list[Decimal] = []
    rem = leg_qty
    while rem > _ZERO:
        if len(slice_qtys) >= _MAX_CHILD_SLICES_PER_LEG:
            raise StrategyResourceLimitError(
                f"Child order slicing exceeds max slices ({_MAX_CHILD_SLICES_PER_LEG}) for "
                f"'{qe.quote.contract.contract_id}'."
            )
        step = min(rem, qe.freeze_quantity)
        slice_qtys.append(step)
        rem -= step

    slice_costs = [
        calculate_transaction_costs(
            schedule=qe.fee_schedule,
            trade_date=trade_date,
            side=side,
            currency=qe.quote.contract.currency,
            premium_turnover=fill_price * qe.quote.contract.multiplier * sq,
            filled_quantity=sq,
            fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
        )
        for sq in slice_qtys
    ]
    first = slice_costs[0]
    return TransactionCostBreakdown(
        schedule_id=first.schedule_id,
        fee_basis=first.fee_basis,
        side=first.side,
        currency=first.currency,
        premium_turnover=sum((c.premium_turnover for c in slice_costs), _ZERO),
        settlement_notional=sum((c.settlement_notional for c in slice_costs), _ZERO),
        brokerage=sum((c.brokerage for c in slice_costs), _ZERO),
        exchange_txn_charge=sum((c.exchange_txn_charge for c in slice_costs), _ZERO),
        clearing_charge=sum((c.clearing_charge for c in slice_costs), _ZERO),
        stt=sum((c.stt for c in slice_costs), _ZERO),
        sebi_turnover_charge=sum((c.sebi_turnover_charge for c in slice_costs), _ZERO),
        ipft_charge=sum((c.ipft_charge for c in slice_costs), _ZERO),
        stamp_duty=sum((c.stamp_duty for c in slice_costs), _ZERO),
        taxable_service_base=sum((c.taxable_service_base for c in slice_costs), _ZERO),
        gst=sum((c.gst for c in slice_costs), _ZERO),
        other_statutory_charge=sum((c.other_statutory_charge for c in slice_costs), _ZERO),
        total_charges=sum((c.total_charges for c in slice_costs), _ZERO),
        component_statuses=first.component_statuses,
        unavailable_components=first.unavailable_components,
    )


def generate_strategy_candidates(
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    *,
    generation_config: StrategyGenerationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    margin_registry: VersionedMarginScheduleRegistry,
) -> CandidateGenerationResult:
    """Deterministically construct, liquidity/margin-check, and deduplicate strategy candidates."""
    with localcontext(DefaultContext) as dec_ctx:
        dec_ctx.prec = CALCULATION_DECIMAL_PRECISION
        dec_ctx.rounding = ROUND_HALF_EVEN
        return _generate_strategy_candidates_impl(
            context=context,
            chain_universe=chain_universe,
            generation_config=generation_config,
            fee_registry=fee_registry,
            margin_registry=margin_registry,
        )


def _generate_strategy_candidates_impl(
    *,
    context: MarketContextSnapshot,
    chain_universe: ChainQuoteUniverse,
    generation_config: StrategyGenerationConfig,
    fee_registry: VersionedFeeScheduleRegistry,
    margin_registry: VersionedMarginScheduleRegistry,
) -> CandidateGenerationResult:
    ctx_ok, ctx_rej = _validate_context_and_universe(
        context,
        chain_universe,
        generation_config,
        fee_registry,
        margin_registry,
    )
    gen_cfg_chk = compute_strategy_sha256(generation_config.model_dump(mode="json"))
    gen_id = (
        "cgen_"
        + compute_strategy_sha256(
            {
                "ctx": context.context_checksum_sha256,
                "chain": chain_universe.universe_checksum_sha256,
                "cfg": gen_cfg_chk,
                "univ_ver": STRATEGY_UNIVERSE_VERSION,
            }
        )[:16]
    )
    sel_method_str = (
        f"strike={generation_config.strike_selection.mode.value},"
        f"expiry={generation_config.expiry_selection.mode.value}"
    )

    if not ctx_ok:
        rejects = (ctx_rej,) if ctx_rej is not None else ()
        r_chk = compute_strategy_sha256(
            {
                "gen_id": gen_id,
                "ctx": context.context_checksum_sha256,
                "chain": chain_universe.universe_checksum_sha256,
                "cfg": gen_cfg_chk,
                "candidates": [],
                "rejs": [(r.candidate_id, r.reason_code.value) for r in rejects],
                "complete": True,
            }
        )
        return CandidateGenerationResult(
            generation_id=gen_id,
            universe_version=STRATEGY_UNIVERSE_VERSION,
            as_of_utc=context.as_of_utc,
            operating_mode=context.operating_mode,
            market_context_id=context.context_id,
            market_context_checksum_sha256=context.context_checksum_sha256,
            option_chain_checksum_sha256=chain_universe.universe_checksum_sha256,
            generation_config_checksum_sha256=gen_cfg_chk,
            result_checksum_sha256=r_chk,
            selection_method=sel_method_str,
            data_origins=context.provenance.data_origins,
            is_synthetic=context.provenance.is_synthetic,
            candidates=(),
            rejections=rejects,
            combinations_examined=0,
            generated_candidate_count=0,
            rejection_count=len(rejects),
            is_complete=True,
            was_truncated_by_resource_limit=False,
        )

    rejections: list[StrategyRejectionRecord] = []
    schedule_cache: dict[
        tuple[str, str, str], tuple[VersionedFeeSchedule, MarginScheduleConfig] | str
    ] = {}

    qualified: list[_QualifiedQuoteEntry] = []
    for entry in chain_universe.entries:
        qe, q_rej = _qualify_entry(
            entry,
            context=context,
            gen_cfg=generation_config,
            fee_registry=fee_registry,
            margin_registry=margin_registry,
            schedule_cache=schedule_cache,
        )
        if q_rej is not None:
            rejections.append(q_rej)
        elif qe is not None:
            qualified.append(qe)

    raw_by_exp_type: dict[tuple[date, OptionType], list[_QualifiedQuoteEntry]] = {}
    seen_strike_keys: dict[tuple[date, OptionType, Decimal], str] = {}
    for qe in sorted(
        qualified,
        key=lambda item: (
            item.quote.contract.expiration_date,
            item.quote.contract.option_type.value,
            item.quote.contract.strike_price,
            item.quote.contract.contract_id,
        ),
    ):
        skey = (
            qe.quote.contract.expiration_date,
            qe.quote.contract.option_type,
            qe.quote.contract.strike_price,
        )
        if skey in seen_strike_keys:
            rejections.append(
                StrategyRejectionRecord(
                    candidate_id=qe.quote.contract.contract_id,
                    reason_code=RejectionReasonCode.DUPLICATE_CANDIDATE,
                    detail=(
                        f"Duplicate contract at {skey[0].isoformat()} {skey[1].value} "
                        f"K={skey[2]}; retained '{seen_strike_keys[skey]}'."
                    ),
                )
            )
            continue
        seen_strike_keys[skey] = qe.quote.contract.contract_id
        raw_by_exp_type.setdefault(
            (qe.quote.contract.expiration_date, qe.quote.contract.option_type), []
        ).append(qe)

    filtered_by_exp_type: dict[tuple[date, OptionType], tuple[_QualifiedQuoteEntry, ...]] = {}
    for (exp, opt_type), grp in sorted(raw_by_exp_type.items(), key=lambda kv: kv[0]):
        sel_entries, sel_rejs = _select_strikes_for_group(
            grp,
            spot_price=context.spot_price,
            strike_sel=generation_config.strike_selection,
            expiry=exp,
            option_type=opt_type,
        )
        rejections.extend(sel_rejs)
        if sel_entries:
            filtered_by_exp_type[(exp, opt_type)] = sel_entries

    if generation_config.expiry_selection.mode == ExpirySelectionMode.EXACT_EXPIRY and qualified:
        avail_exps = {k[0] for k in filtered_by_exp_type}
        for req_exp in generation_config.expiry_selection.exact_expiries:
            if req_exp not in avail_exps:
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=f"expiry_{req_exp.isoformat()}",
                        reason_code=RejectionReasonCode.INVALID_EXPIRY_HORIZON,
                        detail=f"Requested EXACT_EXPIRY {req_exp.isoformat()} unavailable.",
                        observed_value="ABSENT",
                        threshold_value=req_exp.isoformat(),
                    )
                )

    sorted_expiries = sorted({exp for exp, _ in filtered_by_exp_type})
    avail_eligible_cash = (
        generation_config.available_capital_budget - generation_config.existing_reserved_cash
    )

    candidates: list[StrategyCandidateSpec] = []
    seen_signatures: set[tuple[str, tuple[tuple[str, str, Decimal], ...]]] = set()
    combinations_examined = 0
    was_truncated = False
    global_limit_hit = False
    truncation_reason: str | None = None

    for family in generation_config.allowed_families:
        fam_ok, fam_rej = check_strategy_family_eligibility(
            family,
            context=context,
            generation_config=generation_config,
        )
        if not fam_ok:
            if fam_rej is not None:
                rejections.append(fam_rej)
            continue

        archetype = get_strategy_archetype(family)
        combos = _enumerate_family_leg_sets(
            archetype,
            by_exp_type=filtered_by_exp_type,
            sorted_expiries=sorted_expiries,
            min_calendar_gap_days=generation_config.expiry_selection.min_calendar_leg_gap_days,
        )
        fam_count = 0

        for combo in combos:
            if combinations_examined >= generation_config.max_combinations_examined:
                truncation_reason = (
                    f"Reached max_combinations_examined "
                    f"({generation_config.max_combinations_examined})."
                )
                if generation_config.fail_on_resource_limit:
                    raise StrategyResourceLimitError(truncation_reason)
                was_truncated = True
                global_limit_hit = True
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=f"limit_{family.value}",
                        family=family,
                        reason_code=RejectionReasonCode.RESOURCE_LIMIT_REACHED,
                        detail=truncation_reason,
                    )
                )
                break
            if len(candidates) >= generation_config.max_generated_candidates:
                truncation_reason = (
                    f"Reached max_generated_candidates "
                    f"({generation_config.max_generated_candidates})."
                )
                if generation_config.fail_on_resource_limit:
                    raise StrategyResourceLimitError(truncation_reason)
                was_truncated = True
                global_limit_hit = True
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=f"limit_{family.value}",
                        family=family,
                        reason_code=RejectionReasonCode.RESOURCE_LIMIT_REACHED,
                        detail=truncation_reason,
                    )
                )
                break
            if fam_count >= generation_config.max_candidates_per_family:
                fam_limit_reason = (
                    f"Reached max_candidates_per_family "
                    f"({generation_config.max_candidates_per_family}) for {family.value}."
                )
                if generation_config.fail_on_resource_limit:
                    raise StrategyResourceLimitError(fam_limit_reason)
                was_truncated = True
                if truncation_reason is None:
                    truncation_reason = fam_limit_reason
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=f"limit_{family.value}",
                        family=family,
                        reason_code=RejectionReasonCode.RESOURCE_LIMIT_REACHED,
                        detail=fam_limit_reason,
                    )
                )
                break

            combinations_examined += 1
            cand_label = f"{family.value}_" + "_".join(
                qe.quote.contract.contract_id for _, qe in combo
            )

            # Deduplicate contract IDs inside the same candidate
            cids_in_combo = [qe.quote.contract.contract_id for _, qe in combo]
            if len(set(cids_in_combo)) != len(cids_in_combo):
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand_label,
                        family=family,
                        reason_code=RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
                        detail="Candidate legs contain duplicate or contradictory contracts.",
                    )
                )
                continue

            # Uniform multiplier invariant across all legs
            multipliers = {qe.quote.contract.multiplier for _, qe in combo}
            if len(multipliers) != 1:
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand_label,
                        family=family,
                        reason_code=RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY,
                        detail="Candidate legs mix incompatible contract multipliers.",
                    )
                )
                continue

            # Horizon bounds check for horizon-only or HORIZON_BOUNDED selections
            min_dte = min(qe.dte_days for _, qe in combo)
            if (
                archetype.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY
                or generation_config.expiry_selection.mode == ExpirySelectionMode.HORIZON_BOUNDED
            ):
                horizon_cfg = generation_config.expiry_selection.max_horizon_days
                eval_horizon = horizon_cfg if horizon_cfg is not None else min_dte
                if eval_horizon > min_dte:
                    rejections.append(
                        StrategyRejectionRecord(
                            candidate_id=cand_label,
                            family=family,
                            reason_code=RejectionReasonCode.INVALID_EXPIRY_HORIZON,
                            detail=(
                                f"Horizon {eval_horizon}d exceeds front-leg DTE {min_dte}d "
                                f"for {family.value}."
                            ),
                            observed_value=str(eval_horizon),
                            threshold_value=str(min_dte),
                        )
                    )
                    continue
            else:
                eval_horizon = min_dte

            # Deduplicate equivalent multi-leg candidates across selection passes
            sig = (
                family.value,
                tuple(
                    sorted(
                        (
                            qe.quote.contract.contract_id,
                            tmpl.direction.value,
                            generation_config.contract_quantity * Decimal(tmpl.quantity_ratio),
                        )
                        for tmpl, qe in combo
                    )
                ),
            )
            if sig in seen_signatures:
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand_label,
                        family=family,
                        reason_code=RejectionReasonCode.DUPLICATE_CANDIDATE,
                        detail=f"Duplicate candidate signature omitted: {cand_label}.",
                    )
                )
                continue
            seen_signatures.add(sig)

            # Evaluate leg liquidity, executable pricing & entry fees
            leg_specs: list[StrategyLegSpec] = []
            strategy_legs: list[StrategyLeg] = []
            liq_evals: list[LiquidityEvaluation] = []
            leg_entries: list[_QualifiedQuoteEntry] = []
            has_wide_spread = False
            est_slippage_total = _ZERO
            leg_failed = False

            for tmpl, qe in combo:
                leg_qty = generation_config.contract_quantity * Decimal(tmpl.quantity_ratio)
                if (
                    generation_config.execution_policy.freeze_policy
                    == FreezeQuantityPolicy.REJECT_ABOVE_FREEZE
                    and qe.freeze_quantity is not None
                    and leg_qty > qe.freeze_quantity
                ):
                    rejections.append(
                        StrategyRejectionRecord(
                            candidate_id=cand_label,
                            family=family,
                            reason_code=RejectionReasonCode.RESOURCE_LIMIT_REACHED,
                            detail=(
                                f"Leg quantity {leg_qty} exceeds freeze_quantity "
                                f"{qe.freeze_quantity} on '{qe.quote.contract.contract_id}'."
                            ),
                            observed_value=str(leg_qty),
                            threshold_value=str(qe.freeze_quantity),
                        )
                    )
                    leg_failed = True
                    break

                side = OrderSide.BUY if tmpl.direction == PositionDirection.LONG else OrderSide.SELL
                liq = evaluate_quote_liquidity(
                    quote=qe.quote.historical_quote,
                    quote_grade=qe.quote.quote_grade,
                    side=side,
                    requested_quantity=leg_qty,
                    policy=generation_config.execution_policy,
                    allow_fractional_quantity=False,
                )
                if liq.source_kind == LiquiditySourceKind.UNAVAILABLE or (
                    liq.available_quantity < leg_qty
                ):
                    rejections.append(
                        StrategyRejectionRecord(
                            candidate_id=cand_label,
                            family=family,
                            reason_code=RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY,
                            detail=(
                                f"Insufficient liquidity on '{qe.quote.contract.contract_id}': "
                                f"available={liq.available_quantity}, required={leg_qty}."
                            ),
                            observed_value=str(liq.available_quantity),
                            threshold_value=str(leg_qty),
                        )
                    )
                    leg_failed = True
                    break

                p_out = price_order_against_quote(
                    quote=qe.quote.historical_quote,
                    quote_grade=qe.quote.quote_grade,
                    side=side,
                    order_type=OrderType.MARKET,
                    limit_price=None,
                    fill_quantity=leg_qty,
                    liquidity=liq,
                    tick_size=qe.tick_size,
                    policy=generation_config.execution_policy,
                )
                if not p_out.accepted or p_out.pricing is None:
                    rejections.append(
                        StrategyRejectionRecord(
                            candidate_id=cand_label,
                            family=family,
                            reason_code=RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE,
                            detail=(
                                f"Execution pricing rejected '{qe.quote.contract.contract_id}' "
                                f"({p_out.rejection_reason})."
                            ),
                        )
                    )
                    leg_failed = True
                    break

                pricing = p_out.pricing
                try:
                    fees = _calculate_leg_transaction_costs(
                        qe=qe,
                        trade_date=context.as_of_utc.date(),
                        side=side,
                        fill_price=pricing.rounded_fill_price,
                        leg_qty=leg_qty,
                        freeze_policy=generation_config.execution_policy.freeze_policy,
                    )
                except StrategyResourceLimitError as exc:
                    rejections.append(
                        StrategyRejectionRecord(
                            candidate_id=cand_label,
                            family=family,
                            reason_code=RejectionReasonCode.RESOURCE_LIMIT_REACHED,
                            detail=str(exc),
                        )
                    )
                    leg_failed = True
                    break
                except (FeeScheduleError, ExecutionValidationError) as exc:
                    rejections.append(
                        StrategyRejectionRecord(
                            candidate_id=cand_label,
                            family=family,
                            reason_code=RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE,
                            detail=f"Fee calculation unavailable: {exc}",
                        )
                    )
                    leg_failed = True
                    break

                hq = qe.quote.historical_quote
                per_unit_slip = (
                    pricing.latency_slippage_per_unit
                    + pricing.depth_impact_per_unit
                    + pricing.fallback_spread_per_unit
                )
                if qe.mid_price is not None and hq.bid is not None and hq.ask is not None:
                    half_spread = (hq.ask - hq.bid) / _TWO
                    if ((hq.ask - hq.bid) / qe.mid_price) > Decimal("0.05"):
                        has_wide_spread = True
                else:
                    half_spread = _ZERO
                est_slippage_total += (
                    (per_unit_slip + half_spread) * qe.quote.contract.multiplier * leg_qty
                )

                if hq.provenance.data_origin == DataOrigin.SYNTHETIC or any(
                    tok in hq.provenance.source.strip().upper() for tok in ("MOCK", "SYNTH")
                ):
                    ep_orig = EpistemicOriginTag.SYNTHETIC_TEST
                elif hq.provenance.data_origin == DataOrigin.EXCHANGE_SETTLEMENT:
                    ep_orig = EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT
                elif hq.provenance.data_origin == DataOrigin.OBSERVED:
                    ep_orig = (
                        EpistemicOriginTag.OBSERVED_L1
                        if qe.two_sided
                        else EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT
                    )
                else:
                    ep_orig = EpistemicOriginTag.THEORETICAL_BSM
                leg_spec = StrategyLegSpec(
                    role=tmpl.role,
                    instrument_id=qe.quote.contract.contract_id,
                    contract_id=qe.quote.contract.contract_id,
                    underlying_asset_id=qe.quote.contract.underlying_asset_id,
                    option_type=qe.quote.contract.option_type,
                    direction=tmpl.direction,
                    strike_price=qe.quote.contract.strike_price,
                    expiration_date=qe.quote.contract.expiration_date,
                    quantity=leg_qty,
                    multiplier=qe.quote.contract.multiplier,
                    lot_size=qe.lot_size,
                    exercise_style=qe.quote.contract.exercise_style,
                    settlement_type=qe.settlement_type,
                    currency=qe.quote.contract.currency,
                    contract=qe.quote.contract,
                    quote_source=hq.provenance.source,
                    quote_origin=hq.provenance.data_origin,
                    epistemic_origin=ep_orig,
                    quote_grade=qe.quote.quote_grade,
                    data_quality=qe.quote.data_quality,
                    bid=hq.bid,
                    ask=hq.ask,
                    mid_price=qe.mid_price,
                    last_price=hq.last_price,
                    quote_timestamp_utc=hq.quote_timestamp_utc,
                    liquidity_evaluation=liq,
                    entry_pricing=pricing,
                    entry_transaction_cost=fees,
                    executable_entry_price=pricing.rounded_fill_price,
                )
                leg_specs.append(leg_spec)
                strategy_legs.append(
                    StrategyLeg(
                        contract=qe.quote.contract,
                        direction=tmpl.direction,
                        quantity=leg_qty,
                        entry_premium=pricing.rounded_fill_price,
                        transaction_cost=fees.total_charges,
                    )
                )
                liq_evals.append(liq)
                leg_entries.append(qe)

            if leg_failed:
                continue

            strategy = Strategy(
                strategy_id=f"strat_{cand_label}",
                name=f"{family.value} ({context.underlying_asset.symbol})",
                legs=tuple(strategy_legs),
                created_at=context.as_of_utc,
                metadata={
                    "family": family.value,
                    "support_level": archetype.support_level.value,
                },
            )

            # Enforce positive net outlay on debit verticals and positive credit on credit ones
            if (
                family in (StrategyFamily.BULL_CALL_SPREAD, StrategyFamily.BEAR_PUT_SPREAD)
                and strategy.net_initial_cash_flow >= _ZERO
            ):
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand_label,
                        family=family,
                        reason_code=RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
                        detail=(
                            f"Debit spread '{cand_label}' produced non-debit net_initial_cash_flow "
                            f"({strategy.net_initial_cash_flow})."
                        ),
                    )
                )
                continue
            if (
                family
                in (
                    StrategyFamily.BULL_PUT_SPREAD,
                    StrategyFamily.BEAR_CALL_SPREAD,
                    StrategyFamily.IRON_CONDOR,
                    StrategyFamily.IRON_BUTTERFLY,
                )
                and strategy.net_premium_cash_flow <= _ZERO
            ):
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand_label,
                        family=family,
                        reason_code=RejectionReasonCode.INVALID_STRIKE_STRUCTURE,
                        detail=(
                            f"Credit structure '{cand_label}' produced non-positive "
                            f"net_premium_cash_flow ({strategy.net_premium_cash_flow})."
                        ),
                    )
                )
                continue

            spread_groups = _build_candidate_spread_groups(archetype, strategy, leg_specs)
            pos_snaps = [
                PositionSnapshot(
                    canonical_instrument_id=ls.contract_id,
                    underlying_id=ls.underlying_asset_id,
                    currency=ls.currency,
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
                    status=PortfolioPositionStatus.OPEN,
                )
                for ls in leg_specs
            ]

            try:
                margin_snap = compute_margin_requirement(
                    schedule=leg_entries[0].margin_schedule,
                    positions=pos_snaps,
                    underlying_spots={context.underlying_asset.asset_id: context.spot_price},
                    cash_balance=avail_eligible_cash,
                    equity=avail_eligible_cash,
                    as_of_utc=context.as_of_utc,
                    spread_groups=spread_groups if spread_groups else None,
                )
            except (AccountingValidationError, InsufficientCashOrMarginError) as exc:
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand_label,
                        family=family,
                        reason_code=RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE,
                        detail=f"Margin calculation failed: {exc}",
                    )
                )
                continue

            capital_req, csp_collat = _compute_spread_groups_and_capital(
                archetype=archetype,
                strategy=strategy,
                leg_specs=leg_specs,
                margin_snapshot=margin_snap,
                spread_groups=spread_groups,
                available_eligible_cash=avail_eligible_cash,
                existing_reserved_cash=generation_config.existing_reserved_cash,
            )

            if (
                capital_req > avail_eligible_cash
                or capital_req > generation_config.max_risk_per_trade
            ):
                limit_val = min(avail_eligible_cash, generation_config.max_risk_per_trade)
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand_label,
                        family=family,
                        reason_code=RejectionReasonCode.EXCEEDS_CAPITAL_OR_MARGIN,
                        detail=(
                            f"Required capital {capital_req} exceeds allowed limit {limit_val}."
                        ),
                        observed_value=str(capital_req),
                        threshold_value=str(limit_val),
                    )
                )
                continue

            liq_status = _classify_liquidity_status(liq_evals, leg_entries, has_wide_spread)
            if (
                liq_status == LiquidityAssessmentStatus.FAIL_EOD_NOT_L1
                and context.operating_mode == OperatingMode.LIVE_ANALYTICAL
            ):
                rejections.append(
                    StrategyRejectionRecord(
                        candidate_id=cand_label,
                        family=family,
                        reason_code=RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY,
                        detail="Candidate relies on non-L1 / EOD quote in LIVE_ANALYTICAL mode.",
                    )
                )
                continue

            cand_origins = tuple(
                sorted(
                    {ls.epistemic_origin for ls in leg_specs}
                    | set(context.provenance.data_origins),
                    key=lambda o: o.value,
                )
            )
            cand_synth = context.provenance.is_synthetic or any(
                ls.epistemic_origin == EpistemicOriginTag.SYNTHETIC_TEST
                or ls.quote_origin == DataOrigin.SYNTHETIC
                for ls in leg_specs
            )
            cid_hash = compute_strategy_sha256(
                {
                    "family": family.value,
                    "legs": [(ls.contract_id, ls.direction.value, ls.quantity) for ls in leg_specs],
                    "as_of": context.as_of_utc,
                }
            )[:12]
            candidates.append(
                StrategyCandidateSpec(
                    candidate_id=f"cand_{family.value.lower()}_{cid_hash}",
                    family=family,
                    support_level=archetype.support_level,
                    risk_profile=archetype.risk_profile,
                    strategy=strategy,
                    leg_specs=tuple(leg_specs),
                    csp_collateral=csp_collat,
                    evaluation_horizon_days=eval_horizon,
                    liquidity_status=liq_status,
                    margin_status=MarginAssessmentStatus.WITHIN_CAPITAL_BUDGET,
                    net_initial_cash_flow=strategy.net_initial_cash_flow,
                    total_entry_transaction_cost=strategy.total_transaction_cost,
                    estimated_entry_slippage_cost=est_slippage_total,
                    initial_margin_required=margin_snap.initial_margin,
                    capital_required=capital_req,
                    spread_groups=spread_groups,
                    margin_snapshot=margin_snap,
                    selection_method=sel_method_str,
                    data_origins=cand_origins,
                    is_synthetic=cand_synth,
                )
            )
            fam_count += 1

        if global_limit_hit:
            break

    ordered_candidates = tuple(
        sorted(
            candidates,
            key=lambda cand: (
                cand.family.value,
                cand.strategy.unique_strikes,
                tuple(ls.contract_id for ls in cand.leg_specs),
                cand.candidate_id,
            ),
        )
    )
    all_origins = tuple(
        sorted(
            set(context.provenance.data_origins)
            | {o for c in ordered_candidates for o in c.data_origins},
            key=lambda o: o.value,
        )
    )
    result_synth = context.provenance.is_synthetic or any(
        c.is_synthetic for c in ordered_candidates
    )
    r_chk = compute_strategy_sha256(
        {
            "gen_id": gen_id,
            "ctx": context.context_checksum_sha256,
            "chain": chain_universe.universe_checksum_sha256,
            "cfg": gen_cfg_chk,
            "candidates": [c.candidate_id for c in ordered_candidates],
            "rejs": [(r.candidate_id, r.reason_code.value) for r in rejections],
            "complete": not was_truncated,
        }
    )
    return CandidateGenerationResult(
        generation_id=gen_id,
        universe_version=STRATEGY_UNIVERSE_VERSION,
        as_of_utc=context.as_of_utc,
        operating_mode=context.operating_mode,
        market_context_id=context.context_id,
        market_context_checksum_sha256=context.context_checksum_sha256,
        option_chain_checksum_sha256=chain_universe.universe_checksum_sha256,
        generation_config_checksum_sha256=gen_cfg_chk,
        result_checksum_sha256=r_chk,
        selection_method=sel_method_str,
        data_origins=all_origins,
        is_synthetic=result_synth,
        candidates=ordered_candidates,
        rejections=tuple(rejections),
        combinations_examined=combinations_examined,
        generated_candidate_count=len(ordered_candidates),
        rejection_count=len(rejections),
        is_complete=not was_truncated,
        was_truncated_by_resource_limit=was_truncated,
        resource_limit_reason=truncation_reason,
    )

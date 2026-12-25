"""Unit tests for Stage 12.3 Candidate Generator, Selection, CSP Collateral & Bounds."""

from __future__ import annotations

import ast
import decimal
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import BrokeragePricingKind, FreezeQuantityPolicy
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.models import ExecutionPolicyConfig
from core.enums import (
    AssetCategory,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import OptionChainEntry, OptionChainSnapshot, UnderlyingQuote
from core.models.option import OptionContract
from core.pricing import calculate_bsm_price
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import DataOrigin, ExpiryCadence, HistoricalDataGrade
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalUnderlyingObservation,
)
from market_data.instruments import (
    CanonicalInstrumentRecord,
    InstrumentKind,
    InstrumentRegistry,
    InstrumentStatus,
)
from market_data.policies import StalenessPolicy
from strategy.context import build_market_context
from strategy.enums import (
    EpistemicOriginTag,
    ExpirySelectionMode,
    LiquidityAssessmentStatus,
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
from strategy.generator import generate_strategy_candidates
from strategy.models import (
    ExpirySelectionConfig,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrikeSelectionConfig,
)

_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP1 = date(2026, 5, 28)
_EXP2 = date(2026, 6, 25)
_STRIKES = (
    Decimal("23400"),
    Decimal("23700"),
    Decimal("24000"),
    Decimal("24300"),
    Decimal("24600"),
)


def _asset() -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )


def _freshness() -> StrategyFreshnessConfig:
    return StrategyFreshnessConfig(
        underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
    )


def _fee_registry() -> VersionedFeeScheduleRegistry:
    return VersionedFeeScheduleRegistry(
        [
            VersionedFeeSchedule(
                schedule_id="fee_nse_fo_2026",
                jurisdiction="INDIA",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_source_references=("test_nse_fo",),
                brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
                brokerage_value=Decimal("20"),
                exchange_txn_rate_on_premium=Decimal("0.0005"),
                clearing_charge_rate_on_premium=Decimal("0"),
                stt_sell_rate_on_premium=Decimal("0.001"),
                stt_exercise_rate_on_settlement=Decimal("0.00125"),
                sebi_turnover_rate=Decimal("0.000001"),
                ipft_rate_on_premium=Decimal("0"),
                stamp_duty_buy_rate_on_premium=Decimal("0.00003"),
                gst_rate=Decimal("0.18"),
                other_statutory_rate_on_premium=Decimal("0"),
                strict_require_all_components=True,
            )
        ]
    )


def _margin_registry() -> VersionedMarginScheduleRegistry:
    return VersionedMarginScheduleRegistry(
        [
            MarginScheduleConfig(
                schedule_id="margin_nse_fo_2026",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_or_research_label="test_nse_margin",
                short_option_initial_spot_notional_pct=Decimal("0.15"),
                short_option_maintenance_pct=Decimal("0.12"),
                short_otm_floor_pct=Decimal("0.05"),
                defined_risk_spread_cap_enabled=True,
            )
        ]
    )


def _build_chain_and_registry(
    *,
    ts: datetime = _T0,
    spot: Decimal = Decimal("24000"),
    source: str = "nse_live_l1",
    expiries: tuple[date, ...] = (_EXP1, _EXP2),
    strikes: tuple[Decimal, ...] = _STRIKES,
    multiplier: Decimal = Decimal("75"),
    settlement_type: SettlementType | None = SettlementType.CASH,
    bid_ask: bool = True,
    bid_size: Decimal | None = Decimal("50"),
    ask_size: Decimal | None = Decimal("50"),
    tick_size: Decimal | None = Decimal("0.05"),
    freeze_quantity: Decimal | None = Decimal("25"),
) -> tuple[OptionChainSnapshot, InstrumentRegistry]:
    asset = _asset()
    entries: list[OptionChainEntry] = []
    records: list[CanonicalInstrumentRecord] = []
    tok_idx = 60000

    for exp in expiries:
        tte = Decimal((exp - ts.date()).days) / Decimal("365")
        tag = exp.strftime("%d%b%y").upper()
        for opt_type in (OptionType.CALL, OptionType.PUT):
            sfx = "CE" if opt_type == OptionType.CALL else "PE"
            for k in strikes:
                tok_idx += 1
                cid = f"NIFTY{tag}{int(k)}{sfx}"
                c = OptionContract(
                    contract_id=cid,
                    underlying_asset_id="NIFTY",
                    option_type=opt_type,
                    strike_price=k,
                    expiration_date=exp,
                    exercise_style=ExerciseStyle.EUROPEAN,
                    settlement_type=settlement_type,
                    multiplier=multiplier,
                    currency="INR",
                )
                vol = (
                    Decimal("0.18") if opt_type == OptionType.PUT and k < spot else Decimal("0.15")
                )
                theo = calculate_bsm_price(
                    option_type=opt_type,
                    spot_price=spot,
                    strike_price=k,
                    time_to_expiration=tte,
                    risk_free_rate=Decimal("0.065"),
                    volatility=vol,
                ).theoretical_price
                mid = max(Decimal("5.0"), theo.quantize(Decimal("0.05")))
                half = max(Decimal("0.50"), (mid * Decimal("0.005")).quantize(Decimal("0.05")))
                bid = (mid - half).quantize(Decimal("0.05")) if bid_ask else None
                ask = (mid + half).quantize(Decimal("0.05")) if bid_ask else None
                entries.append(
                    OptionChainEntry(
                        contract=c,
                        quote=MarketQuote(
                            instrument_id=cid,
                            currency="INR",
                            bid=bid,
                            ask=ask,
                            bid_size=bid_size if bid_ask else None,
                            ask_size=ask_size if bid_ask else None,
                            last_price=mid,
                            quote_timestamp=ts,
                            source=source,
                            quality_status=DataQualityStatus.VALID,
                        ),
                        volume=Decimal("5000"),
                        open_interest=Decimal("25000"),
                    )
                )
                records.append(
                    CanonicalInstrumentRecord(
                        exchange="NSE",
                        segment="NSE_FO",
                        instrument_key=cid,
                        exchange_token=str(tok_idx),
                        trading_symbol=cid,
                        instrument_kind=InstrumentKind.OPTION,
                        underlying_symbol="NIFTY",
                        option_type=opt_type,
                        strike_price=k,
                        expiration_date=exp,
                        exercise_style=ExerciseStyle.EUROPEAN,
                        multiplier=multiplier,
                        tick_size=tick_size,
                        freeze_quantity=freeze_quantity,
                        currency="INR",
                        source_provider=source,
                    )
                )

    uq = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id="NIFTY",
            currency="INR",
            bid=spot - Decimal("1"),
            ask=spot + Decimal("1"),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
            last_price=spot,
            quote_timestamp=ts,
            source=source,
            quality_status=DataQualityStatus.VALID,
        ),
        volume=Decimal("250000"),
        retrieved_at=ts,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    snap = OptionChainSnapshot(
        underlying=asset,
        underlying_quote=uq,
        valuation_timestamp=ts,
        retrieved_at=ts,
        entries=tuple(entries),
        source=source,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    reg = InstrumentRegistry()
    reg.ingest(records)
    return snap, reg


def test_generate_all_supported_and_conditional_families_with_spread_margin_and_determinism() -> (
    None
):
    chain, reg = _build_chain_and_registry()
    ctx, universe = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg,
    )
    assert universe is not None

    supported_fams = (
        StrategyFamily.LONG_CALL,
        StrategyFamily.LONG_PUT,
        StrategyFamily.CASH_SECURED_PUT,
        StrategyFamily.BULL_CALL_SPREAD,
        StrategyFamily.BEAR_PUT_SPREAD,
        StrategyFamily.BULL_PUT_SPREAD,
        StrategyFamily.BEAR_CALL_SPREAD,
        StrategyFamily.LONG_STRADDLE,
        StrategyFamily.SHORT_STRADDLE,
        StrategyFamily.LONG_STRANGLE,
        StrategyFamily.SHORT_STRANGLE,
        StrategyFamily.IRON_CONDOR,
        StrategyFamily.IRON_BUTTERFLY,
        StrategyFamily.CALENDAR_SPREAD,
        StrategyFamily.DIAGONAL_SPREAD,
        StrategyFamily.COVERED_CALL,
        StrategyFamily.PROTECTIVE_PUT,
    )
    gen_cfg = StrategyGenerationConfig(
        allowed_families=supported_fams,
        allow_undefined_risk=True,
        allow_conditional_horizon_strategies=True,
        strike_selection=StrikeSelectionConfig(
            mode=StrikeSelectionMode.EXACT_STRIKE,
            exact_strikes=_STRIKES,
        ),
        expiry_selection=ExpirySelectionConfig(
            mode=ExpirySelectionMode.DTE_RANGE,
            min_dte_days=5,
            max_dte_days=90,
            max_horizon_days=20,
        ),
        max_relative_bid_ask_spread=Decimal("0.25"),
        available_capital_budget=Decimal("5000000"),
        existing_reserved_cash=Decimal("500000"),
        max_risk_per_trade=Decimal("2500000"),
        max_candidates_per_family=20,
        max_generated_candidates=400,
    )
    fee_reg = _fee_registry()
    margin_reg = _margin_registry()

    res1 = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=gen_cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
    )
    res2 = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=gen_cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
    )

    assert res1.result_checksum_sha256 == res2.result_checksum_sha256
    assert [c.candidate_id for c in res1.candidates] == [c.candidate_id for c in res2.candidates]
    assert res1.research_only is True and res1.live_trading_authorized is False
    assert res1.is_synthetic is False

    by_fam: dict[StrategyFamily, list[Any]] = {}
    for c in res1.candidates:
        by_fam.setdefault(c.family, []).append(c)

    # All 13 fully supported + 2 conditional strategies built cleanly
    for fam in supported_fams:
        if fam in (StrategyFamily.COVERED_CALL, StrategyFamily.PROTECTIVE_PUT):
            assert fam not in by_fam
        else:
            assert len(by_fam[fam]) >= 1

    # Covered Call & Protective Put explicitly rejected with UNSUPPORTED_STRATEGY_FAMILY
    unsup_rejs = [
        r
        for r in res1.rejections
        if r.reason_code == RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY
    ]
    assert {r.family for r in unsup_rejs} == {
        StrategyFamily.COVERED_CALL,
        StrategyFamily.PROTECTIVE_PUT,
    }

    # Defined debit spreads have spread_groups margin capped to 0
    bcs = by_fam[StrategyFamily.BULL_CALL_SPREAD][0]
    assert bcs.initial_margin_required == Decimal("0.00")
    assert bcs.net_initial_cash_flow < Decimal("0")
    assert bcs.capital_required == -bcs.net_initial_cash_flow

    # Iron Condor 4 legs packed in ONE group cleanly ordered K1 < K2 < K3 < K4
    ic = by_fam[StrategyFamily.IRON_CONDOR][0]
    assert len(ic.leg_specs) == 4
    ks_ic = [ls.strike_price for ls in ic.leg_specs]
    assert ks_ic[0] < ks_ic[1] < ks_ic[2] < ks_ic[3]
    assert len(ic.spread_groups) == 1 and len(ic.spread_groups[0][0]) == 4
    assert ic.initial_margin_required <= ic.spread_groups[0][1]

    # Iron Butterfly: K_wing_p < K_body == K_body < K_wing_c
    ib = by_fam[StrategyFamily.IRON_BUTTERFLY][0]
    assert len(ib.leg_specs) == 4
    ks_ib = [ls.strike_price for ls in ib.leg_specs]
    assert ks_ib[0] < ks_ib[1] == ks_ib[2] < ks_ib[3]

    # Calendar Spread: same strike, differing expiries, horizon <= front DTE
    cal = by_fam[StrategyFamily.CALENDAR_SPREAD][0]
    assert cal.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY
    assert cal.leg_specs[0].strike_price == cal.leg_specs[1].strike_price
    assert cal.leg_specs[0].expiration_date < cal.leg_specs[1].expiration_date
    assert cal.evaluation_horizon_days <= (cal.leg_specs[0].expiration_date - _T0.date()).days

    # CSP collateral exact verification
    csp_cand = by_fam[StrategyFamily.CASH_SECURED_PUT][0]
    assert csp_cand.csp_collateral is not None
    expected_notional = csp_cand.leg_specs[0].strike_price * Decimal("75")
    assert csp_cand.csp_collateral.contract_notional == expected_notional
    assert csp_cand.csp_collateral.gross_collateral_required == expected_notional
    assert csp_cand.csp_collateral.existing_reserved_cash == Decimal("500000")
    assert csp_cand.csp_collateral.available_eligible_cash == Decimal("4500000")
    assert csp_cand.capital_required == csp_cand.csp_collateral.capital_required


def test_csp_collateral_cash_reserve_limit_and_quantity_multiplier() -> None:
    chain, reg = _build_chain_and_registry(
        expiries=(_EXP1,), strikes=(Decimal("24000"),), multiplier=Decimal("50")
    )
    ctx, universe = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg,
    )
    assert universe is not None

    # 2 contracts * 50 * 24000 = 2,400,000 gross collateral
    # budget=2.5M, reserved=300k -> available_eligible_cash=2.2M < ~2.38M -> REJECT!
    tight_cfg = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.CASH_SECURED_PUT,),
        contract_quantity=Decimal("2"),
        available_capital_budget=Decimal("2500000"),
        existing_reserved_cash=Decimal("300000"),
        max_risk_per_trade=Decimal("2500000"),
        expiry_selection=ExpirySelectionConfig(min_dte_days=5, max_dte_days=60),
    )
    res_tight = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=tight_cfg,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_tight.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.EXCEEDS_CAPITAL_OR_MARGIN for r in res_tight.rejections
    )

    # With sufficient free cash (3,000,000 budget, 300,000 reserved -> 2,700,000 free) -> ACCEPT
    ok_cfg = tight_cfg.model_copy(
        update={
            "available_capital_budget": Decimal("3000000"),
            "max_risk_per_trade": Decimal("2700000"),
        }
    )
    res_ok = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=ok_cfg,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_ok.generated_candidate_count == 1
    c = res_ok.candidates[0]
    assert c.csp_collateral is not None
    assert c.csp_collateral.contract_notional == Decimal("2400000")
    assert c.csp_collateral.collateral_sufficiency_verified is True


def test_selection_modes_no_silent_substitution_and_deduplication() -> None:
    chain, reg = _build_chain_and_registry(expiries=(_EXP1, _EXP2))
    ctx, universe = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg,
    )
    assert universe is not None

    # EXACT_STRIKE missing strike 24100 NEVER substitutes nearest (24000)!
    miss_k_cfg = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.LONG_CALL,),
        strike_selection=StrikeSelectionConfig(
            mode=StrikeSelectionMode.EXACT_STRIKE,
            exact_strikes=(Decimal("24100"),),
        ),
        expiry_selection=ExpirySelectionConfig(
            mode=ExpirySelectionMode.EXACT_EXPIRY,
            exact_expiries=(_EXP1,),
        ),
        available_capital_budget=Decimal("1000000"),
        max_risk_per_trade=Decimal("500000"),
    )
    res_k = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=miss_k_cfg,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_k.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.MISSING_CONTRACT_SPECIFICATION
        for r in res_k.rejections
    )

    # EXACT_EXPIRY missing expiry never substitutes _EXP2!
    miss_exp = date(2026, 7, 30)
    miss_e_cfg = miss_k_cfg.model_copy(
        update={
            "strike_selection": StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE, exact_strikes=(Decimal("24000"),)
            ),
            "expiry_selection": ExpirySelectionConfig(
                mode=ExpirySelectionMode.EXACT_EXPIRY, exact_expiries=(miss_exp,)
            ),
        }
    )
    res_e = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=miss_e_cfg,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_e.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.INVALID_EXPIRY_HORIZON for r in res_e.rejections
    )

    # RELATIVE_TO_SPOT_PCT and MONEYNESS_BAND modes
    rel_cfg = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.LONG_CALL, StrategyFamily.BULL_CALL_SPREAD),
        strike_selection=StrikeSelectionConfig(
            mode=StrikeSelectionMode.RELATIVE_TO_SPOT_PCT,
            target_spot_offsets_pct=(Decimal("0"), Decimal("0.001"), Decimal("0.025")),
            max_strike_distance_pct=Decimal("0.05"),
        ),
        expiry_selection=ExpirySelectionConfig(
            mode=ExpirySelectionMode.EXACT_EXPIRY, exact_expiries=(_EXP1,)
        ),
        available_capital_budget=Decimal("1000000"),
        max_risk_per_trade=Decimal("500000"),
    )
    res_rel = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=rel_cfg,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_rel.generated_candidate_count >= 2

    band_cfg = rel_cfg.model_copy(
        update={
            "strike_selection": StrikeSelectionConfig(
                mode=StrikeSelectionMode.MONEYNESS_BAND,
                min_moneyness_ratio=Decimal("0.98"),
                max_moneyness_ratio=Decimal("1.02"),
            )
        }
    )
    res_band = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=band_cfg,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_band.generated_candidate_count >= 2
    assert all(
        Decimal("0.98") <= ls.strike_price / Decimal("24000") <= Decimal("1.02")
        for cand in res_band.candidates
        for ls in cand.leg_specs
    )


def test_quote_rejections_resource_limits_provenance_and_ast_boundaries() -> None:
    # 1. Missing bid/ask rejected cleanly in LIVE / strict L1
    chain_nobid, reg = _build_chain_and_registry(expiries=(_EXP1,), bid_ask=False)
    ctx_nb, univ_nb = build_market_context(
        chain_nobid.underlying_quote,
        chain_nobid,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        instrument_registry=reg,
    )
    assert univ_nb is not None
    cfg_l1 = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.LONG_CALL,),
        available_capital_budget=Decimal("1000000"),
        max_risk_per_trade=Decimal("500000"),
        expiry_selection=ExpirySelectionConfig(min_dte_days=5, max_dte_days=60),
    )
    res_nb = generate_strategy_candidates(
        ctx_nb,
        univ_nb,
        generation_config=cfg_l1,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_nb.generated_candidate_count == 0
    assert any(
        r.reason_code
        in (
            RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY,
            RejectionReasonCode.MISSING_OR_ONE_SIDED_QUOTE,
        )
        for r in res_nb.rejections
    )

    # 2. Physical expiry week blocking + missing schedule rejection + freeze cap + resource cap
    phys_ts = datetime(2026, 5, 26, 10, 0, tzinfo=UTC)
    chain_phys, reg_phys = _build_chain_and_registry(
        ts=phys_ts,
        expiries=(_EXP1,),
        settlement_type=SettlementType.PHYSICAL,
        freeze_quantity=Decimal("1"),
    )
    ctx_phys, univ_phys = build_market_context(
        chain_phys.underlying_quote,
        chain_phys,
        as_of_utc=phys_ts,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg_phys,
    )
    assert univ_phys is not None
    cfg_phys = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.LONG_CALL,),
        available_capital_budget=Decimal("1000000"),
        max_risk_per_trade=Decimal("500000"),
        expiry_selection=ExpirySelectionConfig(
            min_dte_days=1, max_dte_days=30, physical_expiry_week_min_dte=5
        ),
    )
    res_phys = generate_strategy_candidates(
        ctx_phys,
        univ_phys,
        generation_config=cfg_phys,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_phys.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.PHYSICAL_EXPIRY_WEEK_BLOCKED
        for r in res_phys.rejections
    )

    # Missing fee schedule -> MISSING_FEE_OR_MARGIN_SCHEDULE
    chain_good, reg_good = _build_chain_and_registry(freeze_quantity=Decimal("1"))
    ctx_good, univ_good = build_market_context(
        chain_good.underlying_quote,
        chain_good,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg_good,
    )
    assert univ_good is not None
    empty_fees = VersionedFeeScheduleRegistry([])
    res_nofee = generate_strategy_candidates(
        ctx_good,
        univ_good,
        generation_config=cfg_l1,
        fee_registry=empty_fees,
        margin_registry=_margin_registry(),
    )
    assert res_nofee.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.MISSING_FEE_OR_MARGIN_SCHEDULE
        for r in res_nofee.rejections
    )

    # Freeze quantity exceeded -> RESOURCE_LIMIT_REACHED
    res_freeze = generate_strategy_candidates(
        ctx_good,
        univ_good,
        generation_config=cfg_l1.model_copy(update={"contract_quantity": Decimal("2")}),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_freeze.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.RESOURCE_LIMIT_REACHED for r in res_freeze.rejections
    )

    # Resource limit truncation vs fail_on_resource_limit=True
    cfg_cap = cfg_l1.model_copy(
        update={
            "allowed_families": (StrategyFamily.LONG_CALL, StrategyFamily.BULL_CALL_SPREAD),
            "expiry_selection": ExpirySelectionConfig(min_dte_days=5, max_dte_days=90),
            "max_generated_candidates": 2,
            "max_candidates_per_family": 2,
        }
    )
    res_trunc = generate_strategy_candidates(
        ctx_good,
        univ_good,
        generation_config=cfg_cap,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_trunc.was_truncated_by_resource_limit is True
    assert res_trunc.is_complete is False
    assert res_trunc.resource_limit_reason is not None
    assert res_trunc.generated_candidate_count == 2

    with pytest.raises(StrategyResourceLimitError):
        generate_strategy_candidates(
            ctx_good,
            univ_good,
            generation_config=cfg_cap.model_copy(update={"fail_on_resource_limit": True}),
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )

    # Calendar / Diagonal invalid horizon (> front DTE) rejected
    cal_bad_cfg = cfg_l1.model_copy(
        update={
            "allowed_families": (StrategyFamily.CALENDAR_SPREAD,),
            "expiry_selection": ExpirySelectionConfig(
                mode=ExpirySelectionMode.HORIZON_BOUNDED,
                min_dte_days=5,
                max_dte_days=90,
                max_horizon_days=40,
            ),
        }
    )
    res_cal_bad = generate_strategy_candidates(
        ctx_good,
        univ_good,
        generation_config=cal_bad_cfg,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_cal_bad.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.INVALID_EXPIRY_HORIZON for r in res_cal_bad.rejections
    )

    # Tampered universe checksum, synthetic in LIVE/HISTORICAL_BACKTEST, blocked context
    with pytest.raises(StrategyDataProvenanceError):
        generate_strategy_candidates(
            ctx_good,
            univ_good.model_copy(update={"universe_checksum_sha256": "0" * 64}),
            generation_config=cfg_l1,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )

    chain_synth, reg_s = _build_chain_and_registry(source="MockNSEFeed")
    ctx_syn_bt, univ_syn_bt = build_market_context(
        chain_synth.underlying_quote,
        chain_synth,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        instrument_registry=reg_s,
    )
    assert univ_syn_bt is not None
    res_bt_blk = generate_strategy_candidates(
        ctx_syn_bt,
        univ_syn_bt,
        generation_config=cfg_l1,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_bt_blk.generated_candidate_count == 0
    assert res_bt_blk.rejections[0].reason_code == RejectionReasonCode.SYNTHETIC_DATA_BLOCKED

    # Stale chain context -> INVALID_MARKET_CONTEXT (or raises if fail_on_ineligible)
    chain_stale, reg_stale = _build_chain_and_registry(ts=_T0 - timedelta(hours=2))
    ctx_stale, _ = build_market_context(
        chain_stale.underlying_quote,
        chain_stale,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg_stale,
    )
    res_ctx_bad = generate_strategy_candidates(
        ctx_stale,
        univ_good.model_copy(
            update={"universe_checksum_sha256": ctx_stale.option_chain_digest_sha256 or ("a" * 64)}
        ),
        generation_config=cfg_l1,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_ctx_bad.generated_candidate_count == 0
    assert res_ctx_bad.rejections[0].reason_code == RejectionReasonCode.INVALID_MARKET_CONTEXT
    with pytest.raises(StrategyEligibilityError):
        generate_strategy_candidates(
            ctx_stale,
            univ_good.model_copy(
                update={
                    "universe_checksum_sha256": ctx_stale.option_chain_digest_sha256 or ("a" * 64)
                }
            ),
            generation_config=cfg_l1.model_copy(update={"fail_on_ineligible_context": True}),
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )

    # AST dependency & zero wall-clock check on Stage 12.3 files
    repo_root = Path(__file__).resolve().parents[2]
    for fname in ("universe.py", "generator.py"):
        src = (repo_root / "strategy" / fname).read_text(encoding="utf-8")
        assert "datetime.now" not in src
        assert "date.today" not in src
        assert "time.time(" not in src
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                root_pkg = node.module.split(".", 1)[0]
                assert root_pkg not in {"app", "numpy", "scipy", "pandas", "sklearn"}
    with pytest.raises(StrategyContextError):
        generate_strategy_candidates(
            ctx_good,
            univ_good.model_copy(update={"valuation_timestamp": _T0 + timedelta(seconds=1)}),
            generation_config=cfg_l1,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )


def test_audit_1b_generator_edge_cases_grades_slicing_selection_and_limits() -> None:
    # 1. Runtime type checks & universe/context consistency guards (risk_free_rate & future quote)
    chain, reg = _build_chain_and_registry(expiries=(_EXP1,))
    ctx, universe = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg,
    )
    assert universe is not None
    cfg_call = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.LONG_CALL,),
        strike_selection=StrikeSelectionConfig(mode=StrikeSelectionMode.NEAREST_ELIGIBLE),
        available_capital_budget=Decimal("5000000"),
        max_risk_per_trade=Decimal("2000000"),
    )
    with pytest.raises(StrategyValidationError):
        generate_strategy_candidates(
            "bad_ctx",  # type: ignore[arg-type]
            universe,
            generation_config=cfg_call,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )
    with pytest.raises(StrategyValidationError):
        generate_strategy_candidates(
            ctx,
            "bad_univ",  # type: ignore[arg-type]
            generation_config=cfg_call,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )
    with pytest.raises(StrategyContextError):
        generate_strategy_candidates(
            ctx,
            universe.model_copy(update={"risk_free_rate": Decimal("0.07")}),
            generation_config=cfg_call,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )
    with pytest.raises(StrategyContextError):
        generate_strategy_candidates(
            ctx,
            universe.model_copy(update={"retrieved_at": _T0 + timedelta(seconds=1)}),
            generation_config=cfg_call,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )

    # 2. High #1 & M3 & M2: BRONZE grade, RECONSTRUCTED in BACKTEST -> THEORETICAL_BSM
    # & blocked in LIVE, inactive status & non-REGULAR session_status enforcement
    hist_chain_asset = _asset()
    hist_prov_obs = HistoricalDataProvenance(
        data_origin=DataOrigin.OBSERVED,
        source="nse_hist",
    )
    hist_prov_rec = HistoricalDataProvenance(
        data_origin=DataOrigin.RECONSTRUCTED,
        source="nse_rec",
    )
    h_uquote = HistoricalUnderlyingObservation(
        underlying_id="NIFTY",
        price=Decimal("24000"),
        volume=Decimal("10000"),
        currency="INR",
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        session_status=TradingSessionStatus.REGULAR,
        quality_status=DataQualityStatus.VALID,
        provenance=hist_prov_obs,
    )

    def _hist_contract_and_rec(
        cid: str,
        *,
        strike: Decimal = Decimal("24000"),
        opt_type: OptionType = OptionType.CALL,
        exp: date = _EXP1,
        ex_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
        sett: SettlementType = SettlementType.CASH,
        status: InstrumentStatus = InstrumentStatus.ACTIVE,
        tick_size: Decimal | None = Decimal("0.05"),
        freeze_quantity: Decimal | None = Decimal("25"),
    ) -> tuple[HistoricalOptionContract, CanonicalInstrumentRecord]:
        ver = HistoricalInstrumentVersion(
            canonical_instrument_id=cid,
            underlying_id="NIFTY",
            exchange="NSE",
            segment="NSE_FO",
            instrument_kind=InstrumentKind.OPTION,
            trading_symbol=cid,
            currency="INR",
            tick_size=tick_size,
            freeze_quantity=freeze_quantity,
            status=status,
            effective_from_utc=datetime(2026, 4, 1, 3, 45, tzinfo=UTC),
            available_at_utc=datetime(2026, 4, 1, 3, 45, tzinfo=UTC),
            multiplier=Decimal("75"),
            source_provider="nse_hist",
        )
        hc = HistoricalOptionContract(
            instrument=ver,
            underlying_instrument_id="NIFTY",
            option_type=opt_type,
            strike_price=strike,
            expiration_date=exp,
            exercise_style=ex_style,
            settlement_type=sett,
            lot_size=Decimal("75"),
            contract_multiplier=Decimal("75"),
            expiry_cadence=ExpiryCadence.MONTHLY,
            currency="INR",
            listed_at_utc=datetime(2026, 4, 1, 3, 45, tzinfo=UTC),
        )
        rec = CanonicalInstrumentRecord(
            exchange="NSE",
            segment="NSE_FO",
            instrument_key=cid,
            exchange_token=str(abs(hash(cid)) % 90000 + 10000),
            trading_symbol=cid,
            instrument_kind=InstrumentKind.OPTION,
            underlying_symbol="NIFTY",
            option_type=opt_type,
            strike_price=strike,
            expiration_date=exp,
            exercise_style=ex_style,
            multiplier=Decimal("75"),
            tick_size=tick_size,
            freeze_quantity=freeze_quantity,
            status=status,
            currency="INR",
            source_provider="nse_hist",
        )
        return hc, rec

    def _hist_quote(
        cid: str,
        *,
        strike: Decimal,
        sess: TradingSessionStatus = TradingSessionStatus.REGULAR,
        prov: HistoricalDataProvenance = hist_prov_rec,
        ts: datetime = _T0,
    ) -> HistoricalOptionQuote:
        tte = Decimal((_EXP1 - ts.date()).days) / Decimal("365")
        mid = calculate_bsm_price(
            option_type=OptionType.CALL,
            spot_price=Decimal("24000"),
            strike_price=strike,
            time_to_expiration=tte,
            risk_free_rate=Decimal("0.065"),
            volatility=Decimal("0.15"),
        ).theoretical_price.quantize(Decimal("0.05"))
        bid = (mid - Decimal("1.00")).quantize(Decimal("0.05"))
        ask = (mid + Decimal("1.00")).quantize(Decimal("0.05"))
        return HistoricalOptionQuote(
            canonical_instrument_id=cid,
            currency="INR",
            quote_timestamp_utc=ts,
            observation_timestamp_utc=ts,
            available_at_utc=ts,
            bid=bid,
            ask=ask,
            last_price=mid,
            bid_size=Decimal("50"),
            ask_size=Decimal("50"),
            volume=Decimal("5000"),
            open_interest=Decimal("20000"),
            session_status=sess,
            quality_status=DataQualityStatus.VALID,
            provenance=prov,
        )

    hc_bronze, rec_bronze = _hist_contract_and_rec(
        "NIFTY28MAY2624000CE_BRZ", strike=Decimal("24000")
    )
    hq_bronze = _hist_quote("NIFTY28MAY2624000CE_BRZ", strike=Decimal("24000"), prov=hist_prov_rec)
    hc_susp, rec_susp = _hist_contract_and_rec(
        "NIFTY28MAY2624300CE_SUSP", strike=Decimal("24300"), status=InstrumentStatus.SUSPENDED
    )
    hq_susp = _hist_quote("NIFTY28MAY2624300CE_SUSP", strike=Decimal("24300"), prov=hist_prov_obs)
    hc_pre, rec_pre = _hist_contract_and_rec("NIFTY28MAY2624600CE_PRE", strike=Decimal("24600"))
    hq_pre = _hist_quote(
        "NIFTY28MAY2624600CE_PRE",
        strike=Decimal("24600"),
        prov=hist_prov_obs,
        sess=TradingSessionStatus.PRE_MARKET,
    )
    hc_amer, rec_amer = _hist_contract_and_rec(
        "NIFTY28MAY2623700CE_AMER", strike=Decimal("23700"), ex_style=ExerciseStyle.AMERICAN
    )
    hq_amer = _hist_quote("NIFTY28MAY2623700CE_AMER", strike=Decimal("23700"), prov=hist_prov_obs)

    hreg = InstrumentRegistry()
    hreg.ingest([rec_bronze, rec_susp, rec_pre, rec_amer])
    hchain = HistoricalOptionChainSnapshot(
        snapshot_id="hchain_1",
        underlying=h_uquote,
        quotes=(hq_bronze, hq_susp, hq_pre, hq_amer),
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        source="nse_hist",
    )
    ctx_hist, univ_hist = build_market_context(
        h_uquote,
        hchain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        underlying_asset=hist_chain_asset,
        historical_contracts={
            hc_bronze.canonical_contract_id: hc_bronze,
            hc_susp.canonical_contract_id: hc_susp,
            hc_pre.canonical_contract_id: hc_pre,
            hc_amer.canonical_contract_id: hc_amer,
        },
        instrument_registry=hreg,
    )
    assert univ_hist is not None
    # Mark BRONZE quote_grade explicitly to verify BRONZE handling in _GRADE_RANK
    univ_hist_brz_entries = tuple(
        entry.model_copy(update={"quote_grade": HistoricalDataGrade.BRONZE})
        if entry.contract.contract_id == "NIFTY28MAY2624000CE_BRZ"
        else entry
        for entry in univ_hist.entries
    )
    univ_hist = univ_hist.model_copy(update={"entries": univ_hist_brz_entries})
    cfg_hist = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.LONG_CALL,),
        strike_selection=StrikeSelectionConfig(
            mode=StrikeSelectionMode.NEAREST_ELIGIBLE,
            min_quote_grade=HistoricalDataGrade.BRONZE,
            target_spot_offsets_pct=(Decimal("0"),),
        ),
        execution_policy=ExecutionPolicyConfig(
            min_execution_grade=HistoricalDataGrade.BRONZE,
            allow_non_observed_origin=True,
        ),
        available_capital_budget=Decimal("5000000"),
        max_risk_per_trade=Decimal("2000000"),
    )
    # Medium #4: caller Decimal trap / low precision isolated via calculation_decimal_context()
    with decimal.localcontext() as caller_ctx:
        caller_ctx.prec = 4
        caller_ctx.traps[decimal.Inexact] = True
        res_hist = generate_strategy_candidates(
            ctx_hist,
            univ_hist,
            generation_config=cfg_hist,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )
    assert res_hist.generated_candidate_count == 1
    assert res_hist.candidates[0].leg_specs[0].contract_id == "NIFTY28MAY2624000CE_BRZ"
    assert (
        res_hist.candidates[0].leg_specs[0].epistemic_origin == EpistemicOriginTag.THEORETICAL_BSM
    )
    rej_reasons_h = {r.candidate_id: r.reason_code for r in res_hist.rejections}
    assert rej_reasons_h["NIFTY28MAY2624300CE_SUSP"] == RejectionReasonCode.STALE_MARKET_DATA
    assert rej_reasons_h["NIFTY28MAY2624600CE_PRE"] == RejectionReasonCode.STALE_MARKET_DATA
    assert (
        rej_reasons_h["NIFTY28MAY2623700CE_AMER"] == RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY
    )

    # MISSING_SETTLEMENT_TYPE tested via OptionChainSnapshot settlement_type=None
    chain_nosett, reg_ns = _build_chain_and_registry(expiries=(_EXP1,), settlement_type=None)
    ctx_ns, univ_ns = build_market_context(
        chain_nosett.underlying_quote,
        chain_nosett,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg_ns,
    )
    if univ_ns is not None and ctx_ns.eligibility.is_eligible_for_recommendation_generation:
        res_ns = generate_strategy_candidates(
            ctx_ns,
            univ_ns,
            generation_config=cfg_call,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )
        assert res_ns.generated_candidate_count == 0
        assert all(
            r.reason_code == RejectionReasonCode.MISSING_SETTLEMENT_TYPE for r in res_ns.rejections
        )

    # LIVE_ANALYTICAL rejects RECONSTRUCTED origin even if allow_non_observed_origin=True
    ctx_live_h, univ_live_h = build_market_context(
        h_uquote,
        hchain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        underlying_asset=hist_chain_asset,
        historical_contracts={
            hc_bronze.canonical_contract_id: hc_bronze,
            hc_susp.canonical_contract_id: hc_susp,
            hc_pre.canonical_contract_id: hc_pre,
            hc_amer.canonical_contract_id: hc_amer,
        },
        instrument_registry=hreg,
    )
    if univ_live_h is not None and ctx_live_h.eligibility.is_eligible_for_recommendation_generation:
        res_live_rec = generate_strategy_candidates(
            ctx_live_h,
            univ_live_h,
            generation_config=cfg_hist,
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )
        assert not any(
            c.leg_specs[0].contract_id == "NIFTY28MAY2624000CE_BRZ" for c in res_live_rec.candidates
        )

    # 3. Medium #7: SLICE_INTO_CHILD_ORDERS brokerage scaling vs REJECT_ABOVE_FREEZE
    chain_deep, reg_deep = _build_chain_and_registry(
        expiries=(_EXP1,),
        bid_size=Decimal("200"),
        ask_size=Decimal("200"),
        freeze_quantity=Decimal("25"),
    )
    ctx_deep, univ_deep = build_market_context(
        chain_deep.underlying_quote,
        chain_deep,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg_deep,
    )
    assert univ_deep is not None
    cfg_slice = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.LONG_CALL,),
        contract_quantity=Decimal("60"),  # freeze_quantity=25 -> 3 slices: 25 + 25 + 10
        strike_selection=StrikeSelectionConfig(
            mode=StrikeSelectionMode.EXACT_STRIKE,
            exact_strikes=(Decimal("24000"),),
        ),
        expiry_selection=ExpirySelectionConfig(
            mode=ExpirySelectionMode.HORIZON_BOUNDED,
            min_dte_days=5,
            max_dte_days=45,
            max_horizon_days=14,
        ),
        execution_policy=ExecutionPolicyConfig(
            freeze_policy=FreezeQuantityPolicy.SLICE_INTO_CHILD_ORDERS,
        ),
        max_relative_bid_ask_spread=Decimal("0.25"),
        available_capital_budget=Decimal("10000000"),
        max_risk_per_trade=Decimal("5000000"),
    )
    res_slice = generate_strategy_candidates(
        ctx_deep,
        univ_deep,
        generation_config=cfg_slice,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_slice.generated_candidate_count == 1
    assert res_slice.candidates[0].leg_specs[0].entry_transaction_cost.brokerage == Decimal("60.00")
    # Medium #6: HORIZON_BOUNDED sets eval_horizon = max_horizon_days (14) on same-expiry LONG_CALL
    assert res_slice.candidates[0].evaluation_horizon_days == 14

    res_freeze_rej = generate_strategy_candidates(
        ctx_deep,
        univ_deep,
        generation_config=cfg_slice.model_copy(
            update={
                "execution_policy": ExecutionPolicyConfig(
                    freeze_policy=FreezeQuantityPolicy.REJECT_ABOVE_FREEZE
                )
            }
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_freeze_rej.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.RESOURCE_LIMIT_REACHED
        for r in res_freeze_rej.rejections
    )

    # Medium #6: EXACT_EXPIRY beyond max_dte_days (EXP2=55d > default max_dte_days=45)
    chain2, reg2 = _build_chain_and_registry(expiries=(_EXP2,))
    ctx2, univ2 = build_market_context(
        chain2.underlying_quote,
        chain2,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg2,
    )
    assert univ2 is not None
    res_exact_far = generate_strategy_candidates(
        ctx2,
        univ2,
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("24000"),),
            ),
            expiry_selection=ExpirySelectionConfig(
                mode=ExpirySelectionMode.EXACT_EXPIRY,
                exact_expiries=(_EXP2,),
            ),
            max_relative_bid_ask_spread=Decimal("0.25"),
            available_capital_budget=Decimal("5000000"),
            max_risk_per_trade=Decimal("2000000"),
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_exact_far.generated_candidate_count == 1
    assert res_exact_far.candidates[0].leg_specs[0].expiration_date == _EXP2

    # 4. Missing tick_size & missing segment/registry
    chain_notick, reg_notick = _build_chain_and_registry(expiries=(_EXP1,), tick_size=None)
    ctx_nt, univ_nt = build_market_context(
        chain_notick.underlying_quote,
        chain_notick,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg_notick,
    )
    assert univ_nt is not None
    res_nt = generate_strategy_candidates(
        ctx_nt,
        univ_nt,
        generation_config=cfg_call,
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_nt.generated_candidate_count == 0
    assert all(
        r.reason_code == RejectionReasonCode.MISSING_CONTRACT_SPECIFICATION
        for r in res_nt.rejections
    )

    # Medium #5: Crossed credit spread rejected; resource limit fail_on_resource_limit raises
    res_limit = generate_strategy_candidates(
        ctx,
        universe,
        generation_config=cfg_call.model_copy(update={"max_combinations_examined": 1}),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_limit.was_truncated_by_resource_limit is True and not res_limit.is_complete
    with pytest.raises(StrategyResourceLimitError):
        generate_strategy_candidates(
            ctx,
            universe,
            generation_config=cfg_call.model_copy(
                update={"max_combinations_examined": 1, "fail_on_resource_limit": True}
            ),
            fee_registry=_fee_registry(),
            margin_registry=_margin_registry(),
        )

    # Inverted credit spread check: craft a synthetic 2-put universe with crossed credit
    c_p23700 = OptionContract(
        contract_id="NIFTY28MAY2623700PE",
        underlying_asset_id="NIFTY",
        option_type=OptionType.PUT,
        strike_price=Decimal("23700"),
        expiration_date=_EXP1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("75"),
        currency="INR",
    )
    c_p24000 = OptionContract(
        contract_id="NIFTY28MAY2624000PE",
        underlying_asset_id="NIFTY",
        option_type=OptionType.PUT,
        strike_price=Decimal("24000"),
        expiration_date=_EXP1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("75"),
        currency="INR",
    )
    bad_cred_chain = chain.model_copy(
        update={
            "entries": (
                OptionChainEntry(
                    contract=c_p23700,
                    quote=MarketQuote(
                        instrument_id=c_p23700.contract_id,
                        currency="INR",
                        bid=Decimal("300"),
                        ask=Decimal("305"),
                        bid_size=Decimal("50"),
                        ask_size=Decimal("50"),
                        last_price=Decimal("302"),
                        quote_timestamp=_T0,
                        source="nse_live_l1",
                        quality_status=DataQualityStatus.VALID,
                    ),
                    volume=Decimal("5000"),
                    open_interest=Decimal("20000"),
                ),
                OptionChainEntry(
                    contract=c_p24000,
                    quote=MarketQuote(
                        instrument_id=c_p24000.contract_id,
                        currency="INR",
                        bid=Decimal("100"),
                        ask=Decimal("105"),
                        bid_size=Decimal("50"),
                        ask_size=Decimal("50"),
                        last_price=Decimal("102"),
                        quote_timestamp=_T0,
                        source="nse_live_l1",
                        quality_status=DataQualityStatus.VALID,
                    ),
                    volume=Decimal("5000"),
                    open_interest=Decimal("20000"),
                ),
            ),
        }
    )
    ctx_bc, univ_bc = build_market_context(
        bad_cred_chain.underlying_quote,
        bad_cred_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=reg,
    )
    assert univ_bc is not None
    res_bc = generate_strategy_candidates(
        ctx_bc,
        univ_bc,
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.BULL_PUT_SPREAD,),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("23700"), Decimal("24000")),
            ),
            available_capital_budget=Decimal("5000000"),
            max_risk_per_trade=Decimal("2000000"),
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_bc.generated_candidate_count == 0
    assert any(
        r.reason_code == RejectionReasonCode.INVALID_STRIKE_STRUCTURE for r in res_bc.rejections
    )

    # Low #8: Duplicate contract at identical (exp, opt_type, strike) triggers DUPLICATE_CANDIDATE
    c_dup = OptionContract(
        contract_id="NIFTY28MAY2623700PE_ALT",
        underlying_asset_id="NIFTY",
        option_type=OptionType.PUT,
        strike_price=Decimal("23700"),
        expiration_date=_EXP1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("75"),
        currency="INR",
    )
    dup_chain = chain.model_copy(
        update={
            "entries": (
                bad_cred_chain.entries[0],
                OptionChainEntry(
                    contract=c_dup,
                    quote=bad_cred_chain.entries[0].quote.model_copy(
                        update={"instrument_id": c_dup.contract_id}
                    ),
                    volume=Decimal("5000"),
                    open_interest=Decimal("20000"),
                ),
            ),
        }
    )
    ctx_dup, univ_dup = build_market_context(
        dup_chain.underlying_quote,
        dup_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
    )
    assert univ_dup is not None
    res_dup_k = generate_strategy_candidates(
        ctx_dup,
        univ_dup,
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_PUT,),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("23700"),),
            ),
            default_segment="NSE_FO",
            default_tick_size=Decimal("0.05"),
            available_capital_budget=Decimal("5000000"),
            max_risk_per_trade=Decimal("2000000"),
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_dup_k.generated_candidate_count == 1
    assert any(
        r.reason_code == RejectionReasonCode.DUPLICATE_CANDIDATE for r in res_dup_k.rejections
    )

    # WARN_WIDE_SPREAD (> 5% spread within max cap) & PASS_ESTIMATED_VOLUME (no top-of-book size)
    c_wide = OptionContract(
        contract_id="NIFTY28MAY2624000CE_WIDE",
        underlying_asset_id="NIFTY",
        option_type=OptionType.CALL,
        strike_price=Decimal("24000"),
        expiration_date=_EXP1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("75"),
        currency="INR",
    )
    wide_chain = chain.model_copy(
        update={
            "entries": (
                OptionChainEntry(
                    contract=c_wide,
                    quote=MarketQuote(
                        instrument_id=c_wide.contract_id,
                        currency="INR",
                        bid=Decimal("90"),
                        ask=Decimal("100"),  # ~10.5% spread > 5%, <= 20%
                        bid_size=None,
                        ask_size=None,
                        last_price=Decimal("95"),
                        quote_timestamp=_T0,
                        source="nse_live_l1",
                        quality_status=DataQualityStatus.VALID,
                    ),
                    volume=Decimal("5000"),
                    open_interest=Decimal("20000"),
                ),
            ),
        }
    )
    ctx_w, univ_w = build_market_context(
        wide_chain.underlying_quote,
        wide_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
    )
    assert univ_w is not None
    res_est_vol = generate_strategy_candidates(
        ctx_w,
        univ_w,
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("24000"),),
            ),
            execution_policy=ExecutionPolicyConfig(allow_estimated_liquidity=True),
            default_segment="NSE_FO",
            default_tick_size=Decimal("0.05"),
            max_relative_bid_ask_spread=Decimal("0.20"),
            available_capital_budget=Decimal("5000000"),
            max_risk_per_trade=Decimal("2000000"),
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_est_vol.generated_candidate_count == 1
    assert (
        res_est_vol.candidates[0].liquidity_status
        == LiquidityAssessmentStatus.PASS_ESTIMATED_VOLUME
    )

    wide_l1_chain = chain.model_copy(
        update={
            "entries": (
                wide_chain.entries[0].model_copy(
                    update={
                        "quote": wide_chain.entries[0].quote.model_copy(
                            update={"bid_size": Decimal("50"), "ask_size": Decimal("50")}
                        )
                    }
                ),
            )
        }
    )
    ctx_wl1, univ_wl1 = build_market_context(
        wide_l1_chain.underlying_quote,
        wide_l1_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
    )
    assert univ_wl1 is not None
    res_wide = generate_strategy_candidates(
        ctx_wl1,
        univ_wl1,
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("24000"),),
            ),
            default_segment="NSE_FO",
            default_tick_size=Decimal("0.05"),
            max_relative_bid_ask_spread=Decimal("0.20"),
            available_capital_budget=Decimal("5000000"),
            max_risk_per_trade=Decimal("2000000"),
        ),
        fee_registry=_fee_registry(),
        margin_registry=_margin_registry(),
    )
    assert res_wide.generated_candidate_count == 1
    assert res_wide.candidates[0].liquidity_status == LiquidityAssessmentStatus.WARN_WIDE_SPREAD

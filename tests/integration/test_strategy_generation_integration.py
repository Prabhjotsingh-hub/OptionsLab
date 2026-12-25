"""End-to-end Stage 12.3 integration test (Phases 7/10 + Stage 12.2 -> Stage 12.3 Generator)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import BrokeragePricingKind
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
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
from market_data.historical.calendars import build_nse_default_session_calendar
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentRegistry
from market_data.policies import StalenessPolicy
from strategy.context import build_market_context
from strategy.enums import (
    EpistemicOriginTag,
    ExpirySelectionMode,
    OperatingMode,
    RejectionReasonCode,
    StrategyFamily,
    StrikeSelectionMode,
)
from strategy.generator import generate_strategy_candidates
from strategy.models import (
    ExpirySelectionConfig,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrikeSelectionConfig,
)


def test_end_to_end_context_to_candidate_generation_pipeline() -> None:
    as_of = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    exp1 = date(2026, 5, 28)
    exp2 = date(2026, 6, 25)
    spot = Decimal("24000")
    rate = Decimal("0.065")
    asset = UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )

    entries: list[OptionChainEntry] = []
    recs: list[CanonicalInstrumentRecord] = []
    tok = 70000
    for exp in (exp1, exp2):
        tte = Decimal((exp - as_of.date()).days) / Decimal("365")
        tag = exp.strftime("%d%b%y").upper()
        for opt_type in (OptionType.CALL, OptionType.PUT):
            sfx = "CE" if opt_type == OptionType.CALL else "PE"
            for strike in (Decimal("23500"), Decimal("24000"), Decimal("24500")):
                tok += 1
                cid = f"NIFTY{tag}{int(strike)}{sfx}"
                c = OptionContract(
                    contract_id=cid,
                    underlying_asset_id="NIFTY",
                    option_type=opt_type,
                    strike_price=strike,
                    expiration_date=exp,
                    exercise_style=ExerciseStyle.EUROPEAN,
                    settlement_type=SettlementType.CASH,
                    multiplier=Decimal("75"),
                    currency="INR",
                )
                theo = calculate_bsm_price(
                    option_type=opt_type,
                    spot_price=spot,
                    strike_price=strike,
                    time_to_expiration=tte,
                    risk_free_rate=rate,
                    volatility=Decimal("0.16"),
                ).theoretical_price
                mid = max(Decimal("5.0"), theo.quantize(Decimal("0.05")))
                entries.append(
                    OptionChainEntry(
                        contract=c,
                        quote=MarketQuote(
                            instrument_id=cid,
                            currency="INR",
                            bid=(mid - Decimal("1.0")).quantize(Decimal("0.05")),
                            ask=(mid + Decimal("1.0")).quantize(Decimal("0.05")),
                            bid_size=Decimal("100"),
                            ask_size=Decimal("100"),
                            last_price=mid,
                            quote_timestamp=as_of,
                            source="nse_feed_l1",
                            quality_status=DataQualityStatus.VALID,
                        ),
                        volume=Decimal("8000"),
                        open_interest=Decimal("40000"),
                    )
                )
                recs.append(
                    CanonicalInstrumentRecord(
                        exchange="NSE",
                        segment="NSE_FO",
                        instrument_key=cid,
                        exchange_token=str(tok),
                        trading_symbol=cid,
                        instrument_kind=InstrumentKind.OPTION,
                        underlying_symbol="NIFTY",
                        option_type=opt_type,
                        strike_price=strike,
                        expiration_date=exp,
                        exercise_style=ExerciseStyle.EUROPEAN,
                        multiplier=Decimal("75"),
                        tick_size=Decimal("0.05"),
                        freeze_quantity=Decimal("20"),
                        currency="INR",
                        source_provider="nse_master",
                    )
                )

    uq = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id="NIFTY",
            currency="INR",
            bid=Decimal("23999"),
            ask=Decimal("24001"),
            bid_size=Decimal("200"),
            ask_size=Decimal("200"),
            last_price=spot,
            quote_timestamp=as_of,
            source="nse_feed_l1",
            quality_status=DataQualityStatus.VALID,
        ),
        volume=Decimal("500000"),
        retrieved_at=as_of,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    chain = OptionChainSnapshot(
        underlying=asset,
        underlying_quote=uq,
        valuation_timestamp=as_of,
        retrieved_at=as_of,
        entries=tuple(entries),
        source="nse_feed_l1",
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    registry = InstrumentRegistry()
    registry.ingest(recs)

    ctx, univ = build_market_context(
        uq,
        chain,
        as_of_utc=as_of,
        risk_free_rate=rate,
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        ),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        instrument_registry=registry,
        calendar=build_nse_default_session_calendar(),
    )
    assert univ is not None

    fees = VersionedFeeScheduleRegistry(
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
    margins = VersionedMarginScheduleRegistry(
        [
            MarginScheduleConfig(
                schedule_id="margin_nse_fo_2026",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_or_research_label="test_margin",
                short_option_initial_spot_notional_pct=Decimal("0.15"),
                short_option_maintenance_pct=Decimal("0.12"),
                short_otm_floor_pct=Decimal("0.05"),
                defined_risk_spread_cap_enabled=True,
            )
        ]
    )

    cfg = StrategyGenerationConfig(
        allowed_families=(
            StrategyFamily.BULL_CALL_SPREAD,
            StrategyFamily.IRON_CONDOR,
            StrategyFamily.CASH_SECURED_PUT,
            StrategyFamily.CALENDAR_SPREAD,
            StrategyFamily.COVERED_CALL,
        ),
        strike_selection=StrikeSelectionConfig(
            mode=StrikeSelectionMode.EXACT_STRIKE,
            exact_strikes=(Decimal("23500"), Decimal("24000"), Decimal("24500")),
        ),
        expiry_selection=ExpirySelectionConfig(
            mode=ExpirySelectionMode.DTE_RANGE,
            min_dte_days=5,
            max_dte_days=90,
        ),
        available_capital_budget=Decimal("4000000"),
        existing_reserved_cash=Decimal("250000"),
        max_risk_per_trade=Decimal("2500000"),
    )

    res = generate_strategy_candidates(
        ctx,
        univ,
        generation_config=cfg,
        fee_registry=fees,
        margin_registry=margins,
    )
    assert res.is_complete is True
    assert res.is_synthetic is False
    assert EpistemicOriginTag.OBSERVED_L1 in res.data_origins
    assert res.market_context_checksum_sha256 == ctx.context_checksum_sha256
    assert res.option_chain_checksum_sha256 == univ.universe_checksum_sha256
    assert res.generated_candidate_count >= 5
    assert {c.family for c in res.candidates} >= {
        StrategyFamily.BULL_CALL_SPREAD,
        StrategyFamily.CASH_SECURED_PUT,
        StrategyFamily.CALENDAR_SPREAD,
    }
    assert any(
        r.family == StrategyFamily.COVERED_CALL
        and r.reason_code == RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY
        for r in res.rejections
    )

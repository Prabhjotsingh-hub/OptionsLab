"""End-to-end Stage 7.3 offline integration tests: Mock -> Service -> Core Analytics."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

import core
from core.enums import (
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    QuotePriceSource,
    SettlementType,
    TradingSessionStatus,
)
from core.exceptions import QuoteConsistencyError, UnsupportedContractError
from core.models.asset import UnderlyingAsset
from core.models.market_data import OptionChainSnapshot
from market_data.normalization import (
    normalize_historical_ohlcv_series,
    normalize_option_chain_snapshot,
)
from market_data.providers.mock import MockMarketDataProvider
from market_data.service import MarketDataService

_VAL_TS = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)
_RETRIEVED = datetime(2026, 6, 18, 12, 5, tzinfo=UTC)


def test_end_to_end_mock_to_hv_smile_skew_surface_and_american_rejection() -> None:
    """Verify full offline pipeline from raw provider payloads through Phase 4-6 engines."""
    raw_asset = {
        "asset_id": "asset-spy-001",
        "symbol": "SPY",
        "display_name": "SPDR S&P 500 ETF Trust",
        "category": "ETF",
        "currency": "USD",
        "exchange": "ARCX",
    }
    raw_series = {
        "asset": raw_asset,
        "interval": "1d",
        "bars": [
            {
                "instrument_id": "asset-spy-001",
                "bar_timestamp": "2026-06-15T20:00:00Z",
                "interval": "1d",
                "open": "100",
                "high": "102",
                "low": "99",
                "close": "100",
                "volume": "1000",
                "currency": "USD",
                "source": "MOCK",
            },
            {
                "instrument_id": "asset-spy-001",
                "bar_timestamp": "2026-06-16T20:00:00Z",
                "interval": "1d",
                "open": "100",
                "high": "111",
                "low": "100",
                "close": "110",
                "volume": "1100",
                "currency": "USD",
                "source": "MOCK",
            },
            {
                "instrument_id": "asset-spy-001",
                "bar_timestamp": "2026-06-17T20:00:00Z",
                "interval": "1d",
                "open": "110",
                "high": "122",
                "low": "109",
                "close": "121",
                "volume": "1200",
                "currency": "USD",
                "source": "MOCK",
            },
        ],
        "source": "MOCK",
        "retrieved_at": _RETRIEVED.isoformat(),
    }
    series = normalize_historical_ohlcv_series(raw_series)

    # Plant exact BSM call prices across 2 European expiries + 1 American contract
    exp_1 = date(2026, 9, 18)
    t_1 = "0.2520547945205479452054794521"
    r_1 = "0.03"
    exp_2 = date(2027, 6, 18)
    t_2 = "1"
    r_2 = "0.05"
    exp_amer = date(2027, 9, 17)
    spot = "100"

    entries_raw: list[dict[str, object]] = []
    for exp, t_exp, rate, strikes_vols in (
        (exp_1, t_1, r_1, [("95", "0.24"), ("100", "0.20"), ("105", "0.22")]),
        (exp_2, t_2, r_2, [("95", "0.25"), ("110", "0.19")]),
    ):
        for k, iv in strikes_vols:
            px = core.calculate_bsm_price(
                OptionType.CALL, spot, k, t_exp, rate, iv
            ).theoretical_price
            cid = f"spy-{exp.isoformat()}-c-{k}"
            entries_raw.append(
                {
                    "contract": {
                        "contract_id": cid,
                        "underlying_asset_id": "asset-spy-001",
                        "option_type": "CALL",
                        "strike_price": k,
                        "expiration_date": exp.isoformat(),
                        "exercise_style": ExerciseStyle.EUROPEAN.value,
                        "settlement_type": SettlementType.CASH.value,
                        "multiplier": "100",
                        "currency": "USD",
                    },
                    "quote": {
                        "instrument_id": cid,
                        "bid": str(px - Decimal("0.05")),
                        "ask": str(px + Decimal("0.05")),
                        "quote_timestamp": _VAL_TS.isoformat(),
                        "source": "MOCK",
                        "currency": "USD",
                        "quality_status": DataQualityStatus.VALID.value,
                    },
                }
            )

    # American contract on a separate expiry must be preserved and rejected by BSM/IV engines
    entries_raw.append(
        {
            "contract": {
                "contract_id": "spy-amer-100",
                "underlying_asset_id": "asset-spy-001",
                "option_type": "CALL",
                "strike_price": "100",
                "expiration_date": exp_amer.isoformat(),
                "exercise_style": ExerciseStyle.AMERICAN.value,
                "settlement_type": SettlementType.PHYSICAL.value,
                "multiplier": "100",
                "currency": "USD",
            },
            "quote": {
                "instrument_id": "spy-amer-100",
                "bid": "12.00",
                "ask": "12.40",
                "quote_timestamp": _VAL_TS.isoformat(),
                "source": "MOCK",
                "currency": "USD",
                "quality_status": DataQualityStatus.VALID.value,
            },
        }
    )

    chain: OptionChainSnapshot = normalize_option_chain_snapshot(
        {
            "underlying": raw_asset,
            "underlying_quote": {
                "asset": raw_asset,
                "quote": {
                    "instrument_id": "asset-spy-001",
                    "bid": "99.95",
                    "ask": "100.05",
                    "last_price": "100.00",
                    "quote_timestamp": _VAL_TS.isoformat(),
                    "source": "MOCK",
                    "currency": "USD",
                },
                "session_status": TradingSessionStatus.REGULAR.value,
                "latency_class": DataLatencyClass.DELAYED.value,
                "delay_seconds": 60,
                "retrieved_at": _RETRIEVED.isoformat(),
            },
            "valuation_timestamp": _VAL_TS.isoformat(),
            "retrieved_at": _RETRIEVED.isoformat(),
            "entries": entries_raw,
            "source": "MOCK",
            "latency_class": DataLatencyClass.DELAYED.value,
            "session_status": TradingSessionStatus.REGULAR.value,
        }
    )

    provider = MockMarketDataProvider(
        assets={"SPY": UnderlyingAsset(**raw_asset)},  # type: ignore[arg-type]
        ohlcv_series={("SPY", BarInterval.ONE_DAY): series},
        underlying_quotes={"SPY": chain.underlying_quote},
        option_chains={("SPY", None): chain},
    )
    svc = MarketDataService(provider, utc_now_fn=lambda: _RETRIEVED)

    # 1. Historical volatility on exact geometric progression [100, 110, 121] -> 0.00 variance
    hv = svc.calculate_historical_volatility(
        "SPY",
        interval=BarInterval.ONE_DAY,
        start=datetime(2026, 6, 15, 0, 0, tzinfo=UTC),
        end=datetime(2026, 6, 18, 0, 0, tzinfo=UTC),
    )
    assert hv.sample_variance == Decimal("0.00")
    assert hv.annualized_volatility == Decimal("0.00")

    # 2. Retrieve option chain -> build smiles -> skew -> surface
    fetched_chain = svc.get_option_chain("SPY")
    smile_1 = svc.build_volatility_smile_from_chain(
        fetched_chain,
        expiration_date=exp_1,
        option_type=OptionType.CALL,
        time_to_expiration=t_1,
        risk_free_rate=r_1,
        price_source=QuotePriceSource.MID,
    )
    assert (smile_1.points[1].implied_volatility - Decimal("0.20")).copy_abs() <= Decimal("1e-12")

    skew_1 = svc.calculate_volatility_skew_from_smile(smile_1)
    assert skew_1.atm_strike == Decimal("100")
    assert skew_1.butterfly_spread is not None

    surface = svc.build_volatility_surface_from_chain(
        fetched_chain,
        option_type=OptionType.CALL,
        time_to_expirations={exp_1: t_1, exp_2: t_2},
        risk_free_rates={exp_1: r_1, exp_2: r_2},
    )
    assert [sm.expiration_date for sm in surface.smiles] == [exp_1, exp_2]

    # 3. Theoretical BSM price and Greeks succeed for European entry
    eur_entry = fetched_chain.entries[0]
    bsm_px = svc.price_option_entry(
        eur_entry, spot_price=spot, time_to_expiration=t_1, risk_free_rate=r_1, volatility="0.24"
    )
    bsm_greeks = svc.calculate_option_entry_greeks(
        eur_entry, spot_price=spot, time_to_expiration=t_1, risk_free_rate=r_1, volatility="0.24"
    )
    assert bsm_px.theoretical_price > Decimal("0")
    assert Decimal("0") < bsm_greeks.delta < Decimal("1")

    # 4. American contract is rejected cleanly by smile, pricing, and Greeks engines
    amer_entry = fetched_chain.entries[-1]
    assert amer_entry.contract.exercise_style == ExerciseStyle.AMERICAN
    with pytest.raises(ValidationError, match="EUROPEAN"):
        svc.build_volatility_smile_from_chain(
            fetched_chain,
            expiration_date=exp_amer,
            option_type=OptionType.CALL,
            time_to_expiration="1.25",
            risk_free_rate="0.05",
        )
    with pytest.raises(UnsupportedContractError, match="EUROPEAN"):
        svc.price_option_entry(
            amer_entry,
            spot_price=spot,
            time_to_expiration="1.25",
            risk_free_rate="0.05",
            volatility="0.2",
        )
    with pytest.raises(UnsupportedContractError, match="EUROPEAN"):
        svc.calculate_option_entry_greeks(
            amer_entry,
            spot_price=spot,
            time_to_expiration="1.25",
            risk_free_rate="0.05",
            volatility="0.2",
        )


def test_underlying_quote_quality_and_staleness_enforcement_m02() -> None:
    """Verify smile and surface builders reject invalid/stale underlying quotes."""
    raw_asset = {
        "asset_id": "asset-spy-001",
        "symbol": "SPY",
        "display_name": "SPDR S&P 500 ETF Trust",
        "category": "ETF",
        "currency": "USD",
    }
    exp_1 = date(2026, 9, 18)
    t_1 = "0.2520547945205479452054794521"
    r_1 = "0.03"
    px = core.calculate_bsm_price(OptionType.CALL, "100", "100", t_1, r_1, "0.20").theoretical_price
    chain = normalize_option_chain_snapshot(
        {
            "underlying": raw_asset,
            "underlying_quote": {
                "asset": raw_asset,
                "quote": {
                    "instrument_id": "asset-spy-001",
                    "bid": "99.95",
                    "ask": "100.05",
                    "last_price": "100.00",
                    "quote_timestamp": (_VAL_TS - timedelta(seconds=10)).isoformat(),
                    "source": "MOCK",
                    "currency": "USD",
                    "quality_status": DataQualityStatus.VALID.value,
                },
                "session_status": TradingSessionStatus.REGULAR.value,
                "latency_class": DataLatencyClass.REAL_TIME.value,
                "retrieved_at": _RETRIEVED.isoformat(),
            },
            "valuation_timestamp": _VAL_TS.isoformat(),
            "retrieved_at": _RETRIEVED.isoformat(),
            "entries": [
                {
                    "contract": {
                        "contract_id": "spy-100",
                        "underlying_asset_id": "asset-spy-001",
                        "option_type": "CALL",
                        "strike_price": "100",
                        "expiration_date": exp_1.isoformat(),
                        "exercise_style": ExerciseStyle.EUROPEAN.value,
                        "multiplier": "100",
                        "currency": "USD",
                    },
                    "quote": {
                        "instrument_id": "spy-100",
                        "bid": str(px - Decimal("0.05")),
                        "ask": str(px + Decimal("0.05")),
                        "quote_timestamp": _VAL_TS.isoformat(),
                        "source": "MOCK",
                        "currency": "USD",
                        "quality_status": DataQualityStatus.VALID.value,
                    },
                }
            ],
            "source": "MOCK",
            "latency_class": DataLatencyClass.REAL_TIME.value,
            "session_status": TradingSessionStatus.REGULAR.value,
        }
    )

    svc = MarketDataService(MockMarketDataProvider(assets={"SPY": chain.underlying}))

    # 1. VALID underlying quote succeeds at exact max_quote_age_seconds boundary (=10s)
    sm_ok = svc.build_volatility_smile_from_chain(
        chain,
        expiration_date=exp_1,
        option_type=OptionType.CALL,
        time_to_expiration=t_1,
        risk_free_rate=r_1,
        max_quote_age_seconds=10,
    )
    assert sm_ok.spot_price == Decimal("100.00")
    surf_ok = svc.build_volatility_surface_from_chain(
        chain,
        option_type=OptionType.CALL,
        time_to_expirations={exp_1: t_1},
        risk_free_rates={exp_1: r_1},
        max_quote_age_seconds=10,
    )
    assert len(surf_ok.smiles) == 1

    # 2. Age exceeding max_quote_age_seconds (9.999999s < 10s) rejected on both smile & surface
    with pytest.raises(QuoteConsistencyError, match="exceeds max_quote_age_seconds"):
        svc.build_volatility_smile_from_chain(
            chain,
            expiration_date=exp_1,
            option_type=OptionType.CALL,
            time_to_expiration=t_1,
            risk_free_rate=r_1,
            max_quote_age_seconds=Decimal("9.999999"),
        )
    with pytest.raises(QuoteConsistencyError, match="exceeds max_quote_age_seconds"):
        svc.build_volatility_surface_from_chain(
            chain,
            option_type=OptionType.CALL,
            time_to_expirations={exp_1: t_1},
            risk_free_rates={exp_1: r_1},
            max_quote_age_seconds=Decimal("9.999999"),
        )

    # 3. STALE underlying quote gated by allow_stale_quotes
    stale_uq = chain.underlying_quote.model_copy(
        update={
            "quote": chain.underlying_quote.quote.model_copy(
                update={"quality_status": DataQualityStatus.STALE}
            )
        }
    )
    stale_chain = chain.model_copy(update={"underlying_quote": stale_uq})
    with pytest.raises(QuoteConsistencyError, match="STALE"):
        svc.build_volatility_smile_from_chain(
            stale_chain,
            expiration_date=exp_1,
            option_type=OptionType.CALL,
            time_to_expiration=t_1,
            risk_free_rate=r_1,
            allow_stale_quotes=False,
        )
    with pytest.raises(QuoteConsistencyError, match="STALE"):
        svc.build_volatility_surface_from_chain(
            stale_chain,
            option_type=OptionType.CALL,
            time_to_expirations={exp_1: t_1},
            risk_free_rates={exp_1: r_1},
            allow_stale_quotes=False,
        )
    sm_stale = svc.build_volatility_smile_from_chain(
        stale_chain,
        expiration_date=exp_1,
        option_type=OptionType.CALL,
        time_to_expiration=t_1,
        risk_free_rate=r_1,
        allow_stale_quotes=True,
    )
    assert sm_stale.spot_price == Decimal("100.00")

    # 4. INDICATIVE, PARTIAL, and SUSPECT ALWAYS rejected even when allow_stale_quotes=True
    for bad_status in (
        DataQualityStatus.INDICATIVE,
        DataQualityStatus.PARTIAL,
        DataQualityStatus.SUSPECT,
    ):
        bad_uq = chain.underlying_quote.model_copy(
            update={
                "quote": chain.underlying_quote.quote.model_copy(
                    update={"quality_status": bad_status}
                )
            }
        )
        bad_chain = chain.model_copy(update={"underlying_quote": bad_uq})
        with pytest.raises(QuoteConsistencyError, match=bad_status.value):
            svc.build_volatility_smile_from_chain(
                bad_chain,
                expiration_date=exp_1,
                option_type=OptionType.CALL,
                time_to_expiration=t_1,
                risk_free_rate=r_1,
                allow_stale_quotes=True,
            )
        with pytest.raises(QuoteConsistencyError, match=bad_status.value):
            svc.build_volatility_surface_from_chain(
                bad_chain,
                option_type=OptionType.CALL,
                time_to_expirations={exp_1: t_1},
                risk_free_rates={exp_1: r_1},
                allow_stale_quotes=True,
            )

    # 5. Missing bid/ask/last price rejected (never fabricated)
    no_px_quote = chain.underlying_quote.quote.model_copy(
        update={
            "bid": None,
            "ask": None,
            "last_price": None,
            "quality_status": DataQualityStatus.STALE,
        }
    )
    no_px_chain = chain.model_copy(
        update={
            "underlying_quote": chain.underlying_quote.model_copy(update={"quote": no_px_quote})
        }
    )
    with pytest.raises(QuoteConsistencyError, match="observed spot price"):
        svc.build_volatility_smile_from_chain(
            no_px_chain,
            expiration_date=exp_1,
            option_type=OptionType.CALL,
            time_to_expiration=t_1,
            risk_free_rate=r_1,
            allow_stale_quotes=True,
        )

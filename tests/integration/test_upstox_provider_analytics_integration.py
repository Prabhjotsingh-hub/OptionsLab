"""Offline end-to-end integration test: UpstoxMock -> MarketDataService -> Phase 4/5/6 Analytics."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import httpx
from pydantic import SecretStr

from config.settings import AppSettings
from core import BarInterval, ExerciseStyle, OptionType
from market_data import (
    InstrumentRegistry,
    MarketDataService,
    StalenessPolicy,
    UpstoxMarketDataProvider,
)
from market_data.providers import load_upstox_instruments_json

_FIXTURE_PATH = (
    Path(__file__).resolve().parent.parent
    / "fixtures"
    / "market_data"
    / "upstox_nse_bod_sample.json"
)
_NOW = datetime(2026, 3, 20, 10, 0, 0, tzinfo=UTC)


def test_end_to_end_upstox_provider_to_service_hv_smile_pricing_and_greeks() -> None:
    """Verify full offline pipeline from AppSettings + BOD registry through analytics engines."""
    batch = load_upstox_instruments_json(
        _FIXTURE_PATH.read_bytes(),
        default_currency="INR",
        reference_date=date(2026, 3, 20),
    )
    registry = InstrumentRegistry()
    registry.replace_all(batch.records)

    def _mock_upstox_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/v3/historical-candle/"):
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "candles": [
                            [
                                "2026-03-20T15:15:00+05:30",
                                24050.0,
                                24200.0,
                                24020.0,
                                24150.25,
                                0,
                                0,
                            ],
                            ["2026-03-19T15:15:00+05:30", 23920.0, 24080.0, 23900.0, 24050.0, 0, 0],
                            ["2026-03-18T15:15:00+05:30", 23800.0, 23950.0, 23780.0, 23920.0, 0, 0],
                        ]
                    },
                },
            )
        if request.url.path == "/v2/option/chain":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": [
                        {
                            "expiry": "2026-03-26",
                            "strike_price": 24000,
                            "underlying_key": "NSE_INDEX|Nifty 50",
                            "underlying_spot_price": 24150.25,
                            "call_options": {
                                "instrument_key": "NSE_FO|48101",
                                "market_data": {
                                    "ltp": 250.0,
                                    "bid_price": 249.5,
                                    "bid_qty": 75,
                                    "ask_price": 250.5,
                                    "ask_qty": 75,
                                    "volume": 120000,
                                    "oi": 1500000,
                                },
                                "option_greeks": {"iv": 14.5, "delta": 0.62},
                            },
                            "put_options": {
                                "instrument_key": "NSE_FO|48102",
                                "market_data": {
                                    "ltp": 85.0,
                                    "bid_price": 84.5,
                                    "bid_qty": 150,
                                    "ask_price": 85.5,
                                    "ask_qty": 150,
                                    "volume": 95000,
                                    "oi": 1400000,
                                },
                                "option_greeks": {"iv": 15.1, "delta": -0.38},
                            },
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"status": "error"})

    settings = AppSettings(
        _env_file=None,
        market_data_provider="upstox",
        market_data_access_token=SecretStr("integration_test_daily_token_001"),
    )
    provider = UpstoxMarketDataProvider.from_settings(
        settings,
        registry=registry,
        http_backend=httpx.MockTransport(_mock_upstox_handler),
        option_exercise_style=ExerciseStyle.EUROPEAN,
        default_exchange="NSE",
        utc_now_fn=lambda: _NOW,
    )
    service = MarketDataService(
        provider,
        staleness_policy=StalenessPolicy(max_quote_age_seconds=Decimal("60")),
        utc_now_fn=lambda: _NOW,
    )

    with provider:
        hv = service.calculate_historical_volatility(
            "NIFTY",
            interval=BarInterval.ONE_DAY,
            start=datetime(2026, 3, 18, 0, 0, tzinfo=UTC),
            end=_NOW,
        )
        assert hv.observation_count == 3
        assert hv.annualized_volatility > Decimal("0")

        chain = service.get_option_chain("NIFTY", expiration_date=date(2026, 3, 26))
        smile = service.build_volatility_smile_from_chain(
            chain,
            expiration_date=date(2026, 3, 26),
            option_type=OptionType.CALL,
            time_to_expiration="0.0164383561643835616438356164",
            risk_free_rate="0.065",
        )
        assert len(smile.points) == 1
        assert smile.points[0].strike_price == Decimal("24000")
        assert smile.points[0].implied_volatility > Decimal("0")

        # Theoretical BSM pricing and Greeks operate independently from provider-reported Greeks
        bsm_price = service.price_option_entry(
            chain.entries[0],
            spot_price=chain.underlying_quote.quote.last_price or Decimal("0"),
            time_to_expiration="0.0164383561643835616438356164",
            risk_free_rate="0.065",
            volatility=smile.points[0].implied_volatility,
        )
        bsm_greeks = service.calculate_option_entry_greeks(
            chain.entries[0],
            spot_price=chain.underlying_quote.quote.last_price or Decimal("0"),
            time_to_expiration="0.0164383561643835616438356164",
            risk_free_rate="0.065",
            volatility=smile.points[0].implied_volatility,
        )
        assert bsm_price.theoretical_price > Decimal("0")
        assert bsm_greeks.delta > Decimal("0")

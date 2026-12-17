"""Unit tests for Stage 7.3 strict provider-to-domain normalization."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    ExerciseStyle,
    OptionType,
    TradingSessionStatus,
)
from core.exceptions import ProviderDataNormalizationError
from market_data.normalization import (
    normalize_decimal,
    normalize_historical_ohlcv_series,
    normalize_market_quote,
    normalize_ohlcv_bar,
    normalize_option_chain_entry,
    normalize_option_chain_snapshot,
    normalize_option_contract,
    normalize_optional_decimal,
    normalize_timestamp,
    normalize_underlying_asset,
    normalize_underlying_quote,
)

_NY_TZ = ZoneInfo("America/New_York")


class TestScalarNormalization:
    """Verify Decimal and UTC timestamp normalization at the adapter boundary."""

    def test_normalize_decimal_preserves_precision_and_rejects_invalid(self) -> None:
        assert normalize_decimal("123.4567890123456789", "p") == Decimal("123.4567890123456789")
        assert normalize_decimal(42, "p") == Decimal("42")
        assert normalize_decimal(12.25, "p") == Decimal("12.25")
        assert normalize_decimal(-0.0, "p") == Decimal("0")
        assert normalize_optional_decimal(None, "p") is None
        assert normalize_decimal("-1.5", "p", allow_negative=True) == Decimal("-1.5")

        bad_values: tuple[object, ...] = (
            True,
            False,
            float("nan"),
            float("inf"),
            float("-inf"),
            "",
            "   ",
            "abc",
            [],
        )
        for bad in bad_values:
            with pytest.raises(ProviderDataNormalizationError):
                normalize_decimal(bad, "p")
        with pytest.raises(ProviderDataNormalizationError, match="negative"):
            normalize_decimal("-0.01", "p")
        with pytest.raises(ProviderDataNormalizationError, match="strictly positive"):
            normalize_decimal("0", "p", allow_zero=False)

    def test_normalize_timestamp_utc_and_explicit_timezone(self) -> None:
        dt_utc = normalize_timestamp("2026-06-18T16:00:00Z", "ts")
        assert dt_utc == datetime(2026, 6, 18, 16, 0, tzinfo=UTC)

        # Explicit NY EDT (-04:00 in June) converted cleanly to UTC
        dt_ny = normalize_timestamp("2026-06-18T12:00:00", "ts", default_tz=_NY_TZ)
        assert dt_ny == datetime(2026, 6, 18, 16, 0, tzinfo=UTC)

        dt_offset = normalize_timestamp(
            datetime(2026, 6, 18, 21, 0, tzinfo=timezone(timedelta(hours=5))), "ts"
        )
        assert dt_offset == datetime(2026, 6, 18, 16, 0, tzinfo=UTC)

        # Naive without default_tz, date-only, and blank strings rejected
        for bad in (
            datetime(2026, 6, 18, 12, 0),  # noqa: DTZ001
            "2026-06-18T12:00:00",
            "2026-06-18",
            date(2026, 6, 18),
            "   ",
            12345,
        ):
            with pytest.raises(ProviderDataNormalizationError):
                normalize_timestamp(bad, "ts")


class TestEntityNormalization:
    """Verify raw payload normalization into immutable Stage 7.1 domain models."""

    def test_normalize_asset_quote_and_ohlcv_series(self) -> None:
        raw_asset = {
            "asset_id": "asset-spy-001",
            "symbol": "spy",
            "display_name": "SPDR S&P 500 ETF Trust",
            "category": "ETF",
            "currency": "USD",
            "exchange": "arcx",
        }
        asset = normalize_underlying_asset(raw_asset)
        assert asset.symbol == "SPY"
        assert asset.category == AssetCategory.ETF

        # Missing bid/last remain None (never fabricated as 0)
        raw_q = {
            "instrument_id": "asset-spy-001",
            "bid": None,
            "ask": 540.25,
            "last_price": None,
            "quote_timestamp": "2026-06-18T11:59:00",
            "source": "RAW_FEED",
            "currency": "USD",
        }
        q = normalize_market_quote(raw_q, default_tz=_NY_TZ)
        assert q.bid is None
        assert q.ask == Decimal("540.25")
        assert q.quote_timestamp == datetime(2026, 6, 18, 15, 59, tzinfo=UTC)

        # UnderlyingQuote never infers REAL_TIME when latency_class is missing
        with pytest.raises(ProviderDataNormalizationError, match="latency_class"):
            normalize_underlying_quote(
                {
                    "asset": raw_asset,
                    "quote": raw_q,
                    "session_status": "REGULAR",
                    "retrieved_at": "2026-06-18T16:00:00Z",
                },
                default_tz=_NY_TZ,
            )

        uq = normalize_underlying_quote(
            {
                "asset": raw_asset,
                "quote": raw_q,
                "session_status": "REGULAR",
                "latency_class": "DELAYED",
                "delay_seconds": 900,
                "retrieved_at": "2026-06-18T16:00:00Z",
            },
            default_tz=_NY_TZ,
        )
        assert uq.session_status == TradingSessionStatus.REGULAR
        assert uq.latency_class == DataLatencyClass.DELAYED

        # OHLCV bar and series normalization
        b1 = normalize_ohlcv_bar(
            {
                "instrument_id": "asset-spy-001",
                "bar_timestamp": "2026-06-16T16:00:00",
                "interval": "1d",
                "open": 535.0,
                "high": 538.0,
                "low": 534.0,
                "close": 537.0,
                "volume": 1000,
                "currency": "USD",
                "source": "RAW_FEED",
            },
            default_tz=_NY_TZ,
        )
        assert b1.interval == BarInterval.ONE_DAY

        series = normalize_historical_ohlcv_series(
            {
                "asset": raw_asset,
                "interval": "1d",
                "bars": [
                    b1,
                    {
                        "instrument_id": "asset-spy-001",
                        "bar_timestamp": "2026-06-17T16:00:00",
                        "interval": "1d",
                        "open": "537",
                        "high": "542",
                        "low": "536",
                        "close": "541",
                        "volume": "1200",
                        "currency": "USD",
                        "source": "RAW_FEED",
                    },
                ],
                "source": "RAW_FEED",
                "retrieved_at": "2026-06-18T16:00:00Z",
            },
            default_tz=_NY_TZ,
        )
        assert len(series.bars) == 2

    def test_normalize_option_contract_and_chain_snapshot(self) -> None:
        # Missing multiplier or exercise_style rejected (never defaulted to 100 / EUROPEAN)
        base_contract = {
            "contract_id": "opt-1",
            "underlying_asset_id": "asset-spy-001",
            "option_type": "CALL",
            "strike_price": "540",
            "expiration_date": "2026-09-18",
            "exercise_style": "AMERICAN",
            "multiplier": "100",
            "currency": "USD",
        }
        c_amer = normalize_option_contract(base_contract)
        assert c_amer.exercise_style == ExerciseStyle.AMERICAN
        assert c_amer.multiplier == Decimal("100")

        no_mult = dict(base_contract)
        no_mult.pop("multiplier")
        with pytest.raises(ProviderDataNormalizationError, match="multiplier"):
            normalize_option_contract(no_mult)

        no_style = dict(base_contract)
        no_style.pop("exercise_style")
        with pytest.raises(ProviderDataNormalizationError, match="exercise_style"):
            normalize_option_contract(no_style)

        entry = normalize_option_chain_entry(
            {
                "contract": base_contract,
                "quote": {
                    "instrument_id": "opt-1",
                    "bid": "10.00",
                    "ask": "10.20",
                    "quote_timestamp": "2026-06-18T15:59:00Z",
                    "source": "OPRA",
                    "currency": "USD",
                    "quality_status": "VALID",
                },
                "open_interest": 250,
                "provider_implied_volatility": 0.21,
                "provider_delta": 0.55,
                "provider_theta": -0.03,
            }
        )
        assert entry.provider_implied_volatility == Decimal("0.21")
        assert entry.provider_theta == Decimal("-0.03")

        raw_asset = {
            "asset_id": "asset-spy-001",
            "symbol": "SPY",
            "display_name": "SPDR S&P 500 ETF Trust",
            "category": "ETF",
            "currency": "USD",
        }
        snap = normalize_option_chain_snapshot(
            {
                "underlying": raw_asset,
                "underlying_quote": {
                    "asset": raw_asset,
                    "quote": {
                        "instrument_id": "asset-spy-001",
                        "bid": "540.00",
                        "ask": "540.10",
                        "quote_timestamp": "2026-06-18T15:59:00Z",
                        "source": "OPRA",
                        "currency": "USD",
                    },
                    "session_status": "REGULAR",
                    "latency_class": "REAL_TIME",
                    "retrieved_at": "2026-06-18T16:00:00Z",
                },
                "valuation_timestamp": "2026-06-18T15:59:00Z",
                "retrieved_at": "2026-06-18T16:00:00Z",
                "entries": [entry],
                "source": "OPRA",
                "latency_class": "REAL_TIME",
                "session_status": "REGULAR",
            }
        )
        assert snap.entries[0].contract.option_type == OptionType.CALL
        assert snap.entries[0].contract.exercise_style == ExerciseStyle.AMERICAN

        # Currency mismatch in snapshot entries rejected cleanly as ProviderDataNormalizationError
        bad_entry = dict(base_contract, currency="EUR", contract_id="opt-eur")
        with pytest.raises(ProviderDataNormalizationError, match="currency"):
            normalize_option_chain_snapshot(
                {
                    "underlying": raw_asset,
                    "underlying_quote": snap.underlying_quote,
                    "valuation_timestamp": "2026-06-18T15:59:00Z",
                    "retrieved_at": "2026-06-18T16:00:00Z",
                    "entries": [
                        {
                            "contract": bad_entry,
                            "quote": {
                                "instrument_id": "opt-eur",
                                "bid": "1",
                                "ask": "2",
                                "quote_timestamp": "2026-06-18T15:59:00Z",
                                "source": "OPRA",
                                "currency": "EUR",
                            },
                        }
                    ],
                    "source": "OPRA",
                    "latency_class": "REAL_TIME",
                    "session_status": "REGULAR",
                }
            )

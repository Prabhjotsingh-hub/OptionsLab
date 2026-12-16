"""Unit tests for Stage 7.2 MockMarketDataProvider."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.exceptions import (
    DomainValidationError,
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    SymbolNotFoundError,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    OptionChainEntry,
    OptionChainSnapshot,
    ProviderCapabilities,
    ProviderHealthStatus,
    UnderlyingQuote,
)
from core.models.option import OptionContract
from market_data.policies import RetryPolicy
from market_data.providers.mock import MockMarketDataProvider

_T0 = datetime(2026, 6, 16, 20, 0, tzinfo=UTC)
_T1 = datetime(2026, 6, 17, 20, 0, tzinfo=UTC)
_RETRIEVED = datetime(2026, 6, 18, 16, 0, tzinfo=UTC)


def _sample_fixtures() -> tuple[
    UnderlyingAsset,
    HistoricalOHLCVSeries,
    UnderlyingQuote,
    OptionChainSnapshot,
]:
    asset = UnderlyingAsset(
        asset_id="asset-spy-001",
        symbol="SPY",
        display_name="SPDR S&P 500 ETF Trust",
        category=AssetCategory.ETF,
        currency="USD",
        exchange="ARCX",
    )
    b1 = OHLCVBar(
        instrument_id=asset.asset_id,
        bar_timestamp=_T0,
        interval=BarInterval.ONE_DAY,
        open=Decimal("535"),
        high=Decimal("538"),
        low=Decimal("534"),
        close=Decimal("537"),
        volume=Decimal("1000"),
        currency="USD",
        source="MOCK",
    )
    b2 = OHLCVBar(
        instrument_id=asset.asset_id,
        bar_timestamp=_T1,
        interval=BarInterval.ONE_DAY,
        open=Decimal("537"),
        high=Decimal("542"),
        low=Decimal("536"),
        close=Decimal("541"),
        volume=Decimal("1200"),
        currency="USD",
        source="MOCK",
    )
    series = HistoricalOHLCVSeries(
        asset=asset,
        interval=BarInterval.ONE_DAY,
        bars=(b1, b2),
        source="MOCK",
        retrieved_at=_RETRIEVED,
    )
    uq = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id=asset.asset_id,
            bid=Decimal("540.00"),
            ask=Decimal("540.10"),
            last_price=Decimal("540.05"),
            quote_timestamp=_RETRIEVED - timedelta(seconds=900),
            source="MOCK",
            currency="USD",
            quality_status=DataQualityStatus.STALE,
        ),
        session_status=TradingSessionStatus.REGULAR,
        latency_class=DataLatencyClass.DELAYED,
        delay_seconds=900,
        retrieved_at=_RETRIEVED,
    )
    exp1 = date(2026, 9, 18)
    exp2 = date(2026, 12, 18)
    c_eur = OptionContract(
        contract_id="c-sep-540-eur",
        underlying_asset_id=asset.asset_id,
        option_type=OptionType.CALL,
        strike_price=Decimal("540"),
        expiration_date=exp1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("100"),
        currency="USD",
    )
    c_amer = OptionContract(
        contract_id="c-dec-540-amer",
        underlying_asset_id=asset.asset_id,
        option_type=OptionType.CALL,
        strike_price=Decimal("540"),
        expiration_date=exp2,
        exercise_style=ExerciseStyle.AMERICAN,
        settlement_type=SettlementType.PHYSICAL,
        multiplier=Decimal("100"),
        currency="USD",
    )
    e1 = OptionChainEntry(
        contract=c_eur,
        quote=MarketQuote(
            instrument_id=c_eur.contract_id,
            bid=None,
            ask=Decimal("12.40"),
            last_price=None,
            quote_timestamp=_RETRIEVED,
            source="MOCK",
            currency="USD",
            quality_status=DataQualityStatus.INDICATIVE,
        ),
    )
    e2 = OptionChainEntry(
        contract=c_amer,
        quote=MarketQuote(
            instrument_id=c_amer.contract_id,
            bid=Decimal("18.10"),
            ask=Decimal("18.50"),
            quote_timestamp=_RETRIEVED,
            source="MOCK",
            currency="USD",
            quality_status=DataQualityStatus.SUSPECT,
        ),
    )
    chain = OptionChainSnapshot(
        underlying=asset,
        underlying_quote=uq,
        valuation_timestamp=_RETRIEVED,
        retrieved_at=_RETRIEVED,
        entries=(e1, e2),
        source="MOCK",
        latency_class=DataLatencyClass.DELAYED,
        session_status=TradingSessionStatus.REGULAR,
    )
    return asset, series, uq, chain


class TestMockMarketDataProvider:
    """Verify deterministic mock fixtures, failure injection, capabilities, and quality states."""

    def test_deterministic_fixtures_filtering_quality_and_exercise_styles(self) -> None:
        asset, series, uq, chain = _sample_fixtures()
        provider = MockMarketDataProvider(
            assets={"spy": asset},
            ohlcv_series={("spy", BarInterval.ONE_DAY): series},
            underlying_quotes={"SPY": uq},
            option_chains={("SPY", None): chain},
        )

        health = provider.health_check()
        assert isinstance(health, ProviderHealthStatus)
        assert health.is_healthy is True
        assert provider.get_underlying_asset("spy") == asset

        # Historical OHLCV window filtering
        full = provider.get_historical_ohlcv(
            "SPY", interval=BarInterval.ONE_DAY, start=_T0, end=_T1
        )
        assert full == series
        sub = provider.get_historical_ohlcv("SPY", interval=BarInterval.ONE_DAY, start=_T1, end=_T1)
        assert len(sub.bars) == 1
        assert sub.bars[0].bar_timestamp == _T1

        # Delayed/STALE underlying quote and mixed quality/style option chain preserved
        got_uq = provider.get_underlying_quote("SPY")
        assert got_uq.latency_class == DataLatencyClass.DELAYED
        assert got_uq.quote.quality_status == DataQualityStatus.STALE

        got_chain = provider.get_option_chain("SPY")
        assert got_chain == chain
        assert got_chain.entries[0].quote.bid is None
        assert got_chain.entries[0].quote.quality_status == DataQualityStatus.INDICATIVE
        assert got_chain.entries[0].contract.exercise_style == ExerciseStyle.EUROPEAN
        assert got_chain.entries[1].quote.quality_status == DataQualityStatus.SUSPECT
        assert got_chain.entries[1].contract.exercise_style == ExerciseStyle.AMERICAN

        # Expiration filter returns matching slice cleanly
        sep_only = provider.get_option_chain("SPY", expiration_date=date(2026, 9, 18))
        assert len(sep_only.entries) == 1
        assert sep_only.entries[0].contract.contract_id == "c-sep-540-eur"

        with pytest.raises(SymbolNotFoundError):
            provider.get_underlying_asset("QQQ")
        with pytest.raises(SymbolNotFoundError):
            provider.get_option_chain("SPY", expiration_date=date(2027, 1, 15))
        with pytest.raises(DomainValidationError, match="start"):
            provider.get_historical_ohlcv("SPY", interval=BarInterval.ONE_DAY, start=_T1, end=_T0)

    def test_scripted_failure_sequences_and_retry_recovery(self) -> None:
        asset, _, uq, _ = _sample_fixtures()
        provider = MockMarketDataProvider(
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
            scripted_outcomes={
                "get_underlying_quote": [
                    ProviderRateLimitError("429", retry_after_seconds=Decimal("1")),
                    ProviderTimeoutError("read timeout"),
                    None,
                ],
                "health_check": [ProviderUnavailableError("503")],
                "get_underlying_asset": [ProviderAuthenticationError("invalid key")],
            },
        )

        sleeps: list[float] = []
        policy = RetryPolicy(
            max_attempts=3,
            initial_backoff_seconds=Decimal("0.25"),
            max_backoff_seconds=Decimal("2"),
        )
        got = policy.execute(
            lambda: provider.get_underlying_quote("SPY"),
            sleep_fn=sleeps.append,
        )
        assert got == uq
        assert provider.call_count("get_underlying_quote") == 3
        assert sleeps == [1.0, 0.5]

        with pytest.raises(ProviderUnavailableError):
            provider.health_check()

        # Authentication error is never retried
        with pytest.raises(ProviderAuthenticationError):
            policy.execute(
                lambda: provider.get_underlying_asset("SPY"),
                sleep_fn=sleeps.append,
            )
        assert provider.call_count("get_underlying_asset") == 1

    def test_capability_enforcement_and_constructor_validation(self) -> None:
        caps = ProviderCapabilities(
            provider_id="quotes-only",
            display_name="Quotes Only",
            supported_asset_categories=(AssetCategory.EQUITY,),
            supports_historical_ohlcv=False,
            supports_underlying_quotes=True,
            supports_option_chains=False,
            supports_real_time=True,
            provides_delayed_quotes=False,
            requires_api_key=False,
        )
        provider = MockMarketDataProvider(provider_id="quotes-only", capabilities=caps)
        with pytest.raises(ProviderUnavailableError, match="historical OHLCV"):
            provider.get_historical_ohlcv("SPY", interval=BarInterval.ONE_DAY, start=_T0, end=_T1)
        with pytest.raises(ProviderUnavailableError, match="option chains"):
            provider.get_option_chain("SPY")
        with pytest.raises(DomainValidationError, match="provider_id"):
            MockMarketDataProvider(provider_id="other", capabilities=caps)

        # Unsupported quote / interval / missing symbols
        no_quotes_caps = caps.model_copy(
            update={
                "supports_underlying_quotes": False,
                "supports_historical_ohlcv": True,
                "supported_intervals": (BarInterval.ONE_DAY,),
            }
        )
        p2 = MockMarketDataProvider(provider_id="quotes-only", capabilities=no_quotes_caps)
        with pytest.raises(ProviderUnavailableError, match="underlying quotes"):
            p2.get_underlying_quote("SPY")
        with pytest.raises(ProviderUnavailableError, match="interval"):
            p2.get_historical_ohlcv("SPY", interval=BarInterval.ONE_HOUR, start=_T0, end=_T1)
        with pytest.raises(SymbolNotFoundError):
            p2.get_historical_ohlcv("SPY", interval=BarInterval.ONE_DAY, start=_T0, end=_T1)
        p2.set_outcomes("health_check", [ProviderUnavailableError("down")])
        with pytest.raises(ProviderUnavailableError):
            p2.health_check()

    def test_fixture_identity_and_type_validation_m02(self) -> None:
        asset, series, uq, chain = _sample_fixtures()

        # Valid lowercase and uppercase keys normalize identically
        p_lower = MockMarketDataProvider(
            assets={"spy": asset},
            ohlcv_series={("spy", BarInterval.ONE_DAY): series},
            underlying_quotes={"spy": uq},
            option_chains={("spy", None): chain},
        )
        assert p_lower.get_underlying_asset("SPY") == asset
        assert p_lower.get_underlying_quote("spy") == uq

        # Mismatched symbol keys rejected for all 4 fixture mappings
        with pytest.raises(DomainValidationError, match="symbol mismatch"):
            MockMarketDataProvider(assets={"QQQ": asset})
        with pytest.raises(DomainValidationError, match="symbol mismatch"):
            MockMarketDataProvider(ohlcv_series={("QQQ", BarInterval.ONE_DAY): series})
        with pytest.raises(DomainValidationError, match="interval mismatch"):
            MockMarketDataProvider(ohlcv_series={("SPY", BarInterval.ONE_HOUR): series})
        with pytest.raises(DomainValidationError, match="symbol mismatch"):
            MockMarketDataProvider(underlying_quotes={"QQQ": uq})
        with pytest.raises(DomainValidationError, match="symbol mismatch"):
            MockMarketDataProvider(option_chains={("QQQ", None): chain})
        with pytest.raises(DomainValidationError, match="mismatched expiration_date"):
            MockMarketDataProvider(option_chains={("SPY", date(2026, 9, 18)): chain})

        # Invalid fixture value types rejected
        with pytest.raises(DomainValidationError, match="UnderlyingAsset"):
            MockMarketDataProvider(assets={"SPY": "not-an-asset"})  # type: ignore[dict-item]
        with pytest.raises(DomainValidationError, match="HistoricalOHLCVSeries"):
            MockMarketDataProvider(
                ohlcv_series={("SPY", BarInterval.ONE_DAY): "bad"}  # type: ignore[dict-item]
            )
        with pytest.raises(DomainValidationError, match="UnderlyingQuote"):
            MockMarketDataProvider(underlying_quotes={"SPY": "bad"})  # type: ignore[dict-item]
        with pytest.raises(DomainValidationError, match="OptionChainSnapshot"):
            MockMarketDataProvider(option_chains={("SPY", None): "bad"})  # type: ignore[dict-item]

    def test_scripted_outcome_validation_l01(self) -> None:
        asset, _, _, _ = _sample_fixtures()

        # Valid empty sequence and Exception/None sequence
        p = MockMarketDataProvider(
            assets={"SPY": asset},
            scripted_outcomes={"get_underlying_asset": []},
        )
        assert p.get_underlying_asset("SPY") == asset

        # Constructor rejections
        with pytest.raises(DomainValidationError, match="mapping"):
            MockMarketDataProvider(scripted_outcomes=["bad"])  # type: ignore[arg-type]
        for bad_seq in ("error", b"error", [123], [ValueError], ["boom"]):
            with pytest.raises(DomainValidationError):
                MockMarketDataProvider(
                    scripted_outcomes={"health_check": bad_seq}  # type: ignore[dict-item]
                )
        with pytest.raises(DomainValidationError, match="method_name"):
            MockMarketDataProvider(scripted_outcomes={"   ": [None]})

        # set_outcomes rejections preserve prior queued outcomes (no partial mutation)
        p.set_outcomes("get_underlying_asset", [ProviderTimeoutError("t1"), None])
        for bad_arg in ("err", b"err", [123], [RuntimeError], ["err"]):
            with pytest.raises(DomainValidationError):
                p.set_outcomes("get_underlying_asset", bad_arg)  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError, match="method_name"):
            p.set_outcomes("", [None])

        with pytest.raises(ProviderTimeoutError):
            p.get_underlying_asset("SPY")
        assert p.get_underlying_asset("SPY") == asset

    def test_duplicate_normalized_fixture_keys_rejected_m02(self) -> None:
        asset, series, uq, chain = _sample_fixtures()

        with pytest.raises(DomainValidationError, match="Duplicate normalized symbol 'SPY'"):
            MockMarketDataProvider(assets={"spy": asset, "SPY": asset})
        with pytest.raises(DomainValidationError, match="Duplicate normalized OHLCV key"):
            MockMarketDataProvider(
                ohlcv_series={
                    ("spy", BarInterval.ONE_DAY): series,
                    ("SPY", BarInterval.ONE_DAY): series,
                }
            )
        with pytest.raises(DomainValidationError, match="Duplicate normalized symbol 'SPY'"):
            MockMarketDataProvider(underlying_quotes={"spy": uq, "SPY": uq})
        with pytest.raises(DomainValidationError, match="Duplicate normalized option chain key"):
            MockMarketDataProvider(option_chains={("spy", None): chain, ("SPY", None): chain})

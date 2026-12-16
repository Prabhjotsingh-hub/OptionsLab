"""Unit tests for Phase 7 Stage 7.1 Market Data domain models, enums, and exceptions."""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import (
    ROUND_FLOOR,
    Clamped,
    Decimal,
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

import pytest
from pydantic import ValidationError

import core
import core.enums as core_enums
import core.exceptions as core_exc
import core.models as core_models
import core.models.market_data as md_models
from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    QuotePriceSource,
    SettlementType,
    TradingSessionStatus,
)
from core.exceptions import (
    DomainValidationError,
    MarketDataError,
    OptionsLabError,
    ProviderRateLimitError,
    QuoteConsistencyError,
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
from core.models.volatility import OptionQuoteInput, PriceObservation

_TZ_PLUS5 = timezone(timedelta(hours=5))
_RETRIEVED_AT = datetime(2026, 6, 18, 16, 0, tzinfo=UTC)


def _asset(asset_id: str = "asset-spy-001", currency: str = "USD") -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id=asset_id,
        symbol="SPY",
        display_name="SPDR S&P 500 ETF Trust",
        category=AssetCategory.ETF,
        currency=currency,
        exchange="ARCX",
    )


def _contract(
    *,
    contract_id: str,
    strike: str,
    opt: OptionType = OptionType.CALL,
    exp: date = date(2026, 9, 18),
    underlying_id: str = "asset-spy-001",
    currency: str = "USD",
    style: ExerciseStyle = ExerciseStyle.EUROPEAN,
    multiplier: str = "100",
) -> OptionContract:
    return OptionContract(
        contract_id=contract_id,
        underlying_asset_id=underlying_id,
        option_type=opt,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=style,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal(multiplier),
        currency=currency,
    )


def _quote(
    *,
    instrument_id: str,
    bid: str | None = "4.90",
    ask: str | None = "5.10",
    last_price: str | None = "5.00",
    ts: datetime = datetime(2026, 6, 18, 15, 59, tzinfo=UTC),
    currency: str = "USD",
    quality: DataQualityStatus = DataQualityStatus.VALID,
) -> MarketQuote:
    return MarketQuote(
        instrument_id=instrument_id,
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        last_price=Decimal(last_price) if last_price is not None else None,
        quote_timestamp=ts,
        source="MOCK_FEED",
        currency=currency,
        quality_status=quality,
    )


class TestMarketDataExportsEnumsAndExceptions:
    """Verify Stage 7.1 enums, exceptions, and public package exports."""

    def test_public_exports_uniqueness_and_subprocess_imports(self) -> None:
        expected_enums = ("BarInterval", "TradingSessionStatus", "DataLatencyClass")
        expected_models = (
            "ProviderCapabilities",
            "ProviderHealthStatus",
            "OHLCVBar",
            "HistoricalOHLCVSeries",
            "UnderlyingQuote",
            "OptionChainEntry",
            "OptionChainSnapshot",
        )
        expected_exceptions = (
            "MarketDataError",
            "ProviderAuthenticationError",
            "ProviderRateLimitError",
            "ProviderTimeoutError",
            "ProviderUnavailableError",
            "SymbolNotFoundError",
            "ProviderDataNormalizationError",
        )

        assert len(core.__all__) == len(set(core.__all__))
        assert len(core_models.__all__) == len(set(core_models.__all__))

        for name in expected_enums:
            assert name in core.__all__
            assert getattr(core, name) is getattr(core_enums, name)

        for name in expected_models:
            assert name in core.__all__
            assert name in core_models.__all__
            assert getattr(core, name) is getattr(core_models, name)
            assert getattr(core, name) is getattr(md_models, name)

        for name in expected_exceptions:
            assert name in core.__all__
            exc_cls = getattr(core, name)
            assert exc_cls is getattr(core_exc, name)
            assert issubclass(exc_cls, MarketDataError)
            assert issubclass(exc_cls, OptionsLabError)

        rate_err = ProviderRateLimitError("throttled", retry_after_seconds=Decimal("2.5"))
        assert rate_err.retry_after_seconds == Decimal("2.5")
        assert ProviderRateLimitError("throttled").retry_after_seconds is None

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import core; from core import OptionChainSnapshot, BarInterval, MarketDataError; "
                "assert OptionChainSnapshot is core.models.OptionChainSnapshot",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


class TestProviderCapabilitiesAndHealth:
    """Verify ProviderCapabilities and ProviderHealthStatus validation and immutability."""

    def test_valid_capabilities_and_health_roundtrip_and_immutability(self) -> None:
        caps = ProviderCapabilities(
            provider_id="mock-feed",
            display_name="Mock Market Data Feed",
            supported_asset_categories=(AssetCategory.EQUITY, AssetCategory.ETF),
            supports_historical_ohlcv=True,
            supports_underlying_quotes=True,
            supports_option_chains=True,
            supports_real_time=False,
            provides_delayed_quotes=True,
            typical_delay_seconds=900,
            supported_intervals=(BarInterval.ONE_DAY, BarInterval.ONE_HOUR),
            requires_api_key=False,
            max_requests_per_minute=60,
        )
        assert isinstance(caps.supported_asset_categories, tuple)
        assert isinstance(caps.supported_intervals, tuple)
        assert ProviderCapabilities.model_validate_json(caps.model_dump_json()) == caps

        health = ProviderHealthStatus(
            provider_id="mock-feed",
            is_healthy=True,
            checked_at=datetime(2026, 6, 18, 21, 0, tzinfo=_TZ_PLUS5),
            latency_ms=Decimal("12.34"),
            message="Operational",
        )
        assert health.checked_at == datetime(2026, 6, 18, 16, 0, tzinfo=UTC)
        assert ProviderHealthStatus.model_validate_json(health.model_dump_json()) == health

        with pytest.raises(ValidationError):
            caps.provider_id = "other"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            ProviderCapabilities(
                provider_id="mock-feed",
                display_name="Mock",
                supported_asset_categories=(AssetCategory.EQUITY,),
                supports_historical_ohlcv=False,
                supports_underlying_quotes=True,
                supports_option_chains=False,
                supports_real_time=True,
                provides_delayed_quotes=False,
                requires_api_key=False,
                extra_field="forbidden",  # type: ignore[call-arg]
            )

    def test_capabilities_and_health_reject_invalid_inputs(self) -> None:
        base: dict[str, object] = {
            "provider_id": "mock",
            "display_name": "Mock",
            "supported_asset_categories": [AssetCategory.EQUITY],
            "supports_historical_ohlcv": True,
            "supports_underlying_quotes": True,
            "supports_option_chains": False,
            "supports_real_time": False,
            "provides_delayed_quotes": True,
            "typical_delay_seconds": 900,
            "supported_intervals": [BarInterval.ONE_DAY],
            "requires_api_key": False,
        }
        # Empty/duplicate categories & intervals, no capabilities, missing intervals
        override_cases: tuple[dict[str, object], ...] = (
            {"supported_asset_categories": []},
            {"supported_asset_categories": [AssetCategory.EQUITY, AssetCategory.EQUITY]},
            {"supported_intervals": [BarInterval.ONE_DAY, BarInterval.ONE_DAY]},
            {"supports_historical_ohlcv": True, "supported_intervals": []},
            {
                "supports_historical_ohlcv": False,
                "supports_underlying_quotes": False,
                "supports_option_chains": False,
                "supported_intervals": [],
            },
            {"typical_delay_seconds": 0},
            {"provides_delayed_quotes": False, "typical_delay_seconds": 60},
            {"supports_real_time": 1},
            {"typical_delay_seconds": True},
            {"max_requests_per_minute": 0},
        )
        for overrides in override_cases:
            with pytest.raises(ValidationError):
                ProviderCapabilities(**{**base, **overrides})  # type: ignore[arg-type]

        for bad_latency in (12.5, True, Decimal("-1"), Decimal("NaN"), Decimal("Infinity")):
            with pytest.raises(ValidationError):
                ProviderHealthStatus(
                    provider_id="mock",
                    is_healthy=True,
                    checked_at=_RETRIEVED_AT,
                    latency_ms=bad_latency,  # type: ignore[arg-type]
                )
        with pytest.raises(ValidationError):
            ProviderHealthStatus(
                provider_id="mock",
                is_healthy=True,
                checked_at=datetime(2026, 6, 18, 12, 0),  # noqa: DTZ001
            )


class TestHistoricalOHLCVModels:
    """Verify OHLCVBar and HistoricalOHLCVSeries invariants and PriceObservation conversion."""

    def test_ohlcv_bar_valid_envelope_and_invalid_rejections(self) -> None:
        bar = OHLCVBar(
            instrument_id="asset-spy-001",
            bar_timestamp=datetime(2026, 6, 17, 20, 0, tzinfo=_TZ_PLUS5),
            interval=BarInterval.ONE_DAY,
            open=Decimal("540.00"),
            high=Decimal("545.25"),
            low=Decimal("539.50"),
            close=Decimal("544.10"),
            adjusted_close=Decimal("543.90"),
            volume=Decimal("0"),
            currency="USD",
            source="MOCK",
        )
        assert bar.bar_timestamp == datetime(2026, 6, 17, 15, 0, tzinfo=UTC)
        assert OHLCVBar.model_validate_json(bar.model_dump_json()) == bar

        for bad_kw in (
            {"open": 540.0},
            {"close": True},
            {"high": Decimal("NaN")},
            {"low": Decimal("Infinity")},
            {"volume": Decimal("-1")},
            {"open": Decimal("0")},
            {"adjusted_close": Decimal("0")},
            {"low": Decimal("541.00")},  # low > open
            {"high": Decimal("543.99")},  # high < close
            {"low": Decimal("546.00"), "high": Decimal("545.00")},  # low > high
            {"bar_timestamp": datetime(2026, 6, 17, 16, 0)},  # noqa: DTZ001
        ):
            payload = {
                "instrument_id": "asset-spy-001",
                "bar_timestamp": datetime(2026, 6, 17, 20, 0, tzinfo=UTC),
                "interval": BarInterval.ONE_DAY,
                "open": Decimal("540"),
                "high": Decimal("545"),
                "low": Decimal("539"),
                "close": Decimal("544"),
                "volume": Decimal("1000"),
                "currency": "USD",
                "source": "MOCK",
            }
            payload.update(bad_kw)
            with pytest.raises(ValidationError):
                OHLCVBar(**payload)  # type: ignore[arg-type]

    def test_historical_series_invariants_and_to_price_observations(self) -> None:
        asset = _asset()
        b1 = OHLCVBar(
            instrument_id=asset.asset_id,
            bar_timestamp=datetime(2026, 6, 16, 20, 0, tzinfo=UTC),
            interval=BarInterval.ONE_DAY,
            open=Decimal("535"),
            high=Decimal("538"),
            low=Decimal("534"),
            close=Decimal("537"),
            adjusted_close=Decimal("536.5"),
            volume=Decimal("1000"),
            currency="USD",
            source="MOCK",
        )
        b2 = OHLCVBar(
            instrument_id=asset.asset_id,
            bar_timestamp=datetime(2026, 6, 17, 20, 0, tzinfo=UTC),
            interval=BarInterval.ONE_DAY,
            open=Decimal("537"),
            high=Decimal("542"),
            low=Decimal("536"),
            close=Decimal("541"),
            adjusted_close=None,
            volume=Decimal("1200"),
            currency="USD",
            source="MOCK",
        )
        series = HistoricalOHLCVSeries(
            asset=asset,
            interval=BarInterval.ONE_DAY,
            bars=(b1, b2),
            source="MOCK",
            retrieved_at=_RETRIEVED_AT,
        )
        assert HistoricalOHLCVSeries.model_validate_json(series.model_dump_json()) == series

        obs_close = series.to_price_observations()
        assert all(isinstance(o, PriceObservation) for o in obs_close)
        assert [o.price for o in obs_close] == [Decimal("537"), Decimal("541")]
        assert [o.observed_at for o in obs_close] == [b1.bar_timestamp, b2.bar_timestamp]

        # Missing adjusted_close on b2 must NOT silently fall back to close
        with pytest.raises(DomainValidationError, match="adjusted_close=None"):
            series.to_price_observations(use_adjusted_close=True)

        b2_adj = b2.model_copy(update={"adjusted_close": Decimal("540.75")})
        series_adj = HistoricalOHLCVSeries(
            asset=asset,
            interval=BarInterval.ONE_DAY,
            bars=(b1, b2_adj),
            source="MOCK",
            retrieved_at=_RETRIEVED_AT,
        )
        obs_adj = series_adj.to_price_observations(use_adjusted_close=True)
        assert [o.price for o in obs_adj] == [Decimal("536.5"), Decimal("540.75")]

        # Reject empty, duplicate/unsorted timestamps, mismatched metadata, future bar
        with pytest.raises(ValidationError):
            HistoricalOHLCVSeries(
                asset=asset,
                interval=BarInterval.ONE_DAY,
                bars=(),
                source="MOCK",
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="strictly increasing"):
            HistoricalOHLCVSeries(
                asset=asset,
                interval=BarInterval.ONE_DAY,
                bars=(b1, b1),
                source="MOCK",
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="strictly increasing"):
            HistoricalOHLCVSeries(
                asset=asset,
                interval=BarInterval.ONE_DAY,
                bars=(b2, b1),
                source="MOCK",
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="instrument_id"):
            HistoricalOHLCVSeries(
                asset=asset,
                interval=BarInterval.ONE_DAY,
                bars=(b1.model_copy(update={"instrument_id": "other-asset"}),),
                source="MOCK",
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="sequence"):
            HistoricalOHLCVSeries(
                asset=asset,
                interval=BarInterval.ONE_DAY,
                bars="not-a-sequence",  # type: ignore[arg-type]
                source="MOCK",
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="currency"):
            HistoricalOHLCVSeries(
                asset=asset,
                interval=BarInterval.ONE_DAY,
                bars=(b1.model_copy(update={"currency": "EUR"}),),
                source="MOCK",
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="interval"):
            HistoricalOHLCVSeries(
                asset=asset,
                interval=BarInterval.ONE_HOUR,
                bars=(b1,),
                source="MOCK",
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="retrieved_at"):
            HistoricalOHLCVSeries(
                asset=asset,
                interval=BarInterval.ONE_DAY,
                bars=(
                    b1.model_copy(update={"bar_timestamp": _RETRIEVED_AT + timedelta(minutes=1)}),
                ),
                source="MOCK",
                retrieved_at=_RETRIEVED_AT,
            )


class TestUnderlyingQuoteAndOptionChainModels:
    """Verify UnderlyingQuote, OptionChainEntry, OptionChainSnapshot, and Decimal isolation."""

    def test_underlying_quote_identity_currency_and_latency_rules(self) -> None:
        asset = _asset()
        q = _quote(instrument_id=asset.asset_id, bid="540.00", ask="540.10", last_price="540.05")
        uq = UnderlyingQuote(
            asset=asset,
            quote=q,
            session_status=TradingSessionStatus.REGULAR,
            latency_class=DataLatencyClass.DELAYED,
            delay_seconds=900,
            previous_close=Decimal("538.00"),
            volume=Decimal("5000000"),
            retrieved_at=_RETRIEVED_AT,
        )
        assert UnderlyingQuote.model_validate_json(uq.model_dump_json()) == uq

        # DELAYED requires delay_seconds > 0; REAL_TIME rejects delay_seconds > 0
        with pytest.raises(ValidationError, match="delay_seconds > 0"):
            UnderlyingQuote(
                asset=asset,
                quote=q,
                session_status=TradingSessionStatus.REGULAR,
                latency_class=DataLatencyClass.DELAYED,
                delay_seconds=None,
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="REAL_TIME"):
            UnderlyingQuote(
                asset=asset,
                quote=q,
                session_status=TradingSessionStatus.REGULAR,
                latency_class=DataLatencyClass.REAL_TIME,
                delay_seconds=15,
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="currency"):
            UnderlyingQuote(
                asset=asset,
                quote=_quote(instrument_id=asset.asset_id, currency="EUR"),
                session_status=TradingSessionStatus.REGULAR,
                latency_class=DataLatencyClass.REAL_TIME,
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="instrument_id"):
            UnderlyingQuote(
                asset=asset,
                quote=_quote(instrument_id="other-id"),
                session_status=TradingSessionStatus.REGULAR,
                latency_class=DataLatencyClass.REAL_TIME,
                retrieved_at=_RETRIEVED_AT,
            )
        with pytest.raises(ValidationError, match="retrieved_at"):
            UnderlyingQuote(
                asset=asset,
                quote=_quote(
                    instrument_id=asset.asset_id,
                    ts=_RETRIEVED_AT + timedelta(seconds=1),
                ),
                session_status=TradingSessionStatus.REGULAR,
                latency_class=DataLatencyClass.REAL_TIME,
                retrieved_at=_RETRIEVED_AT,
            )

    def test_option_chain_snapshot_sorting_coordinates_multiplier_and_quote_inputs(self) -> None:
        asset = _asset()
        uq = UnderlyingQuote(
            asset=asset,
            quote=_quote(instrument_id=asset.asset_id, bid="540", ask="541", last_price="540.5"),
            session_status=TradingSessionStatus.REGULAR,
            latency_class=DataLatencyClass.DELAYED,
            delay_seconds=900,
            retrieved_at=_RETRIEVED_AT,
        )
        exp1 = date(2026, 9, 18)
        exp2 = date(2026, 12, 18)
        c1 = _contract(contract_id="c-sep-110", strike="110", opt=OptionType.CALL, exp=exp1)
        c2 = _contract(contract_id="p-sep-100", strike="100", opt=OptionType.PUT, exp=exp1)
        c3 = _contract(contract_id="c-sep-100", strike="100", opt=OptionType.CALL, exp=exp1)
        c4 = _contract(
            contract_id="c-dec-100-amer",
            strike="100",
            opt=OptionType.CALL,
            exp=exp2,
            style=ExerciseStyle.AMERICAN,
            multiplier="50",
        )

        # Missing quote sides remain None (never zero); provider_* fields stay distinct
        e1 = OptionChainEntry(
            contract=c1,
            quote=_quote(instrument_id=c1.contract_id, bid="2.10", ask="2.30", last_price=None),
            open_interest=Decimal("1500"),
            provider_implied_volatility=Decimal("0.19"),
            provider_delta=Decimal("0.35"),
            provider_gamma=Decimal("0.02"),
            provider_theta=Decimal("-0.04"),
            provider_vega=Decimal("0.18"),
            provider_rho=Decimal("-0.05"),
        )
        assert e1.provider_theta == Decimal("-0.04")
        assert e1.provider_rho == Decimal("-0.05")

        # OptionChainEntry rejects contract/quote identity & currency mismatches
        with pytest.raises(ValidationError, match="instrument_id"):
            OptionChainEntry(contract=c1, quote=_quote(instrument_id="wrong-id"))
        with pytest.raises(ValidationError, match="currency"):
            OptionChainEntry(
                contract=c1,
                quote=_quote(instrument_id=c1.contract_id, currency="EUR"),
            )
        e2 = OptionChainEntry(
            contract=c2,
            quote=_quote(instrument_id=c2.contract_id, bid="3.10", ask="3.30"),
        )
        e3 = OptionChainEntry(
            contract=c3,
            quote=_quote(instrument_id=c3.contract_id, bid="6.10", ask="6.30"),
        )
        e4 = OptionChainEntry(
            contract=c4,
            quote=_quote(instrument_id=c4.contract_id, bid=None, ask=None, last_price="9.50"),
        )
        assert e4.quote.bid is None
        assert e4.quote.mid_price is None
        assert e4.contract.multiplier == Decimal("50")

        raw_entries = [e4, e1, e2, e3]
        raw_copy = list(raw_entries)
        snap = OptionChainSnapshot(
            underlying=asset,
            underlying_quote=uq,
            valuation_timestamp=datetime(2026, 6, 18, 15, 59, tzinfo=UTC),
            retrieved_at=_RETRIEVED_AT,
            entries=raw_entries,  # type: ignore[arg-type]
            source="MOCK_FEED",
            latency_class=DataLatencyClass.DELAYED,
            session_status=TradingSessionStatus.REGULAR,
        )
        # Caller input not mutated; entries sorted by (expiration_date, option_type, strike_price)
        assert raw_entries == raw_copy
        assert snap.entries == (e3, e1, e2, e4)
        assert snap.expirations() == (exp1, exp2)
        assert OptionChainSnapshot.model_validate_json(snap.model_dump_json()) == snap

        # Slice conversion to OptionQuoteInput works for European contracts
        sep_calls = snap.to_quote_inputs(exp1, OptionType.CALL, price_source=QuotePriceSource.MID)
        assert len(sep_calls) == 2
        assert all(isinstance(qi, OptionQuoteInput) for qi in sep_calls)
        assert [qi.contract.strike_price for qi in sep_calls] == [Decimal("100"), Decimal("110")]

        # American contract is NOT relabeled to European; OptionQuoteInput rejects it cleanly
        with pytest.raises(ValidationError, match="EUROPEAN"):
            snap.to_quote_inputs(exp2, OptionType.CALL, price_source=QuotePriceSource.LAST)

        with pytest.raises(QuoteConsistencyError, match="EXPLICIT"):
            snap.to_quote_inputs(exp1, OptionType.CALL, price_source=QuotePriceSource.EXPLICIT)
        with pytest.raises(DomainValidationError, match="No option chain entries"):
            snap.to_quote_inputs(date(2027, 1, 15), OptionType.CALL)
        with pytest.raises(DomainValidationError, match="OptionType"):
            snap.to_quote_inputs(exp1, "CALL")  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError, match="QuotePriceSource"):
            snap.to_quote_inputs(exp1, OptionType.CALL, price_source="MID")  # type: ignore[arg-type]

        # Snapshot header/entry mismatches and future valuation_timestamp
        other_asset = _asset(asset_id="asset-qqq-001")
        with pytest.raises(ValidationError, match=r"underlying_quote\.asset"):
            OptionChainSnapshot(
                underlying=other_asset,
                underlying_quote=uq,
                valuation_timestamp=_RETRIEVED_AT,
                retrieved_at=_RETRIEVED_AT,
                entries=(e3,),
                source="MOCK_FEED",
                latency_class=DataLatencyClass.DELAYED,
                session_status=TradingSessionStatus.REGULAR,
            )
        with pytest.raises(ValidationError, match="retrieved_at"):
            OptionChainSnapshot(
                underlying=asset,
                underlying_quote=uq,
                valuation_timestamp=_RETRIEVED_AT + timedelta(seconds=1),
                retrieved_at=_RETRIEVED_AT,
                entries=(e3,),
                source="MOCK_FEED",
                latency_class=DataLatencyClass.DELAYED,
                session_status=TradingSessionStatus.REGULAR,
            )
        wrong_entry_asset = OptionChainEntry(
            contract=_contract(
                contract_id="c-qqq-100",
                strike="100",
                underlying_id="asset-qqq-001",
            ),
            quote=_quote(instrument_id="c-qqq-100"),
        )
        with pytest.raises(ValidationError, match="underlying_asset_id"):
            OptionChainSnapshot(
                underlying=asset,
                underlying_quote=uq,
                valuation_timestamp=_RETRIEVED_AT,
                retrieved_at=_RETRIEVED_AT,
                entries=(wrong_entry_asset,),
                source="MOCK_FEED",
                latency_class=DataLatencyClass.DELAYED,
                session_status=TradingSessionStatus.REGULAR,
            )
        wrong_entry_curr = OptionChainEntry(
            contract=_contract(contract_id="c-eur-100", strike="100", currency="EUR"),
            quote=_quote(instrument_id="c-eur-100", currency="EUR"),
        )
        with pytest.raises(ValidationError, match="currency"):
            OptionChainSnapshot(
                underlying=asset,
                underlying_quote=uq,
                valuation_timestamp=_RETRIEVED_AT,
                retrieved_at=_RETRIEVED_AT,
                entries=(wrong_entry_curr,),
                source="MOCK_FEED",
                latency_class=DataLatencyClass.DELAYED,
                session_status=TradingSessionStatus.REGULAR,
            )

        # Duplicate coordinate rejected
        dup_c3 = _contract(contract_id="c-sep-100-dup", strike="100", opt=OptionType.CALL, exp=exp1)
        dup_e3 = OptionChainEntry(contract=dup_c3, quote=_quote(instrument_id=dup_c3.contract_id))
        with pytest.raises(ValidationError, match="Duplicate option chain coordinate"):
            OptionChainSnapshot(
                underlying=asset,
                underlying_quote=uq,
                valuation_timestamp=_RETRIEVED_AT,
                retrieved_at=_RETRIEVED_AT,
                entries=(e3, dup_e3),
                source="MOCK_FEED",
                latency_class=DataLatencyClass.DELAYED,
                session_status=TradingSessionStatus.REGULAR,
            )

        # Missing multiplier rejected via OptionContract
        with pytest.raises(ValidationError):
            OptionContract(
                contract_id="bad-mult",
                underlying_asset_id=asset.asset_id,
                option_type=OptionType.CALL,
                strike_price=Decimal("100"),
                expiration_date=exp1,
                exercise_style=ExerciseStyle.EUROPEAN,
                currency="USD",
            )  # type: ignore[call-arg]

    def test_option_chain_snapshot_temporal_consistency_m01(self) -> None:
        asset = _asset()
        exp = date(2026, 9, 18)
        c1 = _contract(contract_id="c-sep-100", strike="100", opt=OptionType.CALL, exp=exp)
        c2 = _contract(contract_id="p-sep-100", strike="100", opt=OptionType.PUT, exp=exp)

        # Valid snapshot with older heterogeneous quote timestamps
        uq_older = UnderlyingQuote(
            asset=asset,
            quote=_quote(
                instrument_id=asset.asset_id,
                ts=_RETRIEVED_AT - timedelta(minutes=10),
            ),
            session_status=TradingSessionStatus.REGULAR,
            latency_class=DataLatencyClass.DELAYED,
            delay_seconds=600,
            retrieved_at=_RETRIEVED_AT - timedelta(seconds=30),
        )
        e1_older = OptionChainEntry(
            contract=c1,
            quote=_quote(instrument_id=c1.contract_id, ts=_RETRIEVED_AT - timedelta(minutes=5)),
        )
        e2_older = OptionChainEntry(
            contract=c2,
            quote=_quote(instrument_id=c2.contract_id, ts=_RETRIEVED_AT - timedelta(minutes=2)),
        )
        snap_older = OptionChainSnapshot(
            underlying=asset,
            underlying_quote=uq_older,
            valuation_timestamp=_RETRIEVED_AT - timedelta(minutes=1),
            retrieved_at=_RETRIEVED_AT,
            entries=(e1_older, e2_older),
            source="MOCK_FEED",
            latency_class=DataLatencyClass.DELAYED,
            session_status=TradingSessionStatus.REGULAR,
        )
        assert len(snap_older.entries) == 2

        # Boundary equality: all timestamps == snapshot.retrieved_at
        uq_exact = UnderlyingQuote(
            asset=asset,
            quote=_quote(instrument_id=asset.asset_id, ts=_RETRIEVED_AT),
            session_status=TradingSessionStatus.REGULAR,
            latency_class=DataLatencyClass.REAL_TIME,
            retrieved_at=_RETRIEVED_AT,
        )
        e1_exact = OptionChainEntry(
            contract=c1,
            quote=_quote(instrument_id=c1.contract_id, ts=_RETRIEVED_AT),
        )
        snap_exact = OptionChainSnapshot(
            underlying=asset,
            underlying_quote=uq_exact,
            valuation_timestamp=_RETRIEVED_AT,
            retrieved_at=_RETRIEVED_AT,
            entries=(e1_exact,),
            source="MOCK_FEED",
            latency_class=DataLatencyClass.REAL_TIME,
            session_status=TradingSessionStatus.REGULAR,
        )
        assert snap_exact.retrieved_at == _RETRIEVED_AT

        # 1. Underlying quote retrieval after snapshot retrieval -> QuoteConsistencyError
        uq_future_ret = UnderlyingQuote(
            asset=asset,
            quote=_quote(instrument_id=asset.asset_id, ts=_RETRIEVED_AT),
            session_status=TradingSessionStatus.REGULAR,
            latency_class=DataLatencyClass.REAL_TIME,
            retrieved_at=_RETRIEVED_AT + timedelta(seconds=1),
        )
        with pytest.raises(ValidationError, match=r"underlying_quote\.retrieved_at") as exc1:
            OptionChainSnapshot(
                underlying=asset,
                underlying_quote=uq_future_ret,
                valuation_timestamp=_RETRIEVED_AT,
                retrieved_at=_RETRIEVED_AT,
                entries=(e1_exact,),
                source="MOCK_FEED",
                latency_class=DataLatencyClass.REAL_TIME,
                session_status=TradingSessionStatus.REGULAR,
            )
        assert isinstance(exc1.value.errors()[0].get("ctx", {}).get("error"), QuoteConsistencyError)

        # 2. Underlying quote.quote_timestamp after snapshot retrieval -> QuoteConsistencyError
        uq_future_qt = UnderlyingQuote(
            asset=asset,
            quote=_quote(instrument_id=asset.asset_id, ts=_RETRIEVED_AT + timedelta(seconds=1)),
            session_status=TradingSessionStatus.REGULAR,
            latency_class=DataLatencyClass.REAL_TIME,
            retrieved_at=_RETRIEVED_AT + timedelta(seconds=1),
        )
        with pytest.raises(
            ValidationError, match=r"underlying_quote\.quote\.quote_timestamp"
        ) as exc2:
            OptionChainSnapshot(
                underlying=asset,
                underlying_quote=uq_future_qt,
                valuation_timestamp=_RETRIEVED_AT,
                retrieved_at=_RETRIEVED_AT,
                entries=(e1_exact,),
                source="MOCK_FEED",
                latency_class=DataLatencyClass.REAL_TIME,
                session_status=TradingSessionStatus.REGULAR,
            )
        assert isinstance(exc2.value.errors()[0].get("ctx", {}).get("error"), QuoteConsistencyError)

        # 3. Option entry quote timestamp after snapshot retrieval -> QuoteConsistencyError
        e2_future = OptionChainEntry(
            contract=c2,
            quote=_quote(
                instrument_id=c2.contract_id,
                ts=_RETRIEVED_AT + timedelta(microseconds=1),
            ),
        )
        with pytest.raises(ValidationError, match=r"entries\[1\]\.quote\.quote_timestamp") as exc3:
            OptionChainSnapshot(
                underlying=asset,
                underlying_quote=uq_exact,
                valuation_timestamp=_RETRIEVED_AT,
                retrieved_at=_RETRIEVED_AT,
                entries=(e1_exact, e2_future),
                source="MOCK_FEED",
                latency_class=DataLatencyClass.REAL_TIME,
                session_status=TradingSessionStatus.REGULAR,
            )
        assert isinstance(exc3.value.errors()[0].get("ctx", {}).get("error"), QuoteConsistencyError)

    def test_decimal_context_isolation_across_market_data_models(self) -> None:
        asset = _asset()
        with localcontext() as ctx:
            ctx.prec = 6
            ctx.rounding = ROUND_FLOOR
            ctx.Emin = -10
            ctx.Emax = 10
            for trap in (
                InvalidOperation,
                FloatOperation,
                DivisionByZero,
                Overflow,
                Underflow,
                Subnormal,
                Inexact,
                Rounded,
                Clamped,
            ):
                ctx.traps[trap] = True
            ctx.clear_flags()
            traps_before = dict(ctx.traps)

            bar = OHLCVBar(
                instrument_id=asset.asset_id,
                bar_timestamp=_RETRIEVED_AT,
                interval=BarInterval.ONE_DAY,
                open=Decimal("100.123456789"),
                high=Decimal("101.123456789"),
                low=Decimal("99.123456789"),
                close=Decimal("100.987654321"),
                volume=Decimal("123456789.5"),
                currency="USD",
                source="MOCK",
            )
            assert bar.close == Decimal("100.987654321")
            assert ctx.prec == 6
            assert ctx.rounding == ROUND_FLOOR
            assert ctx.Emin == -10
            assert ctx.Emax == 10
            assert dict(ctx.traps) == traps_before
            assert all(not flag for flag in ctx.flags.values())

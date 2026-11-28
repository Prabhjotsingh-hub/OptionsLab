"""Unit tests for MarketQuote domain model."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from core.enums import DataQualityStatus
from core.exceptions import QuoteConsistencyError
from core.models.market import MarketQuote


def test_market_quote_valid_with_mid_and_spread(sample_utc_timestamp: datetime) -> None:
    """Verify valid MarketQuote calculates exact Decimal mid_price and spread."""
    quote = MarketQuote(
        instrument_id="opt-aapl-20260619-c200",
        bid=Decimal("5.10"),
        ask=Decimal("5.30"),
        last_price=Decimal("5.25"),
        bid_size=Decimal("15"),
        ask_size=Decimal("22"),
        quote_timestamp=sample_utc_timestamp,
        source="OPRA",
        currency="USD",
        quality_status=DataQualityStatus.VALID,
    )
    assert quote.mid_price == Decimal("5.20")
    assert quote.spread == Decimal("0.20")


def test_market_quote_explicit_missing_prices_never_fabricated(
    sample_utc_timestamp: datetime,
) -> None:
    """Verify missing bid/ask prices remain None and mid_price is not fabricated."""
    quote = MarketQuote(
        instrument_id="opt-aapl-20260619-c200",
        bid=None,
        ask=Decimal("5.30"),
        last_price=Decimal("5.15"),
        quote_timestamp=sample_utc_timestamp,
        source="MANUAL_SNAPSHOT",
        currency="USD",
        quality_status=DataQualityStatus.PARTIAL,
    )
    assert quote.bid is None
    assert quote.mid_price is None
    assert quote.spread is None


@pytest.mark.parametrize(
    ("bid", "ask", "last_price"),
    [
        (Decimal("5.10"), None, None),
        (None, Decimal("5.30"), None),
        (None, None, Decimal("5.25")),
    ],
)
def test_market_quote_supports_valid_single_price_observations(
    sample_utc_timestamp: datetime,
    bid: Decimal | None,
    ask: Decimal | None,
    last_price: Decimal | None,
) -> None:
    """Verify VALID quotes with bid-only, ask-only, or last-price-only are supported."""
    quote = MarketQuote(
        instrument_id="opt-aapl-20260619-c200",
        bid=bid,
        ask=ask,
        last_price=last_price,
        quote_timestamp=sample_utc_timestamp,
        source="OPRA",
        currency="USD",
        quality_status=DataQualityStatus.VALID,
    )
    assert quote.quality_status == DataQualityStatus.VALID
    assert quote.mid_price is None
    assert quote.spread is None


def test_market_quote_rejects_valid_status_with_no_price_fields(
    sample_utc_timestamp: datetime,
) -> None:
    """Verify VALID quote with bid=None, ask=None, and last_price=None is rejected (F-04)."""
    with pytest.raises(ValidationError, match="must include at least one price") as exc_info:
        MarketQuote(
            instrument_id="opt-aapl-20260619-c200",
            bid=None,
            ask=None,
            last_price=None,
            quote_timestamp=sample_utc_timestamp,
            source="OPRA",
            currency="USD",
            quality_status=DataQualityStatus.VALID,
        )
    underlying_err = exc_info.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(underlying_err, QuoteConsistencyError)


@pytest.mark.parametrize(
    "non_valid_status",
    [
        DataQualityStatus.STALE,
        DataQualityStatus.SUSPECT,
        DataQualityStatus.INDICATIVE,
        DataQualityStatus.PARTIAL,
    ],
)
def test_market_quote_allows_non_valid_statuses_without_prices(
    sample_utc_timestamp: datetime,
    non_valid_status: DataQualityStatus,
) -> None:
    """Verify STALE, SUSPECT, INDICATIVE, and PARTIAL quotes allow missing prices."""
    quote = MarketQuote(
        instrument_id="opt-aapl-20260619-c200",
        bid=None,
        ask=None,
        last_price=None,
        quote_timestamp=sample_utc_timestamp,
        source="OPRA",
        currency="USD",
        quality_status=non_valid_status,
    )
    assert quote.quality_status == non_valid_status


def test_market_quote_rejects_orphaned_bid_or_ask_sizes(
    sample_utc_timestamp: datetime,
) -> None:
    """Verify bid_size without bid price and ask_size without ask price are rejected (F-04)."""
    with pytest.raises(
        ValidationError, match="cannot specify bid_size when bid price is None"
    ) as exc_bid:
        MarketQuote(
            instrument_id="opt-aapl-20260619-c200",
            bid=None,
            ask=Decimal("5.30"),
            bid_size=Decimal("10"),
            quote_timestamp=sample_utc_timestamp,
            source="OPRA",
            currency="USD",
        )
    assert isinstance(exc_bid.value.errors()[0].get("ctx", {}).get("error"), QuoteConsistencyError)

    with pytest.raises(
        ValidationError, match="cannot specify ask_size when ask price is None"
    ) as exc_ask:
        MarketQuote(
            instrument_id="opt-aapl-20260619-c200",
            bid=Decimal("5.10"),
            ask=None,
            ask_size=Decimal("10"),
            quote_timestamp=sample_utc_timestamp,
            source="OPRA",
            currency="USD",
        )
    assert isinstance(exc_ask.value.errors()[0].get("ctx", {}).get("error"), QuoteConsistencyError)


def test_market_quote_rejects_inverted_bid_ask(sample_utc_timestamp: datetime) -> None:
    """Verify bid cannot exceed ask when both are present."""
    with pytest.raises(ValidationError, match=r"bid .* cannot exceed ask") as exc_info:
        MarketQuote(
            instrument_id="opt-aapl-20260619-c200",
            bid=Decimal("5.50"),
            ask=Decimal("5.40"),
            quote_timestamp=sample_utc_timestamp,
            source="OPRA",
            currency="USD",
        )
    assert isinstance(exc_info.value.errors()[0].get("ctx", {}).get("error"), QuoteConsistencyError)


@pytest.mark.parametrize(
    "field",
    ["bid", "ask", "last_price", "bid_size", "ask_size"],
)
def test_market_quote_rejects_negative_prices_and_sizes(
    sample_utc_timestamp: datetime,
    field: str,
) -> None:
    """Verify all price and size fields reject negative values."""
    payload: dict[str, object] = {
        "instrument_id": "asset-aapl-001",
        "bid": Decimal("100.00"),
        "ask": Decimal("100.05"),
        "quote_timestamp": sample_utc_timestamp,
        "source": "IEX",
        "currency": "USD",
        field: Decimal("-0.01"),
    }
    with pytest.raises(ValidationError, match="cannot be negative"):
        MarketQuote.model_validate(payload)


def test_market_quote_rejects_naive_timestamp() -> None:
    """Verify MarketQuote rejects naive timestamps."""
    naive_ts = datetime(2026, 3, 15, 14, 30, 0)  # noqa: DTZ001
    with pytest.raises(ValidationError, match="timezone-aware"):
        MarketQuote(
            instrument_id="asset-aapl-001",
            bid=Decimal("100.00"),
            ask=Decimal("100.05"),
            quote_timestamp=naive_ts,
            source="XNAS",
            currency="USD",
        )

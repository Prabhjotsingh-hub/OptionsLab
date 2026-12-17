"""Structural typing protocols for market-data providers and caches."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from types import TracebackType
from typing import Protocol, Self, TypeVar, runtime_checkable

from core.enums import BarInterval
from core.models.asset import UnderlyingAsset
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OptionChainSnapshot,
    ProviderCapabilities,
    ProviderHealthStatus,
    UnderlyingQuote,
)

T = TypeVar("T")


@runtime_checkable
class MarketDataProvider(Protocol):
    """Provider-independent contract for retrieving normalized market data."""

    @property
    def provider_id(self) -> str:
        """Return unique identifier for this market-data provider."""
        ...

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return immutable capability declaration for this provider."""
        ...

    def health_check(self) -> ProviderHealthStatus:
        """Check provider availability and return a normalized health snapshot."""
        ...

    def get_underlying_asset(self, symbol: str) -> UnderlyingAsset:
        """Retrieve normalized underlying instrument metadata for `symbol`."""
        ...

    def get_historical_ohlcv(
        self,
        symbol: str,
        *,
        interval: BarInterval,
        start: datetime,
        end: datetime,
    ) -> HistoricalOHLCVSeries:
        """Retrieve time-ordered historical OHLCV bars for `symbol`."""
        ...

    def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
        """Retrieve the latest observed underlying quote for `symbol`."""
        ...

    def get_option_chain(
        self,
        symbol: str,
        *,
        expiration_date: date | None = None,
    ) -> OptionChainSnapshot:
        """Retrieve a normalized option-chain snapshot for `symbol`."""
        ...


@runtime_checkable
class MarketDataCache(Protocol[T]):
    """Typed cache contract for storing and expiring normalized market-data objects."""

    def get(self, key: str) -> T | None:
        """Return cached value for `key` if present and unexpired, else `None`."""
        ...

    def set(self, key: str, value: T, *, ttl_seconds: Decimal | int) -> None:
        """Store `value` under `key` with a positive time-to-live in seconds."""
        ...

    def invalidate(self, key: str) -> bool:
        """Remove `key` from cache, returning `True` if an entry was removed."""
        ...

    def clear(self) -> None:
        """Remove all entries from the cache."""
        ...


@runtime_checkable
class ClosableMarketDataProvider(Protocol):
    """Optional lifecycle protocol for providers managing HTTP clients or sockets."""

    def close(self) -> None:
        """Release underlying transport resources idempotently."""
        ...

    def __enter__(self) -> Self:
        """Enter resource-managed provider context and return self."""
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Exit resource-managed provider context and close resources."""
        ...

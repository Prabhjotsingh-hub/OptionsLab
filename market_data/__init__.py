"""Provider-independent market data protocols, policies, normalization, and service."""

from __future__ import annotations

from market_data.alignment import (
    align_market_data_risk_factors,
    fx_quotes_to_risk_factor_series,
    ohlcv_series_to_risk_factor_series,
)
from market_data.cache import InMemoryMarketDataCache
from market_data.instruments import (
    AmbiguousInstrumentError,
    CanonicalInstrumentRecord,
    InstrumentKind,
    InstrumentRegistry,
    InstrumentRegistryStateError,
    InstrumentStatus,
    RegistryIngestionSummary,
    UnsupportedInstrumentError,
)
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
from market_data.policies import (
    RateLimitPolicy,
    RetryPolicy,
    SlidingWindowRateLimiter,
    StalenessPolicy,
    TimeoutPolicy,
)
from market_data.protocols import (
    ClosableMarketDataProvider,
    MarketDataCache,
    MarketDataProvider,
)
from market_data.providers.angelone import (
    AngelOneMarketDataProvider,
    AngelOneSessionProvider,
)
from market_data.providers.angelone_ws import AngelOneWebSocketStreamAdapter
from market_data.providers.mock import MockMarketDataProvider
from market_data.providers.upstox import UpstoxMarketDataProvider
from market_data.providers.upstox_ws import UpstoxWebSocketStreamAdapter
from market_data.routing import (
    FailoverEvent,
    FailoverMarketDataProvider,
    FailoverPolicy,
)
from market_data.service import (
    ChainScenarioAnalysisResult,
    MarketDataService,
    TimeoutAwareMarketDataProvider,
)
from market_data.streaming import (
    BackpressurePolicy,
    StreamAdapterFrameResult,
    StreamCapabilities,
    StreamConnectionState,
    StreamEventKind,
    StreamHandshake,
    StreamHeartbeatConfig,
    StreamMetricsSnapshot,
    StreamQueueConfig,
    StreamQueueOverflowError,
    StreamReconnectPolicy,
    StreamStatusEvent,
    StreamSubscriptionMode,
    StreamSubscriptionSpec,
    StreamTickEvent,
    WebSocketMarketDataStreamer,
    WebSocketStreamAdapter,
)

__all__ = [
    "AmbiguousInstrumentError",
    "AngelOneMarketDataProvider",
    "AngelOneSessionProvider",
    "AngelOneWebSocketStreamAdapter",
    "BackpressurePolicy",
    "CanonicalInstrumentRecord",
    "ChainScenarioAnalysisResult",
    "ClosableMarketDataProvider",
    "FailoverEvent",
    "FailoverMarketDataProvider",
    "FailoverPolicy",
    "InMemoryMarketDataCache",
    "InstrumentKind",
    "InstrumentRegistry",
    "InstrumentRegistryStateError",
    "InstrumentStatus",
    "MarketDataCache",
    "MarketDataProvider",
    "MarketDataService",
    "MockMarketDataProvider",
    "RateLimitPolicy",
    "RegistryIngestionSummary",
    "RetryPolicy",
    "SlidingWindowRateLimiter",
    "StalenessPolicy",
    "StreamAdapterFrameResult",
    "StreamCapabilities",
    "StreamConnectionState",
    "StreamEventKind",
    "StreamHandshake",
    "StreamHeartbeatConfig",
    "StreamMetricsSnapshot",
    "StreamQueueConfig",
    "StreamQueueOverflowError",
    "StreamReconnectPolicy",
    "StreamStatusEvent",
    "StreamSubscriptionMode",
    "StreamSubscriptionSpec",
    "StreamTickEvent",
    "TimeoutAwareMarketDataProvider",
    "TimeoutPolicy",
    "UnsupportedInstrumentError",
    "UpstoxMarketDataProvider",
    "UpstoxWebSocketStreamAdapter",
    "WebSocketMarketDataStreamer",
    "WebSocketStreamAdapter",
    "align_market_data_risk_factors",
    "fx_quotes_to_risk_factor_series",
    "normalize_decimal",
    "normalize_historical_ohlcv_series",
    "normalize_market_quote",
    "normalize_ohlcv_bar",
    "normalize_option_chain_entry",
    "normalize_option_chain_snapshot",
    "normalize_option_contract",
    "normalize_optional_decimal",
    "normalize_timestamp",
    "normalize_underlying_asset",
    "normalize_underlying_quote",
    "ohlcv_series_to_risk_factor_series",
]

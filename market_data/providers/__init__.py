"""Market data provider adapters (mock/offline and HTTP/auth foundations)."""

from __future__ import annotations

from market_data.providers.angelone import (
    ANGELONE_API_BASE_URL,
    AngelOneMarketDataProvider,
    AngelOneSessionProvider,
)
from market_data.providers.angelone_instruments import (
    AngelOneNormalizationBatchResult,
    load_angelone_instruments_json,
    normalize_angelone_instrument_record,
    normalize_angelone_instruments,
)
from market_data.providers.angelone_ws import ANGELONE_WS_URL, AngelOneWebSocketStreamAdapter
from market_data.providers.auth import AccessTokenProvider, BearerAccessTokenProvider
from market_data.providers.base_http import (
    HttpMarketDataTransport,
    parse_retry_after_seconds,
    validate_https_base_url,
)
from market_data.providers.base_ws import (
    WebSocketClientConnection,
    WebSocketClientTransport,
    WebSocketDisconnectError,
    WebSocketHandshakeError,
)
from market_data.providers.mock import MockMarketDataProvider
from market_data.providers.upstox import UPSTOX_API_BASE_URL, UpstoxMarketDataProvider
from market_data.providers.upstox_instruments import (
    UpstoxNormalizationBatchResult,
    load_upstox_instruments_gzip,
    load_upstox_instruments_json,
    normalize_upstox_instrument_record,
    normalize_upstox_instruments,
)
from market_data.providers.upstox_ws import (
    UPSTOX_WS_AUTHORIZE_ENDPOINT,
    UpstoxWebSocketStreamAdapter,
)

__all__ = [
    "ANGELONE_API_BASE_URL",
    "ANGELONE_WS_URL",
    "UPSTOX_API_BASE_URL",
    "UPSTOX_WS_AUTHORIZE_ENDPOINT",
    "AccessTokenProvider",
    "AngelOneMarketDataProvider",
    "AngelOneNormalizationBatchResult",
    "AngelOneSessionProvider",
    "AngelOneWebSocketStreamAdapter",
    "BearerAccessTokenProvider",
    "HttpMarketDataTransport",
    "MockMarketDataProvider",
    "UpstoxMarketDataProvider",
    "UpstoxNormalizationBatchResult",
    "UpstoxWebSocketStreamAdapter",
    "WebSocketClientConnection",
    "WebSocketClientTransport",
    "WebSocketDisconnectError",
    "WebSocketHandshakeError",
    "load_angelone_instruments_json",
    "load_upstox_instruments_gzip",
    "load_upstox_instruments_json",
    "normalize_angelone_instrument_record",
    "normalize_angelone_instruments",
    "normalize_upstox_instrument_record",
    "normalize_upstox_instruments",
    "parse_retry_after_seconds",
    "validate_https_base_url",
]

"""Market data provider adapters (mock/offline and HTTP/auth foundations)."""

from __future__ import annotations

from market_data.providers.auth import AccessTokenProvider, BearerAccessTokenProvider
from market_data.providers.base_http import (
    HttpMarketDataTransport,
    parse_retry_after_seconds,
    validate_https_base_url,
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

__all__ = [
    "UPSTOX_API_BASE_URL",
    "AccessTokenProvider",
    "BearerAccessTokenProvider",
    "HttpMarketDataTransport",
    "MockMarketDataProvider",
    "UpstoxMarketDataProvider",
    "UpstoxNormalizationBatchResult",
    "load_upstox_instruments_gzip",
    "load_upstox_instruments_json",
    "normalize_upstox_instrument_record",
    "normalize_upstox_instruments",
    "parse_retry_after_seconds",
    "validate_https_base_url",
]

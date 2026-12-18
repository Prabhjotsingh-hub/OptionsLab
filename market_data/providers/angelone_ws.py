"""Angel One SmartAPI WebSocket 2.0 (`smart-stream`) adapter & binary decoder.

Verified official SmartAPI WebSocket 2.0 specification (2026-12-18):
- Endpoint: `wss://smartapisocket.angelone.in/smart-stream`
- Auth Headers: `Authorization`, `x-api-key`, `x-client-code`, `x-feed-token`
- Limits: 3 concurrent WebSocket connections per client code; max 1,000 `(mode, token)` pairs
- Heartbeat: UTF-8 text `"ping"` every 30s -> expects `"pong"`
- Control JSON: `{"correlationID": ..., "action": 1|0, "params": {"mode": ..., "tokenList": [...]}}`
- Supported Modes: `1` (`LTP`, >=51B), `2` (`QUOTE`, >=123B), `3` (`SNAP_QUOTE`/`FULL`, >=347B)
- Explicit Limitations: Option Greeks are NOT streamed over SmartAPI WebSocket v2
  (`supports_option_greeks=False`); currency derivatives (`CDS` / `exchangeType=13`) divide raw
  integers by `10^7`, while all other segments divide by `100`.
"""

from __future__ import annotations

import json
import math
import struct
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from pydantic import SecretStr, ValidationError

from config.logging_config import redact_sensitive_text
from core.enums import DataLatencyClass, DataQualityStatus, TradingSessionStatus
from core.exceptions import (
    DomainValidationError,
    MarketDataError,
    ProviderDataNormalizationError,
)
from core.models.market import MarketQuote
from core.validators import validate_currency_code, validate_non_blank_text
from market_data.instruments import InstrumentRegistry, UnsupportedInstrumentError
from market_data.normalization import _build_domain_model, normalize_optional_decimal
from market_data.providers.angelone import (
    _SMARTAPI_AUTH_ERROR_CODES,
    AngelOneSessionProvider,
)
from market_data.providers.auth import _coerce_secret_token
from market_data.providers.base_ws import _validate_wss_url
from market_data.streaming import (
    StreamAdapterFrameResult,
    StreamCapabilities,
    StreamHandshake,
    StreamSubscriptionMode,
    StreamSubscriptionSpec,
    StreamTickEvent,
)

ANGELONE_WS_URL = "wss://smartapisocket.angelone.in/smart-stream"
ANGELONE_WS_MAX_SUBSCRIPTIONS = 1000
ANGELONE_WS_MAX_CONCURRENT_CONNECTIONS = 3

_UNIX_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MIN_VALID_EPOCH_MS = 315_532_800_000
_MAX_VALID_EPOCH_MS = 4_102_444_800_000

_EXCHANGE_SEGMENT_TO_WS_TYPE: Mapping[str, int] = {
    "NSE": 1,
    "NFO": 2,
    "BSE": 3,
    "BFO": 4,
    "MCX": 5,
    "NCDEX": 7,
    "CDS": 13,
}
_WS_TYPE_TO_EXCHANGE_SEGMENT: Mapping[int, str] = {
    v: k for k, v in _EXCHANGE_SEGMENT_TO_WS_TYPE.items()
}

_MODE_TO_WIRE_INT: Mapping[StreamSubscriptionMode, int] = {
    StreamSubscriptionMode.LTP: 1,
    StreamSubscriptionMode.QUOTE: 2,
    StreamSubscriptionMode.FULL: 3,
}
_WIRE_INT_TO_MODE: Mapping[int, StreamSubscriptionMode] = {
    v: k for k, v in _MODE_TO_WIRE_INT.items()
}

_PAISE_DIVISOR = Decimal("100")
_CURRENCY_DIVISOR = Decimal("10000000")
_DEPTH_ENTRY_STRUCT = struct.Struct("<HqQH")


def _epoch_ms_to_utc(epoch_ms: int, field_name: str) -> datetime:
    if epoch_ms < _MIN_VALID_EPOCH_MS or epoch_ms > _MAX_VALID_EPOCH_MS:
        raise ProviderDataNormalizationError(
            f"Angel One WebSocket '{field_name}' epoch ms out of range: {epoch_ms}."
        )
    sec, rem_ms = divmod(epoch_ms, 1000)
    return _UNIX_EPOCH_UTC + timedelta(seconds=sec, milliseconds=rem_ms)


def _scale_ws_price(raw_int: int, divisor: Decimal, field_name: str) -> Decimal | None:
    if raw_int == 0:
        return None
    if raw_int < 0:
        raise ProviderDataNormalizationError(
            f"Angel One WebSocket '{field_name}' cannot be negative ({raw_int})."
        )
    return Decimal(raw_int) / divisor


def _parse_best_5_top_quotes(
    depth_bytes: bytes,
    divisor: Decimal,
) -> tuple[Decimal | None, Decimal | None, Decimal | None, Decimal | None]:
    if len(depth_bytes) != 200:
        raise ProviderDataNormalizationError(
            f"Angel One SnapQuote depth block must be 200 bytes, got {len(depth_bytes)}."
        )
    best_bid: Decimal | None = None
    best_bid_qty: Decimal | None = None
    best_ask: Decimal | None = None
    best_ask_qty: Decimal | None = None

    for idx in range(10):
        offset = idx * 20
        flag, qty_int, price_int, _orders = _DEPTH_ENTRY_STRUCT.unpack_from(depth_bytes, offset)
        if price_int < 0:
            raise ProviderDataNormalizationError(
                f"Angel One depth[{idx}] contains negative price ({price_int})."
            )
        if price_int == 0:
            if qty_int > 0:
                raise ProviderDataNormalizationError(
                    f"Angel One depth[{idx}] has zero price with positive quantity ({qty_int})."
                )
            continue
        scaled_price = Decimal(price_int) / divisor
        scaled_qty = Decimal(qty_int) if qty_int > 0 else None
        if flag == 0 and best_bid is None:
            best_bid = scaled_price
            best_bid_qty = scaled_qty
        elif flag == 1 and best_ask is None:
            best_ask = scaled_price
            best_ask_qty = scaled_qty
        elif flag not in (0, 1):
            raise ProviderDataNormalizationError(
                f"Angel One depth[{idx}] has invalid buy/sell flag {flag}."
            )
    return best_bid, best_bid_qty, best_ask, best_ask_qty


class AngelOneWebSocketStreamAdapter:
    """Angel One SmartAPI WebSocket v2 (`smart-stream`) adapter."""

    def __init__(
        self,
        *,
        registry: InstrumentRegistry,
        session_provider: AngelOneSessionProvider,
        client_code: SecretStr | str,
        provider_id: str = "angelone",
        ws_url: str = ANGELONE_WS_URL,
        default_currency: str | None = None,
        include_bearer_prefix: bool = True,
    ) -> None:
        if not isinstance(registry, InstrumentRegistry):
            raise DomainValidationError("registry must be an InstrumentRegistry instance.")
        if not isinstance(session_provider, AngelOneSessionProvider):
            raise DomainValidationError(
                "session_provider must be an AngelOneSessionProvider instance."
            )
        coerced_client = _coerce_secret_token(client_code, "client_code")
        if coerced_client is None:
            raise DomainValidationError("client_code is required for SmartAPI WebSocket v2.")
        if not isinstance(include_bearer_prefix, bool):
            raise DomainValidationError("include_bearer_prefix must be a bool.")

        self._registry = registry
        self._session_provider = session_provider
        self._client_code: SecretStr = coerced_client
        self._provider_id = validate_non_blank_text(provider_id, "provider_id")
        self._ws_url = _validate_wss_url(ws_url, "ws_url")
        self._default_currency = (
            validate_currency_code(default_currency, "default_currency")
            if default_currency is not None
            else None
        )
        self._include_bearer_prefix = include_bearer_prefix

        self._capabilities = StreamCapabilities(
            provider_id=self._provider_id,
            display_name="Angel One SmartAPI WebSocket 2.0",
            supported_modes=tuple(_MODE_TO_WIRE_INT.keys()),
            supports_heartbeats=True,
            supports_option_greeks=False,
            supports_depth=True,
            max_subscriptions_per_connection=ANGELONE_WS_MAX_SUBSCRIPTIONS,
            max_concurrent_connections=ANGELONE_WS_MAX_CONCURRENT_CONNECTIONS,
            lossless_delivery=False,
            single_mode_per_instrument=False,  # `(mode, token)` counts distinctly up to 1000
        )

    @property
    def provider_id(self) -> str:
        """Return unique identifier for this streaming provider."""
        return self._provider_id

    @property
    def capabilities(self) -> StreamCapabilities:
        """Return Angel One SmartAPI WebSocket v2 capability declaration."""
        return self._capabilities

    @property
    def session_provider(self) -> AngelOneSessionProvider:
        """Return associated SmartAPI session provider."""
        return self._session_provider

    def prepare_handshake(self) -> StreamHandshake:
        """Build `wss://smartapisocket.angelone.in/smart-stream` URL and auth headers."""
        headers = self._session_provider.get_websocket_auth_headers(
            client_code=self._client_code,
            include_bearer_prefix=self._include_bearer_prefix,
        )
        return StreamHandshake(url=self._ws_url, headers=headers)

    def _build_control_frames(
        self,
        specs: Sequence[StreamSubscriptionSpec],
        *,
        action: int,
    ) -> tuple[str, ...]:
        grouped: dict[int, dict[int, list[str]]] = {}
        for spec in specs:
            wire_mode = _MODE_TO_WIRE_INT.get(spec.mode)
            if wire_mode is None:
                raise UnsupportedInstrumentError(
                    f"Angel One WebSocket v2 does not support stream mode '{spec.mode.value}'."
                )
            exch_type = _EXCHANGE_SEGMENT_TO_WS_TYPE.get(spec.segment.upper())
            if exch_type is None:
                raise UnsupportedInstrumentError(
                    f"Unsupported Angel One WebSocket segment '{spec.segment}'."
                )
            if spec.exchange_token is None:
                raise ProviderDataNormalizationError(
                    f"Instrument '{spec.instrument_key}' lacks required 'exchange_token'."
                )
            grouped.setdefault(wire_mode, {}).setdefault(exch_type, []).append(spec.exchange_token)

        frames: list[str] = []
        for wire_mode, by_exchange in grouped.items():
            token_list = [
                {"exchangeType": ex_type, "tokens": tokens}
                for ex_type, tokens in by_exchange.items()
            ]
            payload = {
                "correlationID": uuid.uuid4().hex[:10],
                "action": action,
                "params": {"mode": wire_mode, "tokenList": token_list},
            }
            frames.append(json.dumps(payload, separators=(",", ":")))
        return tuple(frames)

    def build_subscribe_payloads(
        self,
        specs: Sequence[StreamSubscriptionSpec],
        *,
        is_mode_change: bool = False,
    ) -> Sequence[bytes | str]:
        """Encode SmartAPI WebSocket v2 subscribe (`action=1`) JSON control frame(s)."""
        _ = is_mode_change
        return self._build_control_frames(specs, action=1)

    def build_unsubscribe_payloads(
        self,
        specs: Sequence[StreamSubscriptionSpec],
    ) -> Sequence[bytes | str]:
        """Encode SmartAPI WebSocket v2 unsubscribe (`action=0`) JSON control frame(s)."""
        return self._build_control_frames(specs, action=0)

    def build_heartbeat_payload(self) -> bytes | str | None:
        """Return official SmartAPI WebSocket v2 application-level heartbeat payload `'ping'`."""
        return "ping"

    def handle_text_message(
        self,
        raw_text: str,
        *,
        registry: InstrumentRegistry,
        active_specs: Mapping[tuple[str, StreamSubscriptionMode], StreamSubscriptionSpec],
        received_at: datetime,
    ) -> StreamAdapterFrameResult:
        """Handle `'pong'` heartbeat ack or JSON error responses."""
        _ = (registry, active_specs, received_at)
        cleaned = raw_text.strip()
        if not cleaned:
            raise ProviderDataNormalizationError("Angel One WebSocket received empty text frame.")
        if cleaned.lower() == "pong":
            return StreamAdapterFrameResult(is_heartbeat_pong=True)
        try:
            payload: object = json.loads(cleaned)
        except ValueError as exc:
            raise ProviderDataNormalizationError(
                f"Angel One WebSocket text frame is neither 'pong' nor JSON: {exc}"
            ) from None

        if isinstance(payload, Mapping):
            raw_code = (
                str(payload.get("errorCode") or payload.get("errorcode") or "").strip().upper()
            )
            if raw_code in _SMARTAPI_AUTH_ERROR_CODES:
                return StreamAdapterFrameResult(
                    error_message=redact_sensitive_text(
                        f"Angel One WebSocket rejected session [{raw_code}]."
                    ),
                    auth_failed=True,
                )
            if payload.get("status") is False or raw_code:
                return StreamAdapterFrameResult(
                    error_message=redact_sensitive_text(
                        f"Angel One WebSocket error frame [{raw_code or 'UNKNOWN'}]."
                    ),
                    auth_failed=False,
                )
        return StreamAdapterFrameResult()

    def decode_binary_message(
        self,
        raw_bytes: bytes,
        *,
        registry: InstrumentRegistry,
        active_specs: Mapping[tuple[str, StreamSubscriptionMode], StreamSubscriptionSpec],
        received_at: datetime,
    ) -> tuple[StreamTickEvent, ...]:
        """Decode SmartAPI WebSocket v2 little-endian binary tick packet cleanly."""
        if len(raw_bytes) < 51:
            raise ProviderDataNormalizationError(
                f"Angel One binary packet too short ({len(raw_bytes)} bytes; expected >= 51)."
            )

        wire_mode = raw_bytes[0]
        mode = _WIRE_INT_TO_MODE.get(wire_mode)
        if mode is None:
            raise ProviderDataNormalizationError(
                f"Unsupported Angel One WebSocket binary subscription_mode={wire_mode}."
            )
        exch_type = raw_bytes[1]
        segment = _WS_TYPE_TO_EXCHANGE_SEGMENT.get(exch_type)
        if segment is None:
            raise ProviderDataNormalizationError(
                f"Unsupported Angel One WebSocket binary exchange_type={exch_type}."
            )

        raw_tok_slice = raw_bytes[2:27].split(b"\x00", 1)[0]
        try:
            token = raw_tok_slice.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise ProviderDataNormalizationError(
                f"Invalid UTF-8 token bytes in Angel One binary packet: {exc}"
            ) from None
        if not token:
            raise ProviderDataNormalizationError("Angel One binary packet contains blank token.")

        seq_num, exch_ts_ms, ltp_int = struct.unpack_from("<qqq", raw_bytes, 27)
        if seq_num < 0:
            raise ProviderDataNormalizationError(
                f"Angel One binary packet has negative sequence_number ({seq_num})."
            )
        quote_ts = _epoch_ms_to_utc(exch_ts_ms, "exchange_timestamp")
        divisor = _CURRENCY_DIVISOR if exch_type == 13 else _PAISE_DIVISOR
        last_price = _scale_ws_price(ltp_int, divisor, "last_traded_price")

        ltq = atp = vol = open_p = high_p = low_p = prev_close = oi = None
        bid = bid_qty = ask = ask_qty = None

        if wire_mode >= 2:
            if len(raw_bytes) < 123:
                raise ProviderDataNormalizationError(
                    f"Angel One QUOTE packet too short ({len(raw_bytes)} bytes; expected >= 123)."
                )
            (
                ltq_int,
                atp_int,
                vol_int,
                tbq_dbl,
                tsq_dbl,
                open_int,
                high_int,
                low_int,
                close_int,
            ) = struct.unpack_from("<qqqddqqqq", raw_bytes, 51)
            if not (math.isfinite(tbq_dbl) and math.isfinite(tsq_dbl)):
                raise ProviderDataNormalizationError(
                    "Angel One QUOTE packet contains non-finite buy/sell quantity double."
                )
            ltq = (
                normalize_optional_decimal(ltq_int, "last_traded_quantity") if ltq_int > 0 else None
            )
            atp = _scale_ws_price(atp_int, divisor, "average_traded_price")
            vol = normalize_optional_decimal(vol_int, "volume_trade_for_the_day")
            open_p = _scale_ws_price(open_int, divisor, "open_price_of_the_day")
            high_p = _scale_ws_price(high_int, divisor, "high_price_of_the_day")
            low_p = _scale_ws_price(low_int, divisor, "low_price_of_the_day")
            prev_close = _scale_ws_price(close_int, divisor, "closed_price")

        if wire_mode >= 3:
            if len(raw_bytes) < 347:
                raise ProviderDataNormalizationError(
                    f"Angel One SNAP_QUOTE packet too short ({len(raw_bytes)}B; expected >= 347)."
                )
            _ltt_sec, oi_int = struct.unpack_from("<qq", raw_bytes, 123)
            if oi_int < 0:
                raise ProviderDataNormalizationError(
                    f"Angel One SNAP_QUOTE contains negative open_interest ({oi_int})."
                )
            oi = Decimal(oi_int) if oi_int > 0 else Decimal("0")
            bid, bid_qty, ask, ask_qty = _parse_best_5_top_quotes(raw_bytes[147:347], divisor)

        inst_key = f"{segment}|{token}"
        currency: str | None = None
        asset_id = inst_key
        symbol = token
        for (spec_key, _m), spec in active_specs.items():
            if spec_key == inst_key:
                asset_id = spec.asset_id
                symbol = spec.symbol
                currency = spec.currency or self._default_currency
                break
        if currency is None:
            rec = registry.get_by_instrument_key(inst_key)
            asset_id = rec.instrument_key
            symbol = rec.trading_symbol
            currency = rec.currency or self._default_currency
        if currency is None:
            raise ProviderDataNormalizationError(
                f"Currency is unavailable for Angel One stream instrument '{inst_key}'."
            )
        if bid is None and ask is None and last_price is None:
            raise ProviderDataNormalizationError(
                f"Angel One binary tick for '{inst_key}' lacks valid bid, ask, and ltp."
            )

        try:
            market_quote = _build_domain_model(
                MarketQuote,
                instrument_id=asset_id,
                bid=bid,
                ask=ask,
                last_price=last_price,
                bid_size=bid_qty,
                ask_size=ask_qty,
                quote_timestamp=quote_ts,
                source=self._provider_id,
                currency=currency,
                quality_status=DataQualityStatus.VALID,
            )
            tick = StreamTickEvent(
                provider_id=self._provider_id,
                instrument_key=inst_key,
                asset_id=asset_id,
                symbol=symbol,
                mode=mode,
                quote=market_quote,
                received_at=received_at,
                open_interest=oi,
                volume=vol,
                average_traded_price=atp,
                previous_close=prev_close,
                open_price=open_p,
                high_price=high_p,
                low_price=low_p,
                last_traded_quantity=ltq,
                sequence_number=seq_num,
                latency_class=DataLatencyClass.REAL_TIME,
                session_status=TradingSessionStatus.UNKNOWN,
            )
        except (ValidationError, DomainValidationError, MarketDataError) as exc:
            raise ProviderDataNormalizationError(
                f"Failed to normalize Angel One WS tick for '{inst_key}': {exc}"
            ) from exc

        return (tick,)

    def on_auth_failure(self) -> None:
        """Invalidate held SmartAPI JWT on WebSocket auth failure."""
        self._session_provider.invalidate_token()

    def __repr__(self) -> str:
        return (
            f"AngelOneWebSocketStreamAdapter(provider_id={self._provider_id!r}, "
            f"ws_url={self._ws_url!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

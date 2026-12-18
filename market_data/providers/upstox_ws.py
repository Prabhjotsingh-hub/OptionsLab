"""Upstox Market Data Feed V3 WebSocket adapter and Protobuf binary wire codec.

Verified official Upstox WebSocket V3 specification (2026-12-18):
- Authorize endpoint: `GET /v3/feed/market-data-feed/authorize` returning `wss://...` redirect URI
- Control frames (UTF-8 JSON): `method` in `{"sub", "unsub", "change_mode"}`
- Supported modes: `ltpc`, `full`, `option_greeks`, `full_d30`
- Data frames: Binary Protobuf matching `com.upstox.marketdatafeederv3udapi.rpc.proto`
- Limits: 2 concurrent connections (Standard) / 5 (Plus); up to 5,000 keys in `ltpc` mode.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory  # type: ignore[import-untyped]
from google.protobuf.message import DecodeError  # type: ignore[import-untyped]
from pydantic import SecretStr, ValidationError

from config.logging_config import redact_sensitive_text
from core.enums import DataLatencyClass, DataQualityStatus, TradingSessionStatus
from core.exceptions import (
    DomainValidationError,
    MarketDataError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
)
from core.models.market import MarketQuote
from core.validators import validate_currency_code, validate_non_blank_text
from market_data.instruments import InstrumentRegistry, UnsupportedInstrumentError
from market_data.normalization import _build_domain_model, normalize_optional_decimal
from market_data.policies import TimeoutPolicy
from market_data.providers.auth import AccessTokenProvider, BearerAccessTokenProvider
from market_data.providers.base_http import HttpMarketDataTransport
from market_data.providers.base_ws import _validate_wss_url
from market_data.providers.upstox import (
    UPSTOX_API_BASE_URL,
    _build_upstox_http_error_classifier,
    _classify_upstox_error_payload,
)
from market_data.streaming import (
    StreamAdapterFrameResult,
    StreamCapabilities,
    StreamHandshake,
    StreamSubscriptionMode,
    StreamSubscriptionSpec,
    StreamTickEvent,
)

UPSTOX_WS_AUTHORIZE_ENDPOINT = "/v3/feed/market-data-feed/authorize"
UPSTOX_WS_MAX_SUBSCRIPTIONS = 5000
UPSTOX_WS_STANDARD_MAX_CONNECTIONS = 2

_UNIX_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MIN_VALID_EPOCH_MS = 315_532_800_000
_MAX_VALID_EPOCH_MS = 4_102_444_800_000

_UPSTOX_MODE_WIRE_MAP: Mapping[StreamSubscriptionMode, str] = {
    StreamSubscriptionMode.LTP: "ltpc",
    StreamSubscriptionMode.FULL: "full",
    StreamSubscriptionMode.FULL_D30: "full_d30",
    StreamSubscriptionMode.OPTION_GREEKS: "option_greeks",
}

_WIRE_MODE_TO_STREAM: Mapping[int, StreamSubscriptionMode] = {
    0: StreamSubscriptionMode.LTP,
    1: StreamSubscriptionMode.FULL,
    2: StreamSubscriptionMode.OPTION_GREEKS,
    3: StreamSubscriptionMode.FULL_D30,
}


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


def _finite_double_to_decimal(
    value: float,
    field_name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = False,
) -> Decimal | None:
    if not math.isfinite(value):
        raise ProviderDataNormalizationError(
            f"Upstox WebSocket '{field_name}' must be finite, got {value!r}."
        )
    if value == 0.0 and not allow_zero:
        return None
    dec = Decimal(str(value))
    if dec < Decimal("0") and not allow_negative:
        raise ProviderDataNormalizationError(
            f"Upstox WebSocket '{field_name}' cannot be negative ({dec})."
        )
    return dec


def _epoch_ms_to_utc(epoch_ms: int, field_name: str) -> datetime:
    if epoch_ms < _MIN_VALID_EPOCH_MS or epoch_ms > _MAX_VALID_EPOCH_MS:
        raise ProviderDataNormalizationError(
            f"Upstox WebSocket '{field_name}' epoch ms out of range: {epoch_ms}."
        )
    sec, rem_ms = divmod(epoch_ms, 1000)
    return _UNIX_EPOCH_UTC + timedelta(seconds=sec, milliseconds=rem_ms)


def _build_upstox_v3_proto_classes() -> dict[str, type[Any]]:
    """Construct programmatic Protobuf V3 runtime classes matching `MarketDataFeedV3.proto`."""
    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name = "optionslab/upstox_market_data_feed_v3.proto"
    fdp.package = "com.upstox.marketdatafeederv3udapi.rpc.proto"
    fdp.syntax = "proto3"

    def _add_field(
        msg: descriptor_pb2.DescriptorProto,
        name: str,
        number: int,
        field_type: int,
        label: int = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
        type_name: str | None = None,
    ) -> None:
        fld = msg.field.add()
        fld.name = name
        fld.number = number
        fld.type = field_type
        fld.label = label
        if type_name is not None:
            fld.type_name = type_name

    tp_double = descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE
    tp_int64 = descriptor_pb2.FieldDescriptorProto.TYPE_INT64
    tp_string = descriptor_pb2.FieldDescriptorProto.TYPE_STRING
    tp_msg = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
    tp_enum = descriptor_pb2.FieldDescriptorProto.TYPE_ENUM
    lbl_rep = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED

    # Enums
    enum_type = fdp.enum_type.add()
    enum_type.name = "Type"
    for idx, name in enumerate(("initial_feed", "live_feed", "market_info")):
        val = enum_type.value.add()
        val.name = name
        val.number = idx

    enum_mode = fdp.enum_type.add()
    enum_mode.name = "RequestMode"
    for idx, name in enumerate(("ltpc", "full_d5", "option_greeks", "full_d30")):
        val = enum_mode.value.add()
        val.name = name
        val.number = idx

    # LTPC
    m_ltpc = fdp.message_type.add()
    m_ltpc.name = "LTPC"
    _add_field(m_ltpc, "ltp", 1, tp_double)
    _add_field(m_ltpc, "ltt", 2, tp_int64)
    _add_field(m_ltpc, "ltq", 3, tp_int64)
    _add_field(m_ltpc, "cp", 4, tp_double)

    # Quote (depth entry)
    m_quote = fdp.message_type.add()
    m_quote.name = "Quote"
    _add_field(m_quote, "bidQ", 1, tp_int64)
    _add_field(m_quote, "bidP", 2, tp_double)
    _add_field(m_quote, "askQ", 3, tp_int64)
    _add_field(m_quote, "askP", 4, tp_double)

    # MarketLevel
    m_level = fdp.message_type.add()
    m_level.name = "MarketLevel"
    _add_field(m_level, "bidAskQuote", 1, tp_msg, label=lbl_rep, type_name="Quote")

    # OHLC & MarketOHLC
    m_ohlc = fdp.message_type.add()
    m_ohlc.name = "OHLC"
    _add_field(m_ohlc, "interval", 1, tp_string)
    _add_field(m_ohlc, "open", 2, tp_double)
    _add_field(m_ohlc, "high", 3, tp_double)
    _add_field(m_ohlc, "low", 4, tp_double)
    _add_field(m_ohlc, "close", 5, tp_double)
    _add_field(m_ohlc, "vol", 6, tp_int64)
    _add_field(m_ohlc, "ts", 7, tp_int64)

    m_moh = fdp.message_type.add()
    m_moh.name = "MarketOHLC"
    _add_field(m_moh, "ohlc", 1, tp_msg, label=lbl_rep, type_name="OHLC")

    # OptionGreeks
    m_greeks = fdp.message_type.add()
    m_greeks.name = "OptionGreeks"
    _add_field(m_greeks, "delta", 1, tp_double)
    _add_field(m_greeks, "theta", 2, tp_double)
    _add_field(m_greeks, "gamma", 3, tp_double)
    _add_field(m_greeks, "vega", 4, tp_double)
    _add_field(m_greeks, "rho", 5, tp_double)

    # MarketFullFeed
    m_mff = fdp.message_type.add()
    m_mff.name = "MarketFullFeed"
    _add_field(m_mff, "ltpc", 1, tp_msg, type_name="LTPC")
    _add_field(m_mff, "marketLevel", 2, tp_msg, type_name="MarketLevel")
    _add_field(m_mff, "optionGreeks", 3, tp_msg, type_name="OptionGreeks")
    _add_field(m_mff, "marketOHLC", 4, tp_msg, type_name="MarketOHLC")
    _add_field(m_mff, "atp", 5, tp_double)
    _add_field(m_mff, "vtt", 6, tp_int64)
    _add_field(m_mff, "oi", 7, tp_double)
    _add_field(m_mff, "iv", 8, tp_double)
    _add_field(m_mff, "tbq", 9, tp_double)
    _add_field(m_mff, "tsq", 10, tp_double)

    # IndexFullFeed
    m_iff = fdp.message_type.add()
    m_iff.name = "IndexFullFeed"
    _add_field(m_iff, "ltpc", 1, tp_msg, type_name="LTPC")
    _add_field(m_iff, "marketOHLC", 2, tp_msg, type_name="MarketOHLC")

    # FullFeed
    m_ff = fdp.message_type.add()
    m_ff.name = "FullFeed"
    _add_field(m_ff, "marketFF", 1, tp_msg, type_name="MarketFullFeed")
    _add_field(m_ff, "indexFF", 2, tp_msg, type_name="IndexFullFeed")

    # FirstLevelWithGreeks
    m_flwg = fdp.message_type.add()
    m_flwg.name = "FirstLevelWithGreeks"
    _add_field(m_flwg, "ltpc", 1, tp_msg, type_name="LTPC")
    _add_field(m_flwg, "firstDepth", 2, tp_msg, type_name="Quote")
    _add_field(m_flwg, "optionGreeks", 3, tp_msg, type_name="OptionGreeks")
    _add_field(m_flwg, "vtt", 4, tp_int64)
    _add_field(m_flwg, "oi", 5, tp_double)
    _add_field(m_flwg, "iv", 6, tp_double)

    # Feed
    m_feed = fdp.message_type.add()
    m_feed.name = "Feed"
    _add_field(m_feed, "ltpc", 1, tp_msg, type_name="LTPC")
    _add_field(m_feed, "fullFeed", 2, tp_msg, type_name="FullFeed")
    _add_field(m_feed, "firstLevelWithGreeks", 3, tp_msg, type_name="FirstLevelWithGreeks")
    _add_field(m_feed, "requestMode", 4, tp_enum, type_name="RequestMode")

    # FeedResponse with map<string, Feed> feeds = 2
    m_resp = fdp.message_type.add()
    m_resp.name = "FeedResponse"
    _add_field(m_resp, "type", 1, tp_enum, type_name="Type")
    map_entry = m_resp.nested_type.add()
    map_entry.name = "FeedsEntry"
    map_entry.options.map_entry = True
    _add_field(map_entry, "key", 1, tp_string)
    _add_field(map_entry, "value", 2, tp_msg, type_name="Feed")
    _add_field(m_resp, "feeds", 2, tp_msg, label=lbl_rep, type_name="FeedsEntry")
    _add_field(m_resp, "currentTs", 3, tp_int64)

    pool = descriptor_pool.DescriptorPool()
    file_desc = pool.Add(fdp)
    out: dict[str, type[Any]] = {}
    for msg_name in (
        "LTPC",
        "Quote",
        "MarketLevel",
        "OHLC",
        "MarketOHLC",
        "OptionGreeks",
        "MarketFullFeed",
        "IndexFullFeed",
        "FullFeed",
        "FirstLevelWithGreeks",
        "Feed",
        "FeedResponse",
    ):
        desc = file_desc.message_types_by_name[msg_name]
        out[msg_name] = message_factory.GetMessageClass(desc)
    return out


_UPSTOX_V3_PROTO_CLASSES = _build_upstox_v3_proto_classes()
UpstoxFeedResponseProto: type[Any] = _UPSTOX_V3_PROTO_CLASSES["FeedResponse"]


def _extract_quote_level(
    quote_msg: Any,
) -> tuple[Decimal | None, Decimal | None, Decimal | None, Decimal | None]:
    bid = _finite_double_to_decimal(quote_msg.bidP, "bidP", allow_zero=False)
    ask = _finite_double_to_decimal(quote_msg.askP, "askP", allow_zero=False)
    bid_q_raw = Decimal(quote_msg.bidQ) if quote_msg.bidQ > 0 else None
    ask_q_raw = Decimal(quote_msg.askQ) if quote_msg.askQ > 0 else None
    if quote_msg.bidP == 0.0 and quote_msg.bidQ > 0:
        raise ProviderDataNormalizationError(
            "Upstox WebSocket depth has zero bidP with positive bidQ."
        )
    if quote_msg.askP == 0.0 and quote_msg.askQ > 0:
        raise ProviderDataNormalizationError(
            "Upstox WebSocket depth has zero askP with positive askQ."
        )
    if bid is None:
        bid_q_raw = None
    if ask is None:
        ask_q_raw = None
    return bid, bid_q_raw, ask, ask_q_raw


def _extract_daily_ohlc(
    market_ohlc_msg: Any,
) -> tuple[Decimal | None, Decimal | None, Decimal | None]:
    for bar in market_ohlc_msg.ohlc:
        if bar.interval in ("1d", "I1", ""):
            open_p = _finite_double_to_decimal(bar.open, "ohlc.open", allow_zero=False)
            high_p = _finite_double_to_decimal(bar.high, "ohlc.high", allow_zero=False)
            low_p = _finite_double_to_decimal(bar.low, "ohlc.low", allow_zero=False)
            return open_p, high_p, low_p
    return None, None, None


class UpstoxWebSocketStreamAdapter:
    """Upstox Market Data Feed V3 streaming adapter using HTTP auth + Protobuf V3 binary frames."""

    def __init__(
        self,
        *,
        registry: InstrumentRegistry,
        provider_id: str = "upstox",
        token_provider: AccessTokenProvider | None = None,
        access_token: SecretStr | str | None = None,
        transport: HttpMarketDataTransport | None = None,
        http_backend: Any | None = None,
        base_url: str = UPSTOX_API_BASE_URL,
        default_timeout_policy: TimeoutPolicy | None = None,
        default_currency: str | None = None,
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if not isinstance(registry, InstrumentRegistry):
            raise DomainValidationError("registry must be an InstrumentRegistry instance.")
        if token_provider is not None and access_token is not None:
            raise DomainValidationError(
                "Specify either 'token_provider' or 'access_token', not both."
            )
        if not callable(utc_now_fn):
            raise DomainValidationError("utc_now_fn must be callable.")

        self._registry = registry
        self._provider_id = validate_non_blank_text(provider_id, "provider_id")
        self._utc_now_fn = utc_now_fn
        self._default_currency = (
            validate_currency_code(default_currency, "default_currency")
            if default_currency is not None
            else None
        )

        if token_provider is not None:
            if not isinstance(token_provider, AccessTokenProvider):
                raise DomainValidationError("token_provider must implement AccessTokenProvider.")
            self._token_provider: AccessTokenProvider = token_provider
        else:
            self._token_provider = BearerAccessTokenProvider(access_token)

        if transport is not None:
            if not isinstance(transport, HttpMarketDataTransport):
                raise DomainValidationError(
                    "transport must be an HttpMarketDataTransport instance or None."
                )
            if (
                http_backend is not None
                or base_url != UPSTOX_API_BASE_URL
                or default_timeout_policy is not None
            ):
                raise DomainValidationError(
                    "Provide either 'transport' or direct HTTP configuration, not both."
                )
            self._transport = transport
        else:
            self._transport = HttpMarketDataTransport(
                provider_id=self._provider_id,
                base_url=base_url,
                token_provider=self._token_provider,
                default_timeout_policy=default_timeout_policy,
                transport=http_backend,
                utc_now_fn=utc_now_fn,
                error_classifier=_build_upstox_http_error_classifier(
                    self._provider_id,
                    utc_now_fn,
                    on_invalidate_token=self._token_provider.invalidate_token,
                ),
            )

        self._capabilities = StreamCapabilities(
            provider_id=self._provider_id,
            display_name="Upstox Market Data Feed V3 (WebSocket)",
            supported_modes=tuple(_UPSTOX_MODE_WIRE_MAP.keys()),
            supports_heartbeats=False,  # Uses RFC 6455 protocol ping/pong cleanly
            supports_option_greeks=True,
            supports_depth=True,
            max_subscriptions_per_connection=UPSTOX_WS_MAX_SUBSCRIPTIONS,
            max_concurrent_connections=UPSTOX_WS_STANDARD_MAX_CONNECTIONS,
            lossless_delivery=False,
            single_mode_per_instrument=True,
        )

    @property
    def provider_id(self) -> str:
        """Return unique identifier for this streaming provider."""
        return self._provider_id

    @property
    def capabilities(self) -> StreamCapabilities:
        """Return Upstox V3 WebSocket streaming capabilities."""
        return self._capabilities

    @property
    def token_provider(self) -> AccessTokenProvider:
        """Return underlying Bearer AccessTokenProvider."""
        return self._token_provider

    def prepare_handshake(self) -> StreamHandshake:
        """Authorize a single-use Upstox V3 WebSocket `wss://` endpoint via REST."""
        payload = self._transport.request_json("GET", UPSTOX_WS_AUTHORIZE_ENDPOINT)
        if not isinstance(payload, Mapping):
            raise ProviderDataNormalizationError(
                "Upstox WS authorize response must be a JSON object mapping."
            )
        if str(payload.get("status", "")).strip().lower() != "success":
            classified = _classify_upstox_error_payload(
                provider_id=self._provider_id,
                status_code=None,
                payload=payload,
                utc_now_fn=self._utc_now_fn,
            )
            if classified is not None:
                err, should_invalidate = classified
                if should_invalidate:
                    self._token_provider.invalidate_token()
                raise err
            raise ProviderDataNormalizationError(
                "Upstox WS authorize response returned non-success status."
            )
        data = payload.get("data")
        if not isinstance(data, Mapping):
            raise ProviderDataNormalizationError(
                "Upstox WS authorize response is missing 'data' mapping."
            )
        raw_uri = data.get("authorizedRedirectUri") or data.get("authorized_redirect_uri")
        ws_url = _validate_wss_url(raw_uri, "authorizedRedirectUri")
        return StreamHandshake(url=ws_url, headers={})

    def _wire_mode(self, mode: StreamSubscriptionMode) -> str:
        wire = _UPSTOX_MODE_WIRE_MAP.get(mode)
        if wire is None:
            raise UnsupportedInstrumentError(
                f"Upstox V3 WebSocket does not support mode '{mode.value}'."
            )
        return wire

    def _build_mode_grouped_payloads(
        self,
        specs: Sequence[StreamSubscriptionSpec],
        *,
        method: str,
    ) -> tuple[bytes, ...]:
        grouped: dict[StreamSubscriptionMode, list[str]] = {}
        for spec in specs:
            grouped.setdefault(spec.mode, []).append(spec.instrument_key)
        frames: list[bytes] = []
        for mode, keys in grouped.items():
            msg: dict[str, Any] = {
                "guid": uuid.uuid4().hex[:20],
                "method": method,
                "data": {"instrumentKeys": keys},
            }
            if method in ("sub", "change_mode"):
                msg["data"]["mode"] = self._wire_mode(mode)
            frames.append(json.dumps(msg, separators=(",", ":")).encode("utf-8"))
        return tuple(frames)

    def build_subscribe_payloads(
        self,
        specs: Sequence[StreamSubscriptionSpec],
        *,
        is_mode_change: bool = False,
    ) -> Sequence[bytes | str]:
        """Encode Upstox V3 binary-JSON UTF-8 subscription/change_mode control frame(s)."""
        method = "change_mode" if is_mode_change else "sub"
        return self._build_mode_grouped_payloads(specs, method=method)

    def build_unsubscribe_payloads(
        self,
        specs: Sequence[StreamSubscriptionSpec],
    ) -> Sequence[bytes | str]:
        """Encode Upstox V3 UTF-8 `unsub` JSON frame."""
        if not specs:
            return ()
        msg = {
            "guid": uuid.uuid4().hex[:20],
            "method": "unsub",
            "data": {"instrumentKeys": [s.instrument_key for s in specs]},
        }
        return (json.dumps(msg, separators=(",", ":")).encode("utf-8"),)

    def build_heartbeat_payload(self) -> bytes | str | None:
        """Upstox V3 relies on WebSocket protocol ping/pong rather than app text pings."""
        return None

    def handle_text_message(
        self,
        raw_text: str,
        *,
        registry: InstrumentRegistry,
        active_specs: Mapping[tuple[str, StreamSubscriptionMode], StreamSubscriptionSpec],
        received_at: datetime,
    ) -> StreamAdapterFrameResult:
        """Handle occasional JSON status/error messages cleanly."""
        _ = (registry, active_specs, received_at)
        cleaned = raw_text.strip()
        if not cleaned:
            raise ProviderDataNormalizationError("Upstox WebSocket received empty text frame.")
        try:
            payload: object = json.loads(cleaned)
        except ValueError as exc:
            raise ProviderDataNormalizationError(
                f"Upstox WebSocket text frame is not valid JSON: {exc}"
            ) from None
        if isinstance(payload, Mapping) and str(payload.get("status", "")).lower() == "error":
            classified = _classify_upstox_error_payload(
                provider_id=self._provider_id,
                status_code=None,
                payload=payload,
                utc_now_fn=self._utc_now_fn,
            )
            if classified is not None:
                err, is_auth = classified
                return StreamAdapterFrameResult(
                    error_message=str(err),
                    auth_failed=is_auth or isinstance(err, ProviderAuthenticationError),
                )
            return StreamAdapterFrameResult(
                error_message=redact_sensitive_text("Upstox WebSocket reported stream error.")
            )
        return StreamAdapterFrameResult()

    def _resolve_currency_for_key(
        self,
        inst_key: str,
        registry: InstrumentRegistry,
        active_specs: Mapping[tuple[str, StreamSubscriptionMode], StreamSubscriptionSpec],
    ) -> tuple[str, str, str]:
        for (spec_key, _mode), spec in active_specs.items():
            if spec_key == inst_key:
                curr = spec.currency or self._default_currency
                if curr is None:
                    raise ProviderDataNormalizationError(f"Currency unavailable for '{inst_key}'.")
                return spec.asset_id, spec.symbol, curr
        rec = registry.get_by_instrument_key(inst_key)
        curr = rec.currency or self._default_currency
        if curr is None:
            raise ProviderDataNormalizationError(f"Currency unavailable for '{inst_key}'.")
        return rec.instrument_key, rec.trading_symbol, curr

    def decode_binary_message(
        self,
        raw_bytes: bytes,
        *,
        registry: InstrumentRegistry,
        active_specs: Mapping[tuple[str, StreamSubscriptionMode], StreamSubscriptionSpec],
        received_at: datetime,
    ) -> tuple[StreamTickEvent, ...]:
        """Decode Upstox Market Data Feed V3 binary Protobuf frame into `StreamTickEvent`s."""
        if not raw_bytes:
            raise ProviderDataNormalizationError("Upstox WebSocket received empty binary frame.")
        msg = UpstoxFeedResponseProto()
        try:
            msg.ParseFromString(raw_bytes)
        except DecodeError as exc:
            raise ProviderDataNormalizationError(
                f"Malformed Upstox V3 Protobuf frame: {exc}"
            ) from None

        if len(msg.feeds) == 0 and msg.type == 2:
            # Market info heartbeat/status frame without instrument ticks
            return ()
        if len(msg.feeds) == 0:
            raise ProviderDataNormalizationError(
                "Upstox V3 Protobuf FeedResponse contained zero feeds."
            )

        feed_ts = _epoch_ms_to_utc(int(msg.currentTs), "currentTs") if msg.currentTs > 0 else None
        ticks: list[StreamTickEvent] = []

        for inst_key, feed in msg.feeds.items():
            asset_id, symbol, currency = self._resolve_currency_for_key(
                inst_key, registry, active_specs
            )
            ltpc = None
            bid = bid_qty = ask = ask_qty = None
            vol = oi = atp = open_p = high_p = low_p = None
            iv = delta = gamma = theta = vega = rho = None

            if feed.HasField("ltpc"):
                ltpc = feed.ltpc
            elif feed.HasField("firstLevelWithGreeks"):
                flwg = feed.firstLevelWithGreeks
                ltpc = flwg.ltpc if flwg.HasField("ltpc") else None
                if flwg.HasField("firstDepth"):
                    bid, bid_qty, ask, ask_qty = _extract_quote_level(flwg.firstDepth)
                if flwg.HasField("optionGreeks"):
                    og = flwg.optionGreeks
                    delta = _finite_double_to_decimal(og.delta, "delta", allow_negative=True)
                    theta = _finite_double_to_decimal(og.theta, "theta", allow_negative=True)
                    gamma = _finite_double_to_decimal(og.gamma, "gamma")
                    vega = _finite_double_to_decimal(og.vega, "vega")
                    rho = _finite_double_to_decimal(og.rho, "rho", allow_negative=True)
                vol = normalize_optional_decimal(flwg.vtt, "vtt") if flwg.vtt > 0 else None
                oi = _finite_double_to_decimal(flwg.oi, "oi", allow_zero=False)
                iv = _finite_double_to_decimal(flwg.iv, "iv", allow_zero=False)
            elif feed.HasField("fullFeed"):
                ff = feed.fullFeed
                if ff.HasField("marketFF"):
                    mff = ff.marketFF
                    ltpc = mff.ltpc if mff.HasField("ltpc") else None
                    if mff.HasField("marketLevel") and mff.marketLevel.bidAskQuote:
                        bid, bid_qty, ask, ask_qty = _extract_quote_level(
                            mff.marketLevel.bidAskQuote[0]
                        )
                    if mff.HasField("optionGreeks"):
                        og = mff.optionGreeks
                        delta = _finite_double_to_decimal(og.delta, "delta", allow_negative=True)
                        theta = _finite_double_to_decimal(og.theta, "theta", allow_negative=True)
                        gamma = _finite_double_to_decimal(og.gamma, "gamma")
                        vega = _finite_double_to_decimal(og.vega, "vega")
                        rho = _finite_double_to_decimal(og.rho, "rho", allow_negative=True)
                    if mff.HasField("marketOHLC"):
                        open_p, high_p, low_p = _extract_daily_ohlc(mff.marketOHLC)
                    atp = _finite_double_to_decimal(mff.atp, "atp", allow_zero=False)
                    vol = normalize_optional_decimal(mff.vtt, "vtt") if mff.vtt > 0 else None
                    oi = _finite_double_to_decimal(mff.oi, "oi", allow_zero=False)
                    iv = _finite_double_to_decimal(mff.iv, "iv", allow_zero=False)
                elif ff.HasField("indexFF"):
                    iff = ff.indexFF
                    ltpc = iff.ltpc if iff.HasField("ltpc") else None
                    if iff.HasField("marketOHLC"):
                        open_p, high_p, low_p = _extract_daily_ohlc(iff.marketOHLC)
            else:
                raise ProviderDataNormalizationError(
                    f"Upstox V3 Feed for '{inst_key}' contained no recognized feed payload."
                )

            last_price = (
                _finite_double_to_decimal(ltpc.ltp, "ltp", allow_zero=False)
                if ltpc is not None
                else None
            )
            prev_close = (
                _finite_double_to_decimal(ltpc.cp, "cp", allow_zero=False)
                if ltpc is not None
                else None
            )
            ltq = (
                normalize_optional_decimal(ltpc.ltq, "ltq")
                if ltpc is not None and ltpc.ltq > 0
                else None
            )
            quote_ts = (
                _epoch_ms_to_utc(int(ltpc.ltt), "ltt")
                if ltpc is not None and ltpc.ltt > 0
                else feed_ts
            )
            if quote_ts is None:
                raise ProviderDataNormalizationError(
                    f"Upstox V3 Feed for '{inst_key}' lacks both ltt and currentTs."
                )
            if bid is None and ask is None and last_price is None:
                raise ProviderDataNormalizationError(
                    f"Upstox V3 Feed for '{inst_key}' lacks valid bid, ask, and ltp."
                )

            try:
                mode = _WIRE_MODE_TO_STREAM.get(int(feed.requestMode), StreamSubscriptionMode.FULL)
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
                ticks.append(
                    StreamTickEvent(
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
                        provider_implied_volatility=iv,
                        provider_delta=delta,
                        provider_gamma=gamma,
                        provider_theta=theta,
                        provider_vega=vega,
                        provider_rho=rho,
                        latency_class=DataLatencyClass.REAL_TIME,
                        session_status=TradingSessionStatus.UNKNOWN,
                    )
                )
            except (ValidationError, DomainValidationError, MarketDataError) as exc:
                raise ProviderDataNormalizationError(
                    f"Failed to normalize Upstox WS tick for '{inst_key}': {exc}"
                ) from exc

        return tuple(ticks)

    def on_auth_failure(self) -> None:
        """Invalidate held Upstox access token on WebSocket auth rejection."""
        self._token_provider.invalidate_token()

    def close(self) -> None:
        """Close underlying authorization HTTP transport cleanly."""
        self._transport.close()

"""Offline binary-packet & heartbeat tests for AngelOneWebSocketStreamAdapter (Stage 7.4.6)."""

from __future__ import annotations

import json
import struct
import threading
import time
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pytest
from pydantic import SecretStr

from core.exceptions import (
    DomainValidationError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
)
from market_data.instruments import InstrumentRegistry, UnsupportedInstrumentError
from market_data.providers import (
    ANGELONE_WS_URL,
    AngelOneSessionProvider,
    AngelOneWebSocketStreamAdapter,
    normalize_angelone_instruments,
)
from market_data.providers.base_ws import WebSocketDisconnectError
from market_data.streaming import (
    StreamConnectionState,
    StreamEventKind,
    StreamHeartbeatConfig,
    StreamReconnectPolicy,
    StreamSubscriptionMode,
    WebSocketMarketDataStreamer,
)

_NOW = datetime(2026, 3, 20, 10, 0, 0, tzinfo=UTC)
_API_KEY = "angel_ws_api_key_secret"
_JWT = "angel_ws_jwt_secret"
_FEED = "angel_ws_feed_secret"
_CLIENT_CODE = "ANGELCLIENT99"


def _build_angel_registry() -> InstrumentRegistry:
    rows = [
        {
            "token": "3045",
            "symbol": "SBIN-EQ",
            "name": "SBIN",
            "expiry": "",
            "strike": "-1.000000",
            "lotsize": "1",
            "instrumenttype": "",
            "exch_seg": "NSE",
            "tick_size": "5.000000",
        },
        {
            "token": "58784",
            "symbol": "NIFTY26MAR2624400CE",
            "name": "NIFTY",
            "expiry": "26MAR2026",
            "strike": "2440000.000000",
            "lotsize": "75",
            "instrumenttype": "OPTIDX",
            "exch_seg": "NFO",
            "tick_size": "5.000000",
        },
        {
            "token": "1234",
            "symbol": "USDINR26MAR26FUT",
            "name": "USDINR",
            "expiry": "26MAR2026",
            "strike": "-1.000000",
            "lotsize": "1",
            "instrumenttype": "FUTCUR",
            "exch_seg": "CDS",
            "tick_size": "25000.000000",
        },
    ]
    reg = InstrumentRegistry()
    reg.replace_all(
        normalize_angelone_instruments(
            rows,
            default_currency="INR",
            reference_date=date(2026, 3, 20),
        ).records
    )
    return reg


def _pack_header(
    mode: int, exch_type: int, token: str, seq: int, exch_ts_ms: int, ltp_scaled: int
) -> bytes:
    tok_bytes = token.encode("utf-8").ljust(25, b"\x00")[:25]
    return (
        struct.pack("<BB", mode, exch_type)
        + tok_bytes
        + struct.pack("<qqq", seq, exch_ts_ms, ltp_scaled)
    )


def _pack_quote_packet(
    exch_type: int, token: str, ltp_scaled: int, atp_scaled: int, close_scaled: int
) -> bytes:
    hdr = _pack_header(2, exch_type, token, 42, 1_773_999_000_000, ltp_scaled)
    body = struct.pack(
        "<qqqddqqqq",
        500,  # ltq
        atp_scaled,
        1_000_000,  # volume
        25000.0,  # total_buy_qty
        18000.0,  # total_sell_qty
        ltp_scaled - 100,  # open
        ltp_scaled + 200,  # high
        ltp_scaled - 200,  # low
        close_scaled,
    )
    return hdr + body


def _pack_snapquote_packet(
    exch_type: int,
    token: str,
    ltp_scaled: int,
    bid_scaled: int,
    ask_scaled: int,
    oi: int,
) -> bytes:
    base = _pack_quote_packet(exch_type, token, ltp_scaled, ltp_scaled, ltp_scaled - 50)
    header_part = struct.pack("<BB", 3, exch_type) + base[2:]
    extra_meta = struct.pack("<qqd", 1_773_999_000, oi, 0.0)  # 123..147 (24 bytes)
    depth_entries = bytearray()
    depth_entries.extend(struct.pack("<HqQH", 0, 500, bid_scaled, 3))
    depth_entries.extend(struct.pack("<HqQH", 1, 400, ask_scaled, 2))
    for _ in range(8):
        depth_entries.extend(struct.pack("<HqQH", 0, 0, 0, 0))
    return header_part + extra_meta + bytes(depth_entries)


class _ScriptedAngelSocket:
    def __init__(self, frames: list[object]) -> None:
        self._frames = list(frames)
        self.sent: list[bytes | str] = []
        self._closed = False
        self._close_code: int | None = None

    @property
    def close_code(self) -> int | None:
        return self._close_code

    def send(self, message: bytes | str) -> None:
        self.sent.append(message)

    def recv(self, timeout: float | None = None) -> bytes | str:
        _ = timeout
        if self._closed:
            raise TimeoutError("closed")
        if self._frames:
            nxt = self._frames.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            assert isinstance(nxt, (bytes, str))
            return nxt
        time.sleep(min(timeout or 0.01, 0.01))
        raise TimeoutError("idle")

    def close(self, code: int = 1000, reason: str = "") -> None:
        _ = reason
        self._closed = True
        self._close_code = code


class TestAngelOneWebSocketAdapterAndBinaryCodec:
    """Verify Angel One WS v2 auth headers, binary packets, CDS scaling, and heartbeats."""

    def test_handshake_binary_modes_cds_scaling_and_unsupported_greeks(self) -> None:
        reg = _build_angel_registry()
        session = AngelOneSessionProvider(api_key=_API_KEY, jwt_token=_JWT, feed_token=_FEED)
        adapter = AngelOneWebSocketStreamAdapter(
            registry=reg,
            session_provider=session,
            client_code=SecretStr(_CLIENT_CODE),
        )
        assert _API_KEY not in repr(adapter)
        assert _CLIENT_CODE not in repr(adapter)
        assert adapter.capabilities.supports_option_greeks is False

        hs = adapter.prepare_handshake()
        assert hs.url == ANGELONE_WS_URL
        assert hs.headers["x-api-key"] == _API_KEY
        assert hs.headers["x-client-code"] == _CLIENT_CODE
        assert hs.headers["x-feed-token"] == _FEED
        assert hs.headers["Authorization"] == f"Bearer {_JWT}"

        # Decode Mode 1 LTP (/100), Mode 2 CDS currency (/10^7), Mode 3 SnapQuote (best 5 + OI)
        ltp_pkt = _pack_header(1, 1, "3045", 10, 1_773_999_000_000, 78550)
        cds_pkt = _pack_quote_packet(13, "1234", 834_500_000, 834_250_000, 833_000_000)
        snap_pkt = _pack_snapquote_packet(2, "58784", 15235, 15225, 15245, 425_000)

        t_ltp = adapter.decode_binary_message(
            ltp_pkt, registry=reg, active_specs={}, received_at=_NOW
        )[0]
        assert t_ltp.provider_id == "angelone"
        assert t_ltp.quote.last_price == Decimal("785.5")
        assert t_ltp.sequence_number == 10

        t_cds = adapter.decode_binary_message(
            cds_pkt, registry=reg, active_specs={}, received_at=_NOW
        )[0]
        assert t_cds.quote.last_price == Decimal("83.45")
        assert t_cds.average_traded_price == Decimal("83.425")
        assert t_cds.previous_close == Decimal("83.3")

        t_snap = adapter.decode_binary_message(
            snap_pkt, registry=reg, active_specs={}, received_at=_NOW
        )[0]
        assert t_snap.mode == StreamSubscriptionMode.FULL
        assert t_snap.quote.last_price == Decimal("152.35")
        assert t_snap.quote.bid == Decimal("152.25")
        assert t_snap.quote.ask == Decimal("152.45")
        assert t_snap.quote.bid_size == Decimal("500")
        assert t_snap.quote.ask_size == Decimal("400")
        assert t_snap.open_interest == Decimal("425000")

        # Truncated binary packets and missing feedToken raise strict errors
        with pytest.raises(ProviderDataNormalizationError, match="too short"):
            adapter.decode_binary_message(
                b"\x01\x01short", registry=reg, active_specs={}, received_at=_NOW
            )
        with pytest.raises(ProviderDataNormalizationError, match="too short"):
            adapter.decode_binary_message(
                snap_pkt[:200], registry=reg, active_specs={}, received_at=_NOW
            )

        no_feed_session = AngelOneSessionProvider(api_key=_API_KEY, jwt_token=_JWT)
        adapter_no_feed = AngelOneWebSocketStreamAdapter(
            registry=reg,
            session_provider=no_feed_session,
            client_code=_CLIENT_CODE,
        )
        with pytest.raises(ProviderAuthenticationError, match="feedToken"):
            adapter_no_feed.prepare_handshake()

        # Unsupported modes raise explicitly
        streamer = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=lambda _u, **_kw: _ScriptedAngelSocket([]),
        )
        with pytest.raises(UnsupportedInstrumentError):
            streamer.subscribe("NFO|58784", mode=StreamSubscriptionMode.OPTION_GREEKS)
        with pytest.raises(UnsupportedInstrumentError):
            streamer.subscribe("NSE|3045", mode=StreamSubscriptionMode.FULL_D30)
        streamer.close()

    def test_heartbeat_ping_pong_timeout_reconnect_and_json_auth_rejection(self) -> None:
        reg = _build_angel_registry()
        session = AngelOneSessionProvider(api_key=_API_KEY, jwt_token=_JWT, feed_token=_FEED)
        adapter = AngelOneWebSocketStreamAdapter(
            registry=reg,
            session_provider=session,
            client_code=_CLIENT_CODE,
        )

        # Advancing clock causes Socket 1 to miss heartbeat -> reconnect Socket 2 + restore subs!
        clock_val = 0.0
        clock_lock = threading.Lock()

        def _fake_clock() -> float:
            with clock_lock:
                nonlocal clock_val
                clock_val += 0.03
                return clock_val

        ltp_pkt = _pack_header(1, 1, "3045", 1, 1_773_999_000_000, 78600)
        sock1 = _ScriptedAngelSocket(["pong"])  # answers 1 pong then triggers missed heartbeat
        sock2 = _ScriptedAngelSocket([ltp_pkt])
        sockets = [sock1, sock2]
        connect_urls: list[str] = []
        tick_ready = threading.Event()

        def _connect(url: str, **_kw: Any) -> _ScriptedAngelSocket:
            connect_urls.append(url)
            return sockets.pop(0)

        streamer = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=_connect,
            heartbeat_config=StreamHeartbeatConfig(
                interval_seconds=Decimal("0.04"),
                timeout_seconds=Decimal("0.10"),
            ),
            reconnect_policy=StreamReconnectPolicy(
                max_reconnect_attempts=2,
                initial_backoff_seconds=Decimal("0.01"),
                max_backoff_seconds=Decimal("0.05"),
            ),
            on_tick=lambda _t: tick_ready.set(),
            clock_fn=_fake_clock,
            utc_now_fn=lambda: _NOW,
        )
        streamer.subscribe("NSE|3045", mode=StreamSubscriptionMode.LTP)
        streamer.connect(timeout=5.0)
        assert tick_ready.wait(timeout=4.0)

        assert len(connect_urls) == 2
        assert "ping" in sock1.sent
        # Subscription was restored cleanly on sock2!
        sub_frames2 = [json.loads(m) for m in sock2.sent if isinstance(m, str) and m != "ping"]
        assert any(
            frame["action"] == 1 and frame["params"]["tokenList"][0]["tokens"] == ["3045"]
            for frame in sub_frames2
        )
        statuses = streamer.drain_status()
        assert any(s.event_kind == StreamEventKind.HEARTBEAT_TIMEOUT for s in statuses)
        assert any(s.event_kind == StreamEventKind.RECONNECTING for s in statuses)
        assert streamer.metrics().missed_heartbeats >= 1

        streamer.close()
        assert streamer.state == StreamConnectionState.CLOSED

        # AG8001 text error invalidates JWT and halts cleanly
        sock_err = _ScriptedAngelSocket([json.dumps({"status": False, "errorCode": "AG8001"})])
        streamer2 = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=lambda _u, **_kw: sock_err,
            reconnect_policy=StreamReconnectPolicy(max_reconnect_attempts=3),
            utc_now_fn=lambda: _NOW,
        )
        streamer2.connect(timeout=5.0)
        for _ in range(50):
            if streamer2.state == StreamConnectionState.FAILED:
                break
            threading.Event().wait(0.02)
        assert streamer2.state == StreamConnectionState.FAILED
        assert session.has_token is False
        streamer2.close()

        # Reconnect exhaustion also stops at max_reconnect_attempts cleanly without infinite loops
        session.replace_tokens(jwt_token=_JWT, feed_token=_FEED)
        conn_count = 0

        def _always_drop(_u: str, **_kw: Any) -> _ScriptedAngelSocket:
            nonlocal conn_count
            conn_count += 1
            return _ScriptedAngelSocket([WebSocketDisconnectError(code=1006)])

        streamer3 = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=_always_drop,
            reconnect_policy=StreamReconnectPolicy(
                max_reconnect_attempts=2,
                initial_backoff_seconds=Decimal("0.005"),
                max_backoff_seconds=Decimal("0.01"),
            ),
            utc_now_fn=lambda: _NOW,
        )
        streamer3.connect(timeout=5.0)
        for _ in range(100):
            if streamer3.state == StreamConnectionState.FAILED:
                break
            threading.Event().wait(0.02)
        assert streamer3.state == StreamConnectionState.FAILED
        assert conn_count == 3  # 1 initial + 2 bounded reconnect attempts
        assert streamer3.metrics().reconnect_attempts == 2
        streamer3.close()

        # Non-positive client_code rejected cleanly
        with pytest.raises(DomainValidationError):
            AngelOneWebSocketStreamAdapter(
                registry=reg, session_provider=session, client_code="   "
            )

"""Offline Protobuf & control-protocol tests for UpstoxWebSocketStreamAdapter (Stage 7.4.6)."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import httpx
import pytest

from core.exceptions import ProviderAuthenticationError, ProviderDataNormalizationError
from market_data.instruments import InstrumentRegistry, UnsupportedInstrumentError
from market_data.providers import (
    BearerAccessTokenProvider,
    UpstoxWebSocketStreamAdapter,
    normalize_upstox_instruments,
)
from market_data.providers.upstox_ws import (
    UPSTOX_WS_AUTHORIZE_ENDPOINT,
    UpstoxFeedResponseProto,
)
from market_data.streaming import (
    StreamConnectionState,
    StreamEventKind,
    StreamReconnectPolicy,
    StreamSubscriptionMode,
    WebSocketMarketDataStreamer,
)

_NOW = datetime(2026, 3, 20, 10, 0, 0, tzinfo=UTC)


class _ScriptedUpstoxSocket:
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


def _build_upstox_registry() -> InstrumentRegistry:
    rows = [
        {
            "segment": "NSE_INDEX",
            "exchange": "NSE",
            "instrument_type": "INDEX",
            "instrument_key": "NSE_INDEX|Nifty 50",
            "trading_symbol": "Nifty 50",
            "short_name": "NIFTY",
            "lot_size": 1,
            "tick_size": 0.05,
        },
        {
            "segment": "NSE_FO",
            "exchange": "NSE",
            "instrument_type": "CE",
            "instrument_key": "NSE_FO|45001",
            "trading_symbol": "NIFTY26MAR24400CE",
            "underlying_key": "NSE_INDEX|Nifty 50",
            "underlying_symbol": "NIFTY",
            "underlying_type": "INDEX",
            "option_type": "CE",
            "strike_price": 24400.0,
            "expiry": "2026-03-26",
            "lot_size": 75,
            "tick_size": 0.05,
            "currency": "INR",
        },
    ]
    reg = InstrumentRegistry()
    reg.replace_all(
        normalize_upstox_instruments(
            rows,
            default_currency="INR",
            reference_date=date(2026, 3, 20),
        ).records
    )
    return reg


def _encode_sample_upstox_protobuf_packets() -> tuple[bytes, bytes]:
    # Packet 1: fullFeed marketFF with LTPC, bidAsk depth, daily OHLC, OI, ATP, and OptionGreeks
    resp1 = UpstoxFeedResponseProto()
    resp1.type = 1  # live_feed
    resp1.currentTs = 1_773_999_000_000
    feed1 = resp1.feeds["NSE_FO|45001"]
    feed1.requestMode = 1  # full_d5 -> StreamSubscriptionMode.FULL
    mff = feed1.fullFeed.marketFF
    mff.ltpc.ltp = 152.35
    mff.ltpc.ltt = 1_773_999_000_123
    mff.ltpc.ltq = 75
    mff.ltpc.cp = 140.10
    lvl = mff.marketLevel.bidAskQuote.add()
    lvl.bidP = 152.25
    lvl.bidQ = 150
    lvl.askP = 152.45
    lvl.askQ = 225
    bar = mff.marketOHLC.ohlc.add()
    bar.interval = "1d"
    bar.open = 141.0
    bar.high = 158.0
    bar.low = 138.5
    bar.close = 140.10
    bar.vol = 950000
    mff.atp = 149.80
    mff.vtt = 1_250_000
    mff.oi = 420_000.0
    mff.iv = 14.75
    mff.optionGreeks.delta = 0.54
    mff.optionGreeks.theta = -12.3
    mff.optionGreeks.gamma = 0.0012
    mff.optionGreeks.vega = 18.4
    mff.optionGreeks.rho = 4.1

    # Packet 2: firstLevelWithGreeks for option_greeks mode & indexFF LTPC
    resp2 = UpstoxFeedResponseProto()
    resp2.type = 1
    resp2.currentTs = 1_773_999_001_000
    feed2 = resp2.feeds["NSE_INDEX|Nifty 50"]
    feed2.requestMode = 0  # ltpc
    feed2.ltpc.ltp = 24412.65
    feed2.ltpc.ltt = 1_773_999_001_000
    feed2.ltpc.cp = 24300.0

    return resp1.SerializeToString(), resp2.SerializeToString()


class TestUpstoxWebSocketAdapterAndStreamer:
    """Verify Upstox V3 authorize, Protobuf V3 decode, mode switching, and auth circuit-break."""

    def test_authorize_protobuf_decode_sub_change_mode_and_malformed_handling(self) -> None:
        reg = _build_upstox_registry()
        ws_secret_token = "upstox_ws_secret_handshake_token_001"
        pkt1, pkt2 = _encode_sample_upstox_protobuf_packets()
        sock = _ScriptedUpstoxSocket(
            [
                pkt1,
                b"\xff\xff\xff\x01malformed_protobuf",  # malformed binary rejected safely
                pkt2,
            ]
        )

        def _http_handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == UPSTOX_WS_AUTHORIZE_ENDPOINT
            assert request.headers["Authorization"] == "Bearer valid_upstox_daily_token"
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "authorizedRedirectUri": (
                            f"wss://wsfeeder-api.upstox.com/market-data-feeder/v3/feed?tok={ws_secret_token}"
                        )
                    },
                },
            )

        captured_urls: list[str] = []

        def _connect(url: str, **_kw: Any) -> _ScriptedUpstoxSocket:
            captured_urls.append(url)
            return sock

        adapter = UpstoxWebSocketStreamAdapter(
            registry=reg,
            access_token="valid_upstox_daily_token",
            http_backend=httpx.MockTransport(_http_handler),
            utc_now_fn=lambda: _NOW,
        )
        received_events = threading.Event()
        got_ticks = 0

        def _count_tick(_t: object) -> None:
            nonlocal got_ticks
            got_ticks += 1
            if got_ticks >= 2:
                received_events.set()

        streamer = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=_connect,
            reconnect_policy=StreamReconnectPolicy(max_reconnect_attempts=1),
            on_tick=_count_tick,
            utc_now_fn=lambda: _NOW,
        )
        streamer.subscribe("NSE_FO|45001", mode=StreamSubscriptionMode.FULL)
        streamer.subscribe("Nifty 50", mode=StreamSubscriptionMode.LTP)

        streamer.connect(timeout=5.0)
        assert len(captured_urls) == 1
        assert ws_secret_token in captured_urls[0]
        assert received_events.wait(timeout=3.0)

        ticks = streamer.drain_ticks()
        assert len(ticks) == 2

        opt_tick, idx_tick = ticks[0], ticks[1]
        assert opt_tick.provider_id == "upstox"
        assert opt_tick.quote.source == "upstox"
        assert opt_tick.quote.last_price == Decimal("152.35")
        assert opt_tick.quote.bid == Decimal("152.25")
        assert opt_tick.quote.ask == Decimal("152.45")
        assert opt_tick.quote.bid_size == Decimal("150")
        assert opt_tick.quote.ask_size == Decimal("225")
        assert opt_tick.open_interest == Decimal("420000.0")
        assert opt_tick.average_traded_price == Decimal("149.8")
        assert opt_tick.provider_delta == Decimal("0.54")
        assert opt_tick.provider_implied_volatility == Decimal("14.75")
        assert opt_tick.quote.quote_timestamp == datetime(2026, 3, 20, 9, 30, 0, 123000, tzinfo=UTC)

        assert idx_tick.instrument_key == "NSE_INDEX|Nifty 50"
        assert idx_tick.quote.last_price == Decimal("24412.65")
        assert idx_tick.previous_close == Decimal("24300.0")

        # Mode change & unsubscribe transmit proper JSON control methods
        streamer.subscribe("NSE_FO|45001", mode=StreamSubscriptionMode.OPTION_GREEKS)
        streamer.unsubscribe("NSE_FO|45001")
        decoded_sent = [
            json.loads(bytes(m).decode("utf-8")) for m in sock.sent if isinstance(m, bytes)
        ]
        methods = [m["method"] for m in decoded_sent]
        assert "sub" in methods
        assert "change_mode" in methods
        assert "unsub" in methods

        # Unsupported mode fails cleanly
        with pytest.raises(UnsupportedInstrumentError):
            streamer.subscribe("Nifty 50", mode=StreamSubscriptionMode.QUOTE)

        metrics = streamer.metrics()
        assert metrics.malformed_messages == 1
        statuses = streamer.drain_status()
        assert any(s.event_kind == StreamEventKind.ERROR for s in statuses)
        assert all(ws_secret_token not in repr(s) for s in statuses)

        streamer.close()
        adapter.close()
        assert streamer.state == StreamConnectionState.CLOSED

    def test_authorize_401_invalidates_token_and_stops_without_reconnect_loop(self) -> None:
        reg = _build_upstox_registry()
        auth_calls = 0

        def _reject_401(_req: httpx.Request) -> httpx.Response:
            nonlocal auth_calls
            auth_calls += 1
            return httpx.Response(
                401,
                json={"status": "error", "errors": [{"error_code": "UDAPI100050"}]},
            )

        tok_provider = BearerAccessTokenProvider("expired_tok")
        adapter = UpstoxWebSocketStreamAdapter(
            registry=reg,
            token_provider=tok_provider,
            http_backend=httpx.MockTransport(_reject_401),
            utc_now_fn=lambda: _NOW,
        )
        streamer = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=lambda _u, **_kw: _ScriptedUpstoxSocket([]),
            reconnect_policy=StreamReconnectPolicy(max_reconnect_attempts=5),
            utc_now_fn=lambda: _NOW,
        )
        with pytest.raises(ProviderAuthenticationError):
            streamer.connect(timeout=5.0)
        assert auth_calls == 1
        assert tok_provider.has_token is False
        assert streamer.state == StreamConnectionState.FAILED
        assert streamer.metrics().reconnect_attempts == 0
        streamer.close()
        adapter.close()

        # Non-finite double in Protobuf LTPC raises ProviderDataNormalizationError cleanly
        bad_resp = UpstoxFeedResponseProto()
        bad_resp.currentTs = 1_773_999_000_000
        bad_feed = bad_resp.feeds["NSE_INDEX|Nifty 50"]
        bad_feed.ltpc.ltp = float("nan")
        bad_feed.ltpc.ltt = 1_773_999_000_000
        with pytest.raises(ProviderDataNormalizationError, match="finite"):
            adapter.decode_binary_message(
                bad_resp.SerializeToString(),
                registry=reg,
                active_specs={},
                received_at=_NOW,
            )

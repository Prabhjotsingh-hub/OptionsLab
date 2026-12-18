"""Tests for WebSocketMarketDataStreamer dedup, backpressure, concurrency, and cleanup."""

from __future__ import annotations

import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from core.exceptions import SymbolNotFoundError
from market_data.instruments import InstrumentRegistry
from market_data.policies import StalenessPolicy
from market_data.providers import (
    AngelOneSessionProvider,
    AngelOneWebSocketStreamAdapter,
    MockMarketDataProvider,
    normalize_angelone_instruments,
)
from market_data.service import MarketDataService
from market_data.streaming import (
    BackpressurePolicy,
    StreamConnectionState,
    StreamEventKind,
    StreamQueueConfig,
    StreamReconnectPolicy,
    StreamSubscriptionMode,
    WebSocketMarketDataStreamer,
)

_NOW = datetime(2026, 3, 20, 10, 0, 0, tzinfo=UTC)


def _build_registry() -> InstrumentRegistry:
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
            "token": "9999",
            "symbol": "OLDOPT20JAN2026CE",
            "name": "OLDOPT",
            "expiry": "20JAN2026",
            "strike": "100000.000000",
            "lotsize": "50",
            "instrumenttype": "OPTSTK",
            "exch_seg": "NFO",
            "tick_size": "5.000000",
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


def _make_ltp_pkt(ltp_paise: int, seq: int) -> bytes:
    tok = b"3045".ljust(25, b"\x00")
    return struct.pack("<BB", 1, 1) + tok + struct.pack("<qqq", seq, 1_773_999_000_000, ltp_paise)


class _FeedConn:
    def __init__(self, packets: list[bytes]) -> None:
        self._packets = list(packets)
        self.sent: list[bytes | str] = []
        self._closed = False
        self._close_code: int | None = None

    @property
    def close_code(self) -> int | None:
        return self._close_code

    def send(self, msg: bytes | str) -> None:
        self.sent.append(msg)

    def recv(self, timeout: float | None = None) -> bytes | str:
        _ = timeout
        if self._closed:
            raise TimeoutError("closed")
        if self._packets:
            return self._packets.pop(0)
        time.sleep(min(timeout or 0.01, 0.01))
        raise TimeoutError("idle")

    def close(self, code: int = 1000, reason: str = "") -> None:
        _ = reason
        self._closed = True
        self._close_code = code


class TestStreamingManagerDeduplicationBackpressureAndCleanup:
    """Verify subscription integrity, observable backpressure, thread safety, and REST isolation."""

    def test_duplicate_subscriptions_expired_rejection_and_concurrent_sub_unsub(self) -> None:
        reg = _build_registry()
        session = AngelOneSessionProvider(
            api_key="key123", jwt_token="jwt123", feed_token="feed123"
        )
        adapter = AngelOneWebSocketStreamAdapter(
            registry=reg, session_provider=session, client_code="CC1"
        )
        conn = _FeedConn([])
        streamer = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=lambda _u, **_kw: conn,
            utc_now_fn=lambda: _NOW,
        )
        streamer.connect(timeout=5.0)

        added1 = streamer.subscribe("NSE|3045", mode=StreamSubscriptionMode.LTP)
        added2 = streamer.subscribe("NSE|3045", mode=StreamSubscriptionMode.LTP)
        assert len(added1) == 1
        assert added2 == ()
        sub_frames = [m for m in conn.sent if isinstance(m, str) and '"action":1' in m]
        assert len(sub_frames) == 1

        # Expired / missing instruments are rejected strictly
        with pytest.raises(SymbolNotFoundError, match="EXPIRED"):
            streamer.subscribe("NFO|9999", mode=StreamSubscriptionMode.LTP)
        with pytest.raises(SymbolNotFoundError):
            streamer.subscribe("NSE|DOESNOTEXIST", mode=StreamSubscriptionMode.LTP)

        # Thread-safe concurrent subscribe/unsubscribe cycles
        def _cycle(idx: int) -> None:
            if idx % 2 == 0:
                streamer.subscribe("SBIN-EQ", mode=StreamSubscriptionMode.LTP)
            else:
                streamer.unsubscribe("NSE|3045", mode=StreamSubscriptionMode.LTP)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(_cycle, range(12)))

        streamer.close()

    @pytest.mark.parametrize(
        ("policy", "expected_prices"),
        [
            (BackpressurePolicy.DROP_OLDEST, [Decimal("102"), Decimal("103")]),
            (BackpressurePolicy.DROP_NEWEST, [Decimal("101"), Decimal("102")]),
        ],
    )
    def test_backpressure_drop_oldest_and_drop_newest_are_observable(
        self,
        policy: BackpressurePolicy,
        expected_prices: list[Decimal],
    ) -> None:
        reg = _build_registry()
        session = AngelOneSessionProvider(
            api_key="key123", jwt_token="jwt123", feed_token="feed123"
        )
        adapter = AngelOneWebSocketStreamAdapter(
            registry=reg, session_provider=session, client_code="CC1"
        )
        packets = [_make_ltp_pkt(10100, 1), _make_ltp_pkt(10200, 2), _make_ltp_pkt(10300, 3)]
        conn = _FeedConn(packets)
        seen_count = 0
        all_processed = threading.Event()

        def _count(_t: object) -> None:
            nonlocal seen_count
            seen_count += 1

        streamer = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=lambda _u, **_kw: conn,
            queue_config=StreamQueueConfig(max_queue_size=2, backpressure_policy=policy),
            on_tick=_count,
            on_status=lambda ev: (
                all_processed.set() if ev.event_kind == StreamEventKind.DROPPED else None
            ),
            utc_now_fn=lambda: _NOW,
        )
        streamer.subscribe("NSE|3045", mode=StreamSubscriptionMode.LTP)
        streamer.connect(timeout=5.0)
        assert all_processed.wait(timeout=3.0)
        time.sleep(0.05)

        drained = streamer.drain_ticks()
        assert [t.quote.last_price for t in drained] == expected_prices
        metrics = streamer.metrics()
        assert metrics.ticks_received == 3
        assert metrics.ticks_dropped == 1
        assert metrics.ticks_delivered == 2
        statuses = streamer.drain_status()
        assert any(
            s.event_kind == StreamEventKind.DROPPED and s.dropped_total == 1 for s in statuses
        )
        streamer.close()

    def test_backpressure_raise_overflow_clean_shutdown_no_thread_leak_and_rest_isolation(
        self,
    ) -> None:
        reg = _build_registry()
        session = AngelOneSessionProvider(
            api_key="key123", jwt_token="jwt123", feed_token="feed123"
        )
        adapter = AngelOneWebSocketStreamAdapter(
            registry=reg, session_provider=session, client_code="CC1"
        )
        conn = _FeedConn([_make_ltp_pkt(10100, 1), _make_ltp_pkt(10200, 2)])
        threads_before = {t.ident for t in threading.enumerate()}

        streamer = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=lambda _u, **_kw: conn,
            queue_config=StreamQueueConfig(
                max_queue_size=1,
                backpressure_policy=BackpressurePolicy.RAISE_OVERFLOW,
            ),
            utc_now_fn=lambda: _NOW,
        )
        streamer.subscribe("NSE|3045", mode=StreamSubscriptionMode.LTP)
        streamer.connect(timeout=5.0)
        for _ in range(100):
            if streamer.state == StreamConnectionState.FAILED:
                break
            time.sleep(0.01)

        assert streamer.state == StreamConnectionState.FAILED
        assert streamer.metrics().ticks_dropped == 1
        assert any(s.event_kind == StreamEventKind.ERROR for s in streamer.drain_status())

        # Streaming failure never blocks synchronous REST MarketDataService calls
        mock_rest = MockMarketDataProvider()
        svc = MarketDataService(mock_rest)
        assert svc.health_check().is_healthy is True

        streamer.close()
        threads_after = {
            t.ident for t in threading.enumerate() if t.name.startswith("optionslab-ws-")
        }
        assert not (threads_after - threads_before)

        # Validate bounded backoff policy rejections
        with pytest.raises(ValidationError):
            StreamReconnectPolicy(max_reconnect_attempts=51)
        with pytest.raises(ValidationError):
            StreamQueueConfig(max_queue_size=0)

    def test_blocking_poll_wakes_on_stop_and_staleness_policy_rejects_old_ticks(self) -> None:
        reg = _build_registry()
        session = AngelOneSessionProvider(
            api_key="key123", jwt_token="jwt123", feed_token="feed123"
        )
        adapter = AngelOneWebSocketStreamAdapter(
            registry=reg, session_provider=session, client_code="CC1"
        )
        # Packet timestamp 1_773_999_000_000 = 09:30:00Z, while _NOW = 10:00:00Z (30 min stale!)
        stale_pkt = _make_ltp_pkt(78500, 1)
        conn = _FeedConn([stale_pkt])
        stale_seen = threading.Event()

        streamer = WebSocketMarketDataStreamer(
            adapter=adapter,
            registry=reg,
            connect_fn=lambda _u, **_kw: conn,
            staleness_policy=StalenessPolicy(max_quote_age_seconds=Decimal("5")),
            on_status=lambda ev: (
                stale_seen.set() if ev.event_kind == StreamEventKind.ERROR else None
            ),
            utc_now_fn=lambda: _NOW,
        )
        streamer.subscribe("NSE|3045", mode=StreamSubscriptionMode.LTP)
        streamer.connect(timeout=5.0)
        assert stale_seen.wait(timeout=3.0)
        assert streamer.drain_ticks() == ()
        assert streamer.metrics().stale_ticks_rejected == 1

        # Blocking consumer waiting on poll_tick(timeout=None) wakes up cleanly on stop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiter = pool.submit(lambda: streamer.poll_tick(timeout=None))
            time.sleep(0.05)
            streamer.stop()
            assert waiter.result(timeout=2.0) is None
        streamer.close()

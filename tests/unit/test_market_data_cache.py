"""Unit tests for Stage 7.2 InMemoryMarketDataCache."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from core.enums import AssetCategory
from core.exceptions import DomainValidationError
from core.models.asset import UnderlyingAsset
from market_data.cache import InMemoryMarketDataCache


class _FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self._lock = threading.Lock()
        self.now = initial

    def __call__(self) -> float:
        with self._lock:
            return self.now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self.now += seconds


def _asset(symbol: str) -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id=f"asset-{symbol.lower()}",
        symbol=symbol,
        display_name=f"{symbol} Asset",
        category=AssetCategory.EQUITY,
        currency="USD",
    )


class TestInMemoryMarketDataCache:
    """Verify TTL boundaries, LRU eviction, invalid input rejection, and thread safety."""

    def test_ttl_expiration_at_exact_boundary_and_immutability(self) -> None:
        clk = _FakeClock(initial=100.0)
        cache: InMemoryMarketDataCache[UnderlyingAsset] = InMemoryMarketDataCache(
            max_entries=4, clock_fn=clk
        )
        assert cache.max_entries == 4
        spy = _asset("SPY")
        cache.set("asset:SPY", spy, ttl_seconds=Decimal("10"))
        assert len(cache) == 1
        assert cache.get("asset:SPY") is spy

        clk.advance(9.999)
        assert cache.get("asset:SPY") == spy

        # Exact TTL boundary (now == expires_at == 110.0) expires deterministically
        clk.advance(0.001)
        assert cache.get("asset:SPY") is None
        assert len(cache) == 0

        # Invalidations (non-None and None-valued entries) and clear
        cache.set("asset:SPY", spy, ttl_seconds=5)
        assert cache.invalidate("asset:SPY") is True
        assert cache.invalidate("asset:SPY") is False
        cache.set("asset:QQQ", _asset("QQQ"), ttl_seconds=5)
        cache.clear()
        assert len(cache) == 0

        none_cache: InMemoryMarketDataCache[str | None] = InMemoryMarketDataCache(clock_fn=clk)
        none_cache.set("nullable", None, ttl_seconds=10)
        assert none_cache.get("nullable") is None
        assert len(none_cache) == 1
        assert none_cache.invalidate("nullable") is True
        assert none_cache.invalidate("nullable") is False
        assert len(none_cache) == 0

    def test_lru_eviction_and_expired_purge_before_eviction(self) -> None:
        clk = _FakeClock(initial=0.0)
        cache: InMemoryMarketDataCache[str] = InMemoryMarketDataCache(max_entries=2, clock_fn=clk)

        cache.set("k1", "v1", ttl_seconds=60)
        cache.set("k2", "v2", ttl_seconds=60)
        # Access k1 so k2 becomes least-recently-used
        assert cache.get("k1") == "v1"

        cache.set("k3", "v3", ttl_seconds=60)
        assert cache.get("k2") is None
        assert cache.get("k1") == "v1"
        assert cache.get("k3") == "v3"

        # Expired entry is purged before evicting an active entry
        cache.clear()
        cache.set("short", "s", ttl_seconds=5)
        cache.set("long", "l", ttl_seconds=50)
        clk.advance(5.0)
        cache.set("fresh", "f", ttl_seconds=50)
        assert cache.get("short") is None
        assert cache.get("long") == "l"
        assert cache.get("fresh") == "f"

    def test_invalid_cache_inputs_rejected(self) -> None:
        for bad_cap in (0, -5, True, "10"):
            with pytest.raises(DomainValidationError):
                InMemoryMarketDataCache(max_entries=bad_cap)  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError):
            InMemoryMarketDataCache(clock_fn="not-callable")  # type: ignore[arg-type]

        cache: InMemoryMarketDataCache[datetime] = InMemoryMarketDataCache()
        now_dt = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)
        for bad_key in ("", "   ", "bad\x00key", 123):
            with pytest.raises(DomainValidationError):
                cache.set(bad_key, now_dt, ttl_seconds=10)  # type: ignore[arg-type]
            with pytest.raises(DomainValidationError):
                cache.get(bad_key)  # type: ignore[arg-type]
            with pytest.raises(DomainValidationError):
                cache.invalidate(bad_key)  # type: ignore[arg-type]

        for bad_ttl in (0, -1, True, 1.5, Decimal("NaN"), Decimal("Infinity")):
            with pytest.raises(DomainValidationError):
                cache.set("k", now_dt, ttl_seconds=bad_ttl)  # type: ignore[arg-type]

    def test_concurrent_access_thread_safety(self) -> None:
        clk = _FakeClock(initial=0.0)
        cache: InMemoryMarketDataCache[int] = InMemoryMarketDataCache(max_entries=16, clock_fn=clk)

        def worker(tid: int) -> None:
            for i in range(50):
                key = f"key-{tid % 4}-{i % 8}"
                cache.set(key, tid * 100 + i, ttl_seconds=60)
                _ = cache.get(key)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, tid) for tid in range(8)]
            for fut in futures:
                fut.result()

        assert len(cache) <= 16

    def test_safe_decimal_float_and_clock_validation_m01(self) -> None:
        clk = _FakeClock(initial=10.0)
        cache: InMemoryMarketDataCache[str] = InMemoryMarketDataCache(clock_fn=clk)
        cache.set("existing", "ok", ttl_seconds=60)

        for extreme_ttl in (Decimal("1e-400"), Decimal("1e400")):
            with pytest.raises(DomainValidationError, match="finite positive float"):
                cache.set("bad", "val", ttl_seconds=extreme_ttl)
        assert cache.get("bad") is None
        assert cache.get("existing") == "ok"

        # Overflowing expiration (now + ttl -> inf) rejected without mutating cache
        huge_clk = _FakeClock(initial=1e308)
        huge_cache: InMemoryMarketDataCache[str] = InMemoryMarketDataCache(clock_fn=huge_clk)
        with pytest.raises(DomainValidationError, match="not finite"):
            huge_cache.set("overflow", "val", ttl_seconds=Decimal("1e308"))
        assert len(huge_cache) == 0

        # Invalid/non-finite clock readings rejected cleanly
        for bad_clock in (float("nan"), float("inf"), float("-inf"), True, "bad"):
            bad_c: InMemoryMarketDataCache[str] = InMemoryMarketDataCache(
                clock_fn=lambda v=bad_clock: v  # type: ignore[misc]
            )
            with pytest.raises(DomainValidationError, match="clock_fn"):
                bad_c.set("k", "v", ttl_seconds=10)

        # M-03: oversized integer clock reading (10**10000) rejected in set, get, and __len__
        clock_seq: list[float | int] = [
            10.0,
            10**10000,
            10**10000,
            10**10000,
            10.0,
            10.0,
            10.0,
        ]

        def seq_clock() -> float:
            return clock_seq.pop(0)

        m03_cache: InMemoryMarketDataCache[str] = InMemoryMarketDataCache(clock_fn=seq_clock)
        m03_cache.set("k1", "v1", ttl_seconds=60)
        with pytest.raises(DomainValidationError, match="overflows finite float"):
            m03_cache.set("k2", "v2", ttl_seconds=60)
        with pytest.raises(DomainValidationError, match="overflows finite float"):
            m03_cache.get("k1")
        with pytest.raises(DomainValidationError, match="overflows finite float"):
            len(m03_cache)
        # Failed operations must not have added k2 or removed k1
        assert len(m03_cache) == 1
        assert m03_cache.get("k1") == "v1"
        assert m03_cache.get("k2") is None

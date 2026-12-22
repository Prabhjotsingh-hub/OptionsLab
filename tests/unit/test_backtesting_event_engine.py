"""Unit, boundary, causal look-ahead & determinism tests for Phase 10.4 event engine."""

from __future__ import annotations

import ast
import random
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import (
    ROUND_DOWN,
    Decimal,
    FloatOperation,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import backtesting
import backtesting.events as bt_events
from backtesting import (
    BacktestEventKind,
    BacktestResourceLimitError,
    BacktestValidationError,
    CausalDataView,
    CausalLeakageError,
    ClockRegressionError,
    DeterministicEventQueue,
    DuplicateEventError,
    DuplicateEventPolicy,
    EventDispatchError,
    EventDispatchStatus,
    EventQueueError,
    PastEventPolicy,
    ReentrantDispatchError,
    ReplayConfig,
    ReplayCoordinator,
    ReplayError,
    SequenceCollisionError,
    SimulationClock,
    SimulationEvent,
)
from core.enums import (
    BarInterval,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from market_data.historical import (
    DataOrigin,
    ExpiryCadence,
    HistoricalDataGrade,
    HistoricalDataProvenance,
    HistoricalInstrumentVersion,
    HistoricalOptionChainSnapshot,
    HistoricalOptionContract,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalQueryFilter,
    HistoricalRepository,
    HistoricalStorageError,
    HistoricalUnderlyingObservation,
    JsonlHistoricalStore,
    SQLiteHistoricalStore,
)
from market_data.instruments import InstrumentKind, InstrumentStatus

_ROOT = Path(__file__).resolve().parents[2]


def _utc(
    year: int,
    month: int,
    day: int,
    hour: int = 10,
    minute: int = 0,
    second: int = 0,
    microsecond: int = 0,
) -> datetime:
    return datetime(year, month, day, hour, minute, second, microsecond, tzinfo=UTC)


def _prov(
    source: str = "nse_feed_a",
    origin: DataOrigin = DataOrigin.OBSERVED,
) -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source=source,
        data_origin=origin,
        dataset_id="ds_104",
        ingestion_batch_id="batch_1",
        raw_checksum_sha256="a" * 64,
        ingested_at_utc=_utc(2025, 4, 1, 12, 0),
        is_adjusted=False,
    )


def _inst_ver(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    und_id: str = "NSE:INDEX:NIFTY",
    eff_from: datetime | None = None,
    eff_to: datetime | None = None,
    avail_at: datetime | None = None,
    source: str = "nse_master",
) -> HistoricalInstrumentVersion:
    ef = eff_from or _utc(2025, 1, 1, 3, 45)
    return HistoricalInstrumentVersion(
        canonical_instrument_id=cid,
        underlying_id=und_id,
        exchange="NSE",
        segment="NFO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol="NIFTY25MAR22000CE",
        currency="INR",
        status=InstrumentStatus.ACTIVE,
        effective_from_utc=ef,
        effective_to_utc=eff_to,
        available_at_utc=avail_at,
        multiplier=Decimal("75"),
        tick_size=Decimal("0.05"),
        source_provider=source,
        metadata={"underlying_symbol": "NIFTY"},
    )


def _contract(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    eff_from: datetime | None = None,
    eff_to: datetime | None = None,
    avail_at: datetime | None = None,
    listed_at: datetime | None = None,
    source: str = "nse_master",
) -> HistoricalOptionContract:
    return HistoricalOptionContract(
        instrument=_inst_ver(
            cid=cid,
            eff_from=eff_from,
            eff_to=eff_to,
            avail_at=avail_at,
            source=source,
        ),
        underlying_instrument_id="NSE:INDEX:NIFTY",
        option_type=OptionType.CALL,
        strike_price=Decimal("22000"),
        expiration_date=date(2025, 3, 27),
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        lot_size=Decimal("75"),
        contract_multiplier=Decimal("75"),
        currency="INR",
        expiry_cadence=ExpiryCadence.MONTHLY,
        listed_at_utc=listed_at,
    )


def _quote(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    obs_ts: datetime,
    avail_ts: datetime,
    source: str = "nse_feed_a",
    origin: DataOrigin = DataOrigin.OBSERVED,
    bid: str | None = "120.05",
    ask: str | None = "121.10",
    last_px: str | None = "120.50",
) -> HistoricalOptionQuote:
    return HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        bid_size=Decimal("75") if bid is not None else None,
        ask_size=Decimal("150") if ask is not None else None,
        last_price=Decimal(last_px) if last_px is not None else None,
        volume=Decimal("500"),
        open_interest=Decimal("10000"),
        quote_timestamp_utc=obs_ts,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        session_status=TradingSessionStatus.REGULAR,
        quality_status=DataQualityStatus.VALID,
        provenance=_prov(source=source, origin=origin),
    )


def _bar(
    *,
    cid: str = "NSE:INDEX:NIFTY",
    obs_ts: datetime,
    avail_ts: datetime,
    close: str = "22150.25",
    source: str = "nse_feed_a",
) -> HistoricalPriceBar:
    return HistoricalPriceBar(
        canonical_instrument_id=cid,
        interval=BarInterval.ONE_DAY,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        open=Decimal("22000.00"),
        high=Decimal("22200.00"),
        low=Decimal("21950.00"),
        close=Decimal(close),
        adjusted_close=Decimal(close),
        volume=Decimal("1000"),
        currency="INR",
        provenance=_prov(source=source),
    )


def _und_obs(
    *,
    obs_ts: datetime,
    avail_ts: datetime,
    price: str = "22120.00",
    source: str = "nse_feed_a",
) -> HistoricalUnderlyingObservation:
    return HistoricalUnderlyingObservation(
        underlying_id="NSE:INDEX:NIFTY",
        price=Decimal(price),
        currency="INR",
        quote_timestamp_utc=obs_ts,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        provenance=_prov(source=source),
    )


class TestExportsPurityAndBoundaries:
    """Verify public exports, AST purity (no float/now/live network), and Decimal isolation."""

    def test_public_exports_and_subprocess_import_independence(self) -> None:
        assert len(backtesting.__all__) == len(set(backtesting.__all__))
        assert backtesting.__all__ == sorted(
            backtesting.__all__, key=lambda name: (not name.isupper(), name)
        )
        assert set(bt_events.__all__).issubset(set(backtesting.__all__))

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import backtesting, backtesting.events; "
                "assert hasattr(backtesting, 'ReplayCoordinator'); "
                "assert hasattr(backtesting.events, 'CausalDataView'); "
                "print('BT_OK')",
            ],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == "BT_OK"

    def test_ast_dependency_purity_zero_floats_and_zero_wall_clock_calls(self) -> None:
        forbidden_pkgs = {
            "httpx",
            "websockets",
            "requests",
            "urllib3",
            "aiohttp",
            "sqlite3",
            "sqlalchemy",
            "psycopg",
            "streamlit",
            "numpy",
            "scipy",
            "pandas",
            "random",
        }
        bt_dir = _ROOT / "backtesting"
        for py_file in bt_dir.rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            assert "datetime.now(" not in source, f"Wall clock datetime.now in {py_file.name}"
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_pkgs
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden_pkgs
                elif isinstance(node, ast.Constant) and isinstance(node.value, float):
                    raise AssertionError(f"{py_file.name} contains float literal {node.value!r}")

    def test_dirty_decimal_context_isolation_during_event_hashing_and_replay(self) -> None:
        ev1 = SimulationEvent(
            event_id="ev_dec_1",
            event_kind=BacktestEventKind.MARKET_DATA_TICK,
            event_timestamp_utc=_utc(2025, 3, 20, 4, 0),
            sequence_id=1,
            payload={"px": Decimal("1234.5600"), "nested": {"lot": Decimal("75.0")}},
        )
        ev2 = SimulationEvent(
            event_id="ev_dec_1",
            event_kind=BacktestEventKind.MARKET_DATA_TICK,
            event_timestamp_utc=_utc(2025, 3, 20, 4, 0),
            sequence_id=1,
            payload={"nested": {"lot": Decimal("75")}, "px": Decimal("1234.56")},
        )
        before = getcontext().copy()
        with localcontext() as dirty:
            dirty.prec = 3
            dirty.rounding = ROUND_DOWN
            dirty.traps[FloatOperation] = True
            dirty.traps[Inexact] = True
            assert ev1.canonical_sha256() == ev2.canonical_sha256()
        assert getcontext().prec == before.prec
        assert getcontext().rounding == before.rounding


class TestSimulationEventValidationAndBounds:
    """Verify SimulationEvent immutability, defaults, payload bounds & causality checks."""

    def test_event_defaults_deep_freezing_and_validations(self) -> None:
        ev = SimulationEvent(
            event_id="ev_open",
            event_kind=BacktestEventKind.MARKET_OPEN,
            event_timestamp_utc=_utc(2025, 3, 20, 3, 45),
            sequence_id=0,
            payload={"session": "REGULAR", "strikes": [Decimal("22000"), Decimal("22100")]},
        )
        assert ev.resolved_priority_rank == 30
        assert ev.ordering_key == (_utc(2025, 3, 20, 3, 45), 30, 0)
        assert isinstance(ev.payload["strikes"], tuple)
        with pytest.raises(TypeError):
            ev.payload["session"] = "MUTATED"  # type: ignore[index]

        # Naive timestamps & binary floats & extra fields rejected by Pydantic
        with pytest.raises(ValidationError):
            SimulationEvent(
                event_id="ev_naive",
                event_kind=BacktestEventKind.MARKET_OPEN,
                event_timestamp_utc="2025-03-20T09:15:00",  # type: ignore[arg-type]
                sequence_id=1,
            )
        with pytest.raises(ValidationError):
            SimulationEvent(
                event_id="ev_float",
                event_kind=BacktestEventKind.MARKET_DATA_TICK,
                event_timestamp_utc=_utc(2025, 3, 20, 4, 0),
                sequence_id=2,
                payload={"bad": 1.25},
            )
        with pytest.raises(ValidationError):
            SimulationEvent(
                event_id="ev\nbad",
                event_kind=BacktestEventKind.MARKET_OPEN,
                event_timestamp_utc=_utc(2025, 3, 20, 4, 0),
                sequence_id=3,
            )
        with pytest.raises(ValidationError):
            SimulationEvent(
                event_id="ev_future_avail",
                event_kind=BacktestEventKind.UNDERLYING_BAR,
                event_timestamp_utc=_utc(2025, 3, 20, 4, 0),
                available_at_utc=_utc(2025, 3, 20, 4, 0, 1),
                sequence_id=4,
            )
        with pytest.raises(BacktestResourceLimitError):
            SimulationEvent(
                event_id="ev_huge",
                event_kind=BacktestEventKind.MARKET_DATA_TICK,
                event_timestamp_utc=_utc(2025, 3, 20, 4, 0),
                sequence_id=5,
                payload={"blob": "x" * 70_000},
            )


class TestClockAndEventQueue:
    """Test monotonic clock invariants and atomic deterministic event queue."""

    def test_clock_monotonicity_and_deterministic_reset(self) -> None:
        t0 = _utc(2025, 3, 20, 3, 45)
        t1 = _utc(2025, 3, 20, 4, 0)
        clock = SimulationClock(t0)
        assert clock.current_utc == t0
        assert clock.advance_count == 0

        # Equal timestamp advancement is permitted (same-timestamp multi-rank dispatch)
        assert clock.advance_to(t0) == t0
        assert clock.advance_count == 0
        assert clock.dispatch_count == 1

        # Forward advancement
        assert clock.advance_to(t1) == t1
        assert clock.advance_count == 1
        assert clock.dispatch_count == 2

        # Backward movement rejected strictly
        with pytest.raises(ClockRegressionError):
            clock.advance_to(t0)
        assert clock.current_utc == t1

        # Deterministic reset
        clock.reset()
        assert clock.current_utc == t0
        assert clock.advance_count == 0
        assert clock.dispatch_count == 0

    def test_queue_ordering_collisions_batch_atomicity_and_policies(self) -> None:
        q = DeterministicEventQueue(max_capacity=10)
        assert q.is_empty is True
        with pytest.raises(EventQueueError):
            q.pop()

        t1 = _utc(2025, 3, 20, 4, 0)
        t2 = _utc(2025, 3, 20, 4, 1)

        # Out-of-order insertion across timestamps, ranks, and sequence_ids
        e_late = SimulationEvent(
            event_id="e_late",
            event_kind=BacktestEventKind.CALENDAR_PRE_OPEN,  # rank 10 but later timestamp!
            event_timestamp_utc=t2,
            sequence_id=0,
        )
        e_t1_val = SimulationEvent(
            event_id="e_t1_val",
            event_kind=BacktestEventKind.VALUATION_MARK,  # rank 95
            event_timestamp_utc=t1,
            sequence_id=1,
        )
        e_t1_tick_b = SimulationEvent(
            event_id="e_t1_tick_b",
            event_kind=BacktestEventKind.MARKET_DATA_TICK,  # rank 40
            event_timestamp_utc=t1,
            sequence_id=5,
        )
        e_t1_tick_a = SimulationEvent(
            event_id="e_t1_tick_a",
            event_kind=BacktestEventKind.UNDERLYING_BAR,  # rank 40
            event_timestamp_utc=t1,
            sequence_id=3,
        )
        e_t1_pre = SimulationEvent(
            event_id="e_t1_pre",
            event_kind=BacktestEventKind.CALENDAR_PRE_OPEN,  # rank 10
            event_timestamp_utc=t1,
            sequence_id=9,
        )

        res = q.push_batch((e_late, e_t1_val, e_t1_tick_b, e_t1_tick_a, e_t1_pre))
        assert res.enqueued_count == 5

        ordered = q.drain_ordered()
        assert [ev.event_id for ev in ordered] == [
            "e_t1_pre",
            "e_t1_tick_a",
            "e_t1_tick_b",
            "e_t1_val",
            "e_late",
        ]

        # next_sequence_id skips already used manual IDs cleanly
        next_auto = q.next_sequence_id()
        assert next_auto == 2  # 0,1 taken -> 2 free; 3 taken -> next would skip 3

        # Sequence collision mid-batch MUST leave queue untouched (atomic rollback!)
        q_small = DeterministicEventQueue(max_capacity=4)
        e_good = SimulationEvent(
            event_id="e_good",
            event_kind=BacktestEventKind.MARKET_OPEN,
            event_timestamp_utc=t1,
            sequence_id=10,
        )
        e_bad_col = SimulationEvent(
            event_id="e_bad_col",
            event_kind=BacktestEventKind.MARKET_CLOSE,
            event_timestamp_utc=t2,
            sequence_id=10,  # collision inside same batch!
        )
        with pytest.raises(SequenceCollisionError):
            q_small.push_batch((e_good, e_bad_col))
        assert q_small.size == 0

        # Duplicate event_id mid-batch rolls back cleanly under REJECT policy
        e_good2 = SimulationEvent(
            event_id="e_good",
            event_kind=BacktestEventKind.MARKET_CLOSE,
            event_timestamp_utc=t2,
            sequence_id=11,
        )
        with pytest.raises(DuplicateEventError):
            q_small.push_batch((e_good, e_good2))
        assert q_small.size == 0

        # Capacity overflow mid-batch rolls back cleanly
        with pytest.raises(BacktestResourceLimitError):
            q_small.push_batch(
                tuple(
                    SimulationEvent(
                        event_id=f"cap_{i}",
                        event_kind=BacktestEventKind.MARKET_DATA_TICK,
                        event_timestamp_utc=t1,
                        sequence_id=100 + i,
                    )
                    for i in range(5)
                )
            )
        assert q_small.size == 0

        # Past event REJECT vs CLASSIFY_STALE_EVENT and DuplicateEventPolicy.SKIP
        with pytest.raises(ClockRegressionError):
            q_small.push(e_good, reference_clock_utc=t2)
        assert q_small.size == 0

        q_lenient = DeterministicEventQueue(
            duplicate_policy=DuplicateEventPolicy.SKIP,
            past_event_policy=PastEventPolicy.CLASSIFY_STALE_EVENT,
        )
        batch_lenient = q_lenient.push_batch(
            (e_good, e_good2, e_late),
            reference_clock_utc=t2,
        )
        assert batch_lenient.skipped_duplicate_ids == ("e_good",)
        assert batch_lenient.classified_stale_past_ids == ("e_good",)
        assert batch_lenient.enqueued_count == 1
        assert q_lenient.pop().event_id == "e_late"


class TestCausalDataViewAndLookAhead:
    """Adversarial look-ahead suite executed symmetrically over SQLite and JSONL stores."""

    @pytest.mark.parametrize("backend", ["sqlite", "jsonl"])
    def test_causal_visibility_and_metadata_across_backends(
        self, backend: str, tmp_path: Path
    ) -> None:
        repo: HistoricalRepository
        if backend == "sqlite":
            repo = SQLiteHistoricalStore(tmp_path / "causal.db")
        else:
            repo = JsonlHistoricalStore(tmp_path / "causal_jsonl")

        t_clock = _utc(2025, 3, 20, 6, 0, 0, 0)
        t_plus_1us = _utc(2025, 3, 20, 6, 0, 0, 1)
        t_minus_1h = _utc(2025, 3, 20, 5, 0, 0, 0)
        t_plus_10m = _utc(2025, 3, 20, 6, 10, 0, 0)
        t_plus_15m = _utc(2025, 3, 20, 6, 15, 0, 0)

        # Metadata Matrix:
        # 1) c_vis: effective [03:45..09:00), avail 03:45 -> VISIBLE at 06:00
        # 2) c_not_eff: effective [07:00..10:00), avail 03:45 -> INVISIBLE (not yet effective)
        # 3) c_eff_unavail: effective [03:45..09:00), avail 06:10 -> INVISIBLE (unavailable)
        # 4) c_expired: effective [01:00..06:00), avail 01:00 -> INVISIBLE at 06:00 (half-open)
        c_vis = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:VIS",
            eff_from=_utc(2025, 3, 20, 3, 45),
            eff_to=_utc(2025, 3, 20, 9, 0),
            avail_at=_utc(2025, 3, 20, 3, 45),
        )
        c_not_eff = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:NOEFF",
            eff_from=_utc(2025, 3, 20, 7, 0),
            eff_to=_utc(2025, 3, 20, 10, 0),
            avail_at=_utc(2025, 3, 20, 3, 45),
        )
        c_eff_unavail = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:UNAVAIL",
            eff_from=_utc(2025, 3, 20, 3, 45),
            eff_to=_utc(2025, 3, 20, 9, 0),
            avail_at=t_plus_10m,
        )
        c_expired = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:EXP",
            eff_from=_utc(2025, 3, 20, 1, 0),
            eff_to=t_clock,  # half-open: exclusive at exactly t_clock
            avail_at=_utc(2025, 3, 20, 1, 0),
        )
        repo.save_instrument_versions(
            (c_vis.instrument, c_not_eff.instrument, c_eff_unavail.instrument, c_expired.instrument)
        )
        repo.save_option_contracts((c_vis, c_not_eff, c_eff_unavail, c_expired))

        # Quotes covering all causal boundaries + multi-source publication delays:
        q_exact = _quote(
            cid=c_vis.canonical_contract_id,
            obs_ts=t_minus_1h,
            avail_ts=t_clock,
            source="src_exact",
        )
        q_future_1us = _quote(
            cid=c_vis.canonical_contract_id,
            obs_ts=t_minus_1h,
            avail_ts=t_plus_1us,
            source="src_1us",
        )
        q_old_obs_late_avail = _quote(
            cid=c_vis.canonical_contract_id,
            obs_ts=_utc(2025, 3, 20, 4, 0),
            avail_ts=t_plus_15m,
            source="src_delayed",
            bid=None,
            ask=None,
            last_px="115.00",  # BRONZE quote
        )
        q_fast_src = _quote(
            cid=c_vis.canonical_contract_id,
            obs_ts=_utc(2025, 3, 20, 4, 0),
            avail_ts=_utc(2025, 3, 20, 4, 5),
            source="src_fast",
        )
        repo.save_option_quotes((q_exact, q_future_1us, q_old_obs_late_avail, q_fast_src))

        b_vis = _bar(obs_ts=t_minus_1h, avail_ts=t_clock)
        b_fut = _bar(obs_ts=t_clock, avail_ts=t_plus_1us, source="nse_fut")
        repo.save_price_bars((b_vis, b_fut))

        u_vis = _und_obs(obs_ts=t_minus_1h, avail_ts=t_clock)
        u_fut = _und_obs(obs_ts=t_clock, avail_ts=t_plus_1us, source="nse_fut")
        repo.save_underlying_observations((u_vis, u_fut))

        snap_vis = HistoricalOptionChainSnapshot(
            snapshot_id="snap_vis",
            underlying=u_vis,
            quotes=(q_fast_src,),
            observation_timestamp_utc=t_minus_1h,
            available_at_utc=t_clock,
            source="nse_feed_a",
        )
        snap_fut = HistoricalOptionChainSnapshot(
            snapshot_id="snap_fut",
            underlying=u_fut,
            quotes=(q_future_1us,),
            observation_timestamp_utc=t_clock,
            available_at_utc=t_plus_1us,
            source="nse_feed_a",
        )
        repo.save_option_chain_snapshot(snap_vis)
        repo.save_option_chain_snapshot(snap_fut)

        clock = SimulationClock(t_clock)
        view = CausalDataView(repo, clock)

        # 1. Exact at clock -> visible; 1 us later -> invisible; old obs + future avail -> invisible
        quotes = view.get_option_quotes()
        assert {q.provenance.source for q in quotes} == {"src_exact", "src_fast"}

        # 2. Price bars & underlying observations strictly bounded
        bars = view.get_price_bars()
        assert len(bars) == 1 and bars[0] == b_vis
        obs = view.get_underlying_observations()
        assert len(obs) == 1 and obs[0] == u_vis

        # 3. Snapshots: snap_vis visible, snap_fut invisible
        assert view.get_option_chain_snapshot("snap_vis") == snap_vis
        assert view.get_option_chain_snapshot("snap_fut") is None
        assert view.get_option_chain_snapshots() == (snap_vis,)

        # 4. Metadata visibility: BOTH effective validity & availability enforced at repo boundary
        vers = view.get_instrument_versions()
        cons = view.get_option_contracts()
        assert [v.canonical_instrument_id for v in vers] == [c_vis.canonical_contract_id]
        assert [c.canonical_contract_id for c in cons] == [c_vis.canonical_contract_id]

        # 5. Advancing clock to t_plus_1us unlocks 1us-delayed quote/bar/obs/snapshot
        clock.advance_to(t_plus_1us)
        assert len(view.get_option_quotes()) == 3
        assert len(view.get_price_bars()) == 2
        assert view.get_option_chain_snapshot("snap_fut") == snap_fut

        # 6. Advancing to t_plus_15m unlocks delayed metadata c_eff_unavail & delayed BRONZE quote
        clock.advance_to(t_plus_15m)
        assert {v.canonical_instrument_id for v in view.get_instrument_versions()} == {
            c_vis.canonical_contract_id,
            c_eff_unavail.canonical_contract_id,
        }
        assert len(view.get_option_quotes()) == 4
        # Quality grades remain untouched (BRONZE quote preserved cleanly without silent upgrade)
        assert view.get_option_quotes(min_grade=HistoricalDataGrade.GOLD) == (
            q_fast_src,
            q_future_1us,
            q_exact,
        )

        # 7. Future query range / future as_of_utc / oversized lookback rejected strictly
        with pytest.raises(CausalLeakageError):
            view.get_option_quotes(end_utc=_utc(2025, 3, 20, 7, 0))
        with pytest.raises(CausalLeakageError):
            view.get_option_quotes(as_of_utc=_utc(2025, 3, 20, 7, 0))
        with pytest.raises(CausalLeakageError):
            view.get_price_bars(start_utc=_utc(2025, 3, 20, 7, 0))
        with pytest.raises(BacktestResourceLimitError):
            view.get_option_quotes(lookback_seconds=500_000_000)

        # Valid bounded lookback works cleanly
        lb_obs = view.get_underlying_observations(lookback_seconds=3600)
        assert len(lb_obs) == 1 and lb_obs[0] == u_fut

    def test_query_boundary_filtering_is_enforced_inside_repository_before_return(
        self, tmp_path: Path
    ) -> None:
        """Prove CausalDataView pushes clock_utc into repository query filter AND blocks leaks."""
        db_path = tmp_path / "boundary.db"
        store = SQLiteHistoricalStore(db_path)
        t_clock = _utc(2025, 3, 20, 6, 0)
        c_fut = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:FUT",
            eff_from=_utc(2025, 3, 20, 7, 0),
        )
        store.save_option_contracts((c_fut,))
        q_fut = _quote(
            cid=c_fut.canonical_contract_id,
            obs_ts=t_clock,
            avail_ts=_utc(2025, 3, 20, 6, 5),
        )
        store.save_option_quotes((q_fut,))

        recorded_filters: list[HistoricalQueryFilter | None] = []

        class _SpySQLiteStore(SQLiteHistoricalStore):
            def query_option_quotes(
                self, query: HistoricalQueryFilter | None = None
            ) -> tuple[HistoricalOptionQuote, ...]:
                recorded_filters.append(query)
                return super().query_option_quotes(query)

            def query_option_contracts(
                self, query: HistoricalQueryFilter | None = None
            ) -> tuple[HistoricalOptionContract, ...]:
                recorded_filters.append(query)
                return super().query_option_contracts(query)

        spy = _SpySQLiteStore(db_path)
        view = CausalDataView(spy, SimulationClock(t_clock))
        assert view.get_option_quotes() == ()
        assert view.get_option_contracts() == ()
        assert len(recorded_filters) == 2
        assert all(flt is not None and flt.clock_utc == t_clock for flt in recorded_filters)

        # Defense-in-depth: even if broken repo leaks a future record, CausalDataView raises
        class _LeakySQLiteStore(SQLiteHistoricalStore):
            def query_option_quotes(
                self, _query: HistoricalQueryFilter | None = None
            ) -> tuple[HistoricalOptionQuote, ...]:
                return (q_fut,)

        leaky_view = CausalDataView(_LeakySQLiteStore(db_path), SimulationClock(t_clock))
        with pytest.raises(CausalLeakageError):
            leaky_view.get_option_quotes()

    def test_existing_v1_sqlite_schema_upgrades_causal_columns_cleanly(
        self, tmp_path: Path
    ) -> None:
        """Simulate opening an existing pre-10.4 v1 SQLite file without avail_ts_us columns."""
        db_file = tmp_path / "legacy_v1.db"
        with sqlite3.connect(db_file) as conn:
            conn.executescript(
                """
                CREATE TABLE schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at_utc TEXT NOT NULL,
                    description TEXT NOT NULL
                );
                INSERT INTO schema_migrations VALUES (1, '2025-01-01T00:00:00+00:00', 'v1');
                CREATE TABLE instrument_versions (
                    canonical_instrument_id TEXT PRIMARY KEY,
                    underlying_id TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    segment TEXT NOT NULL,
                    instrument_kind TEXT NOT NULL,
                    trading_symbol TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    status TEXT NOT NULL,
                    eff_from_us INTEGER NOT NULL,
                    eff_to_us INTEGER,
                    source_provider TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE option_contracts (
                    canonical_contract_id TEXT PRIMARY KEY,
                    underlying_instrument_id TEXT NOT NULL,
                    option_type TEXT NOT NULL,
                    strike_price TEXT NOT NULL,
                    expiration_date TEXT NOT NULL,
                    settlement_type TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    eff_from_us INTEGER NOT NULL,
                    source_provider TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            conn.commit()
        upgraded = SQLiteHistoricalStore(db_file)
        assert upgraded.current_schema_version_number() == 1
        c1 = _contract()
        assert upgraded.save_option_contracts((c1,)).inserted_count == 1
        view = CausalDataView(upgraded, SimulationClock(_utc(2025, 3, 20, 6, 0)))
        assert view.get_option_contracts() == (c1,)


class TestReplayCoordinatorAndDeterminism:
    """Test deterministic offline replay, permutations, failure handling & bounds."""

    def test_sqlite_jsonl_replay_parity_repeated_runs_and_permutations(
        self, tmp_path: Path
    ) -> None:
        sq = SQLiteHistoricalStore(tmp_path / "replay.db")
        jl = JsonlHistoricalStore(tmp_path / "replay_jsonl")
        c1 = _contract(eff_from=_utc(2025, 3, 20, 3, 45))
        q1 = _quote(obs_ts=_utc(2025, 3, 20, 4, 0), avail_ts=_utc(2025, 3, 20, 4, 0))
        q2 = _quote(obs_ts=_utc(2025, 3, 20, 5, 0), avail_ts=_utc(2025, 3, 20, 5, 0))
        b1 = _bar(obs_ts=_utc(2025, 3, 20, 4, 30), avail_ts=_utc(2025, 3, 20, 4, 30))

        for repo in (sq, jl):
            repo.save_instrument_versions((c1.instrument,))
            repo.save_option_contracts((c1,))
            repo.save_option_quotes((q1, q2))
            repo.save_price_bars((b1,))

        base_events = [
            SimulationEvent(
                event_id=f"ev_{idx}",
                event_kind=kind,
                event_timestamp_utc=ts,
                sequence_id=idx,
                payload={"idx": idx, "tag": kind.value},
            )
            for idx, (ts, kind) in enumerate(
                [
                    (_utc(2025, 3, 20, 3, 45), BacktestEventKind.CALENDAR_PRE_OPEN),
                    (_utc(2025, 3, 20, 3, 45), BacktestEventKind.MARKET_OPEN),
                    (_utc(2025, 3, 20, 4, 0), BacktestEventKind.MARKET_DATA_TICK),
                    (_utc(2025, 3, 20, 4, 0), BacktestEventKind.MARGIN_OR_RISK_CHECK),
                    (_utc(2025, 3, 20, 4, 30), BacktestEventKind.UNDERLYING_BAR),
                    (_utc(2025, 3, 20, 5, 0), BacktestEventKind.MARKET_DATA_TICK),
                    (_utc(2025, 3, 20, 5, 0), BacktestEventKind.VALUATION_MARK),
                    (_utc(2025, 3, 20, 5, 30), BacktestEventKind.MARKET_CLOSE),
                    (_utc(2025, 3, 20, 6, 0), BacktestEventKind.RISK_FORECAST_AUDIT),  # beyond end
                ]
            )
        ]

        cfg = ReplayConfig(
            run_id="determinism_test",
            start_utc=_utc(2025, 3, 20, 3, 45),
            end_utc=_utc(2025, 3, 20, 5, 30),
        )

        def _run_once(repo: HistoricalRepository, evs: Sequence[SimulationEvent]) -> Any:
            observed_snapshots: list[tuple[str, datetime, int]] = []

            def _handler(ev: SimulationEvent, cv: CausalDataView) -> None:
                assert cv.current_clock_utc == ev.event_timestamp_utc
                visible_q = cv.get_option_quotes()
                observed_snapshots.append((ev.event_id, cv.current_clock_utc, len(visible_q)))

            coord = ReplayCoordinator(repo, cfg)
            trace = coord.run(evs, handler=_handler)
            return trace, observed_snapshots

        trace_sq, snaps_sq = _run_once(sq, base_events)
        trace_jl, snaps_jl = _run_once(jl, base_events)
        assert trace_sq == trace_jl
        assert trace_sq.trace_sha256 == trace_jl.trace_sha256
        assert snaps_sq == snaps_jl
        assert trace_sq.dispatched_count == 8
        assert trace_sq.skipped_beyond_end_count == 1
        assert snaps_sq == [
            ("ev_0", _utc(2025, 3, 20, 3, 45), 0),
            ("ev_1", _utc(2025, 3, 20, 3, 45), 0),
            ("ev_2", _utc(2025, 3, 20, 4, 0), 1),
            ("ev_3", _utc(2025, 3, 20, 4, 0), 1),
            ("ev_4", _utc(2025, 3, 20, 4, 30), 1),
            ("ev_5", _utc(2025, 3, 20, 5, 0), 2),
            ("ev_6", _utc(2025, 3, 20, 5, 0), 2),
            ("ev_7", _utc(2025, 3, 20, 5, 30), 2),
        ]

        # 5 seeded random permutations of the identical stream must produce identical traces
        rng = random.Random(20261221)
        for _ in range(5):
            shuffled = list(base_events)
            rng.shuffle(shuffled)
            trace_perm, snaps_perm = _run_once(sq, shuffled)
            assert trace_perm == trace_sq
            assert snaps_perm == snaps_sq

    def test_replay_guards_reentrancy_handler_error_and_limits(self, tmp_path: Path) -> None:
        sq = SQLiteHistoricalStore(tmp_path / "guards.db")
        t0 = _utc(2025, 3, 20, 4, 0)
        ev = SimulationEvent(
            event_id="ev_1",
            event_kind=BacktestEventKind.MARKET_OPEN,
            event_timestamp_utc=t0,
            sequence_id=0,
        )
        cfg = ReplayConfig(
            run_id="guard_run",
            start_utc=t0,
            end_utc=_utc(2025, 3, 20, 5, 0),
            max_events=2,
        )
        coord = ReplayCoordinator(sq, cfg)

        # Re-entrant run() and reset() inside handler blocked strictly
        def _reentrant_handler(_ev: SimulationEvent, _cv: CausalDataView) -> None:
            coord.run((ev,), handler=lambda _e, _c: None)

        with pytest.raises(ReentrantDispatchError):
            coord.run((ev,), handler=_reentrant_handler)

        # Handler failure wraps cleanly without swallowing exceptions
        def _boom(_ev: SimulationEvent, _cv: CausalDataView) -> None:
            raise RuntimeError("boom")

        with pytest.raises(EventDispatchError):
            coord.run((ev,), handler=_boom)

        # Exceeding max_events rejected
        too_many = tuple(
            SimulationEvent(
                event_id=f"m_{i}",
                event_kind=BacktestEventKind.MARKET_DATA_TICK,
                event_timestamp_utc=t0,
                sequence_id=i,
            )
            for i in range(3)
        )
        with pytest.raises(BacktestResourceLimitError):
            coord.run(too_many, handler=lambda _e, _c: None)

        # Stale past replay classification + duplicate skip policy
        cfg_lenient = ReplayConfig(
            run_id="lenient_run",
            start_utc=_utc(2025, 3, 20, 4, 30),
            end_utc=_utc(2025, 3, 20, 5, 0),
            duplicate_policy=DuplicateEventPolicy.SKIP,
            past_event_policy=PastEventPolicy.CLASSIFY_STALE_EVENT,
        )
        coord_lenient = ReplayCoordinator(sq, cfg_lenient)
        ev_dup = SimulationEvent(
            event_id="ev_1",
            event_kind=BacktestEventKind.MARKET_OPEN,
            event_timestamp_utc=_utc(2025, 3, 20, 4, 45),
            sequence_id=1,
        )
        trace_lenient = coord_lenient.run((ev, ev_dup), handler=lambda _e, _c: None)
        assert trace_lenient.classified_stale_past_count == 1
        assert trace_lenient.skipped_duplicate_count == 1
        assert trace_lenient.dispatched_count == 0
        assert [e.status for e in trace_lenient.entries] == [
            EventDispatchStatus.CLASSIFIED_STALE_PAST,
            EventDispatchStatus.SKIPPED_DUPLICATE,
        ]

        # Closed store propagates HistoricalStorageError cleanly without masking
        sq_disk = SQLiteHistoricalStore(tmp_path / "closed.db")
        sq_disk.close()
        closed_coord = ReplayCoordinator(sq_disk, cfg)
        with pytest.raises(EventDispatchError) as exc_info:
            closed_coord.run((ev,), handler=lambda _e, cv: cv.get_option_quotes())
        assert isinstance(exc_info.value.__cause__, HistoricalStorageError)
        assert issubclass(ReplayError, Exception)

    def test_audit1_permutation_invariance_lenient_policies_and_edge_validators(
        self, tmp_path: Path
    ) -> None:
        sq = SQLiteHistoricalStore(tmp_path / "audit1.db")
        t0 = _utc(2025, 3, 20, 5, 0)
        stale_1 = SimulationEvent(
            event_id="stale_1",
            event_kind="MARKET_OPEN",  # type: ignore[arg-type]
            event_timestamp_utc=_utc(2025, 3, 20, 4, 0),
            sequence_id=0,
        )
        stale_2 = SimulationEvent(
            event_id="stale_2",
            event_kind=BacktestEventKind.CALENDAR_PRE_OPEN,
            event_timestamp_utc=_utc(2025, 3, 20, 4, 30),
            sequence_id=1,
            payload={"nested": {"k": Decimal("10.50")}},
        )
        with pytest.raises(TypeError):
            stale_2.payload["nested"]["k"] = Decimal("99")

        live_a = SimulationEvent(
            event_id="dup_x",
            event_kind=BacktestEventKind.UNDERLYING_BAR,
            event_timestamp_utc=t0,
            sequence_id=2,
        )
        live_b = SimulationEvent(
            event_id="dup_x",
            event_kind=BacktestEventKind.UNDERLYING_BAR,
            event_timestamp_utc=_utc(2025, 3, 20, 5, 10),
            sequence_id=3,
        )
        cfg = ReplayConfig(
            run_id="perm_lenient",
            start_utc=t0,
            end_utc=_utc(2025, 3, 20, 6, 0),
            duplicate_policy="SKIP",  # type: ignore[arg-type]
            past_event_policy="CLASSIFY_STALE_EVENT",  # type: ignore[arg-type]
        )
        coord = ReplayCoordinator(sq, cfg)
        tr_fwd = coord.run((stale_1, stale_2, live_a, live_b), handler=lambda _e, _c: None)
        tr_rev = coord.run((live_b, stale_2, live_a, stale_1), handler=lambda _e, _c: None)
        assert tr_fwd == tr_rev
        assert tr_fwd.trace_sha256 == tr_rev.trace_sha256

        # Invalid ReplayConfig end < start + invalid CausalDataView empty filters & past as_of_utc
        with pytest.raises(ValidationError):
            ReplayConfig(
                run_id="bad_win",
                start_utc=_utc(2025, 3, 20, 6, 0),
                end_utc=_utc(2025, 3, 20, 5, 0),
            )
        view = CausalDataView(sq, SimulationClock(t0))
        with pytest.raises(BacktestValidationError):
            view.get_option_quotes(sources=())
        with pytest.raises(BacktestValidationError):
            view.get_option_quotes(start_utc=_utc(2025, 3, 20, 4, 0), lookback_seconds=60)
        with pytest.raises(BacktestValidationError):
            view.get_option_quotes(
                start_utc=_utc(2025, 3, 20, 4, 30), end_utc=_utc(2025, 3, 20, 4, 0)
            )
        with pytest.raises(BacktestValidationError):
            view.get_option_quotes(min_grade=HistoricalDataGrade.REJECTED)
        # Historical as_of_utc <= clock_utc is permitted causally
        assert view.get_option_quotes(as_of_utc=_utc(2025, 3, 20, 4, 0)) == ()

        # Ensure BacktestValidationError constant stays imported cleanly
        assert issubclass(BacktestValidationError, Exception)

    def test_audit2_near_epoch_lookback_roundtrips_and_all_leaky_repo_guards(
        self, tmp_path: Path
    ) -> None:
        """Audit 2: near-1970 lookback clamping, all leaky repo post-guards, & JSON roundtrip."""
        db_path = tmp_path / "audit2_leak.db"
        store = SQLiteHistoricalStore(db_path)
        clock_1971 = _utc(1971, 6, 1, 10, 0)
        view_1971 = CausalDataView(store, SimulationClock(clock_1971))
        # 10-year lookback from 1971 clamps cleanly to 1970-01-01 instead of failing < 1970 bound
        assert view_1971.get_option_quotes(lookback_seconds=10 * 365 * 86_400) == ()

        # Test listed_at_utc & future-leaking buggy repository defense on EVERY endpoint
        t_clock = _utc(2025, 3, 20, 6, 0)
        future_ts = _utc(2025, 3, 20, 6, 1)
        c_ok = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:LATE",
            eff_from=t_clock,
            avail_at=t_clock,
        )
        c_future = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:FUTCON",
            eff_from=future_ts,
        )
        b_fut = _bar(obs_ts=t_clock, avail_ts=future_ts)
        u_fut = _und_obs(obs_ts=t_clock, avail_ts=future_ts)
        q_fut = _quote(cid=c_ok.canonical_contract_id, obs_ts=t_clock, avail_ts=future_ts)
        snap_fut = HistoricalOptionChainSnapshot(
            snapshot_id="fut_snap",
            underlying=u_fut,
            quotes=(q_fut,),
            observation_timestamp_utc=t_clock,
            available_at_utc=future_ts,
            source="nse_feed_a",
        )

        class _AllLeakyStore(SQLiteHistoricalStore):
            def query_price_bars(
                self, _query: HistoricalQueryFilter | None = None
            ) -> tuple[HistoricalPriceBar, ...]:
                return (b_fut,)

            def query_underlying_observations(
                self, _query: HistoricalQueryFilter | None = None
            ) -> tuple[HistoricalUnderlyingObservation, ...]:
                return (u_fut,)

            def get_option_chain_snapshot(
                self, _snapshot_id: str, *, clock_utc: datetime | None = None
            ) -> HistoricalOptionChainSnapshot | None:
                _ = clock_utc
                return snap_fut

            def query_option_chain_snapshots(
                self, _query: HistoricalQueryFilter | None = None
            ) -> tuple[HistoricalOptionChainSnapshot, ...]:
                return (snap_fut,)

            def query_instrument_versions(
                self, _query: HistoricalQueryFilter | None = None
            ) -> tuple[HistoricalInstrumentVersion, ...]:
                return (c_future.instrument,)

            def query_option_contracts(
                self, _query: HistoricalQueryFilter | None = None
            ) -> tuple[HistoricalOptionContract, ...]:
                return (c_future,)

        leaky = CausalDataView(_AllLeakyStore(db_path), SimulationClock(t_clock))
        with pytest.raises(CausalLeakageError):
            leaky.get_price_bars()
        with pytest.raises(CausalLeakageError):
            leaky.get_underlying_observations()
        with pytest.raises(CausalLeakageError):
            leaky.get_option_chain_snapshot("fut_snap")
        with pytest.raises(CausalLeakageError):
            leaky.get_option_chain_snapshots()
        with pytest.raises(CausalLeakageError):
            leaky.get_instrument_versions()
        with pytest.raises(CausalLeakageError):
            leaky.get_option_contracts()

        # Verify no public repository escape hatch exists on CausalDataView or Coordinator
        assert not hasattr(leaky, "repository")
        coord = ReplayCoordinator(
            store, ReplayConfig(run_id="r", start_utc=t_clock, end_utc=future_ts)
        )
        assert not hasattr(coord, "repository")

        # Validate invalid constructors & reentrant reset
        bad_repo: Any = object()
        with pytest.raises(BacktestValidationError):
            CausalDataView(bad_repo, SimulationClock(t_clock))
        with pytest.raises(BacktestValidationError):
            ReplayCoordinator(
                bad_repo, ReplayConfig(run_id="r2", start_utc=t_clock, end_utc=future_ts)
            )

        def _reset_inside(_ev: SimulationEvent, _cv: CausalDataView) -> None:
            coord.reset()

        ev_re = SimulationEvent(
            event_id="ev_reset_re",
            event_kind=BacktestEventKind.MARKET_OPEN,
            event_timestamp_utc=t_clock,
            sequence_id=0,
        )
        with pytest.raises(ReentrantDispatchError):
            coord.run((ev_re,), handler=_reset_inside)

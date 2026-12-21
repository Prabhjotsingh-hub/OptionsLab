# OptionsLab — Phase 10.4 Event Engine, Simulation Clock & CausalDataView Design Report

**Baseline Commit:** `9162cb40cbb42462f96cf2bcd3845877e70f247a` (`master == origin/main`, clean working tree)  
**Verified Baseline Checks:** `ruff check .`, `ruff format --check .` (`168 files`), `mypy .`, `mypy --strict .` (`140 source files`), `pytest` (`888 passed`, `87%` combined `core` + `market_data` branch coverage).  
**Scope:** Deterministic Event Engine, Monotonic UTC Simulation Clock, CausalDataView, Offline Replay Coordinator, and minimal backward-compatible repository query-boundary causality extensions (`market_data/historical/`). Zero live trading, strategy signals, execution simulation, or portfolio accounting (deferred to Phases 10.5+).

---

## 1. Entry Audit Summary

Inspection of existing source modules and docs confirmed:
- `backtesting/` does not yet exist; `pyproject.toml` contains no numerical/database external packages (`numpy`, `scipy`, `pandas`, `sqlalchemy` absent), preserving strict stdlib + Pydantic v2 boundaries.
- `core/` (`payoff.py`, `strategy_payoff.py`, `pricing.py`, `greeks.py`, `volatility.py`, `risk.py`, `portfolio_risk.py`) remains completely untouched.
- `market_data/historical/` implements `HistoricalRepository` (`SQLiteHistoricalStore` + `JsonlHistoricalStore`) with `clock_utc` (`available_at_utc <= clock_utc`) filtering on `query_option_quotes`, `query_price_bars`, `query_underlying_observations`, and `get_option_chain_snapshot`.
- **Gap Identified at Repository Boundary:** `query_instrument_versions` and `query_option_contracts` in both `SQLiteHistoricalStore` and `JsonlHistoricalStore` currently ignore `HistoricalQueryFilter.clock_utc`, and `HistoricalInstrumentVersion` lacks an optional publication availability timestamp (`available_at_utc`) separate from `effective_from_utc`. Furthermore, `HistoricalRepository` exposes `get_option_chain_snapshot(snapshot_id)` but lacks a multi-snapshot causal query `query_option_chain_snapshots(query)`.

---

## 2. Package Architecture & Module Layout

Create `backtesting/` and `backtesting/events/` cleanly outside `core/`:

| Module | Primary Symbols & Responsibilities |
| :--- | :--- |
| `backtesting/__init__.py` | Re-exports complete Phase 10.4 public event engine, clock, `CausalDataView`, replay, and bounds API via sorted unique `__all__`. |
| `backtesting/events/__init__.py` | Barrel export module for `backtesting.events` subpackage. |
| `backtesting/events/enums.py` | `BacktestEventKind`, `DuplicateEventPolicy`, `PastEventPolicy`, `EventDispatchStatus`, and `DEFAULT_EVENT_PRIORITY_RANKS` (`10..100` tiers matching Phase 10.1 spec). |
| `backtesting/events/exceptions.py` | `BacktestError`, `BacktestValidationError`, `EventQueueError`, `DuplicateEventError`, `SequenceCollisionError`, `ClockRegressionError`, `CausalLeakageError`, `ReplayError`, `ReentrantDispatchError`, `EventDispatchError`, `BacktestResourceLimitError`. |
| `backtesting/events/_common.py` | Explicit resource constants (`MAX_EVENT_QUEUE_SIZE = 100_000`, `MAX_EVENT_BATCH_SIZE = 25_000`, `MAX_EVENT_PAYLOAD_BYTES = 65_536`, `MAX_REPLAY_EVENTS = 250_000`, `MAX_CAUSAL_QUERY_LIMIT = 25_000`, `MAX_LOOKBACK_WINDOW_SECONDS = 316_224_000`), UTC bounds, strict `float` ban in payloads, deep-freeze helpers, and canonical SHA-256 hashing. |
| `backtesting/events/models.py` | Frozen `SimulationEvent`, `QueueBatchResult`, `ReplayTraceEntry`, `ReplayTrace`, and `ReplayConfig` (`extra="forbid"`, immutable deep-frozen payloads). |
| `backtesting/events/clock.py` | Monotonic `SimulationClock` initialized strictly with explicit `start_utc`, supporting `advance_to()` (non-decreasing only), `reset()`, and zero `datetime.now()` calls. |
| `backtesting/events/queue.py` | `DeterministicEventQueue` backed by `(event_timestamp_utc, priority_rank, sequence_id)` min-heap, strict `sequence_id` uniqueness, atomic `push_batch()`, explicit duplicate/past policies, and capacity bounds. |
| `backtesting/events/causal_view.py` | `CausalDataView` read-only proxy enforcing `available_at_utc <= simulation_clock_utc` (plus effective-date validity for metadata) strictly via repository query boundaries, rejecting future lookback/range requests with `CausalLeakageError`. |
| `backtesting/events/replay.py` | `ReplayCoordinator` & `EventHandler` protocol managing fixed offline event streams, monotonic clock stepping, anti-reentrancy and anti-double-dispatch guards, failure propagation, and deterministic canonical `ReplayTrace`. |

---

## 3. Event Ordering, Queue & Monotonic Clock Design

### 3.1 Deterministic Ordering Key
Every event orders exclusively on:
$$\text{ordering\_key}(e) = (e.\text{event\_timestamp\_utc},\; e.\text{priority\_rank},\; e.\text{sequence\_id})$$

- **Equal-Timestamp Priority Tiers (`DEFAULT_EVENT_PRIORITY_RANKS`):**
  - `10`: `CALENDAR_PRE_OPEN`
  - `20`: `CORPORATE_ACTION`
  - `30`: `MARKET_OPEN`
  - `40`: `MARKET_DATA_TICK`, `UNDERLYING_BAR`, `OPTION_CHAIN_SNAPSHOT`
  - `50`: `MARGIN_OR_RISK_CHECK`
  - `60`: `ORDER_FILL`, `ORDER_PARTIAL_FILL`, `ORDER_REJECT`
  - `70`: `STRATEGY_SIGNAL`
  - `80`: `MARKET_CLOSE`
  - `90`: `EXPIRY_SETTLEMENT`
  - `95`: `VALUATION_MARK`
  - `100`: `RISK_FORECAST_AUDIT`
- **Tie-Breaking & Collision Prevention:** Python `heapq` compares `(event_timestamp_utc, priority_rank, sequence_id)` tuples. Because `DeterministicEventQueue` enforces strict `sequence_id` uniqueness across every enqueued/dispatched event (`SequenceCollisionError`), tuple comparison never reaches an object reference, `id()`, hash order, or random tie-breaker.
- **Duplicate `event_id` & Past-Event Semantics:**
  - `DuplicateEventPolicy`: `REJECT` (default — raises `DuplicateEventError` atomically before queue mutation) or `SKIP` (explicitly skipped and recorded without mutation).
  - `PastEventPolicy` relative to current `clock_utc` at `push` / `push_batch`: `REJECT` (default — raises `ClockRegressionError`) or `CLASSIFY_STALE_EVENT` (classified cleanly without executing out-of-order and recorded in batch/trace metadata).
- **Batch Atomicity:** `push_batch()` validates size, capacity, types, duplicates, `sequence_id` collisions, and past-event constraints across the entire batch *before* mutating `_heap`, `_seen_event_ids`, or `_seen_sequence_ids`.

### 3.2 Simulation Clock
- Constructed strictly with explicit timezone-aware bounded `start_utc` (no `datetime.now()` anywhere in `clock.py`).
- `advance_to(target_utc)` advances `current_utc` monotonically:
  - `target_utc == current_utc`: permitted cleanly for multi-tier same-timestamp events.
  - `target_utc > current_utc`: advances clock and increments transition counter.
  - `target_utc < current_utc`: raises `ClockRegressionError`.
- `reset()` deterministically restores `current_utc = start_utc`, `advance_count = 0`.

---

## 4. Minimal Repository Upgrades & CausalDataView Threat Model

### 4.1 Backward-Compatible `market_data/historical/` Extensions
1. **`HistoricalInstrumentVersion` (`instruments.py`):** Add optional `available_at_utc: datetime | None = None`, property `effective_available_at_utc -> available_at_utc or effective_from_utc`, and `is_visible_at(clock_utc)` requiring both `effective_from_utc <= clock_utc < effective_to_utc` and `effective_available_at_utc <= clock_utc`. Add `effective_available_at_utc` & `is_visible_at(clock_utc)` (checking `listed_at_utc <= clock_utc` as well) on `HistoricalOptionContract` (`contracts.py`).
2. **Query-Boundary Filtering (`sqlite_store.py`, `jsonl_store.py`, `storage.py`):**
   - Preserve `SQLITE_SCHEMA_VERSION = 1` (`"1.0.0"`) cleanly while adding `avail_ts_us` on `instrument_versions` and `(eff_to_us, avail_ts_us)` on `option_contracts` (with idempotent `ALTER TABLE` backfill for any existing v1 file).
   - When `HistoricalQueryFilter.clock_utc` is supplied:
     - `query_instrument_versions(f)` and `query_option_contracts(f)` filter at the SQL `WHERE` / JSONL stream boundary for both `eff_from_us <= clock_us AND (eff_to_us IS NULL OR eff_to_us > clock_us)` and `avail_ts_us <= clock_us` (plus `listed_at_utc <= clock_utc` on contracts).
   - Add `query_option_chain_snapshots(f)` to `HistoricalRepository`, `SQLiteHistoricalStore`, and `JsonlHistoricalStore` enforcing `avail_ts_us <= clock_us` in SQL/JSONL queries.

### 4.2 Causal Threat Model & Residual Limitations
- **Threats Addressed:** Delayed publication timestamps (`observation_timestamp_utc < available_at_utc`), `1 µs` future availability spikes, pre-effective metadata revisions, post-effective expired/superseded revisions (`effective_to_utc <= clock_utc`), effective-but-not-yet-published circulars (`effective_from_utc <= clock_utc < available_at_utc`), multi-source asynchronous publication lags, and unrestricted query-window attempts (`end_utc > clock_utc`).
- **Explicit Honest Limitation:** Lookahead bias cannot be proven structurally impossible for upstream data where a data vendor sets an inaccurate `available_at_utc` earlier than real historical publication, or if consumer code retains mutable references outside `CausalDataView` or passes future information inside event payloads. `CausalDataView` guarantees zero future release relative to stored `available_at_utc`, `[effective_from_utc, effective_to_utc)`, and `listed_at_utc` timestamps.

---

## 5. Offline Replay & Bounded Trace Verification Plan
- `ReplayCoordinator.run()` enforces bounded event count (`<= max_events <= MAX_REPLAY_EVENTS`), non-reentrant execution (`ReentrantDispatchError`), anti-double-dispatch tracking (`_dispatched_event_ids`), and monotonic clock stepping.
- Handlers receive `(event, causal_view)` where `causal_view` binds dynamically to the active `SimulationClock` without exposing private `_repository` handles cleanly.
- Verified end-to-end across both `SQLiteHistoricalStore` and `JsonlHistoricalStore`, seeded randomized permutations (proving canonical `ReplayTrace.trace_sha256` invariance), repeated runs, and adversarial lookahead injection suites.

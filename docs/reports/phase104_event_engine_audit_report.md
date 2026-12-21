# OptionsLab — Phase 10.4 Deterministic Event Engine, Simulation Clock & CausalDataView Audit Report

**Stage:** Phase 10.4  
**Baseline Commit:** `9162cb40cbb42462f96cf2bcd3845877e70f247a` (`master == origin/main`)  
**Scope:** `backtesting/__init__.py`, `backtesting/events/` (`__init__.py`, `enums.py`, `exceptions.py`, `_common.py`, `models.py`, `clock.py`, `queue.py`, `causal_view.py`, `replay.py`), minimal backward-compatible query-boundary extensions in `market_data/historical/`, Phase 10.4 documentation, and `tests/unit/test_backtesting_event_engine.py`.

---

## 1. Independent Audit #1

Inspected actual source files across `backtesting/events/` and `market_data/historical/` covering event ordering, queue batch atomicity, payload immutability, clock monotonicity, metadata visibility (`[effective_from_utc, effective_to_utc)` + `available_at_utc`), replay guards, and SQLite/JSONL parity.

| ID | Severity | Location | Finding | Remediation & Regression Coverage |
| :-: | :-: | :--- | :--- | :--- |
| **A1-H01** | **High** | `backtesting/events/replay.py` | Under `DuplicateEventPolicy.SKIP` or `PastEventPolicy.CLASSIFY_STALE_EVENT`, permuting input events altered the sequence in which `stale_past_events` and skipped duplicate `event_id`s were recorded into `ReplayTrace.entries` (breaking permutation invariance of `trace_sha256`). | Validated item types cleanly first, then sorted `events` canonically by `ev.ordering_key` before `push_batch()` and sorted `stale_past_events` deterministically. Verified with `test_audit1_permutation_invariance_lenient_policies_and_edge_validators`. |
| **A1-M01** | **Medium** | `backtesting/events/models.py` | Pydantic v2 `Mapping` coercion re-copied the `MappingProxyType` returned by `mode="before"` `_val_payload` into a mutable Python `dict`, allowing `ev.payload["k"] = ...` mutation at runtime. | Added `mode="after"` `_freeze_payload_after()` using recursive `freeze_payload_value()`, enforcing read-only `MappingProxyType` at all nested dictionary levels. Verified `TypeError` on outer and inner mutation attempts. |
| **A1-M02** | **Medium** | `backtesting/events/causal_view.py` | Empty filter sequences (`sources=()` / `grades=()`) or invalid `min_grade=REJECTED` surfaced raw `HistoricalValidationError` rather than domain-consistent `BacktestValidationError`. | Centralized filter construction into `_build_query_filter()` translating empty sequence / `HistoricalValidationError` into `BacktestValidationError`. |
| **A1-L01** | **Low** | `backtesting/events/replay.py` | `EventHandler.__call__(self, event, causal_view)` without positional-only `/` triggered strict mypy arg-name mismatches for standard `Callable[[SimulationEvent, CausalDataView], None]` handlers. | Changed signature to `def __call__(self, event: SimulationEvent, causal_view: CausalDataView, /) -> None:` in `replay.py`. |

---

## 2. Independent Audit #2

Performed a second independent code review from fresh adversarial angles (epoch boundary lookback arithmetic, all six repository defensive post-condition paths, accidental public repository attribute leakage, constructor validation, and re-entrant reset guards) after Audit #1 remediation:

| ID | Severity | Location | Finding | Remediation & Regression Coverage |
| :-: | :-: | :--- | :--- | :--- |
| **A2-M01** | **Medium** | `backtesting/events/causal_view.py` | Valid `lookback_seconds <= MAX_LOOKBACK_WINDOW_SECONDS` near the lower epoch bound (e.g., 10-year lookback from `1971`) computed `start_utc < 1970-01-01`, failing `HistoricalQueryFilter` bounds unnecessarily instead of clamping safely to `1970-01-01T00:00:00+00:00`. | Clamped lookback window start via `max(datetime(1970, 1, 1, tzinfo=UTC), effective_clock - timedelta(seconds=lb_secs))`. Verified cleanly in `test_audit2_near_epoch_lookback_roundtrips_and_all_leaky_repo_guards`. |
| **A2-L01** | **Low** | `tests/unit/test_backtesting_event_engine.py` | Defensive `CausalLeakageError` post-guards on `get_price_bars`, `get_underlying_observations`, `get_option_chain_snapshot`, `get_option_chain_snapshots`, `get_instrument_versions`, `get_option_contracts`, and public `.repository` absence had not been individually exercised via leaky repository doubles. | Added explicit `_AllLeakyStore` endpoint checks, `.repository` absence assertions, invalid constructor checks, and re-entrant `reset()` tests (`41/41` historical + event tests pass cleanly, `83%` combined branch coverage across `backtesting` + `market_data.historical`). |

- **Audit #2 Final Verdict:** **Zero unresolved Critical, High, Medium, or Low findings.**

---

## 3. Repository Compatibility & Architectural Guarantees Verified
- `SQLiteHistoricalStore` retains `SQLITE_SCHEMA_VERSION = 1` (`"1.0.0"`) cleanly while seamlessly adding & backfilling indexed metadata causal columns (`avail_ts_us`, `eff_to_us`, `listed_at_us`) on both fresh and existing v1 SQLite files.
- `core/` (`ADR-003`), Phase 1–9 engines, `pyproject.toml`, and Phase 10.2–10.3 public contracts remain completely preserved.
- AST inspection guarantees zero `float` literals, zero `datetime.now()` wall-clock calls, zero `random` imports, and zero network/database/dataframe libraries inside `backtesting/`.
- Phase 10.5 (execution/fees) was **not** started.

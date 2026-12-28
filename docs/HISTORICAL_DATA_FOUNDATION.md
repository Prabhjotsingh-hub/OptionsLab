# OptionsLab Phase 13.2 — Historical Data Foundation Architecture

**Document Status:** Phase 13.2 Deliverable
**Baseline:** Phase 13.1 (`bcd424eda3cc3fa8e30cc856059a3b8edc12c4a1`)
**Implementation Package:** [`market_data/foundation/`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/__init__.py)

---

## 1. Purpose and Scope Boundaries

Phase 13.2 implements the foundational historical market-data infrastructure defined in [PHASE_13_DATA_ARCHITECTURE.md](file:///C:/Users/Hp/OptionsLab/docs/PHASE_13_DATA_ARCHITECTURE.md) cleanly inside a dedicated additive subpackage: [`market_data/foundation/`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/__init__.py).

Strict Phase 13.2 boundaries:

- **Completed Phases 1–12 Unmodified:** `core/`, `config/`, `app/`, `backtesting/`, `ml/`, `strategy/`, and existing modules in `market_data/*.py`, `market_data/providers/*.py`, and `market_data/historical/*.py` were not modified.
- **Layering Direction Preserved:** `market_data/foundation/` imports only `core/` and `market_data/` (never `backtesting/`, `ml/`, `strategy/`, or `app/`). The bridge from [`VersionedTransactionFeeRecord`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/models.py) to `backtesting.execution.fees.VersionedFeeSchedule` outputs a plain dictionary via `to_backtest_schedule_dict()` so callers in higher layers construct fee schedules without downward dependency violations.
- **No Fabricated Official CSV Parsers:** Raw parsers are implemented ONLY for formats inspected in the repository (`NSE_FO_LEGACY_CSV`, `NSE_FO_UDIFF_CSV`, `UPSTOX_BOD_JSON`). Formats lacking an inspected official CSV sample in the repository (`NSE_CM_EOD_UNVERIFIED`, `INDIA_VIX_UNVERIFIED`, `RBI_FBIL_RATE_UNVERIFIED`, `NSE_CIRCULAR_UNVERIFIED`) fail closed with [`UnverifiedSourceFormatError`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/exceptions.py). Strongly typed canonical JSON manifest ingestion (`CANONICAL_JSON_BUNDLE`) supports downstream research pipelines once records are supplied.
- **Not Empirical Strategy Validation:** Phase 13.2 provides trustworthy ingestion, normalization, versioning, storage, provenance, and fail-closed integrity controls. It contains zero live trading, broker execution, or empirical strategy profitability claims.

---

## 2. Dependency Map & Layered Integration

```
  core/ (enums, money/Decimal utilities, option/exchange primitives)
    ^
    |
  market_data/historical/ (Phase 10 contracts, quotes, calendars, bhavcopy, sqlite_store)
    ^
    |
  market_data/foundation/ (Phase 13.2 — 11 modules)
    |-- enums.py, exceptions.py, _common.py
    |-- models.py (16 Pydantic v2 canonical & governance contracts)
    |-- archive.py (RawSourceArchive — immutable Tier 0 byte sealing)
    |-- parquet_store.py (ParquetAnalyticalStore — Zstd partitioned Tier 2)
    |-- sqlite_store.py (FoundationSQLiteStore + HistoricalFoundationRepository)
    |-- chain_assembler.py (assemble_option_chain_snapshot — EOD vs L1 boundary)
    |-- adapters.py (Bhavcopy, Upstox BOD, canonical bundles, fail-closed blockers)
    |-- pipeline.py (FoundationIngestionPipeline + detect_missing_sessions)
    ^
    | (satisfies Phase 10 HistoricalRepository protocol)
  backtesting/ -> CausalDataView, VersionedFeeSchedule, evaluate_quote_liquidity
    ^
  ml/ & strategy/ -> Phase 12 assess_empirical_data_availability & strategy pipeline
```

### Dual SQLite Compatibility Design

Phase 10's `SQLiteHistoricalStore` enforces an explicit version guard (`schema_migrations == 1`). Rather than altering Phase 10 DDL or breaking Phase 10 tests, [`HistoricalFoundationRepository`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/sqlite_store.py) composes:

1. An unmodified `SQLiteHistoricalStore` at `<root>/canonical/catalog.sqlite` storing instruments, option contracts, option quotes, price bars, underlying observations, and option chain snapshots.
2. A companion [`FoundationSQLiteStore`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/sqlite_store.py) at `<root>/canonical/foundation.sqlite` (tracked at `FOUNDATION_SQLITE_SCHEMA_VERSION = 1` in `foundation_schema_migrations`) storing source manifests, equity/index EOD records, derivatives Bhavcopy rows, contract specifications, lot-size history, expiry schedules, trading calendar records, corporate actions, India VIX, risk-free rates, versioned transaction fee schedules, ingestion records, and quality reports.
3. [`HistoricalFoundationRepository`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/sqlite_store.py) implements the full `HistoricalRepository` protocol, delegating query/write operations to `catalog.sqlite` while combining integrity checks across both databases in `verify_integrity()`.

---

## 3. Three-Tier Immutable Storage & Versioning Architecture

Every ingestion executes atomically across up to three durable tiers under a repository root:

1. **Tier 0 — Immutable Raw Source Archive ([`RawSourceArchive`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/archive.py)):**
   - Seals exact raw bytes under `raw/<DATASET_KIND>/<DATASET_VERSION>/<raw_relative_path>` paired with `<filename>.manifest.json`.
   - Enforces path-traversal protection (`..`, escape outside root, extension filtering).
   - Verifies raw SHA-256 and byte size against [`SourceManifest`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/models.py) before persistence.
   - **Idempotent Replay vs Version Conflict:** Re-ingesting identical bytes under the same `(dataset_kind, dataset_version)` returns `is_idempotent_replay=True` without overwriting or duplicating rows. Supplying different bytes or manifest metadata under an already-sealed `dataset_version` raises `RawArchiveIntegrityError`.

2. **Tier 1 — Validated Canonical Store ([`HistoricalFoundationRepository`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/sqlite_store.py)):**
   - Uses parameterized queries under `BEGIN IMMEDIATE` transactions with SHA-256 content digests per row (`_upsert_idempotent`).
   - Exact content-digest replay skips duplicate insertion idempotently; differing payload digests on the same primary key raise `RawArchiveIntegrityError` in `FoundationSQLiteStore` (and follow configured `ConflictPolicy` in `SQLiteHistoricalStore`).

3. **Tier 2 — Normalized Analytical Parquet Store ([`ParquetAnalyticalStore`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/parquet_store.py)):**
   - Writes sorted Zstd-compressed Parquet partitions at `normalized/<DATASET_KIND>/version=<DATASET_VERSION>/data.parquet` with companion `parquet.manifest.json`.
   - Serializes every `Decimal` field as exact canonical ASCII strings (and UTC datetimes as `timestamp[us, tz=UTC]`) so zero binary floating-point rounding occurs.
   - Verifies both Parquet file SHA-256 and canonical record content SHA-256 on replay and on `read_rows()`.

---

## 4. Supported vs Blocked Source Formats

| Source Format (`SourceFormatKind`) | Dataset (`FoundationDatasetKind`) | Status (`FormatSupportStatus`) | Verified Basis / Blocker |
|---|---|---|---|
| `NSE_FO_LEGACY_CSV` | `DERIVATIVES_BHAVCOPY` | `VERIFIED_SUPPORTED` | Verified via `LEGACY_NSE_FO_REQUIRED_HEADERS` in [`bhavcopy.py`](file:///C:/Users/Hp/OptionsLab/market_data/historical/bhavcopy.py); supports `.csv`, `.csv.gz`, `.zip` (single-member bounded) |
| `NSE_FO_UDIFF_CSV` | `DERIVATIVES_BHAVCOPY` | `VERIFIED_SUPPORTED` | Verified via `UDIFF_NSE_FO_REQUIRED_HEADERS` in [`bhavcopy.py`](file:///C:/Users/Hp/OptionsLab/market_data/historical/bhavcopy.py); extracts `UndrlygPric` and `NewBrdLotQty` |
| `UPSTOX_BOD_JSON` | `INSTRUMENT_MASTER` | `VERIFIED_SUPPORTED` | Verified against [`upstox_nse_bod_sample.json`](file:///C:/Users/Hp/OptionsLab/tests/fixtures/market_data/upstox_nse_bod_sample.json) |
| `CANONICAL_JSON_BUNDLE` | Equity/Index EOD, India VIX, Risk-Free Rates, Circular Refs | `CANONICAL_MANIFEST_ONLY` | Accepts schema-validated JSON conforming to Phase 13.2 canonical models |
| `NSE_CM_EOD_UNVERIFIED` | `EQUITY_INDEX_EOD` | `BLOCKED_MISSING_OFFICIAL_SAMPLE` | Fail-closed (`UnverifiedSourceFormatError`); no inspected official CM CSV sample in repo |
| `INDIA_VIX_UNVERIFIED` | `INDIA_VIX` | `BLOCKED_MISSING_OFFICIAL_SAMPLE` | Fail-closed (`UnverifiedSourceFormatError`); no inspected official VIX CSV sample in repo |
| `RBI_FBIL_RATE_UNVERIFIED` | `RISK_FREE_RATE` | `BLOCKED_MISSING_OFFICIAL_SAMPLE` | Fail-closed (`UnverifiedSourceFormatError`); no inspected official RBI/FBIL CSV sample in repo |
| `NSE_CIRCULAR_UNVERIFIED` | `LOT_SIZE_HISTORY` | `BLOCKED_MISSING_OFFICIAL_SAMPLE` | Fail-closed (`UnverifiedSourceFormatError`); no inspected official `fo_mktlots`/circular CSV sample in repo |

---

## 5. Option-Chain Assembly & Provenance Separation

[`assemble_option_chain_snapshot`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/chain_assembler.py) enforces strict separation between end-of-day settlement data and genuine observed Level-1 order-book quotes:

- **`ChainAssemblyMode.EOD_SETTLEMENT_AS_AVAILABLE`**:
  - Rejects `OBSERVED` claims when settlement-only or missing-spread quotes exist; rejects EOD records carrying `bid`, `ask`, `bid_size`, `ask_size`, or `observed_implied_volatility`.
  - Sets `contains_executable_l1_quotes=False` and caps quality grade at `SILVER` (for `EXCHANGE_SETTLEMENT`) or `BRONZE` (for `SYNTHETIC`).
  - Downstream Phase 10 `evaluate_quote_liquidity(..., policy=ExecutionPolicyConfig())` evaluates these quotes as `LiquiditySourceKind.UNAVAILABLE` (never `OBSERVED_L1_SIZE`).
- **`ChainAssemblyMode.OBSERVED_L1_QUOTES`**:
  - Strictly rejects `EXCHANGE_SETTLEMENT`, `SYNTHETIC`, `ESTIMATED`, and `INTERPOLATED` quotes.
  - Requires positive `bid`, positive `ask` (`bid < ask`), positive `bid_size` and `ask_size`, regular session status, and spot synchronization within `max_synchrony_lag_seconds`.

---

## 6. Fourteen Data-Integrity & Fail-Closed Controls

Implemented across [`models.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/models.py), [`adapters.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/adapters.py), [`chain_assembler.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/chain_assembler.py), [`sqlite_store.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/sqlite_store.py), and [`pipeline.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/pipeline.py):

1. Duplicate observations rejected/deduplicated via canonical keys & SHA-256 content digests.
2. Missing trading sessions detected via `detect_missing_sessions()` against `HistoricalExchangeCalendar` (non-trading weekends/holidays excluded, missing active sessions fail closed).
3. Invalid OHLC relationships (`high < max(open, close)`, `low > min(open, close)`, negative volume/OI) rejected by model validators.
4. Non-positive or non-finite (`NaN`/`Inf`/negative) prices rejected by `_common.py` Decimal validators.
5. Crossed (`bid > ask`) or stale quotes (`underlying_timestamp_utc` lag) rejected cleanly.
6. Unresolved or mismatched instrument mappings recorded as `INSTRUMENT_MISMATCH` and failed closed.
7. Post-expiry observations (`trade_date > expiration_date`) and strike/expiry mismatches rejected.
8. Timestamp and timezone causality (`available_at_utc < observation_timestamp_utc`, `known_as_of_utc < ...`, or naive datetimes) rejected; IST `18:30` default conservative availability used only when explicit availability is omitted on Bhavcopy.
9. Contract multiplier / `NewBrdLotQty` mismatch between catalog `HistoricalOptionContract` and UDiFF Bhavcopy fails the fail-closed quality gate.
10. Corporate-action causality (`ex_date` vs `announcement_available_at_utc`, invalid ratios/adjustment factors) validated on `CorporateActionEvent`.
11. Effective-dated statutory fee schedules reject overlaps at write time (`HistoricalConflictError` in `save_fee_schedules`) and fail closed (`HistoricalStorageError` / `HistoricalConflictError` in `get_fee_schedule_as_of`) when missing or ambiguous for a trade date.
12. Survivorship and look-ahead bias constrained via half-open `[effective_from, effective_to)` instrument versions and `CausalDataView` visibility cutoffs.
13. Synthetic test fixtures (`is_synthetic_test_fixture=True`) are prohibited by `SourceManifest` from claiming `DataOrigin.OBSERVED` or `DataOrigin.EXCHANGE_SETTLEMENT`.
14. Incomplete/tampered `SourceManifest` metadata (`support_status != BLOCKED_...`, missing SHA-256/bytes/reference, archive hash mismatches) fails closed immediately.

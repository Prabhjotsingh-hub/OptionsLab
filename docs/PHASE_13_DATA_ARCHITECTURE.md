# OptionsLab Phase 13.1 — Data-Quality, Integrity, Storage & Ingestion Architecture

**Document Status:** Phase 13.1 Architecture Blueprint (Design Only — Zero Code Changes)

**Baseline Commit:** `4f84870c537cafb457bdab8281dfcb9722057f67`

**Objective:** Design fail-closed data-quality controls and an incremental, low-overhead storage & ingestion architecture that integrates seamlessly with existing Phase 10 (`market_data/historical/`), Phase 11 (`ml/`), and Phase 12 (`strategy/`) interfaces without duplicating domain logic or adding unnecessary infrastructure.

---

## 1. Data-Quality & Integrity Controls Matrix

All historical ingestion adapters must normalize raw vendor/exchange records into validated immutable Phase 10 models and run deterministic quality gates *before* downstream persistence or consumption.

| Threat / Anomaly | Existing Control Already in Codebase | Additional Control Required in Phase 13 Ingestion | Downstream Effect on Strategy Evaluation & Validation |
|---|---|---|---|
| **1. Duplicate Observations** | `ConflictPolicy` (`FAIL_ON_CONFLICT` / `QUARANTINE_AND_SKIP`), `instrument_version_key`, `option_quote_key`, `price_bar_key`, canonical SHA-256 deduplication (`storage.py`, `sqlite_store.py`, `jsonl_store.py`), `detect_duplicate_quotes` (`validation.py`) | Source-priority resolution metadata & cross-vendor reconciliation rules when merging NSE Bhavcopy + L1 vendor ticks; idempotent chunk checkpoints | Exact duplicates deduplicated safely; conflicting same-source digests trigger atomic `HistoricalConflictError` or quarantine (`stats.conflict_count > 0` blocks `assess_empirical_data_availability`) |
| **2. Missing Trading Sessions** | `HistoricalExchangeCalendar.is_trading_day`, `session_status_at` (`calendars.py`) | Post-ingest session completeness audit comparing expected regular sessions against actual ingested dates per underlying; alert on partial holiday-shift gaps | Missing warmup sessions exclude `ml.features` rows (`FeatureMissingDataError` / gaps, no zero-fill); insufficient clean sample days downgrade `ml`/`strategy.validation` to `INSUFFICIENT_SAMPLE` |
| **3. Invalid OHLC Relationships** | `HistoricalPriceBar._validate_bar_invariants` (`low > high`, `low > min(O,C)`, `high < max(O,C)`) + `bhavcopy.py` rejection codes | Enforce identical invariants on intraday 1m broker/vendor candle adapters before Parquet/SQLite write | Corrupted bar rejected unconditionally (`INVALID_OHLC_ENVELOPE` / `REJECTED`); excluded from HV, features, and backtest marks |
| **4. Zero or Negative Prices** | Bounded `Decimal` validators (`> 0` for strike/bar OHLC/ask/spot; `>= 0` for `volume`, `OI`, deep-OTM `bid` paired with `ask > 0`), `NON_POSITIVE_PRICE` (`validation.py`) | Reject untraded zero-OHLC contracts from bar tables (`bhavcopy.py` pattern already omits zero-OHLC bars cleanly) while preserving EOD settle `0` on expired deep-OTM puts/calls | `REJECTED` quotes blocked from fills & MTM; valid zero-bid + positive-ask quotes capped appropriately in liquidity/execution |
| **5. Stale Bid/Ask Quotes** | `StalenessPolicy`, `MarketContextStatus.BLOCKED_STALE_DATA`, `HistoricalValidationCode.STALE_OBSERVATION` | Enforce **explicit quote-to-spot lag calculation** (`quote_synchrony_lag_ms = abs(obs_ts - underlying_ts)`) on L1 chain snapshots (`<= 5s` `GOLD`, `> 5s` downgrade `SILVER`/`BRONZE`) | Stale chain snapshots downgrade from `GOLD` to `SILVER`/`BRONZE` (excluded from strict `OBSERVED_L1` live evaluation & `GOLD` fills) |
| **6. Crossed Markets (`bid > ask`)** | `HistoricalUnderlyingObservation` & `HistoricalOptionQuote` cross-validators + `CROSSED_MARKET` (`validation.py` assigns `HistoricalDataGrade.REJECTED`) | Also flag locked markets (`bid == ask > 0` -> `LOCKED_MARKET` warning) and unreasonable wide spreads (`(ask-bid)/mid > threshold`) at ingest | `REJECTED` unconditionally removed from chain universe and execution (`ORDER_REJECTED`); never patched via midpoint swap |
| **7. Timestamp Inconsistencies** | Reject naive datetimes, enforce `quote_ts <= obs_ts <= available_at_utc` across `quotes.py`, `bhavcopy.py` (`Asia/Kolkata` -> UTC), `CausalDataView` | Maintain per-provider **dissemination lag table** (e.g., NSE CM/F&O Bhavcopy published `>= 18:30 IST` = `13:00 UTC`, overriding `bhavcopy.py`'s `_DEFAULT_AVAILABLE_IST = 16:00 IST`) so EOD releases cannot leak into Day $T$ 15:29 signals | Lookahead rows fail ingest (`FUTURE_AVAILABILITY_LEAK`); `validate_strategy_evidence` (via `detect_validation_leakage`) fails `ValidationDimension.OUT_OF_SAMPLE_PREDICTIVE_VALIDITY` with `StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED` |
| **8. Expiry & Strike Mismatches** | `HistoricalOptionContract`, `HistoricalStrikeLadderSnapshot` (`contracts.py`), versioned `ExpiryScheduleRule` (`calendars.py`) | Authoritative historical rule manifest capturing Nov 2024 `BANKNIFTY`/`FINNIFTY`/`MIDCPNIFTY` weekly scrap & Sep 1, 2025 `NIFTY`/`BANKNIFTY` Tuesday shift (`Circular 108/2025`, `111/2025`), validating every contract against NSE master/Bhavcopy | Misaligned contracts fail contract linkage (`INSTRUMENT_MISMATCH`); strategy candidates reject bad expiries (`INVALID_EXPIRY_HORIZON` / `NO_ELIGIBLE_CANDIDATES`) |
| **9. Instrument Mapping Errors** | `canonical_instrument_id` SCD Type 2 versioning (`HistoricalInstrumentVersion`), `CanonicalInstrumentRecord` collision guard (`market_data/instruments.py`) | Symbol rename & merger cross-reference table (`CorporateActionType.SYMBOL_CHANGE`), preserving historical tickers alongside ISIN/underlying anchor (`TATAMOTORS`, `ZOMATO->ETERNAL`, etc.) | Unmapped symbols quarantined at ingest (`BhavcopyRejectedRow` / `RejectedIngestionRecord`); prevents phantom missingness or wrong underlying joins |
| **10. Corporate-Action Adjustments** | `CorporateActionRecord`, `InstrumentRevisionLink`, `FeatureCorporateActionError` (`ml/features/pipeline.py`) | Store verified `CorporateActionRecord` series in repository; populate BOTH raw `close` (for strike alignment) AND verified `adjusted_close` (`TOTAL_RETURN_ADJUSTED`) on equities; trigger `EX_DIVIDEND_CARRY_BLOCKED` on ex-dividend crossings | Unverified equity capital actions halt `CausalFeaturePipeline` (`CORPORATE_ACTION_UNVERIFIED`); single-stock options flag `EX_DIVIDEND_CARRY_BLOCKED` when `require_dividend_free_window=True` |
| **11. Survivorship Bias** | Immutable append-only `HistoricalInstrumentVersion` keeping `EXPIRED` & `INACTIVE` symbols; UDiFF `FinInstrmTp` full-universe parsing | Restrict backtest universe queries strictly to point-in-time F&O-eligible list (`effective_from_utc <= clock_utc < effective_to_utc`) rather than current index constituents | Prevents testing today's surviving F&O winners backward in time (`DataOrigin` / universe completeness verified cleanly) |
| **12. Look-Ahead Bias** | `CausalDataView`, `InformationInterval` purging/embargo, `LockedHoldoutReceipt`, `is_forward_filtered=True` on regimes | Audit `available_at_utc` provenance on every external feed (earnings dates, holiday announcements via `known_as_of_utc`, RBI T-Bill auction release times) | Any fold/timestamp overflow produces a `CRITICAL` `LeakageFinding` in `detect_validation_leakage`, causing `validate_strategy_evidence` to return `StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED` (`ValidationDimension.OUT_OF_SAMPLE_PREDICTIVE_VALIDITY == FAILED_CRITERION`) |
| **13. Point-in-Time Reconstruction** | `HistoricalExchangeCalendar(..., known_as_of_utc=...)`, immutable `HistoricalDatasetSnapshot` (`snapshot.py`) | Build deterministic point-in-time `HistoricalOptionChainSnapshot` assembler synchronizing option L1 quotes / EOD Bhavcopy strictly with same-clock `HistoricalUnderlyingObservation` + historical `fo_mktlots` lot sizes | Guarantees `strategy/context.py` & `backtesting/execution/` see exact contemporaneous chain, spot, multiplier, and holiday state |
| **14. Synthetic or Unattested Provenance** | `EpistemicOriginTag`, `DataOrigin` enum quarantine, weakest-link propagation in `strategy/` & `ml/` | Hard quarantine at repository boundary: ingestors must tag vendor/exchange origin truthfully with SHA-256 `raw_checksum_sha256` pointing to immutable raw archive file | Synthetic/interpolated records unconditionally set `is_synthetic=True`, block `LIVE_ANALYTICAL`, and force `is_empirically_validated=False` |

---

## 2. Storage & Ingestion Architecture

### 2.1 Practical Storage Options Compared Against Real Volume & Project Constraints

OptionsLab's `pyproject.toml` currently maintains a deliberately lean runtime dependency footprint (`pydantic`, `pydantic-settings`, `httpx`, `websockets`, `numpy` optional, plus stdlib `sqlite3` / JSONL). Choosing storage for Phase 13 must match actual NSE data sizes:

| Dimension | Pure Stdlib `SQLiteHistoricalStore` *(Already Implemented)* | Apache Parquet Partitioned Files (`pyarrow` / `polars` / `pandas`) | Parquet + Embedded DuckDB Read Engine | PostgreSQL (+ TimescaleDB Extension) |
|---|---|---|---|---|
| **Fits Existing Dependencies?** | **Yes** (`0` new deps; pure stdlib `sqlite3`) | Requires `pyarrow` (~100+ MB native wheels) | Requires `duckdb` + `pyarrow` (single in-process library, zero server daemon) | Requires external OS DB server + `psycopg` driver + ops maintenance |
| **EOD Data + Metadata (~0.5–1 GB for 5–10y)** | **Excellent** (fast indexed lookup by `clock_utc`, atomic ACID transactions, checksums) | Slight overkill for metadata/small tables; no transactional row locks | Good analytical scans; lacks lightweight row-level OLTP upsert semantics | Heavy operational overkill for single-researcher/local execution |
| **1-Minute Option Chains (~5–50 GB/yr) & L1 Ticks (100+ GB)** | **Degrades at scale** (row-per-JSON payload blob `payload_json` balloons 3–5x disk size; `MAX_QUERY_LIMIT=25_000`) | **Excellent** (Zstd columnar compression achieves 5–10x space savings; predicate pushdown by date/underlying) | **Optimal** (sub-second vectorized SQL filters over partitioned Parquet without DB server) | Good with Timescale hypertables, but heavy storage footprint & admin complexity |
| **Reproducibility & Immutable Versioning** | Hash-verified rows + `dataset_snapshots` table | Immutable date-partitioned Parquet files + SHA-256 manifest | Read-only immutable queries over versioned Parquet directories | Harder binary snapshot portability across workstations |
| **Decimal Exactness** (`ADR-003`) | Stores exact canonical strings + JSON Decimal | Requires `DECIMAL(38, 10)` / canonical string columns (avoid float64 drift!) | Supports `DECIMAL(38, 10)` / string pass-through into `Decimal` domain models | Supports `NUMERIC`, slower bulk arrow export |

### 2.2 Recommended Hybrid Storage Architecture (Right-Sized, Zero Unnecessary Infrastructure)

Do **not** deploy a PostgreSQL/TimescaleDB server daemon unless OptionsLab later transitions into a multi-user web service or distributed live-trading desk. Instead, pair OptionsLab's existing `SQLiteHistoricalStore` with an immutable file/Parquet lake:

1. **Tier 0 — Immutable Raw Landing Zone (`data/raw/<source>/<dataset>/<YYYY>/<MM>/...`):**
   - Stores verbatim downloaded files (`.zip`, `.csv.gz`, `.json.gz`) untouched alongside a sidecar `.manifest.json` (`raw_checksum_sha256`, `retrieved_at_utc`, source URL/endpoint, HTTP headers/circular ID, byte count). Raw files are **never edited in place**.
2. **Tier 1 — Metadata, Catalog, Governance & Small EOD Store (`SQLiteHistoricalStore`, Already Built):**
   - Stores **low/medium-volume, relationally queried artifacts** via `HistoricalRepository`:
     - `HistoricalInstrumentVersion` (SCD Type 2 active + expired + delisted catalog)
     - `HistoricalOptionContract` + historical lot sizes (`fo_mktlots`)
     - `CorporateActionRecord` *(new SQLite migration v2)*
     - `HistoricalRateObservation` *(RBI T-Bill / FBIL MIBOR curve — v2)*
     - Versioned `CalendarDayOverride` & `ExpiryScheduleRule` *(v2)*
     - `IngestionReport` runs & `HistoricalDatasetSnapshot` manifests
     - Optional **EOD-only** daily `HistoricalPriceBar` & `HistoricalUnderlyingObservation` (`<= ~200 MB` total over 10y, fast point-in-time `clock_utc` queries cleanly within SQLite bounds!).
3. **Tier 2 — High-Volume Option-Chain & Intraday Archive (`data/normalized/<dataset>/year=YYYY/month=MM/underlying=SYM/part-*.parquet`, Partitioned Parquet + Optional DuckDB Reader):**
   - Stores **high-volume time-series** (`Bhavcopy` option quotes across ~5+ years, 1m intraday candles, and prospective L1 option-chain snapshots / ticks) in Hive-partitioned Zstd-compressed **Parquet** using exact `DECIMAL` / canonical ASCII decimal strings and UTC integer timestamps (`int64` microseconds since epoch), enforcing zero float64 conversion on prices/strikes.
   - A lightweight **`ParquetDuckDBHistoricalRepository`** adapter (implementing the existing `HistoricalRepository` protocol in `market_data/historical/` and adding a corresponding member to `StorageBackendKind` in `market_data/historical/enums.py`, which currently defines only `SQLITE` and `JSONL`) bridges Parquet/DuckDB directly into `CausalDataView` and `strategy/validation.py` without touching a single line of `core/`, `backtesting/`, `ml/`, or `strategy/`.

```mermaid
flowchart LR
    subgraph Sources["External Sources"]
        NSE["NSE Official EOD / UDiFF / Circulars"]
        VEND["Authorized L1 / Fallback APIs (Upstox / DhanHQ / TrueData)"]
        MACRO["RBI DBIE / FBIL MIBOR / India VIX"]
    end

    subgraph Raw["Tier 0: Immutable Raw Zone"]
        RAW["Compressed Raw Files + SHA-256 Sidecar Manifests"]
    end

    subgraph Ingest["Phase 13.2-13.3 Ingestion & Normalizer"]
        NORM["Source Adapters (Decimal + IST->UTC + Dissemination Lag)"]
        QA["Phase 10.2 Validator & Quality Grader (GOLD/SILVER/BRONZE/REJECTED)"]
    end

    subgraph Storage["Tier 1 & 2 Storage (Behind HistoricalRepository)"]
        SQLITE["SQLiteHistoricalStore (Catalog, CA, Rates, Calendars, EOD Bars, Ingestion Ledger)"]
        PARQ["Partitioned Parquet + DuckDB Reader (Multi-Year Option Chains & 1m/Tick History)"]
    end

    subgraph Consumers["Existing Phases 10-12 (Unmodified Boundaries)"]
        CDV["CausalDataView (available_at_utc <= clock_utc)"]
        BT["Phase 10 Backtesting & Execution"]
        ML["Phase 11 Causal ML & Calibration"]
        STR["Phase 12 Strategy Engine & Pipeline"]
    end

    NSE --> RAW
    VEND --> RAW
    MACRO --> RAW
    RAW --> NORM
    NORM --> QA
    QA --> SQLITE
    QA --> PARQ
    SQLITE --> CDV
    PARQ --> CDV
    CDV --> BT
    CDV --> ML
    CDV --> STR
```

### 2.3 Ingestion Workflow & Provenance Guarantees
1. **Fetch -> Seal Raw:** Fetcher saves raw payload atomically to Tier 0 with SHA-256 checksum & `retrieved_at_utc`.
2. **Parse & Attach Causal Lag:** Deterministic adapter parses schema (`Legacy` vs `UDiFF` vs broker JSON), converts `Asia/Kolkata` times via `ZoneInfo("Asia/Kolkata")`, and sets conservative `available_at_utc` reflecting real-world publication availability.
3. **Cross-Reference Master & Validate:** Joins point-in-time `HistoricalInstrumentVersion` & `HistoricalExchangeCalendar`, verifies `lot_size` & `tick_size`, runs `validate_option_quote_batch` / `assess_price_bar_quality`, and assigns strict `HistoricalDataGrade` (`EXCHANGE_SETTLEMENT -> SILVER`, missing L1 `bid`/`ask -> None`, zero synthetic backfill).
4. **Atomic Persist & Audit:** Commits accepted records under `ConflictPolicy`, records `IngestionReport` + `ConflictRecord` ledger, and emits `HistoricalDatasetSnapshot` (`dataset_content_sha256`) so downstream Phases 10–12 can bind exact reproducible dataset versions.
5. **Streaming / Bound Protection:** Intraday/tick bulk ingesters stream **day-by-day / symbol-by-symbol** rather than holding multi-year payloads in memory, keeping every single transaction comfortably under `market_data/historical/_common.py` memory safety ceilings while preserving bounded repository reads (`CausalDataView` enforces `MAX_CAUSAL_QUERY_LIMIT = 25_000` from `backtesting/events/_common.py` without exposing `offset`, so multi-page callers advance `start_utc` time cursors deterministically as in `ml/features/pipeline.py`).

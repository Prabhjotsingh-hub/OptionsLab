# OptionsLab Phase 13.1 — Data Readiness, Requirements Audit & Source Research Report

**Document Status:** Phase 13.1 Audit & Design Deliverable (Research & Architecture Only)

**Baseline Commit:** `4f84870c537cafb457bdab8281dfcb9722057f67` (`master` synced with `origin/main`; references user prompt baseline `4f84870c537cafb457bdab8281dfcb92366daf`)

**Deliverables:**
- [PHASE_13_DATA_READINESS.md](file:///C:/Users/Hp/OptionsLab/docs/PHASE_13_DATA_READINESS.md)
- [PHASE_13_DATA_SOURCE_RESEARCH.md](file:///C:/Users/Hp/OptionsLab/docs/PHASE_13_DATA_SOURCE_RESEARCH.md)
- [PHASE_13_DATA_ARCHITECTURE.md](file:///C:/Users/Hp/OptionsLab/docs/PHASE_13_DATA_ARCHITECTURE.md)
- [phase131_data_readiness_report.md](file:///C:/Users/Hp/OptionsLab/docs/reports/phase131_data_readiness_report.md)

---

## 1. Executive Summary

Direct inspection of `OptionsLab` after Phase 12.8 confirms that Phases 1–12.8 deliver complete, strictly typed, leak-guarded analytical, backtesting, ML, and strategy orchestration software (`1205` passing tests), **but zero empirical market datasets exist in the repository** beyond the `3,603`-byte [upstox_nse_bod_sample.json](file:///C:/Users/Hp/OptionsLab/tests/fixtures/market_data/upstox_nse_bod_sample.json) fixture.

Source research confirms a critical market constraint in India: **low-cost retail broker APIs (Upstox Plus, ICICI Breeze, DhanHQ, Kite Connect) do not provide multi-year historical L1 `(bid, ask, bid_size, ask_size)` option-chain quotes**, exposing only OHLCV (+ OI, and vendor IV on DhanHQ rolling options), while authorized tick vendors' public REST endpoints retain only short tick windows unless bespoke bulk archival contracts are verified directly, and closed UI simulators (AlgoTest, Quantsapp) prohibit raw CSV/API extraction.

Accordingly, OptionsLab should NOT compromise Phase 10–12 non-fabrication rules (`bid=None, ask=None` on EOD/OHLCV records). Phase 13 must build clean ingestion and storage first around **Stage A (Official NSE EOD Bhavcopy, Equity/Index OHLCV, India VIX, Corporate Actions, Circular Expiry/Lot History, RBI/FBIL Risk-Free Rates -> `SILVER` / EOD research)** while simultaneously standing up **prospective automated L1 option-chain snapshot recording** via the existing Upstox live stream (or a verified commercial L1 vendor feed if budgeted).

---

## 2. Repository Inspection Findings & Zero Code Modification Compliance

- **Zero Production Edits:** Verified no modifications to `core/`, `market_data/`, `backtesting/`, `ml/`, `strategy/`, or `config/` during Phase 13.1.
- **Confirmed Strong Foundations:** `HistoricalRepository`, `SQLiteHistoricalStore`, `JsonlHistoricalStore`, `bhavcopy.py` (Legacy + UDiFF NSE F&O CSV), `HistoricalExchangeCalendar`, `CausalDataView`, `evaluate_quote_liquidity`, `CausalFeaturePipeline`, `detect_validation_leakage`, and `assess_empirical_data_availability` already enforce Decimal arithmetic, UTC causality, duplicate/conflict isolation, and `OBSERVED_L1` vs `EXCHANGE_SETTLEMENT` provenance separation.
- **Confirmed Engineering Gaps for Phases 13.2–13.5:**
  1. Extend `HistoricalRepository` & SQLite schema (v2) to store `CorporateActionRecord`, a new `HistoricalRateObservation` contract (T-Bill/MIBOR), versioned `CalendarDayOverride` / `ExpiryScheduleRule` schedules, and durable `IngestionReport` manifests.
  2. Add a deterministic EOD/intraday **`HistoricalOptionChainSnapshot` assembler** (bridging `bhavcopy.py` quotes + `HistoricalUnderlyingObservation` spot closes so `strategy/validation.py:assess_empirical_data_availability` sees valid chain snapshots).
  3. Join pre-July-2024 Legacy F&O Bhavcopy dates against official NSE Equity/Index EOD closes (since legacy F&O Bhavcopy lacked an `UndrlygPric` spot column).
  4. Introduce an optional **`ParquetDuckDBHistoricalRepository`** implementing `HistoricalRepository` cleanly for multi-year option-chain / 1-minute / L1 tick scale without running an external database server.
  5. Supply a verified effective-dated Indian statutory fee/tax config (`VersionedFeeScheduleRegistry` loader) & margin config anchored to NSE/CBDT circulars.

---

## 3. Recommended Data Acquisition Route, Costs & Restrictions

1. **Recommended Primary Path (Phased Hybrid — Optimal Technical & Cost Discipline):**
   - **Stage A Immediate Baseline (EOD Research):** Official NSE Legacy + UDiFF F&O Bhavcopy, CM EOD OHLCV, NiftyIndices India VIX, NSE Corporate Actions + FAOP Lot/Expiry Circulars (`2024`/`2025` regime shifts), and RBI DBIE / FBIL T-Bill & MIBOR yields.
     - *Cost & Licensing:* **₹0 direct fee** for manual/personal research inspection (strictly bound by NSE & FBIL Website Terms of Use prohibiting automated scraping or commercial redistribution); or **₹1,00,000/yr** CM+F&O EOD + **₹5,00,000/yr** Corporate Data (excl. GST) via **NSE Data & Analytics Ltd.** for compliant automated/commercial SFTP ingestion.
   - **Stage B Prospective `GOLD` L1 Recording (Immediately in Phase 13.3):** Automated daily intraday 1-minute L1 snapshot recorder using OptionsLab's existing Upstox adapter (or licensed TrueData/GlobalDatafeeds WebSocket) capturing true two-sided `(bid, ask, bid_size, ask_size, spot)`. Builds a verifiable `OBSERVED_L1` archive going forward.
   - **Institutional Fast-Track (If Multi-Year Historical L1 Ticks Are Required Immediately & Budgeted):** Contract **NSE Data & Analytics Historical F&O TBT (~₹12,50,000/yr + GST single-site, custom archival fee for multi-year backfill)** or **LSEG Tick History** (enterprise custom quote) to reconstruct historical L1 books cleanly.
2. **Practical Intraday Fallback (Explicitly Tagged Non-L1):**
   - **DhanHQ Basic Data API (`₹499/mo` + taxes; verify conflicting FAQ wording)** `POST /v2/charts/rollingoption` (`1m–60m`, up to `5y` expired, ±10 ATM strikes near-expiry index) OR **ICICI Breeze (`₹0`, `5,000 req/day` capped, up to `3y`)** OR **TrueData Historical API** (custom quote — *must verify in writing whether > 5-day expired option history includes real L1 bid/ask!*).
   - **Hard Restriction:** Broker historical candles carry `bid=None, ask=None` (`OHLCV+OI` only); must never masquerade as `GOLD` L1 quotes and require Phase 10.5 `ALLOW_SYNTHETIC_SPREAD_FALLBACK` + counterfactual spread stress.

---

## 4. Actionable Phase 13 Implementation Roadmap

| Phase | Deliverables & Engineering Scope | Dependencies | Estimated Complexity | Key Risks & Mitigations | Acceptance Criteria |
|---|---|---|---|---|---|
| **13.2 — Schema v2, Calendars, Rates, CA & Chain Assembler** | Add `HistoricalRateObservation`, SQLite schema v2 (`corporate_actions`, `rate_observations`, `calendar_overrides`, `ingestion_reports`), verified `2018–2026` NSE holiday/expiry rules (`Circular 108/2025`, `111/2025`) & `fo_mktlots` history loader, static statutory NSE tax/fee schedule config, & EOD `HistoricalOptionChainSnapshot` assembler; extend `CausalDataView` queries | Phase 13.1 (`4f84870`) | **Medium** | Hidden corporate-action / split / symbol-change edge cases; *Mitigation:* cross-check NSE CM adjusted vs unadjusted & halt unverified equity windows | All Phase 10–12 tests pass; sample 30-day Legacy+UDiFF Bhavcopy + spot + rates + CA ingests cleanly and passes `CausalDataView` + `assess_empirical_data_availability` (flagged `EOD_SETTLEMENT_NOT_L1`) |
| **13.3 — Tier 0 Raw Lake, Parquet/DuckDB Repository & Stage A Batch Ingestors** | Immutable raw manifest manager (`SHA-256` sidecars), streaming day-partitioned Parquet store + DuckDB `HistoricalRepository` implementation, compliant local bulk file ingestors (NSE Legacy/UDiFF CM+F&O Bhavcopy, India VIX, RBI/FBIL CSV), plus prospective Upstox WebSocket 1m L1 snapshot recorder | Phase 13.2 | **High** | Memory spikes / float contamination / query pagination mismatches; *Mitigation:* enforce `DECIMAL`/string Parquet columns & parity tests vs `SQLiteHistoricalStore` | Parity tests (`SQLiteHistoricalStore` vs Parquet/DuckDB) match 100%; multi-year (>= 3y) NIFTY/BANKNIFTY Stage A EOD archive loads < target memory caps with deterministic `HistoricalDatasetSnapshot` SHA-256 |
| **13.4 — Broker / Authorized Vendor Adapters (Upstox Plus, DhanHQ / TrueData)** | Implement concrete `HistoricalDataProvider` adapters adhering strictly to rate limits (`3–50 req/s`), `bid=None` preservation on OHLCV APIs, `ConflictPolicy` deduplication, and `DataOrigin.OBSERVED` non-L1 grading; optional L1 tick adapter if licensed | Phase 13.3 & vendor API credentials / written verification | **Medium-High** | Rate-limit bans, duplicate broker bars, undocumented contract-symbol formatting; *Mitigation:* fixture replay tests with recorded payloads + idempotent cursor state | 100% offline mocked contract tests pass (`pytest` without network); zero fabricated `bid`/`ask`; `assess_option_quote_quality` grades broker OHLCV honestly as non-L1 |
| **13.5 — First Non-Synthetic Empirical Benchmark & Pipeline Validation** | Run Phase 11 ML training/calibration (`T1`–`T3`, forward-filtered HMM regimes) & Phase 12 `run_strategy_pipeline` + `validate_strategy_evidence` over real >= 3y ingested NSE Stage A data (with honest `EOD_SETTLEMENT_NOT_L1` & counterfactual friction stress) plus accumulated prospective `GOLD` L1 data | Phases 13.2–13.4 + ingested multi-year NSE data | **High** | Overfitting/leakage across multiple trials, zero genuine edge after realistic NSE STT/slippage; *Mitigation:* immutable `LockedHoldoutReceipt`, `ParameterSelectionHistory` DSR/BY FDR | First genuine empirical validation report (`NON-SYNTHETIC`, `dataset_content_sha256` pinned, locked holdout audited) — explicitly accepting **FAIL** if strategy shows no real OOS edge |

---

## 5. Minimum Data Required for Phase 13.2

Phase 13.2 **does not require paid L1 tick subscriptions yet**. To build, test, and verify Phase 13.2 contracts cleanly on genuine NSE schemas before bulk ingestion:
1. Official sample **NSE CM + F&O Bhavcopy files** spanning both **Legacy (`pre-Jul 2024`)** and **UDiFF (`post-Jul 8, 2024`)** formats for at least 1 index (`NIFTY`) and 2 dividend/split-active equities (e.g., around an actual split/bonus date).
2. Official **NSE Circular dates/rules** for holidays (`2020–2026`), `fo_mktlots` lot revisions (`NIFTY`, `BANKNIFTY`, `FINNIFTY`), and expiry-day shifts (`Nov 2024` & `Sep 2025`).
3. Official sample **RBI 91D T-Bill** & **FBIL MIBOR** CSV extracts + **India VIX** daily CSV from `niftyindices.com`.
4. Published **statutory NSE tax/exchange fee circulars** (STT, stamp duty, exchange turnover, SEBI charges, GST) spanning effective rate change dates to populate `VersionedFeeScheduleRegistry`.

---

## 6. Independent Audits & Final Repository Verification

- **Audit Round 1 (`d27c639f`):** Returned `FAIL` (`0` Critical, `0` High, `3` Medium, `4` Low) solely on verbatim code-identifier traceability (`M-1`: `run_comprehensive_walk_forward_validation`; `M-2`: `ValidationDimension.OUT_OF_SAMPLE_PREDICTIVE_VALIDITY` / `StrategyValidationVerdict.FAIL_LEAKAGE_DETECTED`; `M-3`: `RepositoryDataAvailabilityReport.is_empirical_ready`, `FallbackQuoteMode.STRICT_OBSERVED_ONLY`, `PriceSeriesBasis.ADJUSTED_CLOSE`) plus `L-1`–`L-4` (`Corporate-Action Treatment` & `Point-in-Time Requirements` per-dataset columns, `bhavcopy.py` `_DEFAULT_AVAILABLE_IST = 16:00 IST` note, `CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT` / proposed `MISSING_RATE`, and `StorageBackendKind` + cursor pagination clarification). All 7 findings were resolved in `docs/PHASE_13_DATA_READINESS.md` and `docs/PHASE_13_DATA_ARCHITECTURE.md`.
- **Audit Round 2 (`45a7f8f8`):** Returned **PASS** (`0` Critical, `0` High, `0` Medium, `0` Low findings) after independently verifying resolution of all Round 1 findings (`M-1`–`M-3`, `L-1`–`L-4`), verbatim symbol traceability, prompt completeness across all four deliverables, non-overstated L1 availability, and zero modifications to production or test code.
- **Repository & Documentation Checks:**
  - `git diff --stat` (code/tests): Empty (zero modified or added `.py` / `.toml` files)
  - `.\.venv\Scripts\ruff.exe check .`: Passed (`All checks passed!`)
  - `.\.venv\Scripts\ruff.exe format --check .`: Passed (`445 files already formatted`)
  - `.\.venv\Scripts\mypy.exe --strict .`: Passed (`Success: no issues found in 353 source files`)
  - Markdown file links & whitespace check: `34/34` `file:///` links verified on disk (`0` missing, `0` trailing-whitespace lines); `git diff --check` exited `0`
  - Targeted regression sanity check (`tests/unit/test_historical_*.py`, `tests/integration/test_foundation_integration.py`, `tests/unit/test_strategy_pipeline_and_exports.py`): `39 passed in 97.80s (0:01:37)` (baseline full repository suite recorded at `4f84870`: `1205 passed in 806.16s`)

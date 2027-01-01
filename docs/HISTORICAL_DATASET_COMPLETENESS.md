# OptionsLab — Historical NSE Dataset Completeness & Quality Assessment (Phase 13.4)

**Quality Report ID:** `phase134_nse_quality_report_v1`  
**Quality Report Checksum (SHA-256):** `ed165e64d3e725b96a907f116d5dedde16f8ab3458a2d2f34c5862e307bae795`  
**Dataset Catalog ID:** `phase134_nse_dataset_catalog_v1`  
**Dataset Catalog Checksum (SHA-256):** `78658ba53b7a4d6d9ba19ab91cb32f3b472d6322cfc9808a331d63484ef9265a`  
**Repository Integrity (`repo.verify_integrity()`):** `is_healthy = True`, `backend_kind = SQLITE`, `schema_version = 1.0.0+foundation.1`, `checked_records = 904,695`, `corrupt_entries = []`

---

## 1. Dual-Scope Completeness Model

Phase 13.4 separates **Cohort 1 Continuous Window Assessment** (`WindowedCoverageAssessment`) from **Global Multi-Year Assessment** (`Phase13DatasetQualityReport`):

| Scope | Span Covered | Expected Sessions | Observed Sessions | Missing Sessions | Session Completeness Ratio | Completeness Verdict | Ready for Walk-Forward / Observed L1? |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **Cohort 1: Continuous Q4 2026 Window** (`PHASE134_CONTINUOUS_WINDOW_*`) | `2026-10-01` .. `2026-12-29` | `60` (`64` weekdays `- 5` holidays `+ 1` Sunday Muhurat `2026-11-08`) | `60` | `0` (`[]`) | `1.0000` (`100.00%`) | `continuous_eod_window_complete = True` | `ready_for_observed_l1_walk_forward = False` (`0` observed L1 quotes) |
| **Global Multi-Year Baseline Span** | `2022-03-31` .. `2026-12-29` | `1,195` (`build_nse_phase134_calendar()`) | `73` (`13` milestone dates + `60` Q4 dates) | `1,122` (intermediate `2022-04-01`..`2026-09-30` dates absent) | `0.0611` (`6.11%`) | `overall_completeness = PARTIALLY_COMPLETE` | `ready_for_continuous_walk_forward = False`; `ready_for_observed_l1_backtesting = False` |

> [!NOTE]
> `ready_for_structural_parser_and_regime_research` is **`True`**. Both Cohort 1 EOD continuity (`continuous_eod_window_complete = True`) and strict epistemic boundaries remain fail-closed: **no** EOD settlement record is promoted to an observed L1 quote, and missing 2022–Q3-2026 dates are never interpolated.

---

## 2. Explicit Acceptance Thresholds & Gate Status (`DEFAULT_STAGE5_ACCEPTANCE_THRESHOLDS`)

| Acceptance Criterion | Configured Threshold | Global (`2022`–`2026`) Observed | Cohort 1 (`2026-10-01`..`12-29`) Observed | Gate Verdict |
| --- | --- | --- | --- | --- |
| Minimum continuous walk-forward session ratio (`global`) | `1.0000` (`0` missing sessions) | `0.0611` (`73 / 1,195`) | `1.0000` (`60 / 60`) | **Global: BLOCKED** (`1,122` intermediate sessions absent); **Cohort 1 Window: PASSED** |
| Minimum observed L1 quotes for slippage backtest | `>= 1` | `0` | `0` | **BLOCKED (`UNAVAILABLE`)** across all scopes |
| Maximum unresolved SQLite/catalog conflicts | `0` | `0` (`historical_conflicts = 0`) | `0` | **PASSED** |
| Maximum negative or corrupt price records | `0` | `0` | `0` | **PASSED** |
| Cryptographic Tier 0 Raw + Tier 2 Parquet provenance integrity | `true` | `true` (`904,695` SQLite + all Parquet manifests) | `true` | **PASSED** |
| Effective-dated fee schedule across all trade dates | `true` | `true` (`73 / 73` dates covered across 4 regimes) | `true` (`FA64232` + `FATAX73524`) | **PASSED** |
| Corporate-action & contract-spec consistency | `true` | `true` (`44` CAs, `657` lot rows, `0` conflicts) | `true` (`INFY` `2026-11-03` & `TCS` `2026-10-14` dividends + `Dec-26` lot revisions) | **PASSED** |

---

## 3. Section-by-Section Quality Matrix (`phase134_nse_quality_report_v1`)

| Section | Status | Exact Store & Quality Telemetry |
| --- | --- | --- |
| `trading_sessions` | `PARTIALLY_COMPLETE` | `73` observed vs `1,195` expected (`2022-03-31`..`2026-12-29`); **Q4 2026 Cohort 1 = `60 / 60` (`1.0000`)** |
| `derivatives_bhavcopy` | `PARTIALLY_COMPLETE` | `326,786` canonical rows (`266,959` in Cohort 1 Q4 2026); `54,737` distinct contracts (`9,954` in Q4 2026); `182` distinct expiries; `1,205` distinct strikes; `7` target underlyings; `0` conflicts; `0` negative prices |
| `equity_index_eod` | `PARTIALLY_COMPLETE` | `511` CM Equity (`292`) & Index EOD (`219`) OHLCV bars (`420` in Q4 2026 = `7 x 60` sessions); unadjusted raw spot preserved cleanly |
| `india_vix` | `PARTIALLY_COMPLETE` | `73` daily observations (`60` in Q4 2026); global close range `11.07`–`24.74`; Cohort 1 Q4 2026 close range `12.66`–`18.43`; `-` volume handled strictly |
| `risk_free_rates` | `PARTIALLY_COMPLETE` | `1,084` RBI WSS Table 5 HTML observations across `88` weekly bulletins (`274` weekly observation Fridays `2021-01-01`..`2026-12-18`; `44` observations inside `2026-10-01`..`12-29`): `RBI_CALL_MONEY_WAR` (`277`), `RBI_91D_TBILL` (`269`), `RBI_182D_TBILL` (`268`), `RBI_364D_TBILL` (`270`); **`FBIL_OVERNIGHT_MIBOR` remains `UNAVAILABLE` (reCAPTCHA-blocked)** |
| `corporate_actions` | `COMPLETE` | `44` canonical records across `2022-01-19`..`2026-11-03`: `HDFCBANK` (`7`, incl. `2025-08-26` `1:1` bonus), `INFY` (`10`, incl. `2026-11-03` Rs 26 interim div), `RELIANCE` (`7`, incl. circular `CA_RELIANCE_BONUS_1_1_20241028`), `TCS` (`20`, incl. `2026-10-14` Rs 12 interim div) |
| `contract_specs` | `COMPLETE` | `4,655` active Upstox BOD contract specs + Bhavcopy-derived historical specs across all `73` dates (`59,392` Phase 10 `option_contracts`) |
| `lot_sizes` | `COMPLETE` | `657` effective-dated lot-size history records covering `2022-01-01`..`2027-01-01` (`FAOP/64625`, `FAOP/70616`, Q4 `HDFCBANK=650`/`TCS=225`, UDiFF `NewBrdLotQty` transitions, `fo_mktlots.csv`) |
| `expiry_rules` | `COMPLETE` | `14` expiry rules (`FAOP/68685` & `68747` Thursday -> Tuesday transition effective `2025-08-29`) |
| `trading_calendars` | `COMPLETE` | `2` calendar records covering `CMTR` 2024–2026 circulars + `nse_holiday_master_2026.json` (`17` entries incl. `2026-01-15` election holiday & `2026-11-08` Muhurat trading session) |
| `fee_schedules` | `COMPLETE` | `4` non-overlapping effective-dated NSE statutory & exchange fee schedules (`2022-01-01`..`2026-04-01+`, incl. `FA64232` & `FATAX56235`/`63809`/`73524`) |
| **`observed_l1_quotes`** | **`UNAVAILABLE`** | **`0` observed L1 quotes globally and `0` in Q4 2026**; all `326,786` option quotes carry `EXCHANGE_SETTLEMENT` provenance (`option_chain_snapshots = 511`, `option_quotes = 326,786`, `price_bars = 178,015`, `underlying_observations = 490`) |

---

## 4. Derivatives Breakdown by Underlying & Zero-Price Accounting

### Underlying Row & Contract Distribution (`2022-03-31` .. `2026-12-29`)

| Underlying | Bhavcopy Rows (`326,786` total) | Distinct Canonical Contract IDs | Asset Scope |
| --- | ---: | ---: | --- |
| `NIFTY` | `141,036` | `20,467` | Index Options (Weekly & Monthly) |
| `BANKNIFTY` | `84,126` | `13,427` | Index Options (Weekly transition & Monthly) |
| `FINNIFTY` | `45,088` | `9,692` | Index Options |
| `RELIANCE` | `17,270` | `3,228` | Single-Stock Options (`2024-10-28` `1:1` bonus continuity) |
| `TCS` | `16,100` | `2,915` | Single-Stock Options (Dec-26 lot transition) |
| `HDFCBANK` | `11,811` | `2,918` | Single-Stock Options (`2025-08-26` `1:1` bonus + Dec-26 lot transition) |
| `INFY` | `11,355` | `2,090` | Single-Stock Options (Dec-26 lot transition) |

### Explicit Zero-Price Accounting & Missing Data Discipline

- **`zero_ltp_option_rows = 97,605`:** Authentic NSE UDiFF Bhavcopies record `LastPric = 0.00` for zero-volume OTM/illiquid strikes that did not trade intraday while still carrying an official exchange `SttlmPric`. Accepted cleanly and counted explicitly rather than hidden.
- **`zero_settle_option_rows = 200`:** Authentic expiry-day zero intrinsic settlement (`SttlmPric = 0.00`) preserved without distortion.
- **`duplicate_record_count = 0` & `invalid_price_count = 0`:** Confirmed across all `326,786` derivatives rows, `511` spot/index bars, `73` India VIX rows, and `1,084` RBI WSS rate rows.
- **No Silent Imputation:** RBI WSS `..` / `-` holiday placeholders are skipped (`44` observations in Q4 rather than fabricated weekly spreads), `FBIL_OVERNIGHT_MIBOR` remains empty/blocked, and zero settlement marks are promoted to `OBSERVED_L1_SIZE`.

---

## 5. Reproducible Dataset Catalog Inventory (`phase134_nse_dataset_catalog_v1`)

`DatasetCatalog.entries` (`7` entries, up from `6` in Phase 13.3):

| Dataset Identifier | Kind | Primary Format | Span | Records | Files | Provenance Grade | Status |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `NSE_FO_BHAVCOPY_MULTIYEAR_2022_2026` | `DERIVATIVES_BHAVCOPY` | `NSE_FO_LEGACY_CSV` / `UDIFF` | `2022-03-31`..`2026-12-29` | `326,786` | `73` | `BRONZE` | `PARTIALLY_COMPLETE` |
| `NSE_CM_AND_INDEX_EOD_2022_2026` | `EQUITY_INDEX_EOD` | `NSE_CM_EOD_*` / `INDICES` | `2022-03-31`..`2026-12-29` | `511` | `146` | `SILVER` | `PARTIALLY_COMPLETE` |
| `NSE_INDIA_VIX_DAILY_2022_2026` | `INDIA_VIX` | `NSE_INDICES_DAILY_CSV` | `2022-03-31`..`2026-12-29` | `73` | `73` | `SILVER` | `PARTIALLY_COMPLETE` |
| `RBI_WSS_RISK_FREE_RATES_2022_2026` | `RISK_FREE_RATE` | `RBI_WSS_RATES_HTML` | `2021-01-01`..`2026-12-18` | `1,084` | `88` | `SILVER` | `PARTIALLY_COMPLETE` |
| `NSE_FO_LOT_SIZE_HISTORY_2022_2026` | `LOT_SIZE_HISTORY` | `NSE_FO_MKTLOTS_CSV` + UDiFF | `2022-01-01`..`2027-01-01` | `657` | `1` (+UDiFF) | `SILVER` | `COMPLETE` |
| `NSE_OFFICIAL_CIRCULARS_RULES_2022_2026` | `TRANSACTION_FEE_SCHEDULE` | `NSE_HOLIDAY_MASTER_JSON` + Circular/CA Bundle | `2022-01-01`..`2026-04-01` | `64` | `3` | `SILVER` | `COMPLETE` |
| `NSE_AND_UPSTOX_INSTRUMENT_MASTER_2026` | `INSTRUMENT_MASTER` | `NSE_EQUITY_MASTER_CSV` + BOD | `2026-12-28`..`2026-12-28` | `4,688` | `2` | `SILVER` | `COMPLETE` |

---

## 6. Walk-Forward Validation Prerequisite Decision

| Validation Use Case | Status After Phase 13.4 | Reason |
| --- | --- | --- |
| **Q4 2026 (`2026-10-01`..`2026-12-29`) Daily EOD Strategy Mechanics / Expiry-Payoff / Calendar-CA-Fee Integrity** | **READY (EOD Continuous Scope)** | `60 / 60` (`100.00%`) trading sessions aligned with `0` gaps, sovereign RBI T-Bill/Call Money rates, complete CAs, lot history, fee regimes, and VIX |
| **Multi-Year (`2022`–`2026`) Continuous Walk-Forward Strategy Validation** | **BLOCKED (`False`)** | Missing `1,122` intermediate daily sessions pre-`2026-10-01`; sufficient for structural regime checks, not multi-year continuous compounding |
| **Observed Spread / Slippage / L1 Fill Walk-Forward Validation** | **BLOCKED (`False`)** | `0` historical two-sided L1 quotes (`option_bid`/`option_ask`/`bid_size`/`ask_size`); requires NSE Historical TBT purchase OR prospective `UpstoxProspectiveL1Recorder` capture |

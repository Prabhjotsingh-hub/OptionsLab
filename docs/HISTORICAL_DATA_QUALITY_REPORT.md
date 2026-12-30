# OptionsLab — Historical Dataset Quality Assessment & Readiness Report (Phase 13.3)

**Report ID:** `phase133_nse_quality_report_v1`  
**Report Checksum (SHA-256):** `e52914356c183db438652d055682f183a2c502a629bff7c86ff4aebad799d68b`  
**Overall Completeness Status:** `PARTIALLY_COMPLETE`

---

## 1. Explicit Acceptance Thresholds (`DEFAULT_STAGE5_ACCEPTANCE_THRESHOLDS`)

| Control Criterion | Threshold | Observed Value | Gate Status |
| --- | --- | --- | --- |
| Minimum continuous walk-forward session ratio | `1.0000` (`0` missing sessions) | `0.0118` (`14 / 1,191` sessions) | **FAILED (Expected for multi-year sample)** |
| Minimum observed two-sided L1 quotes for slippage backtest | `>= 1` | `0` | **UNAVAILABLE** |
| Maximum unresolved SQLite/catalog conflicts | `0` | `0` | **PASSED** |
| Maximum negative or corrupt price records | `0` | `0` | **PASSED** |
| Cryptographic provenance & SQLite+Parquet integrity | `true` | `true` | **PASSED** |
| Complete effective-dated fee schedule across trade dates | `true` | `true` (`14 / 14` dates matched) | **PASSED** |
| Corporate-action & contract-spec consistency | `true` | `true` | **PASSED** |

---

## 2. Granular Quality & Completeness Matrix (Stage 5)

| Dataset Dimension | Section Status | Key Observed Telemetry |
| --- | --- | --- |
| Trading Sessions (`2022-03-31` .. `2026-12-22`) | `PARTIALLY_COMPLETE` | `14` observed vs `1,191` expected trading days (`1,177` intermediate days absent) |
| Derivatives Bhavcopy | `PARTIALLY_COMPLETE` | `64,521` valid EOD rows; `49,477` contracts; `170` expiries; `1,200` strikes; `0` conflicts |
| Equity & Index EOD | `PARTIALLY_COMPLETE` | `98` EOD OHLCV bars (`7` underlyings x `14` dates); `0` invalid prices |
| India VIX | `PARTIALLY_COMPLETE` | `14` valid VIX closes (`11.07` to `24.74`); `-` volume validated as zero non-tradable |
| Corporate Actions | `COMPLETE` | `RELIANCE` 1:1 bonus (`FAOP/64621`) causal availability & lot doubling verified |
| Contract Specs & Lot Sizes | `COMPLETE` | `116` effective-dated lot records + `4,655` BOD contract specs; `FAOP/64625`, `FAOP/70616` & `fo_mktlots` verified |
| Expiry Rules & Trading Calendars | `COMPLETE` | `FAOP/68685` Thu->Tue shift + `CMTR` 2024–2026 holidays verified |
| Transaction Fee Schedules | `COMPLETE` | `4` overlapping-free regimes verified (`2022`..`2026+`) via `FA64232` & `FATAX` circulars |
| **Observed L1 Quotes (`bid`/`ask`/`bid_size`/`ask_size`)** | **`UNAVAILABLE`** | **`0` observed L1 quotes** (never inferred or upgraded from `64,521` EOD settlement rows) |
| **Risk-Free Reference Rates (RBI / FBIL)** | **`UNAVAILABLE`** | **Blocked via static unauth HTTP** (`SPA_AND_SSL_OR_POSTBACK_BLOCKED` / `JS_SPA_INTERACTIVE_DOWNLOAD`) |

---

## 3. Zero-Price & Epistemic Observations Breakdown

- **UDiFF `LastPric = 0.00` (`16,351` rows):** Authentic NSE UDiFF Bhavcopies record `LastPric=0.00` when a strike had zero traded contracts on that session while still carrying an official exchange `SttlmPric` (exchange mark). Accepted intentionally under `QualityPolicyConfig(reject_zero_price_options=False)` and accounted explicitly in `DatasetQualityMetrics.zero_ltp_option_rows`.
- **Expired Deep-OTM `SttlmPric = 0.00` (`191` rows):** Authentic expiry-day zero intrinsic value settlements (`110` on `2022-03-31`, `5` on `2023-03-29`, `54` on `2024-07-08`, `7` on `2025-08-28`, `8` on `2025-09-02`, `7` on `2025-09-30`) preserved accurately rather than dropped or floored.
- **No Silent Imputation:** Intermediate trading sessions (`1,177` days) and risk-free yields (`RBI_91D_TBILL`, `FBIL_OVERNIGHT_MIBOR`) remain explicitly missing/blocked with zero forward-fill or synthetic interpolation.

---

## 4. Phase 13.4 Research Readiness Verdict

- `ready_for_structural_parser_and_regime_research`: **`True`** — All format adapters (Legacy & UDiFF CM/F&O, Indices/VIX, `fo_mktlots`, `EQUITY_L`, Upstox BOD), effective-dated lot/expiry/corporate-action/fee controls, and EOD expiry-payoff chain reconstruction are verified end-to-end against authentic NSE records across 2022–2026.
- `ready_for_continuous_walk_forward`: **`False`** — Strictly blocked (`missing_session_count = 1,177`); continuous daily walk-forward backtesting requires full daily session ingestion without multi-month gaps.
- `ready_for_observed_l1_backtesting`: **`False`** — Strictly blocked (`observed_l1_quote_count = 0`); intraday/realistic spread & slippage backtesting requires acquiring licensed historical L1 data OR prospective `UpstoxProspectiveL1Recorder` WebSocket/REST capture AND official RBI/FBIL risk-free rates.

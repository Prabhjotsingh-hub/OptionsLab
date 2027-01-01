# OptionsLab — Historical NSE Dataset Coverage Expansion Strategy & Source Acquisition (Phase 13.4)

**Status:** Active Implementation Baseline (Phase 13.4)  
**Baseline Commit:** `f4eda36dacd7344961d3cec83e23265406ef2c7b`  
**Cumulative Tracked Manifests:** `nse_acquisition_manifest.json` (`58` immutable Phase 13.3 files) + `nse_phase134_expansion_manifest.json` (`267` new Phase 13.4 files = `325` authentic source artifacts, `118,458,149` bytes / `112.97 MiB`)  
**Zero Synthetic Substitution:** `True` (every market observation, bulletin, holiday JSON, and corporate-action file is an unmodified official exchange or central-bank publication)

---

## 1. Historical Data Acquisition Research

Every official NSE, NiftyIndices, RBI, FBIL, and Upstox dataset source was empirically probed rather than relying on brochure descriptions:

| Dataset | Verified Source & URL Pattern | Historical Depth / Availability | Format & Delivery Mechanism | Cost & Licensing Constraints | Known Gaps / Automation Constraints |
| --- | --- | --- | --- | --- | --- |
| **NSE Derivatives Bhavcopy (F&O)** | `nsearchives.nseindia.com` (`fo{DDMMMYYYY}bhav.csv.zip` pre-Jul-2024; `BhavCopy_NSE_FO_0_0_0_{YYYYMMDD}_F_0000.csv.zip` post-Jul-2024) | Verified across `2022-03-31`–`2026-12-29` (`73` ingested trading dates; static direct HTTP `200` with browser User-Agent) | Zipped CSV (`DD-MMM-YYYY` legacy; ISO `YYYY-MM-DD` UDiFF with `NewBrdLotQty`) | Public archive for internal research/verification; commercial redistribution or real-time display requires NSE DotEx licensing | Contains EOD OHLC/Settle/Volume/OI only; **zero** intraday or L1 bid/ask quotes; Legacy format omits `NewBrdLotQty` |
| **NSE Capital Market (CM) EOD** | `nsearchives.nseindia.com` (`cm{DDMMMYYYY}bhav.csv.zip` legacy; `BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip` UDiFF) | Verified across `2022-03-31`–`2026-12-29` (`73` dates aligned 1:1 with F&O) | Zipped CSV (unadjusted raw OHLCV + ISIN) | Same NSE archival Terms of Use (non-commercial research unless DotEx licensed) | Unadjusted cash close requires separate explicit corporate-action linkage (`CA_...`) |
| **NSE Indices & India VIX Daily** | `nsearchives.nseindia.com/content/indices/ind_close_all_{DDMMYYYY}.csv` | Verified across `2022-03-31`–`2026-12-29` (`73` dates aligned 1:1 with CM/F&O) | Plain CSV (`Index Date` = `DD-MM-YYYY`, `Volume="-"` on India VIX) | Same NSE archival Terms of Use | Spot index OHLCV + VIX daily close only; no intraday VIX bar stream |
| **NSE Official Holiday Master (`2026`)** | `https://www.nseindia.com/api/holiday-master?type=trading` (`reference/nse_holiday_master_2026.json`) | Full calendar year `2026` (`17` weekday closures + Saturday/Sunday entries across `FO`/`CM`, including `2026-01-15` Maharashtra Municipal Election and `2026-11-08` Diwali Laxmi Pujan Muhurat session) | Authenticated session cookie JSON (`nseindia.com`) | Same NSE public website Terms of Use | `2022`–`2023` election/special closure circulars not covered by `CMTR` PDFs (`CMTR59722`/`61518`/`65587`/`71775`) or this API snapshot |
| **NSE Official Corporate Actions (`2022`–`2026`)** | `https://www.nseindia.com/api/corporates-corporateActions?index=equities` (`reference/nse_corporate_actions_2022_2026.json`) | `47` raw corporate-action events (`2022-01-19` to `2026-11-03`) for `HDFCBANK`, `INFY`, `RELIANCE`, `TCS` | NSE JSON array (`exDate`, `recDate`, `subject`, `isin`) | Same NSE public website Terms of Use | `43` cash-dividend, bonus & demerger events parsed cleanly (`HDFCBANK` `2025-08-26` `1:1` bonus, `RELIANCE` `2024-10-28` `1:1` bonus, `RELIANCE` `2023-07-20` demerger persisted with `None` ratio fields, `INFY` `2026-11-03` Rs 26 interim dividend, `TCS` `2026-10-14` Rs 12); `3` Buyback rows (`INFY 2025-11-14`, `TCS 2022-02-22`, `2023-11-24`) carry zero ratio/cash fields and are excluded rather than guessed; combined with `FAOP64621` = `44` canonical `corporate_actions` rows |
| **NSE Lot Sizes, ISIN Master & Statutory Circulars** | `fo_mktlots.csv`, `EQUITY_L.csv`, `FAOP64621/64625/68685/68747/70616`, `FA64232`, `FATAX56235/63809/73524`, `CMTR59722/61518/65587/71775` | `2022-01-01` to `2027-01-01` (`fo_mktlots` forward step schedules included) | CSV + Official NSE PDF circulars | Public regulatory reference | Circular bundle verified cleanly; `2022`–`2023` non-standard holidays remain external to the acquired circulars |
| **RBI Weekly Statistical Supplement (`Table 5`)** | `https://www.rbi.org.in/Scripts/WSSView.aspx?Id={25042..28927}` (`88` weekly HTML bulletins) | Continuous weekly Friday snapshots from `2022-01-07` (`Id=25042`) through `2026-12-25` (`Id=28927`), `0` multi-week archive gaps `> 7` days | Static HTML (`WSSView.aspx`) parsing `91-Day` / `182-Day` / `364-Day Treasury Bill (Primary) Yield` & `Call Money (WAR)` (`tenor=1`, `RBI_CALL_MONEY_WAR`) | Official RBI public statistical release | Alternative bulk/SPA endpoints remain inaccessible (`dbie.rbi.org.in` TLS SAN mismatch, `data.rbi.org.in` SAP BI Angular SPA, `5T_*.XLSX` returns `45,944`-byte HTML, `fbil.org.in` enforces Google reCAPTCHA) |
| **FBIL Overnight MIBOR** | `https://www.fbil.org.in/#/home` (`parse_raw_rbi_fbil_rates_csv`) | **Blocked** via unauthenticated automation (`Google reCAPTCHA` + Angular SPA) | Interactive browser session only | Official FBIL benchmark (subscription/terms apply) | `FBIL_OVERNIGHT_MIBOR` remains `UNAVAILABLE` and fails closed; RBI `Call Money (WAR)` is never substituted as FBIL MIBOR |

---

## 2. Phased Coverage Strategy (`Cohort 1` + Multi-Year Regime Anchors)

Attempting to backfill all `~1,200` trading sessions across 5 years simultaneously without continuous verification risks brittle partial coverage. Phase 13.4 adopts a **continuous-window-first** strategy:

### Cohort 1 — Continuous Q4 2026 Walk-Forward EOD Window

- **Approved Window:** `PHASE134_CONTINUOUS_WINDOW_START = 2026-10-01` to `PHASE134_CONTINUOUS_WINDOW_END = 2026-12-29`
- **Expected Trading Sessions (`build_nse_phase134_calendar()`):** **`60` sessions** (`64` weekdays `2026-10-01`..`2026-12-29` minus `5` official NSE weekday holidays `[2026-10-02, 2026-10-20, 2026-11-10, 2026-11-24, 2026-12-25]`, plus **`+1` special Sunday Diwali Laxmi Pujan Muhurat trading session `2026-11-08`** verified HTTP `200` across CM, F&O, and Indices)
- **Observed Aligned Coverage:** **`60 / 60` sessions (`100.00%` / `1.0000`)**, `missing_session_dates = ()`
- **Retained Multi-Year Milestone Anchor Dates:** `13` pre-Q4 milestone sessions from `2022-03-31` through `2026-03-24` + `2026-12-22` (which falls inside Q4 2026) = **`73` total distinct trading dates** across `2022-03-31`..`2026-12-29`

### Initial Instrument, Contract & Reference Universe

1. **Index Underlyings (`3`):** `NIFTY`, `BANKNIFTY`, `FINNIFTY` (weekly and/or monthly index options across all observed expiries in Bhavcopy, covering both pre- and post-`FAOP/68685` Tuesday-expiry regimes).
2. **Single-Stock Derivatives Underlyings (`4`):** `RELIANCE`, `TCS`, `INFY`, `HDFCBANK` (high-liquidity F&O single stocks spanning dividends, `1:1` bonus events, and Dec-2026 / Jan-2027 staggered lot-size revisions).
3. **Volatility & Spot Benchmarks:** `INDIAVIX` + equity/index CM/Indices EOD closes on all `73` dates.
4. **Reference Layers:** Effective-dated circular fee regimes (`FA64232`, `FATAX56235/63809/73524`), lot-size history (`fo_mktlots.csv` + circular schedules), 2026 holiday master (`nse_holiday_master_2026.json`), corporate actions (`nse_corporate_actions_2022_2026.json`), Upstox active BOD contracts (`NSE.json.gz`), and `2022`–`2026` weekly RBI WSS Table 5 risk-free rates.

---

## 3. Resolution of the Risk-Free Rate Blocker (`RBI WSS` Table 5 HTML)

Phase 13.3 recorded `RISK_FREE_RATE = UNAVAILABLE` because official automated CSV/XLSX endpoints on `dbie.rbi.org.in`, `data.rbi.org.in`, `rbidocs.rbi.org.in`, and `fbil.org.in` were blocked. Phase 13.4 resolved official sovereign risk-free curve acquisition without fabricating observations:

- **Acquired Source (`88` Authentic HTML Bulletins):** `data/historical_nse/sources/rates_rbi_wss/rbi_wss_rates_*.html` (`7,736,234` bytes, publication Fridays `2022-01-07` through `2026-12-25`, SHA-256 verified per bulletin in `nse_phase134_expansion_manifest.json`).
- **Verified Parser (`parse_rbi_wss_rates_adapter` in [`market_data/foundation/adapters.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/adapters.py)):**
  - Handles both 2022–2023 two-row HTML headers and 2024–2026 inline-year column headers (including `"June"` full-month spellings and December-to-January year-boundary wraparounds).
  - Extracts `RBI_91D_TBILL` (`tenor_days=91`, exact `Decimal(pct) / 100`) and `RBI_CALL_MONEY_WAR` (`tenor_days=1`) while keeping `FBIL_OVERNIGHT_MIBOR` strictly blocked (`UnverifiedSourceFormatError` / `UNAVAILABLE`).
  - Skips RBI non-auction placeholders (`".."`, `"-"`, empty cells) rather than interpolating or coercing to `0`.
  - Sets `available_at_utc = 12:00 UTC` (`17:30 IST`) on each bulletin's `publication_date` Friday so future weekly prints cannot leak into earlier trading sessions (`LookaheadLeakageError` causal protection).
- **Consolidation & Revision Preservation (`ingest_rbi_wss_html_batch` in [`market_data/foundation/pipeline.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/pipeline.py)):**
  - Seals all `88` immutable HTML bulletins individually in `RawSourceArchive`, iterates chronologically oldest-to-newest so the first bulletin publishing `(benchmark, observation_date)` establishes canonical first-appearance causality, silently deduplicates identical trailing historical echoes across later bulletins, and preserves genuine RBI post-release revisions using deterministic `_r{YYYYMMDD}` identifiers rather than overwriting history.

---

## 4. Storage & Ingestion Reuse (`market_data.foundation`)

Phase 13.4 adds zero new storage infrastructure:

- **Tier 0 (`RawSourceArchive`):** Immutable SHA-256 sealed copies of all `325` source files (`58` Phase 13.3 + `267` Phase 13.4), preserving `nse_acquisition_manifest.json` completely unmodified.
- **Tier 1 (`foundation.sqlite` + `catalog.sqlite`):** Canonical validated rows in `foundation.sqlite` (`risk_free_rates`, `corporate_actions`, `calendar_records`, `derivatives_bhavcopy`, `equity_index_eod`, `india_vix`, `lot_size_history`, `contract_specs`, `expiry_schedules`, `fee_schedules`, `source_manifests`, `ingestion_records`, `quality_reports`) and `catalog.sqlite` (`instrument_versions`, `option_contracts`, `option_quotes`, `option_chain_snapshots`, `price_bars`, `underlying_observations`, `historical_conflicts`).
- **Tier 2 (`ParquetAnalyticalStore`):** Partitioned Zstd-compressed Parquet tables with per-partition SHA-256 manifests (`parquet.manifest.json`) verified end-to-end by `assess_dataset_quality`.
- **Windowed Completeness Model (`WindowedCoverageAssessment`):** Evaluates `[continuous_window_start, continuous_window_end]` separately from multi-year `2022–2026` global span checks (`assess_dataset_quality`), ensuring Cohort 1 `60 / 60` EOD continuity is verifiable while global `ready_for_continuous_walk_forward` and `ready_for_observed_l1_backtesting` remain strictly fail-closed (`False`).

---

## 5. Separate L1 Data Track — Economics & Feasibility Comparison

EOD settlement prices (`SttlmPric`) in historical Bhavcopies are exchange mark-to-market values, **never** executable bid/ask quotes. Realistic spread/slippage modeling requires genuine two-sided L1 quotes (`option_bid`, `option_ask`, `bid_size`, `ask_size`, exchange & local receipt timestamps). Per Phase 13.4 Section 8, three acquisition options were evaluated independently so L1 procurement does not block continuous EOD infrastructure:

| Evaluation Dimension | Option A: Licensed Historical NSE TBT / L1 | Option B: Prospective `UpstoxProspectiveL1Recorder` | Option C: Third-Party Historical Data Vendors |
| --- | --- | --- | --- |
| **Verified Direct Cost / Economics** | **NSE Data & Analytics F&O Historical TBT:** **`₹12,50,000/yr`** (Single-site) / **`₹31,30,000/yr`** (Global); Trade-only F&O **`₹1,10,000/yr`** (lacks L1 quotes); CD TBT **`₹1,30,000/yr`** (from `PHASE_13_DATA_SOURCE_RESEARCH.md` Table 5 / tariff schedule) | **$0 / Broker API fee only** (Upstox developer app + active demat account + daily OAuth2 token; no extra historical vendor contract) | Commercial Indian quant feeds (e.g., Global Datafeeds / TrueData / AlgoTest / enterprise distributors): custom enterprise quote required for multi-year tick/L1 depth + redistribution |
| **Historical Depth** | Multi-year archival lookback (subject to NSE TBT retention window & per-year purchase) | **Zero backward history** — accumulates forward only from activation day (`T+0`) | Typically `1`–`5+` years depending on vendor, but **many retail/semi-pro plans provide 1-min LTP/OHLC bars without L1 bid/ask size** |
| **Bid/Ask & Size Availability** | Full nanosecond/microsecond tick order-book reconstruction -> true L1 bid, ask, `bid_size`, `ask_size` | Live L1 `bid_price`, `ask_price`, `bid_qty`, `ask_qty`, `spot`, `volume`, `oi` (`DataOrigin.OBSERVED`) | **Unverified per vendor unless explicitly contracted:** L1 snapshot size & crossed-quote guarantees must be sample-verified before purchase |
| **Timestamp Quality** | Exchange engine timestamps; highest fidelity for spread & queue-position studies | Exchange feed timestamp + local receipt timestamp (`UpstoxProspectiveL1Recorder` rejects skew/negative lag fail-closed) | Varies (1s/1m snapshot vs raw exchange timestamp); some snapshots drop exchange receipt delta |
| **Licensing & Restrictions** | Strict NSE non-redistribution agreement; commercial/external distribution incurs global pricing tiers | Broker ToS: internal personal/research usage only; **requires explicit user OAuth credentials** (never committed to repo) | Vendor EULA varies; audit rights & redistribution caps apply |
| **Operational Complexity** | **High** — multi-TB raw tick decoding / L1 book builder required before Phase 13 ingestion | **Low-Medium** — code ready in `l1_recorder.py`, daily manual OAuth login & market-hours daemon required (zero auto-activation without user authorization) | **Medium** — custom vendor API/SFTP adapter + schema verification gate before unblocking `adapters.py` |
| **Recommendation** | Best **if** capital budget allows institutional multi-year L1 backtesting across past vol regimes | **Recommended near-term track (with user authorization):** zero capital expenditure to begin building genuine `GOLD` L1 dataset prospectively while researching on Cohort 1 EOD | Viable fallback only after procuring written L1 bid/ask + size schema guarantees and non-synthetic sample validation |

> [!IMPORTANT]
> In accordance with Phase 13.4 Section 8, live `UpstoxProspectiveL1Recorder` capture remains **strictly disabled (`live_capture_authorized = False`)** until explicit user authorization and runtime credentials are supplied outside version control.

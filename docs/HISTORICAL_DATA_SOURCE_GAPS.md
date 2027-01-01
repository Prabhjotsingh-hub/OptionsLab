# OptionsLab — Historical Data Source Gaps, Licensing & L1 Economics (Phase 13.4)

**Baseline Commit:** `f4eda36dacd7344961d3cec83e23265406ef2c7b`  
**Verification Standard:** Strictly distinguishes verified official publications/tariffs, vendor claims, active technical blockers, and unquoted commercial items. Zero fabricated data.

---

## 1. Authoritative Source Availability & Legal / Automation Audit

| Source / Dataset | Date Range Verified | Delivery Mechanism & File Format | Cost & Licensing | Automation / Technical Constraints | Resolved Status in Phase 13.4 |
| --- | --- | --- | --- | --- | --- |
| **NSE CM UDiFF Bhavcopy** (`nsearchives.nseindia.com`) | `2024-07-08` -> `2026-12-29` (`Legacy` prior back 10+ yrs) | `BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip` (HTTP GET + browser UA) | ₹0 personal/research archive; NSE ToS prohibits bulk automated crawling & commercial redistribution without NSE Data & Analytics license | Holiday/weekend dates return HTTP 404; polite spacing (`>=80ms`/req) & manifest-pinned bounded pulls required | **Resolved for Cohort 1 (`2026-10-01..2026-12-29`: `60/60` sessions) + `13` anchor dates** |
| **NSE F&O UDiFF Bhavcopy** (`nsearchives.nseindia.com`) | `2024-07-08` -> `2026-12-29` (`Legacy` prior) | `BhavCopy_NSE_FO_0_0_0_{YYYYMMDD}_F_0000.csv.zip` (ZIP CSV with `NewBrdLotQty`) | Same NSE ToS (personal/internal research only; commercial use requires NSE Data & Analytics license) | EOD settlement/OHLC only; zero intraday bars, zero L1 `bid`/`ask` quotes (`LastPric=0` on untraded strikes) | **Resolved for Cohort 1 (`60/60` sessions) + `13` anchor dates** |
| **NSE Indices Daily & India VIX** (`nsearchives.nseindia.com` / `niftyindices.com`) | `2022-03-31` -> `2026-12-29` (`ind_close_all_DDMMYYYY.csv`) | CSV (`13` columns; `India VIX` carries `Volume = "-"`) | NSE Indices / NSE research ToS; commercial/redistribution requires license | `niftyindices.com/robots.txt` Akamai edge returns HTTP 503 on generic bots; direct `nsearchives` daily CSV verified across all `60` Q4 sessions | **Resolved for Cohort 1 (`60/60` sessions) + `13` anchor dates** |
| **RBI Weekly Statistical Supplement (`WSSView.aspx?TYPE=Section&PARAM1=4`)** | `2020-01` -> `2026-12-25` (`365` weekly bulletins `2020–2026`) | HTML Table 5 (`Ratios and Rates`) containing `Call Money Rate (Weighted Average)`, `91D`/`182D`/`364D` Treasury Bill Primary Yields | Official RBI public dissemination (₹0, attribution required, non-commercial public stats) | `rbidocs.rbi.org.in` `.XLSX` links return HTML interstitials (`45,944` bytes); `data.rbi.org.in` uses SAP BI Angular SPA; `dbie.rbi.org.in` fails TLS SAN | **Resolved cleanly via `88` official `WSSView_*.html` bulletins spanning all `2022–2026` weeks (`gaps > 7d = []`)** |
| **FBIL Overnight MIBOR (`fbil.org.in`)** | Archive gated behind UI (`2015–2026`) | Interactive Angular portal with CSV export UI; commercial SFTP/API subscription available | Free web viewing only with non-commercial/no-scraping disclaimer; commercial/API access paid | Front page explicitly embeds `google.com/recaptcha/api.js?render=explicit` | **BLOCKED (`RECAPTCHA_AND_SPA_GATED`) — `RBI_CALL_MONEY_WAR` kept strictly distinct** |
| **NSE Trading Holiday Master (`holiday-master`) & Circulars** | `2024-01` -> `2026-12-31` (`CMTR` PDFs + JSON); **2022–2023 circulars missing** | Static `CMTR*.pdf` + JSON `/api/holiday-master?type=trading` (`FO` incl. `2026-01-15` election & `2026-11-08` Muhurat) | NSE public exchange notices | `CMTR` circular IDs for `2022` and `2023` not resolved from static guess (`404`); `holiday-master` returns current-year schedule | **2024–2026 complete (`is_authoritative_exchange_calendar=False` due to 2022–2023 holiday gap)** |
| **NSE Corporate Actions (`corporates-corporateActions`)** | `2022-01-01` -> `2026-12-30` | JSON API + `FAOP64621.pdf` (`RELIANCE`, `TCS`, `INFY`, `HDFCBANK`) | NSE public corporate disclosure | Requires warmed home cookie; tender buybacks excluded from price/multiplier adjustments cleanly | **Resolved (`43` normalized dividend/bonus/demerger events + `FAOP64621`)** |

---

## 2. Historical Risk-Free Rate Blocker Resolution & Provenance Separation

Phase 13.3 classified both `RBI 91-Day T-Bill` and `FBIL Overnight MIBOR` as `UNAVAILABLE` because `dbie.rbi.org.in`, `data.rbi.org.in`, `BS_viewWssExtract.aspx`, and `fbil.org.in` blocked unauthenticated CSV extraction.

In Phase 13.4:
1. **Verified Resolution (`SourceFormatKind.RBI_WSS_RATES_HTML`):** Official RBI HTML bulletins at `https://www.rbi.org.in/Scripts/WSSViewDetail.aspx?TYPE=Section&PARAM1=4` -> `WSSView.aspx?Id=<id>` return HTTP 200 without CAPTCHA, postback traps, or synthetic proxies. Direct byte inspection across all `88` bulletins verified `Call Money Rate (Weighted Average)`, `91-Day Treasury Bill (Primary) Yield`, `182-Day Treasury Bill (Primary) Yield`, and `364-Day Treasury Bill (Primary) Yield` weekly from `2021-01-01` through `2026-12-18` (zero missing weeks `>= 2022-01-07`). Sentinel cells (`".."` / `"-"`) are skipped honestly rather than zero-filled.
2. **Honest Benchmark Separation:** Added `ReferenceRateBenchmark.RBI_CALL_MONEY_WAR` (`tenor_days=1`) so RBI's Weighted Average Call Money Rate is **never** mislabeled as `FBIL_OVERNIGHT_MIBOR`. `FBIL_OVERNIGHT_MIBOR` queries against `FoundationSQLiteStore.get_risk_free_rate_as_of` explicitly return `None`, and `parse_raw_rbi_fbil_rates_csv` stays fail-closed (`UnverifiedSourceFormatError`).

---

## 3. L1 Options Quote Acquisition Track — Economic & Technical Feasibility (Separate Gate)

**Critical Scope Boundary:** EOD coverage expansion proceeds independently of L1 acquisition; no credentials or live recording streams were enabled in Phase 13.4 (`UpstoxProspectiveL1Recorder.require_live_authorization()` stays locked).

| Track Option | Indicative Cost (Verified / Vendor Claim) | Historical Depth & Strike Coverage | Bid/Ask & L1 Size Availability | Timestamp Precision | Licensing & Operational Complexity | Recommendation for OptionsLab |
| --- | --- | --- | --- | --- | --- | --- |
| **A1. NSE Data & Analytics Ltd. (DotEx) Historical TBT (F&O)** | **₹12,50,000 / year** single-site enterprise (+ GST; **₹31,30,000 / year** multi-site; Trade-only ₹1,10,000/yr lacks resting quotes; +50% per extra medium) | Multi-year custom SFTP / enterprise backfill covering full F&O order book | **GOLD L1/L2:** Reconstructs exact resting best bid/ask and quantities across every strike | Nanosecond/microsecond exchange matching timestamps | Formal NSE enterprise contract, compliance audits, zero unapproved redistribution | Only justifiable for funded institutional desk needing multi-year `GOLD` L1 history immediately |
| **A2. Commercial Historical Vendors (`LSEG Tick History`, `TrueData`, `Global Datafeeds`)** | `LSEG`: multi-thousand USD/yr custom; `TrueData` Workspace ₹1,699–₹3,299+/mo (API custom quote); `GFDL`: modular custom quote | `LSEG`: ~2018+ APAC RICs; `TrueData`: 5d standard REST ticks / Feb 2020+ expired F&O API (multi-year L1 depth unconfirmed in public docs); `GFDL`: ~1wk TICK (`bid/ask`), >1m OHLCV-only | `LSEG`: full L1 bid/ask + size; `TrueData` / `GFDL`: Live + short REST tick carry `Bid/BidQty/Ask/AskQty`; deep archives likely OHLCV+OI unless written confirmation obtained | Exchange/vendor millisecond timestamps (`GFDL` / `TrueData` L1) | Personal/internal research vs paid vendor commercial licensing | Use only after written confirmation of multi-year L1 bid/ask retention (not OHLCV backfill) |
| **B. Prospective Upstox WebSocket + REST Snapshot Recorder (Already Built in `l1_recorder.py`)** | **₹0 software subscription** beyond standard Upstox brokerage account (daily OAuth2 token) | **0 historical depth** (forward accumulation starting from authorization day); existing `Upstox Plus` expired API is OHLCV+OI (~6m) only | **GOLD L1:** Real-time `/v3/feed/market-data-feed` protobuf + `/v2/option/chain` captures `option_bid`, `option_ask`, `bid_size`, `ask_size`, `underlying_spot`, `volume`, `open_interest` | Distinct `exchange_timestamp_utc` + local `receipt_timestamp_utc` (`<= 5s` lag enforced) | Strictly personal/private research only; requires OAuth token + user cron/daemon operation | **RECOMMENDED PATH:** Run authorized prospective capture daily going forward alongside Track A evaluation if deep multi-year L1 fills are needed |
| **C. Low-Cost Retail Intraday Fallback (`DhanHQ Basic Data` / `ICICI Breeze`)** | DhanHQ Data ₹499/mo Pro ₹999/mo *(conflict vs FAQ free trading tier)*; Breeze ₹0 account | `DhanHQ`: up to 5y rolling options (`1m–60m`); `Breeze`: up to 3y (`1s–1d`, `5,000 req/day`) | **NONE for historical L1:** OHLCV + OI only (`bid=None, ask=None`) | 1m / 1s bar timestamps | Retail brokerage internal use only; never valid for `OBSERVED_L1_SIZE` | Strictly limited to **EOD/bar volume research (`SILVER`/`BRONZE`)**, prohibited from claiming `OBSERVED_L1` slippage accuracy |

---

## 4. Remaining Unresolved Historical Gaps

1. **Historical Option L1 Bid/Ask Quotes (`observed_l1_quote_count = 0`):** Cannot be resolved from NSE public archives; remains blocked behind Option A (DotEx TBT / LSEG budget) or Option B (accumulated prospective Upstox recording).
2. **Pre-Q4 2026 Continuous Daily Sessions (`2022-03-31` .. `2026-09-30`):** Only `13` representative milestone dates are stored prior to `2026-10-01` (with `1,122` intermediate expected sessions omitted outside Cohort 1 to keep repository size ~`113 MiB` instead of `~1.8 GB`).
3. **2022–2023 NSE Trading Holiday Circulars:** Official `CMTR` holiday lists for `2022` and `2023` remain absent; `HistoricalExchangeCalendar.is_authoritative_exchange_calendar` intentionally remains `False`.
4. **FBIL Overnight MIBOR:** Blocked by Google reCAPTCHA (`fbil.org.in`); kept cleanly separate from `RBI_CALL_MONEY_WAR`.

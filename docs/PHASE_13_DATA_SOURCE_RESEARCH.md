# OptionsLab Phase 13.1 — Market Data Source Research, Licensing & Comparison

**Document Status:** Phase 13.1 Source Research (Research Only — Zero Fabricated Pricing or Capabilities)

**Verification Standard:** Every factual statement below distinguishes between:
- **[VERIFIED — OFFICIAL]**: Directly stated in exchange/institution primary portals or circulars reviewed via web search.
- **[VENDOR CLAIM]**: Stated in vendor documentation or public pricing pages; exact multi-year archive scope/pricing must be confirmed by written contract/trial.
- **[CONFIRMED GAP / UNAVAILABLE]**: Confirmed missing or explicitly unavailable/unquoted in public documentation.
- **[CONFLICT / UNRESOLVED]**: Contradictory public pages requiring pre-purchase written clarification.

---

## 1. Candidate Data Sources Analyzed

### 1.1 Official NSE Public Archives (`nseindia.com` / `nsearchives.nseindia.com` / `niftyindices.com`)
- **Available Datasets [VERIFIED — OFFICIAL]:**
  - End-of-day Equity Bhavcopy (`CM-UDiFF` CSV/ZIP since July 8, 2024; legacy format pre-July 2024).
  - End-of-day F&O Bhavcopy (`FO-UDiFF` since July 8, 2024; legacy `foDDMMMYYYYbhav.csv` prior). Supported directly by `market_data/historical/bhavcopy.py`.
  - Daily Index & India VIX historical CSV exports via `niftyindices.com` / NSE reports.
  - NSE Corporate Actions table (CSV export via web interface) and annual NSE Trading Holiday circulars (`Resources > Exchange Communication > Holidays`) + `NSE/FAOP` lot-size & expiry circulars (e.g., `Circular 108/2025`, `111/2025`, `70616`).
- **Granularity & Historical Option Chain:** EOD (`1d`) only for historical archives. Option chain page on `nseindia.com` is live snapshot view only; **zero historical intraday or L1 bid/ask quotes**.
- **Delivery & Technical Constraints [VERIFIED — OFFICIAL]:** Protected by Cloudflare/WAF, dynamic cookies, and strict rate throttling (`nsearchives.nseindia.com`). Open-source wrappers (`nse`, `nsepython`) exist informally but violate automated access rules if misused.
- **Cost & Licensing [VERIFIED — OFFICIAL]:**
  - Portal downloads carry **₹0 direct fee** for manual/personal/educational inspection with attribution.
  - **NSE Website Terms of Use strictly prohibit** systematic/automated scraping, data mining, data harvesting, virtual trading/simulation redistribution, or any commercial usage without prior written consent / NSE Data & Analytics Ltd. licensing.

### 1.2 NSE Data & Analytics Limited (formerly DotEx International Ltd.)
- **Available Datasets [VERIFIED — OFFICIAL]:** Authorized primary source for NSE CM, F&O, CDS, WDM EOD feeds, Corporate Data feed, 1-minute & 5-minute snapshot feeds, and **Historical Order & Trade Data (Full Tick-by-Tick / TBT)** plus Historical Trade Data via SFTP / cloud channels.
- **Granularity & L1 Quote Reconstruction:** Raw TBT order logs contain full nanosecond/microsecond order entry, modification, cancellation, and trade events from which exact historical L1/L2 order books and bid/ask sizes can be deterministically reconstructed. Trade-only archives lack bid/ask resting quotes.
- **Published Domestic Tariffs [VERIFIED — OFFICIAL, excl. GST; verify current circular before procurement]:**
  - CM & F&O EOD Data: **₹1,00,000 / year** per site/medium.
  - EOD Corporate Data (actions, results, announcements): **₹5,00,000 / year** per site.
  - 1-Minute Snapshot (CM / F&O): **₹16,00,000 / year** per medium (5-Min Snapshot: **₹4,20,000 / year**; 15-Min Delayed 1-Min: **₹1,20,000 / year**).
  - Historical F&O Trade Data (single-site, no full order log): **~₹1,10,000 / year**.
  - Historical F&O Order & Trade Data (TBT, single-site): **~₹12,50,000 / year** (multi-site/global redistribution tariffs substantially higher, ~₹31.3M+ class). Non-display algorithmic/risk usage incurs separate enterprise tariffs (~₹10.1 lakh to ₹51.9+ lakh/year depending on tier/asset).
- **Historical Archive Scoping [CONFIRMED GAP]:** Deep multi-year historical TBT CD/SFTP archive backfills are custom-quoted per asset class and year count directly through NSE Data & Analytics.
- **Licensing & Redistribution:** Strictly governed by formal enterprise agreement, compliance audits, medium-specific fees, and explicit prohibition on unauthorized third-party redistribution.

### 1.3 TrueData (`truedata.in`)
- **Authorization & Focus [VENDOR CLAIM]:** Exchange-authorized NSE/BSE/MCX data vendor targeting algorithmic traders, Python developers (`truedata-ws`), and charting platforms (`Velocity`).
- **Available Datasets & Granularity [VENDOR CLAIM]:**
  - Cash Equities, Indices, Futures, and Options (including option chains & Greeks).
  - Real-time WebSocket streaming carries L1 best bid/ask prices & sizes.
  - Historical REST (`TD.Historical.getTicks(..., bidask=True)`) returns `["Timestamp", "LTP", "TickVolume", "OpenInterest", "Bid", "BidQty", "Ask", "AskQty"]`.
- **Historical Coverage & Critical Depth Caveat [VENDOR CLAIM + UNRESOLVED]:**
  - Standard API tiers state **Tick data: last ~5 trading days** via standard REST endpoint, **Minute bars: ~6 months** (tier-dependent), **Daily EOD: 10+ years**, and **expired derivatives archive: back to February 2020**.
  - **[UNRESOLVED — CRITICAL FOR OPTIONS BACKTESTING]:** Public documentation does **not** confirm whether multi-year expired option history (`2020–present`) supplied under bespoke API contracts includes full historical **L1 `Bid`/`Ask`/`BidQty`/`AskQty`**, or whether deep lookback (`> 5 trading days`) collapses to **1-minute/EOD OHLCV + OI only**. Must verify in writing & during 7-day trial before commitment.
- **Rate Limits [VENDOR CLAIM]:** Tick REST: `5 req/sec`, `300/min`, `18,000/hr`; Minute REST: `10 req/sec`, `600/min`, `18,000/hr`; Real-time WebSocket: 1 active connection per account with tier-based symbol caps.
- **Pricing & Licensing [VENDOR CLAIM]:**
  - Off-the-shelf workspace/plugin tiers publicly range ~**₹1,699/month to ₹5,999+/month**; modular developer Market Data API pricing (especially historical F&O expired archive scope) is custom-quoted (`7-day trial` available).
  - Standard subscriptions cover **personal / internal proprietary systems only**; public display or commercial redistribution requires formal exchange & vendor commercial licensing.

### 1.4 Global Datafeeds (`globaldatafeeds.in`)
- **Authorization & Focus [VENDOR CLAIM]:** Established NSE/BSE/MCX authorized vendor offering platform-neutral REST & WebSocket APIs.
- **Available Datasets & Critical Schema Split [VENDOR CLAIM]:**
  - NSE CM, NFO (all futures & options contracts across strikes/expiries), CDS, BFO, MCX.
  - **Crucial Limitation Identified in `GetHistory` Docs:** `DAY` and `MINUTE` historical periodicity returns `LastTradeTime, Open, High, Low, Close, TradedQty, OpenInterest, QuotationLot` (**NO `BuyPrice`/`SellPrice` bid/ask!**). L1 `BuyPrice`/`BuyQty`/`SellPrice`/`SellQty` are returned ONLY by `TICK` history (`~1 calendar week` depth in standard docs) and live `GetLastQuoteOptionChain` / `GetSnapshot`.
- **Historical Coverage [VENDOR CLAIM]:** EOD since **January 2010**; minute bars ~**3–6 calendar months**; fine-grained options history in standard REST setups explicitly noted as constrained (e.g., **~1 month** in standard options API tiers unless custom bulk scoping is contracted). **[UNRESOLVED]:** Multi-year expired option archive depth and L1 quote retention under custom enterprise API plans require direct confirmation from `sales@globaldatafeeds.in`.
- **Rate Limits & Pricing:** Custom instrument caps + hourly request ceilings (e.g., `1,800` or `3,600 req/hr`); custom modular quotes by segment and history depth; strict ban on unauthorized redistribution/resale.

### 1.5 DhanHQ (`dhanhq.co` / `dhan.co`) — Broker Data API
- **Available Datasets [VENDOR CLAIM]:** Dedicated **`POST /v2/charts/rollingoption`** endpoint covering **up to 5 years** of expired index and stock options at `1m`, `5m`, `15m`, `25m`, `60m` intervals (`OHLC`, `Volume`, `OI`, `IV`, `Spot`), pre-indexed relative to ATM (±10 strikes near-expiry index, ±3 otherwise). Active live market feed supports 20-level (Basic) / 200-level (Pro) depth via WebSocket.
- **Critical Options L1 Gap [VERIFIED LIMITATION]:** Historical/expired rolling options endpoints provide **OHLCV + OI + vendor IV ONLY — zero historical L1 bid/ask quotes or bid/ask depth** (`bid=None`, `ask=None`). Also, rolling ATM indexing limits far-OTM wing coverage (> 10 strikes out on NIFTY).
- **Rate Limits [VENDOR CLAIM]:** Data APIs `5 req/sec`, `100,000/day`; Option Chain live `1 req / 3s` per underlying/expiry (max 10 scrips / 8s).
- **Pricing & Conflict Note [CONFLICT / UNRESOLVED]:** DhanHQ's pricing documentation lists Trading APIs **free**, Data APIs (including Historical & Expired Rolling Options) at **₹499/month (+ taxes)** for Basic and **₹999/month (+ taxes)** for Pro, whereas other DhanHQ API marketing/rate-limit FAQ text describes API access as free of cost (likely referring to Trading APIs). Must verify active Basic Data subscription cost directly. Raw feed commercial redistribution is not covered by standard retail brokerage accounts (`api@dhan.co` for partnerships).

### 1.6 Upstox API / Upstox Plus (`upstox.com`) — Broker API (Live Adapter Already in Repo)
- **Available Datasets [VENDOR CLAIM + CODE VERIFIED]:** Already integrated for live/spot REST + WebSocket (`market_data/providers/upstox.py`). Historical V3 candles cover CM & F&O OHLCV+OI. **`Upstox Plus`** adds `/v2/expired-instruments/option/contract` and `/v2/expired-instruments/historical-candle/...` (`1m`, `3m`, `5m`, `15m`, `30m`, `1d`).
- **Critical Limitations [VENDOR CLAIM]:**
  - Historical active & expired candles are strictly **OHLCV + OI only (`bid=None, ask=None`)**. Live L1/depth (`5/30-level` protobuf `mfeed`) exists only on live WebSocket streams.
  - Standard expired expiry lookup covers a **rolling ~6-month historical window**, insufficient on its own for multi-year (`3–5y`) backtesting.
- **Rate Limits & Licensing [VENDOR CLAIM]:** `50 req/sec`, `500/min`, `2,000/30min`. Standard trading/data APIs are ₹0 subscription (`Upstox Plus` alters order brokerage on active segments, e.g., ₹30/order, subject to terms). **Strictly personal/private research & trading only — zero commercial or third-party redistribution.**

### 1.7 ICICI Direct Breeze API (`icicidirect.com`) — Broker API
- **Available Datasets [VENDOR CLAIM]:** `get_historical_data_v2` provides up to **~3 years** of NSE Futures & Options historical data at `1second`, `1minute`, `5minute`, `30minute`, and `1day` intervals (`datetime`, `open`, `high`, `low`, `close`, `volume`, `open_interest`).
- **Critical Limitations [VENDOR CLAIM]:**
  - **Zero historical bid/ask quotes (`bid=None, ask=None`)** even at `1second` granularity (OHLCV + OI only).
  - Batch caps (~`1,000` intervals per call), `100 req/min` and **`5,000 req/day`** ceiling make multi-year 1s/1m options extraction slow and throttled; community reports note occasional duplicate bars requiring strict deduplication (already handled by `ConflictPolicy` / `detect_duplicate_quotes` if ingested).
- **Cost & Licensing:** **₹0** for ICICI Direct brokerage account holders; personal/account-holder use (static IP requirement for orders per SEBI/exchange rules); zero redistribution rights.

### 1.8 Zerodha Kite Connect (`kite.trade`) — Broker API
- **Critical Gap [VENDOR CLAIM]:** **Zero historical expired options data** (option tokens purge upon expiry). Continuous historical futures data (`continuous=1`) is limited to **daily (`1d`) candles only**. Standard minute history queries cap at 60–100 days per call (`3 req/sec`).
- **Pricing & Licensing:** Connect Plan **₹500/month** per app (`Personal` free plan has no historical/live data). Explicitly not a data vendor; **zero redistribution or third-party display permitted**.

### 1.9 Institutional Global Tick Vendors (`LSEG Tick History`, `Tick Data LLC`, `Databento`, `AlgoSeek`)
- **LSEG (Refinitiv) Tick History [VENDOR CLAIM]:** Covers NSE India equities and derivatives (L1 best bid/ask + sizes + trades + expired RIC chains) delivered via SFTP or Google BigQuery (*Tick History – Query*), with robust Asia-Pacific options density scaling from ~2018+ (overall global archive deeper). **Pricing [CONFIRMED GAP]:** Enterprise custom licensing only (no public pricing; typically institutional multi-thousand USD/year class plus exchange licensing).
- **Tick Data LLC (`tickdata.com` / OneTick) [VENDOR CLAIM]:** Confirmed L1 tick-by-tick Bid/Ask + Trades (millisecond precision) for **NSE Equities (since Jan 2, 2012)** and select **NSE Index Futures (since Jan 2010)** via flat CSV / `TickWrite`. Off-the-shelf public catalog for full **NSE Options** chains is sparse/custom via OneMarketData institutional desk.
- **Databento & AlgoSeek [VERIFIED SCOPE]:** Focus on US (OPRA, CME, US Equities) and European venues; **neither currently offers standardized self-serve NSE India historical options L1 archives** (Databento NSE support remains roadmap/custom).

### 1.10 Closed SaaS Options Platforms (`AlgoTest`, `Quantsapp`)
- **Status [VERIFIED — DISQUALIFIED AS EXTERNAL DATA FEED]:** Both hold multi-year 1m/1s historical NSE option chains internally, **but explicitly prohibit/block raw bulk quote CSV exports or programmatic historical quote extraction via API** (`Quantsapp` explicitly states raw historical option chain CSV export is not allowed). Usable only as manual cross-check benchmarks, not as ingestible OptionsLab data sources.

### 1.11 Macro, Risk-Free & Corporate-Action Companion Sources
- **RBI DBIE (`dbie.rbi.org.in`) & FBIL (`fbil.org.in`) & CCIL (`ccilindia.com`) [VERIFIED — OFFICIAL]:** Authoritative sources for India **91D/182D/364D T-Bill yields** (weekly back to 1993 on Dataful/RBI) and **FBIL Overnight/Term MIBOR + ZCYC** (daily CSV exports on `fbil.org.in`). Commercial redistribution or heavy automated scraping requires authorization per FBIL terms.
- **Yahoo Finance / `yfinance` [VERIFIED DISQUALIFIED FOR OPTIONS / PRIMARY PRODUCTION]:** Contains **zero NSE F&O / NIFTY option chains** (`.options` returns empty). Frequently exhibits delayed or missing Indian splits/bonuses, broken symbol-change continuity, false delisted errors, and aggressive HTTP 429 blocking. Strictly prohibited as a primary or F&O data source.

---

## 2. Vendor & Source Comparison Matrix

| Candidate | Data Completeness (Datasets 1–10) | Historical Depth | Options-Chain Quality & Quote Granularity | Corporate-Action & Metadata Coverage | API / Bulk Quality | Indicative Cost | Commercial / Redistribution Licensing | Reliability & Suitability for OptionsLab |
|---|---|---|---|---|---|---|---|---|
| **NSE Official Free Archives** (`nsearchives` + `niftyindices`) | #1, #2, #4, #5, #7, #8, #9 (No #3 L1, No #10) | 10+ yr EOD (Legacy + UDiFF transition Jul 2024) | **EOD only** (`EXCHANGE_SETTLEMENT`, `SILVER`, zero bid/ask) | High (official CA CSV + circulars, requires parser engineering) | Low (Cloudflare/WAF, no official public REST API) | ₹0 direct | **Personal / educational only**; no automated scraping; no commercial use | **HIGH suitability as Tier-A EOD baseline & audit ground truth** (using manual/authorized archive pulls), unusable for L1 fills |
| **NSE Data & Analytics Ltd.** (DotEx Official) | Full #1–#9 (TBT reconstructs L1/L2) | Multi-year custom SFTP / enterprise | **GOLD** (full L1/TBT tick reconstruction if TBT licensed) | Highest (₹5L/yr Corporate Data feed available separately) | Enterprise SFTP / cloud / leased line | **₹1.1L/yr** F&O Trade EOD; **₹12.5L/yr** F&O TBT; **₹16L/yr** 1m Snapshot (+ GST) | Full enterprise compliance & non-display / redistribution contracts | **HIGHEST technical fidelity**; **prohibitive cost for pre-revenue / research stage** |
| **LSEG Tick History** | #1, #3, #5, #6, #10 (global macro) | Multi-year (~2018+ robust APAC options tick depth) | **GOLD** (L1 bid/ask/sizes + trades, expired RIC chains) | Institutional (RIC history + CA) | High (BigQuery, REST, SFTP) | Enterprise custom quote (high) | Institutional enterprise license + exchange sign-off | **HIGH institutional suitability**, economically gated unless institutional budget exists |
| **TrueData** | #1, #3 (short REST), #4, #6 (Verify #2/#5/#8) | 10y EOD; ~6m 1m; **~5d REST tick**; expired F&O since Feb 2020 | Live WS = **GOLD L1**; **UNRESOLVED** if expired `>5d` archive includes `Bid/Ask` or OHLCV only | Partial (contract masters; lacks full CA engine) | Good (`truedata-ws`, REST `5–10/s`, `18k/hr`) | Workspace ₹1,699–₹5,999/mo; API custom quote (7d trial) | Personal/internal ok; no commercial redistribution | **STRONG vendor candidate for forward L1 archival capture + short-term tick backfill** (pending multi-year L1 confirmation) |
| **Global Datafeeds** | #1, #4, #6 (`OHLCV` historical; Live `L1`) | EOD 2010+; ~3–6m 1m; ~1w tick (standard options history ~1m) | Historical `DAY`/`MIN` = **OHLCV+OI only**; `TICK`/Live = L1 `Buy/Sell` | Partial | Good (REST/WS, `1.8k–3.6k/hr`) | Custom per-segment / depth quote | Personal/internal developer; no resale/public redistribution | **MEDIUM-HIGH for forward capture & short backfill**; insufficient out-of-the-box historical L1 depth |
| **DhanHQ** (`Data API`) | #1, #4, expired rolling options (`1m–60m`), #6 | Up to **5y rolling expired options** (`1m–60m`) | **NO L1 bid/ask** (`OHLCV+OI+IV` only); ATM ±10 / ±3 strike cap | Partial | Good REST (`5/s`, `100k/day`); 20/200-lvl live WS | **₹499/mo** (Basic Data) / **₹999/mo** (Pro) *[Conflict vs free FAQ]* | Retail brokerage API; raw feed redistribution restricted | **PRACTICAL LOW-COST FALLBACK** for 5y 1m OHLCV+OI option research + forward WS L1 recording (NOT L1 history) |
| **ICICI Breeze API** | #1, expired options (`1s–1d` OHLCV+OI) | **Up to 3y** F&O (`1s–1d`) | **NO L1 bid/ask** (1s OHLCV+OI only) | Low | Moderate (`100/min`, `5,000/day`; batch duplicates reported) | **₹0** (ICICI account) | Personal account use; static IP order rule | Slow/rate-capped secondary option backfill (`OHLCV+OI`), fragile bulk ingestion |
| **Upstox Plus** | #1, live chain, rolling expired (`1m–1d` OHLCV) | Rolling **~6m** expired options | **NO historical bid/ask** (live WS has depth; adapter already in repo) | Partial (BOD JSON) | Good (`50/s`, `2,000/30m`) | Upstox Plus terms (₹30/order change) | Strictly personal/private use; zero redistribution | **Primary forward L1 recorder** (extends existing `upstox.py`); weak deep history |
| **Zerodha Kite Connect** | #1, active quotes, daily continuous futures | Multi-year equity/continuous futures `1d`; 60–100d/call `1m` | **ZERO expired options** | Partial (active BOD CSV) | Moderate (`3 req/s`) | ₹500/mo Connect Plan | Strictly personal use; zero redistribution | **Unsuitable** for historical options backtesting |
| **RBI DBIE / FBIL / CCIL** | **#10** (Risk-free rates, T-Bill, MIBOR, ZCYC) | 1993+ (T-Bills via RBI/Dataful); multi-year MIBOR | N/A | N/A | Low (manual CSV/tables) | ₹0 public portal | Attribution required; FBIL warns against scraping/redistribution | **Authoritative Tier-A source** for Dataset #10 |
| **AlgoTest / Quantsapp** | Multi-year 1m/1s options inside SaaS UI | Multiple years | Locked behind SaaS UI (**no raw CSV/API dump**) | Managed internally | **Unavailable for external backtester ingestion** | Platform plans | SaaS non-exportable | **Disqualified** as OptionsLab ingestion source (UI benchmark only) |
| **Yahoo Finance (`yfinance`)** | Spot equities/indices (`1d`) only | Multi-year | **ZERO NSE F&O** | **Unreliable** (missed splits, symbol breaks) | Unofficial scraper (HTTP 429 blocks) | ₹0 | Unofficial / non-commercial terms | **Explicitly banned** from F&O and primary corporate-action workflows |

---

## 3. Recommended Data Acquisition Strategy & Fallback

Because **no low-cost retail API in India currently offers verified, multi-year (> 2 year) historical NSE options L1 `(bid, ask, bid_size, ask_size)` archives with unrestricted redistribution**, OptionsLab's acquisition plan must avoid both blind over-spending and silent synthetic compromises:

### 3.1 Most Technically Suitable Acquisition Path (Phased Hybrid Architecture)
1. **Immediate Stage A (EOD Structural & Payoff Foundation, Low/Zero Direct License Cost — Personal Research Mode):**
   - **Official NSE Legacy + UDiFF F&O Bhavcopy (`nsearchives.nseindia.com` compliant/manual archive download, NOT aggressive scraping) + NSE CM EOD + NiftyIndices (`India VIX`) + Official Holiday & `FAOP` Lot/Expiry Circulars + RBI/FBIL 91D T-Bill & MIBOR CSVs.**
   - *Why:* Gives 5–10 years of exchange-authoritative contract universe, settlement prices, OI, lot sizes, corporate actions, expiry shifts (`2024`/`2025`), and VIX for zero subscription fees. Respects existing Phase 10.3 `bhavcopy.py` parser and Phase 10.5 `SILVER` (`EXCHANGE_SETTLEMENT`) strict non-fabrication guarantees.
   - *Enterprise Alternative (If Institutional Budget & Commercial Use Required):* Replace public portal downloads with **NSE Data & Analytics EOD + Corporate Data SFTP (`₹1L + ₹5L/yr`)** and **LSEG Tick History** or **NSE Data & Analytics Historical TBT (`~₹12.5L/yr` + backfill)** for gold-grade historical L1 order-book reconstruction.
2. **Prospective L1 Archive Capture (`GOLD` L1 Building Starting Phase 13.3):**
   - Extend the already-implemented **Upstox MarketDataProvider / WebSocket (`upstox_ws.py`)** (or **TrueData Real-Time WebSocket**, if a licensed vendor stream is contracted) into an automated intraday **1-minute L1 Option-Chain Snapshot Recorder** capturing simultaneous `(underlying_spot, option bid, ask, bid_size, ask_size, LTP, volume, OI)` every session into content-addressed daily archives.
   - *Why:* Creates a **100% verifiably `OBSERVED` (`GOLD`) multi-strike L1 option-chain archive** with exact UTC synchronization timestamps (`quote_synchrony_lag_ms <= 5000ms`), eliminating third-party historical bid/ask gaps permanently over time.

### 3.2 Practical Historical Intraday Fallback (`OHLCV + OI` Research Only)
- If intraday 1-minute historical options behavior is required *before* a 24-month L1 forward archive accumulates and without paying ₹12.5L+/yr NSE TBT / LSEG enterprise fees:
  - **Primary Practical Fallback:** **DhanHQ Basic Data API (`₹499/mo` + taxes; confirm active rate & terms)** (`POST /v2/charts/rollingoption`, **up to 5y at 1m**, subject to ±10 ATM strike window) OR **TrueData Custom Historical API quote** (ONLY if TrueData confirms in writing during 7-day trial that multi-year expired options archives include historical `Bid`/`Ask` ticks or clean 1m snapshots).
  - **Secondary Free Fallback:** **Upstox Plus** (6m rolling expired OHLCV+OI) + **ICICI Breeze** (3y 1s/1m OHLCV+OI, `5,000 req/day` throttled).
  - **Mandatory Guardrail:** Data ingested from DhanHQ/Upstox/Breeze lacks L1 bid/ask quotes and **must** carry `DataOrigin.OBSERVED` *trade/OHLCV* status with `bid=None, ask=None` -> downgraded to **`SILVER` / `BRONZE`** under `assess_option_quote_quality` and evaluated strictly with Phase 10.5 `ALLOW_SYNTHETIC_SPREAD_FALLBACK` + counterfactual friction widening, **never** misrepresented as `GOLD` L1 fill data.

### 3.3 Unresolved Questions Requiring Direct Vendor Verification Before Phase 13.2/13.3 Procurement
1. **TrueData:** Does a paid historical developer API tier unlock `bidask: true` L1 ticks deeper than 5 trading days for expired NIFTY/BANKNIFTY options (2020–present), what are the exact annual INR tariffs, and what strikes (all active strikes vs ATM band) are preserved?
2. **Global Datafeeds:** Does custom enterprise scoping extend `TICK` L1 (`BuyPrice`/`SellPrice`) option history beyond 1 calendar week / 1 month, and at what per-year archival fee?
3. **DhanHQ:** Confirm written subscription pricing (`₹499/mo` vs free trading tier FAQ discrepancy) and acceptable storage/retention terms for personal quantitative backtesting caches of `rollingoption` responses.
4. **NSE Data & Analytics:** Obtain current 2025/2026 official SFTP historical backfill quotation if full 2020–2025 historical F&O TBT or 1-minute L1 order-book reconstruction is prioritized over prospective recording.
5. **Commercial Entity Scope:** Confirm whether OptionsLab usage will remain strictly personal/internal research (`non-display internal` under broker/vendor plans) or ever serve external clients/advisory (which triggers mandatory NSE Data & Analytics redistribution licensing regardless of data vendor).

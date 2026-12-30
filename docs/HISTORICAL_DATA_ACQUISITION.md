# OptionsLab — Historical Market Data Acquisition & Format Verification (Phase 13.3)

**Status:** Complete (Stages 1, 2 & 7 Verified)  
**Authoritative Acquisition Manifest:** `data/historical_nse/sources/manifests/nse_acquisition_manifest.json`  
**Acquisition Date (UTC):** `2026-12-28T23:59:05.683338+00:00`  
**Acquired Files:** `58 / 58` (`23,013,749` bytes / `21.95 MiB`, zero HTML/failed pulls)  
**Blocked Sources:** `2` (`RBI 91-Day T-Bill`, `FBIL Overnight MIBOR`)

---

## 1. Stage 1 — Authentic Source File Acquisition Inventory

All raw source files are stored unmodified inside `data/historical_nse/sources/` and sealed verbatim with SHA-256 checksums into `RawSourceArchive`.

### 1.1 Reference Masters, Market Lot Tables & Upstox BOD Instrument Master (`3` files)

| Relative Path | Description | Publication Date | Size (Bytes) | SHA-256 | Source URL |
| --- | --- | --- | ---: | --- | --- |
| `reference/fo_mktlots.csv` | NSE F&O Market Lot Sizes | `2026-12-28` | `48,816` | `8dd55767192f814b4710c9fa240235651a096570e7f9c6958b057b3840ebeed9` | `https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv` |
| `reference/EQUITY_L.csv` | NSE Listed Equities Master ISIN Table | `2026-12-28` | `188,316` | `d20b072728f2ecbd84c0df1186098f4723b60ae39131cef0dec53716e8eb1eed` | `https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv` |
| `upstox/NSE.json.gz` | Upstox Public NSE BOD Instrument Master | `2026-12-28` | `2,269,771` | `d2e42c199ac045aeb5d84109bc96bc86398690b504f4095d152acd3c48d9209d` | `https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz` |

### 1.2 Official NSE Regulatory Circulars (`13` PDFs)

| Relative Path | Circular Ref & Topic | Publication Date | Size (Bytes) | SHA-256 | Source URL |
| --- | --- | --- | ---: | --- | --- |
| `reference/FAOP64621.pdf` | `NSE/FAOP/64621` — `RELIANCE` 1:1 Bonus Adjustment (Ex-date `2024-10-28`, Factor `2`, Lot `250->500`) | `2024-10-18` | `99,862` | `1c2018faa88f9eca3ef9cb98b11553de2c477f061414a83824ca7b27c46e3810` | `https://nsearchives.nseindia.com/content/circulars/FAOP64621.pdf` |
| `reference/FAOP64625.pdf` | `NSE/FAOP/64625` — Index Lot Revision Nov 2024 (`NIFTY 25->75`, `BANKNIFTY 15->30`, `FINNIFTY 25->65`) | `2024-10-18` | `104,109` | `ee1169239eed9cc06519537c6af53751e031903fe709b2bf296283412dc028f8` | `https://nsearchives.nseindia.com/content/circulars/FAOP64625.pdf` |
| `reference/FAOP68685.pdf` | `NSE/FAOP/68685` (`108/2025`) — Expiry Shift Thu->Tue eff `2025-08-28` EOD | `2025-06-23` | `257,851` | `8f7992ca6d069447cd41559c6f2c2867effc8baf7524bf2bde03714a8a1e0722` | `https://nsearchives.nseindia.com/content/circulars/FAOP68685.pdf` |
| `reference/FAOP68747.pdf` | `NSE/FAOP/68747` (`111/2025`) — Expiry Shift Transition Clarifications | `2025-06-25` | `181,366` | `e1b56024a511135ffd5c6c3c097881dd0ac2c37b15b5f61e94fe84e51cf66762` | `https://nsearchives.nseindia.com/content/circulars/FAOP68747.pdf` |
| `reference/FAOP70616.pdf` | `NSE/FAOP/70616` — Index Lot Revision (`NIFTY 75->65`, `BANKNIFTY 35->30`, `FINNIFTY 65->60`) | `2025-10-03` | `207,805` | `0718cf0cc7e6c74105dc946497369270fca807f59912586560c9552cad8050ef` | `https://nsearchives.nseindia.com/content/circulars/FAOP70616.pdf` |
| `reference/FA64232.pdf` | `NSE/FA/64232` — True-to-Label Exchange Txn Charges eff `2024-10-01` (Options Rs `35.03`/lakh) | `2024-09-27` | `104,198` | `85b816208f33bdd1c6c0d827b1ba996aba1fe08fe883a6d31c6a2c0ad55304a4` | `https://nsearchives.nseindia.com/content/circulars/FA64232.pdf` |
| `reference/FATAX56235.pdf` | `NSE/FATAX/56235` — STT Rates eff `2023-04-01` (Options Sell `0.0625%`) | `2023-04-01` | `173,940` | `ed11c6c149730167faab6b6079fcc475a8fe2ffe93cf594c39aca1ab157d99f4` | `https://nsearchives.nseindia.com/content/circulars/FATAX56235.pdf` |
| `reference/FATAX63809.pdf` | `NSE/FATAX/63809` — STT Rates eff `2024-10-01` (Options Sell `0.10%`, Futures Sell `0.02%`) | `2024-09-09` | `274,242` | `e72218a4aaffccfc5ea485c714bf83d019c2bb0a5ebb4724029552b0cd7fc31f` | `https://nsearchives.nseindia.com/content/circulars/FATAX63809.pdf` |
| `reference/FATAX73524.pdf` | `NSE/FATAX/73524` — STT Rates eff `2026-04-01` (Options Sell `0.15%`, Exercise `0.15%`, Futures `0.05%`) | `2026-03-31` | `358,718` | `f4cbd1f917f88dcb9d59b95e0e9ef8bbb98017edbbdd16669a3d40776416a9f6` | `https://nsearchives.nseindia.com/content/circulars/FATAX73524.pdf` |
| `reference/CMTR59722.pdf` | `NSE/CMTR/59722` — Official Trading Holidays 2024 (`14` weekday closures) | `2023-12-12` | `97,711` | `7157229ba94c179d280dd0d732da56d0992c482e862fac72d9d3879626c77c8a` | `https://nsearchives.nseindia.com/content/circulars/CMTR59722.pdf` |
| `reference/CMTR61518.pdf` | `NSE/CMTR/61518` — Parliamentary Election Holiday (`2024-05-20`) | `2024-04-08` | `68,003` | `8f44e5dab885e081e9809aa41cbc6017309cf35281d29655a219d822e6f31a39` | `https://nsearchives.nseindia.com/content/circulars/CMTR61518.pdf` |
| `reference/CMTR65587.pdf` | `NSE/CMTR/65587` — Official Trading Holidays 2025 (`14` weekday closures) | `2024-12-13` | `96,234` | `1e0f85615fbbcde9243dd6cafbbad4d9b581b8d2467fd9e27c0a4fe42a720c7d` | `https://nsearchives.nseindia.com/content/circulars/CMTR65587.pdf` |
| `reference/CMTR71775.pdf` | `NSE/CMTR/71775` — Official Trading Holidays 2026 (`15` weekday closures) | `2025-12-12` | `176,256` | `aa97e0afc0ce394097f2fc62631c68e3c2e4c7c23541ed35f21d9fc06b0dcacb` | `https://nsearchives.nseindia.com/content/circulars/CMTR71775.pdf` |

### 1.3 Aligned Multi-Year Derivatives, Equity EOD & Index/VIX Files (`42` files across `14` milestone trading dates)

| Trade Date | F&O Format | F&O File (`sha256[:12]`, bytes) | CM EOD File (`sha256[:12]`, bytes) | Indices/VIX File (`sha256[:12]`, bytes) | Milestone Significance |
| --- | --- | --- | --- | --- | --- |
| `2022-03-31` | Legacy | `fo_2022-03-31_legacy.csv.zip` (`8fad4e973c98`, `854,277`) | `cm_2022-03-31_legacy.csv.zip` (`68cf87ac7f8b`, `82,161`) | `ind_close_all_2022-03-31.csv` (`b169e2950ff3`, `9,633`) | FY22 Monthly Expiry (`NIFTY=50`, `BANKNIFTY=25`) |
| `2023-03-29` | Legacy | `fo_2023-03-29_legacy.csv.zip` (`fcccaf3f4101`, `662,974`) | `cm_2023-03-29_legacy.csv.zip` (`69af4bdac3c3`, `89,182`) | `ind_close_all_2023-03-29.csv` (`43e1d7a5f9fc`, `10,375`) | FY23 Holiday-shifted Monthly Expiry |
| `2024-03-28` | Legacy | `fo_2024-03-28_legacy.csv.zip` (`d3de1d8d7948`, `646,789`) | `cm_2024-03-28_legacy.csv.zip` (`dbe875a7a166`, `102,751`) | `ind_close_all_2024-03-28.csv` (`7ec765c64714`, `11,118`) | FY24 Good-Friday shifted (`BANKNIFTY=15`) |
| `2024-07-08` | UDiFF | `fo_2024-07-08_udiff.csv.zip` (`af47c5b8b6e0`, `1,170,530`) | `cm_2024-07-08_udiff.csv.zip` (`0ef55b77c30c`, `166,236`) | `ind_close_all_2024-07-08.csv` (`5176db1d59b2`, `12,015`) | NSE UDiFF Migration Day 1; `FINNIFTY` `40->25` split |
| `2024-10-25` | UDiFF | `fo_2024-10-25_udiff.csv.zip` (`42a8d2364b9e`, `1,338,180`) | `cm_2024-10-25_udiff.csv.zip` (`1bffc104f8ab`, `170,963`) | `ind_close_all_2024-10-25.csv` (`519fa83bf5aa`, `12,904`) | `RELIANCE` 1:1 Bonus Cum-date (`lot=250`) |
| `2024-10-28` | UDiFF | `fo_2024-10-28_udiff.csv.zip` (`4a585686f8b9`, `1,357,164`) | `cm_2024-10-28_udiff.csv.zip` (`d7864c97d02b`, `171,202`) | `ind_close_all_2024-10-28.csv` (`9a86abd5214a`, `12,613`) | `RELIANCE` 1:1 Bonus Ex-date (`lot=500`, strikes halved) |
| `2024-11-28` | UDiFF | `fo_2024-11-28_udiff.csv.zip` (`cc145d164cee`, `1,217,473`) | `cm_2024-11-28_udiff.csv.zip` (`d9c0dce6fa57`, `169,185`) | `ind_close_all_2024-11-28.csv` (`69c908eff8af`, `13,126`) | Post-`FAOP/64625` staggered lots (`NIFTY 25/75`, `BN 15/30`) |
| `2025-03-27` | UDiFF | `fo_2025-03-27_udiff.csv.zip` (`54b40b60b38c`, `1,258,656`) | `cm_2025-03-27_udiff.csv.zip` (`119b7b130a66`, `170,821`) | `ind_close_all_2025-03-27.csv` (`ee258b6aee15`, `14,369`) | FY25 Monthly Expiry (`NIFTY=75`, `BANKNIFTY=30`) |
| `2025-08-28` | UDiFF | `fo_2025-08-28_udiff.csv.zip` (`21cd1266d8c3`, `1,099,541`) | `cm_2025-08-28_udiff.csv.zip` (`6463738ec98f`, `173,305`) | `ind_close_all_2025-08-28.csv` (`6d140bf1ec79`, `15,267`) | Final Thursday Expiry (`FAOP/68685` EOD transition) |
| `2025-09-02` | UDiFF | `fo_2025-09-02_udiff.csv.zip` (`3f1540f30aa8`, `861,966`) | `cm_2025-09-02_udiff.csv.zip` (`1c19ba591721`, `176,702`) | `ind_close_all_2025-09-02.csv` (`e0289f52230c`, `15,013`) | First Tuesday Weekly Expiry (`FAOP/68685`) |
| `2025-09-30` | UDiFF | `fo_2025-09-30_udiff.csv.zip` (`fe30a48a4c95`, `1,096,363`) | `cm_2025-09-30_udiff.csv.zip` (`74106e2890f5`, `175,937`) | `ind_close_all_2025-09-30.csv` (`9c784930a9c4`, `15,129`) | First Tuesday Monthly Expiry (`FAOP/68685`) |
| `2025-10-28` | UDiFF | `fo_2025-10-28_udiff.csv.zip` (`a955e6a6e4d2`, `1,214,719`) | `cm_2025-10-28_udiff.csv.zip` (`1f6f87b2df8e`, `181,222`) | `ind_close_all_2025-10-28.csv` (`d47a7b505836`, `15,184`) | `FAOP/70616` Implementation EOD |
| `2026-03-24` | UDiFF | `fo_2026-03-24_udiff.csv.zip` (`416144294ac8`, `1,687,339`) | `cm_2026-03-24_udiff.csv.zip` (`5283531732ee`, `190,009`) | `ind_close_all_2026-03-24.csv` (`2ec8c397ebf0`, `15,802`) | FY26 Pre-Apr-1 STT Cycle (`NIFTY=65`, `BN=30`, `FN=60`) |
| `2026-12-22` | UDiFF | `fo_2026-12-22_udiff.csv.zip` (`1ac6cec94c7a`, `1,420,255`) | `cm_2026-12-22_udiff.csv.zip` (`2404cb8ba73c`, `210,199`) | `ind_close_all_2026-12-22.csv` (`53878c7b0f82`, `17,902`) | Post-Apr-2026 `FATAX/73524` STT Cycle & Dec-26 splits |

### 1.4 Licensing Conditions & Explicit Technical Blockers

- **Licensing:** Public NSE archival Bhavcopy CSVs and Exchange Circulars (`nsearchives.nseindia.com`) are used strictly for internal technical/quantitative verification and non-commercial research. Redistribution or commercial real-time market-data display requires direct NSE DotEx/Exchange licensing. Upstox public BOD instrument masters (`assets.upstox.com`) carry current active contracts only.
- **Verified Blockers Recorded (`BlockedSourceRecord`):**
  1. **RBI 91-Day T-Bill (`RBI_FBIL_RATE_UNVERIFIED`):** `https://dbie.rbi.org.in/` failed TLS SAN verification; `https://data.rbi.org.in/DBIE/` renders an interactive SAP BI Angular SPA; `https://www.rbi.org.in/Scripts/BS_viewWssExtract.aspx` requires interactive ASP.NET WebForm postback JS.
  2. **FBIL Overnight MIBOR (`RBI_FBIL_RATE_UNVERIFIED`):** `https://www.fbil.org.in/#/home` renders an interactive Angular SPA with no unauthenticated static CSV download endpoint.
  - Both risk-free-rate raw CSV parsers (`parse_raw_rbi_fbil_rates_csv`) remain **fail-closed (`BLOCKED_MISSING_OFFICIAL_SAMPLE`)** until authentic CSV/Excel exports are manually/browser-acquired under applicable terms.

---

## 2. Stage 2 — Raw Format Verification Findings

Direct byte-for-byte inspection of all downloaded official artifacts verified these exact format invariants (no headers guessed or synthesized):

1. **NSE Legacy CM EOD (`NSE_CM_EOD_LEGACY_CSV`):** Comma-delimited UTF-8, `DD-MMM-YYYY` (`31-MAR-2022`), 13 required headers (`SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN`). Unadjusted raw cash OHLCV.
2. **NSE UDiFF CM EOD (`NSE_CM_EOD_UDIFF_CSV`):** ISO `YYYY-MM-DD` dates (`TradDt`, `BizDt`), `TckrSymb`, `SctySrs`, `OpnPric`, `HghPric`, `LwPric`, `ClsPric`, `TtlTradgVol`. Preserved unadjusted alongside explicit `RELIANCE` corporate-action record (`CA_RELIANCE_BONUS_1_1_20241028`).
3. **NSE Indices Daily & India VIX (`NSE_INDICES_DAILY_CSV`):** 13 headers (`Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,...,Volume,Turnover (Rs. Cr.),...`) with `DD-MM-YYYY` dates across 2022–2026. `India VIX` carries `Volume = "-"` (non-tradable index; adapter enforces non-positive/zero dash volume cleanly).
4. **NSE F&O Legacy vs UDiFF Bhavcopy (`NSE_FO_LEGACY_CSV` / `NSE_FO_UDIFF_CSV`):**
   - Legacy F&O CSV **omits contract lot sizes** (`CONTRACTS`, `VAL_INLAKH`, `OPEN_INT`) and uses `DD-MMM-YYYY`.
   - UDiFF F&O CSV carries `NewBrdLotQty` per contract row cleanly, capturing exact staggered expiry transitions (`FINNIFTY 40->25` on `2024-07-08`; `NIFTY 25/75`, `BANKNIFTY 15/30`, `FINNIFTY 25/65` on `2024-11-28`; `TCS/INFY/HDFCBANK` Dec-26 vs Jan-27 splits on `2026-12-22`).
   - UDiFF also records `LastPric = 0.00` for untraded strike rows (`16,351` across the 14-day dataset) while preserving positive `SttlmPric` (or `0.00` for `191` deep-OTM expired contracts on expiry day). Therefore Bhavcopy ingestion explicitly passes `QualityPolicyConfig(reject_zero_price_options=False)` while still rejecting negative prices (`invalid_price_count = 0`).
   - **Critical expiry-day invariant discovered & fixed:** `derive_historical_contracts_from_bhavcopy` now sets `effective_to_utc = 18:29:59 UTC` (`23:59:59 IST`) on `expiration_date` so expiry-day `15:30 IST` (`10:00 UTC`) close settlement quotes remain within `[effective_from_utc, effective_to_utc)`.
5. **NSE `fo_mktlots.csv` (`NSE_FO_MKTLOTS_CSV`):** Fixed-width whitespace-padded headers and values requiring stripped column matching across variable 3–4 forward expiry month columns (`DEC-26`..`MAR-27`).
6. **NSE `EQUITY_L.csv` (`NSE_EQUITY_MASTER_CSV`):** Leading-space headers (`" SERIES"`, `" DATE OF LISTING"`, `" PAID UP VALUE"`, `" MARKET LOT"`, `" ISIN NUMBER"`, `" FACE VALUE"`). Verified and ingested via `ingest_nse_equity_master_file` for target equities (`RELIANCE`, `TCS`, `INFY`, `HDFCBANK`; `4` ISIN records).
7. **Upstox BOD `NSE.json.gz` (`UPSTOX_BOD_JSON`):** `90,783` total records; full-file ingestion without segment/symbol scoping hits corporate/sovereign debt tokens (`BHARATBOND-APR31`) rejected by Upstox regex validation in `upstox_instruments.py`. Filtering `segment in {"NSE_EQ", "NSE_FO", "NSE_INDEX"}` for target underlyings inside `parse_upstox_bod_instruments_adapter` yields `4,684` active canonical contracts/instruments while sealing the full unmodified `.json.gz` in `RawSourceArchive`.

---

## 3. Stage 7 — Prospective Upstox L1 Capture Readiness

Implemented in `market_data/foundation/l1_recorder.py`:

- **Credential & Authorization Governance:**
  - `inspect_upstox_l1_readiness` checks runtime `AppSettings` (`market_data_provider == "upstox"`, presence of `OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN`, `OPTIONSLAB_MARKET_DATA_API_KEY`, `OPTIONSLAB_MARKET_DATA_API_SECRET`) and explicit `explicit_user_authorization=True`.
  - **Zero credentials in source control**; `UpstoxAuthReadinessReport` records only boolean flags (`auth_token_present`, etc.) and never emits token strings.
  - `UpstoxProspectiveL1Recorder.require_live_authorization()` fails closed (`ProviderAuthenticationError`) whenever provider != `"upstox"`, daily OAuth2 token is absent, or `explicit_user_authorization=False`.
- **Required Captured Fields & Epistemic Isolation:**
  - Captures `underlying_spot`, `option_bid`, `option_ask`, `bid_size`, `ask_size`, `volume`, `open_interest`, `exchange_timestamp_utc` (`quote_timestamp_utc`), and `local_receipt_timestamp_utc` (`available_at_utc`, enforced `>= quote_timestamp_utc`).
  - REST `OptionChainSnapshot` normalization invokes `assemble_option_chain_snapshot(mode=ChainAssemblyMode.OBSERVED_L1_QUOTES)` requiring two-sided `bid <= ask`, `bid_size > 0`, `ask_size > 0`, spot-lag synchrony `<= 5s`, and `DataOrigin.OBSERVED` -> achieving `HistoricalDataGrade.GOLD` (`contains_executable_l1_quotes=True`).
  - Historical EOD settlement quotes (`DataOrigin.EXCHANGE_SETTLEMENT`) are structurally prohibited from entering `OBSERVED_L1_QUOTES` assembly or claiming `OBSERVED_L1_SIZE` slippage modeling.

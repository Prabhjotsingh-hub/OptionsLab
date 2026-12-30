# OptionsLab — Historical NSE Dataset Coverage & Catalog Report (Phase 13.3)

**Catalog ID:** `phase133_nse_dataset_catalog_v1`  
**Catalog Checksum (SHA-256):** `6d1a331e4ea21d1214c3eaeb63b534c84226bee7c3f5f645314ca3e676f43670`  
**Representative Span Covered:** `2022-03-31` to `2026-12-22` (`14` milestone sessions across `1,191` expected trading days)  
**Target Derivatives Underlyings (`7`):** `NIFTY`, `BANKNIFTY`, `FINNIFTY`, `RELIANCE`, `TCS`, `INFY`, `HDFCBANK`

---

## 1. Stage 4 — Multi-Year Derivatives & Spot Coverage Summary

All `14` milestone dates ingested end-to-end with **zero conflicts (`conflict_record_count = 0`)** and **zero invalid/negative prices (`invalid_price_count = 0`)**:

| Trade Date | F&O Format | Option Rows (`64,521` total) | Expiries on Date | `LastPric=0.00` (Untraded) | `SttlmPric=0.00` (Expired OTM) | India VIX Close | NIFTY Spot | RELIANCE Spot | Observed F&O Lot Sizes (`NIFTY / BN / FN / REL`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2022-03-31` | Legacy | `7,133` | `31` | `0` | `110` | `20.56` | `17,464.75` | `2,634.75` | `50 / 25 / 40 / 250` (`TCS=150`, `INFY=300`, `HDFC=550`) |
| `2023-03-29` | Legacy | `4,881` | `25` | `0` | `5` | `13.63` | — | — | `50 / 25 / 40 / 250` (`TCS=175`, `INFY=400`, `HDFC=550`) |
| `2024-03-28` | Legacy | `4,897` | `32` | `0` | `0` | `12.83` | — | — | `50 / 15 / 40 / 250` |
| `2024-07-08` | UDiFF | `5,377` | `34` | `2,347` | `54` | `13.60` | — | — | `25 / 15 / 40&25 / 250` |
| `2024-10-25` | UDiFF | `4,777` | `32` | `2,024` | `0` | `14.63` | — | — | `25 / 15 / 25 / 250` (RELIANCE pre-bonus) |
| `2024-10-28` | UDiFF | `4,837` | `32` | `1,980` | `0` | `14.29` | — | — | `25 / 15 / 25 / 500` (RELIANCE ex-bonus) |
| `2024-11-28` | UDiFF | `3,727` | `27` | `1,257` | `0` | `15.21` | — | — | `25&75 / 15&30 / 25&65 / 500` (`FAOP/64625` split) |
| `2025-03-27` | UDiFF | `3,956` | `18` | `940` | `0` | `13.30` | — | — | `75 / 30 / 65 / 500` |
| `2025-08-28` | UDiFF | `3,646` | `18` | `1,128` | `7` | `12.18` | — | — | `75 / 35 / 65 / 500` (`HDFCBANK=1100`) |
| `2025-09-02` | UDiFF | `3,481` | `18` | `1,450` | `8` | `11.40` | — | — | `75 / 35 / 65 / 500` (`FAOP/68685` Tue weekly #1) |
| `2025-09-30` | UDiFF | `3,692` | `18` | `1,203` | `7` | `11.07` | — | — | `75 / 35 / 65 / 500` (`FAOP/68685` Tue monthly #1) |
| `2025-10-28` | UDiFF | `3,954` | `18` | `1,087` | `0` | `11.95` | — | — | `75 / 35 / 65 / 500` (`FAOP/70616` eff EOD) |
| `2026-03-24` | UDiFF | `5,469` | `18` | `1,692` | `0` | `24.74` | — | — | `65 / 30 / 60 / 500` |
| `2026-12-22` | UDiFF | `4,694` | `18` | `1,243` | `0` | `13.38` | `25,465.20` | `1,235.00` | `65 / 30 / 60 / 500` (`TCS 225/250`, `INFY 400/500`, `HDFC 650/750`) |

**Aggregate Option Chain Coverage (EOD Settlement Only):**
- Distinct underlyings: `7`
- Distinct option contracts (across contract revisions): `49,477`
- Distinct expiration dates: `170`
- Distinct strikes: `1,200`
- Spot closes verified for all `7` underlyings across all `14` dates (`BANKNIFTY 36,373.60 -> 62,739.00`, `FINNIFTY 17,147.15 -> 28,250.80`, `NIFTY 17,464.75 -> 25,465.20`, `RELIANCE 2,634.75 -> 1,235.00` raw unadjusted post-1:1 bonus, `TCS 3,739.95 -> 2,533.00`, `INFY 1,906.85 -> 1,118.10`, `HDFCBANK 1,470.35 -> 864.70`).

---

## 2. Structural Rules, Corporate Actions & Fee Regimes Integrated

1. **Expiry Calendar Shift (`NSE/FAOP/68685` & `NSE/FAOP/68747`):**
   - Weekly `NIFTY` & Monthly index/stock expiries mapped from Thursday (`target_weekday=3`) up to `2025-08-28`, shifting to Tuesday (`target_weekday=1`) effective `2025-08-29`.
   - Observed directly in Bhavcopy: `2025-08-28` (Thu), `2025-09-02` (Tue weekly), `2025-09-30` (Tue monthly).
2. **Corporate Action & Lot Size Continuity (`NSE/FAOP/64621`, `64625`, `70616`):**
   - `CA_RELIANCE_BONUS_1_1_20241028`: causal visibility at `2024-10-18T13:00:00Z`, ex-date `2024-10-28`, strike/price factor `0.5`, multiplier/lot factor `2` (`250 -> 500`), verified against `2024-10-25` vs `2024-10-28` UDiFF Bhavcopies.
   - Across multi-date UDiFF runs, staggered lot-size revisions on open contracts (`NIFTY 25->75`, etc.) are persisted via linked `InstrumentRevisionLink` versions (`:V2_L75`) rather than triggering spurious catalog overwrite conflicts.
3. **Trading Holidays (`NSE/CMTR/59722`, `61518`, `65587`, `71775`):**
   - `44` official weekday closures across `2024` (`15` incl. `2024-05-20` election holiday), `2025` (`14`), and `2026` (`15`). Calendar marks `is_authoritative_exchange_calendar=False` explicitly because `2022`–`2023` NSE holiday circulars were not separately archived.
4. **Effective-Dated Option Transaction Fee & STT Schedules (`FA64232`, `FATAX56235`, `63809`, `73524`):**
   - `2022-01-01` .. `2023-03-31`: STT sell `0.05%`, exercise `0.125%`, pre-True-to-Label slab fee baseline `0.05%`.
   - `2023-04-01` .. `2024-09-30`: `NSE/FATAX/56235` STT sell `0.0625%`, exercise `0.125%`.
   - `2024-10-01` .. `2026-03-31`: `NSE/FA/64232` exchange txn `0.03503%` (`Rs 35.03/lakh`) + `NSE/FATAX/63809` STT sell `0.10%`, exercise `0.125%`.
   - `2026-04-01` .. onward: `NSE/FATAX/73524` STT sell `0.15%`, exercise `0.15%` + `NSE/FA/64232` exchange txn `0.03503%`.

---

## 3. Stage 6 — Reproducible Dataset Catalog Inventory

| Dataset Identifier | Kind | Primary Source Format | Date Span | Instruments | Records | Files | Grade | Quality Status | Known Gaps |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| `NSE_FO_BHAVCOPY_MULTIYEAR_2022_2026` | `DERIVATIVES_BHAVCOPY` | `NSE_FO_LEGACY_CSV` / `UDIFF` | `2022-03-31` -> `2026-12-22` | `7` F&O symbols | `64,521` | `14` | `BRONZE` | `PARTIALLY_COMPLETE` | Representative 14-date milestone series (`1,177` intermediate trading days absent); EOD settlement/OHLC only, zero L1 bid/ask quotes |
| `NSE_CM_AND_INDEX_EOD_2022_2026` | `EQUITY_INDEX_EOD` | `NSE_CM_EOD_*` / `INDICES` | `2022-03-31` -> `2026-12-22` | `7` underlyings | `98` | `28` | `SILVER` | `PARTIALLY_COMPLETE` | Aligned to the 14 milestone sessions; unadjusted raw prices alongside explicit CA events |
| `NSE_INDIA_VIX_DAILY_2022_2026` | `INDIA_VIX` | `NSE_INDICES_DAILY_CSV` | `2022-03-31` -> `2026-12-22` | `INDIAVIX` | `14` | `14` | `SILVER` | `PARTIALLY_COMPLETE` | Aligned to 14 milestone sessions; volume empty (`-`) |
| `NSE_FO_LOT_SIZE_HISTORY_2022_2026` | `LOT_SIZE_HISTORY` | `NSE_FO_MKTLOTS_CSV` + UDiFF | `2022-01-01` -> `2027-01-01` | `7` F&O symbols | `116` | `1` (`fo_mktlots.csv`) | `SILVER` | `COMPLETE` | Covers 2022–2026 historical/circular schedules + forward `fo_mktlots.csv` step revisions (`DEC-26`..`MAR-27`) |
| `NSE_OFFICIAL_CIRCULARS_RULES_2022_2026` | `TRANSACTION_FEE_SCHEDULE` | `NSE_CIRCULAR_PDF` (canonical bundle) | `2022-01-01` -> `2026-04-01` | `7` F&O symbols | `20` | `1` (canonical bundle) | `SILVER` | `COMPLETE` | 2022–2023 holiday circulars not separately archived; 2024–2026 holidays, `FAOP`, `FA64232` & `FATAX` complete |
| `NSE_AND_UPSTOX_INSTRUMENT_MASTER_2026` | `INSTRUMENT_MASTER` | `NSE_EQUITY_MASTER_CSV` / `UPSTOX_BOD_JSON` | `2026-12-28` -> `2026-12-28` | `8` master scopes | `4,688` | `2` (`EQUITY_L.csv`, `NSE.json.gz`) | `SILVER` | `COMPLETE` | Active BOD snapshot (`4,684`) + `EQUITY_L.csv` ISINs (`4`); expired contracts derived from Bhavcopies |

### Unavailable / Blocked Datasets

- **`RISK_FREE_RATE` (`UNAVAILABLE`):** `RBI 91D T-Bill` (`dbie.rbi.org.in`, `data.rbi.org.in`, `BS_viewWssExtract.aspx`) and `FBIL Overnight MIBOR` (`fbil.org.in`) blocked by SSL SAN mismatch / interactive SPAs / ASP.NET WebForm postbacks.
- **Historical Option L1 Quotes (`UNAVAILABLE`):** `0` observed bid/ask quotes or bid/ask sizes in NSE historical EOD archives.

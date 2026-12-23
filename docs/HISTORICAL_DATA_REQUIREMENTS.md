# OptionsLab — Historical Market Data Requirements Specification

**Phase:** 10.1–10.10 (Specification & Implemented Historical Data Architecture)
**Baseline Anchor:** `581efd94442d5ae66573fd99e547e1cae129d15c` -> Closed at Phase 10.10
**Target Market Primary Scope:** Indian Listed Equity & Index Derivatives (NSE NFO / BSE BFO), Extensible Multi-Asset Architecture

---

## 1. Design Principles & Non-Fabrication Invariants

Historical options backtesting fails most frequently not in payoff arithmetic, but in corrupted, survivorship-biased, or silently fabricated historical inputs. This specification establishes mandatory invariants building on existing OptionsLab contracts (`core/models/market.py`, `core/models/market_data.py`, `market_data/instruments.py`, `core/validators.py`):

1. **Zero Silent Quote Fabrication:** Following `MarketQuote` (`core/models/market.py`), missing `bid`, `ask`, `last_price`, `bid_size`, `ask_size`, `volume`, or `open_interest` fields remain explicitly `None`. A missing bid/ask quote **must never** be filled silently using `last_price` (LTP), `close`, `mid_price`, or BSM theoretical prices.
2. **Observation vs. Reconstruction Separation:** Actual recorded historical market observations (`DataOrigin.OBSERVED`) are strictly separated from reconstructed, adjusted, interpolated, or synthetic series (`DataOrigin.EXCHANGE_SETTLEMENT`, `DataOrigin.CORPORATE_ACTION_ADJUSTED`, `DataOrigin.SYNTHETIC_THEORETICAL`, `DataOrigin.INTERPOLATED`) via mandatory provenance typing. Synthetic or interpolated option prices are **rejected by default** for executable fills.
3. **Immutable Point-in-Time Contract Identity:** Active and expired option contracts must persist permanently in an append-only historical instrument catalog. Existing live BOD parsers (`market_data/providers/upstox_instruments.py`, `market_data/providers/angelone_instruments.py`) drop expired contracts after expiry day; historical backtesting requires versioned, non-overwriting contract lifecycles.
4. **Pure-`Decimal` Boundary Compatibility:** All normalized historical prices, strikes, quantities, lot multipliers, tick sizes, funding rates, and dividend amounts remain strict finite `Decimal` values (`>= 0` or `> 0` as domain-constrained) with UTC `datetime` timestamps (`ADR-003`, `ADR-004`).

---

## 2. Historical Market Data Taxonomy (NSE / Indian Derivatives Focus)

### 2.1 Underlying Historical Prices & Index Levels
- **Required Fields:** `instrument_id`, `bar_timestamp` (UTC close of bar interval), `available_at_utc` (earliest causal timestamp the bar or closing level became public/tradable), `interval` (`BarInterval`: `1m`, `5m`, `15m`, `1h`, `1d`), `open`, `high`, `low`, `close`, `adjusted_close` (`Decimal | None`), `volume` (`Decimal >= 0`; `None` or explicit `0` policy for non-tradable spot indices such as `NIFTY 50` / `INDIA VIX`), `currency="INR"`, `source`, `quality_status`.
- **Raw vs. Adjusted Separation:**
  - *Option Moneyness & Strike Comparison:* Must use **unadjusted historical underlying spot** synchronized with the historical unadjusted (or co-adjusted) option strike series of that date. Comparing an adjusted spot price after splits/bonuses against unadjusted historical option strikes creates catastrophic artificial deep-ITM/OTM errors.
  - *Return / Volatility / Beta Series:* Use `adjusted_close` explicitly (`HistoricalOHLCVSeries.to_price_observations(use_adjusted_close=True)` as enforced in `market_data/alignment.py`) when computing historical volatility or benchmark total returns.

### 2.2 Historical Option Contract Identity & Immutable Lifecycle
Indian exchange option specifications change frequently over multi-year backtests (e.g., NSE NIFTY/BANKNIFTY lot size revisions in Apr 2024 / Nov 2024, weekly expiry day shifts between Thursday/Wednesday/Monday, Bank Nifty weekly discontinuation in Nov 2024, SEBI contract-multiplier adjustments on corporate actions).

Define an immutable point-in-time record `HistoricalInstrumentVersion`:

| Field | Type / Constraint | Purpose |
| :--- | :--- | :--- |
| `canonical_contract_id` | `str` (`EXC:SEG:UNDERLYING:YYYYMMDD:CE/PE:STRIKE:REV`) | Stable collision-free identity across exchange token recycling |
| `exchange` / `segment` | `str` (`NSE`, `NFO`, `BSE`, `BFO`) | Venue and derivatives segment |
| `exchange_symbol` / `exchange_token` | `str` / `str \| None` | Provider/venue identifier valid strictly inside `[effective_from_utc, effective_to_utc)` |
| `underlying_asset_id` | `str` | Links to canonical `UnderlyingAsset` |
| `option_type` | `OptionType` (`CALL` / `PUT`) | Payoff right |
| `exercise_style` | `ExerciseStyle` (`EUROPEAN` on NSE equity & index options) | Must never default silently |
| `settlement_type` | `SettlementType` (`CASH` for NSE index options; `PHYSICAL` for NSE single-stock options) | Governs expiry handling & delivery risk |
| `strike_price` | `Decimal > 0` | Point-in-time contractual strike in `currency` |
| `expiration_date` | `date` | Contractual expiry date (IST exchange calendar) |
| `multiplier` (lot size) | `Decimal > 0` | Exact point-in-time lot size (`CanonicalInstrumentRecord.multiplier`); must vary cleanly across revisions |
| `tick_size` | `Decimal > 0` | Minimum price increment (e.g., `Decimal("0.05")`) for realistic quote rounding & limit checks |
| `freeze_quantity` | `Decimal \| None` | NSE per-order maximum quantity ceiling before order splitting/rejection |
| `effective_from_utc` / `effective_to_utc` | `datetime` | Half-open `[from, to)` validity interval (supports corporate-action revisions without mutating past records) |
| `lifecycle_status` | `InstrumentStatus` (`ACTIVE`, `SUSPENDED`, `EXPIRED`, `INACTIVE`) | Prevents trading suspended or delisted contracts |
| `is_weekly` | `bool \| None` | Distinguishes weekly vs monthly series (matching `CanonicalInstrumentRecord.is_weekly`) |
| `parent_revision_id` | `str \| None` | Points to prior contract version when split/bonus/merger alters multiplier or strike |

> **Survivorship Bias Rule:** All contracts listed at any point during the backtest window—including expired weekly/monthly strikes, delisted F&O stocks (excluded from F&O segment), and adjusted corporate-action strikes—must be retained in the catalog. Point-in-time valid strike ladders (`strike_step_interval`, e.g., `50` vs `100` on NSE index chains) must be observed directly from the snapshot contracts rather than assumed constant across historical years.

### 2.3 Historical Option-Chain Snapshots & Quote Granularity
Extend `OptionChainEntry` (`core/models/market_data.py`) concepts to a dedicated historical snapshot schema `HistoricalOptionChainSnapshot`:
- **Snapshot Header:** `underlying_asset_id`, `underlying_quote`, `observation_timestamp_utc`, `available_at_utc`, `session_status: TradingSessionStatus`, `source: str`, `snapshot_hash: str` (SHA-256), `data_grade: HistoricalDataGrade`.
- **Per-Contract Entry (`HistoricalOptionQuoteRecord`):**
  - `contract_version: HistoricalInstrumentVersion`
  - **Quotes (`Decimal | None`):** `bid`, `ask`, `bid_size`, `ask_size`, `last_price`, `closing_settlement_price` (exchange T+0 closing/theoretical mark), `vwap`.
  - **Activity & Positioning (`Decimal | None`):** `volume` (contracts or units explicitly tagged via `quantity_unit`), `turnover_value`, `open_interest` (`Decimal >= 0`), `change_in_open_interest` (signed `Decimal | None`, optional derived from prior EOD snapshot if absent), `traded_contract_count`.
  - **Provider Analytics (Strictly Isolated from Core Analytics):** `provider_implied_volatility`, `provider_delta`, `provider_gamma`, `provider_theta`, `provider_vega`, `provider_rho`, clearly tagged as untrusted third-party inputs never silently substituted for OptionsLab `core.volatility` / `core.greeks` outputs (`Stage 7.1` Rule 4).
  - **Data Origin & Grade:** `data_origin: DataOrigin`, `entry_grade: HistoricalDataGrade`.
  - **Bid/Ask Timing Alignment Flag:** `quote_synchrony_lag_ms: int | None` capturing difference between option quote timestamp and underlying spot timestamp.

### 2.4 Risk-Free Rate, Dividend & Forward Assumptions
Because NSE options trade against futures/forward levels implied by cost-of-carry (futures often trade at a basis relative to spot due to repo/dividend expectations), Phase 10 requires explicit term-aware interest and dividend curves:
- **Risk-Free Rate Curve (`HistoricalRateObservation`):** Versioned UTC time series indexed by `(currency, rate_benchmark, tenor_days)` — e.g., NSE MIBOR / RBI 91-Day T-Bill / FBIL OIS rates in India — rather than a single static hardcoded constant (`r = 0.05`). Forward-looking leakage ban: at timestamp $t$, only rate publications with `available_at_utc <= t` may be queried.
- **Dividends & Carry:**
  - *Single-Stock Options:* Explicit historical **ex-dividend calendar** `(asset_id, ex_date, record_date, amount_per_share, dividend_type: ORDINARY | EXTRAORDINARY)` for discrete adjustment checks, plus optional continuous dividend-yield series for BSM approximation.
  - *Index Options (`NIFTY`, `BANKNIFTY`):* Supports either exogenous historical dividend yield series OR **synthetic futures/put-call parity implied forward carry** computed strictly from simultaneous ATM Call & Put quotes at timestamp $t$ (`F_t = K + e^{rT}(C_mid - P_mid)`), tagged explicitly as `RateCarrySource.PUT_CALL_IMPLIED_FORWARD` and validated against staleness/arbitrage bounds.

### 2.5 Corporate Actions & Adjustment Rules (NSE / BSE Conventions)
NSE Clearing applies specific F&O adjustments upon splits, bonuses, rights issues, mergers, and extraordinary dividends exceeding threshold percentage of market price (historically 2% under SEBI/NSE rules, parameterized rather than hardcoded):
1. **Adjustment Factor ($F_{\text{adj}}$) Event Record (`CorporateActionEvent`):** Captures `(asset_id, ex_date, action_type, adjustment_factor, strike_multiplier, lot_multiplier, cash_in_lieu_per_contract, effective_utc)`.
2. **Contract Revision Without Historical Mutation:** At `ex_date` pre-market open, open option holdings in old `contract_version` transition deterministically into new `contract_version` (`new_strike`, `new_multiplier`) via non-realized **Position Conversion Event**, recording any exchange-mandated cash compensation in the Cash Ledger separately from trading P&L.
3. **Never Mix Adjusted Underlying With Unadjusted Option Strikes:** Backtest queries bind underlying spot & option chain under identical adjustment state (`UNADJUSTED_POINT_IN_TIME` inside strategy replay; `TOTAL_RETURN_ADJUSTED` strictly for factor/benchmark return regression).

### 2.6 Trading Calendars, Sessions, Holiday-Shifted Expiries & Settlement Conventions
- **Authoritative Calendar (`ExchangeCalendar`):** Explicit versioned holiday calendar & trading schedule (`NSE_FO`, `NSE_EQ`, `BSE_FO`) operating in IANA `Asia/Kolkata` (`+05:30` constant, converted explicitly to UTC per `ADR-004`):
  - Pre-open session (`09:00–09:08 IST` equity spot), regular continuous session (`09:15–15:30 IST`), special Muhurat sessions, unplanned trading halts / circuit-breaker stops.
  - **Settlement Window (`15:00–15:30 IST` VWAP):** NSE spot & index closing prices are 30-minute weighted averages rather than last trade tick; EOD simulation strategies must record whether spot valuation uses `15:29` last-tradable quote vs `15:30` published close (`available_at_utc` after ~`15:40–16:00 IST`).
  - **Holiday-Shifted Expiry Rule:** If scheduled expiry falls on a declared exchange holiday, NSE advances expiry to the preceding trading business day (even for unexpected mid-week declared holidays if known prior to holiday announcement — handled via versioned calendar snapshots `calendar_known_as_of`!).

---

## 3. Data Provenance, Quality Grades & Exclusion Policy

### 3.1 Provenance Metadata (`HistoricalDataProvenance`)
Every historical file, API extract, or snapshot bundle must attach:
- `dataset_id: str`, `provider_id: str`, `ingestion_pipeline_version: str`
- `source_uri_or_batch: str` (non-secret identifier), `raw_checksum_sha256: str`, `normalized_checksum_sha256: str`
- `retrieved_at_utc: datetime`, `available_at_utc: datetime`, `data_origin: DataOrigin`
- `known_gaps_disclosed: tuple[str, ...]`

### 3.2 Historical Data Quality Grading (`HistoricalDataGrade`)

| Grade | Qualification Criteria | Allowed Uses in Backtest |
| :--- | :--- | :--- |
| **`GOLD`** | `DataQualityStatus.VALID`, `DataOrigin.OBSERVED`, simultaneous spot & option quote timestamps within configured sync threshold (e.g., $\le 5\text{s}$), strictly positive `bid` and `ask` (`0 < bid <= ask`), present `bid_size > 0` & `ask_size > 0` (or explicit tick depth), passes put-call / monotonic no-arbitrage sanity check | Eligible for L1/depth **executable fills**, MTM valuation, IV inversion, & VaR backtesting |
| **`SILVER`** | Observed quote (`DataOrigin.OBSERVED`) with either `bid` & `ask` missing sizes (`bid_size`/`ask_size` `None`), OR `STALE` within soft tolerance, OR EOD NSE Bhavcopy official closing/settlement quote (`closing_settlement_price` + `volume` / `OI` without L1 bid/ask) | Permitted **only** for MTM / EOD valuation OR explicit fallback execution with configurable punitive spread model (never zero spread!) + mandatory `FALLBACK_EXECUTION_USED` warning |
| **`BRONZE`** | Partial observations (`PARTIAL` / `INDICATIVE`), `last_price` / LTP only with absent bid/ask and absent settlement price, OR asynchronous spot/option lag exceeding sync bound, OR synthetic/interpolated IV marks | Allowed strictly for **mark diagnostics / exploratory coverage reporting**. Rejected for live fill simulation unless explicit degraded research override + prominent report flag |
| **`REJECTED`** | `DataQualityStatus.SUSPECT`, inverted spread (`bid > ask`), negative prices/sizes/OI, high < low bar envelope violations, post-expiry timestamps (`obs_date > expiration_date`), future timestamp (`quote_timestamp > available_at_utc`), or broken spot/currency identity | **Unconditionally excluded** from execution, MTM, and calibration; counted explicitly in `rejected_observation_counts` diagnostics |

---

## 4. Provider Landscape & Abstraction Requirements (Zero Assumed Subscription)

OptionsLab does **not** assume access to any commercial historical options database, paid tick vendor, or third-party broker archive. Inspection of existing providers in `market_data/providers/` demonstrates concrete structural gaps:

| Provider / Source | Current Status in Repo | Underlying OHLCV History | Historical Expired Option Chains (Strikes/Bid-Ask) | Limitations & Adapter Needs |
| :--- | :--- | :--- | :--- | :--- |
| **Upstox API** (`upstox.py`, `upstox_instruments.py`) | Implemented (Live REST/WS) | Yes (`1m`, `5m`, `15m`, `1h`, `1d`, `1wk`, `1mo`) | **Live active chain only** (`/v2/option/chain`); expired option keys purged daily from BOD master | Supports accumulating forward EOD/intraday snapshots; no multi-year expired strike tick archive via basic REST |
| **Angel One SmartAPI** (`angelone.py`, `angelone_instruments.py`) | Implemented (Live REST/WS) | Yes (`1m`, `5m`, `15m`, `1h`, `1d`; rejects `1wk`/`1mo`) | **None natively** (`get_option_chain` raises `ProviderUnavailableError`) | Usable for spot candles & forward tick capture via WS; needs external archive for historical chains |
| **NSE F&O Bhavcopy / Official Archive CSVs** (`bhavcopy.py`) | Implemented (Stage 10.3 Legacy & UDiFF CSV parsers + ingestion coordinator) | EOD official close | **Official daily EOD per contract** (`OPEN/HIGH/LOW/CLOSE/SETTLE_PR`, `CONTRACTS`, `OPEN_INT`, `CHG_IN_OI`, expiry, strike, option type) | Free/official NSE daily data, **lacks L1 bid/ask quotes & intraday bars** -> grades as `SILVER` (EOD settlement/close only, rejected by default for strict L1 fills) |
| **Self-Captured Live Snapshots / Commercial Tick Vendors** (TrueData, GlobalDataFeeds, NSE Data & Analytics, local Parquet) *(Future Adapter)* | Not implemented | Tick / 1m–1d | Yes (L1 bid/ask/qty, trades, OI if vendor provides) | Requires schema-enforced normalization adapter mapping vendor timestamps to UTC and verifying no survivorship gaps |
| **Offline Synthetic / Replay Fixture Provider** (`MockHistoricalDataProvider`) | Implemented (Stage 10.3) | Full deterministic fixtures | Full deterministic snapshots | Enables 100% offline reproducible testing & golden-oracle runs without network or API keys |

### Required Historical Data Provider Protocol (`HistoricalMarketDataSource`, Stage 10.3)
Outside `core/` (in `market_data/historical/protocols.py`), define a read-only causal query contract:
- `get_dataset_manifest() -> HistoricalDatasetManifest` (returns checksums, date coverage, venue, data grades, and known gaps)
- `get_exchange_calendar(exchange: str, as_of_utc: datetime) -> ExchangeCalendar`
- `get_instruments_as_of(underlying_symbol: str, as_of_utc: datetime, include_expired: bool = False) -> tuple[HistoricalInstrumentVersion, ...]`
- `get_underlying_bars(underlying_symbol: str, interval: BarInterval, start_utc: datetime, end_utc: datetime, as_of_utc: datetime) -> HistoricalOHLCVSeries` (filtering strictly `available_at_utc <= as_of_utc`)
- `get_option_chain_snapshot(underlying_symbol: str, target_utc: datetime, as_of_utc: datetime, tolerance_seconds: int) -> HistoricalOptionChainSnapshot | None`
- `get_risk_free_rate(currency: str, as_of_utc: datetime, tenor_days: int) -> HistoricalRateObservation`
- `get_corporate_actions(underlying_symbol: str, start_date: date, end_date: date, as_of_utc: datetime) -> tuple[CorporateActionEvent, ...]`

Every query enforces `requested_time <= as_of_utc` (`causal_clock_utc`) at the protocol/store boundary so strategy logic cannot inspect future bars, future settlement values, or future corporate action revisions even accidentally.

---

## 5. Phase 10.2 Implementation Clarifications & Module Layout

- **Modular Subpackage Structure (`market_data/historical/`):** Rather than placing all historical domain types into one monolithic `models.py`, Stage 10.2 implements focused domain modules (`enums.py`, `exceptions.py`, `instruments.py`, `contracts.py`, `quotes.py`, `calendars.py`, `quality.py`, `validation.py`, internal `_common.py`, and top-level `market_data/historical/__init__.py`) matching `market_data/` subsystem boundaries without altering existing `market_data/__init__.py` or Phase 1–9 `core/`.
- **Zero-Option-Bid vs. Zero-Ask Policy:** Under `QualityPolicyConfig(reject_zero_price_options=True)`, illiquid deep-OTM option books permit `bid == 0` when paired with positive `ask` (`closing_settlement_price == 0` also permitted cleanly on expired OTM `EXCHANGE_SETTLEMENT` records), whereas `ask <= 0` or `last_price <= 0` triggers `NON_POSITIVE_PRICE` rejection.
- **Lot Size vs. Contract Multiplier Relationship:** `HistoricalOptionContract` enforces exact `contract_multiplier == instrument.multiplier` and requires `lot_size` to equal either `contract_multiplier` (NSE-style unit lot) or `Decimal("1")` (standardized single-contract minimum lot), preventing silent x-multiplier double-counting errors.
- **Calendar Authority Flag:** `HistoricalExchangeCalendar` explicitly exposes `is_authoritative_exchange_calendar` / `calendar_authority` (`CONFIGURED_CALENDAR` vs. `AUTHORITATIVE_EXCHANGE_CALENDAR`) so user-supplied session/holiday overrides from `build_nse_default_session_calendar()` are never misrepresented as an official historical holiday feed.

---

## 6. Phase 10.3 Implementation Specifications — Storage, NSE Bhavcopy & Offline Replay

### 6.1 Implemented Persistence & Ingestion Submodules (`market_data/historical/`)
- **Canonical Serialization (`serialization.py`):** Provides `HISTORICAL_RECORD_SCHEMA_VERSION = "1.0.0"`, `StoredRecordEnvelope`, `canonical_json_dumps`, `serialize_canonical_payload`, `compute_canonical_content_sha256`, `sanitize_csv_cell`, and `format_records_csv_report`. All `Decimal` values are normalized under `isolated_historical_decimal_context()`, binary `float` inputs are rejected (`HistoricalIntegrityError`), naive `datetime` values are rejected, volatile ingestion timestamps (`ingested_at_utc`, `created_at_utc`, `assessed_at_utc`) are excluded from content hashes, and exported CSV cells neutralize `=`, `+`, `-`, `@`, `\t`, and `\r` formula prefixes.
- **Repository & Query Contracts (`storage.py`):** Defines `HistoricalRepository`, `HistoricalQueryFilter`, `ConflictRecord`, `CorruptRecordEntry`, `StorageWriteResult`, `StorageStatistics`, `IntegrityCheckReport`, and deterministic canonical record key functions (`instrument_version_key`, `option_contract_key`, `option_quote_key`, `price_bar_key`, `underlying_obs_key`, `chain_snapshot_key`). Every causal query supports `clock_utc` (`available_at_utc <= clock_utc`).
- **Four-Way Duplicate & Conflict Resolution (`ConflictPolicy`, `DuplicateResolutionStatus`):**
  1. New key (`INSERTED`).
  2. Identical canonical SHA-256 (`EXACT_DUPLICATE_SKIPPED`).
  3. Same coordinates from a different `source` (`DISTINCT_SOURCE_ACCEPTED`, preserving multi-source auditability).
  4. Identical key with mismatched content SHA-256: aborts atomically (`HistoricalConflictError`) under `ConflictPolicy.FAIL_ON_CONFLICT`, or persists a full audit `ConflictRecord` without overwriting the existing row under `ConflictPolicy.QUARANTINE_AND_SKIP`.
- **Verified NSE F&O Bhavcopy Ingestion (`bhavcopy.py`):**
  - Supports `NSE_FO_LEGACY_CSV` (`INSTRUMENT`, `SYMBOL`, `EXPIRY_DT`, `STRIKE_PR`, `OPTION_TYP`, `OPEN`, `HIGH`, `LOW`, `CLOSE`, `SETTLE_PR`, `CONTRACTS`, `VAL_INLAKH`, `OPEN_INT`, `CHG_IN_OI`, `TIMESTAMP`) and post-July-2024 `NSE_FO_UDIFF_CSV` (`TradDt`, `BizDt`, `Sgmt`, `Src`, `FinInstrmTp` in `{IDO, STO, IDF, STF}`, `TckrSymb`, `XpryDt`, `StrkPric`, `OptnTp`, `OpnPric`, `HghPric`, `LwPric`, `ClsPric`, `LastPric`, `UndrlygPric`, `SttlmPric`, `OpnIntrst`, `TtlTradgVol`, `NewBrdLotQty`).
  - Strictly preserves `bid=None`, `ask=None`, `bid_size=None`, `ask_size=None`, and `observed_implied_volatility=None` (`EXCHANGE_SETTLEMENT` / `SILVER` provenance), skips futures rows explicitly (`futures_rows_skipped`), validates lot sizes and catalog matches atomically per row, and omits synthetic OHLC bars on untraded zero-OHLC contracts.
- **Provider Abstraction & Coordinator (`providers.py`, `ingestion.py`):** Defines `HistoricalDataProvider`, `HistoricalProviderCapabilities`, `HistoricalProviderRequest`, `HistoricalProviderResponse`, `MockHistoricalDataProvider` (zero silent mock fallback on injected failures), and `HistoricalIngestionCoordinator` integrating provider pagination / Bhavcopy parsing directly with Phase 10.2 validators and transactional stores.
- **Dataset Snapshots & Resource Bounds (`snapshot.py`, `_common.py`):** Enforces explicit bounds (`MAX_FILE_BYTES = 50 MiB`, `MAX_DECOMPRESSED_BYTES = 100 MiB`, `MAX_CSV_ROWS = 100_000`, `MAX_QUERY_LIMIT = 25_000`, `MAX_JSONL_LINE_BYTES = 1_048_576`, `MAX_SNAPSHOT_RECORDS = 100_000`, `MAX_PROVIDER_PAGE_SIZE = 5_000`, `MAX_ZIP_COMPRESSION_RATIO = 200`), path-traversal and ZIP archive member validation, and SHA-256 `HistoricalDatasetSnapshot` drift/supplementation detection (`verify_dataset_snapshot`).

---

## 7. Phase 10.5 Consumption Rules for Historical Execution Simulation

When `backtesting/execution/` consumes Phase 10.2–10.4 historical records through `CausalDataView`:

- **EOD Settlement Non-L1 Separation:** Records with `DataOrigin.EXCHANGE_SETTLEMENT` and missing `bid`/`ask` cannot produce `OBSERVED_L1_SIZE`; default `FallbackQuoteMode.STRICT_OBSERVED_ONLY` rejects them with `OrderRejectionReason.EOD_SETTLEMENT_NOT_L1`, while `ALLOW_SYNTHETIC_SPREAD_FALLBACK` requires explicit spread and volume/fallback liquidity caps.
- **Currency & Quality Alignment:** Execution rejects `REJECTED` quotes unconditionally, rejects mismatched quote/bar currencies (`CURRENCY_MISMATCH`), and enforces `assess_option_quote_quality()` against point-in-time contract versions and optional `HistoricalExchangeCalendar` trading sessions.

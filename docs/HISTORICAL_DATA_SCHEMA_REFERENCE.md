# OptionsLab Phase 13.2 — Historical Data Schema Reference

**Package:** [`market_data/foundation/`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/__init__.py)
**Schema Version:** `FOUNDATION_SCHEMA_VERSION = "1.0.0"`, `FOUNDATION_SQLITE_SCHEMA_VERSION = 1`
**All Numeric Prices / Rates / Quantities:** `Decimal` (validated finite, serialized as canonical ASCII strings in Parquet and ISO JSON in SQLite).
**All Timestamps:** Timezone-aware UTC (`datetime` constrained within `[1970-01-01T00:00:00Z, 2100-01-01T00:00:00Z]`), stored as `INTEGER` Unix microseconds in SQLite indexes and `timestamp[us, tz=UTC]` in Parquet.

---

## 1. Enumerations ([`enums.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/enums.py))

- **`FoundationDatasetKind`**: `EQUITY_INDEX_EOD`, `DERIVATIVES_BHAVCOPY`, `OPTION_CONTRACT_SPEC`, `INSTRUMENT_MASTER`, `TRADING_CALENDAR`, `EXPIRY_SCHEDULE`, `LOT_SIZE_HISTORY`, `CORPORATE_ACTION`, `INDIA_VIX`, `RISK_FREE_RATE`, `TRANSACTION_FEE_SCHEDULE`, `OPTION_CHAIN_SNAPSHOT`.
- **`SourceFormatKind`**: `NSE_FO_LEGACY_CSV`, `NSE_FO_UDIFF_CSV`, `UPSTOX_BOD_JSON`, `CANONICAL_JSON_BUNDLE`, `NSE_CM_EOD_UNVERIFIED`, `INDIA_VIX_UNVERIFIED`, `RBI_FBIL_RATE_UNVERIFIED`, `NSE_CIRCULAR_UNVERIFIED`.
- **`FormatSupportStatus`**: `VERIFIED_SUPPORTED`, `CANONICAL_MANIFEST_ONLY`, `BLOCKED_MISSING_OFFICIAL_SAMPLE`.
- **`ReferenceRateBenchmark`**: `RBI_91D_TBILL`, `RBI_182D_TBILL`, `RBI_364D_TBILL`, `FBIL_OVERNIGHT_MIBOR`, `FBIL_14D_MIBOR`, `FBIL_1M_MIBOR`, `FBIL_3M_MIBOR`, `CCIL_ZCYC`.
- **`FoundationStorageTier`**: `RAW_IMMUTABLE`, `CANONICAL_SQLITE`, `NORMALIZED_PARQUET`.
- **`ChainAssemblyMode`**: `EOD_SETTLEMENT_AS_AVAILABLE`, `OBSERVED_L1_QUOTES`.

---

## 2. Canonical Data & Governance Models ([`models.py`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/models.py))

All models use Pydantic v2 (`ConfigDict(frozen=True, extra="forbid")`):

| Model | Purpose | Key Causal / Integrity Invariants |
|---|---|---|
| `SourceManifest` | Attested source artifact metadata | Requires 64-hex SHA-256, `byte_size >= 1`, `retrieved_at_utc >= available_at_utc`, no drive letters/`..` traversal; synthetic flag forbids `OBSERVED`/`EXCHANGE_SETTLEMENT`; `*_UNVERIFIED` formats forbidden outside `BLOCKED_MISSING_OFFICIAL_SAMPLE` |
| `EquityIndexEodRecord` | NSE equity or index daily EOD OHLCV | Finite positive OHLC (`low <= open,close <= high`), non-negative volume, `available_at_utc >= observation_timestamp_utc`, `to_historical_price_bar()` bridge |
| `DerivativesBhavcopyRecord` | Canonical F&O option settlement & OHLC row | Positive strike/lot/settlement, `trade_date <= expiration_date`, `bid/ask` intentionally absent (EOD settlement) |
| `CanonicalOptionIdentifier` | Explicit broker/exchange token-to-canonical mapping | Links `(exchange, segment, underlying_symbol, expiration_date, strike_price, option_type)` to immutable `canonical_contract_id` |
| `InstrumentMasterRecord` | Versioned master entry with causal availability | Wraps `HistoricalInstrumentVersion` alongside `dataset_version` & `source_manifest_id` |
| `ContractSpecificationRecord` | Effective-dated lot size, tick size, settlement, style | Wraps `HistoricalOptionContract`; half-open `[effective_from_utc, effective_to_utc)`, `tick_size` matching `option_contract.instrument.tick_size` |
| `TradingSessionCalendarRecord` | Versioned session / holiday calendar bundle | Wraps `HistoricalExchangeCalendar`, `known_as_of_utc`, circular reference |
| `ExpiryScheduleRecord` | Effective-dated weekly/monthly expiry rules | Wraps `ExpiryScheduleRule`, `effective_from_date <= effective_to_date`, `known_as_of_utc` |
| `LotSizeHistoryRecord` | Point-in-time F&O lot-size & freeze-quantity record | Positive integer `lot_size`, optional positive `freeze_quantity`, half-open dates, circular reference |
| `CorporateActionEvent` | Causal corporate action record | Wraps Phase 10 `CorporateActionRecord` with explicit `provenance` & `dataset_version` |
| `IndiaVixObservation` | NSE India VIX daily index observation | Positive OHLC bounds, `available_at_utc >= observation_timestamp_utc`, projects `to_historical_price_bar()` with `volume=0` |
| `RiskFreeRateObservation` | Annualized benchmark yield observation | Finite decimal `rate_annualized` bounded within `[-0.20, 1.00]`, positive `tenor_days`, `observation_date`, `available_at_utc.date() >= observation_date` |
| `VersionedTransactionFeeRecord` | Effective-dated statutory fee/tax schedule | Non-negative STT, stamp duty, exchange txn, SEBI turnover, GST fractions; projects `to_backtest_schedule_dict()` |
| `FoundationQualityFinding` | Single control finding with rejection flag | Wraps `HistoricalValidationFinding`, `control_name`, `item_key`, `rejected` |
| `FoundationQualityReport` | Deterministic ingestion gate report + SHA-256 | Enforces `accepted_count + rejected_count <= evaluated_count`; `passed_fail_closed_gate=False` requires non-empty `failures` |
| `FoundationIngestionRecord` | Multi-tier execution lineage record | Tracks `raw_sha256`, `normalized_sha256`, `storage_tiers`, counts, `is_idempotent_replay`, `quality_report_checksum_sha256` |

---

## 3. SQLite Schema (`foundation.sqlite`, Version `1`)

Managed by [`FoundationSQLiteStore`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/sqlite_store.py) alongside Phase 10's `catalog.sqlite`:

| Table | Primary Key | Key Indexed Columns |
|---|---|---|
| `foundation_schema_migrations` | `version` | Tracks initialized schema version (`1`) |
| `source_manifests` | `manifest_id` | `dataset_kind`, `dataset_version`, `raw_sha256` |
| `equity_index_eod` | `record_key` | `(underlying_symbol, obs_ts_us, avail_ts_us)` |
| `derivatives_bhavcopy` | `record_key` | `(underlying_symbol, trade_date_int, avail_ts_us)` |
| `contract_specs` | `spec_id` | `canonical_contract_id`, `eff_from_us`, `avail_ts_us` |
| `lot_size_history` | `lot_record_id` | `(underlying_symbol, eff_from_int, eff_to_int, avail_ts_us)` |
| `expiry_schedules` | `schedule_record_id` | `underlying_symbol`, `known_as_of_us` |
| `calendar_records` | `record_id` | `calendar_id`, `known_as_of_us` |
| `corporate_actions` | `corporate_action_id` | `(underlying_id, ex_date_int, avail_ts_us)` |
| `india_vix` | `record_key` | `(obs_ts_us, avail_ts_us)` |
| `risk_free_rates` | `rate_id` | `(benchmark, tenor_days, obs_date_int, avail_ts_us)` |
| `fee_schedules` | `schedule_id` | `(exchange, segment, eff_from_int, eff_to_int)` |
| `ingestion_records` | `ingestion_id` | `dataset_kind`, `dataset_version`, `raw_sha256` |
| `quality_reports` | `report_id` | `ingestion_id`, `dataset_kind`, `dataset_version` |

Every table stores `content_sha256` computed from canonical JSON (`canonical_json_dumps`) alongside `payload_json`. `FoundationSQLiteStore.verify_foundation_integrity()` re-computes digests on every row in every table to detect post-write corruption.

---

## 4. Parquet Analytical Layout (`normalized/`)

Managed by [`ParquetAnalyticalStore`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/parquet_store.py):

- **Partition path:** `normalized/<DATASET_KIND>/version=<DATASET_VERSION>/data.parquet`
- **Manifest path:** `normalized/<DATASET_KIND>/version=<DATASET_VERSION>/parquet.manifest.json`
- **Compression:** `zstd`
- **Column Mapping:**
  - `datetime` -> Arrow `timestamp("us", tz="UTC")`
  - `bool` -> Arrow `bool_()`
  - `int` -> Arrow `int64()`
  - `Decimal`, `str`, `date`, `Enum`, nested JSON -> Arrow `string()` (`str(...)` / canonical serialized representation)
- **Integrity Verification:** Both `parquet_file_sha256` and `canonical_content_sha256` are validated on idempotent write replay and on `read_rows()`.

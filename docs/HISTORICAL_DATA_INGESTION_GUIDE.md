# OptionsLab Phase 13.2 — Historical Data Ingestion Guide

**Audience:** Quantitative Engineers & Data Operators
**Pipeline Entrypoint:** [`FoundationIngestionPipeline`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/pipeline.py)
**Repository Entrypoint:** [`HistoricalFoundationRepository`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/sqlite_store.py)

---

## 1. Prerequisites & Environment

Execute inside the configured Python 3.12 virtual environment:

```powershell
.\.venv\Scripts\python.exe --version
```

Phase 13.2 operates 100% locally on verified files and canonical manifests with zero live broker or external network dependencies.

---

## 2. Constructing a SourceManifest (Mandatory)

Every ingestion requires an immutable [`SourceManifest`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/models.py):

- Compute exact SHA-256 and `byte_size` of the raw bytes before sealing.
- Provide `dataset_version` (validated non-empty identifier, e.g. `"2025.03.10-v1"`).
- Provide UTC-aware `available_at_utc` and `retrieved_at_utc` (`retrieved_at_utc >= available_at_utc`).
- Set `data_origin` honestly:
  - Official EOD exchange Bhavcopy settlement -> `DataOrigin.EXCHANGE_SETTLEMENT`, `is_synthetic_test_fixture=False`.
  - Official broker BOD / L1 feed -> `DataOrigin.OBSERVED`, `is_synthetic_test_fixture=False`.
  - Test/harness data -> `DataOrigin.SYNTHETIC`, `is_synthetic_test_fixture=True` (attempts to combine `is_synthetic_test_fixture=True` with `OBSERVED` or `EXCHANGE_SETTLEMENT` raise `FoundationValidationError`).

---

## 3. Supported Ingestion Workflows

### 3.1 Instrument Master & Option Contracts (Upstox BOD JSON)

Supported against inspected schema [`upstox_nse_bod_sample.json`](file:///C:/Users/Hp/OptionsLab/tests/fixtures/market_data/upstox_nse_bod_sample.json):

```python
from datetime import UTC, date, datetime
from market_data.foundation import (
    FormatSupportStatus,
    FoundationDatasetKind,
    FoundationIngestionPipeline,
    HistoricalFoundationRepository,
    SourceFormatKind,
    SourceManifest,
)
from market_data.historical.enums import DataOrigin

repo = HistoricalFoundationRepository("path/to/data_store")
pipe = FoundationIngestionPipeline(repo)

outcome, bod = pipe.ingest_upstox_bod_instruments(
    "tests/fixtures/market_data/upstox_nse_bod_sample.json",
    manifest=SourceManifest(
        manifest_id="man_bod_20260201",
        dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
        source_format=SourceFormatKind.UPSTOX_BOD_JSON,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="upstox_nse_bod_sample.json",
        dataset_version="2026.02.01-v1",
        raw_relative_path="upstox_nse_bod_sample.json",
        raw_sha256="...",  # 64-hex SHA-256
        byte_size=3603,
        retrieved_at_utc=datetime(2026, 2, 1, 3, 30, tzinfo=UTC),
        available_at_utc=datetime(2026, 2, 1, 3, 0, tzinfo=UTC),
        data_origin=DataOrigin.OBSERVED,
        is_synthetic_test_fixture=False,
        circular_or_doc_reference="Upstox NSE BOD Sample",
    ),
    effective_from_utc=datetime(2026, 1, 1, 3, 45, tzinfo=UTC),
    reference_date=date(2026, 2, 1),
)
```

Notice `parse_upstox_bod_instruments_adapter` records `"underlying_symbol"` in `instrument.metadata` so downstream Bhavcopy rows (`NIFTY`, `RELIANCE`, etc.) resolve directly against catalog contracts.

### 3.2 Legacy & UDiFF NSE F&O Bhavcopy (`.csv`, `.csv.gz`, `.zip`)

- Pre-resolve catalog `HistoricalOptionContract` records first.
- Call `pipe.ingest_bhavcopy_file(path, manifest=manifest, contracts=contracts, clock_utc=clock_utc)`.
- Fail-closed behavior:
  - Unknown contract, wrong `lot_size` vs UDiFF `NewBrdLotQty`, non-trading day (when authoritative calendar attached), post-expiry `trade_date > expiration_date`, or quality rejections write a failing `FoundationQualityReport` and raise `FoundationValidationError` without committing partial quotes.
  - EOD settlement chains assembled via `assemble_eod_chains=True` carry `bid=None, ask=None` and `contains_executable_l1_quotes=False`.

### 3.3 Canonical JSON Bundles (Equity/Index EOD, India VIX, Risk-Free Rates, Circular Refs)

Because raw official CSV files for NSE CM EOD, India VIX CSV, RBI DBIE / FBIL rates CSV, and NSE `fo_mktlots`/circulars have not yet been inspected in-repo, raw CSV calls (`parse_raw_nse_equity_eod_csv`, `parse_raw_india_vix_csv`, `parse_raw_rbi_fbil_rates_csv`, `parse_raw_nse_circular_csv`) raise [`UnverifiedSourceFormatError`](file:///C:/Users/Hp/OptionsLab/market_data/foundation/exceptions.py).

Normalized canonical JSON payloads matching Phase 13.2 Pydantic schemas are ingested via:

- `pipe.ingest_canonical_equity_eod(records_or_path, manifest=..., expected_session_range=(start_d, end_d))`
- `pipe.ingest_india_vix(records_or_path, manifest=...)`
- `pipe.ingest_risk_free_rates(records_or_path, manifest=...)`
- `pipe.ingest_circular_reference_bundle(bundle_or_path, manifest=...)`

---

## 4. Idempotency, Revisions, and Corruption Recovery

- **Re-running identical inputs under the same `dataset_version`:** Safely no-ops (`is_idempotent_replay=True`), preserving raw bytes, SQLite records, and Parquet partition digests without duplicating rows.
- **Revised files (e.g. exchange corrections):** Must always assign a **new `dataset_version`** (e.g., `2025.03.10-v2`). Reusing `2025.03.10-v1` with different bytes raises `RawArchiveIntegrityError`.
- **Integrity audit:** Call `repo.raw_archive.verify_artifact(...)`, `repo.parquet_store.read_rows(...)`, and `repo.verify_integrity()` to validate cryptographic SHA-256 digests across all three tiers.
- **Fee schedules:** Call `repo.foundation_store.get_fee_schedule_as_of(exchange="NSE", segment="NFO", trade_date=d)` and project into backtesting via `VersionedFeeSchedule(**rec.to_backtest_schedule_dict())`. Overlapping fee schedules raise `HistoricalConflictError` at write time; missing schedules fail closed with `HistoricalStorageError`.

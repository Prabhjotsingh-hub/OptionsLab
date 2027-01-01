"""Durable Phase 13.2 canonical SQLite store & unified HistoricalRepository facade."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from market_data.foundation._common import (
    compute_foundation_sha256,
    validate_bounded_utc_timestamp,
    validate_safe_file_path,
    validate_strict_date_field,
    validate_strict_int,
)
from market_data.foundation.archive import RawSourceArchive
from market_data.foundation.enums import ReferenceRateBenchmark
from market_data.foundation.exceptions import RawArchiveIntegrityError
from market_data.foundation.models import (
    ContractSpecificationRecord,
    CorporateActionEvent,
    DerivativesBhavcopyRecord,
    EquityIndexEodRecord,
    ExpiryScheduleRecord,
    FoundationIngestionRecord,
    FoundationQualityReport,
    IndiaVixObservation,
    LotSizeHistoryRecord,
    RiskFreeRateObservation,
    SourceManifest,
    TradingSessionCalendarRecord,
    VersionedTransactionFeeRecord,
)
from market_data.foundation.parquet_store import ParquetAnalyticalStore
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    ConflictPolicy,
    DuplicateResolutionStatus,
    HistoricalDataGrade,
    StorageBackendKind,
)
from market_data.historical.exceptions import (
    HistoricalConflictError,
    HistoricalIntegrityError,
    HistoricalStorageError,
)
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import (
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.historical.serialization import StoredRecordEnvelope, canonical_json_dumps
from market_data.historical.sqlite_store import SQLiteHistoricalStore
from market_data.historical.storage import (
    ConflictRecord,
    CorruptRecordEntry,
    HistoricalQueryFilter,
    IntegrityCheckReport,
    StorageStatistics,
    StorageWriteResult,
)

__all__ = [
    "FOUNDATION_SQLITE_SCHEMA_VERSION",
    "FoundationSQLiteStore",
    "HistoricalFoundationRepository",
]

FOUNDATION_SQLITE_SCHEMA_VERSION: int = 1
_UNIX_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


def _dt_us(dt: datetime) -> int:
    utc_dt = dt.astimezone(UTC)
    delta = utc_dt - _UNIX_EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _date_int(d: date) -> int:
    return int(d.strftime("%Y%m%d"))


class FoundationSQLiteStore:
    """Parameterized atomic SQLite store for Phase 13.2 canonical & governance tables."""

    def __init__(self, db_path: str | Path) -> None:
        raw = str(db_path)
        if raw == ":memory:":
            self._db_target: str = ":memory:"
            self._mem_conn: sqlite3.Connection | None = sqlite3.connect(
                ":memory:", isolation_level=None, check_same_thread=False
            )
            self._mem_conn.row_factory = sqlite3.Row
        else:
            safe = validate_safe_file_path(
                db_path, allowed_extensions=frozenset({".db", ".sqlite", ".sqlite3"})
            )
            safe.parent.mkdir(parents=True, exist_ok=True)
            self._db_target = str(safe)
            self._mem_conn = None
        self._closed = False
        self.initialize_schema()

    def close(self) -> None:
        """Close persistent in-memory SQLite connection cleanly."""
        if self._mem_conn is not None and not self._closed:
            self._mem_conn.close()
        self._closed = True

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise HistoricalStorageError("FoundationSQLiteStore is closed.")
        if self._mem_conn is not None:
            yield self._mem_conn
            return
        conn = sqlite3.connect(self._db_target, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT")
            except (HistoricalConflictError, HistoricalStorageError, RawArchiveIntegrityError):
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            except sqlite3.Error as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise HistoricalStorageError(
                    f"Foundation SQLite transaction failed: {exc}"
                ) from exc
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def initialize_schema(self) -> None:
        """Create Phase 13.2 canonical & governance tables deterministically."""
        with self._transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS foundation_schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at_utc TEXT NOT NULL,
                    description TEXT NOT NULL
                )
                """
            )
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS ver FROM foundation_schema_migrations"
            ).fetchone()
            cur_ver = int(row["ver"]) if row is not None else 0
            if cur_ver > FOUNDATION_SQLITE_SCHEMA_VERSION:
                raise HistoricalIntegrityError(
                    f"Foundation schema version {cur_ver} > supported "
                    f"{FOUNDATION_SQLITE_SCHEMA_VERSION}."
                )
            if cur_ver == 0:
                ddls = (
                    """
                    CREATE TABLE IF NOT EXISTS source_manifests (
                        manifest_id TEXT PRIMARY KEY,
                        dataset_kind TEXT NOT NULL,
                        dataset_version TEXT NOT NULL,
                        raw_sha256 TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS equity_index_eod (
                        record_key TEXT PRIMARY KEY,
                        canonical_instrument_id TEXT NOT NULL,
                        underlying_symbol TEXT NOT NULL,
                        obs_ts_us INTEGER NOT NULL,
                        avail_ts_us INTEGER NOT NULL,
                        is_adjusted INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS idx_eq_eod_sym_avail
                        ON equity_index_eod (underlying_symbol, obs_ts_us, avail_ts_us)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS derivatives_bhavcopy (
                        record_key TEXT PRIMARY KEY,
                        canonical_contract_id TEXT NOT NULL,
                        underlying_symbol TEXT NOT NULL,
                        trade_date_int INTEGER NOT NULL,
                        avail_ts_us INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS idx_bhav_und_dt
                        ON derivatives_bhavcopy (underlying_symbol, trade_date_int, avail_ts_us)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS contract_specs (
                        spec_id TEXT PRIMARY KEY,
                        canonical_contract_id TEXT NOT NULL,
                        eff_from_us INTEGER NOT NULL,
                        eff_to_us INTEGER,
                        avail_ts_us INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS lot_size_history (
                        lot_record_id TEXT PRIMARY KEY,
                        underlying_symbol TEXT NOT NULL,
                        eff_from_int INTEGER NOT NULL,
                        eff_to_int INTEGER,
                        avail_ts_us INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS idx_lot_sym_dates
                        ON lot_size_history (
                            underlying_symbol, eff_from_int, eff_to_int, avail_ts_us
                        )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS expiry_schedules (
                        schedule_record_id TEXT PRIMARY KEY,
                        underlying_symbol TEXT NOT NULL,
                        known_as_of_us INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS calendar_records (
                        record_id TEXT PRIMARY KEY,
                        calendar_id TEXT NOT NULL,
                        known_as_of_us INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS corporate_actions (
                        corporate_action_id TEXT PRIMARY KEY,
                        underlying_id TEXT NOT NULL,
                        ex_date_int INTEGER NOT NULL,
                        avail_ts_us INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS idx_ca_und_ex
                        ON corporate_actions (underlying_id, ex_date_int, avail_ts_us)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS india_vix (
                        record_key TEXT PRIMARY KEY,
                        obs_ts_us INTEGER NOT NULL,
                        avail_ts_us INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS idx_vix_obs
                        ON india_vix (obs_ts_us, avail_ts_us)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS risk_free_rates (
                        rate_id TEXT PRIMARY KEY,
                        benchmark TEXT NOT NULL,
                        tenor_days INTEGER NOT NULL,
                        obs_date_int INTEGER NOT NULL,
                        avail_ts_us INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS idx_rf_bm_date
                        ON risk_free_rates (benchmark, tenor_days, obs_date_int, avail_ts_us)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS fee_schedules (
                        schedule_id TEXT PRIMARY KEY,
                        exchange TEXT NOT NULL,
                        segment TEXT NOT NULL,
                        eff_from_int INTEGER NOT NULL,
                        eff_to_int INTEGER,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS idx_fee_eff
                        ON fee_schedules (exchange, segment, eff_from_int, eff_to_int)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS ingestion_records (
                        ingestion_id TEXT PRIMARY KEY,
                        dataset_kind TEXT NOT NULL,
                        dataset_version TEXT NOT NULL,
                        raw_sha256 TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS quality_reports (
                        report_id TEXT PRIMARY KEY,
                        ingestion_id TEXT NOT NULL,
                        dataset_kind TEXT NOT NULL,
                        dataset_version TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """,
                )
                for stmt in ddls:
                    conn.execute(stmt)
                conn.execute(
                    "INSERT INTO foundation_schema_migrations "
                    "(version, applied_at_utc, description) VALUES (?, ?, ?)",
                    (
                        FOUNDATION_SQLITE_SCHEMA_VERSION,
                        datetime.now(UTC).isoformat(),
                        "Phase 13.2 canonical & governance SQLite schema v1",
                    ),
                )

    @staticmethod
    def _upsert_idempotent(
        conn: sqlite3.Connection,
        *,
        table: str,
        pk_col: str,
        pk_val: str,
        content_sha: str,
        insert_sql: str,
        insert_params: tuple[Any, ...],
    ) -> DuplicateResolutionStatus:
        existing = conn.execute(
            f"SELECT content_sha256 FROM {table} WHERE {pk_col} = ?",
            (pk_val,),
        ).fetchone()
        if existing is not None:
            if str(existing["content_sha256"]) == content_sha:
                return DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED
            raise RawArchiveIntegrityError(
                f"Conflicting update attempted on immutable {table}.{pk_col}='{pk_val}'. "
                "Assign a new record identifier or dataset_version rather than overwriting history."
            )
        conn.execute(insert_sql, insert_params)
        return DuplicateResolutionStatus.INSERTED

    def save_source_manifest(self, manifest: SourceManifest) -> DuplicateResolutionStatus:
        """Persist immutable SourceManifest idempotently."""
        payload = manifest.model_dump(mode="json")
        sha = compute_foundation_sha256(payload)
        with self._transaction() as conn:
            return self._upsert_idempotent(
                conn,
                table="source_manifests",
                pk_col="manifest_id",
                pk_val=manifest.manifest_id,
                content_sha=sha,
                insert_sql=(
                    "INSERT INTO source_manifests (manifest_id, dataset_kind, dataset_version, "
                    "raw_sha256, content_sha256, payload_json) VALUES (?, ?, ?, ?, ?, ?)"
                ),
                insert_params=(
                    manifest.manifest_id,
                    manifest.dataset_kind.value,
                    manifest.dataset_version,
                    manifest.raw_sha256,
                    sha,
                    canonical_json_dumps(payload),
                ),
            )

    def get_source_manifest(self, manifest_id: str) -> SourceManifest | None:
        """Load persisted SourceManifest by ID."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT content_sha256, payload_json FROM source_manifests WHERE manifest_id = ?",
                (manifest_id,),
            ).fetchone()
            if row is None:
                return None
            parsed = json.loads(str(row["payload_json"]))
            if compute_foundation_sha256(parsed) != str(row["content_sha256"]):
                raise HistoricalIntegrityError(
                    f"Corrupted SourceManifest '{manifest_id}' checksum mismatch."
                )
            return SourceManifest.model_validate(parsed)

    def save_equity_eod_records(self, records: Sequence[EquityIndexEodRecord]) -> dict[str, int]:
        """Persist canonical equity/index EOD records idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in records:
                adj = "ADJ" if rec.is_adjusted else "RAW"
                key = (
                    f"{rec.canonical_instrument_id}|{rec.observation_timestamp_utc.isoformat()}|"
                    f"{rec.provenance.source}|{adj}|{rec.dataset_version}"
                )
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="equity_index_eod",
                    pk_col="record_key",
                    pk_val=key,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO equity_index_eod (record_key, canonical_instrument_id, "
                        "underlying_symbol, obs_ts_us, avail_ts_us, is_adjusted, dataset_version, "
                        "content_sha256, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        key,
                        rec.canonical_instrument_id,
                        rec.underlying_symbol,
                        _dt_us(rec.observation_timestamp_utc),
                        _dt_us(rec.available_at_utc),
                        1 if rec.is_adjusted else 0,
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def query_equity_eod_records(
        self,
        *,
        underlying_symbol: str | None = None,
        clock_utc: datetime | None = None,
        is_adjusted: bool | None = None,
        trade_date: date | None = None,
        limit: int = 1_000,
    ) -> tuple[EquityIndexEodRecord, ...]:
        """Query equity/index EOD records respecting causal `available_at_utc <= clock_utc`."""
        bounded_limit = validate_strict_int(limit, "limit", minimum=1, maximum=25_000)
        clauses: list[str] = []
        params: list[Any] = []
        if underlying_symbol is not None:
            clauses.append("underlying_symbol = ?")
            params.append(underlying_symbol)
        if clock_utc is not None:
            clauses.append("avail_ts_us <= ?")
            params.append(_dt_us(validate_bounded_utc_timestamp(clock_utc, "clock_utc")))
        if is_adjusted is not None:
            clauses.append("is_adjusted = ?")
            params.append(1 if is_adjusted else 0)
        if trade_date is not None:
            td_valid = validate_strict_date_field(trade_date, "trade_date")
            ist = ZoneInfo("Asia/Kolkata")
            day_start_utc = datetime.combine(td_valid, time.min, tzinfo=ist).astimezone(UTC)
            day_end_utc = datetime.combine(td_valid, time.max, tzinfo=ist).astimezone(UTC)
            clauses.append("obs_ts_us BETWEEN ? AND ?")
            params.extend((_dt_us(day_start_utc), _dt_us(day_end_utc)))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM equity_index_eod {where} "
                "ORDER BY obs_ts_us ASC, canonical_instrument_id ASC LIMIT ?",
                (*params, bounded_limit),
            ).fetchall()
            return tuple(
                EquityIndexEodRecord.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def save_bhavcopy_records(self, records: Sequence[DerivativesBhavcopyRecord]) -> dict[str, int]:
        """Persist canonical derivatives Bhavcopy records idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in records:
                key = (
                    f"{rec.canonical_contract_id}|{rec.trade_date.isoformat()}|"
                    f"{rec.provenance.source}|{rec.dataset_version}"
                )
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="derivatives_bhavcopy",
                    pk_col="record_key",
                    pk_val=key,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO derivatives_bhavcopy (record_key, canonical_contract_id, "
                        "underlying_symbol, trade_date_int, avail_ts_us, dataset_version, "
                        "content_sha256, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        key,
                        rec.canonical_contract_id,
                        rec.underlying_symbol,
                        _date_int(rec.trade_date),
                        _dt_us(rec.available_at_utc),
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def save_contract_specs(self, specs: Sequence[ContractSpecificationRecord]) -> dict[str, int]:
        """Persist effective-dated ContractSpecificationRecords idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in specs:
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="contract_specs",
                    pk_col="spec_id",
                    pk_val=rec.spec_id,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO contract_specs (spec_id, canonical_contract_id, eff_from_us, "
                        "eff_to_us, avail_ts_us, dataset_version, content_sha256, payload_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        rec.spec_id,
                        rec.option_contract.canonical_contract_id,
                        _dt_us(rec.effective_from_utc),
                        _dt_us(rec.effective_to_utc) if rec.effective_to_utc else None,
                        _dt_us(rec.available_at_utc),
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def save_lot_size_history(self, records: Sequence[LotSizeHistoryRecord]) -> dict[str, int]:
        """Persist effective-dated historical lot-size revisions idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in records:
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="lot_size_history",
                    pk_col="lot_record_id",
                    pk_val=rec.lot_record_id,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO lot_size_history (lot_record_id, underlying_symbol, "
                        "eff_from_int, eff_to_int, avail_ts_us, dataset_version, content_sha256, "
                        "payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        rec.lot_record_id,
                        rec.underlying_symbol,
                        _date_int(rec.effective_from_date),
                        _date_int(rec.effective_to_date) if rec.effective_to_date else None,
                        _dt_us(rec.available_at_utc),
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def get_lot_size_as_of(
        self,
        *,
        underlying_symbol: str,
        target_date: date,
        clock_utc: datetime | None = None,
    ) -> LotSizeHistoryRecord | None:
        """Resolve effective-dated point-in-time lot size record safely."""
        td_int = _date_int(validate_strict_date_field(target_date, "target_date"))
        params: list[Any] = [underlying_symbol, td_int, td_int]
        causal_sql = ""
        if clock_utc is not None:
            causal_sql = " AND avail_ts_us <= ?"
            params.append(_dt_us(validate_bounded_utc_timestamp(clock_utc, "clock_utc")))
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM lot_size_history "
                "WHERE underlying_symbol = ? AND eff_from_int <= ? "
                "AND (eff_to_int IS NULL OR eff_to_int >= ?) "
                f"{causal_sql} ORDER BY eff_from_int DESC, avail_ts_us DESC, "
                "lot_record_id DESC LIMIT 1",
                tuple(params),
            ).fetchone()
            if row is None:
                return None
            return LotSizeHistoryRecord.model_validate(json.loads(str(row["payload_json"])))

    def list_lot_sizes_as_of(
        self,
        *,
        underlying_symbol: str,
        target_date: date,
        clock_utc: datetime | None = None,
    ) -> tuple[LotSizeHistoryRecord, ...]:
        """Return effective-dated lot records active for `underlying_symbol` on `target_date`."""
        td_int = _date_int(validate_strict_date_field(target_date, "target_date"))
        params: list[Any] = [underlying_symbol, td_int, td_int]
        causal_sql = ""
        if clock_utc is not None:
            causal_sql = " AND avail_ts_us <= ?"
            params.append(_dt_us(validate_bounded_utc_timestamp(clock_utc, "clock_utc")))
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM lot_size_history "
                "WHERE underlying_symbol = ? AND eff_from_int <= ? "
                "AND (eff_to_int IS NULL OR eff_to_int >= ?) "
                f"{causal_sql} ORDER BY eff_from_int DESC, avail_ts_us DESC, lot_record_id DESC",
                tuple(params),
            ).fetchall()
            return tuple(
                LotSizeHistoryRecord.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def save_expiry_schedules(self, records: Sequence[ExpiryScheduleRecord]) -> dict[str, int]:
        """Persist effective-dated expiry rules idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in records:
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="expiry_schedules",
                    pk_col="schedule_record_id",
                    pk_val=rec.schedule_record_id,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO expiry_schedules (schedule_record_id, underlying_symbol, "
                        "known_as_of_us, dataset_version, content_sha256, payload_json) "
                        "VALUES (?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        rec.schedule_record_id,
                        rec.underlying_symbol,
                        _dt_us(rec.known_as_of_utc),
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def save_trading_calendars(
        self, records: Sequence[TradingSessionCalendarRecord]
    ) -> dict[str, int]:
        """Persist TradingSessionCalendarRecords idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in records:
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="calendar_records",
                    pk_col="record_id",
                    pk_val=rec.record_id,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO calendar_records (record_id, calendar_id, known_as_of_us, "
                        "dataset_version, content_sha256, payload_json) VALUES (?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        rec.record_id,
                        rec.calendar.calendar_id,
                        _dt_us(rec.known_as_of_utc),
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def save_corporate_actions(self, events: Sequence[CorporateActionEvent]) -> dict[str, int]:
        """Persist causal CorporateActionEvents idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for ev in events:
                payload = ev.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="corporate_actions",
                    pk_col="corporate_action_id",
                    pk_val=ev.action.corporate_action_id,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO corporate_actions (corporate_action_id, underlying_id, "
                        "ex_date_int, avail_ts_us, dataset_version, content_sha256, payload_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        ev.action.corporate_action_id,
                        ev.action.underlying_id,
                        _date_int(ev.action.ex_date),
                        _dt_us(ev.action.announcement_available_at_utc),
                        ev.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def query_corporate_actions(
        self,
        *,
        underlying_id: str | None = None,
        clock_utc: datetime | None = None,
    ) -> tuple[CorporateActionEvent, ...]:
        """Query corporate action events with announcement_available_at_utc <= clock_utc."""
        clauses: list[str] = []
        params: list[Any] = []
        if underlying_id is not None:
            clauses.append("underlying_id = ?")
            params.append(underlying_id)
        if clock_utc is not None:
            clauses.append("avail_ts_us <= ?")
            params.append(_dt_us(validate_bounded_utc_timestamp(clock_utc, "clock_utc")))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM corporate_actions {where} ORDER BY ex_date_int ASC",
                tuple(params),
            ).fetchall()
            return tuple(
                CorporateActionEvent.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def save_india_vix(self, records: Sequence[IndiaVixObservation]) -> dict[str, int]:
        """Persist India VIX observations idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in records:
                key = (
                    f"{rec.canonical_instrument_id}|{rec.observation_timestamp_utc.isoformat()}|"
                    f"{rec.provenance.source}|{rec.dataset_version}"
                )
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="india_vix",
                    pk_col="record_key",
                    pk_val=key,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO india_vix (record_key, obs_ts_us, avail_ts_us, "
                        "dataset_version, content_sha256, payload_json) VALUES (?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        key,
                        _dt_us(rec.observation_timestamp_utc),
                        _dt_us(rec.available_at_utc),
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def query_india_vix(
        self, *, clock_utc: datetime | None = None
    ) -> tuple[IndiaVixObservation, ...]:
        """Query India VIX records respecting causal availability."""
        where = ""
        params: tuple[Any, ...] = ()
        if clock_utc is not None:
            where = "WHERE avail_ts_us <= ?"
            params = (_dt_us(validate_bounded_utc_timestamp(clock_utc, "clock_utc")),)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM india_vix {where} ORDER BY obs_ts_us ASC",
                params,
            ).fetchall()
            return tuple(
                IndiaVixObservation.model_validate(json.loads(str(r["payload_json"]))) for r in rows
            )

    def save_risk_free_rates(self, records: Sequence[RiskFreeRateObservation]) -> dict[str, int]:
        """Persist RiskFreeRateObservations idempotently."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in records:
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="risk_free_rates",
                    pk_col="rate_id",
                    pk_val=rec.rate_id,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO risk_free_rates (rate_id, benchmark, tenor_days, "
                        "obs_date_int, avail_ts_us, dataset_version, content_sha256, payload_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        rec.rate_id,
                        rec.benchmark.value,
                        rec.tenor_days,
                        _date_int(rec.observation_date),
                        _dt_us(rec.available_at_utc),
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def get_risk_free_rate_as_of(
        self,
        *,
        benchmark: ReferenceRateBenchmark,
        tenor_days: int,
        as_of_utc: datetime,
    ) -> RiskFreeRateObservation | None:
        """Select latest published causal risk-free rate with available_at_utc <= as_of_utc."""
        ts_us = _dt_us(validate_bounded_utc_timestamp(as_of_utc, "as_of_utc"))
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM risk_free_rates "
                "WHERE benchmark = ? AND tenor_days = ? AND avail_ts_us <= ? "
                "ORDER BY obs_date_int DESC, avail_ts_us DESC LIMIT 1",
                (benchmark.value, tenor_days, ts_us),
            ).fetchone()
            if row is None:
                return None
            return RiskFreeRateObservation.model_validate(json.loads(str(row["payload_json"])))

    def save_fee_schedules(
        self, schedules: Sequence[VersionedTransactionFeeRecord]
    ) -> dict[str, int]:
        """Persist VersionedTransactionFeeRecords idempotently while rejecting date overlaps."""
        inserted = 0
        duplicates = 0
        with self._transaction() as conn:
            for rec in schedules:
                new_from = _date_int(rec.effective_from_date)
                new_to = _date_int(rec.effective_to_date) if rec.effective_to_date else None
                existing_rows = conn.execute(
                    "SELECT schedule_id, eff_from_int, eff_to_int FROM fee_schedules "
                    "WHERE exchange = ? AND segment = ? AND schedule_id != ?",
                    (rec.exchange, rec.segment, rec.schedule_id),
                ).fetchall()
                for er in existing_rows:
                    ex_from = int(er["eff_from_int"])
                    ex_to = int(er["eff_to_int"]) if er["eff_to_int"] is not None else None
                    # Two half-open/closed intervals overlap iff start1 <= end2 and start2 <= end1
                    cond_a = ex_to is None or new_from <= ex_to
                    cond_b = new_to is None or ex_from <= new_to
                    if cond_a and cond_b:
                        raise HistoricalConflictError(
                            f"Fee schedule '{rec.schedule_id}' overlaps existing schedule "
                            f"'{er['schedule_id']}' for ({rec.exchange}, {rec.segment})."
                        )
                payload = rec.model_dump(mode="json")
                sha = compute_foundation_sha256(payload)
                res = self._upsert_idempotent(
                    conn,
                    table="fee_schedules",
                    pk_col="schedule_id",
                    pk_val=rec.schedule_id,
                    content_sha=sha,
                    insert_sql=(
                        "INSERT INTO fee_schedules (schedule_id, exchange, segment, eff_from_int, "
                        "eff_to_int, dataset_version, content_sha256, payload_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                    ),
                    insert_params=(
                        rec.schedule_id,
                        rec.exchange,
                        rec.segment,
                        _date_int(rec.effective_from_date),
                        _date_int(rec.effective_to_date) if rec.effective_to_date else None,
                        rec.dataset_version,
                        sha,
                        canonical_json_dumps(payload),
                    ),
                )
                if res == DuplicateResolutionStatus.INSERTED:
                    inserted += 1
                else:
                    duplicates += 1
        return {"inserted": inserted, "duplicates": duplicates}

    def get_fee_schedule_as_of(
        self,
        *,
        exchange: str,
        segment: str,
        trade_date: date,
    ) -> VersionedTransactionFeeRecord:
        """Select unique effective-dated fee schedule; fail on missing or overlap."""
        d_int = _date_int(validate_strict_date_field(trade_date, "trade_date"))
        ex = exchange.strip().upper()
        seg = segment.strip().upper()
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM fee_schedules "
                "WHERE exchange = ? AND segment = ? AND eff_from_int <= ? "
                "AND (eff_to_int IS NULL OR eff_to_int >= ?) ORDER BY eff_from_int ASC",
                (ex, seg, d_int, d_int),
            ).fetchall()
        if not rows:
            raise HistoricalStorageError(
                f"No effective VersionedTransactionFeeRecord found for ({ex}, {seg}) on "
                f"{trade_date.isoformat()}."
            )
        if len(rows) > 1:
            raise HistoricalConflictError(
                f"Ambiguous multiple fee schedules ({len(rows)}) active for ({ex}, {seg}) on "
                f"{trade_date.isoformat()}."
            )
        return VersionedTransactionFeeRecord.model_validate(
            json.loads(str(rows[0]["payload_json"]))
        )

    def save_ingestion_record(self, record: FoundationIngestionRecord) -> DuplicateResolutionStatus:
        """Persist durable ingestion execution record idempotently."""
        payload = record.model_dump(mode="json")
        sha = compute_foundation_sha256(payload)
        with self._transaction() as conn:
            return self._upsert_idempotent(
                conn,
                table="ingestion_records",
                pk_col="ingestion_id",
                pk_val=record.ingestion_id,
                content_sha=sha,
                insert_sql=(
                    "INSERT INTO ingestion_records (ingestion_id, dataset_kind, dataset_version, "
                    "raw_sha256, content_sha256, payload_json) VALUES (?, ?, ?, ?, ?, ?)"
                ),
                insert_params=(
                    record.ingestion_id,
                    record.dataset_kind.value,
                    record.dataset_version,
                    record.raw_sha256,
                    sha,
                    canonical_json_dumps(payload),
                ),
            )

    def list_ingestion_records(self) -> tuple[FoundationIngestionRecord, ...]:
        """Return persisted ingestion ledger records."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM ingestion_records ORDER BY ingestion_id ASC"
            ).fetchall()
            return tuple(
                FoundationIngestionRecord.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def save_quality_report(self, report: FoundationQualityReport) -> DuplicateResolutionStatus:
        """Persist tamper-evident FoundationQualityReport idempotently."""
        payload = report.model_dump(mode="json")
        sha = compute_foundation_sha256(payload)
        with self._transaction() as conn:
            return self._upsert_idempotent(
                conn,
                table="quality_reports",
                pk_col="report_id",
                pk_val=report.report_id,
                content_sha=sha,
                insert_sql=(
                    "INSERT INTO quality_reports (report_id, ingestion_id, dataset_kind, "
                    "dataset_version, content_sha256, payload_json) VALUES (?, ?, ?, ?, ?, ?)"
                ),
                insert_params=(
                    report.report_id,
                    report.ingestion_id,
                    report.dataset_kind.value,
                    report.dataset_version,
                    sha,
                    canonical_json_dumps(payload),
                ),
            )

    def list_source_manifests(self) -> tuple[SourceManifest, ...]:
        """Return all persisted SourceManifest records ordered by manifest_id."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM source_manifests ORDER BY manifest_id ASC"
            ).fetchall()
            return tuple(
                SourceManifest.model_validate(json.loads(str(r["payload_json"]))) for r in rows
            )

    def list_quality_reports(self) -> tuple[FoundationQualityReport, ...]:
        """Return all persisted FoundationQualityReport records ordered by report_id."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM quality_reports ORDER BY report_id ASC"
            ).fetchall()
            return tuple(
                FoundationQualityReport.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def list_lot_size_history(self) -> tuple[LotSizeHistoryRecord, ...]:
        """Return all persisted LotSizeHistoryRecord entries."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM lot_size_history "
                "ORDER BY underlying_symbol ASC, eff_from_int ASC"
            ).fetchall()
            return tuple(
                LotSizeHistoryRecord.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def list_expiry_schedules(self) -> tuple[ExpiryScheduleRecord, ...]:
        """Return all persisted ExpiryScheduleRecord entries."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM expiry_schedules "
                "ORDER BY underlying_symbol ASC, schedule_record_id ASC"
            ).fetchall()
            return tuple(
                ExpiryScheduleRecord.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def list_trading_calendars(self) -> tuple[TradingSessionCalendarRecord, ...]:
        """Return all persisted TradingSessionCalendarRecord entries."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM calendar_records ORDER BY calendar_id ASC, record_id ASC"
            ).fetchall()
            return tuple(
                TradingSessionCalendarRecord.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def list_fee_schedules(self) -> tuple[VersionedTransactionFeeRecord, ...]:
        """Return all persisted VersionedTransactionFeeRecord entries."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM fee_schedules "
                "ORDER BY exchange ASC, segment ASC, eff_from_int ASC"
            ).fetchall()
            return tuple(
                VersionedTransactionFeeRecord.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def list_risk_free_rates(self) -> tuple[RiskFreeRateObservation, ...]:
        """Return all persisted RiskFreeRateObservation entries."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM risk_free_rates ORDER BY obs_date_int ASC, benchmark ASC"
            ).fetchall()
            return tuple(
                RiskFreeRateObservation.model_validate(json.loads(str(r["payload_json"])))
                for r in rows
            )

    def summarize_bhavcopy_coverage(self) -> dict[str, Any]:
        """Stream-aggregate exact coverage metrics from derivatives_bhavcopy."""
        row_count = 0
        trade_dates: set[str] = set()
        underlyings: set[str] = set()
        contracts: set[str] = set()
        expiries: set[str] = set()
        strikes: set[str] = set()
        dataset_versions: set[str] = set()
        zero_ltp_rows = 0
        zero_settle_rows = 0
        negative_price_rows = 0
        eod_settlement_rows = 0
        observed_l1_rows = 0
        lots_by_dt_sym: dict[tuple[str, str], set[str]] = {}

        with self._connection() as conn:
            cursor = conn.execute("SELECT payload_json FROM derivatives_bhavcopy")
            for r in cursor:
                row_count += 1
                obj = json.loads(str(r["payload_json"]))
                td_str = str(obj["trade_date"]) if obj.get("trade_date") else ""
                sym_str = str(obj["underlying_symbol"]) if obj.get("underlying_symbol") else ""
                if td_str:
                    trade_dates.add(td_str)
                if sym_str:
                    underlyings.add(sym_str)
                if obj.get("canonical_contract_id"):
                    contracts.add(str(obj["canonical_contract_id"]))
                if obj.get("expiration_date"):
                    expiries.add(str(obj["expiration_date"]))
                if obj.get("strike_price") is not None:
                    strikes.add(str(obj["strike_price"]))
                if obj.get("dataset_version"):
                    dataset_versions.add(str(obj["dataset_version"]))
                if td_str and sym_str and obj.get("lot_size") is not None:
                    lot_norm = format(Decimal(str(obj["lot_size"])).normalize(), "f")
                    lots_by_dt_sym.setdefault((td_str, sym_str), set()).add(lot_norm)
                lp = obj.get("last_price")
                sp = obj.get("settlement_price")
                if lp is not None and Decimal(str(lp)) == Decimal("0"):
                    zero_ltp_rows += 1
                if sp is not None and Decimal(str(sp)) == Decimal("0"):
                    zero_settle_rows += 1
                for price_key in ("open", "high", "low", "close", "last_price", "settlement_price"):
                    p = obj.get(price_key)
                    if p is not None and Decimal(str(p)) < Decimal("0"):
                        negative_price_rows += 1
                origin = (obj.get("provenance") or {}).get("data_origin")
                if origin == "EXCHANGE_SETTLEMENT":
                    eod_settlement_rows += 1
                elif origin == "OBSERVED":
                    observed_l1_rows += 1

        return {
            "row_count": row_count,
            "trade_dates": tuple(sorted(trade_dates)),
            "underlyings": tuple(sorted(underlyings)),
            "distinct_contracts": len(contracts),
            "distinct_expiries": len(expiries),
            "distinct_strikes": len(strikes),
            "dataset_versions": tuple(sorted(dataset_versions)),
            "zero_ltp_rows": zero_ltp_rows,
            "zero_settle_rows": zero_settle_rows,
            "negative_price_rows": negative_price_rows,
            "eod_settlement_rows": eod_settlement_rows,
            "observed_l1_rows": observed_l1_rows,
            "observed_lots_by_date_symbol": {
                f"{k[0]}|{k[1]}": tuple(sorted(v)) for k, v in sorted(lots_by_dt_sym.items())
            },
        }

    def summarize_equity_eod_coverage(self) -> dict[str, Any]:
        """Stream-aggregate complete equity/index EOD coverage without 25k query truncation."""
        row_count = 0
        trade_dates: set[str] = set()
        underlyings: set[str] = set()
        invalid_prices = 0
        with self._connection() as conn:
            cursor = conn.execute("SELECT payload_json FROM equity_index_eod")
            for r in cursor:
                row_count += 1
                obj = json.loads(str(r["payload_json"]))
                ts_raw = obj.get("observation_timestamp_utc")
                if ts_raw:
                    dt = validate_bounded_utc_timestamp(str(ts_raw), "observation_timestamp_utc")
                    trade_dates.add(dt.date().isoformat())
                sym = obj.get("underlying_symbol")
                if sym:
                    underlyings.add(str(sym))
                for pk in ("open", "high", "low", "close"):
                    pv = obj.get(pk)
                    if pv is None or Decimal(str(pv)) <= Decimal("0"):
                        invalid_prices += 1
                        break
        return {
            "row_count": row_count,
            "trade_dates": tuple(sorted(trade_dates)),
            "underlyings": tuple(sorted(underlyings)),
            "invalid_price_count": invalid_prices,
        }

    def summarize_risk_free_rate_coverage(self) -> dict[str, Any]:
        """Aggregate risk-free rate coverage metrics cleanly from risk_free_rates."""
        row_count = 0
        obs_dates: set[str] = set()
        benchmarks: set[str] = set()
        with self._connection() as conn:
            for r in conn.execute("SELECT payload_json FROM risk_free_rates"):
                row_count += 1
                obj = json.loads(str(r["payload_json"]))
                if obj.get("observation_date"):
                    obs_dates.add(str(obj["observation_date"]))
                if obj.get("benchmark"):
                    benchmarks.add(str(obj["benchmark"]))
        sorted_dts = sorted(obs_dates)
        return {
            "row_count": row_count,
            "observation_dates": tuple(sorted_dts),
            "benchmarks": tuple(sorted(benchmarks)),
            "date_range_start": sorted_dts[0] if sorted_dts else None,
            "date_range_end": sorted_dts[-1] if sorted_dts else None,
        }

    def summarize_window_coverage(self, *, start_date: date, end_date: date) -> dict[str, Any]:
        """Compute exact EOD, F&O, VIX, and rate coverage inside `[start_date, end_date]`."""
        s_int = _date_int(validate_strict_date_field(start_date, "start_date"))
        e_int = _date_int(validate_strict_date_field(end_date, "end_date"))
        ist = ZoneInfo("Asia/Kolkata")
        bhav_dates: set[date] = set()
        bhav_syms_by_date: dict[str, set[str]] = {}
        bhav_rows = 0
        observed_l1 = 0
        eq_dates: set[date] = set()
        eq_syms_by_date: dict[str, set[str]] = {}
        eq_rows = 0
        vix_dates: set[date] = set()
        vix_rows = 0
        rf_rows = 0
        rf_dates: set[date] = set()
        with self._connection() as conn:
            for r in conn.execute(
                "SELECT trade_date_int, underlying_symbol, payload_json FROM derivatives_bhavcopy "
                "WHERE trade_date_int BETWEEN ? AND ?",
                (s_int, e_int),
            ):
                bhav_rows += 1
                td_i = int(r["trade_date_int"])
                dt_obj = date(td_i // 10_000, (td_i // 100) % 100, td_i % 100)
                bhav_dates.add(dt_obj)
                bhav_syms_by_date.setdefault(dt_obj.isoformat(), set()).add(
                    str(r["underlying_symbol"]).upper()
                )
                obj = json.loads(str(r["payload_json"]))
                if (obj.get("provenance") or {}).get("data_origin") == "OBSERVED":
                    observed_l1 += 1

            for r in conn.execute("SELECT underlying_symbol, obs_ts_us FROM equity_index_eod"):
                d_ist = (
                    datetime.fromtimestamp(int(r["obs_ts_us"]) // 1_000_000, tz=UTC)
                    .astimezone(ist)
                    .date()
                )
                if start_date <= d_ist <= end_date:
                    eq_rows += 1
                    eq_dates.add(d_ist)
                    eq_syms_by_date.setdefault(d_ist.isoformat(), set()).add(
                        str(r["underlying_symbol"]).upper()
                    )

            for r in conn.execute("SELECT obs_ts_us FROM india_vix"):
                d_ist = (
                    datetime.fromtimestamp(int(r["obs_ts_us"]) // 1_000_000, tz=UTC)
                    .astimezone(ist)
                    .date()
                )
                if start_date <= d_ist <= end_date:
                    vix_rows += 1
                    vix_dates.add(d_ist)

            for r in conn.execute(
                "SELECT obs_date_int FROM risk_free_rates WHERE obs_date_int BETWEEN ? AND ?",
                (s_int, e_int),
            ):
                rf_rows += 1
                rd_i = int(r["obs_date_int"])
                rf_dates.add(date(rd_i // 10_000, (rd_i // 100) % 100, rd_i % 100))

        return {
            "bhav_rows": bhav_rows,
            "bhav_dates": tuple(sorted(bhav_dates)),
            "bhav_symbols_by_date": {k: tuple(sorted(v)) for k, v in bhav_syms_by_date.items()},
            "observed_l1_rows": observed_l1,
            "eq_rows": eq_rows,
            "eq_dates": tuple(sorted(eq_dates)),
            "eq_symbols_by_date": {k: tuple(sorted(v)) for k, v in eq_syms_by_date.items()},
            "vix_rows": vix_rows,
            "vix_dates": tuple(sorted(vix_dates)),
            "rf_rows": rf_rows,
            "rf_dates": tuple(sorted(rf_dates)),
        }

    def verify_foundation_integrity(self) -> tuple[int, list[CorruptRecordEntry]]:
        """Verify stored checksum digests across all foundation tables."""
        tables = (
            ("source_manifests", "manifest_id"),
            ("equity_index_eod", "record_key"),
            ("derivatives_bhavcopy", "record_key"),
            ("contract_specs", "spec_id"),
            ("lot_size_history", "lot_record_id"),
            ("expiry_schedules", "schedule_record_id"),
            ("calendar_records", "record_id"),
            ("corporate_actions", "corporate_action_id"),
            ("india_vix", "record_key"),
            ("risk_free_rates", "rate_id"),
            ("fee_schedules", "schedule_id"),
            ("ingestion_records", "ingestion_id"),
            ("quality_reports", "report_id"),
        )
        checked = 0
        corrupt: list[CorruptRecordEntry] = []
        with self._connection() as conn:
            for tname, pk_col in tables:
                rows = conn.execute(
                    f"SELECT {pk_col}, content_sha256, payload_json FROM {tname}"
                ).fetchall()
                for row in rows:
                    checked += 1
                    try:
                        parsed = json.loads(str(row["payload_json"]))
                        if compute_foundation_sha256(parsed) != str(row["content_sha256"]):
                            corrupt.append(
                                CorruptRecordEntry(
                                    location=f"foundation:{tname}:{row[pk_col]}",
                                    reason="Content SHA-256 checksum mismatch.",
                                )
                            )
                    except Exception as exc:
                        corrupt.append(
                            CorruptRecordEntry(
                                location=f"foundation:{tname}:{row[pk_col]}",
                                reason=f"Corrupted JSON payload: {exc}",
                            )
                        )
        return checked, corrupt


class HistoricalFoundationRepository:
    """Unified multi-tier repository implementing Phase 10 HistoricalRepository cleanly."""

    def __init__(self, root_dir: str | Path) -> None:
        safe_root = validate_safe_file_path(root_dir)
        safe_root.mkdir(parents=True, exist_ok=True)
        self._root = safe_root
        self._raw_archive = RawSourceArchive(safe_root)
        self._parquet_store = ParquetAnalyticalStore(safe_root)
        self._catalog_store = SQLiteHistoricalStore(safe_root / "canonical" / "catalog.sqlite")
        self._foundation_store = FoundationSQLiteStore(
            safe_root / "canonical" / "foundation.sqlite"
        )

    @property
    def root_dir(self) -> Path:
        """Return repository root directory."""
        return self._root

    @property
    def raw_archive(self) -> RawSourceArchive:
        """Return Tier 0 immutable raw archive."""
        return self._raw_archive

    @property
    def parquet_store(self) -> ParquetAnalyticalStore:
        """Return Tier 2 normalized Parquet archive."""
        return self._parquet_store

    @property
    def catalog_store(self) -> SQLiteHistoricalStore:
        """Return Phase 10 SQLiteHistoricalStore."""
        return self._catalog_store

    @property
    def foundation_store(self) -> FoundationSQLiteStore:
        """Return Phase 13.2 canonical & governance store."""
        return self._foundation_store

    # -- Phase 10 HistoricalRepository protocol implementation --

    @property
    def backend_kind(self) -> StorageBackendKind:
        return self._catalog_store.backend_kind

    @property
    def schema_version(self) -> str:
        return self._catalog_store.schema_version

    def save_instrument_versions(
        self,
        versions: Sequence[HistoricalInstrumentVersion],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        return self._catalog_store.save_instrument_versions(
            versions, conflict_policy=conflict_policy
        )

    def save_option_contracts(
        self,
        contracts: Sequence[HistoricalOptionContract],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        return self._catalog_store.save_option_contracts(contracts, conflict_policy=conflict_policy)

    def save_option_quotes(
        self,
        quotes: Sequence[HistoricalOptionQuote],
        *,
        grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        return self._catalog_store.save_option_quotes(
            quotes, grades=grades, conflict_policy=conflict_policy
        )

    def save_price_bars(
        self,
        bars: Sequence[HistoricalPriceBar],
        *,
        grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        return self._catalog_store.save_price_bars(
            bars, grades=grades, conflict_policy=conflict_policy
        )

    def save_underlying_observations(
        self,
        observations: Sequence[HistoricalUnderlyingObservation],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        return self._catalog_store.save_underlying_observations(
            observations, conflict_policy=conflict_policy
        )

    def save_option_chain_snapshot(
        self,
        snapshot: HistoricalOptionChainSnapshot,
        *,
        quote_grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        return self._catalog_store.save_option_chain_snapshot(
            snapshot, quote_grades=quote_grades, conflict_policy=conflict_policy
        )

    def query_instrument_versions(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalInstrumentVersion, ...]:
        return self._catalog_store.query_instrument_versions(query)

    def query_option_contracts(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionContract, ...]:
        return self._catalog_store.query_option_contracts(query)

    def query_option_quotes(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionQuote, ...]:
        return self._catalog_store.query_option_quotes(query)

    def query_option_quote_envelopes(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[StoredRecordEnvelope, ...]:
        return self._catalog_store.query_option_quote_envelopes(query)

    def query_price_bars(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalPriceBar, ...]:
        return self._catalog_store.query_price_bars(query)

    def query_underlying_observations(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalUnderlyingObservation, ...]:
        return self._catalog_store.query_underlying_observations(query)

    def get_option_chain_snapshot(
        self,
        snapshot_id: str,
        *,
        clock_utc: datetime | None = None,
    ) -> HistoricalOptionChainSnapshot | None:
        return self._catalog_store.get_option_chain_snapshot(snapshot_id, clock_utc=clock_utc)

    def query_option_chain_snapshots(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionChainSnapshot, ...]:
        return self._catalog_store.query_option_chain_snapshots(query)

    def list_conflicts(self, *, limit: int = 1_000) -> tuple[ConflictRecord, ...]:
        return self._catalog_store.list_conflicts(limit=limit)

    def get_statistics(self) -> StorageStatistics:
        return self._catalog_store.get_statistics()

    def verify_integrity(self) -> IntegrityCheckReport:
        cat_rep = self._catalog_store.verify_integrity()
        fnd_checked, fnd_corrupt = self._foundation_store.verify_foundation_integrity()
        all_corrupt = (*cat_rep.corrupt_entries, *fnd_corrupt)
        is_ok = cat_rep.is_healthy and len(fnd_corrupt) == 0
        msgs = list(cat_rep.messages)
        if fnd_corrupt:
            msgs.append(f"Foundation store detected {len(fnd_corrupt)} corrupted record(s).")
        return IntegrityCheckReport(
            backend_kind=cat_rep.backend_kind,
            is_healthy=is_ok,
            schema_version=f"{cat_rep.schema_version}+foundation.{FOUNDATION_SQLITE_SCHEMA_VERSION}",
            checked_records=cat_rep.checked_records + fnd_checked,
            corrupt_entries=all_corrupt,
            messages=tuple(msgs),
        )

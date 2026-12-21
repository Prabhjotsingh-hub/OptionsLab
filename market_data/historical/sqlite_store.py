"""Standard-library SQLite durable storage implementing HistoricalRepository."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from market_data.historical._common import (
    MAX_BATCH_OBSERVATIONS,
    MAX_QUERY_LIMIT,
    validate_bounded_utc_timestamp,
    validate_safe_file_path,
    validate_sequence_input,
    validate_strict_int,
)
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    ConflictPolicy,
    DataOrigin,
    DuplicateResolutionStatus,
    HistoricalDataGrade,
    HistoricalRecordType,
    StorageBackendKind,
)
from market_data.historical.exceptions import (
    HistoricalConflictError,
    HistoricalIntegrityError,
    HistoricalStorageError,
    HistoricalValidationError,
)
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quality import QualityPolicyConfig
from market_data.historical.quotes import (
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.historical.serialization import (
    HISTORICAL_RECORD_SCHEMA_VERSION,
    StoredRecordEnvelope,
    canonical_json_dumps,
    compute_canonical_content_sha256,
    serialize_canonical_payload,
)
from market_data.historical.storage import (
    ConflictRecord,
    CorruptRecordEntry,
    HistoricalQueryFilter,
    IntegrityCheckReport,
    StorageStatistics,
    StorageWriteResult,
    chain_snapshot_key,
    instrument_version_key,
    matching_grades_for_minimum,
    option_contract_key,
    option_quote_key,
    price_bar_key,
    underlying_obs_key,
)
from market_data.historical.validation import (
    assess_option_quote_quality,
    assess_price_bar_quality,
)

__all__ = [
    "SQLITE_SCHEMA_VERSION",
    "SQLiteHistoricalStore",
]

SQLITE_SCHEMA_VERSION: int = 1
_UNIX_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


def _dt_to_epoch_us(dt: datetime) -> int:
    utc_dt = dt.astimezone(UTC)
    delta = utc_dt - _UNIX_EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _safe_json_loads(raw: str, location: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HistoricalIntegrityError(
            f"Corrupted JSON payload in SQLite at {location}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise HistoricalIntegrityError(f"Expected JSON object payload in SQLite at {location}.")
    return parsed


class SQLiteHistoricalStore:
    """Durable parameterized SQLite historical store with schema migrations & transactions."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        auto_migrate: bool = True,
    ) -> None:
        raw = str(db_path)
        if raw == ":memory:":
            self._db_target: str = ":memory:"
            self._persistent_conn: sqlite3.Connection | None = sqlite3.connect(
                ":memory:", isolation_level=None, check_same_thread=False
            )
            self._persistent_conn.row_factory = sqlite3.Row
        else:
            safe_path = validate_safe_file_path(
                db_path,
                allowed_extensions=frozenset({".db", ".sqlite", ".sqlite3"}),
            )
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            self._db_target = str(safe_path)
            self._persistent_conn = None

        self._closed = False
        if auto_migrate:
            self.initialize_schema()

    @property
    def backend_kind(self) -> StorageBackendKind:
        return StorageBackendKind.SQLITE

    @property
    def schema_version(self) -> str:
        return f"{SQLITE_SCHEMA_VERSION}.0.0"

    @property
    def db_path(self) -> str:
        return self._db_target

    def close(self) -> None:
        """Close persistent connection cleanly if holding an in-memory database."""
        if self._persistent_conn is not None and not self._closed:
            self._persistent_conn.close()
        self._closed = True

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise HistoricalStorageError("SQLiteHistoricalStore is already closed.")
        if self._persistent_conn is not None:
            conn = self._persistent_conn
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            return
        conn = sqlite3.connect(self._db_target, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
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
            except HistoricalConflictError:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            except HistoricalStorageError:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            except sqlite3.Error as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise HistoricalStorageError(f"SQLite transaction failed: {exc}") from exc
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def initialize_schema(self) -> int:
        """Initialize or migrate schema deterministically inside an atomic transaction."""
        with self._transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at_utc TEXT NOT NULL,
                    description TEXT NOT NULL
                )
                """
            )
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS ver FROM schema_migrations"
            ).fetchone()
            current_ver = int(row["ver"]) if row is not None else 0
            if current_ver > SQLITE_SCHEMA_VERSION:
                raise HistoricalIntegrityError(
                    f"Database schema version {current_ver} is newer than supported "
                    f"version {SQLITE_SCHEMA_VERSION}."
                )
            if current_ver < 1:
                self._apply_migration_v1(conn)
            else:
                self._ensure_metadata_causal_columns(conn)
            return SQLITE_SCHEMA_VERSION

    @staticmethod
    def _ensure_metadata_causal_columns(conn: sqlite3.Connection) -> None:
        iv_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(instrument_versions)")}
        if "avail_ts_us" not in iv_cols:
            conn.execute("ALTER TABLE instrument_versions ADD COLUMN avail_ts_us INTEGER")
            conn.execute(
                "UPDATE instrument_versions SET avail_ts_us = eff_from_us WHERE avail_ts_us IS NULL"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_iv_causal "
                "ON instrument_versions (avail_ts_us, eff_from_us, eff_to_us)"
            )
        oc_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(option_contracts)")}
        if "eff_to_us" not in oc_cols:
            conn.execute("ALTER TABLE option_contracts ADD COLUMN eff_to_us INTEGER")
        if "listed_at_us" not in oc_cols:
            conn.execute("ALTER TABLE option_contracts ADD COLUMN listed_at_us INTEGER")
        if "avail_ts_us" not in oc_cols:
            conn.execute("ALTER TABLE option_contracts ADD COLUMN avail_ts_us INTEGER")
            conn.execute(
                "UPDATE option_contracts SET avail_ts_us = eff_from_us WHERE avail_ts_us IS NULL"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_oc_causal "
                "ON option_contracts (avail_ts_us, eff_from_us, eff_to_us)"
            )

    @staticmethod
    def _apply_migration_v1(conn: sqlite3.Connection) -> None:
        ddl_statements = (
            """
            CREATE TABLE IF NOT EXISTS instrument_versions (
                canonical_instrument_id TEXT PRIMARY KEY,
                underlying_id TEXT NOT NULL,
                exchange TEXT NOT NULL,
                segment TEXT NOT NULL,
                instrument_kind TEXT NOT NULL,
                trading_symbol TEXT NOT NULL,
                currency TEXT NOT NULL,
                status TEXT NOT NULL,
                eff_from_us INTEGER NOT NULL,
                eff_to_us INTEGER,
                avail_ts_us INTEGER NOT NULL,
                source_provider TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_iv_underlying
                ON instrument_versions (underlying_id, eff_from_us)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_iv_symbol
                ON instrument_versions (trading_symbol, eff_from_us)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_iv_causal
                ON instrument_versions (avail_ts_us, eff_from_us, eff_to_us)
            """,
            """
            CREATE TABLE IF NOT EXISTS option_contracts (
                canonical_contract_id TEXT PRIMARY KEY,
                underlying_instrument_id TEXT NOT NULL,
                option_type TEXT NOT NULL,
                strike_price TEXT NOT NULL,
                expiration_date TEXT NOT NULL,
                settlement_type TEXT NOT NULL,
                currency TEXT NOT NULL,
                eff_from_us INTEGER NOT NULL,
                eff_to_us INTEGER,
                listed_at_us INTEGER,
                avail_ts_us INTEGER NOT NULL,
                source_provider TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_oc_und_exp
                ON option_contracts (underlying_instrument_id, expiration_date)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_oc_causal
                ON option_contracts (avail_ts_us, eff_from_us, eff_to_us)
            """,
            """
            CREATE TABLE IF NOT EXISTS option_quotes (
                record_key TEXT PRIMARY KEY,
                canonical_instrument_id TEXT NOT NULL,
                obs_ts_us INTEGER NOT NULL,
                quote_ts_us INTEGER NOT NULL,
                avail_ts_us INTEGER NOT NULL,
                source TEXT NOT NULL,
                data_origin TEXT NOT NULL,
                quality_grade TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_oq_inst_obs
                ON option_quotes (canonical_instrument_id, obs_ts_us, quote_ts_us)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_oq_avail
                ON option_quotes (avail_ts_us)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_oq_source
                ON option_quotes (source)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_oq_origin_grade
                ON option_quotes (data_origin, quality_grade)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_oq_multi_source_check
                ON option_quotes (canonical_instrument_id, obs_ts_us, quote_ts_us, source)
            """,
            """
            CREATE TABLE IF NOT EXISTS price_bars (
                record_key TEXT PRIMARY KEY,
                canonical_instrument_id TEXT NOT NULL,
                interval TEXT NOT NULL,
                obs_ts_us INTEGER NOT NULL,
                avail_ts_us INTEGER NOT NULL,
                source TEXT NOT NULL,
                data_origin TEXT NOT NULL,
                quality_grade TEXT NOT NULL,
                is_adjusted INTEGER NOT NULL,
                content_sha256 TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_pb_inst_obs
                ON price_bars (canonical_instrument_id, interval, obs_ts_us)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_pb_avail
                ON price_bars (avail_ts_us)
            """,
            """
            CREATE TABLE IF NOT EXISTS underlying_observations (
                record_key TEXT PRIMARY KEY,
                underlying_id TEXT NOT NULL,
                obs_ts_us INTEGER NOT NULL,
                quote_ts_us INTEGER NOT NULL,
                avail_ts_us INTEGER NOT NULL,
                source TEXT NOT NULL,
                data_origin TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_uo_und_obs
                ON underlying_observations (underlying_id, obs_ts_us, quote_ts_us)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_uo_avail
                ON underlying_observations (avail_ts_us)
            """,
            """
            CREATE TABLE IF NOT EXISTS option_chain_snapshots (
                snapshot_key TEXT PRIMARY KEY,
                snapshot_id TEXT NOT NULL UNIQUE,
                underlying_id TEXT NOT NULL,
                obs_ts_us INTEGER NOT NULL,
                avail_ts_us INTEGER NOT NULL,
                source TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_ocs_und_avail
                ON option_chain_snapshots (underlying_id, avail_ts_us)
            """,
            """
            CREATE TABLE IF NOT EXISTS historical_conflicts (
                conflict_id TEXT PRIMARY KEY,
                record_type TEXT NOT NULL,
                record_key TEXT NOT NULL,
                existing_sha256 TEXT NOT NULL,
                incoming_sha256 TEXT NOT NULL,
                source TEXT NOT NULL,
                detected_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_hc_key
                ON historical_conflicts (record_type, record_key)
            """,
            """
            CREATE TABLE IF NOT EXISTS dataset_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                content_sha256 TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """,
        )
        for stmt in ddl_statements:
            conn.execute(stmt)
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at_utc, description) VALUES (?, ?, ?)",
            (
                1,
                datetime.now(UTC).isoformat(),
                "Initial Phase 10.3 historical storage schema v1",
            ),
        )

    def current_schema_version_number(self) -> int:
        """Return integer migration version recorded in schema_migrations."""
        with self._connection() as conn:
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
            ).fetchone()
            if has_table is None:
                return 0
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS ver FROM schema_migrations"
            ).fetchone()
            return int(row["ver"]) if row is not None else 0

    def _record_conflict(
        self,
        conn: sqlite3.Connection,
        *,
        record_type: HistoricalRecordType,
        record_key: str,
        existing_sha: str,
        incoming_sha: str,
        source: str,
        existing_payload: Mapping[str, Any],
        incoming_payload: Mapping[str, Any],
    ) -> ConflictRecord:
        conflict = ConflictRecord(
            conflict_id=f"cnf_{uuid.uuid4().hex[:16]}",
            record_type=record_type,
            record_key=record_key,
            existing_sha256=existing_sha,
            incoming_sha256=incoming_sha,
            source=source,
            detected_at_utc=datetime.now(UTC),
            existing_payload=dict(existing_payload),
            incoming_payload=dict(incoming_payload),
            reason=(
                f"Conflicting content hash for {record_type.value} key '{record_key}': "
                f"existing={existing_sha[:12]} vs incoming={incoming_sha[:12]}."
            ),
        )
        conn.execute(
            """
            INSERT INTO historical_conflicts (
                conflict_id, record_type, record_key, existing_sha256,
                incoming_sha256, source, detected_at_utc, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conflict.conflict_id,
                conflict.record_type.value,
                conflict.record_key,
                conflict.existing_sha256,
                conflict.incoming_sha256,
                conflict.source,
                conflict.detected_at_utc.isoformat(),
                canonical_json_dumps(conflict.model_dump(mode="json")),
            ),
        )
        return conflict

    def _handle_key_lookup(
        self,
        conn: sqlite3.Connection,
        *,
        table_name: str,
        key_col: str,
        record_type: HistoricalRecordType,
        record_key: str,
        incoming_sha: str,
        incoming_payload: Mapping[str, Any],
        source: str,
        conflict_policy: ConflictPolicy,
        conflicts_out: list[ConflictRecord],
    ) -> DuplicateResolutionStatus | None:
        row = conn.execute(
            f"SELECT content_sha256, payload_json FROM {table_name} WHERE {key_col} = ?",
            (record_key,),
        ).fetchone()
        if row is None:
            return None
        existing_sha = str(row["content_sha256"])
        if existing_sha == incoming_sha:
            return DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED
        if conflict_policy == ConflictPolicy.FAIL_ON_CONFLICT:
            raise HistoricalConflictError(
                f"Conflicting record for {record_type.value} key '{record_key}' "
                f"(existing={existing_sha[:12]}, incoming={incoming_sha[:12]})."
            )
        existing_payload = _safe_json_loads(str(row["payload_json"]), f"{table_name}:{record_key}")
        conflicts_out.append(
            self._record_conflict(
                conn,
                record_type=record_type,
                record_key=record_key,
                existing_sha=existing_sha,
                incoming_sha=incoming_sha,
                source=source,
                existing_payload=existing_payload,
                incoming_payload=incoming_payload,
            )
        )
        return DuplicateResolutionStatus.CONFLICT_DETECTED

    def save_instrument_versions(
        self,
        versions: Sequence[HistoricalInstrumentVersion],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        seq = validate_sequence_input(versions, "versions", max_items=MAX_BATCH_OBSERVATIONS)
        statuses: list[DuplicateResolutionStatus] = []
        conflicts: list[ConflictRecord] = []
        inserted = dup_count = conf_count = 0

        with self._transaction() as conn:
            for idx, item in enumerate(seq):
                if not isinstance(item, HistoricalInstrumentVersion):
                    raise HistoricalValidationError(
                        f"versions[{idx}] must be HistoricalInstrumentVersion."
                    )
                key = instrument_version_key(item)
                payload = serialize_canonical_payload(item)
                sha = compute_canonical_content_sha256(
                    item, record_type=HistoricalRecordType.INSTRUMENT_VERSION
                )
                existing_status = self._handle_key_lookup(
                    conn,
                    table_name="instrument_versions",
                    key_col="canonical_instrument_id",
                    record_type=HistoricalRecordType.INSTRUMENT_VERSION,
                    record_key=key,
                    incoming_sha=sha,
                    incoming_payload=payload,
                    source=item.source_provider,
                    conflict_policy=conflict_policy,
                    conflicts_out=conflicts,
                )
                if existing_status == DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED:
                    dup_count += 1
                    statuses.append(existing_status)
                    continue
                if existing_status == DuplicateResolutionStatus.CONFLICT_DETECTED:
                    conf_count += 1
                    statuses.append(existing_status)
                    continue

                conn.execute(
                    """
                    INSERT INTO instrument_versions (
                        canonical_instrument_id, underlying_id, exchange, segment,
                        instrument_kind, trading_symbol, currency, status,
                        eff_from_us, eff_to_us, avail_ts_us, source_provider, content_sha256,
                        schema_version, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.canonical_instrument_id,
                        item.underlying_id,
                        item.exchange,
                        item.segment,
                        item.instrument_kind.value,
                        item.trading_symbol,
                        item.currency,
                        item.status.value,
                        _dt_to_epoch_us(item.effective_from_utc),
                        _dt_to_epoch_us(item.effective_to_utc)
                        if item.effective_to_utc is not None
                        else None,
                        _dt_to_epoch_us(item.effective_available_at_utc),
                        item.source_provider,
                        sha,
                        HISTORICAL_RECORD_SCHEMA_VERSION,
                        canonical_json_dumps(payload),
                    ),
                )
                inserted += 1
                statuses.append(DuplicateResolutionStatus.INSERTED)

        return StorageWriteResult(
            record_type=HistoricalRecordType.INSTRUMENT_VERSION,
            submitted_count=len(seq),
            inserted_count=inserted,
            exact_duplicate_count=dup_count,
            conflict_count=conf_count,
            distinct_source_count=0,
            per_item_statuses=tuple(statuses),
            conflicts=tuple(conflicts),
        )

    def save_option_contracts(
        self,
        contracts: Sequence[HistoricalOptionContract],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        seq = validate_sequence_input(contracts, "contracts", max_items=MAX_BATCH_OBSERVATIONS)
        statuses: list[DuplicateResolutionStatus] = []
        conflicts: list[ConflictRecord] = []
        inserted = dup_count = conf_count = 0

        with self._transaction() as conn:
            for idx, item in enumerate(seq):
                if not isinstance(item, HistoricalOptionContract):
                    raise HistoricalValidationError(
                        f"contracts[{idx}] must be HistoricalOptionContract."
                    )
                key = option_contract_key(item)
                payload = serialize_canonical_payload(item)
                sha = compute_canonical_content_sha256(
                    item, record_type=HistoricalRecordType.OPTION_CONTRACT
                )
                existing_status = self._handle_key_lookup(
                    conn,
                    table_name="option_contracts",
                    key_col="canonical_contract_id",
                    record_type=HistoricalRecordType.OPTION_CONTRACT,
                    record_key=key,
                    incoming_sha=sha,
                    incoming_payload=payload,
                    source=item.instrument.source_provider,
                    conflict_policy=conflict_policy,
                    conflicts_out=conflicts,
                )
                if existing_status == DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED:
                    dup_count += 1
                    statuses.append(existing_status)
                    continue
                if existing_status == DuplicateResolutionStatus.CONFLICT_DETECTED:
                    conf_count += 1
                    statuses.append(existing_status)
                    continue

                conn.execute(
                    """
                    INSERT INTO option_contracts (
                        canonical_contract_id, underlying_instrument_id, option_type,
                        strike_price, expiration_date, settlement_type, currency,
                        eff_from_us, eff_to_us, listed_at_us, avail_ts_us,
                        source_provider, content_sha256, schema_version, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.canonical_contract_id,
                        item.underlying_instrument_id,
                        item.option_type.value,
                        str(item.strike_price),
                        item.expiration_date.isoformat(),
                        item.settlement_type.value,
                        item.currency,
                        _dt_to_epoch_us(item.instrument.effective_from_utc),
                        _dt_to_epoch_us(item.instrument.effective_to_utc)
                        if item.instrument.effective_to_utc is not None
                        else None,
                        _dt_to_epoch_us(item.listed_at_utc)
                        if item.listed_at_utc is not None
                        else None,
                        _dt_to_epoch_us(item.effective_available_at_utc),
                        item.instrument.source_provider,
                        sha,
                        HISTORICAL_RECORD_SCHEMA_VERSION,
                        canonical_json_dumps(payload),
                    ),
                )
                inserted += 1
                statuses.append(DuplicateResolutionStatus.INSERTED)

        return StorageWriteResult(
            record_type=HistoricalRecordType.OPTION_CONTRACT,
            submitted_count=len(seq),
            inserted_count=inserted,
            exact_duplicate_count=dup_count,
            conflict_count=conf_count,
            distinct_source_count=0,
            per_item_statuses=tuple(statuses),
            conflicts=tuple(conflicts),
        )

    def save_option_quotes(
        self,
        quotes: Sequence[HistoricalOptionQuote],
        *,
        grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        seq = validate_sequence_input(quotes, "quotes", max_items=MAX_BATCH_OBSERVATIONS)
        if grades is not None and len(grades) != len(seq):
            raise HistoricalValidationError("grades length must match quotes length.")
        statuses: list[DuplicateResolutionStatus] = []
        conflicts: list[ConflictRecord] = []
        inserted = dup_count = conf_count = distinct_src = 0
        default_policy = QualityPolicyConfig()

        with self._transaction() as conn:
            for idx, item in enumerate(seq):
                if not isinstance(item, HistoricalOptionQuote):
                    raise HistoricalValidationError(f"quotes[{idx}] must be HistoricalOptionQuote.")
                grade = (
                    grades[idx]
                    if grades is not None
                    else assess_option_quote_quality(item, policy=default_policy).grade
                )
                key = option_quote_key(item)
                payload = serialize_canonical_payload(item)
                sha = compute_canonical_content_sha256(
                    item, record_type=HistoricalRecordType.OPTION_QUOTE
                )
                existing_status = self._handle_key_lookup(
                    conn,
                    table_name="option_quotes",
                    key_col="record_key",
                    record_type=HistoricalRecordType.OPTION_QUOTE,
                    record_key=key,
                    incoming_sha=sha,
                    incoming_payload=payload,
                    source=item.provenance.source,
                    conflict_policy=conflict_policy,
                    conflicts_out=conflicts,
                )
                if existing_status == DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED:
                    dup_count += 1
                    statuses.append(existing_status)
                    continue
                if existing_status == DuplicateResolutionStatus.CONFLICT_DETECTED:
                    conf_count += 1
                    statuses.append(existing_status)
                    continue

                obs_us = _dt_to_epoch_us(item.observation_timestamp_utc)
                q_us = _dt_to_epoch_us(item.quote_timestamp_utc)
                other_src = conn.execute(
                    """
                    SELECT 1 FROM option_quotes
                    WHERE canonical_instrument_id = ?
                      AND obs_ts_us = ?
                      AND quote_ts_us = ?
                      AND source != ?
                    LIMIT 1
                    """,
                    (item.canonical_instrument_id, obs_us, q_us, item.provenance.source),
                ).fetchone()

                conn.execute(
                    """
                    INSERT INTO option_quotes (
                        record_key, canonical_instrument_id, obs_ts_us, quote_ts_us,
                        avail_ts_us, source, data_origin, quality_grade,
                        content_sha256, schema_version, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        item.canonical_instrument_id,
                        obs_us,
                        q_us,
                        _dt_to_epoch_us(item.available_at_utc),
                        item.provenance.source,
                        item.provenance.data_origin.value,
                        grade.value,
                        sha,
                        HISTORICAL_RECORD_SCHEMA_VERSION,
                        canonical_json_dumps(payload),
                    ),
                )
                if other_src is not None:
                    distinct_src += 1
                    statuses.append(DuplicateResolutionStatus.DISTINCT_SOURCE_ACCEPTED)
                else:
                    inserted += 1
                    statuses.append(DuplicateResolutionStatus.INSERTED)

        return StorageWriteResult(
            record_type=HistoricalRecordType.OPTION_QUOTE,
            submitted_count=len(seq),
            inserted_count=inserted,
            exact_duplicate_count=dup_count,
            conflict_count=conf_count,
            distinct_source_count=distinct_src,
            per_item_statuses=tuple(statuses),
            conflicts=tuple(conflicts),
        )

    def save_price_bars(
        self,
        bars: Sequence[HistoricalPriceBar],
        *,
        grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        seq = validate_sequence_input(bars, "bars", max_items=MAX_BATCH_OBSERVATIONS)
        if grades is not None and len(grades) != len(seq):
            raise HistoricalValidationError("grades length must match bars length.")
        statuses: list[DuplicateResolutionStatus] = []
        conflicts: list[ConflictRecord] = []
        inserted = dup_count = conf_count = distinct_src = 0

        with self._transaction() as conn:
            for idx, item in enumerate(seq):
                if not isinstance(item, HistoricalPriceBar):
                    raise HistoricalValidationError(f"bars[{idx}] must be HistoricalPriceBar.")
                grade = grades[idx] if grades is not None else assess_price_bar_quality(item).grade
                key = price_bar_key(item)
                payload = serialize_canonical_payload(item)
                sha = compute_canonical_content_sha256(
                    item, record_type=HistoricalRecordType.PRICE_BAR
                )
                existing_status = self._handle_key_lookup(
                    conn,
                    table_name="price_bars",
                    key_col="record_key",
                    record_type=HistoricalRecordType.PRICE_BAR,
                    record_key=key,
                    incoming_sha=sha,
                    incoming_payload=payload,
                    source=item.provenance.source,
                    conflict_policy=conflict_policy,
                    conflicts_out=conflicts,
                )
                if existing_status == DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED:
                    dup_count += 1
                    statuses.append(existing_status)
                    continue
                if existing_status == DuplicateResolutionStatus.CONFLICT_DETECTED:
                    conf_count += 1
                    statuses.append(existing_status)
                    continue

                obs_us = _dt_to_epoch_us(item.observation_timestamp_utc)
                other_src = conn.execute(
                    """
                    SELECT 1 FROM price_bars
                    WHERE canonical_instrument_id = ?
                      AND interval = ?
                      AND obs_ts_us = ?
                      AND source != ?
                    LIMIT 1
                    """,
                    (
                        item.canonical_instrument_id,
                        item.interval.value,
                        obs_us,
                        item.provenance.source,
                    ),
                ).fetchone()

                conn.execute(
                    """
                    INSERT INTO price_bars (
                        record_key, canonical_instrument_id, interval, obs_ts_us,
                        avail_ts_us, source, data_origin, quality_grade, is_adjusted,
                        content_sha256, schema_version, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        item.canonical_instrument_id,
                        item.interval.value,
                        obs_us,
                        _dt_to_epoch_us(item.available_at_utc),
                        item.provenance.source,
                        item.provenance.data_origin.value,
                        grade.value,
                        1 if item.provenance.is_adjusted else 0,
                        sha,
                        HISTORICAL_RECORD_SCHEMA_VERSION,
                        canonical_json_dumps(payload),
                    ),
                )
                if other_src is not None:
                    distinct_src += 1
                    statuses.append(DuplicateResolutionStatus.DISTINCT_SOURCE_ACCEPTED)
                else:
                    inserted += 1
                    statuses.append(DuplicateResolutionStatus.INSERTED)

        return StorageWriteResult(
            record_type=HistoricalRecordType.PRICE_BAR,
            submitted_count=len(seq),
            inserted_count=inserted,
            exact_duplicate_count=dup_count,
            conflict_count=conf_count,
            distinct_source_count=distinct_src,
            per_item_statuses=tuple(statuses),
            conflicts=tuple(conflicts),
        )

    def save_underlying_observations(
        self,
        observations: Sequence[HistoricalUnderlyingObservation],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        seq = validate_sequence_input(
            observations, "observations", max_items=MAX_BATCH_OBSERVATIONS
        )
        statuses: list[DuplicateResolutionStatus] = []
        conflicts: list[ConflictRecord] = []
        inserted = dup_count = conf_count = distinct_src = 0

        with self._transaction() as conn:
            for idx, item in enumerate(seq):
                if not isinstance(item, HistoricalUnderlyingObservation):
                    raise HistoricalValidationError(
                        f"observations[{idx}] must be HistoricalUnderlyingObservation."
                    )
                key = underlying_obs_key(item)
                payload = serialize_canonical_payload(item)
                sha = compute_canonical_content_sha256(
                    item, record_type=HistoricalRecordType.UNDERLYING_OBSERVATION
                )
                existing_status = self._handle_key_lookup(
                    conn,
                    table_name="underlying_observations",
                    key_col="record_key",
                    record_type=HistoricalRecordType.UNDERLYING_OBSERVATION,
                    record_key=key,
                    incoming_sha=sha,
                    incoming_payload=payload,
                    source=item.provenance.source,
                    conflict_policy=conflict_policy,
                    conflicts_out=conflicts,
                )
                if existing_status == DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED:
                    dup_count += 1
                    statuses.append(existing_status)
                    continue
                if existing_status == DuplicateResolutionStatus.CONFLICT_DETECTED:
                    conf_count += 1
                    statuses.append(existing_status)
                    continue

                obs_us = _dt_to_epoch_us(item.observation_timestamp_utc)
                q_us = _dt_to_epoch_us(item.quote_timestamp_utc)
                other_src = conn.execute(
                    """
                    SELECT 1 FROM underlying_observations
                    WHERE underlying_id = ? AND obs_ts_us = ? AND quote_ts_us = ? AND source != ?
                    LIMIT 1
                    """,
                    (item.underlying_id, obs_us, q_us, item.provenance.source),
                ).fetchone()

                conn.execute(
                    """
                    INSERT INTO underlying_observations (
                        record_key, underlying_id, obs_ts_us, quote_ts_us,
                        avail_ts_us, source, data_origin, content_sha256,
                        schema_version, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        item.underlying_id,
                        obs_us,
                        q_us,
                        _dt_to_epoch_us(item.available_at_utc),
                        item.provenance.source,
                        item.provenance.data_origin.value,
                        sha,
                        HISTORICAL_RECORD_SCHEMA_VERSION,
                        canonical_json_dumps(payload),
                    ),
                )
                if other_src is not None:
                    distinct_src += 1
                    statuses.append(DuplicateResolutionStatus.DISTINCT_SOURCE_ACCEPTED)
                else:
                    inserted += 1
                    statuses.append(DuplicateResolutionStatus.INSERTED)

        return StorageWriteResult(
            record_type=HistoricalRecordType.UNDERLYING_OBSERVATION,
            submitted_count=len(seq),
            inserted_count=inserted,
            exact_duplicate_count=dup_count,
            conflict_count=conf_count,
            distinct_source_count=distinct_src,
            per_item_statuses=tuple(statuses),
            conflicts=tuple(conflicts),
        )

    def save_option_chain_snapshot(
        self,
        snapshot: HistoricalOptionChainSnapshot,
        *,
        quote_grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        if not isinstance(snapshot, HistoricalOptionChainSnapshot):
            raise HistoricalValidationError("snapshot must be HistoricalOptionChainSnapshot.")
        if quote_grades is not None and len(quote_grades) != len(snapshot.quotes):
            raise HistoricalValidationError(
                "quote_grades length must match snapshot.quotes length."
            )
        key = chain_snapshot_key(snapshot)
        payload = serialize_canonical_payload(snapshot)
        sha = compute_canonical_content_sha256(
            snapshot, record_type=HistoricalRecordType.OPTION_CHAIN_SNAPSHOT
        )
        statuses: list[DuplicateResolutionStatus] = []
        conflicts: list[ConflictRecord] = []
        inserted = dup_count = conf_count = 0

        with self._transaction() as conn:
            existing_status = self._handle_key_lookup(
                conn,
                table_name="option_chain_snapshots",
                key_col="snapshot_key",
                record_type=HistoricalRecordType.OPTION_CHAIN_SNAPSHOT,
                record_key=key,
                incoming_sha=sha,
                incoming_payload=payload,
                source=snapshot.source,
                conflict_policy=conflict_policy,
                conflicts_out=conflicts,
            )
            if existing_status == DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED:
                dup_count = 1
                statuses.append(existing_status)
            elif existing_status == DuplicateResolutionStatus.CONFLICT_DETECTED:
                conf_count = 1
                statuses.append(existing_status)
            else:
                conn.execute(
                    """
                    INSERT INTO option_chain_snapshots (
                        snapshot_key, snapshot_id, underlying_id, obs_ts_us,
                        avail_ts_us, source, content_sha256, schema_version, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        snapshot.snapshot_id,
                        snapshot.underlying.underlying_id,
                        _dt_to_epoch_us(snapshot.observation_timestamp_utc),
                        _dt_to_epoch_us(snapshot.available_at_utc),
                        snapshot.source,
                        sha,
                        HISTORICAL_RECORD_SCHEMA_VERSION,
                        canonical_json_dumps(payload),
                    ),
                )
                inserted = 1
                statuses.append(DuplicateResolutionStatus.INSERTED)

        return StorageWriteResult(
            record_type=HistoricalRecordType.OPTION_CHAIN_SNAPSHOT,
            submitted_count=1,
            inserted_count=inserted,
            exact_duplicate_count=dup_count,
            conflict_count=conf_count,
            distinct_source_count=0,
            per_item_statuses=tuple(statuses),
            conflicts=tuple(conflicts),
        )

    def _build_quote_where(
        self, f: HistoricalQueryFilter, alias: str = "q"
    ) -> tuple[str, list[Any], bool]:
        clauses: list[str] = []
        params: list[Any] = []
        needs_contract_join = False

        if f.canonical_instrument_id is not None:
            clauses.append(f"{alias}.canonical_instrument_id = ?")
            params.append(f.canonical_instrument_id)
        if f.start_utc is not None:
            clauses.append(f"{alias}.obs_ts_us >= ?")
            params.append(_dt_to_epoch_us(f.start_utc))
        if f.end_utc is not None:
            clauses.append(f"{alias}.obs_ts_us <= ?")
            params.append(_dt_to_epoch_us(f.end_utc))
        if f.clock_utc is not None:
            clauses.append(f"{alias}.avail_ts_us <= ?")
            params.append(_dt_to_epoch_us(f.clock_utc))
        if f.sources is not None:
            placeholders = ",".join("?" for _ in f.sources)
            clauses.append(f"{alias}.source IN ({placeholders})")
            params.extend(f.sources)
        if f.data_origins is not None:
            placeholders = ",".join("?" for _ in f.data_origins)
            clauses.append(f"{alias}.data_origin IN ({placeholders})")
            params.extend(o.value for o in f.data_origins)
        effective_grades = f.grades
        if effective_grades is None and f.min_grade is not None:
            effective_grades = matching_grades_for_minimum(f.min_grade)
        if effective_grades is not None:
            placeholders = ",".join("?" for _ in effective_grades)
            clauses.append(f"{alias}.quality_grade IN ({placeholders})")
            params.extend(g.value for g in effective_grades)
        if f.underlying_id is not None:
            needs_contract_join = True
            clauses.append("c.underlying_instrument_id = ?")
            params.append(f.underlying_id)
        if f.expiration_date is not None:
            needs_contract_join = True
            clauses.append("c.expiration_date = ?")
            params.append(f.expiration_date.isoformat())

        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        return where_sql, params, needs_contract_join

    def query_instrument_versions(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalInstrumentVersion, ...]:
        f = query or HistoricalQueryFilter()
        clauses: list[str] = []
        params: list[Any] = []
        if f.canonical_instrument_id is not None:
            clauses.append("canonical_instrument_id = ?")
            params.append(f.canonical_instrument_id)
        if f.underlying_id is not None:
            clauses.append("underlying_id = ?")
            params.append(f.underlying_id)
        if f.clock_utc is not None:
            clock_us = _dt_to_epoch_us(f.clock_utc)
            clauses.append("eff_from_us <= ? AND (eff_to_us IS NULL OR eff_to_us > ?)")
            params.extend([clock_us, clock_us])
            clauses.append("avail_ts_us <= ?")
            params.append(clock_us)
        if f.sources is not None:
            placeholders = ",".join("?" for _ in f.sources)
            clauses.append(f"source_provider IN ({placeholders})")
            params.extend(f.sources)
        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT payload_json FROM instrument_versions{where_sql} "
            "ORDER BY eff_from_us ASC, canonical_instrument_id ASC LIMIT ? OFFSET ?"
        )
        params.extend([f.limit, f.offset])
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return tuple(
            HistoricalInstrumentVersion.model_validate(
                _safe_json_loads(str(r["payload_json"]), "instrument_versions")
            )
            for r in rows
        )

    def query_option_contracts(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionContract, ...]:
        f = query or HistoricalQueryFilter()
        clauses: list[str] = []
        params: list[Any] = []
        if f.canonical_instrument_id is not None:
            clauses.append("canonical_contract_id = ?")
            params.append(f.canonical_instrument_id)
        if f.underlying_id is not None:
            clauses.append("underlying_instrument_id = ?")
            params.append(f.underlying_id)
        if f.expiration_date is not None:
            clauses.append("expiration_date = ?")
            params.append(f.expiration_date.isoformat())
        if f.clock_utc is not None:
            clock_us = _dt_to_epoch_us(f.clock_utc)
            clauses.append("eff_from_us <= ? AND (eff_to_us IS NULL OR eff_to_us > ?)")
            params.extend([clock_us, clock_us])
            clauses.append("avail_ts_us <= ?")
            params.append(clock_us)
            clauses.append("(listed_at_us IS NULL OR listed_at_us <= ?)")
            params.append(clock_us)
        if f.sources is not None:
            placeholders = ",".join("?" for _ in f.sources)
            clauses.append(f"source_provider IN ({placeholders})")
            params.extend(f.sources)
        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT payload_json FROM option_contracts{where_sql} "
            "ORDER BY expiration_date ASC, canonical_contract_id ASC LIMIT ? OFFSET ?"
        )
        params.extend([f.limit, f.offset])
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return tuple(
            HistoricalOptionContract.model_validate(
                _safe_json_loads(str(r["payload_json"]), "option_contracts")
            )
            for r in rows
        )

    def query_option_quote_envelopes(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[StoredRecordEnvelope, ...]:
        f = query or HistoricalQueryFilter()
        where_sql, params, needs_join = self._build_quote_where(f, "q")
        join_sql = (
            " LEFT JOIN option_contracts c ON q.canonical_instrument_id = c.canonical_contract_id"
            if needs_join
            else ""
        )
        sql = (
            f"SELECT q.record_key, q.content_sha256, q.source, q.data_origin, "
            f"q.quality_grade, q.schema_version, q.payload_json "
            f"FROM option_quotes q{join_sql}{where_sql} "
            "ORDER BY q.obs_ts_us ASC, q.quote_ts_us ASC, "
            "q.canonical_instrument_id ASC, q.source ASC LIMIT ? OFFSET ?"
        )
        params.extend([f.limit, f.offset])
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[StoredRecordEnvelope] = []
        for r in rows:
            payload = _safe_json_loads(str(r["payload_json"]), f"option_quotes:{r['record_key']}")
            out.append(
                StoredRecordEnvelope(
                    schema_version=str(r["schema_version"]),
                    record_type=HistoricalRecordType.OPTION_QUOTE,
                    record_key=str(r["record_key"]),
                    content_sha256=str(r["content_sha256"]),
                    source=str(r["source"]),
                    data_origin=DataOrigin(str(r["data_origin"])),
                    quality_grade=HistoricalDataGrade(str(r["quality_grade"])),
                    observation_timestamp_utc=payload["observation_timestamp_utc"],
                    available_at_utc=payload["available_at_utc"],
                    payload=payload,
                )
            )
        return tuple(out)

    def query_option_quotes(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionQuote, ...]:
        envelopes = self.query_option_quote_envelopes(query)
        return tuple(HistoricalOptionQuote.model_validate(env.payload) for env in envelopes)

    def query_price_bars(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalPriceBar, ...]:
        f = query or HistoricalQueryFilter()
        clauses: list[str] = []
        params: list[Any] = []
        if f.canonical_instrument_id is not None:
            clauses.append("canonical_instrument_id = ?")
            params.append(f.canonical_instrument_id)
        if f.interval is not None:
            clauses.append("interval = ?")
            params.append(f.interval.value)
        if f.start_utc is not None:
            clauses.append("obs_ts_us >= ?")
            params.append(_dt_to_epoch_us(f.start_utc))
        if f.end_utc is not None:
            clauses.append("obs_ts_us <= ?")
            params.append(_dt_to_epoch_us(f.end_utc))
        if f.clock_utc is not None:
            clauses.append("avail_ts_us <= ?")
            params.append(_dt_to_epoch_us(f.clock_utc))
        if f.sources is not None:
            placeholders = ",".join("?" for _ in f.sources)
            clauses.append(f"source IN ({placeholders})")
            params.extend(f.sources)
        if f.data_origins is not None:
            placeholders = ",".join("?" for _ in f.data_origins)
            clauses.append(f"data_origin IN ({placeholders})")
            params.extend(o.value for o in f.data_origins)
        effective_grades = f.grades
        if effective_grades is None and f.min_grade is not None:
            effective_grades = matching_grades_for_minimum(f.min_grade)
        if effective_grades is not None:
            placeholders = ",".join("?" for _ in effective_grades)
            clauses.append(f"quality_grade IN ({placeholders})")
            params.extend(g.value for g in effective_grades)

        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT payload_json FROM price_bars{where_sql} "
            "ORDER BY obs_ts_us ASC, canonical_instrument_id ASC, source ASC LIMIT ? OFFSET ?"
        )
        params.extend([f.limit, f.offset])
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return tuple(
            HistoricalPriceBar.model_validate(
                _safe_json_loads(str(r["payload_json"]), "price_bars")
            )
            for r in rows
        )

    def query_underlying_observations(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalUnderlyingObservation, ...]:
        f = query or HistoricalQueryFilter()
        clauses: list[str] = []
        params: list[Any] = []
        if f.underlying_id is not None:
            clauses.append("underlying_id = ?")
            params.append(f.underlying_id)
        if f.start_utc is not None:
            clauses.append("obs_ts_us >= ?")
            params.append(_dt_to_epoch_us(f.start_utc))
        if f.end_utc is not None:
            clauses.append("obs_ts_us <= ?")
            params.append(_dt_to_epoch_us(f.end_utc))
        if f.clock_utc is not None:
            clauses.append("avail_ts_us <= ?")
            params.append(_dt_to_epoch_us(f.clock_utc))
        if f.sources is not None:
            placeholders = ",".join("?" for _ in f.sources)
            clauses.append(f"source IN ({placeholders})")
            params.extend(f.sources)
        if f.data_origins is not None:
            placeholders = ",".join("?" for _ in f.data_origins)
            clauses.append(f"data_origin IN ({placeholders})")
            params.extend(o.value for o in f.data_origins)
        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT payload_json FROM underlying_observations{where_sql} "
            "ORDER BY obs_ts_us ASC, quote_ts_us ASC, underlying_id ASC, "
            "source ASC LIMIT ? OFFSET ?"
        )
        params.extend([f.limit, f.offset])
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return tuple(
            HistoricalUnderlyingObservation.model_validate(
                _safe_json_loads(str(r["payload_json"]), "underlying_observations")
            )
            for r in rows
        )

    def get_option_chain_snapshot(
        self,
        snapshot_id: str,
        *,
        clock_utc: datetime | None = None,
    ) -> HistoricalOptionChainSnapshot | None:
        clauses = ["snapshot_id = ?"]
        params: list[Any] = [snapshot_id]
        if clock_utc is not None:
            cutoff = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
            clauses.append("avail_ts_us <= ?")
            params.append(_dt_to_epoch_us(cutoff))
        sql = (
            "SELECT payload_json FROM option_chain_snapshots WHERE "
            + " AND ".join(clauses)
            + " LIMIT 1"
        )
        with self._connection() as conn:
            row = conn.execute(sql, params).fetchone()
        if row is None:
            return None
        return HistoricalOptionChainSnapshot.model_validate(
            _safe_json_loads(str(row["payload_json"]), f"snapshot:{snapshot_id}")
        )

    def query_option_chain_snapshots(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionChainSnapshot, ...]:
        f = query or HistoricalQueryFilter()
        clauses: list[str] = []
        params: list[Any] = []
        if f.underlying_id is not None:
            clauses.append("underlying_id = ?")
            params.append(f.underlying_id)
        if f.start_utc is not None:
            clauses.append("obs_ts_us >= ?")
            params.append(_dt_to_epoch_us(f.start_utc))
        if f.end_utc is not None:
            clauses.append("obs_ts_us <= ?")
            params.append(_dt_to_epoch_us(f.end_utc))
        if f.clock_utc is not None:
            clauses.append("avail_ts_us <= ?")
            params.append(_dt_to_epoch_us(f.clock_utc))
        if f.sources is not None:
            placeholders = ",".join("?" for _ in f.sources)
            clauses.append(f"source IN ({placeholders})")
            params.extend(f.sources)
        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT payload_json FROM option_chain_snapshots{where_sql} "
            "ORDER BY obs_ts_us ASC, snapshot_id ASC, source ASC LIMIT ? OFFSET ?"
        )
        params.extend([f.limit, f.offset])
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return tuple(
            HistoricalOptionChainSnapshot.model_validate(
                _safe_json_loads(str(r["payload_json"]), "option_chain_snapshots")
            )
            for r in rows
        )

    def save_dataset_snapshot_record(
        self,
        snapshot_id: str,
        content_sha256: str,
        created_at_utc: datetime,
        payload: Mapping[str, Any],
    ) -> None:
        """Persist immutable dataset snapshot record idempotently (no silent overwrite)."""
        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT content_sha256 FROM dataset_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if existing is not None:
                if str(existing["content_sha256"]) == content_sha256:
                    return
                raise HistoricalConflictError(
                    f"Dataset snapshot '{snapshot_id}' already exists with different hash."
                )
            conn.execute(
                """
                INSERT INTO dataset_snapshots (
                    snapshot_id, content_sha256, schema_version, created_at_utc, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    content_sha256,
                    self.schema_version,
                    created_at_utc.isoformat(),
                    canonical_json_dumps(payload),
                ),
            )

    def get_dataset_snapshot_payload(self, snapshot_id: str) -> dict[str, Any] | None:
        """Retrieve serialized dataset snapshot payload by ID or return None."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM dataset_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
        if row is None:
            return None
        return _safe_json_loads(str(row["payload_json"]), f"dataset_snapshots:{snapshot_id}")

    def list_conflicts(self, *, limit: int = 1_000) -> tuple[ConflictRecord, ...]:
        lim = validate_strict_int(limit, "limit", minimum=1, maximum=MAX_QUERY_LIMIT)
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM historical_conflicts "
                "ORDER BY detected_at_utc ASC, conflict_id ASC LIMIT ?",
                (lim,),
            ).fetchall()
        return tuple(
            ConflictRecord.model_validate(
                _safe_json_loads(str(r["payload_json"]), "historical_conflicts")
            )
            for r in rows
        )

    def get_statistics(self) -> StorageStatistics:
        with self._connection() as conn:
            iv_c = int(conn.execute("SELECT COUNT(*) FROM instrument_versions").fetchone()[0])
            oc_c = int(conn.execute("SELECT COUNT(*) FROM option_contracts").fetchone()[0])
            oq_c = int(conn.execute("SELECT COUNT(*) FROM option_quotes").fetchone()[0])
            pb_c = int(conn.execute("SELECT COUNT(*) FROM price_bars").fetchone()[0])
            uo_c = int(conn.execute("SELECT COUNT(*) FROM underlying_observations").fetchone()[0])
            cs_c = int(conn.execute("SELECT COUNT(*) FROM option_chain_snapshots").fetchone()[0])
            cf_c = int(conn.execute("SELECT COUNT(*) FROM historical_conflicts").fetchone()[0])
            src_rows = conn.execute(
                """
                SELECT DISTINCT source FROM (
                    SELECT source_provider AS source FROM instrument_versions
                    UNION SELECT source FROM option_quotes
                    UNION SELECT source FROM price_bars
                    UNION SELECT source FROM underlying_observations
                    UNION SELECT source FROM option_chain_snapshots
                ) ORDER BY source ASC
                """
            ).fetchall()
        return StorageStatistics(
            backend_kind=StorageBackendKind.SQLITE,
            schema_version=self.schema_version,
            instrument_version_count=iv_c,
            option_contract_count=oc_c,
            option_quote_count=oq_c,
            price_bar_count=pb_c,
            underlying_observation_count=uo_c,
            chain_snapshot_count=cs_c,
            conflict_count=cf_c,
            corrupt_record_count=0,
            sources=tuple(str(r[0]) for r in src_rows),
        )

    def verify_integrity(self) -> IntegrityCheckReport:
        corrupt: list[CorruptRecordEntry] = []
        messages: list[str] = []
        total = 0
        with self._connection() as conn:
            pragma_rows = conn.execute("PRAGMA integrity_check").fetchall()
            pragma_ok = len(pragma_rows) == 1 and str(pragma_rows[0][0]).lower() == "ok"
            if not pragma_ok:
                messages.append(f"SQLite PRAGMA integrity_check failed: {pragma_rows}")

            ver = self.current_schema_version_number()
            if ver != SQLITE_SCHEMA_VERSION:
                messages.append(
                    f"Schema version mismatch: expected {SQLITE_SCHEMA_VERSION}, got {ver}."
                )

            table_specs = (
                (
                    "instrument_versions",
                    "canonical_instrument_id",
                    HistoricalRecordType.INSTRUMENT_VERSION,
                ),
                (
                    "option_contracts",
                    "canonical_contract_id",
                    HistoricalRecordType.OPTION_CONTRACT,
                ),
                ("option_quotes", "record_key", HistoricalRecordType.OPTION_QUOTE),
                ("price_bars", "record_key", HistoricalRecordType.PRICE_BAR),
                (
                    "underlying_observations",
                    "record_key",
                    HistoricalRecordType.UNDERLYING_OBSERVATION,
                ),
                (
                    "option_chain_snapshots",
                    "snapshot_key",
                    HistoricalRecordType.OPTION_CHAIN_SNAPSHOT,
                ),
            )
            for table, kcol, rtype in table_specs:
                rows = conn.execute(
                    f"SELECT {kcol}, content_sha256, payload_json FROM {table}"
                ).fetchall()
                for r in rows:
                    total += 1
                    rec_key = str(r[0])
                    stored_sha = str(r[1])
                    try:
                        payload = _safe_json_loads(str(r[2]), f"{table}:{rec_key}")
                        computed = compute_canonical_content_sha256(payload, record_type=rtype)
                        if computed != stored_sha:
                            corrupt.append(
                                CorruptRecordEntry(
                                    location=f"{table}:{rec_key}",
                                    reason=(
                                        f"SHA-256 mismatch: stored={stored_sha[:12]} vs "
                                        f"computed={computed[:12]}"
                                    ),
                                )
                            )
                    except HistoricalIntegrityError as exc:
                        corrupt.append(
                            CorruptRecordEntry(location=f"{table}:{rec_key}", reason=str(exc))
                        )

        healthy = len(corrupt) == 0 and len(messages) == 0
        return IntegrityCheckReport(
            backend_kind=StorageBackendKind.SQLITE,
            is_healthy=healthy,
            schema_version=self.schema_version,
            checked_records=total,
            corrupt_entries=tuple(corrupt),
            messages=tuple(messages),
        )

"""Streaming, append-safe JSONL & gzip-JSONL storage implementing HistoricalRepository."""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import uuid
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from market_data.historical._common import (
    MAX_BATCH_OBSERVATIONS,
    MAX_FILE_BYTES,
    MAX_JSONL_LINE_BYTES,
    MAX_QUERY_LIMIT,
    validate_bounded_utc_timestamp,
    validate_safe_file_path,
    validate_sequence_input,
    validate_strict_int,
)
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    ConflictPolicy,
    DuplicateResolutionStatus,
    HistoricalDataGrade,
    HistoricalRecordType,
    StorageBackendKind,
)
from market_data.historical.exceptions import (
    HistoricalConflictError,
    HistoricalIntegrityError,
    HistoricalResourceLimitError,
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
    "JSONL_SCHEMA_VERSION",
    "JsonlHistoricalStore",
]

JSONL_SCHEMA_VERSION: str = HISTORICAL_RECORD_SCHEMA_VERSION
_STREAM_SCAN_LIMIT: int = 250_000


class JsonlHistoricalStore:
    """Append-safe streaming JSONL / `.jsonl.gz` store with corrupt-line diagnostics."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        compress: bool = False,
        fail_on_corrupt_read: bool = False,
    ) -> None:
        root = validate_safe_file_path(store_dir)
        root.mkdir(parents=True, exist_ok=True)
        self._store_dir = root
        self._compress = compress
        self._fail_on_corrupt_read = fail_on_corrupt_read

    @property
    def backend_kind(self) -> StorageBackendKind:
        return StorageBackendKind.JSONL

    @property
    def schema_version(self) -> str:
        return JSONL_SCHEMA_VERSION

    @property
    def store_dir(self) -> Path:
        return self._store_dir

    def _file_for(self, stem: str) -> Path:
        suffix = ".jsonl.gz" if self._compress else ".jsonl"
        return self._store_dir / f"{stem}{suffix}"

    def _conflicts_file(self) -> Path:
        return self._file_for("historical_conflicts")

    def _snapshots_file(self) -> Path:
        return self._file_for("dataset_snapshots")

    def _records_file(self) -> Path:
        return self._file_for("historical_records")

    def _open_read_lines(self, path: Path) -> Iterator[tuple[int, str]]:
        if not path.exists():
            return
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise HistoricalResourceLimitError(
                f"JSONL store file '{path.name}' ({size} bytes) exceeds "
                f"MAX_FILE_BYTES ({MAX_FILE_BYTES})."
            )
        opener = gzip.open if self._compress else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                if line_no > _STREAM_SCAN_LIMIT:
                    raise HistoricalResourceLimitError(
                        f"JSONL stream '{path.name}' exceeds scan cap ({_STREAM_SCAN_LIMIT})."
                    )
                if len(raw_line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
                    raise HistoricalResourceLimitError(
                        f"JSONL line {line_no} in '{path.name}' exceeds MAX_JSONL_LINE_BYTES."
                    )
                stripped = raw_line.strip()
                if stripped:
                    yield line_no, stripped

    def _stream_envelopes(
        self,
        *,
        corrupt_out: list[CorruptRecordEntry] | None = None,
    ) -> Iterator[StoredRecordEnvelope]:
        path = self._records_file()
        for line_no, raw in self._open_read_lines(path):
            try:
                parsed = json.loads(raw)
                env = StoredRecordEnvelope.model_validate(parsed)
                if env.schema_version != JSONL_SCHEMA_VERSION:
                    raise HistoricalIntegrityError(
                        f"Unsupported JSONL schema_version '{env.schema_version}' "
                        f"at line {line_no}."
                    )
                computed = compute_canonical_content_sha256(
                    env.payload, record_type=env.record_type
                )
                if computed != env.content_sha256:
                    raise HistoricalIntegrityError(
                        f"Content SHA-256 mismatch at line {line_no} ({env.record_key})."
                    )
                yield env
            except (
                json.JSONDecodeError,
                ValidationError,
                HistoricalValidationError,
                HistoricalIntegrityError,
            ) as exc:
                entry = CorruptRecordEntry(
                    location=path.name,
                    line_number=line_no,
                    reason=str(exc).splitlines()[0][:240],
                    raw_preview=raw[:120],
                )
                if corrupt_out is not None:
                    corrupt_out.append(entry)
                if self._fail_on_corrupt_read:
                    raise HistoricalIntegrityError(
                        f"Corrupt JSONL record at {path.name}:{line_no}: {entry.reason}"
                    ) from exc

    def _atomic_append_lines(self, path: Path, new_lines: Sequence[str]) -> None:
        if not new_lines:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        existing_lines: list[str] = []
        if path.exists():
            opener = gzip.open if self._compress else open
            with opener(path, "rt", encoding="utf-8") as src:
                for line in src:
                    existing_lines.append(line)

        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=f".{path.name}.tmp.",
            suffix=".gz" if self._compress else ".tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            opener_w = gzip.open if self._compress else open
            with opener_w(tmp_path, "wt", encoding="utf-8") as dst:
                dst.writelines(existing_lines)
                for line in new_lines:
                    dst.write(line)
                    if not line.endswith("\n"):
                        dst.write("\n")
                dst.flush()
            tmp_path.replace(path)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise HistoricalStorageError(
                f"Atomic JSONL write failed for {path.name}: {exc}"
            ) from exc

    def _load_key_index(
        self, target_type: HistoricalRecordType
    ) -> tuple[dict[str, StoredRecordEnvelope], set[tuple[str, ...]]]:
        by_key: dict[str, StoredRecordEnvelope] = {}
        multi_source_coords: set[tuple[str, ...]] = set()
        for env in self._stream_envelopes():
            if env.record_type != target_type:
                continue
            by_key[env.record_key] = env
            if target_type == HistoricalRecordType.OPTION_QUOTE:
                multi_source_coords.add(
                    (
                        str(env.payload["canonical_instrument_id"]),
                        str(env.payload["observation_timestamp_utc"]),
                        str(env.payload["quote_timestamp_utc"]),
                        env.source,
                    )
                )
            elif target_type == HistoricalRecordType.PRICE_BAR:
                multi_source_coords.add(
                    (
                        str(env.payload["canonical_instrument_id"]),
                        str(env.payload["interval"]),
                        str(env.payload["observation_timestamp_utc"]),
                        env.source,
                    )
                )
            elif target_type == HistoricalRecordType.UNDERLYING_OBSERVATION:
                multi_source_coords.add(
                    (
                        str(env.payload["underlying_id"]),
                        str(env.payload["observation_timestamp_utc"]),
                        str(env.payload["quote_timestamp_utc"]),
                        env.source,
                    )
                )
        return by_key, multi_source_coords

    def _write_batch(
        self,
        *,
        record_type: HistoricalRecordType,
        items: Sequence[
            tuple[
                BaseModel,
                str,
                str,
                HistoricalDataGrade,
                datetime | None,
                datetime,
                tuple[str, ...] | None,
            ]
        ],
        conflict_policy: ConflictPolicy,
    ) -> StorageWriteResult:
        existing_map, existing_coords = self._load_key_index(record_type)
        new_lines: list[str] = []
        conflict_lines: list[str] = []
        conflicts: list[ConflictRecord] = []
        statuses: list[DuplicateResolutionStatus] = []
        inserted = dup_count = conf_count = distinct_src = 0

        for model, rec_key, source, grade, obs_ts, avail_ts, coord in items:
            payload = serialize_canonical_payload(model)
            sha = compute_canonical_content_sha256(model, record_type=record_type)
            origin = getattr(getattr(model, "provenance", None), "data_origin", None)
            if origin is None:
                from market_data.historical.enums import DataOrigin

                origin = DataOrigin.OBSERVED

            prev = existing_map.get(rec_key)
            if prev is not None:
                if prev.content_sha256 == sha:
                    dup_count += 1
                    statuses.append(DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED)
                    continue
                if conflict_policy == ConflictPolicy.FAIL_ON_CONFLICT:
                    raise HistoricalConflictError(
                        f"Conflicting JSONL record for {record_type.value} key '{rec_key}'."
                    )
                cnf = ConflictRecord(
                    conflict_id=f"cnf_{uuid.uuid4().hex[:16]}",
                    record_type=record_type,
                    record_key=rec_key,
                    existing_sha256=prev.content_sha256,
                    incoming_sha256=sha,
                    source=source,
                    detected_at_utc=datetime.now(UTC),
                    existing_payload=dict(prev.payload),
                    incoming_payload=dict(payload),
                    reason=f"Conflicting JSONL content for '{rec_key}'.",
                )
                conflicts.append(cnf)
                conflict_lines.append(canonical_json_dumps(cnf.model_dump(mode="json")))
                conf_count += 1
                statuses.append(DuplicateResolutionStatus.CONFLICT_DETECTED)
                continue

            has_other_source = False
            if coord is not None:
                prefix = coord[:-1]
                cur_src = coord[-1]
                has_other_source = any(
                    ec[:-1] == prefix and ec[-1] != cur_src for ec in existing_coords
                )
                existing_coords.add(coord)

            env = StoredRecordEnvelope(
                schema_version=JSONL_SCHEMA_VERSION,
                record_type=record_type,
                record_key=rec_key,
                content_sha256=sha,
                source=source,
                data_origin=origin,
                quality_grade=grade,
                observation_timestamp_utc=obs_ts,
                available_at_utc=avail_ts,
                payload=payload,
            )
            existing_map[rec_key] = env
            new_lines.append(canonical_json_dumps(env.model_dump(mode="json")))
            if has_other_source:
                distinct_src += 1
                statuses.append(DuplicateResolutionStatus.DISTINCT_SOURCE_ACCEPTED)
            else:
                inserted += 1
                statuses.append(DuplicateResolutionStatus.INSERTED)

        # Persist atomically after validating full batch against conflicts
        if conflict_lines:
            self._atomic_append_lines(self._conflicts_file(), conflict_lines)
        if new_lines:
            self._atomic_append_lines(self._records_file(), new_lines)

        return StorageWriteResult(
            record_type=record_type,
            submitted_count=len(items),
            inserted_count=inserted,
            exact_duplicate_count=dup_count,
            conflict_count=conf_count,
            distinct_source_count=distinct_src,
            per_item_statuses=tuple(statuses),
            conflicts=tuple(conflicts),
        )

    def save_instrument_versions(
        self,
        versions: Sequence[HistoricalInstrumentVersion],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        seq = validate_sequence_input(versions, "versions", max_items=MAX_BATCH_OBSERVATIONS)
        prepared = []
        for idx, item in enumerate(seq):
            if not isinstance(item, HistoricalInstrumentVersion):
                raise HistoricalValidationError(f"versions[{idx}] invalid type.")
            prepared.append(
                (
                    item,
                    instrument_version_key(item),
                    item.source_provider,
                    HistoricalDataGrade.SILVER,
                    item.effective_from_utc,
                    item.effective_available_at_utc,
                    None,
                )
            )
        return self._write_batch(
            record_type=HistoricalRecordType.INSTRUMENT_VERSION,
            items=prepared,
            conflict_policy=conflict_policy,
        )

    def save_option_contracts(
        self,
        contracts: Sequence[HistoricalOptionContract],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        seq = validate_sequence_input(contracts, "contracts", max_items=MAX_BATCH_OBSERVATIONS)
        prepared = []
        for idx, item in enumerate(seq):
            if not isinstance(item, HistoricalOptionContract):
                raise HistoricalValidationError(f"contracts[{idx}] invalid type.")
            prepared.append(
                (
                    item,
                    option_contract_key(item),
                    item.instrument.source_provider,
                    HistoricalDataGrade.SILVER,
                    item.instrument.effective_from_utc,
                    item.effective_available_at_utc,
                    None,
                )
            )
        return self._write_batch(
            record_type=HistoricalRecordType.OPTION_CONTRACT,
            items=prepared,
            conflict_policy=conflict_policy,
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
        default_policy = QualityPolicyConfig()
        prepared = []
        for idx, item in enumerate(seq):
            if not isinstance(item, HistoricalOptionQuote):
                raise HistoricalValidationError(f"quotes[{idx}] invalid type.")
            grade = (
                grades[idx]
                if grades is not None
                else assess_option_quote_quality(item, policy=default_policy).grade
            )
            prepared.append(
                (
                    item,
                    option_quote_key(item),
                    item.provenance.source,
                    grade,
                    item.observation_timestamp_utc,
                    item.available_at_utc,
                    (
                        item.canonical_instrument_id,
                        item.observation_timestamp_utc.isoformat(),
                        item.quote_timestamp_utc.isoformat(),
                        item.provenance.source,
                    ),
                )
            )
        return self._write_batch(
            record_type=HistoricalRecordType.OPTION_QUOTE,
            items=prepared,
            conflict_policy=conflict_policy,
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
        prepared = []
        for idx, item in enumerate(seq):
            if not isinstance(item, HistoricalPriceBar):
                raise HistoricalValidationError(f"bars[{idx}] invalid type.")
            grade = grades[idx] if grades is not None else assess_price_bar_quality(item).grade
            prepared.append(
                (
                    item,
                    price_bar_key(item),
                    item.provenance.source,
                    grade,
                    item.observation_timestamp_utc,
                    item.available_at_utc,
                    (
                        item.canonical_instrument_id,
                        item.interval.value,
                        item.observation_timestamp_utc.isoformat(),
                        item.provenance.source,
                    ),
                )
            )
        return self._write_batch(
            record_type=HistoricalRecordType.PRICE_BAR,
            items=prepared,
            conflict_policy=conflict_policy,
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
        prepared = []
        for idx, item in enumerate(seq):
            if not isinstance(item, HistoricalUnderlyingObservation):
                raise HistoricalValidationError(f"observations[{idx}] invalid type.")
            prepared.append(
                (
                    item,
                    underlying_obs_key(item),
                    item.provenance.source,
                    HistoricalDataGrade.GOLD
                    if item.provenance.data_origin.value == "OBSERVED"
                    else HistoricalDataGrade.SILVER,
                    item.observation_timestamp_utc,
                    item.available_at_utc,
                    (
                        item.underlying_id,
                        item.observation_timestamp_utc.isoformat(),
                        item.quote_timestamp_utc.isoformat(),
                        item.provenance.source,
                    ),
                )
            )
        return self._write_batch(
            record_type=HistoricalRecordType.UNDERLYING_OBSERVATION,
            items=prepared,
            conflict_policy=conflict_policy,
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
            raise HistoricalValidationError("quote_grades length mismatch.")
        return self._write_batch(
            record_type=HistoricalRecordType.OPTION_CHAIN_SNAPSHOT,
            items=(
                (
                    snapshot,
                    chain_snapshot_key(snapshot),
                    snapshot.source,
                    HistoricalDataGrade.SILVER,
                    snapshot.observation_timestamp_utc,
                    snapshot.available_at_utc,
                    None,
                ),
            ),
            conflict_policy=conflict_policy,
        )

    def _contracts_index(self) -> dict[str, HistoricalOptionContract]:
        out: dict[str, HistoricalOptionContract] = {}
        for env in self._stream_envelopes():
            if env.record_type == HistoricalRecordType.OPTION_CONTRACT:
                contract = HistoricalOptionContract.model_validate(env.payload)
                out[contract.canonical_contract_id] = contract
        return out

    def query_instrument_versions(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalInstrumentVersion, ...]:
        f = query or HistoricalQueryFilter()
        results: list[HistoricalInstrumentVersion] = []
        for env in self._stream_envelopes():
            if env.record_type != HistoricalRecordType.INSTRUMENT_VERSION:
                continue
            if f.clock_utc is not None and env.available_at_utc > f.clock_utc:
                continue
            ver = HistoricalInstrumentVersion.model_validate(env.payload)
            if f.clock_utc is not None and not ver.is_visible_at(f.clock_utc):
                continue
            if (
                f.canonical_instrument_id
                and ver.canonical_instrument_id != f.canonical_instrument_id
            ):
                continue
            if f.underlying_id and ver.underlying_id != f.underlying_id:
                continue
            if f.sources and ver.source_provider not in f.sources:
                continue
            results.append(ver)
        results.sort(key=lambda v: (v.effective_from_utc, v.canonical_instrument_id))
        return tuple(results[f.offset : f.offset + f.limit])

    def query_option_contracts(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionContract, ...]:
        f = query or HistoricalQueryFilter()
        results: list[HistoricalOptionContract] = []
        for env in self._stream_envelopes():
            if env.record_type != HistoricalRecordType.OPTION_CONTRACT:
                continue
            if f.clock_utc is not None and env.available_at_utc > f.clock_utc:
                continue
            con = HistoricalOptionContract.model_validate(env.payload)
            if f.clock_utc is not None and not con.is_visible_at(f.clock_utc):
                continue
            if f.canonical_instrument_id and con.canonical_contract_id != f.canonical_instrument_id:
                continue
            if f.underlying_id and con.underlying_instrument_id != f.underlying_id:
                continue
            if f.expiration_date and con.expiration_date != f.expiration_date:
                continue
            if f.sources and con.instrument.source_provider not in f.sources:
                continue
            results.append(con)
        results.sort(key=lambda c: (c.expiration_date, c.canonical_contract_id))
        return tuple(results[f.offset : f.offset + f.limit])

    def query_option_quote_envelopes(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[StoredRecordEnvelope, ...]:
        f = query or HistoricalQueryFilter()
        contract_map = (
            self._contracts_index()
            if (f.underlying_id is not None or f.expiration_date is not None)
            else {}
        )
        effective_grades = f.grades
        if effective_grades is None and f.min_grade is not None:
            effective_grades = matching_grades_for_minimum(f.min_grade)

        matched: list[tuple[StoredRecordEnvelope, str]] = []
        for env in self._stream_envelopes():
            if env.record_type != HistoricalRecordType.OPTION_QUOTE:
                continue
            if f.clock_utc is not None and env.available_at_utc > f.clock_utc:
                continue
            obs_ts = env.observation_timestamp_utc
            if obs_ts is not None:
                if f.start_utc is not None and obs_ts < f.start_utc:
                    continue
                if f.end_utc is not None and obs_ts > f.end_utc:
                    continue
            cid = str(env.payload["canonical_instrument_id"])
            if f.canonical_instrument_id is not None and cid != f.canonical_instrument_id:
                continue
            if f.sources is not None and env.source not in f.sources:
                continue
            if f.data_origins is not None and env.data_origin not in f.data_origins:
                continue
            if effective_grades is not None and env.quality_grade not in effective_grades:
                continue
            if f.underlying_id is not None or f.expiration_date is not None:
                con = contract_map.get(cid)
                if con is None:
                    continue
                if f.underlying_id is not None and con.underlying_instrument_id != f.underlying_id:
                    continue
                if f.expiration_date is not None and con.expiration_date != f.expiration_date:
                    continue
            matched.append((env, str(env.payload["quote_timestamp_utc"])))

        matched.sort(
            key=lambda pair: (
                pair[0].observation_timestamp_utc or datetime.min.replace(tzinfo=UTC),
                pair[1],
                str(pair[0].payload["canonical_instrument_id"]),
                pair[0].source,
            )
        )
        sliced = matched[f.offset : f.offset + f.limit]
        return tuple(pair[0] for pair in sliced)

    def query_option_quotes(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionQuote, ...]:
        envelopes = self.query_option_quote_envelopes(query)
        return tuple(HistoricalOptionQuote.model_validate(e.payload) for e in envelopes)

    def query_price_bars(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalPriceBar, ...]:
        f = query or HistoricalQueryFilter()
        effective_grades = f.grades
        if effective_grades is None and f.min_grade is not None:
            effective_grades = matching_grades_for_minimum(f.min_grade)
        bars: list[HistoricalPriceBar] = []
        for env in self._stream_envelopes():
            if env.record_type != HistoricalRecordType.PRICE_BAR:
                continue
            if f.clock_utc is not None and env.available_at_utc > f.clock_utc:
                continue
            if f.sources is not None and env.source not in f.sources:
                continue
            if f.data_origins is not None and env.data_origin not in f.data_origins:
                continue
            if effective_grades is not None and env.quality_grade not in effective_grades:
                continue
            bar = HistoricalPriceBar.model_validate(env.payload)
            if (
                f.canonical_instrument_id
                and bar.canonical_instrument_id != f.canonical_instrument_id
            ):
                continue
            if f.interval and bar.interval != f.interval:
                continue
            if f.start_utc and bar.observation_timestamp_utc < f.start_utc:
                continue
            if f.end_utc and bar.observation_timestamp_utc > f.end_utc:
                continue
            bars.append(bar)
        bars.sort(
            key=lambda b: (
                b.observation_timestamp_utc,
                b.canonical_instrument_id,
                b.provenance.source,
            )
        )
        return tuple(bars[f.offset : f.offset + f.limit])

    def query_underlying_observations(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalUnderlyingObservation, ...]:
        f = query or HistoricalQueryFilter()
        obs_list: list[HistoricalUnderlyingObservation] = []
        for env in self._stream_envelopes():
            if env.record_type != HistoricalRecordType.UNDERLYING_OBSERVATION:
                continue
            if f.clock_utc is not None and env.available_at_utc > f.clock_utc:
                continue
            if f.sources is not None and env.source not in f.sources:
                continue
            if f.data_origins is not None and env.data_origin not in f.data_origins:
                continue
            obs = HistoricalUnderlyingObservation.model_validate(env.payload)
            if f.underlying_id and obs.underlying_id != f.underlying_id:
                continue
            if f.start_utc and obs.observation_timestamp_utc < f.start_utc:
                continue
            if f.end_utc and obs.observation_timestamp_utc > f.end_utc:
                continue
            obs_list.append(obs)
        obs_list.sort(
            key=lambda u: (
                u.observation_timestamp_utc,
                u.quote_timestamp_utc,
                u.underlying_id,
                u.provenance.source,
            )
        )
        return tuple(obs_list[f.offset : f.offset + f.limit])

    def get_option_chain_snapshot(
        self,
        snapshot_id: str,
        *,
        clock_utc: datetime | None = None,
    ) -> HistoricalOptionChainSnapshot | None:
        cutoff = (
            validate_bounded_utc_timestamp(clock_utc, "clock_utc")
            if clock_utc is not None
            else None
        )
        for env in self._stream_envelopes():
            if env.record_type != HistoricalRecordType.OPTION_CHAIN_SNAPSHOT:
                continue
            if cutoff is not None and env.available_at_utc > cutoff:
                continue
            if str(env.payload.get("snapshot_id")) == snapshot_id:
                return HistoricalOptionChainSnapshot.model_validate(env.payload)
        return None

    def query_option_chain_snapshots(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionChainSnapshot, ...]:
        f = query or HistoricalQueryFilter()
        out: list[HistoricalOptionChainSnapshot] = []
        for env in self._stream_envelopes():
            if env.record_type != HistoricalRecordType.OPTION_CHAIN_SNAPSHOT:
                continue
            if f.clock_utc is not None and env.available_at_utc > f.clock_utc:
                continue
            if f.sources is not None and env.source not in f.sources:
                continue
            snap = HistoricalOptionChainSnapshot.model_validate(env.payload)
            if f.underlying_id is not None and snap.underlying.underlying_id != f.underlying_id:
                continue
            if f.start_utc is not None and snap.observation_timestamp_utc < f.start_utc:
                continue
            if f.end_utc is not None and snap.observation_timestamp_utc > f.end_utc:
                continue
            out.append(snap)
        out.sort(
            key=lambda s: (
                s.observation_timestamp_utc,
                s.snapshot_id,
                s.source,
            )
        )
        return tuple(out[f.offset : f.offset + f.limit])

    def save_dataset_snapshot_record(
        self,
        snapshot_id: str,
        content_sha256: str,
        created_at_utc: datetime,
        payload: Mapping[str, Any],
    ) -> None:
        """Persist immutable dataset snapshot manifest cleanly in dataset_snapshots."""
        for _line_no, raw in self._open_read_lines(self._snapshots_file()):
            rec = json.loads(raw)
            if rec.get("snapshot_id") == snapshot_id:
                if rec.get("content_sha256") == content_sha256:
                    return
                raise HistoricalConflictError(
                    f"Dataset snapshot '{snapshot_id}' already exists with different hash."
                )
        line = canonical_json_dumps(
            {
                "snapshot_id": snapshot_id,
                "content_sha256": content_sha256,
                "schema_version": self.schema_version,
                "created_at_utc": created_at_utc.isoformat(),
                "payload": dict(payload),
            }
        )
        self._atomic_append_lines(self._snapshots_file(), (line,))

    def get_dataset_snapshot_payload(self, snapshot_id: str) -> dict[str, Any] | None:
        """Retrieve stored dataset snapshot payload by ID or return None."""
        for _line_no, raw in self._open_read_lines(self._snapshots_file()):
            rec = json.loads(raw)
            if rec.get("snapshot_id") == snapshot_id:
                payload = rec.get("payload")
                if isinstance(payload, dict):
                    return payload
        return None

    def list_conflicts(self, *, limit: int = 1_000) -> tuple[ConflictRecord, ...]:
        lim = validate_strict_int(limit, "limit", minimum=1, maximum=MAX_QUERY_LIMIT)
        out: list[ConflictRecord] = []
        for _line_no, raw in self._open_read_lines(self._conflicts_file()):
            out.append(ConflictRecord.model_validate(json.loads(raw)))
        out.sort(key=lambda c: (c.detected_at_utc, c.conflict_id))
        return tuple(out[:lim])

    def get_statistics(self) -> StorageStatistics:
        corrupt: list[CorruptRecordEntry] = []
        counts: dict[HistoricalRecordType, int] = dict.fromkeys(HistoricalRecordType, 0)
        sources: set[str] = set()
        for env in self._stream_envelopes(corrupt_out=corrupt):
            counts[env.record_type] += 1
            sources.add(env.source)
        cnf_count = sum(1 for _ in self._open_read_lines(self._conflicts_file()))
        return StorageStatistics(
            backend_kind=StorageBackendKind.JSONL,
            schema_version=self.schema_version,
            instrument_version_count=counts[HistoricalRecordType.INSTRUMENT_VERSION],
            option_contract_count=counts[HistoricalRecordType.OPTION_CONTRACT],
            option_quote_count=counts[HistoricalRecordType.OPTION_QUOTE],
            price_bar_count=counts[HistoricalRecordType.PRICE_BAR],
            underlying_observation_count=counts[HistoricalRecordType.UNDERLYING_OBSERVATION],
            chain_snapshot_count=counts[HistoricalRecordType.OPTION_CHAIN_SNAPSHOT],
            conflict_count=cnf_count,
            corrupt_record_count=len(corrupt),
            sources=tuple(sorted(sources)),
        )

    def verify_integrity(self) -> IntegrityCheckReport:
        corrupt: list[CorruptRecordEntry] = []
        checked = 0
        for _env in self._stream_envelopes(corrupt_out=corrupt):
            checked += 1
        return IntegrityCheckReport(
            backend_kind=StorageBackendKind.JSONL,
            is_healthy=len(corrupt) == 0,
            schema_version=self.schema_version,
            checked_records=checked,
            corrupt_entries=tuple(corrupt),
            messages=(() if not corrupt else (f"Detected {len(corrupt)} corrupt JSONL line(s).",)),
        )

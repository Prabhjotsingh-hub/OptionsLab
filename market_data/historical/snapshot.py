"""Immutable deterministic historical dataset snapshots & integrity verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, field_validator

from market_data.historical._common import (
    MAX_IDENTIFIER_LENGTH,
    MAX_SNAPSHOT_RECORDS,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_text,
    validate_sequence_input,
    validate_sha256_hex,
    validate_strict_bool,
    validate_strict_int,
)
from market_data.historical.enums import (
    DataOrigin,
    HistoricalDataGrade,
    HistoricalRecordType,
)
from market_data.historical.exceptions import (
    HistoricalIntegrityError,
    HistoricalResourceLimitError,
    HistoricalValidationError,
)
from market_data.historical.quality import QualityPolicyConfig, _validate_grade
from market_data.historical.quotes import _validate_data_origin
from market_data.historical.serialization import (
    HISTORICAL_RECORD_SCHEMA_VERSION,
    compute_canonical_content_sha256,
)
from market_data.historical.storage import (
    HistoricalQueryFilter,
    HistoricalRepository,
)

__all__ = [
    "DatasetSnapshotRecordRef",
    "DatasetSnapshotVerificationResult",
    "HistoricalDatasetSnapshot",
    "create_dataset_snapshot",
    "verify_dataset_snapshot",
]


@runtime_checkable
class _SnapshotPersistCapable(Protocol):
    def save_dataset_snapshot_record(
        self,
        snapshot_id: str,
        content_sha256: str,
        created_at_utc: datetime,
        payload: Mapping[str, Any],
    ) -> None: ...


class DatasetSnapshotRecordRef(BaseModel):
    """Canonical record identity + content digest included in a reproducible snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_type: HistoricalRecordType
    record_key: str
    content_sha256: str

    @field_validator("record_key", mode="before")
    @classmethod
    def _val_key(cls, value: object) -> str:
        return validate_bounded_text(value, "record_key", max_length=MAX_IDENTIFIER_LENGTH * 2)

    @field_validator("content_sha256", mode="before")
    @classmethod
    def _val_sha(cls, value: object) -> str:
        res = validate_sha256_hex(value, "content_sha256")
        if res is None:
            raise HistoricalValidationError("content_sha256 is required.")
        return res


class HistoricalDatasetSnapshot(BaseModel):
    """Immutable deterministic historical dataset manifest independent of insert order.

    `dataset_content_sha256` covers strictly canonical sorted selection parameters,
    quality policy, schema version, and sorted record hashes—excluding volatile
    wall-clock `created_at_utc`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str
    schema_version: str = HISTORICAL_RECORD_SCHEMA_VERSION
    canonical_instrument_id: str | None = None
    underlying_id: str | None = None
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    clock_utc: datetime | None = None
    source_identifiers: tuple[str, ...] = ()
    data_origins: tuple[DataOrigin, ...] = ()
    min_grade: HistoricalDataGrade | None = None
    quality_policy_sha256: str
    record_count: int
    included_records: tuple[DatasetSnapshotRecordRef, ...]
    dataset_content_sha256: str
    created_at_utc: datetime

    @field_validator("snapshot_id", "schema_version", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("canonical_instrument_id", "underlying_id", mode="before")
    @classmethod
    def _val_opt_id(cls, value: object, info: Any) -> str | None:
        return validate_optional_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("start_utc", "end_utc", "clock_utc", "created_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("source_identifiers", mode="before")
    @classmethod
    def _val_sources(cls, value: object) -> tuple[str, ...]:
        raw = validate_sequence_input(value, "source_identifiers", max_items=64)
        return tuple(
            sorted(
                validate_bounded_text(s, "source_identifiers[]", max_length=MAX_IDENTIFIER_LENGTH)
                for s in raw
            )
        )

    @field_validator("data_origins", mode="before")
    @classmethod
    def _val_origins(cls, value: object) -> tuple[DataOrigin, ...]:
        raw = validate_sequence_input(value, "data_origins", max_items=16)
        parsed = [_validate_data_origin(item) for item in raw]
        return tuple(sorted(parsed, key=lambda o: o.value))

    @field_validator("min_grade", mode="before")
    @classmethod
    def _val_min_grade(cls, value: object) -> HistoricalDataGrade | None:
        if value is None:
            return None
        return _validate_grade(value)

    @field_validator("quality_policy_sha256", "dataset_content_sha256", mode="before")
    @classmethod
    def _val_hashes(cls, value: object, info: Any) -> str:
        res = validate_sha256_hex(value, str(info.field_name))
        if res is None:
            raise HistoricalValidationError(f"{info.field_name} is required.")
        return res

    @field_validator("record_count", mode="before")
    @classmethod
    def _val_count(cls, value: object) -> int:
        return validate_strict_int(value, "record_count", minimum=0, maximum=MAX_SNAPSHOT_RECORDS)


class DatasetSnapshotVerificationResult(BaseModel):
    """Detects post-snapshot store supplementation, deletion, or tampering cleanly."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str
    is_exact_match: bool
    expected_content_sha256: str
    observed_content_sha256: str
    added_record_keys: tuple[str, ...] = ()
    missing_record_keys: tuple[str, ...] = ()
    modified_record_keys: tuple[str, ...] = ()

    @field_validator("is_exact_match", mode="before")
    @classmethod
    def _val_match(cls, value: object) -> bool:
        return validate_strict_bool(value, "is_exact_match")


def _compute_snapshot_hash(
    *,
    schema_version: str,
    query: HistoricalQueryFilter,
    sources: Sequence[str],
    origins: Sequence[DataOrigin],
    policy_sha256: str,
    sorted_refs: Sequence[DatasetSnapshotRecordRef],
) -> str:
    manifest_core = {
        "schema_version": schema_version,
        "canonical_instrument_id": query.canonical_instrument_id,
        "underlying_id": query.underlying_id,
        "start_utc": query.start_utc,
        "end_utc": query.end_utc,
        "clock_utc": query.clock_utc,
        "sources": tuple(sorted(set(sources))),
        "data_origins": tuple(sorted({o.value for o in origins})),
        "min_grade": query.min_grade.value if query.min_grade is not None else None,
        "quality_policy_sha256": policy_sha256,
        "included_records": [
            {
                "record_type": r.record_type.value,
                "record_key": r.record_key,
                "content_sha256": r.content_sha256,
            }
            for r in sorted_refs
        ],
    }
    return compute_canonical_content_sha256(manifest_core)


def create_dataset_snapshot(
    repository: HistoricalRepository,
    *,
    query: HistoricalQueryFilter | None = None,
    quality_policy: QualityPolicyConfig | None = None,
    snapshot_id: str | None = None,
    created_at_utc: datetime | None = None,
    persist_manifest: bool = True,
) -> HistoricalDatasetSnapshot:
    """Create a deterministic insertion-order-invariant HistoricalDatasetSnapshot."""
    eff_query = query or HistoricalQueryFilter(limit=min(MAX_SNAPSHOT_RECORDS, 25_000))
    eff_policy = quality_policy or QualityPolicyConfig()
    policy_sha = compute_canonical_content_sha256(eff_policy)

    envelopes = repository.query_option_quote_envelopes(eff_query)
    if len(envelopes) > MAX_SNAPSHOT_RECORDS:
        raise HistoricalResourceLimitError(
            f"Snapshot record count ({len(envelopes)}) exceeds MAX_SNAPSHOT_RECORDS "
            f"({MAX_SNAPSHOT_RECORDS})."
        )

    refs = [
        DatasetSnapshotRecordRef(
            record_type=env.record_type,
            record_key=env.record_key,
            content_sha256=env.content_sha256,
        )
        for env in envelopes
    ]
    refs.sort(key=lambda r: (r.record_type.value, r.record_key, r.content_sha256))

    observed_sources = (
        eff_query.sources
        if eff_query.sources is not None
        else tuple(sorted({env.source for env in envelopes}))
    )
    observed_origins = (
        eff_query.data_origins
        if eff_query.data_origins is not None
        else tuple(sorted({env.data_origin for env in envelopes}, key=lambda o: o.value))
    )

    content_sha = _compute_snapshot_hash(
        schema_version=repository.schema_version,
        query=eff_query,
        sources=observed_sources,
        origins=observed_origins,
        policy_sha256=policy_sha,
        sorted_refs=refs,
    )
    resolved_id = (
        validate_bounded_text(snapshot_id, "snapshot_id", max_length=MAX_IDENTIFIER_LENGTH)
        if snapshot_id is not None
        else f"snap_{content_sha[:16]}"
    )
    created_ts = validate_bounded_utc_timestamp(
        created_at_utc or datetime.now(UTC), "created_at_utc"
    )

    snapshot = HistoricalDatasetSnapshot(
        snapshot_id=resolved_id,
        schema_version=repository.schema_version,
        canonical_instrument_id=eff_query.canonical_instrument_id,
        underlying_id=eff_query.underlying_id,
        start_utc=eff_query.start_utc,
        end_utc=eff_query.end_utc,
        clock_utc=eff_query.clock_utc,
        source_identifiers=observed_sources,
        data_origins=observed_origins,
        min_grade=eff_query.min_grade,
        quality_policy_sha256=policy_sha,
        record_count=len(refs),
        included_records=tuple(refs),
        dataset_content_sha256=content_sha,
        created_at_utc=created_ts,
    )

    if persist_manifest and isinstance(repository, _SnapshotPersistCapable):
        repository.save_dataset_snapshot_record(
            snapshot.snapshot_id,
            snapshot.dataset_content_sha256,
            snapshot.created_at_utc,
            snapshot.model_dump(mode="json"),
        )
    return snapshot


def verify_dataset_snapshot(
    snapshot: HistoricalDatasetSnapshot,
    repository: HistoricalRepository,
) -> DatasetSnapshotVerificationResult:
    """Recompute snapshot hash against current store state to detect drift or supplementation."""
    if snapshot.schema_version != repository.schema_version:
        raise HistoricalIntegrityError(
            f"Snapshot schema_version '{snapshot.schema_version}' mismatches repository "
            f"'{repository.schema_version}'."
        )
    query = HistoricalQueryFilter(
        canonical_instrument_id=snapshot.canonical_instrument_id,
        underlying_id=snapshot.underlying_id,
        start_utc=snapshot.start_utc,
        end_utc=snapshot.end_utc,
        clock_utc=snapshot.clock_utc,
        sources=snapshot.source_identifiers or None,
        data_origins=snapshot.data_origins or None,
        min_grade=snapshot.min_grade,
        limit=min(MAX_SNAPSHOT_RECORDS, 25_000),
    )
    envelopes = repository.query_option_quote_envelopes(query)
    current_refs = [
        DatasetSnapshotRecordRef(
            record_type=env.record_type,
            record_key=env.record_key,
            content_sha256=env.content_sha256,
        )
        for env in envelopes
    ]
    current_refs.sort(key=lambda r: (r.record_type.value, r.record_key, r.content_sha256))

    observed_sha = _compute_snapshot_hash(
        schema_version=snapshot.schema_version,
        query=query,
        sources=snapshot.source_identifiers,
        origins=snapshot.data_origins,
        policy_sha256=snapshot.quality_policy_sha256,
        sorted_refs=current_refs,
    )

    exp_map = {r.record_key: r.content_sha256 for r in snapshot.included_records}
    cur_map = {r.record_key: r.content_sha256 for r in current_refs}
    added = tuple(sorted(set(cur_map) - set(exp_map)))
    missing = tuple(sorted(set(exp_map) - set(cur_map)))
    modified = tuple(sorted(k for k in (set(exp_map) & set(cur_map)) if exp_map[k] != cur_map[k]))

    return DatasetSnapshotVerificationResult(
        snapshot_id=snapshot.snapshot_id,
        is_exact_match=(observed_sha == snapshot.dataset_content_sha256),
        expected_content_sha256=snapshot.dataset_content_sha256,
        observed_content_sha256=observed_sha,
        added_record_keys=added,
        missing_record_keys=missing,
        modified_record_keys=modified,
    )

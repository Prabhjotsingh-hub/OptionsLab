"""Repository protocol, typed queries, conflict models & canonical keys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import BarInterval
from core.models.market_data import _validate_bar_interval
from core.validators import validate_strict_date
from market_data.historical._common import (
    MAX_IDENTIFIER_LENGTH,
    MAX_QUERY_LIMIT,
    MAX_TEXT_LENGTH,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_text,
    validate_sequence_input,
    validate_sha256_hex,
    validate_strict_bool,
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
    HistoricalCausalityError,
    HistoricalValidationError,
)
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quality import _validate_grade
from market_data.historical.quotes import (
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
    _validate_data_origin,
)
from market_data.historical.serialization import (
    HISTORICAL_RECORD_SCHEMA_VERSION,
    StoredRecordEnvelope,
    _validate_record_type,
)

__all__ = [
    "ConflictRecord",
    "CorruptRecordEntry",
    "HistoricalQueryFilter",
    "HistoricalRepository",
    "IntegrityCheckReport",
    "StorageStatistics",
    "StorageWriteResult",
    "chain_snapshot_key",
    "grade_satisfies_minimum",
    "instrument_version_key",
    "option_contract_key",
    "option_quote_key",
    "price_bar_key",
    "underlying_obs_key",
]

_GRADE_RANK: dict[HistoricalDataGrade, int] = {
    HistoricalDataGrade.GOLD: 3,
    HistoricalDataGrade.SILVER: 2,
    HistoricalDataGrade.BRONZE: 1,
    HistoricalDataGrade.REJECTED: 0,
}


def grade_satisfies_minimum(grade: HistoricalDataGrade, minimum: HistoricalDataGrade) -> bool:
    """Return True iff `grade` meets or exceeds `minimum`."""
    return _GRADE_RANK[grade] >= _GRADE_RANK[minimum]


def matching_grades_for_minimum(minimum: HistoricalDataGrade) -> tuple[HistoricalDataGrade, ...]:
    """Return tuple of HistoricalDataGrade values with rank >= minimum rank."""
    min_rank = _GRADE_RANK[minimum]
    return tuple(g for g, r in _GRADE_RANK.items() if r >= min_rank)


def instrument_version_key(version: HistoricalInstrumentVersion) -> str:
    """Canonical persistence key for a historical instrument version."""
    return version.canonical_instrument_id


def option_contract_key(contract: HistoricalOptionContract) -> str:
    """Canonical persistence key for a historical option contract."""
    return contract.canonical_contract_id


def option_quote_key(quote: HistoricalOptionQuote) -> str:
    """Canonical identity key preserving distinct sources while flagging same-source conflicts."""
    return (
        f"{quote.canonical_instrument_id}|"
        f"{quote.observation_timestamp_utc.isoformat()}|"
        f"{quote.quote_timestamp_utc.isoformat()}|"
        f"{quote.provenance.source}"
    )


def price_bar_key(bar: HistoricalPriceBar) -> str:
    """Canonical identity key for a historical OHLCV bar preserving source & adjustment state."""
    adj_tag = "ADJ" if bar.provenance.is_adjusted else "RAW"
    return (
        f"{bar.canonical_instrument_id}|"
        f"{bar.interval.value}|"
        f"{bar.observation_timestamp_utc.isoformat()}|"
        f"{bar.provenance.source}|"
        f"{adj_tag}"
    )


def underlying_obs_key(obs: HistoricalUnderlyingObservation) -> str:
    """Canonical identity key for a historical underlying observation."""
    return (
        f"{obs.underlying_id}|"
        f"{obs.observation_timestamp_utc.isoformat()}|"
        f"{obs.quote_timestamp_utc.isoformat()}|"
        f"{obs.provenance.source}"
    )


def chain_snapshot_key(snapshot: HistoricalOptionChainSnapshot) -> str:
    """Canonical identity key for a persisted historical option chain snapshot."""
    return f"{snapshot.snapshot_id}|{snapshot.source}"


def _validate_conflict_policy(value: object) -> ConflictPolicy:
    if isinstance(value, ConflictPolicy):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "conflict_policy", uppercase=True)
        try:
            return ConflictPolicy(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(f"Unsupported ConflictPolicy: '{value}'.") from exc
    raise HistoricalValidationError("conflict_policy must be ConflictPolicy.")


def _validate_res_status(value: object) -> DuplicateResolutionStatus:
    if isinstance(value, DuplicateResolutionStatus):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "status", uppercase=True)
        try:
            return DuplicateResolutionStatus(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(
                f"Unsupported DuplicateResolutionStatus: '{value}'."
            ) from exc
    raise HistoricalValidationError("status must be DuplicateResolutionStatus.")


class HistoricalQueryFilter(BaseModel):
    """Bounded deterministic query filter with optional `available_at_utc <= clock_utc` cutoff."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str | None = None
    underlying_id: str | None = None
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    clock_utc: datetime | None = None
    sources: tuple[str, ...] | None = None
    data_origins: tuple[DataOrigin, ...] | None = None
    grades: tuple[HistoricalDataGrade, ...] | None = None
    min_grade: HistoricalDataGrade | None = None
    expiration_date: date | None = None
    interval: BarInterval | None = None
    limit: int = 1_000
    offset: int = 0

    @field_validator("canonical_instrument_id", "underlying_id", mode="before")
    @classmethod
    def _val_opt_id(cls, value: object, info: Any) -> str | None:
        return validate_optional_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("start_utc", "end_utc", "clock_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("sources", mode="before")
    @classmethod
    def _val_sources(cls, value: object) -> tuple[str, ...] | None:
        if value is None:
            return None
        raw = validate_sequence_input(value, "sources", max_items=64, min_items=1)
        return tuple(
            validate_bounded_text(s, "sources[]", max_length=MAX_IDENTIFIER_LENGTH) for s in raw
        )

    @field_validator("data_origins", mode="before")
    @classmethod
    def _val_origins(cls, value: object) -> tuple[DataOrigin, ...] | None:
        if value is None:
            return None
        raw = validate_sequence_input(value, "data_origins", max_items=16, min_items=1)
        return tuple(_validate_data_origin(item) for item in raw)

    @field_validator("grades", mode="before")
    @classmethod
    def _val_grades(cls, value: object) -> tuple[HistoricalDataGrade, ...] | None:
        if value is None:
            return None
        raw = validate_sequence_input(value, "grades", max_items=8, min_items=1)
        return tuple(_validate_grade(item) for item in raw)

    @field_validator("min_grade", mode="before")
    @classmethod
    def _val_min_grade(cls, value: object) -> HistoricalDataGrade | None:
        if value is None:
            return None
        return _validate_grade(value)

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _val_exp(cls, value: object) -> date | None:
        if value is None:
            return None
        try:
            return validate_strict_date(value, "expiration_date")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("interval", mode="before")
    @classmethod
    def _val_interval(cls, value: object) -> BarInterval | None:
        if value is None:
            return None
        try:
            return _validate_bar_interval(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("limit", mode="before")
    @classmethod
    def _val_limit(cls, value: object) -> int:
        return validate_strict_int(value, "limit", minimum=1, maximum=MAX_QUERY_LIMIT)

    @field_validator("offset", mode="before")
    @classmethod
    def _val_offset(cls, value: object) -> int:
        return validate_strict_int(value, "offset", minimum=0, maximum=10_000_000)

    @model_validator(mode="after")
    def _val_filter_consistency(self) -> HistoricalQueryFilter:
        if (
            self.start_utc is not None
            and self.end_utc is not None
            and self.end_utc < self.start_utc
        ):
            raise HistoricalCausalityError("end_utc cannot precede start_utc.")
        if self.min_grade == HistoricalDataGrade.REJECTED:
            raise HistoricalValidationError(
                "min_grade cannot be 'REJECTED'; pass explicit grades=('REJECTED',) if needed."
            )
        return self


class ConflictRecord(BaseModel):
    """Immutable audit record capturing conflicting same-key historical observations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conflict_id: str
    record_type: HistoricalRecordType
    record_key: str
    existing_sha256: str
    incoming_sha256: str
    source: str
    detected_at_utc: datetime
    existing_payload: Mapping[str, Any]
    incoming_payload: Mapping[str, Any]
    reason: str

    @field_validator("conflict_id", "record_key", "source", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH * 2
        )

    @field_validator("record_type", mode="before")
    @classmethod
    def _val_type(cls, value: object) -> HistoricalRecordType:
        return _validate_record_type(value)

    @field_validator("existing_sha256", "incoming_sha256", mode="before")
    @classmethod
    def _val_hashes(cls, value: object, info: Any) -> str:
        res = validate_sha256_hex(value, str(info.field_name))
        if res is None:
            raise HistoricalValidationError(f"{info.field_name} is required.")
        return res

    @field_validator("detected_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_bounded_utc_timestamp(value, "detected_at_utc")

    @field_validator("reason", mode="before")
    @classmethod
    def _val_reason(cls, value: object) -> str:
        return validate_bounded_text(value, "reason", max_length=MAX_TEXT_LENGTH)


class CorruptRecordEntry(BaseModel):
    """Diagnostic descriptor for a malformed JSONL line or corrupted persisted payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    location: str
    line_number: int | None = None
    reason: str
    raw_preview: str | None = None


class StorageWriteResult(BaseModel):
    """Exact outcome summary from a transactional persistence batch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_type: HistoricalRecordType
    submitted_count: int
    inserted_count: int
    exact_duplicate_count: int
    conflict_count: int
    distinct_source_count: int
    per_item_statuses: tuple[DuplicateResolutionStatus, ...] = ()
    conflicts: tuple[ConflictRecord, ...] = ()

    @field_validator(
        "submitted_count",
        "inserted_count",
        "exact_duplicate_count",
        "conflict_count",
        "distinct_source_count",
        mode="before",
    )
    @classmethod
    def _val_counts(cls, value: object, info: Any) -> int:
        return validate_strict_int(value, str(info.field_name), minimum=0)

    @field_validator("record_type", mode="before")
    @classmethod
    def _val_type(cls, value: object) -> HistoricalRecordType:
        return _validate_record_type(value)

    @field_validator("per_item_statuses", mode="before")
    @classmethod
    def _val_statuses(cls, value: object) -> tuple[DuplicateResolutionStatus, ...]:
        raw = validate_sequence_input(value, "per_item_statuses", max_items=100_000)
        return tuple(_validate_res_status(v) for v in raw)


class StorageStatistics(BaseModel):
    """Deterministic storage inventory and provenance breakdown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend_kind: StorageBackendKind
    schema_version: str = HISTORICAL_RECORD_SCHEMA_VERSION
    instrument_version_count: int = 0
    option_contract_count: int = 0
    option_quote_count: int = 0
    price_bar_count: int = 0
    underlying_observation_count: int = 0
    chain_snapshot_count: int = 0
    conflict_count: int = 0
    corrupt_record_count: int = 0
    sources: tuple[str, ...] = ()


class IntegrityCheckReport(BaseModel):
    """Result of backend structural/checksum/corruption verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend_kind: StorageBackendKind
    is_healthy: bool
    schema_version: str
    checked_records: int
    corrupt_entries: tuple[CorruptRecordEntry, ...] = ()
    messages: tuple[str, ...] = ()

    @field_validator("is_healthy", mode="before")
    @classmethod
    def _val_ok(cls, value: object) -> bool:
        return validate_strict_bool(value, "is_healthy")


@runtime_checkable
class HistoricalRepository(Protocol):
    """Storage-agnostic contract implemented identically by SQLite and JSONL backends."""

    @property
    def backend_kind(self) -> StorageBackendKind:
        """Return backend identifier (`SQLITE` or `JSONL`)."""
        ...

    @property
    def schema_version(self) -> str:
        """Return persisted storage schema version string."""
        ...

    def save_instrument_versions(
        self,
        versions: Sequence[HistoricalInstrumentVersion],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        """Persist validated historical instrument versions transactionally."""
        ...

    def save_option_contracts(
        self,
        contracts: Sequence[HistoricalOptionContract],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        """Persist validated historical option contracts transactionally."""
        ...

    def save_option_quotes(
        self,
        quotes: Sequence[HistoricalOptionQuote],
        *,
        grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        """Persist validated historical option quotes and quality grades transactionally."""
        ...

    def save_price_bars(
        self,
        bars: Sequence[HistoricalPriceBar],
        *,
        grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        """Persist validated historical price bars transactionally."""
        ...

    def save_underlying_observations(
        self,
        observations: Sequence[HistoricalUnderlyingObservation],
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        """Persist validated historical underlying observations transactionally."""
        ...

    def save_option_chain_snapshot(
        self,
        snapshot: HistoricalOptionChainSnapshot,
        *,
        quote_grades: Sequence[HistoricalDataGrade] | None = None,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
    ) -> StorageWriteResult:
        """Persist a historical option chain snapshot atomically."""
        ...

    def query_instrument_versions(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalInstrumentVersion, ...]:
        """Return deterministically ordered historical instrument versions."""
        ...

    def query_option_contracts(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionContract, ...]:
        """Return deterministically ordered historical option contracts."""
        ...

    def query_option_quotes(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionQuote, ...]:
        """Return deterministically ordered option quotes obeying clock_utc filter."""
        ...

    def query_option_quote_envelopes(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[StoredRecordEnvelope, ...]:
        """Return stored envelopes with hashes, quality grades & metadata."""
        ...

    def query_price_bars(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalPriceBar, ...]:
        """Return deterministically ordered historical price bars obeying clock_utc."""
        ...

    def query_underlying_observations(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalUnderlyingObservation, ...]:
        """Return deterministically ordered historical underlying observations."""
        ...

    def get_option_chain_snapshot(
        self,
        snapshot_id: str,
        *,
        clock_utc: datetime | None = None,
    ) -> HistoricalOptionChainSnapshot | None:
        """Retrieve a snapshot by ID, returning None if absent or not visible at clock_utc."""
        ...

    def query_option_chain_snapshots(
        self, query: HistoricalQueryFilter | None = None
    ) -> tuple[HistoricalOptionChainSnapshot, ...]:
        """Return deterministically ordered option chain snapshots obeying clock_utc filter."""
        ...

    def list_conflicts(self, *, limit: int = 1_000) -> tuple[ConflictRecord, ...]:
        """Return deterministically ordered conflict audit entries."""
        ...

    def get_statistics(self) -> StorageStatistics:
        """Return repository record counts and distinct source identifiers."""
        ...

    def verify_integrity(self) -> IntegrityCheckReport:
        """Run structural, schema-version, checksum & corruption diagnostics."""
        ...

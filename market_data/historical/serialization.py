"""Canonical Decimal/UTC serialization, SHA-256 content hashing & CSV safety helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from market_data.historical._common import (
    MAX_IDENTIFIER_LENGTH,
    isolated_historical_decimal_context,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_sha256_hex,
)
from market_data.historical.enums import (
    DataOrigin,
    HistoricalDataGrade,
    HistoricalRecordType,
)
from market_data.historical.exceptions import (
    HistoricalIntegrityError,
    HistoricalValidationError,
)
from market_data.historical.quality import _validate_grade
from market_data.historical.quotes import _validate_data_origin

__all__ = [
    "HISTORICAL_RECORD_SCHEMA_VERSION",
    "StoredRecordEnvelope",
    "canonical_json_dumps",
    "compute_canonical_content_sha256",
    "sanitize_csv_cell",
    "serialize_canonical_payload",
]

HISTORICAL_RECORD_SCHEMA_VERSION: str = "1.0.0"

_VOLATILE_HASH_KEYS = frozenset({"ingested_at_utc", "created_at_utc", "assessed_at_utc"})
_CSV_INJECTION_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _validate_record_type(value: object) -> HistoricalRecordType:
    if isinstance(value, HistoricalRecordType):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "record_type", uppercase=True)
        try:
            return HistoricalRecordType(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(
                f"Unsupported HistoricalRecordType: '{value}'."
            ) from exc
    raise HistoricalValidationError("record_type must be HistoricalRecordType.")


def _canonicalize_value(value: object, *, strip_volatile: bool) -> object:
    """Convert domain values into deterministic JSON-compatible canonical form."""
    if isinstance(value, BaseModel):
        return _canonicalize_value(value.model_dump(mode="python"), strip_volatile=strip_volatile)
    if isinstance(value, Mapping):
        items: list[tuple[str, object]] = []
        for k, v in value.items():
            key_str = str(k)
            if strip_volatile and key_str in _VOLATILE_HASH_KEYS:
                continue
            items.append((key_str, _canonicalize_value(v, strip_volatile=strip_volatile)))
        items.sort(key=lambda pair: pair[0])
        return dict(items)
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(v, strip_volatile=strip_volatile) for v in value]
    if isinstance(value, set):
        canonical_items = [
            canonical_json_dumps(_canonicalize_value(v, strip_volatile=strip_volatile))
            for v in value
        ]
        return sorted(canonical_items)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise HistoricalIntegrityError("Cannot serialize non-finite Decimal.")
        with isolated_historical_decimal_context():
            norm = value.normalize()
            if norm == Decimal("0"):
                return "0"
            return str(norm)
    if isinstance(value, datetime):
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise HistoricalIntegrityError("Cannot serialize naive datetime.")
        return value.astimezone(UTC).isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, float):
        raise HistoricalIntegrityError(
            "Binary float serialization disallowed in historical domain serialization."
        )
    return value


def serialize_canonical_payload(model: BaseModel) -> dict[str, Any]:
    """Return deterministic JSON-compatible payload dict matching canonical SHA-256."""
    if not isinstance(model, BaseModel):
        raise HistoricalIntegrityError("Expected Pydantic BaseModel for canonical payload.")
    canonical = _canonicalize_value(model, strip_volatile=False)
    if not isinstance(canonical, dict):
        raise HistoricalIntegrityError("Serialized model payload must be a JSON object.")
    return canonical


def canonical_json_dumps(value: object) -> str:
    """Serialize value deterministically with sorted keys and compact separators."""
    try:
        canonical = _canonicalize_value(value, strip_volatile=False)
        return json.dumps(
            canonical,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except HistoricalIntegrityError:
        raise
    except (TypeError, ValueError) as exc:
        raise HistoricalIntegrityError(f"Canonical JSON serialization failed: {exc}") from exc


def compute_canonical_content_sha256(
    model_or_payload: BaseModel | Mapping[str, object],
    *,
    record_type: HistoricalRecordType | None = None,
) -> str:
    """Compute insertion-order-independent SHA-256 content digest excluding volatile timestamps."""
    canonical = _canonicalize_value(model_or_payload, strip_volatile=True)
    envelope = (
        {"record_type": record_type.value, "payload": canonical}
        if record_type is not None
        else canonical
    )
    encoded = json.dumps(
        envelope,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sanitize_csv_cell(value: object) -> str:
    """Neutralize formula-injection prefixes in exported CSV report cells."""
    text = "" if value is None else str(value)
    if text and text[0] in _CSV_INJECTION_PREFIXES:
        return "'" + text
    return text


def format_records_csv_report(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Format an exported diagnostics table safely with CSV-injection escaping."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([sanitize_csv_cell(h) for h in headers])
    for row in rows:
        writer.writerow([sanitize_csv_cell(cell) for cell in row])
    return buf.getvalue()


class StoredRecordEnvelope(BaseModel):
    """Canonical schema-versioned record envelope persisted by SQLite and JSONL stores."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = HISTORICAL_RECORD_SCHEMA_VERSION
    record_type: HistoricalRecordType
    record_key: str
    content_sha256: str
    source: str
    data_origin: DataOrigin
    quality_grade: HistoricalDataGrade
    observation_timestamp_utc: datetime | None = None
    available_at_utc: datetime
    payload: Mapping[str, Any]

    @field_validator("schema_version", "record_key", "source", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH * 2
        )

    @field_validator("record_type", mode="before")
    @classmethod
    def _val_type(cls, value: object) -> HistoricalRecordType:
        return _validate_record_type(value)

    @field_validator("content_sha256", mode="before")
    @classmethod
    def _val_sha(cls, value: object) -> str:
        checked = validate_sha256_hex(value, "content_sha256")
        if checked is None:
            raise HistoricalValidationError("content_sha256 is required.")
        return checked

    @field_validator("data_origin", mode="before")
    @classmethod
    def _val_origin(cls, value: object) -> DataOrigin:
        return _validate_data_origin(value)

    @field_validator("quality_grade", mode="before")
    @classmethod
    def _val_grade(cls, value: object) -> HistoricalDataGrade:
        return _validate_grade(value)

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))

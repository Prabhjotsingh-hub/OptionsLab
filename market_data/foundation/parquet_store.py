"""Normalized Parquet analytical archive preserving exact Decimal strings and UTC."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict

from market_data.foundation._common import (
    compute_bytes_sha256,
    compute_foundation_sha256,
    isolated_historical_decimal_context,
    validate_dataset_version,
    validate_safe_file_path,
)
from market_data.foundation.enums import FoundationDatasetKind
from market_data.foundation.exceptions import (
    FoundationValidationError,
    RawArchiveIntegrityError,
)
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "ParquetAnalyticalStore",
    "ParquetWriteResult",
]


class ParquetWriteResult(BaseModel):
    """Immutable metadata returned when sealing a normalized Parquet partition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_kind: FoundationDatasetKind
    dataset_version: str
    parquet_path: Path
    manifest_path: Path
    row_count: int
    canonical_content_sha256: str
    parquet_file_sha256: str
    is_idempotent_replay: bool


def _scalar_to_parquet_cell(value: object) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, Decimal):
        with isolated_historical_decimal_context():
            norm = value.normalize()
            return "0" if norm == Decimal("0") else format(norm, "f")
    if isinstance(value, datetime):
        return value.astimezone(UTC)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (Mapping, list, tuple)):
        return canonical_json_dumps(value)
    return str(value)


def _records_to_canonical_rows(
    records: Sequence[BaseModel],
    *,
    sort_keys: Sequence[str],
) -> tuple[list[dict[str, Any]], str]:
    if not records:
        raise FoundationValidationError("Cannot write empty record sequence to Parquet store.")
    dumped: list[dict[str, Any]] = []
    for rec in records:
        raw_map = rec.model_dump(mode="python")
        flat: dict[str, Any] = {k: _scalar_to_parquet_cell(v) for k, v in sorted(raw_map.items())}
        dumped.append(flat)

    if sort_keys:
        dumped.sort(key=lambda row: tuple(str(row.get(k, "")) for k in sort_keys))

    content_sha = compute_foundation_sha256(dumped)
    return dumped, content_sha


def _build_arrow_table(rows: list[dict[str, Any]]) -> Any:
    keys = sorted({k for row in rows for k in row})
    columns: dict[str, Any] = {}
    fields: list[Any] = []
    for key in keys:
        vals = [row.get(key) for row in rows]
        non_null = [v for v in vals if v is not None]
        if non_null and all(isinstance(v, datetime) for v in non_null):
            arr = pa.array(vals, type=pa.timestamp("us", tz="UTC"))
            fields.append(pa.field(key, pa.timestamp("us", tz="UTC")))
        elif non_null and all(isinstance(v, bool) for v in non_null):
            arr = pa.array(vals, type=pa.bool_())
            fields.append(pa.field(key, pa.bool_()))
        elif non_null and all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
            arr = pa.array(vals, type=pa.int64())
            fields.append(pa.field(key, pa.int64()))
        else:
            str_vals = [None if v is None else str(v) for v in vals]
            arr = pa.array(str_vals, type=pa.string())
            fields.append(pa.field(key, pa.string()))
        columns[key] = arr
    schema = pa.schema(fields)
    return pa.Table.from_pydict(columns, schema=schema)


class ParquetAnalyticalStore:
    """Version-immutable Zstd Parquet archive storing exact Decimal strings & UTC times."""

    def __init__(self, root_dir: str | Path) -> None:
        safe_root = validate_safe_file_path(root_dir)
        safe_root.mkdir(parents=True, exist_ok=True)
        self._root = safe_root / "normalized"
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def normalized_root(self) -> Path:
        """Return root directory for normalized Parquet analytical datasets."""
        return self._root

    def _partition_paths(
        self, dataset_kind: FoundationDatasetKind, dataset_version: str
    ) -> tuple[Path, Path]:
        ver = validate_dataset_version(dataset_version)
        part_dir = self._root / dataset_kind.value / f"version={ver}"
        return part_dir / "data.parquet", part_dir / "parquet.manifest.json"

    def write_records(
        self,
        *,
        dataset_kind: FoundationDatasetKind,
        dataset_version: str,
        records: Sequence[BaseModel],
        sort_keys: Sequence[str] = (),
    ) -> ParquetWriteResult:
        """Persist sorted records deterministically as Zstd Parquet without overwriting history."""
        rows, content_sha = _records_to_canonical_rows(records, sort_keys=sort_keys)
        parquet_path, manifest_path = self._partition_paths(dataset_kind, dataset_version)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)

        if parquet_path.exists() or manifest_path.exists():
            if not (parquet_path.exists() and manifest_path.exists()):
                raise RawArchiveIntegrityError(
                    f"Partial Parquet state detected for {dataset_kind.value}/{dataset_version}."
                )
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_file_sha = compute_bytes_sha256(parquet_path.read_bytes())
            if (
                existing_manifest.get("parquet_file_sha256") != existing_file_sha
                or existing_manifest.get("canonical_content_sha256") != content_sha
            ):
                raise RawArchiveIntegrityError(
                    f"Normalized Parquet version '{dataset_version}' for '{dataset_kind.value}' "
                    "already exists with different canonical content. "
                    "Assign a new dataset_version rather than mutating history."
                )
            return ParquetWriteResult(
                dataset_kind=dataset_kind,
                dataset_version=dataset_version,
                parquet_path=parquet_path,
                manifest_path=manifest_path,
                row_count=int(existing_manifest["row_count"]),
                canonical_content_sha256=str(existing_manifest["canonical_content_sha256"]),
                parquet_file_sha256=existing_file_sha,
                is_idempotent_replay=True,
            )

        table = _build_arrow_table(rows)
        tmp_pq = parquet_path.with_suffix(".parquet.tmp")
        tmp_man = manifest_path.with_suffix(".tmp")
        try:
            pq.write_table(table, tmp_pq, compression="zstd")
            file_sha = compute_bytes_sha256(tmp_pq.read_bytes())
            manifest_payload = {
                "dataset_kind": dataset_kind.value,
                "dataset_version": dataset_version,
                "row_count": len(rows),
                "canonical_content_sha256": content_sha,
                "parquet_file_sha256": file_sha,
                "written_at_utc": datetime.now(UTC).isoformat(),
            }
            tmp_man.write_text(canonical_json_dumps(manifest_payload), encoding="utf-8")
            tmp_pq.replace(parquet_path)
            tmp_man.replace(manifest_path)
        except Exception as exc:
            tmp_pq.unlink(missing_ok=True)
            tmp_man.unlink(missing_ok=True)
            raise RawArchiveIntegrityError(f"Failed atomic Parquet write: {exc}") from exc

        return ParquetWriteResult(
            dataset_kind=dataset_kind,
            dataset_version=dataset_version,
            parquet_path=parquet_path,
            manifest_path=manifest_path,
            row_count=len(rows),
            canonical_content_sha256=content_sha,
            parquet_file_sha256=file_sha,
            is_idempotent_replay=False,
        )

    def read_rows(
        self,
        *,
        dataset_kind: FoundationDatasetKind,
        dataset_version: str,
    ) -> list[dict[str, Any]]:
        """Read normalized Parquet partition after verifying file SHA-256 integrity."""
        parquet_path, manifest_path = self._partition_paths(dataset_kind, dataset_version)
        if not parquet_path.exists() or not manifest_path.exists():
            raise RawArchiveIntegrityError(
                f"Missing Parquet partition or manifest for {dataset_kind.value}/{dataset_version}."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_sha = compute_bytes_sha256(parquet_path.read_bytes())
        if actual_sha != manifest.get("parquet_file_sha256"):
            raise RawArchiveIntegrityError(
                f"Parquet integrity failure for {parquet_path}: checksum mismatch."
            )
        table = pq.read_table(parquet_path)
        return list(table.to_pylist())

    def list_versions(self, dataset_kind: FoundationDatasetKind) -> tuple[str, ...]:
        """Return sorted dataset versions sealed in normalized Parquet store."""
        kind_dir = self._root / dataset_kind.value
        if not kind_dir.exists():
            return ()
        return tuple(
            sorted(
                p.name.removeprefix("version=")
                for p in kind_dir.iterdir()
                if p.is_dir() and p.name.startswith("version=")
            )
        )

    def verify_partition(
        self,
        *,
        dataset_kind: FoundationDatasetKind,
        dataset_version: str,
    ) -> str:
        """Verify stored Parquet file bytes match sidecar SHA-256 without loading full rows."""
        parquet_path, manifest_path = self._partition_paths(dataset_kind, dataset_version)
        if not parquet_path.exists() or not manifest_path.exists():
            raise RawArchiveIntegrityError(
                f"Missing Parquet partition or manifest for {dataset_kind.value}/{dataset_version}."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_sha = compute_bytes_sha256(parquet_path.read_bytes())
        expected_sha = str(manifest.get("parquet_file_sha256", ""))
        if actual_sha != expected_sha:
            raise RawArchiveIntegrityError(
                f"Parquet integrity failure for {parquet_path}: checksum mismatch."
            )
        return actual_sha

"""Immutable raw source archive with content-addressed manifests & tamper verification."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from market_data.foundation._common import (
    compute_bytes_sha256,
    validate_bounded_text,
    validate_dataset_version,
    validate_safe_file_path,
)
from market_data.foundation.enums import FoundationDatasetKind
from market_data.foundation.exceptions import (
    IncompleteManifestError,
    RawArchiveIntegrityError,
)
from market_data.foundation.models import SourceManifest
from market_data.historical._common import MAX_FILE_BYTES
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "ArchivedArtifactResult",
    "RawSourceArchive",
]


class ArchivedArtifactResult(BaseModel):
    """Result returned when sealing or loading an immutable raw source file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest: SourceManifest
    artifact_path: Path
    manifest_path: Path
    is_idempotent_replay: bool
    archived_at_utc: datetime


class RawSourceArchive:
    """Append-only, content-verified raw data archive separated from normalized datasets."""

    def __init__(self, root_dir: str | Path) -> None:
        safe_root = validate_safe_file_path(root_dir)
        safe_root.mkdir(parents=True, exist_ok=True)
        self._root = safe_root / "raw"
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def raw_root(self) -> Path:
        """Return root directory for immutable raw archives."""
        return self._root

    def _artifact_paths(self, manifest: SourceManifest) -> tuple[Path, Path]:
        if ":" in manifest.raw_relative_path or ".." in manifest.raw_relative_path:
            raise IncompleteManifestError(
                "raw_relative_path must be a relative path without traversal or drive letters."
            )
        rel_name = Path(manifest.raw_relative_path).name
        if not rel_name or rel_name in (".", ".."):
            raise IncompleteManifestError("raw_relative_path must resolve to a concrete filename.")
        validate_bounded_text(rel_name, "raw_filename", max_length=128)
        ver_dir = (self._root / manifest.dataset_kind.value / manifest.dataset_version).resolve()
        try:
            ver_dir.relative_to(self._root.resolve())
        except ValueError as exc:
            raise RawArchiveIntegrityError("Archive path escapes raw archive root.") from exc
        raw_path = ver_dir / rel_name
        manifest_path = ver_dir / f"{rel_name}.manifest.json"
        return raw_path, manifest_path

    def seal_bytes(
        self,
        raw_bytes: bytes,
        *,
        manifest: SourceManifest,
    ) -> ArchivedArtifactResult:
        """Seal raw bytes and SourceManifest atomically without allowing overwrites."""
        if not isinstance(manifest, SourceManifest):
            raise IncompleteManifestError("manifest must be a valid SourceManifest.")
        if len(raw_bytes) == 0:
            raise RawArchiveIntegrityError("Raw artifact bytes cannot be empty.")
        if len(raw_bytes) > MAX_FILE_BYTES:
            raise RawArchiveIntegrityError(
                f"Raw artifact size ({len(raw_bytes)}) exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})."
            )

        actual_sha = compute_bytes_sha256(raw_bytes)
        if actual_sha != manifest.raw_sha256:
            raise RawArchiveIntegrityError(
                f"Raw bytes SHA-256 ({actual_sha}) does not match manifest raw_sha256 "
                f"({manifest.raw_sha256})."
            )
        if len(raw_bytes) != manifest.byte_size:
            raise RawArchiveIntegrityError(
                f"Raw bytes length ({len(raw_bytes)}) mismatches manifest byte_size "
                f"({manifest.byte_size})."
            )

        raw_path, manifest_path = self._artifact_paths(manifest)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_json = canonical_json_dumps(manifest.model_dump(mode="json"))

        if raw_path.exists() or manifest_path.exists():
            if not (raw_path.exists() and manifest_path.exists()):
                raise RawArchiveIntegrityError(
                    f"Partial archive state detected for {raw_path.name} "
                    f"(version={manifest.dataset_version})."
                )
            existing_bytes = raw_path.read_bytes()
            existing_sha = compute_bytes_sha256(existing_bytes)
            existing_manifest = SourceManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
            if existing_sha != actual_sha or existing_manifest.raw_sha256 != actual_sha:
                raise RawArchiveIntegrityError(
                    f"Immutable archive conflict: version '{manifest.dataset_version}' for "
                    f"'{manifest.dataset_kind.value}' already exists with different content hash. "
                    "Assign a new dataset_version instead of overwriting history."
                )
            if existing_manifest.model_dump(mode="json") != manifest.model_dump(mode="json"):
                raise RawArchiveIntegrityError(
                    f"Immutable archive conflict: version '{manifest.dataset_version}' for "
                    f"'{manifest.dataset_kind.value}' already exists with altered SourceManifest "
                    "metadata."
                )
            return ArchivedArtifactResult(
                manifest=existing_manifest,
                artifact_path=raw_path,
                manifest_path=manifest_path,
                is_idempotent_replay=True,
                archived_at_utc=datetime.now(UTC),
            )

        tmp_raw = raw_path.with_suffix(raw_path.suffix + ".tmp")
        tmp_man = manifest_path.with_suffix(".tmp")
        try:
            tmp_raw.write_bytes(raw_bytes)
            tmp_man.write_text(manifest_json, encoding="utf-8")
            tmp_raw.replace(raw_path)
            tmp_man.replace(manifest_path)
        except Exception as exc:
            tmp_raw.unlink(missing_ok=True)
            tmp_man.unlink(missing_ok=True)
            raise RawArchiveIntegrityError(f"Failed atomic raw archive write: {exc}") from exc

        return ArchivedArtifactResult(
            manifest=manifest,
            artifact_path=raw_path,
            manifest_path=manifest_path,
            is_idempotent_replay=False,
            archived_at_utc=datetime.now(UTC),
        )

    def seal_file(
        self,
        source_path: str | Path,
        *,
        manifest: SourceManifest,
    ) -> ArchivedArtifactResult:
        """Read bounded source file safely and seal into immutable raw archive."""
        safe_src = validate_safe_file_path(source_path)
        if not safe_src.exists() or not safe_src.is_file():
            raise RawArchiveIntegrityError(f"Source file does not exist: '{source_path}'.")
        size = safe_src.stat().st_size
        if size > MAX_FILE_BYTES:
            raise RawArchiveIntegrityError(
                f"Source file ({size} bytes) exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})."
            )
        return self.seal_bytes(safe_src.read_bytes(), manifest=manifest)

    def verify_artifact(
        self,
        *,
        dataset_kind: FoundationDatasetKind,
        dataset_version: str,
        filename: str,
    ) -> SourceManifest:
        """Verify stored raw bytes match the sealed sidecar SourceManifest SHA-256."""
        ver = validate_dataset_version(dataset_version)
        fname = Path(validate_bounded_text(filename, "filename", max_length=128)).name
        ver_dir = self._root / dataset_kind.value / ver
        raw_path = ver_dir / fname
        manifest_path = ver_dir / f"{fname}.manifest.json"
        if not raw_path.exists() or not manifest_path.exists():
            raise RawArchiveIntegrityError(
                f"Missing raw artifact or manifest for {dataset_kind.value}/{ver}/{fname}."
            )
        manifest = SourceManifest.model_validate(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        actual_sha = compute_bytes_sha256(raw_path.read_bytes())
        if actual_sha != manifest.raw_sha256:
            raise RawArchiveIntegrityError(
                f"Raw archive corruption detected for {raw_path.name}: "
                f"expected={manifest.raw_sha256}, actual={actual_sha}."
            )
        return manifest

    def list_versions(self, dataset_kind: FoundationDatasetKind) -> tuple[str, ...]:
        """Return sorted dataset versions archived for a given dataset kind."""
        kind_dir = self._root / dataset_kind.value
        if not kind_dir.exists():
            return ()
        return tuple(sorted(p.name for p in kind_dir.iterdir() if p.is_dir()))

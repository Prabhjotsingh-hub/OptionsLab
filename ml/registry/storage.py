"""Pluggable storage-provider abstraction & atomic symlink-safe local filesystem backend.

A future database-backed provider (e.g. SQLite or PostgreSQL + object store) can implement
`RegistryStorageProvider` cleanly by persisting metadata rows under the same Pydantic contracts
and storing canonical JSON artifact payloads in a content-addressed byte/object column while
preserving immutable core checksums, optimistic concurrency, and zero-overwrite semantics.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import ValidationError

from ml.registry.exceptions import (
    MLRegistryConflictError,
    MLRegistryIntegrityError,
    MLRegistryNotFoundError,
    MLRegistrySecurityError,
    MLRegistryStorageError,
)
from ml.registry.models import (
    LineageEdge,
    ModelVersionRecord,
    RegisteredModelIdentity,
    TrainingRunRecord,
    validate_registry_identifier,
)
from ml.registry.provenance import (
    REGISTRY_SCHEMA_VERSION,
    canonical_registry_json_dumps,
    compute_bytes_sha256,
    compute_registry_sha256,
)

__all__ = [
    "LocalFileRegistryStorage",
    "RegistryStorageProvider",
]

_MAX_REGISTRY_BYTES: int = 100 * 1024 * 1024


@runtime_checkable
class RegistryStorageProvider(Protocol):
    """Storage abstraction separating registry domain governance from persistence mechanics."""

    def save_model_identity(self, identity: RegisteredModelIdentity) -> None: ...

    def load_model_identity(self, model_id: str) -> RegisteredModelIdentity: ...

    def list_model_identities(self) -> tuple[RegisteredModelIdentity, ...]: ...

    def save_training_run(self, run: TrainingRunRecord) -> None: ...

    def load_training_run(self, run_id: str) -> TrainingRunRecord: ...

    def list_training_runs(self, model_id: str | None = None) -> tuple[TrainingRunRecord, ...]: ...

    def save_model_version(
        self,
        version: ModelVersionRecord,
        *,
        allow_governance_update: bool = False,
        expected_previous_version_sha256: str | None = None,
    ) -> None: ...

    def load_model_version(self, model_id: str, version_id: str) -> ModelVersionRecord: ...

    def list_model_versions(
        self, model_id: str | None = None
    ) -> tuple[ModelVersionRecord, ...]: ...

    def save_lineage_edges(self, model_id: str, edges: Sequence[LineageEdge]) -> None: ...

    def load_lineage_edges(self, model_id: str) -> tuple[LineageEdge, ...]: ...

    def write_artifact_bytes(self, storage_key: str, data: bytes) -> None: ...

    def read_artifact_bytes(self, storage_key: str) -> bytes: ...

    def artifact_bytes_exist(self, storage_key: str) -> bool: ...


def compute_model_identity_checksum(identity_dict: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over immutable RegisteredModelIdentity core fields."""
    payload = {k: v for k, v in identity_dict.items() if k != "identity_checksum_sha256"}
    return compute_registry_sha256(payload)


def compute_training_run_checksum(run_dict: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over immutable TrainingRunRecord fields."""
    payload = {k: v for k, v in run_dict.items() if k != "run_checksum_sha256"}
    return compute_registry_sha256(payload)


def _manifest_kind_str(manifest: object) -> str:
    kind = (
        manifest.get("artifact_kind")
        if isinstance(manifest, Mapping)
        else getattr(manifest, "artifact_kind", "")
    )
    if kind is None:
        return ""
    val = getattr(kind, "value", None)
    return str(val if val is not None else kind)


def compute_version_immutable_core_checksum(version_dict: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over permanently frozen training/artifact/identity core."""
    core_keys = (
        "schema_version",
        "model_id",
        "version_id",
        "model_family",
        "model_config_snapshot",
        "hyperparameters",
        "training_run_id",
        "training_data_provenance_sha256",
        "source_data_origins",
        "is_synthetic_data",
        "feature_ids",
        "feature_versions",
        "target_version",
        "training_start_utc",
        "training_cutoff_utc",
        "label_availability_cutoff_utc",
        "random_seed",
        "code_commit_sha",
        "environment",
        "primary_artifact_id",
        "regime_model_artifact_id",
        "calibration_artifact_id",
        "uncertainty_method",
        "interval_artifact_id",
        "parent_version_id",
        "reproducibility",
    )
    core_payload = {k: version_dict.get(k) for k in core_keys}
    manifests = version_dict.get("artifact_manifests") or ()
    core_payload["non_validation_manifest_digests"] = sorted(
        (
            str(m.get("artifact_id") if isinstance(m, Mapping) else getattr(m, "artifact_id", "")),
            _manifest_kind_str(m),
            str(
                m.get("content_sha256")
                if isinstance(m, Mapping)
                else getattr(m, "content_sha256", "")
            ),
        )
        for m in manifests
        if _manifest_kind_str(m) != "VALIDATION_REPORT"
    )
    return compute_registry_sha256(core_payload)


def compute_version_full_checksum(version_dict: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over complete ModelVersionRecord including governance state."""
    payload = {k: v for k, v in version_dict.items() if k != "version_checksum_sha256"}
    return compute_registry_sha256(payload)


class LocalFileRegistryStorage:
    """Atomic, tamper-evident, root-confined local JSON registry backend."""

    def __init__(self, root_dir: str | Path) -> None:
        raw = str(root_dir)
        if "\x00" in raw or not raw.strip():
            raise MLRegistrySecurityError(
                "Registry root_dir cannot be blank or contain null bytes."
            )
        cand = Path(root_dir)
        if cand.exists() and cand.is_symlink():
            raise MLRegistrySecurityError("Registry root_dir cannot be a symlink.")
        self._root: Path = cand.resolve(strict=False)
        for sub in ("models", "runs", "versions", "lineage", "artifacts"):
            d = self._root / sub
            d.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    def _safe_child(self, *parts: str) -> Path:
        for p in parts:
            if "\x00" in p or ".." in p or "/" in p or "\\" in p:
                raise MLRegistrySecurityError(f"Prohibited path component detected: '{p}'.")
        target = self._root.joinpath(*parts)
        for ancestor in [target, *target.parents]:
            if ancestor == self._root:
                break
            if ancestor.exists() and ancestor.is_symlink():
                raise MLRegistrySecurityError(
                    f"Symlink path blocked inside registry: '{ancestor}'."
                )
        resolved = target.resolve(strict=False)
        if resolved != self._root and self._root not in resolved.parents:
            raise MLRegistrySecurityError(
                f"Resolved path '{resolved}' escapes registry root '{self._root}'."
            )
        return resolved

    def _atomic_write_bytes(
        self,
        target: Path,
        data: bytes,
        *,
        overwrite: bool = False,
        expected_previous_sha256: str | None = None,
    ) -> None:
        if len(data) > _MAX_REGISTRY_BYTES:
            raise MLRegistryStorageError("Payload exceeds maximum registry file size (100 MB).")
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.exists():
            if target.is_symlink():
                raise MLRegistrySecurityError(f"Refusing to overwrite symlink '{target}'.")
            if not overwrite:
                existing_bytes = target.read_bytes()
                if compute_bytes_sha256(existing_bytes) == compute_bytes_sha256(data):
                    return  # idempotent identical payload
                raise MLRegistryConflictError(
                    f"Immutable record already exists with differing content: {target.name}."
                )
            if expected_previous_sha256 is not None:
                prev_hash = compute_bytes_sha256(target.read_bytes())
                if prev_hash != expected_previous_sha256:
                    raise MLRegistryIntegrityError(
                        f"Expected file hash mismatch prior to update for '{target.name}'."
                    )

        tmp_name = f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        tmp_path = self._safe_child(*target.relative_to(self._root).parts[:-1], tmp_name)
        try:
            with tmp_path.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if compute_bytes_sha256(tmp_path.read_bytes()) != compute_bytes_sha256(data):
                raise MLRegistryIntegrityError("Post-write digest verification failed before swap.")
            tmp_path.replace(target)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if isinstance(
                exc,
                (MLRegistryConflictError, MLRegistryIntegrityError, MLRegistrySecurityError),
            ):
                raise
            raise MLRegistryStorageError(f"Atomic registry write failed: {exc}") from exc

    def _read_json_dict(self, target: Path, entity_label: str) -> dict[str, Any]:
        if not target.exists():
            raise MLRegistryNotFoundError(f"{entity_label} not found: '{target.name}'.")
        if target.is_symlink():
            raise MLRegistrySecurityError(f"Symlink read blocked for {entity_label}.")
        try:
            raw = target.read_bytes()
            if len(raw) > _MAX_REGISTRY_BYTES:
                raise MLRegistryIntegrityError(f"{entity_label} exceeds size limit.")
            loaded = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MLRegistryIntegrityError(
                f"Corrupt JSON payload in {entity_label}: {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise MLRegistryIntegrityError(f"{entity_label} JSON root must be an object.")
        if loaded.get("schema_version") != REGISTRY_SCHEMA_VERSION:
            raise MLRegistryIntegrityError(
                f"Schema version mismatch in {entity_label}: {loaded.get('schema_version')!r} "
                f"!= {REGISTRY_SCHEMA_VERSION!r}."
            )
        return loaded

    def save_model_identity(self, identity: RegisteredModelIdentity) -> None:
        mid = validate_registry_identifier(identity.model_id, "model_id")
        target = self._safe_child("models", f"{mid}.json")
        if target.exists():
            existing = self.load_model_identity(mid)
            if existing.identity_checksum_sha256 == identity.identity_checksum_sha256:
                return
            raise MLRegistryConflictError(
                f"Model identity '{mid}' already registered with different definition."
            )
        raw = canonical_registry_json_dumps(identity.model_dump(mode="json")).encode("utf-8")
        self._atomic_write_bytes(target, raw, overwrite=False)

    def load_model_identity(self, model_id: str) -> RegisteredModelIdentity:
        mid = validate_registry_identifier(model_id, "model_id")
        target = self._safe_child("models", f"{mid}.json")
        loaded = self._read_json_dict(target, f"model_identity:{mid}")
        try:
            obj = RegisteredModelIdentity.model_validate(loaded)
        except ValidationError as exc:
            raise MLRegistryIntegrityError(f"Invalid model_identity schema '{mid}': {exc}") from exc
        expected = compute_model_identity_checksum(obj.model_dump(mode="python"))
        if obj.identity_checksum_sha256 != expected:
            raise MLRegistryIntegrityError(f"Checksum mismatch on model_identity '{mid}'.")
        return obj

    def list_model_identities(self) -> tuple[RegisteredModelIdentity, ...]:
        models_dir = self._safe_child("models")
        files = sorted(models_dir.glob("*.json"), key=lambda p: p.name)
        return tuple(self.load_model_identity(p.stem) for p in files)

    def save_training_run(self, run: TrainingRunRecord) -> None:
        rid = validate_registry_identifier(run.run_id, "run_id")
        target = self._safe_child("runs", f"{rid}.json")
        if target.exists():
            existing = self.load_training_run(rid)
            if existing.run_checksum_sha256 == run.run_checksum_sha256:
                return
            raise MLRegistryConflictError(
                f"Training run '{rid}' already exists with different data."
            )
        raw = canonical_registry_json_dumps(run.model_dump(mode="json")).encode("utf-8")
        self._atomic_write_bytes(target, raw, overwrite=False)

    def load_training_run(self, run_id: str) -> TrainingRunRecord:
        rid = validate_registry_identifier(run_id, "run_id")
        target = self._safe_child("runs", f"{rid}.json")
        loaded = self._read_json_dict(target, f"training_run:{rid}")
        try:
            obj = TrainingRunRecord.model_validate(loaded)
        except ValidationError as exc:
            raise MLRegistryIntegrityError(f"Invalid training_run schema '{rid}': {exc}") from exc
        expected = compute_training_run_checksum(obj.model_dump(mode="python"))
        if obj.run_checksum_sha256 != expected:
            raise MLRegistryIntegrityError(f"Checksum mismatch on training_run '{rid}'.")
        return obj

    def list_training_runs(self, model_id: str | None = None) -> tuple[TrainingRunRecord, ...]:
        runs_dir = self._safe_child("runs")
        files = sorted(runs_dir.glob("*.json"), key=lambda p: p.name)
        out = [self.load_training_run(p.stem) for p in files]
        if model_id is not None:
            mid = validate_registry_identifier(model_id, "model_id")
            out = [r for r in out if r.model_id == mid]
        return tuple(out)

    def save_model_version(
        self,
        version: ModelVersionRecord,
        *,
        allow_governance_update: bool = False,
        expected_previous_version_sha256: str | None = None,
    ) -> None:
        mid = validate_registry_identifier(version.model_id, "model_id")
        vid = validate_registry_identifier(version.version_id, "version_id")
        target = self._safe_child("versions", mid, f"{vid}.json")
        raw = canonical_registry_json_dumps(version.model_dump(mode="json")).encode("utf-8")

        if target.exists():
            existing = self.load_model_version(mid, vid)
            if not allow_governance_update:
                if existing.version_checksum_sha256 == version.version_checksum_sha256:
                    return
                raise MLRegistryConflictError(
                    f"Version '{mid}:{vid}' already exists; silent overwrite forbidden."
                )
            if existing.immutable_core_checksum_sha256 != version.immutable_core_checksum_sha256:
                raise MLRegistryIntegrityError(
                    f"Attempted mutation of immutable core provenance in version '{mid}:{vid}'."
                )
            if (
                expected_previous_version_sha256 is not None
                and existing.version_checksum_sha256 != expected_previous_version_sha256
            ):
                raise MLRegistryConflictError(
                    f"Concurrent modification detected updating version '{mid}:{vid}'."
                )
            self._atomic_write_bytes(target, raw, overwrite=True)
            return

        self._atomic_write_bytes(target, raw, overwrite=False)

    def load_model_version(self, model_id: str, version_id: str) -> ModelVersionRecord:
        mid = validate_registry_identifier(model_id, "model_id")
        vid = validate_registry_identifier(version_id, "version_id")
        target = self._safe_child("versions", mid, f"{vid}.json")
        loaded = self._read_json_dict(target, f"model_version:{mid}:{vid}")
        try:
            obj = ModelVersionRecord.model_validate(loaded)
        except ValidationError as exc:
            raise MLRegistryIntegrityError(
                f"Invalid model_version schema '{mid}:{vid}': {exc}"
            ) from exc
        py_d = obj.model_dump(mode="python")
        if obj.immutable_core_checksum_sha256 != compute_version_immutable_core_checksum(py_d):
            raise MLRegistryIntegrityError(f"Immutable core checksum mismatch on '{mid}:{vid}'.")
        if obj.version_checksum_sha256 != compute_version_full_checksum(py_d):
            raise MLRegistryIntegrityError(f"Version checksum mismatch on '{mid}:{vid}'.")
        return obj

    def list_model_versions(self, model_id: str | None = None) -> tuple[ModelVersionRecord, ...]:
        v_root = self._safe_child("versions")
        if model_id is not None:
            mid = validate_registry_identifier(model_id, "model_id")
            mdir = self._safe_child("versions", mid)
            if not mdir.exists():
                return ()
            return tuple(
                self.load_model_version(mid, p.stem)
                for p in sorted(mdir.glob("*.json"), key=lambda p: p.name)
            )
        results: list[ModelVersionRecord] = []
        for mdir in sorted((d for d in v_root.iterdir() if d.is_dir()), key=lambda d: d.name):
            for p in sorted(mdir.glob("*.json"), key=lambda p: p.name):
                results.append(self.load_model_version(mdir.name, p.stem))
        return tuple(results)

    def save_lineage_edges(self, model_id: str, edges: Sequence[LineageEdge]) -> None:
        mid = validate_registry_identifier(model_id, "model_id")
        target = self._safe_child("lineage", f"{mid}.json")
        edge_dicts = [e.model_dump(mode="json") for e in sorted(edges, key=lambda x: x.edge_id)]
        chk = compute_registry_sha256(
            {"schema_version": REGISTRY_SCHEMA_VERSION, "model_id": mid, "edges": edge_dicts}
        )
        payload = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "model_id": mid,
            "edges": edge_dicts,
            "lineage_checksum_sha256": chk,
        }
        raw = canonical_registry_json_dumps(payload).encode("utf-8")
        self._atomic_write_bytes(target, raw, overwrite=True)

    def load_lineage_edges(self, model_id: str) -> tuple[LineageEdge, ...]:
        mid = validate_registry_identifier(model_id, "model_id")
        target = self._safe_child("lineage", f"{mid}.json")
        if not target.exists():
            return ()
        loaded = self._read_json_dict(target, f"lineage:{mid}")
        raw_edges = loaded.get("edges")
        if not isinstance(raw_edges, list):
            raise MLRegistryIntegrityError(f"Lineage edges payload invalid for '{mid}'.")
        stored_chk = loaded.get("lineage_checksum_sha256")
        if not isinstance(stored_chk, str):
            raise MLRegistryIntegrityError(f"Missing lineage_checksum_sha256 for '{mid}'.")
        try:
            parsed_edges = tuple(LineageEdge.model_validate(item) for item in raw_edges)
        except ValidationError as exc:
            raise MLRegistryIntegrityError(f"Corrupt lineage edge in '{mid}': {exc}") from exc
        canon_edges = [
            e.model_dump(mode="json") for e in sorted(parsed_edges, key=lambda x: x.edge_id)
        ]
        expected_chk = compute_registry_sha256(
            {"schema_version": REGISTRY_SCHEMA_VERSION, "model_id": mid, "edges": canon_edges}
        )
        if stored_chk != expected_chk:
            raise MLRegistryIntegrityError(f"Lineage graph SHA-256 mismatch for '{mid}'.")
        return parsed_edges

    def write_artifact_bytes(self, storage_key: str, data: bytes) -> None:
        key = validate_registry_identifier(storage_key, "storage_key")
        target = self._safe_child("artifacts", f"{key}.json")
        self._atomic_write_bytes(target, data, overwrite=False)

    def read_artifact_bytes(self, storage_key: str) -> bytes:
        key = validate_registry_identifier(storage_key, "storage_key")
        target = self._safe_child("artifacts", f"{key}.json")
        if not target.exists():
            raise MLRegistryNotFoundError(f"Artifact payload not found: '{key}'.")
        if target.is_symlink():
            raise MLRegistrySecurityError(f"Symlink read blocked for artifact '{key}'.")
        try:
            data = target.read_bytes()
        except OSError as exc:
            raise MLRegistryStorageError(f"Failed reading artifact '{key}': {exc}") from exc
        if len(data) > _MAX_REGISTRY_BYTES:
            raise MLRegistryIntegrityError(f"Artifact '{key}' exceeds max allowed size.")
        return data

    def artifact_bytes_exist(self, storage_key: str) -> bool:
        key = validate_registry_identifier(storage_key, "storage_key")
        return self._safe_child("artifacts", f"{key}.json").exists()

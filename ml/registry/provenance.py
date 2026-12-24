"""Canonical JSON serialization, SHA-256 integrity hashing & environment fingerprinting."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel

from ml.registry.exceptions import MLRegistryIntegrityError, MLRegistryValidationError

__all__ = [
    "REGISTRY_SCHEMA_VERSION",
    "canonical_registry_json_dumps",
    "capture_reproducibility_environment_dict",
    "compute_bytes_sha256",
    "compute_registry_sha256",
]

REGISTRY_SCHEMA_VERSION: str = "1.0.0"

_TRACKED_PACKAGES: tuple[str, ...] = ("numpy", "pydantic", "pydantic-settings")


def _canonicalize_for_json(value: object) -> object:
    if isinstance(value, BaseModel):
        return _canonicalize_for_json(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        items: list[tuple[str, object]] = []
        for k, v in value.items():
            items.append((str(k), _canonicalize_for_json(v)))
        items.sort(key=lambda kv: kv[0])
        return dict(items)
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_json(x) for x in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise MLRegistryIntegrityError(
                "Cannot serialize non-finite Decimal into registry JSON."
            )
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MLRegistryIntegrityError("Cannot serialize NaN or Inf float into registry JSON.")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise MLRegistryValidationError(
        f"Unsupported non-JSON-safe type in registry payload: {type(value).__name__}."
    )


def _canonicalize_for_hash(value: object) -> object:
    if isinstance(value, BaseModel):
        return _canonicalize_for_hash(value.model_dump(mode="python"))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MLRegistryIntegrityError("Cannot hash NaN or Inf float in registry payload.")
        return repr(value)
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize_for_hash(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_hash(x) for x in value]
    return _canonicalize_for_json(value)


def canonical_registry_json_dumps(payload: object) -> str:
    """Serialize payload into deterministic, sorted-key, ASCII-safe UTF-8 JSON (no pickle)."""
    try:
        canonical = _canonicalize_for_json(payload)
        return json.dumps(
            canonical,
            sort_keys=True,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise MLRegistryIntegrityError(f"Registry JSON serialization failed: {exc}") from exc


def compute_bytes_sha256(data: bytes) -> str:
    """Compute exact lowercase 64-char SHA-256 hex digest for artifact byte buffers."""
    return hashlib.sha256(data).hexdigest()


def compute_registry_sha256(payload: object) -> str:
    """Compute canonical deterministic SHA-256 digest over metadata & provenance objects."""
    try:
        normalized = _canonicalize_for_hash(payload)
        encoded = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise MLRegistryIntegrityError(f"Registry SHA-256 hashing failed: {exc}") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def capture_reproducibility_environment_dict(
    *,
    code_commit_sha: str | None = None,
) -> dict[str, Any]:
    """Capture deterministic Python interpreter & tracked package versions."""
    pkg_vers: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            pkg_vers[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_vers[pkg] = "NOT_INSTALLED"

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    raw_info: dict[str, Any] = {
        "code_commit_sha": code_commit_sha,
        "package_versions": pkg_vers,
        "platform_machine": platform.machine() or "unknown",
        "platform_system": platform.system() or "unknown",
        "python_version": py_ver,
    }
    raw_info["fingerprint_sha256"] = compute_registry_sha256(raw_info)
    return raw_info

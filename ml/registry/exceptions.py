"""Exception hierarchy for OptionsLab Phase 11.8 ML model registry & governance."""

from __future__ import annotations

__all__ = [
    "MLRegistryConflictError",
    "MLRegistryError",
    "MLRegistryGovernanceError",
    "MLRegistryIntegrityError",
    "MLRegistryLineageError",
    "MLRegistryNotFoundError",
    "MLRegistrySecurityError",
    "MLRegistryStorageError",
    "MLRegistryValidationError",
]


class MLRegistryError(Exception):
    """Base error for Phase 11.8 model registry, artifact storage & lifecycle governance."""


class MLRegistryValidationError(MLRegistryError, ValueError):
    """Raised on malformed identifiers, timestamps, bounds, or schema contracts."""


class MLRegistryNotFoundError(MLRegistryError):
    """Raised when a requested model, version, run, or artifact manifest is missing."""


class MLRegistryConflictError(MLRegistryError):
    """Raised on duplicate version registration or conflicting identity/manifest content."""


class MLRegistryIntegrityError(MLRegistryError):
    """Raised on SHA-256 mismatch, byte-length mismatch, corrupt JSON, or schema violation."""


class MLRegistrySecurityError(MLRegistryError):
    """Raised on path traversal, root escape, null bytes, symlinks, or unsafe formats."""


class MLRegistryGovernanceError(MLRegistryError):
    """Raised on invalid lifecycle transitions or unverified/synthetic promotion attempts."""


class MLRegistryLineageError(MLRegistryError):
    """Raised on lineage cycles, mismatched artifact links, or broken provenance references."""


class MLRegistryStorageError(MLRegistryError):
    """Raised on atomic I/O failure or underlying storage provider failures."""

"""Causal supervised target definitions and label engineering for OptionsLab Phase 11."""

from __future__ import annotations

from ml.targets.builder import build_target_series_from_bars, build_target_series_from_repository
from ml.targets.enums import (
    TargetFamily,
    TargetObservationStatus,
    TargetSeriesStatus,
    TargetUnit,
)
from ml.targets.exceptions import (
    TargetCausalityError,
    TargetError,
    TargetMissingDataError,
    TargetValidationError,
)
from ml.targets.models import (
    DEFAULT_TARGET_CATALOG,
    DEFAULT_TARGET_CATALOG_VERSION,
    TargetCatalog,
    TargetDefinition,
    TargetObservation,
    TargetProvenance,
    TargetSeries,
    TargetSpecification,
)

__all__ = [
    "DEFAULT_TARGET_CATALOG",
    "DEFAULT_TARGET_CATALOG_VERSION",
    "TargetCatalog",
    "TargetCausalityError",
    "TargetDefinition",
    "TargetError",
    "TargetFamily",
    "TargetMissingDataError",
    "TargetObservation",
    "TargetObservationStatus",
    "TargetProvenance",
    "TargetSeries",
    "TargetSeriesStatus",
    "TargetSpecification",
    "TargetUnit",
    "TargetValidationError",
    "build_target_series_from_bars",
    "build_target_series_from_repository",
]

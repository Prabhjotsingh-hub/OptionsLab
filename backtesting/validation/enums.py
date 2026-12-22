"""Enumerations for Phase 10.8 purged walk-forward validation, embargo & holdout governance."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "BootstrapMethod",
    "EmbargoMode",
    "ExclusionReason",
    "FoldPartitionRole",
    "HoldoutLifecycleState",
    "LeakageSeverity",
    "LeakageType",
    "MultipleTestingDependenceMode",
    "OverlapBoundaryMode",
    "SelectionTieBreakPolicy",
    "ValidationWarningCode",
    "WalkForwardMode",
]


class WalkForwardMode(StrEnum):
    """Supported chronological walk-forward window progression geometries."""

    ROLLING = "ROLLING"
    EXPANDING = "EXPANDING"


class FoldPartitionRole(StrEnum):
    """Explicit temporal partition assignment for an observation or fold window."""

    TRAIN = "TRAIN"
    VALIDATION = "VALIDATION"
    TEST = "TEST"
    LOCKED_HOLDOUT = "LOCKED_HOLDOUT"
    EXCLUDED = "EXCLUDED"


class OverlapBoundaryMode(StrEnum):
    """Endpoint boundary semantics when testing information-interval overlap."""

    INCLUSIVE_ENDPOINTS = "INCLUSIVE_ENDPOINTS"
    HALF_OPEN = "HALF_OPEN"


class EmbargoMode(StrEnum):
    """Explicit post-evaluation embargo specification avoiding silent percentage heuristics."""

    NONE = "NONE"
    FIXED_DURATION = "FIXED_DURATION"
    OBSERVATION_COUNT = "OBSERVATION_COUNT"


class ExclusionReason(StrEnum):
    """Explicit machine-readable reason explaining retention or exclusion of each observation."""

    RETAINED = "RETAINED"
    PURGED_OVERLAPPING_INFO = "PURGED_OVERLAPPING_INFO"
    EMBARGOED_POST_EVALUATION = "EMBARGOED_POST_EVALUATION"
    EXCLUDED_FUTURE_LABEL_AVAILABILITY = "EXCLUDED_FUTURE_LABEL_AVAILABILITY"
    EXCLUDED_HOLDOUT_QUARANTINE = "EXCLUDED_HOLDOUT_QUARANTINE"
    OUTSIDE_FOLD_WINDOW = "OUTSIDE_FOLD_WINDOW"
    EMPTY_OR_UNDERPOPULATED_FOLD = "EMPTY_OR_UNDERPOPULATED_FOLD"


class HoldoutLifecycleState(StrEnum):
    """Stateful single-shot lifecycle tracking of a locked final holdout dataset."""

    LOCKED = "LOCKED"
    EVALUATED = "EVALUATED"
    INVALIDATED = "INVALIDATED"


class SelectionTieBreakPolicy(StrEnum):
    """Deterministic tie-breaker when candidate configs share identical validation score."""

    FIRST_LEXICOGRAPHIC_ID = "FIRST_LEXICOGRAPHIC_ID"
    PREFER_LOWER_PARAMETER_COMPLEXITY = "PREFER_LOWER_PARAMETER_COMPLEXITY"
    PREFER_HIGHER_EVAL_OBSERVATIONS = "PREFER_HIGHER_EVAL_OBSERVATIONS"


class LeakageSeverity(StrEnum):
    """Severity classification for chronological, availability, and contamination findings."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class LeakageType(StrEnum):
    """Machine-readable data-leakage and research-contamination categories."""

    FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
    FUTURE_AVAILABLE_OBSERVATION = "FUTURE_AVAILABLE_OBSERVATION"
    LABEL_LEAKAGE = "LABEL_LEAKAGE"
    OVERLAPPING_INFORMATION_INTERVAL = "OVERLAPPING_INFORMATION_INTERVAL"
    DUPLICATE_CROSS_PARTITION_SAMPLE = "DUPLICATE_CROSS_PARTITION_SAMPLE"
    TRAIN_TEST_CONTAMINATION = "TRAIN_TEST_CONTAMINATION"
    PREPROCESSING_CONTAMINATION = "PREPROCESSING_CONTAMINATION"
    BENCHMARK_LEAKAGE = "BENCHMARK_LEAKAGE"
    REPEATED_HOLDOUT_ACCESS = "REPEATED_HOLDOUT_ACCESS"
    REPEATED_VALIDATION_REUSE = "REPEATED_VALIDATION_REUSE"
    OUT_OF_FOLD_ACCESS = "OUT_OF_FOLD_ACCESS"


class MultipleTestingDependenceMode(StrEnum):
    """Dependence assumption applied to Benjamini-Hochberg / Benjamini-Yekutieli FDR control."""

    INDEPENDENT_OR_PRDS = "INDEPENDENT_OR_PRDS"
    ARBITRARY_DEPENDENCE = "ARBITRARY_DEPENDENCE"


class BootstrapMethod(StrEnum):
    """Supported block-bootstrap resampling algorithms preserving serial correlation."""

    STATIONARY_GEOMETRIC = "STATIONARY_GEOMETRIC"
    CIRCULAR_FIXED = "CIRCULAR_FIXED"


class ValidationWarningCode(StrEnum):
    """Diagnostic warnings surfaced on validation, selection & holdout reports."""

    INSUFFICIENT_FOLD_SAMPLE = "INSUFFICIENT_FOLD_SAMPLE"
    EMPTY_FOLD_SKIPPED = "EMPTY_FOLD_SKIPPED"
    PURGING_APPLIED = "PURGING_APPLIED"
    EMBARGO_APPLIED = "EMBARGO_APPLIED"
    HIGH_PURGE_ATTRITION = "HIGH_PURGE_ATTRITION"
    NESTED_SELECTION_USED = "NESTED_SELECTION_USED"
    VALIDATION_WINDOW_REUSED = "VALIDATION_WINDOW_REUSED"
    MULTIPLE_TESTING_PENALTY_APPLIED = "MULTIPLE_TESTING_PENALTY_APPLIED"
    HOLDOUT_PROCESS_LEVEL_LOCK_ONLY = "HOLDOUT_PROCESS_LEVEL_LOCK_ONLY"
    FOLD_SCORE_DISPERSION_HIGH = "FOLD_SCORE_DISPERSION_HIGH"
    NON_NORMAL_SHARPE_CORRECTION = "NON_NORMAL_SHARPE_CORRECTION"

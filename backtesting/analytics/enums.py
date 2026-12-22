"""Enumerations for Phase 10.7 performance analytics, sweeps & benchmarks."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "AnalyticsWarningCode",
    "AnnualizationConvention",
    "BenchmarkAlignmentPolicy",
    "BenchmarkReturnKind",
    "FlowTimingAssumption",
    "FrictionSweepMode",
    "MetricAvailabilityStatus",
    "ReturnConvention",
    "SampleVarianceMethod",
    "TradeAggregationLevel",
]


class ReturnConvention(StrEnum):
    """Supported portfolio return methodologies."""

    TIME_WEIGHTED = "TIME_WEIGHTED"
    MONEY_WEIGHTED_IRR = "MONEY_WEIGHTED_IRR"
    SIMPLE_MODIFIED_DIETZ = "SIMPLE_MODIFIED_DIETZ"


class FlowTimingAssumption(StrEnum):
    """Weighting convention for intra-period external deposits/withdrawals."""

    TIME_PROPORTIONAL_MODIFIED_DIETZ = "TIME_PROPORTIONAL_MODIFIED_DIETZ"
    END_OF_PERIOD = "END_OF_PERIOD"
    START_OF_PERIOD = "START_OF_PERIOD"


class AnnualizationConvention(StrEnum):
    """Explicit annualization day/period count conventions."""

    TRADING_252 = "TRADING_252"
    ACT_365 = "ACT_365"
    CALENDAR_360 = "CALENDAR_360"
    CUSTOM_PERIODS_PER_YEAR = "CUSTOM_PERIODS_PER_YEAR"
    NONE = "NONE"


class MetricAvailabilityStatus(StrEnum):
    """Explicit computability state distinguishing true zero from undefined metrics."""

    COMPUTED = "COMPUTED"
    UNDEFINED_ZERO_DENOMINATOR = "UNDEFINED_ZERO_DENOMINATOR"
    UNDEFINED_INSUFFICIENT_SAMPLE = "UNDEFINED_INSUFFICIENT_SAMPLE"
    UNDEFINED_SHORT_SAMPLE = "UNDEFINED_SHORT_SAMPLE"
    UNDEFINED_IRREGULAR_CADENCE = "UNDEFINED_IRREGULAR_CADENCE"
    UNDEFINED_ACCOUNT_RUIN = "UNDEFINED_ACCOUNT_RUIN"
    UNDEFINED_CONVERGENCE_FAILURE = "UNDEFINED_CONVERGENCE_FAILURE"
    UNDEFINED_CALENDAR_MISMATCH = "UNDEFINED_CALENDAR_MISMATCH"
    UNDEFINED_MISSING_DATA = "UNDEFINED_MISSING_DATA"


class AnalyticsWarningCode(StrEnum):
    """Machine-readable diagnostic warnings emitted on performance reports."""

    ANNUALIZATION_SUPPRESSED_SHORT_WINDOW = "ANNUALIZATION_SUPPRESSED_SHORT_WINDOW"
    ANNUALIZATION_SUPPRESSED_IRREGULAR = "ANNUALIZATION_SUPPRESSED_IRREGULAR"
    ZERO_CASH_YIELD_ASSUMED = "ZERO_CASH_YIELD_ASSUMED"
    NON_GAUSSIAN_OPTIONS_SKEW = "NON_GAUSSIAN_OPTIONS_SKEW"
    ACCOUNT_RUIN_REACHED = "ACCOUNT_RUIN_REACHED"
    UNSETTLED_EXPIRY_OBLIGATIONS = "UNSETTLED_EXPIRY_OBLIGATIONS"
    UNVALUED_POSITIONS_PRESENT = "UNVALUED_POSITIONS_PRESENT"
    FRAGILE_TO_EXECUTION_COSTS = "FRAGILE_TO_EXECUTION_COSTS"
    BENCHMARK_PARTIAL_ALIGNMENT = "BENCHMARK_PARTIAL_ALIGNMENT"
    APPROXIMATE_FRICTION_SCALING = "APPROXIMATE_FRICTION_SCALING"


class BenchmarkReturnKind(StrEnum):
    """Explicit return basis of historical benchmark levels."""

    PRICE_RETURN = "PRICE_RETURN"
    TOTAL_RETURN = "TOTAL_RETURN"
    CASH_YIELD_INDEX = "CASH_YIELD_INDEX"


class BenchmarkAlignmentPolicy(StrEnum):
    """Causal timestamp alignment policy for benchmark comparisons."""

    EXACT_TIMESTAMP = "EXACT_TIMESTAMP"
    EXACT_WITHIN_BACKWARD_TOLERANCE = "EXACT_WITHIN_BACKWARD_TOLERANCE"
    TRADING_DATE_END_OF_DAY = "TRADING_DATE_END_OF_DAY"


class FrictionSweepMode(StrEnum):
    """Distinguishes full simulator re-execution from labeled cost-stress approximation."""

    FULL_RESIMULATION = "FULL_RESIMULATION"
    COST_STRESS_APPROXIMATION = "COST_STRESS_APPROXIMATION"


class TradeAggregationLevel(StrEnum):
    """Granularity for realized trade win/loss/expectancy calculations."""

    LOT_CLOSE_CYCLE = "LOT_CLOSE_CYCLE"
    FILL_CLOSE_EVENT = "FILL_CLOSE_EVENT"


class SampleVarianceMethod(StrEnum):
    """Denominator convention for volatility and higher moments."""

    SAMPLE_N_MINUS_1 = "SAMPLE_N_MINUS_1"
    POPULATION_N = "POPULATION_N"

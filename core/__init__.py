"""Core domain package for OptionsLab.

Contains pure domain enumerations, exceptions, validators, and Pydantic domain models.
This package has zero dependencies on UI frameworks, databases, or infrastructure.
"""

from __future__ import annotations

from core.enums import (
    AssetCategory,
    CalculationStatus,
    CalculationType,
    DataQualityStatus,
    Environment,
    ExerciseStyle,
    LogLevel,
    OptionType,
    PositionDirection,
    SettlementType,
)
from core.exceptions import (
    ConfigurationError,
    CurrencyMismatchError,
    DomainError,
    DomainValidationError,
    OptionsLabError,
    QuoteConsistencyError,
    StrategyConsistencyError,
)
from core.models import (
    CalculationAssumptions,
    CalculationErrorDetail,
    CalculationInputReference,
    CalculationPayload,
    CalculationResult,
    CalculationWarning,
    MarketQuote,
    MetricValue,
    OptionContract,
    OptionPosition,
    Strategy,
    StrategyLeg,
    UnderlyingAsset,
)

__all__ = [
    "AssetCategory",
    "CalculationAssumptions",
    "CalculationErrorDetail",
    "CalculationInputReference",
    "CalculationPayload",
    "CalculationResult",
    "CalculationStatus",
    "CalculationType",
    "CalculationWarning",
    "ConfigurationError",
    "CurrencyMismatchError",
    "DataQualityStatus",
    "DomainError",
    "DomainValidationError",
    "Environment",
    "ExerciseStyle",
    "LogLevel",
    "MarketQuote",
    "MetricValue",
    "OptionContract",
    "OptionPosition",
    "OptionType",
    "OptionsLabError",
    "PositionDirection",
    "QuoteConsistencyError",
    "SettlementType",
    "Strategy",
    "StrategyConsistencyError",
    "StrategyLeg",
    "UnderlyingAsset",
]

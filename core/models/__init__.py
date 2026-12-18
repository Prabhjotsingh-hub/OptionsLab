"""Exported domain models for OptionsLab."""

from __future__ import annotations

from core.models.asset import UnderlyingAsset
from core.models.greeks import BsmGreeksResult, PositionGreeksResult
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    OptionChainEntry,
    OptionChainSnapshot,
    ProviderCapabilities,
    ProviderHealthStatus,
    UnderlyingQuote,
)
from core.models.option import OptionContract
from core.models.payoff import (
    BreakEvenResult,
    PayoffBound,
    PayoffPoint,
    PositionPayoffReport,
)
from core.models.position import OptionPosition
from core.models.price_grid import (
    MAX_BASE_GRID_POINTS,
    MAX_TOTAL_GRID_POINTS,
    MIN_GRID_POINTS,
    CriticalPricePoint,
    PriceGrid,
)
from core.models.pricing import (
    BsmD1D2,
    BsmInputs,
    BsmPricingResult,
    PutCallParityResult,
)
from core.models.result import (
    CalculationAssumptions,
    CalculationErrorDetail,
    CalculationInputReference,
    CalculationPayload,
    CalculationResult,
    CalculationWarning,
    MetricValue,
)
from core.models.risk import (
    MAX_MONTE_CARLO_SAMPLE_SIZE,
    MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS,
    MAX_STRATEGY_RISK_LEGS,
    LegGreeksContribution,
    LegMarketContext,
    RiskCalculationMetadata,
    RiskHorizon,
    RiskResultMetadata,
    StrategyGreeksSummary,
)
from core.models.strategy import Strategy, StrategyLeg
from core.models.strategy_payoff import (
    LegPayoffPoint,
    StrategyBreakEvenResult,
    StrategyBreakEvenSegment,
    StrategyPayoffPoint,
    StrategyPayoffReport,
)
from core.models.volatility import (
    HistoricalVolatilityResult,
    ImpliedVolatilityConfig,
    ImpliedVolatilityResult,
    OptionQuoteInput,
    PriceObservation,
    RollingHistoricalVolatilityPoint,
    RollingHistoricalVolatilityResult,
    VolatilitySkewResult,
    VolatilitySmile,
    VolatilitySmilePoint,
    VolatilitySurface,
)

__all__ = [
    "MAX_BASE_GRID_POINTS",
    "MAX_MONTE_CARLO_SAMPLE_SIZE",
    "MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS",
    "MAX_STRATEGY_RISK_LEGS",
    "MAX_TOTAL_GRID_POINTS",
    "MIN_GRID_POINTS",
    "BreakEvenResult",
    "BsmD1D2",
    "BsmGreeksResult",
    "BsmInputs",
    "BsmPricingResult",
    "CalculationAssumptions",
    "CalculationErrorDetail",
    "CalculationInputReference",
    "CalculationPayload",
    "CalculationResult",
    "CalculationWarning",
    "CriticalPricePoint",
    "HistoricalOHLCVSeries",
    "HistoricalVolatilityResult",
    "ImpliedVolatilityConfig",
    "ImpliedVolatilityResult",
    "LegGreeksContribution",
    "LegMarketContext",
    "LegPayoffPoint",
    "MarketQuote",
    "MetricValue",
    "OHLCVBar",
    "OptionChainEntry",
    "OptionChainSnapshot",
    "OptionContract",
    "OptionPosition",
    "OptionQuoteInput",
    "PayoffBound",
    "PayoffPoint",
    "PositionGreeksResult",
    "PositionPayoffReport",
    "PriceGrid",
    "PriceObservation",
    "ProviderCapabilities",
    "ProviderHealthStatus",
    "PutCallParityResult",
    "RiskCalculationMetadata",
    "RiskHorizon",
    "RiskResultMetadata",
    "RollingHistoricalVolatilityPoint",
    "RollingHistoricalVolatilityResult",
    "Strategy",
    "StrategyBreakEvenResult",
    "StrategyBreakEvenSegment",
    "StrategyGreeksSummary",
    "StrategyLeg",
    "StrategyPayoffPoint",
    "StrategyPayoffReport",
    "UnderlyingAsset",
    "UnderlyingQuote",
    "VolatilitySkewResult",
    "VolatilitySmile",
    "VolatilitySmilePoint",
    "VolatilitySurface",
]

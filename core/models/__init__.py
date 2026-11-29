"""Exported domain models for OptionsLab."""

from __future__ import annotations

from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.option import OptionContract
from core.models.payoff import (
    BreakEvenResult,
    PayoffBound,
    PayoffPoint,
    PositionPayoffReport,
)
from core.models.position import OptionPosition
from core.models.result import (
    CalculationAssumptions,
    CalculationErrorDetail,
    CalculationInputReference,
    CalculationPayload,
    CalculationResult,
    CalculationWarning,
    MetricValue,
)
from core.models.strategy import Strategy, StrategyLeg
from core.models.strategy_payoff import (
    LegPayoffPoint,
    StrategyBreakEvenResult,
    StrategyBreakEvenSegment,
    StrategyPayoffPoint,
    StrategyPayoffReport,
)

__all__ = [
    "BreakEvenResult",
    "CalculationAssumptions",
    "CalculationErrorDetail",
    "CalculationInputReference",
    "CalculationPayload",
    "CalculationResult",
    "CalculationWarning",
    "LegPayoffPoint",
    "MarketQuote",
    "MetricValue",
    "OptionContract",
    "OptionPosition",
    "PayoffBound",
    "PayoffPoint",
    "PositionPayoffReport",
    "Strategy",
    "StrategyBreakEvenResult",
    "StrategyBreakEvenSegment",
    "StrategyLeg",
    "StrategyPayoffPoint",
    "StrategyPayoffReport",
    "UnderlyingAsset",
]

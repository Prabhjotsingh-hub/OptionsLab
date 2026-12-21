"""Enumerations and default Phase 10.1 priority tiers for the causal event engine."""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType

__all__ = [
    "DEFAULT_EVENT_PRIORITY_RANKS",
    "BacktestEventKind",
    "DuplicateEventPolicy",
    "EventDispatchStatus",
    "PastEventPolicy",
]


class BacktestEventKind(StrEnum):
    """Canonical discrete event categories from the Phase 10.1 hybrid event architecture."""

    CALENDAR_PRE_OPEN = "CALENDAR_PRE_OPEN"
    CORPORATE_ACTION = "CORPORATE_ACTION"
    MARKET_OPEN = "MARKET_OPEN"
    MARKET_DATA_TICK = "MARKET_DATA_TICK"
    UNDERLYING_BAR = "UNDERLYING_BAR"
    OPTION_CHAIN_SNAPSHOT = "OPTION_CHAIN_SNAPSHOT"
    MARGIN_OR_RISK_CHECK = "MARGIN_OR_RISK_CHECK"
    ORDER_FILL = "ORDER_FILL"
    ORDER_PARTIAL_FILL = "ORDER_PARTIAL_FILL"
    ORDER_REJECT = "ORDER_REJECT"
    STRATEGY_SIGNAL = "STRATEGY_SIGNAL"
    MARKET_CLOSE = "MARKET_CLOSE"
    EXPIRY_SETTLEMENT = "EXPIRY_SETTLEMENT"
    VALUATION_MARK = "VALUATION_MARK"
    RISK_FORECAST_AUDIT = "RISK_FORECAST_AUDIT"


DEFAULT_EVENT_PRIORITY_RANKS: MappingProxyType[BacktestEventKind, int] = MappingProxyType(
    {
        BacktestEventKind.CALENDAR_PRE_OPEN: 10,
        BacktestEventKind.CORPORATE_ACTION: 20,
        BacktestEventKind.MARKET_OPEN: 30,
        BacktestEventKind.MARKET_DATA_TICK: 40,
        BacktestEventKind.UNDERLYING_BAR: 40,
        BacktestEventKind.OPTION_CHAIN_SNAPSHOT: 40,
        BacktestEventKind.MARGIN_OR_RISK_CHECK: 50,
        BacktestEventKind.ORDER_FILL: 60,
        BacktestEventKind.ORDER_PARTIAL_FILL: 60,
        BacktestEventKind.ORDER_REJECT: 60,
        BacktestEventKind.STRATEGY_SIGNAL: 70,
        BacktestEventKind.MARKET_CLOSE: 80,
        BacktestEventKind.EXPIRY_SETTLEMENT: 90,
        BacktestEventKind.VALUATION_MARK: 95,
        BacktestEventKind.RISK_FORECAST_AUDIT: 100,
    }
)


class DuplicateEventPolicy(StrEnum):
    """Explicit queue handling when an `event_id` has already been seen."""

    REJECT = "REJECT"
    SKIP = "SKIP"


class PastEventPolicy(StrEnum):
    """Explicit queue handling when an event's timestamp precedes the current clock."""

    REJECT = "REJECT"
    CLASSIFY_STALE_EVENT = "CLASSIFY_STALE_EVENT"


class EventDispatchStatus(StrEnum):
    """Deterministic dispatch disposition recorded in immutable replay trace entries."""

    DISPATCHED = "DISPATCHED"
    SKIPPED_DUPLICATE = "SKIPPED_DUPLICATE"
    CLASSIFIED_STALE_PAST = "CLASSIFIED_STALE_PAST"
    SKIPPED_BEYOND_END = "SKIPPED_BEYOND_END"

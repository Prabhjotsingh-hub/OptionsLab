"""Typed exception hierarchy for deterministic event engine, clock, queue & causal views."""

from __future__ import annotations

from core.exceptions import DomainValidationError, OptionsLabError

__all__ = [
    "BacktestError",
    "BacktestResourceLimitError",
    "BacktestValidationError",
    "CausalLeakageError",
    "ClockRegressionError",
    "DuplicateEventError",
    "EventDispatchError",
    "EventQueueError",
    "ReentrantDispatchError",
    "ReplayError",
    "SequenceCollisionError",
]


class BacktestError(OptionsLabError):
    """Base exception for OptionsLab backtesting infrastructure and replay engine."""


class BacktestValidationError(DomainValidationError, BacktestError):
    """Raised when an event model, clock input, or query parameter violates domain invariants."""


class BacktestResourceLimitError(BacktestError):
    """Raised when event queue, batch, payload, lookback, or replay bounds are exceeded."""


class EventQueueError(BacktestError):
    """Base exception for deterministic event queue scheduling errors."""


class DuplicateEventError(EventQueueError):
    """Raised when duplicate event_id violates DuplicateEventPolicy.REJECT."""


class SequenceCollisionError(EventQueueError):
    """Raised when an event attempts to reuse an already assigned sequence_id."""


class ClockRegressionError(BacktestError):
    """Raised on attempted backward clock advancement or past-dated event scheduling."""


class CausalLeakageError(BacktestValidationError):
    """Raised when a query or event violates `available_at_utc <= simulation_clock_utc`."""


class ReplayError(BacktestError):
    """Base exception for offline deterministic replay coordinator errors."""


class ReentrantDispatchError(ReplayError):
    """Raised immediately if replay dispatch is invoked re-entrantly while active."""


class EventDispatchError(ReplayError):
    """Raised when an event handler fails during deterministic dispatch."""

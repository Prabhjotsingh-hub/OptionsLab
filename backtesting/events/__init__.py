"""Deterministic causal event engine, simulation clock, queue, CausalDataView & replay."""

from __future__ import annotations

from backtesting.events._common import (
    MAX_CAUSAL_QUERY_LIMIT,
    MAX_EVENT_BATCH_SIZE,
    MAX_EVENT_ID_LENGTH,
    MAX_EVENT_PAYLOAD_BYTES,
    MAX_EVENT_QUEUE_SIZE,
    MAX_LOOKBACK_WINDOW_SECONDS,
    MAX_REPLAY_EVENTS,
    MAX_SEQUENCE_ID,
)
from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.events.enums import (
    DEFAULT_EVENT_PRIORITY_RANKS,
    BacktestEventKind,
    DuplicateEventPolicy,
    EventDispatchStatus,
    PastEventPolicy,
)
from backtesting.events.exceptions import (
    BacktestError,
    BacktestResourceLimitError,
    BacktestValidationError,
    CausalLeakageError,
    ClockRegressionError,
    DuplicateEventError,
    EventDispatchError,
    EventQueueError,
    ReentrantDispatchError,
    ReplayError,
    SequenceCollisionError,
)
from backtesting.events.models import (
    QueueBatchResult,
    ReplayConfig,
    ReplayTrace,
    ReplayTraceEntry,
    SimulationEvent,
)
from backtesting.events.queue import DeterministicEventQueue
from backtesting.events.replay import EventHandler, ReplayCoordinator

__all__ = [
    "DEFAULT_EVENT_PRIORITY_RANKS",
    "MAX_CAUSAL_QUERY_LIMIT",
    "MAX_EVENT_BATCH_SIZE",
    "MAX_EVENT_ID_LENGTH",
    "MAX_EVENT_PAYLOAD_BYTES",
    "MAX_EVENT_QUEUE_SIZE",
    "MAX_LOOKBACK_WINDOW_SECONDS",
    "MAX_REPLAY_EVENTS",
    "MAX_SEQUENCE_ID",
    "BacktestError",
    "BacktestEventKind",
    "BacktestResourceLimitError",
    "BacktestValidationError",
    "CausalDataView",
    "CausalLeakageError",
    "ClockRegressionError",
    "DeterministicEventQueue",
    "DuplicateEventError",
    "DuplicateEventPolicy",
    "EventDispatchError",
    "EventDispatchStatus",
    "EventHandler",
    "EventQueueError",
    "PastEventPolicy",
    "QueueBatchResult",
    "ReentrantDispatchError",
    "ReplayConfig",
    "ReplayCoordinator",
    "ReplayError",
    "ReplayTrace",
    "ReplayTraceEntry",
    "SequenceCollisionError",
    "SimulationClock",
    "SimulationEvent",
]

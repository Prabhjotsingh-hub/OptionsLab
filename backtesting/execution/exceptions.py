"""Typed exception hierarchy for Phase 10.5 historical execution and fees."""

from __future__ import annotations

from backtesting.events.exceptions import (
    BacktestError,
    BacktestResourceLimitError,
    BacktestValidationError,
    CausalLeakageError,
)

__all__ = [
    "ExecutionCausalityError",
    "ExecutionError",
    "ExecutionPricingError",
    "ExecutionResourceLimitError",
    "ExecutionValidationError",
    "FeeScheduleError",
    "MultiLegExecutionError",
    "OrderStateTransitionError",
]


class ExecutionError(BacktestError):
    """Base exception for historical execution simulation and fee calculations."""


class ExecutionValidationError(BacktestValidationError, ExecutionError):
    """Raised on invalid order, policy, pricing config, or schedule inputs."""


class ExecutionResourceLimitError(BacktestResourceLimitError, ExecutionError):
    """Raised when order batch, slice, fill, or registry resource caps are exceeded."""


class OrderStateTransitionError(ExecutionError):
    """Raised on illegal lifecycle state transitions, duplicate fills, or overfills."""


class ExecutionCausalityError(CausalLeakageError, ExecutionError):
    """Raised when execution attempts to access future quotes or pre-eligibility timestamps."""


class ExecutionPricingError(ExecutionError):
    """Raised when pricing arithmetic overflows or fails numerical invariants."""


class FeeScheduleError(ExecutionError):
    """Raised on overlapping/missing fee schedules or incomplete strict statutory configs."""


class MultiLegExecutionError(ExecutionError):
    """Raised on invalid multi-leg package structure or impossible ratio synchronization."""

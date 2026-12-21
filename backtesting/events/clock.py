"""Monotonic UTC simulation clock with deterministic advancement & reset semantics."""

from __future__ import annotations

from datetime import datetime

from backtesting.events._common import validate_backtest_utc
from backtesting.events.exceptions import ClockRegressionError

__all__ = ["SimulationClock"]


class SimulationClock:
    """Explicitly initialized monotonic UTC clock with zero wall-clock dependency."""

    def __init__(self, start_utc: datetime) -> None:
        clean_start = validate_backtest_utc(start_utc, "start_utc")
        self._start_utc: datetime = clean_start
        self._current_utc: datetime = clean_start
        self._advance_count: int = 0
        self._dispatch_count: int = 0

    @property
    def start_utc(self) -> datetime:
        """Return initial UTC timestamp bound to this simulation clock."""
        return self._start_utc

    @property
    def current_utc(self) -> datetime:
        """Return current deterministic UTC simulation timestamp."""
        return self._current_utc

    @property
    def advance_count(self) -> int:
        """Return number of strictly forward timestamp advancements performed."""
        return self._advance_count

    @property
    def dispatch_count(self) -> int:
        """Return total number of advancement/dispatch notifications accepted."""
        return self._dispatch_count

    def advance_to(self, target_utc: datetime) -> datetime:
        """Advance clock monotonically to `target_utc`; reject any backward movement."""
        clean_target = validate_backtest_utc(target_utc, "target_utc")
        if clean_target < self._current_utc:
            raise ClockRegressionError(
                f"SimulationClock cannot move backward from {self._current_utc.isoformat()} "
                f"to {clean_target.isoformat()}."
            )
        if clean_target > self._current_utc:
            self._advance_count += 1
        self._current_utc = clean_target
        self._dispatch_count += 1
        return self._current_utc

    def reset(self) -> None:
        """Deterministically reset clock back to its initial `start_utc` state."""
        self._current_utc = self._start_utc
        self._advance_count = 0
        self._dispatch_count = 0

"""Deterministic offline replay coordinator producing reproducible canonical traces."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from backtesting.events._common import compute_event_sha256
from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.events.enums import EventDispatchStatus
from backtesting.events.exceptions import (
    BacktestResourceLimitError,
    BacktestValidationError,
    EventDispatchError,
    ReentrantDispatchError,
    ReplayError,
)
from backtesting.events.models import (
    ReplayConfig,
    ReplayTrace,
    ReplayTraceEntry,
    SimulationEvent,
)
from backtesting.events.queue import DeterministicEventQueue
from market_data.historical import HistoricalRepository

__all__ = [
    "EventHandler",
    "ReplayCoordinator",
]


@runtime_checkable
class EventHandler(Protocol):
    """Callback contract invoked once per deterministically dispatched simulation event."""

    def __call__(self, event: SimulationEvent, causal_view: CausalDataView, /) -> None:
        """Process `event` with strict read-only `causal_view` access."""
        ...


class ReplayCoordinator:
    """Orchestrates deterministic offline event replay over historical repositories."""

    def __init__(self, repository: HistoricalRepository, config: ReplayConfig) -> None:
        if not isinstance(repository, HistoricalRepository):
            raise BacktestValidationError(
                "ReplayCoordinator requires a valid HistoricalRepository."
            )
        if not isinstance(config, ReplayConfig):
            raise BacktestValidationError("ReplayCoordinator requires a valid ReplayConfig.")
        self._repository = repository
        self._config = config
        self._clock = SimulationClock(config.start_utc)
        self._queue = DeterministicEventQueue(
            duplicate_policy=config.duplicate_policy,
            past_event_policy=config.past_event_policy,
        )
        self._causal_view = CausalDataView(repository, self._clock)
        self._is_dispatching: bool = False
        self._dispatched_event_ids: set[str] = set()

    @property
    def config(self) -> ReplayConfig:
        """Return immutable replay configuration."""
        return self._config

    @property
    def clock(self) -> SimulationClock:
        """Return simulation clock bound to this coordinator."""
        return self._clock

    @property
    def causal_view(self) -> CausalDataView:
        """Return causal data view bound to this coordinator's clock."""
        return self._causal_view

    def reset(self) -> None:
        """Reset clock, event queue, and dispatch tracking deterministically."""
        if self._is_dispatching:
            raise ReentrantDispatchError("Cannot reset ReplayCoordinator while dispatch is active.")
        self._clock.reset()
        self._queue.reset()
        self._dispatched_event_ids.clear()

    def run(
        self,
        events: Sequence[SimulationEvent],
        *,
        handler: EventHandler,
    ) -> ReplayTrace:
        """Deterministically schedule, advance clock, dispatch, and record an immutable trace."""
        if self._is_dispatching:
            raise ReentrantDispatchError(
                "ReplayCoordinator.run() cannot be invoked re-entrantly during dispatch."
            )
        if not isinstance(handler, EventHandler):
            raise BacktestValidationError("handler must conform to EventHandler callable protocol.")
        if isinstance(events, (str, bytes, bytearray)) or not isinstance(events, Sequence):
            raise BacktestValidationError("events must be a Sequence of SimulationEvent.")
        if len(events) > self._config.max_events:
            raise BacktestResourceLimitError(
                f"Replay event count ({len(events)}) exceeds ReplayConfig.max_events "
                f"({self._config.max_events})."
            )

        self._is_dispatching = True
        try:
            self._clock.reset()
            self._queue.reset()
            self._dispatched_event_ids.clear()

            # Sort canonically before push_batch so duplicate-skip & stale-past traces are
            # invariant to input permutation while still validating every item type first.
            for idx, item in enumerate(events):
                if not isinstance(item, SimulationEvent):
                    raise BacktestValidationError(
                        f"events[{idx}] must be SimulationEvent, got {type(item).__name__}."
                    )
            canonical_input = tuple(sorted(events, key=lambda e: e.ordering_key))

            batch_res = self._queue.push_batch(
                canonical_input, reference_clock_utc=self._config.start_utc
            )

            entries: list[ReplayTraceEntry] = []
            step_idx = 0
            dispatched_count = 0
            skipped_beyond_end_count = 0

            event_by_id: dict[str, SimulationEvent] = {}
            for ev in canonical_input:
                event_by_id.setdefault(ev.event_id, ev)

            for stale_ev in sorted(self._queue.stale_past_events, key=lambda e: e.ordering_key):
                entries.append(
                    ReplayTraceEntry(
                        step_index=step_idx,
                        event_id=stale_ev.event_id,
                        event_kind=stale_ev.event_kind,
                        event_timestamp_utc=stale_ev.event_timestamp_utc,
                        priority_rank=stale_ev.resolved_priority_rank,
                        sequence_id=stale_ev.sequence_id,
                        clock_before_utc=self._clock.current_utc,
                        clock_after_utc=self._clock.current_utc,
                        status=EventDispatchStatus.CLASSIFIED_STALE_PAST,
                        event_sha256=stale_ev.canonical_sha256(),
                    )
                )
                step_idx += 1

            for dup_id in batch_res.skipped_duplicate_ids:
                orig_ev = event_by_id[dup_id]
                entries.append(
                    ReplayTraceEntry(
                        step_index=step_idx,
                        event_id=orig_ev.event_id,
                        event_kind=orig_ev.event_kind,
                        event_timestamp_utc=orig_ev.event_timestamp_utc,
                        priority_rank=orig_ev.resolved_priority_rank,
                        sequence_id=orig_ev.sequence_id,
                        clock_before_utc=self._clock.current_utc,
                        clock_after_utc=self._clock.current_utc,
                        status=EventDispatchStatus.SKIPPED_DUPLICATE,
                        event_sha256=orig_ev.canonical_sha256(),
                    )
                )
                step_idx += 1

            while not self._queue.is_empty:
                ev = self._queue.pop()
                clock_before: datetime = self._clock.current_utc
                if ev.event_timestamp_utc > self._config.end_utc:
                    skipped_beyond_end_count += 1
                    entries.append(
                        ReplayTraceEntry(
                            step_index=step_idx,
                            event_id=ev.event_id,
                            event_kind=ev.event_kind,
                            event_timestamp_utc=ev.event_timestamp_utc,
                            priority_rank=ev.resolved_priority_rank,
                            sequence_id=ev.sequence_id,
                            clock_before_utc=clock_before,
                            clock_after_utc=clock_before,
                            status=EventDispatchStatus.SKIPPED_BEYOND_END,
                            event_sha256=ev.canonical_sha256(),
                        )
                    )
                    step_idx += 1
                    continue

                if ev.event_id in self._dispatched_event_ids:
                    raise ReplayError(
                        f"Double dispatch blocked for already dispatched event '{ev.event_id}'."
                    )
                self._dispatched_event_ids.add(ev.event_id)

                clock_after = self._clock.advance_to(ev.event_timestamp_utc)
                try:
                    handler(ev, self._causal_view)
                except ReentrantDispatchError:
                    raise
                except Exception as exc:
                    raise EventDispatchError(
                        f"Event handler failed on '{ev.event_id}' at "
                        f"{ev.event_timestamp_utc.isoformat()}: {exc}"
                    ) from exc

                dispatched_count += 1
                entries.append(
                    ReplayTraceEntry(
                        step_index=step_idx,
                        event_id=ev.event_id,
                        event_kind=ev.event_kind,
                        event_timestamp_utc=ev.event_timestamp_utc,
                        priority_rank=ev.resolved_priority_rank,
                        sequence_id=ev.sequence_id,
                        clock_before_utc=clock_before,
                        clock_after_utc=clock_after,
                        status=EventDispatchStatus.DISPATCHED,
                        event_sha256=ev.canonical_sha256(),
                    )
                )
                step_idx += 1

            entries_tuple = tuple(entries)
            trace_sha256 = compute_event_sha256(
                {
                    "run_id": self._config.run_id,
                    "start_utc": self._config.start_utc,
                    "end_utc": self._config.end_utc,
                    "dispatched_count": dispatched_count,
                    "skipped_duplicate_count": len(batch_res.skipped_duplicate_ids),
                    "classified_stale_past_count": len(batch_res.classified_stale_past_ids),
                    "skipped_beyond_end_count": skipped_beyond_end_count,
                    "entries": [e.model_dump(mode="python") for e in entries_tuple],
                }
            )
            return ReplayTrace(
                run_id=self._config.run_id,
                start_utc=self._config.start_utc,
                end_utc=self._config.end_utc,
                dispatched_count=dispatched_count,
                skipped_duplicate_count=len(batch_res.skipped_duplicate_ids),
                classified_stale_past_count=len(batch_res.classified_stale_past_ids),
                skipped_beyond_end_count=skipped_beyond_end_count,
                entries=entries_tuple,
                trace_sha256=trace_sha256,
            )
        finally:
            self._is_dispatching = False

"""Deterministic priority queue enforcing `(timestamp_utc, priority_rank, sequence_id)` order."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from datetime import datetime

from backtesting.events._common import (
    MAX_EVENT_BATCH_SIZE,
    MAX_EVENT_QUEUE_SIZE,
    validate_backtest_int,
    validate_backtest_utc,
)
from backtesting.events.enums import DuplicateEventPolicy, PastEventPolicy
from backtesting.events.exceptions import (
    BacktestResourceLimitError,
    BacktestValidationError,
    ClockRegressionError,
    DuplicateEventError,
    EventQueueError,
    SequenceCollisionError,
)
from backtesting.events.models import QueueBatchResult, SimulationEvent

__all__ = ["DeterministicEventQueue"]


class DeterministicEventQueue:
    """Bounded deterministic min-heap event queue with atomic batch validation.

    Events order strictly on `(event_timestamp_utc, priority_rank, sequence_id)`.
    Because every scheduled event must hold a unique `sequence_id`, heap comparisons
    never compare event instances, object IDs, hash order, or wall-clock time.
    """

    def __init__(
        self,
        *,
        max_capacity: int = MAX_EVENT_QUEUE_SIZE,
        duplicate_policy: DuplicateEventPolicy = DuplicateEventPolicy.REJECT,
        past_event_policy: PastEventPolicy = PastEventPolicy.REJECT,
    ) -> None:
        self._max_capacity = validate_backtest_int(
            max_capacity, "max_capacity", minimum=1, maximum=MAX_EVENT_QUEUE_SIZE
        )
        self._duplicate_policy = duplicate_policy
        self._past_event_policy = past_event_policy
        self._heap: list[tuple[datetime, int, int, SimulationEvent]] = []
        self._seen_event_ids: set[str] = set()
        self._seen_sequence_ids: set[int] = set()
        self._stale_past_events: list[SimulationEvent] = []
        self._auto_seq: int = 0

    @property
    def max_capacity(self) -> int:
        """Return configured maximum concurrent queue depth."""
        return self._max_capacity

    @property
    def duplicate_policy(self) -> DuplicateEventPolicy:
        """Return configured duplicate `event_id` policy."""
        return self._duplicate_policy

    @property
    def past_event_policy(self) -> PastEventPolicy:
        """Return configured policy for events earlier than reference clock."""
        return self._past_event_policy

    @property
    def size(self) -> int:
        """Return current number of pending events in the queue."""
        return len(self._heap)

    @property
    def is_empty(self) -> bool:
        """Return True iff no pending events remain in the queue."""
        return len(self._heap) == 0

    @property
    def stale_past_events(self) -> tuple[SimulationEvent, ...]:
        """Return events classified as stale-past under PastEventPolicy.CLASSIFY_STALE_EVENT."""
        return tuple(self._stale_past_events)

    def next_sequence_id(self) -> int:
        """Allocate next deterministic monotonic sequence_id unused by this queue."""
        while self._auto_seq in self._seen_sequence_ids:
            self._auto_seq += 1
        seq = self._auto_seq
        self._auto_seq += 1
        return seq

    def push(
        self,
        event: SimulationEvent,
        *,
        reference_clock_utc: datetime | None = None,
    ) -> QueueBatchResult:
        """Validate and enqueue a single event atomically."""
        return self.push_batch((event,), reference_clock_utc=reference_clock_utc)

    def push_batch(
        self,
        events: Sequence[SimulationEvent],
        *,
        reference_clock_utc: datetime | None = None,
    ) -> QueueBatchResult:
        """Validate full event batch before mutating queue state (atomic all-or-nothing)."""
        if isinstance(events, (str, bytes, bytearray)) or not isinstance(events, Sequence):
            raise BacktestValidationError("events must be a Sequence of SimulationEvent.")
        if len(events) > MAX_EVENT_BATCH_SIZE:
            raise BacktestResourceLimitError(
                f"Batch size ({len(events)}) exceeds MAX_EVENT_BATCH_SIZE ({MAX_EVENT_BATCH_SIZE})."
            )
        ref_clock = (
            validate_backtest_utc(reference_clock_utc, "reference_clock_utc")
            if reference_clock_utc is not None
            else None
        )

        to_enqueue: list[tuple[datetime, int, int, SimulationEvent]] = []
        to_mark_stale: list[SimulationEvent] = []
        batch_event_ids: set[str] = set()
        batch_sequence_ids: set[int] = set()
        skipped_dups: list[str] = []
        stale_past_ids: list[str] = []

        for idx, ev in enumerate(events):
            if not isinstance(ev, SimulationEvent):
                raise BacktestValidationError(
                    f"events[{idx}] must be SimulationEvent, got {type(ev).__name__}."
                )
            if ev.event_id in self._seen_event_ids or ev.event_id in batch_event_ids:
                if self._duplicate_policy == DuplicateEventPolicy.REJECT:
                    raise DuplicateEventError(f"Duplicate event_id rejected: '{ev.event_id}'.")
                skipped_dups.append(ev.event_id)
                continue

            if ev.sequence_id in self._seen_sequence_ids or ev.sequence_id in batch_sequence_ids:
                raise SequenceCollisionError(
                    f"Sequence ID collision rejected for sequence_id={ev.sequence_id} "
                    f"(event_id='{ev.event_id}')."
                )

            batch_event_ids.add(ev.event_id)
            batch_sequence_ids.add(ev.sequence_id)

            if ref_clock is not None and ev.event_timestamp_utc < ref_clock:
                if self._past_event_policy == PastEventPolicy.REJECT:
                    raise ClockRegressionError(
                        f"Past event '{ev.event_id}' at {ev.event_timestamp_utc.isoformat()} "
                        f"precedes reference clock {ref_clock.isoformat()}."
                    )
                stale_past_ids.append(ev.event_id)
                to_mark_stale.append(ev)
                continue

            rank = ev.resolved_priority_rank
            to_enqueue.append((ev.event_timestamp_utc, rank, ev.sequence_id, ev))

        if len(self._heap) + len(to_enqueue) > self._max_capacity:
            raise BacktestResourceLimitError(
                f"Queue capacity exceeded: current={len(self._heap)} + "
                f"incoming={len(to_enqueue)} > max_capacity={self._max_capacity}."
            )

        # Atomic commit: only mutate state after every check across the batch succeeds
        self._seen_event_ids.update(batch_event_ids)
        self._seen_sequence_ids.update(batch_sequence_ids)
        self._stale_past_events.extend(to_mark_stale)
        for item in to_enqueue:
            heapq.heappush(self._heap, item)

        return QueueBatchResult(
            submitted_count=len(events),
            enqueued_count=len(to_enqueue),
            skipped_duplicate_ids=tuple(skipped_dups),
            classified_stale_past_ids=tuple(stale_past_ids),
        )

    def peek(self) -> SimulationEvent | None:
        """Return next event without removing it, or None if queue is empty."""
        if not self._heap:
            return None
        return self._heap[0][3]

    def pop(self) -> SimulationEvent:
        """Remove and return lowest `(timestamp_utc, priority_rank, sequence_id)` event."""
        if not self._heap:
            raise EventQueueError("Cannot pop from empty DeterministicEventQueue.")
        return heapq.heappop(self._heap)[3]

    def drain_ordered(self) -> tuple[SimulationEvent, ...]:
        """Pop all remaining events in strict deterministic priority order."""
        items: list[SimulationEvent] = []
        while self._heap:
            items.append(heapq.heappop(self._heap)[3])
        return tuple(items)

    def reset(self) -> None:
        """Deterministically clear all queued items and deduplication state."""
        self._heap.clear()
        self._seen_event_ids.clear()
        self._seen_sequence_ids.clear()
        self._stale_past_events.clear()
        self._auto_seq = 0

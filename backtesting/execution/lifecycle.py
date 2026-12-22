"""Deterministic finite state machine & cancel/fill race tracker for simulated orders."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from backtesting.execution._common import (
    MAX_FILLS_PER_ORDER,
    MAX_ORDER_EVENTS_IN_LEDGER,
    isolated_execution_decimal_context,
    validate_execution_utc,
)
from backtesting.execution.enums import (
    CancelFillRacePolicy,
    ExecutionProvenanceFlag,
    OrderRejectionReason,
    OrderStatus,
    TimeInForce,
)
from backtesting.execution.exceptions import (
    ExecutionCausalityError,
    ExecutionResourceLimitError,
    ExecutionValidationError,
    OrderStateTransitionError,
)
from backtesting.execution.models import (
    CancelOrderRequest,
    ExecutionPolicyConfig,
    FillRecord,
    LatencyModelConfig,
    OrderLifecycleEvent,
    OrderRequest,
    OrderStateSnapshot,
)

__all__ = [
    "TERMINAL_ORDER_STATUSES",
    "VALID_ORDER_TRANSITIONS",
    "ExecutionOrderTracker",
]

_ZERO = Decimal("0")

TERMINAL_ORDER_STATUSES: frozenset[OrderStatus] = frozenset(
    {
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
        OrderStatus.EXPIRED,
        OrderStatus.REJECTED,
    }
)

VALID_ORDER_TRANSITIONS: dict[OrderStatus, frozenset[OrderStatus]] = {
    OrderStatus.CREATED: frozenset(
        {
            OrderStatus.SUBMITTED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
        }
    ),
    OrderStatus.SUBMITTED: frozenset(
        {
            OrderStatus.ACCEPTED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
        }
    ),
    OrderStatus.ACCEPTED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCEL_PENDING,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
        }
    ),
    OrderStatus.PARTIALLY_FILLED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCEL_PENDING,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
        }
    ),
    OrderStatus.CANCEL_PENDING: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
        }
    ),
    OrderStatus.FILLED: frozenset(),
    OrderStatus.CANCELLED: frozenset(),
    OrderStatus.EXPIRED: frozenset(),
    OrderStatus.REJECTED: frozenset(),
}


class ExecutionOrderTracker:
    """Mutable causal state tracker enforcing strict order lifecycle & anti-overfill guards."""

    def __init__(self, order: OrderRequest, latency: LatencyModelConfig) -> None:
        if not isinstance(order, OrderRequest):
            raise ExecutionValidationError("order must be an OrderRequest.")
        if not isinstance(latency, LatencyModelConfig):
            raise ExecutionValidationError("latency must be a LatencyModelConfig.")
        self._order = order
        self._latency = latency
        submitted, accepted, eligible = latency.compute_timeline(order.decision_timestamp_utc)
        self._submitted_at_utc = submitted
        self._accepted_at_utc = accepted
        self._eligible_execution_at_utc = eligible
        self._status = OrderStatus.CREATED
        self._terminal_at_utc: datetime | None = None
        self._requested_quantity = order.quantity
        self._cumulative_filled_quantity = _ZERO
        self._remaining_quantity = order.quantity
        self._cumulative_notional_unit = _ZERO
        self._fills: list[FillRecord] = []
        self._seen_fill_ids: set[str] = set()
        self._transitions: list[OrderLifecycleEvent] = [
            OrderLifecycleEvent(
                event_index=0,
                order_id=order.order_id,
                from_status=None,
                to_status=OrderStatus.CREATED,
                timestamp_utc=order.decision_timestamp_utc,
            )
        ]
        self._rejection_reason: OrderRejectionReason | None = None
        self._flags: list[ExecutionProvenanceFlag] = []
        self._cancel_request: CancelOrderRequest | None = None

    @property
    def order(self) -> OrderRequest:
        """Return immutable order request."""
        return self._order

    @property
    def status(self) -> OrderStatus:
        """Return current lifecycle state."""
        return self._status

    @property
    def is_terminal(self) -> bool:
        """Return True iff order reached FILLED, CANCELLED, EXPIRED, or REJECTED."""
        return self._status in TERMINAL_ORDER_STATUSES

    @property
    def submitted_at_utc(self) -> datetime:
        """Return deterministic submission UTC timestamp."""
        return self._submitted_at_utc

    @property
    def accepted_at_utc(self) -> datetime:
        """Return deterministic exchange-acceptance UTC timestamp."""
        return self._accepted_at_utc

    @property
    def eligible_execution_at_utc(self) -> datetime:
        """Return earliest UTC timestamp when market matching is causal."""
        return self._eligible_execution_at_utc

    @property
    def remaining_quantity(self) -> Decimal:
        """Return remaining unfilled contract quantity."""
        return self._remaining_quantity

    @property
    def cumulative_filled_quantity(self) -> Decimal:
        """Return cumulative filled contract quantity."""
        return self._cumulative_filled_quantity

    @property
    def cumulative_brokerage_charged(self) -> Decimal:
        """Return total brokerage charged across accepted fills so far."""
        with isolated_execution_decimal_context():
            return sum((f.fee_breakdown.brokerage for f in self._fills), _ZERO)

    @property
    def fills(self) -> tuple[FillRecord, ...]:
        """Return immutable tuple of executed fills in chronological order."""
        return tuple(self._fills)

    @property
    def cancel_request(self) -> CancelOrderRequest | None:
        """Return registered cancellation instruction if present."""
        return self._cancel_request

    def _add_flag(self, flag: ExecutionProvenanceFlag) -> None:
        if flag not in self._flags:
            self._flags.append(flag)

    def _append_transition(
        self,
        to_status: OrderStatus,
        timestamp_utc: datetime,
        *,
        reason: str | None = None,
        fill_id: str | None = None,
    ) -> None:
        if self._status in TERMINAL_ORDER_STATUSES:
            raise OrderStateTransitionError(
                f"Cannot transition terminal order '{self._order.order_id}' "
                f"from {self._status.value} to {to_status.value}."
            )
        allowed = VALID_ORDER_TRANSITIONS.get(self._status, frozenset())
        if to_status not in allowed:
            raise OrderStateTransitionError(
                f"Illegal order state transition on '{self._order.order_id}': "
                f"{self._status.value} -> {to_status.value}."
            )
        clean_ts = validate_execution_utc(timestamp_utc, "transition_timestamp_utc")
        last_ts = self._transitions[-1].timestamp_utc
        if clean_ts < last_ts:
            raise OrderStateTransitionError(
                f"Order '{self._order.order_id}' transition timestamp ({clean_ts.isoformat()}) "
                f"precedes previous lifecycle event ({last_ts.isoformat()})."
            )
        if len(self._transitions) >= MAX_ORDER_EVENTS_IN_LEDGER:
            raise ExecutionResourceLimitError(
                f"Order '{self._order.order_id}' lifecycle transitions exceed limit "
                f"({MAX_ORDER_EVENTS_IN_LEDGER})."
            )
        from_st = self._status
        self._transitions.append(
            OrderLifecycleEvent(
                event_index=len(self._transitions),
                order_id=self._order.order_id,
                from_status=from_st,
                to_status=to_status,
                timestamp_utc=clean_ts,
                reason=reason,
                fill_id=fill_id,
            )
        )
        self._status = to_status
        if to_status in TERMINAL_ORDER_STATUSES:
            self._terminal_at_utc = clean_ts

    def submit_and_accept(self) -> None:
        """Advance newly CREATED order cleanly through SUBMITTED -> ACCEPTED latency steps."""
        if self._status == OrderStatus.CREATED:
            self._append_transition(OrderStatus.SUBMITTED, self._submitted_at_utc)
        if self._status == OrderStatus.SUBMITTED:
            self._append_transition(OrderStatus.ACCEPTED, self._accepted_at_utc)

    def register_cancel(self, cancel_request: CancelOrderRequest) -> None:
        """Register an explicit user/system cancellation instruction."""
        if not isinstance(cancel_request, CancelOrderRequest):
            raise ExecutionValidationError("cancel_request must be CancelOrderRequest.")
        if cancel_request.order_id != self._order.order_id:
            raise OrderStateTransitionError(
                f"Cancel request order_id '{cancel_request.order_id}' disagrees with "
                f"'{self._order.order_id}'."
            )
        if self._status in TERMINAL_ORDER_STATUSES:
            raise OrderStateTransitionError(
                f"Cannot cancel order '{self._order.order_id}' in terminal state "
                f"{self._status.value}."
            )
        if self._cancel_request is not None:
            raise OrderStateTransitionError(
                f"Order '{self._order.order_id}' already has an active cancellation request."
            )
        if cancel_request.requested_at_utc < self._order.decision_timestamp_utc:
            raise OrderStateTransitionError(
                "Cancellation cannot be requested prior to order decision_timestamp_utc."
            )
        self._cancel_request = cancel_request
        last_ts = self._transitions[-1].timestamp_utc
        req_ts = max(last_ts, cancel_request.requested_at_utc)
        eff_ts = max(req_ts, cancel_request.effective_cancel_utc)
        if eff_ts == req_ts and cancel_request.cancel_latency_ms == 0:
            if self._status in {OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED}:
                self._append_transition(
                    OrderStatus.CANCEL_PENDING,
                    req_ts,
                    reason=cancel_request.reason or "CANCEL_REQUESTED",
                )
        elif self._status in {OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED}:
            self._append_transition(
                OrderStatus.CANCEL_PENDING,
                req_ts,
                reason=cancel_request.reason or "CANCEL_PENDING",
            )

    def cancel_immediately(self, timestamp_utc: datetime, *, reason: str = "CANCELLED") -> None:
        """Transition active/partial/pending order to terminal CANCELLED."""
        if self._status == OrderStatus.CANCELLED:
            return
        if self._status in TERMINAL_ORDER_STATUSES:
            raise OrderStateTransitionError(
                f"Cannot cancel terminal order '{self._order.order_id}' ({self._status.value})."
            )
        last_ts = self._transitions[-1].timestamp_utc
        ts = max(last_ts, validate_execution_utc(timestamp_utc, "timestamp_utc"))
        if self._remaining_quantity > _ZERO and self._cumulative_filled_quantity > _ZERO:
            self._add_flag(ExecutionProvenanceFlag.PARTIAL_FILL_UNFILLED_REMAINDER)
        self._add_flag(ExecutionProvenanceFlag.ORDER_CANCELLED)
        self._append_transition(OrderStatus.CANCELLED, ts, reason=reason)

    def expire(self, timestamp_utc: datetime, *, reason: str = "EXPIRED") -> None:
        """Transition non-terminal order cleanly to terminal EXPIRED."""
        if self._status == OrderStatus.EXPIRED:
            return
        if self._status in TERMINAL_ORDER_STATUSES:
            raise OrderStateTransitionError(
                f"Cannot expire terminal order '{self._order.order_id}' ({self._status.value})."
            )
        last_ts = self._transitions[-1].timestamp_utc
        ts = max(last_ts, validate_execution_utc(timestamp_utc, "timestamp_utc"))
        if self._remaining_quantity > _ZERO and self._cumulative_filled_quantity > _ZERO:
            self._add_flag(ExecutionProvenanceFlag.PARTIAL_FILL_UNFILLED_REMAINDER)
        self._add_flag(ExecutionProvenanceFlag.ORDER_EXPIRED)
        self._append_transition(OrderStatus.EXPIRED, ts, reason=reason)

    def reject(
        self,
        reason: OrderRejectionReason,
        timestamp_utc: datetime,
        *,
        flags: Sequence[ExecutionProvenanceFlag] = (),
    ) -> None:
        """Reject an unfilled order cleanly with mandatory reason code."""
        if self._status in TERMINAL_ORDER_STATUSES:
            raise OrderStateTransitionError(
                f"Cannot reject terminal order '{self._order.order_id}' ({self._status.value})."
            )
        if self._cumulative_filled_quantity > _ZERO:
            raise OrderStateTransitionError(
                f"Cannot mark partially filled order '{self._order.order_id}' as REJECTED; "
                "partial fills must preserve executed history and cancel/expire remainder."
            )
        last_ts = self._transitions[-1].timestamp_utc
        ts = max(last_ts, validate_execution_utc(timestamp_utc, "timestamp_utc"))
        self._rejection_reason = reason
        for flag in flags:
            self._add_flag(flag)
        self._add_flag(ExecutionProvenanceFlag.ORDER_REJECTED)
        self._append_transition(OrderStatus.REJECTED, ts, reason=reason.value)

    def resolve_before_fill(
        self,
        check_utc: datetime,
        policy: ExecutionPolicyConfig,
    ) -> tuple[bool, OrderStatus | None]:
        """Resolve latency, expiry, and simultaneous cancel-vs-fill race prior to matching."""
        clean_check = validate_execution_utc(check_utc, "check_utc")
        if self.is_terminal:
            return False, self._status
        if self._status in {OrderStatus.CREATED, OrderStatus.SUBMITTED}:
            raise OrderStateTransitionError(
                f"Order '{self._order.order_id}' must be ACCEPTED before execution matching."
            )
        if clean_check < self._eligible_execution_at_utc:
            raise ExecutionCausalityError(
                f"Order '{self._order.order_id}' evaluated at {clean_check.isoformat()} prior to "
                f"eligible_execution_at_utc ({self._eligible_execution_at_utc.isoformat()})."
            )

        eff_cancel = (
            self._cancel_request.effective_cancel_utc if self._cancel_request is not None else None
        )
        eff_expire = self._order.expires_at_utc

        # If both cancel and expiry precede or touch check_utc, resolve whichever occurs earlier.
        if (
            eff_cancel is not None
            and eff_cancel < clean_check
            and (eff_expire is None or eff_cancel <= eff_expire)
        ):
            self.cancel_immediately(
                eff_cancel,
                reason=self._cancel_request.reason or "CANCELLED_BEFORE_FILL"
                if self._cancel_request is not None
                else "CANCELLED_BEFORE_FILL",
            )
            return False, OrderStatus.CANCELLED

        if eff_expire is not None and eff_expire < clean_check:
            self.expire(eff_expire, reason="ORDER_TTL_EXPIRED")
            return False, OrderStatus.EXPIRED

        if eff_cancel is not None and eff_cancel == clean_check:
            if policy.cancel_fill_race_policy == CancelFillRacePolicy.CANCEL_WINS:
                self.cancel_immediately(eff_cancel, reason="SIMULTANEOUS_CANCEL_WINS")
                return False, OrderStatus.CANCELLED
            return True, None

        if eff_expire is not None and eff_expire == clean_check:
            self.expire(eff_expire, reason="ORDER_EXPIRED_AT_CHECK")
            return False, OrderStatus.EXPIRED

        return True, None

    def apply_fill(self, fill: FillRecord) -> None:
        """Apply a validated execution fill deterministically without duplicate/overfill."""
        if not isinstance(fill, FillRecord):
            raise ExecutionValidationError("fill must be a FillRecord.")
        if self.is_terminal:
            raise OrderStateTransitionError(
                f"Cannot fill terminal order '{self._order.order_id}' ({self._status.value})."
            )
        if self._status in {OrderStatus.CREATED, OrderStatus.SUBMITTED}:
            raise OrderStateTransitionError(
                f"Order '{self._order.order_id}' cannot fill before ACCEPTED state."
            )
        if fill.order_id != self._order.order_id:
            raise OrderStateTransitionError(
                f"Fill '{fill.fill_id}' targets '{fill.order_id}', expected "
                f"'{self._order.order_id}'."
            )
        if fill.fill_id in self._seen_fill_ids:
            raise OrderStateTransitionError(
                f"Duplicate fill_id '{fill.fill_id}' rejected on order '{self._order.order_id}'."
            )
        if fill.executed_at_utc < self._eligible_execution_at_utc:
            raise ExecutionCausalityError(
                f"Fill '{fill.fill_id}' timestamp ({fill.executed_at_utc.isoformat()}) precedes "
                f"eligible_execution_at_utc ({self._eligible_execution_at_utc.isoformat()})."
            )
        if len(self._fills) >= MAX_FILLS_PER_ORDER:
            raise ExecutionResourceLimitError(
                f"Order '{self._order.order_id}' exceeds MAX_FILLS_PER_ORDER "
                f"({MAX_FILLS_PER_ORDER})."
            )

        with isolated_execution_decimal_context():
            if fill.filled_quantity > self._remaining_quantity:
                raise OrderStateTransitionError(
                    f"Overfill rejected on '{self._order.order_id}': fill qty "
                    f"({fill.filled_quantity}) > remaining ({self._remaining_quantity})."
                )
            if (
                self._order.time_in_force == TimeInForce.FOK
                and fill.filled_quantity < self._remaining_quantity
            ):
                raise OrderStateTransitionError(
                    f"FOK order '{self._order.order_id}' cannot apply partial fill "
                    f"({fill.filled_quantity} < {self._remaining_quantity})."
                )
            self._cumulative_filled_quantity += fill.filled_quantity
            self._remaining_quantity = self._requested_quantity - self._cumulative_filled_quantity
            self._cumulative_notional_unit += fill.fill_price * fill.filled_quantity

        self._seen_fill_ids.add(fill.fill_id)
        self._fills.append(fill)
        for flag in fill.provenance_flags:
            self._add_flag(flag)

        next_status = (
            OrderStatus.FILLED
            if self._remaining_quantity == _ZERO
            else OrderStatus.PARTIALLY_FILLED
        )
        self._append_transition(
            next_status,
            fill.executed_at_utc,
            reason="FILLED" if next_status == OrderStatus.FILLED else "PARTIAL_FILL",
            fill_id=fill.fill_id,
        )

    def finalize_post_fill(
        self,
        check_utc: datetime,
        policy: ExecutionPolicyConfig,
    ) -> None:
        """Enforce IOC remainder cancellation or simultaneous FILL_IF_ELIGIBLE post-cancel."""
        if self.is_terminal:
            return
        if self._order.time_in_force == TimeInForce.IOC and self._remaining_quantity > _ZERO:
            self.cancel_immediately(check_utc, reason="IOC_UNFILLED_REMAINDER_CANCELLED")
            return
        if (
            self._cancel_request is not None
            and self._cancel_request.effective_cancel_utc <= check_utc
            and policy.cancel_fill_race_policy == CancelFillRacePolicy.FILL_IF_ELIGIBLE
        ):
            self.cancel_immediately(
                self._cancel_request.effective_cancel_utc,
                reason="SIMULTANEOUS_CANCEL_AFTER_FILL",
            )

    def snapshot(self) -> OrderStateSnapshot:
        """Return immutable validated `OrderStateSnapshot` reflecting full state & history."""
        with isolated_execution_decimal_context():
            avg_px = (
                self._cumulative_notional_unit / self._cumulative_filled_quantity
                if self._cumulative_filled_quantity > _ZERO
                else None
            )
        return OrderStateSnapshot(
            order=self._order,
            status=self._status,
            submitted_at_utc=(
                self._submitted_at_utc
                if len(self._transitions) > 1 or self._status not in {OrderStatus.CREATED}
                else None
            ),
            accepted_at_utc=(
                self._accepted_at_utc
                if any(t.to_status == OrderStatus.ACCEPTED for t in self._transitions)
                else None
            ),
            eligible_execution_at_utc=self._eligible_execution_at_utc,
            terminal_at_utc=self._terminal_at_utc,
            requested_quantity=self._requested_quantity,
            cumulative_filled_quantity=self._cumulative_filled_quantity,
            remaining_quantity=self._remaining_quantity,
            average_fill_price=avg_px,
            fills=tuple(self._fills),
            transitions=tuple(self._transitions),
            rejection_reason=self._rejection_reason,
            provenance_flags=tuple(self._flags),
            cancel_request=self._cancel_request,
        )

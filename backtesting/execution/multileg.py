"""Multi-leg option package execution engine with ratio & legging exposure analytics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from backtesting.events.causal_view import CausalDataView
from backtesting.execution._common import (
    MAX_ORDERS_PER_PACKAGE,
    compute_execution_sha256,
    isolated_execution_decimal_context,
    validate_execution_bool,
    validate_execution_currency,
    validate_execution_id,
    validate_execution_int,
    validate_execution_non_negative_decimal,
    validate_execution_positive_decimal,
    validate_execution_utc,
)
from backtesting.execution.enums import (
    ExecutionProvenanceFlag,
    MultiLegExecutionMode,
    OrderPositionIntent,
    OrderRejectionReason,
    OrderSide,
    OrderStatus,
    OrderType,
    SequentialLegOrdering,
    SimultaneousFillPolicy,
    TimeInForce,
    UnhedgedExposureStatus,
)
from backtesting.execution.exceptions import (
    ExecutionCausalityError,
    ExecutionResourceLimitError,
    ExecutionValidationError,
    MultiLegExecutionError,
)
from backtesting.execution.fees import VersionedFeeSchedule
from backtesting.execution.liquidity import evaluate_quote_liquidity
from backtesting.execution.models import ExecutionReport, OrderRequest
from backtesting.execution.simulator import HistoricalExecutionSimulator
from core.enums import PositionDirection
from core.models.strategy import Strategy
from market_data.historical.enums import HistoricalDataGrade

__all__ = [
    "LegExecutionOutcome",
    "MultiLegExecutionResult",
    "MultiLegOrderPackageRequest",
    "UnhedgedExposureRecord",
    "build_multileg_package_from_strategy",
    "execute_multileg_package",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_MAX_INTER_LEG_DELAY_MS: int = 3_600_000


def _validate_enum_field[EnumT: Enum](
    value: object, enum_cls: type[EnumT], field_name: str
) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = validate_execution_id(value, field_name).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise ExecutionValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise ExecutionValidationError(f"{field_name} must be a {enum_cls.__name__} enum or string.")


class MultiLegOrderPackageRequest(BaseModel):
    """Immutable multi-leg execution package specifying mode, leg ordering, and timing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    package_id: str
    execution_mode: MultiLegExecutionMode
    orders: tuple[OrderRequest, ...]
    sequential_ordering: SequentialLegOrdering = SequentialLegOrdering.LONG_HEDGE_FIRST
    inter_leg_delay_ms: int = 0
    simultaneous_policy: SimultaneousFillPolicy = SimultaneousFillPolicy.ALL_OR_NONE
    currency: str

    @field_validator("package_id", mode="before")
    @classmethod
    def _val_pid(cls, value: object) -> str:
        return validate_execution_id(value, "package_id")

    @field_validator("execution_mode", mode="before")
    @classmethod
    def _val_mode(cls, value: object) -> MultiLegExecutionMode:
        return _validate_enum_field(value, MultiLegExecutionMode, "execution_mode")

    @field_validator("sequential_ordering", mode="before")
    @classmethod
    def _val_seq_ord(cls, value: object) -> SequentialLegOrdering:
        return _validate_enum_field(value, SequentialLegOrdering, "sequential_ordering")

    @field_validator("simultaneous_policy", mode="before")
    @classmethod
    def _val_sim_pol(cls, value: object) -> SimultaneousFillPolicy:
        return _validate_enum_field(value, SimultaneousFillPolicy, "simultaneous_policy")

    @field_validator("inter_leg_delay_ms", mode="before")
    @classmethod
    def _val_delay(cls, value: object) -> int:
        return validate_execution_int(
            value, "inter_leg_delay_ms", minimum=0, maximum=_MAX_INTER_LEG_DELAY_MS
        )

    @field_validator("currency", mode="before")
    @classmethod
    def _val_ccy(cls, value: object) -> str:
        return validate_execution_currency(value, "currency")

    @field_validator("orders", mode="before")
    @classmethod
    def _val_orders(cls, value: object) -> tuple[object, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise MultiLegExecutionError("orders must be a sequence of OrderRequest objects.")
        if not value:
            raise MultiLegExecutionError("MultiLegOrderPackageRequest requires at least one leg.")
        if len(value) > MAX_ORDERS_PER_PACKAGE:
            raise ExecutionResourceLimitError(
                f"Package leg count ({len(value)}) exceeds MAX_ORDERS_PER_PACKAGE "
                f"({MAX_ORDERS_PER_PACKAGE})."
            )
        return tuple(value)

    @model_validator(mode="after")
    def _validate_package_invariants(self) -> MultiLegOrderPackageRequest:
        seen_oids: set[str] = set()
        for idx, order in enumerate(self.orders):
            if order.order_id in seen_oids:
                raise MultiLegExecutionError(
                    f"Duplicate order_id '{order.order_id}' inside package '{self.package_id}'."
                )
            seen_oids.add(order.order_id)
            if order.currency != self.currency:
                raise MultiLegExecutionError(
                    f"Leg {idx} currency '{order.currency}' disagrees with package "
                    f"'{self.currency}'."
                )
            if order.parent_package_id is not None and order.parent_package_id != self.package_id:
                raise MultiLegExecutionError(
                    f"Leg {idx} parent_package_id '{order.parent_package_id}' disagrees with "
                    f"'{self.package_id}'."
                )
        return self


class LegExecutionOutcome(BaseModel):
    """Per-leg outcome summary pairing requested leg order, execution sequence, and report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_leg_position: int
    execution_sequence_step: int
    scheduled_exec_utc: datetime
    order_id: str
    canonical_instrument_id: str
    side: OrderSide
    requested_quantity: Decimal
    filled_quantity: Decimal
    unfilled_quantity: Decimal
    report: ExecutionReport

    @field_validator("original_leg_position", "execution_sequence_step", mode="before")
    @classmethod
    def _val_ints(cls, value: object, info: Any) -> int:
        return validate_execution_int(value, str(info.field_name), minimum=0, maximum=1_000)

    @field_validator("scheduled_exec_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return validate_execution_utc(value, "scheduled_exec_utc")

    @field_validator("order_id", "canonical_instrument_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return validate_execution_id(value, str(info.field_name))

    @field_validator("side", mode="before")
    @classmethod
    def _val_side(cls, value: object) -> OrderSide:
        return _validate_enum_field(value, OrderSide, "side")

    @field_validator("requested_quantity", mode="before")
    @classmethod
    def _val_req(cls, value: object) -> Decimal:
        return validate_execution_positive_decimal(value, "requested_quantity")

    @field_validator("filled_quantity", "unfilled_quantity", mode="before")
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))


class UnhedgedExposureRecord(BaseModel):
    """Explicit exposure diagnostic capturing unfilled legs or asymmetric package legging."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: UnhedgedExposureStatus
    filled_leg_ids: tuple[str, ...]
    unfilled_or_partial_leg_ids: tuple[str, ...]
    net_filled_buy_contracts: Decimal
    net_filled_sell_contracts: Decimal
    exposure_window_start_utc: datetime | None = None
    exposure_window_end_utc: datetime | None = None
    description: str

    @field_validator("status", mode="before")
    @classmethod
    def _val_status(cls, value: object) -> UnhedgedExposureStatus:
        return _validate_enum_field(value, UnhedgedExposureStatus, "status")

    @field_validator("net_filled_buy_contracts", "net_filled_sell_contracts", mode="before")
    @classmethod
    def _val_counts(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("exposure_window_start_utc", "exposure_window_end_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_execution_utc(value, str(info.field_name))

    @field_validator("description", mode="before")
    @classmethod
    def _val_desc(cls, value: object) -> str:
        return validate_execution_id(value, "description", max_length=512)


class MultiLegExecutionResult(BaseModel):
    """Complete immutable multi-leg simulation report including legging & ratio diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    package_id: str
    execution_mode: MultiLegExecutionMode
    leg_outcomes: tuple[LegExecutionOutcome, ...]
    package_completion_ratio: Decimal
    is_fully_filled: bool
    is_ratio_preserved: bool
    unhedged_exposure: UnhedgedExposureRecord
    total_gross_buy_notional: Decimal
    total_gross_sell_notional: Decimal
    total_fees: Decimal
    total_net_cash_impact: Decimal
    warnings: tuple[str, ...] = ()
    package_sha256: str

    @field_validator("package_id", mode="before")
    @classmethod
    def _val_pid(cls, value: object) -> str:
        return validate_execution_id(value, "package_id")

    @field_validator("execution_mode", mode="before")
    @classmethod
    def _val_mode(cls, value: object) -> MultiLegExecutionMode:
        return _validate_enum_field(value, MultiLegExecutionMode, "execution_mode")

    @field_validator(
        "package_completion_ratio",
        "total_gross_buy_notional",
        "total_gross_sell_notional",
        "total_fees",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("is_fully_filled", "is_ratio_preserved", mode="before")
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_execution_bool(value, str(info.field_name))


def build_multileg_package_from_strategy(
    *,
    strategy: Strategy,
    package_id: str,
    contract_to_canonical_id: Mapping[str, str],
    execution_mode: MultiLegExecutionMode,
    decision_timestamp_utc: datetime,
    order_type: OrderType = OrderType.MARKET,
    time_in_force: TimeInForce = TimeInForce.DAY,
    limit_prices: Mapping[str, Decimal] | None = None,
    sequential_ordering: SequentialLegOrdering = SequentialLegOrdering.LONG_HEDGE_FIRST,
    inter_leg_delay_ms: int = 0,
    simultaneous_policy: SimultaneousFillPolicy = SimultaneousFillPolicy.ALL_OR_NONE,
    position_intent: OrderPositionIntent = OrderPositionIntent.OPEN,
) -> MultiLegOrderPackageRequest:
    """Convert an immutable Phase 3 `Strategy` into a validated multi-leg order package."""
    if not isinstance(strategy, Strategy):
        raise MultiLegExecutionError("strategy must be a core Strategy instance.")
    orders: list[OrderRequest] = []
    for idx, leg in enumerate(strategy.legs):
        cid = leg.contract.contract_id
        canonical_id = contract_to_canonical_id.get(cid)
        if canonical_id is None:
            raise MultiLegExecutionError(
                f"Missing canonical_instrument_id mapping for strategy leg contract '{cid}'."
            )
        side = OrderSide.BUY if leg.direction == PositionDirection.LONG else OrderSide.SELL
        limit_px = limit_prices.get(cid) if limit_prices is not None else None
        orders.append(
            OrderRequest(
                order_id=f"{package_id}_leg_{idx}",
                parent_package_id=package_id,
                leg_index=idx,
                canonical_instrument_id=canonical_id,
                side=side,
                order_type=order_type,
                time_in_force=time_in_force,
                quantity=leg.quantity,
                limit_price=limit_px,
                decision_timestamp_utc=decision_timestamp_utc,
                position_intent=position_intent,
                currency=leg.contract.currency,
            )
        )
    return MultiLegOrderPackageRequest(
        package_id=package_id,
        execution_mode=execution_mode,
        orders=tuple(orders),
        sequential_ordering=sequential_ordering,
        inter_leg_delay_ms=inter_leg_delay_ms,
        simultaneous_policy=simultaneous_policy,
        currency=strategy.currency,
    )


def _compute_ratio_units(orders: Sequence[OrderRequest]) -> tuple[int, tuple[int, ...]]:
    int_qtys: list[int] = []
    for order in orders:
        if order.quantity != order.quantity.to_integral_value():
            raise MultiLegExecutionError(
                f"SIMULTANEOUS_PACKAGE ratio matching requires integral leg quantities; "
                f"got {order.quantity} on '{order.order_id}'."
            )
        int_qtys.append(int(order.quantity))
    g = int_qtys[0]
    for val in int_qtys[1:]:
        g = math.gcd(g, val)
    return g, tuple(q // g for q in int_qtys)


def _check_leg_ratios_preserved(
    *,
    requested_orders: Sequence[OrderRequest],
    filled_quantities: Sequence[Decimal],
) -> tuple[bool, Decimal]:
    """Return `(is_ratio_preserved, completion_ratio)` across exact filled quantities."""
    with isolated_execution_decimal_context():
        total_req = sum((o.quantity for o in requested_orders), _ZERO)
        total_fill = sum(filled_quantities, _ZERO)
        completion = total_fill / total_req if total_req > _ZERO else _ZERO
        if total_fill == _ZERO:
            return False, completion
        first_fill = filled_quantities[0]
        first_req = requested_orders[0].quantity
        preserved = all(
            f * first_req == first_fill * o.quantity
            for f, o in zip(filled_quantities, requested_orders, strict=True)
        )
        return preserved, completion


def _build_rejected_leg_outcome(
    *,
    simulator: HistoricalExecutionSimulator,
    order: OrderRequest,
    orig_pos: int,
    step_idx: int,
    exec_utc: datetime,
    reason: OrderRejectionReason,
    causal_view: CausalDataView,
    fee_schedule: VersionedFeeSchedule | None,
) -> LegExecutionOutcome:
    # Probe causal rejection or synthesize clean zero-fill report at exec_utc
    probe_report = simulator.simulate_order(
        order=order,
        causal_view=causal_view,
        eval_timestamps_utc=(exec_utc,),
        fee_schedule=fee_schedule,
    )
    if not probe_report.fills and probe_report.order_state.status == OrderStatus.REJECTED:
        report = probe_report
    else:
        from backtesting.execution.lifecycle import ExecutionOrderTracker

        tracker = ExecutionOrderTracker(order, simulator.policy.latency)
        tracker.submit_and_accept()
        tracker.reject(reason, exec_utc, flags=(ExecutionProvenanceFlag.ORDER_REJECTED,))
        snap = tracker.snapshot()
        digest = compute_execution_sha256({"order_state": snap, "reason": reason.value})
        report = ExecutionReport(
            order_state=snap,
            fills=(),
            total_gross_notional=_ZERO,
            total_fees=_ZERO,
            total_net_cash_impact=_ZERO,
            total_slippage_and_impact_cost=_ZERO,
            warnings=(f"Package leg '{order.order_id}' aborted: {reason.value}.",),
            emitted_events=(),
            report_sha256=digest,
        )
    return LegExecutionOutcome(
        original_leg_position=orig_pos,
        execution_sequence_step=step_idx,
        scheduled_exec_utc=exec_utc,
        order_id=order.order_id,
        canonical_instrument_id=order.canonical_instrument_id,
        side=order.side,
        requested_quantity=order.quantity,
        filled_quantity=_ZERO,
        unfilled_quantity=order.quantity,
        report=report,
    )


def _sequential_sort_key(
    *,
    ordering: SequentialLegOrdering,
    orig_pos: int,
    order: OrderRequest,
    simulator: HistoricalExecutionSimulator,
    causal_view: CausalDataView,
    base_exec_utc: datetime,
    fee_schedule: VersionedFeeSchedule | None,
) -> tuple[Any, ...]:
    if ordering == SequentialLegOrdering.LONG_HEDGE_FIRST:
        return (0 if order.side == OrderSide.BUY else 1, orig_pos)
    if ordering == SequentialLegOrdering.SHORT_FIRST:
        return (0 if order.side == OrderSide.SELL else 1, orig_pos)
    if ordering == SequentialLegOrdering.LEG_INDEX_ORDER:
        idx = order.leg_index if order.leg_index is not None else orig_pos
        return (idx, orig_pos)
    # ILLIQUID_FIRST: measure actual causal book depth / liquidity before capping by order qty
    probe = simulator.simulate_order(
        order=order,
        causal_view=causal_view,
        eval_timestamps_utc=(base_exec_utc,),
        fee_schedule=fee_schedule,
    )
    if probe.order_state.cumulative_filled_quantity <= _ZERO:
        return (_ZERO, orig_pos)
    quotes = causal_view.get_option_quotes(
        canonical_instrument_id=order.canonical_instrument_id,
        end_utc=base_exec_utc,
        as_of_utc=base_exec_utc,
    )
    if quotes:
        latest_q = max(
            quotes,
            key=lambda q: (
                q.quote_timestamp_utc,
                q.observation_timestamp_utc,
                q.available_at_utc,
            ),
        )
        q_grade = (
            probe.fills[0].pricing.quote_grade
            if probe.fills and probe.fills[0].pricing.quote_grade is not None
            else HistoricalDataGrade.SILVER
        )
        liq = evaluate_quote_liquidity(
            quote=latest_q,
            quote_grade=q_grade,
            side=order.side,
            requested_quantity=Decimal("1000000000"),
            policy=simulator.policy,
            allow_fractional_quantity=order.allow_fractional_quantity,
        )
        return (liq.available_quantity, orig_pos)
    return (probe.order_state.cumulative_filled_quantity, orig_pos)


def execute_multileg_package(
    *,
    simulator: HistoricalExecutionSimulator,
    package: MultiLegOrderPackageRequest,
    causal_view: CausalDataView,
    base_exec_utc: datetime,
    fee_schedule: VersionedFeeSchedule | None = None,
    sequence_start: int = 0,
) -> MultiLegExecutionResult:
    """Execute multi-leg package causally under simultaneous, sequential, or independent mode."""
    if not isinstance(simulator, HistoricalExecutionSimulator):
        raise ExecutionValidationError("simulator must be HistoricalExecutionSimulator.")
    if not isinstance(package, MultiLegOrderPackageRequest):
        raise MultiLegExecutionError("package must be MultiLegOrderPackageRequest.")
    if not isinstance(causal_view, CausalDataView):
        raise ExecutionValidationError("causal_view must be CausalDataView.")
    exec_ts = validate_execution_utc(base_exec_utc, "base_exec_utc")
    if exec_ts > causal_view.current_clock_utc:
        raise ExecutionCausalityError(
            f"base_exec_utc ({exec_ts.isoformat()}) exceeds clock "
            f"({causal_view.current_clock_utc.isoformat()})."
        )
    seq_cursor = validate_execution_int(sequence_start, "sequence_start", minimum=0)

    outcomes: list[LegExecutionOutcome] = []
    warnings: list[str] = []

    if package.execution_mode == MultiLegExecutionMode.SIMULTANEOUS_PACKAGE:
        seen_inst_sides: set[tuple[str, OrderSide]] = set()
        for leg in package.orders:
            pair = (leg.canonical_instrument_id, leg.side)
            if pair in seen_inst_sides:
                raise MultiLegExecutionError(
                    f"Duplicate ({leg.canonical_instrument_id}, {leg.side.value}) leg "
                    "in SIMULTANEOUS_PACKAGE would double-count depth."
                )
            seen_inst_sides.add(pair)
            if (
                package.simultaneous_policy == SimultaneousFillPolicy.COMMON_RATIO_PRO_RATA
                and leg.time_in_force == TimeInForce.FOK
            ):
                raise MultiLegExecutionError(
                    f"Leg '{leg.order_id}' cannot combine TimeInForce.FOK with "
                    "COMMON_RATIO_PRO_RATA scaling."
                )
        pkg_units, unit_ratios = _compute_ratio_units(package.orders)
        # First pass: inspect executable capacity per leg without partial ratio mismatches
        avail_ints: list[int] = []
        leg_reports: list[ExecutionReport] = []
        for order in package.orders:
            rep = simulator.simulate_order(
                order=order,
                causal_view=causal_view,
                eval_timestamps_utc=(exec_ts,),
                fee_schedule=fee_schedule,
                sequence_start=seq_cursor,
            )
            seq_cursor += len(rep.emitted_events) + 1
            leg_reports.append(rep)
            avail_ints.append(int(rep.order_state.cumulative_filled_quantity))

        max_pkg_units = min(
            avail // ratio for avail, ratio in zip(avail_ints, unit_ratios, strict=True)
        )
        if package.simultaneous_policy == SimultaneousFillPolicy.ALL_OR_NONE:
            target_units = pkg_units if max_pkg_units >= pkg_units else 0
        else:
            target_units = min(pkg_units, max_pkg_units)

        if target_units == 0:
            for idx, order in enumerate(package.orders):
                outcomes.append(
                    _build_rejected_leg_outcome(
                        simulator=simulator,
                        order=order,
                        orig_pos=idx,
                        step_idx=idx,
                        exec_utc=exec_ts,
                        reason=OrderRejectionReason.ALL_OR_NONE_UNSATISFIED,
                        causal_view=causal_view,
                        fee_schedule=fee_schedule,
                    )
                )
        else:
            for idx, (order, ratio) in enumerate(zip(package.orders, unit_ratios, strict=True)):
                scaled_qty = Decimal(target_units * ratio)
                if scaled_qty == order.quantity:
                    final_rep = leg_reports[idx]
                else:
                    # Re-simulate leg capped cleanly to ratio-preserving scaled quantity
                    scaled_order = order.model_copy(update={"quantity": scaled_qty})
                    final_rep = simulator.simulate_order(
                        order=scaled_order,
                        causal_view=causal_view,
                        eval_timestamps_utc=(exec_ts,),
                        fee_schedule=fee_schedule,
                        sequence_start=seq_cursor,
                    )
                    seq_cursor += len(final_rep.emitted_events) + 1
                filled = final_rep.order_state.cumulative_filled_quantity
                outcomes.append(
                    LegExecutionOutcome(
                        original_leg_position=idx,
                        execution_sequence_step=idx,
                        scheduled_exec_utc=exec_ts,
                        order_id=order.order_id,
                        canonical_instrument_id=order.canonical_instrument_id,
                        side=order.side,
                        requested_quantity=order.quantity,
                        filled_quantity=filled,
                        unfilled_quantity=order.quantity - filled,
                        report=final_rep,
                    )
                )

    elif package.execution_mode == MultiLegExecutionMode.SEQUENTIAL_LEG:
        keyed = sorted(
            enumerate(package.orders),
            key=lambda pair: _sequential_sort_key(
                ordering=package.sequential_ordering,
                orig_pos=pair[0],
                order=pair[1],
                simulator=simulator,
                causal_view=causal_view,
                base_exec_utc=exec_ts,
                fee_schedule=fee_schedule,
            ),
        )
        for step_idx, (orig_pos, order) in enumerate(keyed):
            step_ts = exec_ts + timedelta(milliseconds=step_idx * package.inter_leg_delay_ms)
            if step_ts > causal_view.current_clock_utc:
                raise ExecutionCausalityError(
                    f"Sequential leg {step_idx} scheduled timestamp ({step_ts.isoformat()}) "
                    f"exceeds CausalDataView clock ({causal_view.current_clock_utc.isoformat()})."
                )
            rep = simulator.simulate_order(
                order=order,
                causal_view=causal_view,
                eval_timestamps_utc=(step_ts,),
                fee_schedule=fee_schedule,
                sequence_start=seq_cursor,
            )
            seq_cursor += len(rep.emitted_events) + 1
            filled = rep.order_state.cumulative_filled_quantity
            outcomes.append(
                LegExecutionOutcome(
                    original_leg_position=orig_pos,
                    execution_sequence_step=step_idx,
                    scheduled_exec_utc=step_ts,
                    order_id=order.order_id,
                    canonical_instrument_id=order.canonical_instrument_id,
                    side=order.side,
                    requested_quantity=order.quantity,
                    filled_quantity=filled,
                    unfilled_quantity=order.quantity - filled,
                    report=rep,
                )
            )
    else:
        for idx, order in enumerate(package.orders):
            rep = simulator.simulate_order(
                order=order,
                causal_view=causal_view,
                eval_timestamps_utc=(exec_ts,),
                fee_schedule=fee_schedule,
                sequence_start=seq_cursor,
            )
            seq_cursor += len(rep.emitted_events) + 1
            filled = rep.order_state.cumulative_filled_quantity
            outcomes.append(
                LegExecutionOutcome(
                    original_leg_position=idx,
                    execution_sequence_step=idx,
                    scheduled_exec_utc=exec_ts,
                    order_id=order.order_id,
                    canonical_instrument_id=order.canonical_instrument_id,
                    side=order.side,
                    requested_quantity=order.quantity,
                    filled_quantity=filled,
                    unfilled_quantity=order.quantity - filled,
                    report=rep,
                )
            )

    # Restore original package leg index ordering in canonical comparison calculations
    outcomes_by_orig = sorted(outcomes, key=lambda o: o.original_leg_position)
    filled_by_orig = [o.filled_quantity for o in outcomes_by_orig]
    is_ratio_preserved, completion_ratio = _check_leg_ratios_preserved(
        requested_orders=package.orders, filled_quantities=filled_by_orig
    )
    is_fully_filled = all(o.unfilled_quantity == _ZERO for o in outcomes_by_orig)

    filled_ids = tuple(o.order_id for o in outcomes_by_orig if o.filled_quantity > _ZERO)
    unfilled_ids = tuple(o.order_id for o in outcomes_by_orig if o.unfilled_quantity > _ZERO)

    with isolated_execution_decimal_context():
        net_buy = sum(
            (o.filled_quantity for o in outcomes_by_orig if o.side == OrderSide.BUY), _ZERO
        )
        net_sell = sum(
            (o.filled_quantity for o in outcomes_by_orig if o.side == OrderSide.SELL), _ZERO
        )
        buy_notional = sum(
            (o.report.total_gross_notional for o in outcomes_by_orig if o.side == OrderSide.BUY),
            _ZERO,
        )
        sell_notional = sum(
            (o.report.total_gross_notional for o in outcomes_by_orig if o.side == OrderSide.SELL),
            _ZERO,
        )
        total_fees = sum((o.report.total_fees for o in outcomes_by_orig), _ZERO)
        total_cash = sum((o.report.total_net_cash_impact for o in outcomes_by_orig), _ZERO)

    for out in outcomes_by_orig:
        warnings.extend(out.report.warnings)

    if not filled_ids:
        unhedged_status = UnhedgedExposureStatus.ALL_LEGS_UNFILLED
        desc = "Zero legs filled across package."
    elif is_ratio_preserved:
        unhedged_status = UnhedgedExposureStatus.NONE
        desc = "All filled legs preserve exact strategy hedge ratios."
    elif package.execution_mode == MultiLegExecutionMode.SEQUENTIAL_LEG:
        unhedged_status = UnhedgedExposureStatus.LEGGING_GAP_UNHEDGED
        desc = (
            f"Sequential legging produced asymmetric fills: filled={list(filled_ids)}, "
            f"incomplete={list(unfilled_ids)}."
        )
        warnings.append("UNHEDGED_LEGGING_EXPOSURE: sequential multi-leg package incomplete.")
    else:
        unhedged_status = UnhedgedExposureStatus.PARTIAL_PACKAGE_UNHEDGED
        desc = (
            f"Partial independent fills violated strategy hedge ratios: "
            f"filled={list(filled_ids)}, incomplete={list(unfilled_ids)}."
        )
        warnings.append("UNHEDGED_LEGGING_EXPOSURE: package leg ratios imbalanced.")

    fill_times = [o.scheduled_exec_utc for o in outcomes if o.filled_quantity > _ZERO]
    exp_start = (
        min(fill_times) if unhedged_status != UnhedgedExposureStatus.NONE and fill_times else None
    )
    exp_end = (
        max(o.scheduled_exec_utc for o in outcomes)
        if unhedged_status != UnhedgedExposureStatus.NONE and fill_times
        else None
    )

    unhedged = UnhedgedExposureRecord(
        status=unhedged_status,
        filled_leg_ids=filled_ids,
        unfilled_or_partial_leg_ids=unfilled_ids,
        net_filled_buy_contracts=net_buy,
        net_filled_sell_contracts=net_sell,
        exposure_window_start_utc=exp_start,
        exposure_window_end_utc=exp_end,
        description=desc,
    )
    dedup_warnings = tuple(dict.fromkeys(warnings))
    pkg_sha = compute_execution_sha256(
        {
            "package_id": package.package_id,
            "mode": package.execution_mode.value,
            "outcomes": outcomes,
            "unhedged": unhedged,
        }
    )
    return MultiLegExecutionResult(
        package_id=package.package_id,
        execution_mode=package.execution_mode,
        leg_outcomes=tuple(outcomes),
        package_completion_ratio=completion_ratio,
        is_fully_filled=is_fully_filled,
        is_ratio_preserved=is_ratio_preserved,
        unhedged_exposure=unhedged,
        total_gross_buy_notional=buy_notional,
        total_gross_sell_notional=sell_notional,
        total_fees=total_fees,
        total_net_cash_impact=total_cash,
        warnings=dedup_warnings,
        package_sha256=pkg_sha,
    )

"""Deterministic historical execution simulator integrated with CausalDataView."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import ROUND_CEILING, Decimal, InvalidOperation, Overflow

from backtesting.events.causal_view import CausalDataView
from backtesting.events.enums import BacktestEventKind
from backtesting.events.models import SimulationEvent
from backtesting.execution._common import (
    MAX_CHILD_SLICES_PER_ORDER,
    compute_execution_sha256,
    isolated_execution_decimal_context,
    validate_execution_int,
    validate_execution_utc,
)
from backtesting.execution.enums import (
    ExecutionProvenanceFlag,
    FallbackQuoteMode,
    FeeChargeBasis,
    FreezeQuantityPolicy,
    OrderRejectionReason,
    OrderSide,
    OrderStatus,
)
from backtesting.execution.exceptions import (
    ExecutionCausalityError,
    ExecutionPricingError,
    ExecutionResourceLimitError,
    ExecutionValidationError,
    FeeScheduleError,
)
from backtesting.execution.fees import (
    TransactionCostBreakdown,
    VersionedFeeSchedule,
    VersionedFeeScheduleRegistry,
    calculate_transaction_costs,
)
from backtesting.execution.lifecycle import ExecutionOrderTracker
from backtesting.execution.liquidity import evaluate_bar_liquidity, evaluate_quote_liquidity
from backtesting.execution.models import (
    CancelOrderRequest,
    ExecutionPolicyConfig,
    ExecutionReport,
    FillRecord,
    OrderRequest,
)
from backtesting.execution.pricing import (
    QuotePriceOutcome,
    compute_friction_sensitivity,
    price_order_against_bar,
    price_order_against_quote,
)
from core.enums import TradingSessionStatus
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quality import QualityPolicyConfig
from market_data.historical.quotes import HistoricalOptionQuote, HistoricalPriceBar
from market_data.historical.validation import assess_option_quote_quality
from market_data.instruments import InstrumentStatus

__all__ = ["HistoricalExecutionSimulator"]

_ZERO = Decimal("0")
_GRADE_RANK: dict[HistoricalDataGrade, int] = {
    HistoricalDataGrade.REJECTED: 0,
    HistoricalDataGrade.BRONZE: 1,
    HistoricalDataGrade.SILVER: 2,
    HistoricalDataGrade.GOLD: 3,
}


class HistoricalExecutionSimulator:
    """Pure-Decimal deterministic option execution simulator reading strictly via CausalDataView."""

    def __init__(
        self,
        *,
        policy: ExecutionPolicyConfig | None = None,
        fee_registry: VersionedFeeScheduleRegistry | None = None,
        default_fee_schedule: VersionedFeeSchedule | None = None,
        exchange_calendar: HistoricalExchangeCalendar | None = None,
    ) -> None:
        if policy is not None and not isinstance(policy, ExecutionPolicyConfig):
            raise ExecutionValidationError("policy must be an ExecutionPolicyConfig.")
        if fee_registry is not None and not isinstance(fee_registry, VersionedFeeScheduleRegistry):
            raise FeeScheduleError("fee_registry must be a VersionedFeeScheduleRegistry.")
        if default_fee_schedule is not None and not isinstance(
            default_fee_schedule, VersionedFeeSchedule
        ):
            raise FeeScheduleError("default_fee_schedule must be a VersionedFeeSchedule.")
        if exchange_calendar is not None and not isinstance(
            exchange_calendar, HistoricalExchangeCalendar
        ):
            raise ExecutionValidationError("exchange_calendar must be HistoricalExchangeCalendar.")
        self._policy = policy if policy is not None else ExecutionPolicyConfig()
        self._fee_registry = fee_registry
        self._default_fee_schedule = default_fee_schedule
        self._exchange_calendar = exchange_calendar

    @property
    def policy(self) -> ExecutionPolicyConfig:
        """Return immutable execution policy configuration."""
        return self._policy

    @property
    def fee_registry(self) -> VersionedFeeScheduleRegistry | None:
        """Return configured versioned fee schedule registry, if any."""
        return self._fee_registry

    @property
    def default_fee_schedule(self) -> VersionedFeeSchedule | None:
        """Return default effective-dated fee schedule fallback, if configured."""
        return self._default_fee_schedule

    @property
    def exchange_calendar(self) -> HistoricalExchangeCalendar | None:
        """Return exchange trading session calendar, if configured."""
        return self._exchange_calendar

    def _local_trade_date(self, ts_utc: datetime) -> datetime | object:
        return (
            self._exchange_calendar.local_date(ts_utc)
            if self._exchange_calendar is not None
            else ts_utc.date()
        )

    def _resolve_fee_schedule(
        self,
        *,
        exec_utc: datetime,
        contract: HistoricalOptionContract,
        override: VersionedFeeSchedule | None,
    ) -> VersionedFeeSchedule:
        trade_date = (
            self._exchange_calendar.local_date(exec_utc)
            if self._exchange_calendar is not None
            else exec_utc.date()
        )
        if override is not None:
            if not override.is_effective_on(trade_date):
                raise FeeScheduleError(
                    f"Provided fee_schedule '{override.schedule_id}' is not effective on "
                    f"{trade_date.isoformat()}."
                )
            return override
        if self._fee_registry is not None:
            return self._fee_registry.resolve_schedule(
                as_of_date=trade_date,
                exchange=contract.instrument.exchange,
                segment=contract.instrument.segment,
                currency=contract.currency,
            )
        if self._default_fee_schedule is not None:
            if not self._default_fee_schedule.is_effective_on(trade_date):
                raise FeeScheduleError(
                    f"default_fee_schedule '{self._default_fee_schedule.schedule_id}' is not "
                    f"effective on {trade_date.isoformat()}."
                )
            return self._default_fee_schedule
        raise FeeScheduleError(
            "Explicit VersionedFeeSchedule or VersionedFeeScheduleRegistry is required; "
            "statutory transaction fee rates are never invented silently."
        )

    def _validate_eval_timestamps(
        self,
        *,
        causal_view: CausalDataView,
        eligible_exec_utc: datetime,
        eval_timestamps_utc: Sequence[datetime] | None,
    ) -> tuple[datetime, ...]:
        clock_utc = causal_view.current_clock_utc
        if eval_timestamps_utc is None:
            if eligible_exec_utc > clock_utc:
                raise ExecutionCausalityError(
                    f"Order eligible_execution_at_utc ({eligible_exec_utc.isoformat()}) exceeds "
                    f"CausalDataView clock ({clock_utc.isoformat()})."
                )
            return (eligible_exec_utc,)

        if isinstance(eval_timestamps_utc, (str, bytes)) or not isinstance(
            eval_timestamps_utc, Sequence
        ):
            raise ExecutionValidationError("eval_timestamps_utc must be a sequence of datetimes.")
        if not eval_timestamps_utc:
            raise ExecutionValidationError("eval_timestamps_utc cannot be empty.")

        cleaned: list[datetime] = []
        for idx, raw_ts in enumerate(eval_timestamps_utc):
            ts = validate_execution_utc(raw_ts, f"eval_timestamps_utc[{idx}]")
            if idx > 0 and ts < cleaned[-1]:
                raise ExecutionValidationError(
                    "eval_timestamps_utc must be monotonically non-decreasing."
                )
            if ts > clock_utc:
                raise ExecutionCausalityError(
                    f"Evaluation timestamp ({ts.isoformat()}) exceeds CausalDataView clock "
                    f"({clock_utc.isoformat()})."
                )
            if ts < eligible_exec_utc:
                raise ExecutionCausalityError(
                    f"Evaluation timestamp ({ts.isoformat()}) precedes latency-adjusted "
                    f"eligible_execution_at_utc ({eligible_exec_utc.isoformat()})."
                )
            cleaned.append(ts)
        return tuple(cleaned)

    def _resolve_causal_contract(
        self,
        *,
        canonical_instrument_id: str,
        check_utc: datetime,
        causal_view: CausalDataView,
    ) -> HistoricalOptionContract | None:
        contracts = causal_view.get_option_contracts(
            canonical_instrument_id=canonical_instrument_id,
            as_of_utc=check_utc,
        )
        if not contracts:
            return None
        for con in contracts:
            if not con.is_visible_at(check_utc) or not con.is_visible_at(
                causal_view.current_clock_utc
            ):
                raise ExecutionCausalityError(
                    f"CausalDataView leaked contract version '{con.canonical_contract_id}' "
                    f"beyond visibility boundary."
                )
        return max(
            contracts,
            key=lambda c: (
                c.instrument.effective_from_utc,
                c.instrument.effective_available_at_utc,
            ),
        )

    def _check_contract_tradable(
        self,
        *,
        order: OrderRequest,
        contract: HistoricalOptionContract,
        check_utc: datetime,
    ) -> OrderRejectionReason | None:
        if contract.currency != order.currency:
            return OrderRejectionReason.CURRENCY_MISMATCH
        if self._policy.reject_inactive_or_expired_contract:
            if contract.instrument.status != InstrumentStatus.ACTIVE:
                return OrderRejectionReason.INACTIVE_OR_SUSPENDED_INSTRUMENT
            local_d = (
                self._exchange_calendar.local_date(check_utc)
                if self._exchange_calendar is not None
                else check_utc.date()
            )
            if contract.is_expired_on(local_d) or (
                contract.expired_at_utc is not None and check_utc > contract.expired_at_utc
            ):
                return OrderRejectionReason.EXPIRED_CONTRACT
        tick = contract.instrument.tick_size
        if tick is None or tick <= _ZERO:
            return OrderRejectionReason.INVALID_LOT_OR_TICK
        if self._policy.require_tick_alignment and order.limit_price is not None:
            with isolated_execution_decimal_context():
                if (order.limit_price % tick) != _ZERO:
                    return OrderRejectionReason.INVALID_LOT_OR_TICK
        if self._policy.require_regular_trading_session and self._exchange_calendar is not None:
            local_d = self._exchange_calendar.local_date(check_utc)
            if not self._exchange_calendar.is_trading_day(local_d, known_as_of_utc=check_utc):
                return OrderRejectionReason.OUTSIDE_REGULAR_SESSION
            sess = self._exchange_calendar.session_status_at(check_utc, known_as_of_utc=check_utc)
            if sess != TradingSessionStatus.REGULAR:
                return OrderRejectionReason.OUTSIDE_REGULAR_SESSION
        return None

    def _compute_freeze_slice_caps(
        self,
        *,
        quantity: Decimal,
        contract: HistoricalOptionContract,
    ) -> tuple[tuple[Decimal, ...], bool]:
        freeze_qty = contract.instrument.freeze_quantity
        if freeze_qty is None or quantity <= freeze_qty:
            return (quantity,), False
        if self._policy.freeze_policy == FreezeQuantityPolicy.REJECT_ABOVE_FREEZE:
            return (), False
        with isolated_execution_decimal_context():
            num_slices_dec = (quantity / freeze_qty).to_integral_value(rounding=ROUND_CEILING)
            num_slices = int(num_slices_dec)
        if num_slices > MAX_CHILD_SLICES_PER_ORDER:
            raise ExecutionResourceLimitError(
                f"Order freeze slicing ({num_slices}) exceeds MAX_CHILD_SLICES_PER_ORDER "
                f"({MAX_CHILD_SLICES_PER_ORDER})."
            )
        caps: list[Decimal] = []
        rem = quantity
        with isolated_execution_decimal_context():
            while rem > _ZERO:
                step = min(rem, freeze_qty)
                caps.append(step)
                rem -= step
        return tuple(caps), True

    def _latest_causal_quote(
        self,
        *,
        canonical_instrument_id: str,
        check_utc: datetime,
        causal_view: CausalDataView,
    ) -> HistoricalOptionQuote | None:
        quotes = causal_view.get_option_quotes(
            canonical_instrument_id=canonical_instrument_id,
            end_utc=check_utc,
            as_of_utc=check_utc,
        )
        if not quotes:
            return None
        for q in quotes:
            if q.available_at_utc > check_utc or q.available_at_utc > causal_view.current_clock_utc:
                raise ExecutionCausalityError(
                    f"CausalDataView leaked future quote for '{canonical_instrument_id}' "
                    f"(available_at_utc={q.available_at_utc.isoformat()} > "
                    f"{check_utc.isoformat()})."
                )
        return max(
            quotes,
            key=lambda q: (
                q.quote_timestamp_utc,
                q.observation_timestamp_utc,
                q.available_at_utc,
            ),
        )

    def _latest_causal_bar(
        self,
        *,
        canonical_instrument_id: str,
        check_utc: datetime,
        causal_view: CausalDataView,
    ) -> HistoricalPriceBar | None:
        bars = causal_view.get_price_bars(
            canonical_instrument_id=canonical_instrument_id,
            end_utc=check_utc,
            as_of_utc=check_utc,
        )
        if not bars:
            return None
        for b in bars:
            if b.available_at_utc > check_utc or b.available_at_utc > causal_view.current_clock_utc:
                raise ExecutionCausalityError(
                    f"CausalDataView leaked future price bar for '{canonical_instrument_id}'."
                )
        return max(
            bars,
            key=lambda b: (b.observation_timestamp_utc, b.available_at_utc),
        )

    def _evaluate_quote_step(
        self,
        *,
        order: OrderRequest,
        contract: HistoricalOptionContract,
        quote: HistoricalOptionQuote,
        check_utc: datetime,
        target_qty: Decimal,
        already_consumed_on_quote: Decimal,
    ) -> tuple[QuotePriceOutcome, Decimal]:
        if quote.currency != order.currency:
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.CURRENCY_MISMATCH,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                ),
                _ZERO,
            )
        origin = quote.provenance.data_origin
        if (
            origin == DataOrigin.EXCHANGE_SETTLEMENT
            and quote.bid is None
            and quote.ask is None
            and self._policy.fallback_quote_mode
            != FallbackQuoteMode.ALLOW_SYNTHETIC_SPREAD_FALLBACK
        ):
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.EOD_SETTLEMENT_NOT_L1,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                ),
                _ZERO,
            )

        quality = assess_option_quote_quality(
            quote,
            contract=contract,
            calendar=self._exchange_calendar,
            clock_utc=check_utc,
            policy=QualityPolicyConfig(
                enforce_tick_size_alignment=self._policy.require_tick_alignment
            ),
        )
        if quality.grade == HistoricalDataGrade.REJECTED:
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.QUALITY_GRADE_REJECTED,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                    warnings=("Quote graded REJECTED by historical quality validator.",),
                ),
                _ZERO,
            )
        target_side_px = quote.ask if order.side == OrderSide.BUY else quote.bid
        if (
            (quote.bid is None) != (quote.ask is None)
            and target_side_px is None
            and not (
                order.side == OrderSide.SELL
                and quote.ask is not None
                and self._policy.allow_one_sided_sell_haircut
            )
        ):
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.ONE_SIDED_BOOK_UNFILLABLE,
                    provenance_flags=(
                        ExecutionProvenanceFlag.ONE_SIDED_BOOK_REJECTION,
                        ExecutionProvenanceFlag.ORDER_REJECTED,
                    ),
                ),
                _ZERO,
            )
        if _GRADE_RANK[quality.grade] < _GRADE_RANK[self._policy.min_execution_grade]:
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.QUALITY_GRADE_REJECTED,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                    warnings=(f"Quote grade {quality.grade.value} below policy minimum.",),
                ),
                _ZERO,
            )

        origin_allowed = (
            origin == DataOrigin.OBSERVED
            or (
                origin == DataOrigin.EXCHANGE_SETTLEMENT
                and self._policy.fallback_quote_mode
                == FallbackQuoteMode.ALLOW_SYNTHETIC_SPREAD_FALLBACK
            )
            or self._policy.allow_non_observed_origin
        )
        if not origin_allowed:
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.NON_OBSERVABLE_ORIGIN_REJECTED,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                ),
                _ZERO,
            )

        if self._policy.require_regular_trading_session and (
            quote.session_status != TradingSessionStatus.REGULAR
        ):
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.OUTSIDE_REGULAR_SESSION,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                ),
                _ZERO,
            )

        liq = evaluate_quote_liquidity(
            quote=quote,
            quote_grade=quality.grade,
            side=order.side,
            requested_quantity=target_qty,
            policy=self._policy,
            allow_fractional_quantity=order.allow_fractional_quantity,
        )
        with isolated_execution_decimal_context():
            remaining_liq = max(_ZERO, liq.available_quantity - already_consumed_on_quote)
        if remaining_liq <= _ZERO:
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.ZERO_OR_INSUFFICIENT_LIQUIDITY,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                ),
                _ZERO,
            )
        attempt_qty = min(target_qty, remaining_liq)
        tick = contract.instrument.tick_size or Decimal("0.05")
        priced = price_order_against_quote(
            quote=quote,
            quote_grade=quality.grade,
            side=order.side,
            order_type=order.order_type,
            limit_price=order.limit_price,
            fill_quantity=attempt_qty,
            liquidity=liq,
            tick_size=tick,
            policy=self._policy,
        )
        return priced, attempt_qty

    def _evaluate_bar_step(
        self,
        *,
        order: OrderRequest,
        contract: HistoricalOptionContract,
        bar: HistoricalPriceBar,
        target_qty: Decimal,
        already_consumed_on_bar: Decimal,
    ) -> tuple[QuotePriceOutcome, Decimal]:
        if bar.currency != order.currency:
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.CURRENCY_MISMATCH,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                ),
                _ZERO,
            )
        liq = evaluate_bar_liquidity(
            bar=bar,
            policy=self._policy,
            allow_fractional_quantity=order.allow_fractional_quantity,
        )
        with isolated_execution_decimal_context():
            remaining_liq = max(_ZERO, liq.available_quantity - already_consumed_on_bar)
        if remaining_liq <= _ZERO:
            return (
                QuotePriceOutcome(
                    accepted=False,
                    rejection_reason=OrderRejectionReason.ZERO_OR_INSUFFICIENT_LIQUIDITY,
                    provenance_flags=(ExecutionProvenanceFlag.ORDER_REJECTED,),
                ),
                _ZERO,
            )
        attempt_qty = min(target_qty, remaining_liq)
        tick = contract.instrument.tick_size or Decimal("0.05")
        priced = price_order_against_bar(
            bar=bar,
            side=order.side,
            order_type=order.order_type,
            limit_price=order.limit_price,
            fill_quantity=attempt_qty,
            liquidity=liq,
            tick_size=tick,
            policy=self._policy,
        )
        return priced, attempt_qty

    def _build_fill_event(
        self,
        *,
        fill: FillRecord,
        order: OrderRequest,
        is_complete: bool,
        sequence_id: int,
        underlying_id: str,
    ) -> SimulationEvent:
        kind = BacktestEventKind.ORDER_FILL if is_complete else BacktestEventKind.ORDER_PARTIAL_FILL
        return SimulationEvent(
            event_id=f"ev_exec_{fill.fill_id}",
            event_kind=kind,
            event_timestamp_utc=fill.executed_at_utc,
            sequence_id=sequence_id,
            source_id="execution_simulator",
            underlying_id=underlying_id,
            canonical_instrument_id=order.canonical_instrument_id,
            available_at_utc=fill.executed_at_utc,
            payload={
                "order_id": order.order_id,
                "fill_id": fill.fill_id,
                "side": order.side.value,
                "filled_quantity": fill.filled_quantity,
                "fill_price": fill.fill_price,
                "gross_notional_value": fill.gross_notional_value,
                "total_fees": fill.fee_breakdown.total_charges,
                "quote_basis": fill.pricing.quote_basis.value,
                "liquidity_source": fill.pricing.liquidity_source.value,
            },
        )

    def _build_reject_event(
        self,
        *,
        order: OrderRequest,
        reason: OrderRejectionReason,
        timestamp_utc: datetime,
        sequence_id: int,
        underlying_id: str | None,
    ) -> SimulationEvent:
        return SimulationEvent(
            event_id=f"ev_reject_{order.order_id}_{sequence_id}",
            event_kind=BacktestEventKind.ORDER_REJECT,
            event_timestamp_utc=timestamp_utc,
            sequence_id=sequence_id,
            source_id="execution_simulator",
            underlying_id=underlying_id,
            canonical_instrument_id=order.canonical_instrument_id,
            available_at_utc=timestamp_utc,
            payload={
                "order_id": order.order_id,
                "side": order.side.value,
                "rejection_reason": reason.value,
            },
        )

    def simulate_order(
        self,
        *,
        order: OrderRequest,
        causal_view: CausalDataView,
        eval_timestamps_utc: Sequence[datetime] | None = None,
        cancel_request: CancelOrderRequest | None = None,
        fee_schedule: VersionedFeeSchedule | None = None,
        sequence_start: int = 0,
    ) -> ExecutionReport:
        """Simulate deterministic causal order lifecycle, slicing, fills, and fees."""
        if not isinstance(order, OrderRequest):
            raise ExecutionValidationError("order must be an OrderRequest.")
        if not isinstance(causal_view, CausalDataView):
            raise ExecutionValidationError("causal_view must be a CausalDataView.")
        seq = validate_execution_int(sequence_start, "sequence_start", minimum=0)
        if fee_schedule is not None and not isinstance(fee_schedule, VersionedFeeSchedule):
            raise FeeScheduleError("fee_schedule must be VersionedFeeSchedule.")

        tracker = ExecutionOrderTracker(order, self._policy.latency)
        tracker.submit_and_accept()
        if cancel_request is not None:
            tracker.register_cancel(cancel_request)

        eval_ts = self._validate_eval_timestamps(
            causal_view=causal_view,
            eligible_exec_utc=tracker.eligible_execution_at_utc,
            eval_timestamps_utc=eval_timestamps_utc,
        )

        # Ensure an explicit fee schedule is resolvable up front before simulating execution
        first_ts = eval_ts[0]
        can_check_initial, _ = tracker.resolve_before_fill(first_ts, self._policy)
        emitted_events: list[SimulationEvent] = []
        warnings: list[str] = []

        if not can_check_initial:
            return self._finalize_report(
                tracker=tracker,
                warnings=warnings,
                emitted_events=emitted_events,
            )

        contract = self._resolve_causal_contract(
            canonical_instrument_id=order.canonical_instrument_id,
            check_utc=first_ts,
            causal_view=causal_view,
        )
        if contract is None:
            reason = OrderRejectionReason.INACTIVE_OR_SUSPENDED_INSTRUMENT
            tracker.reject(reason, first_ts)
            emitted_events.append(
                self._build_reject_event(
                    order=order,
                    reason=reason,
                    timestamp_utc=first_ts,
                    sequence_id=seq,
                    underlying_id=None,
                )
            )
            return self._finalize_report(
                tracker=tracker, warnings=warnings, emitted_events=emitted_events
            )

        # Fail fast if no explicit fee schedule covers trade date / contract scope
        _ = self._resolve_fee_schedule(exec_utc=first_ts, contract=contract, override=fee_schedule)

        gate_reject = self._check_contract_tradable(
            order=order, contract=contract, check_utc=first_ts
        )
        if gate_reject is not None:
            tracker.reject(gate_reject, first_ts)
            emitted_events.append(
                self._build_reject_event(
                    order=order,
                    reason=gate_reject,
                    timestamp_utc=first_ts,
                    sequence_id=seq,
                    underlying_id=contract.underlying_instrument_id,
                )
            )
            return self._finalize_report(
                tracker=tracker, warnings=warnings, emitted_events=emitted_events
            )

        slice_caps, is_freeze_sliced = self._compute_freeze_slice_caps(
            quantity=order.quantity, contract=contract
        )
        if not slice_caps:
            tracker.reject(OrderRejectionReason.FREEZE_QUANTITY_EXCEEDED, first_ts)
            emitted_events.append(
                self._build_reject_event(
                    order=order,
                    reason=OrderRejectionReason.FREEZE_QUANTITY_EXCEEDED,
                    timestamp_utc=first_ts,
                    sequence_id=seq,
                    underlying_id=contract.underlying_instrument_id,
                )
            )
            return self._finalize_report(
                tracker=tracker, warnings=warnings, emitted_events=emitted_events
            )

        consumed_quote_qty: dict[datetime, Decimal] = {}
        consumed_bar_qty: dict[datetime, Decimal] = {}
        last_reject_reason: OrderRejectionReason = OrderRejectionReason.QUOTE_UNAVAILABLE
        last_eval_ts = first_ts

        # Build step schedule: dynamically cap each step at remaining_quantity and freeze_quantity
        if is_freeze_sliced:
            freeze_qty = contract.instrument.freeze_quantity or order.quantity
            step_count = max(len(eval_ts), len(slice_caps))
            step_schedule: list[tuple[datetime, int, Decimal]] = [
                (
                    eval_ts[idx] if idx < len(eval_ts) else eval_ts[-1],
                    idx,
                    freeze_qty,
                )
                for idx in range(step_count)
            ]
        else:
            step_schedule = [(ts, 0, order.quantity) for ts in eval_ts]
        total_slices = len(step_schedule) if is_freeze_sliced else 1

        fill_counter = 0
        for check_utc, slice_idx, slice_cap in step_schedule:
            if tracker.is_terminal or tracker.remaining_quantity <= _ZERO:
                break
            last_eval_ts = check_utc
            can_fill, _ = tracker.resolve_before_fill(check_utc, self._policy)
            if not can_fill:
                break

            step_contract = self._resolve_causal_contract(
                canonical_instrument_id=order.canonical_instrument_id,
                check_utc=check_utc,
                causal_view=causal_view,
            )
            if step_contract is None:
                last_reject_reason = OrderRejectionReason.INACTIVE_OR_SUSPENDED_INSTRUMENT
                continue
            step_gate = self._check_contract_tradable(
                order=order, contract=step_contract, check_utc=check_utc
            )
            if step_gate is not None:
                last_reject_reason = step_gate
                continue

            target_qty = min(tracker.remaining_quantity, slice_cap)
            quote = self._latest_causal_quote(
                canonical_instrument_id=order.canonical_instrument_id,
                check_utc=check_utc,
                causal_view=causal_view,
            )

            priced: QuotePriceOutcome | None = None
            attempt_qty = _ZERO
            source_bar_ts: datetime | None = None
            source_quote_ts: datetime | None = None

            if quote is not None:
                source_quote_ts = quote.quote_timestamp_utc
                priced, attempt_qty = self._evaluate_quote_step(
                    order=order,
                    contract=step_contract,
                    quote=quote,
                    check_utc=check_utc,
                    target_qty=target_qty,
                    already_consumed_on_quote=consumed_quote_qty.get(source_quote_ts, _ZERO),
                )
            elif self._policy.fallback_quote_mode == FallbackQuoteMode.ALLOW_OHLCV_BAR_CONSERVATIVE:
                bar = self._latest_causal_bar(
                    canonical_instrument_id=order.canonical_instrument_id,
                    check_utc=check_utc,
                    causal_view=causal_view,
                )
                if bar is not None:
                    source_bar_ts = bar.observation_timestamp_utc
                    priced, attempt_qty = self._evaluate_bar_step(
                        order=order,
                        contract=step_contract,
                        bar=bar,
                        target_qty=target_qty,
                        already_consumed_on_bar=consumed_bar_qty.get(source_bar_ts, _ZERO),
                    )

            if priced is None:
                last_reject_reason = OrderRejectionReason.QUOTE_UNAVAILABLE
                continue
            warnings.extend(priced.warnings)
            if not priced.accepted or priced.pricing is None or attempt_qty <= _ZERO:
                last_reject_reason = (
                    priced.rejection_reason or OrderRejectionReason.ZERO_OR_INSUFFICIENT_LIQUIDITY
                )
                continue

            if order.time_in_force.value == "FOK" and attempt_qty < tracker.remaining_quantity:
                last_reject_reason = OrderRejectionReason.ZERO_OR_INSUFFICIENT_LIQUIDITY
                if tracker.cumulative_filled_quantity == _ZERO:
                    tracker.reject(last_reject_reason, check_utc)
                    emitted_events.append(
                        self._build_reject_event(
                            order=order,
                            reason=last_reject_reason,
                            timestamp_utc=check_utc,
                            sequence_id=seq,
                            underlying_id=step_contract.underlying_instrument_id,
                        )
                    )
                    seq += 1
                break

            active_schedule = self._resolve_fee_schedule(
                exec_utc=check_utc, contract=step_contract, override=fee_schedule
            )
            trade_date = (
                self._exchange_calendar.local_date(check_utc)
                if self._exchange_calendar is not None
                else check_utc.date()
            )
            try:
                with isolated_execution_decimal_context():
                    gross_notional = (
                        priced.pricing.rounded_fill_price
                        * step_contract.contract_multiplier
                        * attempt_qty
                    )
            except (InvalidOperation, Overflow) as exc:
                raise ExecutionPricingError(f"Gross notional overflow: {exc}") from exc

            fee_breakdown: TransactionCostBreakdown = calculate_transaction_costs(
                schedule=active_schedule,
                trade_date=trade_date,
                side=order.side,
                currency=order.currency,
                premium_turnover=gross_notional,
                filled_quantity=attempt_qty,
                fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
                prior_cumulative_brokerage=tracker.cumulative_brokerage_charged,
                is_additional_partial_fill=(len(tracker.fills) > 0),
            )
            with isolated_execution_decimal_context():
                cash_impact = (
                    -(gross_notional + fee_breakdown.total_charges)
                    if order.side == OrderSide.BUY
                    else (gross_notional - fee_breakdown.total_charges)
                )

            sens_points = compute_friction_sensitivity(
                pricing=priced.pricing,
                side=order.side,
                filled_quantity=attempt_qty,
                contract_multiplier=step_contract.contract_multiplier,
                multipliers=self._policy.friction_sensitivity_multipliers,
                require_tick_alignment=self._policy.require_tick_alignment,
            )

            flags = list(priced.provenance_flags)
            if is_freeze_sliced and ExecutionProvenanceFlag.FREEZE_SLICED_EXECUTION not in flags:
                flags.append(ExecutionProvenanceFlag.FREEZE_SLICED_EXECUTION)

            fill_id = f"{order.order_id}_fill_{fill_counter}"
            fill_counter += 1
            fill = FillRecord(
                fill_id=fill_id,
                order_id=order.order_id,
                slice_index=slice_idx,
                total_slices=total_slices,
                canonical_instrument_id=order.canonical_instrument_id,
                side=order.side,
                filled_quantity=attempt_qty,
                contract_multiplier=step_contract.contract_multiplier,
                fill_price=priced.pricing.rounded_fill_price,
                gross_notional_value=gross_notional,
                currency=order.currency,
                executed_at_utc=check_utc,
                pricing=priced.pricing,
                fee_breakdown=fee_breakdown,
                net_cash_impact=cash_impact,
                provenance_flags=tuple(flags),
                friction_sensitivity=sens_points,
            )
            tracker.apply_fill(fill)
            if source_quote_ts is not None:
                consumed_quote_qty[source_quote_ts] = (
                    consumed_quote_qty.get(source_quote_ts, _ZERO) + attempt_qty
                )
            elif source_bar_ts is not None:
                consumed_bar_qty[source_bar_ts] = (
                    consumed_bar_qty.get(source_bar_ts, _ZERO) + attempt_qty
                )

            emitted_events.append(
                self._build_fill_event(
                    fill=fill,
                    order=order,
                    is_complete=(tracker.status == OrderStatus.FILLED),
                    sequence_id=seq,
                    underlying_id=step_contract.underlying_instrument_id,
                )
            )
            seq += 1
            tracker.finalize_post_fill(check_utc, self._policy)

        if not tracker.is_terminal and tracker.cumulative_filled_quantity == _ZERO:
            tracker.reject(last_reject_reason, last_eval_ts)
            emitted_events.append(
                self._build_reject_event(
                    order=order,
                    reason=last_reject_reason,
                    timestamp_utc=last_eval_ts,
                    sequence_id=seq,
                    underlying_id=contract.underlying_instrument_id,
                )
            )

        return self._finalize_report(
            tracker=tracker,
            warnings=warnings,
            emitted_events=emitted_events,
        )

    def _finalize_report(
        self,
        *,
        tracker: ExecutionOrderTracker,
        warnings: Sequence[str],
        emitted_events: Sequence[SimulationEvent],
    ) -> ExecutionReport:
        snap = tracker.snapshot()
        with isolated_execution_decimal_context():
            gross = sum((f.gross_notional_value for f in snap.fills), _ZERO)
            fees = sum((f.fee_breakdown.total_charges for f in snap.fills), _ZERO)
            cash = sum((f.net_cash_impact for f in snap.fills), _ZERO)
            slip_cost = sum(
                (
                    (
                        f.pricing.latency_slippage_per_unit
                        + f.pricing.depth_impact_per_unit
                        + f.pricing.fallback_spread_per_unit
                    )
                    * f.contract_multiplier
                    * f.filled_quantity
                    for f in snap.fills
                ),
                _ZERO,
            )
        dedup_warnings = tuple(dict.fromkeys(warnings))
        digest = compute_execution_sha256(
            {
                "order_state": snap,
                "total_gross_notional": gross,
                "total_fees": fees,
                "total_net_cash_impact": cash,
                "warnings": dedup_warnings,
            }
        )
        return ExecutionReport(
            order_state=snap,
            fills=snap.fills,
            total_gross_notional=gross,
            total_fees=fees,
            total_net_cash_impact=cash,
            total_slippage_and_impact_cost=slip_cost,
            warnings=dedup_warnings,
            emitted_events=tuple(emitted_events),
            report_sha256=digest,
        )

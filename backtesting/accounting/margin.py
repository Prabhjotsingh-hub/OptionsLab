"""Versioned research margin engine, collateral accounting, and breach risk states."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from types import MappingProxyType

from backtesting.accounting._common import (
    MAX_MARGIN_SCHEDULES,
    isolated_accounting_decimal_context,
    quantize_paise,
    validate_accounting_currency,
    validate_accounting_date,
    validate_accounting_decimal,
    validate_accounting_id,
    validate_accounting_non_negative_decimal,
    validate_accounting_positive_decimal,
    validate_accounting_utc,
)
from backtesting.accounting.enums import MarginBreachState, MarginModelKind
from backtesting.accounting.exceptions import (
    AccountingResourceLimitError,
    AccountingValidationError,
    InsufficientCashOrMarginError,
)
from backtesting.accounting.models import (
    AccountRiskSnapshot,
    MarginRequirementSnapshot,
    MarginScheduleConfig,
    PositionSnapshot,
)
from core.enums import OptionType

__all__ = [
    "VersionedMarginScheduleRegistry",
    "classify_account_risk_state",
    "compute_margin_requirement",
]

_ZERO = Decimal("0")


class VersionedMarginScheduleRegistry:
    """Effective-dated immutable registry preventing overlapping margin schedule windows."""

    def __init__(self, schedules: Sequence[MarginScheduleConfig]) -> None:
        if isinstance(schedules, (str, bytes)) or not isinstance(schedules, Sequence):
            raise AccountingValidationError(
                "schedules must be a sequence of MarginScheduleConfig instances."
            )
        if len(schedules) > MAX_MARGIN_SCHEDULES:
            raise AccountingResourceLimitError(
                f"Margin schedules ({len(schedules)}) exceeds MAX_MARGIN_SCHEDULES "
                f"({MAX_MARGIN_SCHEDULES})."
            )
        seen_ids: set[str] = set()
        grouped: dict[tuple[str, str, str], list[MarginScheduleConfig]] = {}
        for idx, sched in enumerate(schedules):
            if not isinstance(sched, MarginScheduleConfig):
                raise AccountingValidationError(
                    f"schedules[{idx}] must be MarginScheduleConfig, got {type(sched).__name__}."
                )
            if sched.schedule_id in seen_ids:
                raise AccountingValidationError(
                    f"Duplicate margin schedule_id '{sched.schedule_id}'."
                )
            seen_ids.add(sched.schedule_id)
            grouped.setdefault((sched.exchange, sched.segment, sched.currency), []).append(sched)

        ordered_all: list[MarginScheduleConfig] = []
        for scope, grp in grouped.items():
            grp_sorted = sorted(grp, key=lambda s: (s.effective_from_date, s.schedule_id))
            for prev, curr in itertools.pairwise(grp_sorted):
                if (
                    prev.effective_to_date is None
                    or prev.effective_to_date >= curr.effective_from_date
                ):
                    raise AccountingValidationError(
                        f"Overlapping margin schedules in scope {scope}: "
                        f"'{prev.schedule_id}' overlaps '{curr.schedule_id}'."
                    )
            ordered_all.extend(grp_sorted)

        self._schedules: tuple[MarginScheduleConfig, ...] = tuple(ordered_all)

    @property
    def schedules(self) -> tuple[MarginScheduleConfig, ...]:
        """Return canonically ordered immutable margin schedules."""
        return self._schedules

    def resolve_schedule(
        self,
        *,
        as_of_date: date,
        exchange: str,
        segment: str,
        currency: str,
    ) -> MarginScheduleConfig:
        """Resolve single active margin schedule for `(date, exchange, segment, currency)`."""
        checked = validate_accounting_date(as_of_date, "as_of_date")
        clean_exch = validate_accounting_id(exchange, "exchange").upper()
        clean_seg = validate_accounting_id(segment, "segment").upper()
        clean_ccy = validate_accounting_currency(currency, "currency")
        for sched in self._schedules:
            if (
                sched.exchange == clean_exch
                and sched.segment == clean_seg
                and sched.currency == clean_ccy
                and sched.is_effective_on(checked)
            ):
                return sched
        raise AccountingValidationError(
            f"No MarginScheduleConfig effective on {checked.isoformat()} for "
            f"{clean_exch}:{clean_seg} ({clean_ccy})."
        )


def _short_option_unit_margin(
    *,
    pos: PositionSnapshot,
    spot_price: Decimal,
    schedule: MarginScheduleConfig,
) -> Decimal:
    otm = (
        max(_ZERO, pos.strike_price - spot_price)
        if pos.option_type == OptionType.CALL
        else max(_ZERO, spot_price - pos.strike_price)
    )
    notional_component = spot_price * schedule.short_option_initial_spot_notional_pct - otm
    floor_component = spot_price * schedule.short_otm_floor_pct
    return max(_ZERO, notional_component, floor_component)


def compute_margin_requirement(
    *,
    schedule: MarginScheduleConfig,
    positions: Sequence[PositionSnapshot],
    underlying_spots: Mapping[str, Decimal],
    cash_balance: Decimal,
    equity: Decimal,
    as_of_utc: datetime,
    spread_groups: Sequence[tuple[tuple[str, ...], Decimal]] | None = None,
    phase9_stress_worst_loss: Decimal | None = None,
) -> MarginRequirementSnapshot:
    """Compute initial/maintenance margin, collateral bounds, and utilization transparently."""
    if not isinstance(schedule, MarginScheduleConfig):
        raise AccountingValidationError("schedule must be MarginScheduleConfig.")
    ts = validate_accounting_utc(as_of_utc, "as_of_utc")
    if not schedule.is_effective_on(ts.date()):
        raise AccountingValidationError(
            f"MarginScheduleConfig '{schedule.schedule_id}' is not effective on {ts.date()}."
        )
    clean_cash = validate_accounting_decimal(cash_balance, "cash_balance")
    clean_eq = validate_accounting_decimal(equity, "equity")

    warnings: list[str] = []
    if schedule.is_assumed_research_model:
        warnings.append(
            f"ASSUMED_RESEARCH_MARGIN_MODEL: '{schedule.schedule_id}' "
            f"({schedule.authoritative_or_research_label}) is not official exchange SPAN margin."
        )

    per_inst_margin: dict[str, Decimal] = {}
    total_initial = _ZERO

    with isolated_accounting_decimal_context():
        for pos in positions:
            if pos.currency != schedule.currency:
                raise AccountingValidationError(
                    f"Position '{pos.canonical_instrument_id}' currency '{pos.currency}' "
                    f"mismatches margin schedule currency '{schedule.currency}'."
                )
            if pos.net_quantity == _ZERO:
                per_inst_margin[pos.canonical_instrument_id] = _ZERO
                continue

            spot = underlying_spots.get(pos.underlying_id)
            if spot is None:
                raise InsufficientCashOrMarginError(
                    f"Missing underlying spot price for '{pos.underlying_id}' required for margin."
                )
            clean_spot = validate_accounting_positive_decimal(spot, f"spot[{pos.underlying_id}]")

            if pos.short_quantity > _ZERO:
                unit_m = _short_option_unit_margin(
                    pos=pos, spot_price=clean_spot, schedule=schedule
                )
                inst_margin = quantize_paise(unit_m * pos.contract_multiplier * pos.short_quantity)
            else:
                # Long options already funded upfront by cash premium; optional override multiplier
                inst_margin = quantize_paise(
                    clean_spot
                    * schedule.long_option_margin_multiplier
                    * pos.contract_multiplier
                    * pos.long_quantity
                )
            per_inst_margin[pos.canonical_instrument_id] = inst_margin

        # Defined-risk spread max-loss capping if explicit group bounds are supplied
        if schedule.defined_risk_spread_cap_enabled and spread_groups is not None:
            seen_spread_cids: set[str] = set()
            for member_cids, max_loss_cap in spread_groups:
                for cid in member_cids:
                    if cid in seen_spread_cids:
                        raise AccountingValidationError(
                            f"Instrument '{cid}' cannot appear in multiple spread_groups."
                        )
                    seen_spread_cids.add(cid)
                cap = validate_accounting_non_negative_decimal(max_loss_cap, "spread_max_loss")
                group_sum = sum((per_inst_margin.get(cid, _ZERO) for cid in member_cids), _ZERO)
                if group_sum > cap and group_sum > _ZERO:
                    scale_diff = group_sum - cap
                    # Proportionally reduce member instrument allocations to preserve exact total
                    rem_cap = cap
                    present = [cid for cid in member_cids if cid in per_inst_margin]
                    for idx, cid in enumerate(present):
                        if idx == len(present) - 1:
                            per_inst_margin[cid] = rem_cap
                        else:
                            new_val = quantize_paise((per_inst_margin[cid] * cap) / group_sum)
                            per_inst_margin[cid] = new_val
                            rem_cap -= new_val
                    warnings.append(
                        f"DEFINED_RISK_SPREAD_CAP_APPLIED: reduced margin by {scale_diff} to {cap}."
                    )

        total_initial = sum(per_inst_margin.values(), _ZERO)

        # Optional Phase 9 stress scenario floor integration (always honored when supplied)
        if phase9_stress_worst_loss is not None:
            stress_floor = validate_accounting_non_negative_decimal(
                phase9_stress_worst_loss, "phase9_stress_worst_loss"
            )
            if stress_floor > total_initial:
                total_initial = stress_floor
                warnings.append("PHASE9_STRESS_MARGIN_FLOOR_APPLIED.")
        elif schedule.model_kind == MarginModelKind.PHASE9_STRESS_SCENARIO_MARGIN:
            raise AccountingValidationError(
                "PHASE9_STRESS_SCENARIO_MARGIN requires explicit phase9_stress_worst_loss."
            )

        maint_ratio = (
            schedule.short_option_maintenance_pct / schedule.short_option_initial_spot_notional_pct
            if schedule.short_option_initial_spot_notional_pct > _ZERO
            else Decimal("1")
        )
        total_maint = quantize_paise(total_initial * maint_ratio)

        # Collateral cannot exceed positive available cash balance; shortfall surfaces explicitly
        blocked_collateral = min(max(_ZERO, clean_cash), total_initial)
        available_cash = clean_cash - blocked_collateral
        excess_or_deficit = clean_eq - total_maint

        if blocked_collateral < total_initial:
            warnings.append(
                f"COLLATERAL_DEFICIT: required initial margin ({total_initial}) exceeds "
                f"cash collateral capacity ({blocked_collateral})."
            )

        if clean_eq > _ZERO:
            util = total_initial / clean_eq
        elif total_initial > _ZERO:
            util = None
            warnings.append("INSOLVENT_OR_ZERO_EQUITY_WITH_OPEN_MARGIN.")
        else:
            util = _ZERO

    return MarginRequirementSnapshot(
        schedule_id=schedule.schedule_id,
        model_kind=schedule.model_kind,
        is_assumed_research_model=schedule.is_assumed_research_model,
        currency=schedule.currency,
        as_of_utc=ts,
        initial_margin=total_initial,
        maintenance_margin=total_maint,
        blocked_collateral=blocked_collateral,
        available_cash=available_cash,
        margin_excess_or_deficit=excess_or_deficit,
        utilization_ratio=util,
        per_instrument_initial_margin=MappingProxyType(per_inst_margin),
        warnings=tuple(warnings),
    )


def classify_account_risk_state(
    *,
    schedule: MarginScheduleConfig,
    margin_snapshot: MarginRequirementSnapshot,
    cash_balance: Decimal,
    equity: Decimal,
    actions_taken: Sequence[str] = (),
) -> AccountRiskSnapshot:
    """Evaluate escalating account risk state (`NORMAL` .. `BANKRUPT_STOP_OUT`)."""
    clean_cash = validate_accounting_decimal(cash_balance, "cash_balance")
    clean_eq = validate_accounting_decimal(equity, "equity")

    if clean_eq <= _ZERO:
        state = MarginBreachState.BANKRUPT_STOP_OUT
    elif margin_snapshot.initial_margin == _ZERO:
        state = MarginBreachState.NORMAL
    else:
        util = margin_snapshot.utilization_ratio
        if (
            util is None
            or util >= schedule.liquidation_utilization_ratio
            or clean_eq < margin_snapshot.maintenance_margin
        ):
            state = MarginBreachState.LIQUIDATION_REQUIRED
        elif util >= schedule.restricted_utilization_ratio:
            state = MarginBreachState.RESTRICTED
        elif (
            util >= schedule.breach_utilization_ratio
            or margin_snapshot.blocked_collateral < margin_snapshot.initial_margin
        ):
            state = MarginBreachState.BREACH
        elif util >= schedule.warning_utilization_ratio:
            state = MarginBreachState.WARNING
        else:
            state = MarginBreachState.NORMAL

    return AccountRiskSnapshot(
        as_of_utc=margin_snapshot.as_of_utc,
        breach_state=state,
        equity=clean_eq,
        cash_balance=clean_cash,
        blocked_collateral=margin_snapshot.blocked_collateral,
        available_cash=margin_snapshot.available_cash,
        initial_margin=margin_snapshot.initial_margin,
        maintenance_margin=margin_snapshot.maintenance_margin,
        new_positions_restricted=state
        in {
            MarginBreachState.BREACH,
            MarginBreachState.RESTRICTED,
            MarginBreachState.LIQUIDATION_REQUIRED,
            MarginBreachState.BANKRUPT_STOP_OUT,
        },
        liquidation_required=state
        in {
            MarginBreachState.LIQUIDATION_REQUIRED,
            MarginBreachState.BANKRUPT_STOP_OUT,
        },
        account_insolvent=(state == MarginBreachState.BANKRUPT_STOP_OUT),
        actions_taken=tuple(actions_taken),
    )

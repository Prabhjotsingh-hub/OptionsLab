"""Versioned effective-dated fee schedules & deterministic statutory charge calculator.

Important regulatory safeguard:
- OptionsLab NEVER hardcodes unverified or current statutory Indian tax rates inside code.
- Every rate field must be explicitly provided via `VersionedFeeSchedule` (with citations in
  `authoritative_source_references`). Any omitted/`None` component rate is marked explicitly as
  `StatutoryFeeComponentStatus.UNCONFIGURED_UNAVAILABLE` rather than silently assumed zero, or
  raises `FeeScheduleError` when `strict_require_all_components=True`.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal, InvalidOperation, Overflow
from types import MappingProxyType
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from backtesting.execution._common import (
    MAX_FEE_SCHEDULES_IN_REGISTRY,
    freeze_string_mapping,
    isolated_execution_decimal_context,
    round_charge_amount,
    validate_execution_bool,
    validate_execution_currency,
    validate_execution_date,
    validate_execution_id,
    validate_execution_non_negative_decimal,
    validate_execution_unit_interval_decimal,
)
from backtesting.execution.enums import (
    BrokeragePricingKind,
    ChargeRoundingRule,
    FeeChargeBasis,
    OrderSide,
    StatutoryFeeComponentStatus,
)
from backtesting.execution.exceptions import (
    ExecutionResourceLimitError,
    ExecutionValidationError,
    FeeScheduleError,
)

__all__ = [
    "TransactionCostBreakdown",
    "VersionedFeeSchedule",
    "VersionedFeeScheduleRegistry",
    "calculate_transaction_costs",
]

_ZERO = Decimal("0")


def _empty_str_map() -> Mapping[str, str]:
    return MappingProxyType({})


def _empty_status_map() -> Mapping[str, StatutoryFeeComponentStatus]:
    return MappingProxyType({})


def _validate_charge_rounding_rule(value: object, field_name: str) -> ChargeRoundingRule:
    if isinstance(value, ChargeRoundingRule):
        return value
    if isinstance(value, str):
        cleaned = validate_execution_id(value, field_name).upper()
        try:
            return ChargeRoundingRule(cleaned)
        except ValueError as exc:
            raise ExecutionValidationError(f"Unsupported {field_name}: '{value}'.") from exc
    raise ExecutionValidationError(f"{field_name} must be a ChargeRoundingRule enum or string.")


def _validate_brokerage_kind(value: object) -> BrokeragePricingKind:
    if isinstance(value, BrokeragePricingKind):
        return value
    if isinstance(value, str):
        cleaned = validate_execution_id(value, "brokerage_kind").upper()
        try:
            return BrokeragePricingKind(cleaned)
        except ValueError as exc:
            raise ExecutionValidationError(f"Unsupported BrokeragePricingKind: '{value}'.") from exc
    raise ExecutionValidationError("brokerage_kind must be a BrokeragePricingKind enum or string.")


def _validate_side(value: object) -> OrderSide:
    if isinstance(value, OrderSide):
        return value
    if isinstance(value, str):
        cleaned = validate_execution_id(value, "side").upper()
        try:
            return OrderSide(cleaned)
        except ValueError as exc:
            raise ExecutionValidationError(f"Unsupported OrderSide: '{value}'.") from exc
    raise ExecutionValidationError("side must be an OrderSide enum or string.")


def _validate_fee_basis(value: object) -> FeeChargeBasis:
    if isinstance(value, FeeChargeBasis):
        return value
    if isinstance(value, str):
        cleaned = validate_execution_id(value, "fee_basis").upper()
        try:
            return FeeChargeBasis(cleaned)
        except ValueError as exc:
            raise ExecutionValidationError(f"Unsupported FeeChargeBasis: '{value}'.") from exc
    raise ExecutionValidationError("fee_basis must be a FeeChargeBasis enum or string.")


def _validate_status_mapping(
    value: object,
) -> Mapping[str, StatutoryFeeComponentStatus]:
    if not isinstance(value, Mapping):
        raise ExecutionValidationError("component_statuses must be a mapping.")
    cleaned: dict[str, StatutoryFeeComponentStatus] = {}
    for k, v in sorted(value.items(), key=lambda pair: str(pair[0])):
        ck = validate_execution_id(k, "component_statuses.key")
        if isinstance(v, StatutoryFeeComponentStatus):
            cleaned[ck] = v
        elif isinstance(v, str):
            try:
                cleaned[ck] = StatutoryFeeComponentStatus(v.strip().upper())
            except ValueError as exc:
                raise ExecutionValidationError(
                    f"Unsupported StatutoryFeeComponentStatus: '{v}'."
                ) from exc
        else:
            raise ExecutionValidationError("Invalid status entry in component_statuses.")
    return MappingProxyType(cleaned)


class VersionedFeeSchedule(BaseModel):
    """Immutable effective-dated transaction fee & statutory charge schedule.

    Every statutory/exchange rate is caller-supplied for a given `[effective_from_date,
    effective_to_date]` historical window and carries explicit regulatory citations.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schedule_id: str
    jurisdiction: str
    exchange: str
    segment: str
    currency: str
    effective_from_date: date
    effective_to_date: date | None = None
    authoritative_source_references: tuple[str, ...]
    brokerage_kind: BrokeragePricingKind = BrokeragePricingKind.FLAT_PER_ORDER
    brokerage_value: Decimal | None = None
    brokerage_min_per_order: Decimal = Decimal("0")
    brokerage_max_per_order: Decimal | None = None
    apply_brokerage_per_order_once: bool = True
    exchange_txn_rate_on_premium: Decimal | None = None
    clearing_charge_rate_on_premium: Decimal | None = None
    stt_sell_rate_on_premium: Decimal | None = None
    stt_exercise_rate_on_settlement: Decimal | None = None
    sebi_turnover_rate: Decimal | None = None
    ipft_rate_on_premium: Decimal | None = None
    stamp_duty_buy_rate_on_premium: Decimal | None = None
    gst_rate: Decimal | None = None
    other_statutory_rate_on_premium: Decimal | None = None
    rounding_rule: ChargeRoundingRule = ChargeRoundingRule.HALF_EVEN_PAISE
    stt_rounding_rule: ChargeRoundingRule = ChargeRoundingRule.HALF_UP_RUPEE
    strict_require_all_components: bool = False
    metadata: Mapping[str, str] = Field(default_factory=_empty_str_map)

    @field_validator("schedule_id", mode="before")
    @classmethod
    def _val_sid(cls, value: object) -> str:
        return validate_execution_id(value, "schedule_id")

    @field_validator("jurisdiction", "exchange", "segment", mode="before")
    @classmethod
    def _val_upper_tags(cls, value: object, info: Any) -> str:
        return validate_execution_id(value, str(info.field_name)).upper()

    @field_validator("currency", mode="before")
    @classmethod
    def _val_currency(cls, value: object) -> str:
        return validate_execution_currency(value, "currency")

    @field_validator("effective_from_date", mode="before")
    @classmethod
    def _val_eff_from(cls, value: object) -> date:
        return validate_execution_date(value, "effective_from_date")

    @field_validator("effective_to_date", mode="before")
    @classmethod
    def _val_eff_to(cls, value: object) -> date | None:
        if value is None:
            return None
        return validate_execution_date(value, "effective_to_date")

    @field_validator("authoritative_source_references", mode="before")
    @classmethod
    def _val_refs(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ExecutionValidationError(
                "authoritative_source_references must be a non-empty sequence of citation strings."
            )
        cleaned = tuple(
            validate_execution_id(item, f"authoritative_source_references[{idx}]", max_length=256)
            for idx, item in enumerate(value)
        )
        if not cleaned:
            raise ExecutionValidationError(
                "authoritative_source_references must cite at least one source or explicit policy."
            )
        return cleaned

    @field_validator("brokerage_kind", mode="before")
    @classmethod
    def _val_brok_kind(cls, value: object) -> BrokeragePricingKind:
        return _validate_brokerage_kind(value)

    @field_validator(
        "brokerage_value",
        "brokerage_min_per_order",
        "brokerage_max_per_order",
        mode="before",
    )
    @classmethod
    def _val_brok_vals(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator(
        "exchange_txn_rate_on_premium",
        "clearing_charge_rate_on_premium",
        "stt_sell_rate_on_premium",
        "stt_exercise_rate_on_settlement",
        "sebi_turnover_rate",
        "ipft_rate_on_premium",
        "stamp_duty_buy_rate_on_premium",
        "gst_rate",
        "other_statutory_rate_on_premium",
        mode="before",
    )
    @classmethod
    def _val_rates(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_execution_unit_interval_decimal(
            value, str(info.field_name), allow_zero=True
        )

    @field_validator(
        "apply_brokerage_per_order_once",
        "strict_require_all_components",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return validate_execution_bool(value, str(info.field_name))

    @field_validator("rounding_rule", mode="before")
    @classmethod
    def _val_rr(cls, value: object) -> ChargeRoundingRule:
        return _validate_charge_rounding_rule(value, "rounding_rule")

    @field_validator("stt_rounding_rule", mode="before")
    @classmethod
    def _val_stt_rr(cls, value: object) -> ChargeRoundingRule:
        return _validate_charge_rounding_rule(value, "stt_rounding_rule")

    @field_validator("metadata", mode="before")
    @classmethod
    def _val_meta_before(cls, value: object) -> Mapping[str, str]:
        return freeze_string_mapping(value, "metadata")

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_schedule_invariants(self) -> VersionedFeeSchedule:
        object.__setattr__(self, "metadata", freeze_string_mapping(self.metadata, "metadata"))
        if self.effective_to_date is not None and self.effective_to_date < self.effective_from_date:
            raise ExecutionValidationError(
                f"effective_to_date ({self.effective_to_date}) cannot precede "
                f"effective_from_date ({self.effective_from_date})."
            )
        if (
            self.brokerage_max_per_order is not None
            and self.brokerage_max_per_order < self.brokerage_min_per_order
        ):
            raise ExecutionValidationError(
                "brokerage_max_per_order cannot be less than brokerage_min_per_order."
            )
        if (
            self.brokerage_kind == BrokeragePricingKind.PERCENT_OF_PREMIUM_CAPPED
            and self.brokerage_value is not None
            and self.brokerage_value >= Decimal("1")
        ):
            raise ExecutionValidationError(
                "PERCENT_OF_PREMIUM_CAPPED brokerage_value must be a fraction < 1."
            )
        return self

    def is_effective_on(self, as_of_date: date) -> bool:
        """Return True iff `as_of_date` falls within inclusive `[effective_from_date, to_date]`."""
        checked = validate_execution_date(as_of_date, "as_of_date")
        if checked < self.effective_from_date:
            return False
        return self.effective_to_date is None or checked <= self.effective_to_date


class TransactionCostBreakdown(BaseModel):
    """Immutable decomposed transaction fee & statutory levy breakdown for one execution or fill."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schedule_id: str
    fee_basis: FeeChargeBasis
    side: OrderSide
    currency: str
    premium_turnover: Decimal
    settlement_notional: Decimal = Decimal("0")
    brokerage: Decimal = Decimal("0")
    exchange_txn_charge: Decimal = Decimal("0")
    clearing_charge: Decimal = Decimal("0")
    stt: Decimal = Decimal("0")
    sebi_turnover_charge: Decimal = Decimal("0")
    ipft_charge: Decimal = Decimal("0")
    stamp_duty: Decimal = Decimal("0")
    taxable_service_base: Decimal = Decimal("0")
    gst: Decimal = Decimal("0")
    other_statutory_charge: Decimal = Decimal("0")
    total_charges: Decimal = Decimal("0")
    component_statuses: Mapping[str, StatutoryFeeComponentStatus] = Field(
        default_factory=_empty_status_map
    )
    unavailable_components: tuple[str, ...] = ()

    @field_validator("schedule_id", mode="before")
    @classmethod
    def _val_sid(cls, value: object) -> str:
        return validate_execution_id(value, "schedule_id")

    @field_validator("fee_basis", mode="before")
    @classmethod
    def _val_basis(cls, value: object) -> FeeChargeBasis:
        return _validate_fee_basis(value)

    @field_validator("side", mode="before")
    @classmethod
    def _val_side(cls, value: object) -> OrderSide:
        return _validate_side(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _val_currency(cls, value: object) -> str:
        return validate_execution_currency(value, "currency")

    @field_validator(
        "premium_turnover",
        "settlement_notional",
        "brokerage",
        "exchange_txn_charge",
        "clearing_charge",
        "stt",
        "sebi_turnover_charge",
        "ipft_charge",
        "stamp_duty",
        "taxable_service_base",
        "gst",
        "other_statutory_charge",
        "total_charges",
        mode="before",
    )
    @classmethod
    def _val_amounts(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))

    @field_validator("component_statuses", mode="before")
    @classmethod
    def _val_statuses_before(cls, value: object) -> Mapping[str, StatutoryFeeComponentStatus]:
        return _validate_status_mapping(value)

    @field_serializer("component_statuses")
    def _serialize_statuses(
        self, value: Mapping[str, StatutoryFeeComponentStatus]
    ) -> dict[str, str]:
        return {k: v.value for k, v in value.items()}

    @model_validator(mode="after")
    def _validate_breakdown_invariants(self) -> TransactionCostBreakdown:
        object.__setattr__(
            self, "component_statuses", _validate_status_mapping(self.component_statuses)
        )
        cleaned_unavail = tuple(
            validate_execution_id(item, "unavailable_components")
            for item in self.unavailable_components
        )
        object.__setattr__(self, "unavailable_components", cleaned_unavail)
        with isolated_execution_decimal_context():
            expected_service_base = (
                self.brokerage
                + self.exchange_txn_charge
                + self.clearing_charge
                + self.sebi_turnover_charge
                + self.ipft_charge
            )
            if self.taxable_service_base != expected_service_base:
                raise ExecutionValidationError(
                    f"taxable_service_base ({self.taxable_service_base}) mismatches sum of "
                    f"taxable fee components ({expected_service_base})."
                )
            expected_total = (
                expected_service_base
                + self.stt
                + self.stamp_duty
                + self.gst
                + self.other_statutory_charge
            )
            if self.total_charges != expected_total:
                raise ExecutionValidationError(
                    f"total_charges ({self.total_charges}) mismatches sum of fee components "
                    f"({expected_total})."
                )
        return self


class VersionedFeeScheduleRegistry:
    """Immutable-snapshot lookup registry enforcing non-overlapping effective date windows."""

    def __init__(self, schedules: Sequence[VersionedFeeSchedule]) -> None:
        if isinstance(schedules, (str, bytes)) or not isinstance(schedules, Sequence):
            raise FeeScheduleError("schedules must be a sequence of VersionedFeeSchedule objects.")
        if len(schedules) > MAX_FEE_SCHEDULES_IN_REGISTRY:
            raise ExecutionResourceLimitError(
                f"Fee schedule registry size ({len(schedules)}) exceeds limit "
                f"({MAX_FEE_SCHEDULES_IN_REGISTRY})."
            )
        seen_ids: set[str] = set()
        validated: list[VersionedFeeSchedule] = []
        for idx, item in enumerate(schedules):
            if not isinstance(item, VersionedFeeSchedule):
                raise FeeScheduleError(
                    f"schedules[{idx}] must be VersionedFeeSchedule, got {type(item).__name__}."
                )
            if item.schedule_id in seen_ids:
                raise FeeScheduleError(f"Duplicate fee schedule_id: '{item.schedule_id}'.")
            seen_ids.add(item.schedule_id)
            validated.append(item)

        # Group by venue scope and validate zero overlapping effective date windows
        grouped: dict[tuple[str, str, str, str], list[VersionedFeeSchedule]] = {}
        for sched in validated:
            key = (sched.jurisdiction, sched.exchange, sched.segment, sched.currency)
            grouped.setdefault(key, []).append(sched)

        sorted_all: list[VersionedFeeSchedule] = []
        for key, group in grouped.items():
            ordered = sorted(group, key=lambda s: (s.effective_from_date, s.schedule_id))
            for prev, curr in itertools.pairwise(ordered):
                if (
                    prev.effective_to_date is None
                    or prev.effective_to_date >= curr.effective_from_date
                ):
                    raise FeeScheduleError(
                        f"Overlapping effective date window in scope {key}: "
                        f"'{prev.schedule_id}' ({prev.effective_from_date}.."
                        f"{prev.effective_to_date}) overlaps '{curr.schedule_id}' "
                        f"({curr.effective_from_date}..{curr.effective_to_date})."
                    )
            sorted_all.extend(ordered)

        self._schedules: tuple[VersionedFeeSchedule, ...] = tuple(
            sorted(
                sorted_all,
                key=lambda s: (
                    s.jurisdiction,
                    s.exchange,
                    s.segment,
                    s.currency,
                    s.effective_from_date,
                    s.schedule_id,
                ),
            )
        )

    @property
    def schedules(self) -> tuple[VersionedFeeSchedule, ...]:
        """Return canonically ordered immutable fee schedules."""
        return self._schedules

    def resolve_schedule(
        self,
        *,
        as_of_date: date,
        exchange: str,
        segment: str,
        currency: str,
        jurisdiction: str | None = None,
    ) -> VersionedFeeSchedule:
        """Resolve single active schedule for exact date & venue or raise FeeScheduleError."""
        checked_date = validate_execution_date(as_of_date, "as_of_date")
        clean_exch = validate_execution_id(exchange, "exchange").upper()
        clean_seg = validate_execution_id(segment, "segment").upper()
        clean_ccy = validate_execution_currency(currency, "currency")
        clean_jur = (
            validate_execution_id(jurisdiction, "jurisdiction").upper()
            if jurisdiction is not None
            else None
        )
        matches = [
            sched
            for sched in self._schedules
            if sched.exchange == clean_exch
            and sched.segment == clean_seg
            and sched.currency == clean_ccy
            and (clean_jur is None or sched.jurisdiction == clean_jur)
            and sched.is_effective_on(checked_date)
        ]
        if not matches:
            raise FeeScheduleError(
                f"No VersionedFeeSchedule effective on {checked_date.isoformat()} for "
                f"exchange={clean_exch}, segment={clean_seg}, currency={clean_ccy}."
            )
        if len(matches) > 1:
            raise FeeScheduleError(
                f"Ambiguous VersionedFeeSchedule matches ({len(matches)}) on "
                f"{checked_date.isoformat()} for exchange={clean_exch}, segment={clean_seg}; "
                "specify jurisdiction explicitly."
            )
        return matches[0]


def _compute_rate_component(
    *,
    component_name: str,
    base_amount: Decimal,
    rate: Decimal | None,
    rounding_rule: ChargeRoundingRule,
    statuses: dict[str, StatutoryFeeComponentStatus],
    unavailable: list[str],
    exempt: bool = False,
) -> Decimal:
    if exempt:
        statuses[component_name] = StatutoryFeeComponentStatus.EXPLICITLY_EXEMPT_OR_ZERO
        return _ZERO
    if rate is None:
        statuses[component_name] = StatutoryFeeComponentStatus.UNCONFIGURED_UNAVAILABLE
        unavailable.append(component_name)
        return _ZERO
    if rate == _ZERO:
        statuses[component_name] = StatutoryFeeComponentStatus.EXPLICITLY_EXEMPT_OR_ZERO
        return _ZERO
    statuses[component_name] = StatutoryFeeComponentStatus.COMPUTED
    return round_charge_amount(base_amount * rate, rounding_rule)


def _compute_brokerage_component(
    *,
    schedule: VersionedFeeSchedule,
    premium_turnover: Decimal,
    filled_quantity: Decimal,
    prior_cumulative_brokerage: Decimal,
    is_additional_partial_fill: bool,
    statuses: dict[str, StatutoryFeeComponentStatus],
    unavailable: list[str],
) -> Decimal:
    if schedule.brokerage_value is None:
        statuses["brokerage"] = StatutoryFeeComponentStatus.UNCONFIGURED_UNAVAILABLE
        unavailable.append("brokerage")
        return _ZERO

    if schedule.brokerage_kind == BrokeragePricingKind.FLAT_PER_ORDER:
        if is_additional_partial_fill and schedule.apply_brokerage_per_order_once:
            statuses["brokerage"] = StatutoryFeeComponentStatus.EXPLICITLY_EXEMPT_OR_ZERO
            return _ZERO
        raw_brok = schedule.brokerage_value
    elif schedule.brokerage_kind == BrokeragePricingKind.FLAT_PER_CONTRACT:
        raw_brok = filled_quantity * schedule.brokerage_value
    else:
        raw_brok = premium_turnover * schedule.brokerage_value

    rounded_brok = round_charge_amount(raw_brok, schedule.rounding_rule)
    # Apply per-order min on the first fill when configured, and cap cumulatively by max_per_order
    if not is_additional_partial_fill and rounded_brok < schedule.brokerage_min_per_order:
        rounded_brok = round_charge_amount(schedule.brokerage_min_per_order, schedule.rounding_rule)
    if schedule.brokerage_max_per_order is not None:
        remaining_cap = schedule.brokerage_max_per_order - prior_cumulative_brokerage
        if remaining_cap <= _ZERO:
            rounded_brok = _ZERO
        elif rounded_brok > remaining_cap:
            rounded_brok = round_charge_amount(remaining_cap, schedule.rounding_rule)

    if rounded_brok == _ZERO:
        statuses["brokerage"] = StatutoryFeeComponentStatus.EXPLICITLY_EXEMPT_OR_ZERO
    else:
        statuses["brokerage"] = StatutoryFeeComponentStatus.COMPUTED
    return rounded_brok


def calculate_transaction_costs(
    *,
    schedule: VersionedFeeSchedule,
    trade_date: date,
    side: OrderSide,
    currency: str,
    premium_turnover: Decimal,
    filled_quantity: Decimal,
    fee_basis: FeeChargeBasis = FeeChargeBasis.OPTION_TURNOVER_TRADE,
    settlement_notional: Decimal = Decimal("0"),
    prior_cumulative_brokerage: Decimal = Decimal("0"),
    is_additional_partial_fill: bool = False,
) -> TransactionCostBreakdown:
    """Compute exact pure-Decimal decomposed transaction fees against an effective schedule."""
    if not isinstance(schedule, VersionedFeeSchedule):
        raise FeeScheduleError("schedule must be a valid VersionedFeeSchedule.")
    checked_date = validate_execution_date(trade_date, "trade_date")
    if not schedule.is_effective_on(checked_date):
        raise FeeScheduleError(
            f"Fee schedule '{schedule.schedule_id}' is not effective on {checked_date.isoformat()}."
        )
    clean_ccy = validate_execution_currency(currency, "currency")
    if clean_ccy != schedule.currency:
        raise FeeScheduleError(
            f"Currency '{clean_ccy}' does not match fee schedule currency '{schedule.currency}'."
        )
    clean_side = _validate_side(side)
    clean_basis = _validate_fee_basis(fee_basis)
    clean_turnover = validate_execution_non_negative_decimal(premium_turnover, "premium_turnover")
    clean_qty = validate_execution_non_negative_decimal(filled_quantity, "filled_quantity")
    clean_settle = validate_execution_non_negative_decimal(
        settlement_notional, "settlement_notional"
    )
    clean_prior_brok = validate_execution_non_negative_decimal(
        prior_cumulative_brokerage, "prior_cumulative_brokerage"
    )
    clean_addl = validate_execution_bool(is_additional_partial_fill, "is_additional_partial_fill")

    try:
        with isolated_execution_decimal_context():
            statuses: dict[str, StatutoryFeeComponentStatus] = {}
            unavailable: list[str] = []

            brokerage = _compute_brokerage_component(
                schedule=schedule,
                premium_turnover=clean_turnover,
                filled_quantity=clean_qty,
                prior_cumulative_brokerage=clean_prior_brok,
                is_additional_partial_fill=clean_addl,
                statuses=statuses,
                unavailable=unavailable,
            )
            exchange_txn = _compute_rate_component(
                component_name="exchange_txn_charge",
                base_amount=clean_turnover,
                rate=schedule.exchange_txn_rate_on_premium,
                rounding_rule=schedule.rounding_rule,
                statuses=statuses,
                unavailable=unavailable,
            )
            clearing = _compute_rate_component(
                component_name="clearing_charge",
                base_amount=clean_turnover,
                rate=schedule.clearing_charge_rate_on_premium,
                rounding_rule=schedule.rounding_rule,
                statuses=statuses,
                unavailable=unavailable,
            )
            sebi = _compute_rate_component(
                component_name="sebi_turnover_charge",
                base_amount=clean_turnover,
                rate=schedule.sebi_turnover_rate,
                rounding_rule=schedule.rounding_rule,
                statuses=statuses,
                unavailable=unavailable,
            )
            ipft = _compute_rate_component(
                component_name="ipft_charge",
                base_amount=clean_turnover,
                rate=schedule.ipft_rate_on_premium,
                rounding_rule=schedule.rounding_rule,
                statuses=statuses,
                unavailable=unavailable,
            )
            other_stat = _compute_rate_component(
                component_name="other_statutory_charge",
                base_amount=clean_turnover,
                rate=schedule.other_statutory_rate_on_premium,
                rounding_rule=schedule.rounding_rule,
                statuses=statuses,
                unavailable=unavailable,
            )

            # STT statutory rule:
            # - Market trade: BUY side exempt; SELL side taxed on premium_turnover
            # - Option exercise settlement: holder BUY exercise taxed on settlement_notional
            if clean_basis == FeeChargeBasis.OPTION_TURNOVER_TRADE:
                stt = _compute_rate_component(
                    component_name="stt",
                    base_amount=clean_turnover,
                    rate=schedule.stt_sell_rate_on_premium,
                    rounding_rule=schedule.stt_rounding_rule,
                    statuses=statuses,
                    unavailable=unavailable,
                    exempt=(clean_side == OrderSide.BUY),
                )
            else:
                stt = _compute_rate_component(
                    component_name="stt",
                    base_amount=clean_settle,
                    rate=schedule.stt_exercise_rate_on_settlement,
                    rounding_rule=schedule.stt_rounding_rule,
                    statuses=statuses,
                    unavailable=unavailable,
                    exempt=(clean_side == OrderSide.SELL),
                )

            # Stamp duty statutory rule: BUY side trade only (exempt on SELL and exercise)
            stamp_exempt = (
                clean_side == OrderSide.SELL
                or clean_basis == FeeChargeBasis.OPTION_EXERCISE_SETTLEMENT
            )
            stamp_duty = _compute_rate_component(
                component_name="stamp_duty",
                base_amount=clean_turnover,
                rate=schedule.stamp_duty_buy_rate_on_premium,
                rounding_rule=schedule.rounding_rule,
                statuses=statuses,
                unavailable=unavailable,
                exempt=stamp_exempt,
            )

            taxable_service_base = brokerage + exchange_txn + clearing + sebi + ipft
            gst = _compute_rate_component(
                component_name="gst",
                base_amount=taxable_service_base,
                rate=schedule.gst_rate,
                rounding_rule=schedule.rounding_rule,
                statuses=statuses,
                unavailable=unavailable,
            )

            if schedule.strict_require_all_components and unavailable:
                raise FeeScheduleError(
                    f"Fee schedule '{schedule.schedule_id}' has strict_require_all_components=True "
                    f"but component rate(s) are unconfigured: {', '.join(sorted(unavailable))}."
                )

            total_charges = taxable_service_base + stt + stamp_duty + gst + other_stat
            return TransactionCostBreakdown(
                schedule_id=schedule.schedule_id,
                fee_basis=clean_basis,
                side=clean_side,
                currency=clean_ccy,
                premium_turnover=clean_turnover,
                settlement_notional=clean_settle,
                brokerage=brokerage,
                exchange_txn_charge=exchange_txn,
                clearing_charge=clearing,
                stt=stt,
                sebi_turnover_charge=sebi,
                ipft_charge=ipft,
                stamp_duty=stamp_duty,
                taxable_service_base=taxable_service_base,
                gst=gst,
                other_statutory_charge=other_stat,
                total_charges=total_charges,
                component_statuses=MappingProxyType(statuses),
                unavailable_components=tuple(sorted(unavailable)),
            )
    except (InvalidOperation, Overflow) as exc:
        raise FeeScheduleError(f"Decimal arithmetic overflow computing fees: {exc}") from exc

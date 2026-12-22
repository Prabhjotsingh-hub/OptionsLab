"""Execution audit summary aggregation and canonical reporting utilities."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from backtesting.execution._common import (
    compute_execution_sha256,
    isolated_execution_decimal_context,
    validate_execution_int,
    validate_execution_non_negative_decimal,
)
from backtesting.execution.enums import ExecutionProvenanceFlag, OrderStatus
from backtesting.execution.exceptions import ExecutionValidationError
from backtesting.execution.models import ExecutionReport

__all__ = [
    "ExecutionAuditSummary",
    "summarize_execution_reports",
]

_ZERO = Decimal("0")


class ExecutionAuditSummary(BaseModel):
    """Aggregate execution audit statistics across deterministic simulation reports."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_orders: int
    filled_orders: int
    partially_filled_orders: int
    cancelled_orders: int
    rejected_orders: int
    expired_orders: int
    total_fill_events: int
    total_gross_notional: Decimal
    total_fees: Decimal
    total_slippage_and_impact_cost: Decimal
    provenance_flags_present: tuple[ExecutionProvenanceFlag, ...]
    summary_sha256: str

    @field_validator(
        "total_orders",
        "filled_orders",
        "partially_filled_orders",
        "cancelled_orders",
        "rejected_orders",
        "expired_orders",
        "total_fill_events",
        mode="before",
    )
    @classmethod
    def _val_counts(cls, value: object, info: Any) -> int:
        return validate_execution_int(value, str(info.field_name), minimum=0, maximum=1_000_000)

    @field_validator(
        "total_gross_notional",
        "total_fees",
        "total_slippage_and_impact_cost",
        mode="before",
    )
    @classmethod
    def _val_nonneg(cls, value: object, info: Any) -> Decimal:
        return validate_execution_non_negative_decimal(value, str(info.field_name))


def summarize_execution_reports(reports: Sequence[ExecutionReport]) -> ExecutionAuditSummary:
    """Compute canonical pure-Decimal summary across a batch of `ExecutionReport`s."""
    if isinstance(reports, (str, bytes)) or not isinstance(reports, Sequence):
        raise ExecutionValidationError("reports must be a sequence of ExecutionReport instances.")
    for idx, rep in enumerate(reports):
        if not isinstance(rep, ExecutionReport):
            raise ExecutionValidationError(
                f"reports[{idx}] must be ExecutionReport, got {type(rep).__name__}."
            )

    filled = sum(1 for r in reports if r.order_state.status == OrderStatus.FILLED)
    partial = sum(1 for r in reports if r.order_state.status == OrderStatus.PARTIALLY_FILLED)
    cancelled = sum(1 for r in reports if r.order_state.status == OrderStatus.CANCELLED)
    rejected = sum(1 for r in reports if r.order_state.status == OrderStatus.REJECTED)
    expired = sum(1 for r in reports if r.order_state.status == OrderStatus.EXPIRED)
    fill_events = sum(len(r.fills) for r in reports)

    flags_seen: list[ExecutionProvenanceFlag] = []
    for rep in reports:
        for flag in rep.order_state.provenance_flags:
            if flag not in flags_seen:
                flags_seen.append(flag)

    with isolated_execution_decimal_context():
        gross = sum((r.total_gross_notional for r in reports), _ZERO)
        fees = sum((r.total_fees for r in reports), _ZERO)
        slip = sum((r.total_slippage_and_impact_cost for r in reports), _ZERO)

    ordered_flags = tuple(sorted(flags_seen, key=lambda f: f.value))
    digest = compute_execution_sha256(
        {
            "total_orders": len(reports),
            "filled_orders": filled,
            "total_gross_notional": gross,
            "total_fees": fees,
            "total_slippage_and_impact_cost": slip,
            "reports": [r.report_sha256 for r in reports],
        }
    )
    return ExecutionAuditSummary(
        total_orders=len(reports),
        filled_orders=filled,
        partially_filled_orders=partial,
        cancelled_orders=cancelled,
        rejected_orders=rejected,
        expired_orders=expired,
        total_fill_events=fill_events,
        total_gross_notional=gross,
        total_fees=fees,
        total_slippage_and_impact_cost=slip,
        provenance_flags_present=ordered_flags,
        summary_sha256=digest,
    )

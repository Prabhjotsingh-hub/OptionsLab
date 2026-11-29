"""Domain models for multi-leg strategy expiry payoff and risk analysis."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import BreakEvenStructureKind, StrategyBreakEvenStatus
from core.exceptions import DomainValidationError
from core.models.payoff import PayoffBound
from core.validators import (
    calculation_decimal_context,
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_optional_non_negative_decimal,
    validate_strict_date,
)


class LegPayoffPoint(BaseModel):
    """Represents a single StrategyLeg's expiry payoff and net P&L at a specific spot price.

    Field semantics:
    - `leg_index`: Zero-based index of the leg within `strategy.legs` (`>= 0`).
    - `contract_id`: Identifier of the leg's `OptionContract`.
    - `expiry_price`: Underlying asset spot price at expiration ($S_T \\ge 0$).
    - `expiry_payoff`: Signed terminal payoff for this leg at `expiry_price`
      (`+intrinsic * quantity * multiplier` for `LONG`,
      `-intrinsic * quantity * multiplier` for `SHORT`).
    - `net_pnl`: Signed net profit or loss for this leg including entry premium and
      transaction costs (`expiry_payoff + leg.net_initial_cash_flow`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    leg_index: int
    contract_id: str
    expiry_price: Decimal
    expiry_payoff: Decimal
    net_pnl: Decimal

    @field_validator("leg_index", mode="before")
    @classmethod
    def _validate_leg_index(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise DomainValidationError("leg_index must be a non-negative integer.")
        if value < 0:
            raise DomainValidationError("leg_index must be a non-negative integer (>= 0).")
        return value

    @field_validator("contract_id", mode="before")
    @classmethod
    def _validate_contract_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "contract_id")

    @field_validator("expiry_price", mode="before")
    @classmethod
    def _validate_expiry_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "expiry_price")

    @field_validator("expiry_payoff", mode="before")
    @classmethod
    def _validate_expiry_payoff(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "expiry_payoff")

    @field_validator("net_pnl", mode="before")
    @classmethod
    def _validate_net_pnl(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "net_pnl")


class StrategyPayoffPoint(BaseModel):
    """Represents the aggregated strategy expiry payoff and net P&L at a single spot price.

    Field semantics & aggregation contract:
    - `expiry_price`: Underlying asset spot price at expiration ($S_T \\ge 0$).
    - Each leg's public `expiry_payoff` and `net_pnl` follow the established Phase 2
      `Decimal` calculation convention (`leg_expiry_payoff + leg.net_initial_cash_flow`).
    - `expiry_payoff`: Deterministic left-to-right sum (`0..n-1`) of leg-level public
      `expiry_payoff` values inside `calculation_decimal_context()`.
    - `net_pnl`: Deterministic left-to-right sum (`0..n-1`) of leg-level public `net_pnl`
      values inside `calculation_decimal_context()`.
    - `leg_payoffs`: Optional immutable per-leg payoff breakdown at `expiry_price`. When
      populated, validators enforce consistency with this same deterministic `Decimal`
      summation order rather than comparing against differently ordered operations or
      exact-rational report totals.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    expiry_price: Decimal
    expiry_payoff: Decimal
    net_pnl: Decimal
    leg_payoffs: tuple[LegPayoffPoint, ...] = Field(default=())

    @field_validator("expiry_price", mode="before")
    @classmethod
    def _validate_expiry_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "expiry_price")

    @field_validator("expiry_payoff", mode="before")
    @classmethod
    def _validate_expiry_payoff(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "expiry_payoff")

    @field_validator("net_pnl", mode="before")
    @classmethod
    def _validate_net_pnl(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "net_pnl")

    @field_validator("leg_payoffs", mode="before")
    @classmethod
    def _validate_leg_payoffs(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError("leg_payoffs must be a sequence of LegPayoffPoint items.")
        return tuple(value)

    @model_validator(mode="after")
    def _validate_point_invariants(self) -> StrategyPayoffPoint:
        if len(self.leg_payoffs) > 0:
            with calculation_decimal_context():
                for expected_idx, lp in enumerate(self.leg_payoffs):
                    if lp.leg_index != expected_idx:
                        raise DomainValidationError(
                            f"StrategyPayoffPoint leg_payoffs must have sequential leg_index "
                            f"values 0..{len(self.leg_payoffs) - 1}; received {lp.leg_index} "
                            f"at index {expected_idx}."
                        )
                    if lp.expiry_price != self.expiry_price:
                        raise DomainValidationError(
                            f"LegPayoffPoint at index {expected_idx} has expiry_price "
                            f"({lp.expiry_price}) that does not match StrategyPayoffPoint "
                            f"expiry_price ({self.expiry_price})."
                        )
                sum_expiry_payoff = sum(
                    (lp.expiry_payoff for lp in self.leg_payoffs),
                    start=Decimal("0.00"),
                )
                if sum_expiry_payoff != self.expiry_payoff:
                    raise DomainValidationError(
                        f"StrategyPayoffPoint expiry_payoff ({self.expiry_payoff}) must equal "
                        f"sum of leg_payoffs expiry_payoff ({sum_expiry_payoff})."
                    )
                sum_net_pnl = sum(
                    (lp.net_pnl for lp in self.leg_payoffs),
                    start=Decimal("0.00"),
                )
                if sum_net_pnl != self.net_pnl:
                    raise DomainValidationError(
                        f"StrategyPayoffPoint net_pnl ({self.net_pnl}) must equal "
                        f"sum of leg_payoffs net_pnl ({sum_net_pnl})."
                    )
        return self


class StrategyBreakEvenSegment(BaseModel):
    """Represents a single connected component of a strategy's break-even price set.

    Segment shapes and `is_exact` semantics:
    - `POINT`: Isolated root $S_T^* \\ge 0$ (`price` is non-null, `lower_bound=None`,
      `upper_bound=None`, `upper_unbounded=False`). `is_exact` is `True` iff
      `Fraction(price)` equals the exact rational root.
    - Bounded `INTERVAL`: Closed interval $[a, b]$ with $0 \\le a < b$ (`price=None`,
      `lower_bound=a`, `upper_bound=b`, `upper_unbounded=False`). `is_exact` is `True`
      iff both `Fraction(lower_bound)` and `Fraction(upper_bound)` equal their exact
      rational endpoints.
    - Upper-unbounded `INTERVAL`: Ray $[a, \\infty)$ with $a \\ge 0$ (`price=None`,
      `lower_bound=a`, `upper_bound=None`, `upper_unbounded=True`). `is_exact` is `True`
      iff `Fraction(lower_bound)` equals the exact rational lower endpoint.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: BreakEvenStructureKind
    price: Decimal | None = None
    lower_bound: Decimal | None = None
    upper_bound: Decimal | None = None
    upper_unbounded: bool = False
    is_exact: bool = True

    @field_validator("price", mode="before")
    @classmethod
    def _validate_price(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "price")

    @field_validator("lower_bound", mode="before")
    @classmethod
    def _validate_lower_bound(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "lower_bound")

    @field_validator("upper_bound", mode="before")
    @classmethod
    def _validate_upper_bound(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "upper_bound")

    @field_validator("upper_unbounded", mode="before")
    @classmethod
    def _validate_upper_unbounded(cls, value: object) -> bool:
        if not isinstance(value, bool):
            raise DomainValidationError("upper_unbounded must be a boolean.")
        return value

    @field_validator("is_exact", mode="before")
    @classmethod
    def _validate_is_exact(cls, value: object) -> bool:
        if not isinstance(value, bool):
            raise DomainValidationError("is_exact must be a boolean.")
        return value

    @model_validator(mode="after")
    def _validate_segment_invariants(self) -> StrategyBreakEvenSegment:
        if self.kind == BreakEvenStructureKind.POINT:
            if self.price is None:
                raise DomainValidationError(
                    "StrategyBreakEvenSegment with kind 'POINT' must specify a non-negative price."
                )
            if self.lower_bound is not None or self.upper_bound is not None or self.upper_unbounded:
                raise DomainValidationError(
                    "StrategyBreakEvenSegment with kind 'POINT' must not specify interval bounds "
                    "or upper_unbounded=True."
                )
        else:
            # Exhaustive branch for BreakEvenStructureKind.INTERVAL
            if self.price is not None:
                raise DomainValidationError(
                    "StrategyBreakEvenSegment with kind 'INTERVAL' must have price=None."
                )
            if self.lower_bound is None:
                raise DomainValidationError(
                    "StrategyBreakEvenSegment with kind 'INTERVAL' must specify a "
                    "non-negative lower_bound."
                )
            if self.upper_unbounded:
                if self.upper_bound is not None:
                    raise DomainValidationError(
                        "StrategyBreakEvenSegment with upper_unbounded=True must have "
                        "upper_bound=None."
                    )
            else:
                if self.upper_bound is None:
                    raise DomainValidationError(
                        "StrategyBreakEvenSegment with upper_unbounded=False must specify "
                        "an upper_bound."
                    )
                if self.upper_bound <= self.lower_bound:
                    raise DomainValidationError(
                        f"StrategyBreakEvenSegment upper_bound ({self.upper_bound}) must be "
                        f"strictly greater than lower_bound ({self.lower_bound}) for an "
                        f"'INTERVAL'; use 'POINT' for a single price."
                    )
        return self

    @property
    def start_price(self) -> Decimal:
        """Return the starting underlying price of this segment (`price` or `lower_bound`)."""
        if self.kind == BreakEvenStructureKind.POINT:
            return self.price  # type: ignore[return-value]
        return self.lower_bound  # type: ignore[return-value]

    def contains_price(self, expiry_price: Decimal) -> bool:
        """Return True if `expiry_price` lies inside this break-even point or interval."""
        if self.kind == BreakEvenStructureKind.POINT:
            return expiry_price == self.price
        start = self.start_price
        if self.upper_unbounded:
            return expiry_price >= start
        return start <= expiry_price <= self.upper_bound  # type: ignore[operator]


class StrategyBreakEvenResult(BaseModel):
    """Represents the complete break-even underlying price set of a strategy at expiration.

    State invariants:
    - `NONE`: `segments` is empty and `reason` explains why no non-negative underlying price
      achieves zero net P&L.
    - `SINGLE_POINT`: `segments` contains exactly 1 `POINT` segment and `reason` is `None`.
    - `MULTIPLE_POINTS`: `segments` contains 2 or more segments, all of kind `POINT`, and
      `reason` is `None`.
    - `INTERVAL`: `segments` contains 1 or more segments with at least one `INTERVAL` segment.
    - Across all segments, adjacent components are strictly ascending and disjoint
      (`prev_end < curr_start`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: StrategyBreakEvenStatus
    segments: tuple[StrategyBreakEvenSegment, ...] = Field(default=())
    reason: str | None = None

    @field_validator("segments", mode="before")
    @classmethod
    def _validate_segments(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError(
                "segments must be a sequence of StrategyBreakEvenSegment items."
            )
        return tuple(value)

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_non_blank_text(value, "reason")

    @model_validator(mode="after")
    def _validate_result_invariants(self) -> StrategyBreakEvenResult:
        if self.status == StrategyBreakEvenStatus.NONE:
            if len(self.segments) != 0:
                raise DomainValidationError(
                    "StrategyBreakEvenResult with status 'NONE' must have empty segments."
                )
            if self.reason is None:
                raise DomainValidationError(
                    "StrategyBreakEvenResult with status 'NONE' must provide an explanatory reason."
                )
        elif self.status == StrategyBreakEvenStatus.SINGLE_POINT:
            if len(self.segments) != 1 or self.segments[0].kind != BreakEvenStructureKind.POINT:
                raise DomainValidationError(
                    "StrategyBreakEvenResult with status 'SINGLE_POINT' must contain "
                    "exactly one 'POINT' segment."
                )
            if self.reason is not None:
                raise DomainValidationError(
                    "StrategyBreakEvenResult with status 'SINGLE_POINT' must not include a reason."
                )
        elif self.status == StrategyBreakEvenStatus.MULTIPLE_POINTS:
            if len(self.segments) < 2 or any(
                seg.kind != BreakEvenStructureKind.POINT for seg in self.segments
            ):
                raise DomainValidationError(
                    "StrategyBreakEvenResult with status 'MULTIPLE_POINTS' must contain "
                    "at least two segments, all of kind 'POINT'."
                )
            if self.reason is not None:
                raise DomainValidationError(
                    "StrategyBreakEvenResult with status 'MULTIPLE_POINTS' must not "
                    "include a reason."
                )
        else:
            # Exhaustive branch for StrategyBreakEvenStatus.INTERVAL
            if len(self.segments) == 0 or not any(
                seg.kind == BreakEvenStructureKind.INTERVAL for seg in self.segments
            ):
                raise DomainValidationError(
                    "StrategyBreakEvenResult with status 'INTERVAL' must contain at least "
                    "one 'INTERVAL' segment."
                )

        for idx in range(len(self.segments) - 1):
            prev_seg = self.segments[idx]
            curr_seg = self.segments[idx + 1]
            if prev_seg.upper_unbounded:
                raise DomainValidationError(
                    f"StrategyBreakEvenResult segment at index {idx} is upper_unbounded and "
                    f"cannot be followed by segment {idx + 1}."
                )
            prev_end: Decimal = (
                prev_seg.price  # type: ignore[assignment]
                if prev_seg.kind == BreakEvenStructureKind.POINT
                else prev_seg.upper_bound
            )
            curr_start = curr_seg.start_price
            if prev_end >= curr_start:
                raise DomainValidationError(
                    f"StrategyBreakEvenResult segments must be strictly ascending and disjoint; "
                    f"segment {idx} ends at {prev_end} which is not strictly less than "
                    f"segment {idx + 1} start {curr_start}."
                )
        return self

    @property
    def break_even_prices(self) -> tuple[Decimal, ...]:
        """Return the ordered tuple of discrete break-even prices from all POINT segments."""
        return tuple(
            seg.price
            for seg in self.segments
            if seg.kind == BreakEvenStructureKind.POINT and seg.price is not None
        )

    @property
    def has_intervals(self) -> bool:
        """Return True if at least one break-even segment is a continuous interval."""
        return any(seg.kind == BreakEvenStructureKind.INTERVAL for seg in self.segments)


class StrategyPayoffReport(BaseModel):
    """Complete expiry payoff, break-even, and risk bound report for a multi-leg Strategy.

    Numerical provenance and validation boundaries:
    - Exact `Fraction` arithmetic from individually converted validated `Decimal` leg inputs
      is authoritative for mathematical analysis (`break_even`, `asymptotic_upside_slope`,
      `max_profit`, `max_loss`, and the aggregate cash-flow totals `net_premium_cash_flow`,
      `total_transaction_cost`, and `net_initial_cash_flow`).
    - Each public `Decimal` summary field on the report is converted independently from its
      corresponding exact rational total using `calculation_decimal_context()` (`28`
      significant digits, `ROUND_HALF_EVEN`). Independently rounded fields are therefore
      not required to satisfy exact arithmetic identities such as
      `net_initial_cash_flow == net_premium_cash_flow - total_transaction_cost` on
      extreme-precision inputs.
    - Public `Decimal` `series` points are constructed separately by summing Phase 2
      per-leg public `Decimal` evaluations in deterministic leg order. Because of 28-digit
      `Decimal` rounding and operation-order differences, public `series` `net_pnl` values
      can differ slightly from exact break-even zeros, from independently rounded report
      cash flows, and from exact analytical `max_profit` / `max_loss` bounds; exact extrema
      are never altered to accommodate rounded series values.
    - Authoritative mathematical root verification occurs in the calculation service where
      the `Strategy` is in scope; `StrategyPayoffReport` validators enforce self-contained
      structural, slope-versus-bound, analytical extrema ordering, Intermediate Value
      Theorem, and series structural invariants.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_id: str
    name: str
    underlying_asset_id: str
    currency: str
    expiration_date: date
    leg_count: int
    has_uniform_multiplier: bool
    net_premium_cash_flow: Decimal
    total_transaction_cost: Decimal
    net_initial_cash_flow: Decimal
    asymptotic_upside_slope: Decimal
    break_even: StrategyBreakEvenResult
    max_profit: PayoffBound
    max_loss: PayoffBound
    series: tuple[StrategyPayoffPoint, ...] = Field(default=())

    @field_validator("strategy_id", mode="before")
    @classmethod
    def _validate_strategy_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "strategy_id")

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: object) -> str:
        return validate_non_blank_text(value, "name")

    @field_validator("underlying_asset_id", mode="before")
    @classmethod
    def _validate_underlying_asset_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "underlying_asset_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _validate_expiration_date(cls, value: object) -> date:
        return validate_strict_date(value, "expiration_date")

    @field_validator("leg_count", mode="before")
    @classmethod
    def _validate_leg_count(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise DomainValidationError("leg_count must be a positive integer.")
        if value < 1:
            raise DomainValidationError("leg_count must be a positive integer (>= 1).")
        return value

    @field_validator("has_uniform_multiplier", mode="before")
    @classmethod
    def _validate_has_uniform_multiplier(cls, value: object) -> bool:
        if not isinstance(value, bool):
            raise DomainValidationError("has_uniform_multiplier must be a boolean.")
        return value

    @field_validator("net_premium_cash_flow", mode="before")
    @classmethod
    def _validate_net_premium_cash_flow(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "net_premium_cash_flow")

    @field_validator("total_transaction_cost", mode="before")
    @classmethod
    def _validate_total_transaction_cost(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "total_transaction_cost")

    @field_validator("net_initial_cash_flow", mode="before")
    @classmethod
    def _validate_net_initial_cash_flow(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "net_initial_cash_flow")

    @field_validator("asymptotic_upside_slope", mode="before")
    @classmethod
    def _validate_asymptotic_upside_slope(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "asymptotic_upside_slope")

    @field_validator("series", mode="before")
    @classmethod
    def _validate_series(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError("series must be a sequence of StrategyPayoffPoint items.")
        return tuple(value)

    @model_validator(mode="after")
    def _validate_report_invariants(self) -> StrategyPayoffReport:
        with calculation_decimal_context():
            if self.asymptotic_upside_slope > Decimal("0"):
                if not self.max_profit.is_unlimited or self.max_loss.is_unlimited:
                    raise DomainValidationError(
                        "StrategyPayoffReport with positive asymptotic_upside_slope must have "
                        "UNLIMITED max_profit and FINITE max_loss."
                    )
            elif self.asymptotic_upside_slope < Decimal("0"):
                if self.max_profit.is_unlimited or not self.max_loss.is_unlimited:
                    raise DomainValidationError(
                        "StrategyPayoffReport with negative asymptotic_upside_slope must have "
                        "FINITE max_profit and UNLIMITED max_loss."
                    )
            else:
                if self.max_profit.is_unlimited or self.max_loss.is_unlimited:
                    raise DomainValidationError(
                        "StrategyPayoffReport with zero asymptotic_upside_slope must have "
                        "FINITE max_profit and FINITE max_loss."
                    )

            if (
                self.max_profit.net_pnl is not None
                and self.max_loss.net_pnl is not None
                and self.max_loss.net_pnl > self.max_profit.net_pnl
            ):
                raise DomainValidationError(
                    f"StrategyPayoffReport max_loss.net_pnl ({self.max_loss.net_pnl}) cannot "
                    f"exceed max_profit.net_pnl ({self.max_profit.net_pnl})."
                )

            always_losing = (
                self.max_profit.net_pnl is not None and self.max_profit.net_pnl < Decimal("0")
            )
            always_profitable = (
                self.max_loss.net_pnl is not None and self.max_loss.net_pnl > Decimal("0")
            )
            if always_losing or always_profitable:
                if self.break_even.status != StrategyBreakEvenStatus.NONE:
                    raise DomainValidationError(
                        "StrategyPayoffReport with strictly negative max_profit or strictly "
                        "positive max_loss must have break_even.status == 'NONE'."
                    )
            else:
                if self.break_even.status == StrategyBreakEvenStatus.NONE:
                    raise DomainValidationError(
                        "StrategyPayoffReport whose profit/loss range spans or touches zero "
                        "cannot have break_even.status == 'NONE'."
                    )

            prev_price: Decimal | None = None
            for idx, pt in enumerate(self.series):
                if prev_price is not None and pt.expiry_price <= prev_price:
                    raise DomainValidationError(
                        f"StrategyPayoffReport series must be strictly ascending without "
                        f"duplicate prices; point {idx} expiry_price ({pt.expiry_price}) is "
                        f"not greater than previous price ({prev_price})."
                    )
                prev_price = pt.expiry_price

                if len(pt.leg_payoffs) > 0 and len(pt.leg_payoffs) != self.leg_count:
                    raise DomainValidationError(
                        f"Series point {idx} has {len(pt.leg_payoffs)} leg_payoffs, which "
                        f"does not match report leg_count ({self.leg_count})."
                    )
        return self

    @property
    def has_unlimited_profit(self) -> bool:
        """Return True if the strategy has unlimited upside profit potential."""
        return self.max_profit.is_unlimited

    @property
    def has_unlimited_loss(self) -> bool:
        """Return True if the strategy has unlimited upside loss exposure."""
        return self.max_loss.is_unlimited

"""Domain models and resource limits for underlying-price grids."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import GridGenerationMode
from core.exceptions import DomainValidationError
from core.validators import validate_non_negative_decimal

MIN_GRID_POINTS: int = 1
MAX_BASE_GRID_POINTS: int = 10_000
MAX_TOTAL_GRID_POINTS: int = 10_500


def _validate_strict_bool(value: object, field_name: str) -> bool:
    """Validate that an input is strictly a Python bool."""
    if not isinstance(value, bool):
        raise DomainValidationError(f"{field_name} must be a boolean.")
    return value


def _validate_strict_positive_int(value: object, field_name: str) -> int:
    """Validate that an input is a positive int (explicitly rejecting bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise DomainValidationError(f"{field_name} must be a positive integer.")
    if value < MIN_GRID_POINTS:
        raise DomainValidationError(
            f"{field_name} must be at least {MIN_GRID_POINTS}; received {value}."
        )
    return value


class CriticalPricePoint(BaseModel):
    """Metadata describing a critical underlying price coordinate included in a grid.

    Invariants:
    - `price` is finite and non-negative (`Decimal >= 0`).
    - At least one of `is_strike`, `is_break_even`, or `is_zero_bound` must be `True`.
    - `is_zero_bound=True` requires `price == 0`, and when `is_zero_bound` is the sole
      classification flag, `is_exact` must be `True`.
    - `is_exact` is `False` whenever any rational coordinate mapped to `price` (such as
      a repeating-decimal break-even root) required rounding to 28-digit `Decimal`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    price: Decimal
    is_strike: bool = False
    is_break_even: bool = False
    is_zero_bound: bool = False
    is_exact: bool = True

    @field_validator("price", mode="before")
    @classmethod
    def _validate_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "price")

    @field_validator("is_strike", mode="before")
    @classmethod
    def _validate_is_strike(cls, value: object) -> bool:
        return _validate_strict_bool(value, "is_strike")

    @field_validator("is_break_even", mode="before")
    @classmethod
    def _validate_is_break_even(cls, value: object) -> bool:
        return _validate_strict_bool(value, "is_break_even")

    @field_validator("is_zero_bound", mode="before")
    @classmethod
    def _validate_is_zero_bound(cls, value: object) -> bool:
        return _validate_strict_bool(value, "is_zero_bound")

    @field_validator("is_exact", mode="before")
    @classmethod
    def _validate_is_exact(cls, value: object) -> bool:
        return _validate_strict_bool(value, "is_exact")

    @model_validator(mode="after")
    def _validate_critical_point_invariants(self) -> CriticalPricePoint:
        if not (self.is_strike or self.is_break_even or self.is_zero_bound):
            raise DomainValidationError(
                "CriticalPricePoint must have at least one classification flag set "
                "(is_strike, is_break_even, or is_zero_bound)."
            )
        if self.is_zero_bound:
            if self.price != Decimal("0"):
                raise DomainValidationError(
                    "CriticalPricePoint with is_zero_bound=True must have price == 0."
                )
            if not (self.is_strike or self.is_break_even) and not self.is_exact:
                raise DomainValidationError(
                    "CriticalPricePoint for only the zero boundary must have is_exact=True."
                )
        return self


class PriceGrid(BaseModel):
    """Immutable, strictly ascending sequence of non-negative underlying expiry prices.

    Invariants enforced at construction:
    - `prices` contains between `1` and `MAX_TOTAL_GRID_POINTS` (`10_500`) non-negative
      `Decimal` coordinates in strictly ascending order with zero duplicates.
    - `prices[0] == min_price` and `prices[-1] == max_price`.
    - For `AUTO` and `CUSTOM` modes, `1 <= base_point_count <= MAX_BASE_GRID_POINTS` (`10_000`)
      and `len(prices) >= base_point_count`.
    - For `EXPLICIT` mode, `base_point_count == len(prices) <= MAX_TOTAL_GRID_POINTS`.
    - `min_price == max_price` holds if and only if `base_point_count == 1` and
      `len(prices) == 1`.
    - `critical_points` is strictly ascending, duplicate-free, and every critical point's
      `price` appears in `prices`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: GridGenerationMode
    min_price: Decimal
    max_price: Decimal
    base_point_count: int
    prices: tuple[Decimal, ...]
    critical_points: tuple[CriticalPricePoint, ...] = Field(default=())

    @field_validator("min_price", mode="before")
    @classmethod
    def _validate_min_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "min_price")

    @field_validator("max_price", mode="before")
    @classmethod
    def _validate_max_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "max_price")

    @field_validator("base_point_count", mode="before")
    @classmethod
    def _validate_base_point_count(cls, value: object) -> int:
        return _validate_strict_positive_int(value, "base_point_count")

    @field_validator("prices", mode="before")
    @classmethod
    def _validate_prices(cls, value: object) -> tuple[Decimal, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError("prices must be a sequence of underlying price values.")
        items = tuple(value)
        if len(items) == 0:
            raise DomainValidationError("prices must contain at least one underlying price.")
        if len(items) > MAX_TOTAL_GRID_POINTS:
            raise DomainValidationError(
                f"Price grid size ({len(items)}) exceeds maximum allowed limit "
                f"({MAX_TOTAL_GRID_POINTS})."
            )
        return tuple(
            validate_non_negative_decimal(item, f"prices[{idx}]") for idx, item in enumerate(items)
        )

    @field_validator("critical_points", mode="before")
    @classmethod
    def _validate_critical_points(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError(
                "critical_points must be a sequence of CriticalPricePoint items."
            )
        return tuple(value)

    @model_validator(mode="after")
    def _validate_grid_invariants(self) -> PriceGrid:
        total = len(self.prices)

        if self.mode == GridGenerationMode.EXPLICIT:
            if self.base_point_count != total:
                raise DomainValidationError(
                    f"PriceGrid with mode 'EXPLICIT' must have base_point_count "
                    f"({self.base_point_count}) equal to len(prices) ({total})."
                )
        else:
            if self.base_point_count > MAX_BASE_GRID_POINTS:
                raise DomainValidationError(
                    f"base_point_count ({self.base_point_count}) exceeds maximum allowed base grid "
                    f"size ({MAX_BASE_GRID_POINTS})."
                )
            if total < self.base_point_count:
                raise DomainValidationError(
                    f"PriceGrid len(prices) ({total}) cannot be less than base_point_count "
                    f"({self.base_point_count})."
                )

        if self.max_price < self.min_price:
            raise DomainValidationError(
                f"max_price ({self.max_price}) cannot be less than min_price ({self.min_price})."
            )

        for idx in range(1, total):
            if self.prices[idx] <= self.prices[idx - 1]:
                raise DomainValidationError(
                    f"PriceGrid prices must be strictly ascending without duplicate prices; "
                    f"prices[{idx}] ({self.prices[idx]}) is not greater than "
                    f"prices[{idx - 1}] ({self.prices[idx - 1]})."
                )

        if self.prices[0] != self.min_price or self.prices[-1] != self.max_price:
            raise DomainValidationError(
                "PriceGrid endpoints prices[0] and prices[-1] must match min_price and max_price."
            )

        if self.min_price < self.max_price and self.base_point_count == 1:
            raise DomainValidationError(
                "PriceGrid with min_price < max_price requires base_point_count >= 2."
            )

        price_set = set(self.prices)
        prev_cp_price: Decimal | None = None
        for idx, cp in enumerate(self.critical_points):
            if cp.price not in price_set:
                raise DomainValidationError(
                    f"CriticalPricePoint[{idx}] price ({cp.price}) is not in PriceGrid.prices."
                )
            if prev_cp_price is not None and cp.price <= prev_cp_price:
                raise DomainValidationError(
                    f"PriceGrid critical_points must be strictly ascending without duplicate "
                    f"prices; critical_points[{idx}] price ({cp.price}) is not greater than "
                    f"previous price ({prev_cp_price})."
                )
            prev_cp_price = cp.price

        return self

    @property
    def total_points(self) -> int:
        """Return total number of price coordinates in the grid."""
        return len(self.prices)

    @property
    def has_rounded_critical_points(self) -> bool:
        """Return True if any critical point in this grid uses a rounded Decimal coordinate."""
        return any(not cp.is_exact for cp in self.critical_points)

    @property
    def strikes_in_grid(self) -> tuple[Decimal, ...]:
        """Return strictly ascending strike coordinates included in the grid."""
        return tuple(cp.price for cp in self.critical_points if cp.is_strike)

    @property
    def break_even_prices_in_grid(self) -> tuple[Decimal, ...]:
        """Return strictly ascending finite break-even coordinates included in the grid."""
        return tuple(cp.price for cp in self.critical_points if cp.is_break_even)

"""Immutable Phase 9.2 portfolio domain models and cross-asset structural invariants."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from core.enums import (
    DataQualityStatus,
    PortfolioComponentKind,
    PortfolioPositionStatus,
    PortfolioScenarioKind,
    RiskEstimationFlag,
    RiskMethodology,
)
from core.exceptions import (
    CurrencyMismatchError,
    MissingRiskMarketDataError,
    PortfolioConsistencyError,
    PortfolioOwnershipError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
)
from core.models.asset import UnderlyingAsset
from core.models.greeks import (
    _input_working_bound,
    _invariant_precision,
    _invariant_validation_context,
    _output_rounding_bound,
    _safe_upper_add,
)
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions
from core.models.risk import (
    MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS,
    RiskHorizon,
    RiskResultMetadata,
)
from core.models.strategy import Strategy
from core.validators import (
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_positive_decimal,
    validate_string_metadata,
    validate_utc_timestamp,
)

MAX_PORTFOLIO_POSITIONS: int = 1_000
MAX_PORTFOLIO_STRATEGIES: int = 250
MAX_PORTFOLIO_ASSETS: int = 50
MAX_PORTFOLIO_CURRENCIES: int = 20
MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS: int = 2_000
MAX_PORTFOLIO_SIGNIFICAND_DIGITS: int = MAX_RISK_DECIMAL_SIGNIFICAND_DIGITS

_ACTIVE_STATUSES: frozenset[PortfolioPositionStatus] = frozenset(
    {PortfolioPositionStatus.OPEN, PortfolioPositionStatus.CLOSING}
)
_INACTIVE_STATUSES: frozenset[PortfolioPositionStatus] = frozenset(
    {
        PortfolioPositionStatus.EXPIRED,
        PortfolioPositionStatus.EXERCISED,
        PortfolioPositionStatus.ASSIGNED,
        PortfolioPositionStatus.CLOSED,
    }
)


def _empty_immutable_metadata() -> Mapping[str, str]:
    """Return an empty immutable metadata mapping."""
    return MappingProxyType({})


def _normalize_signed_zero(value: Decimal) -> Decimal:
    """Normalize negative zero Decimal('-0') while preserving non-zero values exactly."""
    return value.copy_abs() if value == Decimal("0") else value


def _check_portfolio_significand_limit(value: Decimal, field_name: str) -> Decimal:
    digit_count = len(value.as_tuple().digits)
    if digit_count > MAX_PORTFOLIO_SIGNIFICAND_DIGITS:
        raise PortfolioResourceLimitError(
            f"{field_name} significand length ({digit_count} digits) exceeds maximum supported "
            f"portfolio precision ({MAX_PORTFOLIO_SIGNIFICAND_DIGITS} digits)."
        )
    return value


def _validate_strict_portfolio_decimal(value: object, field_name: str) -> Decimal:
    try:
        dec = coerce_strict_decimal(value, field_name)
    except ValueError as exc:
        raise PortfolioValidationError(str(exc)) from exc
    return _check_portfolio_significand_limit(dec, field_name)


def _validate_positive_portfolio_decimal(value: object, field_name: str) -> Decimal:
    try:
        dec = validate_positive_decimal(value, field_name)
    except ValueError as exc:
        raise PortfolioValidationError(str(exc)) from exc
    return _check_portfolio_significand_limit(dec, field_name)


def _validate_non_negative_portfolio_decimal(value: object, field_name: str) -> Decimal:
    try:
        dec = validate_non_negative_decimal(value, field_name)
    except ValueError as exc:
        raise PortfolioValidationError(str(exc)) from exc
    return _check_portfolio_significand_limit(dec, field_name)


def _validate_strict_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise PortfolioValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def _validate_strict_int(value: object, field_name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PortfolioValidationError(
            f"{field_name} must be an integer, not {type(value).__name__}."
        )
    if value < minimum:
        raise PortfolioValidationError(f"{field_name} must be >= {minimum}; received {value}.")
    return value


def _validate_text(value: object, field_name: str) -> str:
    try:
        return validate_non_blank_text(value, field_name)
    except ValueError as exc:
        raise PortfolioValidationError(str(exc)) from exc


def _validate_currency(value: object, field_name: str = "currency") -> str:
    try:
        return validate_currency_code(value, field_name)
    except ValueError as exc:
        raise PortfolioValidationError(str(exc)) from exc


def _validate_ts(value: object, field_name: str) -> datetime:
    try:
        return validate_utc_timestamp(value, field_name)
    except ValueError as exc:
        raise PortfolioValidationError(str(exc)) from exc


def _validate_sequence_input(value: object, field_name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, Mapping, set, frozenset)) or not isinstance(value, Sequence):
        raise PortfolioValidationError(
            f"{field_name} must be an ordered sequence (not str/bytes/mapping/set)."
        )
    return tuple(value)


def _validate_flag_tuple(value: object) -> tuple[RiskEstimationFlag, ...]:
    items = _validate_sequence_input(value, "estimation_flags")
    resolved: list[RiskEstimationFlag] = []
    seen: set[RiskEstimationFlag] = set()
    for idx, item in enumerate(items):
        if isinstance(item, RiskEstimationFlag):
            flag = item
        elif isinstance(item, str):
            try:
                flag = RiskEstimationFlag(item.strip().upper())
            except ValueError as exc:
                raise PortfolioValidationError(
                    f"estimation_flags[{idx}] is not a valid RiskEstimationFlag: {item!r}."
                ) from exc
        else:
            raise PortfolioValidationError(
                f"estimation_flags[{idx}] must be a RiskEstimationFlag member."
            )
        if flag in seen:
            raise PortfolioConsistencyError(
                f"estimation_flags contains duplicate flag '{flag.value}'."
            )
        seen.add(flag)
        resolved.append(flag)
    return tuple(resolved)


def _assert_close_decimal(
    actual: Decimal,
    expected: Decimal,
    tolerance: Decimal,
    label: str,
) -> None:
    if not actual.is_finite() or not expected.is_finite():
        raise PortfolioConsistencyError(f"{label} produced non-finite invariant check.")
    prec = _invariant_precision(actual, expected, tolerance)
    with _invariant_validation_context(prec):
        diff = (actual - expected).copy_abs()
        exceeded = diff > tolerance
    if exceeded:
        raise PortfolioConsistencyError(
            f"{label} invariant failed: actual ({actual}) differs from expected ({expected}) "
            f"beyond tolerance ({tolerance})."
        )


def _exposure_math_tolerance(
    *values: Decimal,
    reported_output: Decimal,
) -> Decimal:
    """Compute conservative exact-plus-rounding tolerance for 28-digit public fields."""
    prec = _invariant_precision(*values, reported_output)
    term_bound = Decimal("0")
    two = Decimal("2")
    with _invariant_validation_context(prec):
        for v in values:
            term_bound = _safe_upper_add(
                term_bound,
                _safe_upper_add(_input_working_bound(v, prec), two * _output_rounding_bound(v)),
            )
        out_bound = two * _output_rounding_bound(reported_output)
        return _safe_upper_add(term_bound, out_bound) + Decimal("1e-22")


def _product_math_tolerance(
    left: Decimal,
    right: Decimal,
    *difference_components: Decimal,
    reported_output: Decimal,
) -> Decimal:
    """Propagated 28-digit rounding tolerance for products `left * right` (or `(a - b) * c`)."""
    prec = _invariant_precision(left, right, *difference_components, reported_output)
    two = Decimal("2")
    with _invariant_validation_context(prec):
        left_err = two * _output_rounding_bound(left)
        for comp in difference_components:
            left_err = _safe_upper_add(left_err, two * _output_rounding_bound(comp))
        right_err = two * _output_rounding_bound(right)
        prop = _safe_upper_add(
            left.copy_abs() * right_err,
            _safe_upper_add(right.copy_abs() * left_err, left_err * right_err),
        )
        out_err = two * _output_rounding_bound(reported_output)
        return _safe_upper_add(prop, out_err) + Decimal("1e-22")


class PortfolioPosition(BaseModel):
    """Immutable lifecycle-tracked wrapper associating an OptionPosition with a Portfolio."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_position_id: str
    portfolio_id: str
    position: OptionPosition
    parent_strategy_id: str | None = None
    lifecycle_status: PortfolioPositionStatus = PortfolioPositionStatus.OPEN
    opened_at: datetime
    closed_at: datetime | None = None
    book_tag: str | None = None
    provenance: str | None = None
    metadata: Mapping[str, str] = Field(default_factory=_empty_immutable_metadata)

    @field_validator("portfolio_position_id", "portfolio_id", mode="before")
    @classmethod
    def _validate_required_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("parent_strategy_id", "book_tag", "provenance", mode="before")
    @classmethod
    def _validate_optional_texts(cls, value: object, info: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, getattr(info, "field_name", "text"))

    @field_validator("position", mode="after")
    @classmethod
    def _validate_position_type(cls, value: OptionPosition) -> OptionPosition:
        return value

    @field_validator("lifecycle_status", mode="before")
    @classmethod
    def _validate_status(cls, value: object) -> PortfolioPositionStatus:
        if isinstance(value, PortfolioPositionStatus):
            return value
        if isinstance(value, str):
            try:
                return PortfolioPositionStatus(value.strip().upper())
            except ValueError as exc:
                raise PortfolioValidationError(
                    f"lifecycle_status must be a valid PortfolioPositionStatus; received {value!r}."
                ) from exc
        raise PortfolioValidationError(
            "lifecycle_status must be a PortfolioPositionStatus enum member."
        )

    @field_validator("opened_at", mode="before")
    @classmethod
    def _validate_opened_at(cls, value: object) -> datetime:
        return _validate_ts(value, "opened_at")

    @field_validator("closed_at", mode="before")
    @classmethod
    def _validate_closed_at(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _validate_ts(value, "closed_at")

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_metadata_before(cls, value: object) -> Mapping[str, str]:
        return validate_string_metadata(value, "metadata")

    @field_validator("metadata", mode="after")
    @classmethod
    def _freeze_metadata_after(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        return MappingProxyType(dict(value))

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_position_lifecycle(self) -> PortfolioPosition:
        if self.opened_at < self.position.created_at:
            raise PortfolioConsistencyError(
                f"PortfolioPosition opened_at ({self.opened_at.isoformat()}) cannot predate "
                f"underlying OptionPosition created_at ({self.position.created_at.isoformat()})."
            )
        if self.lifecycle_status in _ACTIVE_STATUSES:
            if self.closed_at is not None:
                raise PortfolioConsistencyError(
                    "PortfolioPosition with active "
                    f"lifecycle_status='{self.lifecycle_status.value}' "
                    "cannot specify closed_at."
                )
        else:
            if self.closed_at is None:
                raise PortfolioConsistencyError(
                    f"PortfolioPosition with inactive lifecycle_status="
                    f"'{self.lifecycle_status.value}' requires an explicit closed_at timestamp."
                )
            if self.closed_at < self.opened_at:
                raise PortfolioConsistencyError(
                    f"PortfolioPosition closed_at ({self.closed_at.isoformat()}) cannot precede "
                    f"opened_at ({self.opened_at.isoformat()})."
                )
        return self

    @property
    def is_open(self) -> bool:
        """Return True strictly when lifecycle_status is OPEN (eligible for live MTM risk)."""
        return self.lifecycle_status == PortfolioPositionStatus.OPEN

    @property
    def underlying_asset_id(self) -> str:
        """Return the underlying asset_id from the wrapped option contract."""
        return self.position.contract.underlying_asset_id

    @property
    def currency(self) -> str:
        """Return the ISO 4217 currency code of the wrapped option position."""
        return self.position.currency


class PortfolioStrategy(BaseModel):
    """Immutable wrapper linking a single-underlying Strategy with 1-to-1 owned leg positions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_strategy_id: str
    portfolio_id: str
    strategy: Strategy
    member_positions: tuple[PortfolioPosition, ...]
    lifecycle_status: PortfolioPositionStatus = PortfolioPositionStatus.OPEN
    opened_at: datetime
    closed_at: datetime | None = None
    provenance: str | None = None
    metadata: Mapping[str, str] = Field(default_factory=_empty_immutable_metadata)

    @field_validator("portfolio_strategy_id", "portfolio_id", mode="before")
    @classmethod
    def _validate_required_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("provenance", mode="before")
    @classmethod
    def _validate_provenance(cls, value: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "provenance")

    @field_validator("strategy", mode="after")
    @classmethod
    def _validate_strategy(cls, value: Strategy) -> Strategy:
        return value

    @field_validator("member_positions", mode="before")
    @classmethod
    def _validate_member_seq(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence_input(value, "member_positions")
        if len(items) > MAX_PORTFOLIO_POSITIONS:
            raise PortfolioResourceLimitError(
                f"member_positions length ({len(items)}) exceeds maximum "
                f"({MAX_PORTFOLIO_POSITIONS})."
            )
        return items

    @field_validator("lifecycle_status", mode="before")
    @classmethod
    def _validate_status(cls, value: object) -> PortfolioPositionStatus:
        if isinstance(value, PortfolioPositionStatus):
            return value
        if isinstance(value, str):
            try:
                return PortfolioPositionStatus(value.strip().upper())
            except ValueError as exc:
                raise PortfolioValidationError(
                    f"lifecycle_status must be a valid PortfolioPositionStatus; received {value!r}."
                ) from exc
        raise PortfolioValidationError(
            "lifecycle_status must be a PortfolioPositionStatus enum member."
        )

    @field_validator("opened_at", mode="before")
    @classmethod
    def _validate_opened_at(cls, value: object) -> datetime:
        return _validate_ts(value, "opened_at")

    @field_validator("closed_at", mode="before")
    @classmethod
    def _validate_closed_at(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _validate_ts(value, "closed_at")

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_metadata_before(cls, value: object) -> Mapping[str, str]:
        return validate_string_metadata(value, "metadata")

    @field_validator("metadata", mode="after")
    @classmethod
    def _freeze_metadata_after(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        return MappingProxyType(dict(value))

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_strategy_ownership_and_bijection(self) -> PortfolioStrategy:
        legs = self.strategy.legs
        if len(self.member_positions) != len(legs):
            raise PortfolioOwnershipError(
                f"PortfolioStrategy '{self.portfolio_strategy_id}' bijection failed: strategy has "
                f"{len(legs)} legs but received {len(self.member_positions)} member_positions."
            )
        if self.opened_at < self.strategy.created_at:
            raise PortfolioConsistencyError(
                f"PortfolioStrategy opened_at ({self.opened_at.isoformat()}) cannot predate "
                f"underlying Strategy created_at ({self.strategy.created_at.isoformat()})."
            )

        if self.lifecycle_status in _ACTIVE_STATUSES:
            if self.closed_at is not None:
                raise PortfolioConsistencyError(
                    f"Active PortfolioStrategy with status='{self.lifecycle_status.value}' "
                    "cannot specify closed_at."
                )
        else:
            if self.closed_at is None:
                raise PortfolioConsistencyError(
                    f"Inactive PortfolioStrategy with status='{self.lifecycle_status.value}' "
                    "requires an explicit closed_at timestamp."
                )
            if self.closed_at < self.opened_at:
                raise PortfolioConsistencyError(
                    f"PortfolioStrategy closed_at ({self.closed_at.isoformat()}) cannot precede "
                    f"opened_at ({self.opened_at.isoformat()})."
                )

        seen_p_ids: set[str] = set()
        seen_opt_ids: set[str] = set()
        for idx, (leg, member) in enumerate(zip(legs, self.member_positions, strict=True)):
            if member.portfolio_id != self.portfolio_id:
                raise PortfolioOwnershipError(
                    f"member_positions[{idx}] portfolio_id '{member.portfolio_id}' does not match "
                    f"PortfolioStrategy portfolio_id '{self.portfolio_id}'."
                )
            if member.parent_strategy_id != self.portfolio_strategy_id:
                raise PortfolioOwnershipError(
                    f"member_positions[{idx}] parent_strategy_id '{member.parent_strategy_id}' "
                    f"does not match '{self.portfolio_strategy_id}'."
                )
            if member.portfolio_position_id in seen_p_ids:
                raise PortfolioOwnershipError(
                    f"Duplicate portfolio_position_id '{member.portfolio_position_id}' "
                    f"inside PortfolioStrategy '{self.portfolio_strategy_id}'."
                )
            seen_p_ids.add(member.portfolio_position_id)

            opt_pos = member.position
            if opt_pos.position_id in seen_opt_ids:
                raise PortfolioOwnershipError(
                    f"Duplicate OptionPosition.position_id '{opt_pos.position_id}' "
                    f"inside PortfolioStrategy '{self.portfolio_strategy_id}'."
                )
            seen_opt_ids.add(opt_pos.position_id)

            if (
                opt_pos.contract != leg.contract
                or opt_pos.direction != leg.direction
                or opt_pos.quantity != leg.quantity
                or opt_pos.entry_premium != leg.entry_premium
                or opt_pos.transaction_cost != leg.transaction_cost
            ):
                raise PortfolioOwnershipError(
                    f"member_positions[{idx}] does not match Strategy leg {idx} "
                    f"(contract/direction/quantity/entry_premium/transaction_cost must agree)."
                )

            if self.lifecycle_status == PortfolioPositionStatus.OPEN and not member.is_open:
                raise PortfolioConsistencyError(
                    f"OPEN PortfolioStrategy '{self.portfolio_strategy_id}' cannot contain "
                    f"non-OPEN member_positions[{idx}] (status='{member.lifecycle_status.value}'); "
                    "partial closes require an updated immutable PortfolioStrategy revision."
                )
            if (
                self.lifecycle_status == PortfolioPositionStatus.CLOSING
                and member.lifecycle_status not in _ACTIVE_STATUSES
            ):
                raise PortfolioConsistencyError(
                    f"CLOSING PortfolioStrategy '{self.portfolio_strategy_id}' cannot contain "
                    f"inactive member_positions[{idx}] (status='{member.lifecycle_status.value}')."
                )
            if (
                self.lifecycle_status in _INACTIVE_STATUSES
                and member.lifecycle_status not in _INACTIVE_STATUSES
            ):
                raise PortfolioConsistencyError(
                    f"Inactive PortfolioStrategy '{self.portfolio_strategy_id}' "
                    f"(status='{self.lifecycle_status.value}') cannot contain active "
                    f"member_positions[{idx}] (status='{member.lifecycle_status.value}')."
                )
        return self

    @property
    def is_open(self) -> bool:
        """Return True strictly when strategy lifecycle_status is OPEN."""
        return self.lifecycle_status == PortfolioPositionStatus.OPEN

    @property
    def underlying_asset_id(self) -> str:
        """Return the common underlying_asset_id shared across all legs."""
        return self.strategy.underlying_asset_id

    @property
    def currency(self) -> str:
        """Return the common ISO 4217 currency code shared across all legs."""
        return self.strategy.currency


class PortfolioCashBalance(BaseModel):
    """Immutable explicit currency cash balance held directly within a Portfolio."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    amount: Decimal
    as_of: datetime
    account_bucket: str | None = None
    source: str | None = None
    is_margin_collateral: bool = False

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, value: object) -> Decimal:
        return _normalize_signed_zero(_validate_strict_portfolio_decimal(value, "amount"))

    @field_validator("as_of", mode="before")
    @classmethod
    def _validate_as_of(cls, value: object) -> datetime:
        return _validate_ts(value, "as_of")

    @field_validator("account_bucket", "source", mode="before")
    @classmethod
    def _validate_opt_texts(cls, value: object, info: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, getattr(info, "field_name", "text"))

    @field_validator("is_margin_collateral", mode="before")
    @classmethod
    def _validate_margin_flag(cls, value: object) -> bool:
        return _validate_strict_bool(value, "is_margin_collateral")


class FxRateQuote(BaseModel):
    """Explicit spot FX rate quoting units of `quote_currency` per 1 `base_currency`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_currency: str
    quote_currency: str
    rate: Decimal
    as_of: datetime
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    source: str

    @field_validator("base_currency", "quote_currency", mode="before")
    @classmethod
    def _validate_currencies(cls, value: object, info: object) -> str:
        return _validate_currency(value, getattr(info, "field_name", "currency"))

    @field_validator("rate", mode="before")
    @classmethod
    def _validate_rate(cls, value: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, "rate")

    @field_validator("as_of", mode="before")
    @classmethod
    def _validate_as_of(cls, value: object) -> datetime:
        return _validate_ts(value, "as_of")

    @field_validator("quality_status", mode="before")
    @classmethod
    def _validate_quality(cls, value: object) -> DataQualityStatus:
        if isinstance(value, DataQualityStatus):
            return value
        if isinstance(value, str):
            try:
                return DataQualityStatus(value.strip().upper())
            except ValueError as exc:
                raise PortfolioValidationError(
                    f"quality_status must be a valid DataQualityStatus; received {value!r}."
                ) from exc
        raise PortfolioValidationError("quality_status must be a DataQualityStatus enum member.")

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: object) -> str:
        return _validate_text(value, "source")

    @model_validator(mode="after")
    def _validate_pair_identity(self) -> FxRateQuote:
        if self.base_currency == self.quote_currency and self.rate != Decimal("1"):
            raise PortfolioConsistencyError(
                f"Self-currency FX quote '{self.pair_code}' must have rate == 1; "
                f"received {self.rate}."
            )
        return self

    @property
    def pair_code(self) -> str:
        """Return canonical pair notation '<BASE>/<QUOTE>'."""
        return f"{self.base_currency}/{self.quote_currency}"


class Portfolio(BaseModel):
    """Immutable multi-asset, multi-currency portfolio root aggregate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_id: str
    name: str
    base_currency: str
    as_of: datetime
    assets: tuple[UnderlyingAsset, ...]
    standalone_positions: tuple[PortfolioPosition, ...] = ()
    strategies: tuple[PortfolioStrategy, ...] = ()
    cash_balances: tuple[PortfolioCashBalance, ...] = ()
    metadata: Mapping[str, str] = Field(default_factory=_empty_immutable_metadata)

    @field_validator("portfolio_id", "name", mode="before")
    @classmethod
    def _validate_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("base_currency", mode="before")
    @classmethod
    def _validate_base_currency(cls, value: object) -> str:
        return _validate_currency(value, "base_currency")

    @field_validator("as_of", mode="before")
    @classmethod
    def _validate_as_of(cls, value: object) -> datetime:
        return _validate_ts(value, "as_of")

    @field_validator("assets", "standalone_positions", "strategies", "cash_balances", mode="before")
    @classmethod
    def _validate_collections(cls, value: object, info: object) -> tuple[object, ...]:
        field_name = getattr(info, "field_name", "items")
        items = _validate_sequence_input(value, field_name)
        if field_name == "assets" and len(items) > MAX_PORTFOLIO_ASSETS:
            raise PortfolioResourceLimitError(
                f"Portfolio assets ({len(items)}) exceeds maximum ({MAX_PORTFOLIO_ASSETS})."
            )
        if field_name == "strategies" and len(items) > MAX_PORTFOLIO_STRATEGIES:
            raise PortfolioResourceLimitError(
                f"Portfolio strategies ({len(items)}) exceeds maximum ({MAX_PORTFOLIO_STRATEGIES})."
            )
        return items

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_metadata_before(cls, value: object) -> Mapping[str, str]:
        return validate_string_metadata(value, "metadata")

    @field_validator("metadata", mode="after")
    @classmethod
    def _freeze_metadata_after(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        return MappingProxyType(dict(value))

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_portfolio_invariants(self) -> Portfolio:
        if (
            len(self.standalone_positions) == 0
            and len(self.strategies) == 0
            and len(self.cash_balances) == 0
        ):
            raise PortfolioConsistencyError(
                "Portfolio cannot be empty; at least one position, strategy, or cash balance "
                "is required."
            )

        asset_map: dict[str, UnderlyingAsset] = {}
        currencies_seen: set[str] = {self.base_currency}

        for idx, asset in enumerate(self.assets):
            if asset.asset_id in asset_map:
                raise PortfolioConsistencyError(
                    f"Duplicate UnderlyingAsset asset_id '{asset.asset_id}' at assets[{idx}]."
                )
            asset_map[asset.asset_id] = asset
            currencies_seen.add(asset.currency)

        seen_portfolio_pos_ids: set[str] = set()
        seen_option_pos_ids: set[str] = set()
        seen_portfolio_strat_ids: set[str] = set()
        seen_strategy_ids: set[str] = set()
        total_positions = 0

        def _register_contract_and_position(
            pos: PortfolioPosition,
            context_label: str,
        ) -> None:
            nonlocal total_positions
            total_positions += 1
            if total_positions > MAX_PORTFOLIO_POSITIONS:
                raise PortfolioResourceLimitError(
                    f"Total portfolio positions ({total_positions}) exceeds maximum "
                    f"({MAX_PORTFOLIO_POSITIONS})."
                )
            if pos.portfolio_id != self.portfolio_id:
                raise PortfolioOwnershipError(
                    f"{context_label} belongs to portfolio_id '{pos.portfolio_id}', "
                    f"not '{self.portfolio_id}'."
                )
            if pos.portfolio_position_id in seen_portfolio_pos_ids:
                raise PortfolioOwnershipError(
                    f"Duplicate portfolio_position_id '{pos.portfolio_position_id}' detected at "
                    f"{context_label}."
                )
            if (
                pos.portfolio_position_id in seen_portfolio_strat_ids
                or pos.portfolio_position_id in seen_strategy_ids
            ):
                raise PortfolioOwnershipError(
                    f"{context_label}.portfolio_position_id '{pos.portfolio_position_id}' "
                    "collides with an existing strategy identifier."
                )
            seen_portfolio_pos_ids.add(pos.portfolio_position_id)

            opt_pos_id = pos.position.position_id
            if opt_pos_id in seen_option_pos_ids:
                raise PortfolioOwnershipError(
                    f"Duplicate underlying OptionPosition.position_id '{opt_pos_id}' detected "
                    f"at {context_label}; cannot double-count the same option holding."
                )
            seen_option_pos_ids.add(opt_pos_id)

            if pos.opened_at > self.as_of:
                raise PortfolioConsistencyError(
                    f"{context_label} opened_at ({pos.opened_at.isoformat()}) cannot be after "
                    f"portfolio as_of ({self.as_of.isoformat()})."
                )
            if pos.closed_at is not None and pos.closed_at > self.as_of:
                raise PortfolioConsistencyError(
                    f"{context_label} closed_at ({pos.closed_at.isoformat()}) cannot be after "
                    f"portfolio as_of ({self.as_of.isoformat()})."
                )

            contract: OptionContract = pos.position.contract
            asset = asset_map.get(contract.underlying_asset_id)
            if asset is None:
                raise PortfolioConsistencyError(
                    f"{context_label} references unregistered underlying_asset_id "
                    f"'{contract.underlying_asset_id}'."
                )
            if contract.currency != asset.currency:
                raise CurrencyMismatchError(
                    f"{context_label} contract currency '{contract.currency}' does not match "
                    f"registered asset '{asset.asset_id}' currency '{asset.currency}'."
                )
            currencies_seen.add(contract.currency)

        for idx, pos in enumerate(self.standalone_positions):
            if pos.parent_strategy_id is not None:
                raise PortfolioOwnershipError(
                    f"standalone_positions[{idx}] sets parent_strategy_id="
                    f"'{pos.parent_strategy_id}'; strategy legs must live inside PortfolioStrategy."
                )
            _register_contract_and_position(pos, f"standalone_positions[{idx}]")

        for s_idx, p_strat in enumerate(self.strategies):
            if p_strat.portfolio_id != self.portfolio_id:
                raise PortfolioOwnershipError(
                    f"strategies[{s_idx}] belongs to portfolio_id '{p_strat.portfolio_id}', "
                    f"not '{self.portfolio_id}'."
                )
            if p_strat.portfolio_strategy_id in seen_portfolio_strat_ids:
                raise PortfolioOwnershipError(
                    f"Duplicate portfolio_strategy_id '{p_strat.portfolio_strategy_id}' at "
                    f"strategies[{s_idx}]."
                )
            if (
                p_strat.portfolio_strategy_id in seen_portfolio_pos_ids
                or p_strat.portfolio_strategy_id in seen_option_pos_ids
            ):
                raise PortfolioOwnershipError(
                    f"strategies[{s_idx}].portfolio_strategy_id "
                    f"'{p_strat.portfolio_strategy_id}' collides with an existing position ID."
                )
            seen_portfolio_strat_ids.add(p_strat.portfolio_strategy_id)

            if p_strat.strategy.strategy_id in seen_strategy_ids:
                raise PortfolioOwnershipError(
                    f"Duplicate underlying Strategy.strategy_id '{p_strat.strategy.strategy_id}' "
                    f"at strategies[{s_idx}]."
                )
            seen_strategy_ids.add(p_strat.strategy.strategy_id)

            if p_strat.opened_at > self.as_of:
                raise PortfolioConsistencyError(
                    f"strategies[{s_idx}] opened_at ({p_strat.opened_at.isoformat()}) cannot be "
                    f"after portfolio as_of ({self.as_of.isoformat()})."
                )
            if p_strat.closed_at is not None and p_strat.closed_at > self.as_of:
                raise PortfolioConsistencyError(
                    f"strategies[{s_idx}] closed_at ({p_strat.closed_at.isoformat()}) cannot be "
                    f"after portfolio as_of ({self.as_of.isoformat()})."
                )

            for m_idx, member in enumerate(p_strat.member_positions):
                _register_contract_and_position(
                    member, f"strategies[{s_idx}].member_positions[{m_idx}]"
                )

        if len(self.assets) == 0 and total_positions > 0:
            raise PortfolioConsistencyError(
                "Portfolio with option positions/strategies must explicitly register assets."
            )

        seen_cash_keys: set[tuple[str, str | None]] = set()
        owned_entity_ids = (
            seen_portfolio_pos_ids
            | seen_option_pos_ids
            | seen_portfolio_strat_ids
            | seen_strategy_ids
        )
        for c_idx, cash in enumerate(self.cash_balances):
            cash_key = (cash.currency, cash.account_bucket)
            if cash_key in seen_cash_keys:
                raise PortfolioOwnershipError(
                    f"Duplicate cash_balances entry for (currency='{cash.currency}', "
                    f"account_bucket={cash.account_bucket!r}) at cash_balances[{c_idx}]."
                )
            seen_cash_keys.add(cash_key)
            if cash.account_bucket is not None and cash.account_bucket in owned_entity_ids:
                raise PortfolioOwnershipError(
                    f"cash_balances[{c_idx}].account_bucket '{cash.account_bucket}' collides with "
                    "an existing position/strategy identifier (cash double-count guard)."
                )
            if cash.as_of > self.as_of:
                raise PortfolioConsistencyError(
                    f"cash_balances[{c_idx}].as_of ({cash.as_of.isoformat()}) cannot be after "
                    f"portfolio as_of ({self.as_of.isoformat()})."
                )
            currencies_seen.add(cash.currency)

        if len(currencies_seen) > MAX_PORTFOLIO_CURRENCIES:
            raise PortfolioResourceLimitError(
                f"Portfolio distinct currencies ({len(currencies_seen)}) exceeds maximum "
                f"({MAX_PORTFOLIO_CURRENCIES})."
            )
        return self

    @property
    def ordered_asset_ids(self) -> tuple[str, ...]:
        """Return deterministically sorted asset identifiers in this portfolio."""
        return tuple(sorted(asset.asset_id for asset in self.assets))

    @property
    def active_standalone_positions(self) -> tuple[PortfolioPosition, ...]:
        """Return only OPEN standalone PortfolioPositions eligible for forward MTM risk."""
        return tuple(pos for pos in self.standalone_positions if pos.is_open)

    @property
    def active_strategies(self) -> tuple[PortfolioStrategy, ...]:
        """Return only OPEN PortfolioStrategies eligible for forward MTM risk."""
        return tuple(strat for strat in self.strategies if strat.is_open)

    @property
    def active_currencies(self) -> tuple[str, ...]:
        """Return deterministically sorted currencies across active holdings, cash, and base."""
        codes: set[str] = {self.base_currency}
        for pos in self.active_standalone_positions:
            codes.add(pos.currency)
        for strat in self.active_strategies:
            codes.add(strat.currency)
        for cash in self.cash_balances:
            codes.add(cash.currency)
        return tuple(sorted(codes))

    @property
    def active_position_count(self) -> int:
        """Count OPEN option positions across standalone holdings and active strategies."""
        return len(self.active_standalone_positions) + sum(
            sum(1 for m in strat.member_positions if m.is_open) for strat in self.strategies
        )

    @property
    def inactive_position_count(self) -> int:
        """Count closed/expired/exercised/assigned option positions excluded from MTM risk."""
        total = len(self.standalone_positions) + sum(
            len(strat.member_positions) for strat in self.strategies
        )
        return total - self.active_position_count


class PortfolioAssetExposure(BaseModel):
    """Per-underlying exposure and Greek aggregation summary (Phase 9 valuation output model)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset_id: str
    symbol: str
    local_currency: str
    fx_rate_to_base: Decimal
    spot_price: Decimal
    active_strategy_count: int
    active_position_count: int
    net_contract_quantity_signed: Decimal
    gross_contract_quantity: Decimal
    market_value_local: Decimal
    market_value_base: Decimal
    net_initial_cash_flow_local: Decimal
    unrealized_pnl_base: Decimal
    net_delta_local: Decimal
    net_gamma_local: Decimal
    net_theta_local: Decimal
    net_vega_local: Decimal
    net_rho_local: Decimal
    dollar_delta_base: Decimal
    vega_base: Decimal
    theta_base: Decimal
    rho_base: Decimal
    gross_notional_concentration_share: Decimal
    standalone_var_base: Decimal | None = None
    standalone_es_base: Decimal | None = None

    @field_validator("asset_id", "symbol", mode="before")
    @classmethod
    def _validate_asset_texts(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("local_currency", mode="before")
    @classmethod
    def _validate_local_currency(cls, value: object) -> str:
        return _validate_currency(value, "local_currency")

    @field_validator("fx_rate_to_base", "spot_price", mode="before")
    @classmethod
    def _validate_pos_fields(cls, value: object, info: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, getattr(info, "field_name", "value"))

    @field_validator("active_strategy_count", "active_position_count", mode="before")
    @classmethod
    def _validate_counts(cls, value: object, info: object) -> int:
        return _validate_strict_int(value, getattr(info, "field_name", "count"), minimum=0)

    @field_validator("gross_contract_quantity", "gross_notional_concentration_share", mode="before")
    @classmethod
    def _validate_non_neg_fields(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_non_negative_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator(
        "net_contract_quantity_signed",
        "market_value_local",
        "market_value_base",
        "net_initial_cash_flow_local",
        "unrealized_pnl_base",
        "net_delta_local",
        "net_gamma_local",
        "net_theta_local",
        "net_vega_local",
        "net_rho_local",
        "dollar_delta_base",
        "vega_base",
        "theta_base",
        "rho_base",
        mode="before",
    )
    @classmethod
    def _validate_signed_fields(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("standalone_var_base", "standalone_es_base", mode="before")
    @classmethod
    def _validate_opt_signed_fields(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @model_validator(mode="after")
    def _validate_asset_exposure_invariants(self) -> PortfolioAssetExposure:
        if self.active_strategy_count + self.active_position_count < 1:
            raise PortfolioConsistencyError(
                f"PortfolioAssetExposure '{self.asset_id}' requires >= 1 active strategy or "
                "position."
            )
        if self.gross_contract_quantity < self.net_contract_quantity_signed.copy_abs():
            raise PortfolioConsistencyError(
                f"gross_contract_quantity ({self.gross_contract_quantity}) cannot be less than "
                f"|net_contract_quantity_signed| ({self.net_contract_quantity_signed.copy_abs()})."
            )
        if self.gross_notional_concentration_share > Decimal("1"):
            raise PortfolioConsistencyError(
                f"gross_notional_concentration_share ({self.gross_notional_concentration_share}) "
                "cannot exceed 1."
            )

        prec = _invariant_precision(
            self.market_value_local,
            self.fx_rate_to_base,
            self.spot_price,
            self.net_delta_local,
            self.net_vega_local,
            self.net_theta_local,
            self.net_rho_local,
            self.market_value_base,
            self.dollar_delta_base,
        )
        with _invariant_validation_context(prec):
            exp_mv = self.market_value_local * self.fx_rate_to_base
            exp_dd = self.net_delta_local * self.spot_price * self.fx_rate_to_base
            exp_v = self.net_vega_local * self.fx_rate_to_base
            exp_t = self.net_theta_local * self.fx_rate_to_base
            exp_r = self.net_rho_local * self.fx_rate_to_base

        _assert_close_decimal(
            self.market_value_base,
            exp_mv,
            _product_math_tolerance(
                self.market_value_local,
                self.fx_rate_to_base,
                reported_output=self.market_value_base,
            ),
            "PortfolioAssetExposure.market_value_base",
        )
        _assert_close_decimal(
            self.dollar_delta_base,
            exp_dd,
            _product_math_tolerance(
                self.net_delta_local * self.spot_price,
                self.fx_rate_to_base,
                self.net_delta_local,
                self.spot_price,
                reported_output=self.dollar_delta_base,
            ),
            "PortfolioAssetExposure.dollar_delta_base",
        )
        _assert_close_decimal(
            self.vega_base,
            exp_v,
            _product_math_tolerance(
                self.net_vega_local, self.fx_rate_to_base, reported_output=self.vega_base
            ),
            "PortfolioAssetExposure.vega_base",
        )
        _assert_close_decimal(
            self.theta_base,
            exp_t,
            _product_math_tolerance(
                self.net_theta_local, self.fx_rate_to_base, reported_output=self.theta_base
            ),
            "PortfolioAssetExposure.theta_base",
        )
        _assert_close_decimal(
            self.rho_base,
            exp_r,
            _product_math_tolerance(
                self.net_rho_local, self.fx_rate_to_base, reported_output=self.rho_base
            ),
            "PortfolioAssetExposure.rho_base",
        )

        if self.standalone_var_base is not None and self.standalone_es_base is not None:
            tol = _exposure_math_tolerance(
                self.standalone_var_base, reported_output=self.standalone_es_base
            )
            prec = _invariant_precision(self.standalone_var_base, self.standalone_es_base, tol)
            with _invariant_validation_context(prec):
                below = self.standalone_es_base < self.standalone_var_base - tol
            if below:
                raise PortfolioConsistencyError(
                    f"standalone_es_base ({self.standalone_es_base}) cannot be strictly below "
                    f"standalone_var_base ({self.standalone_var_base})."
                )
        return self


class PortfolioCurrencyExposure(BaseModel):
    """Per-currency MTM, cash, and FX-translation exposure summary in local and base currency."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    fx_rate_to_base: Decimal
    option_market_value_local: Decimal
    cash_balance_local: Decimal
    total_exposure_local: Decimal
    option_market_value_base: Decimal
    cash_balance_base: Decimal
    total_exposure_base: Decimal
    fx_delta_base_per_unit_fx: Decimal
    fx_one_percent_sensitivity_base: Decimal
    vega_base: Decimal
    theta_base: Decimal
    rho_base: Decimal

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("fx_rate_to_base", mode="before")
    @classmethod
    def _validate_fx(cls, value: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, "fx_rate_to_base")

    @field_validator(
        "option_market_value_local",
        "cash_balance_local",
        "total_exposure_local",
        "option_market_value_base",
        "cash_balance_base",
        "total_exposure_base",
        "fx_delta_base_per_unit_fx",
        "fx_one_percent_sensitivity_base",
        "vega_base",
        "theta_base",
        "rho_base",
        mode="before",
    )
    @classmethod
    def _validate_signed_values(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @model_validator(mode="after")
    def _validate_currency_exposure_invariants(self) -> PortfolioCurrencyExposure:
        prec = _invariant_precision(
            self.option_market_value_local,
            self.cash_balance_local,
            self.fx_rate_to_base,
            self.option_market_value_base,
            self.cash_balance_base,
            self.total_exposure_base,
        )
        with _invariant_validation_context(prec):
            exp_tot_local = self.option_market_value_local + self.cash_balance_local
            exp_opt_base = self.option_market_value_local * self.fx_rate_to_base
            exp_cash_base = self.cash_balance_local * self.fx_rate_to_base
            exp_tot_base = exp_opt_base + exp_cash_base

        _assert_close_decimal(
            self.total_exposure_local,
            exp_tot_local,
            _exposure_math_tolerance(
                self.option_market_value_local,
                self.cash_balance_local,
                reported_output=self.total_exposure_local,
            ),
            "PortfolioCurrencyExposure.total_exposure_local",
        )
        _assert_close_decimal(
            self.option_market_value_base,
            exp_opt_base,
            _product_math_tolerance(
                self.option_market_value_local,
                self.fx_rate_to_base,
                reported_output=self.option_market_value_base,
            ),
            "PortfolioCurrencyExposure.option_market_value_base",
        )
        _assert_close_decimal(
            self.cash_balance_base,
            exp_cash_base,
            _product_math_tolerance(
                self.cash_balance_local,
                self.fx_rate_to_base,
                reported_output=self.cash_balance_base,
            ),
            "PortfolioCurrencyExposure.cash_balance_base",
        )
        _assert_close_decimal(
            self.total_exposure_base,
            exp_tot_base,
            _exposure_math_tolerance(
                self.option_market_value_base,
                self.cash_balance_base,
                reported_output=self.total_exposure_base,
            ),
            "PortfolioCurrencyExposure.total_exposure_base",
        )

        # Base-currency self-pair (fx_rate_to_base == 1) may carry zero FX sensitivities;
        # any non-unit FX rate or non-zero reported FX sensitivity must match linear local/1% rules.
        zero_sens = self.fx_delta_base_per_unit_fx == Decimal(
            "0"
        ) and self.fx_one_percent_sensitivity_base == Decimal("0")
        if self.fx_rate_to_base != Decimal("1") or not zero_sens:
            with _invariant_validation_context(prec):
                exp_1pct = self.total_exposure_base * Decimal("0.01")
            _assert_close_decimal(
                self.fx_delta_base_per_unit_fx,
                self.total_exposure_local,
                _exposure_math_tolerance(
                    self.total_exposure_local,
                    reported_output=self.fx_delta_base_per_unit_fx,
                ),
                "PortfolioCurrencyExposure.fx_delta_base_per_unit_fx",
            )
            _assert_close_decimal(
                self.fx_one_percent_sensitivity_base,
                exp_1pct,
                _exposure_math_tolerance(
                    self.total_exposure_base,
                    Decimal("0.01"),
                    reported_output=self.fx_one_percent_sensitivity_base,
                ),
                "PortfolioCurrencyExposure.fx_one_percent_sensitivity_base",
            )
        return self


class PortfolioValuation(BaseModel):
    """Immutable base-currency portfolio valuation and decomposed exposure container."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_id: str
    base_currency: str
    valuation_timestamp: datetime
    active_position_count: int
    inactive_position_count: int
    option_market_value_base: Decimal
    cash_balance_base: Decimal
    total_equity_base: Decimal
    total_net_initial_cash_flow_base: Decimal
    total_unrealized_pnl_base: Decimal
    asset_exposures: tuple[PortfolioAssetExposure, ...]
    currency_exposures: tuple[PortfolioCurrencyExposure, ...]
    total_dollar_delta_base: Decimal
    total_vega_base: Decimal
    total_theta_base: Decimal
    total_rho_base: Decimal
    fx_quotes_used: tuple[FxRateQuote, ...] = ()
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    assumptions: CalculationAssumptions

    @field_validator("portfolio_id", mode="before")
    @classmethod
    def _validate_portfolio_id(cls, value: object) -> str:
        return _validate_text(value, "portfolio_id")

    @field_validator("base_currency", mode="before")
    @classmethod
    def _validate_base_curr(cls, value: object) -> str:
        return _validate_currency(value, "base_currency")

    @field_validator("valuation_timestamp", mode="before")
    @classmethod
    def _validate_val_ts(cls, value: object) -> datetime:
        return _validate_ts(value, "valuation_timestamp")

    @field_validator("active_position_count", "inactive_position_count", mode="before")
    @classmethod
    def _validate_pos_counts(cls, value: object, info: object) -> int:
        return _validate_strict_int(value, getattr(info, "field_name", "count"), minimum=0)

    @field_validator(
        "option_market_value_base",
        "cash_balance_base",
        "total_equity_base",
        "total_net_initial_cash_flow_base",
        "total_unrealized_pnl_base",
        "total_dollar_delta_base",
        "total_vega_base",
        "total_theta_base",
        "total_rho_base",
        mode="before",
    )
    @classmethod
    def _validate_signed_totals(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("asset_exposures", "currency_exposures", "fx_quotes_used", mode="before")
    @classmethod
    def _validate_seq_fields(cls, value: object, info: object) -> tuple[object, ...]:
        return _validate_sequence_input(value, getattr(info, "field_name", "items"))

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)

    @model_validator(mode="after")
    def _validate_valuation_invariants(self) -> PortfolioValuation:
        if len(self.asset_exposures) > MAX_PORTFOLIO_ASSETS:
            raise PortfolioResourceLimitError(
                f"asset_exposures ({len(self.asset_exposures)}) exceeds maximum "
                f"({MAX_PORTFOLIO_ASSETS})."
            )
        if len(self.currency_exposures) > MAX_PORTFOLIO_CURRENCIES:
            raise PortfolioResourceLimitError(
                f"currency_exposures ({len(self.currency_exposures)}) exceeds maximum "
                f"({MAX_PORTFOLIO_CURRENCIES})."
            )

        prec = _invariant_precision(
            self.option_market_value_base,
            self.cash_balance_base,
            self.total_equity_base,
            self.total_net_initial_cash_flow_base,
            self.total_unrealized_pnl_base,
        )
        with _invariant_validation_context(prec):
            exp_equity = self.option_market_value_base + self.cash_balance_base
            exp_pnl = self.option_market_value_base + self.total_net_initial_cash_flow_base

        _assert_close_decimal(
            self.total_equity_base,
            exp_equity,
            _exposure_math_tolerance(
                self.option_market_value_base,
                self.cash_balance_base,
                reported_output=self.total_equity_base,
            ),
            "PortfolioValuation.total_equity_base",
        )
        _assert_close_decimal(
            self.total_unrealized_pnl_base,
            exp_pnl,
            _exposure_math_tolerance(
                self.option_market_value_base,
                self.total_net_initial_cash_flow_base,
                reported_output=self.total_unrealized_pnl_base,
            ),
            "PortfolioValuation.total_unrealized_pnl_base",
        )

        # Validate FX quotes used: exact quote_currency == base_currency, unique base_currency,
        # valid timestamps, and non-degraded quality.
        fx_map: dict[str, FxRateQuote] = {}
        for idx, fx in enumerate(self.fx_quotes_used):
            if fx.quote_currency != self.base_currency:
                raise CurrencyMismatchError(
                    f"fx_quotes_used[{idx}] pair '{fx.pair_code}' has quote_currency="
                    f"'{fx.quote_currency}' != portfolio base_currency '{self.base_currency}'."
                )
            if fx.base_currency in fx_map:
                raise PortfolioConsistencyError(
                    f"Duplicate FX quote for base_currency '{fx.base_currency}'."
                )
            if fx.quality_status in (
                DataQualityStatus.INDICATIVE,
                DataQualityStatus.PARTIAL,
                DataQualityStatus.SUSPECT,
            ):
                raise PortfolioValidationError(
                    f"fx_quotes_used[{idx}] quality_status '{fx.quality_status.value}' is "
                    "disallowed for valuation."
                )
            if (
                fx.quality_status == DataQualityStatus.STALE
                and RiskEstimationFlag.STALE_INPUT_ALLOWED not in self.estimation_flags
            ):
                raise PortfolioConsistencyError(
                    f"STALE fx_quotes_used[{idx}] requires RiskEstimationFlag.STALE_INPUT_ALLOWED."
                )
            if fx.as_of > self.valuation_timestamp:
                raise PortfolioConsistencyError(
                    f"fx_quotes_used[{idx}] as_of ({fx.as_of.isoformat()}) cannot be after "
                    f"valuation_timestamp ({self.valuation_timestamp.isoformat()})."
                )
            fx_map[fx.base_currency] = fx

        # Validate asset exposures uniqueness and aggregate parity
        seen_assets: set[str] = set()
        sum_asset_mv = Decimal("0")
        sum_dd = Decimal("0")
        sum_v = Decimal("0")
        sum_t = Decimal("0")
        sum_r = Decimal("0")
        asset_mv_vals: list[Decimal] = []
        for ae in self.asset_exposures:
            if ae.asset_id in seen_assets:
                raise PortfolioConsistencyError(
                    f"Duplicate asset_id '{ae.asset_id}' in asset_exposures."
                )
            seen_assets.add(ae.asset_id)
            if ae.local_currency == self.base_currency:
                if ae.fx_rate_to_base != Decimal("1"):
                    raise PortfolioConsistencyError(
                        f"Asset '{ae.asset_id}' in base currency '{self.base_currency}' must have "
                        f"fx_rate_to_base == 1; received {ae.fx_rate_to_base}."
                    )
            else:
                fx_q = fx_map.get(ae.local_currency)
                if fx_q is None:
                    raise MissingRiskMarketDataError(
                        f"Missing FxRateQuote for '{ae.local_currency}/{self.base_currency}' "
                        f"referenced by asset '{ae.asset_id}'."
                    )
                if fx_q.rate != ae.fx_rate_to_base:
                    raise PortfolioConsistencyError(
                        f"Asset '{ae.asset_id}' fx_rate_to_base ({ae.fx_rate_to_base}) conflicts "
                        f"with fx_quotes_used rate ({fx_q.rate})."
                    )
            asset_mv_vals.append(ae.market_value_base)
            with _invariant_validation_context(prec):
                sum_asset_mv += ae.market_value_base
                sum_dd += ae.dollar_delta_base
                sum_v += ae.vega_base
                sum_t += ae.theta_base
                sum_r += ae.rho_base

        if self.asset_exposures:
            _assert_close_decimal(
                self.option_market_value_base,
                sum_asset_mv,
                _exposure_math_tolerance(
                    *asset_mv_vals, reported_output=self.option_market_value_base
                ),
                "PortfolioValuation.option_market_value_base vs sum(asset_exposures)",
            )
            _assert_close_decimal(
                self.total_dollar_delta_base,
                sum_dd,
                _exposure_math_tolerance(
                    *(ae.dollar_delta_base for ae in self.asset_exposures),
                    reported_output=self.total_dollar_delta_base,
                ),
                "PortfolioValuation.total_dollar_delta_base",
            )
            _assert_close_decimal(
                self.total_vega_base,
                sum_v,
                _exposure_math_tolerance(
                    *(ae.vega_base for ae in self.asset_exposures),
                    reported_output=self.total_vega_base,
                ),
                "PortfolioValuation.total_vega_base",
            )
            _assert_close_decimal(
                self.total_theta_base,
                sum_t,
                _exposure_math_tolerance(
                    *(ae.theta_base for ae in self.asset_exposures),
                    reported_output=self.total_theta_base,
                ),
                "PortfolioValuation.total_theta_base",
            )
            _assert_close_decimal(
                self.total_rho_base,
                sum_r,
                _exposure_math_tolerance(
                    *(ae.rho_base for ae in self.asset_exposures),
                    reported_output=self.total_rho_base,
                ),
                "PortfolioValuation.total_rho_base",
            )

        # Validate currency exposures uniqueness, FX parity, and aggregate equity parity
        seen_curr: set[str] = set()
        sum_ccy_opt = Decimal("0")
        sum_ccy_cash = Decimal("0")
        sum_ccy_tot = Decimal("0")
        for ce in self.currency_exposures:
            if ce.currency in seen_curr:
                raise PortfolioConsistencyError(
                    f"Duplicate currency '{ce.currency}' in currency_exposures."
                )
            seen_curr.add(ce.currency)
            if ce.currency == self.base_currency:
                if ce.fx_rate_to_base != Decimal("1"):
                    raise PortfolioConsistencyError(
                        f"Base currency exposure '{ce.currency}' must have fx_rate_to_base == 1; "
                        f"received {ce.fx_rate_to_base}."
                    )
                if ce.fx_delta_base_per_unit_fx != Decimal(
                    "0"
                ) or ce.fx_one_percent_sensitivity_base != Decimal("0"):
                    raise PortfolioConsistencyError(
                        f"Base currency exposure '{ce.currency}' cannot report non-zero FX "
                        "sensitivity."
                    )
            else:
                fx_q = fx_map.get(ce.currency)
                if fx_q is None:
                    raise MissingRiskMarketDataError(
                        f"Missing FxRateQuote for '{ce.currency}/{self.base_currency}' "
                        "in currency_exposures."
                    )
                if fx_q.rate != ce.fx_rate_to_base:
                    raise PortfolioConsistencyError(
                        f"Currency '{ce.currency}' fx_rate_to_base ({ce.fx_rate_to_base}) "
                        f"conflicts with fx_quotes_used rate ({fx_q.rate})."
                    )
            with _invariant_validation_context(prec):
                sum_ccy_opt += ce.option_market_value_base
                sum_ccy_cash += ce.cash_balance_base
                sum_ccy_tot += ce.total_exposure_base

        if self.currency_exposures:
            _assert_close_decimal(
                self.option_market_value_base,
                sum_ccy_opt,
                _exposure_math_tolerance(
                    *(ce.option_market_value_base for ce in self.currency_exposures),
                    reported_output=self.option_market_value_base,
                ),
                "PortfolioValuation.option_market_value_base vs sum(currency_exposures)",
            )
            _assert_close_decimal(
                self.cash_balance_base,
                sum_ccy_cash,
                _exposure_math_tolerance(
                    *(ce.cash_balance_base for ce in self.currency_exposures),
                    reported_output=self.cash_balance_base,
                ),
                "PortfolioValuation.cash_balance_base vs sum(currency_exposures)",
            )
            _assert_close_decimal(
                self.total_equity_base,
                sum_ccy_tot,
                _exposure_math_tolerance(
                    *(ce.total_exposure_base for ce in self.currency_exposures),
                    reported_output=self.total_equity_base,
                ),
                "PortfolioValuation.total_equity_base vs sum(currency_exposures)",
            )
        return self


class PortfolioRiskContribution(BaseModel):
    """Per-component risk attribution record (Marginal, Component, Incremental VaR/ES)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    component_kind: PortfolioComponentKind
    component_id: str
    currency: str
    standalone_var: Decimal | None = None
    standalone_es: Decimal | None = None
    marginal_var: Decimal | None = None
    marginal_es: Decimal | None = None
    component_var: Decimal | None = None
    component_es: Decimal | None = None
    incremental_var: Decimal | None = None
    incremental_es: Decimal | None = None
    pct_of_portfolio_var: Decimal | None = None
    pct_of_portfolio_es: Decimal | None = None
    diversification_benefit_es: Decimal | None = None

    @field_validator("component_kind", mode="before")
    @classmethod
    def _validate_kind(cls, value: object) -> PortfolioComponentKind:
        if isinstance(value, PortfolioComponentKind):
            return value
        if isinstance(value, str):
            try:
                return PortfolioComponentKind(value.strip().upper())
            except ValueError as exc:
                raise PortfolioValidationError(
                    f"component_kind must be a valid PortfolioComponentKind; received {value!r}."
                ) from exc
        raise PortfolioValidationError("component_kind must be a PortfolioComponentKind enum.")

    @field_validator("component_id", mode="before")
    @classmethod
    def _validate_id(cls, value: object) -> str:
        return _validate_text(value, "component_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator(
        "standalone_var",
        "standalone_es",
        "marginal_var",
        "marginal_es",
        "component_var",
        "component_es",
        "incremental_var",
        "incremental_es",
        "pct_of_portfolio_var",
        "pct_of_portfolio_es",
        "diversification_benefit_es",
        mode="before",
    )
    @classmethod
    def _validate_opt_signed(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @model_validator(mode="after")
    def _validate_contribution_invariants(self) -> PortfolioRiskContribution:
        has_any = any(
            v is not None
            for v in (
                self.standalone_var,
                self.standalone_es,
                self.component_var,
                self.component_es,
                self.incremental_var,
                self.incremental_es,
            )
        )
        if not has_any:
            raise PortfolioConsistencyError(
                f"PortfolioRiskContribution '{self.component_id}' must specify at least one "
                "risk attribution metric."
            )
        if self.standalone_var is not None and self.standalone_es is not None:
            tol = _exposure_math_tolerance(self.standalone_var, reported_output=self.standalone_es)
            prec = _invariant_precision(self.standalone_var, self.standalone_es, tol)
            with _invariant_validation_context(prec):
                below = self.standalone_es < self.standalone_var - tol
            if below:
                raise PortfolioConsistencyError(
                    f"standalone_es ({self.standalone_es}) cannot be strictly below "
                    f"standalone_var ({self.standalone_var})."
                )
        if (
            self.standalone_es is not None
            and self.component_es is not None
            and self.diversification_benefit_es is not None
        ):
            prec = _invariant_precision(
                self.standalone_es, self.component_es, self.diversification_benefit_es
            )
            with _invariant_validation_context(prec):
                exp_db = self.standalone_es - self.component_es
            _assert_close_decimal(
                self.diversification_benefit_es,
                exp_db,
                _exposure_math_tolerance(
                    self.standalone_es,
                    self.component_es,
                    reported_output=self.diversification_benefit_es,
                ),
                "PortfolioRiskContribution.diversification_benefit_es",
            )
        return self


class PortfolioRiskSummary(BaseModel):
    """Portfolio-level VaR, Expected Shortfall, diversification, and attribution summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_id: str
    base_currency: str
    methodology: RiskMethodology
    confidence_level: Decimal
    horizon: RiskHorizon
    include_cash_in_fx_risk: bool = True
    portfolio_var_loss: Decimal
    portfolio_es_loss: Decimal
    undiversified_asset_var_sum: Decimal | None = None
    undiversified_asset_es_sum: Decimal | None = None
    diversification_benefit_var: Decimal | None = None
    diversification_benefit_es: Decimal | None = None
    diversification_ratio: Decimal | None = None
    es_allocation_residual: Decimal | None = None
    var_allocation_residual: Decimal | None = None
    hhi_risk_concentration: Decimal | None = None
    contributions: tuple[PortfolioRiskContribution, ...] = ()
    metadata: RiskResultMetadata

    @field_validator("portfolio_id", mode="before")
    @classmethod
    def _validate_pid(cls, value: object) -> str:
        return _validate_text(value, "portfolio_id")

    @field_validator("base_currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return _validate_currency(value, "base_currency")

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _validate_alpha(cls, value: object) -> Decimal:
        alpha = _validate_strict_portfolio_decimal(value, "confidence_level")
        if alpha <= Decimal("0") or alpha >= Decimal("1"):
            raise PortfolioValidationError(
                f"confidence_level must satisfy 0 < confidence_level < 1; received {alpha}."
            )
        return alpha

    @field_validator("include_cash_in_fx_risk", mode="before")
    @classmethod
    def _validate_cash_fx_flag(cls, value: object) -> bool:
        return _validate_strict_bool(value, "include_cash_in_fx_risk")

    @field_validator("portfolio_var_loss", "portfolio_es_loss", mode="before")
    @classmethod
    def _validate_losses(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "loss"))
        )

    @field_validator(
        "undiversified_asset_var_sum",
        "undiversified_asset_es_sum",
        "diversification_benefit_var",
        "diversification_benefit_es",
        "diversification_ratio",
        mode="before",
    )
    @classmethod
    def _validate_opt_signed(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator(
        "es_allocation_residual",
        "var_allocation_residual",
        "hhi_risk_concentration",
        mode="before",
    )
    @classmethod
    def _validate_opt_non_neg(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_signed_zero(
            _validate_non_negative_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("contributions", mode="before")
    @classmethod
    def _validate_contribs_seq(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence_input(value, "contributions")
        if len(items) > MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS:
            raise PortfolioResourceLimitError(
                f"contributions ({len(items)}) exceeds maximum "
                f"({MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS})."
            )
        return items

    @model_validator(mode="after")
    def _validate_summary_invariants(self) -> PortfolioRiskSummary:
        tol = _exposure_math_tolerance(
            self.portfolio_var_loss, reported_output=self.portfolio_es_loss
        )
        prec_loss = _invariant_precision(self.portfolio_var_loss, self.portfolio_es_loss, tol)
        with _invariant_validation_context(prec_loss):
            es_below_var = self.portfolio_es_loss < self.portfolio_var_loss - tol
        if es_below_var:
            raise PortfolioConsistencyError(
                f"portfolio_es_loss ({self.portfolio_es_loss}) cannot be strictly below "
                f"portfolio_var_loss ({self.portfolio_var_loss})."
            )
        if self.hhi_risk_concentration is not None and self.hhi_risk_concentration > Decimal("1"):
            raise PortfolioConsistencyError(
                f"hhi_risk_concentration ({self.hhi_risk_concentration}) cannot exceed 1."
            )
        if self.metadata.currency != self.base_currency:
            raise CurrencyMismatchError(
                f"PortfolioRiskSummary metadata.currency '{self.metadata.currency}' does not "
                f"match base_currency '{self.base_currency}'."
            )
        if self.metadata.calculation.methodology != self.methodology:
            raise PortfolioConsistencyError(
                f"metadata.calculation.methodology '{self.metadata.calculation.methodology}' "
                f"conflicts with methodology '{self.methodology}'."
            )
        if (
            self.metadata.calculation.confidence_level is not None
            and self.metadata.calculation.confidence_level != self.confidence_level
        ):
            raise PortfolioConsistencyError(
                f"metadata.calculation.confidence_level "
                f"({self.metadata.calculation.confidence_level}) conflicts with "
                f"confidence_level ({self.confidence_level})."
            )
        if (
            self.metadata.calculation.horizon is not None
            and self.metadata.calculation.horizon != self.horizon
        ):
            raise PortfolioConsistencyError(
                "metadata.calculation.horizon conflicts with summary horizon."
            )

        if self.diversification_ratio is not None:
            if (
                self.undiversified_asset_var_sum is not None
                and self.undiversified_asset_var_sum > Decimal("0")
            ):
                prec = _invariant_precision(
                    self.portfolio_var_loss,
                    self.undiversified_asset_var_sum,
                    self.diversification_ratio,
                )
                with _invariant_validation_context(prec):
                    exp_ratio = self.portfolio_var_loss / self.undiversified_asset_var_sum
                _assert_close_decimal(
                    self.diversification_ratio,
                    exp_ratio,
                    _exposure_math_tolerance(
                        self.portfolio_var_loss,
                        self.undiversified_asset_var_sum,
                        reported_output=self.diversification_ratio,
                    ),
                    "PortfolioRiskSummary.diversification_ratio",
                )
            elif (
                self.undiversified_asset_es_sum is not None
                and self.undiversified_asset_es_sum > Decimal("0")
            ):
                prec = _invariant_precision(
                    self.portfolio_es_loss,
                    self.undiversified_asset_es_sum,
                    self.diversification_ratio,
                )
                with _invariant_validation_context(prec):
                    exp_ratio = self.portfolio_es_loss / self.undiversified_asset_es_sum
                _assert_close_decimal(
                    self.diversification_ratio,
                    exp_ratio,
                    _exposure_math_tolerance(
                        self.portfolio_es_loss,
                        self.undiversified_asset_es_sum,
                        reported_output=self.diversification_ratio,
                    ),
                    "PortfolioRiskSummary.diversification_ratio",
                )

        if (
            self.undiversified_asset_var_sum is not None
            and self.diversification_benefit_var is not None
        ):
            prec = _invariant_precision(
                self.undiversified_asset_var_sum,
                self.portfolio_var_loss,
                self.diversification_benefit_var,
            )
            with _invariant_validation_context(prec):
                exp_db_v = self.undiversified_asset_var_sum - self.portfolio_var_loss
            _assert_close_decimal(
                self.diversification_benefit_var,
                exp_db_v,
                _exposure_math_tolerance(
                    self.undiversified_asset_var_sum,
                    self.portfolio_var_loss,
                    reported_output=self.diversification_benefit_var,
                ),
                "PortfolioRiskSummary.diversification_benefit_var",
            )

        if (
            self.undiversified_asset_es_sum is not None
            and self.diversification_benefit_es is not None
        ):
            prec = _invariant_precision(
                self.undiversified_asset_es_sum,
                self.portfolio_es_loss,
                self.diversification_benefit_es,
            )
            with _invariant_validation_context(prec):
                exp_db_es = self.undiversified_asset_es_sum - self.portfolio_es_loss
            _assert_close_decimal(
                self.diversification_benefit_es,
                exp_db_es,
                _exposure_math_tolerance(
                    self.undiversified_asset_es_sum,
                    self.portfolio_es_loss,
                    reported_output=self.diversification_benefit_es,
                ),
                "PortfolioRiskSummary.diversification_benefit_es",
            )

        seen_contribs: set[tuple[PortfolioComponentKind, str]] = set()
        for idx, c in enumerate(self.contributions):
            if c.currency != self.base_currency:
                raise CurrencyMismatchError(
                    f"contributions[{idx}] currency '{c.currency}' does not match portfolio "
                    f"base_currency '{self.base_currency}'."
                )
            key = (c.component_kind, c.component_id)
            if key in seen_contribs:
                raise PortfolioConsistencyError(
                    f"Duplicate contribution entry {key} in PortfolioRiskSummary."
                )
            seen_contribs.add(key)
        return self


class PortfolioScenarioResult(BaseModel):
    """Cross-asset deterministic scenario or non-probabilistic stress-test result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    portfolio_id: str
    base_currency: str
    scenario_kind: PortfolioScenarioKind
    has_statistical_probability: bool = False
    baseline_total_equity_base: Decimal
    shocked_total_equity_base: Decimal
    portfolio_mtm_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal
    liquidity_slippage_penalty_base: Decimal = Decimal("0.00")
    total_stressed_pnl_base: Decimal
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    assumptions: CalculationAssumptions

    @field_validator("scenario_id", "portfolio_id", mode="before")
    @classmethod
    def _validate_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("base_currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return _validate_currency(value, "base_currency")

    @field_validator("scenario_kind", mode="before")
    @classmethod
    def _validate_kind(cls, value: object) -> PortfolioScenarioKind:
        if isinstance(value, PortfolioScenarioKind):
            return value
        if isinstance(value, str):
            try:
                return PortfolioScenarioKind(value.strip().upper())
            except ValueError as exc:
                raise PortfolioValidationError(
                    f"scenario_kind must be a valid PortfolioScenarioKind; received {value!r}."
                ) from exc
        raise PortfolioValidationError("scenario_kind must be a PortfolioScenarioKind enum.")

    @field_validator("has_statistical_probability", mode="before")
    @classmethod
    def _validate_prob_flag(cls, value: object) -> bool:
        return _validate_strict_bool(value, "has_statistical_probability")

    @field_validator(
        "baseline_total_equity_base",
        "shocked_total_equity_base",
        "portfolio_mtm_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        "total_stressed_pnl_base",
        mode="before",
    )
    @classmethod
    def _validate_signed_pnls(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("liquidity_slippage_penalty_base", mode="before")
    @classmethod
    def _validate_slippage(cls, value: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_non_negative_portfolio_decimal(value, "liquidity_slippage_penalty_base")
        )

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _validate_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)

    @model_validator(mode="after")
    def _validate_scenario_invariants(self) -> PortfolioScenarioResult:
        if (
            self.scenario_kind
            in (
                PortfolioScenarioKind.HYPOTHETICAL_STRESS,
                PortfolioScenarioKind.DETERMINISTIC_SHOCK,
            )
            and self.has_statistical_probability
        ):
            raise PortfolioConsistencyError(
                f"scenario_kind='{self.scenario_kind.value}' cannot claim statistical "
                "probability (has_statistical_probability must be False)."
            )

        prec = _invariant_precision(
            self.baseline_total_equity_base,
            self.shocked_total_equity_base,
            self.portfolio_mtm_pnl_base,
            self.local_mtm_pnl_in_base,
            self.fx_translation_pnl_base,
            self.fx_mtm_cross_pnl_base,
            self.liquidity_slippage_penalty_base,
            self.total_stressed_pnl_base,
        )
        with _invariant_validation_context(prec):
            exp_mtm = self.shocked_total_equity_base - self.baseline_total_equity_base
            exp_decomp = (
                self.local_mtm_pnl_in_base
                + self.fx_translation_pnl_base
                + self.fx_mtm_cross_pnl_base
            )
            exp_stressed = self.portfolio_mtm_pnl_base - self.liquidity_slippage_penalty_base

        _assert_close_decimal(
            self.portfolio_mtm_pnl_base,
            exp_mtm,
            _exposure_math_tolerance(
                self.shocked_total_equity_base,
                self.baseline_total_equity_base,
                reported_output=self.portfolio_mtm_pnl_base,
            ),
            "PortfolioScenarioResult.portfolio_mtm_pnl_base vs equity change",
        )
        _assert_close_decimal(
            self.portfolio_mtm_pnl_base,
            exp_decomp,
            _exposure_math_tolerance(
                self.local_mtm_pnl_in_base,
                self.fx_translation_pnl_base,
                self.fx_mtm_cross_pnl_base,
                reported_output=self.portfolio_mtm_pnl_base,
            ),
            "PortfolioScenarioResult local+FX+cross decomposition",
        )
        _assert_close_decimal(
            self.total_stressed_pnl_base,
            exp_stressed,
            _exposure_math_tolerance(
                self.portfolio_mtm_pnl_base,
                self.liquidity_slippage_penalty_base,
                reported_output=self.total_stressed_pnl_base,
            ),
            "PortfolioScenarioResult.total_stressed_pnl_base",
        )
        return self


class PortfolioRiskReport(BaseModel):
    """Comprehensive auditable portfolio valuation, risk, stress, and provenance bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_id: str
    portfolio_id: str
    base_currency: str
    valuation: PortfolioValuation
    risk_summaries: tuple[PortfolioRiskSummary, ...] = ()
    stress_results: tuple[PortfolioScenarioResult, ...] = ()
    input_snapshot_hash: str
    config_hash: str
    generated_at: datetime
    code_version: str
    limitations: tuple[str, ...]

    @field_validator(
        "report_id",
        "portfolio_id",
        "input_snapshot_hash",
        "config_hash",
        "code_version",
        mode="before",
    )
    @classmethod
    def _validate_texts(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("base_currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return _validate_currency(value, "base_currency")

    @field_validator("generated_at", mode="before")
    @classmethod
    def _validate_gen_ts(cls, value: object) -> datetime:
        return _validate_ts(value, "generated_at")

    @field_validator("risk_summaries", "stress_results", mode="before")
    @classmethod
    def _validate_result_seqs(cls, value: object, info: object) -> tuple[object, ...]:
        return _validate_sequence_input(value, getattr(info, "field_name", "items"))

    @field_validator("limitations", mode="before")
    @classmethod
    def _validate_limitations(cls, value: object) -> tuple[str, ...]:
        items = _validate_sequence_input(value, "limitations")
        if len(items) == 0:
            raise PortfolioConsistencyError(
                "PortfolioRiskReport must include at least one explicit model limitation."
            )
        return tuple(_validate_text(item, f"limitations[{idx}]") for idx, item in enumerate(items))

    @model_validator(mode="after")
    def _validate_report_consistency(self) -> PortfolioRiskReport:
        if len(self.risk_summaries) == 0 and len(self.stress_results) == 0:
            raise PortfolioConsistencyError(
                "PortfolioRiskReport must include at least one risk_summary or stress_result."
            )
        if self.valuation.portfolio_id != self.portfolio_id:
            raise PortfolioConsistencyError(
                f"valuation.portfolio_id '{self.valuation.portfolio_id}' does not match "
                f"report portfolio_id '{self.portfolio_id}'."
            )
        if self.valuation.base_currency != self.base_currency:
            raise CurrencyMismatchError(
                f"valuation.base_currency '{self.valuation.base_currency}' does not match "
                f"report base_currency '{self.base_currency}'."
            )
        for idx, rs in enumerate(self.risk_summaries):
            if rs.portfolio_id != self.portfolio_id:
                raise PortfolioConsistencyError(
                    f"risk_summaries[{idx}].portfolio_id '{rs.portfolio_id}' does not match "
                    f"report portfolio_id '{self.portfolio_id}'."
                )
            if rs.base_currency != self.base_currency:
                raise CurrencyMismatchError(
                    f"risk_summaries[{idx}].base_currency '{rs.base_currency}' does not match "
                    f"report base_currency '{self.base_currency}'."
                )
        seen_scen_ids: set[str] = set()
        for idx, sr in enumerate(self.stress_results):
            if sr.portfolio_id != self.portfolio_id:
                raise PortfolioConsistencyError(
                    f"stress_results[{idx}].portfolio_id '{sr.portfolio_id}' does not match "
                    f"report portfolio_id '{self.portfolio_id}'."
                )
            if sr.base_currency != self.base_currency:
                raise CurrencyMismatchError(
                    f"stress_results[{idx}].base_currency '{sr.base_currency}' does not match "
                    f"report base_currency '{self.base_currency}'."
                )
            if sr.scenario_id in seen_scen_ids:
                raise PortfolioConsistencyError(
                    f"Duplicate stress scenario_id '{sr.scenario_id}' in PortfolioRiskReport."
                )
            seen_scen_ids.add(sr.scenario_id)
        return self


__all__ = [
    "MAX_PORTFOLIO_ASSETS",
    "MAX_PORTFOLIO_CURRENCIES",
    "MAX_PORTFOLIO_POSITIONS",
    "MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS",
    "MAX_PORTFOLIO_SIGNIFICAND_DIGITS",
    "MAX_PORTFOLIO_STRATEGIES",
    "FxRateQuote",
    "Portfolio",
    "PortfolioAssetExposure",
    "PortfolioCashBalance",
    "PortfolioCurrencyExposure",
    "PortfolioPosition",
    "PortfolioRiskContribution",
    "PortfolioRiskReport",
    "PortfolioRiskSummary",
    "PortfolioScenarioResult",
    "PortfolioStrategy",
    "PortfolioValuation",
]

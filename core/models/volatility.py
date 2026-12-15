"""Immutable domain models for Phase 6 volatility analytics."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_HALF_EVEN,
    Clamped,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    FloatOperation,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import DataQualityStatus, OptionType, QuotePriceSource
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    QuoteConsistencyError,
)
from core.models.market import MarketQuote
from core.models.option import OptionContract
from core.payoff import validate_european_contract
from core.validators import (
    CALCULATION_DECIMAL_PRECISION,
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_optional_non_negative_decimal,
    validate_positive_decimal,
    validate_strict_date,
    validate_utc_timestamp,
)

_MICROSECONDS_PER_ACT365_YEAR = Decimal("31536000000000")
_ZERO = Decimal("0")
_MODEL_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: True,
    DivisionByZero: True,
    Overflow: True,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}


@contextmanager
def _isolated_28_context() -> Iterator[None]:
    """Execute model invariant arithmetic inside a fresh isolated Decimal context."""
    ctx = Context(
        prec=CALCULATION_DECIMAL_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_MODEL_TRAPS,
    )
    with localcontext(ctx):
        yield


def _validate_strict_int(value: object, field_name: str, *, minimum: int = 0) -> int:
    """Validate an integer field while rejecting booleans and non-integer types."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise DomainValidationError(f"{field_name} must be an integer, not {type(value).__name__}.")
    if value < minimum:
        raise DomainValidationError(f"{field_name} must be >= {minimum}; received {value}.")
    return value


def _validate_strict_bool(value: object, field_name: str) -> bool:
    """Validate a strict boolean field."""
    if not isinstance(value, bool):
        raise DomainValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def _validate_option_type(value: object) -> OptionType:
    """Validate an OptionType enum value."""
    if isinstance(value, OptionType):
        return value
    if isinstance(value, str):
        try:
            return OptionType(value.strip().upper())
        except ValueError as exc:
            raise DomainValidationError(
                f"option_type must be a valid OptionType ('CALL' or 'PUT'); received {value!r}."
            ) from exc
    raise DomainValidationError("option_type must be an OptionType enum member.")


def _validate_quote_price_source(value: object) -> QuotePriceSource:
    """Validate a QuotePriceSource enum value."""
    if isinstance(value, QuotePriceSource):
        return value
    if isinstance(value, str):
        try:
            return QuotePriceSource(value.strip().upper())
        except ValueError as exc:
            raise DomainValidationError(
                f"price_source must be a valid QuotePriceSource; received {value!r}."
            ) from exc
    raise DomainValidationError("price_source must be a QuotePriceSource enum member.")


def _half_ulp_28(value: Decimal) -> Decimal:
    """Return the exact 28-digit ROUND_HALF_EVEN half-ULP bound for a finite Decimal."""
    if value == _ZERO:
        return Decimal((0, (5,), -1_000_027))
    ulp_exp = max(value.adjusted() - (CALCULATION_DECIMAL_PRECISION - 1), -1_000_026)
    return Decimal((0, (5,), ulp_exp - 1))


def _elapsed_microseconds(later: datetime, earlier: datetime) -> int:
    """Compute exact integer microsecond difference `later - earlier` without float math."""
    delta = later - earlier
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


class PriceObservation(BaseModel):
    """Single time-ordered positive underlying price observation for historical volatility."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_at: datetime
    price: Decimal

    @field_validator("observed_at", mode="before")
    @classmethod
    def _validate_observed_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "observed_at")

    @field_validator("price", mode="before")
    @classmethod
    def _validate_price(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "price")


class HistoricalVolatilityResult(BaseModel):
    """Immutable historical volatility calculation result using log returns and sample std dev."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_count: int
    return_count: int
    annualization_factor: Decimal
    observation_spacing_verified: bool
    observation_interval_seconds: Decimal | None = None
    mean_log_return: Decimal
    sample_variance: Decimal
    periodic_volatility: Decimal
    annualized_volatility: Decimal
    log_returns: tuple[Decimal, ...]

    @field_validator("observation_count", mode="before")
    @classmethod
    def _validate_observation_count(cls, value: object) -> int:
        return _validate_strict_int(value, "observation_count", minimum=3)

    @field_validator("return_count", mode="before")
    @classmethod
    def _validate_return_count(cls, value: object) -> int:
        return _validate_strict_int(value, "return_count", minimum=2)

    @field_validator("annualization_factor", mode="before")
    @classmethod
    def _validate_annualization_factor(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "annualization_factor")

    @field_validator("observation_spacing_verified", mode="before")
    @classmethod
    def _validate_spacing_verified(cls, value: object) -> bool:
        return _validate_strict_bool(value, "observation_spacing_verified")

    @field_validator("observation_interval_seconds", mode="before")
    @classmethod
    def _validate_interval_seconds(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_positive_decimal(value, "observation_interval_seconds")

    @field_validator("mean_log_return", mode="before")
    @classmethod
    def _validate_mean_log_return(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "mean_log_return")

    @field_validator(
        "sample_variance", "periodic_volatility", "annualized_volatility", mode="before"
    )
    @classmethod
    def _validate_non_negative_vols(cls, value: object, info: Any) -> Decimal:
        return validate_non_negative_decimal(value, str(info.field_name))

    @field_validator("log_returns", mode="before")
    @classmethod
    def _validate_log_returns(cls, value: object) -> tuple[Decimal, ...]:
        if not isinstance(value, (tuple, list)):
            raise DomainValidationError("log_returns must be a sequence of Decimal values.")
        return tuple(coerce_strict_decimal(item, "log_returns[]") for item in value)

    @model_validator(mode="after")
    def _validate_hv_invariants(self) -> HistoricalVolatilityResult:
        if self.return_count != self.observation_count - 1:
            raise DomainValidationError(
                f"return_count ({self.return_count}) must equal observation_count - 1 "
                f"({self.observation_count - 1})."
            )
        if len(self.log_returns) != self.return_count:
            raise DomainValidationError(
                f"len(log_returns) ({len(self.log_returns)}) must equal return_count "
                f"({self.return_count})."
            )
        if self.observation_spacing_verified and self.observation_interval_seconds is None:
            raise DomainValidationError(
                "observation_interval_seconds is required when observation_spacing_verified=True."
            )
        if not self.observation_spacing_verified and self.observation_interval_seconds is not None:
            raise DomainValidationError(
                "observation_interval_seconds must be None when observation_spacing_verified=False."
            )
        if self.sample_variance == _ZERO and (
            self.periodic_volatility != _ZERO or self.annualized_volatility != _ZERO
        ):
            raise DomainValidationError(
                "Zero sample_variance requires periodic_volatility == 0 and "
                "annualized_volatility == 0."
            )
        if self.periodic_volatility == _ZERO and self.annualized_volatility != _ZERO:
            raise DomainValidationError(
                "Zero periodic_volatility requires annualized_volatility == 0."
            )
        return self


class RollingHistoricalVolatilityPoint(BaseModel):
    """Single rolling-window historical volatility estimate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_end_index: int
    observed_at: datetime | None = None
    periodic_volatility: Decimal
    annualized_volatility: Decimal

    @field_validator("window_end_index", mode="before")
    @classmethod
    def _validate_window_end_index(cls, value: object) -> int:
        return _validate_strict_int(value, "window_end_index", minimum=2)

    @field_validator("observed_at", mode="before")
    @classmethod
    def _validate_observed_at(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_utc_timestamp(value, "observed_at")

    @field_validator("periodic_volatility", "annualized_volatility", mode="before")
    @classmethod
    def _validate_vols(cls, value: object, info: Any) -> Decimal:
        return validate_non_negative_decimal(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_point(self) -> RollingHistoricalVolatilityPoint:
        if self.periodic_volatility == _ZERO and self.annualized_volatility != _ZERO:
            raise DomainValidationError(
                "Zero periodic_volatility requires annualized_volatility == 0."
            )
        return self


class RollingHistoricalVolatilityResult(BaseModel):
    """Immutable rolling-window historical volatility series."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_size: int
    annualization_factor: Decimal
    observation_spacing_verified: bool
    points: tuple[RollingHistoricalVolatilityPoint, ...]

    @field_validator("window_size", mode="before")
    @classmethod
    def _validate_window_size(cls, value: object) -> int:
        return _validate_strict_int(value, "window_size", minimum=2)

    @field_validator("annualization_factor", mode="before")
    @classmethod
    def _validate_annualization_factor(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "annualization_factor")

    @field_validator("observation_spacing_verified", mode="before")
    @classmethod
    def _validate_spacing_verified(cls, value: object) -> bool:
        return _validate_strict_bool(value, "observation_spacing_verified")

    @model_validator(mode="after")
    def _validate_rolling_series(self) -> RollingHistoricalVolatilityResult:
        if not self.points:
            raise DomainValidationError("RollingHistoricalVolatilityResult requires >= 1 point.")
        prev_idx: int | None = None
        prev_ts: datetime | None = None
        expected_delta_us: int | None = None
        for pt in self.points:
            if pt.window_end_index < self.window_size:
                raise DomainValidationError(
                    f"window_end_index ({pt.window_end_index}) cannot be less than "
                    f"window_size ({self.window_size})."
                )
            if prev_idx is not None and pt.window_end_index <= prev_idx:
                raise DomainValidationError(
                    "RollingHistoricalVolatilityResult points must have strictly increasing "
                    "window_end_index values."
                )
            if self.observation_spacing_verified:
                if pt.observed_at is None:
                    raise DomainValidationError(
                        "observed_at is required on all rolling points when "
                        "observation_spacing_verified=True."
                    )
                if prev_ts is not None:
                    step_us = _elapsed_microseconds(pt.observed_at, prev_ts)
                    if step_us <= 0:
                        raise DomainValidationError(
                            "Rolling point observed_at timestamps must be strictly increasing."
                        )
                    if expected_delta_us is None:
                        expected_delta_us = step_us
                    elif step_us != expected_delta_us:
                        raise DomainValidationError(
                            "Rolling point timestamps must preserve exact equal spacing."
                        )
                prev_ts = pt.observed_at
            elif pt.observed_at is not None:
                raise DomainValidationError(
                    "observed_at must be None on rolling points when "
                    "observation_spacing_verified=False."
                )
            prev_idx = pt.window_end_index
        return self


class ImpliedVolatilityConfig(BaseModel):
    """Immutable solver configuration for BSM implied volatility root finding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vol_tolerance: Decimal = Decimal("1e-12")
    price_abs_tolerance: Decimal = Decimal("1e-14")
    price_rel_tolerance: Decimal = Decimal("1e-12")
    min_volatility: Decimal = Decimal("1e-12")
    max_volatility: Decimal = Decimal("100")
    max_iterations: int = 100

    @field_validator("vol_tolerance", "min_volatility", "max_volatility", mode="before")
    @classmethod
    def _validate_positive_params(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("price_abs_tolerance", "price_rel_tolerance", mode="before")
    @classmethod
    def _validate_non_negative_tols(cls, value: object, info: Any) -> Decimal:
        return validate_non_negative_decimal(value, str(info.field_name))

    @field_validator("max_iterations", mode="before")
    @classmethod
    def _validate_max_iterations(cls, value: object) -> int:
        return _validate_strict_int(value, "max_iterations", minimum=1)

    @model_validator(mode="after")
    def _validate_config(self) -> ImpliedVolatilityConfig:
        if self.min_volatility >= self.max_volatility:
            raise DomainValidationError(
                f"min_volatility ({self.min_volatility}) must be strictly less than "
                f"max_volatility ({self.max_volatility})."
            )
        if self.price_abs_tolerance == _ZERO and self.price_rel_tolerance == _ZERO:
            raise DomainValidationError(
                "At least one of price_abs_tolerance or price_rel_tolerance must be > 0."
            )
        return self


class ImpliedVolatilityResult(BaseModel):
    """Immutable result of solving European BSM implied volatility for an observed price."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    option_type: OptionType
    spot_price: Decimal
    strike_price: Decimal
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    market_price: Decimal
    theoretical_price_at_iv: Decimal
    residual: Decimal
    implied_volatility: Decimal
    iterations: int
    converged: bool
    is_exact_lower_bound: bool
    lower_bound: Decimal
    upper_bound: Decimal

    @field_validator("option_type", mode="before")
    @classmethod
    def _validate_opt(cls, value: object) -> OptionType:
        return _validate_option_type(value)

    @field_validator(
        "spot_price", "strike_price", "time_to_expiration", "upper_bound", mode="before"
    )
    @classmethod
    def _validate_pos(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator(
        "market_price",
        "theoretical_price_at_iv",
        "implied_volatility",
        "lower_bound",
        mode="before",
    )
    @classmethod
    def _validate_non_neg(cls, value: object, info: Any) -> Decimal:
        return validate_non_negative_decimal(value, str(info.field_name))

    @field_validator("risk_free_rate", "residual", mode="before")
    @classmethod
    def _validate_signed(cls, value: object, info: Any) -> Decimal:
        return coerce_strict_decimal(value, str(info.field_name))

    @field_validator("iterations", mode="before")
    @classmethod
    def _validate_iterations(cls, value: object) -> int:
        return _validate_strict_int(value, "iterations", minimum=0)

    @field_validator("converged", "is_exact_lower_bound", mode="before")
    @classmethod
    def _validate_bools(cls, value: object, info: Any) -> bool:
        return _validate_strict_bool(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_iv_invariants(self) -> ImpliedVolatilityResult:
        if not self.converged:
            raise DomainValidationError(
                "ImpliedVolatilityResult cannot represent an unconverged solve (converged=True)."
            )
        if self.lower_bound >= self.upper_bound:
            raise DomainValidationError(
                f"lower_bound ({self.lower_bound}) must be strictly less than "
                f"upper_bound ({self.upper_bound})."
            )
        if not (self.lower_bound <= self.market_price < self.upper_bound):
            raise DomainValidationError(
                f"market_price ({self.market_price}) must satisfy lower_bound "
                f"({self.lower_bound}) <= market_price < upper_bound ({self.upper_bound})."
            )
        if self.is_exact_lower_bound:
            if (
                self.market_price != self.lower_bound
                or self.implied_volatility != _ZERO
                or self.iterations != 0
                or self.residual != _ZERO
                or self.theoretical_price_at_iv != self.lower_bound
            ):
                raise DomainValidationError(
                    "Exact lower-bound IV result requires market_price == theoretical_price_at_iv "
                    "== lower_bound, implied_volatility == 0, iterations == 0, and residual == 0."
                )
        elif self.market_price <= self.lower_bound or self.implied_volatility <= _ZERO:
            raise DomainValidationError(
                "Interior IV result requires market_price > lower_bound and implied_volatility > 0."
            )

        with _isolated_28_context():
            gap = ((self.theoretical_price_at_iv - self.market_price) - self.residual).copy_abs()
            bound = (
                _half_ulp_28(self.theoretical_price_at_iv)
                + _half_ulp_28(self.market_price)
                + _half_ulp_28(self.residual)
            )
        if gap > bound:
            raise DomainValidationError(
                f"residual ({self.residual}) is inconsistent with "
                f"theoretical_price_at_iv - market_price (discrepancy {gap} > {bound})."
            )
        return self


class OptionQuoteInput(BaseModel):
    """Explicitly typed input pairing an OptionContract with a MarketQuote or explicit price."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract: OptionContract
    market_quote: MarketQuote | None = None
    explicit_price: Decimal | None = None
    price_source: QuotePriceSource | None = None

    @field_validator("explicit_price", mode="before")
    @classmethod
    def _validate_explicit_price(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "explicit_price")

    @field_validator("price_source", mode="before")
    @classmethod
    def _validate_source(cls, value: object) -> QuotePriceSource | None:
        if value is None:
            return None
        return _validate_quote_price_source(value)

    @model_validator(mode="after")
    def _validate_quote_input(self) -> OptionQuoteInput:
        validate_european_contract(self.contract)
        if (self.market_quote is None) == (self.explicit_price is None):
            raise QuoteConsistencyError(
                "OptionQuoteInput requires exactly one of market_quote or explicit_price."
            )
        if self.explicit_price is not None:
            if self.price_source not in (None, QuotePriceSource.EXPLICIT):
                raise DomainValidationError(
                    f"explicit_price requires price_source=None or EXPLICIT; "
                    f"received {self.price_source}."
                )
            return self

        assert self.market_quote is not None
        if self.price_source == QuotePriceSource.EXPLICIT:
            raise DomainValidationError(
                "price_source='EXPLICIT' cannot be used with a MarketQuote input."
            )
        if self.market_quote.currency != self.contract.currency:
            raise CurrencyMismatchError(
                f"MarketQuote currency ({self.market_quote.currency}) does not match "
                f"contract currency ({self.contract.currency})."
            )
        src = self.price_source or QuotePriceSource.MID
        if src == QuotePriceSource.MID and self.market_quote.mid_price is None:
            raise QuoteConsistencyError(
                "MarketQuote requires both bid and ask prices for price_source='MID'."
            )
        if src == QuotePriceSource.BID and self.market_quote.bid is None:
            raise QuoteConsistencyError("MarketQuote bid price is missing for price_source='BID'.")
        if src == QuotePriceSource.ASK and self.market_quote.ask is None:
            raise QuoteConsistencyError("MarketQuote ask price is missing for price_source='ASK'.")
        if src == QuotePriceSource.LAST and self.market_quote.last_price is None:
            raise QuoteConsistencyError(
                "MarketQuote last_price is missing for price_source='LAST'."
            )
        return self

    @property
    def resolved_price_source(self) -> QuotePriceSource:
        """Return effective QuotePriceSource (`EXPLICIT` for scalar prices, else `MID` default)."""
        if self.explicit_price is not None:
            return QuotePriceSource.EXPLICIT
        return self.price_source or QuotePriceSource.MID


class VolatilitySmilePoint(BaseModel):
    """Single validated strike observation on a VolatilitySmile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strike_price: Decimal
    option_type: OptionType
    market_price: Decimal
    price_source: QuotePriceSource
    quote_timestamp: datetime | None = None
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    implied_volatility: Decimal
    moneyness: Decimal
    log_moneyness: Decimal

    @field_validator("strike_price", "moneyness", mode="before")
    @classmethod
    def _validate_positive_fields(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("market_price", "implied_volatility", mode="before")
    @classmethod
    def _validate_non_negative_fields(cls, value: object, info: Any) -> Decimal:
        return validate_non_negative_decimal(value, str(info.field_name))

    @field_validator("log_moneyness", mode="before")
    @classmethod
    def _validate_log_moneyness(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "log_moneyness")

    @field_validator("option_type", mode="before")
    @classmethod
    def _validate_opt(cls, value: object) -> OptionType:
        return _validate_option_type(value)

    @field_validator("price_source", mode="before")
    @classmethod
    def _validate_src(cls, value: object) -> QuotePriceSource:
        return _validate_quote_price_source(value)

    @field_validator("quote_timestamp", mode="before")
    @classmethod
    def _validate_qts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_utc_timestamp(value, "quote_timestamp")

    @model_validator(mode="after")
    def _validate_point_provenance(self) -> VolatilitySmilePoint:
        if self.price_source == QuotePriceSource.EXPLICIT:
            if self.quote_timestamp is not None:
                raise QuoteConsistencyError(
                    "quote_timestamp must be None when price_source is EXPLICIT."
                )
            if self.quality_status != DataQualityStatus.VALID:
                raise QuoteConsistencyError(
                    "EXPLICIT price observations must have quality_status=VALID."
                )
        elif self.quote_timestamp is None:
            raise QuoteConsistencyError(
                f"quote_timestamp is required for MarketQuote-derived source '{self.price_source}'."
            )
        return self


class VolatilitySmile(BaseModel):
    """Immutable single-expiry, single-option-type implied volatility smile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying_asset_id: str
    option_type: OptionType
    currency: str
    spot_price: Decimal
    valuation_timestamp: datetime
    expiration_date: date
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    allow_stale_quotes: bool = False
    points: tuple[VolatilitySmilePoint, ...]

    @field_validator("underlying_asset_id", mode="before")
    @classmethod
    def _validate_underlying_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "underlying_asset_id")

    @field_validator("option_type", mode="before")
    @classmethod
    def _validate_opt(cls, value: object) -> OptionType:
        return _validate_option_type(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("spot_price", "time_to_expiration", mode="before")
    @classmethod
    def _validate_pos(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("valuation_timestamp", mode="before")
    @classmethod
    def _validate_val_ts(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "valuation_timestamp")

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _validate_exp_date(cls, value: object) -> date:
        return validate_strict_date(value, "expiration_date")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _validate_rate(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "risk_free_rate")

    @field_validator("allow_stale_quotes", mode="before")
    @classmethod
    def _validate_allow_stale(cls, value: object) -> bool:
        return _validate_strict_bool(value, "allow_stale_quotes")

    @model_validator(mode="after")
    def _validate_smile_invariants(self) -> VolatilitySmile:
        val_date = self.valuation_timestamp.date()
        if val_date > self.expiration_date:
            raise DomainValidationError(
                f"valuation_timestamp date ({val_date}) cannot be after "
                f"expiration_date ({self.expiration_date})."
            )
        day_start = datetime.combine(self.expiration_date, time.min, tzinfo=UTC)
        day_end = datetime.combine(self.expiration_date, time(23, 59, 59, 999_999), tzinfo=UTC)
        min_us = max(0, _elapsed_microseconds(day_start, self.valuation_timestamp))
        max_us = _elapsed_microseconds(day_end, self.valuation_timestamp)
        with _isolated_28_context():
            t_min = Decimal(min_us) / _MICROSECONDS_PER_ACT365_YEAR
            t_max = Decimal(max_us) / _MICROSECONDS_PER_ACT365_YEAR
            t_slack = _half_ulp_28(self.time_to_expiration)
            t_lo = t_min - t_slack
            t_hi = t_max + t_slack
        if self.time_to_expiration < t_lo or self.time_to_expiration > t_hi:
            raise DomainValidationError(
                f"time_to_expiration ({self.time_to_expiration}) is inconsistent with ACT/365F "
                f"window [{t_min}, {t_max}] for valuation="
                f"{self.valuation_timestamp.isoformat()} and "
                f"expiration_date={self.expiration_date.isoformat()}."
            )

        if not self.points:
            raise DomainValidationError("VolatilitySmile must contain at least one point.")

        prev_strike: Decimal | None = None
        for pt in self.points:
            if pt.option_type != self.option_type:
                raise DomainValidationError(
                    f"VolatilitySmilePoint option_type ({pt.option_type}) does not match "
                    f"VolatilitySmile option_type ({self.option_type})."
                )
            if prev_strike is not None and pt.strike_price <= prev_strike:
                raise DomainValidationError(
                    "VolatilitySmile points must have strictly increasing unique strikes."
                )
            prev_strike = pt.strike_price

            if not self.allow_stale_quotes and pt.quality_status != DataQualityStatus.VALID:
                raise QuoteConsistencyError(
                    f"Quote quality_status '{pt.quality_status}' is disallowed when "
                    "allow_stale_quotes=False."
                )
            if pt.quote_timestamp is not None and pt.quote_timestamp > self.valuation_timestamp:
                raise QuoteConsistencyError(
                    f"Point quote_timestamp ({pt.quote_timestamp.isoformat()}) cannot be after "
                    f"valuation_timestamp ({self.valuation_timestamp.isoformat()})."
                )
            with _isolated_28_context():
                expected_moneyness = self.spot_price / pt.strike_price
                m_gap = (pt.moneyness - expected_moneyness).copy_abs()
                m_bound = _half_ulp_28(pt.moneyness) + _half_ulp_28(expected_moneyness)
            if m_gap > m_bound:
                raise DomainValidationError(
                    f"Point moneyness ({pt.moneyness}) conflicts with spot_price / strike_price "
                    f"({expected_moneyness})."
                )
        return self


class VolatilitySkewResult(BaseModel):
    """Immutable volatility skew and optional butterfly metrics across strikes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying_asset_id: str
    option_type: OptionType
    currency: str
    expiration_date: date
    time_to_expiration: Decimal
    low_strike: Decimal
    high_strike: Decimal
    atm_strike: Decimal | None = None
    low_strike_iv: Decimal
    high_strike_iv: Decimal
    atm_iv: Decimal | None = None
    strike_skew: Decimal
    log_moneyness_slope: Decimal
    butterfly_spread: Decimal | None = None

    @field_validator("underlying_asset_id", mode="before")
    @classmethod
    def _validate_underlying_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "underlying_asset_id")

    @field_validator("option_type", mode="before")
    @classmethod
    def _validate_opt(cls, value: object) -> OptionType:
        return _validate_option_type(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _validate_exp_date(cls, value: object) -> date:
        return validate_strict_date(value, "expiration_date")

    @field_validator("time_to_expiration", "low_strike", "high_strike", mode="before")
    @classmethod
    def _validate_pos(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("atm_strike", mode="before")
    @classmethod
    def _validate_opt_pos(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_positive_decimal(value, "atm_strike")

    @field_validator("low_strike_iv", "high_strike_iv", mode="before")
    @classmethod
    def _validate_non_neg(cls, value: object, info: Any) -> Decimal:
        return validate_non_negative_decimal(value, str(info.field_name))

    @field_validator("atm_iv", mode="before")
    @classmethod
    def _validate_atm_iv(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "atm_iv")

    @field_validator("strike_skew", "log_moneyness_slope", mode="before")
    @classmethod
    def _validate_signed(cls, value: object, info: Any) -> Decimal:
        return coerce_strict_decimal(value, str(info.field_name))

    @field_validator("butterfly_spread", mode="before")
    @classmethod
    def _validate_butterfly(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return coerce_strict_decimal(value, "butterfly_spread")

    @model_validator(mode="after")
    def _validate_skew_invariants(self) -> VolatilitySkewResult:
        if self.low_strike >= self.high_strike:
            raise DomainValidationError(
                f"low_strike ({self.low_strike}) must be strictly less than "
                f"high_strike ({self.high_strike})."
            )
        atm_flags = (
            self.atm_strike is not None,
            self.atm_iv is not None,
            self.butterfly_spread is not None,
        )
        if any(atm_flags) and not all(atm_flags):
            raise DomainValidationError(
                "atm_strike, atm_iv, and butterfly_spread must all be provided or all None."
            )
        with _isolated_28_context():
            expected_skew = self.low_strike_iv - self.high_strike_iv
            skew_gap = (self.strike_skew - expected_skew).copy_abs()
            skew_bound = (
                _half_ulp_28(self.low_strike_iv)
                + _half_ulp_28(self.high_strike_iv)
                + _half_ulp_28(self.strike_skew)
            )
            if skew_gap > skew_bound:
                raise DomainValidationError(
                    f"strike_skew ({self.strike_skew}) conflicts with "
                    f"low_strike_iv - high_strike_iv ({expected_skew})."
                )
            if self.butterfly_spread is not None and self.atm_iv is not None:
                expected_bf = (
                    Decimal("0.5") * (self.low_strike_iv + self.high_strike_iv) - self.atm_iv
                )
                bf_gap = (self.butterfly_spread - expected_bf).copy_abs()
                bf_bound = (
                    _half_ulp_28(self.low_strike_iv)
                    + _half_ulp_28(self.high_strike_iv)
                    + _half_ulp_28(self.atm_iv)
                    + _half_ulp_28(self.butterfly_spread)
                )
                if bf_gap > bf_bound:
                    raise DomainValidationError(
                        f"butterfly_spread ({self.butterfly_spread}) conflicts with "
                        f"0.5*(low_iv + high_iv) - atm_iv ({expected_bf})."
                    )
        return self


class VolatilitySurface(BaseModel):
    """Immutable observed implied volatility surface across expirations and strikes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying_asset_id: str
    option_type: OptionType
    currency: str
    spot_price: Decimal
    valuation_timestamp: datetime
    smiles: tuple[VolatilitySmile, ...]

    @field_validator("underlying_asset_id", mode="before")
    @classmethod
    def _validate_underlying_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "underlying_asset_id")

    @field_validator("option_type", mode="before")
    @classmethod
    def _validate_opt(cls, value: object) -> OptionType:
        return _validate_option_type(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_curr(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("spot_price", mode="before")
    @classmethod
    def _validate_spot(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "spot_price")

    @field_validator("valuation_timestamp", mode="before")
    @classmethod
    def _validate_val_ts(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "valuation_timestamp")

    @model_validator(mode="after")
    def _validate_surface_invariants(self) -> VolatilitySurface:
        if not self.smiles:
            raise DomainValidationError("VolatilitySurface must contain at least one smile slice.")
        prev_exp: date | None = None
        prev_t: Decimal | None = None
        seen_coords: set[tuple[date, Decimal]] = set()
        for smile in self.smiles:
            if smile.underlying_asset_id != self.underlying_asset_id:
                raise DomainValidationError(
                    f"Smile underlying_asset_id ({smile.underlying_asset_id}) does not match "
                    f"surface ({self.underlying_asset_id})."
                )
            if smile.option_type != self.option_type:
                raise DomainValidationError(
                    f"Smile option_type ({smile.option_type}) does not match "
                    f"surface ({self.option_type})."
                )
            if smile.currency != self.currency:
                raise CurrencyMismatchError(
                    f"Smile currency ({smile.currency}) does not match surface ({self.currency})."
                )
            if smile.spot_price != self.spot_price:
                raise DomainValidationError(
                    f"Smile spot_price ({smile.spot_price}) does not match "
                    f"surface ({self.spot_price})."
                )
            if smile.valuation_timestamp != self.valuation_timestamp:
                raise DomainValidationError(
                    f"Smile valuation_timestamp ({smile.valuation_timestamp.isoformat()}) does not "
                    f"match surface ({self.valuation_timestamp.isoformat()})."
                )
            if prev_exp is not None and smile.expiration_date <= prev_exp:
                raise DomainValidationError(
                    "VolatilitySurface smiles must have strictly increasing expiration_date values."
                )
            if prev_t is not None and smile.time_to_expiration <= prev_t:
                raise DomainValidationError(
                    "VolatilitySurface smiles must have strictly increasing "
                    "time_to_expiration values."
                )
            prev_exp = smile.expiration_date
            prev_t = smile.time_to_expiration

            for pt in smile.points:
                coord = (smile.expiration_date, pt.strike_price)
                if coord in seen_coords:
                    raise DomainValidationError(f"Duplicate VolatilitySurface coordinate {coord}.")
                seen_coords.add(coord)
        return self

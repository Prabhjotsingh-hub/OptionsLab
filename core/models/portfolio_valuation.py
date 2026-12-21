"""Immutable Phase 9.4 portfolio valuation and multi-asset scenario domain models."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import (
    DataQualityStatus,
    OptionMarkBasis,
    OptionType,
    PortfolioPositionStatus,
    PortfolioScenarioKind,
    PortfolioValuationMethod,
    PositionDirection,
    QuotePriceSource,
    RateShockUnit,
    RiskEstimationFlag,
    ShockMode,
)
from core.exceptions import (
    PortfolioConsistencyError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
)
from core.models.greeks import (
    _invariant_precision,
    _invariant_validation_context,
)
from core.models.market import MarketQuote
from core.models.market_data import UnderlyingQuote
from core.models.portfolio import (
    MAX_PORTFOLIO_ASSETS,
    MAX_PORTFOLIO_CURRENCIES,
    MAX_PORTFOLIO_POSITIONS,
    FxRateQuote,
    PortfolioCashBalance,
    PortfolioScenarioResult,
    PortfolioValuation,
    _assert_close_decimal,
    _exposure_math_tolerance,
    _normalize_signed_zero,
    _product_math_tolerance,
    _validate_currency,
    _validate_flag_tuple,
    _validate_non_negative_portfolio_decimal,
    _validate_positive_portfolio_decimal,
    _validate_sequence_input,
    _validate_strict_bool,
    _validate_strict_portfolio_decimal,
    _validate_text,
    _validate_ts,
)
from core.models.result import CalculationAssumptions
from core.models.risk import LegMarketContext
from core.models.scenario import CANONICAL_OMITTED_CROSS_TERMS

MAX_PORTFOLIO_SCENARIO_POINTS: int = 1_000
MAX_PORTFOLIO_SCENARIO_REVAL_OPS: int = 50_000


def _validate_quality_enum(value: object, field_name: str = "data_quality") -> DataQualityStatus:
    if isinstance(value, DataQualityStatus):
        return value
    if isinstance(value, str):
        try:
            return DataQualityStatus(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"{field_name} must be a valid DataQualityStatus; received {value!r}."
            ) from exc
    raise PortfolioValidationError(f"{field_name} must be a DataQualityStatus enum member.")


def _validate_shock_mode_enum(value: object, field_name: str) -> ShockMode:
    if isinstance(value, ShockMode):
        return value
    if isinstance(value, str):
        try:
            return ShockMode(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"{field_name} must be a valid ShockMode; received {value!r}."
            ) from exc
    raise PortfolioValidationError(f"{field_name} must be a ShockMode enum member.")


def _validate_rate_unit_enum(value: object, field_name: str) -> RateShockUnit:
    if isinstance(value, RateShockUnit):
        return value
    if isinstance(value, str):
        try:
            return RateShockUnit(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"{field_name} must be a valid RateShockUnit; received {value!r}."
            ) from exc
    raise PortfolioValidationError(f"{field_name} must be a RateShockUnit enum member.")


def _validate_valuation_method_enum(value: object) -> PortfolioValuationMethod:
    if isinstance(value, PortfolioValuationMethod):
        return value
    if isinstance(value, str):
        try:
            return PortfolioValuationMethod(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"valuation_method must be a valid PortfolioValuationMethod; received {value!r}."
            ) from exc
    raise PortfolioValidationError(
        "valuation_method must be a PortfolioValuationMethod enum member."
    )


def _validate_mark_basis_enum(value: object) -> OptionMarkBasis:
    if isinstance(value, OptionMarkBasis):
        return value
    if isinstance(value, str):
        try:
            return OptionMarkBasis(value.strip().upper())
        except ValueError as exc:
            raise PortfolioValidationError(
                f"mark_basis must be a valid OptionMarkBasis; received {value!r}."
            ) from exc
    raise PortfolioValidationError("mark_basis must be an OptionMarkBasis enum member.")


class PortfolioAssetMarketInput(BaseModel):
    """Validated per-underlying spot market input (explicit Decimal or UnderlyingQuote)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset_id: str
    spot_price: Decimal | None = None
    underlying_quote: UnderlyingQuote | None = None
    data_quality: DataQualityStatus = DataQualityStatus.VALID
    as_of: datetime | None = None
    source: str | None = None

    @field_validator("asset_id", mode="before")
    @classmethod
    def _val_asset_id(cls, value: object) -> str:
        return _validate_text(value, "asset_id")

    @field_validator("spot_price", mode="before")
    @classmethod
    def _val_spot(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _validate_positive_portfolio_decimal(value, "spot_price")

    @field_validator("data_quality", mode="before")
    @classmethod
    def _val_quality(cls, value: object) -> DataQualityStatus:
        return _validate_quality_enum(value, "data_quality")

    @field_validator("as_of", mode="before")
    @classmethod
    def _val_as_of(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _validate_ts(value, "as_of")

    @field_validator("source", mode="before")
    @classmethod
    def _val_source(cls, value: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "source")

    @model_validator(mode="after")
    def _validate_exactly_one_spot_source(self) -> PortfolioAssetMarketInput:
        if self.spot_price is not None and self.underlying_quote is not None:
            raise PortfolioConsistencyError(
                f"Asset '{self.asset_id}' cannot provide both spot_price and underlying_quote."
            )
        if self.spot_price is None and self.underlying_quote is None:
            raise PortfolioValidationError(
                f"Asset '{self.asset_id}' requires either spot_price or underlying_quote."
            )
        if self.underlying_quote is not None:
            if self.underlying_quote.asset.asset_id != self.asset_id:
                raise PortfolioConsistencyError(
                    f"underlying_quote.asset.asset_id '{self.underlying_quote.asset.asset_id}' "
                    f"does not match asset_id '{self.asset_id}'."
                )
            if (
                self.data_quality != DataQualityStatus.VALID
                and self.data_quality != self.underlying_quote.quote.quality_status
            ):
                raise PortfolioConsistencyError(
                    f"Asset '{self.asset_id}' data_quality '{self.data_quality.value}' "
                    f"conflicts with underlying_quote quality "
                    f"'{self.underlying_quote.quote.quality_status.value}'."
                )
        return self


class PortfolioMarketSnapshot(BaseModel):
    """Explicit multi-asset market snapshot for portfolio valuation and deterministic scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valuation_timestamp: datetime
    asset_inputs: tuple[PortfolioAssetMarketInput, ...] = ()
    leg_contexts: tuple[LegMarketContext, ...] = ()
    fx_quotes: tuple[FxRateQuote, ...] = ()
    option_market_quotes: tuple[MarketQuote, ...] = ()
    settlement_spot_prices: tuple[PortfolioAssetMarketInput, ...] = ()
    use_observed_option_quotes: bool = False
    quote_price_source: QuotePriceSource = QuotePriceSource.MID
    allow_stale_inputs: bool = False
    max_quote_age_seconds: Decimal | None = None

    @field_validator("valuation_timestamp", mode="before")
    @classmethod
    def _val_ts(cls, value: object) -> datetime:
        return _validate_ts(value, "valuation_timestamp")

    @field_validator(
        "asset_inputs",
        "leg_contexts",
        "fx_quotes",
        "option_market_quotes",
        "settlement_spot_prices",
        mode="before",
    )
    @classmethod
    def _val_seqs(cls, value: object, info: object) -> tuple[object, ...]:
        field_name = getattr(info, "field_name", "items")
        items = _validate_sequence_input(value, field_name)
        if (
            field_name in ("asset_inputs", "settlement_spot_prices")
            and len(items) > MAX_PORTFOLIO_ASSETS
        ):
            raise PortfolioResourceLimitError(
                f"{field_name} length ({len(items)}) exceeds maximum ({MAX_PORTFOLIO_ASSETS})."
            )
        if (
            field_name in ("leg_contexts", "option_market_quotes")
            and len(items) > MAX_PORTFOLIO_POSITIONS
        ):
            raise PortfolioResourceLimitError(
                f"{field_name} length ({len(items)}) exceeds maximum ({MAX_PORTFOLIO_POSITIONS})."
            )
        if field_name == "fx_quotes" and len(items) > MAX_PORTFOLIO_CURRENCIES:
            raise PortfolioResourceLimitError(
                f"fx_quotes length ({len(items)}) exceeds maximum ({MAX_PORTFOLIO_CURRENCIES})."
            )
        return items

    @field_validator("use_observed_option_quotes", "allow_stale_inputs", mode="before")
    @classmethod
    def _val_bools(cls, value: object, info: object) -> bool:
        return _validate_strict_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("quote_price_source", mode="before")
    @classmethod
    def _val_price_source(cls, value: object) -> QuotePriceSource:
        if isinstance(value, QuotePriceSource):
            return value
        if isinstance(value, str):
            try:
                return QuotePriceSource(value.strip().upper())
            except ValueError as exc:
                raise PortfolioValidationError(
                    f"quote_price_source must be a valid QuotePriceSource; received {value!r}."
                ) from exc
        raise PortfolioValidationError("quote_price_source must be a QuotePriceSource enum member.")

    @field_validator("max_quote_age_seconds", mode="before")
    @classmethod
    def _val_max_age(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _validate_non_negative_portfolio_decimal(value, "max_quote_age_seconds")

    @model_validator(mode="after")
    def _validate_snapshot_uniqueness(self) -> PortfolioMarketSnapshot:
        if self.quote_price_source == QuotePriceSource.EXPLICIT:
            raise PortfolioConsistencyError(
                "quote_price_source='EXPLICIT' is disallowed when resolving MarketQuote values."
            )
        seen_assets: set[str] = set()
        for item in self.asset_inputs:
            if item.asset_id in seen_assets:
                raise PortfolioConsistencyError(
                    f"Duplicate asset_id '{item.asset_id}' in PortfolioMarketSnapshot.asset_inputs."
                )
            seen_assets.add(item.asset_id)

        seen_contracts: set[str] = set()
        for ctx in self.leg_contexts:
            if ctx.contract_id in seen_contracts:
                raise PortfolioConsistencyError(
                    f"Duplicate contract_id '{ctx.contract_id}' in "
                    "PortfolioMarketSnapshot.leg_contexts."
                )
            seen_contracts.add(ctx.contract_id)

        seen_opt_quotes: set[str] = set()
        for mq in self.option_market_quotes:
            if mq.instrument_id in seen_opt_quotes:
                raise PortfolioConsistencyError(
                    f"Duplicate instrument_id '{mq.instrument_id}' in option_market_quotes."
                )
            seen_opt_quotes.add(mq.instrument_id)

        seen_fx_pairs: set[str] = set()
        for fx in self.fx_quotes:
            if fx.pair_code in seen_fx_pairs:
                raise PortfolioConsistencyError(
                    f"Duplicate FX pair '{fx.pair_code}' in PortfolioMarketSnapshot.fx_quotes."
                )
            seen_fx_pairs.add(fx.pair_code)

        seen_settle: set[str] = set()
        for item in self.settlement_spot_prices:
            if item.asset_id in seen_settle:
                raise PortfolioConsistencyError(
                    f"Duplicate asset_id '{item.asset_id}' in settlement_spot_prices."
                )
            seen_settle.add(item.asset_id)
        return self


class PositionValuationDetail(BaseModel):
    """Per-position valuation distinguishing theoretical, market-quote, expiry, and cash flows."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_position_id: str
    option_position_id: str
    parent_strategy_id: str | None = None
    contract_id: str
    underlying_asset_id: str
    currency: str
    option_type: OptionType
    direction: PositionDirection
    quantity: Decimal
    multiplier: Decimal
    mark_basis: OptionMarkBasis
    is_at_expiration: bool
    unit_theoretical_value: Decimal
    unit_expiry_intrinsic_value: Decimal
    unit_current_mark: Decimal
    signed_theoretical_value_local: Decimal
    signed_current_market_value_local: Decimal
    signed_expiry_payoff_local: Decimal
    gross_signed_premium_cash_flow_local: Decimal
    transaction_cost_local: Decimal
    net_initial_cash_flow_local: Decimal
    unrealized_pnl_local: Decimal
    fx_rate_to_base: Decimal
    current_market_value_base: Decimal
    unrealized_pnl_base: Decimal
    delta_local: Decimal
    gamma_local: Decimal
    theta_local: Decimal
    vega_local: Decimal
    rho_local: Decimal
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())

    @field_validator(
        "portfolio_position_id",
        "option_position_id",
        "contract_id",
        "underlying_asset_id",
        mode="before",
    )
    @classmethod
    def _val_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("parent_strategy_id", mode="before")
    @classmethod
    def _val_parent_id(cls, value: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "parent_strategy_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("mark_basis", mode="before")
    @classmethod
    def _val_mark(cls, value: object) -> OptionMarkBasis:
        return _validate_mark_basis_enum(value)

    @field_validator("is_at_expiration", mode="before")
    @classmethod
    def _val_expiry_flag(cls, value: object) -> bool:
        return _validate_strict_bool(value, "is_at_expiration")

    @field_validator("quantity", "multiplier", "fx_rate_to_base", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, getattr(info, "field_name", "value"))

    @field_validator(
        "unit_theoretical_value",
        "unit_expiry_intrinsic_value",
        "unit_current_mark",
        "transaction_cost_local",
        mode="before",
    )
    @classmethod
    def _val_non_neg(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_non_negative_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator(
        "signed_theoretical_value_local",
        "signed_current_market_value_local",
        "signed_expiry_payoff_local",
        "gross_signed_premium_cash_flow_local",
        "net_initial_cash_flow_local",
        "unrealized_pnl_local",
        "current_market_value_base",
        "unrealized_pnl_base",
        "delta_local",
        "gamma_local",
        "theta_local",
        "vega_local",
        "rho_local",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _val_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)

    @model_validator(mode="after")
    def _validate_position_identities(self) -> PositionValuationDetail:
        prec = _invariant_precision(
            self.gross_signed_premium_cash_flow_local,
            self.transaction_cost_local,
            self.net_initial_cash_flow_local,
            self.signed_current_market_value_local,
            self.unrealized_pnl_local,
            self.fx_rate_to_base,
            self.current_market_value_base,
            self.unrealized_pnl_base,
        )
        with _invariant_validation_context(prec):
            exp_cf0 = self.gross_signed_premium_cash_flow_local - self.transaction_cost_local
            exp_unr_local = (
                self.signed_current_market_value_local + self.net_initial_cash_flow_local
            )
            exp_mv_base = self.signed_current_market_value_local * self.fx_rate_to_base
            exp_unr_base = self.unrealized_pnl_local * self.fx_rate_to_base

        _assert_close_decimal(
            self.net_initial_cash_flow_local,
            exp_cf0,
            _exposure_math_tolerance(
                self.gross_signed_premium_cash_flow_local,
                self.transaction_cost_local,
                reported_output=self.net_initial_cash_flow_local,
            ),
            "PositionValuationDetail.net_initial_cash_flow_local",
        )
        _assert_close_decimal(
            self.unrealized_pnl_local,
            exp_unr_local,
            _exposure_math_tolerance(
                self.signed_current_market_value_local,
                self.net_initial_cash_flow_local,
                reported_output=self.unrealized_pnl_local,
            ),
            "PositionValuationDetail.unrealized_pnl_local",
        )
        _assert_close_decimal(
            self.current_market_value_base,
            exp_mv_base,
            _exposure_math_tolerance(
                self.signed_current_market_value_local,
                self.fx_rate_to_base,
                reported_output=self.current_market_value_base,
            ),
            "PositionValuationDetail.current_market_value_base",
        )
        _assert_close_decimal(
            self.unrealized_pnl_base,
            exp_unr_base,
            _exposure_math_tolerance(
                self.unrealized_pnl_local,
                self.fx_rate_to_base,
                reported_output=self.unrealized_pnl_base,
            ),
            "PositionValuationDetail.unrealized_pnl_base",
        )
        return self


class StrategyValuationDetail(BaseModel):
    """Per-strategy valuation summary aggregating constituent member_positions exactly once."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_strategy_id: str
    strategy_id: str
    underlying_asset_id: str
    currency: str
    leg_details: tuple[PositionValuationDetail, ...]
    signed_theoretical_value_local: Decimal
    signed_current_market_value_local: Decimal
    signed_expiry_payoff_local: Decimal
    net_initial_cash_flow_local: Decimal
    unrealized_pnl_local: Decimal
    fx_rate_to_base: Decimal
    current_market_value_base: Decimal
    unrealized_pnl_base: Decimal
    net_delta_local: Decimal
    net_gamma_local: Decimal
    net_theta_local: Decimal
    net_vega_local: Decimal
    net_rho_local: Decimal
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())

    @field_validator("portfolio_strategy_id", "strategy_id", "underlying_asset_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("leg_details", mode="before")
    @classmethod
    def _val_legs(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence_input(value, "leg_details")
        if not items:
            raise PortfolioConsistencyError("StrategyValuationDetail requires >= 1 leg detail.")
        return items

    @field_validator("fx_rate_to_base", mode="before")
    @classmethod
    def _val_fx(cls, value: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, "fx_rate_to_base")

    @field_validator(
        "signed_theoretical_value_local",
        "signed_current_market_value_local",
        "signed_expiry_payoff_local",
        "net_initial_cash_flow_local",
        "unrealized_pnl_local",
        "current_market_value_base",
        "unrealized_pnl_base",
        "net_delta_local",
        "net_gamma_local",
        "net_theta_local",
        "net_vega_local",
        "net_rho_local",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _val_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)

    @model_validator(mode="after")
    def _validate_strategy_sum_parity(self) -> StrategyValuationDetail:
        prec = _invariant_precision(
            self.signed_current_market_value_local,
            self.net_initial_cash_flow_local,
            self.unrealized_pnl_local,
            *(leg.signed_current_market_value_local for leg in self.leg_details),
            *(leg.signed_theoretical_value_local for leg in self.leg_details),
        )
        with _invariant_validation_context(prec):
            sum_mv = sum(
                (leg.signed_current_market_value_local for leg in self.leg_details), Decimal("0")
            )
            sum_th = sum(
                (leg.signed_theoretical_value_local for leg in self.leg_details), Decimal("0")
            )
            sum_cf = sum(
                (leg.net_initial_cash_flow_local for leg in self.leg_details), Decimal("0")
            )
        _assert_close_decimal(
            self.signed_current_market_value_local,
            sum_mv,
            _exposure_math_tolerance(
                *(leg.signed_current_market_value_local for leg in self.leg_details),
                reported_output=self.signed_current_market_value_local,
            ),
            "StrategyValuationDetail.signed_current_market_value_local",
        )
        _assert_close_decimal(
            self.signed_theoretical_value_local,
            sum_th,
            _exposure_math_tolerance(
                *(leg.signed_theoretical_value_local for leg in self.leg_details),
                reported_output=self.signed_theoretical_value_local,
            ),
            "StrategyValuationDetail.signed_theoretical_value_local",
        )
        _assert_close_decimal(
            self.net_initial_cash_flow_local,
            sum_cf,
            _exposure_math_tolerance(
                *(leg.net_initial_cash_flow_local for leg in self.leg_details),
                reported_output=self.net_initial_cash_flow_local,
            ),
            "StrategyValuationDetail.net_initial_cash_flow_local",
        )
        for idx, leg in enumerate(self.leg_details):
            if leg.parent_strategy_id != self.portfolio_strategy_id:
                raise PortfolioConsistencyError(
                    f"leg_details[{idx}] parent_strategy_id '{leg.parent_strategy_id}' "
                    f"conflicts with '{self.portfolio_strategy_id}'."
                )
            if leg.underlying_asset_id != self.underlying_asset_id or leg.currency != self.currency:
                raise PortfolioConsistencyError(
                    f"leg_details[{idx}] asset/currency conflicts with strategy."
                )
        return self


class InactiveHoldingRecord(BaseModel):
    """Explicit lifecycle audit record for closed, expired, exercised, or assigned holdings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_position_id: str
    option_position_id: str
    parent_strategy_id: str | None = None
    contract_id: str
    underlying_asset_id: str
    currency: str
    lifecycle_status: PortfolioPositionStatus
    included_in_active_mtm: bool = False
    opened_at: datetime
    closed_at: datetime | None = None
    gross_signed_premium_cash_flow_local: Decimal
    transaction_cost_local: Decimal
    net_initial_cash_flow_local: Decimal
    settlement_spot_price: Decimal | None = None
    realized_settlement_payoff_local: Decimal | None = None
    realized_total_pnl_local: Decimal | None = None

    @field_validator(
        "portfolio_position_id",
        "option_position_id",
        "contract_id",
        "underlying_asset_id",
        mode="before",
    )
    @classmethod
    def _val_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("parent_strategy_id", mode="before")
    @classmethod
    def _val_parent(cls, value: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "parent_strategy_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("included_in_active_mtm", mode="before")
    @classmethod
    def _val_inc(cls, value: object) -> bool:
        val = _validate_strict_bool(value, "included_in_active_mtm")
        if val:
            raise PortfolioConsistencyError(
                "InactiveHoldingRecord cannot set included_in_active_mtm=True."
            )
        return val

    @field_validator("opened_at", mode="before")
    @classmethod
    def _val_opened(cls, value: object) -> datetime:
        return _validate_ts(value, "opened_at")

    @field_validator("closed_at", mode="before")
    @classmethod
    def _val_closed(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _validate_ts(value, "closed_at")

    @field_validator("transaction_cost_local", mode="before")
    @classmethod
    def _val_cost(cls, value: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_non_negative_portfolio_decimal(value, "transaction_cost_local")
        )

    @field_validator(
        "gross_signed_premium_cash_flow_local",
        "net_initial_cash_flow_local",
        mode="before",
    )
    @classmethod
    def _val_signed_cf(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("settlement_spot_price", mode="before")
    @classmethod
    def _val_settle_spot(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return _validate_positive_portfolio_decimal(value, "settlement_spot_price")

    @field_validator("realized_settlement_payoff_local", "realized_total_pnl_local", mode="before")
    @classmethod
    def _val_realized(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )


class PortfolioValuationResult(BaseModel):
    """Complete Phase 9.4 portfolio valuation bundling summary, positions, strategies, and cash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valuation: PortfolioValuation
    option_mark_basis: OptionMarkBasis
    position_valuations: tuple[PositionValuationDetail, ...] = ()
    strategy_valuations: tuple[StrategyValuationDetail, ...] = ()
    inactive_holdings: tuple[InactiveHoldingRecord, ...] = ()
    cash_balances: tuple[PortfolioCashBalance, ...] = ()

    @field_validator("option_mark_basis", mode="before")
    @classmethod
    def _val_basis(cls, value: object) -> OptionMarkBasis:
        return _validate_mark_basis_enum(value)

    @model_validator(mode="after")
    def _validate_detail_parity(self) -> PortfolioValuationResult:
        seen_pos_ids: set[str] = set()
        for pos in self.position_valuations:
            if pos.parent_strategy_id is not None:
                raise PortfolioConsistencyError(
                    "position_valuations must hold standalone positions only; "
                    f"received parent_strategy_id='{pos.parent_strategy_id}'."
                )
            if pos.portfolio_position_id in seen_pos_ids:
                raise PortfolioConsistencyError(
                    f"Duplicate portfolio_position_id '{pos.portfolio_position_id}'."
                )
            seen_pos_ids.add(pos.portfolio_position_id)

        strat_leg_count = 0
        for strat in self.strategy_valuations:
            for leg in strat.leg_details:
                strat_leg_count += 1
                if leg.portfolio_position_id in seen_pos_ids:
                    raise PortfolioConsistencyError(
                        f"Double-counted portfolio_position_id '{leg.portfolio_position_id}' "
                        "across standalone and strategy details."
                    )
                seen_pos_ids.add(leg.portfolio_position_id)

        total_active = len(self.position_valuations) + strat_leg_count
        if total_active != self.valuation.active_position_count:
            raise PortfolioConsistencyError(
                f"Detail active count ({total_active}) mismatches valuation.active_position_count "
                f"({self.valuation.active_position_count})."
            )
        if len(self.inactive_holdings) != self.valuation.inactive_position_count:
            raise PortfolioConsistencyError(
                f"inactive_holdings count ({len(self.inactive_holdings)}) mismatches "
                f"valuation.inactive_position_count ({self.valuation.inactive_position_count})."
            )
        return self


class AssetScenarioShock(BaseModel):
    """Per-asset deterministic spot and parallel implied-volatility shock specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset_id: str
    spot_shock_value: Decimal = Decimal("0")
    spot_shock_mode: ShockMode = ShockMode.RELATIVE
    vol_shock_value: Decimal = Decimal("0")
    vol_shock_mode: ShockMode = ShockMode.ABSOLUTE

    @field_validator("asset_id", mode="before")
    @classmethod
    def _val_asset(cls, value: object) -> str:
        return _validate_text(value, "asset_id")

    @field_validator("spot_shock_value", "vol_shock_value", mode="before")
    @classmethod
    def _val_vals(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "shock_value"))
        )

    @field_validator("spot_shock_mode", "vol_shock_mode", mode="before")
    @classmethod
    def _val_modes(cls, value: object, info: object) -> ShockMode:
        return _validate_shock_mode_enum(value, getattr(info, "field_name", "shock_mode"))

    @model_validator(mode="after")
    def _val_bounds(self) -> AssetScenarioShock:
        if self.spot_shock_mode == ShockMode.RELATIVE and self.spot_shock_value <= Decimal("-1"):
            raise PortfolioValidationError(
                f"Asset '{self.asset_id}' relative spot_shock_value must be > -1; "
                f"received {self.spot_shock_value}."
            )
        if self.vol_shock_mode == ShockMode.RELATIVE and self.vol_shock_value < Decimal("-1"):
            raise PortfolioValidationError(
                f"Asset '{self.asset_id}' relative vol_shock_value must be >= -1; "
                f"received {self.vol_shock_value}."
            )
        return self


class CurrencyRateScenarioShock(BaseModel):
    """Per-currency deterministic risk-free interest-rate shift specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    rate_shock_value: Decimal = Decimal("0")
    rate_shock_unit: RateShockUnit = RateShockUnit.BASIS_POINTS

    @field_validator("currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("rate_shock_value", mode="before")
    @classmethod
    def _val_rate(cls, value: object) -> Decimal:
        return _normalize_signed_zero(_validate_strict_portfolio_decimal(value, "rate_shock_value"))

    @field_validator("rate_shock_unit", mode="before")
    @classmethod
    def _val_unit(cls, value: object) -> RateShockUnit:
        return _validate_rate_unit_enum(value, "rate_shock_unit")


class FxScenarioShock(BaseModel):
    """Per-non-base-currency FX shock (`quote_currency == portfolio.base_currency` rate move)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    fx_shock_value: Decimal = Decimal("0")
    fx_shock_mode: ShockMode = ShockMode.RELATIVE

    @field_validator("currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("fx_shock_value", mode="before")
    @classmethod
    def _val_val(cls, value: object) -> Decimal:
        return _normalize_signed_zero(_validate_strict_portfolio_decimal(value, "fx_shock_value"))

    @field_validator("fx_shock_mode", mode="before")
    @classmethod
    def _val_mode(cls, value: object) -> ShockMode:
        return _validate_shock_mode_enum(value, "fx_shock_mode")

    @model_validator(mode="after")
    def _val_fx_bounds(self) -> FxScenarioShock:
        if self.fx_shock_mode == ShockMode.RELATIVE and self.fx_shock_value <= Decimal("-1"):
            raise PortfolioValidationError(
                f"Currency '{self.currency}' relative fx_shock_value must be > -1; "
                f"received {self.fx_shock_value}."
            )
        return self


class PortfolioScenarioSpec(BaseModel):
    """Multi-asset, multi-currency deterministic scenario specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    scenario_kind: PortfolioScenarioKind = PortfolioScenarioKind.DETERMINISTIC_SHOCK
    has_statistical_probability: bool = False
    valuation_method: PortfolioValuationMethod = PortfolioValuationMethod.FULL_REVALUATION
    horizon_calendar_days: Decimal = Decimal("0")
    asset_shocks: tuple[AssetScenarioShock, ...] = ()
    rate_shocks: tuple[CurrencyRateScenarioShock, ...] = ()
    fx_shocks: tuple[FxScenarioShock, ...] = ()
    liquidity_slippage_penalty_base: Decimal = Decimal("0.00")

    @field_validator("scenario_id", mode="before")
    @classmethod
    def _val_sid(cls, value: object) -> str:
        return _validate_text(value, "scenario_id")

    @field_validator("scenario_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> PortfolioScenarioKind:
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
    def _val_prob(cls, value: object) -> bool:
        return _validate_strict_bool(value, "has_statistical_probability")

    @field_validator("valuation_method", mode="before")
    @classmethod
    def _val_method(cls, value: object) -> PortfolioValuationMethod:
        return _validate_valuation_method_enum(value)

    @field_validator("horizon_calendar_days", "liquidity_slippage_penalty_base", mode="before")
    @classmethod
    def _val_non_neg(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_non_negative_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @field_validator("asset_shocks", "rate_shocks", "fx_shocks", mode="before")
    @classmethod
    def _val_shock_seqs(cls, value: object, info: object) -> tuple[object, ...]:
        field_name = getattr(info, "field_name", "shocks")
        items = _validate_sequence_input(value, field_name)
        limit = MAX_PORTFOLIO_ASSETS if field_name == "asset_shocks" else MAX_PORTFOLIO_CURRENCIES
        if len(items) > limit:
            raise PortfolioResourceLimitError(
                f"{field_name} length ({len(items)}) exceeds maximum ({limit})."
            )
        return items

    @model_validator(mode="after")
    def _val_spec_uniqueness(self) -> PortfolioScenarioSpec:
        if (
            self.scenario_kind
            in (
                PortfolioScenarioKind.DETERMINISTIC_SHOCK,
                PortfolioScenarioKind.HYPOTHETICAL_STRESS,
            )
            and self.has_statistical_probability
        ):
            raise PortfolioConsistencyError(
                f"scenario_kind='{self.scenario_kind.value}' cannot set "
                "has_statistical_probability=True."
            )
        seen_assets: set[str] = set()
        for ashock in self.asset_shocks:
            if ashock.asset_id in seen_assets:
                raise PortfolioConsistencyError(
                    f"Duplicate asset_id '{ashock.asset_id}' in asset_shocks."
                )
            seen_assets.add(ashock.asset_id)

        seen_rates: set[str] = set()
        for rshock in self.rate_shocks:
            if rshock.currency in seen_rates:
                raise PortfolioConsistencyError(
                    f"Duplicate currency '{rshock.currency}' in rate_shocks."
                )
            seen_rates.add(rshock.currency)

        seen_fx: set[str] = set()
        for fshock in self.fx_shocks:
            if fshock.currency in seen_fx:
                raise PortfolioConsistencyError(
                    f"Duplicate currency '{fshock.currency}' in fx_shocks."
                )
            seen_fx.add(fshock.currency)
        return self


class PortfolioScenarioPositionOutcome(BaseModel):
    """Per-position deterministic scenario valuation outcome in local and base currency."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_position_id: str
    option_position_id: str
    parent_strategy_id: str | None = None
    contract_id: str
    underlying_asset_id: str
    currency: str
    valuation_method: PortfolioValuationMethod
    settled_at_expiry: bool
    baseline_value_local: Decimal
    shocked_value_local: Decimal
    local_pnl: Decimal
    fx_rate_baseline: Decimal
    fx_rate_shocked: Decimal
    baseline_value_base: Decimal
    shocked_value_base: Decimal
    total_pnl_base: Decimal

    @field_validator(
        "portfolio_position_id",
        "option_position_id",
        "contract_id",
        "underlying_asset_id",
        mode="before",
    )
    @classmethod
    def _val_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("parent_strategy_id", mode="before")
    @classmethod
    def _val_parent(cls, value: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "parent_strategy_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("valuation_method", mode="before")
    @classmethod
    def _val_method(cls, value: object) -> PortfolioValuationMethod:
        return _validate_valuation_method_enum(value)

    @field_validator("settled_at_expiry", mode="before")
    @classmethod
    def _val_settled(cls, value: object) -> bool:
        return _validate_strict_bool(value, "settled_at_expiry")

    @field_validator("fx_rate_baseline", "fx_rate_shocked", mode="before")
    @classmethod
    def _val_fxs(cls, value: object, info: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, getattr(info, "field_name", "fx"))

    @field_validator(
        "baseline_value_local",
        "shocked_value_local",
        "local_pnl",
        "baseline_value_base",
        "shocked_value_base",
        "total_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_pnls(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )


class PortfolioScenarioStrategyOutcome(BaseModel):
    """Per-strategy deterministic scenario P&L aggregating strategy legs without double counting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_strategy_id: str
    strategy_id: str
    underlying_asset_id: str
    currency: str
    valuation_method: PortfolioValuationMethod
    leg_outcomes: tuple[PortfolioScenarioPositionOutcome, ...]
    baseline_value_local: Decimal
    shocked_value_local: Decimal
    local_pnl: Decimal
    fx_rate_baseline: Decimal
    fx_rate_shocked: Decimal
    baseline_value_base: Decimal
    shocked_value_base: Decimal
    total_pnl_base: Decimal

    @field_validator("portfolio_strategy_id", "strategy_id", "underlying_asset_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("valuation_method", mode="before")
    @classmethod
    def _val_method(cls, value: object) -> PortfolioValuationMethod:
        return _validate_valuation_method_enum(value)

    @field_validator("leg_outcomes", mode="before")
    @classmethod
    def _val_legs(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence_input(value, "leg_outcomes")
        if not items:
            raise PortfolioConsistencyError("Strategy scenario outcome requires >= 1 leg outcome.")
        return items

    @field_validator("fx_rate_baseline", "fx_rate_shocked", mode="before")
    @classmethod
    def _val_fxs(cls, value: object, info: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, getattr(info, "field_name", "fx"))

    @field_validator(
        "baseline_value_local",
        "shocked_value_local",
        "local_pnl",
        "baseline_value_base",
        "shocked_value_base",
        "total_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_pnls(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )


class PortfolioScenarioAssetOutcome(BaseModel):
    """Per-asset deterministic scenario breakdown in local and base currency."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset_id: str
    symbol: str
    local_currency: str
    valuation_method: PortfolioValuationMethod
    baseline_spot: Decimal
    shocked_spot: Decimal
    fx_rate_baseline: Decimal
    fx_rate_shocked: Decimal
    baseline_value_local: Decimal
    shocked_value_local: Decimal
    local_pnl: Decimal
    baseline_value_base: Decimal
    shocked_value_base: Decimal
    total_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal

    @field_validator("asset_id", "symbol", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: object) -> str:
        return _validate_text(value, getattr(info, "field_name", "identifier"))

    @field_validator("local_currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "local_currency")

    @field_validator("valuation_method", mode="before")
    @classmethod
    def _val_method(cls, value: object) -> PortfolioValuationMethod:
        return _validate_valuation_method_enum(value)

    @field_validator(
        "baseline_spot", "shocked_spot", "fx_rate_baseline", "fx_rate_shocked", mode="before"
    )
    @classmethod
    def _val_pos(cls, value: object, info: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, getattr(info, "field_name", "value"))

    @field_validator(
        "baseline_value_local",
        "shocked_value_local",
        "local_pnl",
        "baseline_value_base",
        "shocked_value_base",
        "total_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @model_validator(mode="after")
    def _val_asset_decomp(self) -> PortfolioScenarioAssetOutcome:
        prec = _invariant_precision(
            self.local_mtm_pnl_in_base,
            self.fx_translation_pnl_base,
            self.fx_mtm_cross_pnl_base,
            self.total_pnl_base,
        )
        with _invariant_validation_context(prec):
            decomp = (
                self.local_mtm_pnl_in_base
                + self.fx_translation_pnl_base
                + self.fx_mtm_cross_pnl_base
            )
        _assert_close_decimal(
            self.total_pnl_base,
            decomp,
            _exposure_math_tolerance(
                self.local_mtm_pnl_in_base,
                self.fx_translation_pnl_base,
                self.fx_mtm_cross_pnl_base,
                reported_output=self.total_pnl_base,
            ),
            "PortfolioScenarioAssetOutcome local+FX+cross decomposition",
        )
        return self


class PortfolioScenarioCurrencyOutcome(BaseModel):
    """Per-currency deterministic scenario outcome proving exact local+FX+cross identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    fx_rate_baseline: Decimal
    fx_rate_shocked: Decimal
    option_baseline_local: Decimal
    option_shocked_local: Decimal
    cash_balance_local: Decimal
    total_baseline_local: Decimal
    total_shocked_local: Decimal
    local_pnl: Decimal
    total_baseline_base: Decimal
    total_shocked_base: Decimal
    total_pnl_base: Decimal
    local_mtm_pnl_in_base: Decimal
    fx_translation_pnl_base: Decimal
    fx_mtm_cross_pnl_base: Decimal

    @field_validator("currency", mode="before")
    @classmethod
    def _val_curr(cls, value: object) -> str:
        return _validate_currency(value, "currency")

    @field_validator("fx_rate_baseline", "fx_rate_shocked", mode="before")
    @classmethod
    def _val_fxs(cls, value: object, info: object) -> Decimal:
        return _validate_positive_portfolio_decimal(value, getattr(info, "field_name", "fx"))

    @field_validator(
        "option_baseline_local",
        "option_shocked_local",
        "cash_balance_local",
        "total_baseline_local",
        "total_shocked_local",
        "local_pnl",
        "total_baseline_base",
        "total_shocked_base",
        "total_pnl_base",
        "local_mtm_pnl_in_base",
        "fx_translation_pnl_base",
        "fx_mtm_cross_pnl_base",
        mode="before",
    )
    @classmethod
    def _val_signed(cls, value: object, info: object) -> Decimal:
        return _normalize_signed_zero(
            _validate_strict_portfolio_decimal(value, getattr(info, "field_name", "value"))
        )

    @model_validator(mode="after")
    def _val_currency_decomp(self) -> PortfolioScenarioCurrencyOutcome:
        prec = _invariant_precision(
            self.fx_rate_baseline,
            self.fx_rate_shocked,
            self.total_baseline_local,
            self.total_shocked_local,
            self.local_pnl,
            self.local_mtm_pnl_in_base,
            self.fx_translation_pnl_base,
            self.fx_mtm_cross_pnl_base,
            self.total_pnl_base,
        )
        with _invariant_validation_context(prec):
            dfx = self.fx_rate_shocked - self.fx_rate_baseline
            exp_loc = self.local_mtm_pnl_in_base
            exp_tot_decomp = (
                self.local_mtm_pnl_in_base
                + self.fx_translation_pnl_base
                + self.fx_mtm_cross_pnl_base
            )
            exp_tot_eq = self.total_shocked_base - self.total_baseline_base
            exp_fx_eq_loc = self.fx_rate_baseline * self.local_pnl
            exp_fx_trans = dfx * self.total_baseline_local
            exp_cross = dfx * self.local_pnl

        _assert_close_decimal(
            exp_loc,
            exp_fx_eq_loc,
            _product_math_tolerance(
                self.fx_rate_baseline, self.local_pnl, reported_output=self.local_mtm_pnl_in_base
            ),
            "PortfolioScenarioCurrencyOutcome.local_mtm_pnl_in_base",
        )
        _assert_close_decimal(
            self.fx_translation_pnl_base,
            exp_fx_trans,
            _product_math_tolerance(
                dfx,
                self.total_baseline_local,
                self.fx_rate_shocked,
                self.fx_rate_baseline,
                reported_output=self.fx_translation_pnl_base,
            ),
            "PortfolioScenarioCurrencyOutcome.fx_translation_pnl_base",
        )
        _assert_close_decimal(
            self.fx_mtm_cross_pnl_base,
            exp_cross,
            _product_math_tolerance(
                dfx,
                self.local_pnl,
                self.fx_rate_shocked,
                self.fx_rate_baseline,
                reported_output=self.fx_mtm_cross_pnl_base,
            ),
            "PortfolioScenarioCurrencyOutcome.fx_mtm_cross_pnl_base",
        )
        _assert_close_decimal(
            self.total_pnl_base,
            exp_tot_decomp,
            _exposure_math_tolerance(
                self.local_mtm_pnl_in_base,
                self.fx_translation_pnl_base,
                self.fx_mtm_cross_pnl_base,
                reported_output=self.total_pnl_base,
            ),
            "PortfolioScenarioCurrencyOutcome local+FX+cross decomposition",
        )
        _assert_close_decimal(
            self.total_pnl_base,
            exp_tot_eq,
            _exposure_math_tolerance(
                self.total_shocked_base,
                self.total_baseline_base,
                reported_output=self.total_pnl_base,
            ),
            "PortfolioScenarioCurrencyOutcome.total_pnl_base vs equity change",
        )
        return self


class PortfolioScenarioEvaluation(BaseModel):
    """Complete deterministic portfolio scenario result bundling Phase 9.2 summary & hierarchy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_result: PortfolioScenarioResult
    valuation_method: PortfolioValuationMethod
    position_outcomes: tuple[PortfolioScenarioPositionOutcome, ...] = ()
    strategy_outcomes: tuple[PortfolioScenarioStrategyOutcome, ...] = ()
    asset_outcomes: tuple[PortfolioScenarioAssetOutcome, ...] = ()
    currency_outcomes: tuple[PortfolioScenarioCurrencyOutcome, ...] = ()
    omitted_cross_terms: tuple[str, ...] = ()
    approximation_note: str | None = None
    estimation_flags: tuple[RiskEstimationFlag, ...] = Field(default=())
    assumptions: CalculationAssumptions

    @field_validator("valuation_method", mode="before")
    @classmethod
    def _val_method(cls, value: object) -> PortfolioValuationMethod:
        return _validate_valuation_method_enum(value)

    @field_validator("omitted_cross_terms", mode="before")
    @classmethod
    def _val_omitted(cls, value: object) -> tuple[str, ...]:
        items = _validate_sequence_input(value, "omitted_cross_terms")
        return tuple(
            _validate_text(item, f"omitted_cross_terms[{i}]") for i, item in enumerate(items)
        )

    @field_validator("approximation_note", mode="before")
    @classmethod
    def _val_note(cls, value: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "approximation_note")

    @field_validator("estimation_flags", mode="before")
    @classmethod
    def _val_flags(cls, value: object) -> tuple[RiskEstimationFlag, ...]:
        return _validate_flag_tuple(value)

    @model_validator(mode="after")
    def _val_scenario_hierarchy(self) -> PortfolioScenarioEvaluation:
        if self.valuation_method == PortfolioValuationMethod.APPROXIMATE_TAYLOR:
            if not self.omitted_cross_terms:
                raise PortfolioConsistencyError(
                    "APPROXIMATE_TAYLOR scenario evaluation must report omitted_cross_terms."
                )
            if RiskEstimationFlag.TAYLOR_CROSS_TERMS_OMITTED not in self.estimation_flags:
                raise PortfolioConsistencyError(
                    "APPROXIMATE_TAYLOR scenario evaluation requires "
                    "RiskEstimationFlag.TAYLOR_CROSS_TERMS_OMITTED."
                )
            if self.approximation_note is None:
                raise PortfolioConsistencyError(
                    "APPROXIMATE_TAYLOR scenario evaluation requires an explicit "
                    "approximation_note."
                )

        if self.currency_outcomes:
            prec = _invariant_precision(
                self.scenario_result.local_mtm_pnl_in_base,
                self.scenario_result.fx_translation_pnl_base,
                self.scenario_result.fx_mtm_cross_pnl_base,
                self.scenario_result.portfolio_mtm_pnl_base,
                *(c.local_mtm_pnl_in_base for c in self.currency_outcomes),
                *(c.fx_translation_pnl_base for c in self.currency_outcomes),
                *(c.fx_mtm_cross_pnl_base for c in self.currency_outcomes),
                *(c.total_pnl_base for c in self.currency_outcomes),
            )
            with _invariant_validation_context(prec):
                sum_loc = sum(
                    (c.local_mtm_pnl_in_base for c in self.currency_outcomes), Decimal("0")
                )
                sum_fx = sum(
                    (c.fx_translation_pnl_base for c in self.currency_outcomes), Decimal("0")
                )
                sum_cr = sum(
                    (c.fx_mtm_cross_pnl_base for c in self.currency_outcomes), Decimal("0")
                )
                sum_tot = sum((c.total_pnl_base for c in self.currency_outcomes), Decimal("0"))

            _assert_close_decimal(
                self.scenario_result.local_mtm_pnl_in_base,
                sum_loc,
                _exposure_math_tolerance(
                    *(c.local_mtm_pnl_in_base for c in self.currency_outcomes),
                    reported_output=self.scenario_result.local_mtm_pnl_in_base,
                ),
                "PortfolioScenarioEvaluation local_mtm_pnl_in_base vs sum(currency_outcomes)",
            )
            _assert_close_decimal(
                self.scenario_result.fx_translation_pnl_base,
                sum_fx,
                _exposure_math_tolerance(
                    *(c.fx_translation_pnl_base for c in self.currency_outcomes),
                    reported_output=self.scenario_result.fx_translation_pnl_base,
                ),
                "PortfolioScenarioEvaluation fx_translation_pnl_base vs sum(currency_outcomes)",
            )
            _assert_close_decimal(
                self.scenario_result.fx_mtm_cross_pnl_base,
                sum_cr,
                _exposure_math_tolerance(
                    *(c.fx_mtm_cross_pnl_base for c in self.currency_outcomes),
                    reported_output=self.scenario_result.fx_mtm_cross_pnl_base,
                ),
                "PortfolioScenarioEvaluation fx_mtm_cross_pnl_base vs sum(currency_outcomes)",
            )
            _assert_close_decimal(
                self.scenario_result.portfolio_mtm_pnl_base,
                sum_tot,
                _exposure_math_tolerance(
                    *(c.total_pnl_base for c in self.currency_outcomes),
                    reported_output=self.scenario_result.portfolio_mtm_pnl_base,
                ),
                "PortfolioScenarioEvaluation portfolio_mtm_pnl_base vs sum(currency_outcomes)",
            )
        return self


__all__ = [
    "CANONICAL_OMITTED_CROSS_TERMS",
    "MAX_PORTFOLIO_SCENARIO_POINTS",
    "MAX_PORTFOLIO_SCENARIO_REVAL_OPS",
    "AssetScenarioShock",
    "CurrencyRateScenarioShock",
    "FxScenarioShock",
    "InactiveHoldingRecord",
    "PortfolioAssetMarketInput",
    "PortfolioMarketSnapshot",
    "PortfolioScenarioAssetOutcome",
    "PortfolioScenarioCurrencyOutcome",
    "PortfolioScenarioEvaluation",
    "PortfolioScenarioPositionOutcome",
    "PortfolioScenarioSpec",
    "PortfolioScenarioStrategyOutcome",
    "PortfolioValuationResult",
    "PositionValuationDetail",
    "StrategyValuationDetail",
]

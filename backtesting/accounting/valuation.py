"""Causal non-fabricating option valuation engine integrated with Phase 4 & 5 core."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, field_validator

from backtesting.accounting._common import (
    isolated_accounting_decimal_context,
    validate_accounting_bool,
    validate_accounting_int,
    validate_accounting_non_negative_decimal,
    validate_accounting_positive_decimal,
    validate_accounting_utc,
)
from backtesting.accounting.enums import (
    MarkFreshnessStatus,
    MarkPriceBasis,
    MissingMarkPolicy,
)
from backtesting.accounting.exceptions import AccountingValidationError
from backtesting.accounting.models import PositionMarkRecord
from backtesting.events.causal_view import CausalDataView
from core.enums import DataQualityStatus
from core.greeks import calculate_bsm_contract_greeks
from core.models.greeks import BsmGreeksResult
from core.pricing import calculate_bsm_contract_price
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.quotes import HistoricalOptionQuote, HistoricalPriceBar

__all__ = [
    "TheoreticalMarkInputs",
    "ValuationPolicyConfig",
    "evaluate_position_mark",
]

_ZERO = Decimal("0")
_TWO = Decimal("2")
_ACT_365_SECONDS = Decimal(365 * 86_400)


class ValuationPolicyConfig(BaseModel):
    """Explicit MTM mark fallback hierarchy preventing silent mark fabrication."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prefer_conservative_liquidation_mark: bool = False
    allow_exchange_settlement_mark: bool = True
    allow_last_observed_stale_carry: bool = True
    max_staleness_seconds: int = 86_400
    allow_theoretical_bsm_fallback: bool = False
    allow_ohlcv_estimated_mark: bool = False
    missing_mark_policy: MissingMarkPolicy = MissingMarkPolicy.FAIL_STRICT

    @field_validator(
        "prefer_conservative_liquidation_mark",
        "allow_exchange_settlement_mark",
        "allow_last_observed_stale_carry",
        "allow_theoretical_bsm_fallback",
        "allow_ohlcv_estimated_mark",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: object) -> bool:
        return validate_accounting_bool(value, getattr(info, "field_name", "flag"))

    @field_validator("max_staleness_seconds", mode="before")
    @classmethod
    def _val_stale(cls, value: object) -> int:
        return validate_accounting_int(
            value, "max_staleness_seconds", minimum=0, maximum=30 * 86_400
        )

    @field_validator("missing_mark_policy", mode="before")
    @classmethod
    def _val_policy(cls, value: object) -> MissingMarkPolicy:
        if isinstance(value, MissingMarkPolicy):
            return value
        if isinstance(value, str):
            try:
                return MissingMarkPolicy(value.strip().upper())
            except ValueError as exc:
                raise AccountingValidationError(
                    f"Unsupported MissingMarkPolicy: '{value}'."
                ) from exc
        raise AccountingValidationError("missing_mark_policy must be MissingMarkPolicy.")


class TheoreticalMarkInputs(BaseModel):
    """Explicit exogenous causal market inputs for `THEORETICAL_BSM` MTM fallback."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spot_price: Decimal
    risk_free_rate: Decimal
    volatility: Decimal
    time_to_expiration_years: Decimal | None = None

    @field_validator("spot_price", "volatility", mode="before")
    @classmethod
    def _val_pos(cls, value: object, info: object) -> Decimal:
        return validate_accounting_positive_decimal(value, getattr(info, "field_name", "decimal"))

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _val_rate(cls, value: object) -> Decimal:
        return validate_accounting_non_negative_decimal(value, "risk_free_rate")

    @field_validator("time_to_expiration_years", mode="before")
    @classmethod
    def _val_opt_tte(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_accounting_non_negative_decimal(value, "time_to_expiration_years")


def _select_latest_quote(
    quotes: Sequence[HistoricalOptionQuote],
) -> HistoricalOptionQuote | None:
    valid = [q for q in quotes if q.quality_status != DataQualityStatus.SUSPECT]
    if not valid:
        return None
    return max(
        valid,
        key=lambda q: (
            q.quote_timestamp_utc,
            q.observation_timestamp_utc,
            q.available_at_utc,
        ),
    )


def evaluate_position_mark(
    *,
    contract: HistoricalOptionContract,
    net_quantity: Decimal,
    causal_view: CausalDataView,
    as_of_utc: datetime,
    policy: ValuationPolicyConfig,
    theoretical_inputs: TheoreticalMarkInputs | None = None,
    compute_greeks: bool = False,
) -> tuple[PositionMarkRecord, BsmGreeksResult | None]:
    """Resolve non-fabricated option MTM mark and optional Phase 5 Greeks causally."""
    if not isinstance(contract, HistoricalOptionContract):
        raise AccountingValidationError("contract must be HistoricalOptionContract.")
    if not isinstance(causal_view, CausalDataView):
        raise AccountingValidationError("causal_view must be CausalDataView.")
    as_of_utc = validate_accounting_utc(as_of_utc, "as_of_utc")
    if as_of_utc > causal_view.current_clock_utc:
        raise AccountingValidationError(
            f"Mark timestamp ({as_of_utc.isoformat()}) cannot exceed simulation clock "
            f"({causal_view.current_clock_utc.isoformat()})."
        )

    cid = contract.canonical_contract_id
    lookback = max(policy.max_staleness_seconds, 1) if policy.allow_last_observed_stale_carry else 0
    quotes = causal_view.get_option_quotes(
        canonical_instrument_id=cid,
        lookback_seconds=lookback,
        as_of_utc=as_of_utc,
    )
    latest_q = _select_latest_quote(quotes)

    if latest_q is not None:
        age_sec = int((as_of_utc - latest_q.observation_timestamp_utc).total_seconds())
        is_current = age_sec == 0
        freshness = (
            MarkFreshnessStatus.CURRENT
            if is_current
            else MarkFreshnessStatus.STALE_WITHIN_TOLERANCE
        )
        warnings: list[str] = []
        if not is_current:
            if not policy.allow_last_observed_stale_carry or age_sec > policy.max_staleness_seconds:
                latest_q = None
            else:
                warnings.append(
                    f"STALE_MARK_CARRIED: quote age {age_sec}s at {as_of_utc.isoformat()}."
                )

        if latest_q is not None:
            if latest_q.bid is not None and latest_q.ask is not None:
                with isolated_accounting_decimal_context():
                    if policy.prefer_conservative_liquidation_mark:
                        px = latest_q.bid if net_quantity >= _ZERO else latest_q.ask
                        basis = MarkPriceBasis.OBSERVED_BID_ASK_CONSERVATIVE
                    else:
                        px = (latest_q.bid + latest_q.ask) / _TWO
                        basis = (
                            MarkPriceBasis.OBSERVED_MID
                            if is_current
                            else MarkPriceBasis.LAST_OBSERVED_CARRIED
                        )
                return (
                    PositionMarkRecord(
                        canonical_instrument_id=cid,
                        mark_price=px,
                        mark_basis=basis,
                        mark_freshness=freshness,
                        mark_timestamp_utc=latest_q.quote_timestamp_utc,
                        available_at_utc=latest_q.available_at_utc,
                        underlying_spot_price=latest_q.underlying_spot_price,
                        source_label=latest_q.provenance.source,
                        warnings=tuple(warnings),
                    ),
                    None,
                )

            if policy.allow_exchange_settlement_mark and (
                latest_q.closing_settlement_price is not None
            ):
                return (
                    PositionMarkRecord(
                        canonical_instrument_id=cid,
                        mark_price=latest_q.closing_settlement_price,
                        mark_basis=MarkPriceBasis.EXCHANGE_SETTLEMENT,
                        mark_freshness=freshness,
                        mark_timestamp_utc=latest_q.quote_timestamp_utc,
                        available_at_utc=latest_q.available_at_utc,
                        underlying_spot_price=latest_q.underlying_spot_price,
                        source_label=latest_q.provenance.source,
                        warnings=tuple(warnings),
                    ),
                    None,
                )

    # Theoretical BSM fallback strictly via Phase 4 & 5 core engines with explicit inputs
    if policy.allow_theoretical_bsm_fallback and theoretical_inputs is not None:
        core_contract = contract.to_option_contract()
        if theoretical_inputs.time_to_expiration_years is not None:
            tte = theoretical_inputs.time_to_expiration_years
        else:
            exp_dt = (
                contract.expired_at_utc
                if contract.expired_at_utc is not None
                else datetime(
                    contract.expiration_date.year,
                    contract.expiration_date.month,
                    contract.expiration_date.day,
                    10,
                    0,
                    tzinfo=as_of_utc.tzinfo,
                )
            )
            rem_sec = max(Decimal("0"), Decimal(str(int((exp_dt - as_of_utc).total_seconds()))))
            with isolated_accounting_decimal_context():
                tte = rem_sec / _ACT_365_SECONDS

        bsm = calculate_bsm_contract_price(
            core_contract,
            spot_price=theoretical_inputs.spot_price,
            time_to_expiration=tte,
            risk_free_rate=theoretical_inputs.risk_free_rate,
            volatility=theoretical_inputs.volatility,
        )
        greeks_res: BsmGreeksResult | None = None
        if compute_greeks and tte > _ZERO:
            greeks_res = calculate_bsm_contract_greeks(
                core_contract,
                spot_price=theoretical_inputs.spot_price,
                time_to_expiration=tte,
                risk_free_rate=theoretical_inputs.risk_free_rate,
                volatility=theoretical_inputs.volatility,
            )
        return (
            PositionMarkRecord(
                canonical_instrument_id=cid,
                mark_price=bsm.theoretical_price,
                mark_basis=MarkPriceBasis.THEORETICAL_BSM,
                mark_freshness=MarkFreshnessStatus.CURRENT,
                mark_timestamp_utc=as_of_utc,
                available_at_utc=as_of_utc,
                underlying_spot_price=theoretical_inputs.spot_price,
                source_label="core_bsm_theoretical",
                warnings=("THEORETICAL_BS_MARK: mark computed from Phase 4 BSM model.",),
            ),
            greeks_res,
        )

    # Estimated OHLCV bar close mark only if explicitly opted in
    if policy.allow_ohlcv_estimated_mark:
        bars: tuple[HistoricalPriceBar, ...] = causal_view.get_price_bars(
            canonical_instrument_id=cid,
            lookback_seconds=policy.max_staleness_seconds,
            as_of_utc=as_of_utc,
        )
        if bars:
            latest_bar = max(bars, key=lambda b: (b.observation_timestamp_utc, b.available_at_utc))
            age_bar = int((as_of_utc - latest_bar.observation_timestamp_utc).total_seconds())
            fresh = (
                MarkFreshnessStatus.CURRENT
                if age_bar == 0
                else MarkFreshnessStatus.STALE_WITHIN_TOLERANCE
            )
            return (
                PositionMarkRecord(
                    canonical_instrument_id=cid,
                    mark_price=latest_bar.close,
                    mark_basis=MarkPriceBasis.ESTIMATED_MARK,
                    mark_freshness=fresh,
                    mark_timestamp_utc=latest_bar.observation_timestamp_utc,
                    available_at_utc=latest_bar.available_at_utc,
                    underlying_spot_price=None,
                    source_label=latest_bar.provenance.source,
                    warnings=("ESTIMATED_OHLCV_MARK: valued at historical bar close.",),
                ),
                None,
            )

    return (
        PositionMarkRecord(
            canonical_instrument_id=cid,
            mark_price=None,
            mark_basis=MarkPriceBasis.UNAVAILABLE,
            mark_freshness=MarkFreshnessStatus.MISSING,
            mark_timestamp_utc=None,
            available_at_utc=None,
            underlying_spot_price=None,
            source_label="missing",
            warnings=("MISSING_MARK: no causal market or fallback mark available.",),
        ),
        None,
    )

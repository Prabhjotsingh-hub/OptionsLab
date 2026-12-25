"""Market Context Engine (Component A) for OptionsLab Phase 12.2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, time
from decimal import Decimal
from typing import Any

from core.enums import (
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    QuotePriceSource,
    SettlementType,
    TradingSessionStatus,
)
from core.exceptions import DomainValidationError, OptionsLabError, SymbolNotFoundError
from core.greeks import calculate_bsm_contract_greeks
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OptionChainEntry,
    OptionChainSnapshot,
    UnderlyingQuote,
)
from core.models.option import OptionContract
from core.models.volatility import (
    ImpliedVolatilityConfig,
    OptionQuoteInput,
    VolatilitySkewResult,
    VolatilitySmile,
)
from core.validators import coerce_strict_decimal, validate_utc_timestamp
from core.volatility import (
    build_volatility_smile,
    build_volatility_surface,
    calculate_historical_volatility_from_prices,
    calculate_volatility_skew,
)
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.instruments import CanonicalInstrumentRecord, InstrumentRegistry
from market_data.policies import StalenessPolicy
from ml.calibration.enums import CalibrationAvailabilityStatus
from ml.calibration.models import CalibratedForecastOutput
from ml.forecasting.enums import ForecastStatus
from ml.monitoring.enums import MonitoringAlertSeverity
from ml.monitoring.models import MonitoringReport
from ml.regimes.enums import RegimeInferenceStatus
from ml.regimes.models import RegimeInferenceResult
from ml.registry.enums import ModelLifecycleState
from ml.registry.models import ModelVersionRecord
from ml.targets.enums import TargetUnit
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from ml.validation.models import ComprehensiveWalkForwardReport
from strategy.enums import (
    EpistemicOriginTag,
    MarketContextStatus,
    OperatingMode,
    RejectionReasonCode,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyStaleDataError,
    StrategyValidationError,
)
from strategy.models import (
    STRATEGY_SCHEMA_VERSION,
    ChainContractQuote,
    ChainQuoteUniverse,
    ForecastDistributionInput,
    MarketContextSnapshot,
    ModelProvenanceSummary,
    ProvenanceAttestation,
    RecommendationEligibilityResult,
    StrategyFreshnessConfig,
    VolatilitySurfaceSummary,
    compute_strategy_sha256,
)

__all__ = [
    "build_market_context",
]

_ACT_365_MICROSECONDS = Decimal("31536000000000")
_DEFAULT_TRADING_ANNUALIZATION = Decimal("252")
_MIN_HV_PRICE_COUNT = 3
_HV_WINDOW_PRICES = 21
_MOCK_SOURCE_MARKERS = ("MOCK", "SYNTH")


def _source_looks_synthetic(source: str) -> bool:
    upper = source.strip().upper()
    return any(tok in upper for tok in _MOCK_SOURCE_MARKERS)


def _elapsed_us(later: datetime, earlier: datetime) -> int:
    delta = later - earlier
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _map_data_origin_to_epistemic(
    origin: DataOrigin,
    *,
    is_two_sided_l1: bool,
    latency_class: DataLatencyClass | None = None,
) -> EpistemicOriginTag:
    if origin == DataOrigin.SYNTHETIC:
        return EpistemicOriginTag.SYNTHETIC_TEST
    if origin == DataOrigin.EXCHANGE_SETTLEMENT:
        return EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT
    if origin == DataOrigin.OBSERVED:
        if latency_class == DataLatencyClass.END_OF_DAY and not is_two_sided_l1:
            return EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT
        if is_two_sided_l1 or latency_class in (
            DataLatencyClass.REAL_TIME,
            DataLatencyClass.DELAYED,
            None,
        ):
            return EpistemicOriginTag.OBSERVED_L1
        return EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT
    return EpistemicOriginTag.THEORETICAL_BSM


def _resolve_phase7_origin(
    *,
    source: str,
    latency_class: DataLatencyClass,
    is_two_sided_l1: bool,
    explicit_origin: DataOrigin | None,
) -> EpistemicOriginTag:
    if _source_looks_synthetic(source) or explicit_origin == DataOrigin.SYNTHETIC:
        return EpistemicOriginTag.SYNTHETIC_TEST
    if explicit_origin is not None:
        return _map_data_origin_to_epistemic(
            explicit_origin,
            is_two_sided_l1=is_two_sided_l1,
            latency_class=latency_class,
        )
    if latency_class == DataLatencyClass.END_OF_DAY:
        return EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT
    if latency_class == DataLatencyClass.HISTORICAL:
        return (
            EpistemicOriginTag.OBSERVED_L1
            if is_two_sided_l1
            else EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT
        )
    if is_two_sided_l1 or latency_class in (
        DataLatencyClass.REAL_TIME,
        DataLatencyClass.DELAYED,
    ):
        return EpistemicOriginTag.OBSERVED_L1
    return EpistemicOriginTag.THEORETICAL_BSM


def _extract_underlying_state(
    underlying_quote: UnderlyingQuote | HistoricalUnderlyingObservation | None,
    *,
    as_of: datetime,
    underlying_asset: UnderlyingAsset | None,
    explicit_origin: DataOrigin | None,
) -> tuple[
    UnderlyingAsset,
    MarketQuote,
    TradingSessionStatus,
    datetime,
    datetime,
    EpistemicOriginTag,
]:
    if underlying_quote is None:
        raise StrategyContextError("underlying_quote is required to construct MarketContext.")
    if isinstance(underlying_quote, UnderlyingQuote):
        asset = underlying_quote.asset
        if underlying_asset is not None and underlying_asset != asset:
            raise StrategyContextError(
                "Explicit underlying_asset does not match underlying_quote.asset."
            )
        if underlying_quote.retrieved_at > as_of:
            raise StrategyContextError(
                f"underlying_quote.retrieved_at ({underlying_quote.retrieved_at.isoformat()}) "
                f"exceeds as_of_utc ({as_of.isoformat()})."
            )
        q = underlying_quote.quote
        if q.quote_timestamp > as_of:
            raise StrategyContextError(
                f"underlying_quote.quote.quote_timestamp ({q.quote_timestamp.isoformat()}) "
                f"exceeds as_of_utc ({as_of.isoformat()})."
            )
        two_sided = (
            q.bid is not None and q.ask is not None and q.bid > Decimal("0") and q.ask >= q.bid
        )
        origin_tag = _resolve_phase7_origin(
            source=q.source,
            latency_class=underlying_quote.latency_class,
            is_two_sided_l1=two_sided,
            explicit_origin=explicit_origin,
        )
        return (
            asset,
            q,
            underlying_quote.session_status,
            q.quote_timestamp,
            underlying_quote.retrieved_at,
            origin_tag,
        )

    if isinstance(underlying_quote, HistoricalUnderlyingObservation):
        if underlying_asset is None:
            raise StrategyContextError(
                "underlying_asset must be provided explicitly with HistoricalUnderlyingObservation."
            )
        if underlying_quote.underlying_id != underlying_asset.asset_id:
            raise StrategyContextError(
                f"HistoricalUnderlyingObservation underlying_id '{underlying_quote.underlying_id}' "
                f"conflicts with underlying_asset.asset_id '{underlying_asset.asset_id}'."
            )
        if underlying_quote.currency != underlying_asset.currency:
            raise StrategyContextError(
                f"HistoricalUnderlyingObservation currency '{underlying_quote.currency}' conflicts "
                f"with '{underlying_asset.currency}'."
            )
        if underlying_quote.available_at_utc > as_of:
            raise StrategyContextError(
                f"HistoricalUnderlyingObservation available_at_utc "
                f"({underlying_quote.available_at_utc.isoformat()}) exceeds as_of_utc."
            )
        if (
            explicit_origin is not None
            and explicit_origin != underlying_quote.provenance.data_origin
        ):
            raise StrategyDataProvenanceError(
                f"Explicit market_data_origin '{explicit_origin.value}' conflicts with "
                f"underlying_quote provenance '{underlying_quote.provenance.data_origin.value}'."
            )
        two_sided = (
            underlying_quote.bid is not None
            and underlying_quote.ask is not None
            and underlying_quote.bid > Decimal("0")
            and underlying_quote.ask >= underlying_quote.bid
        )
        mkt_q = MarketQuote(
            instrument_id=underlying_quote.underlying_id,
            bid=underlying_quote.bid,
            ask=underlying_quote.ask,
            last_price=underlying_quote.price,
            bid_size=underlying_quote.bid_size,
            ask_size=underlying_quote.ask_size,
            quote_timestamp=underlying_quote.quote_timestamp_utc,
            source=underlying_quote.provenance.source,
            currency=underlying_quote.currency,
            quality_status=underlying_quote.quality_status,
        )
        if _source_looks_synthetic(underlying_quote.provenance.source):
            origin_tag = EpistemicOriginTag.SYNTHETIC_TEST
        else:
            origin_tag = _map_data_origin_to_epistemic(
                underlying_quote.provenance.data_origin,
                is_two_sided_l1=two_sided,
                latency_class=DataLatencyClass.HISTORICAL,
            )
        return (
            underlying_asset,
            mkt_q,
            underlying_quote.session_status,
            underlying_quote.quote_timestamp_utc,
            underlying_quote.available_at_utc,
            origin_tag,
        )

    raise StrategyValidationError(
        "underlying_quote must be UnderlyingQuote or HistoricalUnderlyingObservation."
    )


def _compute_trailing_hv(
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None,
    *,
    asset: UnderlyingAsset,
    as_of: datetime,
    explicit_origin: DataOrigin | None,
) -> tuple[Decimal | None, list[EpistemicOriginTag], list[str]]:
    if historical_bars is None:
        return None, [], []

    origins: list[EpistemicOriginTag] = []
    notes: list[str] = []
    raw_closes: list[Decimal] = []
    adj_closes: list[Decimal | None] = []

    if isinstance(historical_bars, HistoricalOHLCVSeries):
        if historical_bars.asset != asset:
            raise StrategyContextError(
                "historical_bars.asset does not match snapshot underlying_asset."
            )
        if historical_bars.interval != BarInterval.ONE_DAY:
            raise StrategyContextError(
                f"trailing_hv_20d requires BarInterval.ONE_DAY series; "
                f"received '{historical_bars.interval.value}'."
            )
        if historical_bars.retrieved_at > as_of:
            raise StrategyContextError("historical_bars.retrieved_at exceeds as_of_utc.")
        bar_origin = _resolve_phase7_origin(
            source=historical_bars.source,
            latency_class=historical_bars.latency_class,
            is_two_sided_l1=False,
            explicit_origin=explicit_origin,
        )
        origins.append(bar_origin)
        for idx, bar in enumerate(historical_bars.bars):
            if bar.bar_timestamp > as_of:
                raise StrategyContextError(f"historical_bars.bars[{idx}] postdates as_of_utc.")
            if _source_looks_synthetic(bar.source):
                origins.append(EpistemicOriginTag.SYNTHETIC_TEST)
            if bar.quality_status != DataQualityStatus.VALID:
                notes.append(
                    f"Historical bar {bar.bar_timestamp.isoformat()} excluded from HV "
                    f"(quality={bar.quality_status.value})."
                )
                continue
            raw_closes.append(bar.close)
            adj_closes.append(bar.adjusted_close)
    else:
        if isinstance(historical_bars, (str, bytes)) or not isinstance(historical_bars, Sequence):
            raise StrategyValidationError(
                "historical_bars must be a sequence or HistoricalOHLCVSeries."
            )
        prev_ts: datetime | None = None
        for idx, hist_bar in enumerate(historical_bars):
            if not isinstance(hist_bar, HistoricalPriceBar):
                raise StrategyValidationError(f"historical_bars[{idx}] must be HistoricalPriceBar.")
            if hist_bar.canonical_instrument_id != asset.asset_id:
                raise StrategyContextError(
                    f"historical_bars[{idx}] instrument '{hist_bar.canonical_instrument_id}' "
                    f"conflicts with '{asset.asset_id}'."
                )
            if hist_bar.interval != BarInterval.ONE_DAY:
                raise StrategyContextError(
                    f"historical_bars[{idx}] interval '{hist_bar.interval.value}' "
                    "must be BarInterval.ONE_DAY for trailing_hv_20d."
                )
            if hist_bar.currency != asset.currency:
                raise StrategyContextError(
                    f"historical_bars[{idx}] currency conflicts with '{asset.currency}'."
                )
            if hist_bar.available_at_utc > as_of:
                raise StrategyContextError(
                    f"historical_bars[{idx}].available_at_utc exceeds as_of_utc."
                )
            if prev_ts is not None and hist_bar.observation_timestamp_utc <= prev_ts:
                raise StrategyContextError(
                    "historical_bars must be strictly ordered chronologically."
                )
            if explicit_origin is not None and explicit_origin != hist_bar.provenance.data_origin:
                raise StrategyDataProvenanceError(
                    f"Explicit market_data_origin '{explicit_origin.value}' conflicts with "
                    f"historical_bars[{idx}] provenance "
                    f"'{hist_bar.provenance.data_origin.value}'."
                )
            prev_ts = hist_bar.observation_timestamp_utc
            origins.append(
                EpistemicOriginTag.SYNTHETIC_TEST
                if _source_looks_synthetic(hist_bar.provenance.source)
                else _map_data_origin_to_epistemic(
                    hist_bar.provenance.data_origin,
                    is_two_sided_l1=False,
                    latency_class=DataLatencyClass.HISTORICAL,
                )
            )
            if hist_bar.quality_status != DataQualityStatus.VALID:
                notes.append(
                    f"HistoricalPriceBar {hist_bar.observation_timestamp_utc.isoformat()} "
                    f"excluded from HV (quality={hist_bar.quality_status.value})."
                )
                continue
            raw_closes.append(hist_bar.close)
            adj_closes.append(hist_bar.adjusted_close)

    if len(raw_closes) < _MIN_HV_PRICE_COUNT:
        notes.append(
            f"Insufficient valid historical closes ({len(raw_closes)} < {_MIN_HV_PRICE_COUNT}) "
            "for trailing HV calculation."
        )
        return None, origins, notes

    tail_adj = adj_closes[-_HV_WINDOW_PRICES:]
    tail_raw = raw_closes[-_HV_WINDOW_PRICES:]
    has_adj = [x is not None for x in tail_adj]
    if all(has_adj):
        tail = [x for x in tail_adj if x is not None]
    elif not any(has_adj):
        tail = tail_raw
    else:
        raise StrategyContextError(
            "Trailing HV window mixes adjusted_close and unadjusted close series."
        )

    if len(raw_closes) > _HV_WINDOW_PRICES:
        notes.append(
            f"Trailing HV computed over most recent {_HV_WINDOW_PRICES} valid daily closes "
            f"(truncated from {len(raw_closes)})."
        )
    elif len(raw_closes) < _HV_WINDOW_PRICES:
        notes.append(
            f"Trailing HV computed with partial window "
            f"({len(raw_closes)} < {_HV_WINDOW_PRICES} daily closes)."
        )

    hv_res = calculate_historical_volatility_from_prices(
        tail,
        annualization_factor=_DEFAULT_TRADING_ANNUALIZATION,
    )
    origins.append(EpistemicOriginTag.DERIVED_ANALYTICS)
    return hv_res.annualized_volatility, origins, notes


def _to_effective_market_quote(hq: HistoricalOptionQuote) -> MarketQuote:
    if hq.last_price is not None or hq.closing_settlement_price is None:
        return hq.to_market_quote()
    return MarketQuote(
        instrument_id=hq.canonical_instrument_id,
        bid=hq.bid,
        ask=hq.ask,
        last_price=hq.closing_settlement_price,
        bid_size=hq.bid_size,
        ask_size=hq.ask_size,
        quote_timestamp=hq.quote_timestamp_utc,
        source=hq.provenance.source,
        currency=hq.currency,
        quality_status=hq.quality_status,
    )


def _to_chain_contract_quotes(
    option_chain: OptionChainSnapshot | HistoricalOptionChainSnapshot,
    *,
    asset: UnderlyingAsset,
    spot_price: Decimal,
    as_of: datetime,
    chain_policy: StalenessPolicy,
    explicit_origin: DataOrigin | None,
    option_contracts: Mapping[str, OptionContract] | None,
    historical_contracts: Mapping[str, HistoricalOptionContract] | None,
    settlement_types_by_contract: Mapping[str, SettlementType] | None,
    instrument_registry: InstrumentRegistry | None,
) -> tuple[
    tuple[ChainContractQuote, ...],
    datetime,
    datetime,
    list[EpistemicOriginTag],
    bool,
    list[str],
]:
    quotes_out: list[ChainContractQuote] = []
    origins: list[EpistemicOriginTag] = []
    warnings: list[str] = []
    all_failed_quality = True

    if isinstance(option_chain, OptionChainSnapshot):
        if option_chain.underlying != asset:
            raise StrategyContextError("option_chain.underlying does not match snapshot asset.")
        if option_chain.retrieved_at > as_of:
            raise StrategyContextError("option_chain.retrieved_at exceeds as_of_utc.")
        if option_chain.valuation_timestamp > as_of:
            raise StrategyContextError("option_chain.valuation_timestamp exceeds as_of_utc.")
        chain_uq = option_chain.underlying_quote
        if chain_uq.asset != asset:
            raise StrategyContextError(
                "option_chain.underlying_quote.asset mismatches snapshot asset."
            )
        if chain_uq.retrieved_at > as_of or chain_uq.quote.quote_timestamp > as_of:
            raise StrategyContextError("option_chain.underlying_quote timestamps exceed as_of_utc.")
        chain_spot = (
            chain_uq.quote.mid_price
            if chain_uq.quote.mid_price is not None
            else chain_uq.quote.last_price
        )
        if chain_spot is not None and chain_spot != spot_price:
            raise StrategyContextError(
                f"option_chain.underlying_quote spot ({chain_spot}) diverges from "
                f"underlying_quote spot ({spot_price})."
            )
        val_ts = option_chain.valuation_timestamp
        ret_ts = option_chain.retrieved_at
        if _source_looks_synthetic(option_chain.source) or _source_looks_synthetic(
            chain_uq.quote.source
        ):
            origins.append(EpistemicOriginTag.SYNTHETIC_TEST)

        for entry in option_chain.entries:
            assert isinstance(entry, OptionChainEntry)
            c = entry.contract
            if (
                settlement_types_by_contract is not None
                and c.contract_id in settlement_types_by_contract
                and c.settlement_type is not None
                and settlement_types_by_contract[c.contract_id] != c.settlement_type
            ):
                raise StrategyContextError(
                    f"settlement_types_by_contract conflicts with contract '{c.contract_id}' "
                    f"settlement_type '{c.settlement_type.value}'."
                )
            q = entry.quote
            reg_rec = _resolve_registry_record(instrument_registry, c.contract_id, contract=c)
            two_sided = (
                q.bid is not None and q.ask is not None and q.bid > Decimal("0") and q.ask >= q.bid
            )
            ep = _resolve_phase7_origin(
                source=q.source,
                latency_class=option_chain.latency_class,
                is_two_sided_l1=two_sided,
                explicit_origin=explicit_origin,
            )
            origins.append(ep)
            if _source_looks_synthetic(q.source) or explicit_origin == DataOrigin.SYNTHETIC:
                d_orig = DataOrigin.SYNTHETIC
            elif explicit_origin is not None:
                d_orig = explicit_origin
            elif ep == EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT:
                d_orig = DataOrigin.EXCHANGE_SETTLEMENT
            else:
                d_orig = DataOrigin.OBSERVED
            hist_q = HistoricalOptionQuote(
                canonical_instrument_id=c.contract_id,
                currency=q.currency,
                bid=q.bid,
                ask=q.ask,
                bid_size=q.bid_size,
                ask_size=q.ask_size,
                last_price=q.last_price,
                closing_settlement_price=(
                    q.last_price if d_orig == DataOrigin.EXCHANGE_SETTLEMENT else None
                ),
                volume=entry.volume,
                open_interest=entry.open_interest,
                observed_implied_volatility=entry.provider_implied_volatility,
                underlying_spot_price=chain_spot,
                underlying_timestamp_utc=chain_uq.quote.quote_timestamp,
                quote_timestamp_utc=q.quote_timestamp,
                observation_timestamp_utc=val_ts,
                available_at_utc=ret_ts,
                session_status=option_chain.session_status,
                quality_status=q.quality_status,
                provenance=HistoricalDataProvenance(source=q.source, data_origin=d_orig),
            )
            grade = (
                HistoricalDataGrade.GOLD
                if (two_sided and q.quality_status == DataQualityStatus.VALID)
                else (
                    HistoricalDataGrade.SILVER
                    if q.quality_status == DataQualityStatus.VALID
                    else HistoricalDataGrade.REJECTED
                )
            )
            try:
                chain_policy.validate_quote(q, reference_timestamp=as_of)
                all_failed_quality = False
            except DomainValidationError as exc:
                grade = HistoricalDataGrade.REJECTED
                warnings.append(f"{c.contract_id}: {exc}")

            quotes_out.append(
                ChainContractQuote(
                    contract=c,
                    canonical_record=reg_rec,
                    historical_quote=hist_q,
                    quote_grade=grade,
                    data_quality=q.quality_status,
                )
            )
        return tuple(quotes_out), val_ts, ret_ts, origins, all_failed_quality, warnings

    if isinstance(option_chain, HistoricalOptionChainSnapshot):
        if option_chain.underlying.underlying_id != asset.asset_id:
            raise StrategyContextError(
                "HistoricalOptionChainSnapshot underlying_id mismatches snapshot asset."
            )
        if option_chain.available_at_utc > as_of:
            raise StrategyContextError("HistoricalOptionChainSnapshot available_at_utc > as_of.")
        if option_chain.observation_timestamp_utc > as_of:
            raise StrategyContextError(
                "HistoricalOptionChainSnapshot observation_timestamp_utc > as_of."
            )
        if option_chain.underlying.price != spot_price:
            raise StrategyContextError(
                f"HistoricalOptionChainSnapshot underlying price ({option_chain.underlying.price}) "
                f"diverges from underlying_quote spot ({spot_price})."
            )
        val_ts = option_chain.observation_timestamp_utc
        ret_ts = option_chain.available_at_utc
        if (
            option_chain.underlying.provenance.data_origin == DataOrigin.SYNTHETIC
            or _source_looks_synthetic(option_chain.underlying.provenance.source)
            or _source_looks_synthetic(option_chain.source)
        ):
            origins.append(EpistemicOriginTag.SYNTHETIC_TEST)

        for hq in option_chain.quotes:
            cid = hq.canonical_instrument_id
            if explicit_origin is not None and explicit_origin != hq.provenance.data_origin:
                raise StrategyDataProvenanceError(
                    f"Explicit market_data_origin '{explicit_origin.value}' conflicts with "
                    f"quote '{cid}' provenance '{hq.provenance.data_origin.value}'."
                )
            reg_rec = _resolve_registry_record(instrument_registry, cid)
            contract: OptionContract | None = None
            if historical_contracts is not None and cid in historical_contracts:
                contract = historical_contracts[cid].to_option_contract()
            elif option_contracts is not None and cid in option_contracts:
                contract = option_contracts[cid]
            elif reg_rec is not None:
                if reg_rec.exercise_style is None:
                    raise StrategyContextError(
                        f"CanonicalInstrumentRecord '{cid}' lacks explicit exercise_style."
                    )
                st = (
                    settlement_types_by_contract.get(cid)
                    if settlement_types_by_contract is not None
                    else None
                )
                contract = reg_rec.to_option_contract(
                    exercise_style=reg_rec.exercise_style,
                    settlement_type=st,
                )
            if contract is None:
                raise StrategyContextError(
                    f"Cannot resolve OptionContract metadata for historical quote '{cid}'."
                )
            if (
                settlement_types_by_contract is not None
                and cid in settlement_types_by_contract
                and contract.settlement_type is not None
                and settlement_types_by_contract[cid] != contract.settlement_type
            ):
                raise StrategyContextError(
                    f"settlement_types_by_contract conflicts with contract '{cid}' "
                    f"settlement_type '{contract.settlement_type.value}'."
                )

            two_sided = (
                hq.bid is not None
                and hq.ask is not None
                and hq.bid > Decimal("0")
                and hq.ask >= hq.bid
            )
            origins.append(
                EpistemicOriginTag.SYNTHETIC_TEST
                if _source_looks_synthetic(hq.provenance.source)
                else _map_data_origin_to_epistemic(
                    hq.provenance.data_origin,
                    is_two_sided_l1=two_sided,
                    latency_class=DataLatencyClass.HISTORICAL,
                )
            )
            mkt_q = _to_effective_market_quote(hq)
            grade = (
                HistoricalDataGrade.GOLD
                if (two_sided and hq.quality_status == DataQualityStatus.VALID)
                else (
                    HistoricalDataGrade.SILVER
                    if hq.quality_status == DataQualityStatus.VALID
                    else HistoricalDataGrade.REJECTED
                )
            )
            try:
                chain_policy.validate_quote(mkt_q, reference_timestamp=as_of)
                all_failed_quality = False
            except DomainValidationError as exc:
                grade = HistoricalDataGrade.REJECTED
                warnings.append(f"{cid}: {exc}")

            quotes_out.append(
                ChainContractQuote(
                    contract=contract,
                    canonical_record=reg_rec,
                    historical_quote=hq,
                    quote_grade=grade,
                    data_quality=hq.quality_status,
                )
            )
        return tuple(quotes_out), val_ts, ret_ts, origins, all_failed_quality, warnings

    raise StrategyValidationError(
        "option_chain must be OptionChainSnapshot, HistoricalOptionChainSnapshot, or None."
    )


def _resolve_registry_record(
    registry: InstrumentRegistry | None,
    key: str,
    *,
    contract: OptionContract | None = None,
) -> CanonicalInstrumentRecord | None:
    if registry is None:
        return None
    try:
        rec = registry.get_by_instrument_key(key, check_staleness=False)
        if rec.instrument_key == key:
            return rec
    except SymbolNotFoundError:
        pass
    if contract is not None:
        try:
            rec = registry.resolve_option_contract(
                underlying=contract.underlying_asset_id,
                expiration_date=contract.expiration_date,
                strike_price=contract.strike_price,
                option_type=contract.option_type,
                include_inactive=True,
                check_staleness=False,
            )
            if rec.instrument_key == contract.contract_id:
                return rec
        except SymbolNotFoundError:
            pass
    return None


def _expiry_target_timestamp(
    exp: Any,
    valuation_ts: datetime,
    calendar: HistoricalExchangeCalendar | None,
) -> datetime:
    if calendar is not None:
        try:
            bounds = calendar.session_bounds_utc(exp, known_as_of_utc=valuation_ts)
            if bounds:
                return max(end_dt for _, _, end_dt in bounds)
        except DomainValidationError:
            pass
    day_mid = datetime.combine(exp, time(10, 0), tzinfo=UTC)
    exp_end = datetime.combine(exp, time(23, 59, 59, 999_999), tzinfo=UTC)
    return exp_end if valuation_ts > day_mid else day_mid


def _build_option_quote_input(entry: ChainContractQuote) -> OptionQuoteInput:
    mkt_q = _to_effective_market_quote(entry.historical_quote)
    if mkt_q.mid_price is not None:
        p_src = QuotePriceSource.MID
    elif mkt_q.last_price is not None:
        p_src = QuotePriceSource.LAST
    elif mkt_q.bid is not None:
        p_src = QuotePriceSource.BID
    else:
        p_src = QuotePriceSource.ASK
    return OptionQuoteInput(contract=entry.contract, market_quote=mkt_q, price_source=p_src)


def _solve_group_smile_isolated(
    q_inputs: Sequence[OptionQuoteInput],
    *,
    spot_price: Decimal,
    valuation_ts: datetime,
    t_exp: Decimal,
    risk_free_rate: Decimal,
    iv_cfg: ImpliedVolatilityConfig,
    allow_stale_quotes: bool,
) -> tuple[VolatilitySmile | None, list[str]]:
    smile_warns: list[str] = []
    try:
        smile = build_volatility_smile(
            q_inputs,
            spot_price=spot_price,
            valuation_timestamp=valuation_ts,
            time_to_expiration=t_exp,
            risk_free_rate=risk_free_rate,
            iv_config=iv_cfg,
            allow_stale_quotes=allow_stale_quotes,
        )
        return smile, smile_warns
    except OptionsLabError:
        if len(q_inputs) <= 1:
            return None, [
                f"Smile omitted for {q_inputs[0].contract.contract_id}: IV solve rejected."
            ]
    valid_inputs: list[OptionQuoteInput] = []
    for q_in in q_inputs:
        try:
            build_volatility_smile(
                [q_in],
                spot_price=spot_price,
                valuation_timestamp=valuation_ts,
                time_to_expiration=t_exp,
                risk_free_rate=risk_free_rate,
                iv_config=iv_cfg,
                allow_stale_quotes=allow_stale_quotes,
            )
            valid_inputs.append(q_in)
        except OptionsLabError as exc:
            smile_warns.append(f"Excluded quote '{q_in.contract.contract_id}' from smile: {exc}")
    if not valid_inputs:
        return None, smile_warns
    try:
        smile = build_volatility_smile(
            valid_inputs,
            spot_price=spot_price,
            valuation_timestamp=valuation_ts,
            time_to_expiration=t_exp,
            risk_free_rate=risk_free_rate,
            iv_config=iv_cfg,
            allow_stale_quotes=allow_stale_quotes,
        )
        return smile, smile_warns
    except OptionsLabError:
        return None, smile_warns


def _enrich_surface_and_greeks(
    quotes: Sequence[ChainContractQuote],
    *,
    asset: UnderlyingAsset,
    spot_price: Decimal,
    valuation_ts: datetime,
    risk_free_rate: Decimal,
    trailing_hv_20d: Decimal | None,
    allow_stale_quotes: bool,
    calendar: HistoricalExchangeCalendar | None = None,
) -> tuple[tuple[ChainContractQuote, ...], VolatilitySurfaceSummary | None, list[str]]:
    by_type_exp: dict[tuple[OptionType, Any], list[ChainContractQuote]] = {}
    for q in quotes:
        if q.quote_grade == HistoricalDataGrade.REJECTED:
            continue
        if q.contract.exercise_style != ExerciseStyle.EUROPEAN:
            continue
        exp = q.contract.expiration_date
        if exp < valuation_ts.date():
            continue
        mkt_q = _to_effective_market_quote(q.historical_quote)
        if mkt_q.mid_price is None and mkt_q.last_price is None:
            continue
        by_type_exp.setdefault((q.contract.option_type, exp), []).append(q)

    call_smiles: list[VolatilitySmile] = []
    put_smiles: list[VolatilitySmile] = []
    call_skews: dict[Any, VolatilitySkewResult] = {}
    put_skews: dict[Any, VolatilitySkewResult] = {}
    iv_by_cid: dict[str, tuple[Decimal, Decimal | None]] = {}
    surface_notes: list[str] = []

    iv_cfg = ImpliedVolatilityConfig()
    for (opt_type, exp), group in sorted(
        by_type_exp.items(), key=lambda kv: (kv[0][1], kv[0][0].value)
    ):
        target_ts = _expiry_target_timestamp(exp, valuation_ts, calendar)
        t_us = _elapsed_us(target_ts, valuation_ts)
        if t_us <= 0:
            continue
        t_exp = Decimal(t_us) / _ACT_365_MICROSECONDS
        q_inputs = [_build_option_quote_input(entry) for entry in group]
        smile, s_warns = _solve_group_smile_isolated(
            q_inputs,
            spot_price=spot_price,
            valuation_ts=valuation_ts,
            t_exp=t_exp,
            risk_free_rate=risk_free_rate,
            iv_cfg=iv_cfg,
            allow_stale_quotes=allow_stale_quotes,
        )
        surface_notes.extend(s_warns)
        if smile is None:
            continue

        if opt_type == OptionType.CALL:
            call_smiles.append(smile)
        else:
            put_smiles.append(smile)

        if len(smile.points) >= 2:
            try:
                sk = calculate_volatility_skew(smile)
                if opt_type == OptionType.CALL:
                    call_skews[exp] = sk
                else:
                    put_skews[exp] = sk
            except OptionsLabError:
                pass

        for pt in smile.points:
            matching_contracts = [
                e.contract for e in group if e.contract.strike_price == pt.strike_price
            ]
            if not matching_contracts:
                continue
            delta_val: Decimal | None = None
            if pt.implied_volatility > Decimal("0"):
                try:
                    greeks = calculate_bsm_contract_greeks(
                        contract=matching_contracts[0],
                        spot_price=spot_price,
                        time_to_expiration=t_exp,
                        risk_free_rate=risk_free_rate,
                        volatility=pt.implied_volatility,
                    )
                    delta_val = greeks.delta
                except OptionsLabError:
                    delta_val = None
            for contract in matching_contracts:
                iv_by_cid[contract.contract_id] = (pt.implied_volatility, delta_val)

    enriched = tuple(
        q.model_copy(
            update={
                "bsm_implied_vol": iv_by_cid[q.contract.contract_id][0],
                "bsm_delta": iv_by_cid[q.contract.contract_id][1],
            }
        )
        if q.contract.contract_id in iv_by_cid
        else q
        for q in quotes
    )

    call_surf = build_volatility_surface(call_smiles) if call_smiles else None
    put_surf = build_volatility_surface(put_smiles) if put_smiles else None
    if call_surf is None and put_surf is None and trailing_hv_20d is None:
        return enriched, None, surface_notes

    common_exps = sorted(
        {s.expiration_date for s in call_smiles} & {s.expiration_date for s in put_smiles}
    )
    c_smile_sel: VolatilitySmile | None
    p_smile_sel: VolatilitySmile | None
    if common_exps:
        front_common = common_exps[0]
        c_smile_sel = next(s for s in call_smiles if s.expiration_date == front_common)
        p_smile_sel = next(s for s in put_smiles if s.expiration_date == front_common)
        c_skew_sel = call_skews.get(front_common)
        p_skew_sel = put_skews.get(front_common)
        rr_25 = _compute_25d_risk_reversal(enriched, front_common)
    else:
        c_smile_sel = call_smiles[0] if call_smiles else None
        p_smile_sel = put_smiles[0] if put_smiles else None
        c_skew_sel = call_skews.get(call_smiles[0].expiration_date) if call_smiles else None
        p_skew_sel = put_skews.get(put_smiles[0].expiration_date) if put_smiles else None
        rr_25 = None

    atm_c = _nearest_atm_iv(c_smile_sel, spot_price) if c_smile_sel is not None else None
    atm_p = _nearest_atm_iv(p_smile_sel, spot_price) if p_smile_sel is not None else None
    atm_ref = atm_c if atm_c is not None else atm_p
    iv_hv = (
        (atm_ref - trailing_hv_20d)
        if (atm_ref is not None and trailing_hv_20d is not None)
        else None
    )

    summary = VolatilitySurfaceSummary(
        underlying_asset_id=asset.asset_id,
        spot_price=spot_price,
        currency=asset.currency,
        call_surface=call_surf,
        put_surface=put_surf,
        call_skew=c_skew_sel,
        put_skew=p_skew_sel,
        atm_iv_call=atm_c,
        atm_iv_put=atm_p,
        matched_delta_risk_reversal_25d=rr_25,
        trailing_hv_20d=trailing_hv_20d,
        iv_minus_hv_spread=iv_hv,
    )
    return enriched, summary, surface_notes


def _nearest_atm_iv(smile: VolatilitySmile, spot_price: Decimal) -> Decimal | None:
    if not smile.points or spot_price <= Decimal("0"):
        return None
    best = min(smile.points, key=lambda p: (p.strike_price - spot_price).copy_abs())
    rel_dist = (best.strike_price - spot_price).copy_abs() / spot_price
    if rel_dist > Decimal("0.20"):
        return None
    return best.implied_volatility


def _compute_25d_risk_reversal(
    enriched: Sequence[ChainContractQuote],
    target_expiry: Any,
) -> Decimal | None:
    c_cands = [
        q
        for q in enriched
        if q.contract.option_type == OptionType.CALL
        and q.contract.expiration_date == target_expiry
        and q.bsm_implied_vol is not None
        and q.bsm_delta is not None
        and Decimal("0") < q.bsm_delta < Decimal("0.5")
        and (q.bsm_delta - Decimal("0.25")).copy_abs() <= Decimal("0.15")
    ]
    p_cands = [
        q
        for q in enriched
        if q.contract.option_type == OptionType.PUT
        and q.contract.expiration_date == target_expiry
        and q.bsm_implied_vol is not None
        and q.bsm_delta is not None
        and Decimal("-0.5") < q.bsm_delta < Decimal("0")
        and (q.bsm_delta + Decimal("0.25")).copy_abs() <= Decimal("0.15")
    ]
    if not c_cands or not p_cands:
        return None
    c_25 = min(c_cands, key=lambda q: ((q.bsm_delta or Decimal("0")) - Decimal("0.25")).copy_abs())
    p_25 = min(p_cands, key=lambda q: ((q.bsm_delta or Decimal("0")) + Decimal("0.25")).copy_abs())
    assert c_25.bsm_implied_vol is not None and p_25.bsm_implied_vol is not None
    return c_25.bsm_implied_vol - p_25.bsm_implied_vol


def _evaluate_ml_artifacts(
    *,
    asset: UnderlyingAsset,
    as_of: datetime,
    freshness_config: StrategyFreshnessConfig,
    operating_mode: OperatingMode,
    regime_result: RegimeInferenceResult | None,
    forecast_outputs: Sequence[CalibratedForecastOutput] | None,
    model_versions: Mapping[str, ModelVersionRecord] | None,
    validation_reports: Mapping[str, ComprehensiveWalkForwardReport] | None,
    monitoring_reports: Mapping[str, MonitoringReport] | None,
) -> tuple[
    ForecastDistributionInput | None,
    dict[str, ModelProvenanceSummary],
    list[EpistemicOriginTag],
    list[RejectionReasonCode],
    list[str],
    list[str],
    bool,
]:
    origins: list[EpistemicOriginTag] = []
    rejects: list[RejectionReasonCode] = []
    prereqs: list[str] = []
    notes: list[str] = []
    prov_map: dict[str, ModelProvenanceSummary] = {}
    any_ml_unvalidated = False
    max_fc_age_us = freshness_config.max_forecast_age_seconds * 1_000_000
    max_mon_age_us = freshness_config.max_monitoring_age_seconds * 1_000_000

    if regime_result is not None:
        if regime_result.canonical_instrument_id != asset.asset_id:
            raise StrategyContextError(
                f"regime_result instrument '{regime_result.canonical_instrument_id}' mismatches "
                f"'{asset.asset_id}'."
            )
        if not regime_result.is_forward_filtered:
            raise StrategyContextError(
                "MarketContextEngine forbids backward-smoothed HMM regime results."
            )
        if regime_result.inference_timestamp_utc > as_of:
            raise StrategyContextError("regime_result.inference_timestamp_utc exceeds as_of_utc.")
        if regime_result.available_at_utc is not None and regime_result.available_at_utc > as_of:
            raise StrategyContextError("regime_result.available_at_utc exceeds as_of_utc.")
        age_us = _elapsed_us(as_of, regime_result.inference_timestamp_utc)
        if age_us > max_fc_age_us:
            rejects.append(RejectionReasonCode.STALE_MARKET_DATA)
            prereqs.append(
                f"Regime inference age ({Decimal(age_us) / Decimal('1000000'):.1f}s) "
                "exceeds max_forecast_age_seconds."
            )
        if regime_result.status not in (
            RegimeInferenceStatus.VALID,
            RegimeInferenceStatus.VALID_BURN_IN,
        ):
            rejects.append(RejectionReasonCode.REGIME_ABSTAINED_OR_UNCERTAIN)
            prereqs.append(f"Regime inference status is '{regime_result.status.value}'.")
        elif regime_result.is_uncertain:
            reason_txt = regime_result.uncertainty_reason or "low confidence"
            notes.append(f"Regime flagged uncertain ({reason_txt}).")
        is_reg_synth = (
            regime_result.provenance.is_synthetic_source
            or DataOrigin.SYNTHETIC in regime_result.provenance.source_data_origins
        )
        origins.append(
            EpistemicOriginTag.SYNTHETIC_TEST
            if is_reg_synth
            else EpistemicOriginTag.ML_CALIBRATED_EMPIRICAL
        )

    routed_dir: CalibratedForecastOutput | None = None
    routed_ret: CalibratedForecastOutput | None = None
    routed_vol: CalibratedForecastOutput | None = None

    if forecast_outputs:
        for fc in forecast_outputs:
            raw = fc.raw_forecast
            if raw.canonical_instrument_id != asset.asset_id:
                raise StrategyContextError(
                    f"Forecast '{raw.model_id}' instrument '{raw.canonical_instrument_id}' "
                    f"mismatches '{asset.asset_id}'."
                )
            if raw.issue_timestamp_utc > as_of:
                raise StrategyContextError(
                    f"Forecast '{raw.model_id}' issue_timestamp_utc exceeds as_of_utc."
                )
            if raw.feature_availability_cutoff_utc > as_of:
                raise StrategyContextError(
                    f"Forecast '{raw.model_id}' feature_availability_cutoff_utc exceeds as_of_utc."
                )
            if raw.provenance.training_cutoff_utc > as_of:
                raise StrategyContextError(
                    f"Forecast '{raw.model_id}' training_cutoff_utc exceeds as_of_utc."
                )
            if (
                fc.prediction_interval is not None
                and fc.prediction_interval.calibration_end_utc > as_of
            ):
                raise StrategyContextError(
                    f"Forecast '{raw.model_id}' calibration_end_utc exceeds as_of_utc."
                )
            if (
                fc.provenance.calibration_end_utc is not None
                and fc.provenance.calibration_end_utc > as_of
            ):
                raise StrategyContextError(
                    f"Forecast '{raw.model_id}' provenance.calibration_end_utc exceeds as_of_utc."
                )

            age_us = _elapsed_us(as_of, raw.issue_timestamp_utc)
            if age_us > max_fc_age_us:
                rejects.append(RejectionReasonCode.STALE_MARKET_DATA)
                prereqs.append(
                    f"Forecast '{raw.model_id}' age "
                    f"({Decimal(age_us) / Decimal('1000000'):.1f}s) "
                    "exceeds max_forecast_age_seconds."
                )

            fc_routable = True
            if raw.status != ForecastStatus.VALID:
                fc_routable = False
                any_ml_unvalidated = True
                rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                prereqs.append(f"Forecast '{raw.model_id}' status is '{raw.status.value}'.")
            if fc.calibration_status != CalibrationAvailabilityStatus.AVAILABLE:
                any_ml_unvalidated = True
                rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                prereqs.append(
                    f"Forecast '{raw.model_id}' lacks calibrated output "
                    f"(calibration_status={fc.calibration_status.value})."
                )
            if raw.prediction_unit == TargetUnit.BINARY_CLASS and fc.calibrated_probability is None:
                any_ml_unvalidated = True
                rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                prereqs.append(f"Direction forecast '{raw.model_id}' lacks calibrated_probability.")
            if raw.prediction_unit != TargetUnit.BINARY_CLASS and raw.point_prediction is None:
                fc_routable = False
                any_ml_unvalidated = True
                rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                prereqs.append(f"Forecast '{raw.model_id}' lacks point_prediction.")

            if raw.prediction_unit == TargetUnit.BINARY_CLASS:
                if routed_dir is not None:
                    raise StrategyContextError(
                        "Duplicate BINARY_CLASS direction forecast supplied."
                    )
                if fc_routable:
                    routed_dir = fc
            elif raw.prediction_unit == TargetUnit.LOG_RETURN:
                if routed_ret is not None:
                    raise StrategyContextError("Duplicate LOG_RETURN forecast supplied.")
                if fc_routable:
                    routed_ret = fc
            elif raw.prediction_unit in (
                TargetUnit.ANNUALIZED_VOLATILITY,
                TargetUnit.LOG_VARIANCE,
                TargetUnit.ANNUALIZED_VARIANCE,
            ):
                if routed_vol is not None:
                    raise StrategyContextError("Duplicate volatility/variance forecast supplied.")
                if fc_routable:
                    routed_vol = fc
            else:
                raise StrategyContextError(
                    f"Unsupported forecast TargetUnit '{raw.prediction_unit.value}'."
                )

            fc_synth = (
                fc.provenance.is_synthetic_source
                or raw.provenance.is_synthetic_source
                or DataOrigin.SYNTHETIC in raw.provenance.source_data_origins
                or (
                    fc.prediction_interval is not None
                    and (
                        fc.prediction_interval.is_synthetic_source
                        or DataOrigin.SYNTHETIC in fc.prediction_interval.source_data_origins
                    )
                )
            )
            if fc_synth:
                origins.append(EpistemicOriginTag.SYNTHETIC_TEST)

            # Verify registry, validation & monitoring governance strictly
            mv = _resolve_model_version(raw, model_versions)
            vr = _resolve_validation_report(
                raw.model_id,
                asset.asset_id,
                mv.validation_report_id if mv is not None else None,
                mv.version_id if mv is not None else None,
                validation_reports,
            )
            mr = _resolve_monitoring_report(
                raw.model_id,
                mv.version_id if mv is not None else None,
                as_of,
                monitoring_reports,
            )
            vr_synth = vr is not None and (
                vr.is_synthetic_data
                or vr.eligibility_summary.is_synthetic_source
                or DataOrigin.SYNTHETIC in vr.eligibility_summary.source_data_origins
            )
            mr_synth = mr is not None and (
                mr.is_synthetic_data or DataOrigin.SYNTHETIC in mr.source_data_origins
            )
            if vr_synth or mr_synth:
                origins.append(EpistemicOriginTag.SYNTHETIC_TEST)

            if mr is not None:
                if mr.evaluation_as_of_utc > as_of or mr.current_window_end_utc > as_of:
                    raise StrategyContextError(
                        f"MonitoringReport '{mr.report_id}' postdates as_of_utc."
                    )
                mon_age_us = _elapsed_us(as_of, mr.evaluation_as_of_utc)
                if mon_age_us > max_mon_age_us:
                    any_ml_unvalidated = True
                    notes.append(
                        f"MonitoringReport '{mr.report_id}' age "
                        f"({Decimal(mon_age_us) / Decimal('1000000'):.1f}s) exceeds "
                        "max_monitoring_age_seconds."
                    )
                    if operating_mode == OperatingMode.LIVE_ANALYTICAL:
                        rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                        prereqs.append(
                            f"MonitoringReport '{mr.report_id}' exceeds max_monitoring_age_seconds."
                        )
                if mr.overall_status == MonitoringAlertSeverity.CRITICAL:
                    any_ml_unvalidated = True
                    rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                    prereqs.append(
                        f"MonitoringReport '{mr.report_id}' is CRITICAL; live forecast blocked."
                    )
                elif mr.overall_status == MonitoringAlertSeverity.UNAVAILABLE:
                    any_ml_unvalidated = True
                    notes.append(f"MonitoringReport '{mr.report_id}' status is UNAVAILABLE.")
                    if operating_mode == OperatingMode.LIVE_ANALYTICAL:
                        rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                        prereqs.append(
                            f"MonitoringReport '{mr.report_id}' is UNAVAILABLE in live mode."
                        )

            if mv is not None:
                if mv.training_cutoff_utc > as_of:
                    raise StrategyContextError(
                        f"ModelVersionRecord '{mv.model_id}:{mv.version_id}' "
                        "training_cutoff_utc exceeds as_of_utc."
                    )
                if mv.label_availability_cutoff_utc > as_of:
                    raise StrategyContextError(
                        f"ModelVersionRecord '{mv.model_id}:{mv.version_id}' "
                        "label_availability_cutoff_utc exceeds as_of_utc."
                    )
                manifest_synth = any(m.is_synthetic_source for m in mv.artifact_manifests)
                is_synth = (
                    mv.is_synthetic_data
                    or DataOrigin.SYNTHETIC in mv.source_data_origins
                    or manifest_synth
                    or fc_synth
                    or vr_synth
                    or mr_synth
                )
                if is_synth:
                    origins.append(EpistemicOriginTag.SYNTHETIC_TEST)
                else:
                    origins.append(EpistemicOriginTag.ML_CALIBRATED_EMPIRICAL)

                v_verdict = vr.verdict if vr is not None else mv.validation_verdict
                v_emp = (
                    vr.empirical_validation_status
                    if vr is not None
                    else mv.empirical_validation_status
                )
                if is_synth and (
                    v_verdict == ValidationVerdict.PASS
                    or v_emp == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
                ):
                    raise StrategyDataProvenanceError(
                        f"Synthetic provenance for '{mv.model_id}:{mv.version_id}' conflicts with "
                        "non-synthetic validation verdict or empirical status."
                    )
                if mv.lifecycle_state != ModelLifecycleState.PROMOTED:
                    any_ml_unvalidated = True
                    notes.append(
                        f"Model '{mv.model_id}:{mv.version_id}' "
                        f"lifecycle={mv.lifecycle_state.value} (not PROMOTED)."
                    )
                    if operating_mode == OperatingMode.LIVE_ANALYTICAL:
                        rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)
                if (
                    vr is None
                    or vr.verdict != ValidationVerdict.PASS
                    or vr.empirical_validation_status
                    != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
                    or vr_synth
                ):
                    any_ml_unvalidated = True
                    notes.append(
                        f"Model '{mv.model_id}:{mv.version_id}' lacks verified non-synthetic PASS "
                        "ComprehensiveWalkForwardReport."
                    )
                    if operating_mode == OperatingMode.LIVE_ANALYTICAL:
                        rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)

                combined_origins = tuple(
                    sorted(
                        set(mv.source_data_origins)
                        | ({DataOrigin.SYNTHETIC} if is_synth else set()),
                        key=lambda o: o.value,
                    )
                )
                prov_map[raw.target_id] = ModelProvenanceSummary(
                    target_key=raw.target_id,
                    model_id=mv.model_id,
                    version_id=mv.version_id,
                    lifecycle_state=mv.lifecycle_state,
                    is_synthetic_data=is_synth,
                    source_data_origins=combined_origins,
                    validation_report_id=vr.evaluation_id
                    if vr is not None
                    else mv.validation_report_id,
                    validation_verdict=v_verdict,
                    empirical_status=v_emp,
                    monitoring_report_id=mr.report_id if mr is not None else None,
                    monitoring_status=mr.overall_status if mr is not None else None,
                    monitoring_as_of_utc=mr.evaluation_as_of_utc if mr is not None else None,
                )
            else:
                any_ml_unvalidated = True
                if vr is not None and (
                    vr.verdict != ValidationVerdict.PASS
                    or vr.empirical_validation_status
                    != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
                    or vr_synth
                ):
                    notes.append(f"ValidationReport '{vr.evaluation_id}' lacks non-synthetic PASS.")
                notes.append(
                    f"Forecast '{raw.model_id}:{raw.model_version}' supplied without "
                    "ModelVersionRecord provenance; empirical validation unconfirmed."
                )
                if operating_mode == OperatingMode.LIVE_ANALYTICAL:
                    rejects.append(RejectionReasonCode.UNVALIDATED_ML_FORECAST)

    routed_box = (
        ForecastDistributionInput(
            direction_forecast=routed_dir,
            return_forecast=routed_ret,
            volatility_forecast=routed_vol,
        )
        if any(x is not None for x in (routed_dir, routed_ret, routed_vol))
        else None
    )
    return routed_box, prov_map, origins, rejects, prereqs, notes, any_ml_unvalidated


def _resolve_model_version(
    raw: Any,
    model_versions: Mapping[str, ModelVersionRecord] | None,
) -> ModelVersionRecord | None:
    if not model_versions:
        return None
    direct_key = model_versions.get(raw.model_id)
    if direct_key is not None and direct_key.model_id != raw.model_id:
        raise StrategyDataProvenanceError(
            f"model_versions['{raw.model_id}'] points to mismatched model_id "
            f"'{direct_key.model_id}'."
        )
    same_id = [mv for mv in model_versions.values() if mv.model_id == raw.model_id]
    if not same_id:
        return None

    exact_ver = [mv for mv in same_id if mv.version_id == raw.model_version]
    if len(exact_ver) == 1:
        matched = exact_ver[0]
    elif len(exact_ver) > 1:
        raise StrategyDataProvenanceError(
            f"Ambiguous ModelVersionRecord matches for '{raw.model_id}:{raw.model_version}'."
        )
    else:
        cfg_ver = [
            mv for mv in same_id if mv.model_config_snapshot.model_version == raw.model_version
        ]
        if len(cfg_ver) == 1:
            matched = cfg_ver[0]
        elif len(cfg_ver) > 1:
            raise StrategyDataProvenanceError(
                f"Ambiguous ModelVersionRecord matches for '{raw.model_id}:{raw.model_version}'."
            )
        else:
            raise StrategyDataProvenanceError(
                f"No ModelVersionRecord matching '{raw.model_id}:{raw.model_version}' found."
            )

    if matched.model_family != raw.model_family:
        raise StrategyDataProvenanceError(
            f"ModelVersionRecord '{matched.model_id}:{matched.version_id}' model_family "
            f"'{matched.model_family.value}' conflicts with forecast '{raw.model_family.value}'."
        )
    if matched.primary_artifact_id != raw.artifact_id:
        raise StrategyDataProvenanceError(
            f"ModelVersionRecord '{matched.model_id}:{matched.version_id}' primary_artifact_id "
            f"'{matched.primary_artifact_id}' conflicts with forecast artifact_id "
            f"'{raw.artifact_id}'."
        )
    target_spec = matched.model_config_snapshot.target_spec
    if target_spec.target_id != raw.target_id or target_spec.unit != raw.prediction_unit:
        raise StrategyDataProvenanceError(
            f"ModelVersionRecord '{matched.model_id}:{matched.version_id}' target_spec "
            f"('{target_spec.target_id}', '{target_spec.unit.value}') conflicts with forecast "
            f"('{raw.target_id}', '{raw.prediction_unit.value}')."
        )
    return matched


def _resolve_validation_report(
    model_id: str,
    asset_id: str,
    report_id: str | None,
    version_id: str | None,
    validation_reports: Mapping[str, ComprehensiveWalkForwardReport] | None,
) -> ComprehensiveWalkForwardReport | None:
    if not validation_reports:
        return None
    rep: ComprehensiveWalkForwardReport | None = None
    if report_id is not None:
        if report_id in validation_reports:
            rep = validation_reports[report_id]
        else:
            for cand in validation_reports.values():
                if cand.evaluation_id == report_id or (
                    version_id is not None
                    and report_id == f"valrep_{cand.evaluation_id}_{version_id}"
                ):
                    rep = cand
                    break
        if (
            rep is not None
            and model_id not in rep.fold_records_by_model
            and model_id not in rep.aggregations_by_model
        ):
            raise StrategyDataProvenanceError(
                f"ValidationReport '{report_id}' does not cover model_id '{model_id}'."
            )
    if rep is None:
        rep = validation_reports.get(model_id)
        if (
            rep is not None
            and model_id not in rep.fold_records_by_model
            and model_id not in rep.aggregations_by_model
        ):
            raise StrategyDataProvenanceError(
                f"ValidationReport '{rep.evaluation_id}' does not cover model_id '{model_id}'."
            )
    if rep is not None and rep.canonical_instrument_id != asset_id:
        raise StrategyDataProvenanceError(
            f"ValidationReport '{rep.evaluation_id}' instrument "
            f"'{rep.canonical_instrument_id}' mismatches '{asset_id}'."
        )
    return rep


def _resolve_monitoring_report(
    model_id: str,
    version_id: str | None,
    as_of: datetime,
    monitoring_reports: Mapping[str, MonitoringReport] | None,
) -> MonitoringReport | None:
    if not monitoring_reports:
        return None
    candidates = [
        mr
        for mr in monitoring_reports.values()
        if mr.model_id == model_id and (version_id is None or mr.model_version_id == version_id)
    ]
    if not candidates:
        direct = monitoring_reports.get(model_id)
        if direct is not None:
            if direct.model_id != model_id or (
                version_id is not None and direct.model_version_id != version_id
            ):
                raise StrategyDataProvenanceError(
                    f"monitoring_reports['{model_id}'] mismatches expected model/version."
                )
            return direct
        return None
    causal = [
        mr
        for mr in candidates
        if mr.evaluation_as_of_utc <= as_of and mr.current_window_end_utc <= as_of
    ]
    if causal:
        return max(causal, key=lambda mr: (mr.evaluation_as_of_utc, mr.report_id))
    return max(candidates, key=lambda mr: (mr.evaluation_as_of_utc, mr.report_id))


def build_market_context(
    underlying_quote: UnderlyingQuote | HistoricalUnderlyingObservation | None,
    option_chain: OptionChainSnapshot | HistoricalOptionChainSnapshot | None = None,
    *,
    as_of_utc: datetime,
    risk_free_rate: Decimal | int | str,
    freshness_config: StrategyFreshnessConfig,
    operating_mode: OperatingMode,
    underlying_asset: UnderlyingAsset | None = None,
    market_data_origin: DataOrigin | None = None,
    historical_bars: HistoricalOHLCVSeries | Sequence[HistoricalPriceBar] | None = None,
    option_contracts: Mapping[str, OptionContract] | None = None,
    historical_contracts: Mapping[str, HistoricalOptionContract] | None = None,
    settlement_types_by_contract: Mapping[str, SettlementType] | None = None,
    regime_result: RegimeInferenceResult | None = None,
    forecast_outputs: Sequence[CalibratedForecastOutput] | None = None,
    model_versions: Mapping[str, ModelVersionRecord] | None = None,
    validation_reports: Mapping[str, ComprehensiveWalkForwardReport] | None = None,
    monitoring_reports: Mapping[str, MonitoringReport] | None = None,
    instrument_registry: InstrumentRegistry | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
    context_id: str | None = None,
    fail_on_ineligible: bool = False,
) -> tuple[MarketContextSnapshot, ChainQuoteUniverse | None]:
    """Construct a deterministic, provenance-verified MarketContextSnapshot & ChainQuoteUniverse."""
    as_of = validate_utc_timestamp(as_of_utc, "as_of_utc")
    rate = coerce_strict_decimal(risk_free_rate, "risk_free_rate")
    if not isinstance(freshness_config, StrategyFreshnessConfig):
        raise StrategyValidationError("freshness_config must be StrategyFreshnessConfig.")
    if isinstance(operating_mode, OperatingMode):
        mode = operating_mode
    elif isinstance(operating_mode, str):
        try:
            mode = OperatingMode(operating_mode.strip().upper())
        except ValueError as exc:
            raise StrategyValidationError(f"Invalid operating_mode '{operating_mode}'.") from exc
    else:
        raise StrategyValidationError("operating_mode must be OperatingMode.")
    if market_data_origin is not None and not isinstance(market_data_origin, DataOrigin):
        raise StrategyValidationError("market_data_origin must be DataOrigin or None.")
    if calendar is not None and not isinstance(calendar, HistoricalExchangeCalendar):
        raise StrategyValidationError("calendar must be HistoricalExchangeCalendar or None.")

    asset, u_quote, sess_stat, u_obs_ts, u_avail_ts, u_origin = _extract_underlying_state(
        underlying_quote,
        as_of=as_of,
        underlying_asset=underlying_asset,
        explicit_origin=market_data_origin,
    )
    spot_price = u_quote.mid_price if u_quote.mid_price is not None else u_quote.last_price
    if spot_price is None or spot_price <= Decimal("0"):
        raise StrategyContextError("Underlying quote lacks positive price/mid_price.")

    all_origins: list[EpistemicOriginTag] = [u_origin]
    rejections: list[RejectionReasonCode] = []
    prereqs: list[str] = []
    ev_notes: list[str] = []

    try:
        freshness_config.underlying_staleness.validate_quote(u_quote, reference_timestamp=as_of)
    except DomainValidationError as exc:
        rejections.append(RejectionReasonCode.STALE_MARKET_DATA)
        prereqs.append(f"Underlying quote freshness/quality failed: {exc}")

    session_blocked = False
    if sess_stat in (
        TradingSessionStatus.HALTED,
        TradingSessionStatus.UNKNOWN,
    ) or (
        mode == OperatingMode.LIVE_ANALYTICAL
        and freshness_config.require_regular_session_for_live
        and sess_stat != TradingSessionStatus.REGULAR
    ):
        session_blocked = True
        rejections.append(RejectionReasonCode.STALE_MARKET_DATA)
        prereqs.append(f"Market session status is '{sess_stat.value}'.")

    if calendar is not None:
        try:
            cal_date = calendar.local_date(as_of)
            cal_trading = calendar.is_trading_day(cal_date, known_as_of_utc=as_of)
            cal_status = calendar.session_status_at(as_of, known_as_of_utc=as_of)
            if not cal_trading and sess_stat == TradingSessionStatus.REGULAR:
                session_blocked = True
                rejections.append(RejectionReasonCode.STALE_MARKET_DATA)
                prereqs.append(
                    f"Calendar marks {cal_date.isoformat()} non-trading despite REGULAR session."
                )
            elif (
                mode == OperatingMode.LIVE_ANALYTICAL
                and freshness_config.require_regular_session_for_live
                and cal_status != TradingSessionStatus.REGULAR
            ):
                session_blocked = True
                rejections.append(RejectionReasonCode.STALE_MARKET_DATA)
                prereqs.append(
                    f"Exchange calendar session at as_of_utc is '{cal_status.value}' "
                    "(requires REGULAR in LIVE_ANALYTICAL mode)."
                )
        except DomainValidationError as exc:
            ev_notes.append(f"Calendar check skipped at as_of_utc: {exc}")

    if (
        mode == OperatingMode.LIVE_ANALYTICAL
        and freshness_config.require_two_sided_l1_for_live
        and u_origin != EpistemicOriginTag.OBSERVED_L1
    ):
        rejections.append(RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY)
        prereqs.append(
            f"LIVE_ANALYTICAL mode requires two-sided OBSERVED_L1 underlying quote "
            f"(got {u_origin.value})."
        )

    trailing_hv, hv_origins, hv_notes = _compute_trailing_hv(
        historical_bars,
        asset=asset,
        as_of=as_of,
        explicit_origin=market_data_origin,
    )
    all_origins.extend(hv_origins)
    ev_notes.extend(hv_notes[:8])
    if len(hv_notes) > 8:
        extra_hv_notes = len(hv_notes) - 8
        ev_notes.append(
            f"... ({extra_hv_notes} additional historical-bar diagnostic note(s) suppressed)."
        )

    chain_universe: ChainQuoteUniverse | None = None
    vol_summary: VolatilitySurfaceSummary | None = None
    chain_digest: str | None = None
    obs_timestamps = [u_obs_ts]
    avail_timestamps = [u_avail_ts]
    chain_missing = option_chain is None
    chain_blocked = False
    chain_stale = False

    if option_chain is not None:
        raw_quotes, c_val_ts, c_ret_ts, c_origins, all_failed_q, q_warns = (
            _to_chain_contract_quotes(
                option_chain,
                asset=asset,
                spot_price=spot_price,
                as_of=as_of,
                chain_policy=freshness_config.chain_staleness,
                explicit_origin=market_data_origin,
                option_contracts=option_contracts,
                historical_contracts=historical_contracts,
                settlement_types_by_contract=settlement_types_by_contract,
                instrument_registry=instrument_registry,
            )
        )
        all_origins.extend(c_origins)
        obs_timestamps.append(c_val_ts)
        avail_timestamps.append(c_ret_ts)
        ev_notes.extend(q_warns[:8])
        if len(q_warns) > 8:
            ev_notes.append(
                f"... ({len(q_warns) - 8} additional option-quote quality warning(s) suppressed)."
            )

        chain_val_age_us = _elapsed_us(as_of, c_val_ts)
        max_chain_age_us = freshness_config.chain_staleness.max_quote_age_seconds * Decimal(
            "1000000"
        )
        if (
            not freshness_config.chain_staleness.allow_stale_quotes
            and Decimal(chain_val_age_us) > max_chain_age_us
        ):
            chain_stale = True
            chain_blocked = True
            rejections.append(RejectionReasonCode.STALE_MARKET_DATA)
            prereqs.append(
                f"Option chain valuation_timestamp age "
                f"({Decimal(chain_val_age_us) / Decimal('1000000'):.1f}s) exceeds "
                "chain_staleness.max_quote_age_seconds."
            )

        enriched_quotes, vol_summary, surf_notes = _enrich_surface_and_greeks(
            raw_quotes,
            asset=asset,
            spot_price=spot_price,
            valuation_ts=c_val_ts,
            risk_free_rate=rate,
            trailing_hv_20d=trailing_hv,
            allow_stale_quotes=freshness_config.chain_staleness.allow_stale_quotes,
            calendar=calendar,
        )
        ev_notes.extend(surf_notes[:8])
        if len(surf_notes) > 8:
            extra_notes = len(surf_notes) - 8
            ev_notes.append(
                f"... ({extra_notes} additional smile/surface diagnostic note(s) suppressed)."
            )
        if vol_summary is not None:
            all_origins.append(EpistemicOriginTag.DERIVED_ANALYTICS)

        sorted_enriched = tuple(
            sorted(
                enriched_quotes,
                key=lambda q: (
                    q.contract.expiration_date,
                    q.contract.option_type.value,
                    q.contract.strike_price,
                    q.contract.contract_id,
                ),
            )
        )
        u_payload = {
            "asset_id": asset.asset_id,
            "currency": asset.currency,
            "val_ts": c_val_ts.astimezone(UTC).isoformat(),
            "ret_ts": c_ret_ts.astimezone(UTC).isoformat(),
            "rate": rate,
            "entries": [
                {
                    "contract_id": q.contract.contract_id,
                    "option_type": q.contract.option_type.value,
                    "strike_price": q.contract.strike_price,
                    "expiration_date": q.contract.expiration_date,
                    "exercise_style": q.contract.exercise_style.value,
                    "settlement_type": (
                        q.contract.settlement_type.value
                        if q.contract.settlement_type is not None
                        else None
                    ),
                    "multiplier": q.contract.multiplier,
                    "bid": q.historical_quote.bid,
                    "ask": q.historical_quote.ask,
                    "last_price": q.historical_quote.last_price,
                    "closing_settlement_price": q.historical_quote.closing_settlement_price,
                    "volume": q.historical_quote.volume,
                    "open_interest": q.historical_quote.open_interest,
                    "observed_iv": q.historical_quote.observed_implied_volatility,
                    "quote_ts": q.historical_quote.quote_timestamp_utc.astimezone(UTC).isoformat(),
                    "obs_ts": q.historical_quote.observation_timestamp_utc.astimezone(
                        UTC
                    ).isoformat(),
                    "avail_ts": q.historical_quote.available_at_utc.astimezone(UTC).isoformat(),
                    "source": q.historical_quote.provenance.source,
                    "data_origin": q.historical_quote.provenance.data_origin.value,
                    "quote_grade": q.quote_grade.value,
                    "data_quality": q.data_quality.value,
                    "bsm_implied_vol": q.bsm_implied_vol,
                    "bsm_delta": q.bsm_delta,
                }
                for q in sorted_enriched
            ],
        }
        chain_digest = compute_strategy_sha256(u_payload)
        chain_universe = ChainQuoteUniverse(
            underlying_asset=asset,
            valuation_timestamp=c_val_ts,
            retrieved_at=c_ret_ts,
            risk_free_rate=rate,
            entries=sorted_enriched,
            universe_checksum_sha256=chain_digest,
        )
        if all_failed_q:
            chain_stale = True
            chain_blocked = True
            rejections.append(RejectionReasonCode.STALE_MARKET_DATA)
            prereqs.append("All option-chain quotes failed freshness or quality validation.")
        elif (
            mode == OperatingMode.LIVE_ANALYTICAL
            and freshness_config.require_two_sided_l1_for_live
            and not any(
                q.quote_grade == HistoricalDataGrade.GOLD
                and q.historical_quote.provenance.data_origin == DataOrigin.OBSERVED
                for q in sorted_enriched
            )
        ):
            chain_blocked = True
            rejections.append(RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY)
            prereqs.append("LIVE_ANALYTICAL mode requires >= 1 two-sided OBSERVED_L1 option quote.")
    else:
        prereqs.append("OptionChainSnapshot is absent; option strategy evaluation disabled.")

    (
        routed_forecasts,
        prov_by_target,
        ml_origins,
        ml_rejects,
        ml_prereqs,
        ml_notes,
        ml_unvalidated,
    ) = _evaluate_ml_artifacts(
        asset=asset,
        as_of=as_of,
        freshness_config=freshness_config,
        operating_mode=mode,
        regime_result=regime_result,
        forecast_outputs=forecast_outputs,
        model_versions=model_versions,
        validation_reports=validation_reports,
        monitoring_reports=monitoring_reports,
    )
    all_origins.extend(ml_origins)
    rejections.extend(ml_rejects)
    prereqs.extend(ml_prereqs)
    ev_notes.extend(ml_notes)

    is_synthetic = EpistemicOriginTag.SYNTHETIC_TEST in all_origins or any(
        m.is_synthetic_data for m in prov_by_target.values()
    )
    if mode == OperatingMode.LIVE_ANALYTICAL and is_synthetic:
        raise StrategyDataProvenanceError(
            "LIVE_ANALYTICAL mode strictly rejects SYNTHETIC market data or synthetic ML models."
        )

    if is_synthetic:
        overall_emp = EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
    elif prov_by_target and all(
        m.empirical_status == EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        and m.validation_verdict == ValidationVerdict.PASS
        and m.monitoring_status
        not in (MonitoringAlertSeverity.CRITICAL, MonitoringAlertSeverity.UNAVAILABLE)
        for m in prov_by_target.values()
    ):
        overall_emp = EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
    else:
        overall_emp = EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING

    latest_obs = max(obs_timestamps)
    latest_avail = max(avail_timestamps)
    staleness_us = max(0, _elapsed_us(as_of, min(obs_timestamps)))
    staleness_sec = Decimal(staleness_us) / Decimal("1000000")

    dedup_origins = tuple(sorted(set(all_origins), key=lambda o: o.value))
    attestation = ProvenanceAttestation(
        data_origins=dedup_origins,
        is_synthetic=is_synthetic,
        empirical_validation_status=overall_emp,
        model_provenance_by_target=prov_by_target,
        observed_at_utc=latest_obs,
        available_at_utc=latest_avail,
        as_of_utc=as_of,
        staleness_seconds=staleness_sec,
        is_live_trading_authorized=False,
    )

    if session_blocked:
        c_status = MarketContextStatus.BLOCKED_SESSION_HALTED
    elif chain_missing:
        c_status = MarketContextStatus.BLOCKED_MISSING_CHAIN
    elif chain_stale or RejectionReasonCode.STALE_MARKET_DATA in rejections:
        c_status = MarketContextStatus.BLOCKED_STALE_DATA
    elif (
        chain_blocked
        or RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY in rejections
        or RejectionReasonCode.REGIME_ABSTAINED_OR_UNCERTAIN in rejections
        or RejectionReasonCode.UNVALIDATED_ML_FORECAST in rejections
        or (ml_unvalidated and mode == OperatingMode.LIVE_ANALYTICAL)
    ):
        c_status = MarketContextStatus.DEGRADED_FALLBACK_ONLY
    elif is_synthetic:
        c_status = MarketContextStatus.VALID_SYNTHETIC_RESEARCH
    else:
        c_status = MarketContextStatus.VALID_OBSERVED

    dedup_rejects = tuple(sorted(set(rejections), key=lambda r: r.value))
    eligible_gen = len(dedup_rejects) == 0 and c_status in (
        MarketContextStatus.VALID_OBSERVED,
        MarketContextStatus.VALID_SYNTHETIC_RESEARCH,
    )
    eligible_live = (
        eligible_gen
        and mode == OperatingMode.LIVE_ANALYTICAL
        and not is_synthetic
        and not ml_unvalidated
        and c_status == MarketContextStatus.VALID_OBSERVED
        and u_quote.quality_status == DataQualityStatus.VALID
    )

    eligibility = RecommendationEligibilityResult(
        is_eligible_for_recommendation_generation=eligible_gen,
        is_eligible_for_live_mode=eligible_live,
        research_only=True,
        live_trading_authorized=False,
        rejection_reasons=dedup_rejects,
        missing_prerequisites=tuple(prereqs),
        model_evidence_notes=tuple(ev_notes),
    )

    cid_final = context_id or (
        "ctx_"
        + compute_strategy_sha256(
            {
                "asset": asset.asset_id,
                "as_of": as_of.astimezone(UTC).isoformat(),
                "mode": mode.value,
                "spot": spot_price,
                "rate": rate,
                "status": c_status.value,
                "chain": chain_digest,
            }
        )[:16]
    )
    ctx_chk = compute_strategy_sha256(
        {
            "schema_version": STRATEGY_SCHEMA_VERSION,
            "context_id": cid_final,
            "as_of_utc": as_of.astimezone(UTC).isoformat(),
            "observed_at_utc": latest_obs.astimezone(UTC).isoformat(),
            "available_at_utc": latest_avail.astimezone(UTC).isoformat(),
            "operating_mode": mode.value,
            "underlying_asset": asset.model_dump(mode="json"),
            "spot_price": spot_price,
            "risk_free_rate": rate,
            "session_status": sess_stat.value,
            "underlying_quality_status": u_quote.quality_status.value,
            "option_chain_digest_sha256": chain_digest,
            "volatility_summary": (
                vol_summary.model_dump(mode="json") if vol_summary is not None else None
            ),
            "regime_result": (
                regime_result.model_dump(mode="json") if regime_result is not None else None
            ),
            "forecasts": (
                routed_forecasts.model_dump(mode="json") if routed_forecasts is not None else None
            ),
            "context_status": c_status.value,
            "eligibility": eligibility.model_dump(mode="json"),
            "provenance": attestation.model_dump(mode="json"),
        }
    )

    snapshot = MarketContextSnapshot(
        context_id=cid_final,
        as_of_utc=as_of,
        observed_at_utc=latest_obs,
        available_at_utc=latest_avail,
        operating_mode=mode,
        underlying_asset=asset,
        spot_price=spot_price,
        risk_free_rate=rate,
        session_status=sess_stat,
        underlying_quality_status=u_quote.quality_status,
        option_chain_digest_sha256=chain_digest,
        volatility_summary=vol_summary,
        regime_result=regime_result,
        forecasts=routed_forecasts,
        context_status=c_status,
        eligibility=eligibility,
        provenance=attestation,
        context_checksum_sha256=ctx_chk,
    )

    if fail_on_ineligible and not eligibility.is_eligible_for_recommendation_generation:
        if RejectionReasonCode.STALE_MARKET_DATA in dedup_rejects:
            raise StrategyStaleDataError("; ".join(prereqs) or "Market data stale or unavailable.")
        raise StrategyContextError(
            "; ".join(prereqs) or f"MarketContext ineligible ({c_status.value})."
        )

    return snapshot, chain_universe

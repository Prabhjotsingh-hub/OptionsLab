"""Market-data adapter converting historical OHLCV and FX series into aligned factor returns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import time

from core.covariance import align_risk_factor_observations
from core.enums import AlignmentPolicy, RiskFactorType
from core.exceptions import CurrencyMismatchError, RiskConsistencyError, RiskValidationError
from core.models.covariance import (
    AlignedFactorReturns,
    RiskFactorKey,
    RiskFactorObservation,
    RiskFactorObservationSeries,
)
from core.models.market_data import HistoricalOHLCVSeries
from core.models.portfolio import FxRateQuote, _validate_strict_bool
from core.validators import validate_currency_code, validate_non_blank_text

__all__ = [
    "align_market_data_risk_factors",
    "fx_quotes_to_risk_factor_series",
    "ohlcv_series_to_risk_factor_series",
]


def ohlcv_series_to_risk_factor_series(
    series: HistoricalOHLCVSeries,
    *,
    use_adjusted_close: bool = False,
    target_id: str | None = None,
    trading_timezone: str | None = None,
    include_quote_currency: bool = True,
) -> RiskFactorObservationSeries:
    """Convert `HistoricalOHLCVSeries` into a `SPOT_LOG_RETURN` `RiskFactorObservationSeries`.

    Uses `HistoricalOHLCVSeries.to_price_observations(use_adjusted_close=...)` so missing
    `adjusted_close` values never silently fall back to raw `close`, while preserving every
    bar's `DataQualityStatus` without masking stale or suspect data.
    """
    if not isinstance(series, HistoricalOHLCVSeries):
        raise RiskValidationError("series must be a HistoricalOHLCVSeries instance.")
    use_adj = _validate_strict_bool(use_adjusted_close, "use_adjusted_close")
    include_ccy = _validate_strict_bool(include_quote_currency, "include_quote_currency")

    eff_target = (
        validate_non_blank_text(target_id, "target_id")
        if target_id is not None
        else series.asset.asset_id
    )

    price_observations = series.to_price_observations(use_adjusted_close=use_adj)
    observations = tuple(
        RiskFactorObservation(
            observed_at=price_obs.observed_at,
            value=price_obs.price,
            quality_status=bar.quality_status,
        )
        for price_obs, bar in zip(price_observations, series.bars, strict=True)
    )

    factor_key = RiskFactorKey(
        factor_type=RiskFactorType.SPOT_LOG_RETURN,
        target_id=eff_target,
        quote_currency=series.asset.currency if include_ccy else None,
    )
    return RiskFactorObservationSeries(
        factor_key=factor_key,
        observations=observations,
        trading_timezone=trading_timezone,
        source=series.source,
    )


def fx_quotes_to_risk_factor_series(
    fx_quotes: Sequence[FxRateQuote],
    *,
    portfolio_base_currency: str,
    target_currency: str | None = None,
    trading_timezone: str | None = None,
    source: str | None = None,
) -> RiskFactorObservationSeries:
    """Convert chronological `FxRateQuote` items into an `FX_LOG_RETURN` observation series.

    Enforces exact `<FOREIGN>/<PORTFOLIO_BASE>` quote direction (`quote_currency` units per 1
    `base_currency`); inverted or mixed currency pairs raise `CurrencyMismatchError` without
    silent inversion.
    """
    if not isinstance(fx_quotes, Sequence) or isinstance(fx_quotes, (str, bytes, bytearray)):
        raise RiskValidationError("fx_quotes must be a non-string sequence of FxRateQuote.")
    if len(fx_quotes) < 2:
        raise RiskValidationError(
            f"fx_quotes_to_risk_factor_series requires >= 2 quotes; received {len(fx_quotes)}."
        )

    base_ccy = validate_currency_code(portfolio_base_currency, "portfolio_base_currency")
    expected_target = (
        validate_currency_code(target_currency, "target_currency")
        if target_currency is not None
        else None
    )

    first_quote = fx_quotes[0]
    if not isinstance(first_quote, FxRateQuote):
        raise RiskValidationError(
            f"fx_quotes[0] must be an FxRateQuote instance; received {type(first_quote).__name__}."
        )

    foreign_ccy = first_quote.base_currency
    if expected_target is not None and foreign_ccy != expected_target:
        raise CurrencyMismatchError(
            f"fx_quotes[0].base_currency '{foreign_ccy}' does not match expected target_currency "
            f"'{expected_target}'."
        )
    if first_quote.quote_currency != base_ccy:
        raise CurrencyMismatchError(
            f"FX quote '{first_quote.pair_code}' does not quote units of "
            f"portfolio_base_currency '{base_ccy}' per 1 unit of foreign currency; "
            "inverted FX quotes are not silently reversed."
        )
    if foreign_ccy == base_ccy:
        raise RiskConsistencyError(
            f"Self-currency FX quote '{foreign_ccy}/{base_ccy}' "
            "cannot form an FX_LOG_RETURN factor."
        )

    obs_list: list[RiskFactorObservation] = []
    sources_seen: set[str] = set()
    for idx, quote in enumerate(fx_quotes):
        if not isinstance(quote, FxRateQuote):
            raise RiskValidationError(
                f"fx_quotes[{idx}] must be an FxRateQuote instance; "
                f"received {type(quote).__name__}."
            )
        if quote.base_currency != foreign_ccy or quote.quote_currency != base_ccy:
            raise CurrencyMismatchError(
                f"fx_quotes[{idx}] pair '{quote.pair_code}' is inconsistent with required pair "
                f"'{foreign_ccy}/{base_ccy}'."
            )
        sources_seen.add(quote.source)
        obs_list.append(
            RiskFactorObservation(
                observed_at=quote.as_of,
                value=quote.rate,
                quality_status=quote.quality_status,
            )
        )

    if source is not None:
        eff_source = validate_non_blank_text(source, "source")
    elif len(sources_seen) == 1:
        eff_source = next(iter(sources_seen))
    else:
        raise RiskConsistencyError(
            "fx_quotes contain mixed quote sources; pass an explicit source or uniform FX quotes."
        )

    factor_key = RiskFactorKey(
        factor_type=RiskFactorType.FX_LOG_RETURN,
        target_id=foreign_ccy,
        quote_currency=base_ccy,
    )
    return RiskFactorObservationSeries(
        factor_key=factor_key,
        observations=tuple(obs_list),
        trading_timezone=trading_timezone,
        source=eff_source,
    )


def align_market_data_risk_factors(
    *,
    ohlcv_series: Sequence[HistoricalOHLCVSeries] = (),
    fx_quote_series: Sequence[Sequence[FxRateQuote]] = (),
    additional_factor_series: Sequence[RiskFactorObservationSeries] = (),
    portfolio_base_currency: str | None = None,
    use_adjusted_close: bool = False,
    series_timezones: Mapping[str, str] | None = None,
    policy: AlignmentPolicy = AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
    cutoff_time_utc: time | None = None,
    allow_stale_quotes: bool = False,
    max_calendar_gap_days: int | None = None,
) -> AlignedFactorReturns:
    """Convert market-data OHLCV/FX histories and align all factors into `AlignedFactorReturns`.

    Delegates temporal alignment and return transformation directly to
    `core.covariance.align_risk_factor_observations`.
    """
    use_adj = _validate_strict_bool(use_adjusted_close, "use_adjusted_close")
    if series_timezones is None:
        tz_map: Mapping[str, str] = {}
    elif isinstance(series_timezones, Mapping):
        tz_map = series_timezones
    else:
        raise RiskValidationError("series_timezones must be a mapping or None.")

    if isinstance(ohlcv_series, (str, bytes, bytearray)) or not isinstance(ohlcv_series, Sequence):
        raise RiskValidationError("ohlcv_series must be a non-string sequence.")
    if isinstance(fx_quote_series, (str, bytes, bytearray)) or not isinstance(
        fx_quote_series, Sequence
    ):
        raise RiskValidationError("fx_quote_series must be a non-string sequence.")
    if isinstance(additional_factor_series, (str, bytes, bytearray)) or not isinstance(
        additional_factor_series, Sequence
    ):
        raise RiskValidationError("additional_factor_series must be a non-string sequence.")

    if fx_quote_series and portfolio_base_currency is None:
        raise RiskValidationError(
            "portfolio_base_currency is required when fx_quote_series are supplied."
        )

    combined: list[RiskFactorObservationSeries] = []
    for item in ohlcv_series:
        if not isinstance(item, HistoricalOHLCVSeries):
            raise RiskValidationError("ohlcv_series items must be HistoricalOHLCVSeries instances.")
        tz = tz_map.get(item.asset.asset_id)
        combined.append(
            ohlcv_series_to_risk_factor_series(
                item,
                use_adjusted_close=use_adj,
                trading_timezone=tz,
            )
        )

    if fx_quote_series:
        assert portfolio_base_currency is not None
        for quotes in fx_quote_series:
            if (
                not isinstance(quotes, Sequence)
                or isinstance(quotes, (str, bytes, bytearray))
                or not quotes
            ):
                raise RiskValidationError(
                    "Each entry in fx_quote_series must be a non-empty sequence."
                )
            first = quotes[0]
            if not isinstance(first, FxRateQuote):
                raise RiskValidationError(
                    "fx_quote_series entries must contain FxRateQuote instances."
                )
            tz = tz_map.get(first.pair_code) or tz_map.get(first.base_currency)
            combined.append(
                fx_quotes_to_risk_factor_series(
                    quotes,
                    portfolio_base_currency=portfolio_base_currency,
                    trading_timezone=tz,
                )
            )

    for extra in additional_factor_series:
        if not isinstance(extra, RiskFactorObservationSeries):
            raise RiskValidationError(
                "additional_factor_series items must be RiskFactorObservationSeries instances."
            )
        combined.append(extra)

    return align_risk_factor_observations(
        combined,
        policy=policy,
        cutoff_time_utc=cutoff_time_utc,
        allow_stale_quotes=allow_stale_quotes,
        max_calendar_gap_days=max_calendar_gap_days,
    )

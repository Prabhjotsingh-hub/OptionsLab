"""Causal point-in-time historical feature pipeline reusing Phase 10 CausalDataView."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from backtesting.events.causal_view import CausalDataView
from core.enums import BarInterval, DataQualityStatus
from market_data.historical.calendars import (
    HistoricalExchangeCalendar,
    build_nse_default_session_calendar,
)
from market_data.historical.enums import CorporateActionType
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import HistoricalPriceBar
from market_data.instruments import InstrumentStatus
from ml.features.catalog import DEFAULT_FEATURE_CATALOG
from ml.features.enums import (
    FeatureComputationStatus,
    FeatureObservationStatus,
    MissingDataPolicy,
    PriceSeriesBasis,
    WarmupPolicy,
)
from ml.features.exceptions import (
    CausalFeatureLeakageError,
    FeatureCalculationError,
    FeatureCorporateActionError,
    FeatureDefinitionError,
    FeatureLifecycleError,
    FeatureMissingDataError,
    FeatureResourceLimitError,
    FeatureWarmupError,
    MLValidationError,
)
from ml.features.models import (
    FeatureCatalog,
    FeatureComputationResult,
    FeatureObservation,
    FeaturePipelineConfig,
    FeatureProvenance,
    FeatureSpecification,
    FeatureVector,
    isolated_ml_decimal_context,
    validate_finite_float,
)
from ml.features.momentum import (
    calculate_lagged_cumulative_return,
    calculate_price_to_sma_ratio,
    calculate_rate_of_change,
)
from ml.features.provenance import build_feature_provenance, compute_pipeline_checksum
from ml.features.returns import (
    calculate_cumulative_log_return,
    calculate_cumulative_simple_return,
    calculate_lagged_log_return,
    calculate_one_period_log_return,
    calculate_one_period_simple_return,
)
from ml.features.trend import (
    calculate_efficiency_ratio,
    calculate_ewma_ratio,
    calculate_sma_ratio,
)
from ml.features.volatility import (
    calculate_annualized_realized_volatility,
    calculate_rolling_log_return_std,
    calculate_volatility_ratio,
)
from ml.features.volume import (
    calculate_high_low_relative_range,
    calculate_relative_atr,
    calculate_rolling_volume_zscore,
    calculate_volume_change,
    calculate_volume_relative_sma,
)

__all__ = [
    "BarWindowArrays",
    "CausalFeaturePipeline",
    "FeatureCalculator",
]

_MIN_QUERY_UTC = datetime(1970, 1, 1, tzinfo=UTC)

_CAPITAL_ACTIONS: frozenset[CorporateActionType] = frozenset(
    {
        CorporateActionType.SPLIT,
        CorporateActionType.REVERSE_SPLIT,
        CorporateActionType.BONUS,
        CorporateActionType.RIGHTS,
        CorporateActionType.MERGER,
        CorporateActionType.DEMERGER,
        CorporateActionType.EXTRAORDINARY_DIVIDEND,
    }
)

_MAX_PAGINATION_PAGES = 200

_INTERVAL_DELTAS: dict[BarInterval, timedelta] = {
    BarInterval.ONE_MINUTE: timedelta(minutes=1),
    BarInterval.FIVE_MINUTES: timedelta(minutes=5),
    BarInterval.FIFTEEN_MINUTES: timedelta(minutes=15),
    BarInterval.ONE_HOUR: timedelta(hours=1),
}


@dataclass(frozen=True, slots=True)
class BarWindowArrays:
    """Validated finite float64 arrays extracted deterministically from a causal bar slice."""

    opens: NDArray[np.float64]
    highs: NDArray[np.float64]
    lows: NDArray[np.float64]
    closes: NDArray[np.float64]
    volumes: NDArray[np.float64]
    annualization_factor: float


FeatureCalculator = Callable[[BarWindowArrays], float]


def _default_calculators() -> dict[str, FeatureCalculator]:
    return {
        # Returns
        "ret_simple_1p": lambda a: calculate_one_period_simple_return(a.closes),
        "ret_log_1p": lambda a: calculate_one_period_log_return(a.closes),
        "ret_log_lag1p": lambda a: calculate_lagged_log_return(a.closes, lag=1),
        "ret_cum_simple_5p": lambda a: calculate_cumulative_simple_return(a.closes, window=5),
        "ret_cum_log_5p": lambda a: calculate_cumulative_log_return(a.closes, window=5),
        "ret_cum_log_20p": lambda a: calculate_cumulative_log_return(a.closes, window=20),
        # Realized Volatility
        "vol_std_logret_5p": lambda a: calculate_rolling_log_return_std(a.closes, window=5),
        "vol_std_logret_20p": lambda a: calculate_rolling_log_return_std(a.closes, window=20),
        "vol_realized_ann_5p": lambda a: calculate_annualized_realized_volatility(
            a.closes, window=5, annualization_factor=a.annualization_factor
        ),
        "vol_realized_ann_20p": lambda a: calculate_annualized_realized_volatility(
            a.closes, window=20, annualization_factor=a.annualization_factor
        ),
        "vol_realized_ann_60p": lambda a: calculate_annualized_realized_volatility(
            a.closes, window=60, annualization_factor=a.annualization_factor
        ),
        "vol_ratio_5p_20p": lambda a: calculate_volatility_ratio(
            a.closes,
            fast_window=5,
            slow_window=20,
            annualization_factor=a.annualization_factor,
        ),
        # Momentum
        "mom_roc_10p": lambda a: calculate_rate_of_change(a.closes, window=10),
        "mom_price_to_sma_20p": lambda a: calculate_price_to_sma_ratio(a.closes, window=20),
        "mom_lag_cum_ret_5p_lag1": lambda a: calculate_lagged_cumulative_return(
            a.closes, window=5, lag=1
        ),
        # Trend
        "trend_sma_ratio_10_20": lambda a: calculate_sma_ratio(
            a.closes, fast_window=10, slow_window=20
        ),
        "trend_ewma_ratio_12_26": lambda a: calculate_ewma_ratio(
            a.closes, fast_span=12, slow_span=26, warmup_window=78
        ),
        "trend_efficiency_20p": lambda a: calculate_efficiency_ratio(a.closes, window=20),
        # Volume & Range
        "vol_change_1p": lambda a: calculate_volume_change(a.volumes),
        "vol_rel_sma_20p": lambda a: calculate_volume_relative_sma(a.volumes, window=20),
        "vol_rolling_zscore_20p": lambda a: calculate_rolling_volume_zscore(a.volumes, window=20),
        "range_hl_rel_1p": lambda a: calculate_high_low_relative_range(a.highs, a.lows, a.closes),
        "range_atr_rel_14p": lambda a: calculate_relative_atr(a.highs, a.lows, a.closes, window=14),
    }


def _compute_lookback_start_utc(
    pred_ts: datetime,
    interval: BarInterval,
    max_bars: int,
) -> datetime:
    if interval == BarInterval.ONE_DAY:
        days = min(max(max_bars * 3 + 30, 90), 15_000)
    elif interval == BarInterval.ONE_WEEK:
        days = min(max(max_bars * 10 + 30, 180), 15_000)
    elif interval == BarInterval.ONE_MONTH:
        days = min(max(max_bars * 35 + 30, 365), 15_000)
    else:
        days = min(max(max_bars // 10 + 14, 30), 3_650)
    candidate = pred_ts - timedelta(days=days)
    return max(_MIN_QUERY_UTC, candidate)


def _extract_bar_arrays(
    bars: Sequence[HistoricalPriceBar],
    *,
    price_basis: PriceSeriesBasis,
    annualization_factor: float,
) -> BarWindowArrays:
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    volumes: list[float] = []

    with isolated_ml_decimal_context():
        for bar in bars:
            raw_close = (
                bar.adjusted_close if price_basis == PriceSeriesBasis.ADJUSTED_CLOSE else bar.close
            )
            if raw_close is None:
                raise FeatureCorporateActionError(
                    f"Bar at {bar.observation_timestamp_utc.isoformat()} lacks adjusted_close "
                    f"required by {price_basis.value}."
                )
            try:
                if price_basis == PriceSeriesBasis.ADJUSTED_CLOSE:
                    unadj_close = bar.close
                    if unadj_close <= 0:
                        raise FeatureCalculationError(
                            f"Non-positive close price {unadj_close!r} at "
                            f"{bar.observation_timestamp_utc.isoformat()}."
                        )
                    adj_ratio = raw_close / unadj_close
                    o_f = float(bar.open * adj_ratio)
                    h_f = float(bar.high * adj_ratio)
                    l_f = float(bar.low * adj_ratio)
                    c_f = float(raw_close)
                else:
                    o_f = float(bar.open)
                    h_f = float(bar.high)
                    l_f = float(bar.low)
                    c_f = float(raw_close)
                v_f = float(bar.volume)
            except (OverflowError, ValueError) as exc:
                raise FeatureCalculationError(
                    f"Bar values exceed float64 representation: {exc}"
                ) from exc

            for name, val in (("open", o_f), ("high", h_f), ("low", l_f), ("close", c_f)):
                if not math.isfinite(val) or val <= 0.0:
                    raise FeatureCalculationError(
                        f"Non-positive or non-finite {name} price {val!r} at "
                        f"{bar.observation_timestamp_utc.isoformat()}."
                    )
            if not math.isfinite(v_f) or v_f < 0.0:
                raise FeatureCalculationError(
                    f"Invalid volume {v_f!r} at {bar.observation_timestamp_utc.isoformat()}."
                )
            if l_f > h_f:
                raise FeatureCalculationError(
                    "Invalid OHLC envelope low > high at "
                    f"{bar.observation_timestamp_utc.isoformat()}."
                )
            opens.append(o_f)
            highs.append(h_f)
            lows.append(l_f)
            closes.append(c_f)
            volumes.append(v_f)

    return BarWindowArrays(
        opens=np.asarray(opens, dtype=np.float64),
        highs=np.asarray(highs, dtype=np.float64),
        lows=np.asarray(lows, dtype=np.float64),
        closes=np.asarray(closes, dtype=np.float64),
        volumes=np.asarray(volumes, dtype=np.float64),
        annualization_factor=annualization_factor,
    )


class CausalFeaturePipeline:
    """Deterministic causal feature computation engine built atop CausalDataView."""

    def __init__(
        self,
        config: FeaturePipelineConfig,
        *,
        catalog: FeatureCatalog = DEFAULT_FEATURE_CATALOG,
        custom_calculators: Mapping[str, FeatureCalculator] | None = None,
    ) -> None:
        if not isinstance(config, FeaturePipelineConfig):
            raise MLValidationError("config must be a FeaturePipelineConfig instance.")
        if not isinstance(catalog, FeatureCatalog):
            raise MLValidationError("catalog must be a FeatureCatalog instance.")

        calculators = _default_calculators()
        if custom_calculators is not None:
            if not isinstance(custom_calculators, Mapping):
                raise MLValidationError("custom_calculators must be a mapping when provided.")
            for fid, fn in custom_calculators.items():
                if not callable(fn):
                    raise MLValidationError(f"Custom calculator for '{fid}' must be callable.")
                calculators[fid] = fn

        for spec in config.feature_specs:
            catalog.validate_specification(spec)
            if spec.feature_id not in calculators:
                raise FeatureDefinitionError(
                    f"No calculator registered for feature_id '{spec.feature_id}'."
                )

        self._config = config
        self._catalog = catalog
        self._calculators = calculators

    @property
    def config(self) -> FeaturePipelineConfig:
        """Return immutable pipeline configuration."""
        return self._config

    @property
    def catalog(self) -> FeatureCatalog:
        """Return immutable feature catalog bound to this pipeline."""
        return self._catalog

    def _validate_instrument_lifecycle(
        self,
        causal_view: CausalDataView,
        canonical_instrument_id: str,
        pred_ts: datetime,
    ) -> tuple[HistoricalInstrumentVersion | None, str | None]:
        versions = causal_view.get_instrument_versions(
            canonical_instrument_id=canonical_instrument_id,
            as_of_utc=pred_ts,
            limit=10,
        )
        if not versions:
            return None, (
                f"No effective visible HistoricalInstrumentVersion for '{canonical_instrument_id}' "
                f"at {pred_ts.isoformat()}."
            )
        if len(versions) > 1:
            return None, (
                f"Ambiguous multiple HistoricalInstrumentVersion records ({len(versions)}) "
                f"for '{canonical_instrument_id}' at {pred_ts.isoformat()}."
            )
        ver = versions[0]
        if not ver.is_visible_at(pred_ts):
            raise CausalFeatureLeakageError(
                f"Instrument version '{ver.canonical_instrument_id}' violates visibility at "
                f"{pred_ts.isoformat()}."
            )
        if ver.status != InstrumentStatus.ACTIVE:
            return ver, (
                f"Instrument '{canonical_instrument_id}' has lifecycle status "
                f"{ver.status.value} (requires ACTIVE) at {pred_ts.isoformat()}."
            )
        return ver, None

    def _retrieve_verified_bars(
        self,
        causal_view: CausalDataView,
        canonical_instrument_id: str,
        pred_ts: datetime,
        cal: HistoricalExchangeCalendar | None,
    ) -> tuple[HistoricalPriceBar, ...]:
        start_utc = _compute_lookback_start_utc(
            pred_ts,
            self._config.sampling_interval,
            self._config.max_bars_per_query,
        )
        limit = self._config.max_bars_per_query
        tail_bars: deque[HistoricalPriceBar] = deque(maxlen=limit)
        cursor_start = start_utc
        for page in range(_MAX_PAGINATION_PAGES):
            batch = causal_view.get_price_bars(
                canonical_instrument_id=canonical_instrument_id,
                interval=self._config.sampling_interval,
                start_utc=cursor_start,
                end_utc=pred_ts,
                as_of_utc=pred_ts,
                limit=limit,
            )
            if len(batch) > limit:
                raise FeatureResourceLimitError(
                    f"Retrieved bars ({len(batch)}) exceed max_bars_per_query ({limit})."
                )
            if not batch:
                break
            ordered_batch = sorted(
                batch, key=lambda b: (b.observation_timestamp_utc, b.available_at_utc)
            )
            for b in ordered_batch:
                tail_bars.append(b)
            last_ts = ordered_batch[-1].observation_timestamp_utc
            if len(batch) < limit or last_ts >= pred_ts:
                break
            if page == _MAX_PAGINATION_PAGES - 1:
                raise FeatureResourceLimitError(
                    f"Bar tail pagination exceeded {_MAX_PAGINATION_PAGES} pages for "
                    f"'{canonical_instrument_id}'."
                )
            next_start = last_ts + timedelta(microseconds=1)
            if next_start <= cursor_start:
                raise FeatureMissingDataError(
                    "Non-monotonic bar timestamps during pagination for "
                    f"'{canonical_instrument_id}'."
                )
            cursor_start = next_start
        raw_bars = tuple(tail_bars)

        seen_ts: set[datetime] = set()
        seen_dates: set[date] = set()
        currencies: set[str] = set()
        for bar in raw_bars:
            if bar.available_at_utc > pred_ts or bar.observation_timestamp_utc > pred_ts:
                raise CausalFeatureLeakageError(
                    f"Causal leakage: bar for '{canonical_instrument_id}' observed/available "
                    f"after {pred_ts.isoformat()}."
                )
            if bar.canonical_instrument_id != canonical_instrument_id:
                raise FeatureMissingDataError(
                    f"Returned bar instrument '{bar.canonical_instrument_id}' mismatches requested "
                    f"'{canonical_instrument_id}'."
                )
            if bar.interval != self._config.sampling_interval:
                raise FeatureMissingDataError(
                    f"Returned bar interval {bar.interval.value} mismatches requested "
                    f"{self._config.sampling_interval.value}."
                )
            if bar.observation_timestamp_utc in seen_ts:
                raise FeatureMissingDataError(
                    f"Duplicate bar timestamp {bar.observation_timestamp_utc.isoformat()} for "
                    f"'{canonical_instrument_id}'."
                )
            seen_ts.add(bar.observation_timestamp_utc)
            currencies.add(bar.currency)

            if cal is not None and self._config.sampling_interval == BarInterval.ONE_DAY:
                d = cal.local_date(bar.observation_timestamp_utc)
                if d in seen_dates:
                    raise FeatureMissingDataError(
                        f"Duplicate local exchange date {d.isoformat()} in ONE_DAY bars for "
                        f"'{canonical_instrument_id}'."
                    )
                seen_dates.add(d)

        if len(currencies) > 1:
            raise FeatureMissingDataError(
                f"Inconsistent bar currencies {sorted(currencies)} for '{canonical_instrument_id}'."
            )

        return tuple(
            sorted(raw_bars, key=lambda b: (b.observation_timestamp_utc, b.available_at_utc))
        )

    def _validate_series_corporate_action_integrity(
        self,
        bars: Sequence[HistoricalPriceBar],
        version: HistoricalInstrumentVersion | None,
    ) -> None:
        if not bars:
            return
        adj_flags = {b.provenance.is_adjusted for b in bars}
        if len(adj_flags) > 1:
            raise FeatureCorporateActionError(
                "Mixed adjusted and unadjusted price bars detected in series; refusing to mix."
            )
        series_is_adjusted = next(iter(adj_flags))

        if self._config.price_basis == PriceSeriesBasis.ADJUSTED_CLOSE:
            if not series_is_adjusted:
                raise FeatureCorporateActionError(
                    "Pipeline configured for ADJUSTED_CLOSE, but input bars have is_adjusted=False."
                )
            for b in bars:
                if b.adjusted_close is None:
                    raise FeatureCorporateActionError(
                        f"Bar at {b.observation_timestamp_utc.isoformat()} lacks adjusted_close "
                        "while ADJUSTED_CLOSE is configured."
                    )
            if (
                self._config.require_verified_corporate_actions_for_adjusted
                and version is not None
                and version.revision_link is not None
                and version.revision_link.action_type in _CAPITAL_ACTIONS
                and version.revision_link.adjustment_factor is None
            ):
                raise FeatureCorporateActionError(
                    f"Instrument '{version.canonical_instrument_id}' records capital action "
                    f"'{version.revision_link.action_type.value}' without adjustment_factor."
                )
        else:
            if series_is_adjusted:
                raise FeatureCorporateActionError(
                    "Pipeline configured for UNADJUSTED_CLOSE, but bars carry is_adjusted=True."
                )

    def _inspect_calendar_continuity(
        self,
        bars: Sequence[HistoricalPriceBar],
        cal: HistoricalExchangeCalendar | None,
        pred_ts: datetime,
    ) -> tuple[bool, list[bool], bool]:
        """Return `(non_trading_day_flags, gap_before_idx, trailing_session_missing)`."""
        n = len(bars)
        invalid_cal_flags = [False] * n
        gap_before = [False] * n
        if n == 0 or cal is None:
            return any(invalid_cal_flags), gap_before, False

        local_dates = [cal.local_date(b.observation_timestamp_utc) for b in bars]
        for idx, d in enumerate(local_dates):
            if not cal.is_trading_day(d, known_as_of_utc=pred_ts):
                invalid_cal_flags[idx] = True

        if self._config.sampling_interval == BarInterval.ONE_DAY:
            for idx in range(1, n):
                if invalid_cal_flags[idx - 1] or invalid_cal_flags[idx]:
                    gap_before[idx] = True
                    continue
                expected_next = cal.next_trading_day(local_dates[idx - 1], known_as_of_utc=pred_ts)
                if local_dates[idx] != expected_next:
                    gap_before[idx] = True

            pred_local = cal.local_date(pred_ts)
            trailing_missing = False
            if not invalid_cal_flags[-1] and local_dates[-1] < pred_local:
                expected_after_last = cal.next_trading_day(local_dates[-1], known_as_of_utc=pred_ts)
                if expected_after_last < pred_local:
                    trailing_missing = True
            return any(invalid_cal_flags), gap_before, trailing_missing

        # Weekly / monthly bar continuity bounds
        pred_local = cal.local_date(pred_ts)
        if self._config.sampling_interval in (BarInterval.ONE_WEEK, BarInterval.ONE_MONTH):
            min_d, max_d = (
                (4, 10) if self._config.sampling_interval == BarInterval.ONE_WEEK else (24, 35)
            )
            for idx in range(1, n):
                if invalid_cal_flags[idx - 1] or invalid_cal_flags[idx]:
                    gap_before[idx] = True
                    continue
                delta_days = (local_dates[idx] - local_dates[idx - 1]).days
                if delta_days < min_d or delta_days > max_d:
                    gap_before[idx] = True
            trailing_missing = (pred_local - local_dates[-1]).days > max_d
            return any(invalid_cal_flags), gap_before, trailing_missing

        # Intraday interval checks
        step = _INTERVAL_DELTAS.get(self._config.sampling_interval)
        trailing_missing = False
        if step is not None:
            for idx in range(1, n):
                if invalid_cal_flags[idx - 1] or invalid_cal_flags[idx]:
                    gap_before[idx] = True
                    continue
                if local_dates[idx] == local_dates[idx - 1]:
                    delta_t = (
                        bars[idx].observation_timestamp_utc
                        - bars[idx - 1].observation_timestamp_utc
                    )
                    if delta_t != step:
                        gap_before[idx] = True
                else:
                    expected_next = cal.next_trading_day(
                        local_dates[idx - 1], known_as_of_utc=pred_ts
                    )
                    if local_dates[idx] != expected_next:
                        gap_before[idx] = True
            if not invalid_cal_flags[-1] and local_dates[-1] < pred_local:
                expected_after_last = cal.next_trading_day(local_dates[-1], known_as_of_utc=pred_ts)
                if expected_after_last < pred_local:
                    trailing_missing = True
        return any(invalid_cal_flags), gap_before, trailing_missing

    def _window_crosses_unadjusted_action(
        self,
        window_bars: Sequence[HistoricalPriceBar],
        version: HistoricalInstrumentVersion | None,
        pred_ts: datetime,
        causal_view: CausalDataView | None = None,
    ) -> str | None:
        if (
            self._config.price_basis != PriceSeriesBasis.UNADJUSTED_CLOSE
            or version is None
            or not window_bars
        ):
            return None
        win_start = window_bars[0].observation_timestamp_utc
        visited: set[str] = set()
        current: HistoricalInstrumentVersion | None = version
        for _ in range(10):
            if current is None or current.canonical_instrument_id in visited:
                break
            visited.add(current.canonical_instrument_id)
            link = current.revision_link
            if link is None:
                break
            if link.action_type in _CAPITAL_ACTIONS:
                eff_at = link.effective_at_utc or current.effective_from_utc
                if win_start < eff_at <= pred_ts:
                    return (
                        f"Unadjusted window [{win_start.isoformat()}, {pred_ts.isoformat()}] "
                        f"crosses capital corporate action {link.action_type.value} effective "
                        f"{eff_at.isoformat()}."
                    )
            if causal_view is None or link.previous_canonical_id is None:
                break
            prev_vers = causal_view.get_instrument_versions(
                canonical_instrument_id=link.previous_canonical_id,
                as_of_utc=pred_ts,
                limit=5,
            )
            current = prev_vers[0] if prev_vers else None
        return None

    def _make_blocked_observation(
        self,
        spec: FeatureSpecification,
        *,
        canonical_instrument_id: str,
        pred_ts: datetime,
        computed_ts: datetime,
        status: FeatureObservationStatus,
        reason: str,
        provenance: FeatureProvenance,
        latest_obs_ts: datetime | None = None,
        latest_avail_ts: datetime | None = None,
        observed_qualities: tuple[DataQualityStatus, ...] = (),
    ) -> FeatureObservation:
        return FeatureObservation(
            feature_id=spec.feature_id,
            version=spec.version,
            canonical_instrument_id=canonical_instrument_id,
            observation_timestamp_utc=latest_obs_ts,
            available_at_utc=latest_avail_ts,
            prediction_timestamp_utc=pred_ts,
            computed_at_utc=computed_ts,
            value=None,
            unit=spec.unit,
            status=status,
            quality_statuses_observed=observed_qualities,
            reason=reason,
            provenance=provenance,
        )

    def compute(
        self,
        causal_view: CausalDataView,
        *,
        canonical_instrument_id: str,
        prediction_timestamp_utc: datetime,
        computed_at_utc: datetime | None = None,
        calendar: HistoricalExchangeCalendar | None = None,
    ) -> FeatureComputationResult:
        """Execute point-in-time historical feature pipeline at explicit prediction timestamp."""
        if not isinstance(causal_view, CausalDataView):
            raise MLValidationError("causal_view must be a Phase 10 CausalDataView instance.")
        if calendar is not None and not isinstance(calendar, HistoricalExchangeCalendar):
            raise MLValidationError(
                "calendar must be a HistoricalExchangeCalendar instance or None."
            )

        pred_ts = _validate_prediction_utc(prediction_timestamp_utc, "prediction_timestamp_utc")
        comp_ts = (
            _validate_prediction_utc(computed_at_utc, "computed_at_utc")
            if computed_at_utc is not None
            else pred_ts
        )
        if comp_ts < pred_ts:
            raise CausalFeatureLeakageError(
                "computed_at_utc cannot precede prediction_timestamp_utc."
            )
        if pred_ts > causal_view.current_clock_utc:
            raise CausalFeatureLeakageError(
                f"prediction_timestamp_utc ({pred_ts.isoformat()}) exceeds "
                f"CausalDataView clock ({causal_view.current_clock_utc.isoformat()})."
            )

        # 1. Lifecycle check
        version: HistoricalInstrumentVersion | None = None
        if self._config.require_instrument_lifecycle_check:
            version, lifecycle_reason = self._validate_instrument_lifecycle(
                causal_view, canonical_instrument_id, pred_ts
            )
            if lifecycle_reason is not None:
                empty_prov = build_feature_provenance(
                    (),
                    instrument_version=version,
                    corporate_action_policy_checked=True,
                )
                blocked_obs: list[FeatureObservation] = []
                for spec in self._config.feature_specs:
                    if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                        raise FeatureLifecycleError(lifecycle_reason)
                    blocked_obs.append(
                        self._make_blocked_observation(
                            spec,
                            canonical_instrument_id=canonical_instrument_id,
                            pred_ts=pred_ts,
                            computed_ts=comp_ts,
                            status=FeatureObservationStatus.LIFECYCLE_BLOCKED,
                            reason=lifecycle_reason,
                            provenance=empty_prov,
                        )
                    )
                vec = FeatureVector(
                    canonical_instrument_id=canonical_instrument_id,
                    prediction_timestamp_utc=pred_ts,
                    computed_at_utc=comp_ts,
                    observations=tuple(blocked_obs),
                )
                return FeatureComputationResult(
                    pipeline_id=self._config.pipeline_id,
                    pipeline_version=self._config.pipeline_version,
                    canonical_instrument_id=canonical_instrument_id,
                    prediction_timestamp_utc=pred_ts,
                    computed_at_utc=comp_ts,
                    status=FeatureComputationStatus.FAILED,
                    feature_vector=vec,
                    valid_count=0,
                    abstained_count=len(blocked_obs),
                    failed_count=0,
                    blocking_reasons=(lifecycle_reason,),
                    provenance=empty_prov,
                    pipeline_checksum_sha256=compute_pipeline_checksum(
                        config=self._config,
                        canonical_instrument_id=canonical_instrument_id,
                        observations=blocked_obs,
                    ),
                )

        # 2. Retrieve verified causal bars & resolve calendar
        resolved_cal = (
            calendar
            if calendar is not None
            else (
                build_nse_default_session_calendar()
                if self._config.enforce_exchange_calendar
                else None
            )
        )
        bars = self._retrieve_verified_bars(
            causal_view, canonical_instrument_id, pred_ts, resolved_cal
        )
        self._validate_series_corporate_action_integrity(bars, version)

        has_non_trading, gap_before, trailing_missing = self._inspect_calendar_continuity(
            bars, resolved_cal, pred_ts
        )

        # Overall series provenance across max warmup tail
        max_warmup = max(spec.warmup_bars for spec in self._config.feature_specs)
        overall_slice = bars[-max_warmup:] if bars else ()
        overall_prov = build_feature_provenance(
            overall_slice,
            instrument_version=version,
            corporate_action_policy_checked=True,
        )

        observations: list[FeatureObservation] = []
        blocking_reasons: list[str] = []
        valid_count = 0
        abstained_count = 0
        failed_count = 0

        for spec in self._config.feature_specs:
            req = spec.warmup_bars
            if len(bars) < req:
                msg = (
                    f"Feature '{spec.feature_id}' requires {req} bars, found only {len(bars)} "
                    f"prior to {pred_ts.isoformat()}."
                )
                if spec.warmup_policy == WarmupPolicy.STRICT_REQUIRED:
                    raise FeatureWarmupError(msg)
                slice_prov = (
                    build_feature_provenance(
                        bars,
                        instrument_version=version,
                        corporate_action_policy_checked=True,
                    )
                    if bars
                    else overall_prov
                )
                observations.append(
                    self._make_blocked_observation(
                        spec,
                        canonical_instrument_id=canonical_instrument_id,
                        pred_ts=pred_ts,
                        computed_ts=comp_ts,
                        status=FeatureObservationStatus.WARMUP_INCOMPLETE,
                        reason=msg,
                        provenance=slice_prov,
                        latest_obs_ts=bars[-1].observation_timestamp_utc if bars else None,
                        latest_avail_ts=max(b.available_at_utc for b in bars) if bars else None,
                        observed_qualities=(
                            tuple(sorted({b.quality_status for b in bars}, key=lambda q: q.value))
                            if bars
                            else ()
                        ),
                    )
                )
                abstained_count += 1
                blocking_reasons.append(msg)
                continue

            start_idx = len(bars) - req
            win_bars = bars[start_idx:]
            win_prov = build_feature_provenance(
                win_bars,
                instrument_version=version,
                corporate_action_policy_checked=True,
            )
            win_obs_ts = win_bars[-1].observation_timestamp_utc
            win_avail_ts = max(b.available_at_utc for b in win_bars)
            win_quals = tuple(sorted({b.quality_status for b in win_bars}, key=lambda q: q.value))

            # Non-trading calendar bar inside window
            if resolved_cal is not None and (
                has_non_trading
                and any(
                    not resolved_cal.is_trading_day(
                        resolved_cal.local_date(b.observation_timestamp_utc),
                        known_as_of_utc=pred_ts,
                    )
                    for b in win_bars
                )
            ):
                msg = f"Window for '{spec.feature_id}' contains observation on non-trading day."
                if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                    raise FeatureMissingDataError(msg)
                observations.append(
                    self._make_blocked_observation(
                        spec,
                        canonical_instrument_id=canonical_instrument_id,
                        pred_ts=pred_ts,
                        computed_ts=comp_ts,
                        status=FeatureObservationStatus.MISSING_SESSION,
                        reason=msg,
                        provenance=win_prov,
                        latest_obs_ts=win_obs_ts,
                        latest_avail_ts=win_avail_ts,
                        observed_qualities=win_quals,
                    )
                )
                abstained_count += 1
                blocking_reasons.append(msg)
                continue

            # Missing session gap inside window (check steps inside window + trailing gap)
            internal_gaps = any(gap_before[start_idx + 1 :]) if req > 1 else False
            if (
                resolved_cal is not None
                and not self._config.allow_missing_sessions
                and (internal_gaps or trailing_missing)
            ):
                msg = f"Missing expected trading session inside window for '{spec.feature_id}'."
                if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                    raise FeatureMissingDataError(msg)
                observations.append(
                    self._make_blocked_observation(
                        spec,
                        canonical_instrument_id=canonical_instrument_id,
                        pred_ts=pred_ts,
                        computed_ts=comp_ts,
                        status=FeatureObservationStatus.MISSING_SESSION,
                        reason=msg,
                        provenance=win_prov,
                        latest_obs_ts=win_obs_ts,
                        latest_avail_ts=win_avail_ts,
                        observed_qualities=win_quals,
                    )
                )
                abstained_count += 1
                blocking_reasons.append(msg)
                continue

            # Quality filter inside window
            allowed_q = set(spec.allowed_quality_statuses) & set(
                self._config.allowed_quality_statuses
            )
            bad_quals = [q for q in win_quals if q not in allowed_q]
            if bad_quals:
                msg = (
                    f"Disallowed bar DataQualityStatus {[q.value for q in bad_quals]} in window "
                    f"for '{spec.feature_id}'."
                )
                if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                    raise FeatureMissingDataError(msg)
                observations.append(
                    self._make_blocked_observation(
                        spec,
                        canonical_instrument_id=canonical_instrument_id,
                        pred_ts=pred_ts,
                        computed_ts=comp_ts,
                        status=FeatureObservationStatus.MISSING_DATA,
                        reason=msg,
                        provenance=win_prov,
                        latest_obs_ts=win_obs_ts,
                        latest_avail_ts=win_avail_ts,
                        observed_qualities=win_quals,
                    )
                )
                abstained_count += 1
                blocking_reasons.append(msg)
                continue

            # Unadjusted series crossing capital corporate action
            ca_reason = self._window_crosses_unadjusted_action(
                win_bars, version, pred_ts, causal_view=causal_view
            )
            if ca_reason is not None:
                if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                    raise FeatureCorporateActionError(ca_reason)
                observations.append(
                    self._make_blocked_observation(
                        spec,
                        canonical_instrument_id=canonical_instrument_id,
                        pred_ts=pred_ts,
                        computed_ts=comp_ts,
                        status=FeatureObservationStatus.CORPORATE_ACTION_UNVERIFIED,
                        reason=ca_reason,
                        provenance=win_prov,
                        latest_obs_ts=win_obs_ts,
                        latest_avail_ts=win_avail_ts,
                        observed_qualities=win_quals,
                    )
                )
                abstained_count += 1
                blocking_reasons.append(ca_reason)
                continue

            # Compute numeric feature safely
            try:
                arrays = _extract_bar_arrays(
                    win_bars,
                    price_basis=self._config.price_basis,
                    annualization_factor=self._config.annualization_factor,
                )
                raw_val = self._calculators[spec.feature_id](arrays)
                clean_val = validate_finite_float(raw_val, spec.feature_id)
            except (FeatureCalculationError, FeatureCorporateActionError) as exc:
                if spec.missing_data_policy == MissingDataPolicy.FAIL_CLOSED:
                    raise
                observations.append(
                    self._make_blocked_observation(
                        spec,
                        canonical_instrument_id=canonical_instrument_id,
                        pred_ts=pred_ts,
                        computed_ts=comp_ts,
                        status=FeatureObservationStatus.NUMERICAL_ERROR,
                        reason=str(exc),
                        provenance=win_prov,
                        latest_obs_ts=win_obs_ts,
                        latest_avail_ts=win_avail_ts,
                        observed_qualities=win_quals,
                    )
                )
                failed_count += 1
                blocking_reasons.append(str(exc))
                continue

            observations.append(
                FeatureObservation(
                    feature_id=spec.feature_id,
                    version=spec.version,
                    canonical_instrument_id=canonical_instrument_id,
                    observation_timestamp_utc=win_obs_ts,
                    available_at_utc=win_avail_ts,
                    prediction_timestamp_utc=pred_ts,
                    computed_at_utc=comp_ts,
                    value=clean_val,
                    unit=spec.unit,
                    status=FeatureObservationStatus.VALID,
                    quality_statuses_observed=win_quals,
                    reason=None,
                    provenance=win_prov,
                )
            )
            valid_count += 1

        vec = FeatureVector(
            canonical_instrument_id=canonical_instrument_id,
            prediction_timestamp_utc=pred_ts,
            computed_at_utc=comp_ts,
            observations=tuple(observations),
        )
        if valid_count == len(observations):
            overall_status = FeatureComputationStatus.SUCCESS
        elif valid_count == 0:
            overall_status = FeatureComputationStatus.FAILED
        else:
            overall_status = FeatureComputationStatus.PARTIAL_ABSTAINED

        return FeatureComputationResult(
            pipeline_id=self._config.pipeline_id,
            pipeline_version=self._config.pipeline_version,
            canonical_instrument_id=canonical_instrument_id,
            prediction_timestamp_utc=pred_ts,
            computed_at_utc=comp_ts,
            status=overall_status,
            feature_vector=vec,
            valid_count=valid_count,
            abstained_count=abstained_count,
            failed_count=failed_count,
            blocking_reasons=tuple(dict.fromkeys(blocking_reasons)),
            provenance=overall_prov,
            pipeline_checksum_sha256=compute_pipeline_checksum(
                config=self._config,
                canonical_instrument_id=canonical_instrument_id,
                observations=observations,
            ),
        )


def _validate_prediction_utc(value: object, field_name: str) -> datetime:
    from core.validators import validate_utc_timestamp

    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise MLValidationError(str(exc)) from exc
    if dt < _MIN_QUERY_UTC or dt > datetime(2100, 1, 1, tzinfo=UTC):
        raise MLValidationError(f"{field_name} out of supported historical UTC bounds.")
    return dt

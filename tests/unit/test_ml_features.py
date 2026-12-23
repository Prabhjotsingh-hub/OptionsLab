"""Comprehensive unit, adversarial causality, and integration tests for Phase 11.2 ml.features."""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import ROUND_FLOOR, Decimal, getcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from core.enums import BarInterval, DataQualityStatus
from market_data.historical.calendars import (
    CalendarDayOverride,
    build_nse_default_session_calendar,
)
from market_data.historical.enums import CorporateActionType, DataOrigin
from market_data.historical.instruments import (
    HistoricalInstrumentVersion,
    InstrumentRevisionLink,
)
from market_data.historical.quotes import HistoricalDataProvenance, HistoricalPriceBar
from market_data.historical.sqlite_store import SQLiteHistoricalStore
from market_data.instruments import InstrumentKind, InstrumentStatus
from ml.features import (
    DEFAULT_FEATURE_CATALOG,
    CausalFeatureLeakageError,
    CausalFeaturePipeline,
    FeatureCatalog,
    FeatureComputationResult,
    FeatureComputationStatus,
    FeatureCorporateActionError,
    FeatureDefinition,
    FeatureDefinitionError,
    FeatureFamily,
    FeatureLifecycleError,
    FeatureMissingDataError,
    FeatureObservation,
    FeatureObservationStatus,
    FeaturePipelineConfig,
    FeatureProvenance,
    FeatureSpecification,
    FeatureUnit,
    FeatureWarmupError,
    MissingDataPolicy,
    MLValidationError,
    PriceSeriesBasis,
    WarmupPolicy,
    calculate_annualized_realized_volatility,
    calculate_causal_ewma_series,
    calculate_cumulative_log_return,
    calculate_cumulative_simple_return,
    calculate_efficiency_ratio,
    calculate_ewma_ratio,
    calculate_high_low_relative_range,
    calculate_lagged_cumulative_return,
    calculate_lagged_log_return,
    calculate_one_period_log_return,
    calculate_one_period_simple_return,
    calculate_price_to_sma_ratio,
    calculate_rate_of_change,
    calculate_relative_atr,
    calculate_rolling_log_return_std,
    calculate_rolling_volume_zscore,
    calculate_sma_ratio,
    calculate_volatility_ratio,
    calculate_volume_change,
    calculate_volume_relative_sma,
    quantize_bounded_float_to_decimal,
)
from ml.features.exceptions import FeatureCalculationError

_ROOT = Path(__file__).resolve().parents[2]
_IST = timezone(timedelta(hours=5, minutes=30))
_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _make_provenance(
    *,
    source: str = "SYNTHETIC_FIXTURE",
    origin: DataOrigin = DataOrigin.SYNTHETIC,
    dataset_id: str = "ds_phase112_synth",
    is_adjusted: bool = False,
) -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source=source,
        data_origin=origin,
        dataset_id=dataset_id,
        is_adjusted=is_adjusted,
    )


def _trading_days(start: date, count: int, *, holidays: Sequence[date] = ()) -> list[date]:
    holiday_set = set(holidays)
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5 and cur not in holiday_set:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_daily_bar(
    trading_day: date,
    *,
    close: Decimal,
    open_p: Decimal | None = None,
    high: Decimal | None = None,
    low: Decimal | None = None,
    adjusted_close: Decimal | None = None,
    volume: Decimal = Decimal("100000"),
    instrument_id: str = _NIFTY_ID,
    available_delay_minutes: int = 150,
    quality_status: DataQualityStatus = DataQualityStatus.VALID,
    provenance: HistoricalDataProvenance | None = None,
) -> HistoricalPriceBar:
    # 15:30 IST = 10:00 UTC
    obs_utc = datetime(trading_day.year, trading_day.month, trading_day.day, 10, 0, tzinfo=UTC)
    avail_utc = obs_utc + timedelta(minutes=available_delay_minutes)
    o = open_p if open_p is not None else close
    h = high if high is not None else max(o, close) + Decimal("10")
    low_p = low if low is not None else max(Decimal("0.01"), min(o, close) - Decimal("10"))
    return HistoricalPriceBar(
        canonical_instrument_id=instrument_id,
        interval=BarInterval.ONE_DAY,
        observation_timestamp_utc=obs_utc,
        available_at_utc=avail_utc,
        open=o,
        high=h,
        low=low_p,
        close=close,
        adjusted_close=adjusted_close,
        volume=volume,
        currency="INR",
        provenance=provenance or _make_provenance(),
        quality_status=quality_status,
    )


def _make_active_version(
    *,
    instrument_id: str = _NIFTY_ID,
    effective_from: datetime = datetime(2020, 1, 1, 0, 0, tzinfo=UTC),
    effective_to: datetime | None = None,
    available_at: datetime | None = None,
    status: InstrumentStatus = InstrumentStatus.ACTIVE,
    revision_link: InstrumentRevisionLink | None = None,
) -> HistoricalInstrumentVersion:
    return HistoricalInstrumentVersion(
        canonical_instrument_id=instrument_id,
        underlying_id="NIFTY50",
        exchange="NSE",
        segment="NSE_INDEX",
        instrument_kind=InstrumentKind.INDEX,
        trading_symbol="NIFTY 50",
        currency="INR",
        status=status,
        effective_from_utc=effective_from,
        effective_to_utc=effective_to,
        available_at_utc=available_at or effective_from,
        revision_link=revision_link,
        source_provider="SYNTHETIC_FIXTURE",
    )


def _build_default_specs(
    feature_ids: Sequence[str] | None = None,
) -> tuple[FeatureSpecification, ...]:
    if feature_ids is None:
        return tuple(
            FeatureSpecification.from_definition(d) for d in DEFAULT_FEATURE_CATALOG.definitions
        )
    return tuple(
        FeatureSpecification.from_definition(DEFAULT_FEATURE_CATALOG.resolve(fid))
        for fid in feature_ids
    )


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Oracles (Independent Pure-Python Verification)
# ---------------------------------------------------------------------------


class TestMathematicalFeatureOracles:
    def test_returns_hand_calculated_oracles(self) -> None:
        prices = [100.0, 110.0, 99.0, 108.9, 100.0, 125.0]
        arr = np.asarray(prices, dtype=np.float64)

        assert calculate_one_period_simple_return(arr) == pytest.approx(
            125.0 / 100.0 - 1.0, rel=0.0, abs=1e-14
        )
        assert calculate_one_period_log_return(arr) == pytest.approx(
            math.log(125.0 / 100.0), rel=0.0, abs=1e-14
        )
        # lag=1 ends at index -2 (100.0 / 108.9)
        assert calculate_lagged_log_return(arr, lag=1) == pytest.approx(
            math.log(100.0 / 108.9), rel=0.0, abs=1e-14
        )
        assert calculate_cumulative_simple_return(arr, window=5) == pytest.approx(
            125.0 / 100.0 - 1.0, rel=0.0, abs=1e-14
        )
        assert calculate_cumulative_log_return(arr, window=5) == pytest.approx(
            math.log(125.0 / 100.0), rel=0.0, abs=1e-14
        )

    def test_volatility_hand_calculated_oracles_and_annualization(self) -> None:
        prices = [100.0, 102.0, 101.0, 105.0, 104.0, 106.0]
        arr = np.asarray(prices, dtype=np.float64)
        expected_rets = [math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]
        mean_r = sum(expected_rets) / len(expected_rets)
        expected_std = math.sqrt(
            sum((r - mean_r) ** 2 for r in expected_rets) / (len(expected_rets) - 1)
        )
        expected_ann_252 = math.sqrt((252.0 / 5.0) * sum(r * r for r in expected_rets))
        expected_ann_365 = math.sqrt((365.0 / 5.0) * sum(r * r for r in expected_rets))

        assert calculate_rolling_log_return_std(arr, window=5) == pytest.approx(
            expected_std, rel=0.0, abs=1e-14
        )
        assert calculate_annualized_realized_volatility(
            arr, window=5, annualization_factor=252.0
        ) == pytest.approx(expected_ann_252, rel=0.0, abs=1e-14)
        assert calculate_annualized_realized_volatility(
            arr, window=5, annualization_factor=365.0
        ) == pytest.approx(expected_ann_365, rel=0.0, abs=1e-14)

        # Longer 25-bar sequence for fast/slow ratio
        long_prices = [100.0 + ((-1) ** i) * 2.0 + 0.5 * i for i in range(25)]
        long_arr = np.asarray(long_prices, dtype=np.float64)
        rets_all = [math.log(long_prices[i] / long_prices[i - 1]) for i in range(1, 25)]
        fast = math.sqrt((252.0 / 5.0) * sum(r * r for r in rets_all[-5:]))
        slow = math.sqrt((252.0 / 20.0) * sum(r * r for r in rets_all[-20:]))
        assert calculate_volatility_ratio(
            long_arr, fast_window=5, slow_window=20, annualization_factor=252.0
        ) == pytest.approx(fast / slow, rel=0.0, abs=1e-13)

    def test_momentum_and_trend_independent_oracles(self) -> None:
        prices = [float(100 + (i % 7) * 2 + i * 0.75) for i in range(85)]
        arr = np.asarray(prices, dtype=np.float64)

        # Verify Rate-of-Change (10 periods)
        assert calculate_rate_of_change(arr, window=10) == pytest.approx(
            prices[-1] / prices[-11] - 1.0, rel=0.0, abs=1e-14
        )
        # Verify price relative to 20-period SMA
        sma20 = sum(prices[-20:]) / 20.0
        assert calculate_price_to_sma_ratio(arr, window=20) == pytest.approx(
            prices[-1] / sma20 - 1.0, rel=0.0, abs=1e-14
        )
        # Verify lagged cumulative return (window=5, lag=1)
        assert calculate_lagged_cumulative_return(arr, window=5, lag=1) == pytest.approx(
            prices[-2] / prices[-7] - 1.0, rel=0.0, abs=1e-14
        )
        # Verify fast/slow SMA ratio
        sma10 = sum(prices[-10:]) / 10.0
        assert calculate_sma_ratio(arr, fast_window=10, slow_window=20) == pytest.approx(
            sma10 / sma20 - 1.0, rel=0.0, abs=1e-14
        )

        # Causal EWMA ratio over exact 78-bar window
        w78 = prices[-78:]

        def _oracle_ewma(xs: list[float], span: int) -> float:
            alpha = 2.0 / (span + 1.0)
            val = xs[0]
            for x in xs[1:]:
                val = alpha * x + (1.0 - alpha) * val
            return val

        ewma12 = _oracle_ewma(w78, 12)
        ewma26 = _oracle_ewma(w78, 26)
        assert calculate_causal_ewma_series(np.asarray(w78), span=12) == pytest.approx(
            ewma12, rel=0.0, abs=1e-13
        )
        assert calculate_ewma_ratio(
            arr, fast_span=12, slow_span=26, warmup_window=78
        ) == pytest.approx(ewma12 / ewma26 - 1.0, rel=0.0, abs=1e-13)

        # Efficiency ratio(20) + flat-series edge case
        w21 = prices[-21:]
        net = abs(w21[-1] - w21[0])
        path = sum(abs(w21[i] - w21[i - 1]) for i in range(1, 21))
        assert calculate_efficiency_ratio(arr, window=20) == pytest.approx(
            net / path, rel=0.0, abs=1e-14
        )
        flat = np.full(21, 500.0, dtype=np.float64)
        assert calculate_efficiency_ratio(flat, window=20) == 0.0

    def test_volume_and_range_independent_oracles(self) -> None:
        vols = np.asarray([float(1000 + i * 50) for i in range(20)], dtype=np.float64)
        assert calculate_volume_change(vols) == pytest.approx(
            vols[-1] / vols[-2] - 1.0, rel=0.0, abs=1e-14
        )
        mean_v = sum(vols) / 20.0
        assert calculate_volume_relative_sma(vols, window=20) == pytest.approx(
            vols[-1] / mean_v, rel=0.0, abs=1e-14
        )
        std_v = math.sqrt(sum((float(v) - mean_v) ** 2 for v in vols) / 19.0)
        assert calculate_rolling_volume_zscore(vols, window=20) == pytest.approx(
            (vols[-1] - mean_v) / std_v, rel=0.0, abs=1e-13
        )
        # Constant volume z-score returns exact 0.0 safely
        assert calculate_rolling_volume_zscore(np.full(20, 500.0), window=20) == 0.0

        highs = np.asarray([105.0 + i for i in range(16)], dtype=np.float64)
        lows = np.asarray([98.0 + i for i in range(16)], dtype=np.float64)
        closes = np.asarray([101.0 + i for i in range(16)], dtype=np.float64)
        assert calculate_high_low_relative_range(highs, lows, closes) == pytest.approx(
            (highs[-1] - lows[-1]) / closes[-1], rel=0.0, abs=1e-14
        )
        trs = [
            max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )
            for i in range(2, 16)
        ]
        assert calculate_relative_atr(highs, lows, closes, window=14) == pytest.approx(
            (sum(trs) / 14.0) / closes[-1], rel=0.0, abs=1e-14
        )


# ---------------------------------------------------------------------------
# 2. Validation, Edge Cases, Numerical Bounds & Context Isolation
# ---------------------------------------------------------------------------


class TestValidationAndNumericalSafety:
    def test_rejects_non_positive_nan_inf_and_invalid_ranges(self) -> None:
        with pytest.raises(FeatureCalculationError, match="strictly positive"):
            calculate_one_period_log_return(np.asarray([100.0, 0.0]))
        with pytest.raises(FeatureCalculationError, match="strictly positive"):
            calculate_one_period_simple_return(np.asarray([-10.0, 100.0]))
        with pytest.raises(FeatureCalculationError, match="NaN or Inf"):
            calculate_one_period_log_return(np.asarray([100.0, float("nan")]))
        with pytest.raises(FeatureCalculationError, match="NaN or Inf"):
            calculate_annualized_realized_volatility(
                np.asarray([100.0, 101.0, float("inf"), 102.0, 103.0, 104.0]), window=5
            )
        with pytest.raises(FeatureCalculationError, match="zero"):
            calculate_volume_change(np.asarray([0.0, 100.0]))
        with pytest.raises(FeatureCalculationError, match="zero"):
            calculate_volatility_ratio(np.full(21, 100.0), fast_window=5, slow_window=20)
        with pytest.raises(FeatureCalculationError, match="high < low"):
            calculate_high_low_relative_range(
                np.asarray([90.0]), np.asarray([100.0]), np.asarray([95.0])
            )

    def test_extreme_valid_scales_and_overflow_rejection(self) -> None:
        tiny = np.asarray([1e-150 * (1.01**i) for i in range(6)], dtype=np.float64)
        huge = np.asarray([1e150 * (1.01**i) for i in range(6)], dtype=np.float64)
        assert calculate_one_period_log_return(tiny) == pytest.approx(math.log(1.01), abs=1e-13)
        assert calculate_one_period_log_return(huge) == pytest.approx(math.log(1.01), abs=1e-13)
        assert calculate_annualized_realized_volatility(huge, window=5) == pytest.approx(
            math.sqrt(252.0) * math.log(1.01), abs=1e-12
        )

        # Overflow trap catches 1e308 / 1e-100 division overflow cleanly
        with pytest.raises(FeatureCalculationError, match="overflow"):
            calculate_one_period_simple_return(np.asarray([1e-100, 1e308], dtype=np.float64))

    def test_decimal_context_isolation(self) -> None:
        orig_ctx = getcontext()
        saved_prec = orig_ctx.prec
        saved_rounding = orig_ctx.rounding
        try:
            orig_ctx.prec = 2
            orig_ctx.rounding = ROUND_FLOOR
            val = quantize_bounded_float_to_decimal(0.123456789, decimal_places=8)
            assert val == Decimal("0.12345679")
            # Ensure global context was NOT clobbered either
            assert getcontext().prec == 2
        finally:
            orig_ctx.prec = saved_prec
            orig_ctx.rounding = saved_rounding

    def test_contract_validation_rejects_bad_metadata_and_timestamps(self) -> None:
        # Duplicate feature IDs in catalog
        d1 = DEFAULT_FEATURE_CATALOG.definitions[0]
        with pytest.raises(ValidationError, match="Duplicate feature_id"):
            FeatureCatalog(catalog_version="1.0.0", definitions=(d1, d1))

        # Invalid version format
        with pytest.raises(ValidationError, match=r"MAJOR\.MINOR\.PATCH"):
            FeatureDefinition(
                feature_id="ret_custom",
                version="v1",
                family=FeatureFamily.RETURNS,
                formula_description="x",
                source_fields=("close",),
                lookback_bars=2,
                warmup_bars=2,
                unit=FeatureUnit.LOG_RETURN,
            )

        # Unit / version mismatch against catalog
        bad_unit_spec = FeatureSpecification(
            feature_id="ret_log_1p",
            version="1.0.0",
            unit=FeatureUnit.SIMPLE_RETURN,
            lookback_bars=2,
            warmup_bars=2,
        )
        with pytest.raises(FeatureDefinitionError, match="Unit mismatch"):
            DEFAULT_FEATURE_CATALOG.validate_specification(bad_unit_spec)

        bad_ver_spec = FeatureSpecification(
            feature_id="ret_log_1p",
            version="9.9.9",
            unit=FeatureUnit.LOG_RETURN,
            lookback_bars=2,
            warmup_bars=2,
        )
        with pytest.raises(FeatureDefinitionError, match="version mismatch"):
            DEFAULT_FEATURE_CATALOG.validate_specification(bad_ver_spec)

        # Naive timestamp rejection + IST UTC normalization
        prov = FeatureProvenance(
            source_record_count=1,
            earliest_observation_utc=datetime(2025, 1, 2, 15, 30, tzinfo=_IST),
            latest_observation_utc=datetime(2025, 1, 2, 15, 30, tzinfo=_IST),
            max_available_at_utc=datetime(2025, 1, 2, 18, 0, tzinfo=_IST),
            input_checksum_sha256="a" * 64,
        )
        assert prov.earliest_observation_utc == datetime(2025, 1, 2, 10, 0, tzinfo=UTC)
        assert prov.max_available_at_utc == datetime(2025, 1, 2, 12, 30, tzinfo=UTC)

        naive_dt = datetime(2025, 1, 2, 10, 0, tzinfo=UTC).replace(tzinfo=None)
        with pytest.raises(ValidationError, match="timezone-aware"):
            FeatureObservation(
                feature_id="ret_log_1p",
                version="1.0.0",
                canonical_instrument_id=_NIFTY_ID,
                observation_timestamp_utc=naive_dt,
                available_at_utc=datetime(2025, 1, 2, 12, 30, tzinfo=UTC),
                prediction_timestamp_utc=datetime(2025, 1, 2, 13, 0, tzinfo=UTC),
                computed_at_utc=datetime(2025, 1, 2, 13, 0, tzinfo=UTC),
                value=0.01,
                unit=FeatureUnit.LOG_RETURN,
                status=FeatureObservationStatus.VALID,
                provenance=prov,
            )

        # Future available_at_utc > prediction_timestamp_utc inside observation
        with pytest.raises(CausalFeatureLeakageError, match="Causal leakage"):
            FeatureObservation(
                feature_id="ret_log_1p",
                version="1.0.0",
                canonical_instrument_id=_NIFTY_ID,
                observation_timestamp_utc=datetime(2025, 1, 2, 10, 0, tzinfo=UTC),
                available_at_utc=datetime(2025, 1, 2, 14, 0, tzinfo=UTC),
                prediction_timestamp_utc=datetime(2025, 1, 2, 13, 0, tzinfo=UTC),
                computed_at_utc=datetime(2025, 1, 2, 14, 0, tzinfo=UTC),
                value=0.01,
                unit=FeatureUnit.LOG_RETURN,
                status=FeatureObservationStatus.VALID,
                provenance=prov,
            )


# ---------------------------------------------------------------------------
# 3. Causal Boundaries, Calendars, Lifecycle & Corporate Actions
# ---------------------------------------------------------------------------


class TestCausalPipelineSafeguards:
    def _seeded_store(
        self,
        days: Sequence[date],
        *,
        closes: Sequence[Decimal] | None = None,
        is_adjusted: bool = False,
        include_adjusted_close: bool = False,
        version: HistoricalInstrumentVersion | None = None,
    ) -> SQLiteHistoricalStore:
        store = SQLiteHistoricalStore(":memory:")
        ver = version or _make_active_version()
        store.save_instrument_versions([ver])
        bars: list[HistoricalPriceBar] = []
        prov = _make_provenance(is_adjusted=is_adjusted)
        for idx, d in enumerate(days):
            c = closes[idx] if closes is not None else Decimal("22000") + Decimal(idx * 25)
            bars.append(
                _make_daily_bar(
                    d,
                    close=c,
                    open_p=c - Decimal("5"),
                    high=c + Decimal("30"),
                    low=c - Decimal("25"),
                    adjusted_close=c if include_adjusted_close else None,
                    volume=Decimal(100_000 + idx * 1_000),
                    provenance=prov,
                )
            )
        store.save_price_bars(bars)
        return store

    def test_adversarial_future_clock_and_leaky_repository_rejected(self) -> None:
        days = _trading_days(date(2025, 1, 2), 10)
        store = self._seeded_store(days)
        pred_ts = datetime(2025, 1, 15, 13, 0, tzinfo=UTC)
        clock = SimulationClock(datetime(2025, 1, 10, 13, 0, tzinfo=UTC))
        view = CausalDataView(store, clock)
        cfg = FeaturePipelineConfig(
            pipeline_id="p_leak",
            pipeline_version="1.0.0",
            feature_specs=_build_default_specs(["ret_log_1p"]),
        )
        pipeline = CausalFeaturePipeline(cfg)

        # Prediction timestamp beyond SimulationClock -> blocked
        with pytest.raises(CausalFeatureLeakageError, match="exceeds CausalDataView clock"):
            pipeline.compute(
                view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=pred_ts
            )

        # Future observations added to store MUST NOT affect earlier prediction
        clock2 = SimulationClock(datetime(2025, 1, 6, 13, 0, tzinfo=UTC))
        view2 = CausalDataView(store, clock2)
        res_before = pipeline.compute(
            view2,
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=clock2.current_utc,
        )
        # Future bars exist in store up to day 10, check day-3 value matches exact day-3/day-2 ratio
        # days[0]=Jan 2, days[1]=Jan 3, days[2]=Jan 6 -> available Jan 6 12:30 UTC <= 13:00 UTC
        expected = math.log((22000.0 + 50.0) / (22000.0 + 25.0))
        assert res_before.feature_vector.get("ret_log_1p").value == pytest.approx(
            expected, abs=1e-14
        )

        # Faulty repository returning future bar bypasses filter -> pipeline trap catches it
        future_bar = _make_daily_bar(date(2025, 1, 20), close=Decimal("99999"))
        ver = _make_active_version()
        bad_repo = SimpleNamespace(
            query_instrument_versions=lambda _f: (ver,),
            query_price_bars=lambda _f: (future_bar,),
        )
        # Enforce direct view contract validation against malformed adapters
        with pytest.raises(MLValidationError, match="CausalDataView"):
            pipeline.compute(
                bad_repo,  # type: ignore[arg-type]
                canonical_instrument_id=_NIFTY_ID,
                prediction_timestamp_utc=clock2.current_utc,
            )

    def test_warmup_abstain_vs_strict_required_and_calendar_holidays(self) -> None:
        # 5 trading days including Jan 26? Use Jan 13..Jan 21 with custom holiday Jan 15
        holiday = date(2025, 1, 15)
        cal = build_nse_default_session_calendar(
            holidays=[
                CalendarDayOverride(
                    calendar_date=holiday,
                    is_trading_day=False,
                    reason="Synthetic Test Exchange Holiday",
                )
            ]
        )
        days = _trading_days(date(2025, 1, 13), 5, holidays=[holiday])
        store = self._seeded_store(days)
        pred_ts = datetime(days[-1].year, days[-1].month, days[-1].day, 14, 0, tzinfo=UTC)
        view = CausalDataView(store, SimulationClock(pred_ts))

        # Mix fast feature (lookback 2) + slower feature (lookback 21) -> PARTIAL_ABSTAINED
        cfg_abstain = FeaturePipelineConfig(
            pipeline_id="p_warmup",
            pipeline_version="1.0.0",
            feature_specs=_build_default_specs(["ret_log_1p", "vol_realized_ann_20p"]),
        )
        res = CausalFeaturePipeline(cfg_abstain).compute(
            view,
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=pred_ts,
            calendar=cal,
        )
        assert res.status == FeatureComputationStatus.PARTIAL_ABSTAINED
        assert res.valid_count == 1
        assert res.abstained_count == 1
        assert res.feature_vector.get("ret_log_1p").status == FeatureObservationStatus.VALID
        assert (
            res.feature_vector.get("vol_realized_ann_20p").status
            == FeatureObservationStatus.WARMUP_INCOMPLETE
        )
        with pytest.raises(FeatureCalculationError, match="non-VALID"):
            res.feature_vector.to_numpy_array()

        # STRICT_REQUIRED warmup policy raises immediately
        strict_spec = FeatureSpecification.from_definition(
            DEFAULT_FEATURE_CATALOG.resolve("vol_realized_ann_20p"),
            warmup_policy=WarmupPolicy.STRICT_REQUIRED,
        )
        cfg_strict = FeaturePipelineConfig(
            pipeline_id="p_strict_warmup",
            pipeline_version="1.0.0",
            feature_specs=(strict_spec,),
        )
        with pytest.raises(FeatureWarmupError, match="requires 21 bars"):
            CausalFeaturePipeline(cfg_strict).compute(
                view,
                canonical_instrument_id=_NIFTY_ID,
                prediction_timestamp_utc=pred_ts,
                calendar=cal,
            )

        # Test UNEXCUSED missing trading session (skip days[2] without holiday override)
        gapped_days = [days[0], days[1], days[3], days[4]]
        gapped_store = self._seeded_store(gapped_days)
        gapped_view = CausalDataView(gapped_store, SimulationClock(pred_ts))
        # ret_log_lag1p lookback=3 spans days[1] -> days[3] -> days[4], hitting missing session
        cfg_gap = FeaturePipelineConfig(
            pipeline_id="p_gap",
            pipeline_version="1.0.0",
            feature_specs=_build_default_specs(["ret_log_1p", "ret_log_lag1p"]),
        )
        res_gap = CausalFeaturePipeline(cfg_gap).compute(
            gapped_view,
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=pred_ts,
            calendar=cal,
        )
        # Trailing 2 bars (days[3], days[4]) remain contiguous -> VALID
        assert res_gap.feature_vector.get("ret_log_1p").status == FeatureObservationStatus.VALID
        # Trailing 3 bars cross the unexcused gap -> MISSING_SESSION
        assert (
            res_gap.feature_vector.get("ret_log_lag1p").status
            == FeatureObservationStatus.MISSING_SESSION
        )

    def test_instrument_lifecycle_and_corporate_action_safeguards(self) -> None:
        days = _trading_days(date(2025, 2, 3), 5)
        pred_ts = datetime(days[-1].year, days[-1].month, days[-1].day, 14, 0, tzinfo=UTC)

        # 1. Expired status blocks features cleanly
        expired_ver = _make_active_version(status=InstrumentStatus.EXPIRED)
        exp_store = self._seeded_store(days, version=expired_ver)
        exp_view = CausalDataView(exp_store, SimulationClock(pred_ts))
        cfg = FeaturePipelineConfig(
            pipeline_id="p_life",
            pipeline_version="1.0.0",
            feature_specs=_build_default_specs(["ret_log_1p"]),
        )
        res_exp = CausalFeaturePipeline(cfg).compute(
            exp_view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=pred_ts
        )
        assert res_exp.status == FeatureComputationStatus.FAILED
        assert (
            res_exp.feature_vector.get("ret_log_1p").status
            == FeatureObservationStatus.LIFECYCLE_BLOCKED
        )

        # 1b. FAIL_CLOSED lifecycle raises FeatureLifecycleError directly
        fail_spec = FeatureSpecification.from_definition(
            DEFAULT_FEATURE_CATALOG.resolve("ret_log_1p"),
            missing_data_policy=MissingDataPolicy.FAIL_CLOSED,
        )
        cfg_fail = FeaturePipelineConfig(
            pipeline_id="p_life_fail",
            pipeline_version="1.0.0",
            feature_specs=(fail_spec,),
        )
        with pytest.raises(FeatureLifecycleError, match="EXPIRED"):
            CausalFeaturePipeline(cfg_fail).compute(
                exp_view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=pred_ts
            )

        # 2. Mixed adjusted & unadjusted bars rejected
        mix_store = SQLiteHistoricalStore(":memory:")
        mix_store.save_instrument_versions([_make_active_version()])
        mix_store.save_price_bars(
            [
                _make_daily_bar(
                    days[0],
                    close=Decimal("100"),
                    provenance=_make_provenance(is_adjusted=False),
                ),
                _make_daily_bar(
                    days[1],
                    close=Decimal("101"),
                    adjusted_close=Decimal("101"),
                    provenance=_make_provenance(is_adjusted=True),
                ),
            ]
        )
        mix_view = CausalDataView(mix_store, SimulationClock(pred_ts))
        with pytest.raises(FeatureCorporateActionError, match="Mixed adjusted and unadjusted"):
            CausalFeaturePipeline(cfg).compute(
                mix_view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=pred_ts
            )

        # 3. Unadjusted window crossing split action abstains cleanly (no fake -50% crash!)
        split_days = _trading_days(date(2025, 2, 3), 7)
        split_pred_ts = datetime(
            split_days[-1].year, split_days[-1].month, split_days[-1].day, 14, 0, tzinfo=UTC
        )
        split_ts = datetime(
            split_days[3].year, split_days[3].month, split_days[3].day, 0, 0, tzinfo=UTC
        )
        split_ver = _make_active_version(
            effective_from=split_ts,
            revision_link=InstrumentRevisionLink(
                previous_canonical_id="NSE_EQ:OLD_SPLIT_TEST",
                corporate_action_id="CA_SPLIT_2_1",
                action_type=CorporateActionType.SPLIT,
                adjustment_factor=Decimal("0.5"),
                effective_at_utc=split_ts,
            ),
        )
        split_store = self._seeded_store(split_days, version=split_ver)
        split_view = CausalDataView(split_store, SimulationClock(split_pred_ts))
        cfg_split = FeaturePipelineConfig(
            pipeline_id="p_split",
            pipeline_version="1.0.0",
            feature_specs=_build_default_specs(["ret_cum_log_5p"]),
        )
        res_split = CausalFeaturePipeline(cfg_split).compute(
            split_view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=split_pred_ts
        )
        assert (
            res_split.feature_vector.get("ret_cum_log_5p").status
            == FeatureObservationStatus.CORPORATE_ACTION_UNVERIFIED
        )

        # 4. Adjusted close missing adjustment_factor on SPLIT blocks under strict validation
        adj_ver = _make_active_version(
            effective_from=split_ts,
            revision_link=InstrumentRevisionLink(
                previous_canonical_id="NSE_EQ:OLD_SPLIT_TEST",
                corporate_action_id="CA_SPLIT_UNVERIFIED",
                action_type=CorporateActionType.SPLIT,
                adjustment_factor=None,
                effective_at_utc=split_ts,
            ),
        )
        adj_store = self._seeded_store(
            days, is_adjusted=True, include_adjusted_close=True, version=adj_ver
        )
        adj_view = CausalDataView(adj_store, SimulationClock(pred_ts))
        adj_spec = FeatureSpecification.from_definition(
            DEFAULT_FEATURE_CATALOG.resolve("ret_log_1p"),
            price_basis=PriceSeriesBasis.ADJUSTED_CLOSE,
        )
        cfg_adj = FeaturePipelineConfig(
            pipeline_id="p_adj",
            pipeline_version="1.0.0",
            price_basis=PriceSeriesBasis.ADJUSTED_CLOSE,
            feature_specs=(adj_spec,),
        )
        with pytest.raises(FeatureCorporateActionError, match="without adjustment_factor"):
            CausalFeaturePipeline(cfg_adj).compute(
                adj_view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=pred_ts
            )

        # 5. Verified ADJUSTED_CLOSE series succeeds cleanly when adjustment_factor is present
        good_adj_ver = _make_active_version(
            effective_from=split_ts,
            revision_link=InstrumentRevisionLink(
                previous_canonical_id="NSE_EQ:OLD_SPLIT_TEST",
                corporate_action_id="CA_SPLIT_VERIFIED",
                action_type=CorporateActionType.SPLIT,
                adjustment_factor=Decimal("0.5"),
                effective_at_utc=split_ts,
            ),
        )
        good_adj_store = self._seeded_store(
            split_days,
            is_adjusted=True,
            include_adjusted_close=True,
            version=good_adj_ver,
        )
        res_good_adj = CausalFeaturePipeline(cfg_adj).compute(
            CausalDataView(good_adj_store, SimulationClock(split_pred_ts)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=split_pred_ts,
        )
        assert res_good_adj.status == FeatureComputationStatus.SUCCESS
        assert res_good_adj.valid_count == 1

    def test_quality_filter_trailing_gap_intraday_and_duplicate_date_rejected(self) -> None:
        days = _trading_days(date(2025, 3, 3), 4)
        pred_ts = datetime(days[-1].year, days[-1].month, days[-1].day, 14, 0, tzinfo=UTC)

        # Duplicate exchange local date across two timestamps on same trading day -> rejected
        dup_store = SQLiteHistoricalStore(":memory:")
        dup_store.save_instrument_versions([_make_active_version()])
        b1 = _make_daily_bar(days[0], close=Decimal("100"))
        b2 = HistoricalPriceBar(
            canonical_instrument_id=_NIFTY_ID,
            interval=BarInterval.ONE_DAY,
            observation_timestamp_utc=datetime(
                days[0].year, days[0].month, days[0].day, 10, 5, tzinfo=UTC
            ),
            available_at_utc=datetime(days[0].year, days[0].month, days[0].day, 11, 0, tzinfo=UTC),
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100.5"),
            volume=Decimal("1000"),
            currency="INR",
            provenance=_make_provenance(),
        )
        dup_store.save_price_bars([b1, b2])
        cfg = FeaturePipelineConfig(
            pipeline_id="p_dup",
            pipeline_version="1.0.0",
            feature_specs=_build_default_specs(["ret_log_1p"]),
        )
        with pytest.raises(FeatureMissingDataError, match="Duplicate local exchange date"):
            CausalFeaturePipeline(cfg).compute(
                CausalDataView(dup_store, SimulationClock(pred_ts)),
                canonical_instrument_id=_NIFTY_ID,
                prediction_timestamp_utc=pred_ts,
            )

        # Disallowed bar quality (SUSPECT) abstains cleanly with MISSING_DATA
        suspect_pred_ts = datetime(days[1].year, days[1].month, days[1].day, 14, 0, tzinfo=UTC)
        suspect_store = SQLiteHistoricalStore(":memory:")
        suspect_store.save_instrument_versions([_make_active_version()])
        suspect_store.save_price_bars(
            [
                _make_daily_bar(days[0], close=Decimal("100")),
                _make_daily_bar(
                    days[1], close=Decimal("102"), quality_status=DataQualityStatus.SUSPECT
                ),
            ]
        )
        res_suspect = CausalFeaturePipeline(cfg).compute(
            CausalDataView(suspect_store, SimulationClock(suspect_pred_ts)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=suspect_pred_ts,
        )
        assert res_suspect.status == FeatureComputationStatus.FAILED
        assert (
            res_suspect.feature_vector.get("ret_log_1p").status
            == FeatureObservationStatus.MISSING_DATA
        )

        # Trailing missing expected session (only days[0], days[1] present while pred_ts on days[3])
        stale_store = self._seeded_store(days[:2])
        res_stale = CausalFeaturePipeline(cfg).compute(
            CausalDataView(stale_store, SimulationClock(pred_ts)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=pred_ts,
        )
        assert (
            res_stale.feature_vector.get("ret_log_1p").status
            == FeatureObservationStatus.MISSING_SESSION
        )

        # Intraday FIVE_MINUTES missing bar triggers MISSING_SESSION
        intra_day = days[0]
        base_dt = datetime(intra_day.year, intra_day.month, intra_day.day, 4, 0, tzinfo=UTC)
        intra_store = SQLiteHistoricalStore(":memory:")
        intra_store.save_instrument_versions([_make_active_version()])
        # Bars at 04:00 and 04:10 (skipping 04:05)
        b_i1 = HistoricalPriceBar(
            canonical_instrument_id=_NIFTY_ID,
            interval=BarInterval.FIVE_MINUTES,
            observation_timestamp_utc=base_dt,
            available_at_utc=base_dt + timedelta(minutes=1),
            open=Decimal("100"),
            high=Decimal("101"),
            low=Decimal("99"),
            close=Decimal("100.5"),
            volume=Decimal("500"),
            currency="INR",
            provenance=_make_provenance(),
        )
        b_i2 = HistoricalPriceBar(
            canonical_instrument_id=_NIFTY_ID,
            interval=BarInterval.FIVE_MINUTES,
            observation_timestamp_utc=base_dt + timedelta(minutes=10),
            available_at_utc=base_dt + timedelta(minutes=11),
            open=Decimal("100.5"),
            high=Decimal("102"),
            low=Decimal("100"),
            close=Decimal("101.5"),
            volume=Decimal("600"),
            currency="INR",
            provenance=_make_provenance(),
        )
        intra_store.save_price_bars([b_i1, b_i2])
        intra_spec = FeatureSpecification.from_definition(
            DEFAULT_FEATURE_CATALOG.resolve("ret_log_1p"),
            sampling_interval=BarInterval.FIVE_MINUTES,
        )
        cfg_intra = FeaturePipelineConfig(
            pipeline_id="p_intra_5m",
            pipeline_version="1.0.0",
            sampling_interval=BarInterval.FIVE_MINUTES,
            feature_specs=(intra_spec,),
        )
        intra_pred = base_dt + timedelta(minutes=12)
        res_intra = CausalFeaturePipeline(cfg_intra).compute(
            CausalDataView(intra_store, SimulationClock(intra_pred)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=intra_pred,
        )
        assert (
            res_intra.feature_vector.get("ret_log_1p").status
            == FeatureObservationStatus.MISSING_SESSION
        )

        # Weekend / non-trading day bar flagged cleanly as MISSING_SESSION
        sat = date(2025, 3, 1)  # Saturday
        sat_store = SQLiteHistoricalStore(":memory:")
        sat_store.save_instrument_versions([_make_active_version()])
        sat_store.save_price_bars(
            [
                _make_daily_bar(date(2025, 2, 28), close=Decimal("100")),
                _make_daily_bar(sat, close=Decimal("101")),
            ]
        )
        sat_pred = datetime(2025, 3, 1, 14, 0, tzinfo=UTC)
        res_sat = CausalFeaturePipeline(cfg).compute(
            CausalDataView(sat_store, SimulationClock(sat_pred)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=sat_pred,
        )
        assert (
            res_sat.feature_vector.get("ret_log_1p").status
            == FeatureObservationStatus.MISSING_SESSION
        )

        # Disallowed interval mismatch & quality widening rejected by catalog validation
        restricted_def = FeatureDefinition(
            feature_id="ret_daily_only",
            version="1.0.0",
            family=FeatureFamily.RETURNS,
            formula_description="P_t / P_{t-1} - 1",
            source_fields=("close",),
            lookback_bars=2,
            warmup_bars=2,
            sampling_interval=BarInterval.ONE_DAY,
            supported_intervals=(BarInterval.ONE_DAY,),
            unit=FeatureUnit.SIMPLE_RETURN,
        )
        restricted_cat = FeatureCatalog(catalog_version="1.0.0", definitions=(restricted_def,))
        with pytest.raises(FeatureDefinitionError, match="Sampling interval mismatch"):
            restricted_cat.validate_specification(
                FeatureSpecification.from_definition(
                    restricted_def, sampling_interval=BarInterval.FIVE_MINUTES
                )
            )
        with pytest.raises(FeatureDefinitionError, match="Quality status policy"):
            restricted_cat.validate_specification(
                FeatureSpecification(
                    feature_id="ret_daily_only",
                    version="1.0.0",
                    unit=FeatureUnit.SIMPLE_RETURN,
                    lookback_bars=2,
                    warmup_bars=2,
                    allowed_quality_statuses=(DataQualityStatus.VALID, DataQualityStatus.SUSPECT),
                )
            )

        # Calculator parameter edge guards cleanly raise FeatureCalculationError
        arr5 = np.asarray([100.0, 101.0, 102.0, 103.0, 104.0], dtype=np.float64)
        with pytest.raises(FeatureCalculationError):
            calculate_rolling_log_return_std(arr5, window=1)
        with pytest.raises(FeatureCalculationError):
            calculate_annualized_realized_volatility(arr5, window=0)
        with pytest.raises(FeatureCalculationError):
            calculate_annualized_realized_volatility(arr5, window=2, annualization_factor=-1.0)
        with pytest.raises(FeatureCalculationError):
            calculate_rate_of_change(arr5, window=0)
        with pytest.raises(FeatureCalculationError):
            calculate_price_to_sma_ratio(arr5, window=0)
        with pytest.raises(FeatureCalculationError):
            calculate_lagged_cumulative_return(arr5, window=2, lag=-1)
        with pytest.raises(FeatureCalculationError):
            calculate_sma_ratio(arr5, fast_window=10, slow_window=5)
        with pytest.raises(FeatureCalculationError):
            calculate_ewma_ratio(arr5, fast_span=10, slow_span=5, warmup_window=10)
        with pytest.raises(FeatureCalculationError):
            calculate_efficiency_ratio(arr5, window=0)
        with pytest.raises(FeatureCalculationError):
            calculate_volume_relative_sma(np.zeros(5, dtype=np.float64), window=3)
        with pytest.raises(FeatureCalculationError):
            calculate_relative_atr(
                np.asarray([101.0, 102.0]),
                np.asarray([99.0, 100.0]),
                np.asarray([100.0]),
                window=1,
            )


# ---------------------------------------------------------------------------
# 4. End-to-End Integration, Reproducibility & Architecture Boundary Guards
# ---------------------------------------------------------------------------


class TestIntegrationDeterminismAndBoundaries:
    def test_end_to_end_synthetic_workflow_and_determinism(self) -> None:
        """Verify Store -> CausalDataView -> Pipeline -> FeatureVector + Provenance.

        Note: Synthetic fixture verification validates code correctness and causality only,
        not empirical financial edge on live NSE market history.
        """
        days = _trading_days(date(2025, 1, 2), 90)
        closes = [Decimal(str(22000.0 + i * 12.5 + ((-1) ** i) * 35.0)) for i in range(len(days))]
        bars = [
            _make_daily_bar(
                days[i],
                close=closes[i],
                open_p=closes[i] - Decimal("10"),
                high=closes[i] + Decimal("45"),
                low=closes[i] - Decimal("40"),
                volume=Decimal(500_000 + i * 2_500),
            )
            for i in range(len(days))
        ]

        # Build two stores with shuffled bar insertion orders
        store_a = SQLiteHistoricalStore(":memory:")
        store_b = SQLiteHistoricalStore(":memory:")
        ver = _make_active_version()
        store_a.save_instrument_versions([ver])
        store_b.save_instrument_versions([ver])
        store_a.save_price_bars(bars)
        store_b.save_price_bars(list(reversed(bars)))

        pred_ts = datetime(days[-1].year, days[-1].month, days[-1].day, 15, 0, tzinfo=UTC)
        cfg = FeaturePipelineConfig(
            pipeline_id="e2e_daily_v1",
            pipeline_version="1.0.0",
            feature_specs=_build_default_specs(),  # All 23 catalog features
        )
        pipeline = CausalFeaturePipeline(cfg)

        res_a = pipeline.compute(
            CausalDataView(store_a, SimulationClock(pred_ts)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=pred_ts,
        )
        res_b = pipeline.compute(
            CausalDataView(store_b, SimulationClock(pred_ts)),
            canonical_instrument_id=_NIFTY_ID,
            prediction_timestamp_utc=pred_ts,
        )

        assert res_a.status == FeatureComputationStatus.SUCCESS
        assert res_a.valid_count == len(DEFAULT_FEATURE_CATALOG.definitions) == 23
        assert res_a.abstained_count == 0
        assert res_a.failed_count == 0
        assert res_a.feature_vector.is_complete_valid is True
        assert res_a.provenance.is_synthetic_source is True
        assert res_a.provenance.max_available_at_utc is not None
        assert res_a.provenance.max_available_at_utc <= pred_ts

        # Order-invariant determinism & exact checksum equality
        assert res_a.pipeline_checksum_sha256 == res_b.pipeline_checksum_sha256
        assert res_a.provenance.input_checksum_sha256 == res_b.provenance.input_checksum_sha256
        np.testing.assert_allclose(
            res_a.feature_vector.to_numpy_array(),
            res_b.feature_vector.to_numpy_array(),
            rtol=0.0,
            atol=0.0,
        )

        # Bounded Decimal conversion works cleanly across context boundaries
        dec_map = res_a.feature_vector.to_decimal_dict(decimal_places=8)
        assert len(dec_map) == 23
        assert all(isinstance(v, Decimal) for v in dec_map.values())

        # Pydantic JSON round-trip preserves exact FeatureComputationResult
        round_trip = FeatureComputationResult.model_validate_json(res_a.model_dump_json())
        assert round_trip.pipeline_checksum_sha256 == res_a.pipeline_checksum_sha256
        assert round_trip.feature_vector.feature_ids == res_a.feature_vector.feature_ids

    def test_architecture_isolation_and_no_datetime_now_in_ml(self) -> None:
        # 1. core/, market_data/, and backtesting/ must NEVER import from ml
        for pkg_name in ("core", "market_data", "backtesting"):
            pkg_dir = _ROOT / pkg_name
            for py_path in sorted(pkg_dir.rglob("*.py")):
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            assert alias.name.split(".")[0] != "ml", (
                                f"Forbidden import of ml in {py_path}"
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        assert node.module.split(".")[0] != "ml", (
                            f"Forbidden from-import of ml in {py_path}"
                        )

        # 2. ml/ must NEVER call datetime.now() or import pandas
        ml_dir = _ROOT / "ml"
        for py_path in sorted(ml_dir.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] != "pandas", (
                            f"Forbidden pandas import in {py_path}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] != "pandas", (
                        f"Forbidden pandas import in {py_path}"
                    )
                elif (
                    isinstance(node, ast.Attribute)
                    and node.attr == "now"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "datetime"
                ):
                    raise AssertionError(f"Forbidden datetime.now() in {py_path}")

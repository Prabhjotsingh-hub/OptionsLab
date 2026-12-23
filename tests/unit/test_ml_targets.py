"""Unit and adversarial causality tests for Phase 11.4 ml.targets."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from core.enums import BarInterval, DataQualityStatus
from market_data.historical.enums import CorporateActionType, DataOrigin
from market_data.historical.instruments import (
    HistoricalInstrumentVersion,
    InstrumentRevisionLink,
)
from market_data.historical.quotes import HistoricalDataProvenance, HistoricalPriceBar
from market_data.historical.sqlite_store import SQLiteHistoricalStore
from market_data.instruments import InstrumentKind, InstrumentStatus
from ml.features.enums import MissingDataPolicy, VolatilityAnnualizationBasis
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetCatalog,
    TargetCausalityError,
    TargetDefinition,
    TargetFamily,
    TargetMissingDataError,
    TargetObservation,
    TargetObservationStatus,
    TargetProvenance,
    TargetSeriesStatus,
    TargetSpecification,
    TargetUnit,
    TargetValidationError,
    build_target_series_from_bars,
    build_target_series_from_repository,
)

_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _make_prov(
    *, origin: DataOrigin = DataOrigin.SYNTHETIC, is_adjusted: bool = False
) -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source="SYNTHETIC_TARGET_TEST",
        data_origin=origin,
        dataset_id="ds_tgt_synth",
        is_adjusted=is_adjusted,
    )


def _trading_days(start: date, count: int, *, skip_dates: set[date] | None = None) -> list[date]:
    days: list[date] = []
    cur = start
    skips = skip_dates or set()
    while len(days) < count:
        if cur.weekday() < 5 and cur not in skips:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _make_bars_from_closes(
    closes: list[float],
    *,
    start_date: date = date(2024, 1, 1),
    skip_dates: set[date] | None = None,
    adjusted_closes: list[float] | None = None,
    is_adjusted: bool = False,
    quality_overrides: dict[int, DataQualityStatus] | None = None,
) -> tuple[list[HistoricalPriceBar], list[datetime]]:
    days = _trading_days(start_date, len(closes), skip_dates=skip_dates)
    prov = _make_prov(is_adjusted=is_adjusted)
    qmap = quality_overrides or {}
    bars: list[HistoricalPriceBar] = []
    decisions: list[datetime] = []
    for idx, (d, cl) in enumerate(zip(days, closes, strict=True)):
        obs_ts = datetime(d.year, d.month, d.day, 10, 0, tzinfo=UTC)
        avail_ts = obs_ts + timedelta(hours=2)
        c_dec = Decimal(f"{cl:.4f}")
        ac_dec = Decimal(f"{adjusted_closes[idx]:.4f}") if adjusted_closes is not None else None
        bars.append(
            HistoricalPriceBar(
                canonical_instrument_id=_NIFTY_ID,
                interval=BarInterval.ONE_DAY,
                observation_timestamp_utc=obs_ts,
                available_at_utc=avail_ts,
                open=c_dec,
                high=c_dec + Decimal("2.0"),
                low=c_dec - Decimal("2.0"),
                close=c_dec,
                adjusted_close=ac_dec,
                volume=Decimal("100000"),
                currency="INR",
                quality_status=qmap.get(idx, DataQualityStatus.VALID),
                provenance=prov,
            )
        )
        decisions.append(avail_ts + timedelta(minutes=30))
    return bars, decisions


class TestTargetCatalogAndContracts:
    def test_default_catalog_contains_canonical_t1_t2_t3_targets(self) -> None:
        expected_ids = {
            "fwd_log_ret_1p",
            "fwd_log_ret_5p",
            "fwd_log_ret_20p",
            "fwd_dir_up_1p",
            "fwd_dir_up_5p",
            "fwd_rv_ann_5p",
            "fwd_rv_ann_20p",
            "fwd_logvar_20p",
        }
        present_ids = {d.target_id for d in DEFAULT_TARGET_CATALOG.definitions}
        assert expected_ids.issubset(present_ids)
        for tid in expected_ids:
            defn = DEFAULT_TARGET_CATALOG.resolve(tid)
            assert defn.execution_lag_bars == 1
            spec = TargetSpecification.from_definition(defn)
            assert spec.target_id == tid
            assert spec.horizon_bars == defn.horizon_bars

    def test_catalog_rejects_unknown_target_and_duplicate_definitions(self) -> None:
        with pytest.raises(TargetValidationError, match="Unknown target_id"):
            DEFAULT_TARGET_CATALOG.resolve("fwd_iv_change_1p")

        d1 = DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        with pytest.raises(ValidationError, match="Duplicate target_id"):
            TargetCatalog(catalog_version="1.0.0", definitions=(d1, d1))

    def test_target_definition_rejects_fabricated_domain_combinations(self) -> None:
        with pytest.raises(ValidationError, match="target_id"):
            TargetDefinition(
                target_id="BadId",
                version="1.0.0",
                family=TargetFamily.FWD_LOG_RETURN,
                formula_description="invalid",
                horizon_bars=1,
                unit=TargetUnit.LOG_RETURN,
            )

        with pytest.raises(ValidationError, match="BINARY_CLASS"):
            TargetDefinition(
                target_id="bad_dir",
                version="1.0.0",
                family=TargetFamily.DIR_UP_DOWN,
                formula_description="bad unit",
                horizon_bars=1,
                unit=TargetUnit.LOG_RETURN,
            )

        with pytest.raises(ValidationError, match="volatility/variance unit"):
            TargetDefinition(
                target_id="bad_rv",
                version="1.0.0",
                family=TargetFamily.FWD_REALIZED_VOL,
                formula_description="bad rv unit",
                horizon_bars=5,
                unit=TargetUnit.LOG_RETURN,
                annualization_basis=VolatilityAnnualizationBasis.TRADING_DAYS_252,
            )

    def test_target_observation_causality_and_binary_validation(self) -> None:
        t0 = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
        t1 = t0 + timedelta(hours=2)
        t2 = t0 + timedelta(days=1)
        t3 = t0 + timedelta(days=2)
        t4 = t3 + timedelta(hours=2)
        prov = TargetProvenance(input_checksum_sha256="a" * 64)

        obs = TargetObservation(
            target_id="fwd_dir_up_1p",
            version="1.0.0",
            canonical_instrument_id=_NIFTY_ID,
            observation_timestamp_utc=t0,
            issue_timestamp_utc=t1,
            target_start_utc=t2,
            target_end_utc=t3,
            label_available_at_utc=t4,
            value=1.0,
            unit=TargetUnit.BINARY_CLASS,
            status=TargetObservationStatus.VALID,
            provenance=prov,
        )
        assert obs.value == 1.0

        # Non-binary class value rejected
        with pytest.raises(ValidationError, match=r"0\.0 or 1\.0"):
            TargetObservation(
                target_id="fwd_dir_up_1p",
                version="1.0.0",
                canonical_instrument_id=_NIFTY_ID,
                observation_timestamp_utc=t0,
                issue_timestamp_utc=t1,
                target_start_utc=t2,
                target_end_utc=t3,
                label_available_at_utc=t4,
                value=0.7,
                unit=TargetUnit.BINARY_CLASS,
                status=TargetObservationStatus.VALID,
                provenance=prov,
            )

        # target_start_utc < issue_timestamp_utc blocked as look-ahead causality error
        with pytest.raises((ValidationError, TargetCausalityError), match="target_start_utc"):
            TargetObservation(
                target_id="fwd_log_ret_1p",
                version="1.0.0",
                canonical_instrument_id=_NIFTY_ID,
                observation_timestamp_utc=t0,
                issue_timestamp_utc=t2 + timedelta(minutes=1),
                target_start_utc=t2,
                target_end_utc=t3,
                label_available_at_utc=t4,
                value=0.01,
                unit=TargetUnit.LOG_RETURN,
                status=TargetObservationStatus.VALID,
                provenance=prov,
            )

        # target_end_utc > label_available_at_utc blocked
        with pytest.raises((ValidationError, TargetCausalityError), match="label_available_at_utc"):
            TargetObservation(
                target_id="fwd_log_ret_1p",
                version="1.0.0",
                canonical_instrument_id=_NIFTY_ID,
                observation_timestamp_utc=t0,
                issue_timestamp_utc=t1,
                target_start_utc=t2,
                target_end_utc=t3,
                label_available_at_utc=t3 - timedelta(minutes=1),
                value=0.01,
                unit=TargetUnit.LOG_RETURN,
                status=TargetObservationStatus.VALID,
                provenance=prov,
            )

        with pytest.raises(ValidationError):
            obs.value = 0.0  # type: ignore[misc]


class TestTargetBuildersAndOracles:
    def test_exact_oracles_for_t1_t2_and_t3_with_execution_lag(self) -> None:
        closes = [100.0, 110.0, 121.0, 108.9, 115.0, 118.0, 120.0, 119.0]
        bars, decisions = _make_bars_from_closes(closes)

        # T1: 1-period forward log return issued after bar 0 uses bar 1 -> bar 2: ln(121/110)
        spec_t1 = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        ser_t1 = build_target_series_from_bars(
            bars,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=decisions,
            spec=spec_t1,
        )
        assert ser_t1.status == TargetSeriesStatus.PARTIAL_ABSTAINED
        assert ser_t1.observations[0].status == TargetObservationStatus.VALID
        assert ser_t1.observations[0].observation_timestamp_utc == bars[0].observation_timestamp_utc
        assert ser_t1.observations[0].target_start_utc == bars[1].observation_timestamp_utc
        assert ser_t1.observations[0].target_end_utc == bars[2].observation_timestamp_utc
        assert ser_t1.observations[0].label_available_at_utc == bars[2].available_at_utc
        assert math.isclose(
            ser_t1.observations[0].value or 0.0, math.log(121.0 / 110.0), rel_tol=1e-14
        )
        # Bar 1 -> 2 -> 3: ln(108.9 / 121.0)
        assert math.isclose(
            ser_t1.observations[1].value or 0.0, math.log(108.9 / 121.0), rel_tol=1e-14
        )
        # Last 2 decisions cannot complete lag=1 + horizon=1 without future bars
        assert ser_t1.observations[-1].status == TargetObservationStatus.MISSING_ENDPOINT_BAR
        assert ser_t1.observations[-2].status == TargetObservationStatus.MISSING_ENDPOINT_BAR

        # T2: DIR_UP_DOWN 1-period with cost threshold: positive vs negative
        spec_t2 = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p")
        )
        ser_t2 = build_target_series_from_bars(
            bars,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=decisions,
            spec=spec_t2,
        )
        assert ser_t2.observations[0].value == 1.0
        assert ser_t2.observations[1].value == 0.0

        # T3: 5-period forward realized vol issued after bar 0 spans bars[1..6]
        spec_t3 = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p")
        )
        ser_t3 = build_target_series_from_bars(
            bars,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=decisions[:3],
            spec=spec_t3,
        )
        r_seg = [math.log(closes[k] / closes[k - 1]) for k in range(2, 7)]
        expected_rv = math.sqrt((252.0 / 5.0) * sum(r * r for r in r_seg))
        assert ser_t3.observations[0].status == TargetObservationStatus.VALID
        assert ser_t3.observations[0].target_start_utc == bars[1].observation_timestamp_utc
        assert ser_t3.observations[0].target_end_utc == bars[6].observation_timestamp_utc
        assert math.isclose(ser_t3.observations[0].value or 0.0, expected_rv, rel_tol=1e-14)

        # Log-variance variant matches ln(rv^2)
        defn_lv = TargetDefinition(
            target_id="fwd_logvar_5p",
            version="1.0.0",
            family=TargetFamily.FWD_REALIZED_VOL,
            formula_description="5-bar fwd log variance",
            horizon_bars=5,
            unit=TargetUnit.LOG_VARIANCE,
            annualization_basis=VolatilityAnnualizationBasis.TRADING_DAYS_252,
        )
        cat_ext = TargetCatalog(
            catalog_version="1.0.0",
            definitions=(*DEFAULT_TARGET_CATALOG.definitions, defn_lv),
        )
        spec_lv = TargetSpecification.from_definition(defn_lv)
        ser_lv = build_target_series_from_bars(
            bars,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=decisions[:2],
            spec=spec_lv,
            catalog=cat_ext,
        )
        assert math.isclose(
            ser_lv.observations[0].value or 0.0, math.log(expected_rv * expected_rv), rel_tol=1e-14
        )

    def test_calendar_gap_quality_flag_and_fail_closed_behavior(self) -> None:
        # Remove Wednesday 2024-01-03 without registering it as holiday -> NSE calendar sees gap
        closes = [100.0, 102.0, 104.0, 103.0, 105.0, 106.0]
        bars, decisions = _make_bars_from_closes(
            closes,
            start_date=date(2024, 1, 1),
            skip_dates={date(2024, 1, 3)},
        )
        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p"))
        ser = build_target_series_from_bars(
            bars,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=[decisions[0], decisions[2]],
            spec=spec,
        )
        # decision[0] -> span bar 1 (Jan 2) to bar 2 (Jan 4) skips Jan 3 -> MISSING_SESSION
        assert ser.observations[0].status == TargetObservationStatus.MISSING_SESSION
        assert ser.observations[1].status == TargetObservationStatus.VALID

        # FAIL_CLOSED raises TargetMissingDataError on missing session or bad quality
        spec_fail = spec.model_copy(update={"missing_data_policy": MissingDataPolicy.FAIL_CLOSED})
        with pytest.raises(TargetMissingDataError, match="Missing trading session"):
            build_target_series_from_bars(
                bars,
                canonical_instrument_id=_NIFTY_ID,
                decision_timestamps_utc=[decisions[0]],
                spec=spec_fail,
            )

        # Disallowed bar quality inside horizon abstains or raises
        bars_q, dec_q = _make_bars_from_closes(
            closes,
            start_date=date(2024, 1, 1),
            quality_overrides={2: DataQualityStatus.STALE},
        )
        ser_q = build_target_series_from_bars(
            bars_q,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=[dec_q[0]],
            spec=spec,
        )
        assert ser_q.observations[0].status == TargetObservationStatus.MISSING_ENDPOINT_BAR

    def test_capital_action_boundary_blocks_unadjusted_horizon(self) -> None:
        closes = [100.0, 102.0, 52.0, 53.0, 54.0]
        bars, decisions = _make_bars_from_closes(closes, start_date=date(2024, 1, 1))
        eff_dt = bars[2].observation_timestamp_utc
        inst_ver = HistoricalInstrumentVersion(
            canonical_instrument_id=_NIFTY_ID,
            underlying_id="NIFTY50",
            exchange="NSE",
            segment="NSE_INDEX",
            instrument_kind=InstrumentKind.INDEX,
            trading_symbol="NIFTY 50",
            currency="INR",
            status=InstrumentStatus.ACTIVE,
            effective_from_utc=eff_dt,
            available_at_utc=eff_dt,
            source_provider="SYNTHETIC",
            revision_link=InstrumentRevisionLink(
                previous_canonical_id="NSE_INDEX:NIFTY 50_PRE",
                action_type=CorporateActionType.SPLIT,
                effective_at_utc=eff_dt,
            ),
        )
        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p"))
        ser = build_target_series_from_bars(
            bars,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=[decisions[0], decisions[2]],
            spec=spec,
            instrument_version=inst_ver,
        )
        # dec[0] spans bar 1 -> bar 2 crossing split at eff_dt
        assert ser.observations[0].status == TargetObservationStatus.CORPORATE_ACTION_UNVERIFIED
        # dec[2] spans bar 3 -> bar 4 after split -> VALID
        assert ser.observations[1].status == TargetObservationStatus.VALID

        # Repository loader automatically inspects stored split version without manual arg
        store_ca = SQLiteHistoricalStore(":memory:")
        store_ca.save_instrument_versions([inst_ver])
        store_ca.save_price_bars(bars)
        ser_repo_ca = build_target_series_from_repository(
            store_ca,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=[decisions[0], decisions[2]],
            spec=spec,
        )
        assert (
            ser_repo_ca.observations[0].status
            == TargetObservationStatus.CORPORATE_ACTION_UNVERIFIED
        )
        assert ser_repo_ca.observations[1].status == TargetObservationStatus.VALID

    def test_repository_loader_and_adverse_causality_checks(self) -> None:
        closes = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
        bars, decisions = _make_bars_from_closes(closes, start_date=date(2024, 1, 1))
        store = SQLiteHistoricalStore(":memory:")
        ver = HistoricalInstrumentVersion(
            canonical_instrument_id=_NIFTY_ID,
            underlying_id="NIFTY50",
            exchange="NSE",
            segment="NSE_INDEX",
            instrument_kind=InstrumentKind.INDEX,
            trading_symbol="NIFTY 50",
            currency="INR",
            status=InstrumentStatus.ACTIVE,
            effective_from_utc=datetime(2020, 1, 1, tzinfo=UTC),
            available_at_utc=datetime(2020, 1, 1, tzinfo=UTC),
            source_provider="SYNTHETIC",
        )
        store.save_instrument_versions([ver])
        store.save_price_bars(bars)

        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p"))
        ser_repo = build_target_series_from_repository(
            store,
            canonical_instrument_id=_NIFTY_ID,
            decision_timestamps_utc=decisions[:3],
            spec=spec,
        )
        assert ser_repo.valid_count == 3
        assert ser_repo.observations[0].provenance.is_synthetic_source is True

        # Non-increasing decision timestamps raise TargetCausalityError
        with pytest.raises(TargetCausalityError, match="strictly increase"):
            build_target_series_from_bars(
                bars,
                canonical_instrument_id=_NIFTY_ID,
                decision_timestamps_utc=[decisions[0], decisions[0]],
                spec=spec,
            )

        # Anchor bar after next-day start due to delayed availability triggers causality guard
        bad_issue = bars[1].observation_timestamp_utc + timedelta(hours=1)
        spec_fail = spec.model_copy(update={"missing_data_policy": MissingDataPolicy.FAIL_CLOSED})
        delayed_bars = [
            bars[0],
            bars[1].model_copy(update={"available_at_utc": bad_issue + timedelta(hours=5)}),
            bars[2],
            bars[3],
        ]
        with pytest.raises(TargetCausalityError, match="target_start_utc"):
            build_target_series_from_bars(
                delayed_bars,
                canonical_instrument_id=_NIFTY_ID,
                decision_timestamps_utc=[bad_issue],
                spec=spec_fail,
            )

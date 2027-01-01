"""Phase 13.4 integration tests against authentic Q4 2026 NSE + 2022-2026 RBI WSS datasets."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from market_data.foundation import (
    PHASE134_CONTINUOUS_WINDOW_END,
    PHASE134_CONTINUOUS_WINDOW_START,
    CompletenessStatus,
    HistoricalFoundationRepository,
    ReferenceRateBenchmark,
    assess_dataset_quality,
    build_nse_phase134_calendar,
    compute_bytes_sha256,
    integrate_phase134_expanded_nse_sources,
)

_SOURCES_DIR = Path("data/historical_nse/sources")
_MAN133_PATH = _SOURCES_DIR / "manifests" / "nse_acquisition_manifest.json"
_MAN134_PATH = _SOURCES_DIR / "manifests" / "nse_phase134_expansion_manifest.json"

pytestmark = pytest.mark.skipif(
    not (_MAN133_PATH.exists() and _MAN134_PATH.exists()),
    reason="Authentic Phase 13.4 NSE & RBI WSS source manifests not present in workspace.",
)


def test_phase134_combined_325_files_sha256_q4_continuity_and_rbi_weeks() -> None:
    m133 = json.loads(_MAN133_PATH.read_text(encoding="utf-8"))
    m134 = json.loads(_MAN134_PATH.read_text(encoding="utf-8"))
    all_entries = list(m133["files"]) + list(m134["files"])
    assert len(m133["files"]) == 58
    assert len(m134["files"]) == 267
    assert len(all_entries) == 325

    fo_dates: set[date] = set()
    cm_dates: set[date] = set()
    ix_dates: set[date] = set()
    rbi_pub_dates: set[date] = set()

    for entry in all_entries:
        fpath = _SOURCES_DIR / str(entry["relative_path"])
        assert fpath.exists(), f"Missing acquired artifact: {fpath}"
        raw = fpath.read_bytes()
        assert len(raw) == entry["byte_size"]
        assert compute_bytes_sha256(raw) == entry["sha256"]
        cat = str(entry["category"])
        if entry.get("trade_date"):
            td = date.fromisoformat(str(entry["trade_date"]))
            if cat == "fo_bhavcopy":
                fo_dates.add(td)
            elif cat == "cm_bhavcopy":
                cm_dates.add(td)
            elif cat == "indices_vix":
                ix_dates.add(td)
        if cat == "rates_rbi_wss":
            rbi_pub_dates.add(date.fromisoformat(str(entry["publication_date"])))

    cal = build_nse_phase134_calendar()
    expected_q4: list[date] = []
    cur = PHASE134_CONTINUOUS_WINDOW_START
    while cur <= PHASE134_CONTINUOUS_WINDOW_END:
        if cal.is_trading_day(cur):
            expected_q4.append(cur)
        cur += timedelta(days=1)

    assert len(expected_q4) == 60
    assert date(2026, 11, 8) in expected_q4  # Diwali Laxmi Pujan Muhurat special session
    assert date(2026, 11, 10) not in expected_q4  # Diwali Balipratipada closure
    assert [d for d in expected_q4 if d not in fo_dates] == []
    assert [d for d in expected_q4 if d not in cm_dates] == []
    assert [d for d in expected_q4 if d not in ix_dates] == []
    assert len(fo_dates) == 73
    assert len(rbi_pub_dates) == 88


def test_phase134_continuous_subwindow_e2e_rates_ca_replay_and_missing_session_gate(
    tmp_path: Path,
) -> None:
    # Run contiguous 7-session span 2026-11-02 .. 2026-11-09 (Mon-Fri + Sunday Muhurat + Mon)
    window_dates = (
        date(2026, 11, 2),
        date(2026, 11, 3),
        date(2026, 11, 4),
        date(2026, 11, 5),
        date(2026, 11, 6),
        date(2026, 11, 8),
        date(2026, 11, 9),
    )
    store_full = tmp_path / "full_win"
    res = integrate_phase134_expanded_nse_sources(
        sources_dir=_SOURCES_DIR,
        store_dir=store_full,
        target_underlyings=("NIFTY", "RELIANCE", "INFY", "HDFCBANK", "TCS"),
        include_upstox_bod=True,
        selected_trade_dates=window_dates,
        continuous_window_start=date(2026, 11, 2),
        continuous_window_end=date(2026, 11, 9),
    )
    assert res.manifest_count == 325
    assert res.rbi_wss_outcome is not None
    assert res.rbi_wss_outcome.ingestion_record.accepted_count >= 1000
    assert res.corporate_actions_outcome is not None
    assert res.corporate_actions_outcome.ingestion_record.accepted_count > 10
    assert res.holiday_master_overrides_count >= 16
    assert (
        HistoricalFoundationRepository(store_full).foundation_store.get_source_manifest(
            "man_rbi_wss_2022_2026_v1"
        )
        is not None
    )

    qr = res.quality_report
    assert qr.overall_completeness == CompletenessStatus.PARTIALLY_COMPLETE
    assert qr.ready_for_continuous_walk_forward is False
    assert qr.ready_for_observed_l1_backtesting is False
    assert qr.ready_for_structural_parser_and_regime_research is True
    assert qr.section_statuses["risk_free_rates"] == CompletenessStatus.PARTIALLY_COMPLETE
    assert qr.section_statuses["observed_l1_quotes"] == CompletenessStatus.UNAVAILABLE
    assert qr.metrics.risk_free_rate_count >= 1000
    assert qr.metrics.corporate_action_count > 10
    assert qr.metrics.conflict_record_count == 0
    assert qr.metrics.invalid_price_count == 0
    assert qr.metrics.observed_l1_quote_count == 0

    cw = qr.continuous_window
    assert cw is not None
    assert cw.expected_sessions == 7
    assert cw.observed_sessions == 7
    assert cw.missing_session_dates == ()
    assert cw.session_completeness_ratio == Decimal("1.0000")
    assert cw.continuous_eod_window_complete is True
    assert cw.ready_for_observed_l1_walk_forward is False

    # Catalog includes all 7 reproducible datasets including RBI WSS rates
    cat_ids = {e.dataset_identifier for e in res.dataset_catalog.entries}
    assert "RBI_WSS_RISK_FREE_RATES_2022_2026" in cat_ids
    assert len(cat_ids) == 7

    # Causal rate & INFY Nov 3 Rs 26 interim dividend + FATAX73524 + Q4 lot lookups
    repo = HistoricalFoundationRepository(store_full)
    fstore = repo.foundation_store
    # Verify non-Bhavcopy Q4 holiday lot sizes match Q4 2026 contracts (not stale 550 / 175)
    assert fstore.get_lot_size_as_of(
        underlying_symbol="HDFCBANK", target_date=date(2026, 10, 2)
    ).lot_size == Decimal("650")  # type: ignore[union-attr]
    assert fstore.get_lot_size_as_of(
        underlying_symbol="TCS", target_date=date(2026, 10, 2)
    ).lot_size == Decimal("225")  # type: ignore[union-attr]
    # Verify staggered Q4 active+forward lot sizes on 2026-11-02 (DEC-26 + JAN-27)
    assert {
        lr.lot_size.normalize()
        for lr in fstore.list_lot_sizes_as_of(
            underlying_symbol="INFY", target_date=date(2026, 11, 2)
        )
    } == {Decimal("400"), Decimal("500")}
    assert {
        lr.lot_size.normalize()
        for lr in fstore.list_lot_sizes_as_of(
            underlying_symbol="HDFCBANK", target_date=date(2026, 11, 2)
        )
    } == {Decimal("650"), Decimal("750")}
    assert {
        lr.lot_size.normalize()
        for lr in fstore.list_lot_sizes_as_of(
            underlying_symbol="TCS", target_date=date(2026, 11, 2)
        )
    } == {Decimal("225"), Decimal("250")}
    # Verify effective-dated FATAX73524 fee schedule on Muhurat 2026-11-08
    fee_muhurat = fstore.get_fee_schedule_as_of(
        exchange="NSE", segment="FO", trade_date=date(2026, 11, 8)
    )
    assert fee_muhurat is not None
    assert fee_muhurat.stt_sell_rate_on_premium == Decimal("0.0015")
    assert fee_muhurat.exchange_txn_rate_on_premium == Decimal("0.0003503")
    # Verify missing required underlying inside window fails closed (Audit M2)
    q_missing_sym = assess_dataset_quality(
        repo,
        report_id="q_missing_sym",
        calendar=build_nse_phase134_calendar(),
        expected_underlyings=("NIFTY", "RELIANCE", "INFY", "HDFCBANK", "TCS", "ABSENT_SYM"),
        continuous_window_start=date(2026, 11, 2),
        continuous_window_end=date(2026, 11, 9),
    )
    assert q_missing_sym.continuous_window is not None
    assert q_missing_sym.continuous_window.continuous_eod_window_complete is False

    tbill = fstore.get_risk_free_rate_as_of(
        benchmark=ReferenceRateBenchmark.RBI_91D_TBILL,
        tenor_days=91,
        as_of_utc=datetime(2026, 11, 9, 13, 0, tzinfo=UTC),
    )
    assert tbill is not None and tbill.observation_date <= date(2026, 11, 9)
    assert (
        fstore.get_risk_free_rate_as_of(
            benchmark=ReferenceRateBenchmark.FBIL_OVERNIGHT_MIBOR,
            tenor_days=1,
            as_of_utc=datetime(2026, 11, 9, 13, 0, tzinfo=UTC),
        )
        is None
    )
    infy_cas = fstore.query_corporate_actions(
        underlying_id="NSE:EQ:INFY",
        clock_utc=datetime(2026, 11, 9, 13, 0, tzinfo=UTC),
    )
    assert any(
        ev.action.ex_date == date(2026, 11, 3)
        and ev.action.cash_adjustment_per_unit == Decimal("26")
        for ev in infy_cas
    )

    # Idempotent replay yields zero conflicts
    res_rep = integrate_phase134_expanded_nse_sources(
        sources_dir=_SOURCES_DIR,
        store_dir=store_full,
        target_underlyings=("NIFTY", "RELIANCE", "INFY", "HDFCBANK", "TCS"),
        include_upstox_bod=True,
        selected_trade_dates=(date(2026, 11, 8), date(2026, 11, 9)),
        continuous_window_start=date(2026, 11, 2),
        continuous_window_end=date(2026, 11, 9),
    )
    assert all(b.ingestion_record.is_idempotent_replay for b in res_rep.bhavcopy_outcomes)
    assert res_rep.rbi_wss_outcome is not None
    assert res_rep.rbi_wss_outcome.ingestion_record.is_idempotent_replay is True
    assert repo.verify_integrity().is_healthy is True

    # Missing 1 session (drop 2026-11-08 Muhurat) fails closed on windowed continuity
    store_gap = tmp_path / "gap_win"
    res_gap = integrate_phase134_expanded_nse_sources(
        sources_dir=_SOURCES_DIR,
        store_dir=store_gap,
        target_underlyings=("NIFTY",),
        include_upstox_bod=False,
        selected_trade_dates=(
            date(2026, 11, 2),
            date(2026, 11, 3),
            date(2026, 11, 4),
            date(2026, 11, 5),
            date(2026, 11, 6),
            date(2026, 11, 9),
        ),
        continuous_window_start=date(2026, 11, 2),
        continuous_window_end=date(2026, 11, 9),
    )
    gw = res_gap.quality_report.continuous_window
    assert gw is not None
    assert gw.expected_sessions == 7
    assert gw.observed_sessions == 6
    assert gw.missing_session_dates == (date(2026, 11, 8),)
    assert gw.continuous_eod_window_complete is False

    # Corrupting RBI Parquet fails provenance integrity check
    repo_gap = HistoricalFoundationRepository(store_gap)
    rf_pq = next((repo_gap.parquet_store.normalized_root / "RISK_FREE_RATE").rglob("data.parquet"))
    rf_pq.write_bytes(b"corrupt-rf-parquet")
    q_corrupt = assess_dataset_quality(
        repo_gap,
        report_id="q_corrupt_rf",
        calendar=build_nse_phase134_calendar(),
    )
    assert q_corrupt.metrics.provenance_integrity_verified is False

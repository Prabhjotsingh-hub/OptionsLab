"""Phase 13.3 integration tests against authentic acquired NSE & Upstox datasets."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from market_data.foundation import (
    AcquisitionAccessStatus,
    CompletenessStatus,
    FormatSupportStatus,
    FoundationDatasetKind,
    HistoricalFoundationRepository,
    SourceFormatKind,
    SourceManifest,
    build_nse_phase133_calendar,
    compute_bytes_sha256,
    derive_historical_contracts_from_bhavcopy,
    integrate_historical_nse_sources,
    parse_nse_equity_master_adapter,
    resolve_legacy_nse_lot_size,
)
from market_data.historical.enums import DataOrigin
from market_data.historical.storage import HistoricalQueryFilter

_SOURCES_DIR = Path("data/historical_nse/sources")
_MANIFEST_PATH = _SOURCES_DIR / "manifests" / "nse_acquisition_manifest.json"

pytestmark = pytest.mark.skipif(
    not _MANIFEST_PATH.exists(),
    reason="Authentic Phase 13.3 NSE source files not present in workspace.",
)


def test_authentic_acquired_manifest_has_58_verified_files_and_valid_sha256() -> None:
    manifest_data = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest_data["files"]
    assert len(files) == 58
    for entry in files:
        fpath = _SOURCES_DIR / entry["relative_path"]
        assert fpath.exists(), f"Missing acquired file {fpath}"
        raw = fpath.read_bytes()
        assert len(raw) == entry["byte_size"]
        assert compute_bytes_sha256(raw) == entry["sha256"]


def test_authentic_nse_integration_regimes_incremental_revisions_and_idempotency(
    tmp_path: Path,
) -> None:
    # Run key regime milestones across Legacy (2022-03-31) & UDiFF (2024-10-28, 2024-11-28,
    # 2025-09-30 Tue monthly) + EQUITY_L + Upstox BOD NSE.json.gz
    res = integrate_historical_nse_sources(
        sources_dir=_SOURCES_DIR,
        store_dir=tmp_path,
        target_underlyings=("NIFTY", "RELIANCE", "TCS"),
        include_upstox_bod=True,
        selected_trade_dates=(
            date(2022, 3, 31),
            date(2024, 10, 28),
            date(2024, 11, 28),
            date(2025, 9, 30),
        ),
    )
    assert res.manifest_count == 58
    assert len(res.acquired_sources) == 58
    assert all(
        a.access_status == AcquisitionAccessStatus.ACQUIRED_OFFICIAL for a in res.acquired_sources
    )
    assert len(res.bhavcopy_outcomes) == 4
    assert len(res.cm_equity_outcomes) == 4
    assert len(res.index_outcomes) == 4
    assert len(res.india_vix_outcomes) == 4
    assert res.circulars_outcome is not None
    assert res.lot_sizes_outcome is not None
    assert res.equity_master_outcome is not None
    assert res.upstox_bod_outcome is not None

    qr = res.quality_report
    assert qr.overall_completeness == CompletenessStatus.PARTIALLY_COMPLETE
    assert qr.ready_for_continuous_walk_forward is False
    assert qr.ready_for_observed_l1_backtesting is False
    assert qr.ready_for_structural_parser_and_regime_research is True
    assert qr.section_statuses["observed_l1_quotes"] == CompletenessStatus.UNAVAILABLE
    assert qr.section_statuses["risk_free_rates"] == CompletenessStatus.UNAVAILABLE
    assert qr.metrics.conflict_record_count == 0
    assert qr.metrics.invalid_price_count == 0
    assert qr.metrics.observed_l1_quote_count == 0
    assert qr.metrics.corporate_action_consistent is True
    assert qr.metrics.contract_spec_consistent is True
    assert qr.metrics.fee_schedule_coverage_complete is True
    assert qr.metrics.provenance_integrity_verified is True

    cat = res.dataset_catalog
    assert len(cat.blocked_sources) == 2
    assert {b.dataset_kind for b in cat.blocked_sources} == {FoundationDatasetKind.RISK_FREE_RATE}
    im_entry = next(
        e for e in cat.entries if e.dataset_identifier == "NSE_AND_UPSTOX_INSTRUMENT_MASTER_2026"
    )
    assert {"NIFTY", "FINNIFTY", "BANKNIFTY", "RELIANCE", "TCS", "INFY", "HDFCBANK"}.issubset(
        set(im_entry.instruments)
    )

    # Incremental pass (2025-03-27 after 2024-11-28) hydrates open contracts & chains :V2_L75
    res_inc = integrate_historical_nse_sources(
        sources_dir=_SOURCES_DIR,
        store_dir=tmp_path,
        target_underlyings=("NIFTY",),
        include_upstox_bod=True,
        selected_trade_dates=(date(2025, 3, 27),),
    )
    assert res_inc.quality_report.metrics.conflict_record_count == 0

    repo = HistoricalFoundationRepository(tmp_path)
    fstore = repo.foundation_store
    nifty_contracts = repo.query_option_contracts(
        HistoricalQueryFilter(underlying_id="NSE:INDEX:NIFTY", limit=25_000)
    )
    rev_contracts = [c for c in nifty_contracts if ":V2_L75" in c.canonical_contract_id]
    assert len(rev_contracts) > 0
    assert all(c.instrument.revision_link is not None for c in rev_contracts)

    # Verify effective-dated lot sizes accurately match Legacy & UDiFF dates
    assert fstore.get_lot_size_as_of(
        underlying_symbol="NIFTY", target_date=date(2022, 3, 31)
    ).lot_size == Decimal("50")  # type: ignore[union-attr]
    assert fstore.get_lot_size_as_of(
        underlying_symbol="TCS", target_date=date(2022, 3, 31)
    ).lot_size == Decimal("150")  # type: ignore[union-attr]
    assert fstore.get_lot_size_as_of(
        underlying_symbol="NIFTY", target_date=date(2024, 11, 19)
    ).lot_size == Decimal("25")  # type: ignore[union-attr]
    assert fstore.get_lot_size_as_of(
        underlying_symbol="NIFTY", target_date=date(2025, 3, 27)
    ).lot_size == Decimal("75")  # type: ignore[union-attr]
    assert fstore.get_lot_size_as_of(
        underlying_symbol="NIFTY", target_date=date(2026, 3, 24)
    ).lot_size == Decimal("65")  # type: ignore[union-attr]
    assert fstore.get_lot_size_as_of(
        underlying_symbol="BANKNIFTY", target_date=date(2022, 3, 31)
    ).lot_size == Decimal("25")  # type: ignore[union-attr]
    assert fstore.get_lot_size_as_of(
        underlying_symbol="BANKNIFTY", target_date=date(2024, 11, 28)
    ).lot_size == Decimal("30")  # type: ignore[union-attr]
    assert fstore.get_lot_size_as_of(
        underlying_symbol="TCS", target_date=date(2026, 12, 23)
    ).lot_size == Decimal("175")  # type: ignore[union-attr]

    # Fee regime selection across FATAX56235 / FATAX63809+FA64232 / FATAX73524
    assert fstore.get_fee_schedule_as_of(
        exchange="NSE", segment="FO", trade_date=date(2022, 3, 31)
    ).stt_sell_rate_on_premium == Decimal("0.0005")
    assert fstore.get_fee_schedule_as_of(
        exchange="NSE", segment="FO", trade_date=date(2023, 5, 15)
    ).stt_sell_rate_on_premium == Decimal("0.000625")
    fee_2025 = fstore.get_fee_schedule_as_of(
        exchange="NSE", segment="FO", trade_date=date(2025, 9, 2)
    )
    assert fee_2025.stt_sell_rate_on_premium == Decimal("0.0010")
    assert fee_2025.exchange_txn_rate_on_premium == Decimal("0.0003503")
    fee_2026 = fstore.get_fee_schedule_as_of(
        exchange="NSE", segment="FO", trade_date=date(2026, 4, 15)
    )
    assert fee_2026.stt_sell_rate_on_premium == Decimal("0.0015")
    assert fee_2026.stt_exercise_rate_on_settlement == Decimal("0.0015")

    # Causal Corporate Action lookup (FAOP64621 RELIANCE bonus announced Oct 18 2024 13:00Z)
    pre_ann = fstore.query_corporate_actions(
        underlying_id="NSE:EQ:RELIANCE",
        clock_utc=datetime(2024, 10, 18, 12, 0, tzinfo=UTC),
    )
    post_ann = fstore.query_corporate_actions(
        underlying_id="NSE:EQ:RELIANCE",
        clock_utc=datetime(2024, 10, 18, 13, 30, tzinfo=UTC),
    )
    assert len(pre_ann) == 0
    assert len(post_ann) == 1
    assert post_ann[0].action.multiplier_adjustment_factor == Decimal("2")

    # Election holiday May 20 2024 & Tuesday expiry rules
    cal = build_nse_phase133_calendar()
    assert cal.is_trading_day(date(2024, 5, 20)) is False
    assert cal.is_trading_day(date(2025, 9, 2)) is True

    # Idempotent replay on same store produces zero duplicates or conflicts
    res_replay = integrate_historical_nse_sources(
        sources_dir=_SOURCES_DIR,
        store_dir=tmp_path,
        target_underlyings=("NIFTY", "RELIANCE", "TCS"),
        include_upstox_bod=True,
        selected_trade_dates=(date(2022, 3, 31), date(2024, 10, 28)),
    )
    assert all(b.ingestion_record.is_idempotent_replay for b in res_replay.bhavcopy_outcomes)
    assert res_replay.quality_report.metrics.conflict_record_count == 0
    assert repo.verify_integrity().is_healthy is True


def test_udiff_reliance_bonus_transition_and_equity_master_real_files() -> None:
    eq_path = _SOURCES_DIR / "reference" / "EQUITY_L.csv"
    eq_bytes = eq_path.read_bytes()
    eq_man = SourceManifest(
        manifest_id="man_eq_l_int",
        dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
        source_format=SourceFormatKind.NSE_EQUITY_MASTER_CSV,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="nse_equity_l",
        dataset_version="nse-eql-20261228-v1",
        raw_relative_path="reference/EQUITY_L.csv",
        raw_sha256=compute_bytes_sha256(eq_bytes),
        byte_size=len(eq_bytes),
        retrieved_at_utc=datetime(2026, 12, 28, tzinfo=UTC),
        available_at_utc=datetime(2026, 12, 28, tzinfo=UTC),
        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
        circular_or_doc_reference="EQUITY_L.csv",
    )
    eq_rows = parse_nse_equity_master_adapter(
        eq_path, manifest=eq_man, filter_symbols=("RELIANCE", "TCS", "INFY", "HDFCBANK")
    )
    assert {r.symbol for r in eq_rows} == {"RELIANCE", "TCS", "INFY", "HDFCBANK"}

    # Verify authentic RELIANCE lot-size 250 -> 500 doubling across Oct 25 -> Oct 28 2024
    fo_pre = _SOURCES_DIR / "bhavcopy_fo" / "fo_2024-10-25_udiff.csv.zip"
    fo_ex = _SOURCES_DIR / "bhavcopy_fo" / "fo_2024-10-28_udiff.csv.zip"
    c_pre = derive_historical_contracts_from_bhavcopy(
        fo_pre, dataset_version="rel-pre-v1", filter_symbols=("RELIANCE",)
    )
    c_ex = derive_historical_contracts_from_bhavcopy(
        fo_ex, dataset_version="rel-ex-v1", filter_symbols=("RELIANCE",)
    )
    assert {c.lot_size for c in c_pre} == {Decimal("250")}
    assert {c.lot_size for c in c_ex} == {Decimal("500")}
    assert resolve_legacy_nse_lot_size("RELIANCE", date(2022, 3, 31), date(2022, 3, 31)) == Decimal(
        "250"
    )

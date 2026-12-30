"""Phase 13.3 unit tests for verified raw adapters, catalog quality & L1 readiness."""

from __future__ import annotations

import gzip
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import SecretStr

from config.settings import AppSettings
from core.enums import (
    AssetCategory,
    DataLatencyClass,
    ExerciseStyle,
    OptionType,
    TradingSessionStatus,
)
from core.exceptions import ProviderAuthenticationError
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    OptionChainEntry,
    OptionChainSnapshot,
    UnderlyingQuote,
)
from core.models.option import OptionContract
from market_data.foundation import (
    ChainAssemblyError,
    CompletenessStatus,
    DatasetCatalog,
    DatasetQualityMetrics,
    FormatSupportStatus,
    FoundationDatasetKind,
    FoundationIngestionPipeline,
    FoundationValidationError,
    HistoricalFoundationRepository,
    Phase13DatasetQualityReport,
    SourceFormatKind,
    SourceManifest,
    UnverifiedSourceFormatError,
    UpstoxProspectiveL1Recorder,
    assess_dataset_quality,
    build_dataset_catalog,
    build_nse_phase133_calendar,
    compute_bytes_sha256,
    derive_historical_contracts_from_bhavcopy,
    inspect_upstox_l1_readiness,
    list_source_format_support,
    parse_canonical_circular_reference_bundle,
    parse_nse_cm_equity_eod_adapter,
    parse_nse_equity_master_adapter,
    parse_nse_fo_mktlots_adapter,
    parse_nse_indices_daily_adapter,
    parse_raw_rbi_fbil_rates_csv,
    parse_udiff_fo_bhavcopy_adapter,
    parse_upstox_bod_instruments_adapter,
)
from market_data.historical.enums import ConflictPolicy, DataOrigin, HistoricalDataGrade
from market_data.historical.exceptions import HistoricalValidationError
from market_data.historical.quotes import HistoricalOptionQuote, HistoricalUnderlyingObservation
from market_data.streaming import StreamEventKind, StreamSubscriptionMode, StreamTickEvent


def _manifest(
    *,
    manifest_id: str,
    kind: FoundationDatasetKind,
    fmt: SourceFormatKind,
    raw_bytes: bytes,
    rel_path: str,
    avail_utc: datetime | None = None,
) -> SourceManifest:
    return SourceManifest(
        manifest_id=manifest_id,
        dataset_kind=kind,
        source_format=fmt,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="unit_test_nse_source",
        dataset_version="unit-2026-v1",
        raw_relative_path=rel_path,
        raw_sha256=compute_bytes_sha256(raw_bytes),
        byte_size=len(raw_bytes),
        retrieved_at_utc=datetime(2026, 3, 25, 0, 0, tzinfo=UTC),
        available_at_utc=avail_utc or datetime(2026, 3, 24, 13, 0, tzinfo=UTC),
        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
        circular_or_doc_reference="NSE Unit Verification Fixture",
    )


def test_source_format_support_registry_reflects_phase133_verification() -> None:
    caps = {c.source_format: c for c in list_source_format_support()}
    assert (
        caps[SourceFormatKind.NSE_CM_EOD_LEGACY_CSV].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        caps[SourceFormatKind.NSE_CM_EOD_UDIFF_CSV].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        caps[SourceFormatKind.NSE_INDICES_DAILY_CSV].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        caps[SourceFormatKind.NSE_FO_MKTLOTS_CSV].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        caps[SourceFormatKind.NSE_EQUITY_MASTER_CSV].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        caps[SourceFormatKind.NSE_CIRCULAR_PDF].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        caps[SourceFormatKind.RBI_FBIL_RATE_UNVERIFIED].support_status
        == FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE
    )
    with pytest.raises(UnverifiedSourceFormatError):
        parse_raw_rbi_fbil_rates_csv("dummy")


def test_nse_indices_parser_handles_vix_dash_volume_and_rejects_invalid_vix_volume() -> None:
    valid_csv = (
        "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
        "Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),"
        "P/E,P/B,Div Yield\n"
        "Nifty 50,24-03-2026,22900.00,23100.00,22800.00,23050.25,150.25,0.66,"
        "123456,50000.00,20.5,3.2,1.2\n"
        "India VIX,24-03-2026,14.20,15.10,13.90,14.55,0.35,2.46,-,-, -, -, -\n"
    )
    man = _manifest(
        manifest_id="man_idx_vix_u1",
        kind=FoundationDatasetKind.INDIA_VIX,
        fmt=SourceFormatKind.NSE_INDICES_DAILY_CSV,
        raw_bytes=valid_csv.encode("utf-8"),
        rel_path="indices/ind_close_all_24032026.csv",
    )
    out = parse_nse_indices_daily_adapter(valid_csv, manifest=man, is_raw_text=True)
    assert out.trade_date == date(2026, 3, 24)
    assert len(out.india_vix_observations) == 1
    assert out.india_vix_observations[0].close == Decimal("14.55")
    assert len(out.index_records) == 1
    assert out.index_records[0].canonical_instrument_id == "NSE:INDEX:NIFTY"

    bad_vix_vol = valid_csv.replace(
        "India VIX,24-03-2026,14.20,15.10,13.90,14.55,0.35,2.46,-",
        "India VIX,24-03-2026,14.20,15.10,13.90,14.55,0.35,2.46,999",
    )
    with pytest.raises(FoundationValidationError, match="Unexpected non-zero India VIX Volume"):
        parse_nse_indices_daily_adapter(bad_vix_vol, manifest=man, is_raw_text=True)


def test_cm_eod_legacy_udiff_isin_mktlots_steps_and_equity_master_adapters() -> None:
    legacy_cm = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,"
        "TIMESTAMP,TOTALTRADES,ISIN\n"
        "RELIANCE,EQ,2500.00,2540.00,2480.00,2525.50,2524.00,2495.00,"
        "100000,252500000.00,31-MAR-2022,12000,INE002A01018\n"
        "RELIANCE,BE,2500.00,2540.00,2480.00,2525.50,2524.00,2495.00,"
        "10,25250.00,31-MAR-2022,1,INE002A01018\n"
    )
    man_leg = _manifest(
        manifest_id="man_cm_leg",
        kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
        fmt=SourceFormatKind.NSE_CM_EOD_LEGACY_CSV,
        raw_bytes=legacy_cm.encode("utf-8"),
        rel_path="cm_20220331.csv",
    )
    out_leg = parse_nse_cm_equity_eod_adapter(
        legacy_cm,
        manifest=man_leg,
        filter_symbols=("RELIANCE",),
        filter_series=("EQ",),
        is_raw_text=True,
    )
    assert out_leg.matched_rows == 1
    assert out_leg.records[0].close == Decimal("2525.50")
    assert out_leg.records[0].isin == "INE002A01018"

    udiff_cm = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,"
        "FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,"
        "ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,"
        "Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4\n"
        "2024-10-28,2024-10-28,CM,NSE,STK,2885,INE002A01018,RELIANCE,EQ,,,,,"
        "Reliance,1320.00,1345.00,1315.00,1334.35,1335.00,1328.00,,1334.35,,,"
        "12000000,16000000000,250000,F1,1,,,,,\n"
    )
    man_ud = _manifest(
        manifest_id="man_cm_udiff",
        kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
        fmt=SourceFormatKind.NSE_CM_EOD_UDIFF_CSV,
        raw_bytes=udiff_cm.encode("utf-8"),
        rel_path="cm_20241028.csv",
        avail_utc=datetime(2024, 10, 28, 13, 0, tzinfo=UTC),
    )
    out_ud = parse_nse_cm_equity_eod_adapter(
        udiff_cm,
        manifest=man_ud,
        filter_symbols=("RELIANCE",),
        filter_series=("EQ",),
        is_raw_text=True,
    )
    assert out_ud.matched_rows == 1
    assert out_ud.records[0].isin == "INE002A01018"
    assert out_ud.records[0].close == Decimal("1334.35")

    mktlots_csv = (
        "UNDERLYING                       ,SYMBOL    ,DEC-26  ,JAN-27  \n"
        "Derivatives on Individual Securities,Symbol    ,DEC-26  ,JAN-27  \n"
        "TATA CONSULTANCY SERV LT         ,TCS       ,     225,     250\n"
    )
    man_lot = _manifest(
        manifest_id="man_lots_u1",
        kind=FoundationDatasetKind.LOT_SIZE_HISTORY,
        fmt=SourceFormatKind.NSE_FO_MKTLOTS_CSV,
        raw_bytes=mktlots_csv.encode("utf-8"),
        rel_path="fo_mktlots.csv",
    )
    lot_out = parse_nse_fo_mktlots_adapter(
        mktlots_csv,
        manifest=man_lot,
        effective_from_date=date(2026, 12, 28),
        filter_symbols=("TCS",),
        is_raw_text=True,
    )
    assert len(lot_out.entries) == 1
    assert lot_out.entries[0].month_lots["DEC-26"] == 225
    assert lot_out.entries[0].month_lots["JAN-27"] == 250
    assert len(lot_out.lot_size_records) == 2
    assert lot_out.lot_size_records[0].lot_size == Decimal("225")
    assert lot_out.lot_size_records[0].effective_to_date == date(2026, 12, 31)
    assert lot_out.lot_size_records[1].lot_size == Decimal("250")
    assert lot_out.lot_size_records[1].effective_from_date == date(2027, 1, 1)

    eq_l = (
        "SYMBOL,NAME OF COMPANY, SERIES, DATE OF LISTING, PAID UP VALUE, "
        "MARKET LOT, ISIN NUMBER, FACE VALUE\n"
        "RELIANCE,Reliance Industries Limited,EQ,29-NOV-1977,10,1,INE002A01018,10\n"
    )
    man_eqm = _manifest(
        manifest_id="man_eqm_u1",
        kind=FoundationDatasetKind.INSTRUMENT_MASTER,
        fmt=SourceFormatKind.NSE_EQUITY_MASTER_CSV,
        raw_bytes=eq_l.encode("utf-8"),
        rel_path="EQUITY_L.csv",
    )
    eqm_out = parse_nse_equity_master_adapter(
        eq_l, manifest=man_eqm, filter_symbols=("RELIANCE",), is_raw_text=True
    )
    assert len(eqm_out) == 1
    assert eqm_out[0].isin == "INE002A01018"

    # Reject wrong dataset_kind on EQUITY_L adapter and invalid MARKET LOT
    wrong_kind_man = man_lot
    with pytest.raises(UnverifiedSourceFormatError):
        parse_nse_equity_master_adapter(eq_l, manifest=wrong_kind_man, is_raw_text=True)
    bad_lot_csv = eq_l.replace(",1,INE002A01018", ",0,INE002A01018")
    with pytest.raises((FoundationValidationError, HistoricalValidationError)):
        parse_nse_equity_master_adapter(bad_lot_csv, manifest=man_eqm, is_raw_text=True)


def test_upstox_bod_filtering_expiry_end_of_day_and_bad_gzip_rejection(tmp_path: Path) -> None:
    payload = [
        {
            "segment": "NSE_EQ",
            "instrument_type": "EQ",
            "instrument_key": "NSE_EQ|BHARATBOND-APR31",
            "trading_symbol": "BHARATBOND-APR31",
            "exchange": "NSE",
            "isin": "INE001A01001",
            "lot_size": 1,
        },
        {
            "segment": "NSE_FO",
            "instrument_type": "CE",
            "instrument_key": "NSE_FO|50978",
            "trading_symbol": "NIFTY 24000 CE 31 MAR 26",
            "underlying_symbol": "NIFTY",
            "underlying_key": "NSE_INDEX|Nifty 50",
            "underlying_type": "INDEX",
            "exchange": "NSE",
            "lot_size": 65,
            "expiry": 1774972199000,
            "strike_price": 24000.0,
            "tick_size": 5.0,
            "weekly": False,
        },
        {
            "segment": "NSE_FO",
            "instrument_type": "PE",
            "instrument_key": "NSE_FO|50979",
            "trading_symbol": "NIFTY 23500 PE 26 FEB 26",
            "underlying_symbol": "NIFTY",
            "underlying_key": "NSE_INDEX|Nifty 50",
            "underlying_type": "INDEX",
            "exchange": "NSE",
            "lot_size": 65,
            "expiry": 1772120999000,
            "strike_price": 23500.0,
            "tick_size": 5.0,
            "weekly": False,
        },
        {
            "segment": "NSE_INDEX",
            "instrument_type": "INDEX",
            "instrument_key": "NSE_INDEX|India VIX",
            "trading_symbol": "INDIA VIX",
            "name": "India VIX",
            "exchange": "NSE",
        },
    ]
    gz_path = tmp_path / "bod.json.gz"
    gz_path.write_bytes(gzip.compress(json.dumps(payload).encode("utf-8")))
    bod = parse_upstox_bod_instruments_adapter(
        gz_path,
        dataset_version="bod-u1",
        effective_from_utc=datetime(2026, 3, 1, 3, 45, tzinfo=UTC),
        available_at_utc=datetime(2026, 3, 1, 3, 45, tzinfo=UTC),
        filter_underlyings=("NIFTY", "INDIA VIX"),
    )
    assert len(bod.option_contracts) == 1
    assert bod.skipped_unsupported_count == 1
    assert any(iv.metadata.get("underlying_symbol") == "INDIAVIX" for iv in bod.instrument_versions)
    con = bod.option_contracts[0]
    assert con.instrument.effective_to_utc == datetime(2026, 3, 31, 18, 29, 59, tzinfo=UTC)
    # 15:30 IST (10:00 UTC) on expiry date remains effective
    assert con.instrument.is_effective_at(datetime(2026, 3, 31, 10, 0, 0, tzinfo=UTC)) is True

    bad_gz = tmp_path / "corrupt.json.gz"
    bad_gz.write_bytes(b"not-gzip-bytes")
    with pytest.raises(FoundationValidationError, match="Malformed Upstox BOD gzip"):
        parse_upstox_bod_instruments_adapter(
            bad_gz,
            dataset_version="bod-u2",
            effective_from_utc=datetime(2026, 3, 1, 3, 45, tzinfo=UTC),
            available_at_utc=datetime(2026, 3, 1, 3, 45, tzinfo=UTC),
        )


def test_udiff_staggered_expiry_lot_transition_accepted_vs_same_expiry_conflict_rejected() -> None:
    hdr = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,"
        "FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,"
        "ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,"
        "Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4\n"
    )
    r1 = (
        "2024-07-08,2024-07-08,FO,NSE,IDO,1001,,FINNIFTY,,2024-07-09,,23000.00,CE,"
        "FINNIFTY2470923000CE,100,110,90,105,105,95,23050,105,1000,10,50,10000,5,F1,40,,,,,\n"
    )
    r2 = (
        "2024-07-08,2024-07-08,FO,NSE,IDO,1002,,FINNIFTY,,2024-07-30,,23000.00,CE,"
        "FINNIFTY24JUL23000CE,200,210,190,205,205,195,23050,205,1000,10,50,10000,5,F1,25,,,,,\n"
    )
    staggered = hdr + r1 + r2
    contracts = derive_historical_contracts_from_bhavcopy(
        staggered, dataset_version="v1", filter_symbols=("FINNIFTY",), is_raw_text=True
    )
    out = parse_udiff_fo_bhavcopy_adapter(
        staggered, contracts=contracts, dataset_version="v1", is_raw_text=True
    )
    assert len(out.records) == 2
    assert {r.lot_size for r in out.observed_lot_sizes} == {Decimal("25"), Decimal("40")}
    assert all(r.effective_to_date == date(2024, 7, 8) for r in out.observed_lot_sizes)

    # Same expiry conflicting lot sizes between two contracts must fail closed
    r3_conflict = (
        "2024-07-08,2024-07-08,FO,NSE,IDO,1003,,FINNIFTY,,2024-07-09,,23000.00,PE,"
        "FINNIFTY2470923000PE,50,60,40,55,55,45,23050,55,1000,10,50,10000,5,F1,25,,,,,\n"
    )
    same_exp = hdr + r1 + r3_conflict
    c_bad = derive_historical_contracts_from_bhavcopy(
        same_exp, dataset_version="v1", filter_symbols=("FINNIFTY",), is_raw_text=True
    )
    with pytest.raises(FoundationValidationError, match="Conflicting lot sizes"):
        parse_udiff_fo_bhavcopy_adapter(
            same_exp, contracts=c_bad, dataset_version="v1", is_raw_text=True
        )

    # Malformed NaN strike inside derive_historical_contracts raises FoundationValidationError
    bad_strike_csv = hdr + r1.replace(",23000.00,CE", ",NaN,CE")
    with pytest.raises(FoundationValidationError):
        derive_historical_contracts_from_bhavcopy(
            bad_strike_csv, dataset_version="v1", is_raw_text=True
        )


def test_quality_report_and_catalog_tamper_and_fail_closed_gates(tmp_path: Path) -> None:
    metrics_eod = DatasetQualityMetrics(
        expected_trading_sessions=100,
        observed_trading_sessions=10,
        session_completeness_ratio=Decimal("0.1000"),
        distinct_underlyings_covered=7,
        distinct_contracts_covered=100,
        distinct_expiries_covered=5,
        distinct_strikes_covered=20,
        missing_session_count=90,
        duplicate_record_count=0,
        conflict_record_count=0,
        invalid_price_count=0,
        eod_settlement_quote_count=100,
        observed_l1_quote_count=0,
        corporate_action_consistent=True,
        contract_spec_consistent=True,
        fee_schedule_coverage_complete=True,
        provenance_integrity_verified=True,
    )
    with pytest.raises(FoundationValidationError, match="zero L1 quotes"):
        Phase13DatasetQualityReport(
            report_id="bad_l1_claim",
            generated_at_utc=datetime(2026, 12, 28, tzinfo=UTC),
            overall_completeness=CompletenessStatus.PARTIALLY_COMPLETE,
            ready_for_continuous_walk_forward=False,
            ready_for_observed_l1_backtesting=True,
            ready_for_structural_parser_and_regime_research=True,
            acceptance_thresholds={"min_l1": "1"},
            section_statuses={"derivatives_bhavcopy": CompletenessStatus.PARTIALLY_COMPLETE},
            metrics=metrics_eod,
        )
    with pytest.raises(FoundationValidationError, match="missing sessions exist"):
        Phase13DatasetQualityReport(
            report_id="bad_wf_claim",
            generated_at_utc=datetime(2026, 12, 28, tzinfo=UTC),
            overall_completeness=CompletenessStatus.PARTIALLY_COMPLETE,
            ready_for_continuous_walk_forward=True,
            ready_for_observed_l1_backtesting=False,
            ready_for_structural_parser_and_regime_research=True,
            acceptance_thresholds={"min_ratio": "1.0000"},
            section_statuses={"derivatives_bhavcopy": CompletenessStatus.PARTIALLY_COMPLETE},
            metrics=metrics_eod,
        )

    valid_qr = Phase13DatasetQualityReport(
        report_id="ok_qr",
        generated_at_utc=datetime(2026, 12, 28, tzinfo=UTC),
        overall_completeness=CompletenessStatus.PARTIALLY_COMPLETE,
        ready_for_continuous_walk_forward=False,
        ready_for_observed_l1_backtesting=False,
        ready_for_structural_parser_and_regime_research=True,
        acceptance_thresholds={"min_ratio": "1.0000"},
        section_statuses={"derivatives_bhavcopy": CompletenessStatus.PARTIALLY_COMPLETE},
        metrics=metrics_eod,
    )
    # Tampered payload carrying old checksum must fail closed instead of re-signing
    tampered_qr = valid_qr.model_dump(mode="json")
    tampered_qr["ready_for_structural_parser_and_regime_research"] = False
    with pytest.raises(FoundationValidationError, match="tamper check"):
        Phase13DatasetQualityReport.model_validate(tampered_qr)

    cat = DatasetCatalog(
        catalog_id="cat_ok",
        generated_at_utc=datetime(2026, 12, 28, tzinfo=UTC),
        repository_root="data/store",
        entries=(),
    )
    tampered_cat = cat.model_dump(mode="json")
    tampered_cat["repository_root"] = "forged/path"
    with pytest.raises(FoundationValidationError, match="tamper check"):
        DatasetCatalog.model_validate(tampered_cat)

    # Verify calendar=None fails closed on multi-day span & Parquet tamper fails provenance check
    repo = HistoricalFoundationRepository(tmp_path / "cat_store")
    cal = build_nse_phase133_calendar()
    pipe = FoundationIngestionPipeline(
        repo,
        conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP,
        calendar=cal,
    )
    eq_csv = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,"
        "TIMESTAMP,TOTALTRADES,ISIN\n"
        "RELIANCE,EQ,2500.00,2540.00,2480.00,2525.50,2524.00,2495.00,"
        "100000,252500000.00,31-MAR-2022,12000,INE002A01018\n"
    )
    f_cm = tmp_path / "cm_u1.csv"
    f_cm.write_bytes(eq_csv.encode("utf-8"))
    cm_man = SourceManifest(
        manifest_id="man_cm_cat_u1",
        dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
        source_format=SourceFormatKind.NSE_CM_EOD_LEGACY_CSV,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="nse_cm_unit",
        dataset_version="cm-u1-v1",
        raw_relative_path="cm_u1.csv",
        raw_sha256=compute_bytes_sha256(eq_csv.encode("utf-8")),
        byte_size=len(eq_csv.encode("utf-8")),
        retrieved_at_utc=datetime(2022, 3, 31, 13, 30, tzinfo=UTC),
        available_at_utc=datetime(2022, 3, 31, 13, 0, tzinfo=UTC),
        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
        circular_or_doc_reference="NSE Unit Test",
    )
    pipe.ingest_nse_cm_eod_file(f_cm, manifest=cm_man)

    # Multi-day span without calendar fails closed (session_completeness_ratio == 0)
    eq_csv2 = eq_csv.replace("31-MAR-2022", "29-MAR-2023")
    f_cm2 = tmp_path / "cm_u2.csv"
    f_cm2.write_bytes(eq_csv2.encode("utf-8"))
    cm_man2 = SourceManifest(
        manifest_id="man_cm_cat_u2",
        dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
        source_format=SourceFormatKind.NSE_CM_EOD_LEGACY_CSV,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="nse_cm_unit",
        dataset_version="cm-u2-v1",
        raw_relative_path="cm_u2.csv",
        raw_sha256=compute_bytes_sha256(eq_csv2.encode("utf-8")),
        byte_size=len(eq_csv2.encode("utf-8")),
        retrieved_at_utc=datetime(2023, 3, 29, 13, 30, tzinfo=UTC),
        available_at_utc=datetime(2023, 3, 29, 13, 0, tzinfo=UTC),
        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
        circular_or_doc_reference="NSE Unit Test",
    )
    pipe.ingest_nse_cm_eod_file(f_cm2, manifest=cm_man2)

    q_nocal = assess_dataset_quality(repo, report_id="q_nocal", calendar=None)
    assert q_nocal.metrics.session_completeness_ratio == Decimal("0")
    assert q_nocal.ready_for_continuous_walk_forward is False

    # Corrupt Parquet artifact on disk -> assess_dataset_quality fails provenance_integrity_verified
    pq_file = next(repo.parquet_store.normalized_root.rglob("data.parquet"))
    pq_file.write_bytes(b"tampered-parquet")
    q_tamper = assess_dataset_quality(repo, report_id="q_tamper", calendar=cal)
    assert q_tamper.metrics.provenance_integrity_verified is False
    assert any("Parquet checksum check failed" in g for g in q_tamper.gaps_and_blockers)

    cat_built = build_dataset_catalog(
        repo,
        catalog_id="cat_built",
        repository_root="unit/store",
        quality_report=q_tamper,
    )
    assert len(cat_built.entries) == 1
    assert cat_built.entries[0].date_range_start == date(2022, 3, 31)
    assert cat_built.entries[0].date_range_end == date(2023, 3, 29)
    _ = (
        parse_canonical_circular_reference_bundle,
        HistoricalOptionQuote,
        HistoricalUnderlyingObservation,
    )


def test_prospective_l1_recorder_auth_fail_closed_clock_skew_and_ticks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPTIONSLAB_MARKET_DATA_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_PROVIDER", "mock")
    settings_mock = AppSettings()
    rep_mock = inspect_upstox_l1_readiness(settings_mock, explicit_user_authorization=False)
    assert rep_mock.live_capture_authorized is False
    assert rep_mock.auth_token_present is False

    rec_blocked = UpstoxProspectiveL1Recorder(
        settings=settings_mock, explicit_user_authorization=True
    )
    with pytest.raises(ProviderAuthenticationError, match="disabled"):
        rec_blocked.require_live_authorization()

    settings_upstox = AppSettings(
        market_data_provider="upstox",
        market_data_api_key=SecretStr("test-key-secret"),
        market_data_api_secret=SecretStr("test-secret-val"),
        market_data_access_token=SecretStr("dummy-oauth-token-value"),
    )
    rep_no_auth = inspect_upstox_l1_readiness(settings_upstox, explicit_user_authorization=False)
    assert rep_no_auth.auth_token_present is True
    assert rep_no_auth.live_capture_authorized is False
    assert "dummy-oauth-token-value" not in rep_no_auth.model_dump_json()

    rep_auth = inspect_upstox_l1_readiness(settings_upstox, explicit_user_authorization=True)
    assert rep_auth.live_capture_authorized is True

    # Test snapshot & stream tick conversion (synthetic test payload, never NSE history)
    rec_auth = UpstoxProspectiveL1Recorder(
        settings=settings_upstox, explicit_user_authorization=True
    )
    asset = UnderlyingAsset(
        asset_id="NSE:INDEX:NIFTY50",
        symbol="NIFTY",
        display_name="Nifty 50",
        category=AssetCategory.INDEX,
        currency="INR",
        exchange="NSE",
    )
    exch_ts = datetime(2026, 12, 22, 9, 30, 0, tzinfo=UTC)
    recv_ts = datetime(2026, 12, 22, 9, 30, 1, tzinfo=UTC)
    und_q = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id="NSE:INDEX:NIFTY50",
            last_price=Decimal("24150.25"),
            quote_timestamp=exch_ts,
            source="upstox",
            currency="INR",
        ),
        session_status=TradingSessionStatus.REGULAR,
        latency_class=DataLatencyClass.REAL_TIME,
        retrieved_at=recv_ts,
    )
    con = OptionContract(
        contract_id="NSE:NSE_FO:NIFTY:OPT:20261229:CE:24000:V1",
        underlying_asset_id="NSE:INDEX:NIFTY50",
        option_type=OptionType.CALL,
        strike_price=Decimal("24000"),
        expiration_date=date(2026, 12, 29),
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal("65"),
        currency="INR",
    )
    opt_q = MarketQuote(
        instrument_id=con.contract_id,
        bid=Decimal("240.50"),
        ask=Decimal("242.00"),
        last_price=Decimal("241.00"),
        bid_size=Decimal("130"),
        ask_size=Decimal("195"),
        quote_timestamp=exch_ts,
        source="upstox",
        currency="INR",
    )
    snap = OptionChainSnapshot(
        underlying=asset,
        underlying_quote=und_q,
        valuation_timestamp=exch_ts,
        retrieved_at=recv_ts,
        entries=(
            OptionChainEntry(
                contract=con,
                quote=opt_q,
                volume=Decimal("1500"),
                open_interest=Decimal("25000"),
            ),
        ),
        source="upstox",
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    u_obs, h_quotes, chain = rec_auth.record_option_chain_snapshot(
        snap, snapshot_id="l1_snap_test_01"
    )
    assert u_obs.price == Decimal("24150.25")
    assert len(h_quotes) == 1
    assert h_quotes[0].provenance.data_origin == DataOrigin.OBSERVED
    assert h_quotes[0].quote_timestamp_utc == exch_ts
    assert h_quotes[0].available_at_utc == recv_ts
    assert chain.contains_executable_l1_quotes is True
    assert chain.grade_counts.get(HistoricalDataGrade.GOLD.value) == 1

    # Missing bid/ask sizes must fail closed in OBSERVED_L1_QUOTES mode
    no_size_snap = snap.model_copy(
        update={
            "entries": (
                OptionChainEntry(
                    contract=con,
                    quote=MarketQuote(
                        instrument_id=con.contract_id,
                        last_price=Decimal("241.00"),
                        quote_timestamp=exch_ts,
                        source="upstox",
                        currency="INR",
                    ),
                ),
            )
        }
    )
    with pytest.raises(ChainAssemblyError, match="No valid option quotes remained"):
        rec_auth.record_option_chain_snapshot(no_size_snap, snapshot_id="l1_snap_bad_sizes")

    # WebSocket StreamTickEvent happy paths for OPTION and UNDERLYING plus clock skew failure
    opt_tick = StreamTickEvent(
        event_kind=StreamEventKind.TICK,
        provider_id="upstox",
        instrument_key="NSE_FO|12345",
        asset_id=con.contract_id,
        symbol="NIFTY",
        mode=StreamSubscriptionMode.FULL,
        quote=opt_q,
        received_at=recv_ts,
        volume=Decimal("1200"),
        open_interest=Decimal("30000"),
    )
    rec_opt = rec_auth.record_stream_tick(
        opt_tick,
        observation_kind="OPTION",
        underlying_spot_price=Decimal("24150.25"),
        underlying_timestamp_utc=exch_ts,
    )
    assert isinstance(rec_opt, HistoricalOptionQuote)
    assert rec_opt.provenance.data_origin == DataOrigin.OBSERVED
    assert rec_opt.bid_size == Decimal("130")
    assert rec_opt.available_at_utc == recv_ts

    und_tick = StreamTickEvent(
        event_kind=StreamEventKind.TICK,
        provider_id="upstox",
        instrument_key="NSE_INDEX|Nifty 50",
        asset_id="NSE:INDEX:NIFTY50",
        symbol="NIFTY",
        mode=StreamSubscriptionMode.FULL,
        quote=und_q.quote,
        received_at=recv_ts,
        volume=Decimal("0"),
    )
    rec_und = rec_auth.record_stream_tick(und_tick, observation_kind="UNDERLYING")
    assert isinstance(rec_und, HistoricalUnderlyingObservation)
    assert rec_und.price == Decimal("24150.25")
    assert rec_und.available_at_utc == recv_ts

    bad_tick = StreamTickEvent(
        event_kind=StreamEventKind.TICK,
        provider_id="upstox",
        instrument_key="NSE_FO|12345",
        asset_id=con.contract_id,
        symbol="NIFTY",
        mode=StreamSubscriptionMode.FULL,
        quote=opt_q,
        received_at=datetime(2026, 12, 22, 9, 29, 59, tzinfo=UTC),
    )
    with pytest.raises(FoundationValidationError, match="precedes exchange timestamp"):
        rec_auth.record_stream_tick(bad_tick, observation_kind="OPTION")

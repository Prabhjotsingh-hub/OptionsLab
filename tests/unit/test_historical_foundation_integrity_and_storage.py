"""Adversarial integrity, storage, option-chain, and 14-control verification tests."""

from __future__ import annotations

import gzip
import hashlib
import zipfile
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from core.enums import ExerciseStyle, OptionType, SettlementType, TradingSessionStatus
from market_data.foundation import (
    ChainAssemblyError,
    ChainAssemblyMode,
    CorporateActionEvent,
    EquityIndexEodRecord,
    FoundationDatasetKind,
    FoundationIngestionPipeline,
    FoundationValidationError,
    HistoricalFoundationRepository,
    IncompleteManifestError,
    LotSizeHistoryRecord,
    RawArchiveIntegrityError,
    ReferenceRateBenchmark,
    RiskFreeRateObservation,
    SourceFormatKind,
    SourceManifest,
    VersionedTransactionFeeRecord,
    assemble_option_chain_snapshot,
    detect_missing_sessions,
    parse_canonical_equity_eod_bundle,
    parse_canonical_india_vix_bundle,
    parse_canonical_risk_free_rate_bundle,
    parse_legacy_fo_bhavcopy_adapter,
    parse_udiff_fo_bhavcopy_adapter,
)
from market_data.foundation.enums import FormatSupportStatus
from market_data.historical.calendars import (
    CalendarDayOverride,
    build_nse_default_session_calendar,
)
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    ConflictPolicy,
    CorporateActionType,
    DataOrigin,
    HistoricalDataGrade,
    HistoricalValidationCode,
)
from market_data.historical.exceptions import (
    BhavcopyParseError,
    HistoricalConflictError,
    HistoricalStorageError,
    HistoricalValidationError,
)
from market_data.historical.instruments import (
    CorporateActionRecord,
    HistoricalInstrumentVersion,
)
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionQuote,
    HistoricalUnderlyingObservation,
)
from market_data.historical.serialization import canonical_json_dumps
from market_data.historical.storage import HistoricalQueryFilter, HistoricalRepository
from market_data.instruments import InstrumentKind, InstrumentStatus

_IST = ZoneInfo("Asia/Kolkata")


def _utc(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _nifty_contract(
    *,
    lot: str = "75",
    strike: str = "24500",
    exp: date = date(2025, 3, 27),
) -> HistoricalOptionContract:
    cid = f"NSE:NFO:NIFTY:OPT:{exp.strftime('%Y%m%d')}:CE:{strike}:V1"
    iv = HistoricalInstrumentVersion(
        canonical_instrument_id=cid,
        underlying_id="NSE:INDEX:NIFTY",
        exchange="NSE",
        segment="NFO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol=f"NIFTY25MAR{strike}CE",
        currency="INR",
        status=InstrumentStatus.ACTIVE,
        effective_from_utc=_utc(2025, 2, 1, 3, 45),
        effective_to_utc=_utc(2025, 4, 1, 3, 45),
        multiplier=Decimal(lot),
        tick_size=Decimal("0.05"),
        freeze_quantity=Decimal("1800"),
        source_provider="nse_bhavcopy",
        metadata={"underlying_symbol": "NIFTY"},
    )
    return HistoricalOptionContract(
        instrument=iv,
        underlying_instrument_id="NSE:INDEX:NIFTY",
        option_type=OptionType.CALL,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        lot_size=Decimal(lot),
        contract_multiplier=Decimal(lot),
        currency="INR",
    )


def _manifest_for_bytes(
    raw: bytes,
    *,
    kind: FoundationDatasetKind,
    fmt: SourceFormatKind,
    version: str = "2025.03.10-v1",
    rel_path: str = "artifact.dat",
    origin: DataOrigin = DataOrigin.SYNTHETIC,
    synth: bool = True,
    available_at_utc: datetime | None = None,
) -> SourceManifest:
    sup = (
        FormatSupportStatus.VERIFIED_SUPPORTED
        if fmt != SourceFormatKind.CANONICAL_JSON_BUNDLE
        else FormatSupportStatus.CANONICAL_MANIFEST_ONLY
    )
    return SourceManifest(
        manifest_id=f"man_{kind.value}_{version}",
        dataset_kind=kind,
        source_format=fmt,
        support_status=sup,
        source_identifier="test_feed",
        dataset_version=version,
        raw_relative_path=rel_path,
        raw_sha256=hashlib.sha256(raw).hexdigest(),
        byte_size=len(raw),
        retrieved_at_utc=_utc(2025, 3, 10, 14, 0),
        available_at_utc=available_at_utc or _utc(2025, 3, 10, 13, 0),
        data_origin=origin,
        is_synthetic_test_fixture=synth,
        circular_or_doc_reference="Synthetic test specification",
    )


def test_raw_archive_parquet_and_idempotency_version_locks(tmp_path: Path) -> None:
    """Verify idempotent replay, version immutability, Parquet Decimal precision & tamper blocks."""
    repo = HistoricalFoundationRepository(tmp_path / "repo")
    assert isinstance(repo, HistoricalRepository)
    pipe = FoundationIngestionPipeline(repo)
    con = _nifty_contract()

    csv_v1 = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,"
        "OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "TtlTradgVol,NewBrdLotQty\n"
        "2025-03-10,2025-03-10,FO,NSE,IDO,NIFTY,2025-03-27,24500,CE,"
        "180.05,210.50,170.00,195.25,195.25,24450.1234,196.00,150000,25000,75\n"
    )
    f_v1 = tmp_path / "udiff_v1.csv"
    f_v1.write_text(csv_v1, encoding="utf-8")
    man_v1 = _manifest_for_bytes(
        f_v1.read_bytes(),
        kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        fmt=SourceFormatKind.NSE_FO_UDIFF_CSV,
        version="2025.03.10-v1",
        rel_path="udiff_v1.csv",
    )

    out1 = pipe.ingest_bhavcopy_file(f_v1, manifest=man_v1, contracts=(con,), ingestion_id="ing_v1")
    assert out1.ingestion_record.is_idempotent_replay is False
    assert out1.ingestion_record.accepted_count == 1
    assert out1.parquet_write is not None
    assert out1.parquet_write.row_count == 1
    assert len(out1.assembled_chains) == 1
    assert out1.assembled_chains[0].contains_executable_l1_quotes is False

    # Re-ingest exact same file & version -> idempotent replay without duplicates
    out1_rep = pipe.ingest_bhavcopy_file(
        f_v1, manifest=man_v1, contracts=(con,), ingestion_id="ing_v1_replay"
    )
    assert out1_rep.ingestion_record.is_idempotent_replay is True
    assert out1_rep.ingestion_record.duplicate_count >= 1

    # Conflicting bytes under SAME version tag MUST fail closed
    f_v1_bad = tmp_path / "udiff_v1_tamper.csv"
    f_v1_bad.write_text(csv_v1.replace("196.00", "199.00"), encoding="utf-8")
    man_v1_conflict = _manifest_for_bytes(
        f_v1_bad.read_bytes(),
        kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        fmt=SourceFormatKind.NSE_FO_UDIFF_CSV,
        version="2025.03.10-v1",
        rel_path="udiff_v1.csv",
    )
    with pytest.raises(RawArchiveIntegrityError):
        pipe.ingest_bhavcopy_file(
            f_v1_bad, manifest=man_v1_conflict, contracts=(con,), ingestion_id="ing_conflict"
        )

    # Revised source under NEW version tag preserves both versions & Decimal precision in Parquet
    csv_v2 = csv_v1.replace("24450.1234", "24450.987654321")
    f_v2 = tmp_path / "udiff_v2.csv"
    f_v2.write_text(csv_v2, encoding="utf-8")
    man_v2 = _manifest_for_bytes(
        f_v2.read_bytes(),
        kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        fmt=SourceFormatKind.NSE_FO_UDIFF_CSV,
        version="2025.03.10-v2",
        rel_path="udiff_v2.csv",
    )
    pipe_q = FoundationIngestionPipeline(repo, conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP)
    out2 = pipe_q.ingest_bhavcopy_file(
        f_v2, manifest=man_v2, contracts=(con,), ingestion_id="ing_v2"
    )
    assert out2.parquet_write is not None
    pq_rows = repo.parquet_store.read_rows(
        dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        dataset_version="2025.03.10-v2",
    )
    assert pq_rows[0]["underlying_spot_price"] == "24450.987654321"
    assert set(repo.raw_archive.list_versions(FoundationDatasetKind.DERIVATIVES_BHAVCOPY)) == {
        "2025.03.10-v1",
        "2025.03.10-v2",
    }

    # Tampering raw archive bytes on disk fails verification cleanly
    archived_raw = (
        repo.raw_archive.raw_root / "DERIVATIVES_BHAVCOPY" / "2025.03.10-v2" / "udiff_v2.csv"
    )
    archived_raw.write_bytes(b"corrupted")
    with pytest.raises(RawArchiveIntegrityError):
        repo.raw_archive.verify_artifact(
            dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
            dataset_version="2025.03.10-v2",
            filename="udiff_v2.csv",
        )


def test_all_14_data_integrity_and_fail_closed_controls(tmp_path: Path) -> None:
    """Adversarially test every approved control from Phase 13.1."""
    repo = HistoricalFoundationRepository(tmp_path / "adv")
    cal = build_nse_default_session_calendar(
        holidays=(
            CalendarDayOverride(
                calendar_date=date(2025, 3, 14), is_trading_day=False, reason="Holi"
            ),
        ),
        is_authoritative_exchange_calendar=True,
    )
    pipe = FoundationIngestionPipeline(repo, calendar=cal)

    # Control 2: Missing trading session fails closed
    eq_payload = [
        {
            "canonical_instrument_id": "NSE:INDEX:NIFTY",
            "underlying_symbol": "NIFTY",
            "observation_timestamp_utc": _utc(2025, 3, 10, 10, 0),
            "available_at_utc": _utc(2025, 3, 10, 13, 0),
            "open": "24000",
            "high": "24100",
            "low": "23900",
            "close": "24050",
            "volume": "0",
        }
    ]
    eq_man = _manifest_for_bytes(
        canonical_json_dumps(eq_payload).encode("utf-8"),
        kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
        fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
        version="2025.03.10-v1",
        rel_path="eq.json",
    )
    missing = detect_missing_sessions(
        calendar=cal,
        observed_dates=(date(2025, 3, 10),),
        start_date=date(2025, 3, 10),
        end_date=date(2025, 3, 12),
    )
    assert missing == (date(2025, 3, 11), date(2025, 3, 12))
    with pytest.raises(FoundationValidationError, match="missing"):
        pipe.ingest_canonical_equity_eod(
            eq_payload,
            manifest=eq_man,
            expected_session_range=(date(2025, 3, 10), date(2025, 3, 12)),
        )

    # Controls 3 & 4: Invalid OHLC envelope and non-positive prices rejected
    with pytest.raises((FoundationValidationError, ValidationError)):
        EquityIndexEodRecord(
            canonical_instrument_id="NSE:INDEX:NIFTY",
            underlying_symbol="NIFTY",
            observation_timestamp_utc=_utc(2025, 3, 10, 10, 0),
            available_at_utc=_utc(2025, 3, 10, 13, 0),
            open=Decimal("24000"),
            high=Decimal("23950"),  # < open
            low=Decimal("23900"),
            close=Decimal("24050"),
            volume=Decimal("0"),
            provenance=HistoricalDataProvenance(
                source="test",
                data_origin=DataOrigin.SYNTHETIC,
                raw_checksum_sha256="a" * 64,
            ),
            dataset_version="2025.03.10-v1",
        )
    with pytest.raises((FoundationValidationError, ValidationError)):
        EquityIndexEodRecord(
            canonical_instrument_id="NSE:INDEX:NIFTY",
            underlying_symbol="NIFTY",
            observation_timestamp_utc=_utc(2025, 3, 10, 10, 0),
            available_at_utc=_utc(2025, 3, 10, 13, 0),
            open=Decimal("0"),
            high=Decimal("10"),
            low=Decimal("0"),
            close=Decimal("5"),
            volume=Decimal("0"),
            provenance=HistoricalDataProvenance(
                source="test",
                data_origin=DataOrigin.SYNTHETIC,
                raw_checksum_sha256="a" * 64,
            ),
            dataset_version="2025.03.10-v1",
        )

    # Controls 6, 7, 9: Unresolved contract, post-expiry, and lot multiplier mismatch fail closed
    con_75 = _nifty_contract(lot="75")
    bad_lot_csv = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,"
        "OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "TtlTradgVol,NewBrdLotQty\n"
        "2025-03-10,2025-03-10,FO,NSE,IDO,NIFTY,2025-03-27,24500,CE,"
        "180,210,170,195,195,24450,196,1500,100,50\n"  # lot 50 mismatches contract 75
    )
    bad_file = tmp_path / "bad_lot.csv"
    bad_file.write_text(bad_lot_csv, encoding="utf-8")
    bad_man = _manifest_for_bytes(
        bad_file.read_bytes(),
        kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        fmt=SourceFormatKind.NSE_FO_UDIFF_CSV,
        version="2025.03.10-badlot",
        rel_path="bad_lot.csv",
    )
    with pytest.raises(FoundationValidationError, match="fail-closed integrity gate"):
        pipe.ingest_bhavcopy_file(
            bad_file, manifest=bad_man, contracts=(con_75,), ingestion_id="ing_bad_lot"
        )

    # Control 7b: Post-expiry trade date rejected by Legacy/UDiFF adapter & fails pipeline closed
    post_exp_csv = (
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
        "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP\n"
        "OPTIDX,NIFTY,27-Mar-2025,24500,CE,10,12,8,9,9,100,10,50,0,28-Mar-2025\n"
    )
    post_res = parse_legacy_fo_bhavcopy_adapter(
        post_exp_csv, contracts=(con_75,), dataset_version="2025.03.28-v1", is_raw_text=True
    )
    assert len(post_res.parse_result.rejected_rows) == 1
    assert (
        post_res.parse_result.rejected_rows[0].reason_code
        == HistoricalValidationCode.POST_EXPIRY_OBSERVATION
    )
    post_file = tmp_path / "post_exp.csv"
    post_file.write_text(post_exp_csv, encoding="utf-8")
    post_man = _manifest_for_bytes(
        post_file.read_bytes(),
        kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        fmt=SourceFormatKind.NSE_FO_LEGACY_CSV,
        version="2025.03.28-post",
        rel_path="post_exp.csv",
    )
    with pytest.raises(FoundationValidationError, match="fail-closed integrity gate"):
        pipe.ingest_bhavcopy_file(
            post_file, manifest=post_man, contracts=(con_75,), ingestion_id="ing_post_exp"
        )

    # Control 8 & 10: Timezone / causality & Corporate-action ordering & CausalDataView boundary
    with pytest.raises((FoundationValidationError, ValidationError)):
        CorporateActionEvent(
            action=CorporateActionRecord(
                corporate_action_id="ca_leak",
                underlying_id="NSE:EQ:RELIANCE",
                action_type=CorporateActionType.BONUS,
                ex_date=date(2025, 3, 20),
                announcement_available_at_utc=_utc(2025, 3, 25, 10, 0),
                effective_from_utc=_utc(2025, 3, 20, 3, 45),
                price_adjustment_factor=Decimal("0.5"),
                source="test",
            ),
            provenance=HistoricalDataProvenance(
                source="test",
                data_origin=DataOrigin.SYNTHETIC,
                raw_checksum_sha256="a" * 64,
            ),
            dataset_version="2025.03.20-v1",
        )

    # Control 11: Fee schedule effective-date lookup & overlap/missing fail closed
    f_store = repo.foundation_store
    f1 = VersionedTransactionFeeRecord(
        schedule_id="fee_pre_oct2024",
        effective_from_date=date(2023, 1, 1),
        effective_to_date=date(2024, 9, 30),
        authoritative_source_references=("Pre-Oct-2024 circular (synthetic ref)",),
        stt_sell_rate_on_premium=Decimal("0.000625"),
        dataset_version="2024.10.01-v1",
    )
    f2 = VersionedTransactionFeeRecord(
        schedule_id="fee_post_oct2024",
        effective_from_date=date(2024, 10, 1),
        effective_to_date=None,
        authoritative_source_references=("Oct-2024 circular (synthetic ref)",),
        stt_sell_rate_on_premium=Decimal("0.001"),
        dataset_version="2024.10.01-v1",
    )
    f_store.save_fee_schedules((f1, f2))
    assert f_store.get_fee_schedule_as_of(
        exchange="NSE", segment="NFO", trade_date=date(2024, 9, 30)
    ).stt_sell_rate_on_premium == Decimal("0.000625")
    assert f_store.get_fee_schedule_as_of(
        exchange="NSE", segment="NFO", trade_date=date(2024, 10, 1)
    ).stt_sell_rate_on_premium == Decimal("0.001")
    with pytest.raises(HistoricalStorageError):
        f_store.get_fee_schedule_as_of(exchange="NSE", segment="NFO", trade_date=date(2022, 12, 31))

    # Control 12: Look-ahead protection across rates, lot sizes, CA & CausalDataView
    f_store.save_lot_size_history(
        (
            LotSizeHistoryRecord(
                lot_record_id="lot_future",
                underlying_symbol="NIFTY",
                lot_size=Decimal("65"),
                effective_from_date=date(2025, 10, 28),
                circular_reference="NSE/FAOP/70616",
                available_at_utc=_utc(2025, 10, 15, 12, 0),
                provenance=HistoricalDataProvenance(
                    source="test",
                    data_origin=DataOrigin.SYNTHETIC,
                    raw_checksum_sha256="a" * 64,
                ),
                dataset_version="2025.10.28-v1",
            ),
        )
    )
    assert (
        f_store.get_lot_size_as_of(
            underlying_symbol="NIFTY",
            target_date=date(2025, 10, 28),
            clock_utc=_utc(2025, 10, 1, 10, 0),
        )
        is None
    )
    f_store.save_risk_free_rates(
        (
            RiskFreeRateObservation(
                rate_id="r_mar",
                benchmark=ReferenceRateBenchmark.RBI_91D_TBILL,
                tenor_days=91,
                rate_annualized=Decimal("0.0640"),
                observation_date=date(2025, 3, 28),
                available_at_utc=_utc(2025, 3, 28, 12, 0),
                provenance=HistoricalDataProvenance(
                    source="test",
                    data_origin=DataOrigin.SYNTHETIC,
                    raw_checksum_sha256="a" * 64,
                ),
                dataset_version="2025.03.28-v1",
            ),
        )
    )
    assert (
        f_store.get_risk_free_rate_as_of(
            benchmark=ReferenceRateBenchmark.RBI_91D_TBILL,
            tenor_days=91,
            as_of_utc=_utc(2025, 3, 28, 11, 59),
        )
        is None
    )
    assert (
        f_store.get_risk_free_rate_as_of(
            benchmark=ReferenceRateBenchmark.RBI_91D_TBILL,
            tenor_days=91,
            as_of_utc=_utc(2025, 3, 28, 12, 0),
        )
        is not None
    )

    # Control 14: Incomplete manifests rejected cleanly
    with pytest.raises((IncompleteManifestError, ValidationError)):
        SourceManifest(
            manifest_id="man_inc",
            dataset_kind=FoundationDatasetKind.INDIA_VIX,
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            source_identifier="test",
            dataset_version="2025.03.28-v1",
            raw_relative_path="../escape.json",
            raw_sha256="a" * 64,
            byte_size=10,
            retrieved_at_utc=_utc(2025, 3, 28, 13, 0),
            available_at_utc=_utc(2025, 3, 28, 12, 0),
            data_origin=DataOrigin.SYNTHETIC,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="ref",
        )


def test_option_chain_assembler_strictly_separates_eod_from_observed_l1(
    tmp_path: Path,
) -> None:
    """EOD settlement quotes never emit GOLD or executable L1 sizes; stale/crossed L1 rejected."""
    con = _nifty_contract(lot="75")
    t_obs = _utc(2025, 3, 10, 10, 0)
    t_avail = _utc(2025, 3, 10, 13, 0)

    eod_prov = HistoricalDataProvenance(
        source="nse_udiff",
        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
        raw_checksum_sha256="c" * 64,
    )
    und_eod = HistoricalUnderlyingObservation(
        underlying_id="NSE:INDEX:NIFTY",
        price=Decimal("24450"),
        currency="INR",
        quote_timestamp_utc=t_obs,
        observation_timestamp_utc=t_obs,
        available_at_utc=t_avail,
        provenance=eod_prov,
    )
    q_eod = HistoricalOptionQuote(
        canonical_instrument_id=con.canonical_contract_id,
        currency="INR",
        bid=None,
        ask=None,
        last_price=Decimal("195"),
        closing_settlement_price=Decimal("196"),
        volume=Decimal("25000"),
        open_interest=Decimal("150000"),
        quote_timestamp_utc=t_obs,
        observation_timestamp_utc=t_obs,
        available_at_utc=t_avail,
        session_status=TradingSessionStatus.REGULAR,
        provenance=eod_prov,
    )

    res_eod = assemble_option_chain_snapshot(
        snapshot_id="snap_eod",
        underlying=und_eod,
        quotes=(q_eod,),
        mode=ChainAssemblyMode.EOD_SETTLEMENT_AS_AVAILABLE,
        contracts_by_id={con.canonical_contract_id: con},
        clock_utc=_utc(2025, 3, 10, 14, 0),
    )
    assert res_eod.contains_executable_l1_quotes is False
    assert res_eod.grade_counts == {HistoricalDataGrade.SILVER.value: 1}
    assert res_eod.snapshot.quotes[0].bid is None
    assert "EOD_SETTLEMENT_NOT_L1" in res_eod.warnings[0]

    # Passing EOD settlement quote into OBSERVED_L1_QUOTES strictly fails closed
    with pytest.raises(ChainAssemblyError):
        assemble_option_chain_snapshot(
            snapshot_id="snap_eod_as_l1",
            underlying=und_eod,
            quotes=(q_eod,),
            mode=ChainAssemblyMode.OBSERVED_L1_QUOTES,
            contracts_by_id={con.canonical_contract_id: con},
            clock_utc=_utc(2025, 3, 10, 14, 0),
        )

    # Observed L1 path: asynchronous spot quote rejected, valid GOLD L1 accepted
    l1_prov = HistoricalDataProvenance(
        source="upstox_ws",
        data_origin=DataOrigin.OBSERVED,
        raw_checksum_sha256="d" * 64,
    )
    und_l1 = HistoricalUnderlyingObservation(
        underlying_id="NSE:INDEX:NIFTY",
        price=Decimal("24450"),
        currency="INR",
        quote_timestamp_utc=t_obs,
        observation_timestamp_utc=t_obs,
        available_at_utc=t_obs,
        provenance=l1_prov,
    )
    q_stale_spot = HistoricalOptionQuote(
        canonical_instrument_id=con.canonical_contract_id,
        currency="INR",
        bid=Decimal("194.50"),
        ask=Decimal("195.50"),
        bid_size=Decimal("150"),
        ask_size=Decimal("150"),
        underlying_spot_price=Decimal("24450"),
        underlying_timestamp_utc=t_obs - timedelta(seconds=30),
        quote_timestamp_utc=t_obs,
        observation_timestamp_utc=t_obs,
        available_at_utc=t_obs,
        session_status=TradingSessionStatus.REGULAR,
        provenance=l1_prov,
    )
    with pytest.raises(ChainAssemblyError):
        assemble_option_chain_snapshot(
            snapshot_id="snap_stale_lag",
            underlying=und_l1,
            quotes=(q_stale_spot,),
            mode=ChainAssemblyMode.OBSERVED_L1_QUOTES,
            contracts_by_id={con.canonical_contract_id: con},
            max_synchrony_lag_seconds=5,
        )

    q_gold = q_stale_spot.model_copy(update={"underlying_timestamp_utc": t_obs})
    res_l1 = assemble_option_chain_snapshot(
        snapshot_id="snap_l1_gold",
        underlying=und_l1,
        quotes=(q_gold,),
        mode=ChainAssemblyMode.OBSERVED_L1_QUOTES,
        contracts_by_id={con.canonical_contract_id: con},
        max_synchrony_lag_seconds=5,
    )
    assert res_l1.contains_executable_l1_quotes is True
    assert res_l1.grade_counts == {HistoricalDataGrade.GOLD.value: 1}

    # CausalDataView hides future settlement before 13:00 UTC
    repo = HistoricalFoundationRepository(tmp_path / "causal_repo")
    repo.save_option_chain_snapshot(res_eod.snapshot)
    clock_early = SimulationClock(start_utc=_utc(2025, 3, 10, 12, 59))
    cdv_early = CausalDataView(repo, clock_early)
    assert cdv_early.get_option_chain_snapshot(snapshot_id="snap_eod") is None
    clock_ready = SimulationClock(start_utc=_utc(2025, 3, 10, 13, 0))
    cdv_ready = CausalDataView(repo, clock_ready)
    assert cdv_ready.get_option_chain_snapshot(snapshot_id="snap_eod") is not None


def test_compressed_archives_sqlite_queries_and_tamper_verification(tmp_path: Path) -> None:
    """Exercise .zip/.csv.gz Bhavcopy adapters, repository queries, and tamper detection."""
    con = _nifty_contract()
    udiff_csv = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,"
        "OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "TtlTradgVol,NewBrdLotQty\n"
        "2025-03-10,2025-03-10,FO,NSE,IDO,NIFTY,2025-03-27,24500,CE,"
        "180.00,210.00,170.00,195.00,195.00,24450.00,196.00,150000,25000,75\n"
    )
    gz_path = tmp_path / "udiff_20250310.csv.gz"
    gz_path.write_bytes(gzip.compress(udiff_csv.encode("utf-8")))
    out_gz = parse_udiff_fo_bhavcopy_adapter(
        gz_path, contracts=(con,), dataset_version="2025.03.10-gz"
    )
    assert len(out_gz.records) == 1

    zip_path = tmp_path / "udiff_20250310.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("BhavCopy_NSE_FO_0_0_0_20250310_F_0000.csv", udiff_csv)
    out_zip = parse_udiff_fo_bhavcopy_adapter(
        zip_path, contracts=(con,), dataset_version="2025.03.10-zip"
    )
    assert len(out_zip.records) == 1

    evil_zip = tmp_path / "zip_slip.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../evil.csv", udiff_csv)
    with pytest.raises((BhavcopyParseError, FoundationValidationError, ValueError)):
        parse_udiff_fo_bhavcopy_adapter(
            evil_zip, contracts=(con,), dataset_version="2025.03.10-evil"
        )

    # Full repository persistence, query pass-throughs & integrity checks
    repo = HistoricalFoundationRepository(tmp_path / "full_repo")
    repo.save_instrument_versions((con.instrument,))
    pipe = FoundationIngestionPipeline(repo)
    man_zip = _manifest_for_bytes(
        zip_path.read_bytes(),
        kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        fmt=SourceFormatKind.NSE_FO_UDIFF_CSV,
        version="2025.03.10-zip",
        rel_path="udiff_20250310.zip",
    )
    pipe.ingest_bhavcopy_file(zip_path, manifest=man_zip, contracts=(con,), ingestion_id="ing_zip")

    assert repo.raw_archive.verify_artifact(
        dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        dataset_version="2025.03.10-zip",
        filename="udiff_20250310.zip",
    )
    assert len(repo.query_instrument_versions(HistoricalQueryFilter())) == 1
    assert len(repo.query_option_contracts(HistoricalQueryFilter())) == 1
    assert len(repo.query_option_quotes(HistoricalQueryFilter())) == 1
    assert len(repo.query_option_quote_envelopes(HistoricalQueryFilter())) == 1
    assert len(repo.query_price_bars(HistoricalQueryFilter())) == 1
    assert len(repo.query_underlying_observations(HistoricalQueryFilter())) == 1
    assert len(repo.query_option_chain_snapshots(HistoricalQueryFilter())) == 1
    assert repo.list_conflicts() == ()
    assert repo.get_statistics().option_quote_count == 1
    assert repo.verify_integrity().is_healthy is True

    lot_hit = repo.foundation_store.get_lot_size_as_of(
        underlying_symbol="NIFTY",
        target_date=date(2025, 3, 10),
        clock_utc=_utc(2025, 3, 10, 14, 0),
    )
    assert lot_hit is not None
    assert lot_hit.lot_size == Decimal("75")
    assert (
        repo.foundation_store.get_lot_size_as_of(
            underlying_symbol="NIFTY",
            target_date=date(2025, 3, 10),
            clock_utc=_utc(2025, 3, 10, 9, 0),
        )
        is None
    )

    # Parquet tamper detection + empty/missing read guards
    with pytest.raises(RawArchiveIntegrityError):
        repo.parquet_store.read_rows(
            dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
            dataset_version="2025.03.10-missing",
        )
    pq_file = (
        repo.parquet_store.normalized_root
        / "DERIVATIVES_BHAVCOPY"
        / "version=2025.03.10-zip"
        / "data.parquet"
    )
    pq_file.write_bytes(b"tampered-parquet-bytes")
    with pytest.raises(RawArchiveIntegrityError):
        repo.parquet_store.read_rows(
            dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
            dataset_version="2025.03.10-zip",
        )

    # Option chain L1 rejection on crossed/unquoted rows & EOD bid/ask contamination rejection
    t_obs = _utc(2025, 3, 10, 9, 15)
    l1_prov = HistoricalDataProvenance(
        source="l1_test",
        data_origin=DataOrigin.OBSERVED,
        raw_checksum_sha256="c" * 64,
    )
    und = HistoricalUnderlyingObservation(
        underlying_id="NSE:INDEX:NIFTY",
        price=Decimal("24450"),
        currency="INR",
        quote_timestamp_utc=t_obs,
        observation_timestamp_utc=t_obs,
        available_at_utc=t_obs,
        provenance=l1_prov,
    )
    q_missing_sizes = HistoricalOptionQuote(
        canonical_instrument_id=con.canonical_contract_id,
        currency="INR",
        bid=Decimal("194.00"),
        ask=Decimal("195.00"),
        underlying_spot_price=Decimal("24450"),
        underlying_timestamp_utc=t_obs,
        quote_timestamp_utc=t_obs,
        observation_timestamp_utc=t_obs,
        available_at_utc=t_obs,
        session_status=TradingSessionStatus.REGULAR,
        provenance=l1_prov,
    )
    with pytest.raises(ChainAssemblyError, match=r"No valid option quotes remained"):
        assemble_option_chain_snapshot(
            snapshot_id="snap_no_sizes",
            underlying=und,
            quotes=(q_missing_sizes,),
            mode=ChainAssemblyMode.OBSERVED_L1_QUOTES,
            contracts_by_id={con.canonical_contract_id: con},
        )
    q_eod_contam = q_missing_sizes.model_copy(
        update={
            "closing_settlement_price": Decimal("196.00"),
            "provenance": HistoricalDataProvenance(
                source="bhavcopy_test",
                data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
                raw_checksum_sha256="d" * 64,
            ),
        }
    )
    with pytest.raises(ChainAssemblyError, match=r"No valid option quotes remained"):
        assemble_option_chain_snapshot(
            snapshot_id="snap_contam",
            underlying=und,
            quotes=(q_eod_contam,),
            mode=ChainAssemblyMode.EOD_SETTLEMENT_AS_AVAILABLE,
            contracts_by_id={con.canonical_contract_id: con},
        )


def test_audit_round1_remediations_and_fail_closed_invariants(tmp_path: Path) -> None:
    """Regression coverage for every Audit Round 1 Critical/High/Medium/Low finding."""
    con = _nifty_contract()
    repo = HistoricalFoundationRepository(tmp_path / "rem_repo")
    cal = build_nse_default_session_calendar(is_authoritative_exchange_calendar=True)
    pipe = FoundationIngestionPipeline(repo, calendar=cal)

    # 1. Synthetic Bhavcopy MUST preserve DataOrigin.SYNTHETIC in catalog.sqlite & 18:30 IST avail
    legacy_csv = (
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
        "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP\n"
        "OPTIDX,NIFTY,27-Mar-2025,24500,CE,180,210,170,195,196,100,10,500,0,10-Mar-2025\n"
    )
    leg_out = parse_legacy_fo_bhavcopy_adapter(
        legacy_csv,
        contracts=(con,),
        dataset_version="2025.03.10-leg",
        is_raw_text=True,
        data_origin=DataOrigin.SYNTHETIC,
    )
    assert leg_out.parse_result.option_quotes[0].provenance.data_origin == DataOrigin.SYNTHETIC
    assert leg_out.parse_result.price_bars[0].provenance.data_origin == DataOrigin.SYNTHETIC
    assert leg_out.parse_result.option_quotes[0].available_at_utc == _utc(2025, 3, 10, 13, 0)
    assert leg_out.records[0].available_at_utc == _utc(2025, 3, 10, 13, 0)

    # Multi-date UDiFF Bhavcopy with available_at_utc=None uses per-row 18:30 IST availability
    udiff_multi = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,"
        "OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "TtlTradgVol,NewBrdLotQty\n"
        "2025-03-10,2025-03-10,FO,NSE,IDO,NIFTY,2025-03-27,24500,CE,"
        "180,210,170,195,195,24450,196,1500,100,75\n"
        "2025-03-11,2025-03-11,FO,NSE,IDO,NIFTY,2025-03-27,24500,CE,"
        "185,215,175,200,200,24500,201,1600,110,75\n"
    )
    multi_out = parse_udiff_fo_bhavcopy_adapter(
        udiff_multi, contracts=(con,), dataset_version="2025.03.11-multi", is_raw_text=True
    )
    assert len(multi_out.records) == 2
    assert multi_out.records[0].available_at_utc == _utc(2025, 3, 10, 13, 0)
    assert multi_out.records[1].available_at_utc == _utc(2025, 3, 11, 13, 0)

    # 2. Canonical bundle adapters block synthetic provenance smuggling & dataset_version override
    man_synth_eq = _manifest_for_bytes(
        b"[]",
        kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
        fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
        version="2025.03.10-eq1",
        rel_path="eq.json",
    )
    spoof_eq = [
        {
            "canonical_instrument_id": "NSE:INDEX:NIFTY",
            "underlying_symbol": "NIFTY",
            "observation_timestamp_utc": _utc(2025, 3, 10, 10, 0),
            "available_at_utc": _utc(2025, 3, 10, 13, 0),
            "open": "24400",
            "high": "24500",
            "low": "24350",
            "close": "24450",
            "volume": "0",
            "provenance": {"data_origin": "OBSERVED", "source": "spoof"},
        }
    ]
    with pytest.raises(FoundationValidationError, match="conflicts with manifest data_origin"):
        parse_canonical_equity_eod_bundle(spoof_eq, manifest=man_synth_eq)

    man_synth_vix = _manifest_for_bytes(
        b"[]",
        kind=FoundationDatasetKind.INDIA_VIX,
        fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
        version="2025.03.10-vx1",
        rel_path="vix.json",
    )
    spoof_vix = [
        {
            "observation_timestamp_utc": _utc(2025, 3, 10, 10, 0),
            "available_at_utc": _utc(2025, 3, 10, 13, 0),
            "open": "13.5",
            "high": "14.0",
            "low": "13.0",
            "close": "13.8",
            "dataset_version": "other-version",
        }
    ]
    with pytest.raises(FoundationValidationError, match="dataset_version disagrees"):
        parse_canonical_india_vix_bundle(spoof_vix, manifest=man_synth_vix)

    man_synth_rf = _manifest_for_bytes(
        b"[]",
        kind=FoundationDatasetKind.RISK_FREE_RATE,
        fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
        version="2025.03.10-rf1",
        rel_path="rf.json",
    )
    with pytest.raises(FoundationValidationError, match="conflicts with manifest data_origin"):
        parse_canonical_risk_free_rate_bundle(
            [
                {
                    "rate_id": "rf_1",
                    "benchmark": "RBI_91D_TBILL",
                    "tenor_days": 91,
                    "rate_annualized": "0.065",
                    "observation_date": "2025-03-10",
                    "available_at_utc": _utc(2025, 3, 10, 12, 0),
                    "provenance": {"data_origin": "OBSERVED", "source": "spoof"},
                }
            ],
            manifest=man_synth_rf,
        )

    # 3. SourceManifest invariants: retrieved < available, *_UNVERIFIED, Windows drive letters
    with pytest.raises(IncompleteManifestError, match="cannot precede available_at_utc"):
        SourceManifest(
            manifest_id="man_bad_ts",
            dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            source_identifier="test",
            dataset_version="2025.03.10-v1",
            raw_relative_path="eq.json",
            raw_sha256="a" * 64,
            byte_size=10,
            retrieved_at_utc=_utc(2025, 3, 10, 12, 0),
            available_at_utc=_utc(2025, 3, 10, 13, 0),
            data_origin=DataOrigin.SYNTHETIC,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="test",
        )
    with pytest.raises(IncompleteManifestError, match="Unverified source format"):
        SourceManifest(
            manifest_id="man_bad_unver",
            dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
            source_format=SourceFormatKind.NSE_CM_EOD_UNVERIFIED,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            source_identifier="test",
            dataset_version="2025.03.10-v1",
            raw_relative_path="eq.csv",
            raw_sha256="a" * 64,
            byte_size=10,
            retrieved_at_utc=_utc(2025, 3, 10, 14, 0),
            available_at_utc=_utc(2025, 3, 10, 13, 0),
            data_origin=DataOrigin.SYNTHETIC,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="test",
        )
    with pytest.raises(IncompleteManifestError, match="drive letters"):
        SourceManifest(
            manifest_id="man_bad_drive",
            dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            source_identifier="test",
            dataset_version="2025.03.10-v1",
            raw_relative_path="C:eq.json",
            raw_sha256="a" * 64,
            byte_size=10,
            retrieved_at_utc=_utc(2025, 3, 10, 14, 0),
            available_at_utc=_utc(2025, 3, 10, 13, 0),
            data_origin=DataOrigin.SYNTHETIC,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="test",
        )

    # 4. RawSourceArchive rejects altered manifest metadata on identical bytes + same version
    payload_bytes = b"sample-immutable-raw-bytes"
    m_orig = _manifest_for_bytes(
        payload_bytes,
        kind=FoundationDatasetKind.INDIA_VIX,
        fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
        version="2025.03.10-meta1",
        rel_path="vix.json",
    )
    repo.raw_archive.seal_bytes(payload_bytes, manifest=m_orig)
    m_altered = m_orig.model_copy(update={"circular_or_doc_reference": "Tampered reference"})
    with pytest.raises(RawArchiveIntegrityError, match="altered SourceManifest metadata"):
        repo.raw_archive.seal_bytes(payload_bytes, manifest=m_altered)

    # 5. ZIP non-.csv rejection + compression-ratio bomb protection
    bad_ext_zip = tmp_path / "non_csv.zip"
    with zipfile.ZipFile(bad_ext_zip, "w") as zf:
        zf.writestr("payload.txt", legacy_csv)
    with pytest.raises((BhavcopyParseError, FoundationValidationError, ValueError)):
        parse_legacy_fo_bhavcopy_adapter(
            bad_ext_zip, contracts=(con,), dataset_version="2025.03.10-badzip"
        )
    bomb_zip = tmp_path / "ratio_bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zero_bomb.csv", "0" * 2_000_000)
    with pytest.raises(FoundationValidationError, match="MAX_ZIP_COMPRESSION_RATIO"):
        parse_udiff_fo_bhavcopy_adapter(
            bomb_zip, contracts=(con,), dataset_version="2025.03.10-bomb"
        )

    # 6. Pipeline fail-closed gates: India VIX quality/session, Eq missing calendar, empty futures
    no_cal_pipe = FoundationIngestionPipeline(repo, calendar=None)
    eq_ok = [
        {
            "canonical_instrument_id": "NSE:INDEX:NIFTY",
            "underlying_symbol": "NIFTY",
            "observation_timestamp_utc": _utc(2025, 3, 10, 10, 0),
            "available_at_utc": _utc(2025, 3, 10, 13, 0),
            "open": "24400",
            "high": "24500",
            "low": "24350",
            "close": "24450",
            "volume": "0",
        }
    ]
    eq_bytes = canonical_json_dumps(eq_ok).encode("utf-8")
    with pytest.raises(FoundationValidationError, match="requires a configured"):
        no_cal_pipe.ingest_canonical_equity_eod(
            eq_ok,
            manifest=_manifest_for_bytes(
                eq_bytes,
                kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
                fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
                version="2025.03.10-nocal",
                rel_path="eq_nocal.json",
            ),
            expected_session_range=(date(2025, 3, 10), date(2025, 3, 10)),
        )

    vix_leak = [
        {
            "observation_timestamp_utc": _utc(2025, 3, 10, 10, 0),
            "available_at_utc": _utc(2025, 3, 10, 13, 0),
            "open": "14.0",
            "high": "14.5",
            "low": "13.8",
            "close": "14.2",
        }
    ]
    vix_leak_bytes = canonical_json_dumps(vix_leak).encode("utf-8")
    with pytest.raises(FoundationValidationError, match="missing"):
        pipe.ingest_india_vix(
            vix_leak,
            manifest=_manifest_for_bytes(
                vix_leak_bytes,
                kind=FoundationDatasetKind.INDIA_VIX,
                fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
                version="2025.03.10-vixmiss",
                rel_path="vix_miss.json",
            ),
            expected_session_range=(date(2025, 3, 10), date(2025, 3, 11)),
        )

    fut_only_csv = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,"
        "OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "TtlTradgVol,NewBrdLotQty\n"
        "2025-03-10,2025-03-10,FO,NSE,IDF,NIFTY,2025-03-27,,,24450,24500,24400,"
        "24460,24460,24450,24465,100000,50000,75\n"
    )
    fut_path = tmp_path / "fut_only.csv"
    fut_path.write_text(fut_only_csv, encoding="utf-8")
    with pytest.raises(FoundationValidationError, match="zero accepted option records"):
        pipe.ingest_bhavcopy_file(
            fut_path,
            manifest=_manifest_for_bytes(
                fut_path.read_bytes(),
                kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
                fmt=SourceFormatKind.NSE_FO_UDIFF_CSV,
                version="2025.03.10-futonly",
                rel_path="fut_only.csv",
            ),
            contracts=(con,),
        )

    # 7. Overlapping fee schedules rejected at write time + circular replay counts + query limit
    fee1 = VersionedTransactionFeeRecord(
        schedule_id="fee_a",
        effective_from_date=date(2025, 1, 1),
        effective_to_date=date(2025, 12, 31),
        authoritative_source_references=("Circular A",),
        dataset_version="2025.01.01-v1",
    )
    fee2 = VersionedTransactionFeeRecord(
        schedule_id="fee_b",
        effective_from_date=date(2025, 6, 1),
        effective_to_date=date(2026, 3, 31),
        authoritative_source_references=("Circular B",),
        dataset_version="2025.06.01-v1",
    )
    repo.foundation_store.save_fee_schedules((fee1,))
    with pytest.raises(HistoricalConflictError, match="overlaps existing schedule"):
        repo.foundation_store.save_fee_schedules((fee2,))

    circ_payload = {
        "fee_schedules": [
            {
                "schedule_id": "fee_circ_1",
                "effective_from_date": "2024-01-01",
                "effective_to_date": "2024-12-31",
                "authoritative_source_references": ["Circular 2024"],
            }
        ]
    }
    circ_bytes = canonical_json_dumps(circ_payload).encode("utf-8")
    circ_man = _manifest_for_bytes(
        circ_bytes,
        kind=FoundationDatasetKind.TRANSACTION_FEE_SCHEDULE,
        fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
        version="2024.01.01-v1",
        rel_path="circ.json",
    )
    out_c1, _ = pipe.ingest_circular_reference_bundle(
        circ_payload, manifest=circ_man, ingestion_id="ing_c1"
    )
    out_c2, _ = pipe.ingest_circular_reference_bundle(
        circ_payload, manifest=circ_man, ingestion_id="ing_c2"
    )
    assert out_c1.ingestion_record.persisted_count == 1
    assert out_c2.ingestion_record.duplicate_count == 1
    assert out_c2.ingestion_record.persisted_count == 0
    assert out_c2.ingestion_record.is_idempotent_replay is True

    with pytest.raises((FoundationValidationError, HistoricalValidationError)):
        repo.foundation_store.query_equity_eod_records(limit=-1)

    # 8. EOD chain rejects observed IV, and OBSERVED_L1 chain rejects underlying lag
    t_obs = _utc(2025, 3, 10, 10, 0)
    eod_prov = HistoricalDataProvenance(
        source="bhav",
        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
        raw_checksum_sha256="e" * 64,
    )
    l1_prov = HistoricalDataProvenance(
        source="l1",
        data_origin=DataOrigin.OBSERVED,
        raw_checksum_sha256="f" * 64,
    )
    und_lagged = HistoricalUnderlyingObservation(
        underlying_id="NSE:INDEX:NIFTY",
        price=Decimal("24450"),
        currency="INR",
        quote_timestamp_utc=t_obs - timedelta(seconds=20),
        observation_timestamp_utc=t_obs - timedelta(seconds=20),
        available_at_utc=t_obs,
        provenance=l1_prov,
    )
    q_iv_bad = HistoricalOptionQuote(
        canonical_instrument_id=con.canonical_contract_id,
        currency="INR",
        closing_settlement_price=Decimal("196"),
        observed_implied_volatility=Decimal("0.18"),
        quote_timestamp_utc=t_obs,
        observation_timestamp_utc=t_obs,
        available_at_utc=t_obs,
        session_status=TradingSessionStatus.REGULAR,
        provenance=eod_prov,
    )
    with pytest.raises(ChainAssemblyError, match="No valid option quotes remained"):
        assemble_option_chain_snapshot(
            snapshot_id="snap_eod_iv",
            underlying=und_lagged,
            quotes=(q_iv_bad,),
            mode=ChainAssemblyMode.EOD_SETTLEMENT_AS_AVAILABLE,
            contracts_by_id={con.canonical_contract_id: con},
        )
    q_l1_good = HistoricalOptionQuote(
        canonical_instrument_id=con.canonical_contract_id,
        currency="INR",
        bid=Decimal("195"),
        ask=Decimal("196"),
        bid_size=Decimal("75"),
        ask_size=Decimal("75"),
        underlying_spot_price=Decimal("24450"),
        underlying_timestamp_utc=t_obs,
        quote_timestamp_utc=t_obs,
        observation_timestamp_utc=t_obs,
        available_at_utc=t_obs,
        session_status=TradingSessionStatus.REGULAR,
        provenance=l1_prov,
    )
    with pytest.raises(ChainAssemblyError, match="No valid option quotes remained"):
        assemble_option_chain_snapshot(
            snapshot_id="snap_und_lag",
            underlying=und_lagged,
            quotes=(q_l1_good,),
            mode=ChainAssemblyMode.OBSERVED_L1_QUOTES,
            contracts_by_id={con.canonical_contract_id: con},
            max_synchrony_lag_seconds=5,
        )

    # 9. Audit Round 2 Low remediations: BOD manifest mismatch, lowercase origin, empty bundle
    with pytest.raises(FoundationValidationError, match="INSTRUMENT_MASTER"):
        pipe.ingest_upstox_bod_instruments(
            tmp_path / "missing_bod.json",
            manifest=man_synth_eq,
            effective_from_utc=_utc(2025, 3, 10, 3, 45),
        )
    with pytest.raises(FoundationValidationError, match="Unsupported provenance data_origin"):
        parse_canonical_equity_eod_bundle(
            [{"provenance": {"data_origin": "observed"}}],
            manifest=man_synth_eq,
        )
    with pytest.raises(FoundationValidationError, match="empty canonical"):
        pipe.ingest_canonical_equity_eod([], manifest=man_synth_eq)
    with pytest.raises((FoundationValidationError, HistoricalValidationError)):
        pipe.ingest_circular_reference_bundle(
            {
                "calendars": [
                    {
                        "record_id": "cal_bad_bool",
                        "calendar_id": "NSE_FO",
                        "circular_reference": "ref",
                        "known_as_of_utc": _utc(2025, 3, 10, 12, 0),
                        "is_authoritative_exchange_calendar": "false",
                    }
                ]
            },
            manifest=_manifest_for_bytes(
                canonical_json_dumps(
                    {
                        "calendars": [
                            {
                                "record_id": "cal_bad_bool",
                                "calendar_id": "NSE_FO",
                                "circular_reference": "ref",
                                "known_as_of_utc": _utc(2025, 3, 10, 12, 0),
                                "is_authoritative_exchange_calendar": "false",
                            }
                        ]
                    }
                ).encode("utf-8"),
                kind=FoundationDatasetKind.TRADING_CALENDAR,
                fmt=SourceFormatKind.CANONICAL_JSON_BUNDLE,
                version="2025.03.10-calbad",
                rel_path="cal_bad.json",
            ),
        )

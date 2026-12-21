"""Comprehensive unit, persistence, causality, ingestion & security tests for Phase 10.3."""

from __future__ import annotations

import gzip
import json
import sqlite3
import subprocess
import sys
import zipfile
from datetime import UTC, date, datetime
from decimal import (
    ROUND_DOWN,
    Decimal,
    FloatOperation,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path

import pytest

import market_data.historical as md_hist
from core.enums import (
    BarInterval,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from market_data.historical import (
    BhavcopyFormat,
    BhavcopyParseError,
    ConflictPolicy,
    DataOrigin,
    DuplicateResolutionStatus,
    ExpiryCadence,
    HistoricalConflictError,
    HistoricalDataGrade,
    HistoricalDataProvenance,
    HistoricalDataProvider,
    HistoricalDatasetSnapshot,
    HistoricalIngestionCoordinator,
    HistoricalIngestionError,
    HistoricalInstrumentVersion,
    HistoricalIntegrityError,
    HistoricalOptionChainSnapshot,
    HistoricalOptionContract,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalProviderError,
    HistoricalProviderRequest,
    HistoricalQueryFilter,
    HistoricalRepository,
    HistoricalStorageError,
    HistoricalUnderlyingObservation,
    HistoricalValidationError,
    IngestionPolicyConfig,
    IngestionRequest,
    JsonlHistoricalStore,
    MockHistoricalDataProvider,
    SQLiteHistoricalStore,
    canonical_json_dumps,
    compute_canonical_content_sha256,
    create_dataset_snapshot,
    detect_bhavcopy_format,
    format_records_csv_report,
    parse_nse_bhavcopy_file,
    parse_nse_bhavcopy_text,
    sanitize_csv_cell,
    verify_dataset_snapshot,
)
from market_data.instruments import InstrumentKind, InstrumentStatus

_ROOT = Path(__file__).resolve().parents[2]


def _utc(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _prov(
    source: str = "nse_l1", origin: DataOrigin = DataOrigin.OBSERVED
) -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source=source,
        data_origin=origin,
        dataset_id="ds_test",
        ingestion_batch_id="b1",
        raw_checksum_sha256="b" * 64,
        ingested_at_utc=_utc(2025, 3, 28, 12, 0),
        is_adjusted=False,
    )


def _contract(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    und_id: str = "NSE:INDEX:NIFTY",
    und_sym: str = "NIFTY",
    opt_type: OptionType = OptionType.CALL,
    strike: str = "22000",
    exp: date = date(2025, 3, 27),
    lot: str = "75",
    settlement: SettlementType = SettlementType.CASH,
) -> HistoricalOptionContract:
    ver = HistoricalInstrumentVersion(
        canonical_instrument_id=cid,
        underlying_id=und_id,
        exchange="NSE",
        segment="NFO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol=f"{und_sym}25MAR{strike}{'CE' if opt_type == OptionType.CALL else 'PE'}",
        currency="INR",
        status=InstrumentStatus.ACTIVE,
        effective_from_utc=_utc(2025, 1, 1, 3, 45),
        effective_to_utc=_utc(2025, 4, 1, 3, 45),
        multiplier=Decimal(lot),
        tick_size=Decimal("0.05"),
        source_provider="nse_master",
        metadata={"underlying_symbol": und_sym},
    )
    return HistoricalOptionContract(
        instrument=ver,
        underlying_instrument_id=und_id,
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=settlement,
        lot_size=Decimal(lot),
        contract_multiplier=Decimal(lot),
        currency="INR",
        expiry_cadence=ExpiryCadence.MONTHLY,
    )


def _quote(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    bid: str | None = "120.0500",
    ask: str | None = "121.2500",
    obs_ts: datetime | None = None,
    avail_ts: datetime | None = None,
    source: str = "nse_l1",
    origin: DataOrigin = DataOrigin.OBSERVED,
    last_px: str | None = "120.50",
) -> HistoricalOptionQuote:
    ot = obs_ts or _utc(2025, 3, 20, 6, 0)
    at = avail_ts or ot
    return HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        bid_size=Decimal("150") if bid is not None else None,
        ask_size=Decimal("225") if ask is not None else None,
        last_price=Decimal(last_px) if last_px is not None else None,
        volume=Decimal("1000"),
        open_interest=Decimal("25000"),
        quote_timestamp_utc=ot,
        observation_timestamp_utc=ot,
        available_at_utc=at,
        session_status=TradingSessionStatus.REGULAR,
        quality_status=DataQualityStatus.VALID,
        provenance=_prov(source=source, origin=origin),
    )


def _bar(
    *,
    cid: str = "NSE:INDEX:NIFTY",
    obs_ts: datetime | None = None,
    avail_ts: datetime | None = None,
    close: str = "22150.25",
    source: str = "nse_eod",
) -> HistoricalPriceBar:
    ot = obs_ts or _utc(2025, 3, 20, 10, 0)
    return HistoricalPriceBar(
        canonical_instrument_id=cid,
        interval=BarInterval.ONE_DAY,
        observation_timestamp_utc=ot,
        available_at_utc=avail_ts or ot,
        open=Decimal("22000.00"),
        high=Decimal("22200.00"),
        low=Decimal("21950.00"),
        close=Decimal(close),
        adjusted_close=Decimal(close),
        volume=Decimal("5000"),
        currency="INR",
        provenance=_prov(source=source, origin=DataOrigin.OBSERVED),
    )


class TestPhase103ExportsAndSerialization:
    """Verify exports, canonical hashing, CSV safety, and Decimal isolation."""

    def test_subprocess_imports_and_canonical_decimal_hash_stability(self) -> None:
        assert len(md_hist.__all__) == len(set(md_hist.__all__))
        code = (
            "import market_data.historical as mh; "
            "assert hasattr(mh, 'SQLiteHistoricalStore'); "
            "assert hasattr(mh, 'parse_nse_bhavcopy_text'); "
            "print('EXPORT_OK')"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout.strip() == "EXPORT_OK"

        # Hash ignores volatile ingested_at_utc & trailing Decimal zeroes
        q_a = _quote(bid="120.5000", ask="121.00")
        q_b = HistoricalOptionQuote(
            **{
                **q_a.model_dump(mode="python"),
                "bid": Decimal("120.5"),
                "ask": Decimal("121"),
                "provenance": HistoricalDataProvenance(
                    source="nse_l1",
                    data_origin=DataOrigin.OBSERVED,
                    dataset_id="ds_test",
                    ingestion_batch_id="b1",
                    raw_checksum_sha256="b" * 64,
                    ingested_at_utc=_utc(2026, 1, 1, 0, 0),
                    is_adjusted=False,
                ),
            }
        )
        assert compute_canonical_content_sha256(q_a) == compute_canonical_content_sha256(q_b)

        with pytest.raises(HistoricalIntegrityError):
            canonical_json_dumps({"bad": 1.25})

        # CSV formula injection escaping
        assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
        assert sanitize_csv_cell("+1+1") == "'+1+1"
        assert sanitize_csv_cell("@SUM(1,2)") == "'@SUM(1,2)"
        assert sanitize_csv_cell("-100") == "'-100"
        csv_text = format_records_csv_report(("sym", "msg"), (("NIFTY", "=bad"),))
        assert "'=bad" in csv_text


class TestSQLiteAndJsonlStoresParity:
    """Test SQLite & JSONL durable persistence, rollback, conflicts, corruption & causality."""

    def test_sqlite_schema_rollback_conflicts_multi_source_and_reopen(self, tmp_path: Path) -> None:
        db_file = tmp_path / "historical_options.db"
        store = SQLiteHistoricalStore(db_file)
        assert isinstance(store, HistoricalRepository)
        assert store.current_schema_version_number() == 1
        assert store.initialize_schema() == 1  # idempotent migration

        c1 = _contract()
        store.save_option_contracts((c1,))
        store.save_instrument_versions((c1.instrument,))

        q_obs1 = _quote(obs_ts=_utc(2025, 3, 20, 6, 0), avail_ts=_utc(2025, 3, 20, 6, 0))
        q_obs2 = _quote(obs_ts=_utc(2025, 3, 21, 6, 0), avail_ts=_utc(2025, 3, 21, 11, 0))
        w1 = store.save_option_quotes((q_obs1, q_obs2))
        assert w1.inserted_count == 2
        assert w1.per_item_statuses == (
            DuplicateResolutionStatus.INSERTED,
            DuplicateResolutionStatus.INSERTED,
        )

        # Exact duplicate skipped safely
        w_dup = store.save_option_quotes((q_obs1,))
        assert w_dup.exact_duplicate_count == 1
        assert w_dup.per_item_statuses == (DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED,)

        # Different source at exact same timestamps legitimately coexists!
        q_alt_src = _quote(
            obs_ts=_utc(2025, 3, 20, 6, 0),
            avail_ts=_utc(2025, 3, 20, 6, 0),
            source="nse_vendor_b",
            bid="120.10",
            ask="121.30",
        )
        w_alt = store.save_option_quotes((q_alt_src,))
        assert w_alt.distinct_source_count == 1
        assert w_alt.per_item_statuses == (DuplicateResolutionStatus.DISTINCT_SOURCE_ACCEPTED,)

        # Atomic rollback on conflict mid-batch under FAIL_ON_CONFLICT
        q_new_t3 = _quote(obs_ts=_utc(2025, 3, 22, 6, 0), avail_ts=_utc(2025, 3, 22, 6, 0))
        q_conflict = _quote(
            obs_ts=_utc(2025, 3, 20, 6, 0),
            avail_ts=_utc(2025, 3, 20, 6, 0),
            bid="999.00",
            ask="999.50",
        )
        with pytest.raises(HistoricalConflictError):
            store.save_option_quotes(
                (q_new_t3, q_conflict), conflict_policy=ConflictPolicy.FAIL_ON_CONFLICT
            )
        # Verify q_new_t3 was rolled back completely!
        assert (
            store.query_option_quotes(HistoricalQueryFilter(start_utc=_utc(2025, 3, 22, 0, 0)))
            == ()
        )

        # Quarantine mode preserves original AND records ConflictRecord
        w_quar = store.save_option_quotes(
            (q_new_t3, q_conflict), conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP
        )
        assert w_quar.inserted_count == 1
        assert w_quar.conflict_count == 1
        assert len(store.list_conflicts()) == 1

        # SQL injection resilience & reopen persistence
        inj = store.query_option_quotes(
            HistoricalQueryFilter(canonical_instrument_id="X'; DROP TABLE option_quotes; --")
        )
        assert inj == ()

        reopened = SQLiteHistoricalStore(db_file)
        assert reopened.verify_integrity().is_healthy is True
        stats = reopened.get_statistics()
        assert stats.option_quote_count == 4
        assert stats.conflict_count == 1
        assert set(stats.sources) >= {"nse_l1", "nse_vendor_b"}

        # Causality filter blocks late-available q_obs2 (11:00) & future q_new_t3 (Mar 22)
        visible = reopened.query_option_quotes(
            HistoricalQueryFilter(
                underlying_id="NSE:INDEX:NIFTY",
                expiration_date=date(2025, 3, 27),
                clock_utc=_utc(2025, 3, 21, 10, 0),
            )
        )
        assert len(visible) == 2
        assert all(q.available_at_utc <= _utc(2025, 3, 21, 10, 0) for q in visible)

        visible_11 = reopened.query_option_quotes(
            HistoricalQueryFilter(
                underlying_id="NSE:INDEX:NIFTY",
                expiration_date=date(2025, 3, 27),
                clock_utc=_utc(2025, 3, 21, 11, 0),
            )
        )
        assert len(visible_11) == 3
        assert all(q.available_at_utc <= _utc(2025, 3, 21, 11, 0) for q in visible_11)

    def test_jsonl_compressed_streaming_corruption_and_parity(self, tmp_path: Path) -> None:
        j_dir = tmp_path / "jsonl_gz_store"
        jstore = JsonlHistoricalStore(j_dir, compress=True)
        c1 = _contract()
        jstore.save_option_contracts((c1,))
        q1 = _quote(obs_ts=_utc(2025, 3, 20, 6, 0))
        q2 = _quote(obs_ts=_utc(2025, 3, 21, 6, 0), avail_ts=_utc(2025, 3, 21, 11, 0))
        q_alt = _quote(obs_ts=_utc(2025, 3, 20, 6, 0), source="nse_alt", bid="119.50")

        res = jstore.save_option_quotes((q1, q2, q_alt, q1))
        assert res.inserted_count == 2
        assert res.distinct_source_count == 1
        assert res.exact_duplicate_count == 1

        reopened = JsonlHistoricalStore(j_dir, compress=True)
        fetched = reopened.query_option_quotes(
            HistoricalQueryFilter(clock_utc=_utc(2025, 3, 21, 10, 0))
        )
        assert len(fetched) == 2
        # Ordered deterministically by (obs_ts, quote_ts, instrument_id, source): nse_alt < nse_l1
        assert fetched[0].provenance.source == "nse_alt"
        assert fetched[0].bid == Decimal("119.50")
        assert fetched[1].provenance.source == "nse_l1"
        assert fetched[1].bid == Decimal("120.0500")  # exact numeric Decimal preserved

        # Save price bar & underlying obs & snapshot
        b1 = _bar()
        jstore.save_price_bars((b1,))
        u1 = HistoricalUnderlyingObservation(
            underlying_id="NSE:INDEX:NIFTY",
            price=Decimal("22100.00"),
            currency="INR",
            quote_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            observation_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            available_at_utc=_utc(2025, 3, 20, 6, 0),
            provenance=_prov(),
        )
        jstore.save_underlying_observations((u1,))
        snap = HistoricalOptionChainSnapshot(
            snapshot_id="chain_01",
            underlying=u1,
            quotes=(q1,),
            observation_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            available_at_utc=_utc(2025, 3, 20, 6, 15),
            source="nse_l1",
        )
        jstore.save_option_chain_snapshot(snap)
        assert (
            reopened.get_option_chain_snapshot("chain_01", clock_utc=_utc(2025, 3, 20, 6, 5))
            is None
        )
        assert (
            reopened.get_option_chain_snapshot("chain_01", clock_utc=_utc(2025, 3, 20, 6, 15))
            == snap
        )

        # Corrupt line detection & fail_on_corrupt_read check on uncompressed store
        raw_dir = tmp_path / "jsonl_plain"
        plain = JsonlHistoricalStore(raw_dir, compress=False)
        plain.save_option_quotes((q1,))
        rec_file = raw_dir / "historical_records.jsonl"
        with rec_file.open("a", encoding="utf-8") as fp:
            fp.write("{bad json line\n")
        report = plain.verify_integrity()
        assert report.is_healthy is False
        assert len(report.corrupt_entries) == 1
        assert report.corrupt_entries[0].line_number == 2

        strict_plain = JsonlHistoricalStore(raw_dir, compress=False, fail_on_corrupt_read=True)
        with pytest.raises(HistoricalIntegrityError):
            strict_plain.query_option_quotes()


class TestNSEBhavcopyIngestionProvidersAndSnapshots:
    """Test Legacy & UDiFF Bhavcopy parsing, security, ingestion & snapshot hashes."""

    def test_legacy_and_udiff_nse_bhavcopy_no_fabricated_bid_ask(self, tmp_path: Path) -> None:
        c_ce = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
            opt_type=OptionType.CALL,
            strike="22000",
        )
        c_pe = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:PE:22000:V1",
            opt_type=OptionType.PUT,
            strike="22000",
        )
        legacy_csv = "\n".join(
            [
                "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP",
                "FUTIDX,NIFTY,27-Mar-2025,0,XX,22100,22180,22050,22150,22155,1000,100,50000,1000,20-Mar-2025",
                "OPTIDX,NIFTY,27-Mar-2025,22000,CE,180.00,210.00,170.00,205.50,206.00,1200,500,80000,2500,20-Mar-2025",
                "OPTIDX,NIFTY,27-Mar-2025,99999,CE,1.00,2.00,1.00,1.50,1.50,10,1,100,0,20-Mar-2025",
            ]
        )
        res_leg = parse_nse_bhavcopy_text(
            legacy_csv, contracts=(c_ce, c_pe), source_filename="fo20MAR2025bhav.csv"
        )
        assert res_leg.bhavcopy_format == BhavcopyFormat.NSE_FO_LEGACY_CSV
        assert res_leg.futures_rows_skipped == 1
        assert len(res_leg.option_quotes) == 1
        assert len(res_leg.rejected_rows) == 1  # strike 99999 unresolved cleanly!
        assert res_leg.rejected_rows[0].row_number == 4
        lq = res_leg.option_quotes[0]
        assert lq.bid is None and lq.ask is None and lq.observed_implied_volatility is None
        assert lq.closing_settlement_price == Decimal("206.00")
        assert lq.last_price == Decimal("205.50")
        assert lq.provenance.data_origin == DataOrigin.EXCHANGE_SETTLEMENT
        # 15:30 IST on 2025-03-20 == 10:00 UTC; default available_at 16:00 IST == 10:30 UTC
        assert lq.observation_timestamp_utc == _utc(2025, 3, 20, 10, 0)
        assert lq.available_at_utc == _utc(2025, 3, 20, 10, 30)

        # UDiFF ZIP file test + bad lot check
        udiff_csv = "\n".join(
            [
                "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,XpryDt,StrkPric,OptnTp,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,NewBrdLotQty",
                "2025-03-20,2025-03-20,FO,NSE,IDO,101,,NIFTY,2025-03-27,22000,PE,110.00,125.00,95.00,102.00,101.25,115.00,22100.50,102.50,90000,-1000,3500,9000,75",
                "2025-03-20,2025-03-20,FO,NSE,IDO,102,,NIFTY,2025-03-27,22000,CE,180.00,210.00,170.00,205.50,205.00,190.00,22100.50,206.00,80000,200,1200,500,50",
            ]
        )
        zip_path = tmp_path / "BhavCopy_NSE_FO_20250320.zip"
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("BhavCopy_NSE_FO_0_0_0_20250320_F_0000.csv", udiff_csv)

        res_ud = parse_nse_bhavcopy_file(zip_path, contracts=(c_ce, c_pe))
        assert res_ud.bhavcopy_format == BhavcopyFormat.NSE_FO_UDIFF_CSV
        assert len(res_ud.option_quotes) == 1
        assert len(res_ud.rejected_rows) == 1  # NewBrdLotQty 50 != 75 rejected cleanly!
        uq = res_ud.option_quotes[0]
        assert uq.underlying_spot_price == Decimal("22100.50")
        assert uq.last_price == Decimal("101.25")
        assert uq.bid is None and uq.ask is None

        # Unknown header schema rejected cleanly
        with pytest.raises(BhavcopyParseError):
            detect_bhavcopy_format(("FOO", "BAR"))

    def test_bhavcopy_archive_security_and_path_traversal(self, tmp_path: Path) -> None:
        c_ce = _contract()
        # Zip Slip path traversal inside archive member rejected
        bad_zip = tmp_path / "slip.zip"
        with zipfile.ZipFile(bad_zip, mode="w") as zf:
            zf.writestr("../../evil.csv", "a,b\n1,2\n")
        with pytest.raises(HistoricalValidationError):
            parse_nse_bhavcopy_file(bad_zip, contracts=(c_ce,))

        # Multi-file ZIP rejected
        multi_zip = tmp_path / "multi.zip"
        with zipfile.ZipFile(multi_zip, mode="w") as zf:
            zf.writestr("a.csv", "a,b\n")
            zf.writestr("b.csv", "c,d\n")
        with pytest.raises(BhavcopyParseError):
            parse_nse_bhavcopy_file(multi_zip, contracts=(c_ce,))

        # Path traversal argument rejected
        with pytest.raises(HistoricalValidationError):
            parse_nse_bhavcopy_file("../secret.csv", contracts=(c_ce,))

        # Valid .csv.gz parses cleanly
        gz_path = tmp_path / "udiff.csv.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
            gz.write(
                "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,TtlTradgVol,NewBrdLotQty\n"
            )
            gz.write(
                "2025-03-20,2025-03-20,FO,NSE,IDO,NIFTY,2025-03-27,22000,CE,180,210,170,205,205,22100,206,80000,1200,75\n"
            )
        gz_res = parse_nse_bhavcopy_file(gz_path, contracts=(c_ce,))
        assert len(gz_res.option_quotes) == 1

    def test_coordinator_pagination_ingestion_failure_and_snapshots(self, tmp_path: Path) -> None:
        c_ce = _contract()
        q1 = _quote(obs_ts=_utc(2025, 3, 20, 6, 0))
        q2 = _quote(obs_ts=_utc(2025, 3, 20, 7, 0))
        q3 = _quote(obs_ts=_utc(2025, 3, 20, 8, 0))
        bad_raw = {
            "canonical_instrument_id": c_ce.canonical_contract_id,
            "currency": "INR",
            "bid": "150.00",
            "ask": "100.00",
            "quote_timestamp_utc": _utc(2025, 3, 20, 8, 30),
            "observation_timestamp_utc": _utc(2025, 3, 20, 8, 30),
            "available_at_utc": _utc(2025, 3, 20, 8, 30),
            "provenance": {"source": "mock_feed", "data_origin": "OBSERVED"},
        }
        # Synthetic quote (BRONZE) skipped cleanly when min_grade_to_persist = SILVER!
        q_synth = _quote(
            obs_ts=_utc(2025, 3, 20, 9, 0),
            origin=DataOrigin.SYNTHETIC,
            source="mock_synth",
        )
        provider = MockHistoricalDataProvider(
            contracts=(c_ce,),
            option_quotes=(q1, q2, q3, bad_raw, q_synth),
        )
        assert isinstance(provider, HistoricalDataProvider)

        store1 = SQLiteHistoricalStore(tmp_path / "ingest_1.db")
        coord = HistoricalIngestionCoordinator(
            store1,
            policy=IngestionPolicyConfig(min_grade_to_persist=HistoricalDataGrade.SILVER),
        )
        report = coord.ingest_from_provider(
            provider,
            IngestionRequest(
                ingestion_id="job_01",
                provider_request=HistoricalProviderRequest(limit=2),
            ),
            contracts_by_id={c_ce.canonical_contract_id: c_ce},
        )
        assert report.persistence_succeeded is True
        assert report.retrieved_count == 5
        assert report.accepted_count == 3
        assert report.rejected_count == 2  # crossed raw + BRONZE synthetic below SILVER
        assert report.persisted_count == 3

        # Snapshot hash reproducibility regardless of insertion order or created_at_utc!
        store2 = SQLiteHistoricalStore(tmp_path / "ingest_2.db")
        store2.save_option_contracts((c_ce,))
        store2.save_option_quotes((q3, q1, q2))  # reversed insertion order!

        snap1: HistoricalDatasetSnapshot = create_dataset_snapshot(
            store1, snapshot_id="s_test_01", created_at_utc=_utc(2025, 4, 1, 0, 0)
        )
        snap2: HistoricalDatasetSnapshot = create_dataset_snapshot(
            store2, snapshot_id="s_test_02", created_at_utc=_utc(2026, 1, 1, 0, 0)
        )
        assert snap1.dataset_content_sha256 == snap2.dataset_content_sha256
        assert snap1.record_count == 3
        assert verify_dataset_snapshot(snap1, store1).is_exact_match is True

        # Supplementing store1 later does NOT mutate snap1; verify detects added key cleanly!
        q4 = _quote(obs_ts=_utc(2025, 3, 24, 6, 0))
        store1.save_option_quotes((q4,))
        drift = verify_dataset_snapshot(snap1, store1)
        assert drift.is_exact_match is False
        assert len(drift.added_record_keys) == 1

        # Dirty Decimal context isolation during snapshot hashing + ingestion
        before = getcontext().copy()
        with localcontext() as dirty:
            dirty.prec = 4
            dirty.rounding = ROUND_DOWN
            dirty.traps[FloatOperation] = True
            dirty.traps[Inexact] = True
            snap_dirty = create_dataset_snapshot(store2, persist_manifest=False)
            assert snap_dirty.dataset_content_sha256 == snap2.dataset_content_sha256
        assert getcontext().prec == before.prec

        # Injected provider failure propagates HistoricalProviderError never silent empty list
        err_provider = MockHistoricalDataProvider(
            error_on_method={"fetch_option_quotes": RuntimeError("network down")}
        )
        with pytest.raises(HistoricalProviderError):
            coord.ingest_from_provider(
                err_provider,
                IngestionRequest(
                    ingestion_id="job_err",
                    provider_request=HistoricalProviderRequest(limit=10),
                ),
            )

        # Ingest Bhavcopy end-to-end into JSONL store cleanly
        csv_file = tmp_path / "udiff_ingest.csv"
        csv_file.write_text(
            "\n".join(
                [
                    "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,TtlTradgVol,NewBrdLotQty",
                    "2025-03-20,2025-03-20,FO,NSE,IDO,NIFTY,2025-03-27,22000,CE,180,210,170,205,205,22100,206,80000,1200,75",
                ]
            ),
            encoding="utf-8",
        )
        jstore_bhav = JsonlHistoricalStore(tmp_path / "bhav_jsonl")
        coord_bhav = HistoricalIngestionCoordinator(jstore_bhav)
        bhav_report = coord_bhav.ingest_nse_bhavcopy_file(
            csv_file,
            ingestion_id="bhav_01",
            contracts=(c_ce,),
        )
        assert bhav_report.persistence_succeeded is True
        assert bhav_report.persisted_count == 1
        assert jstore_bhav.get_statistics().price_bar_count == 1


class TestAudit1AndAudit2StorageIngestionAdversarial:
    """Adversarial Audit 1 & Audit 2 coverage: edge paths, parity, tampering & lifecycle."""

    def test_sqlite_memory_migrations_tampering_and_full_query_paths(self, tmp_path: Path) -> None:
        raw_mem = SQLiteHistoricalStore(":memory:", auto_migrate=False)
        assert raw_mem.current_schema_version_number() == 0
        assert raw_mem.initialize_schema() == 1

        c1 = _contract()
        c2 = _contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:PE:22100:V1",
            strike="22100",
            opt_type=OptionType.PUT,
        )
        assert raw_mem.save_instrument_versions((c1.instrument,)).inserted_count == 1
        assert raw_mem.save_option_contracts((c1, c2)).inserted_count == 2

        q1 = _quote(obs_ts=_utc(2025, 3, 20, 6, 0), avail_ts=_utc(2025, 3, 20, 6, 0))
        q2 = _quote(
            cid=c2.canonical_contract_id,
            obs_ts=_utc(2025, 3, 21, 6, 0),
            avail_ts=_utc(2025, 3, 21, 10, 0),
            origin=DataOrigin.SYNTHETIC,
            source="synth_vendor",
        )
        raw_mem.save_option_quotes((q1, q2))

        b1 = _bar(obs_ts=_utc(2025, 3, 20, 10, 0))
        b2 = _bar(
            cid=c2.canonical_contract_id,
            obs_ts=_utc(2025, 3, 21, 10, 0),
            avail_ts=_utc(2025, 3, 21, 12, 0),
            source="nse_alt",
        )
        assert raw_mem.save_price_bars((b1, b2)).inserted_count == 2

        u1 = HistoricalUnderlyingObservation(
            underlying_id="NSE:INDEX:NIFTY",
            price=Decimal("22100"),
            currency="INR",
            quote_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            observation_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            available_at_utc=_utc(2025, 3, 20, 6, 0),
            provenance=_prov(),
        )
        assert raw_mem.save_underlying_observations((u1,)).inserted_count == 1

        snap = HistoricalOptionChainSnapshot(
            snapshot_id="mem_chain_1",
            underlying=u1,
            quotes=(q1,),
            observation_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            available_at_utc=_utc(2025, 3, 20, 6, 15),
            source="nse_l1",
        )
        assert raw_mem.save_option_chain_snapshot(snap).inserted_count == 1
        assert raw_mem.get_option_chain_snapshot("mem_chain_1") == snap
        assert (
            raw_mem.get_option_chain_snapshot("mem_chain_1", clock_utc=_utc(2025, 3, 20, 6, 0))
            is None
        )

        assert (
            len(
                raw_mem.query_instrument_versions(
                    HistoricalQueryFilter(underlying_id="NSE:INDEX:NIFTY")
                )
            )
            == 1
        )
        assert (
            len(
                raw_mem.query_option_contracts(
                    HistoricalQueryFilter(
                        underlying_id="NSE:INDEX:NIFTY", expiration_date=date(2025, 3, 27)
                    )
                )
            )
            == 2
        )
        assert (
            len(
                raw_mem.query_option_quotes(
                    HistoricalQueryFilter(
                        min_grade=HistoricalDataGrade.GOLD,
                        sources=("nse_l1",),
                        data_origins=(DataOrigin.OBSERVED,),
                    )
                )
            )
            == 1
        )
        assert (
            len(
                raw_mem.query_price_bars(
                    HistoricalQueryFilter(
                        interval=BarInterval.ONE_DAY,
                        start_utc=_utc(2025, 3, 20, 0, 0),
                        end_utc=_utc(2025, 3, 21, 0, 0),
                        clock_utc=_utc(2025, 3, 21, 0, 0),
                        min_grade=HistoricalDataGrade.SILVER,
                    )
                )
            )
            == 1
        )
        assert (
            len(
                raw_mem.query_underlying_observations(
                    HistoricalQueryFilter(underlying_id="NSE:INDEX:NIFTY")
                )
            )
            == 1
        )

        raw_mem.close()
        with pytest.raises(HistoricalStorageError):
            raw_mem.get_statistics()

        db_tamper = tmp_path / "tamper.db"
        store = SQLiteHistoricalStore(db_tamper)
        store.save_option_quotes((q1,))
        assert store.verify_integrity().is_healthy is True

        with sqlite3.connect(db_tamper) as conn:
            conn.execute(
                "UPDATE option_quotes SET payload_json = ? WHERE 1=1",
                (json.dumps({"tampered": True}),),
            )
            conn.commit()
        integrity = store.verify_integrity()
        assert integrity.is_healthy is False
        assert len(integrity.corrupt_entries) == 1

        with sqlite3.connect(db_tamper) as conn:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at_utc, description) "
                "VALUES (99, ?, 'future')",
                (_utc(2026, 1, 1, 0, 0).isoformat(),),
            )
            conn.commit()
        with pytest.raises(HistoricalIntegrityError):
            SQLiteHistoricalStore(db_tamper)

    def test_sqlite_jsonl_parity_conflicts_and_snapshot_tampering(self, tmp_path: Path) -> None:
        sq = SQLiteHistoricalStore(tmp_path / "parity.db")
        jl = JsonlHistoricalStore(tmp_path / "parity_jsonl")
        c1 = _contract()
        q1 = _quote(obs_ts=_utc(2025, 3, 20, 6, 0))
        q_conflict = _quote(obs_ts=_utc(2025, 3, 20, 6, 0), bid="130.00", ask="131.00")
        b1 = _bar()
        u1 = HistoricalUnderlyingObservation(
            underlying_id="NSE:INDEX:NIFTY",
            price=Decimal("22100.50"),
            currency="INR",
            quote_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            observation_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            available_at_utc=_utc(2025, 3, 20, 6, 0),
            provenance=_prov(),
        )

        for repo in (sq, jl):
            repo.save_instrument_versions((c1.instrument,))
            repo.save_option_contracts((c1,))
            repo.save_option_quotes((q1,))
            repo.save_price_bars((b1,))
            repo.save_underlying_observations((u1,))

            with pytest.raises(HistoricalConflictError):
                repo.save_option_quotes(
                    (q_conflict,), conflict_policy=ConflictPolicy.FAIL_ON_CONFLICT
                )

            res_q = repo.save_option_quotes(
                (q_conflict,), conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP
            )
            assert res_q.conflict_count == 1
            assert res_q.per_item_statuses == (DuplicateResolutionStatus.CONFLICT_DETECTED,)
            assert len(repo.list_conflicts()) == 1

        filt = HistoricalQueryFilter(
            underlying_id="NSE:INDEX:NIFTY",
            expiration_date=date(2025, 3, 27),
            min_grade=HistoricalDataGrade.SILVER,
            clock_utc=_utc(2025, 3, 21, 0, 0),
        )
        assert sq.query_instrument_versions() == jl.query_instrument_versions()
        assert sq.query_option_contracts() == jl.query_option_contracts()
        assert sq.query_option_quotes(filt) == jl.query_option_quotes(filt)
        assert sq.query_price_bars() == jl.query_price_bars()
        assert sq.query_underlying_observations() == jl.query_underlying_observations()

        snap_sq = create_dataset_snapshot(sq, snapshot_id="parity_snap")
        snap_jl = create_dataset_snapshot(jl, snapshot_id="parity_snap")
        assert snap_sq.dataset_content_sha256 == snap_jl.dataset_content_sha256
        assert verify_dataset_snapshot(snap_sq, sq).is_exact_match is True
        assert verify_dataset_snapshot(snap_jl, jl).is_exact_match is True

        altered = HistoricalDatasetSnapshot(
            snapshot_id="parity_snap",
            quality_policy_sha256=snap_sq.quality_policy_sha256,
            record_count=0,
            included_records=(),
            dataset_content_sha256="f" * 64,
            created_at_utc=_utc(2025, 3, 21, 0, 0),
        )
        with pytest.raises(HistoricalConflictError):
            jl.save_dataset_snapshot_record(
                altered.snapshot_id,
                altered.dataset_content_sha256,
                altered.created_at_utc,
                altered.model_dump(mode="json"),
            )

        q2 = _quote(obs_ts=_utc(2025, 3, 20, 7, 0))
        jl.save_option_quotes((q2,))
        ver_sup = verify_dataset_snapshot(snap_jl, jl)
        assert ver_sup.is_exact_match is False
        assert len(ver_sup.added_record_keys) == 1

    def test_bhavcopy_empty_untraded_atomic_row_and_provider_error_paths(
        self, tmp_path: Path
    ) -> None:
        c_ce = _contract()
        c_dup = _contract()

        with pytest.raises(BhavcopyParseError):
            parse_nse_bhavcopy_text("", source_filename="empty.csv", contracts=(c_ce,))
        with pytest.raises(BhavcopyParseError):
            parse_nse_bhavcopy_text(
                "COL1,COL2\n1,2\n", source_filename="unknown.csv", contracts=(c_ce,)
            )
        with pytest.raises(BhavcopyParseError):
            detect_bhavcopy_format(["RANDOM", "HEADERS"])

        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("hello", encoding="utf-8")
        with pytest.raises(HistoricalValidationError):
            parse_nse_bhavcopy_file(bad_ext, contracts=(c_ce,))

        legacy_header = (
            "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,"
            "OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP"
        )
        untraded_row = "OPTIDX,NIFTY,27-MAR-2025,22000,CE,0,0,0,0,120.50,0,0,5000,0,20-MAR-2025"
        corrupt_ohlc_row = (
            "OPTIDX,NIFTY,27-MAR-2025,22000,CE,BAD,10,5,8,120.50,1,1,5000,0,21-MAR-2025"
        )
        bad_lot_udiff = "\n".join(
            [
                "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,TtlTradgVol,NewBrdLotQty",
                "2025-03-20,2025-03-20,FO,NSE,IDO,NIFTY,2025-03-27,22000,CE,180,210,170,205,205,22100,206,80000,1200,99",
            ]
        )

        with localcontext() as dirty:
            dirty.prec = 3
            dirty.traps[Inexact] = True
            res = parse_nse_bhavcopy_text(
                "\n".join([legacy_header, untraded_row, corrupt_ohlc_row]),
                source_filename="legacy_mixed.csv",
                contracts=(c_ce,),
                expected_format=BhavcopyFormat.NSE_FO_LEGACY_CSV,
            )
        assert len(res.option_quotes) == 1
        assert len(res.price_bars) == 0
        assert len(res.rejected_rows) == 1

        res_lot = parse_nse_bhavcopy_text(
            bad_lot_udiff, source_filename="bad_lot.csv", contracts=(c_ce,)
        )
        assert len(res_lot.option_quotes) == 0
        assert len(res_lot.rejected_rows) == 1

        res_ambig = parse_nse_bhavcopy_text(
            "\n".join([legacy_header, untraded_row]),
            source_filename="ambig.csv",
            contracts=(c_ce, c_dup),
        )
        assert len(res_ambig.rejected_rows) == 1

        b1 = _bar()
        prov = MockHistoricalDataProvider(
            instruments=(c_ce.instrument,),
            contracts=(c_ce,),
            price_bars=(b1,),
        )
        assert len(prov.fetch_instruments(HistoricalProviderRequest()).records) == 1
        assert (
            len(
                prov.fetch_option_contracts(
                    HistoricalProviderRequest(expiration_date=date(2025, 3, 27))
                ).records
            )
            == 1
        )
        assert (
            len(
                prov.fetch_price_bars(
                    HistoricalProviderRequest(bar_interval=BarInterval.ONE_DAY)
                ).records
            )
            == 1
        )
        with pytest.raises(HistoricalProviderError):
            prov.fetch_price_bars(HistoricalProviderRequest(cursor="not_int"))
        with pytest.raises(HistoricalProviderError):
            prov.fetch_price_bars(HistoricalProviderRequest(cursor="99"))

        bad_raw: dict[str, object] = {
            "canonical_instrument_id": c_ce.canonical_contract_id,
            "currency": "INR",
            "bid": "150",
            "ask": "100",
            "quote_timestamp_utc": _utc(2025, 3, 20, 6, 0),
            "observation_timestamp_utc": _utc(2025, 3, 20, 6, 0),
            "available_at_utc": _utc(2025, 3, 20, 6, 0),
            "provenance": {"source": "mock", "data_origin": "OBSERVED"},
        }
        mem_store = SQLiteHistoricalStore(":memory:")
        strict_coord = HistoricalIngestionCoordinator(
            mem_store,
            policy=IngestionPolicyConfig(persist_partial_valid_rows=False),
        )
        with pytest.raises(HistoricalIngestionError):
            strict_coord.ingest_from_provider(
                MockHistoricalDataProvider(option_quotes=(bad_raw,)),
                IngestionRequest(
                    ingestion_id="strict_fail",
                    provider_request=HistoricalProviderRequest(),
                ),
            )
        with pytest.raises(HistoricalIngestionError):
            strict_coord.ingest_from_provider(prov, IngestionRequest(ingestion_id="missing_req"))
        with pytest.raises(BhavcopyParseError):
            strict_coord.ingest_nse_bhavcopy_file(
                tmp_path / "does_not_exist.csv",
                ingestion_id="missing_file",
                contracts=(c_ce,),
            )

        mem_store.close()
        with pytest.raises(HistoricalStorageError):
            HistoricalIngestionCoordinator(mem_store).ingest_from_provider(
                MockHistoricalDataProvider(option_quotes=(_quote(),)),
                IngestionRequest(
                    ingestion_id="closed_fail",
                    provider_request=HistoricalProviderRequest(),
                ),
            )

    def test_audit2_jsonl_filters_intrabatch_conflicts_and_snapshot_drift(
        self, tmp_path: Path
    ) -> None:
        jl = JsonlHistoricalStore(tmp_path / "audit2_jsonl")
        sq = SQLiteHistoricalStore(tmp_path / "audit2.db")
        c1 = _contract()
        q1 = _quote(obs_ts=_utc(2025, 3, 20, 6, 0), avail_ts=_utc(2025, 3, 20, 6, 0))
        q_conflict = _quote(obs_ts=_utc(2025, 3, 20, 6, 0), bid="140.00", ask="141.00")
        b1 = _bar(obs_ts=_utc(2025, 3, 20, 10, 0), avail_ts=_utc(2025, 3, 20, 10, 15))
        u1 = HistoricalUnderlyingObservation(
            underlying_id="NSE:INDEX:NIFTY",
            price=Decimal("22100"),
            currency="INR",
            quote_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            observation_timestamp_utc=_utc(2025, 3, 20, 6, 0),
            available_at_utc=_utc(2025, 3, 20, 6, 0),
            provenance=_prov(),
        )

        # Intra-batch duplicate + conflict in both SQLite and JSONL
        for repo in (jl, sq):
            repo.save_instrument_versions((c1.instrument,))
            repo.save_option_contracts((c1,))
            batch_res = repo.save_option_quotes(
                (q1, q1, q_conflict),
                conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP,
            )
            assert batch_res.inserted_count == 1
            assert batch_res.exact_duplicate_count == 1
            assert batch_res.conflict_count == 1
            assert batch_res.per_item_statuses == (
                DuplicateResolutionStatus.INSERTED,
                DuplicateResolutionStatus.EXACT_DUPLICATE_SKIPPED,
                DuplicateResolutionStatus.CONFLICT_DETECTED,
            )
            assert repo.save_price_bars((b1,)).inserted_count == 1
            assert repo.save_underlying_observations((u1,)).inserted_count == 1

        # Rich JSONL filter matrix (IDs, sources, grades, time windows)
        assert (
            len(
                jl.query_instrument_versions(
                    HistoricalQueryFilter(
                        canonical_instrument_id=c1.canonical_contract_id,
                        sources=("nse_master",),
                    )
                )
            )
            == 1
        )
        assert (
            len(
                jl.query_option_contracts(
                    HistoricalQueryFilter(
                        canonical_instrument_id=c1.canonical_contract_id,
                        expiration_date=date(2025, 3, 27),
                        sources=("nse_master",),
                    )
                )
            )
            == 1
        )
        assert (
            len(
                jl.query_option_quotes(
                    HistoricalQueryFilter(
                        canonical_instrument_id=c1.canonical_contract_id,
                        start_utc=_utc(2025, 3, 20, 5, 0),
                        end_utc=_utc(2025, 3, 20, 7, 0),
                        sources=("nse_l1",),
                        data_origins=(DataOrigin.OBSERVED,),
                        grades=(HistoricalDataGrade.GOLD,),
                    )
                )
            )
            == 1
        )
        assert (
            len(
                jl.query_price_bars(
                    HistoricalQueryFilter(
                        canonical_instrument_id="NSE:INDEX:NIFTY",
                        interval=BarInterval.ONE_DAY,
                        start_utc=_utc(2025, 3, 20, 0, 0),
                        end_utc=_utc(2025, 3, 21, 0, 0),
                        clock_utc=_utc(2025, 3, 20, 10, 15),
                        sources=("nse_eod",),
                        data_origins=(DataOrigin.OBSERVED,),
                        grades=(HistoricalDataGrade.GOLD, HistoricalDataGrade.SILVER),
                    )
                )
            )
            == 1
        )
        assert (
            len(
                jl.query_underlying_observations(
                    HistoricalQueryFilter(
                        underlying_id="NSE:INDEX:NIFTY",
                        start_utc=_utc(2025, 3, 20, 5, 0),
                        end_utc=_utc(2025, 3, 20, 7, 0),
                        clock_utc=_utc(2025, 3, 20, 6, 0),
                        sources=("nse_l1",),
                        data_origins=(DataOrigin.OBSERVED,),
                    )
                )
            )
            == 1
        )
        assert jl.get_statistics().option_quote_count == 1
        assert jl.get_dataset_snapshot_payload("nonexistent") is None

        # Multi-CSV ZIP rejected safely; snapshot deletion & modification detection
        multi_zip = tmp_path / "multi.zip"
        with zipfile.ZipFile(multi_zip, mode="w") as zf:
            zf.writestr("a.csv", "A\n1\n")
            zf.writestr("b.csv", "B\n2\n")
        with pytest.raises(BhavcopyParseError):
            parse_nse_bhavcopy_file(multi_zip, contracts=(c1,))

        snap = create_dataset_snapshot(sq, snapshot_id="sq_audit2")
        sq.save_dataset_snapshot_record(
            snap.snapshot_id,
            snap.dataset_content_sha256,
            snap.created_at_utc,
            snap.model_dump(mode="json"),
        )
        with pytest.raises(HistoricalConflictError):
            sq.save_dataset_snapshot_record(
                snap.snapshot_id,
                "e" * 64,
                snap.created_at_utc,
                snap.model_dump(mode="json"),
            )

        with sqlite3.connect(tmp_path / "audit2.db") as conn:
            conn.execute(
                "UPDATE option_quotes SET content_sha256 = ? WHERE 1=1",
                ("a" * 64,),
            )
            conn.commit()
        mod_ver = verify_dataset_snapshot(snap, sq)
        assert mod_ver.is_exact_match is False
        assert len(mod_ver.modified_record_keys) == 1

        with sqlite3.connect(tmp_path / "audit2.db") as conn:
            conn.execute("DELETE FROM option_quotes")
            conn.commit()
        del_ver = verify_dataset_snapshot(snap, sq)
        assert del_ver.is_exact_match is False
        assert len(del_ver.missing_record_keys) == 1

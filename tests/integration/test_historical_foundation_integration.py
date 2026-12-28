"""End-to-end Phase 13.2 integration tests bridging market_data, backtesting, and strategy."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.execution.enums import LiquiditySourceKind, OrderSide
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.liquidity import evaluate_quote_liquidity
from backtesting.execution.models import ExecutionPolicyConfig
from market_data.foundation import (
    FormatSupportStatus,
    FoundationDatasetKind,
    FoundationIngestionPipeline,
    HistoricalFoundationRepository,
    ReferenceRateBenchmark,
    SourceFormatKind,
    SourceManifest,
)
from market_data.historical.calendars import build_nse_default_session_calendar
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.serialization import canonical_json_dumps
from strategy.validation import assess_empirical_data_availability

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UPSTOX_SAMPLE = _REPO_ROOT / "tests" / "fixtures" / "market_data" / "upstox_nse_bod_sample.json"


def _utc(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def test_end_to_end_foundation_to_causal_backtest_and_strategy_validation(
    tmp_path: Path,
) -> None:
    """Ingest real BOD sample + Bhavcopy/EOD/VIX/Rates/Fees -> CausalDataView -> Phases 10 & 12."""
    repo = HistoricalFoundationRepository(tmp_path / "store")
    cal = build_nse_default_session_calendar(is_authoritative_exchange_calendar=True)
    pipe = FoundationIngestionPipeline(repo, calendar=cal)

    # 1. Ingest verified real Upstox BOD JSON fixture (contracts for NIFTY 24000 CE/PE Mar 2026)
    bod_bytes = _UPSTOX_SAMPLE.read_bytes()
    bod_man = SourceManifest(
        manifest_id="man_upstox_sample",
        dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
        source_format=SourceFormatKind.UPSTOX_BOD_JSON,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="upstox_nse_bod_sample.json",
        dataset_version="2026.03.10-v1",
        raw_relative_path="upstox_nse_bod_sample.json",
        raw_sha256=hashlib.sha256(bod_bytes).hexdigest(),
        byte_size=len(bod_bytes),
        retrieved_at_utc=_utc(2026, 3, 10, 3, 30),
        available_at_utc=_utc(2026, 3, 10, 3, 30),
        data_origin=DataOrigin.OBSERVED,
        is_synthetic_test_fixture=False,
        circular_or_doc_reference=(
            "Repository tests/fixtures/market_data/upstox_nse_bod_sample.json"
        ),
    )
    _, bod_out = pipe.ingest_upstox_bod_instruments(
        _UPSTOX_SAMPLE,
        manifest=bod_man,
        effective_from_utc=_utc(2026, 1, 1, 3, 45),
        reference_date=date(2026, 3, 10),
    )

    # 2. Ingest UDiFF Bhavcopy referencing real BOD option contract (24000 CE 2026-03-26)
    udiff_csv = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,"
        "OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "TtlTradgVol,NewBrdLotQty\n"
        "2026-03-10,2026-03-10,FO,NSE,IDO,NIFTY,2026-03-26,24000,CE,"
        "320.00,360.50,305.00,340.25,341.00,24150.00,342.00,120000,45000,75\n"
    )
    bhav_file = tmp_path / "fo_udiff_20260310.csv"
    bhav_file.write_text(udiff_csv, encoding="utf-8")
    bhav_bytes = bhav_file.read_bytes()
    bhav_man = SourceManifest(
        manifest_id="man_bhav_20260310",
        dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
        source_format=SourceFormatKind.NSE_FO_UDIFF_CSV,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="synthetic_udiff_harness",
        dataset_version="2026.03.10-v1",
        raw_relative_path="fo_udiff_20260310.csv",
        raw_sha256=hashlib.sha256(bhav_bytes).hexdigest(),
        byte_size=len(bhav_bytes),
        retrieved_at_utc=_utc(2026, 3, 10, 14, 0),
        available_at_utc=_utc(2026, 3, 10, 13, 0),
        data_origin=DataOrigin.SYNTHETIC,
        is_synthetic_test_fixture=True,
        circular_or_doc_reference="Synthetic unit harness conforming to UDiFF header layout",
    )
    bhav_out = pipe.ingest_bhavcopy_file(
        bhav_file,
        manifest=bhav_man,
        contracts=bod_out.option_contracts,
        clock_utc=_utc(2026, 3, 10, 14, 0),
    )
    assert len(bhav_out.assembled_chains) == 1
    chain_snap = bhav_out.assembled_chains[0].snapshot
    assert chain_snap.quotes[0].bid is None
    assert chain_snap.quotes[0].provenance.data_origin == DataOrigin.SYNTHETIC
    assert repo.query_option_quotes()[0].provenance.data_origin == DataOrigin.SYNTHETIC

    # 3. Verify Phase 10 execution liquidity refuses OBSERVED_L1_SIZE for EOD settlement quote
    liq = evaluate_quote_liquidity(
        quote=chain_snap.quotes[0],
        quote_grade=HistoricalDataGrade.SILVER,
        side=OrderSide.BUY,
        requested_quantity=Decimal("75"),
        policy=ExecutionPolicyConfig(),
    )
    assert liq.source_kind == LiquiditySourceKind.UNAVAILABLE

    # 4. Ingest Equity EOD, India VIX, Risk-Free Rates & Circular Fee Schedule
    eq_rows = [
        {
            "canonical_instrument_id": "NSE:NSE_INDEX:NIFTY_50:V1",
            "underlying_symbol": "NIFTY",
            "observation_timestamp_utc": _utc(2026, 3, 10, 10, 0),
            "available_at_utc": _utc(2026, 3, 10, 13, 0),
            "open": "24000",
            "high": "24200",
            "low": "23950",
            "close": "24150",
            "volume": "0",
            "is_non_tradable_index": True,
        }
    ]
    pipe.ingest_canonical_equity_eod(
        eq_rows,
        manifest=SourceManifest(
            manifest_id="man_eq_20260310",
            dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            source_identifier="synthetic_eq",
            dataset_version="2026.03.10-v1",
            raw_relative_path="eq.json",
            raw_sha256=hashlib.sha256(canonical_json_dumps(eq_rows).encode("utf-8")).hexdigest(),
            byte_size=len(canonical_json_dumps(eq_rows).encode("utf-8")),
            retrieved_at_utc=_utc(2026, 3, 10, 14, 0),
            available_at_utc=_utc(2026, 3, 10, 13, 0),
            data_origin=DataOrigin.SYNTHETIC,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="Synthetic canonical equity test fixture",
        ),
    )

    vix_rows = [
        {
            "observation_timestamp_utc": _utc(2026, 3, 10, 10, 0),
            "available_at_utc": _utc(2026, 3, 10, 13, 0),
            "open": "14.0",
            "high": "14.8",
            "low": "13.9",
            "close": "14.5",
        }
    ]
    pipe.ingest_india_vix(
        vix_rows,
        manifest=SourceManifest(
            manifest_id="man_vix_20260310",
            dataset_kind=FoundationDatasetKind.INDIA_VIX,
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            source_identifier="synthetic_vix",
            dataset_version="2026.03.10-v1",
            raw_relative_path="vix.json",
            raw_sha256=hashlib.sha256(canonical_json_dumps(vix_rows).encode("utf-8")).hexdigest(),
            byte_size=len(canonical_json_dumps(vix_rows).encode("utf-8")),
            retrieved_at_utc=_utc(2026, 3, 10, 14, 0),
            available_at_utc=_utc(2026, 3, 10, 13, 0),
            data_origin=DataOrigin.SYNTHETIC,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="Synthetic India VIX test fixture",
        ),
    )

    rf_rows = [
        {
            "rate_id": "rf_91d_20260310",
            "benchmark": "RBI_91D_TBILL",
            "tenor_days": 91,
            "rate_annualized": "0.064",
            "observation_date": "2026-03-10",
            "available_at_utc": _utc(2026, 3, 10, 12, 30),
        }
    ]
    pipe.ingest_risk_free_rates(
        rf_rows,
        manifest=SourceManifest(
            manifest_id="man_rf_20260310",
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            source_identifier="synthetic_rf",
            dataset_version="2026.03.10-v1",
            raw_relative_path="rf.json",
            raw_sha256=hashlib.sha256(canonical_json_dumps(rf_rows).encode("utf-8")).hexdigest(),
            byte_size=len(canonical_json_dumps(rf_rows).encode("utf-8")),
            retrieved_at_utc=_utc(2026, 3, 10, 13, 30),
            available_at_utc=_utc(2026, 3, 10, 12, 30),
            data_origin=DataOrigin.SYNTHETIC,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="Synthetic risk-free test fixture",
        ),
    )

    circ_bundle = {
        "fee_schedules": [
            {
                "schedule_id": "fee_test_2026",
                "effective_from_date": "2024-10-01",
                "authoritative_source_references": ["Synthetic fee schedule fixture"],
                "brokerage_value": "20",
                "stt_sell_rate_on_premium": "0.001",
                "exchange_txn_rate_on_premium": "0.0003503",
                "gst_rate": "0.18",
            }
        ]
    }
    pipe.ingest_circular_reference_bundle(
        circ_bundle,
        manifest=SourceManifest(
            manifest_id="man_circ_20260310",
            dataset_kind=FoundationDatasetKind.TRANSACTION_FEE_SCHEDULE,
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            source_identifier="synthetic_circ",
            dataset_version="2026.03.10-v1",
            raw_relative_path="circ.json",
            raw_sha256=hashlib.sha256(
                canonical_json_dumps(circ_bundle).encode("utf-8")
            ).hexdigest(),
            byte_size=len(canonical_json_dumps(circ_bundle).encode("utf-8")),
            retrieved_at_utc=_utc(2026, 3, 10, 13, 30),
            available_at_utc=_utc(2026, 3, 10, 12, 30),
            data_origin=DataOrigin.SYNTHETIC,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="Synthetic fee schedule fixture",
        ),
    )

    # 5. Query Phase 10 CausalDataView & bridge Phase 10.5 fee registry & verify Phase 12 gate
    integrity = repo.verify_integrity()
    assert integrity.is_healthy is True

    cdv = CausalDataView(repo, SimulationClock(start_utc=_utc(2026, 3, 10, 14, 0)))
    assert len(cdv.get_price_bars()) >= 2

    fee_rec = repo.foundation_store.get_fee_schedule_as_of(
        exchange="NSE", segment="NFO", trade_date=date(2026, 3, 10)
    )
    fee_reg = VersionedFeeScheduleRegistry(
        schedules=(VersionedFeeSchedule.model_validate(fee_rec.to_backtest_schedule_dict()),)
    )
    assert len(fee_reg.schedules) == 1

    rf = repo.foundation_store.get_risk_free_rate_as_of(
        benchmark=ReferenceRateBenchmark.RBI_91D_TBILL,
        tenor_days=91,
        as_of_utc=_utc(2026, 3, 10, 14, 0),
    )
    assert rf is not None and rf.rate_annualized == Decimal("0.064")

    # CRITICAL INVARIANT: Synthetic fixtures MUST NEVER pass empirical validation readiness!
    avail = assess_empirical_data_availability(
        as_of_utc=_utc(2026, 3, 10, 14, 0),
        historical_repository=repo,
        fee_schedule_count=len(fee_reg.schedules),
        margin_schedule_count=1,
        data_origins=(DataOrigin.SYNTHETIC,),
    )
    assert avail.is_empirical_ready is False
    assert avail.observed_underlying_bar_count == 0
    assert avail.observed_option_chain_count == 0

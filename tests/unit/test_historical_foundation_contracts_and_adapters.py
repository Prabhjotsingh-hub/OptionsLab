"""Unit, adapter, sample-fixture, and AST boundary tests for Phase 13.2 foundation."""

from __future__ import annotations

import ast
import hashlib
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

import market_data.foundation as md_fnd
from backtesting.execution.fees import VersionedFeeSchedule
from core.enums import BarInterval, ExerciseStyle, OptionType, SettlementType
from market_data.foundation import (
    CanonicalOptionIdentifier,
    CorporateActionEvent,
    DerivativesBhavcopyRecord,
    EquityIndexEodRecord,
    ExpiryScheduleRecord,
    FormatSupportStatus,
    FoundationDatasetKind,
    FoundationValidationError,
    IncompleteManifestError,
    IndiaVixObservation,
    LotSizeHistoryRecord,
    ReferenceRateBenchmark,
    RiskFreeRateObservation,
    SourceFormatKind,
    SourceManifest,
    UnverifiedSourceFormatError,
    VersionedTransactionFeeRecord,
    list_source_format_support,
    parse_canonical_circular_reference_bundle,
    parse_canonical_equity_eod_bundle,
    parse_canonical_india_vix_bundle,
    parse_canonical_risk_free_rate_bundle,
    parse_legacy_fo_bhavcopy_adapter,
    parse_raw_india_vix_csv,
    parse_raw_nse_circular_csv,
    parse_raw_nse_equity_eod_csv,
    parse_raw_rbi_fbil_rates_csv,
    parse_udiff_fo_bhavcopy_adapter,
    parse_upstox_bod_instruments_adapter,
)
from market_data.historical.calendars import ExpiryScheduleRule
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    BhavcopyFormat,
    CorporateActionType,
    DataOrigin,
    ExpiryCadence,
)
from market_data.historical.instruments import (
    CorporateActionRecord,
    HistoricalInstrumentVersion,
)
from market_data.historical.quotes import HistoricalDataProvenance
from market_data.instruments import InstrumentKind, InstrumentStatus

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UPSTOX_SAMPLE = _REPO_ROOT / "tests" / "fixtures" / "market_data" / "upstox_nse_bod_sample.json"


def _utc(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _prov(origin: DataOrigin = DataOrigin.SYNTHETIC) -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source="unit_test_fixture",
        data_origin=origin,
        dataset_id="2025.03.28-v1",
        raw_checksum_sha256="a" * 64,
        is_adjusted=False,
    )


def _manifest(
    *,
    kind: FoundationDatasetKind,
    fmt: SourceFormatKind = SourceFormatKind.CANONICAL_JSON_BUNDLE,
    support: FormatSupportStatus = FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
    origin: DataOrigin = DataOrigin.SYNTHETIC,
    synth: bool = True,
    raw_sha: str | None = None,
    byte_size: int = 256,
    rel_path: str = "sample.json",
) -> SourceManifest:
    return SourceManifest(
        manifest_id=f"man_{kind.value.lower()}",
        dataset_kind=kind,
        source_format=fmt,
        support_status=support,
        source_identifier="unit_test_source",
        dataset_version="2025.03.28-v1",
        raw_relative_path=rel_path,
        raw_sha256=raw_sha or ("b" * 64),
        byte_size=byte_size,
        retrieved_at_utc=_utc(2025, 3, 28, 13, 30),
        available_at_utc=_utc(2025, 3, 28, 13, 0),
        data_origin=origin,
        is_synthetic_test_fixture=synth,
        circular_or_doc_reference="Unit test synthetic specification",
    )


def test_real_upstox_bod_sample_adapter_normalization() -> None:
    """Inspect real upstox_nse_bod_sample.json and project canonical masters & specs."""
    assert _UPSTOX_SAMPLE.exists()
    out = parse_upstox_bod_instruments_adapter(
        _UPSTOX_SAMPLE,
        dataset_version="2026.02.01-v1",
        effective_from_utc=_utc(2026, 2, 1, 3, 45),
        available_at_utc=_utc(2026, 2, 1, 3, 0),
        reference_date=date(2026, 2, 1),
    )
    assert out.total_raw_rows == 8
    assert out.skipped_unsupported_count == 0
    assert len(out.option_contracts) == 4
    assert len(out.contract_specs) == 4
    strikes = sorted(c.strike_price for c in out.option_contracts)
    assert strikes == [
        Decimal("1300"),
        Decimal("24000"),
        Decimal("24000"),
        Decimal("24500.5"),
    ]
    rel_contract = next(c for c in out.option_contracts if c.strike_price == Decimal("1300"))
    assert rel_contract.settlement_type == SettlementType.PHYSICAL
    assert rel_contract.lot_size == Decimal("500")
    nifty_weekly = next(c for c in out.option_contracts if c.strike_price == Decimal("24500.5"))
    assert nifty_weekly.settlement_type == SettlementType.CASH
    assert nifty_weekly.expiry_cadence == ExpiryCadence.WEEKLY


def test_canonical_contracts_and_backtest_fee_bridge() -> None:
    """Verify all Phase 13.2 canonical models and VersionedFeeSchedule bridge."""
    prov = _prov()
    eq = EquityIndexEodRecord(
        canonical_instrument_id="NSE:INDEX:NIFTY",
        underlying_symbol="NIFTY",
        observation_timestamp_utc=_utc(2025, 3, 28, 10, 0),
        available_at_utc=_utc(2025, 3, 28, 13, 0),
        open=Decimal("23500"),
        high=Decimal("23650"),
        low=Decimal("23420"),
        close=Decimal("23600"),
        volume=Decimal("0"),
        is_non_tradable_index=True,
        provenance=prov,
        dataset_version="2025.03.28-v1",
    )
    bar = eq.to_historical_price_bar()
    assert bar.interval == BarInterval.ONE_DAY
    assert bar.close == Decimal("23600")

    vix = IndiaVixObservation(
        observation_timestamp_utc=_utc(2025, 3, 28, 10, 0),
        available_at_utc=_utc(2025, 3, 28, 13, 0),
        open=Decimal("13.20"),
        high=Decimal("14.10"),
        low=Decimal("12.95"),
        close=Decimal("13.75"),
        provenance=prov,
        dataset_version="2025.03.28-v1",
    )
    assert vix.to_historical_price_bar().volume == Decimal("0")
    assert vix.to_underlying_observation().price == Decimal("13.75")

    rf = RiskFreeRateObservation(
        rate_id="rf_91d_20250328",
        benchmark=ReferenceRateBenchmark.RBI_91D_TBILL,
        tenor_days=91,
        rate_annualized=Decimal("0.0645"),
        observation_date=date(2025, 3, 28),
        available_at_utc=_utc(2025, 3, 28, 12, 30),
        provenance=prov,
        dataset_version="2025.03.28-v1",
    )
    assert rf.rate_annualized == Decimal("0.0645")

    ident = CanonicalOptionIdentifier(
        canonical_contract_id="NSE:NFO:NIFTY:OPT:20250424:CE:24000:V1",
        underlying_id="NSE:INDEX:NIFTY",
        underlying_symbol="NIFTY",
        option_type=OptionType.CALL,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        strike_price=Decimal("24000"),
        expiration_date=date(2025, 4, 24),
        multiplier=Decimal("75"),
        dataset_version="2025.03.28-v1",
    )
    assert ident.exchange == "NSE"

    lot = LotSizeHistoryRecord(
        lot_record_id="lot_nifty_2024_11",
        underlying_symbol="NIFTY",
        lot_size=Decimal("75"),
        freeze_quantity=Decimal("1800"),
        effective_from_date=date(2024, 11, 29),
        circular_reference="NSE/FAOP/revision",
        available_at_utc=_utc(2024, 10, 25, 12, 0),
        provenance=prov,
        dataset_version="2025.03.28-v1",
    )
    assert lot.lot_size == Decimal("75")

    exp_rec = ExpiryScheduleRecord(
        schedule_record_id="exp_nifty_tue",
        underlying_symbol="NIFTY",
        rule=ExpiryScheduleRule(
            rule_id="rule_nifty_tue",
            expiry_cadence=ExpiryCadence.WEEKLY,
            target_weekday=1,
            effective_from_date=date(2025, 9, 1),
            description="NSE NIFTY Tuesday weekly expiry schedule",
        ),
        circular_reference="NSE/FAOP/68685",
        known_as_of_utc=_utc(2025, 6, 20, 12, 0),
        provenance=prov,
        dataset_version="2025.03.28-v1",
    )
    assert exp_rec.rule.target_weekday == 1

    ca = CorporateActionEvent(
        action=CorporateActionRecord(
            corporate_action_id="ca_split_1",
            underlying_id="NSE:EQ:TEST",
            action_type=CorporateActionType.SPLIT,
            ex_date=date(2025, 3, 28),
            announcement_available_at_utc=_utc(2025, 3, 1, 10, 0),
            effective_from_utc=_utc(2025, 3, 28, 3, 45),
            price_adjustment_factor=Decimal("0.5"),
            source="unit_test",
        ),
        provenance=prov,
        dataset_version="2025.03.28-v1",
    )
    assert ca.action.price_adjustment_factor == Decimal("0.5")

    fee_rec = VersionedTransactionFeeRecord(
        schedule_id="fee_nfo_2025",
        effective_from_date=date(2024, 10, 1),
        authoritative_source_references=("Finance Act 2024 STT update (synthetic test)",),
        brokerage_value=Decimal("20"),
        stt_sell_rate_on_premium=Decimal("0.001"),
        exchange_txn_rate_on_premium=Decimal("0.0003503"),
        gst_rate=Decimal("0.18"),
        dataset_version="2025.03.28-v1",
    )
    bt_fee = VersionedFeeSchedule.model_validate(fee_rec.to_backtest_schedule_dict())
    assert bt_fee.stt_sell_rate_on_premium == Decimal("0.001")
    assert fee_rec.covers_date(date(2025, 3, 28)) is True

    # Malformed float rejected
    with pytest.raises((FoundationValidationError, ValidationError)):
        IndiaVixObservation(
            observation_timestamp_utc=_utc(2025, 3, 28, 10, 0),
            available_at_utc=_utc(2025, 3, 28, 13, 0),
            open=13.2,  # type: ignore[arg-type]
            high=Decimal("14"),
            low=Decimal("12"),
            close=Decimal("13"),
            provenance=prov,
            dataset_version="2025.03.28-v1",
        )


def test_bhavcopy_adapters_and_blocked_unverified_csvs() -> None:
    """Verify Legacy & UDiFF adapters + fail-closed blockers on unverified formats."""
    support_map = {s.source_format: s for s in list_source_format_support()}
    assert (
        support_map[SourceFormatKind.NSE_FO_LEGACY_CSV].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        support_map[SourceFormatKind.NSE_FO_UDIFF_CSV].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        support_map[SourceFormatKind.UPSTOX_BOD_JSON].support_status
        == FormatSupportStatus.VERIFIED_SUPPORTED
    )
    assert (
        support_map[SourceFormatKind.NSE_CM_EOD_UNVERIFIED].support_status
        == FormatSupportStatus.BLOCKED_MISSING_OFFICIAL_SAMPLE
    )

    for blocked_fn in (
        parse_raw_nse_equity_eod_csv,
        parse_raw_india_vix_csv,
        parse_raw_rbi_fbil_rates_csv,
        parse_raw_nse_circular_csv,
    ):
        with pytest.raises(UnverifiedSourceFormatError):
            blocked_fn("dummy.csv")

    iv = HistoricalInstrumentVersion(
        canonical_instrument_id="NSE:NFO:NIFTY:OPT:20240725:CE:24500:V1",
        underlying_id="NSE:INDEX:NIFTY",
        exchange="NSE",
        segment="NFO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol="NIFTY24JUL24500CE",
        currency="INR",
        status=InstrumentStatus.ACTIVE,
        effective_from_utc=_utc(2024, 6, 1, 3, 45),
        effective_to_utc=_utc(2024, 8, 1, 3, 45),
        multiplier=Decimal("25"),
        tick_size=Decimal("0.05"),
        source_provider="nse_bhavcopy",
        metadata={"underlying_symbol": "NIFTY"},
    )
    con = HistoricalOptionContract(
        instrument=iv,
        underlying_instrument_id="NSE:INDEX:NIFTY",
        option_type=OptionType.CALL,
        strike_price=Decimal("24500"),
        expiration_date=date(2024, 7, 25),
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        lot_size=Decimal("25"),
        contract_multiplier=Decimal("25"),
        currency="INR",
    )

    legacy_csv = (
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
        "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP\n"
        "OPTIDX,NIFTY,25-Jul-2024,24500,CE,150,180,120,160,162,1000,100,50000,200,15-Jul-2024\n"
    )
    leg_out = parse_legacy_fo_bhavcopy_adapter(
        legacy_csv,
        contracts=(con,),
        dataset_version="2024.07.15-v1",
        is_raw_text=True,
        data_origin=DataOrigin.SYNTHETIC,
    )
    assert leg_out.bhavcopy_format == BhavcopyFormat.NSE_FO_LEGACY_CSV
    assert len(leg_out.records) == 1
    q_leg = leg_out.records[0].to_historical_option_quote()
    assert q_leg.bid is None and q_leg.ask is None
    assert leg_out.records[0].available_at_utc >= _utc(2024, 7, 15, 13, 0)

    udiff_csv = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,"
        "OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,"
        "TtlTradgVol,NewBrdLotQty\n"
        "2024-07-15,2024-07-15,FO,NSE,IDO,NIFTY,2024-07-25,24500,CE,"
        "150,180,120,160,161,24580,162,50000,1000,25\n"
    )
    ud_out = parse_udiff_fo_bhavcopy_adapter(
        udiff_csv,
        contracts=(con,),
        dataset_version="2024.07.15-v1",
        is_raw_text=True,
        data_origin=DataOrigin.SYNTHETIC,
    )
    assert ud_out.bhavcopy_format == BhavcopyFormat.NSE_FO_UDIFF_CSV
    assert len(ud_out.underlying_observations) == 1
    assert ud_out.underlying_observations[0].price == Decimal("24580")
    assert len(ud_out.observed_lot_sizes) == 1
    assert ud_out.observed_lot_sizes[0].lot_size == Decimal("25")

    # Canonical JSON adapters & synthetic provenance gate
    eq_man = _manifest(kind=FoundationDatasetKind.EQUITY_INDEX_EOD)
    eq_rows = parse_canonical_equity_eod_bundle(
        [
            {
                "canonical_instrument_id": "NSE:INDEX:NIFTY",
                "underlying_symbol": "NIFTY",
                "observation_timestamp_utc": _utc(2025, 3, 28, 10, 0),
                "available_at_utc": _utc(2025, 3, 28, 13, 0),
                "open": "23500",
                "high": "23600",
                "low": "23400",
                "close": "23550",
                "volume": "0",
            }
        ],
        manifest=eq_man,
    )
    assert len(eq_rows) == 1
    vix_rows = parse_canonical_india_vix_bundle(
        [
            {
                "observation_timestamp_utc": _utc(2025, 3, 28, 10, 0),
                "available_at_utc": _utc(2025, 3, 28, 13, 0),
                "open": "13.0",
                "high": "14.0",
                "low": "12.8",
                "close": "13.5",
            }
        ],
        manifest=_manifest(kind=FoundationDatasetKind.INDIA_VIX),
    )
    assert len(vix_rows) == 1
    rf_rows = parse_canonical_risk_free_rate_bundle(
        [
            {
                "rate_id": "rf_1",
                "benchmark": "RBI_91D_TBILL",
                "tenor_days": 91,
                "rate_annualized": "0.065",
                "observation_date": "2025-03-28",
                "available_at_utc": _utc(2025, 3, 28, 12, 30),
            }
        ],
        manifest=_manifest(kind=FoundationDatasetKind.RISK_FREE_RATE),
    )
    assert len(rf_rows) == 1
    circ = parse_canonical_circular_reference_bundle(
        {
            "lot_sizes": [
                {
                    "lot_record_id": "lot_1",
                    "underlying_symbol": "NIFTY",
                    "lot_size": "75",
                    "effective_from_date": "2024-11-29",
                    "circular_reference": "test_ref",
                    "available_at_utc": _utc(2024, 11, 1, 10, 0),
                }
            ]
        },
        manifest=_manifest(kind=FoundationDatasetKind.LOT_SIZE_HISTORY),
    )
    assert len(circ.lot_sizes) == 1

    # Complete guard check on manifest & Bhavcopy origin
    with pytest.raises((FoundationValidationError, IncompleteManifestError, ValidationError)):
        SourceManifest(
            manifest_id="man_bad",
            dataset_kind=FoundationDatasetKind.INDIA_VIX,
            source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
            support_status=FormatSupportStatus.CANONICAL_MANIFEST_ONLY,
            source_identifier="fake",
            dataset_version="2025.03.28-v1",
            raw_relative_path="vix.json",
            raw_sha256=hashlib.sha256(b"x").hexdigest(),
            byte_size=1,
            retrieved_at_utc=_utc(2025, 3, 28, 13, 0),
            available_at_utc=_utc(2025, 3, 28, 12, 0),
            data_origin=DataOrigin.OBSERVED,
            is_synthetic_test_fixture=True,
            circular_or_doc_reference="synthetic",
        )
    with pytest.raises((FoundationValidationError, ValidationError)):
        DerivativesBhavcopyRecord(
            canonical_contract_id="c1",
            underlying_symbol="NIFTY",
            bhavcopy_format=BhavcopyFormat.NSE_FO_UDIFF_CSV,
            trade_date=date(2025, 3, 28),
            expiration_date=date(2025, 4, 24),
            option_type=OptionType.CALL,
            strike_price=Decimal("24000"),
            lot_size=Decimal("75"),
            settlement_price=Decimal("100"),
            observation_timestamp_utc=_utc(2025, 3, 28, 10, 0),
            available_at_utc=_utc(2025, 3, 28, 13, 0),
            provenance=_prov(DataOrigin.OBSERVED),
            dataset_version="2025.03.28-v1",
        )


def test_foundation_package_exports_and_acyclic_boundaries() -> None:
    """Verify __all__ parity, acyclic DAG tiers, zero float literals, and layer isolation."""
    assert len(md_fnd.__all__) == len(set(md_fnd.__all__))
    for name in md_fnd.__all__:
        assert not name.startswith("_")
        assert hasattr(md_fnd, name)

    tiers: dict[str, int] = {
        "enums.py": 0,
        "exceptions.py": 0,
        "_common.py": 1,
        "models.py": 2,
        "archive.py": 3,
        "parquet_store.py": 3,
        "adapters.py": 3,
        "chain_assembler.py": 3,
        "l1_recorder.py": 4,
        "sqlite_store.py": 4,
        "pipeline.py": 5,
        "catalog.py": 5,
        "nse_integration.py": 6,
        "__init__.py": 7,
    }
    fnd_dir = _REPO_ROOT / "market_data" / "foundation"
    py_files = sorted(fnd_dir.glob("*.py"))
    assert {p.name for p in py_files} == set(tiers.keys())

    forbidden_top = {
        "backtesting",
        "ml",
        "strategy",
        "app",
        "requests",
        "aiohttp",
        "urllib3",
        "sqlalchemy",
        "psycopg",
        "streamlit",
        "httpx",
        "pandas",
        "numpy",
    }
    for py_path in py_files:
        my_tier = tiers[py_path.name]
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                raise AssertionError(f"{py_path.name} contains float literal {node.value!r}")
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                top = mod.split(".", 1)[0]
                assert top not in forbidden_top, f"{py_path.name} forbids importing {mod}"
                if mod.startswith("market_data.foundation."):
                    target = mod.split(".")[2] + ".py"
                    assert target in tiers
                    if py_path.name != "__init__.py":
                        assert tiers[target] < my_tier, (
                            f"DAG cycle/violation: {py_path.name} imports {mod}"
                        )

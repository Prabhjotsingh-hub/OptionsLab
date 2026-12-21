"""Comprehensive unit, adversarial & property-based tests for Phase 10.2 historical domain."""

from __future__ import annotations

import ast
import random
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import (
    ROUND_DOWN,
    Decimal,
    FloatOperation,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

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
    MAX_CALENDAR_DAYS,
    MAX_IDENTIFIER_LENGTH,
    MAX_STRIKE_LADDER_SIZE,
    BatchValidationReport,
    CalendarDayOverride,
    CorporateActionRecord,
    CorporateActionType,
    DataOrigin,
    ExpiryCadence,
    ExpiryScheduleRule,
    HistoricalCausalityError,
    HistoricalDataGrade,
    HistoricalDataProvenance,
    HistoricalExchangeCalendar,
    HistoricalInstrumentVersion,
    HistoricalOptionChainSnapshot,
    HistoricalOptionContract,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalQualityAssessment,
    HistoricalResourceLimitError,
    HistoricalStrikeLadderSnapshot,
    HistoricalUnderlyingObservation,
    HistoricalValidationCode,
    HistoricalValidationError,
    InstrumentRevisionLink,
    QualityPolicyConfig,
    assert_causally_visible,
    assess_option_quote_quality,
    assess_price_bar_quality,
    build_nse_default_session_calendar,
    detect_duplicate_quotes,
    is_causally_visible,
    validate_instrument_lifecycle_chain,
    validate_option_quote_batch,
    validate_raw_quote_payload,
)
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentStatus

_IST = ZoneInfo("Asia/Kolkata")
_ROOT = Path(__file__).resolve().parents[2]


def _utc(year: int, month: int, day: int, hour: int = 9, minute: int = 30) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _provenance(
    origin: DataOrigin = DataOrigin.OBSERVED,
    *,
    source: str = "nse_feed_v1",
) -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source=source,
        data_origin=origin,
        dataset_id="ds_2025",
        ingestion_batch_id="batch_01",
        raw_checksum_sha256="a" * 64,
        ingested_at_utc=_utc(2025, 3, 27, 11, 0),
        is_adjusted=False,
    )


def _option_version(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    underlying_id: str = "NSE:INDEX:NIFTY",
    symbol: str = "NIFTY25MAR22000CE",
    status: InstrumentStatus = InstrumentStatus.ACTIVE,
    multiplier: str = "75",
    tick_size: str = "0.05",
    eff_from: datetime | None = None,
    eff_to: datetime | None = None,
    rev_link: InstrumentRevisionLink | None = None,
) -> HistoricalInstrumentVersion:
    return HistoricalInstrumentVersion(
        canonical_instrument_id=cid,
        underlying_id=underlying_id,
        exchange="NSE",
        segment="NFO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol=symbol,
        exchange_token="51234",
        currency="INR",
        status=status,
        effective_from_utc=eff_from or _utc(2025, 2, 28, 3, 45),
        effective_to_utc=eff_to,
        multiplier=Decimal(multiplier),
        tick_size=Decimal(tick_size),
        freeze_quantity=Decimal("1800"),
        revision_link=rev_link,
        source_provider="nse_master",
        metadata={"series": "OPTIDX"},
    )


def _option_contract(
    *,
    version: HistoricalInstrumentVersion | None = None,
    cadence: ExpiryCadence = ExpiryCadence.MONTHLY,
    exp_date: date = date(2025, 3, 27),
) -> HistoricalOptionContract:
    ver = version or _option_version()
    return HistoricalOptionContract(
        instrument=ver,
        underlying_instrument_id=ver.underlying_id,
        option_type=OptionType.CALL,
        strike_price=Decimal("22000"),
        expiration_date=exp_date,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        lot_size=Decimal("75"),
        contract_multiplier=Decimal("75"),
        currency="INR",
        expiry_cadence=cadence,
        listed_at_utc=ver.effective_from_utc,
        expired_at_utc=_utc(2025, 3, 27, 10, 0),
    )


def _clean_option_quote(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    origin: DataOrigin = DataOrigin.OBSERVED,
    bid: str | None = "120.00",
    ask: str | None = "121.50",
    bid_size: str | None = "150",
    ask_size: str | None = "225",
    last_price: str | None = "120.75",
    closing_settlement_price: str | None = None,
    q_ts: datetime | None = None,
    o_ts: datetime | None = None,
    a_ts: datetime | None = None,
    quality_status: DataQualityStatus = DataQualityStatus.VALID,
    session_status: TradingSessionStatus = TradingSessionStatus.REGULAR,
) -> HistoricalOptionQuote:
    qt = q_ts or _utc(2025, 3, 20, 6, 0)
    ot = o_ts or qt
    at = a_ts or ot
    return HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        bid_size=Decimal(bid_size) if bid_size is not None else None,
        ask_size=Decimal(ask_size) if ask_size is not None else None,
        last_price=Decimal(last_price) if last_price is not None else None,
        closing_settlement_price=(
            Decimal(closing_settlement_price) if closing_settlement_price is not None else None
        ),
        volume=Decimal("1500"),
        open_interest=Decimal("45000"),
        quote_timestamp_utc=qt,
        observation_timestamp_utc=ot,
        available_at_utc=at,
        session_status=session_status,
        quality_status=quality_status,
        provenance=_provenance(origin),
    )


class TestPublicExportsAndArchitectureBoundary:
    """Verify module exports, subprocess imports, and Phase 1-9 isolation."""

    def test_public_exports_unique_sorted_and_clean(self) -> None:
        assert len(md_hist.__all__) == len(set(md_hist.__all__))
        for sym in md_hist.__all__:
            assert not sym.startswith("_")
            assert hasattr(md_hist, sym)

        code = "import market_data.historical as mh; assert len(mh.__all__) > 20; print('OK')"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == "OK"

    def test_historical_modules_preserve_dependency_and_float_purity(self) -> None:
        forbidden_imports = {
            "requests",
            "aiohttp",
            "urllib3",
            "httpx",
            "websockets",
            "sqlalchemy",
            "psycopg",
            "sqlite3",
            "streamlit",
            "numpy",
            "scipy",
            "pandas",
        }
        sqlite3_allowed_files = {"sqlite_store.py"}
        hist_dir = _ROOT / "market_data" / "historical"
        for py_file in hist_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_pkg = alias.name.split(".")[0]
                        if top_pkg == "sqlite3" and py_file.name in sqlite3_allowed_files:
                            continue
                        assert top_pkg not in forbidden_imports
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top_pkg = node.module.split(".")[0]
                    if top_pkg == "sqlite3" and py_file.name in sqlite3_allowed_files:
                        continue
                    assert top_pkg not in forbidden_imports
                elif isinstance(node, ast.Constant) and isinstance(node.value, float):
                    raise AssertionError(f"{py_file.name} contains float literal {node.value!r}")


class TestInstrumentIdentityAndLifecycle:
    """Verify point-in-time identity, symbol changes, corporate actions, and bridges."""

    def test_symbol_rename_and_corporate_action_preserve_history(self) -> None:
        t0 = _utc(2024, 1, 1, 3, 45)
        t_split = _utc(2024, 6, 10, 3, 45)
        v1 = HistoricalInstrumentVersion(
            canonical_instrument_id="NSE:EQ:ZOMATO:V1",
            underlying_id="UID_ETERNAL",
            exchange="NSE",
            segment="EQ",
            instrument_kind=InstrumentKind.EQUITY,
            trading_symbol="ZOMATO",
            exchange_token="5097",
            currency="INR",
            status=InstrumentStatus.INACTIVE,
            effective_from_utc=t0,
            effective_to_utc=t_split,
            tick_size=Decimal("0.01"),
            source_provider="nse_eq",
        )
        act = CorporateActionRecord(
            corporate_action_id="CA_SYM_01",
            underlying_id="UID_ETERNAL",
            action_type=CorporateActionType.SYMBOL_CHANGE,
            ex_date=date(2024, 6, 10),
            announcement_available_at_utc=_utc(2024, 6, 1, 12, 0),
            effective_from_utc=t_split,
            old_symbol="ZOMATO",
            new_symbol="ETERNAL",
            source="nse_circular",
        )
        v2 = HistoricalInstrumentVersion(
            canonical_instrument_id="NSE:EQ:ETERNAL:V2",
            underlying_id="UID_ETERNAL",
            exchange="NSE",
            segment="EQ",
            instrument_kind=InstrumentKind.EQUITY,
            trading_symbol="ETERNAL",
            exchange_token="5097",
            currency="INR",
            status=InstrumentStatus.ACTIVE,
            effective_from_utc=t_split,
            effective_to_utc=None,
            tick_size=Decimal("0.01"),
            revision_link=InstrumentRevisionLink(
                previous_canonical_id="NSE:EQ:ZOMATO:V1",
                corporate_action_id="CA_SYM_01",
                action_type=CorporateActionType.SYMBOL_CHANGE,
                previous_symbol="ZOMATO",
                effective_at_utc=t_split,
            ),
            source_provider="nse_eq",
        )

        assert v1.shares_underlying(v2)
        assert not v1.same_canonical_identity(v2)
        assert v1.identity_key != v2.identity_key
        assert v1.is_effective_at(t0)
        assert not v1.is_effective_at(t_split)
        assert v2.is_effective_at(t_split)
        assert v2.is_tradable_at(t_split)
        assert not v1.is_tradable_at(t0)
        assert v2.to_underlying_asset().asset_id == "UID_ETERNAL"
        assert validate_instrument_lifecycle_chain((v1, v2), (act,)) == ()

    def test_expired_contract_and_core_conversion_without_mutation(self) -> None:
        exp_ver = _option_version(
            status=InstrumentStatus.EXPIRED,
            eff_from=_utc(2025, 3, 1, 3, 45),
            eff_to=_utc(2025, 3, 28, 3, 45),
        )
        contract = _option_contract(version=exp_ver, cadence=ExpiryCadence.WEEKLY)
        assert contract.is_weekly is True
        assert contract.is_expired_on(date(2025, 3, 27)) is False
        assert contract.is_expired_on(date(2025, 3, 28)) is True
        core_contract = contract.to_option_contract()
        assert core_contract.strike_price == Decimal("22000")
        assert core_contract.multiplier == Decimal("75")
        assert core_contract.settlement_type == SettlementType.CASH

        live_rec = CanonicalInstrumentRecord(
            instrument_key="NSE_FO|51234",
            exchange="NSE",
            segment="NFO",
            exchange_token="51234",
            trading_symbol="NIFTY25MAR22000CE",
            instrument_kind=InstrumentKind.OPTION,
            option_type=OptionType.CALL,
            strike_price=Decimal("22000"),
            expiration_date=date(2025, 3, 27),
            exercise_style=ExerciseStyle.EUROPEAN,
            multiplier=Decimal("75"),
            underlying_symbol="NIFTY",
            currency="INR",
            status=InstrumentStatus.ACTIVE,
            is_weekly=True,
            source_provider="upstox",
        )
        bridged = HistoricalInstrumentVersion.from_canonical_record(
            live_rec,
            canonical_instrument_id="NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
            underlying_id="NSE:INDEX:NIFTY",
            effective_from_utc=_utc(2025, 3, 1, 3, 45),
        )
        assert bridged.multiplier == Decimal("75")

    def test_invalid_versions_overlapping_chains_and_lot_mismatch(self) -> None:
        with pytest.raises((ValidationError, HistoricalCausalityError)):
            _option_version(
                eff_from=_utc(2025, 3, 10, 3, 45),
                eff_to=_utc(2025, 3, 5, 3, 45),
            )
        with pytest.raises((ValidationError, HistoricalCausalityError)):
            CorporateActionRecord(
                corporate_action_id="CA_LEAK",
                underlying_id="UID1",
                action_type=CorporateActionType.BONUS,
                ex_date=date(2025, 4, 1),
                announcement_available_at_utc=_utc(2025, 4, 2, 0, 0),
                effective_from_utc=_utc(2025, 4, 1, 3, 45),
                source="nse",
            )
        ver = _option_version(multiplier="75")
        with pytest.raises((ValidationError, HistoricalValidationError)):
            HistoricalOptionContract(
                instrument=ver,
                underlying_instrument_id=ver.underlying_id,
                option_type=OptionType.CALL,
                strike_price=Decimal("22000"),
                expiration_date=date(2025, 3, 27),
                exercise_style=ExerciseStyle.EUROPEAN,
                settlement_type=SettlementType.CASH,
                lot_size=Decimal("50"),
                contract_multiplier=Decimal("75"),
                currency="INR",
            )
        # Overlapping gap detection in lifecycle chain
        v_a = _option_version(
            cid="CID_1",
            eff_from=_utc(2025, 1, 1, 3, 45),
            eff_to=_utc(2025, 2, 10, 3, 45),
        )
        v_b = _option_version(
            cid="CID_2",
            eff_from=_utc(2025, 2, 1, 3, 45),
            rev_link=InstrumentRevisionLink(previous_canonical_id="CID_1"),
        )
        findings = validate_instrument_lifecycle_chain((v_a, v_b))
        assert any(f.code == HistoricalValidationCode.INVALID_VERSION_CHAIN for f in findings)


class TestQuotesBarsCausalityAndQualityGrading:
    """Verify non-fabrication, causal timestamps, and explainable quality grading."""

    def test_ist_normalization_naive_rejection_and_non_fabrication(self) -> None:
        q_ist = datetime(2025, 3, 20, 11, 30, tzinfo=_IST)  # == 06:00 UTC
        quote = _clean_option_quote(q_ts=q_ist, o_ts=q_ist, a_ts=q_ist)
        assert quote.quote_timestamp_utc == _utc(2025, 3, 20, 6, 0)
        assert quote.mid_price == Decimal("120.75")
        assert quote.spread == Decimal("1.50")

        # Naive datetime rejected explicitly
        with pytest.raises((ValidationError, HistoricalValidationError)):
            _clean_option_quote(q_ts=datetime(2025, 3, 20, 11, 30))  # noqa: DTZ001

        # Missing bid preserves None mid_price and None spread rather than fabricating from LTP
        one_sided = _clean_option_quote(
            bid=None,
            bid_size=None,
            ask="121.50",
            ask_size="100",
            last_price="119.00",
        )
        assert one_sided.mid_price is None
        assert one_sided.spread is None
        assert one_sided.is_two_sided is False

        # Orphan bid_size without bid rejected
        with pytest.raises((ValidationError, HistoricalValidationError)):
            _clean_option_quote(bid=None, bid_size="100", ask="121.50", ask_size="100")

        # Crossed market rejected on strict model
        with pytest.raises((ValidationError, HistoricalValidationError)):
            _clean_option_quote(bid="125.00", ask="120.00")

    def test_causality_firewall_blocks_future_observations(self) -> None:
        obs_ts = _utc(2025, 3, 20, 10, 0)  # 15:30 IST close
        avail_ts = _utc(2025, 3, 20, 10, 45)  # 16:15 IST EOD publication
        quote = _clean_option_quote(q_ts=obs_ts, o_ts=obs_ts, a_ts=avail_ts)

        clock_before = _utc(2025, 3, 20, 10, 15)
        clock_after = _utc(2025, 3, 20, 10, 45)
        assert quote.is_visible_at(clock_before) is False
        assert quote.is_visible_at(clock_after) is True
        assert is_causally_visible(avail_ts, clock_before) is False
        with pytest.raises(HistoricalCausalityError):
            assert_causally_visible(avail_ts, clock_before, item_label="eod_quote")

        verdict_before = assess_option_quote_quality(quote, clock_utc=clock_before)
        assert verdict_before.grade == HistoricalDataGrade.REJECTED
        assert verdict_before.is_rejected is True
        assert any(
            f.code == HistoricalValidationCode.FUTURE_AVAILABILITY_LEAK
            for f in verdict_before.findings
        )

        # Snapshot visibility filtering
        und_obs = HistoricalUnderlyingObservation(
            underlying_id="NSE:INDEX:NIFTY",
            price=Decimal("22100"),
            currency="INR",
            quote_timestamp_utc=obs_ts,
            observation_timestamp_utc=obs_ts,
            available_at_utc=avail_ts,
            provenance=_provenance(DataOrigin.EXCHANGE_SETTLEMENT),
        )
        snap = HistoricalOptionChainSnapshot(
            snapshot_id="snap_eod",
            underlying=und_obs,
            quotes=(quote,),
            observation_timestamp_utc=obs_ts,
            available_at_utc=avail_ts,
            source="nse_bhavcopy",
        )
        assert snap.visible_quotes_at(clock_before) == ()
        assert len(snap.visible_quotes_at(clock_after)) == 1

    def test_synthetic_or_reconstructed_data_cannot_be_graded_gold(self) -> None:
        # Synthetic two-sided quote cannot receive GOLD or SILVER even if valid prices/sizes exist
        synth_q = _clean_option_quote(origin=DataOrigin.SYNTHETIC)
        synth_res = assess_option_quote_quality(synth_q, clock_utc=_utc(2025, 3, 20, 6, 1))
        assert synth_res.grade == HistoricalDataGrade.BRONZE
        assert synth_res.is_accepted_for_execution is False

        # Reconstructed origin caps below GOLD (at SILVER)
        recon_q = _clean_option_quote(origin=DataOrigin.EXCHANGE_SETTLEMENT)
        recon_res = assess_option_quote_quality(recon_q, clock_utc=_utc(2025, 3, 20, 6, 1))
        assert recon_res.grade == HistoricalDataGrade.SILVER

        # Anti-upgrade model invariant check
        with pytest.raises((ValidationError, HistoricalValidationError)):
            HistoricalQualityAssessment(
                grade=HistoricalDataGrade.GOLD,
                data_origin=DataOrigin.SYNTHETIC,
                is_accepted_for_execution=True,
                is_accepted_for_mark=True,
                is_rejected=False,
            )

        # LTP-only without bid/ask or settlement price -> BRONZE
        ltp_q = _clean_option_quote(bid=None, ask=None, bid_size=None, ask_size=None)
        ltp_res = assess_option_quote_quality(ltp_q, clock_utc=_utc(2025, 3, 20, 6, 1))
        assert ltp_res.grade == HistoricalDataGrade.BRONZE
        assert ltp_res.is_accepted_for_execution is False

        # Clean OBSERVED quote -> GOLD
        gold_q = _clean_option_quote(origin=DataOrigin.OBSERVED)
        gold_res = assess_option_quote_quality(
            gold_q,
            contract=_option_contract(),
            clock_utc=_utc(2025, 3, 20, 6, 1),
        )
        assert gold_res.grade == HistoricalDataGrade.GOLD
        assert gold_res.is_accepted_for_execution is True

    def test_raw_payload_validation_and_batch_reporting(self) -> None:
        raw_crossed = {
            "canonical_instrument_id": "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
            "currency": "INR",
            "bid": "130.00",
            "ask": "120.00",
            "bid_size": "50",
            "ask_size": "50",
            "quote_timestamp_utc": _utc(2025, 3, 20, 6, 0),
            "observation_timestamp_utc": _utc(2025, 3, 20, 6, 0),
            "available_at_utc": _utc(2025, 3, 20, 6, 0),
            "provenance": {"source": "vendor", "data_origin": "OBSERVED"},
        }
        res_crossed = validate_raw_quote_payload(raw_crossed)
        assert res_crossed.grade == HistoricalDataGrade.REJECTED
        assert any(f.code == HistoricalValidationCode.CROSSED_MARKET for f in res_crossed.findings)

        raw_nan = dict(raw_crossed, bid=Decimal("NaN"), ask="120.00")
        res_nan = validate_raw_quote_payload(raw_nan)
        assert res_nan.grade == HistoricalDataGrade.REJECTED
        assert any(f.code == HistoricalValidationCode.NON_FINITE_NUMERIC for f in res_nan.findings)

        # Duplicate batch test without silently dropping anything
        q1 = _clean_option_quote()
        q_ltp = _clean_option_quote(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22100:V1",
            bid=None,
            ask=None,
            bid_size=None,
            ask_size=None,
        )
        dup_findings = detect_duplicate_quotes((q1, q1))
        assert len(dup_findings) == 1
        assert dup_findings[0].code == HistoricalValidationCode.DUPLICATE_OBSERVATION

        report: BatchValidationReport = validate_option_quote_batch(
            (q1, q1, q_ltp, raw_crossed),
            clock_utc=_utc(2025, 3, 20, 6, 1),
        )
        assert report.total_count == 4
        assert report.gold_count == 1
        assert report.bronze_count == 1
        assert report.rejected_count == 2
        assert report.rejected_indices == (1, 3)

    def test_ohlcv_bar_validation_and_grading(self) -> None:
        bar = HistoricalPriceBar(
            canonical_instrument_id="NSE:INDEX:NIFTY",
            interval=BarInterval.ONE_DAY,
            observation_timestamp_utc=_utc(2025, 3, 20, 10, 0),
            available_at_utc=_utc(2025, 3, 20, 10, 15),
            open=Decimal("22000"),
            high=Decimal("22150"),
            low=Decimal("21980"),
            close=Decimal("22100"),
            adjusted_close=Decimal("22100"),
            volume=Decimal("1000"),
            currency="INR",
            provenance=_provenance(DataOrigin.OBSERVED),
        )
        assert assess_price_bar_quality(bar, clock_utc=_utc(2025, 3, 20, 10, 20)).grade == (
            HistoricalDataGrade.GOLD
        )
        assert bar.to_ohlcv_bar().close == Decimal("22100")

        bad_bar = {
            "canonical_instrument_id": "NSE:INDEX:NIFTY",
            "interval": "1d",
            "observation_timestamp_utc": _utc(2025, 3, 20, 10, 0),
            "available_at_utc": _utc(2025, 3, 20, 10, 15),
            "open": "22000",
            "high": "22050",
            "low": "22100",
            "close": "22020",
            "volume": "10",
            "currency": "INR",
            "provenance": {"source": "nse", "data_origin": "OBSERVED"},
        }
        res_bad = assess_price_bar_quality(bad_bar)
        assert res_bad.grade == HistoricalDataGrade.REJECTED
        assert res_bad.findings[0].code == HistoricalValidationCode.INVALID_OHLC_ENVELOPE


class TestNSECalendarAndExpiryRules:
    """Verify IST/UTC session conversion, holidays, and effective-dated expiry changes."""

    def test_nse_calendar_ist_utc_holidays_and_expiry_shifts(self) -> None:
        # March 27, 2025 = Thursday; simulate holiday on Thursday -> shifts to Wednesday Mar 26
        holiday = CalendarDayOverride(
            calendar_date=date(2025, 3, 27),
            is_trading_day=False,
            reason="Simulated Exchange Holiday",
            known_as_of_utc=_utc(2025, 1, 1, 0, 0),
        )
        # Historical expiry weekday shift: Thu (3) up to Aug 2025, Tue (1) from Sep 2025!
        rules = (
            ExpiryScheduleRule(
                rule_id="NSE_THU",
                effective_from_date=date(2020, 1, 1),
                effective_to_date=date(2025, 8, 31),
                expiry_cadence=ExpiryCadence.MONTHLY,
                target_weekday=3,
                description="Historical Thursday monthly expiry",
            ),
            ExpiryScheduleRule(
                rule_id="NSE_TUE",
                effective_from_date=date(2025, 9, 1),
                effective_to_date=None,
                expiry_cadence=ExpiryCadence.MONTHLY,
                target_weekday=1,
                description="Effective-dated Tuesday monthly expiry",
            ),
        )
        cal: HistoricalExchangeCalendar = build_nse_default_session_calendar(
            holidays=(holiday,),
            expiry_rules=rules,
        )
        assert cal.calendar_authority == "CONFIGURED_CALENDAR"
        assert cal.is_trading_day(date(2025, 3, 27)) is False
        assert cal.is_trading_day(date(2025, 3, 26)) is True
        # 09:15 IST == 03:45 UTC; 15:30 IST == 10:00 UTC
        assert cal.session_status_at(_utc(2025, 3, 26, 3, 45)) == TradingSessionStatus.REGULAR
        assert cal.session_status_at(_utc(2025, 3, 26, 3, 32)) == TradingSessionStatus.PRE_MARKET
        assert cal.session_status_at(_utc(2025, 3, 26, 10, 1)) == TradingSessionStatus.CLOSED

        # Shifted March 2025 expiry (Thu Mar 27 -> Wed Mar 26 due to holiday)
        assert cal.monthly_expiry_for_month(2025, 3) == date(2025, 3, 26)
        # September 2025 expiry uses effective Tuesday rule -> Sep 30, 2025 (Tuesday)
        assert cal.monthly_expiry_for_month(2025, 9) == date(2025, 9, 30)

        # Quote observed on holiday fails calendar validation cleanly
        hol_q = _clean_option_quote(
            q_ts=_utc(2025, 3, 27, 6, 0),
            o_ts=_utc(2025, 3, 27, 6, 0),
            a_ts=_utc(2025, 3, 27, 6, 0),
        )
        hol_verdict = assess_option_quote_quality(hol_q, calendar=cal)
        assert hol_verdict.grade == HistoricalDataGrade.REJECTED
        assert any(
            f.code == HistoricalValidationCode.NON_TRADING_CALENDAR_DAY
            for f in hol_verdict.findings
        )


class TestSecurityResourceLimitsDecimalIsolationAndProperties:
    """Verify bounds, Decimal context immunity, JSON roundtrips, and randomized invariants."""

    def test_resource_limits_and_dirty_decimal_context_isolation(self) -> None:
        with pytest.raises((ValidationError, HistoricalResourceLimitError)):
            build_nse_default_session_calendar(
                valid_from_date=date(1970, 1, 1),
                valid_to_date=date(1970, 1, 1) + timedelta(days=MAX_CALENDAR_DAYS + 1),
            )
        with pytest.raises((ValidationError, HistoricalResourceLimitError)):
            HistoricalStrikeLadderSnapshot(
                snapshot_id="too_many_strikes",
                underlying_instrument_id="UID",
                expiration_date=date(2025, 3, 27),
                currency="INR",
                strikes=tuple(Decimal(100 + i) for i in range(MAX_STRIKE_LADDER_SIZE + 1)),
                observation_timestamp_utc=_utc(2025, 3, 20, 6, 0),
                available_at_utc=_utc(2025, 3, 20, 6, 0),
                source="nse",
            )
        with pytest.raises((ValidationError, HistoricalResourceLimitError)):
            _option_version(cid="X" * (MAX_IDENTIFIER_LENGTH + 1))

        quote = _clean_option_quote(bid="100.05", ask="100.10")
        dumped = quote.model_dump_json()
        restored = HistoricalOptionQuote.model_validate_json(dumped)
        assert restored == quote

        before = getcontext().copy()
        with localcontext() as dirty:
            dirty.prec = 4
            dirty.rounding = ROUND_DOWN
            dirty.traps[FloatOperation] = True
            dirty.traps[Inexact] = True

            mid = quote.mid_price
            assert mid == Decimal("100.075")
            verdict = assess_option_quote_quality(
                quote,
                contract=_option_contract(),
                policy=QualityPolicyConfig(enforce_tick_size_alignment=True),
            )
            assert verdict.grade == HistoricalDataGrade.GOLD
        assert getcontext().prec == before.prec

    def test_seeded_property_invariants_across_120_randomized_cases(self) -> None:
        rng = random.Random(20261221)
        origins = tuple(DataOrigin)
        for idx in range(120):
            orig = rng.choice(origins)
            b_val = Decimal(rng.randint(50, 5000)) / Decimal("20")
            spread = Decimal(rng.randint(0, 40)) / Decimal("20")
            a_val = b_val + spread
            crossed = rng.random() < 0.15
            if crossed:
                b_val, a_val = a_val + Decimal("1.00"), b_val

            q_dt = _utc(2025, 3, 20, 5, 0) + timedelta(seconds=idx * 30)
            avail_dt = q_dt + timedelta(seconds=rng.choice((0, 0, 5, 600)))
            clock_dt = q_dt + timedelta(seconds=60)
            payload: dict[str, object] = {
                "canonical_instrument_id": f"CID_{idx}",
                "currency": "INR",
                "bid": str(b_val),
                "ask": str(a_val),
                "bid_size": str(rng.choice((50, 100))),
                "ask_size": str(rng.choice((50, 100))),
                "quote_timestamp_utc": q_dt,
                "observation_timestamp_utc": q_dt,
                "available_at_utc": avail_dt,
                "provenance": {"source": "prop_gen", "data_origin": orig.value},
            }
            assessment = validate_raw_quote_payload(payload, clock_utc=clock_dt)

            # Invariant 1: No synthetic/interpolated/estimated quote ever exceeds BRONZE
            if orig in (
                DataOrigin.SYNTHETIC,
                DataOrigin.INTERPOLATED,
                DataOrigin.ESTIMATED,
            ):
                assert assessment.grade not in (
                    HistoricalDataGrade.GOLD,
                    HistoricalDataGrade.SILVER,
                )
            # Invariant 2: Non-OBSERVED origin never becomes GOLD
            if orig != DataOrigin.OBSERVED:
                assert assessment.grade != HistoricalDataGrade.GOLD
            # Invariant 3: Crossed markets or future availability always REJECTED
            if crossed or avail_dt > clock_dt:
                assert assessment.grade == HistoricalDataGrade.REJECTED
                assert assessment.is_rejected is True


class TestAudit1AndAudit2AdversarialCases:
    """Adversarial & Audit 1/2 remediation verification tests."""

    def test_audit1_deep_otm_zero_bid_vs_zero_ask_and_settlement(self) -> None:
        # Deep OTM option with bid=0.00 and ask=0.05 is valid -> GOLD
        q_deep_bid = _clean_option_quote(bid="0.00", ask="0.05", last_price=None)
        res_ok = assess_option_quote_quality(q_deep_bid, contract=_option_contract())
        assert res_ok.grade == HistoricalDataGrade.GOLD

        # Zero ask price violates positive option price check -> REJECTED
        q_zero_ask = _clean_option_quote(bid="0.00", ask="0.00", last_price=None)
        res_bad = assess_option_quote_quality(q_zero_ask, contract=_option_contract())
        assert res_bad.grade == HistoricalDataGrade.REJECTED
        assert any(f.code == HistoricalValidationCode.NON_POSITIVE_PRICE for f in res_bad.findings)

        # Zero closing_settlement_price on OTM expiry is valid -> SILVER
        q_otm_settle = _clean_option_quote(
            origin=DataOrigin.EXCHANGE_SETTLEMENT,
            bid=None,
            ask=None,
            bid_size=None,
            ask_size=None,
            last_price=None,
            closing_settlement_price="0.00",
        )
        res_settle = assess_option_quote_quality(q_otm_settle, contract=_option_contract())
        assert res_settle.grade == HistoricalDataGrade.SILVER

    def test_audit1_weekly_expiry_rules_and_known_as_of_holiday_lookahead(self) -> None:
        # Holiday announced on Mar 26 morning should be invisible when known_as_of_utc = Mar 25!
        late_holiday = CalendarDayOverride(
            calendar_date=date(2025, 3, 27),
            is_trading_day=False,
            reason="Late Declared Holiday",
            known_as_of_utc=_utc(2025, 3, 26, 4, 0),
        )
        weekly_rules = (
            ExpiryScheduleRule(
                rule_id="W_THU",
                effective_from_date=date(2024, 1, 1),
                effective_to_date=date(2025, 8, 31),
                expiry_cadence=ExpiryCadence.WEEKLY,
                target_weekday=3,
                description="Weekly Thursday",
            ),
            ExpiryScheduleRule(
                rule_id="W_TUE",
                effective_from_date=date(2025, 9, 1),
                effective_to_date=None,
                expiry_cadence=ExpiryCadence.WEEKLY,
                target_weekday=1,
                description="Weekly Tuesday",
            ),
        )
        cal = build_nse_default_session_calendar(
            holidays=(late_holiday,),
            expiry_rules=weekly_rules,
        )
        # Before holiday announcement -> still sees Thu Mar 27
        assert cal.weekly_expiry_for_date(
            date(2025, 3, 24), known_as_of_utc=_utc(2025, 3, 25, 10, 0)
        ) == date(2025, 3, 27)
        # After holiday announcement -> shifts back to Wed Mar 26
        assert cal.weekly_expiry_for_date(
            date(2025, 3, 24), known_as_of_utc=_utc(2025, 3, 26, 5, 0)
        ) == date(2025, 3, 26)
        # After Sep 2025 rule switch -> resolves to Tuesday Sep 9
        assert cal.weekly_expiry_for_date(date(2025, 9, 8)) == date(2025, 9, 9)

    def test_audit1_m01_m02_raw_dict_duplicates_and_extra_fields(self) -> None:
        raw_clean = {
            "canonical_instrument_id": "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
            "currency": "INR",
            "bid": "100.00",
            "ask": "100.50",
            "bid_size": "50",
            "ask_size": "50",
            "quote_timestamp_utc": _utc(2025, 3, 20, 6, 0),
            "observation_timestamp_utc": _utc(2025, 3, 20, 6, 0),
            "available_at_utc": _utc(2025, 3, 20, 6, 0),
            "provenance": {"source": "vendor", "data_origin": "OBSERVED"},
        }
        batch = validate_option_quote_batch((raw_clean, dict(raw_clean)))
        assert batch.gold_count == 1
        assert batch.rejected_count == 1
        assert batch.rejected_indices == (1,)
        assert batch.duplicate_findings[0].code == HistoricalValidationCode.DUPLICATE_OBSERVATION

        # Negative IV, non-positive spot, and NaN in bar classified specifically
        bad_iv = dict(raw_clean, observed_implied_volatility="-0.15")
        res_iv = validate_raw_quote_payload(bad_iv)
        assert res_iv.grade == HistoricalDataGrade.REJECTED
        assert res_iv.findings[0].code == HistoricalValidationCode.NON_POSITIVE_PRICE

        bad_spot = dict(raw_clean, underlying_spot_price="0")
        res_spot = validate_raw_quote_payload(bad_spot)
        assert res_spot.grade == HistoricalDataGrade.REJECTED

        bad_bar = {
            "canonical_instrument_id": "NSE:INDEX:NIFTY",
            "interval": "1d",
            "observation_timestamp_utc": _utc(2025, 3, 20, 10, 0),
            "available_at_utc": _utc(2025, 3, 20, 10, 15),
            "open": Decimal("NaN"),
            "high": "22100",
            "low": "21900",
            "close": "22050",
            "volume": "10",
            "currency": "INR",
            "provenance": {"source": "nse", "data_origin": "OBSERVED"},
        }
        bar_res = assess_price_bar_quality(bad_bar)
        assert bar_res.grade == HistoricalDataGrade.REJECTED
        assert bar_res.findings[0].code == HistoricalValidationCode.NON_FINITE_NUMERIC

    def test_audit2_roundtrips_tick_strict_locked_stale_and_async_lag(self) -> None:
        contract = _option_contract()
        assert HistoricalOptionContract.model_validate_json(contract.model_dump_json()) == contract
        cal = build_nse_default_session_calendar()
        assert HistoricalExchangeCalendar.model_validate_json(cal.model_dump_json()) == cal

        # Off-tick quote strict vs warning, locked quote, stale age, and async spot lag
        q_ts = _utc(2025, 3, 20, 6, 0)
        q_quirky = HistoricalOptionQuote(
            canonical_instrument_id=contract.canonical_contract_id,
            currency="INR",
            bid=Decimal("100.03"),
            ask=Decimal("100.03"),
            bid_size=Decimal("50"),
            ask_size=Decimal("50"),
            underlying_spot_price=Decimal("22050"),
            underlying_timestamp_utc=q_ts - timedelta(seconds=25),
            quote_timestamp_utc=q_ts,
            observation_timestamp_utc=q_ts,
            available_at_utc=q_ts,
            provenance=_provenance(DataOrigin.OBSERVED),
        )
        warn_res = assess_option_quote_quality(
            q_quirky,
            contract=contract,
            clock_utc=q_ts + timedelta(seconds=600),
            policy=QualityPolicyConfig(enforce_tick_size_alignment=False),
        )
        assert warn_res.grade == HistoricalDataGrade.SILVER
        codes = {f.code for f in warn_res.findings}
        assert {
            HistoricalValidationCode.TICK_SIZE_VIOLATION,
            HistoricalValidationCode.LOCKED_MARKET,
            HistoricalValidationCode.STALE_OBSERVATION,
            HistoricalValidationCode.ASYNCHRONOUS_SPOT_LAG,
        }.issubset(codes)

        err_res = assess_option_quote_quality(
            q_quirky,
            contract=contract,
            policy=QualityPolicyConfig(
                enforce_tick_size_alignment=True,
                locked_market_is_warning=False,
            ),
        )
        assert err_res.grade == HistoricalDataGrade.REJECTED
        # Conversion to MarketQuote preserves bid/ask without alteration
        mq = q_quirky.to_market_quote()
        assert mq.bid == Decimal("100.03") and mq.ask == Decimal("100.03")

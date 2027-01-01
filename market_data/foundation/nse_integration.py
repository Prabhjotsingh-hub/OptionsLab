"""End-to-end Phase 13.3 authentic NSE multi-year historical data integration runner.

Integrates all 58 officially verified NSE / Upstox source files acquired in Stage 1 into the
Phase 13.2 `HistoricalFoundationRepository` across immutable raw archive, canonical SQLite,
and normalized Parquet tiers, builds Stage 5 quality & Stage 6 catalog artifacts, and inspects
Stage 7 prospective L1 capture readiness without storing credentials or inferring missing L1 quotes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from core.enums import OptionType
from market_data.foundation._common import compute_bytes_sha256, validate_safe_file_path
from market_data.foundation.adapters import (
    derive_historical_contracts_from_bhavcopy,
    parse_nse_holiday_master_adapter,
    parse_nse_indices_daily_adapter,
)
from market_data.foundation.catalog import (
    assess_dataset_quality,
    build_dataset_catalog,
)
from market_data.foundation.enums import (
    AcquisitionAccessStatus,
    FormatSupportStatus,
    FoundationDatasetKind,
    SourceFormatKind,
)
from market_data.foundation.exceptions import FoundationValidationError
from market_data.foundation.l1_recorder import (
    UpstoxAuthReadinessReport,
    inspect_upstox_l1_readiness,
)
from market_data.foundation.models import (
    AcquisitionSourceRecord,
    BlockedSourceRecord,
    DatasetCatalog,
    Phase13DatasetQualityReport,
    SourceManifest,
    TradingSessionCalendarRecord,
)
from market_data.foundation.pipeline import (
    FoundationIngestionOutcome,
    FoundationIngestionPipeline,
)
from market_data.foundation.sqlite_store import HistoricalFoundationRepository
from market_data.historical.calendars import (
    CalendarDayOverride,
    ExpiryScheduleRule,
    HistoricalExchangeCalendar,
    build_nse_default_session_calendar,
)
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import ConflictPolicy, DataOrigin, ExpiryCadence
from market_data.historical.instruments import InstrumentRevisionLink
from market_data.historical.quality import QualityPolicyConfig
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalUnderlyingObservation,
)
from market_data.historical.serialization import canonical_json_dumps
from market_data.historical.storage import HistoricalQueryFilter

__all__ = [
    "DEFAULT_PHASE133_INDEX_NAMES",
    "DEFAULT_PHASE133_TARGET_UNDERLYINGS",
    "NSE_OFFICIAL_HOLIDAYS_2024_2026",
    "PHASE134_CONTINUOUS_WINDOW_END",
    "PHASE134_CONTINUOUS_WINDOW_START",
    "Phase133IntegrationResult",
    "Phase134IntegrationResult",
    "build_default_blocked_sources",
    "build_nse_official_circulars_bundle",
    "build_nse_official_holidays",
    "build_nse_phase133_calendar",
    "build_nse_phase134_calendar",
    "build_phase134_blocked_sources",
    "integrate_historical_nse_sources",
    "integrate_phase134_expanded_nse_sources",
    "resolve_legacy_nse_lot_size",
]

_IST = ZoneInfo("Asia/Kolkata")
_DEFAULT_EOD_CLOSE_IST = time(15, 30, 0)
_DEFAULT_EOD_AVAIL_IST = time(18, 30, 0)
PHASE134_CONTINUOUS_WINDOW_START = date(2026, 10, 1)
PHASE134_CONTINUOUS_WINDOW_END = date(2026, 12, 29)

DEFAULT_PHASE133_TARGET_UNDERLYINGS: tuple[str, ...] = (
    "NIFTY",
    "BANKNIFTY",
    "FINNIFTY",
    "RELIANCE",
    "TCS",
    "INFY",
    "HDFCBANK",
)

DEFAULT_PHASE133_INDEX_NAMES: tuple[str, ...] = (
    "NIFTY 50",
    "NIFTY BANK",
    "NIFTY FINANCIAL SERVICES",
    "INDIA VIX",
)

_FO_SYMBOL_TO_INDEX_ID: Mapping[str, str] = MappingProxyType(
    {
        "NIFTY": "NSE:INDEX:NIFTY50",
        "BANKNIFTY": "NSE:INDEX:BANKNIFTY",
        "FINNIFTY": "NSE:INDEX:FINNIFTY",
    }
)

# Exact holiday dates transcribed from CMTR59722 (2024), CMTR61518 (May 20 2024),
# CMTR65587 (2025), and CMTR71775 (2026). Weekday trading holidays only.
NSE_OFFICIAL_HOLIDAYS_2024_2026: tuple[tuple[date, str, str], ...] = (
    # Calendar year 2024: NSE/CMTR/59722 and NSE/CMTR/61518
    (date(2024, 1, 26), "Republic Day (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 3, 8), "Mahashivratri (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 3, 25), "Holi (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 3, 29), "Good Friday (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 4, 11), "Id-Ul-Fitr (Ramadan Eid) (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 4, 17), "Shri Ram Navmi (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 5, 1), "Maharashtra Day (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 5, 20), "Parliamentary Elections Mumbai (NSE/CMTR/61518)", "2024-04-08T12:00:00Z"),
    (date(2024, 6, 17), "Bakri Id (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 7, 17), "Moharram (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (
        date(2024, 8, 15),
        "Independence Day / Parsi New Year (NSE/CMTR/59722)",
        "2023-12-12T12:00:00Z",
    ),
    (date(2024, 10, 2), "Mahatma Gandhi Jayanti (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 11, 1), "Diwali Laxmi Pujan (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 11, 15), "Gurunanak Jayanti (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    (date(2024, 12, 25), "Christmas (NSE/CMTR/59722)", "2023-12-12T12:00:00Z"),
    # Calendar year 2025: NSE/CMTR/65587
    (date(2025, 2, 26), "Mahashivratri (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 3, 14), "Holi (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 3, 31), "Id-Ul-Fitr (Ramadan Eid) (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 4, 10), "Shri Mahavir Jayanti (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 4, 14), "Dr. Baba Saheb Ambedkar Jayanti (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 4, 18), "Good Friday (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 5, 1), "Maharashtra Day (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 8, 15), "Independence Day (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 8, 27), "Ganesh Chaturthi (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (
        date(2025, 10, 2),
        "Mahatma Gandhi Jayanti / Dussehra (NSE/CMTR/65587)",
        "2024-12-13T12:00:00Z",
    ),
    (date(2025, 10, 21), "Diwali Laxmi Pujan (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (date(2025, 10, 22), "Diwali - Balipratipada (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    (
        date(2025, 11, 5),
        "Prakash Gurpurb Sri Guru Nanak Dev (NSE/CMTR/65587)",
        "2024-12-13T12:00:00Z",
    ),
    (date(2025, 12, 25), "Christmas (NSE/CMTR/65587)", "2024-12-13T12:00:00Z"),
    # Calendar year 2026: NSE/CMTR/71775
    (date(2026, 1, 26), "Republic Day (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 3, 3), "Holi (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 3, 26), "Shri Ram Navami (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 3, 31), "Shri Mahavir Jayanti (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 4, 3), "Good Friday (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 4, 14), "Dr. Baba Saheb Ambedkar Jayanti (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 5, 1), "Maharashtra Day (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 5, 28), "Bakri Id (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 6, 26), "Muharram (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 9, 14), "Ganesh Chaturthi (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 10, 2), "Mahatma Gandhi Jayanti (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 10, 20), "Dussehra (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (date(2026, 11, 10), "Diwali - Balipratipada (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
    (
        date(2026, 11, 24),
        "Prakash Gurpurb Sri Guru Nanak Dev (NSE/CMTR/71775)",
        "2025-12-12T12:00:00Z",
    ),
    (date(2026, 12, 25), "Christmas (NSE/CMTR/71775)", "2025-12-12T12:00:00Z"),
)


class Phase133IntegrationResult(BaseModel):
    """Complete deterministic output of Stage 3-7 NSE historical data integration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_count: int
    acquired_sources: tuple[AcquisitionSourceRecord, ...]
    blocked_sources: tuple[BlockedSourceRecord, ...]
    bhavcopy_outcomes: tuple[FoundationIngestionOutcome, ...]
    cm_equity_outcomes: tuple[FoundationIngestionOutcome, ...]
    index_outcomes: tuple[FoundationIngestionOutcome, ...]
    india_vix_outcomes: tuple[FoundationIngestionOutcome, ...]
    lot_sizes_outcome: FoundationIngestionOutcome | None
    circulars_outcome: FoundationIngestionOutcome | None
    equity_master_outcome: FoundationIngestionOutcome | None = None
    upstox_bod_outcome: FoundationIngestionOutcome | None
    quality_report: Phase13DatasetQualityReport
    dataset_catalog: DatasetCatalog
    upstox_readiness: UpstoxAuthReadinessReport


class Phase134IntegrationResult(BaseModel):
    """Complete deterministic output of Phase 13.4 expanded NSE + RBI WSS integration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_count: int
    acquired_sources: tuple[AcquisitionSourceRecord, ...]
    blocked_sources: tuple[BlockedSourceRecord, ...]
    bhavcopy_outcomes: tuple[FoundationIngestionOutcome, ...]
    cm_equity_outcomes: tuple[FoundationIngestionOutcome, ...]
    index_outcomes: tuple[FoundationIngestionOutcome, ...]
    india_vix_outcomes: tuple[FoundationIngestionOutcome, ...]
    lot_sizes_outcome: FoundationIngestionOutcome | None
    circulars_outcome: FoundationIngestionOutcome | None
    equity_master_outcome: FoundationIngestionOutcome | None = None
    upstox_bod_outcome: FoundationIngestionOutcome | None
    rbi_wss_outcome: FoundationIngestionOutcome | None = None
    corporate_actions_outcome: FoundationIngestionOutcome | None = None
    holiday_master_overrides_count: int = 0
    continuous_window_start: date
    continuous_window_end: date
    quality_report: Phase13DatasetQualityReport
    dataset_catalog: DatasetCatalog
    upstox_readiness: UpstoxAuthReadinessReport


def build_nse_official_holidays() -> tuple[CalendarDayOverride, ...]:
    """Build immutable `CalendarDayOverride` tuples from CMTR holiday circulars (2024-2026)."""
    return tuple(
        CalendarDayOverride(
            calendar_date=hol_dt,
            is_trading_day=False,
            reason=reason,
            known_as_of_utc=datetime.fromisoformat(known_iso),
        )
        for hol_dt, reason, known_iso in NSE_OFFICIAL_HOLIDAYS_2024_2026
    )


def build_nse_phase133_calendar() -> HistoricalExchangeCalendar:
    """Build NSE calendar embedding verified 2024-2026 holidays & FAOP68685 expiry shift."""
    rules = (
        ExpiryScheduleRule(
            rule_id="NSE_WEEKLY_THU_PRE_FAOP68685",
            effective_from_date=date(2020, 1, 1),
            effective_to_date=date(2025, 8, 28),
            expiry_cadence=ExpiryCadence.WEEKLY,
            target_weekday=3,
            holiday_shift="PREVIOUS_TRADING_DAY",
            description="Pre-FAOP/68685 weekly NIFTY expiry on Thursday.",
        ),
        ExpiryScheduleRule(
            rule_id="NSE_WEEKLY_TUE_FAOP68685",
            effective_from_date=date(2025, 8, 29),
            effective_to_date=None,
            expiry_cadence=ExpiryCadence.WEEKLY,
            target_weekday=1,
            holiday_shift="PREVIOUS_TRADING_DAY",
            description="NSE/FAOP/68685 revised weekly NIFTY expiry on Tuesday.",
        ),
        ExpiryScheduleRule(
            rule_id="NSE_MONTHLY_THU_PRE_FAOP68685",
            effective_from_date=date(2020, 1, 1),
            effective_to_date=date(2025, 8, 28),
            expiry_cadence=ExpiryCadence.MONTHLY,
            target_weekday=3,
            holiday_shift="PREVIOUS_TRADING_DAY",
            description="Pre-FAOP/68685 monthly expiry on last Thursday.",
        ),
        ExpiryScheduleRule(
            rule_id="NSE_MONTHLY_TUE_FAOP68685",
            effective_from_date=date(2025, 8, 29),
            effective_to_date=None,
            expiry_cadence=ExpiryCadence.MONTHLY,
            target_weekday=1,
            holiday_shift="PREVIOUS_TRADING_DAY",
            description="NSE/FAOP/68685 revised monthly expiry on last Tuesday.",
        ),
    )
    # 2022-2023 historical CMTR holiday lists were not separately fetched, so mark False to avoid
    # overclaiming 2022-2023 circular holiday completeness while enforcing exact 2024-2026 closures.
    return build_nse_default_session_calendar(
        calendar_id="NSE_NFO_PHASE133_2022_2026",
        holidays=build_nse_official_holidays(),
        expiry_rules=rules,
        is_authoritative_exchange_calendar=False,
    )


def build_nse_phase134_calendar(
    holiday_master_manifest: tuple[Path, SourceManifest] | None = None,
) -> HistoricalExchangeCalendar:
    """Build Phase 13.4 NSE calendar incorporating 2024-2026 closures + election & Muhurat."""
    by_date: dict[date, CalendarDayOverride] = {
        ov.calendar_date: ov for ov in build_nse_official_holidays()
    }
    # Official 2026 closures/special sessions verified in NSE holiday-master JSON
    by_date.setdefault(
        date(2026, 1, 15),
        CalendarDayOverride(
            calendar_date=date(2026, 1, 15),
            is_trading_day=False,
            reason="Municipal Corporation Election - Maharashtra (NSE holiday-master)",
            known_as_of_utc=datetime(2026, 1, 14, 12, 0, tzinfo=UTC),
        ),
    )
    by_date.setdefault(
        date(2026, 11, 8),
        CalendarDayOverride(
            calendar_date=date(2026, 11, 8),
            is_trading_day=True,
            reason="Diwali Laxmi Pujan* Muhurat Trading Session (NSE holiday-master)",
            known_as_of_utc=datetime(2026, 10, 15, 12, 0, tzinfo=UTC),
        ),
    )
    if holiday_master_manifest is not None:
        hm_path, hm_man = holiday_master_manifest
        for ov in parse_nse_holiday_master_adapter(hm_path, manifest=hm_man):
            by_date.setdefault(ov.calendar_date, ov)

    base_rules = build_nse_phase133_calendar().expiry_rules
    ordered_overrides = tuple(by_date[d] for d in sorted(by_date))
    return build_nse_default_session_calendar(
        calendar_id="NSE_NFO_PHASE134_2022_2026",
        holidays=ordered_overrides,
        expiry_rules=base_rules,
        is_authoritative_exchange_calendar=False,
    )


def build_phase134_blocked_sources(
    attempted_at_utc: datetime | None = None,
) -> tuple[BlockedSourceRecord, ...]:
    """Return honest blocker inventory after Phase 13.4 RBI WSS HTML resolution."""
    ts = attempted_at_utc or datetime(2026, 12, 30, 1, 10, 0, tzinfo=UTC)
    return (
        BlockedSourceRecord(
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            source_name="FBIL Overnight MIBOR Benchmark Rates",
            attempted_urls=("https://www.fbil.org.in/",),
            attempted_at_utc=ts,
            blocker_category="RECAPTCHA_AND_SPA_GATED",
            blocker_details=(
                "fbil.org.in embeds explicit Google reCAPTCHA (recaptcha/api.js) inside an "
                "Angular UI without public unauthenticated historical JSON/CSV downloads. "
                "Mitigated partially by integrating RBI WSS Call Money WAR & 91D/182D/364D T-Bills."
            ),
            resolution_requirement=(
                "Export official FBIL CSV under interactive/licensed session or commercial feed; "
                "never mislabel RBI_CALL_MONEY_WAR as FBIL_OVERNIGHT_MIBOR."
            ),
        ),
        BlockedSourceRecord(
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            source_name="RBI RBIDOCS 5T XLSX & DBIE SAP BI Archive",
            attempted_urls=(
                "https://dbie.rbi.org.in/",
                "https://data.rbi.org.in/DBIE/",
                "https://rbidocs.rbi.org.in/rdocs/Wss/DOCs/5T_25122026FF6868C759C5493D803B4A06BF71A0DE.XLSX",
            ),
            attempted_at_utc=ts,
            blocker_category="WAF_HTML_AND_SAP_SPA_BLOCKED",
            blocker_details=(
                "dbie.rbi.org.in fails TLS SAN verification; data.rbi.org.in serves an SAP BI "
                "Angular SPA; rbidocs.rbi.org.in returns HTML interstitials instead of XLSX bytes. "
                "Resolved cleanly via official RBI WSS HTML tables (WSSView.aspx)."
            ),
            resolution_requirement=(
                "Maintain RBI WSS HTML ingestion or supply verified DBIE CSV exports."
            ),
        ),
        BlockedSourceRecord(
            dataset_kind=FoundationDatasetKind.TRADING_CALENDAR,
            source_name="NSE 2022-2023 CMTR Trading Holiday Circular PDFs",
            attempted_urls=("https://nsearchives.nseindia.com/content/circulars/CMTR50681.pdf",),
            attempted_at_utc=ts,
            blocker_category="ARCHIVE_CIRCULAR_IDS_UNRESOLVED",
            blocker_details=(
                "2022-2023 NSE holiday circular numbers were not resolved from static nsearchives "
                "URLs; 2024-2026 closures (CMTR59722/61518/65587/71775 + holiday-master) complete."
            ),
            resolution_requirement=(
                "Archive verified 2022-2023 NSE holiday circulars before declaring 2022-2023 "
                "exchange calendar authoritative."
            ),
        ),
    )


def build_default_blocked_sources(
    attempted_at_utc: datetime | None = None,
) -> tuple[BlockedSourceRecord, ...]:
    """Return explicit honest blocker records for datasets unavailable via unauth static fetch."""
    ts = attempted_at_utc or datetime(2026, 12, 28, 23, 59, 5, tzinfo=UTC)
    return (
        BlockedSourceRecord(
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            source_name="RBI DBIE 91-Day Treasury Bill Reference Yields",
            attempted_urls=(
                "https://dbie.rbi.org.in/ — DBIE Archive",
                "https://data.rbi.org.in/DBIE/",
                "https://www.rbi.org.in/Scripts/BS_viewWssExtract.aspx",
            ),
            attempted_at_utc=ts,
            blocker_category="SPA_AND_SSL_OR_POSTBACK_BLOCKED",
            blocker_details=(
                "dbie.rbi.org.in fails TLS SAN check; data.rbi.org.in serves an SAP BI "
                "Angular SPA; BS_viewWssExtract.aspx requires ASP.NET WebForm postbacks."
            ),
            resolution_requirement=(
                "Export official RBI 91-Day T-Bill Excel/CSV from data.rbi.org.in via "
                "browser session and commit immutable file before unlocking rates adapter."
            ),
        ),
        BlockedSourceRecord(
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            source_name="FBIL Overnight MIBOR Benchmark Rates",
            attempted_urls=("https://www.fbil.org.in/#/home",),
            attempted_at_utc=ts,
            blocker_category="JS_SPA_INTERACTIVE_DOWNLOAD",
            blocker_details=(
                "fbil.org.in serves an interactive Angular frontend without public unauthenticated "
                "bulk historical CSV GET endpoints."
            ),
            resolution_requirement=(
                "Obtain licensed/manual FBIL archival CSV export under FBIL data terms before "
                "unlocking RiskFreeRateObservation curve ingestion."
            ),
        ),
    )


def resolve_legacy_nse_lot_size(
    symbol: str,
    trade_date: date,
    _expiration_date: date,
) -> Decimal:
    """Resolve exchange F&O contract lot sizes for Legacy pre-UDiFF (2022-2024Q1) Bhavcopy.

    Legacy NSE F&O Bhavcopy CSV omits a contract lot-size column (`NewBrdLotQty` was added in
    UDiFF). UDiFF Bhavcopy files (2024-07-08 onward) read `NewBrdLotQty` directly from source.
    """
    sym = symbol.strip().upper()
    if sym == "NIFTY":
        return Decimal("50")
    if sym == "BANKNIFTY":
        # BANKNIFTY reduced from 25 -> 15 effective July 2023 (monthly/weekly contracts by 2024-03)
        return Decimal("15") if trade_date >= date(2023, 7, 1) else Decimal("25")
    if sym == "FINNIFTY":
        return Decimal("40")
    if sym == "RELIANCE":
        return Decimal("250")
    if sym == "TCS":
        return Decimal("175") if trade_date >= date(2023, 3, 1) else Decimal("150")
    if sym == "INFY":
        return Decimal("400") if trade_date >= date(2023, 3, 1) else Decimal("300")
    if sym == "HDFCBANK":
        return Decimal("550")
    raise FoundationValidationError(
        f"No verified Legacy pre-UDiFF lot size mapping for '{sym}' on {trade_date.isoformat()}."
    )


def build_nse_official_circulars_bundle(
    *,
    dataset_version: str = "nse-circulars-2022-2026-v1",
    source_identifier: str = "nse_official_circulars_bundle",
    include_phase134_lot_updates: bool = False,
) -> dict[str, Any]:
    """Construct canonical JSON circular reference bundle verified from 13 NSE PDFs."""
    prov_stub = {"source": source_identifier, "data_origin": "EXCHANGE_SETTLEMENT"}
    holidays_payload = [
        {
            "calendar_date": h_dt.isoformat(),
            "is_trading_day": False,
            "reason": reason,
            "known_as_of_utc": known_iso,
        }
        for h_dt, reason, known_iso in NSE_OFFICIAL_HOLIDAYS_2024_2026
    ]
    exp_rules_payload = [
        {
            "rule_id": "NSE_WEEKLY_THU_PRE_FAOP68685",
            "effective_from_date": "2020-01-01",
            "effective_to_date": "2025-08-28",
            "expiry_cadence": "WEEKLY",
            "target_weekday": 3,
            "holiday_shift": "PREVIOUS_TRADING_DAY",
            "description": "Pre-FAOP/68685 weekly NIFTY expiry on Thursday.",
        },
        {
            "rule_id": "NSE_WEEKLY_TUE_FAOP68685",
            "effective_from_date": "2025-08-29",
            "effective_to_date": None,
            "expiry_cadence": "WEEKLY",
            "target_weekday": 1,
            "holiday_shift": "PREVIOUS_TRADING_DAY",
            "description": "NSE/FAOP/68685 weekly NIFTY expiry shifted to Tuesday.",
        },
        {
            "rule_id": "NSE_MONTHLY_THU_PRE_FAOP68685",
            "effective_from_date": "2020-01-01",
            "effective_to_date": "2025-08-28",
            "expiry_cadence": "MONTHLY",
            "target_weekday": 3,
            "holiday_shift": "PREVIOUS_TRADING_DAY",
            "description": "Pre-FAOP/68685 monthly equity/index expiry on last Thursday.",
        },
        {
            "rule_id": "NSE_MONTHLY_TUE_FAOP68685",
            "effective_from_date": "2025-08-29",
            "effective_to_date": None,
            "expiry_cadence": "MONTHLY",
            "target_weekday": 1,
            "holiday_shift": "PREVIOUS_TRADING_DAY",
            "description": "NSE/FAOP/68685 monthly equity/index expiry shifted to last Tuesday.",
        },
    ]

    expiry_schedules = [
        {
            "schedule_record_id": f"EXP_{sym}_PRE_68685",
            "underlying_symbol": sym,
            "rule": exp_rules_payload[0 if sym == "NIFTY" else 2],
            "circular_reference": (
                "NSE Consolidated Contract Spec & NSE/FAOP/68685 (up to 2025-08-28)"
            ),
            "known_as_of_utc": "2022-01-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        }
        for sym in DEFAULT_PHASE133_TARGET_UNDERLYINGS
    ] + [
        {
            "schedule_record_id": f"EXP_{sym}_POST_68685",
            "underlying_symbol": sym,
            "rule": exp_rules_payload[1 if sym == "NIFTY" else 3],
            "circular_reference": "NSE/FAOP/68685 & NSE/FAOP/68747 (Tuesday expiry eff 2025-08-29)",
            "known_as_of_utc": "2025-06-23T12:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        }
        for sym in DEFAULT_PHASE133_TARGET_UNDERLYINGS
    ]

    calendars = [
        {
            "record_id": "CAL_NSE_NFO_2024_2026_CIRCULARS",
            "calendar_id": "NSE_NFO_PHASE133_2022_2026",
            "holidays": holidays_payload,
            "expiry_rules": exp_rules_payload,
            "is_authoritative_exchange_calendar": False,
            "circular_reference": "NSE/CMTR/59722, CMTR/61518, CMTR/65587, CMTR/71775 + FAOP/68685",
            "known_as_of_utc": "2025-12-12T12:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        }
    ]

    corporate_actions = [
        {
            "action": {
                "corporate_action_id": "CA_RELIANCE_BONUS_1_1_20241028",
                "underlying_id": "NSE:EQ:RELIANCE",
                "action_type": "BONUS",
                "ex_date": "2024-10-28",
                "announcement_available_at_utc": "2024-10-18T13:00:00Z",
                "effective_from_utc": "2024-10-28T03:45:00Z",
                "price_adjustment_factor": "0.5",
                "strike_adjustment_factor": "0.5",
                "multiplier_adjustment_factor": "2",
                "source": source_identifier,
            },
            "record_date": "2024-10-28",
            "remarks": (
                "NSE/FAOP/64621 RELIANCE 1:1 Bonus (Factor 2; strikes halved; lot 250 -> 500)."
            ),
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        }
    ]

    # NSE Options fee schedules verified from FA64232, FATAX56235, FATAX63809, FATAX73524
    fee_schedules = [
        {
            "schedule_id": "NSE_FO_OPT_REGIME_2022_2023Q1",
            "jurisdiction": "IN",
            "exchange": "NSE",
            "segment": "FO",
            "currency": "INR",
            "effective_from_date": "2022-01-01",
            "effective_to_date": "2023-03-31",
            "authoritative_source_references": [
                "NSE/FATAX/43604 (STT pre-Apr 2023 options sell 0.05%, exercise 0.125%)",
                "SEBI/HO/MRD/TPD-1/P/CIR/2024/92 prior slab framework (~Rs 50/lakh)",
            ],
            "exchange_txn_rate_on_premium": "0.0005",
            "stt_sell_rate_on_premium": "0.0005",
            "stt_exercise_rate_on_settlement": "0.00125",
            "sebi_turnover_rate": "0.000001",
            "stamp_duty_buy_rate_on_premium": "0.00003",
            "gst_rate": "0.18",
            "strict_require_all_components": False,
            "dataset_version": dataset_version,
            "metadata": {"regime": "pre_apr2023_stt_0.05pct_slab_exchange_fee"},
        },
        {
            "schedule_id": "NSE_FO_OPT_REGIME_2023APR_2024SEP",
            "jurisdiction": "IN",
            "exchange": "NSE",
            "segment": "FO",
            "currency": "INR",
            "effective_from_date": "2023-04-01",
            "effective_to_date": "2024-09-30",
            "authoritative_source_references": [
                "NSE/FATAX/56235 (Finance Act 2023 STT eff Apr 1 2023: options sell 0.0625%)",
                "NSE/FATAX/63809 comparative prior column confirming 0.0625% sell & 0.125% exer",
            ],
            "exchange_txn_rate_on_premium": "0.0005",
            "stt_sell_rate_on_premium": "0.000625",
            "stt_exercise_rate_on_settlement": "0.00125",
            "sebi_turnover_rate": "0.000001",
            "stamp_duty_buy_rate_on_premium": "0.00003",
            "gst_rate": "0.18",
            "strict_require_all_components": False,
            "dataset_version": dataset_version,
            "metadata": {"regime": "fatax56235_apr2023_to_sep2024_stt_0.0625pct"},
        },
        {
            "schedule_id": "NSE_FO_OPT_REGIME_2024OCT_2026MAR",
            "jurisdiction": "IN",
            "exchange": "NSE",
            "segment": "FO",
            "currency": "INR",
            "effective_from_date": "2024-10-01",
            "effective_to_date": "2026-03-31",
            "authoritative_source_references": [
                "NSE/FA/64232 (True-to-Label eff Oct 1 2024: Rs 35.03/lakh = 0.0003503)",
                "NSE/FATAX/63809 (Finance Act 2024 STT eff Oct 1 2024: sell 0.10%, exer 0.125%)",
            ],
            "exchange_txn_rate_on_premium": "0.0003503",
            "stt_sell_rate_on_premium": "0.0010",
            "stt_exercise_rate_on_settlement": "0.00125",
            "sebi_turnover_rate": "0.000001",
            "stamp_duty_buy_rate_on_premium": "0.00003",
            "gst_rate": "0.18",
            "strict_require_all_components": False,
            "dataset_version": dataset_version,
            "metadata": {"regime": "fa64232_plus_fatax63809_oct2024_to_mar2026"},
        },
        {
            "schedule_id": "NSE_FO_OPT_REGIME_2026APR_ONWARD",
            "jurisdiction": "IN",
            "exchange": "NSE",
            "segment": "FO",
            "currency": "INR",
            "effective_from_date": "2026-04-01",
            "effective_to_date": None,
            "authoritative_source_references": [
                "NSE/FA/64232 (True-to-Label exchange txn charge Rs 35.03/lakh = 0.0003503)",
                "NSE/FATAX/73524 (Finance Act 2026 STT eff Apr 1 2026: sell 0.15%, exer 0.15%)",
            ],
            "exchange_txn_rate_on_premium": "0.0003503",
            "stt_sell_rate_on_premium": "0.0015",
            "stt_exercise_rate_on_settlement": "0.0015",
            "sebi_turnover_rate": "0.000001",
            "stamp_duty_buy_rate_on_premium": "0.00003",
            "gst_rate": "0.18",
            "strict_require_all_components": False,
            "dataset_version": dataset_version,
            "metadata": {"regime": "fatax73524_apr2026_onward_stt_0.15pct"},
        },
    ]

    # Effective-dated historical lot size milestones (2022-2026)
    lot_sizes: list[dict[str, Any]] = [
        {
            "lot_record_id": "LOT_NIFTY_2022_2024Q1_50",
            "underlying_symbol": "NIFTY",
            "lot_size": "50",
            "effective_from_date": "2022-01-01",
            "effective_to_date": "2024-04-25",
            "applies_to_existing_contracts": True,
            "circular_reference": "Pre-Apr-2024 NIFTY historical lot size baseline (50)",
            "available_at_utc": "2022-01-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_NIFTY_2024APR_NOV_25",
            "underlying_symbol": "NIFTY",
            "lot_size": "25",
            "effective_from_date": "2024-04-26",
            "effective_to_date": "2024-11-19",
            "applies_to_existing_contracts": True,
            "circular_reference": "Apr 2024 NIFTY revision (50 -> 25)",
            "available_at_utc": "2024-04-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_NIFTY_FAOP64625_75",
            "underlying_symbol": "NIFTY",
            "lot_size": "75",
            "effective_from_date": "2024-11-20",
            "effective_to_date": "2025-10-28",
            "applies_to_existing_contracts": False,
            "circular_reference": "NSE/FAOP/64625 (NIFTY 25 -> 75 eff Nov 20 2024 new contracts)",
            "available_at_utc": "2024-10-18T13:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_NIFTY_FAOP70616_65",
            "underlying_symbol": "NIFTY",
            "lot_size": "65",
            "effective_from_date": "2025-10-29",
            "effective_to_date": None,
            "applies_to_existing_contracts": False,
            "circular_reference": (
                "NSE/FAOP/70616 (NIFTY 75 -> 65 eff Oct 28 2025 EOD / Dec 30 2025 quarterly)"
            ),
            "available_at_utc": "2025-10-03T13:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_BANKNIFTY_2022_2023H1_25",
            "underlying_symbol": "BANKNIFTY",
            "lot_size": "25",
            "effective_from_date": "2022-01-01",
            "effective_to_date": "2023-06-30",
            "applies_to_existing_contracts": False,
            "circular_reference": "Pre-Jul-2023 BANKNIFTY baseline (25)",
            "available_at_utc": "2022-01-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_BANKNIFTY_2023JUL_2024NOV_15",
            "underlying_symbol": "BANKNIFTY",
            "lot_size": "15",
            "effective_from_date": "2023-07-01",
            "effective_to_date": "2024-11-19",
            "applies_to_existing_contracts": False,
            "circular_reference": "Jul 2023 BANKNIFTY revision (25 -> 15)",
            "available_at_utc": "2023-06-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_BANKNIFTY_FAOP64625_30",
            "underlying_symbol": "BANKNIFTY",
            "lot_size": "30",
            "effective_from_date": "2024-11-20",
            "effective_to_date": "2025-04-24",
            "applies_to_existing_contracts": False,
            "circular_reference": "NSE/FAOP/64625 (BANKNIFTY 15 -> 30)",
            "available_at_utc": "2024-10-18T13:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_BANKNIFTY_2025MID_35",
            "underlying_symbol": "BANKNIFTY",
            "lot_size": "35",
            "effective_from_date": "2025-04-25",
            "effective_to_date": "2025-10-28",
            "applies_to_existing_contracts": False,
            "circular_reference": "2025 BANKNIFTY periodic lot revision (30 -> 35)",
            "available_at_utc": "2025-04-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_BANKNIFTY_FAOP70616_30",
            "underlying_symbol": "BANKNIFTY",
            "lot_size": "30",
            "effective_from_date": "2025-10-29",
            "effective_to_date": None,
            "applies_to_existing_contracts": False,
            "circular_reference": (
                "NSE/FAOP/70616 (BANKNIFTY 35 -> 30 eff Oct 28 2025 EOD / Dec 30 2025 quarterly)"
            ),
            "available_at_utc": "2025-10-03T13:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_FINNIFTY_2022_2024JUL_40",
            "underlying_symbol": "FINNIFTY",
            "lot_size": "40",
            "effective_from_date": "2022-01-01",
            "effective_to_date": "2024-07-23",
            "applies_to_existing_contracts": False,
            "circular_reference": "Pre-Jul-2024 FINNIFTY baseline (40)",
            "available_at_utc": "2022-01-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_FINNIFTY_2024JUL_NOV_25",
            "underlying_symbol": "FINNIFTY",
            "lot_size": "25",
            "effective_from_date": "2024-07-24",
            "effective_to_date": "2024-11-19",
            "applies_to_existing_contracts": False,
            "circular_reference": "Jul 2024 FINNIFTY revision (40 -> 25)",
            "available_at_utc": "2024-07-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_FINNIFTY_FAOP64625_65",
            "underlying_symbol": "FINNIFTY",
            "lot_size": "65",
            "effective_from_date": "2024-11-20",
            "effective_to_date": "2025-10-28",
            "applies_to_existing_contracts": False,
            "circular_reference": "NSE/FAOP/64625 (FINNIFTY 25 -> 65)",
            "available_at_utc": "2024-10-18T13:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_FINNIFTY_FAOP70616_60",
            "underlying_symbol": "FINNIFTY",
            "lot_size": "60",
            "effective_from_date": "2025-10-29",
            "effective_to_date": None,
            "applies_to_existing_contracts": False,
            "circular_reference": "NSE/FAOP/70616 (FINNIFTY 65 -> 60)",
            "available_at_utc": "2025-10-03T13:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_RELIANCE_PRE_BONUS_250",
            "underlying_symbol": "RELIANCE",
            "lot_size": "250",
            "effective_from_date": "2022-01-01",
            "effective_to_date": "2024-10-27",
            "applies_to_existing_contracts": True,
            "circular_reference": "Pre-FAOP/64621 RELIANCE baseline lot size 250",
            "available_at_utc": "2022-01-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_RELIANCE_FAOP64621_500",
            "underlying_symbol": "RELIANCE",
            "lot_size": "500",
            "effective_from_date": "2024-10-28",
            "effective_to_date": None,
            "applies_to_existing_contracts": True,
            "circular_reference": "NSE/FAOP/64621 RELIANCE 1:1 bonus revised lot size 250 -> 500",
            "available_at_utc": "2024-10-18T13:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_TCS_2022_150",
            "underlying_symbol": "TCS",
            "lot_size": "150",
            "effective_from_date": "2022-01-01",
            "effective_to_date": "2023-02-28",
            "applies_to_existing_contracts": False,
            "circular_reference": "Pre-Mar-2023 TCS historical lot size 150",
            "available_at_utc": "2022-01-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_TCS_2023_2026_175",
            "underlying_symbol": "TCS",
            "lot_size": "175",
            "effective_from_date": "2023-03-01",
            "effective_to_date": "2026-09-30" if include_phase134_lot_updates else "2026-12-27",
            "applies_to_existing_contracts": False,
            "circular_reference": "TCS historical lot size series 2023-2026 (175)",
            "available_at_utc": "2023-03-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        *(
            [
                {
                    "lot_record_id": "LOT_TCS_2026Q4_225",
                    "underlying_symbol": "TCS",
                    "lot_size": "225",
                    "effective_from_date": "2026-10-01",
                    "effective_to_date": "2026-12-27",
                    "applies_to_existing_contracts": False,
                    "circular_reference": (
                        "TCS Q4 2026 UDiFF Bhavcopy & fo_mktlots DEC-26 contract lot size (225)"
                    ),
                    "available_at_utc": "2026-10-01T00:00:00Z",
                    "provenance": prov_stub,
                    "dataset_version": dataset_version,
                }
            ]
            if include_phase134_lot_updates
            else []
        ),
        {
            "lot_record_id": "LOT_INFY_2022_300",
            "underlying_symbol": "INFY",
            "lot_size": "300",
            "effective_from_date": "2022-01-01",
            "effective_to_date": "2023-02-28",
            "applies_to_existing_contracts": False,
            "circular_reference": "Pre-Mar-2023 INFY historical lot size 300",
            "available_at_utc": "2022-01-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_INFY_2023_2026_400",
            "underlying_symbol": "INFY",
            "lot_size": "400",
            "effective_from_date": "2023-03-01",
            "effective_to_date": "2026-12-27",
            "applies_to_existing_contracts": False,
            "circular_reference": "INFY historical lot size series 2023-2026 (400)",
            "available_at_utc": "2023-03-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_HDFCBANK_2022_2025AUG_550",
            "underlying_symbol": "HDFCBANK",
            "lot_size": "550",
            "effective_from_date": "2022-01-01",
            "effective_to_date": "2025-08-25",
            "applies_to_existing_contracts": False,
            "circular_reference": "HDFCBANK historical lot size baseline (550)",
            "available_at_utc": "2022-01-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_HDFCBANK_2025AUG_OCT_1100",
            "underlying_symbol": "HDFCBANK",
            "lot_size": "1100",
            "effective_from_date": "2025-08-26",
            "effective_to_date": "2025-10-29",
            "applies_to_existing_contracts": True,
            "circular_reference": "HDFCBANK 2025 bonus lot adjustment (550 -> 1100)",
            "available_at_utc": "2025-08-01T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        {
            "lot_record_id": "LOT_HDFCBANK_2025NOV_2026_550",
            "underlying_symbol": "HDFCBANK",
            "lot_size": "550",
            "effective_from_date": "2025-10-30",
            "effective_to_date": "2026-09-30" if include_phase134_lot_updates else "2026-12-27",
            "applies_to_existing_contracts": False,
            "circular_reference": "HDFCBANK post-bonus lot normalization (550)",
            "available_at_utc": "2025-10-30T00:00:00Z",
            "provenance": prov_stub,
            "dataset_version": dataset_version,
        },
        *(
            [
                {
                    "lot_record_id": "LOT_HDFCBANK_2026Q4_650",
                    "underlying_symbol": "HDFCBANK",
                    "lot_size": "650",
                    "effective_from_date": "2026-10-01",
                    "effective_to_date": "2026-12-27",
                    "applies_to_existing_contracts": False,
                    "circular_reference": (
                        "HDFCBANK Q4 2026 UDiFF Bhavcopy & fo_mktlots DEC-26 "
                        "contract lot size (650)"
                    ),
                    "available_at_utc": "2026-10-01T00:00:00Z",
                    "provenance": prov_stub,
                    "dataset_version": dataset_version,
                }
            ]
            if include_phase134_lot_updates
            else []
        ),
    ]
    return {
        "lot_sizes": lot_sizes,
        "expiry_schedules": expiry_schedules,
        "calendars": calendars,
        "corporate_actions": corporate_actions,
        "fee_schedules": fee_schedules,
    }


def _eod_available_utc(trade_date: date) -> datetime:
    return datetime.combine(trade_date, _DEFAULT_EOD_AVAIL_IST, tzinfo=_IST).astimezone(UTC)


def _run_nse_integration(
    *,
    sources_dir: str | Path,
    store_dir: str | Path,
    target_underlyings: Sequence[str],
    target_index_names: Sequence[str],
    include_upstox_bod: bool,
    max_trade_dates: int | None,
    selected_trade_dates: Sequence[date] | None,
    include_expansion_manifest: bool,
    continuous_window_start: date | None,
    continuous_window_end: date | None,
) -> dict[str, Any]:
    """Execute deterministic multi-year NSE + optional Phase 13.4 expansion ingestion."""
    safe_sources = validate_safe_file_path(sources_dir)
    manifest_json_path = safe_sources / "manifests" / "nse_acquisition_manifest.json"
    if not manifest_json_path.exists():
        raise FoundationValidationError(
            f"NSE acquisition manifest does not exist: '{manifest_json_path}'."
        )
    raw_meta = json.loads(manifest_json_path.read_text(encoding="utf-8"))
    files_list: list[dict[str, Any]] = list(raw_meta.get("files", ()))

    exp_meta: dict[str, Any] | None = None
    if include_expansion_manifest:
        exp_json_path = safe_sources / "manifests" / "nse_phase134_expansion_manifest.json"
        if not exp_json_path.exists():
            raise FoundationValidationError(
                f"Phase 13.4 expansion manifest does not exist: '{exp_json_path}'."
            )
        exp_meta = json.loads(exp_json_path.read_text(encoding="utf-8"))
        files_list.extend(list(exp_meta.get("files", ())))

    repo = HistoricalFoundationRepository(store_dir)
    # Build preliminary calendar before loading optional holiday_master JSON from disk
    cal = (
        build_nse_phase134_calendar()
        if include_expansion_manifest
        else build_nse_phase133_calendar()
    )

    ref_targets = tuple(
        sorted(
            set(DEFAULT_PHASE133_TARGET_UNDERLYINGS)
            | {s.strip().upper() for s in target_underlyings if s.strip()}
        )
    )
    ref_indexes = tuple(
        sorted(
            set(DEFAULT_PHASE133_INDEX_NAMES) | {s.strip() for s in target_index_names if s.strip()}
        )
    )

    acquired_records: list[AcquisitionSourceRecord] = []
    fo_mktlots_item: dict[str, Any] | None = None
    eq_master_item: dict[str, Any] | None = None
    upstox_bod_item: dict[str, Any] | None = None
    holiday_master_item: dict[str, Any] | None = None
    corp_actions_item: dict[str, Any] | None = None
    cm_items: dict[date, dict[str, Any]] = {}
    fo_items: dict[date, dict[str, Any]] = {}
    idx_items: dict[date, dict[str, Any]] = {}
    rbi_wss_items: list[dict[str, Any]] = []
    pdf_items: list[dict[str, Any]] = []

    for item in files_list:
        rel = str(item["relative_path"])
        cat = str(item["category"])
        fpath = safe_sources / rel
        if not fpath.exists():
            raise FoundationValidationError(f"Manifest artifact missing on disk: '{fpath}'.")
        sha = str(item["sha256"])
        size = int(item["byte_size"])
        dl_ts = datetime.fromisoformat(str(item["downloaded_at_utc"]))
        pub_dt = (
            date.fromisoformat(str(item["publication_date"]))
            if item.get("publication_date")
            else None
        )
        t_dt = date.fromisoformat(str(item["trade_date"])) if item.get("trade_date") else None

        if rel.endswith("fo_mktlots.csv"):
            fo_mktlots_item = item
            kind = FoundationDatasetKind.LOT_SIZE_HISTORY
            fmt = SourceFormatKind.NSE_FO_MKTLOTS_CSV
        elif rel.endswith("EQUITY_L.csv"):
            eq_master_item = item
            kind = FoundationDatasetKind.INSTRUMENT_MASTER
            fmt = SourceFormatKind.NSE_EQUITY_MASTER_CSV
        elif rel.endswith("nse_holiday_master_2026.json"):
            holiday_master_item = item
            kind = FoundationDatasetKind.TRADING_CALENDAR
            fmt = SourceFormatKind.NSE_HOLIDAY_MASTER_JSON
        elif rel.endswith("nse_corporate_actions_2022_2026.json"):
            corp_actions_item = item
            kind = FoundationDatasetKind.CORPORATE_ACTION
            fmt = SourceFormatKind.NSE_CORPORATE_ACTIONS_JSON
        elif cat == "rates_rbi_wss" and pub_dt is not None:
            rbi_wss_items.append(item)
            kind = FoundationDatasetKind.RISK_FREE_RATE
            fmt = SourceFormatKind.RBI_WSS_RATES_HTML
        elif rel.endswith(".pdf"):
            pdf_items.append(item)
            if "FATAX" in rel or "FA64232" in rel:
                kind = FoundationDatasetKind.TRANSACTION_FEE_SCHEDULE
            elif "CMTR" in rel:
                kind = FoundationDatasetKind.TRADING_CALENDAR
            elif "64621" in rel:
                kind = FoundationDatasetKind.CORPORATE_ACTION
            elif "68685" in rel or "68747" in rel:
                kind = FoundationDatasetKind.EXPIRY_SCHEDULE
            else:
                kind = FoundationDatasetKind.LOT_SIZE_HISTORY
            fmt = SourceFormatKind.NSE_CIRCULAR_PDF
        elif rel.endswith("NSE.json.gz"):
            upstox_bod_item = item
            kind = FoundationDatasetKind.INSTRUMENT_MASTER
            fmt = SourceFormatKind.UPSTOX_BOD_JSON
        elif cat == "fo_bhavcopy" and t_dt is not None:
            fo_items[t_dt] = item
            kind = FoundationDatasetKind.DERIVATIVES_BHAVCOPY
            fmt = (
                SourceFormatKind.NSE_FO_LEGACY_CSV
                if item.get("format") == "legacy"
                else SourceFormatKind.NSE_FO_UDIFF_CSV
            )
        elif cat == "cm_bhavcopy" and t_dt is not None:
            cm_items[t_dt] = item
            kind = FoundationDatasetKind.EQUITY_INDEX_EOD
            fmt = (
                SourceFormatKind.NSE_CM_EOD_LEGACY_CSV
                if item.get("format") == "legacy"
                else SourceFormatKind.NSE_CM_EOD_UDIFF_CSV
            )
        elif cat == "indices_vix" and t_dt is not None:
            idx_items[t_dt] = item
            kind = FoundationDatasetKind.INDIA_VIX
            fmt = SourceFormatKind.NSE_INDICES_DAILY_CSV
        else:
            continue

        if fmt == SourceFormatKind.UPSTOX_BOD_JSON:
            lic = "Upstox public instruments archive (BOD snapshot metadata)"
        elif fmt == SourceFormatKind.RBI_WSS_RATES_HTML:
            lic = (
                "Official RBI Weekly Statistical Supplement public release "
                "(research & attribution per RBI terms)"
            )
        else:
            lic = (
                "Official NSE public archive / circular (research & non-commercial "
                "internal use per NSE ToS)"
            )
        acquired_records.append(
            AcquisitionSourceRecord(
                source_id=f"src_{rel.replace('/', '_').replace('.', '_')[:64]}",
                dataset_kind=kind,
                source_format=fmt,
                access_status=AcquisitionAccessStatus.ACQUIRED_OFFICIAL,
                source_name=str(item.get("description") or item.get("note") or Path(rel).name)[
                    :120
                ],
                source_url=str(item["url"]),
                relative_path=rel,
                sha256=sha,
                byte_size=size,
                downloaded_at_utc=dl_ts,
                publication_date=pub_dt or t_dt,
                effective_from_date=t_dt or pub_dt,
                licensing_conditions=lic,
                notes=str(item.get("note")) if item.get("note") else None,
            )
        )

    hm_overrides_count = 0
    if include_expansion_manifest and holiday_master_item is not None:
        hm_path = safe_sources / str(holiday_master_item["relative_path"])
        hm_dl = datetime.fromisoformat(str(holiday_master_item["downloaded_at_utc"]))
        hm_man = SourceManifest(
            manifest_id="man_nse_holiday_master_2026",
            dataset_kind=FoundationDatasetKind.TRADING_CALENDAR,
            source_format=SourceFormatKind.NSE_HOLIDAY_MASTER_JSON,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            source_identifier="nse_holiday_master",
            dataset_version="nse-holidays-2026-v1",
            raw_relative_path=str(holiday_master_item["relative_path"]),
            raw_sha256=str(holiday_master_item["sha256"]),
            byte_size=int(holiday_master_item["byte_size"]),
            retrieved_at_utc=hm_dl,
            available_at_utc=datetime(2026, 12, 29, 13, 0, tzinfo=UTC),
            data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
            circular_or_doc_reference=str(holiday_master_item["url"]),
        )
        repo.raw_archive.seal_file(hm_path, manifest=hm_man)
        repo.foundation_store.save_source_manifest(hm_man)
        cal = build_nse_phase134_calendar(holiday_master_manifest=(hm_path, hm_man))
        hm_overrides = parse_nse_holiday_master_adapter(hm_path, manifest=hm_man)
        hm_overrides_count = len(hm_overrides)
        repo.foundation_store.save_trading_calendars(
            [
                TradingSessionCalendarRecord(
                    record_id="CAL_NSE_HOLIDAY_MASTER_2026",
                    calendar=cal,
                    circular_reference=(
                        "NSE holiday-master 2026 (incl. Jan 15 election & Nov 8 Muhurat)"
                    ),
                    known_as_of_utc=datetime(2026, 12, 29, 13, 0, tzinfo=UTC),
                    provenance=HistoricalDataProvenance(
                        source=hm_man.source_identifier,
                        data_origin=hm_man.data_origin,
                        dataset_id=hm_man.dataset_version,
                        raw_checksum_sha256=hm_man.raw_sha256,
                    ),
                    dataset_version="nse-holidays-2026-v1",
                )
            ]
        )

    pipeline = FoundationIngestionPipeline(
        repo,
        conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP,
        quality_policy=QualityPolicyConfig(reject_zero_price_options=False),
        calendar=cal,
    )

    # 1. Ingest fo_mktlots.csv snapshot
    lot_sizes_outcome: FoundationIngestionOutcome | None = None
    if fo_mktlots_item is not None:
        mkt_path = safe_sources / str(fo_mktlots_item["relative_path"])
        mkt_man = SourceManifest(
            manifest_id="man_nse_fo_mktlots_20261228",
            dataset_kind=FoundationDatasetKind.LOT_SIZE_HISTORY,
            source_format=SourceFormatKind.NSE_FO_MKTLOTS_CSV,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            source_identifier="nse_fo_mktlots",
            dataset_version="nse-mktlots-20261228-v1",
            raw_relative_path=str(fo_mktlots_item["relative_path"]),
            raw_sha256=str(fo_mktlots_item["sha256"]),
            byte_size=int(fo_mktlots_item["byte_size"]),
            retrieved_at_utc=datetime.fromisoformat(str(fo_mktlots_item["downloaded_at_utc"])),
            available_at_utc=datetime(2026, 12, 28, 3, 45, tzinfo=UTC),
            data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
            circular_or_doc_reference="https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv",
        )
        lot_sizes_outcome, _ = pipeline.ingest_nse_fo_mktlots_file(
            mkt_path,
            manifest=mkt_man,
            effective_from_date=date(2026, 12, 28),
            circular_reference="NSE fo_mktlots.csv snapshot 2026-12-28",
            filter_symbols=ref_targets,
        )

    # 2. Ingest NSE circular bundle (holidays, FAOP68685, FAOP64621, FA64232/FATAX fees, lots)
    circ_ver = (
        "nse-circulars-2022-2026-v2" if include_expansion_manifest else "nse-circulars-2022-2026-v1"
    )
    circ_man_id = (
        "man_nse_circulars_2022_2026_v2"
        if include_expansion_manifest
        else "man_nse_circulars_2022_2026_v1"
    )
    circ_bundle = build_nse_official_circulars_bundle(
        dataset_version=circ_ver,
        include_phase134_lot_updates=include_expansion_manifest,
    )

    circ_bytes = canonical_json_dumps(circ_bundle).encode("utf-8")
    circ_man = SourceManifest(
        manifest_id=circ_man_id,
        dataset_kind=FoundationDatasetKind.TRANSACTION_FEE_SCHEDULE,
        source_format=SourceFormatKind.CANONICAL_JSON_BUNDLE,
        support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
        source_identifier="nse_official_circulars_bundle",
        dataset_version=circ_ver,
        raw_relative_path="reference/nse_official_circulars_bundle.json",
        raw_sha256=compute_bytes_sha256(circ_bytes),
        byte_size=len(circ_bytes),
        retrieved_at_utc=datetime(2026, 12, 28, 23, 59, tzinfo=UTC),
        available_at_utc=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
        circular_or_doc_reference=(
            "NSE/CMTR/59722,61518,65587,71775; NSE/FAOP/64621,64625,68685,68747,70616; "
            "NSE/FA/64232; NSE/FATAX/56235,63809,73524"
        ),
    )
    circulars_outcome, _ = pipeline.ingest_circular_reference_bundle(
        circ_bundle,
        manifest=circ_man,
    )

    eq_targets = tuple(s for s in target_underlyings if s not in _FO_SYMBOL_TO_INDEX_ID)
    eq_ref_targets = tuple(s for s in ref_targets if s not in _FO_SYMBOL_TO_INDEX_ID)

    # 2b. Ingest NSE EQUITY_L.csv listed equity master for reference targets
    equity_master_outcome: FoundationIngestionOutcome | None = None
    if eq_master_item is not None and eq_ref_targets:
        eqm_path = safe_sources / str(eq_master_item["relative_path"])
        eqm_man = SourceManifest(
            manifest_id="man_nse_equity_l_20261228",
            dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
            source_format=SourceFormatKind.NSE_EQUITY_MASTER_CSV,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            source_identifier="nse_equity_l_master",
            dataset_version="nse-eql-20261228-v1",
            raw_relative_path=str(eq_master_item["relative_path"]),
            raw_sha256=str(eq_master_item["sha256"]),
            byte_size=int(eq_master_item["byte_size"]),
            retrieved_at_utc=datetime.fromisoformat(str(eq_master_item["downloaded_at_utc"])),
            available_at_utc=datetime(2026, 12, 28, 3, 45, tzinfo=UTC),
            data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
            circular_or_doc_reference=str(eq_master_item["url"]),
        )
        equity_master_outcome, _ = pipeline.ingest_nse_equity_master_file(
            eqm_path,
            manifest=eqm_man,
            filter_symbols=eq_ref_targets,
        )

    # 3. Optional Upstox public BOD Instrument Master ingestion
    upstox_bod_outcome: FoundationIngestionOutcome | None = None
    if include_upstox_bod and upstox_bod_item is not None:
        bod_path = safe_sources / str(upstox_bod_item["relative_path"])
        bod_man = SourceManifest(
            manifest_id="man_upstox_bod_nse_20261228",
            dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
            source_format=SourceFormatKind.UPSTOX_BOD_JSON,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            source_identifier="upstox_public_bod_nse",
            dataset_version="upstox-bod-20261228-v1",
            raw_relative_path=str(upstox_bod_item["relative_path"]),
            raw_sha256=str(upstox_bod_item["sha256"]),
            byte_size=int(upstox_bod_item["byte_size"]),
            retrieved_at_utc=datetime.fromisoformat(str(upstox_bod_item["downloaded_at_utc"])),
            available_at_utc=datetime(2026, 12, 28, 3, 0, tzinfo=UTC),
            data_origin=DataOrigin.OBSERVED,
            circular_or_doc_reference=str(upstox_bod_item["url"]),
        )
        upstox_bod_outcome, _ = pipeline.ingest_upstox_bod_instruments(
            bod_path,
            manifest=bod_man,
            effective_from_utc=datetime(2026, 12, 28, 3, 0, tzinfo=UTC),
            reference_date=date(2026, 12, 28),
            filter_underlyings=(*ref_targets, *ref_indexes),
        )

    # 4. Ingest aligned trading dates (CM Equity + Index EOD + India VIX + F&O Bhavcopy)
    ordered_dates = sorted(fo_items.keys())
    if selected_trade_dates is not None:
        sel_set = set(selected_trade_dates)
        ordered_dates = [d for d in ordered_dates if d in sel_set]
    if max_trade_dates is not None:
        ordered_dates = ordered_dates[:max_trade_dates]

    cm_outcomes: list[FoundationIngestionOutcome] = []
    idx_outcomes: list[FoundationIngestionOutcome] = []
    vix_outcomes: list[FoundationIngestionOutcome] = []
    bhav_outcomes: list[FoundationIngestionOutcome] = []
    known_revisions: dict[
        tuple[str, date, OptionType, Decimal], list[HistoricalOptionContract]
    ] = {}

    # Hydrate existing contracts from repository so incremental runs chain revisions causally
    for sym in target_underlyings:
        u_id = _FO_SYMBOL_TO_INDEX_ID.get(sym, f"NSE:EQ:{sym}")
        idx_uid = f"NSE:INDEX:{sym}"
        for cand_uid in dict.fromkeys((u_id, idx_uid)):
            page_limit = 10_000
            offset = 0
            while True:
                batch = repo.query_option_contracts(
                    HistoricalQueryFilter(underlying_id=cand_uid, limit=page_limit, offset=offset)
                )
                for ex_c in batch:
                    ex_key = (
                        sym.upper(),
                        ex_c.expiration_date,
                        ex_c.option_type,
                        ex_c.strike_price.normalize(),
                    )
                    revs = known_revisions.setdefault(ex_key, [])
                    if all(
                        existing.canonical_contract_id != ex_c.canonical_contract_id
                        for existing in revs
                    ):
                        revs.append(ex_c)
                        revs.sort(
                            key=lambda item: (
                                item.instrument.effective_from_utc,
                                item.canonical_contract_id,
                            )
                        )
                if len(batch) < page_limit:
                    break
                offset += len(batch)

    for date_idx, td in enumerate(ordered_dates):
        is_last_date = date_idx == len(ordered_dates) - 1
        dt_tag = td.strftime("%Y%m%d")
        avail_utc = _eod_available_utc(td)
        und_lookup: dict[tuple[str, date], HistoricalUnderlyingObservation] = {}

        # 4a. CM Equity EOD
        if td in cm_items and eq_targets:
            ci = cm_items[td]
            c_fmt = (
                SourceFormatKind.NSE_CM_EOD_LEGACY_CSV
                if ci.get("format") == "legacy"
                else SourceFormatKind.NSE_CM_EOD_UDIFF_CSV
            )
            c_man = SourceManifest(
                manifest_id=f"man_cm_eod_{dt_tag}",
                dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
                source_format=c_fmt,
                support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
                source_identifier="nse_cm_bhavcopy",
                dataset_version=f"nse-cm-{dt_tag}-v1",
                raw_relative_path=str(ci["relative_path"]),
                raw_sha256=str(ci["sha256"]),
                byte_size=int(ci["byte_size"]),
                retrieved_at_utc=datetime.fromisoformat(str(ci["downloaded_at_utc"])),
                available_at_utc=avail_utc,
                data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
                circular_or_doc_reference=str(ci["url"]),
            )
            cm_out = pipeline.ingest_nse_cm_eod_file(
                safe_sources / str(ci["relative_path"]),
                manifest=c_man,
                filter_symbols=eq_targets,
                filter_series=("EQ",),
                create_snapshot=False,
            )
            cm_outcomes.append(cm_out)

            # Build underlying spot observations cleanly for single stocks from CM close
            eq_rows = repo.foundation_store.query_equity_eod_records(
                clock_utc=avail_utc,
                is_adjusted=False,
                trade_date=td,
                limit=5_000,
            )
            for er in eq_rows:
                if (
                    not er.is_non_tradable_index
                    and er.observation_timestamp_utc.astimezone(_IST).date() == td
                ):
                    eq_uid = f"NSE:EQ:{er.underlying_symbol}"
                    und_lookup[(eq_uid, td)] = HistoricalUnderlyingObservation(
                        underlying_id=eq_uid,
                        price=er.close,
                        volume=er.volume,
                        currency="INR",
                        quote_timestamp_utc=er.observation_timestamp_utc,
                        observation_timestamp_utc=er.observation_timestamp_utc,
                        available_at_utc=avail_utc,
                        provenance=er.provenance,
                    )

        # 4b. NSE Indices Daily CSV (Index EOD + India VIX)
        if td in idx_items:
            ii = idx_items[td]
            idx_path = safe_sources / str(ii["relative_path"])

            vix_man = SourceManifest(
                manifest_id=f"man_india_vix_{dt_tag}",
                dataset_kind=FoundationDatasetKind.INDIA_VIX,
                source_format=SourceFormatKind.NSE_INDICES_DAILY_CSV,
                support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
                source_identifier="nse_indices_daily_vix",
                dataset_version=f"nse-vix-{dt_tag}-v1",
                raw_relative_path=str(ii["relative_path"]),
                raw_sha256=str(ii["sha256"]),
                byte_size=int(ii["byte_size"]),
                retrieved_at_utc=datetime.fromisoformat(str(ii["downloaded_at_utc"])),
                available_at_utc=avail_utc,
                data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
                circular_or_doc_reference=str(ii["url"]),
            )
            vix_outcomes.append(
                pipeline.ingest_nse_indices_daily_file(
                    idx_path,
                    manifest=vix_man,
                    target_index_names=target_index_names,
                )
            )

            idx_man = SourceManifest(
                manifest_id=f"man_nse_idx_{dt_tag}",
                dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
                source_format=SourceFormatKind.NSE_INDICES_DAILY_CSV,
                support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
                source_identifier="nse_indices_daily_eod",
                dataset_version=f"nse-idx-{dt_tag}-v1",
                raw_relative_path=str(ii["relative_path"]),
                raw_sha256=str(ii["sha256"]),
                byte_size=int(ii["byte_size"]),
                retrieved_at_utc=datetime.fromisoformat(str(ii["downloaded_at_utc"])),
                available_at_utc=avail_utc,
                data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
                circular_or_doc_reference=str(ii["url"]),
            )
            idx_out = pipeline.ingest_nse_indices_daily_file(
                idx_path,
                manifest=idx_man,
                target_index_names=target_index_names,
                create_snapshot=False,
            )
            idx_outcomes.append(idx_out)

            # Register index spots cleanly for option chain snapshot assembly
            parsed_idx = parse_nse_indices_daily_adapter(
                idx_path, manifest=idx_man, target_index_names=target_index_names
            )
            for rec in parsed_idx.index_records:
                und_lookup[(rec.canonical_instrument_id, td)] = HistoricalUnderlyingObservation(
                    underlying_id=rec.canonical_instrument_id,
                    price=rec.close,
                    volume=rec.volume,
                    currency="INR",
                    quote_timestamp_utc=rec.observation_timestamp_utc,
                    observation_timestamp_utc=rec.observation_timestamp_utc,
                    available_at_utc=avail_utc,
                    provenance=HistoricalDataProvenance(
                        source=idx_man.source_identifier,
                        data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
                        dataset_id=idx_man.dataset_version,
                        raw_checksum_sha256=idx_man.raw_sha256,
                    ),
                )

        # 4c. F&O Bhavcopy
        fi = fo_items[td]
        is_legacy = fi.get("format") == "legacy"
        fo_fmt = (
            SourceFormatKind.NSE_FO_LEGACY_CSV if is_legacy else SourceFormatKind.NSE_FO_UDIFF_CSV
        )
        fo_path = safe_sources / str(fi["relative_path"])
        fo_ver = f"nse-fo-{dt_tag}-v1"
        raw_contracts = derive_historical_contracts_from_bhavcopy(
            fo_path,
            dataset_version=fo_ver,
            filter_symbols=target_underlyings,
            lot_size_resolver=resolve_legacy_nse_lot_size if is_legacy else None,
            available_at_utc=avail_utc,
        )
        contracts: list[HistoricalOptionContract] = []
        for raw_c in raw_contracts:
            c_sym = (
                raw_c.instrument.metadata.get("underlying_symbol")
                or (raw_c.underlying_instrument_id.split(":")[-1])
            )
            c_key = (
                c_sym.upper(),
                raw_c.expiration_date,
                raw_c.option_type,
                raw_c.strike_price.normalize(),
            )
            prior_revs = [
                rev
                for rev in known_revisions.get(c_key, ())
                if rev.instrument.effective_from_utc <= avail_utc
            ]
            if not prior_revs:
                known_revisions.setdefault(c_key, []).append(raw_c)
                contracts.append(raw_c)
            else:
                prev_c = prior_revs[-1]
                if (
                    prev_c.lot_size == raw_c.lot_size
                    and prev_c.expiration_date == raw_c.expiration_date
                ):
                    contracts.append(prev_c)
                else:
                    rev_num = len(prior_revs) + 1
                    lot_str = format(raw_c.lot_size.normalize(), "f")
                    base_cid = raw_c.canonical_contract_id.rsplit(":", 1)[0]
                    rev_cid = f"{base_cid}:V{rev_num}_L{lot_str}"
                    rev_link = InstrumentRevisionLink(
                        previous_canonical_id=prev_c.canonical_contract_id,
                        corporate_action_id=f"LOT_REV_{c_sym}_{dt_tag}",
                        adjustment_factor=(raw_c.lot_size / prev_c.lot_size),
                        effective_at_utc=raw_c.instrument.effective_from_utc,
                    )
                    rev_inst = raw_c.instrument.model_copy(
                        update={
                            "canonical_instrument_id": rev_cid,
                            "revision_link": rev_link,
                        }
                    )
                    rev_con = raw_c.model_copy(update={"instrument": rev_inst})
                    revs_list = known_revisions.setdefault(c_key, [])
                    revs_list.append(rev_con)
                    revs_list.sort(
                        key=lambda item: (
                            item.instrument.effective_from_utc,
                            item.canonical_contract_id,
                        )
                    )
                    contracts.append(rev_con)
        fo_man = SourceManifest(
            manifest_id=f"man_fo_bhav_{dt_tag}",
            dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
            source_format=fo_fmt,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            source_identifier="nse_fo_bhavcopy",
            dataset_version=fo_ver,
            raw_relative_path=str(fi["relative_path"]),
            raw_sha256=str(fi["sha256"]),
            byte_size=int(fi["byte_size"]),
            retrieved_at_utc=datetime.fromisoformat(str(fi["downloaded_at_utc"])),
            available_at_utc=avail_utc,
            data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
            circular_or_doc_reference=str(fi["url"]),
        )
        bhav_out = pipeline.ingest_bhavcopy_file(
            fo_path,
            manifest=fo_man,
            contracts=contracts,
            filter_symbols=target_underlyings,
            assemble_eod_chains=True,
            underlying_observations_by_key=und_lookup,
            fail_on_quality_rejection=True,
            create_snapshot=is_last_date,
        )
        bhav_outcomes.append(bhav_out)

    # 5-7. Stage 5 Quality, Stage 6 Catalog, Stage 7 L1 Readiness
    ca_outcome: FoundationIngestionOutcome | None = None
    if include_expansion_manifest and corp_actions_item is not None and eq_ref_targets:
        ca_path = safe_sources / str(corp_actions_item["relative_path"])
        ca_dl = datetime.fromisoformat(str(corp_actions_item["downloaded_at_utc"]))
        ca_man = SourceManifest(
            manifest_id="man_nse_corporate_actions_2022_2026",
            dataset_kind=FoundationDatasetKind.CORPORATE_ACTION,
            source_format=SourceFormatKind.NSE_CORPORATE_ACTIONS_JSON,
            support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
            source_identifier="nse_corporate_actions",
            dataset_version="nse-ca-2022-2026-v1",
            raw_relative_path=str(corp_actions_item["relative_path"]),
            raw_sha256=str(corp_actions_item["sha256"]),
            byte_size=int(corp_actions_item["byte_size"]),
            retrieved_at_utc=ca_dl,
            available_at_utc=datetime(2026, 12, 30, 0, 0, tzinfo=UTC),
            data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
            circular_or_doc_reference=str(corp_actions_item["url"]),
        )
        ca_outcome, _ = pipeline.ingest_nse_corporate_actions_file(
            ca_path,
            manifest=ca_man,
            target_symbols=eq_ref_targets,
            skip_underlying_action_dates=frozenset(
                {("NSE:EQ:RELIANCE", "BONUS", date(2024, 10, 28))}
            ),
        )

    rbi_wss_outcome: FoundationIngestionOutcome | None = None
    if include_expansion_manifest and rbi_wss_items:
        rbi_pairs: list[tuple[Path, SourceManifest]] = []
        for item in rbi_wss_items:
            p_dt = date.fromisoformat(str(item["publication_date"]))
            p_tag = p_dt.strftime("%Y%m%d")
            r_man = SourceManifest(
                manifest_id=f"man_rbi_wss_{p_tag}",
                dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
                source_format=SourceFormatKind.RBI_WSS_RATES_HTML,
                support_status=FormatSupportStatus.VERIFIED_SUPPORTED,
                source_identifier="rbi_wss_ratios_and_rates",
                dataset_version=f"rbi-wss-{p_tag}-v1",
                raw_relative_path=str(item["relative_path"]),
                raw_sha256=str(item["sha256"]),
                byte_size=int(item["byte_size"]),
                retrieved_at_utc=datetime.fromisoformat(str(item["downloaded_at_utc"])),
                available_at_utc=datetime.combine(p_dt, time(12, 0), tzinfo=UTC),
                data_origin=DataOrigin.EXCHANGE_SETTLEMENT,
                circular_or_doc_reference=str(item["url"]),
            )
            rbi_pairs.append((safe_sources / str(item["relative_path"]), r_man))
        rbi_wss_outcome, _ = pipeline.ingest_rbi_wss_html_batch(
            rbi_pairs,
            consolidated_dataset_version="rbi-wss-2022-2026-v1",
            consolidated_manifest_id="man_rbi_wss_2022_2026_v1",
        )

    meta_for_ts = exp_meta if (include_expansion_manifest and exp_meta is not None) else raw_meta
    report_ts = datetime.fromisoformat(str(meta_for_ts["acquired_at_utc"])).astimezone(UTC)
    blocked = (
        build_phase134_blocked_sources(attempted_at_utc=report_ts)
        if include_expansion_manifest
        else build_default_blocked_sources(attempted_at_utc=report_ts)
    )
    rep_id = (
        "phase134_nse_quality_report_v1"
        if include_expansion_manifest
        else "phase133_nse_quality_report_v1"
    )
    cat_id = (
        "phase134_nse_dataset_catalog_v1"
        if include_expansion_manifest
        else "phase133_nse_dataset_catalog_v1"
    )
    q_report = assess_dataset_quality(
        repo,
        report_id=rep_id,
        generated_at_utc=report_ts,
        calendar=cal,
        blocked_sources=blocked,
        expected_underlyings=target_underlyings,
        continuous_window_start=continuous_window_start,
        continuous_window_end=continuous_window_end,
    )
    catalog = build_dataset_catalog(
        repo,
        catalog_id=cat_id,
        repository_root=Path(store_dir).as_posix(),
        acquired_sources=acquired_records,
        blocked_sources=blocked,
        quality_report=q_report,
        generated_at_utc=report_ts,
    )
    readiness = inspect_upstox_l1_readiness(explicit_user_authorization=False)

    return {
        "manifest_count": len(files_list),
        "acquired_sources": tuple(acquired_records),
        "blocked_sources": blocked,
        "bhavcopy_outcomes": tuple(bhav_outcomes),
        "cm_equity_outcomes": tuple(cm_outcomes),
        "index_outcomes": tuple(idx_outcomes),
        "india_vix_outcomes": tuple(vix_outcomes),
        "lot_sizes_outcome": lot_sizes_outcome,
        "circulars_outcome": circulars_outcome,
        "equity_master_outcome": equity_master_outcome,
        "upstox_bod_outcome": upstox_bod_outcome,
        "rbi_wss_outcome": rbi_wss_outcome,
        "corporate_actions_outcome": ca_outcome,
        "holiday_master_overrides_count": hm_overrides_count,
        "quality_report": q_report,
        "dataset_catalog": catalog,
        "upstox_readiness": readiness,
    }


def integrate_historical_nse_sources(
    *,
    sources_dir: str | Path,
    store_dir: str | Path,
    target_underlyings: Sequence[str] = DEFAULT_PHASE133_TARGET_UNDERLYINGS,
    target_index_names: Sequence[str] = DEFAULT_PHASE133_INDEX_NAMES,
    include_upstox_bod: bool = True,
    max_trade_dates: int | None = None,
    selected_trade_dates: Sequence[date] | None = None,
) -> Phase133IntegrationResult:
    """Ingest authentic multi-year Phase 13.3 NSE source datasets into Phase 13.2 stores."""
    out = _run_nse_integration(
        sources_dir=sources_dir,
        store_dir=store_dir,
        target_underlyings=target_underlyings,
        target_index_names=target_index_names,
        include_upstox_bod=include_upstox_bod,
        max_trade_dates=max_trade_dates,
        selected_trade_dates=selected_trade_dates,
        include_expansion_manifest=False,
        continuous_window_start=None,
        continuous_window_end=None,
    )
    return Phase133IntegrationResult(
        manifest_count=out["manifest_count"],
        acquired_sources=out["acquired_sources"],
        blocked_sources=out["blocked_sources"],
        bhavcopy_outcomes=out["bhavcopy_outcomes"],
        cm_equity_outcomes=out["cm_equity_outcomes"],
        index_outcomes=out["index_outcomes"],
        india_vix_outcomes=out["india_vix_outcomes"],
        lot_sizes_outcome=out["lot_sizes_outcome"],
        circulars_outcome=out["circulars_outcome"],
        equity_master_outcome=out["equity_master_outcome"],
        upstox_bod_outcome=out["upstox_bod_outcome"],
        quality_report=out["quality_report"],
        dataset_catalog=out["dataset_catalog"],
        upstox_readiness=out["upstox_readiness"],
    )


def integrate_phase134_expanded_nse_sources(
    *,
    sources_dir: str | Path,
    store_dir: str | Path,
    target_underlyings: Sequence[str] = DEFAULT_PHASE133_TARGET_UNDERLYINGS,
    target_index_names: Sequence[str] = DEFAULT_PHASE133_INDEX_NAMES,
    include_upstox_bod: bool = True,
    max_trade_dates: int | None = None,
    selected_trade_dates: Sequence[date] | None = None,
    continuous_window_start: date = PHASE134_CONTINUOUS_WINDOW_START,
    continuous_window_end: date = PHASE134_CONTINUOUS_WINDOW_END,
) -> Phase134IntegrationResult:
    """Ingest combined Phase 13.3 + 13.4 NSE continuous EOD, CA, holiday & RBI WSS datasets."""
    out = _run_nse_integration(
        sources_dir=sources_dir,
        store_dir=store_dir,
        target_underlyings=target_underlyings,
        target_index_names=target_index_names,
        include_upstox_bod=include_upstox_bod,
        max_trade_dates=max_trade_dates,
        selected_trade_dates=selected_trade_dates,
        include_expansion_manifest=True,
        continuous_window_start=continuous_window_start,
        continuous_window_end=continuous_window_end,
    )
    return Phase134IntegrationResult(
        manifest_count=out["manifest_count"],
        acquired_sources=out["acquired_sources"],
        blocked_sources=out["blocked_sources"],
        bhavcopy_outcomes=out["bhavcopy_outcomes"],
        cm_equity_outcomes=out["cm_equity_outcomes"],
        index_outcomes=out["index_outcomes"],
        india_vix_outcomes=out["india_vix_outcomes"],
        lot_sizes_outcome=out["lot_sizes_outcome"],
        circulars_outcome=out["circulars_outcome"],
        equity_master_outcome=out["equity_master_outcome"],
        upstox_bod_outcome=out["upstox_bod_outcome"],
        rbi_wss_outcome=out["rbi_wss_outcome"],
        corporate_actions_outcome=out["corporate_actions_outcome"],
        holiday_master_overrides_count=out["holiday_master_overrides_count"],
        continuous_window_start=continuous_window_start,
        continuous_window_end=continuous_window_end,
        quality_report=out["quality_report"],
        dataset_catalog=out["dataset_catalog"],
        upstox_readiness=out["upstox_readiness"],
    )

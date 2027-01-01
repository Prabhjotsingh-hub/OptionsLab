"""Dataset quality assessment & reproducible dataset catalog (Phase 13.3 Stages 5 & 6).

Strictly computes empirical completeness, lot/corporate-action/fee consistency, cross-tier
cryptographic integrity (Raw Archive + SQLite + Parquet), and tamper-evident inventories
directly from persisted `HistoricalFoundationRepository` state without silent imputation
or upgrading EOD settlement prices to L1 quotes.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from market_data.foundation._common import (
    MAX_IDENTIFIER_LENGTH,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_strict_date_field,
)
from market_data.foundation.enums import (
    CompletenessStatus,
    FoundationDatasetKind,
    SourceFormatKind,
)
from market_data.foundation.models import (
    AcquisitionSourceRecord,
    BlockedSourceRecord,
    DatasetCatalog,
    DatasetCatalogEntry,
    DatasetQualityMetrics,
    FoundationIngestionRecord,
    Phase13DatasetQualityReport,
    SourceManifest,
    WindowedCoverageAssessment,
)
from market_data.foundation.sqlite_store import HistoricalFoundationRepository
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.enums import HistoricalDataGrade
from market_data.historical.storage import HistoricalQueryFilter

__all__ = [
    "DEFAULT_STAGE5_ACCEPTANCE_THRESHOLDS",
    "assess_dataset_quality",
    "build_dataset_catalog",
]

DEFAULT_STAGE5_ACCEPTANCE_THRESHOLDS: dict[str, str] = {
    "min_continuous_walk_forward_session_ratio": "1.0000",
    "min_observed_l1_quotes_for_slippage_backtest": "1",
    "max_unresolved_conflicts": "0",
    "max_negative_or_corrupt_prices": "0",
    "require_verified_provenance_integrity": "true",
    "require_fee_schedule_coverage_on_all_trade_dates": "true",
    "require_corporate_action_consistency": "true",
}

_ZERO = Decimal("0")
_ONE = Decimal("1")
_FOUR_PLACES = Decimal("0.0001")


def _expected_trading_days(
    *,
    calendar: HistoricalExchangeCalendar | None,
    start_date: date | None,
    end_date: date | None,
) -> tuple[tuple[date, ...], bool]:
    """Return expected regular trading days in `[start_date, end_date]` & calendar-verified flag."""
    if start_date is None or end_date is None or end_date < start_date or calendar is None:
        return (), False
    days: list[date] = []
    cur = start_date
    while cur <= end_date:
        if calendar.is_trading_day(cur):
            days.append(cur)
        cur += timedelta(days=1)
    return tuple(days), True


def assess_dataset_quality(
    repository: HistoricalFoundationRepository,
    *,
    report_id: str,
    generated_at_utc: datetime | None = None,
    calendar: HistoricalExchangeCalendar | None = None,
    blocked_sources: Sequence[BlockedSourceRecord] = (),
    expected_underlyings: Sequence[str] = (),
    fee_exchange: str = "NSE",
    fee_segment: str = "FO",
    continuous_window_start: date | None = None,
    continuous_window_end: date | None = None,
) -> Phase13DatasetQualityReport:
    """Assess Stage 5 dataset completeness, cross-tier integrity, and research readiness."""
    clean_id = validate_bounded_text(report_id, "report_id", max_length=MAX_IDENTIFIER_LENGTH)
    gen_ts = validate_bounded_utc_timestamp(
        generated_at_utc or datetime.now(UTC), "generated_at_utc"
    )
    ex_code = validate_bounded_text(fee_exchange, "fee_exchange", max_length=32, uppercase=True)
    seg_code = validate_bounded_text(fee_segment, "fee_segment", max_length=32, uppercase=True)

    fstore = repository.foundation_store
    integrity = repository.verify_integrity()
    conflicts = repository.list_conflicts()
    ingestion_records = fstore.list_ingestion_records()
    manifests = fstore.list_source_manifests()
    quality_reports = fstore.list_quality_reports()

    bhav = fstore.summarize_bhavcopy_coverage()
    eq_cov = fstore.summarize_equity_eod_coverage()
    vix_recs = fstore.query_india_vix()
    lot_recs = fstore.list_lot_size_history()
    exp_recs = fstore.list_expiry_schedules()
    cal_recs = fstore.list_trading_calendars()
    ca_recs = fstore.query_corporate_actions()
    fee_recs = fstore.list_fee_schedules()
    rf_cov = fstore.summarize_risk_free_rate_coverage()
    rf_row_count = int(rf_cov["row_count"])

    bhav_dates = [date.fromisoformat(d) for d in bhav["trade_dates"]]
    eq_dates = {date.fromisoformat(d) for d in eq_cov["trade_dates"]}
    vix_dates = {r.observation_timestamp_utc.date() for r in vix_recs}
    all_obs_dates = sorted(set(bhav_dates) | eq_dates | vix_dates)
    obs_set = set(all_obs_dates)

    start_dt = all_obs_dates[0] if all_obs_dates else None
    end_dt = all_obs_dates[-1] if all_obs_dates else None
    obs_session_count = len(all_obs_dates)
    expected_days, calendar_verified = _expected_trading_days(
        calendar=calendar, start_date=start_dt, end_date=end_dt
    )
    if calendar_verified:
        exp_session_count = len(expected_days)
        missing_sessions = len([d for d in expected_days if d not in obs_set])
    else:
        exp_session_count = obs_session_count
        missing_sessions = 0

    if not calendar_verified and obs_session_count > 1:
        # Fail closed without a calendar so sparse multi-day samples cannot read 100% complete
        ratio = _ZERO
    elif exp_session_count > 0:
        ratio = (Decimal(obs_session_count) / Decimal(exp_session_count)).quantize(_FOUR_PLACES)
        if ratio > _ONE:
            ratio = _ONE
    else:
        ratio = _ZERO

    duplicate_count = sum(r.duplicate_count for r in ingestion_records)
    # Use max(conflict table, ingestion ledger) to avoid 2x counting
    ing_conflicts = sum(r.conflict_count for r in ingestion_records)
    conflict_count = max(len(conflicts), ing_conflicts)
    eq_rejected = sum(
        r.rejected_count
        for r in quality_reports
        if r.dataset_kind == FoundationDatasetKind.EQUITY_INDEX_EOD
    )
    invalid_prices = (
        int(bhav["negative_price_rows"])
        + int(eq_cov["invalid_price_count"])
        + len(integrity.corrupt_entries)
    )

    fee_complete = True
    missing_fee_dates: list[str] = []
    if bhav_dates:
        for td in sorted(set(bhav_dates)):
            try:
                _ = fstore.get_fee_schedule_as_of(exchange=ex_code, segment=seg_code, trade_date=td)
            except Exception:
                fee_complete = False
                missing_fee_dates.append(td.isoformat())
    elif not fee_recs:
        fee_complete = False

    # Cross-check Bhavcopy observed lot sizes per (trade_date, symbol) against lot_size_history
    lot_consistent = bool(lot_recs)
    lot_mismatches: list[str] = []
    obs_lot_map: dict[str, tuple[str, ...]] = bhav.get("observed_lots_by_date_symbol", {})
    if lot_consistent and obs_lot_map:
        for key_str, obs_lots in sorted(obs_lot_map.items()):
            td_s, sym_s = key_str.split("|", 1)
            td_obj = date.fromisoformat(td_s)
            valid_lots = fstore.list_lot_sizes_as_of(underlying_symbol=sym_s, target_date=td_obj)
            valid_lot_strs = {format(lr.lot_size.normalize(), "f") for lr in valid_lots}
            for obs_lot in obs_lots:
                if obs_lot not in valid_lot_strs:
                    lot_consistent = False
                    lot_mismatches.append(
                        f"{sym_s}@{td_s}: observed={obs_lot} vs history={sorted(valid_lot_strs)}"
                    )
    elif lot_consistent and bhav_dates:
        for td in sorted(set(bhav_dates)):
            for sym in bhav["underlyings"]:
                if fstore.get_lot_size_as_of(underlying_symbol=sym, target_date=td) is None:
                    lot_consistent = False
                    lot_mismatches.append(f"{sym}@{td.isoformat()}: missing lot_size_history")

    ca_consistent = True
    if ca_recs:
        for ev in ca_recs:
            ca_sym = (
                ev.action.underlying_id.split(":")[-1]
                if ":" in ev.action.underlying_id
                else ev.action.underlying_id
            )
            if not fstore.list_lot_sizes_as_of(
                underlying_symbol=ca_sym,
                target_date=ev.action.ex_date,
            ):
                ca_consistent = False

    # Verify Tier 0 Raw Archive & Tier 2 Parquet file checksums alongside SQLite verify_integrity()
    tier_failures: list[str] = []
    for man in manifests:
        try:
            repository.raw_archive.verify_artifact(
                dataset_kind=man.dataset_kind,
                dataset_version=man.dataset_version,
                filename=Path(man.raw_relative_path).name,
            )
        except Exception as exc:
            tier_failures.append(f"Raw archive checksum check failed ({man.manifest_id}): {exc}")

    for kind in FoundationDatasetKind:
        for pq_ver in repository.parquet_store.list_versions(kind):
            try:
                repository.parquet_store.verify_partition(dataset_kind=kind, dataset_version=pq_ver)
            except Exception as exc:
                tier_failures.append(
                    f"Parquet checksum check failed ({kind.value}/{pq_ver}): {exc}"
                )

    manifest_shas_ok = bool(manifests) and all(bool(m.raw_sha256) for m in manifests)
    provenance_ok = (
        integrity.is_healthy and manifest_shas_ok and invalid_prices == 0 and not tier_failures
    )

    bhav_status = (
        CompletenessStatus.UNAVAILABLE
        if bhav["row_count"] == 0
        else (
            CompletenessStatus.COMPLETE
            if calendar_verified and missing_sessions == 0 and conflict_count == 0
            else CompletenessStatus.PARTIALLY_COMPLETE
        )
    )
    eq_status = (
        CompletenessStatus.UNAVAILABLE
        if eq_cov["row_count"] == 0
        else (
            CompletenessStatus.COMPLETE
            if calendar_verified and missing_sessions == 0 and eq_rejected == 0
            else CompletenessStatus.PARTIALLY_COMPLETE
        )
    )
    vix_status = (
        CompletenessStatus.UNAVAILABLE
        if not vix_recs
        else (
            CompletenessStatus.COMPLETE
            if calendar_verified and len(vix_dates) == obs_session_count and missing_sessions == 0
            else CompletenessStatus.PARTIALLY_COMPLETE
        )
    )
    l1_count = int(bhav["observed_l1_rows"])
    l1_status = CompletenessStatus.COMPLETE if l1_count > 0 else CompletenessStatus.UNAVAILABLE
    if rf_row_count == 0:
        rf_status = CompletenessStatus.UNAVAILABLE
    elif "FBIL_OVERNIGHT_MIBOR" in rf_cov["benchmarks"] and not any(
        "MIBOR" in b.source_name for b in blocked_sources
    ):
        rf_status = CompletenessStatus.COMPLETE
    else:
        rf_status = CompletenessStatus.PARTIALLY_COMPLETE
    session_status = (
        CompletenessStatus.UNAVAILABLE
        if obs_session_count == 0
        else (
            CompletenessStatus.COMPLETE
            if calendar_verified and missing_sessions == 0
            else CompletenessStatus.PARTIALLY_COMPLETE
        )
    )
    exp_u_set = {s.strip().upper() for s in expected_underlyings}
    found_u_set = set(bhav["underlyings"])
    missing_underlyings = sorted(exp_u_set - found_u_set)

    section_statuses: dict[str, CompletenessStatus] = {
        "trading_sessions": session_status,
        "derivatives_bhavcopy": bhav_status,
        "equity_index_eod": eq_status,
        "india_vix": vix_status,
        "corporate_actions": CompletenessStatus.COMPLETE
        if ca_recs
        else CompletenessStatus.UNAVAILABLE,
        "contract_specs": (
            CompletenessStatus.COMPLETE
            if lot_consistent and not missing_underlyings and conflict_count == 0
            else (CompletenessStatus.INCOMPLETE if lot_recs else CompletenessStatus.UNAVAILABLE)
        ),
        "lot_sizes": CompletenessStatus.COMPLETE if lot_recs else CompletenessStatus.UNAVAILABLE,
        "expiry_rules": CompletenessStatus.COMPLETE if exp_recs else CompletenessStatus.UNAVAILABLE,
        "trading_calendars": CompletenessStatus.COMPLETE
        if cal_recs
        else CompletenessStatus.UNAVAILABLE,
        "fee_schedules": CompletenessStatus.COMPLETE
        if fee_complete
        else CompletenessStatus.INCOMPLETE,
        "observed_l1_quotes": l1_status,
        "risk_free_rates": rf_status,
    }

    gaps: list[str] = []
    if not calendar_verified and obs_session_count > 0:
        gaps.append(
            "No HistoricalExchangeCalendar provided; session continuity cannot be verified."
        )
    if missing_sessions > 0:
        gaps.append(
            f"Representative multi-year sample covers {obs_session_count} sessions out of "
            f"{exp_session_count} expected trading days ({missing_sessions} intermediate sessions "
            "absent); not continuous daily history."
        )
    if l1_count == 0:
        gaps.append(
            "Zero historical L1 bid/ask quotes available; all historical option prices are EOD "
            "settlement/OHLC records (EXCHANGE_SETTLEMENT) lacking OBSERVED_L1_SIZE fills."
        )
    if rf_row_count == 0:
        gaps.append(
            "Risk-free rate curve (RBI 91D T-Bill & FBIL MIBOR) unavailable via static HTTP."
        )
    elif rf_status == CompletenessStatus.PARTIALLY_COMPLETE:
        gaps.append(
            "FBIL Overnight MIBOR unavailable (reCAPTCHA-gated on fbil.org.in); "
            "RBI WSS Call Money WAR & 91D/182D/364D T-Bill yields integrated cleanly."
        )
    if missing_underlyings:
        gaps.append(
            f"Expected underlyings missing from Bhavcopy: {', '.join(missing_underlyings)}."
        )
    if missing_fee_dates:
        joined_dates = ", ".join(missing_fee_dates)
        gaps.append(f"Missing {ex_code}/{seg_code} fee schedule coverage on: {joined_dates}.")
    if lot_mismatches:
        gaps.append(f"Lot-size history mismatches: {'; '.join(lot_mismatches[:5])}.")
    gaps.extend(tier_failures[:5])
    for b in blocked_sources:
        gaps.append(f"Blocked source [{b.source_name}]: {b.blocker_category} — {b.blocker_details}")

    if obs_session_count == 0 and bhav["row_count"] == 0:
        overall = CompletenessStatus.UNAVAILABLE
    elif (
        calendar_verified
        and missing_sessions == 0
        and conflict_count == 0
        and fee_complete
        and provenance_ok
        and l1_count > 0
        and rf_status == CompletenessStatus.COMPLETE
        and not missing_underlyings
        and lot_consistent
        and ca_consistent
    ):
        overall = CompletenessStatus.COMPLETE
    elif (
        bhav["row_count"] > 0
        and conflict_count == 0
        and provenance_ok
        and fee_complete
        and lot_consistent
        and ca_consistent
    ):
        overall = CompletenessStatus.PARTIALLY_COMPLETE
    else:
        overall = CompletenessStatus.INCOMPLETE

    metrics = DatasetQualityMetrics(
        expected_trading_sessions=exp_session_count,
        observed_trading_sessions=obs_session_count,
        session_completeness_ratio=ratio,
        distinct_underlyings_covered=len(found_u_set),
        distinct_contracts_covered=int(bhav["distinct_contracts"]),
        distinct_expiries_covered=int(bhav["distinct_expiries"]),
        distinct_strikes_covered=int(bhav["distinct_strikes"]),
        missing_session_count=missing_sessions,
        duplicate_record_count=duplicate_count,
        conflict_record_count=conflict_count,
        invalid_price_count=invalid_prices,
        zero_ltp_option_rows=int(bhav["zero_ltp_rows"]),
        zero_settle_option_rows=int(bhav["zero_settle_rows"]),
        eod_settlement_quote_count=int(bhav["eod_settlement_rows"]),
        observed_l1_quote_count=l1_count,
        risk_free_rate_count=rf_row_count,
        corporate_action_count=len(ca_recs),
        corporate_action_consistent=ca_consistent,
        contract_spec_consistent=lot_consistent and not missing_underlyings,
        fee_schedule_coverage_complete=fee_complete,
        provenance_integrity_verified=provenance_ok,
    )

    continuous_window: WindowedCoverageAssessment | None = None
    if continuous_window_start is not None and continuous_window_end is not None:
        win_expected, win_cal_ok = _expected_trading_days(
            calendar=calendar,
            start_date=continuous_window_start,
            end_date=continuous_window_end,
        )
        win_sum = fstore.summarize_window_coverage(
            start_date=continuous_window_start,
            end_date=continuous_window_end,
        )
        req_win_syms = (
            {s.strip().upper() for s in expected_underlyings}
            if expected_underlyings is not None
            else set(found_u_set)
        )
        raw_win_obs_set = (
            set(win_sum["bhav_dates"]) & set(win_sum["eq_dates"]) & set(win_sum["vix_dates"])
        )
        bhav_syms_by_dt: dict[str, tuple[str, ...]] = win_sum.get("bhav_symbols_by_date", {})
        eq_syms_by_dt: dict[str, tuple[str, ...]] = win_sum.get("eq_symbols_by_date", {})
        win_obs_set = {
            d
            for d in raw_win_obs_set
            if not req_win_syms
            or (
                req_win_syms.issubset(set(bhav_syms_by_dt.get(d.isoformat(), ())))
                and req_win_syms.issubset(set(eq_syms_by_dt.get(d.isoformat(), ())))
            )
        }
        win_missing = tuple(d for d in win_expected if d not in win_obs_set)
        if win_cal_ok and len(win_expected) > 0:
            win_ratio = (
                Decimal(len(win_expected) - len(win_missing)) / Decimal(len(win_expected))
            ).quantize(_FOUR_PLACES)
            if win_ratio > _ONE:
                win_ratio = _ONE
        else:
            win_ratio = _ZERO
        win_eod_complete = (
            win_cal_ok
            and len(win_expected) > 0
            and len(win_missing) == 0
            and win_ratio == _ONE
            and not missing_underlyings
            and int(win_sum["bhav_rows"]) > 0
            and int(win_sum["eq_rows"]) > 0
            and int(win_sum["vix_rows"]) > 0
            and conflict_count == 0
            and invalid_prices == 0
            and provenance_ok
            and fee_complete
            and lot_consistent
            and ca_consistent
        )
        win_l1_ready = win_eod_complete and int(win_sum["observed_l1_rows"]) > 0
        continuous_window = WindowedCoverageAssessment(
            window_start_date=continuous_window_start,
            window_end_date=continuous_window_end,
            expected_sessions=len(win_expected) if win_cal_ok else len(win_obs_set),
            observed_sessions=len(win_obs_set),
            missing_session_dates=win_missing,
            session_completeness_ratio=win_ratio,
            derivatives_rows_in_window=int(win_sum["bhav_rows"]),
            equity_index_rows_in_window=int(win_sum["eq_rows"]),
            india_vix_rows_in_window=int(win_sum["vix_rows"]),
            risk_free_rate_observations_in_window=int(win_sum["rf_rows"]),
            observed_l1_quotes_in_window=int(win_sum["observed_l1_rows"]),
            continuous_eod_window_complete=win_eod_complete,
            ready_for_observed_l1_walk_forward=win_l1_ready,
        )

    ready_continuous_wf = (
        calendar_verified
        and missing_sessions == 0
        and obs_session_count > 0
        and conflict_count == 0
        and invalid_prices == 0
        and provenance_ok
        and fee_complete
        and ca_consistent
        and lot_consistent
        and l1_count > 0
    )
    ready_l1 = l1_count > 0 and provenance_ok and conflict_count == 0 and invalid_prices == 0
    ready_structural = (
        bhav["row_count"] > 0
        and eq_cov["row_count"] > 0
        and len(vix_recs) > 0
        and conflict_count == 0
        and invalid_prices == 0
        and fee_complete
        and ca_consistent
        and lot_consistent
        and provenance_ok
    )

    return Phase13DatasetQualityReport(
        report_id=clean_id,
        generated_at_utc=gen_ts,
        date_range_start=start_dt,
        date_range_end=end_dt,
        overall_completeness=overall,
        ready_for_continuous_walk_forward=ready_continuous_wf,
        ready_for_observed_l1_backtesting=ready_l1,
        ready_for_structural_parser_and_regime_research=ready_structural,
        acceptance_thresholds=DEFAULT_STAGE5_ACCEPTANCE_THRESHOLDS,
        section_statuses=section_statuses,
        metrics=metrics,
        continuous_window=continuous_window,
        gaps_and_blockers=tuple(gaps),
    )


def build_dataset_catalog(
    repository: HistoricalFoundationRepository,
    *,
    catalog_id: str,
    repository_root: str | Path,
    acquired_sources: Sequence[AcquisitionSourceRecord] = (),
    blocked_sources: Sequence[BlockedSourceRecord] = (),
    quality_report: Phase13DatasetQualityReport | None = None,
    generated_at_utc: datetime | None = None,
) -> DatasetCatalog:
    """Build Stage 6 tamper-evident inventory dynamically from persisted store & manifests."""
    clean_id = validate_bounded_text(catalog_id, "catalog_id", max_length=MAX_IDENTIFIER_LENGTH)
    gen_ts = validate_bounded_utc_timestamp(
        generated_at_utc or datetime.now(UTC), "generated_at_utc"
    )

    fstore = repository.foundation_store
    manifests = fstore.list_source_manifests()
    ing_recs = fstore.list_ingestion_records()
    bhav = fstore.summarize_bhavcopy_coverage()
    eq_cov = fstore.summarize_equity_eod_coverage()
    vix_recs = fstore.query_india_vix()
    lot_recs = fstore.list_lot_size_history()
    exp_recs = fstore.list_expiry_schedules()
    cal_recs = fstore.list_trading_calendars()
    ca_recs = fstore.query_corporate_actions()
    fee_recs = fstore.list_fee_schedules()
    rf_cov = fstore.summarize_risk_free_rate_coverage()

    manifests_by_kind: dict[FoundationDatasetKind, list[SourceManifest]] = {}
    for m in manifests:
        manifests_by_kind.setdefault(m.dataset_kind, []).append(m)

    ing_by_kind: dict[FoundationDatasetKind, list[FoundationIngestionRecord]] = {}
    for ir in ing_recs:
        ing_by_kind.setdefault(ir.dataset_kind, []).append(ir)

    acq_by_sha: dict[str, AcquisitionSourceRecord] = {a.sha256: a for a in acquired_sources}
    acq_by_kind: dict[FoundationDatasetKind, list[AcquisitionSourceRecord]] = {}
    for acq in acquired_sources:
        acq_by_kind.setdefault(acq.dataset_kind, []).append(acq)

    entries: list[DatasetCatalogEntry] = []

    def _collect_persisted_meta(
        kinds: tuple[FoundationDatasetKind, ...],
    ) -> tuple[tuple[str, ...], str, str, SourceFormatKind, int]:
        k_manifests = [m for k in kinds for m in manifests_by_kind.get(k, [])]
        shas = tuple(dict.fromkeys(m.raw_sha256 for m in k_manifests))
        matched_acq = [acq_by_sha[s] for s in shas if s in acq_by_sha]
        if not matched_acq:
            matched_acq = [a for k in kinds for a in acq_by_kind.get(k, [])]
        lic = (
            matched_acq[0].licensing_conditions
            if matched_acq
            else (
                "Official exchange circular/archive public reference; non-commercial research "
                "use unless exchange distribution license held."
            )
        )
        src = (
            k_manifests[0].source_identifier
            if k_manifests
            else (matched_acq[0].source_name if matched_acq else "nse_official_reference")
        )
        fmt = (
            k_manifests[0].source_format
            if k_manifests
            else (
                matched_acq[0].source_format
                if matched_acq
                else SourceFormatKind.CANONICAL_JSON_BUNDLE
            )
        )
        file_cnt = len({m.raw_relative_path for m in k_manifests}) or len(shas)
        return shas, lic, src, fmt, file_cnt

    # 1. Derivatives Bhavcopy
    if bhav["row_count"] > 0:
        shas, lic, src, fmt, file_cnt = _collect_persisted_meta(
            (FoundationDatasetKind.DERIVATIVES_BHAVCOPY,)
        )
        b_dates = [date.fromisoformat(d) for d in bhav["trade_dates"]]
        b_status = (
            quality_report.section_statuses.get(
                "derivatives_bhavcopy", CompletenessStatus.PARTIALLY_COMPLETE
            )
            if quality_report
            else CompletenessStatus.PARTIALLY_COMPLETE
        )
        entries.append(
            DatasetCatalogEntry(
                dataset_identifier="NSE_FO_BHAVCOPY_MULTIYEAR_2022_2026",
                dataset_kind=FoundationDatasetKind.DERIVATIVES_BHAVCOPY,
                source=src,
                source_format=fmt,
                date_range_start=min(b_dates),
                date_range_end=max(b_dates),
                instruments=tuple(bhav["underlyings"]),
                record_count=int(bhav["row_count"]),
                file_count=file_cnt,
                checksums_sha256=shas,
                provenance_grade=HistoricalDataGrade.BRONZE,
                data_quality_status=b_status,
                licensing_restrictions=lic,
                known_gaps=(
                    f"Sample covers {len(b_dates)} trading session(s) between "
                    f"{min(b_dates).isoformat()} and {max(b_dates).isoformat()}.",
                    "EOD settlement & OHLC only — no L1 bid/ask quotes or bid/ask sizes.",
                ),
            )
        )

    # 2. Equity / Index EOD
    if eq_cov["row_count"] > 0:
        shas, lic, src, fmt, file_cnt = _collect_persisted_meta(
            (FoundationDatasetKind.EQUITY_INDEX_EOD,)
        )
        eq_dates = [date.fromisoformat(d) for d in eq_cov["trade_dates"]]
        eq_status = (
            quality_report.section_statuses.get(
                "equity_index_eod", CompletenessStatus.PARTIALLY_COMPLETE
            )
            if quality_report
            else CompletenessStatus.PARTIALLY_COMPLETE
        )
        entries.append(
            DatasetCatalogEntry(
                dataset_identifier="NSE_CM_AND_INDEX_EOD_2022_2026",
                dataset_kind=FoundationDatasetKind.EQUITY_INDEX_EOD,
                source=src,
                source_format=fmt,
                date_range_start=eq_dates[0],
                date_range_end=eq_dates[-1],
                instruments=tuple(eq_cov["underlyings"]),
                record_count=int(eq_cov["row_count"]),
                file_count=file_cnt,
                checksums_sha256=shas,
                provenance_grade=HistoricalDataGrade.SILVER,
                data_quality_status=eq_status,
                licensing_restrictions=lic,
                known_gaps=(
                    f"Covers {len(eq_dates)} aligned trading session(s); unadjusted raw OHLCV "
                    "preserved alongside explicit CA events.",
                ),
            )
        )

    # 3. India VIX
    if vix_recs:
        shas, lic, src, fmt, file_cnt = _collect_persisted_meta((FoundationDatasetKind.INDIA_VIX,))
        v_dates = sorted({r.observation_timestamp_utc.date() for r in vix_recs})
        v_status = (
            quality_report.section_statuses.get("india_vix", CompletenessStatus.PARTIALLY_COMPLETE)
            if quality_report
            else CompletenessStatus.PARTIALLY_COMPLETE
        )
        entries.append(
            DatasetCatalogEntry(
                dataset_identifier="NSE_INDIA_VIX_DAILY_2022_2026",
                dataset_kind=FoundationDatasetKind.INDIA_VIX,
                source=src,
                source_format=fmt,
                date_range_start=v_dates[0],
                date_range_end=v_dates[-1],
                instruments=("INDIAVIX",),
                record_count=len(vix_recs),
                file_count=file_cnt,
                checksums_sha256=shas,
                provenance_grade=HistoricalDataGrade.SILVER,
                data_quality_status=v_status,
                licensing_restrictions=lic,
                known_gaps=(
                    f"Aligned across {len(v_dates)} trading session(s); volume empty (`-`).",
                ),
            )
        )

    # 4. Lot size history
    if lot_recs:
        shas, lic, src, fmt, file_cnt = _collect_persisted_meta(
            (FoundationDatasetKind.LOT_SIZE_HISTORY,)
        )
        l_starts = [
            validate_strict_date_field(r.effective_from_date, "effective_from_date")
            for r in lot_recs
        ]
        l_ends = [
            validate_strict_date_field(r.effective_to_date, "effective_to_date")
            for r in lot_recs
            if r.effective_to_date is not None
        ]
        l_syms = tuple(sorted({r.underlying_symbol for r in lot_recs}))
        entries.append(
            DatasetCatalogEntry(
                dataset_identifier="NSE_FO_LOT_SIZE_HISTORY_2022_2026",
                dataset_kind=FoundationDatasetKind.LOT_SIZE_HISTORY,
                source=src,
                source_format=fmt,
                date_range_start=min(l_starts),
                date_range_end=max([*l_starts, *l_ends]),
                instruments=l_syms,
                record_count=len(lot_recs),
                file_count=file_cnt,
                checksums_sha256=shas,
                provenance_grade=HistoricalDataGrade.SILVER,
                data_quality_status=CompletenessStatus.COMPLETE,
                licensing_restrictions=lic,
                known_gaps=(
                    "Transition schedules across 2022-2026 including Oct 2024 (FAOP64625) and "
                    "Oct/Dec 2025 (FAOP70616) plus forward fo_mktlots.csv.",
                ),
            )
        )

    # 5. Expiry schedules + trading calendars + corporate actions + fee schedules
    if exp_recs or cal_recs or ca_recs or fee_recs:
        circ_kinds = (
            FoundationDatasetKind.EXPIRY_SCHEDULE,
            FoundationDatasetKind.TRADING_CALENDAR,
            FoundationDatasetKind.CORPORATE_ACTION,
            FoundationDatasetKind.TRANSACTION_FEE_SCHEDULE,
        )
        circ_shas, circ_lic, circ_src, circ_fmt, circ_files = _collect_persisted_meta(circ_kinds)
        if not circ_shas:
            circ_shas = tuple(
                dict.fromkeys(a.sha256 for k in circ_kinds for a in acq_by_kind.get(k, []))
            )
            circ_files = len(circ_shas)
        r_dates = [f.effective_from_date for f in fee_recs] + [
            f.effective_to_date for f in fee_recs if f.effective_to_date is not None
        ]
        rule_syms = tuple(
            sorted({r.underlying_symbol for r in exp_recs} | set(bhav["underlyings"]))
        )
        entries.append(
            DatasetCatalogEntry(
                dataset_identifier="NSE_OFFICIAL_CIRCULARS_RULES_2022_2026",
                dataset_kind=FoundationDatasetKind.TRANSACTION_FEE_SCHEDULE,
                source=circ_src,
                source_format=circ_fmt,
                date_range_start=min(r_dates) if r_dates else None,
                date_range_end=max(r_dates) if r_dates else None,
                instruments=rule_syms,
                record_count=len(exp_recs) + len(cal_recs) + len(ca_recs) + len(fee_recs),
                file_count=circ_files,
                checksums_sha256=circ_shas,
                provenance_grade=HistoricalDataGrade.SILVER,
                data_quality_status=CompletenessStatus.COMPLETE,
                licensing_restrictions=circ_lic,
                known_gaps=(
                    "Covers 2024-2026 NSE holiday circulars/JSON, Aug 2025 expiry shift "
                    "(FAOP68685/68747), 2022-2026 corporate actions (incl. FAOP64621), and "
                    "STT/exchange fee regimes (2022-2026+).",
                ),
            )
        )

    # 6. Instrument master (EQUITY_L.csv &/or Upstox NSE.json.gz actually persisted)
    im_shas, im_lic, im_src, im_fmt, im_files = _collect_persisted_meta(
        (FoundationDatasetKind.INSTRUMENT_MASTER,)
    )
    if im_shas:
        im_manifests = manifests_by_kind.get(FoundationDatasetKind.INSTRUMENT_MASTER, [])
        im_dates = sorted({m.retrieved_at_utc.date() for m in im_manifests})
        im_accepted = sum(
            ir.accepted_count for ir in ing_by_kind.get(FoundationDatasetKind.INSTRUMENT_MASTER, [])
        )
        im_versions: list[Any] = []
        im_offset = 0
        im_page = 10_000
        while True:
            batch = repository.query_instrument_versions(
                HistoricalQueryFilter(limit=im_page, offset=im_offset)
            )
            im_versions.extend(batch)
            if len(batch) < im_page:
                break
            im_offset += len(batch)
        im_syms = tuple(
            sorted(
                {
                    (iv.metadata.get("underlying_symbol") or iv.trading_symbol).upper()
                    for iv in im_versions
                }
            )
        )
        entries.append(
            DatasetCatalogEntry(
                dataset_identifier="NSE_AND_UPSTOX_INSTRUMENT_MASTER_2026",
                dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
                source=im_src,
                source_format=im_fmt,
                date_range_start=im_dates[0] if im_dates else None,
                date_range_end=im_dates[-1] if im_dates else None,
                instruments=im_syms[:1000],
                record_count=im_accepted,
                file_count=im_files,
                checksums_sha256=im_shas,
                provenance_grade=HistoricalDataGrade.SILVER,
                data_quality_status=CompletenessStatus.COMPLETE,
                licensing_restrictions=im_lic,
                known_gaps=(
                    "Active BOD snapshot covers current active contracts, not expired historical "
                    "contracts (Bhavcopy derives historical contracts independently).",
                ),
            )
        )

    # 7. Risk-Free Reference Rates (RBI WSS Ratios & Rates, if ingested)
    if rf_cov["row_count"] > 0:
        rf_shas, rf_lic, rf_src, rf_fmt, rf_files = _collect_persisted_meta(
            (FoundationDatasetKind.RISK_FREE_RATE,)
        )
        rf_dates = [date.fromisoformat(d) for d in rf_cov["observation_dates"]]
        rf_stat = (
            quality_report.section_statuses.get(
                "risk_free_rates", CompletenessStatus.PARTIALLY_COMPLETE
            )
            if quality_report
            else CompletenessStatus.PARTIALLY_COMPLETE
        )
        entries.append(
            DatasetCatalogEntry(
                dataset_identifier="RBI_WSS_RISK_FREE_RATES_2022_2026",
                dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
                source=rf_src,
                source_format=rf_fmt,
                date_range_start=rf_dates[0],
                date_range_end=rf_dates[-1],
                instruments=tuple(rf_cov["benchmarks"]),
                record_count=int(rf_cov["row_count"]),
                file_count=rf_files,
                checksums_sha256=rf_shas,
                provenance_grade=HistoricalDataGrade.SILVER,
                data_quality_status=rf_stat,
                licensing_restrictions=rf_lic,
                known_gaps=(
                    "Covers weekly RBI Call Money WAR & 91D/182D/364D T-Bill yields; '..' "
                    "auction-holiday cells skipped honestly; FBIL MIBOR remains reCAPTCHA-blocked.",
                ),
            )
        )

    return DatasetCatalog(
        catalog_id=clean_id,
        generated_at_utc=gen_ts,
        repository_root=str(repository_root),
        entries=tuple(entries),
        blocked_sources=tuple(blocked_sources),
    )

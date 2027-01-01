"""Unified Phase 13.2 historical foundation ingestion & fail-closed integrity pipeline."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from core.enums import ExerciseStyle
from market_data.foundation._common import (
    validate_dataset_version,
    validate_safe_file_path,
    validate_strict_date_field,
)
from market_data.foundation.adapters import (
    BhavcopyAdapterOutput,
    CircularReferenceBundleOutput,
    FoMktLotsAdapterOutput,
    NseEquityMasterEntry,
    UpstoxBodAdapterOutput,
    parse_canonical_circular_reference_bundle,
    parse_canonical_equity_eod_bundle,
    parse_canonical_india_vix_bundle,
    parse_canonical_risk_free_rate_bundle,
    parse_legacy_fo_bhavcopy_adapter,
    parse_nse_cm_equity_eod_adapter,
    parse_nse_corporate_actions_adapter,
    parse_nse_equity_master_adapter,
    parse_nse_fo_mktlots_adapter,
    parse_nse_indices_daily_adapter,
    parse_rbi_wss_rates_adapter,
    parse_udiff_fo_bhavcopy_adapter,
    parse_upstox_bod_instruments_adapter,
)
from market_data.foundation.chain_assembler import (
    ChainAssemblyResult,
    assemble_option_chain_snapshot,
)
from market_data.foundation.enums import (
    ChainAssemblyMode,
    FoundationDatasetKind,
    FoundationStorageTier,
    SourceFormatKind,
)
from market_data.foundation.exceptions import (
    FoundationValidationError,
    UnverifiedSourceFormatError,
)
from market_data.foundation.models import (
    EquityIndexEodRecord,
    FoundationIngestionRecord,
    FoundationQualityFinding,
    FoundationQualityReport,
    IndiaVixObservation,
    RiskFreeRateObservation,
    SourceManifest,
)
from market_data.foundation.parquet_store import ParquetWriteResult
from market_data.foundation.sqlite_store import HistoricalFoundationRepository
from market_data.historical._common import MAX_FILE_BYTES
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    ConflictPolicy,
    DataOrigin,
    HistoricalDataGrade,
    HistoricalValidationCode,
)
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quality import QualityPolicyConfig
from market_data.historical.quotes import (
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.historical.serialization import canonical_json_dumps
from market_data.historical.snapshot import (
    HistoricalDatasetSnapshot,
    create_dataset_snapshot,
)
from market_data.historical.storage import HistoricalQueryFilter
from market_data.historical.validation import (
    assess_price_bar_quality,
    validate_option_quote_batch,
)
from market_data.instruments import InstrumentKind, InstrumentStatus

__all__ = [
    "FoundationIngestionOutcome",
    "FoundationIngestionPipeline",
    "detect_missing_sessions",
]

_IST = ZoneInfo("Asia/Kolkata")


def _read_bounded_json_input_bytes(
    payload_or_path: Sequence[Mapping[str, Any]] | Mapping[str, Any] | str | Path,
) -> bytes:
    if isinstance(payload_or_path, (str, Path)):
        p = validate_safe_file_path(payload_or_path, allowed_extensions=frozenset({".json"}))
        if not p.exists() or not p.is_file():
            raise FoundationValidationError(
                f"JSON source file does not exist: '{payload_or_path}'."
            )
        size = p.stat().st_size
        if size > MAX_FILE_BYTES:
            raise FoundationValidationError(
                f"JSON source file '{p.name}' ({size} bytes) exceeds MAX_FILE_BYTES "
                f"({MAX_FILE_BYTES})."
            )
        return p.read_bytes()
    if isinstance(payload_or_path, Mapping):
        return canonical_json_dumps(dict(payload_or_path)).encode("utf-8")
    return canonical_json_dumps(list(payload_or_path)).encode("utf-8")


class FoundationIngestionOutcome(BaseModel):
    """Complete auditable outcome returned by FoundationIngestionPipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ingestion_record: FoundationIngestionRecord
    quality_report: FoundationQualityReport
    manifest: SourceManifest
    parquet_write: ParquetWriteResult | None = None
    dataset_snapshot: HistoricalDatasetSnapshot | None = None
    assembled_chains: tuple[ChainAssemblyResult, ...] = ()


def detect_missing_sessions(
    *,
    calendar: HistoricalExchangeCalendar,
    observed_dates: Sequence[date],
    start_date: date,
    end_date: date,
) -> tuple[date, ...]:
    """Identify expected exchange trading sessions missing from `observed_dates`."""
    s_dt = validate_strict_date_field(start_date, "start_date")
    e_dt = validate_strict_date_field(end_date, "end_date")
    if e_dt < s_dt:
        raise FoundationValidationError("end_date cannot precede start_date.")
    obs_set = set(observed_dates)
    missing: list[date] = []
    cur = s_dt
    while cur <= e_dt:
        if calendar.is_trading_day(cur) and cur not in obs_set:
            missing.append(cur)
        cur += timedelta(days=1)
    return tuple(missing)


class FoundationIngestionPipeline:
    """Orchestrates Raw Seal -> Format Adapter -> 14 Quality Gates -> SQLite & Parquet."""

    def __init__(
        self,
        repository: HistoricalFoundationRepository,
        *,
        conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT,
        quality_policy: QualityPolicyConfig | None = None,
        calendar: HistoricalExchangeCalendar | None = None,
    ) -> None:
        if not isinstance(repository, HistoricalFoundationRepository):
            raise FoundationValidationError(
                "FoundationIngestionPipeline requires a HistoricalFoundationRepository."
            )
        self._repo = repository
        self._conflict_policy = conflict_policy
        self._quality_policy = quality_policy or QualityPolicyConfig()
        self._calendar = calendar

    def ingest_bhavcopy_file(
        self,
        source_path: str | Path,
        *,
        manifest: SourceManifest,
        contracts: Sequence[HistoricalOptionContract],
        filter_symbols: Sequence[str] | None = None,
        ingestion_id: str | None = None,
        clock_utc: datetime | None = None,
        assemble_eod_chains: bool = True,
        underlying_observations_by_key: Mapping[tuple[str, date], HistoricalUnderlyingObservation]
        | None = None,
        fail_on_quality_rejection: bool = True,
        create_snapshot: bool = True,
    ) -> FoundationIngestionOutcome:
        """Ingest verified Legacy or UDiFF NSE F&O Bhavcopy across all storage tiers."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_bhav_{uuid.uuid4().hex[:12]}"
        if manifest.dataset_kind != FoundationDatasetKind.DERIVATIVES_BHAVCOPY:
            raise FoundationValidationError("manifest.dataset_kind must be DERIVATIVES_BHAVCOPY.")

        archived = self._repo.raw_archive.seal_file(source_path, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)

        if manifest.source_format == SourceFormatKind.NSE_FO_LEGACY_CSV:
            adapter_res: BhavcopyAdapterOutput = parse_legacy_fo_bhavcopy_adapter(
                archived.artifact_path,
                contracts=contracts,
                dataset_version=manifest.dataset_version,
                source_identifier=manifest.source_identifier,
                available_at_utc=manifest.available_at_utc,
                data_origin=manifest.data_origin,
                filter_symbols=filter_symbols,
            )
        elif manifest.source_format == SourceFormatKind.NSE_FO_UDIFF_CSV:
            adapter_res = parse_udiff_fo_bhavcopy_adapter(
                archived.artifact_path,
                contracts=contracts,
                dataset_version=manifest.dataset_version,
                source_identifier=manifest.source_identifier,
                available_at_utc=manifest.available_at_utc,
                data_origin=manifest.data_origin,
                filter_symbols=filter_symbols,
            )
        else:
            raise UnverifiedSourceFormatError(
                f"Unsupported Bhavcopy format '{manifest.source_format.value}'."
            )

        contracts_by_id = {c.canonical_contract_id: c for c in contracts}
        quotes = adapter_res.parse_result.option_quotes
        batch_rep = validate_option_quote_batch(
            quotes,
            contracts_by_id=contracts_by_id,
            calendar=self._calendar,
            clock_utc=clock_utc,
            policy=self._quality_policy,
        )

        rej_findings: list[FoundationQualityFinding] = [
            FoundationQualityFinding(
                control_name="bhavcopy_row_validation",
                item_key=f"row_{r.row_number}:{r.raw_symbol or 'unknown'}",
                finding=r.finding,
                rejected=True,
            )
            for r in adapter_res.parse_result.rejected_rows
        ]
        grade_counts: dict[str, int] = {}
        finding_counts: dict[str, int] = {}
        crossed_or_stale = 0
        accepted_quotes: list[HistoricalOptionQuote] = []
        accepted_grades: list[HistoricalDataGrade] = []
        accepted_records = []

        for rf in rej_findings:
            c_key = rf.finding.code.value
            finding_counts[c_key] = finding_counts.get(c_key, 0) + 1

        for idx, assess in enumerate(batch_rep.assessments):
            g_key = assess.grade.value
            grade_counts[g_key] = grade_counts.get(g_key, 0) + 1
            for f in assess.findings:
                finding_counts[f.code.value] = finding_counts.get(f.code.value, 0) + 1
                if f.code in (
                    HistoricalValidationCode.CROSSED_MARKET,
                    HistoricalValidationCode.STALE_OBSERVATION,
                ):
                    crossed_or_stale += 1
            if assess.is_rejected:
                rej_findings.append(
                    FoundationQualityFinding(
                        control_name="quote_quality_gate",
                        item_key=quotes[idx].canonical_instrument_id,
                        finding=assess.findings[0],
                        rejected=True,
                    )
                )
            else:
                accepted_quotes.append(quotes[idx])
                accepted_grades.append(assess.grade)
                accepted_records.append(adapter_res.records[idx])

        failures: list[str] = []
        if adapter_res.parse_result.total_data_rows == 0:
            failures.append("Bhavcopy file contains zero data rows.")
        if rej_findings:
            failures.append(f"{len(rej_findings)} record(s) failed Bhavcopy/quality validation.")
        if not accepted_records and not failures:
            failures.append("Bhavcopy ingestion produced zero accepted option records.")

        # Assemble EOD chains in memory BEFORE committing analytical SQLite/Parquet tiers
        assembled: list[ChainAssemblyResult] = []
        if assemble_eod_chains and accepted_quotes and not (fail_on_quality_rejection and failures):
            und_lookup: dict[tuple[str, date], HistoricalUnderlyingObservation] = {
                (u.underlying_id, u.observation_timestamp_utc.astimezone(_IST).date()): u
                for u in adapter_res.underlying_observations
            }
            if underlying_observations_by_key:
                und_lookup.update(underlying_observations_by_key)

            grouped: dict[tuple[str, date], list[HistoricalOptionQuote]] = {}
            for q in accepted_quotes:
                con = contracts_by_id[q.canonical_instrument_id]
                dt_ist = q.observation_timestamp_utc.astimezone(_IST).date()
                grouped.setdefault((con.underlying_instrument_id, dt_ist), []).append(q)

            for (uid, dt_ist), g_quotes in sorted(grouped.items()):
                u_obs = und_lookup.get((uid, dt_ist))
                if u_obs is None:
                    raise FoundationValidationError(
                        f"Missing HistoricalUnderlyingObservation for '{uid}' on "
                        f"{dt_ist.isoformat()} required for EOD option chain assembly."
                    )
                chain_mode = (
                    ChainAssemblyMode.EOD_SETTLEMENT_AS_AVAILABLE
                    if manifest.data_origin != DataOrigin.OBSERVED
                    else ChainAssemblyMode.OBSERVED_L1_QUOTES
                )
                c_res = assemble_option_chain_snapshot(
                    snapshot_id=f"chain_{uid}_{dt_ist.isoformat()}_{manifest.dataset_version}",
                    underlying=u_obs,
                    quotes=g_quotes,
                    mode=chain_mode,
                    contracts_by_id=contracts_by_id,
                    calendar=self._calendar,
                    clock_utc=clock_utc,
                    policy=self._quality_policy,
                )
                assembled.append(c_res)

        if fail_on_quality_rejection and failures:
            q_rep = FoundationQualityReport(
                report_id=f"qr_{ing_id}",
                ingestion_id=ing_id,
                dataset_kind=manifest.dataset_kind,
                dataset_version=manifest.dataset_version,
                evaluated_count=adapter_res.parse_result.total_data_rows,
                accepted_count=len(accepted_records),
                rejected_count=len(rej_findings),
                crossed_or_stale_count=crossed_or_stale,
                grade_counts=grade_counts,
                finding_counts_by_code=finding_counts,
                rejected_items=tuple(rej_findings[:200]),
                passed_fail_closed_gate=False,
                failures=tuple(failures),
            )
            self._repo.foundation_store.save_quality_report(q_rep)
            raise FoundationValidationError(
                f"Bhavcopy ingestion '{ing_id}' failed fail-closed integrity gate: {failures[0]}"
            )

        if contracts:
            self._repo.save_option_contracts(
                contracts, conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP
            )
        if adapter_res.observed_lot_sizes:
            self._repo.foundation_store.save_lot_size_history(adapter_res.observed_lot_sizes)
        if adapter_res.underlying_observations:
            self._repo.save_underlying_observations(
                adapter_res.underlying_observations, conflict_policy=self._conflict_policy
            )

        q_write = self._repo.save_option_quotes(
            accepted_quotes,
            grades=accepted_grades,
            conflict_policy=self._conflict_policy,
        )
        accepted_keys = {
            (q.canonical_instrument_id, q.observation_timestamp_utc) for q in accepted_quotes
        }
        kept_bars = tuple(
            b
            for b in adapter_res.parse_result.price_bars
            if (b.canonical_instrument_id, b.observation_timestamp_utc) in accepted_keys
        )
        if kept_bars:
            self._repo.save_price_bars(kept_bars, conflict_policy=self._conflict_policy)

        for c_res in assembled:
            self._repo.save_option_chain_snapshot(
                c_res.snapshot, conflict_policy=self._conflict_policy
            )

        pq_res: ParquetWriteResult | None = None
        if accepted_records:
            pq_res = self._repo.parquet_store.write_records(
                dataset_kind=manifest.dataset_kind,
                dataset_version=manifest.dataset_version,
                records=accepted_records,
                sort_keys=("trade_date", "canonical_contract_id"),
            )
        try:
            self._repo.foundation_store.save_bhavcopy_records(accepted_records)
        except Exception:
            if pq_res is not None and not pq_res.is_idempotent_replay:
                shutil.rmtree(pq_res.parquet_path.parent, ignore_errors=True)
            raise

        if q_write.conflict_count > 0:
            failures.append(
                f"{q_write.conflict_count} record(s) triggered catalog conflicts "
                f"(policy={self._conflict_policy.value})."
            )

        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=adapter_res.parse_result.total_data_rows,
            accepted_count=len(accepted_records),
            rejected_count=len(rej_findings),
            duplicate_count=q_write.exact_duplicate_count,
            conflict_count=q_write.conflict_count,
            crossed_or_stale_count=crossed_or_stale,
            grade_counts=grade_counts,
            finding_counts_by_code=finding_counts,
            rejected_items=tuple(rej_findings[:200]),
            passed_fail_closed_gate=(
                len(rej_findings) == 0 and q_write.conflict_count == 0 and not failures
            ),
            failures=tuple(failures),
        )
        self._repo.foundation_store.save_quality_report(q_rep)

        snap = (
            create_dataset_snapshot(
                self._repo.catalog_store,
                query=HistoricalQueryFilter(clock_utc=clock_utc, limit=25_000),
                quality_policy=self._quality_policy,
                snapshot_id=f"snap_{ing_id}",
            )
            if create_snapshot
            else None
        )
        tiers = [FoundationStorageTier.RAW_IMMUTABLE, FoundationStorageTier.CANONICAL_SQLITE]
        if pq_res is not None:
            tiers.append(FoundationStorageTier.NORMALIZED_PARQUET)

        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=pq_res.canonical_content_sha256 if pq_res is not None else None,
            storage_tiers=tuple(tiers),
            submitted_count=adapter_res.parse_result.total_data_rows,
            accepted_count=len(accepted_records),
            rejected_count=len(rej_findings),
            duplicate_count=q_write.exact_duplicate_count,
            conflict_count=q_write.conflict_count,
            persisted_count=q_write.inserted_count + q_write.distinct_source_count,
            is_idempotent_replay=archived.is_idempotent_replay
            and (pq_res.is_idempotent_replay if pq_res is not None else False),
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return FoundationIngestionOutcome(
            ingestion_record=ing_rec,
            quality_report=q_rep,
            manifest=manifest,
            parquet_write=pq_res,
            dataset_snapshot=snap,
            assembled_chains=tuple(assembled),
        )

    def _persist_equity_eod_records(
        self,
        *,
        ing_id: str,
        records: Sequence[EquityIndexEodRecord],
        manifest: SourceManifest,
        archived_replay: bool,
        t0: datetime,
        clock_utc: datetime | None = None,
        expected_session_range: tuple[date, date] | None = None,
        create_snapshot: bool = True,
    ) -> FoundationIngestionOutcome:
        """Validate, persist, and snapshot canonical EquityIndexEodRecord rows."""
        if not records:
            raise FoundationValidationError("Cannot ingest empty equity/index EOD records.")
        bars: list[HistoricalPriceBar] = [r.to_historical_price_bar() for r in records]
        rejected: list[FoundationQualityFinding] = []
        accepted_recs: list[EquityIndexEodRecord] = []
        accepted_bars: list[HistoricalPriceBar] = []
        accepted_grades: list[HistoricalDataGrade] = []
        grade_counts: dict[str, int] = {}
        finding_counts: dict[str, int] = {}

        for rec, bar in zip(records, bars, strict=True):
            assess = assess_price_bar_quality(bar, calendar=self._calendar, clock_utc=clock_utc)
            gkey = assess.grade.value
            grade_counts[gkey] = grade_counts.get(gkey, 0) + 1
            for f in assess.findings:
                finding_counts[f.code.value] = finding_counts.get(f.code.value, 0) + 1
            if assess.is_rejected:
                rejected.append(
                    FoundationQualityFinding(
                        control_name="price_bar_quality_gate",
                        item_key=rec.canonical_instrument_id,
                        finding=assess.findings[0],
                        rejected=True,
                    )
                )
            else:
                accepted_recs.append(rec)
                accepted_bars.append(bar)
                accepted_grades.append(assess.grade)

        missing_dates: tuple[date, ...] = ()
        if expected_session_range is not None:
            if self._calendar is None:
                raise FoundationValidationError(
                    "expected_session_range requires a configured HistoricalExchangeCalendar."
                )
            obs_dates = [r.observation_timestamp_utc.astimezone(_IST).date() for r in accepted_recs]
            missing_dates = detect_missing_sessions(
                calendar=self._calendar,
                observed_dates=obs_dates,
                start_date=expected_session_range[0],
                end_date=expected_session_range[1],
            )
            if missing_dates:
                finding_counts["MISSING_TRADING_SESSIONS"] = len(missing_dates)

        if rejected or missing_dates:
            failures = []
            if rejected:
                failures.append(f"{len(rejected)} equity/index OHLCV bar(s) failed quality gate.")
            if missing_dates:
                failures.append(f"{len(missing_dates)} expected trading session(s) missing.")
            q_rep = FoundationQualityReport(
                report_id=f"qr_{ing_id}",
                ingestion_id=ing_id,
                dataset_kind=manifest.dataset_kind,
                dataset_version=manifest.dataset_version,
                evaluated_count=len(records),
                accepted_count=len(accepted_recs),
                rejected_count=len(rejected),
                missing_session_dates=missing_dates,
                grade_counts=grade_counts,
                finding_counts_by_code=finding_counts,
                rejected_items=tuple(rejected[:200]),
                passed_fail_closed_gate=False,
                failures=tuple(failures),
            )
            self._repo.foundation_store.save_quality_report(q_rep)
            raise FoundationValidationError("; ".join(failures))

        pq_res = self._repo.parquet_store.write_records(
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            records=accepted_recs,
            sort_keys=("observation_timestamp_utc", "canonical_instrument_id"),
        )
        try:
            bar_write = self._repo.save_price_bars(
                accepted_bars, grades=accepted_grades, conflict_policy=self._conflict_policy
            )
            self._repo.foundation_store.save_equity_eod_records(accepted_recs)
        except Exception:
            if not pq_res.is_idempotent_replay:
                shutil.rmtree(pq_res.parquet_path.parent, ignore_errors=True)
            raise
        eq_failures = (
            (f"{bar_write.conflict_count} equity/index bar conflict(s) detected.",)
            if bar_write.conflict_count > 0
            else ()
        )
        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=len(records),
            accepted_count=len(accepted_recs),
            rejected_count=0,
            duplicate_count=bar_write.exact_duplicate_count,
            conflict_count=bar_write.conflict_count,
            grade_counts=grade_counts,
            finding_counts_by_code=finding_counts,
            passed_fail_closed_gate=(bar_write.conflict_count == 0),
            failures=eq_failures,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        snap = (
            create_dataset_snapshot(
                self._repo.catalog_store,
                query=HistoricalQueryFilter(clock_utc=clock_utc, limit=25_000),
                quality_policy=self._quality_policy,
                snapshot_id=f"snap_{ing_id}",
            )
            if create_snapshot
            else None
        )
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=pq_res.canonical_content_sha256,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
                FoundationStorageTier.NORMALIZED_PARQUET,
            ),
            submitted_count=len(records),
            accepted_count=len(accepted_recs),
            rejected_count=0,
            duplicate_count=bar_write.exact_duplicate_count,
            conflict_count=bar_write.conflict_count,
            persisted_count=bar_write.inserted_count + bar_write.distinct_source_count,
            is_idempotent_replay=archived_replay and pq_res.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return FoundationIngestionOutcome(
            ingestion_record=ing_rec,
            quality_report=q_rep,
            manifest=manifest,
            parquet_write=pq_res,
            dataset_snapshot=snap,
        )

    def ingest_canonical_equity_eod(
        self,
        records_or_path: Sequence[Mapping[str, Any]] | str | Path,
        *,
        manifest: SourceManifest,
        ingestion_id: str | None = None,
        clock_utc: datetime | None = None,
        expected_session_range: tuple[date, date] | None = None,
        create_snapshot: bool = True,
    ) -> FoundationIngestionOutcome:
        """Ingest canonical NSE equity/index daily OHLCV records with session & bar controls."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_eq_{uuid.uuid4().hex[:12]}"
        if expected_session_range is not None and self._calendar is None:
            raise FoundationValidationError(
                "expected_session_range requires a configured HistoricalExchangeCalendar."
            )
        raw_bytes = _read_bounded_json_input_bytes(records_or_path)
        records = parse_canonical_equity_eod_bundle(records_or_path, manifest=manifest)
        if not records:
            raise FoundationValidationError("Cannot ingest empty canonical equity EOD bundle.")
        archived = self._repo.raw_archive.seal_bytes(raw_bytes, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)
        return self._persist_equity_eod_records(
            ing_id=ing_id,
            records=records,
            manifest=manifest,
            archived_replay=archived.is_idempotent_replay,
            t0=t0,
            clock_utc=clock_utc,
            expected_session_range=expected_session_range,
            create_snapshot=create_snapshot,
        )

    def ingest_nse_cm_eod_file(
        self,
        source_path: str | Path,
        *,
        manifest: SourceManifest,
        filter_symbols: Sequence[str] | None = None,
        filter_series: Sequence[str] = ("EQ",),
        ingestion_id: str | None = None,
        clock_utc: datetime | None = None,
        expected_session_range: tuple[date, date] | None = None,
        create_snapshot: bool = True,
    ) -> FoundationIngestionOutcome:
        """Ingest verified NSE Legacy or UDiFF CM Equity EOD CSV/ZIP file."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_cm_{uuid.uuid4().hex[:12]}"
        if expected_session_range is not None and self._calendar is None:
            raise FoundationValidationError(
                "expected_session_range requires a configured HistoricalExchangeCalendar."
            )
        if manifest.dataset_kind != FoundationDatasetKind.EQUITY_INDEX_EOD:
            raise FoundationValidationError("manifest.dataset_kind must be EQUITY_INDEX_EOD.")
        archived = self._repo.raw_archive.seal_file(source_path, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)
        cm_out = parse_nse_cm_equity_eod_adapter(
            archived.artifact_path,
            manifest=manifest,
            filter_symbols=filter_symbols,
            filter_series=filter_series,
            available_at_utc=manifest.available_at_utc,
        )
        return self._persist_equity_eod_records(
            ing_id=ing_id,
            records=cm_out.records,
            manifest=manifest,
            archived_replay=archived.is_idempotent_replay,
            t0=t0,
            clock_utc=clock_utc,
            expected_session_range=expected_session_range,
            create_snapshot=create_snapshot,
        )

    def _persist_india_vix_rows(
        self,
        *,
        ing_id: str,
        vix_rows: Sequence[IndiaVixObservation],
        manifest: SourceManifest,
        archived_replay: bool,
        t0: datetime,
        clock_utc: datetime | None = None,
        expected_session_range: tuple[date, date] | None = None,
    ) -> FoundationIngestionOutcome:
        """Validate and persist India VIX observations across SQLite and Parquet."""
        if not vix_rows:
            raise FoundationValidationError("Cannot ingest empty India VIX observations.")
        bars = [v.to_historical_price_bar() for v in vix_rows]
        rejected: list[FoundationQualityFinding] = []
        accepted_rows: list[IndiaVixObservation] = []
        accepted_bars: list[HistoricalPriceBar] = []
        accepted_grades: list[HistoricalDataGrade] = []
        grade_counts: dict[str, int] = {}
        finding_counts: dict[str, int] = {}

        for v_row, bar in zip(vix_rows, bars, strict=True):
            assess = assess_price_bar_quality(bar, calendar=self._calendar, clock_utc=clock_utc)
            gkey = assess.grade.value
            grade_counts[gkey] = grade_counts.get(gkey, 0) + 1
            for f in assess.findings:
                finding_counts[f.code.value] = finding_counts.get(f.code.value, 0) + 1
            if assess.is_rejected:
                rejected.append(
                    FoundationQualityFinding(
                        control_name="india_vix_quality_gate",
                        item_key=v_row.canonical_instrument_id,
                        finding=assess.findings[0],
                        rejected=True,
                    )
                )
            else:
                accepted_rows.append(v_row)
                accepted_bars.append(bar)
                accepted_grades.append(assess.grade)

        missing_dates: tuple[date, ...] = ()
        if expected_session_range is not None:
            if self._calendar is None:
                raise FoundationValidationError(
                    "expected_session_range requires a configured HistoricalExchangeCalendar."
                )
            obs_dates = [r.observation_timestamp_utc.astimezone(_IST).date() for r in accepted_rows]
            missing_dates = detect_missing_sessions(
                calendar=self._calendar,
                observed_dates=obs_dates,
                start_date=expected_session_range[0],
                end_date=expected_session_range[1],
            )
            if missing_dates:
                finding_counts["MISSING_TRADING_SESSIONS"] = len(missing_dates)

        if rejected or missing_dates:
            failures: list[str] = []
            if rejected:
                failures.append(f"{len(rejected)} India VIX observation(s) failed quality gate.")
            if missing_dates:
                failures.append(f"{len(missing_dates)} expected trading session(s) missing.")
            q_rep = FoundationQualityReport(
                report_id=f"qr_{ing_id}",
                ingestion_id=ing_id,
                dataset_kind=manifest.dataset_kind,
                dataset_version=manifest.dataset_version,
                evaluated_count=len(vix_rows),
                accepted_count=len(accepted_rows),
                rejected_count=len(rejected),
                missing_session_dates=missing_dates,
                grade_counts=grade_counts,
                finding_counts_by_code=finding_counts,
                rejected_items=tuple(rejected[:200]),
                passed_fail_closed_gate=False,
                failures=tuple(failures),
            )
            self._repo.foundation_store.save_quality_report(q_rep)
            raise FoundationValidationError("; ".join(failures))

        pq_res = self._repo.parquet_store.write_records(
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            records=accepted_rows,
            sort_keys=("observation_timestamp_utc",),
        )
        try:
            bar_write = self._repo.save_price_bars(
                accepted_bars, grades=accepted_grades, conflict_policy=self._conflict_policy
            )
            v_write = self._repo.foundation_store.save_india_vix(accepted_rows)
        except Exception:
            if not pq_res.is_idempotent_replay:
                shutil.rmtree(pq_res.parquet_path.parent, ignore_errors=True)
            raise
        vix_failures = (
            (f"{bar_write.conflict_count} India VIX price bar conflict(s) detected.",)
            if bar_write.conflict_count > 0
            else ()
        )
        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=len(vix_rows),
            accepted_count=len(accepted_rows),
            rejected_count=0,
            duplicate_count=bar_write.exact_duplicate_count + v_write["duplicates"],
            conflict_count=bar_write.conflict_count,
            grade_counts=grade_counts,
            finding_counts_by_code=finding_counts,
            passed_fail_closed_gate=(bar_write.conflict_count == 0),
            failures=vix_failures,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=pq_res.canonical_content_sha256,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
                FoundationStorageTier.NORMALIZED_PARQUET,
            ),
            submitted_count=len(vix_rows),
            accepted_count=len(accepted_rows),
            rejected_count=0,
            duplicate_count=bar_write.exact_duplicate_count + v_write["duplicates"],
            conflict_count=bar_write.conflict_count,
            persisted_count=v_write["inserted"],
            is_idempotent_replay=archived_replay and pq_res.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return FoundationIngestionOutcome(
            ingestion_record=ing_rec,
            quality_report=q_rep,
            manifest=manifest,
            parquet_write=pq_res,
        )

    def ingest_india_vix(
        self,
        records_or_path: Sequence[Mapping[str, Any]] | str | Path,
        *,
        manifest: SourceManifest,
        ingestion_id: str | None = None,
        clock_utc: datetime | None = None,
        expected_session_range: tuple[date, date] | None = None,
    ) -> FoundationIngestionOutcome:
        """Ingest canonical India VIX observations with quality & session checks."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_vix_{uuid.uuid4().hex[:12]}"
        if expected_session_range is not None and self._calendar is None:
            raise FoundationValidationError(
                "expected_session_range requires a configured HistoricalExchangeCalendar."
            )
        raw_bytes = _read_bounded_json_input_bytes(records_or_path)
        vix_rows = parse_canonical_india_vix_bundle(records_or_path, manifest=manifest)
        if not vix_rows:
            raise FoundationValidationError("Cannot ingest empty canonical India VIX bundle.")
        archived = self._repo.raw_archive.seal_bytes(raw_bytes, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)
        return self._persist_india_vix_rows(
            ing_id=ing_id,
            vix_rows=vix_rows,
            manifest=manifest,
            archived_replay=archived.is_idempotent_replay,
            t0=t0,
            clock_utc=clock_utc,
            expected_session_range=expected_session_range,
        )

    def ingest_nse_indices_daily_file(
        self,
        source_path: str | Path,
        *,
        manifest: SourceManifest,
        target_index_names: Sequence[str] | None = None,
        ingestion_id: str | None = None,
        clock_utc: datetime | None = None,
        expected_session_range: tuple[date, date] | None = None,
        create_snapshot: bool = True,
    ) -> FoundationIngestionOutcome:
        """Ingest verified NSE `ind_close_all_DDMMYYYY.csv` for India VIX or Equity Index EOD."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_idx_{uuid.uuid4().hex[:12]}"
        if expected_session_range is not None and self._calendar is None:
            raise FoundationValidationError(
                "expected_session_range requires a configured HistoricalExchangeCalendar."
            )
        if manifest.dataset_kind not in (
            FoundationDatasetKind.INDIA_VIX,
            FoundationDatasetKind.EQUITY_INDEX_EOD,
        ):
            raise FoundationValidationError(
                "NSE_INDICES_DAILY_CSV requires INDIA_VIX or EQUITY_INDEX_EOD dataset_kind."
            )
        archived = self._repo.raw_archive.seal_file(source_path, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)
        parsed = parse_nse_indices_daily_adapter(
            archived.artifact_path,
            manifest=manifest,
            target_index_names=target_index_names,
            available_at_utc=manifest.available_at_utc,
        )
        if manifest.dataset_kind == FoundationDatasetKind.INDIA_VIX:
            return self._persist_india_vix_rows(
                ing_id=ing_id,
                vix_rows=parsed.india_vix_observations,
                manifest=manifest,
                archived_replay=archived.is_idempotent_replay,
                t0=t0,
                clock_utc=clock_utc,
                expected_session_range=expected_session_range,
            )
        return self._persist_equity_eod_records(
            ing_id=ing_id,
            records=parsed.index_records,
            manifest=manifest,
            archived_replay=archived.is_idempotent_replay,
            t0=t0,
            clock_utc=clock_utc,
            expected_session_range=expected_session_range,
            create_snapshot=create_snapshot,
        )

    def ingest_risk_free_rates(
        self,
        records_or_path: Sequence[Mapping[str, Any]] | str | Path,
        *,
        manifest: SourceManifest,
        ingestion_id: str | None = None,
    ) -> FoundationIngestionOutcome:
        """Ingest canonical RBI/FBIL risk-free reference rate curve records."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_rf_{uuid.uuid4().hex[:12]}"
        raw_bytes = _read_bounded_json_input_bytes(records_or_path)
        rates: tuple[RiskFreeRateObservation, ...] = parse_canonical_risk_free_rate_bundle(
            records_or_path, manifest=manifest
        )
        if not rates:
            raise FoundationValidationError("Cannot ingest empty risk-free rate bundle.")
        archived = self._repo.raw_archive.seal_bytes(raw_bytes, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)

        pq_res = self._repo.parquet_store.write_records(
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            records=rates,
            sort_keys=("observation_date", "benchmark", "tenor_days"),
        )
        try:
            r_write = self._repo.foundation_store.save_risk_free_rates(rates)
        except Exception:
            if not pq_res.is_idempotent_replay:
                shutil.rmtree(pq_res.parquet_path.parent, ignore_errors=True)
            raise
        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=len(rates),
            accepted_count=len(rates),
            rejected_count=0,
            duplicate_count=r_write["duplicates"],
            passed_fail_closed_gate=True,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=pq_res.canonical_content_sha256,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
                FoundationStorageTier.NORMALIZED_PARQUET,
            ),
            submitted_count=len(rates),
            accepted_count=len(rates),
            rejected_count=0,
            duplicate_count=r_write["duplicates"],
            conflict_count=0,
            persisted_count=r_write["inserted"],
            is_idempotent_replay=archived.is_idempotent_replay and pq_res.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return FoundationIngestionOutcome(
            ingestion_record=ing_rec,
            quality_report=q_rep,
            manifest=manifest,
            parquet_write=pq_res,
        )

    def ingest_upstox_bod_instruments(
        self,
        bod_json_path: str | Path,
        *,
        manifest: SourceManifest,
        effective_from_utc: datetime,
        ingestion_id: str | None = None,
        reference_date: date | None = None,
        default_exercise_style: ExerciseStyle | None = ExerciseStyle.EUROPEAN,
        filter_underlyings: Sequence[str] | None = None,
    ) -> tuple[FoundationIngestionOutcome, UpstoxBodAdapterOutput]:
        """Ingest verified Upstox BOD JSON fixture/file across all tiers."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_bod_{uuid.uuid4().hex[:12]}"
        if manifest.dataset_kind != FoundationDatasetKind.INSTRUMENT_MASTER:
            raise FoundationValidationError(
                "ingest_upstox_bod_instruments requires manifest.dataset_kind == INSTRUMENT_MASTER."
            )
        if manifest.source_format != SourceFormatKind.UPSTOX_BOD_JSON:
            raise UnverifiedSourceFormatError(
                f"Expected UPSTOX_BOD_JSON source_format, got '{manifest.source_format.value}'."
            )
        archived = self._repo.raw_archive.seal_file(bod_json_path, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)

        bod = parse_upstox_bod_instruments_adapter(
            archived.artifact_path,
            dataset_version=manifest.dataset_version,
            effective_from_utc=effective_from_utc,
            available_at_utc=manifest.available_at_utc,
            data_origin=manifest.data_origin,
            circular_reference=manifest.circular_or_doc_reference,
            reference_date=reference_date,
            default_exercise_style=default_exercise_style,
            source_manifest_id=manifest.manifest_id,
            filter_underlyings=filter_underlyings,
        )
        pq_res = self._repo.parquet_store.write_records(
            dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
            dataset_version=manifest.dataset_version,
            records=bod.instrument_master_records,
            sort_keys=("version",),
        )
        try:
            iv_w = self._repo.save_instrument_versions(
                bod.instrument_versions, conflict_policy=self._conflict_policy
            )
            oc_w = self._repo.save_option_contracts(
                bod.option_contracts, conflict_policy=self._conflict_policy
            )
            if bod.contract_specs:
                self._repo.foundation_store.save_contract_specs(bod.contract_specs)
        except Exception:
            if not pq_res.is_idempotent_replay:
                shutil.rmtree(pq_res.parquet_path.parent, ignore_errors=True)
            raise
        bod_conflicts = iv_w.conflict_count + oc_w.conflict_count
        bod_failures = (
            (f"{bod_conflicts} instrument/contract conflict(s) detected.",)
            if bod_conflicts > 0
            else ()
        )
        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=bod.total_raw_rows,
            accepted_count=len(bod.instrument_versions),
            rejected_count=bod.skipped_unsupported_count,
            duplicate_count=iv_w.exact_duplicate_count + oc_w.exact_duplicate_count,
            conflict_count=bod_conflicts,
            passed_fail_closed_gate=(bod_conflicts == 0),
            failures=bod_failures,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=pq_res.canonical_content_sha256,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
                FoundationStorageTier.NORMALIZED_PARQUET,
            ),
            submitted_count=bod.total_raw_rows,
            accepted_count=len(bod.instrument_versions),
            rejected_count=bod.skipped_unsupported_count,
            duplicate_count=iv_w.exact_duplicate_count + oc_w.exact_duplicate_count,
            conflict_count=iv_w.conflict_count + oc_w.conflict_count,
            persisted_count=(
                iv_w.inserted_count
                + iv_w.distinct_source_count
                + oc_w.inserted_count
                + oc_w.distinct_source_count
            ),
            is_idempotent_replay=archived.is_idempotent_replay and pq_res.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return (
            FoundationIngestionOutcome(
                ingestion_record=ing_rec,
                quality_report=q_rep,
                manifest=manifest,
                parquet_write=pq_res,
            ),
            bod,
        )

    def ingest_circular_reference_bundle(
        self,
        bundle_or_path: Mapping[str, Any] | str | Path,
        *,
        manifest: SourceManifest,
        ingestion_id: str | None = None,
    ) -> tuple[FoundationIngestionOutcome, CircularReferenceBundleOutput]:
        """Ingest effective-dated lot sizes, expiry rules, calendars, CA & fee schedules."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_circ_{uuid.uuid4().hex[:12]}"
        raw_bytes = _read_bounded_json_input_bytes(bundle_or_path)
        archived = self._repo.raw_archive.seal_bytes(raw_bytes, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)

        bundle = parse_canonical_circular_reference_bundle(bundle_or_path, manifest=manifest)
        total = (
            len(bundle.lot_sizes)
            + len(bundle.expiry_schedules)
            + len(bundle.calendars)
            + len(bundle.corporate_actions)
            + len(bundle.fee_schedules)
        )
        persisted_total = 0
        dup_total = 0
        if bundle.lot_sizes:
            res_l = self._repo.foundation_store.save_lot_size_history(bundle.lot_sizes)
            persisted_total += res_l["inserted"]
            dup_total += res_l["duplicates"]
        if bundle.expiry_schedules:
            res_e = self._repo.foundation_store.save_expiry_schedules(bundle.expiry_schedules)
            persisted_total += res_e["inserted"]
            dup_total += res_e["duplicates"]
        if bundle.calendars:
            res_c = self._repo.foundation_store.save_trading_calendars(bundle.calendars)
            persisted_total += res_c["inserted"]
            dup_total += res_c["duplicates"]
        if bundle.corporate_actions:
            res_ca = self._repo.foundation_store.save_corporate_actions(bundle.corporate_actions)
            persisted_total += res_ca["inserted"]
            dup_total += res_ca["duplicates"]
        if bundle.fee_schedules:
            res_f = self._repo.foundation_store.save_fee_schedules(bundle.fee_schedules)
            persisted_total += res_f["inserted"]
            dup_total += res_f["duplicates"]

        _ = validate_dataset_version(manifest.dataset_version)

        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=total,
            accepted_count=total,
            rejected_count=0,
            duplicate_count=dup_total,
            passed_fail_closed_gate=True,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=None,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
            ),
            submitted_count=total,
            accepted_count=total,
            rejected_count=0,
            duplicate_count=dup_total,
            conflict_count=0,
            persisted_count=persisted_total,
            is_idempotent_replay=archived.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return (
            FoundationIngestionOutcome(
                ingestion_record=ing_rec,
                quality_report=q_rep,
                manifest=manifest,
            ),
            bundle,
        )

    def ingest_nse_fo_mktlots_file(
        self,
        source_path: str | Path,
        *,
        manifest: SourceManifest,
        effective_from_date: date,
        circular_reference: str | None = None,
        filter_symbols: Sequence[str] | None = None,
        ingestion_id: str | None = None,
    ) -> tuple[FoundationIngestionOutcome, FoMktLotsAdapterOutput]:
        """Ingest verified NSE `fo_mktlots.csv` snapshot into lot_size_history."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_lots_{uuid.uuid4().hex[:12]}"
        if manifest.dataset_kind != FoundationDatasetKind.LOT_SIZE_HISTORY:
            raise FoundationValidationError("manifest.dataset_kind must be LOT_SIZE_HISTORY.")
        archived = self._repo.raw_archive.seal_file(source_path, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)

        parsed = parse_nse_fo_mktlots_adapter(
            archived.artifact_path,
            manifest=manifest,
            effective_from_date=effective_from_date,
            circular_reference=circular_reference,
            filter_symbols=filter_symbols,
        )
        res = self._repo.foundation_store.save_lot_size_history(parsed.lot_size_records)
        total = len(parsed.lot_size_records)
        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=total,
            accepted_count=total,
            rejected_count=0,
            duplicate_count=res["duplicates"],
            passed_fail_closed_gate=True,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=None,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
            ),
            submitted_count=total,
            accepted_count=total,
            rejected_count=0,
            duplicate_count=res["duplicates"],
            conflict_count=0,
            persisted_count=res["inserted"],
            is_idempotent_replay=archived.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return (
            FoundationIngestionOutcome(
                ingestion_record=ing_rec,
                quality_report=q_rep,
                manifest=manifest,
            ),
            parsed,
        )

    def ingest_nse_equity_master_file(
        self,
        source_path: str | Path,
        *,
        manifest: SourceManifest,
        filter_symbols: Sequence[str] | None = None,
        ingestion_id: str | None = None,
    ) -> tuple[FoundationIngestionOutcome, tuple[NseEquityMasterEntry, ...]]:
        """Ingest verified NSE `EQUITY_L.csv` listed equities across Raw, SQLite, and Parquet."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_eqm_{uuid.uuid4().hex[:12]}"
        if manifest.dataset_kind != FoundationDatasetKind.INSTRUMENT_MASTER:
            raise FoundationValidationError("manifest.dataset_kind must be INSTRUMENT_MASTER.")
        archived = self._repo.raw_archive.seal_file(source_path, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)

        entries = parse_nse_equity_master_adapter(
            archived.artifact_path,
            manifest=manifest,
            filter_symbols=filter_symbols,
        )
        if not entries:
            raise FoundationValidationError(
                "EQUITY_L.csv ingestion produced zero matching equities."
            )

        versions: list[HistoricalInstrumentVersion] = []
        for entry in entries:
            eff_from = datetime.combine(entry.date_of_listing, datetime.min.time(), tzinfo=UTC)
            eff_from = eff_from.replace(hour=3, minute=45)
            avail = min(eff_from, manifest.available_at_utc)
            if eff_from > manifest.available_at_utc:
                eff_from = manifest.available_at_utc
            versions.append(
                HistoricalInstrumentVersion(
                    canonical_instrument_id=f"NSE:CM:{entry.symbol}:{entry.series}:V1",
                    underlying_id=f"NSE:EQ:{entry.symbol}",
                    exchange="NSE",
                    segment="CM",
                    instrument_kind=InstrumentKind.EQUITY,
                    trading_symbol=entry.symbol,
                    currency="INR",
                    status=InstrumentStatus.ACTIVE,
                    effective_from_utc=eff_from,
                    available_at_utc=avail,
                    isin=entry.isin,
                    source_provider=manifest.source_identifier,
                )
            )
        pq_res = self._repo.parquet_store.write_records(
            dataset_kind=FoundationDatasetKind.INSTRUMENT_MASTER,
            dataset_version=manifest.dataset_version,
            records=versions,
            sort_keys=("canonical_instrument_id",),
        )
        try:
            iv_w = self._repo.save_instrument_versions(
                versions, conflict_policy=self._conflict_policy
            )
        except Exception:
            if not pq_res.is_idempotent_replay:
                shutil.rmtree(pq_res.parquet_path.parent, ignore_errors=True)
            raise

        eq_conflicts = iv_w.conflict_count
        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=len(entries),
            accepted_count=len(versions),
            rejected_count=0,
            duplicate_count=iv_w.exact_duplicate_count,
            conflict_count=eq_conflicts,
            passed_fail_closed_gate=(eq_conflicts == 0),
            failures=(
                (f"{eq_conflicts} EQUITY_L.csv version conflict(s) detected.",)
                if eq_conflicts > 0
                else ()
            ),
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=pq_res.canonical_content_sha256,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
                FoundationStorageTier.NORMALIZED_PARQUET,
            ),
            submitted_count=len(entries),
            accepted_count=len(versions),
            rejected_count=0,
            duplicate_count=iv_w.exact_duplicate_count,
            conflict_count=eq_conflicts,
            persisted_count=iv_w.inserted_count + iv_w.distinct_source_count,
            is_idempotent_replay=archived.is_idempotent_replay and pq_res.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return (
            FoundationIngestionOutcome(
                ingestion_record=ing_rec,
                quality_report=q_rep,
                manifest=manifest,
                parquet_write=pq_res,
            ),
            entries,
        )

    def ingest_rbi_wss_html_file(
        self,
        source_path: str | Path,
        *,
        manifest: SourceManifest,
        ingestion_id: str | None = None,
    ) -> tuple[FoundationIngestionOutcome, tuple[RiskFreeRateObservation, ...]]:
        """Ingest one official RBI WSS Rates HTML file across Raw, SQLite, and Parquet."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_rbi_wss_{uuid.uuid4().hex[:12]}"
        if manifest.dataset_kind != FoundationDatasetKind.RISK_FREE_RATE:
            raise FoundationValidationError("manifest.dataset_kind must be RISK_FREE_RATE.")
        if manifest.source_format != SourceFormatKind.RBI_WSS_RATES_HTML:
            raise UnverifiedSourceFormatError("manifest.source_format must be RBI_WSS_RATES_HTML.")
        archived = self._repo.raw_archive.seal_file(source_path, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)

        rates = parse_rbi_wss_rates_adapter(archived.artifact_path, manifest=manifest)
        pq_res = self._repo.parquet_store.write_records(
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            dataset_version=manifest.dataset_version,
            records=rates,
            sort_keys=("observation_date", "benchmark", "tenor_days"),
        )
        try:
            r_write = self._repo.foundation_store.save_risk_free_rates(rates)
        except Exception:
            if not pq_res.is_idempotent_replay:
                shutil.rmtree(pq_res.parquet_path.parent, ignore_errors=True)
            raise
        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=len(rates),
            accepted_count=len(rates),
            rejected_count=0,
            duplicate_count=r_write["duplicates"],
            passed_fail_closed_gate=True,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=pq_res.canonical_content_sha256,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
                FoundationStorageTier.NORMALIZED_PARQUET,
            ),
            submitted_count=len(rates),
            accepted_count=len(rates),
            rejected_count=0,
            duplicate_count=r_write["duplicates"],
            conflict_count=0,
            persisted_count=r_write["inserted"],
            is_idempotent_replay=archived.is_idempotent_replay and pq_res.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return (
            FoundationIngestionOutcome(
                ingestion_record=ing_rec,
                quality_report=q_rep,
                manifest=manifest,
                parquet_write=pq_res,
            ),
            rates,
        )

    def ingest_rbi_wss_html_batch(
        self,
        bulletins: Sequence[tuple[str | Path, SourceManifest]],
        *,
        consolidated_dataset_version: str,
        consolidated_manifest_id: str,
        ingestion_id: str | None = None,
    ) -> tuple[FoundationIngestionOutcome, tuple[RiskFreeRateObservation, ...]]:
        """Seal every RBI WSS HTML file raw, deduplicate causally oldest->newest, and persist."""
        if not bulletins:
            raise FoundationValidationError("bulletins sequence cannot be empty.")
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_rbi_batch_{uuid.uuid4().hex[:12]}"
        clean_ver = validate_dataset_version(
            consolidated_dataset_version, "consolidated_dataset_version"
        )
        ordered_inputs = sorted(bulletins, key=lambda pair: pair[1].available_at_utc)
        all_replays = True
        latest_by_key: dict[tuple[str, int, date], RiskFreeRateObservation] = {}
        canonical_list: list[RiskFreeRateObservation] = []
        raw_eval_count = 0
        last_manifest = ordered_inputs[-1][1]

        for src_p, man in ordered_inputs:
            if man.dataset_kind != FoundationDatasetKind.RISK_FREE_RATE:
                raise FoundationValidationError(
                    "All manifests must have dataset_kind RISK_FREE_RATE."
                )
            if man.source_format != SourceFormatKind.RBI_WSS_RATES_HTML:
                raise UnverifiedSourceFormatError("All manifests must use RBI_WSS_RATES_HTML.")
            archived = self._repo.raw_archive.seal_file(src_p, manifest=man)
            all_replays = all_replays and archived.is_idempotent_replay
            self._repo.foundation_store.save_source_manifest(man)
            parsed_rows = parse_rbi_wss_rates_adapter(archived.artifact_path, manifest=man)
            raw_eval_count += len(parsed_rows)
            for obs in parsed_rows:
                k = (obs.benchmark.value, obs.tenor_days, obs.observation_date)
                prev = latest_by_key.get(k)
                obs_iso = obs.observation_date.isoformat()
                if prev is None:
                    rec_out = obs.model_copy(
                        update={
                            "rate_id": f"rbi_wss_{obs.benchmark.value}_{obs_iso}_{clean_ver}",
                            "dataset_version": clean_ver,
                        }
                    )
                    latest_by_key[k] = rec_out
                    canonical_list.append(rec_out)
                elif prev.rate_annualized != obs.rate_annualized:
                    if obs.available_at_utc <= prev.available_at_utc:
                        raise FoundationValidationError(
                            f"Conflicting RBI WSS rate values at identical availability "
                            f"timestamp {obs.available_at_utc.isoformat()} for "
                            f"({obs.benchmark.value}, {obs.observation_date}): "
                            f"{prev.rate_annualized} vs {obs.rate_annualized}."
                        )
                    # Preserve initial causal print AND append revision with full UTC timestamp
                    rev_tag = obs.available_at_utc.strftime("%Y%m%dT%H%M%SZ")
                    rev_out = obs.model_copy(
                        update={
                            "rate_id": (
                                f"rbi_wss_{obs.benchmark.value}_{obs_iso}_r{rev_tag}_{clean_ver}"
                            ),
                            "dataset_version": clean_ver,
                        }
                    )
                    latest_by_key[k] = rev_out
                    canonical_list.append(rev_out)

        canonical_rates = tuple(
            sorted(
                canonical_list,
                key=lambda item: (
                    item.observation_date,
                    item.benchmark.value,
                    item.tenor_days,
                    item.available_at_utc,
                ),
            )
        )
        pq_res = self._repo.parquet_store.write_records(
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            dataset_version=clean_ver,
            records=canonical_rates,
            sort_keys=("observation_date", "benchmark", "tenor_days"),
        )
        try:
            r_write = self._repo.foundation_store.save_risk_free_rates(canonical_rates)
        except Exception:
            if not pq_res.is_idempotent_replay:
                shutil.rmtree(pq_res.parquet_path.parent, ignore_errors=True)
            raise

        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            dataset_version=clean_ver,
            evaluated_count=raw_eval_count,
            accepted_count=len(canonical_rates),
            rejected_count=0,
            duplicate_count=r_write["duplicates"],
            passed_fail_closed_gate=True,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        rep_manifest = last_manifest.model_copy(
            update={
                "manifest_id": consolidated_manifest_id,
            }
        )
        self._repo.foundation_store.save_source_manifest(rep_manifest)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=FoundationDatasetKind.RISK_FREE_RATE,
            dataset_version=clean_ver,
            source_manifest_id=rep_manifest.manifest_id,
            raw_sha256=rep_manifest.raw_sha256,
            normalized_sha256=pq_res.canonical_content_sha256,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
                FoundationStorageTier.NORMALIZED_PARQUET,
            ),
            submitted_count=raw_eval_count,
            accepted_count=len(canonical_rates),
            rejected_count=0,
            duplicate_count=r_write["duplicates"],
            conflict_count=0,
            persisted_count=r_write["inserted"],
            is_idempotent_replay=all_replays and pq_res.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return (
            FoundationIngestionOutcome(
                ingestion_record=ing_rec,
                quality_report=q_rep,
                manifest=rep_manifest,
                parquet_write=pq_res,
            ),
            canonical_rates,
        )

    def ingest_nse_corporate_actions_file(
        self,
        source_path: str | Path,
        *,
        manifest: SourceManifest,
        target_symbols: Sequence[str] | None = None,
        skip_underlying_action_dates: frozenset[tuple[str, str, date]] = frozenset(),
        ingestion_id: str | None = None,
    ) -> tuple[FoundationIngestionOutcome, tuple[Any, ...]]:
        """Ingest official NSE corporates-corporateActions JSON across Raw & SQLite."""
        t0 = datetime.now(UTC)
        ing_id = ingestion_id or f"ing_ca_{uuid.uuid4().hex[:12]}"
        if manifest.dataset_kind != FoundationDatasetKind.CORPORATE_ACTION:
            raise FoundationValidationError("manifest.dataset_kind must be CORPORATE_ACTION.")
        archived = self._repo.raw_archive.seal_file(source_path, manifest=manifest)
        self._repo.foundation_store.save_source_manifest(manifest)

        all_events = parse_nse_corporate_actions_adapter(
            archived.artifact_path,
            manifest=manifest,
            target_symbols=target_symbols,
        )
        events = tuple(
            ev
            for ev in all_events
            if (ev.action.underlying_id, ev.action.action_type.value, ev.action.ex_date)
            not in skip_underlying_action_dates
        )
        res = self._repo.foundation_store.save_corporate_actions(events)
        q_rep = FoundationQualityReport(
            report_id=f"qr_{ing_id}",
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            evaluated_count=len(all_events),
            accepted_count=len(events),
            rejected_count=0,
            duplicate_count=res["duplicates"],
            passed_fail_closed_gate=True,
        )
        self._repo.foundation_store.save_quality_report(q_rep)
        ing_rec = FoundationIngestionRecord(
            ingestion_id=ing_id,
            dataset_kind=manifest.dataset_kind,
            dataset_version=manifest.dataset_version,
            source_manifest_id=manifest.manifest_id,
            raw_sha256=manifest.raw_sha256,
            normalized_sha256=None,
            storage_tiers=(
                FoundationStorageTier.RAW_IMMUTABLE,
                FoundationStorageTier.CANONICAL_SQLITE,
            ),
            submitted_count=len(all_events),
            accepted_count=len(events),
            rejected_count=0,
            duplicate_count=res["duplicates"],
            conflict_count=0,
            persisted_count=res["inserted"],
            is_idempotent_replay=archived.is_idempotent_replay,
            started_at_utc=t0,
            completed_at_utc=datetime.now(UTC),
            quality_report_checksum_sha256=q_rep.report_checksum_sha256,
        )
        self._repo.foundation_store.save_ingestion_record(ing_rec)
        return (
            FoundationIngestionOutcome(
                ingestion_record=ing_rec,
                quality_report=q_rep,
                manifest=manifest,
            ),
            events,
        )

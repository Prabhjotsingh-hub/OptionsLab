"""End-to-end historical ingestion coordinator orchestrating provider/file -> repository."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from market_data.historical._common import (
    MAX_IDENTIFIER_LENGTH,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_text,
    validate_strict_bool,
    validate_strict_int,
)
from market_data.historical.bhavcopy import BhavcopyParseResult, parse_nse_bhavcopy_file
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import (
    BhavcopyFormat,
    ConflictPolicy,
    HistoricalDataGrade,
    ValidationSeverity,
)
from market_data.historical.exceptions import (
    HistoricalIngestionError,
    HistoricalStorageError,
)
from market_data.historical.providers import (
    HistoricalDataProvider,
    HistoricalProviderRequest,
)
from market_data.historical.quality import (
    HistoricalValidationFinding,
    QualityPolicyConfig,
    _validate_grade,
)
from market_data.historical.quotes import HistoricalOptionQuote
from market_data.historical.storage import (
    HistoricalRepository,
    grade_satisfies_minimum,
)
from market_data.historical.validation import validate_option_quote_batch

__all__ = [
    "HistoricalIngestionCoordinator",
    "IngestionPolicyConfig",
    "IngestionReport",
    "IngestionRequest",
    "RejectedIngestionRecord",
]


class IngestionPolicyConfig(BaseModel):
    """Policy governing minimum acceptance quality, conflicts & batch behavior."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_grade_to_persist: HistoricalDataGrade = HistoricalDataGrade.SILVER
    conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT
    quality_policy: QualityPolicyConfig = QualityPolicyConfig()
    persist_partial_valid_rows: bool = True
    max_pages: int = 100

    @field_validator("min_grade_to_persist", mode="before")
    @classmethod
    def _val_grade(cls, value: object) -> HistoricalDataGrade:
        return _validate_grade(value)

    @field_validator("persist_partial_valid_rows", mode="before")
    @classmethod
    def _val_partial(cls, value: object) -> bool:
        return validate_strict_bool(value, "persist_partial_valid_rows")

    @field_validator("max_pages", mode="before")
    @classmethod
    def _val_pages(cls, value: object) -> int:
        return validate_strict_int(value, "max_pages", minimum=1, maximum=1_000)


class IngestionRequest(BaseModel):
    """Typed ingestion job targeting either a HistoricalDataProvider or a local file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ingestion_id: str
    provider_request: HistoricalProviderRequest | None = None
    bhavcopy_path: str | None = None
    bhavcopy_format: BhavcopyFormat | None = None
    source_identifier: str | None = None
    clock_utc: datetime | None = None
    available_at_override_utc: datetime | None = None

    @field_validator("ingestion_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return validate_bounded_text(value, "ingestion_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("bhavcopy_path", "source_identifier", mode="before")
    @classmethod
    def _val_opt_str(cls, value: object, info: Any) -> str | None:
        return validate_optional_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH * 4
        )

    @field_validator("clock_utc", "available_at_override_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))


class RejectedIngestionRecord(BaseModel):
    """Exact traceability record for every record rejected before persistence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_row_or_index: str
    instrument_id: str | None = None
    findings: tuple[HistoricalValidationFinding, ...]
    reason: str


class IngestionReport(BaseModel):
    """Structured audit report produced after provider/file ingestion & storage commit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ingestion_id: str
    persistence_succeeded: bool
    requested_count: int
    retrieved_count: int
    parsed_count: int
    accepted_count: int
    rejected_count: int
    warning_count: int
    exact_duplicate_count: int
    conflict_count: int
    distinct_source_count: int
    persisted_count: int
    source_identifiers: tuple[str, ...]
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    duration_ms: int
    next_cursor: str | None = None
    has_more_pages: bool = False
    rejected_records: tuple[RejectedIngestionRecord, ...] = ()
    completed_at_utc: datetime


class HistoricalIngestionCoordinator:
    """Orchestrates Provider/Parser -> Phase 10.2 Validator -> Transactional Repository."""

    def __init__(
        self,
        repository: HistoricalRepository,
        *,
        policy: IngestionPolicyConfig | None = None,
        calendar: HistoricalExchangeCalendar | None = None,
    ) -> None:
        self._repository = repository
        self._policy = policy or IngestionPolicyConfig()
        self._calendar = calendar

    def ingest_from_provider(
        self,
        provider: HistoricalDataProvider,
        request: IngestionRequest,
        *,
        contracts_by_id: Mapping[str, HistoricalOptionContract] | None = None,
    ) -> IngestionReport:
        """Execute paginated provider retrieval -> validation -> transactional store commit."""
        if request.provider_request is None:
            raise HistoricalIngestionError(
                "IngestionRequest.provider_request is required for ingest_from_provider."
            )
        t0 = time.monotonic_ns()
        cur_req = request.provider_request
        raw_items: list[HistoricalOptionQuote | Mapping[str, Any]] = []
        sources: set[str] = set()
        pages_fetched = 0
        next_cursor: str | None = None
        has_more = False

        while pages_fetched < self._policy.max_pages:
            resp = provider.fetch_option_quotes(cur_req)
            pages_fetched += 1
            sources.add(resp.source_identifier)
            raw_items.extend(resp.records)
            next_cursor = resp.next_cursor
            has_more = resp.has_more
            if not has_more or next_cursor is None:
                break
            cur_req = HistoricalProviderRequest(
                underlying_ids=cur_req.underlying_ids,
                canonical_instrument_ids=cur_req.canonical_instrument_ids,
                start_utc=cur_req.start_utc,
                end_utc=cur_req.end_utc,
                expiration_date=cur_req.expiration_date,
                bar_interval=cur_req.bar_interval,
                cursor=next_cursor,
                limit=cur_req.limit,
            )

        return self._validate_and_persist_quotes(
            ingestion_id=request.ingestion_id,
            raw_items=raw_items,
            pre_rejected=(),
            contracts_by_id=contracts_by_id,
            clock_utc=request.clock_utc,
            source_identifiers=tuple(sorted(sources)) or (provider.provider_id,),
            start_utc=request.provider_request.start_utc,
            end_utc=request.provider_request.end_utc,
            t0_ns=t0,
            next_cursor=next_cursor,
            has_more_pages=has_more,
        )

    def ingest_nse_bhavcopy_file(
        self,
        file_path: str | Path,
        *,
        ingestion_id: str,
        contracts: Sequence[HistoricalOptionContract],
        source_identifier: str | None = None,
        clock_utc: datetime | None = None,
        available_at_override_utc: datetime | None = None,
        expected_format: BhavcopyFormat | None = None,
    ) -> IngestionReport:
        """Parse NSE Bhavcopy file -> validate with Phase 10.2 -> persist durably."""
        t0 = time.monotonic_ns()
        parse_res: BhavcopyParseResult = parse_nse_bhavcopy_file(
            file_path,
            contracts=contracts,
            source_identifier=source_identifier,
            available_at_utc=available_at_override_utc,
            include_price_bars=True,
            expected_format=expected_format,
        )
        contracts_by_id = {c.canonical_contract_id: c for c in contracts}
        pre_rejected = [
            RejectedIngestionRecord(
                source_row_or_index=f"{r.source_filename}:row_{r.row_number}",
                instrument_id=r.raw_symbol,
                findings=(r.finding,),
                reason=r.reason,
            )
            for r in parse_res.rejected_rows
        ]
        report = self._validate_and_persist_quotes(
            ingestion_id=ingestion_id,
            raw_items=parse_res.option_quotes,
            pre_rejected=pre_rejected,
            contracts_by_id=contracts_by_id,
            clock_utc=clock_utc,
            source_identifiers=(parse_res.source_identifier,),
            start_utc=min(
                (q.observation_timestamp_utc for q in parse_res.option_quotes), default=None
            ),
            end_utc=max(
                (q.observation_timestamp_utc for q in parse_res.option_quotes), default=None
            ),
            t0_ns=t0,
            total_retrieved=parse_res.total_data_rows,
            total_parsed=len(parse_res.option_quotes),
            next_cursor=None,
            has_more_pages=False,
        )
        if parse_res.price_bars and report.persistence_succeeded:
            try:
                self._repository.save_price_bars(
                    parse_res.price_bars,
                    conflict_policy=self._policy.conflict_policy,
                )
            except HistoricalStorageError:
                raise
        return report

    def _validate_and_persist_quotes(
        self,
        *,
        ingestion_id: str,
        raw_items: Sequence[HistoricalOptionQuote | Mapping[str, Any]],
        pre_rejected: Sequence[RejectedIngestionRecord],
        contracts_by_id: Mapping[str, HistoricalOptionContract] | None,
        clock_utc: datetime | None,
        source_identifiers: tuple[str, ...],
        start_utc: datetime | None,
        end_utc: datetime | None,
        t0_ns: int,
        total_retrieved: int | None = None,
        total_parsed: int | None = None,
        next_cursor: str | None = None,
        has_more_pages: bool = False,
    ) -> IngestionReport:
        batch_report = validate_option_quote_batch(
            raw_items,
            contracts_by_id=contracts_by_id,
            calendar=self._calendar,
            clock_utc=clock_utc,
            policy=self._policy.quality_policy,
        )
        accepted_quotes: list[HistoricalOptionQuote] = []
        accepted_grades: list[HistoricalDataGrade] = []
        rejected_details: list[RejectedIngestionRecord] = list(pre_rejected)
        warning_count = 0

        for idx, assessment in enumerate(batch_report.assessments):
            warning_count += sum(
                1 for f in assessment.findings if f.severity == ValidationSeverity.WARNING
            )
            item = raw_items[idx]
            if assessment.is_rejected or not grade_satisfies_minimum(
                assessment.grade, self._policy.min_grade_to_persist
            ):
                inst_id = (
                    item.canonical_instrument_id
                    if isinstance(item, HistoricalOptionQuote)
                    else str(item.get("canonical_instrument_id") or "")
                )
                reason = (
                    assessment.findings[0].message
                    if assessment.findings
                    else (
                        f"Grade '{assessment.grade.value}' below min_grade_to_persist "
                        f"'{self._policy.min_grade_to_persist.value}'."
                    )
                )
                rejected_details.append(
                    RejectedIngestionRecord(
                        source_row_or_index=f"item_{idx}",
                        instrument_id=inst_id or None,
                        findings=assessment.findings,
                        reason=reason,
                    )
                )
                continue

            if isinstance(item, HistoricalOptionQuote):
                quote_obj = item
            else:
                quote_obj = HistoricalOptionQuote.model_validate(item)
            accepted_quotes.append(quote_obj)
            accepted_grades.append(assessment.grade)

        if not self._policy.persist_partial_valid_rows and rejected_details:
            raise HistoricalIngestionError(
                f"Aborted ingestion '{ingestion_id}' under strict all-or-none policy due to "
                f"{len(rejected_details)} rejected record(s)."
            )

        if contracts_by_id:
            # Persist contracts cleanly alongside accepted quotes if absent
            self._repository.save_option_contracts(
                tuple(contracts_by_id.values()),
                conflict_policy=ConflictPolicy.QUARANTINE_AND_SKIP,
            )

        write_res = self._repository.save_option_quotes(
            accepted_quotes,
            grades=accepted_grades,
            conflict_policy=self._policy.conflict_policy,
        )
        persisted_total = write_res.inserted_count + write_res.distinct_source_count
        elapsed_ms = max(0, (time.monotonic_ns() - t0_ns) // 1_000_000)
        retrieved_n = total_retrieved if total_retrieved is not None else len(raw_items)
        parsed_n = total_parsed if total_parsed is not None else len(raw_items)

        return IngestionReport(
            ingestion_id=ingestion_id,
            persistence_succeeded=True,
            requested_count=retrieved_n,
            retrieved_count=retrieved_n,
            parsed_count=parsed_n,
            accepted_count=len(accepted_quotes),
            rejected_count=len(rejected_details),
            warning_count=warning_count,
            exact_duplicate_count=write_res.exact_duplicate_count,
            conflict_count=write_res.conflict_count,
            distinct_source_count=write_res.distinct_source_count,
            persisted_count=persisted_total,
            source_identifiers=source_identifiers,
            start_utc=start_utc,
            end_utc=end_utc,
            duration_ms=elapsed_ms,
            next_cursor=next_cursor,
            has_more_pages=has_more_pages,
            rejected_records=tuple(rejected_details),
            completed_at_utc=datetime.now(UTC),
        )

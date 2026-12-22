"""Append-safe JSONL / gzip accounting journal persistence and deterministic replay."""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import tempfile
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from backtesting.accounting._common import (
    MAX_LEDGER_RECORDS,
    compute_accounting_sha256,
    validate_accounting_bool,
)
from backtesting.accounting.enums import (
    AccountingEventKind,
    LotMatchingMethod,
    MarginBreachPolicy,
    OverClosePolicy,
    PhysicalExpirySettlementMode,
    SettlementOutcomeKind,
)
from backtesting.accounting.exceptions import AccountingPersistenceError
from backtesting.accounting.ledgers import FourLedgerAccountant
from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import (
    AccountingJournalEvent,
    ExpirySettlementRecord,
    MarginScheduleConfig,
    PositionMarkRecord,
)
from backtesting.accounting.valuation import ValuationPolicyConfig
from backtesting.execution.fees import VersionedFeeSchedule
from backtesting.execution.models import ExecutionReport
from market_data.historical._common import (
    MAX_DECOMPRESSED_BYTES,
    MAX_FILE_BYTES,
    MAX_JSONL_LINE_BYTES,
    validate_safe_file_path,
)
from market_data.historical.calendars import HistoricalExchangeCalendar
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.exceptions import HistoricalDataError
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "ACCOUNTING_JOURNAL_SCHEMA_VERSION",
    "AccountingEventJournal",
    "replay_accounting_events",
    "replay_journal_file",
]

ACCOUNTING_JOURNAL_SCHEMA_VERSION: str = "1.0.0"
_ALLOWED_EXTENSIONS = frozenset({".jsonl", ".jsonl.gz"})


def _verify_event_hash(event: AccountingJournalEvent) -> None:
    expected = compute_accounting_sha256(
        {
            "event_id": event.event_id,
            "sequence_id": event.sequence_id,
            "event_kind": event.event_kind.value,
            "timestamp": event.event_timestamp_utc,
            "payload": event.payload,
        }
    )
    if expected != event.event_sha256:
        raise AccountingPersistenceError(
            f"SHA-256 tamper/corruption detected on accounting event '{event.event_id}' "
            f"(seq={event.sequence_id})."
        )


def _atomic_write_text_or_gz(path: Path, lines: Sequence[str], *, compressed: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".acct_journal_",
        suffix=".tmp.gz" if compressed else ".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        if compressed:
            raw_bytes = "".join(lines).encode("utf-8")
            with gzip.GzipFile(filename=tmp_path, mode="wb", mtime=0) as gz:
                gz.write(raw_bytes)
        else:
            with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.writelines(lines)
                fh.flush()
                os.fsync(fh.fileno())
        tmp_path.replace(path)
    except Exception as exc:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, AccountingPersistenceError):
            raise
        raise AccountingPersistenceError(f"Failed atomic journal write to '{path}': {exc}") from exc


class AccountingEventJournal:
    """Append-only deterministic JSONL / `.jsonl.gz` journal for accounting state recovery."""

    def __init__(
        self,
        path: str | Path,
        *,
        base_dir: str | Path | None = None,
    ) -> None:
        try:
            self._path = validate_safe_file_path(
                path,
                allowed_extensions=_ALLOWED_EXTENSIONS,
                base_dir=base_dir,
            )
        except HistoricalDataError as exc:
            raise AccountingPersistenceError(str(exc)) from exc
        self._compressed = self._path.name.lower().endswith(".jsonl.gz")

    @property
    def path(self) -> Path:
        """Return validated resolved journal file path."""
        return self._path

    @property
    def compressed(self) -> bool:
        """Return True if backed by deterministic gzip compression."""
        return self._compressed

    def load_events(
        self,
        *,
        verify_hashes: bool = True,
        verify_sequence: bool = True,
    ) -> tuple[AccountingJournalEvent, ...]:
        """Load, schema-validate, and SHA-256 verify persisted accounting events."""
        check_hash = validate_accounting_bool(verify_hashes, "verify_hashes")
        check_seq = validate_accounting_bool(verify_sequence, "verify_sequence")
        if not self._path.exists():
            return ()

        try:
            fsize = self._path.stat().st_size
        except OSError as exc:
            raise AccountingPersistenceError(
                f"Cannot inspect journal '{self._path}': {exc}"
            ) from exc
        if fsize > MAX_FILE_BYTES:
            raise AccountingPersistenceError(
                f"Journal file size ({fsize}) exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})."
            )

        events: list[AccountingJournalEvent] = []
        seen_ids: set[str] = set()
        total_bytes = 0

        try:
            if self._compressed:
                with gzip.open(self._path, "rb") as stream:
                    raw_lines = stream.readlines()
            else:
                with self._path.open("rb") as stream:
                    raw_lines = stream.readlines()
        except (OSError, EOFError, gzip.BadGzipFile) as exc:
            raise AccountingPersistenceError(
                f"Corrupted or unreadable accounting journal '{self._path}': {exc}"
            ) from exc

        for line_no, raw_line in enumerate(raw_lines, start=1):
            total_bytes += len(raw_line)
            if total_bytes > MAX_DECOMPRESSED_BYTES:
                raise AccountingPersistenceError(
                    "Decompressed accounting journal exceeds byte cap."
                )
            if len(raw_line) > MAX_JSONL_LINE_BYTES:
                raise AccountingPersistenceError(
                    f"Journal line {line_no} exceeds MAX_JSONL_LINE_BYTES."
                )
            text = raw_line.decode("utf-8", errors="strict").strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except (json.JSONDecodeError, ValueError) as exc:
                raise AccountingPersistenceError(
                    f"Malformed JSON in journal line {line_no}: {exc}"
                ) from exc
            if not isinstance(parsed, dict) or "event" not in parsed:
                raise AccountingPersistenceError(
                    f"Journal line {line_no} missing schema envelope 'event'."
                )
            try:
                ev = AccountingJournalEvent.model_validate(parsed["event"])
            except ValidationError as exc:
                raise AccountingPersistenceError(
                    f"Schema validation failed at journal line {line_no}: {exc}"
                ) from exc

            if ev.event_id in seen_ids:
                raise AccountingPersistenceError(
                    f"Duplicate event_id '{ev.event_id}' found in journal line {line_no}."
                )
            if check_seq and ev.sequence_id != len(events):
                raise AccountingPersistenceError(
                    f"Journal sequence discontinuity at line {line_no}: expected {len(events)}, "
                    f"got {ev.sequence_id}."
                )
            if check_hash:
                _verify_event_hash(ev)
            if len(events) >= MAX_LEDGER_RECORDS:
                raise AccountingPersistenceError("Journal exceeds MAX_LEDGER_RECORDS.")
            seen_ids.add(ev.event_id)
            events.append(ev)

        return tuple(events)

    def _encode_event_line(self, event: AccountingJournalEvent) -> str:
        _verify_event_hash(event)
        envelope = {
            "schema_version": ACCOUNTING_JOURNAL_SCHEMA_VERSION,
            "event": event.model_dump(mode="json"),
        }
        line = canonical_json_dumps(envelope) + "\n"
        if len(line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
            raise AccountingPersistenceError(
                f"Encoded accounting event '{event.event_id}' exceeds MAX_JSONL_LINE_BYTES."
            )
        return line

    def write_events(self, events: Sequence[AccountingJournalEvent]) -> int:
        """Atomically overwrite journal with a complete verified event sequence."""
        lines: list[str] = []
        seen_ids: set[str] = set()
        for expected_seq, ev in enumerate(events):
            if not isinstance(ev, AccountingJournalEvent):
                raise AccountingPersistenceError(
                    "All journal entries must be AccountingJournalEvent."
                )
            if ev.sequence_id != expected_seq:
                raise AccountingPersistenceError(
                    f"Event '{ev.event_id}' sequence_id={ev.sequence_id} "
                    f"!= expected {expected_seq}."
                )
            if ev.event_id in seen_ids:
                raise AccountingPersistenceError(f"Duplicate event_id '{ev.event_id}' in batch.")
            seen_ids.add(ev.event_id)
            lines.append(self._encode_event_line(ev))
        _atomic_write_text_or_gz(self._path, lines, compressed=self._compressed)
        return len(lines)

    def append_events(
        self,
        events: Sequence[AccountingJournalEvent],
        *,
        idempotent: bool = True,
    ) -> int:
        """Idempotently append new verified events preserving existing sequence integrity."""
        existing = list(self.load_events(verify_hashes=True, verify_sequence=True))
        seen_ids = {ev.event_id for ev in existing}
        to_append: list[AccountingJournalEvent] = []
        next_seq = len(existing)
        for ev in events:
            if not isinstance(ev, AccountingJournalEvent):
                raise AccountingPersistenceError(
                    "All journal entries must be AccountingJournalEvent."
                )
            _verify_event_hash(ev)
            if ev.event_id in seen_ids:
                if idempotent:
                    continue
                raise AccountingPersistenceError(
                    f"Duplicate event_id '{ev.event_id}' rejected by journal append."
                )
            if ev.sequence_id != next_seq:
                raise AccountingPersistenceError(
                    f"Append sequence mismatch for '{ev.event_id}': expected {next_seq}, "
                    f"got {ev.sequence_id}."
                )
            seen_ids.add(ev.event_id)
            to_append.append(ev)
            next_seq += 1

        if not to_append:
            return 0

        if self._compressed or not self._path.exists():
            combined = existing + to_append
            lines = [self._encode_event_line(ev) for ev in combined]
            _atomic_write_text_or_gz(self._path, lines, compressed=self._compressed)
            return len(to_append)

        # Plain JSONL verified append with flush + fsync
        new_lines = [self._encode_event_line(ev) for ev in to_append]
        try:
            with self._path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.writelines(new_lines)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            raise AccountingPersistenceError(f"Failed appending journal events: {exc}") from exc
        return len(to_append)


def replay_accounting_events(
    events: Sequence[AccountingJournalEvent],
    *,
    margin_registry: VersionedMarginScheduleRegistry | None = None,
    exchange_calendar: HistoricalExchangeCalendar | None = None,
) -> FourLedgerAccountant:
    """Reconstruct identical `FourLedgerAccountant` state deterministically from journal events."""
    if not events:
        raise AccountingPersistenceError("Cannot replay empty accounting journal.")
    init_ev = events[0]
    _verify_event_hash(init_ev)
    if init_ev.event_kind != AccountingEventKind.ACCOUNT_INITIALIZED:
        raise AccountingPersistenceError(
            f"First journal event must be ACCOUNT_INITIALIZED, got {init_ev.event_kind.value}."
        )
    p0 = init_ev.payload
    val_pol = (
        ValuationPolicyConfig.model_validate(p0["valuation_policy"])
        if p0.get("valuation_policy") is not None
        else None
    )
    def_sched = (
        MarginScheduleConfig.model_validate(p0["default_margin_schedule"])
        if p0.get("default_margin_schedule") is not None
        else None
    )
    accountant = FourLedgerAccountant(
        account_id=str(p0["account_id"]),
        initial_capital=Decimal(str(p0["initial_capital"])),
        base_currency=str(p0["base_currency"]),
        opened_at_utc=datetime.fromisoformat(str(p0["opened_at_utc"])),
        matching_method=LotMatchingMethod(str(p0["matching_method"])),
        over_close_policy=OverClosePolicy(str(p0["over_close_policy"])),
        valuation_policy=val_pol,
        margin_registry=margin_registry,
        default_margin_schedule=def_sched,
        breach_policy=MarginBreachPolicy(str(p0["breach_policy"])),
        exchange_calendar=exchange_calendar,
        allow_negative_cash=bool(p0["allow_negative_cash"]),
    )

    for idx, ev in enumerate(events[1:], start=1):
        _verify_event_hash(ev)
        if ev.sequence_id != idx:
            raise AccountingPersistenceError(
                f"Replay sequence mismatch at index {idx}: got {ev.sequence_id}."
            )
        ep = ev.payload
        kind = ev.event_kind
        if kind == AccountingEventKind.CASH_FLOW_POSTED:
            accountant.deposit_or_withdraw_cash(
                event_id=ev.event_id,
                cash_delta=Decimal(str(ep["cash_delta"])),
                timestamp_utc=ev.event_timestamp_utc,
                description=str(ep["description"]),
            )
        elif kind == AccountingEventKind.FUNDING_ACCRUED:
            sched = (
                MarginScheduleConfig.model_validate(ep["margin_schedule"])
                if ep.get("margin_schedule") is not None
                else None
            )
            accountant.accrue_financing(
                event_id=ev.event_id,
                days=Decimal(str(ep["days"])),
                timestamp_utc=ev.event_timestamp_utc,
                margin_schedule=sched,
            )
        elif kind == AccountingEventKind.ORDER_REPORT_RECORDED:
            rep = ExecutionReport.model_validate(ep["report"])
            con = HistoricalOptionContract.model_validate(ep["contract"])
            spots = (
                {str(k): Decimal(str(v)) for k, v in ep["underlying_spots"].items()}
                if ep.get("underlying_spots") is not None
                else None
            )
            lot_ids = (
                tuple(str(x) for x in ep["specific_lot_ids"])
                if ep.get("specific_lot_ids") is not None
                else None
            )
            sched = (
                MarginScheduleConfig.model_validate(ep["margin_schedule"])
                if ep.get("margin_schedule") is not None
                else None
            )
            accountant.ingest_execution_report(
                report=rep,
                contract=con,
                underlying_spots=spots,
                specific_lot_ids=lot_ids,
                idempotent=True,
                margin_schedule=sched,
                is_forced_liquidation=bool(ep.get("is_forced_liquidation", False)),
            )
        elif kind == AccountingEventKind.MARK_TO_MARKET_RECORDED:
            raw_marks = ep.get("explicit_marks") or {}
            parsed_marks = {
                str(cid): PositionMarkRecord.model_validate(m) for cid, m in raw_marks.items()
            }
            spots = (
                {str(k): Decimal(str(v)) for k, v in ep["underlying_spots"].items()}
                if ep.get("underlying_spots") is not None
                else None
            )
            sched = (
                MarginScheduleConfig.model_validate(ep["margin_schedule"])
                if ep.get("margin_schedule") is not None
                else None
            )
            accountant.mark_to_market(
                as_of_utc=ev.event_timestamp_utc,
                explicit_marks=parsed_marks,
                underlying_spots=spots,
                margin_schedule=sched,
                point_id=str(ep["point_id"]) if ep.get("point_id") is not None else None,
            )
        elif kind == AccountingEventKind.EXPIRY_SETTLED:
            if ep.get("outcome_kind") == SettlementOutcomeKind.AUTO_SQUARED_OFF_PRE_EXPIRY.value:
                srec = ExpirySettlementRecord.model_validate(ep["settlement_record"])
                accountant.position_ledger.record_settlement(srec)
                accountant.position_ledger.refresh_instrument(
                    canonical_instrument_id=srec.canonical_instrument_id,
                    trade_ledger=accountant.trade_ledger,
                )
            else:
                ex_sched = (
                    VersionedFeeSchedule.model_validate(ep["exercise_fee_schedule"])
                    if ep.get("exercise_fee_schedule") is not None
                    else None
                )
                spot_avail = (
                    datetime.fromisoformat(str(ep["spot_available_at_utc"]))
                    if ep.get("spot_available_at_utc") is not None
                    else None
                )
                spot_px = (
                    Decimal(str(ep["settlement_spot_price"]))
                    if ep.get("settlement_spot_price") is not None
                    else None
                )
                accountant.settle_contract_expiry(
                    canonical_instrument_id=str(ep["canonical_instrument_id"]),
                    settle_utc=ev.event_timestamp_utc,
                    settlement_spot_price=spot_px,
                    spot_available_at_utc=spot_avail,
                    spot_provenance=str(ep.get("spot_provenance", "exchange_expiry_settlement")),
                    physical_mode=PhysicalExpirySettlementMode(str(ep["physical_mode"])),
                    exercise_fee_schedule=ex_sched,
                    physical_delivery_fee_rate=Decimal(
                        str(ep.get("physical_delivery_fee_rate", "0"))
                    ),
                )
        elif kind in {
            AccountingEventKind.MARGIN_EVALUATED,
            AccountingEventKind.FORCED_LIQUIDATION,
        }:
            continue
        else:
            raise AccountingPersistenceError(f"Unsupported journal event kind '{kind}'.")

    return accountant


def replay_journal_file(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    margin_registry: VersionedMarginScheduleRegistry | None = None,
    exchange_calendar: HistoricalExchangeCalendar | None = None,
) -> FourLedgerAccountant:
    """Load, verify, and deterministically replay a persisted accounting journal file."""
    journal = AccountingEventJournal(path, base_dir=base_dir)
    events = journal.load_events(verify_hashes=True, verify_sequence=True)
    return replay_accounting_events(
        events,
        margin_registry=margin_registry,
        exchange_calendar=exchange_calendar,
    )

"""Process-level locked holdout governance, audit trail & tamper-evident persistence."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError as PydanticValidationError

from backtesting.validation._common import (
    MAX_SERIALIZED_VALIDATION_REPORT_BYTES,
    compute_validation_sha256,
    validate_validation_id,
    validate_validation_utc,
)
from backtesting.validation.enums import HoldoutLifecycleState
from backtesting.validation.exceptions import (
    HoldoutContaminationError,
    ValidationPersistenceError,
    ValidationResourceLimitError,
)
from backtesting.validation.models import (
    HoldoutAuditEntry,
    HoldoutSpecification,
    LockedHoldoutReceipt,
    TemporalObservation,
)
from market_data.historical._common import validate_safe_file_path
from market_data.historical.exceptions import HistoricalDataError
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "HoldoutRegistry",
    "create_holdout_specification",
    "load_holdout_receipt_json",
    "save_holdout_receipt_json",
]

EvalResultT = TypeVar("EvalResultT")

_SECURITY_DISCLOSURE = (
    "Process-level and SHA-256 JSON audit-trail governance only; does NOT provide "
    "cryptographic DRM or OS-level isolation against direct out-of-band repository inspection."
)
_RECEIPT_SCHEMA_VERSION = "1.0.0"


def _compute_receipt_sha256(receipt: LockedHoldoutReceipt) -> str:
    payload = receipt.model_dump(mode="json")
    payload.pop("receipt_sha256", None)
    return compute_validation_sha256(payload)


def create_holdout_specification(
    *,
    holdout_id: str,
    dataset_version: str,
    dev_observations: Sequence[TemporalObservation],
    holdout_observations: Sequence[TemporalObservation],
    dev_cutoff_utc: datetime,
    holdout_start_utc: datetime,
    holdout_end_utc: datetime,
    selected_candidate_id: str,
    selected_parameters: Mapping[str, str],
    protocol_payload: object,
) -> HoldoutSpecification:
    """Create a frozen `HoldoutSpecification` proving dev/holdout temporal separation."""
    d_cut = validate_validation_utc(dev_cutoff_utc, "dev_cutoff_utc")
    h_start = validate_validation_utc(holdout_start_utc, "holdout_start_utc")
    h_end = validate_validation_utc(holdout_end_utc, "holdout_end_utc")

    if not holdout_observations:
        raise HoldoutContaminationError("Holdout evaluation requires >= 1 holdout observation.")

    dev_ids: set[str] = set()
    for obs in dev_observations:
        dev_ids.add(obs.sample_id)
        if obs.observation_timestamp_utc >= h_start or obs.information_interval.end_utc > h_start:
            raise HoldoutContaminationError(
                f"Development sample '{obs.sample_id}' extends past holdout_start_utc "
                f"({h_start.isoformat()})."
            )

    for obs in holdout_observations:
        if obs.sample_id in dev_ids:
            raise HoldoutContaminationError(
                f"Holdout observation '{obs.sample_id}' also present in development dataset."
            )
        if not (h_start <= obs.observation_timestamp_utc < h_end):
            raise HoldoutContaminationError(
                f"Holdout observation '{obs.sample_id}' outside [{h_start.isoformat()}, "
                f"{h_end.isoformat()})."
            )

    proto_sha = compute_validation_sha256(
        {
            "candidate_id": selected_candidate_id,
            "parameters": dict(sorted((str(k), str(v)) for k, v in selected_parameters.items())),
            "protocol": protocol_payload,
        }
    )
    data_sha = compute_validation_sha256(
        [o.model_dump(mode="json") for o in sorted(holdout_observations, key=lambda x: x.sample_id)]
    )
    return HoldoutSpecification(
        holdout_id=holdout_id,
        dataset_version=dataset_version,
        dev_cutoff_utc=d_cut,
        holdout_start_utc=h_start,
        holdout_end_utc=h_end,
        selected_candidate_id=selected_candidate_id,
        selected_parameters=selected_parameters,
        frozen_protocol_sha256=proto_sha,
        holdout_data_sha256=data_sha,
    )


class HoldoutRegistry:
    """Single-shot locked holdout governance ledger preventing peeking & post-hoc tuning."""

    def __init__(
        self,
        spec: HoldoutSpecification,
        *,
        created_clock_utc: datetime,
        actor_label: str = "validation_coordinator",
    ) -> None:
        if not isinstance(spec, HoldoutSpecification):
            raise HoldoutContaminationError("spec must be HoldoutSpecification.")
        ts = validate_validation_utc(created_clock_utc, "created_clock_utc")
        actor = validate_validation_id(actor_label, "actor_label")
        self._spec = spec
        self._state = HoldoutLifecycleState.LOCKED
        self._evaluated_candidate_id: str | None = None
        self._eval_count = 0
        self._contaminated = False
        self._audit: list[HoldoutAuditEntry] = [
            HoldoutAuditEntry(
                event_sequence=0,
                event_type="HOLDOUT_SEALED",
                recorded_clock_utc=ts,
                actor_label=actor,
                detail=(
                    f"Sealed holdout '{spec.holdout_id}' for candidate "
                    f"'{spec.selected_candidate_id}' with SHA {spec.frozen_protocol_sha256[:12]}."
                ),
            )
        ]

    @property
    def specification(self) -> HoldoutSpecification:
        """Return immutable HoldoutSpecification."""
        return self._spec

    @property
    def state(self) -> HoldoutLifecycleState:
        """Return current HoldoutLifecycleState."""
        return self._state

    @property
    def evaluation_count(self) -> int:
        """Return number of executed final holdout evaluations (at most 1 cleanly)."""
        return self._eval_count

    @property
    def contamination_detected(self) -> bool:
        """Return True if any peeking, repeated evaluation, or post-freeze tamper occurred."""
        return self._contaminated

    def receipt(self) -> LockedHoldoutReceipt:
        """Emit canonical SHA-256 signed receipt of current holdout governance state."""
        draft = LockedHoldoutReceipt(
            holdout_id=self._spec.holdout_id,
            dataset_version=self._spec.dataset_version,
            state=self._state,
            dev_cutoff_utc=self._spec.dev_cutoff_utc,
            holdout_start_utc=self._spec.holdout_start_utc,
            holdout_end_utc=self._spec.holdout_end_utc,
            frozen_protocol_sha256=self._spec.frozen_protocol_sha256,
            holdout_data_sha256=self._spec.holdout_data_sha256,
            evaluated_candidate_id=self._evaluated_candidate_id,
            evaluation_count=self._eval_count,
            contamination_detected=self._contaminated,
            security_boundary_disclosure=_SECURITY_DISCLOSURE,
            audit_trail=tuple(self._audit),
            receipt_sha256="0" * 64,
        )
        return draft.model_copy(update={"receipt_sha256": _compute_receipt_sha256(draft)})

    def _record_violation(
        self, *, event_type: str, clock_utc: datetime, actor: str, msg: str
    ) -> None:
        self._contaminated = True
        self._state = HoldoutLifecycleState.INVALIDATED
        self._audit.append(
            HoldoutAuditEntry(
                event_sequence=len(self._audit),
                event_type=event_type,
                recorded_clock_utc=clock_utc,
                actor_label=actor,
                detail=msg,
            )
        )

    def evaluate_once(
        self,
        *,
        candidate_id: str,
        parameters: Mapping[str, str],
        protocol_payload: object,
        holdout_observations: Sequence[TemporalObservation],
        evaluator: Callable[[Sequence[TemporalObservation]], EvalResultT],
        clock_utc: datetime,
        actor_label: str = "final_holdout_evaluator",
    ) -> tuple[EvalResultT, LockedHoldoutReceipt]:
        """Unlock and evaluate the sealed holdout strictly once under frozen protocol hashes."""
        ts = validate_validation_utc(clock_utc, "clock_utc")
        actor = validate_validation_id(actor_label, "actor_label")
        cid = validate_validation_id(candidate_id, "candidate_id")

        if self._state != HoldoutLifecycleState.LOCKED:
            msg = (
                f"Repeated holdout evaluation or invalidated lock access blocked in state "
                f"'{self._state.value}' by '{actor}'."
            )
            self._record_violation(
                event_type="REPEATED_HOLDOUT_ACCESS_BLOCKED",
                clock_utc=ts,
                actor=actor,
                msg=msg,
            )
            raise HoldoutContaminationError(msg)

        proto_sha = compute_validation_sha256(
            {
                "candidate_id": cid,
                "parameters": dict(sorted((str(k), str(v)) for k, v in parameters.items())),
                "protocol": protocol_payload,
            }
        )
        if (
            cid != self._spec.selected_candidate_id
            or proto_sha != self._spec.frozen_protocol_sha256
        ):
            msg = (
                "Protocol/parameter modification after holdout lock detected "
                f"(expected candidate '{self._spec.selected_candidate_id}', got '{cid}')."
            )
            self._record_violation(
                event_type="POST_LOCK_PARAMETER_TAMPER_BLOCKED",
                clock_utc=ts,
                actor=actor,
                msg=msg,
            )
            raise HoldoutContaminationError(msg)

        data_sha = compute_validation_sha256(
            [
                o.model_dump(mode="json")
                for o in sorted(holdout_observations, key=lambda x: x.sample_id)
            ]
        )
        if data_sha != self._spec.holdout_data_sha256:
            msg = "Holdout dataset SHA-256 mismatch vs frozen specification."
            self._record_violation(
                event_type="HOLDOUT_DATASET_MISMATCH_BLOCKED",
                clock_utc=ts,
                actor=actor,
                msg=msg,
            )
            raise HoldoutContaminationError(msg)

        result = evaluator(holdout_observations)
        self._evaluated_candidate_id = cid
        self._eval_count += 1
        self._state = HoldoutLifecycleState.EVALUATED
        self._audit.append(
            HoldoutAuditEntry(
                event_sequence=len(self._audit),
                event_type="HOLDOUT_EVALUATED_ONCE",
                recorded_clock_utc=ts,
                actor_label=actor,
                detail=f"Single-shot holdout evaluation completed cleanly for '{cid}'.",
            )
        )
        return result, self.receipt()


def save_holdout_receipt_json(
    receipt: LockedHoldoutReceipt,
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Persist tamper-evident `LockedHoldoutReceipt` JSON safely."""
    if not isinstance(receipt, LockedHoldoutReceipt):
        raise ValidationPersistenceError("receipt must be LockedHoldoutReceipt.")
    try:
        resolved = Path(
            validate_safe_file_path(
                path, allowed_extensions=frozenset({".json"}), base_dir=base_dir
            )
        )
    except HistoricalDataError as exc:
        raise ValidationPersistenceError(str(exc)) from exc
    text = canonical_json_dumps(
        {"schema_version": _RECEIPT_SCHEMA_VERSION, "receipt": receipt.model_dump(mode="json")}
    )
    if len(text.encode("utf-8")) > MAX_SERIALIZED_VALIDATION_REPORT_BYTES:
        raise ValidationResourceLimitError("Holdout receipt exceeds max serialized byte limit.")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(text + "\n", encoding="utf-8")
    return resolved


def load_holdout_receipt_json(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    verify_hash: bool = True,
) -> LockedHoldoutReceipt:
    """Load, schema-validate & SHA-256 verify a persisted `LockedHoldoutReceipt`."""
    try:
        resolved = validate_safe_file_path(
            path, allowed_extensions=frozenset({".json"}), base_dir=base_dir
        )
    except HistoricalDataError as exc:
        raise ValidationPersistenceError(str(exc)) from exc
    if not resolved.exists():
        raise ValidationPersistenceError(f"Holdout receipt '{resolved}' does not exist.")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        raise ValidationPersistenceError(f"Malformed holdout receipt JSON: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != _RECEIPT_SCHEMA_VERSION:
        raise ValidationPersistenceError("Invalid or unsupported holdout receipt schema_version.")
    if "receipt" not in raw:
        raise ValidationPersistenceError("Missing 'receipt' envelope.")
    try:
        receipt = LockedHoldoutReceipt.model_validate(raw["receipt"])
    except PydanticValidationError as exc:
        raise ValidationPersistenceError(f"Holdout receipt validation failed: {exc}") from exc
    if verify_hash and _compute_receipt_sha256(receipt) != receipt.receipt_sha256:
        raise ValidationPersistenceError("SHA-256 verification failed on holdout receipt.")
    return receipt

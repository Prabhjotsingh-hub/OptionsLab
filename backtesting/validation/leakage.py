"""Data-leakage, causal-view, preprocessing & holdout diagnostic scanner for Phase 10.8."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from backtesting.analytics.models import BenchmarkObservation
from backtesting.events.causal_view import CausalDataView
from backtesting.validation._common import (
    MAX_LEAKAGE_FINDINGS,
    compute_validation_sha256,
    validate_validation_id,
    validate_validation_utc,
)
from backtesting.validation.enums import (
    FoldPartitionRole,
    LeakageSeverity,
    LeakageType,
)
from backtesting.validation.exceptions import LeakageDetectionError, ValidationResourceLimitError
from backtesting.validation.models import (
    LeakageDiagnosticReport,
    LeakageFinding,
    LockedHoldoutReceipt,
    ParameterSelectionHistory,
    PreprocessingFitRecord,
    TemporalObservation,
    WalkForwardSchedule,
)
from backtesting.validation.purging import intervals_overlap

__all__ = ["audit_causal_view_boundary", "detect_validation_leakage"]


def audit_causal_view_boundary(
    *,
    causal_view: CausalDataView,
    fold_cutoff_utc: datetime,
    fold_id: str | None = None,
) -> LeakageFinding | None:
    """Verify `CausalDataView` clock never advances past a permitted fold evaluation cutoff."""
    if not isinstance(causal_view, CausalDataView):
        raise LeakageDetectionError("causal_view must be CausalDataView.")
    cutoff = validate_validation_utc(fold_cutoff_utc, "fold_cutoff_utc")
    clock_utc = causal_view.current_clock_utc
    if clock_utc > cutoff:
        return LeakageFinding(
            finding_id="leak_causal_clock_overflow",
            leakage_type=LeakageType.OUT_OF_FOLD_ACCESS,
            severity=LeakageSeverity.CRITICAL,
            fold_id=fold_id,
            message=(
                f"CausalDataView clock ({clock_utc.isoformat()}) exceeds permitted fold cutoff "
                f"({cutoff.isoformat()}), enabling out-of-fold future repository queries."
            ),
            detected_timestamp_utc=clock_utc,
        )
    return None


def detect_validation_leakage(
    *,
    audit_id: str,
    schedule: WalkForwardSchedule,
    observations: Sequence[TemporalObservation],
    preprocessing_fits: Sequence[PreprocessingFitRecord] = (),
    benchmark_observations: Sequence[BenchmarkObservation] = (),
    benchmark_allowed_cutoff_utc: datetime | None = None,
    selection_history: ParameterSelectionHistory | None = None,
    holdout_receipt: LockedHoldoutReceipt | None = None,
    causal_view: CausalDataView | None = None,
    expected_causal_cutoff_utc: datetime | None = None,
    raise_on_critical: bool = False,
) -> LeakageDiagnosticReport:
    """Run comprehensive leakage diagnostics across folds, intervals, scalers & holdout state."""
    clean_aid = validate_validation_id(audit_id, "audit_id")
    if not isinstance(schedule, WalkForwardSchedule):
        raise LeakageDetectionError("schedule must be WalkForwardSchedule.")

    obs_by_id: dict[str, TemporalObservation] = {}
    findings: list[LeakageFinding] = []
    checks: list[str] = [
        "duplicate_sample_ids",
        "fold_interval_overlap",
        "future_label_availability",
        "preprocessing_partition_and_availability",
        "benchmark_causal_horizon",
        "selection_validation_reuse",
        "holdout_governance_receipt",
    ]

    def _add(finding: LeakageFinding) -> None:
        if len(findings) >= MAX_LEAKAGE_FINDINGS:
            raise ValidationResourceLimitError("Leakage findings exceed MAX_LEAKAGE_FINDINGS.")
        findings.append(finding)

    # 1. Duplicate observations across dataset & cross-partition identity checks
    for obs in observations:
        if obs.sample_id in obs_by_id:
            _add(
                LeakageFinding(
                    finding_id=f"dup_{len(findings)}",
                    leakage_type=LeakageType.DUPLICATE_CROSS_PARTITION_SAMPLE,
                    severity=LeakageSeverity.CRITICAL,
                    sample_ids=(obs.sample_id,),
                    message=f"Duplicate sample_id '{obs.sample_id}' supplied across dataset.",
                    detected_timestamp_utc=obs.observation_timestamp_utc,
                )
            )
        else:
            obs_by_id[obs.sample_id] = obs

    folds_by_id = {f.boundary.fold_id: f for f in schedule.folds}

    # 2. Per-fold partition disjointness, label cutoffs, and interval overlap verification
    b_mode = schedule.config.overlap_boundary_mode
    holdout_cutoff = schedule.config.holdout_start_utc

    for fold in schedule.folds:
        b = fold.boundary
        tr_set = set(fold.train_sample_ids)
        va_set = set(fold.validation_sample_ids)
        te_set = set(fold.test_sample_ids)

        overlap_tr_te = sorted(tr_set & te_set)
        if overlap_tr_te:
            _add(
                LeakageFinding(
                    finding_id=f"overlap_tr_te_{len(findings)}",
                    leakage_type=LeakageType.TRAIN_TEST_CONTAMINATION,
                    severity=LeakageSeverity.CRITICAL,
                    fold_id=b.fold_id,
                    sample_ids=tuple(overlap_tr_te[:50]),
                    message=(
                        f"Samples appear in both TRAIN and TEST partitions ({len(overlap_tr_te)})."
                    ),
                )
            )
        overlap_va_te = sorted(va_set & te_set)
        if overlap_va_te:
            _add(
                LeakageFinding(
                    finding_id=f"overlap_va_te_{len(findings)}",
                    leakage_type=LeakageType.DUPLICATE_CROSS_PARTITION_SAMPLE,
                    severity=LeakageSeverity.CRITICAL,
                    fold_id=b.fold_id,
                    sample_ids=tuple(overlap_va_te[:50]),
                    message=f"Samples appear in both VALIDATION and TEST ({len(overlap_va_te)}).",
                )
            )

        if holdout_cutoff is not None and b.test_end_utc > holdout_cutoff:
            _add(
                LeakageFinding(
                    finding_id=f"fold_holdout_{len(findings)}",
                    leakage_type=LeakageType.REPEATED_HOLDOUT_ACCESS,
                    severity=LeakageSeverity.CRITICAL,
                    fold_id=b.fold_id,
                    message=(
                        f"Fold test_end_utc ({b.test_end_utc.isoformat()}) crosses "
                        f"holdout_start_utc ({holdout_cutoff.isoformat()})."
                    ),
                    detected_timestamp_utc=b.test_end_utc,
                )
            )

        first_eval_start = (
            b.validation_start_utc if b.validation_start_utc is not None else b.test_start_utc
        )
        eval_ivs = []
        for eid in (*fold.validation_sample_ids, *fold.test_sample_ids):
            if eid in obs_by_id:
                eval_ivs.append((eid, obs_by_id[eid].information_interval))

        for tid in fold.train_sample_ids:
            tr_o = obs_by_id.get(tid)
            if tr_o is None:
                continue
            if tr_o.label_available_at_utc > first_eval_start:
                _add(
                    LeakageFinding(
                        finding_id=f"lbl_leak_{len(findings)}",
                        leakage_type=LeakageType.LABEL_LEAKAGE,
                        severity=LeakageSeverity.CRITICAL,
                        fold_id=b.fold_id,
                        sample_ids=(tid,),
                        message=(
                            f"TRAIN sample '{tid}' label_available_at_utc "
                            f"({tr_o.label_available_at_utc.isoformat()}) > eval start "
                            f"({first_eval_start.isoformat()})."
                        ),
                        detected_timestamp_utc=tr_o.label_available_at_utc,
                    )
                )
            if tr_o.observation_timestamp_utc >= b.train_end_utc:
                _add(
                    LeakageFinding(
                        finding_id=f"future_ts_{len(findings)}",
                        leakage_type=LeakageType.FUTURE_TIMESTAMP,
                        severity=LeakageSeverity.HIGH,
                        fold_id=b.fold_id,
                        sample_ids=(tid,),
                        message=f"TRAIN sample '{tid}' timestamp exceeds train_end_utc.",
                        detected_timestamp_utc=tr_o.observation_timestamp_utc,
                    )
                )
            for eid, e_iv in eval_ivs:
                if intervals_overlap(tr_o.information_interval, e_iv, boundary_mode=b_mode):
                    _add(
                        LeakageFinding(
                            finding_id=f"iv_ov_{len(findings)}",
                            leakage_type=LeakageType.OVERLAPPING_INFORMATION_INTERVAL,
                            severity=LeakageSeverity.CRITICAL,
                            fold_id=b.fold_id,
                            sample_ids=(tid, eid),
                            message=(
                                f"Retained TRAIN sample '{tid}' info interval overlaps "
                                f"evaluation sample '{eid}'."
                            ),
                        )
                    )
                    break

    # 3. Preprocessing / feature-fit contamination checks
    for prep in preprocessing_fits:
        if prep.fitted_on_partition != FoldPartitionRole.TRAIN:
            _add(
                LeakageFinding(
                    finding_id=f"prep_role_{len(findings)}",
                    leakage_type=LeakageType.PREPROCESSING_CONTAMINATION,
                    severity=LeakageSeverity.CRITICAL,
                    fold_id=prep.fold_id,
                    message=(
                        f"Transform '{prep.transform_id}' fitted on non-TRAIN partition "
                        f"'{prep.fitted_on_partition.value}'."
                    ),
                    detected_timestamp_utc=prep.data_max_available_at_utc,
                )
            )
        if prep.fold_id is not None and prep.fold_id in folds_by_id:
            fb = folds_by_id[prep.fold_id].boundary
            if prep.fitted_start_utc < fb.train_start_utc or prep.fitted_end_utc > fb.train_end_utc:
                _add(
                    LeakageFinding(
                        finding_id=f"prep_win_{len(findings)}",
                        leakage_type=LeakageType.PREPROCESSING_CONTAMINATION,
                        severity=LeakageSeverity.CRITICAL,
                        fold_id=prep.fold_id,
                        message=(
                            f"Transform '{prep.transform_id}' fit window "
                            f"[{prep.fitted_start_utc.isoformat()}, "
                            f"{prep.fitted_end_utc.isoformat()}] exceeds fold TRAIN "
                            f"[{fb.train_start_utc.isoformat()}, {fb.train_end_utc.isoformat()}]."
                        ),
                        detected_timestamp_utc=prep.fitted_end_utc,
                    )
                )
            if prep.data_max_available_at_utc > fb.train_end_utc:
                _add(
                    LeakageFinding(
                        finding_id=f"prep_avail_{len(findings)}",
                        leakage_type=LeakageType.FUTURE_AVAILABLE_OBSERVATION,
                        severity=LeakageSeverity.CRITICAL,
                        fold_id=prep.fold_id,
                        message=(
                            f"Transform '{prep.transform_id}' consumed data available at "
                            f"{prep.data_max_available_at_utc.isoformat()} > fold train_end_utc "
                            f"{fb.train_end_utc.isoformat()}."
                        ),
                        detected_timestamp_utc=prep.data_max_available_at_utc,
                    )
                )
        elif holdout_cutoff is not None and (
            prep.fitted_end_utc > holdout_cutoff or prep.data_max_available_at_utc > holdout_cutoff
        ):
            _add(
                LeakageFinding(
                    finding_id=f"prep_holdout_{len(findings)}",
                    leakage_type=LeakageType.PREPROCESSING_CONTAMINATION,
                    severity=LeakageSeverity.CRITICAL,
                    fold_id=prep.fold_id,
                    message=(f"Transform '{prep.transform_id}' leaked locked holdout period data."),
                    detected_timestamp_utc=prep.data_max_available_at_utc,
                )
            )

    # 4. Benchmark leakage checks
    bm_cut = benchmark_allowed_cutoff_utc or holdout_cutoff
    if bm_cut is not None:
        for b_obs in benchmark_observations:
            if b_obs.available_at_utc > bm_cut or b_obs.timestamp_utc > bm_cut:
                _add(
                    LeakageFinding(
                        finding_id=f"bm_leak_{len(findings)}",
                        leakage_type=LeakageType.BENCHMARK_LEAKAGE,
                        severity=LeakageSeverity.HIGH,
                        message=(
                            f"Benchmark observation at {b_obs.timestamp_utc.isoformat()} "
                            f"(avail {b_obs.available_at_utc.isoformat()}) exceeds cutoff "
                            f"{bm_cut.isoformat()}."
                        ),
                        detected_timestamp_utc=b_obs.available_at_utc,
                    )
                )

    # 5. Repeated validation reuse & forbidden selection partitions
    if selection_history is not None:
        max_allow = selection_history.criterion.max_evaluations_per_validation_window
        for win_k, cnt in selection_history.validation_window_eval_counts.items():
            if cnt > max_allow:
                _add(
                    LeakageFinding(
                        finding_id=f"val_reuse_{len(findings)}",
                        leakage_type=LeakageType.REPEATED_VALIDATION_REUSE,
                        severity=LeakageSeverity.MEDIUM,
                        message=(
                            f"Validation window '{win_k}' evaluated {cnt} times (> {max_allow})."
                        ),
                    )
                )
        for tr in selection_history.trials:
            if tr.eval_partition_role in {
                FoldPartitionRole.TEST,
                FoldPartitionRole.LOCKED_HOLDOUT,
            }:
                _add(
                    LeakageFinding(
                        finding_id=f"sel_part_{len(findings)}",
                        leakage_type=LeakageType.TRAIN_TEST_CONTAMINATION,
                        severity=LeakageSeverity.CRITICAL,
                        fold_id=tr.fold_id,
                        message=(
                            f"Selection trial #{tr.trial_index} used protected partition "
                            f"'{tr.eval_partition_role.value}'."
                        ),
                    )
                )

    # 6. Locked holdout audit
    if holdout_receipt is not None and (
        holdout_receipt.contamination_detected or holdout_receipt.evaluation_count > 1
    ):
        _add(
            LeakageFinding(
                finding_id=f"holdout_contam_{len(findings)}",
                leakage_type=LeakageType.REPEATED_HOLDOUT_ACCESS,
                severity=LeakageSeverity.CRITICAL,
                message=(
                    f"Holdout '{holdout_receipt.holdout_id}' contaminated "
                    f"(state={holdout_receipt.state.value}, "
                    f"evaluations={holdout_receipt.evaluation_count})."
                ),
            )
        )

    # 7. CausalDataView boundary check
    if causal_view is not None and expected_causal_cutoff_utc is not None:
        checks.append("causal_view_clock_boundary")
        cv_f = audit_causal_view_boundary(
            causal_view=causal_view, fold_cutoff_utc=expected_causal_cutoff_utc
        )
        if cv_f is not None:
            _add(cv_f)

    crit_high = sum(
        1 for f in findings if f.severity in {LeakageSeverity.CRITICAL, LeakageSeverity.HIGH}
    )
    report_sha = compute_validation_sha256(
        {
            "audit_id": clean_aid,
            "checks": checks,
            "findings": [f.model_dump(mode="json") for f in findings],
        }
    )
    report = LeakageDiagnosticReport(
        audit_id=clean_aid,
        total_findings=len(findings),
        critical_or_high_count=crit_high,
        passed=(crit_high == 0 and len(findings) == 0),
        findings=tuple(findings),
        checks_executed=tuple(checks),
        report_sha256=report_sha,
    )
    if raise_on_critical and crit_high > 0:
        raise LeakageDetectionError(
            f"Leakage audit '{clean_aid}' detected {crit_high} CRITICAL/HIGH findings."
        )
    return report

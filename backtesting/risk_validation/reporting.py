"""Deterministic SHA-256 risk validation report generation & path-safe persistence."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError as PydanticValidationError

from backtesting.risk_validation._common import (
    MAX_SERIALIZED_RISK_REPORT_BYTES,
    compute_risk_backtest_sha256,
    validate_risk_id,
    validate_risk_utc,
)
from backtesting.risk_validation.enums import CalibrationVerdict, RiskBacktestWarningCode
from backtesting.risk_validation.exceptions import (
    RiskBacktestPersistenceError,
    RiskBacktestResourceLimitError,
    RiskBacktestValidationError,
)
from backtesting.risk_validation.models import (
    EmpiricalRiskValidationReport,
    ESCalibrationResult,
    ExcludedRiskObservation,
    ModelComparisonResult,
    VaRBacktestResult,
    WalkForwardRiskEvaluationResult,
)
from market_data.historical._common import validate_safe_file_path
from market_data.historical.exceptions import HistoricalDataError
from market_data.historical.serialization import canonical_json_dumps

__all__ = [
    "RISK_VALIDATION_REPORT_SCHEMA_VERSION",
    "generate_empirical_risk_validation_report",
    "load_risk_validation_report_json",
    "save_risk_validation_report_json",
    "serialize_risk_validation_report_json",
]

RISK_VALIDATION_REPORT_SCHEMA_VERSION: str = "1.0.0"

_DEFAULT_KNOWN_LIMITATIONS: tuple[str, ...] = (
    "Kupiec and Christoffersen asymptotics lose finite-sample power when expected breaches "
    "N*(1-alpha) < 5.",
    "McNeil-Frey and Acerbi-Szekely Z1 require tail exceedances (M >= 3 and M >= 1 respectively).",
    "Overlapping multi-period forecast horizons induce MA(h-1) serial correlation; "
    "standard tests require thinning.",
    "Historical backtests evaluate empirical calibration over past regimes and do not "
    "guarantee future stability.",
)


def _derive_overall_verdict(
    var_results: Sequence[VaRBacktestResult],
    es_results: Sequence[ESCalibrationResult],
) -> CalibrationVerdict:
    verdicts = [r.verdict for r in var_results] + [r.verdict for r in es_results]
    for target in (
        CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED,
        CalibrationVerdict.CLUSTERED_EXCEPTIONS,
        CalibrationVerdict.MISCALIBRATED_OVERCONSERVATIVE,
        CalibrationVerdict.MARGINAL_WARNING,
        CalibrationVerdict.INCONCLUSIVE,
    ):
        if target in verdicts:
            return target
    return CalibrationVerdict.CALIBRATED


def generate_empirical_risk_validation_report(
    *,
    report_id: str,
    created_at_utc: datetime,
    var_results: Sequence[VaRBacktestResult],
    es_results: Sequence[ESCalibrationResult],
    model_comparison: ModelComparisonResult | None = None,
    walk_forward_results: Sequence[WalkForwardRiskEvaluationResult] = (),
    excluded_records: Sequence[ExcludedRiskObservation] = (),
    metadata: dict[str, str] | None = None,
) -> EmpiricalRiskValidationReport:
    """Assemble an immutable, SHA-256 checksummed Phase 10.9 risk validation report."""
    clean_id = validate_risk_id(report_id, "report_id")
    clean_ts = validate_risk_utc(created_at_utc, "created_at_utc")
    v_tuple = tuple(var_results)
    e_tuple = tuple(es_results)
    if not v_tuple or not e_tuple:
        raise RiskBacktestValidationError("var_results and es_results cannot be empty.")

    ref_v = v_tuple[0]
    levels = tuple(dict.fromkeys(r.confidence_level for r in v_tuple))
    warnings: list[RiskBacktestWarningCode] = []
    for vr in v_tuple:
        warnings.extend(vr.warnings)
    for er in e_tuple:
        warnings.extend(er.warnings)
    if model_comparison is not None:
        warnings.extend(model_comparison.warnings)
    for wf in walk_forward_results:
        warnings.extend(wf.warnings)

    overall = _derive_overall_verdict(v_tuple, e_tuple)
    provisional = EmpiricalRiskValidationReport(
        report_id=clean_id,
        schema_version=RISK_VALIDATION_REPORT_SCHEMA_VERSION,
        created_at_utc=clean_ts,
        model_id=ref_v.model_id,
        currency=ref_v.currency,
        confidence_levels=levels,
        horizon=ref_v.horizon,
        var_results=v_tuple,
        es_results=e_tuple,
        model_comparison=model_comparison,
        walk_forward_results=tuple(walk_forward_results),
        excluded_records=tuple(excluded_records),
        overall_verdict=overall,
        warnings=tuple(dict.fromkeys(warnings)),
        known_limitations=_DEFAULT_KNOWN_LIMITATIONS,
        report_sha256="",
        metadata=metadata or {},
    )
    payload = provisional.model_dump(mode="json")
    payload["report_sha256"] = ""
    digest = compute_risk_backtest_sha256(payload)
    return provisional.model_copy(update={"report_sha256": digest})


def serialize_risk_validation_report_json(report: EmpiricalRiskValidationReport) -> str:
    """Serialize report canonically enforcing maximum byte size limit."""
    if not isinstance(report, EmpiricalRiskValidationReport):
        raise RiskBacktestValidationError("report must be EmpiricalRiskValidationReport.")
    raw_json = canonical_json_dumps(report.model_dump(mode="json"))
    raw_bytes = raw_json.encode("utf-8")
    if len(raw_bytes) > MAX_SERIALIZED_RISK_REPORT_BYTES:
        raise RiskBacktestResourceLimitError(
            f"Serialized report ({len(raw_bytes)} bytes) exceeds max "
            f"({MAX_SERIALIZED_RISK_REPORT_BYTES})."
        )
    return raw_json


def save_risk_validation_report_json(
    report: EmpiricalRiskValidationReport,
    file_path: str | Path,
) -> Path:
    """Persist SHA-256 verified JSON report safely via path validation."""
    try:
        safe_path = validate_safe_file_path(file_path, allowed_extensions=frozenset({".json"}))
    except HistoricalDataError as exc:
        raise RiskBacktestPersistenceError(str(exc)) from exc
    payload = serialize_risk_validation_report_json(report)
    try:
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        safe_path.write_text(payload, encoding="utf-8")
    except OSError as exc:
        raise RiskBacktestPersistenceError(f"Failed writing report: {exc}") from exc
    return safe_path


def load_risk_validation_report_json(file_path: str | Path) -> EmpiricalRiskValidationReport:
    """Load persisted JSON risk report and verify cryptographic SHA-256 integrity."""
    try:
        safe_path = validate_safe_file_path(file_path, allowed_extensions=frozenset({".json"}))
    except HistoricalDataError as exc:
        raise RiskBacktestPersistenceError(str(exc)) from exc
    if not safe_path.exists():
        raise RiskBacktestPersistenceError(f"Report file does not exist: {safe_path}")
    try:
        raw_bytes = safe_path.read_bytes()
    except OSError as exc:
        raise RiskBacktestPersistenceError(f"Failed reading report: {exc}") from exc
    if len(raw_bytes) > MAX_SERIALIZED_RISK_REPORT_BYTES:
        raise RiskBacktestResourceLimitError(
            f"Persisted report ({len(raw_bytes)} bytes) exceeds max "
            f"({MAX_SERIALIZED_RISK_REPORT_BYTES})."
        )
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
        report = EmpiricalRiskValidationReport.model_validate(parsed)
    except (UnicodeDecodeError, json.JSONDecodeError, PydanticValidationError) as exc:
        raise RiskBacktestPersistenceError(f"Invalid risk validation report JSON: {exc}") from exc

    payload = report.model_dump(mode="json")
    payload["report_sha256"] = ""
    expected_sha = compute_risk_backtest_sha256(payload)
    if report.report_sha256 != expected_sha:
        raise RiskBacktestPersistenceError(
            f"Report SHA-256 tamper mismatch: expected {expected_sha}, got {report.report_sha256}."
        )
    return report

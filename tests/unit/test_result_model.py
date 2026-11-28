"""Unit tests for CalculationResult and reproducibility metadata domain models."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from core.enums import CalculationStatus, CalculationType
from core.models.result import (
    CalculationAssumptions,
    CalculationErrorDetail,
    CalculationInputReference,
    CalculationPayload,
    CalculationResult,
    CalculationWarning,
    MetricValue,
)


@pytest.fixture
def sample_assumptions() -> CalculationAssumptions:
    """Return sample quantitative calculation assumptions."""
    return CalculationAssumptions(
        model_name="Black-Scholes-Merton",
        day_count_convention="ACT/365",
        compounding_convention="CONTINUOUS",
        volatility_convention="DECIMAL_ANNUALIZED",
        notes=("European exercise only",),
    )


@pytest.fixture
def sample_payload() -> CalculationPayload:
    """Return a sample typed calculation payload."""
    return CalculationPayload(
        metrics=(
            MetricValue(
                name="theoretical_price",
                value=Decimal("5.2345"),
                unit="USD_PER_UNIT",
            ),
        ),
        summary="Theoretical price computed cleanly.",
    )


def test_calculation_result_success_state(
    sample_utc_timestamp: datetime,
    sample_assumptions: CalculationAssumptions,
    sample_payload: CalculationPayload,
) -> None:
    """Verify valid SUCCESS CalculationResult construction."""
    result = CalculationResult(
        calculation_id="calc-001",
        calculation_type=CalculationType.THEORETICAL_PRICE,
        status=CalculationStatus.SUCCESS,
        calculated_at=sample_utc_timestamp,
        assumptions=sample_assumptions,
        input_references=(
            CalculationInputReference(
                reference_type="OptionContract",
                reference_id="opt-aapl-20260619-c200",
            ),
        ),
        payload=sample_payload,
    )
    assert result.status == CalculationStatus.SUCCESS
    assert result.payload is not None
    assert result.error is None
    assert result.warnings == ()


def test_calculation_result_warning_state(
    sample_utc_timestamp: datetime,
    sample_assumptions: CalculationAssumptions,
    sample_payload: CalculationPayload,
) -> None:
    """Verify WARNING state requires both payload and at least one warning."""
    warning = CalculationWarning(
        warning_code="NEAR_EXPIRY",
        message="Time to expiry is less than 24 hours.",
    )
    result = CalculationResult(
        calculation_id="calc-002",
        calculation_type=CalculationType.GREEKS,
        status=CalculationStatus.WARNING,
        calculated_at=sample_utc_timestamp,
        assumptions=sample_assumptions,
        payload=sample_payload,
        warnings=(warning,),
    )
    assert result.status == CalculationStatus.WARNING
    assert len(result.warnings) == 1

    # SUCCESS with warnings must be rejected
    with pytest.raises(ValidationError, match=r"must use CalculationStatus\.WARNING"):
        CalculationResult(
            calculation_id="calc-bad-success-warn",
            calculation_type=CalculationType.GREEKS,
            status=CalculationStatus.SUCCESS,
            calculated_at=sample_utc_timestamp,
            assumptions=sample_assumptions,
            payload=sample_payload,
            warnings=(warning,),
        )

    # WARNING without warnings must be rejected
    with pytest.raises(ValidationError, match="at least one CalculationWarning"):
        CalculationResult(
            calculation_id="calc-bad-warn-empty",
            calculation_type=CalculationType.GREEKS,
            status=CalculationStatus.WARNING,
            calculated_at=sample_utc_timestamp,
            assumptions=sample_assumptions,
            payload=sample_payload,
            warnings=(),
        )


def test_calculation_result_failed_state_forbids_numerical_payload(
    sample_utc_timestamp: datetime,
    sample_assumptions: CalculationAssumptions,
    sample_payload: CalculationPayload,
) -> None:
    """Verify FAILED state requires error details and forbids numerical payload."""
    err = CalculationErrorDetail(
        error_code="BRENTQ_NON_CONVERGENCE",
        message="Implied volatility root-finder did not converge within 100 iterations.",
        component="iv_solver",
    )
    failed_result = CalculationResult(
        calculation_id="calc-003",
        calculation_type=CalculationType.IMPLIED_VOLATILITY,
        status=CalculationStatus.FAILED,
        calculated_at=sample_utc_timestamp,
        assumptions=sample_assumptions,
        payload=None,
        error=err,
    )
    assert failed_result.status == CalculationStatus.FAILED
    assert failed_result.payload is None
    assert failed_result.error == err

    # FAILED with payload must be rejected
    with pytest.raises(ValidationError, match="must not carry a numerical payload"):
        CalculationResult(
            calculation_id="calc-bad-failed-payload",
            calculation_type=CalculationType.IMPLIED_VOLATILITY,
            status=CalculationStatus.FAILED,
            calculated_at=sample_utc_timestamp,
            assumptions=sample_assumptions,
            payload=sample_payload,
            error=err,
        )

    # FAILED without error details must be rejected
    with pytest.raises(ValidationError, match="must provide error details"):
        CalculationResult(
            calculation_id="calc-bad-failed-no-error",
            calculation_type=CalculationType.IMPLIED_VOLATILITY,
            status=CalculationStatus.FAILED,
            calculated_at=sample_utc_timestamp,
            assumptions=sample_assumptions,
            payload=None,
            error=None,
        )


def test_calculation_result_additional_status_and_payload_boundaries(
    sample_utc_timestamp: datetime,
    sample_assumptions: CalculationAssumptions,
    sample_payload: CalculationPayload,
) -> None:
    """Verify remaining status invariant branches and payload validation checks."""
    err = CalculationErrorDetail(
        error_code="ERR_1",
        message="Solver failed.",
        component=None,
    )
    assert err.component is None

    # Payload with summary=None and empty metrics rejection
    payload_no_summary = CalculationPayload(
        metrics=sample_payload.metrics,
        summary=None,
    )
    assert payload_no_summary.summary is None

    with pytest.raises(ValidationError, match="at least one MetricValue"):
        CalculationPayload(metrics=())

    with pytest.raises(ValidationError, match="metrics must be a sequence"):
        CalculationPayload.model_validate({"metrics": "invalid"})

    with pytest.raises(ValidationError, match="notes must be a sequence"):
        CalculationAssumptions.model_validate({"model_name": "BSM", "notes": "not-a-tuple"})

    with pytest.raises(ValidationError, match="input_references must be a sequence"):
        CalculationResult.model_validate(
            {
                "calculation_id": "c1",
                "calculation_type": CalculationType.PAYOFF,
                "status": CalculationStatus.SUCCESS,
                "calculated_at": sample_utc_timestamp,
                "assumptions": sample_assumptions,
                "input_references": "invalid",
                "payload": sample_payload,
            }
        )

    with pytest.raises(ValidationError, match="warnings must be a sequence"):
        CalculationResult.model_validate(
            {
                "calculation_id": "c1",
                "calculation_type": CalculationType.PAYOFF,
                "status": CalculationStatus.SUCCESS,
                "calculated_at": sample_utc_timestamp,
                "assumptions": sample_assumptions,
                "warnings": "invalid",
                "payload": sample_payload,
            }
        )

    # SUCCESS without payload or with error
    with pytest.raises(ValidationError, match="SUCCESS CalculationResult must include a non-null"):
        CalculationResult(
            calculation_id="c-no-payload",
            calculation_type=CalculationType.PAYOFF,
            status=CalculationStatus.SUCCESS,
            calculated_at=sample_utc_timestamp,
            assumptions=sample_assumptions,
            payload=None,
        )

    with pytest.raises(ValidationError, match="SUCCESS CalculationResult cannot include error"):
        CalculationResult(
            calculation_id="c-succ-err",
            calculation_type=CalculationType.PAYOFF,
            status=CalculationStatus.SUCCESS,
            calculated_at=sample_utc_timestamp,
            assumptions=sample_assumptions,
            payload=sample_payload,
            error=err,
        )

    # WARNING without payload or with error
    with pytest.raises(ValidationError, match="WARNING CalculationResult must include a non-null"):
        CalculationResult(
            calculation_id="c-warn-no-payload",
            calculation_type=CalculationType.PAYOFF,
            status=CalculationStatus.WARNING,
            calculated_at=sample_utc_timestamp,
            assumptions=sample_assumptions,
            payload=None,
        )

    with pytest.raises(ValidationError, match="WARNING CalculationResult cannot include error"):
        CalculationResult(
            calculation_id="c-warn-err",
            calculation_type=CalculationType.PAYOFF,
            status=CalculationStatus.WARNING,
            calculated_at=sample_utc_timestamp,
            assumptions=sample_assumptions,
            payload=sample_payload,
            error=err,
        )

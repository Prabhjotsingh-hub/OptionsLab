"""Unit tests for OptionContract domain model."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from core.enums import ExerciseStyle, OptionType, SettlementType
from core.models.option import OptionContract


def test_option_contract_valid_construction() -> None:
    """Verify OptionContract construction with non-100 multiplier and cash settlement."""
    contract = OptionContract(
        contract_id="opt-nifty-20260430-c24000",
        underlying_asset_id="idx-nifty50",
        option_type=OptionType.CALL,
        strike_price=Decimal("24000.00"),
        expiration_date=date(2026, 4, 30),
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("75"),
        currency="INR",
        metadata={"exchange_series": "NIFTY26APR"},
    )
    assert contract.contract_id == "opt-nifty-20260430-c24000"
    assert contract.option_type == OptionType.CALL
    assert contract.exercise_style == ExerciseStyle.EUROPEAN
    assert contract.settlement_type == SettlementType.CASH
    assert contract.multiplier == Decimal("75")
    assert contract.currency == "INR"
    assert contract.metadata == {"exchange_series": "NIFTY26APR"}
    assert isinstance(contract.metadata, MappingProxyType)


def test_option_contract_metadata_deep_immutability_and_serialization() -> None:
    """Verify OptionContract metadata cannot be mutated in place and round-trips cleanly."""
    source_dict = {"occ_root": "AAPL", "adjustment": "NONE"}
    contract = OptionContract(
        contract_id="opt-aapl-20260619-c200",
        underlying_asset_id="asset-aapl-001",
        option_type=OptionType.CALL,
        strike_price=Decimal("200.00"),
        expiration_date=date(2026, 6, 19),
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal("100"),
        currency="USD",
        metadata=source_dict,
    )

    # Mutating original input dict must not affect contract.metadata
    source_dict["occ_root"] = "MUTATED"
    assert contract.metadata["occ_root"] == "AAPL"

    # Attempting in-place mutation on contract.metadata must raise TypeError
    with pytest.raises(TypeError):
        contract.metadata["injected"] = "forbidden"  # type: ignore[index]

    # Verify model_dump() and model_dump(mode="json") produce plain dicts and round-trip
    dumped_python = contract.model_dump()
    assert dumped_python["metadata"] == {"occ_root": "AAPL", "adjustment": "NONE"}
    assert isinstance(dumped_python["metadata"], dict)

    dumped_json = contract.model_dump(mode="json")
    assert dumped_json["metadata"] == {"occ_root": "AAPL", "adjustment": "NONE"}
    assert isinstance(dumped_json["metadata"], dict)

    restored_from_py = OptionContract.model_validate(dumped_python)
    restored_from_json = OptionContract.model_validate(dumped_json)
    assert restored_from_py == contract
    assert restored_from_json == contract
    assert isinstance(restored_from_json.metadata, MappingProxyType)


@pytest.mark.parametrize(
    ("strike", "multiplier"),
    [
        (Decimal("0"), Decimal("100")),
        (Decimal("-10.00"), Decimal("100")),
        (Decimal("100.00"), Decimal("0")),
        (Decimal("100.00"), Decimal("-1")),
        (Decimal("NaN"), Decimal("100")),
        (Decimal("Infinity"), Decimal("100")),
    ],
)
def test_option_contract_rejects_non_positive_or_non_finite_decimals(
    strike: Decimal,
    multiplier: Decimal,
) -> None:
    """Verify strike_price and multiplier must be strictly positive and finite."""
    with pytest.raises(ValidationError):
        OptionContract(
            contract_id="opt-1",
            underlying_asset_id="asset-1",
            option_type=OptionType.PUT,
            strike_price=strike,
            expiration_date=date(2026, 6, 19),
            exercise_style=ExerciseStyle.AMERICAN,
            multiplier=multiplier,
            currency="USD",
        )


def test_option_contract_rejects_float_inputs_for_monetary_precision() -> None:
    """Verify raw binary float inputs are rejected on strike_price and multiplier."""
    with pytest.raises(ValidationError, match="raw float inputs are disallowed"):
        OptionContract.model_validate(
            {
                "contract_id": "opt-1",
                "underlying_asset_id": "asset-1",
                "option_type": "CALL",
                "strike_price": 150.5,
                "expiration_date": "2026-06-19",
                "exercise_style": "EUROPEAN",
                "multiplier": 100,
                "currency": "USD",
            }
        )


def test_option_contract_rejects_datetime_for_expiration_date() -> None:
    """Verify expiration_date rejects datetime objects to prevent silent truncation."""
    with pytest.raises(ValidationError, match="date-only value, not a datetime"):
        OptionContract.model_validate(
            {
                "contract_id": "opt-1",
                "underlying_asset_id": "asset-1",
                "option_type": "CALL",
                "strike_price": Decimal("150.00"),
                "expiration_date": datetime(2026, 6, 19, 16, 0, tzinfo=UTC),
                "exercise_style": "EUROPEAN",
                "multiplier": Decimal("100"),
                "currency": "USD",
            }
        )

    with pytest.raises(ValidationError, match="strict YYYY-MM-DD date format"):
        OptionContract.model_validate(
            {
                "contract_id": "opt-1",
                "underlying_asset_id": "asset-1",
                "option_type": "CALL",
                "strike_price": Decimal("150.00"),
                "expiration_date": "2026-06-19T16:00:00Z",
                "exercise_style": "EUROPEAN",
                "multiplier": Decimal("100"),
                "currency": "USD",
            }
        )


def test_option_contract_requires_explicit_exercise_style_and_multiplier() -> None:
    """Verify exercise_style and multiplier have no silent defaults."""
    with pytest.raises(ValidationError):
        OptionContract.model_validate(
            {
                "contract_id": "opt-1",
                "underlying_asset_id": "asset-1",
                "option_type": "CALL",
                "strike_price": Decimal("150.00"),
                "expiration_date": date(2026, 6, 19),
                "currency": "USD",
            }
        )

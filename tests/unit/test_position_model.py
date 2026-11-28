"""Unit tests for OptionPosition domain model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from core.enums import PositionDirection
from core.exceptions import CurrencyMismatchError
from core.models.option import OptionContract
from core.models.position import OptionPosition


def test_option_position_long_and_short_unit_conventions(
    sample_call_contract: OptionContract,
) -> None:
    """Verify LONG and SHORT positions distinguish unit, contract, total, and signed cash flows."""
    ist = timezone(timedelta(hours=5, minutes=30))
    created_local = datetime(2026, 3, 15, 20, 0, 0, tzinfo=ist)

    short_pos = OptionPosition(
        position_id="pos-short-001",
        contract=sample_call_contract,
        direction=PositionDirection.SHORT,
        quantity=Decimal("3"),
        entry_premium=Decimal("4.50"),
        transaction_cost=Decimal("1.95"),
        currency="USD",
        created_at=created_local,
    )

    assert short_pos.direction == PositionDirection.SHORT
    assert short_pos.direction_sign == -1
    assert short_pos.quantity == Decimal("3")
    assert short_pos.entry_premium == Decimal("4.50")
    assert short_pos.premium_per_contract == Decimal("450.00")
    assert short_pos.total_entry_premium == Decimal("1350.00")
    # SHORT receives premium (+1350.00) and pays transaction cost (-1.95) -> +1348.05
    assert short_pos.signed_premium_cash_flow == Decimal("1350.00")
    assert short_pos.transaction_cost == Decimal("1.95")
    assert short_pos.net_initial_cash_flow == Decimal("1348.05")
    assert short_pos.created_at.tzinfo == UTC
    assert short_pos.created_at == datetime(2026, 3, 15, 14, 30, 0, tzinfo=UTC)

    long_pos = OptionPosition(
        position_id="pos-long-001",
        contract=sample_call_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("3"),
        entry_premium=Decimal("4.50"),
        transaction_cost=Decimal("1.95"),
        currency="USD",
        created_at=created_local,
    )

    assert long_pos.direction == PositionDirection.LONG
    assert long_pos.direction_sign == 1
    assert long_pos.premium_per_contract == Decimal("450.00")
    assert long_pos.total_entry_premium == Decimal("1350.00")
    # LONG pays premium (-1350.00) and pays transaction cost (-1.95) -> -1351.95
    assert long_pos.signed_premium_cash_flow == Decimal("-1350.00")
    assert long_pos.net_initial_cash_flow == Decimal("-1351.95")


def test_option_position_zero_premium_cash_flow_sign(
    sample_call_contract: OptionContract,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify zero entry_premium on a LONG position produces unsigned 0.00 premium cash flow."""
    zero_prem_long = OptionPosition(
        position_id="pos-zero-prem",
        contract=sample_call_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("1"),
        entry_premium=Decimal("0.00"),
        transaction_cost=Decimal("1.25"),
        currency="USD",
        created_at=sample_utc_timestamp,
    )
    assert zero_prem_long.signed_premium_cash_flow == Decimal("0.00")
    assert not zero_prem_long.signed_premium_cash_flow.is_signed()
    assert zero_prem_long.net_initial_cash_flow == Decimal("-1.25")


def test_option_position_rejects_negative_quantity_for_short(
    sample_call_contract: OptionContract,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify short positions cannot use negative quantity."""
    with pytest.raises(ValidationError, match="strictly positive"):
        OptionPosition(
            position_id="pos-bad-qty",
            contract=sample_call_contract,
            direction=PositionDirection.SHORT,
            quantity=Decimal("-1"),
            entry_premium=Decimal("4.50"),
            currency="USD",
            created_at=sample_utc_timestamp,
        )


@pytest.mark.parametrize(
    ("entry_premium", "transaction_cost"),
    [
        (Decimal("-0.01"), Decimal("0.00")),
        (Decimal("1.00"), Decimal("-0.50")),
    ],
)
def test_option_position_rejects_negative_premium_or_cost(
    sample_call_contract: OptionContract,
    sample_utc_timestamp: datetime,
    entry_premium: Decimal,
    transaction_cost: Decimal,
) -> None:
    """Verify entry_premium and transaction_cost cannot be negative."""
    with pytest.raises(ValidationError, match="cannot be negative"):
        OptionPosition(
            position_id="pos-bad-monetary",
            contract=sample_call_contract,
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=entry_premium,
            transaction_cost=transaction_cost,
            currency="USD",
            created_at=sample_utc_timestamp,
        )


def test_option_position_rejects_currency_mismatch(
    sample_call_contract: OptionContract,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify position currency must match contract currency and raises CurrencyMismatchError."""
    with pytest.raises(ValidationError, match="does not match contract currency") as exc_info:
        OptionPosition(
            position_id="pos-curr-mismatch",
            contract=sample_call_contract,
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("5.00"),
            currency="EUR",
            created_at=sample_utc_timestamp,
        )
    underlying_err = exc_info.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(underlying_err, CurrencyMismatchError)


def test_option_position_rejects_naive_timestamp(
    sample_call_contract: OptionContract,
) -> None:
    """Verify naive datetime is rejected for created_at."""
    naive_dt = datetime(2026, 3, 15, 14, 30, 0)  # noqa: DTZ001
    with pytest.raises(ValidationError, match="timezone-aware"):
        OptionPosition(
            position_id="pos-naive-dt",
            contract=sample_call_contract,
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("5.00"),
            currency="USD",
            created_at=naive_dt,
        )

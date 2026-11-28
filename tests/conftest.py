"""Shared pytest fixtures for OptionsLab unit and integration tests."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from core.enums import (
    AssetCategory,
    ExerciseStyle,
    OptionType,
    PositionDirection,
    SettlementType,
)
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.models.strategy import StrategyLeg


@pytest.fixture
def sample_utc_timestamp() -> datetime:
    """Return a deterministic timezone-aware UTC timestamp."""
    return datetime(2026, 3, 15, 14, 30, 0, tzinfo=UTC)


@pytest.fixture
def sample_asset() -> UnderlyingAsset:
    """Return a validated sample equity UnderlyingAsset."""
    return UnderlyingAsset(
        asset_id="asset-aapl-001",
        symbol="AAPL",
        display_name="Apple Inc. Common Stock",
        category=AssetCategory.EQUITY,
        currency="USD",
        exchange="XNAS",
    )


@pytest.fixture
def sample_call_contract() -> OptionContract:
    """Return a validated European call OptionContract."""
    return OptionContract(
        contract_id="opt-aapl-20260619-c200",
        underlying_asset_id="asset-aapl-001",
        option_type=OptionType.CALL,
        strike_price=Decimal("200.00"),
        expiration_date=date(2026, 6, 19),
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.PHYSICAL,
        multiplier=Decimal("100"),
        currency="USD",
        metadata={"series": "JUN26"},
    )


@pytest.fixture
def sample_put_contract() -> OptionContract:
    """Return a validated European put OptionContract on the same underlying."""
    return OptionContract(
        contract_id="opt-aapl-20260619-p180",
        underlying_asset_id="asset-aapl-001",
        option_type=OptionType.PUT,
        strike_price=Decimal("180.00"),
        expiration_date=date(2026, 6, 19),
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.PHYSICAL,
        multiplier=Decimal("100"),
        currency="USD",
    )


@pytest.fixture
def sample_long_leg(sample_call_contract: OptionContract) -> StrategyLeg:
    """Return a validated LONG StrategyLeg."""
    return StrategyLeg(
        contract=sample_call_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("2"),
        entry_premium=Decimal("5.25"),
        transaction_cost=Decimal("1.30"),
    )

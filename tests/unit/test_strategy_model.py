"""Unit tests for Strategy and StrategyLeg domain models."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from core.enums import ExerciseStyle, OptionType, PositionDirection
from core.exceptions import CurrencyMismatchError, DomainValidationError, StrategyConsistencyError
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.models.strategy import Strategy, StrategyLeg


def test_strategy_multi_leg_valid_construction_and_cash_flows(
    sample_call_contract: OptionContract,
    sample_put_contract: OptionContract,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify multi-leg construction, signed leg cash flows, and strategy aggregates."""
    leg1 = StrategyLeg(
        contract=sample_call_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("1"),
        entry_premium=Decimal("5.20"),
        transaction_cost=Decimal("0.65"),
    )
    leg2 = StrategyLeg(
        contract=sample_put_contract,
        direction=PositionDirection.SHORT,
        quantity=Decimal("1"),
        entry_premium=Decimal("3.10"),
        transaction_cost=Decimal("0.65"),
    )

    strategy = Strategy(
        strategy_id="strat-001",
        name="Synthetic Forward / Risk Reversal",
        description="Long OTM Call and Short OTM Put",
        legs=(leg1, leg2),
        created_at=sample_utc_timestamp,
    )

    assert len(strategy.legs) == 2
    assert isinstance(strategy.legs, tuple)
    assert strategy.has_uniform_multiplier is True

    # Leg 1 (LONG): gross=520.00, signed=-520.00, fee=0.65, net=-520.65
    assert leg1.direction_sign == 1
    assert leg1.premium_per_contract == Decimal("520.00")
    assert leg1.total_entry_premium == Decimal("520.00")
    assert leg1.signed_premium_cash_flow == Decimal("-520.00")
    assert leg1.net_initial_cash_flow == Decimal("-520.65")

    # Leg 2 (SHORT): gross=310.00, signed=+310.00, fee=0.65, net=+309.35
    assert leg2.direction_sign == -1
    assert leg2.premium_per_contract == Decimal("310.00")
    assert leg2.total_entry_premium == Decimal("310.00")
    assert leg2.signed_premium_cash_flow == Decimal("310.00")
    assert leg2.net_initial_cash_flow == Decimal("309.35")

    # Strategy aggregates: net_premium = -520.00 + 310.00 = -210.00; fees = 1.30; net = -211.30
    assert strategy.total_transaction_cost == Decimal("1.30")
    assert strategy.net_premium_cash_flow == Decimal("-210.00")
    assert strategy.net_initial_cash_flow == Decimal("-211.30")
    assert strategy.metadata == {}
    assert isinstance(strategy.metadata, MappingProxyType)


def test_strategy_leg_zero_premium_cash_flow(
    sample_call_contract: OptionContract,
) -> None:
    """Verify zero entry_premium on a LONG StrategyLeg yields unsigned 0.00 signed cash flow."""
    leg = StrategyLeg(
        contract=sample_call_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("1"),
        entry_premium=Decimal("0.00"),
        transaction_cost=Decimal("0.50"),
    )
    assert leg.signed_premium_cash_flow == Decimal("0.00")
    assert not leg.signed_premium_cash_flow.is_signed()
    assert leg.net_initial_cash_flow == Decimal("-0.50")


def test_strategy_rejects_empty_legs(sample_utc_timestamp: datetime) -> None:
    """Verify empty strategies are rejected explicitly with StrategyConsistencyError."""
    with pytest.raises(ValidationError, match="at least one StrategyLeg") as exc_info:
        Strategy(
            strategy_id="strat-empty",
            name="Empty Strategy",
            legs=(),
            created_at=sample_utc_timestamp,
        )
    underlying_err = exc_info.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(underlying_err, StrategyConsistencyError)


def test_strategy_rejects_incompatible_underlying_assets(
    sample_call_contract: OptionContract,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify legs referencing different underlying assets are rejected."""
    other_underlying_contract = OptionContract(
        contract_id="opt-msft-20260619-c400",
        underlying_asset_id="asset-msft-002",
        option_type=OptionType.CALL,
        strike_price=Decimal("400.00"),
        expiration_date=date(2026, 6, 19),
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal("100"),
        currency="USD",
    )
    leg1 = StrategyLeg(
        contract=sample_call_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("1"),
        entry_premium=Decimal("5.00"),
    )
    leg2 = StrategyLeg(
        contract=other_underlying_contract,
        direction=PositionDirection.SHORT,
        quantity=Decimal("1"),
        entry_premium=Decimal("6.00"),
    )

    with pytest.raises(ValidationError, match="incompatible with strategy underlying") as exc_info:
        Strategy(
            strategy_id="strat-mismatch-underlying",
            name="Invalid Cross-Asset Strategy",
            legs=(leg1, leg2),
            created_at=sample_utc_timestamp,
        )
    underlying_err = exc_info.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(underlying_err, StrategyConsistencyError)


def test_strategy_rejects_incompatible_currencies_and_supports_heterogeneous_multipliers(
    sample_call_contract: OptionContract,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify mismatched currency is rejected while heterogeneous multipliers are supported."""
    different_currency_contract = OptionContract(
        contract_id="opt-aapl-eur",
        underlying_asset_id="asset-aapl-001",
        option_type=OptionType.CALL,
        strike_price=Decimal("200.00"),
        expiration_date=date(2026, 6, 19),
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal("100"),
        currency="EUR",
    )
    mini_multiplier_contract = OptionContract(
        contract_id="opt-aapl-mini",
        underlying_asset_id="asset-aapl-001",
        option_type=OptionType.CALL,
        strike_price=Decimal("210.00"),
        expiration_date=date(2026, 6, 19),
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal("10"),
        currency="USD",
    )

    base_leg = StrategyLeg(
        contract=sample_call_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("1"),
        entry_premium=Decimal("5.00"),
        transaction_cost=Decimal("1.00"),
    )

    with pytest.raises(ValidationError, match="incompatible with strategy currency") as exc_info:
        Strategy(
            strategy_id="strat-curr-mismatch",
            name="Mismatched Currency",
            legs=(
                base_leg,
                StrategyLeg(
                    contract=different_currency_contract,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5.00"),
                ),
            ),
            created_at=sample_utc_timestamp,
        )
    underlying_err = exc_info.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(underlying_err, CurrencyMismatchError)

    # Heterogeneous multiplier strategy (e.g., standard 100-multiplier leg + 10-multiplier mini leg)
    mini_short_leg = StrategyLeg(
        contract=mini_multiplier_contract,
        direction=PositionDirection.SHORT,
        quantity=Decimal("5"),
        entry_premium=Decimal("3.00"),
        transaction_cost=Decimal("2.50"),
    )
    mixed_mult_strategy = Strategy(
        strategy_id="strat-mixed-mult",
        name="Standard vs Mini Call Spread",
        legs=(base_leg, mini_short_leg),
        created_at=sample_utc_timestamp,
    )
    assert mixed_mult_strategy.has_uniform_multiplier is False
    assert base_leg.signed_premium_cash_flow == Decimal("-500.00")
    assert mini_short_leg.signed_premium_cash_flow == Decimal("150.00")
    assert mixed_mult_strategy.net_premium_cash_flow == Decimal("-350.00")
    assert mixed_mult_strategy.total_transaction_cost == Decimal("3.50")
    assert mixed_mult_strategy.net_initial_cash_flow == Decimal("-353.50")


def test_strategy_metadata_deep_immutability_and_round_trip(
    sample_long_leg: StrategyLeg,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify Strategy metadata is deeply immutable and serializes cleanly via model_dump."""
    s1 = Strategy(
        strategy_id="s1",
        name="Strategy 1",
        legs=(sample_long_leg,),
        created_at=sample_utc_timestamp,
        metadata={"desk": "vol_arb"},
    )
    s2 = Strategy(
        strategy_id="s2",
        name="Strategy 2",
        legs=(sample_long_leg,),
        created_at=sample_utc_timestamp,
    )
    assert s1.metadata is not s2.metadata
    assert isinstance(s1.metadata, MappingProxyType)

    with pytest.raises(TypeError):
        s1.metadata["desk"] = "mutated"  # type: ignore[index]

    dumped = s1.model_dump()
    dumped_json = s1.model_dump(mode="json")
    assert dumped["metadata"] == {"desk": "vol_arb"}
    assert isinstance(dumped["metadata"], dict)
    assert dumped_json["metadata"] == {"desk": "vol_arb"}

    restored = Strategy.model_validate(dumped_json)
    assert restored == s1
    assert isinstance(restored.metadata, MappingProxyType)


def test_strategy_rejects_invalid_description_or_non_sequence_legs(
    sample_long_leg: StrategyLeg,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify Strategy rejects non-string descriptions and non-sequence legs."""
    with pytest.raises(ValidationError, match="description must be a string"):
        Strategy.model_validate(
            {
                "strategy_id": "s-bad-desc",
                "name": "Bad Desc",
                "description": 123,
                "legs": (sample_long_leg,),
                "created_at": sample_utc_timestamp,
            }
        )

    with pytest.raises(ValidationError, match="legs must be a sequence"):
        Strategy.model_validate(
            {
                "strategy_id": "s-bad-legs",
                "name": "Bad Legs",
                "legs": "not-a-leg-sequence",
                "created_at": sample_utc_timestamp,
            }
        )


def test_strategy_helper_properties_and_from_position(
    sample_call_contract: OptionContract,
    sample_put_contract: OptionContract,
    sample_utc_timestamp: datetime,
) -> None:
    """Verify StrategyLeg.from_position and Strategy Phase 3 helper properties."""
    pos = OptionPosition(
        position_id="pos-001",
        contract=sample_call_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("2"),
        entry_premium=Decimal("5.20"),
        transaction_cost=Decimal("1.10"),
        currency="USD",
        created_at=sample_utc_timestamp,
    )
    leg_from_pos = StrategyLeg.from_position(pos)
    assert leg_from_pos.contract == sample_call_contract
    assert leg_from_pos.direction == PositionDirection.LONG
    assert leg_from_pos.quantity == Decimal("2")
    assert leg_from_pos.entry_premium == Decimal("5.20")
    assert leg_from_pos.transaction_cost == Decimal("1.10")
    assert leg_from_pos.net_initial_cash_flow == pos.net_initial_cash_flow

    with pytest.raises(DomainValidationError, match="position must be an OptionPosition"):
        StrategyLeg.from_position("invalid-position")  # type: ignore[arg-type]

    # Same expiration strategy with duplicate strike + lower strike
    dup_strike_leg = StrategyLeg(
        contract=sample_call_contract,
        direction=PositionDirection.SHORT,
        quantity=Decimal("1"),
        entry_premium=Decimal("5.00"),
    )
    put_leg = StrategyLeg(
        contract=sample_put_contract,
        direction=PositionDirection.LONG,
        quantity=Decimal("1"),
        entry_premium=Decimal("3.10"),
    )
    same_exp_strategy = Strategy(
        strategy_id="strat-helpers-001",
        name="Helper Test Strategy",
        legs=(leg_from_pos, put_leg, dup_strike_leg),
        created_at=sample_utc_timestamp,
    )
    assert same_exp_strategy.underlying_asset_id == "asset-aapl-001"
    assert same_exp_strategy.currency == "USD"
    assert same_exp_strategy.has_uniform_expiration is True
    assert same_exp_strategy.unique_strikes == (Decimal("180.00"), Decimal("200.00"))

    # Different expiration strategy (valid general Strategy, has_uniform_expiration is False)
    later_exp_contract = OptionContract(
        contract_id="opt-aapl-20260918-c210",
        underlying_asset_id="asset-aapl-001",
        option_type=OptionType.CALL,
        strike_price=Decimal("210.00"),
        expiration_date=date(2026, 9, 18),
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal("100"),
        currency="USD",
    )
    later_leg = StrategyLeg(
        contract=later_exp_contract,
        direction=PositionDirection.SHORT,
        quantity=Decimal("1"),
        entry_premium=Decimal("6.50"),
    )
    calendar_strategy = Strategy(
        strategy_id="strat-cal-001",
        name="Calendar Spread Strategy",
        legs=(leg_from_pos, later_leg),
        created_at=sample_utc_timestamp,
    )
    assert calendar_strategy.has_uniform_expiration is False
    assert calendar_strategy.unique_strikes == (Decimal("200.00"), Decimal("210.00"))

"""Unit tests for Phase 9.2 Portfolio Domain Models, Ownership, FX & Structural Invariants."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime
from decimal import Decimal, getcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

import core
import core.models as core_models
from core.enums import (
    AssetCategory,
    CalculationStatus,
    DataQualityStatus,
    ExerciseStyle,
    HorizonDayCount,
    OptionType,
    PortfolioComponentKind,
    PortfolioPositionStatus,
    PortfolioScenarioKind,
    PositionDirection,
    RiskEstimationFlag,
    RiskMeasure,
    RiskMethodology,
    SettlementType,
)
from core.exceptions import (
    PortfolioConsistencyError,
    PortfolioOwnershipError,
    PortfolioResourceLimitError,
    PortfolioValidationError,
    RiskConsistencyError,
    RiskError,
    RiskResourceLimitError,
    RiskValidationError,
)
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.models.portfolio import (
    MAX_PORTFOLIO_ASSETS,
    MAX_PORTFOLIO_CURRENCIES,
    MAX_PORTFOLIO_POSITIONS,
    MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS,
    MAX_PORTFOLIO_SIGNIFICAND_DIGITS,
    MAX_PORTFOLIO_STRATEGIES,
    FxRateQuote,
    Portfolio,
    PortfolioAssetExposure,
    PortfolioCashBalance,
    PortfolioCurrencyExposure,
    PortfolioPosition,
    PortfolioRiskContribution,
    PortfolioRiskReport,
    PortfolioRiskSummary,
    PortfolioScenarioResult,
    PortfolioStrategy,
    PortfolioValuation,
)
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions
from core.models.risk import RiskCalculationMetadata, RiskHorizon, RiskResultMetadata
from core.models.strategy import Strategy, StrategyLeg

_TS = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)
_TS_EARLIER = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
_TS_LATER = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
_EXP = date(2026, 9, 18)


def _asset(
    asset_id: str = "asset-spy", symbol: str = "SPY", currency: str = "USD"
) -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id=asset_id,
        symbol=symbol,
        display_name=f"{symbol} Underlying",
        category=AssetCategory.ETF,
        currency=currency,
    )


def _contract(
    contract_id: str = "c-spy-100",
    asset_id: str = "asset-spy",
    strike: str = "100",
    currency: str = "USD",
    option_type: OptionType = OptionType.CALL,
) -> OptionContract:
    return OptionContract(
        contract_id=contract_id,
        underlying_asset_id=asset_id,
        option_type=option_type,
        strike_price=Decimal(strike),
        expiration_date=_EXP,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("100"),
        currency=currency,
    )


def _opt_pos(
    position_id: str = "opt-pos-1",
    contract: OptionContract | None = None,
    direction: PositionDirection = PositionDirection.LONG,
    quantity: str = "2",
    entry_premium: str = "5.00",
    created_at: datetime = _TS_EARLIER,
) -> OptionPosition:
    c = contract or _contract()
    return OptionPosition(
        position_id=position_id,
        contract=c,
        direction=direction,
        quantity=Decimal(quantity),
        entry_premium=Decimal(entry_premium),
        transaction_cost=Decimal("1.50"),
        currency=c.currency,
        created_at=created_at,
    )


def _build_valid_portfolio() -> tuple[Portfolio, PortfolioStrategy, PortfolioPosition]:
    spy = _asset("asset-spy", "SPY", "USD")
    nifty = _asset("asset-nifty", "NIFTY", "INR")

    c_spy_100 = _contract("c-spy-100", "asset-spy", "100", "USD", OptionType.CALL)
    c_spy_105 = _contract("c-spy-105", "asset-spy", "105", "USD", OptionType.CALL)
    c_nifty_24k = _contract("c-nifty-24000", "asset-nifty", "24000", "INR", OptionType.PUT)

    op_leg_0 = _opt_pos("op-leg-0", c_spy_100, PositionDirection.LONG, "1", "6.00")
    op_leg_1 = _opt_pos("op-leg-1", c_spy_105, PositionDirection.SHORT, "1", "3.00")
    op_standalone = _opt_pos("op-standalone", c_nifty_24k, PositionDirection.LONG, "3", "150.00")

    strat = Strategy(
        strategy_id="strat-spy-bull",
        name="SPY Bull Call Spread",
        created_at=_TS_EARLIER,
        legs=(
            StrategyLeg(
                contract=c_spy_100,
                direction=PositionDirection.LONG,
                quantity=Decimal("1"),
                entry_premium=Decimal("6.00"),
                transaction_cost=Decimal("1.50"),
            ),
            StrategyLeg(
                contract=c_spy_105,
                direction=PositionDirection.SHORT,
                quantity=Decimal("1"),
                entry_premium=Decimal("3.00"),
                transaction_cost=Decimal("1.50"),
            ),
        ),
    )

    p_leg_0 = PortfolioPosition(
        portfolio_position_id="pp-leg-0",
        portfolio_id="port-main",
        position=op_leg_0,
        parent_strategy_id="ps-spy-bull",
        opened_at=_TS_EARLIER,
    )
    p_leg_1 = PortfolioPosition(
        portfolio_position_id="pp-leg-1",
        portfolio_id="port-main",
        position=op_leg_1,
        parent_strategy_id="ps-spy-bull",
        opened_at=_TS_EARLIER,
    )
    p_strat = PortfolioStrategy(
        portfolio_strategy_id="ps-spy-bull",
        portfolio_id="port-main",
        strategy=strat,
        member_positions=(p_leg_0, p_leg_1),
        opened_at=_TS_EARLIER,
    )
    p_standalone = PortfolioPosition(
        portfolio_position_id="pp-nifty-put",
        portfolio_id="port-main",
        position=op_standalone,
        opened_at=_TS_EARLIER,
        book_tag="TAIL_HEDGE",
        provenance="DESK_A",
    )

    cash_usd = PortfolioCashBalance(
        currency="USD",
        amount=Decimal("25000.50"),
        as_of=_TS,
        account_bucket="PRIMARY_USD",
        is_margin_collateral=True,
    )
    cash_inr = PortfolioCashBalance(
        currency="INR",
        amount=Decimal("-5000.00"),
        as_of=_TS,
        account_bucket="MARGIN_INR",
    )

    portfolio = Portfolio(
        portfolio_id="port-main",
        name="Global Multi-Asset Book",
        base_currency="USD",
        as_of=_TS,
        assets=(nifty, spy),
        standalone_positions=(p_standalone,),
        strategies=(p_strat,),
        cash_balances=(cash_usd, cash_inr),
        metadata={"desk": "systematic-options"},
    )
    return portfolio, p_strat, p_standalone


def _assumptions(name: str = "PORTFOLIO_PHASE9_VALUATION") -> CalculationAssumptions:
    return CalculationAssumptions(
        model_name=name,
        notes=("Design contract verification fixture.",),
    )


def _risk_metadata(
    currency: str = "USD",
    methodology: RiskMethodology = RiskMethodology.HISTORICAL_SIMULATION,
) -> RiskResultMetadata:
    return RiskResultMetadata(
        result_id="res-port-1",
        currency=currency,
        status=CalculationStatus.SUCCESS,
        calculation=RiskCalculationMetadata(
            methodology=methodology,
            risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
            quantile_method=core.EmpiricalQuantileMethod.EMPIRICAL_LOWER,
            sample_size=250,
            calculated_at=_TS,
            assumptions=_assumptions("PORTFOLIO_HIST_VAR"),
        ),
    )


class TestPhase92ExportsAndArchitectureBoundaries:
    """Verify exports, exception hierarchy, and strict pure-Decimal core boundaries."""

    def test_public_exports_and_exception_hierarchy(self) -> None:
        expected_models = {
            "MAX_PORTFOLIO_ASSETS",
            "MAX_PORTFOLIO_CURRENCIES",
            "MAX_PORTFOLIO_POSITIONS",
            "MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS",
            "MAX_PORTFOLIO_SIGNIFICAND_DIGITS",
            "MAX_PORTFOLIO_STRATEGIES",
            "FxRateQuote",
            "Portfolio",
            "PortfolioAssetExposure",
            "PortfolioCashBalance",
            "PortfolioCurrencyExposure",
            "PortfolioPosition",
            "PortfolioRiskContribution",
            "PortfolioRiskReport",
            "PortfolioRiskSummary",
            "PortfolioScenarioResult",
            "PortfolioStrategy",
            "PortfolioValuation",
        }
        assert expected_models.issubset(set(core_models.__all__))
        assert expected_models.issubset(set(core.__all__))
        for sym in expected_models | {
            "PortfolioComponentKind",
            "PortfolioConsistencyError",
            "PortfolioOwnershipError",
            "PortfolioPositionStatus",
            "PortfolioResourceLimitError",
            "PortfolioScenarioKind",
            "PortfolioValidationError",
            "RiskFactorType",
        }:
            assert sym in core.__all__
            assert hasattr(core, sym)

        assert issubclass(PortfolioValidationError, RiskValidationError)
        assert issubclass(PortfolioOwnershipError, RiskConsistencyError)
        assert issubclass(PortfolioConsistencyError, RiskConsistencyError)
        assert issubclass(PortfolioResourceLimitError, RiskResourceLimitError)
        assert issubclass(PortfolioResourceLimitError, RiskError)

    def test_portfolio_module_has_zero_float_or_forbidden_imports(self) -> None:
        root = Path(__file__).resolve().parents[2]
        source = (root / "core" / "models" / "portfolio.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden = {
            "numpy",
            "scipy",
            "pandas",
            "market_data",
            "config",
            "app",
            "streamlit",
            "sqlalchemy",
            "psycopg",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in forbidden
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "float"


class TestPortfolioConstructionOwnershipAndLifecycle:
    """Verify Portfolio, PortfolioStrategy, PortfolioPosition, cash & lifecycle invariants."""

    def test_valid_multi_asset_portfolio_construction_and_properties(self) -> None:
        ctx_before = (getcontext().prec, getcontext().rounding)
        portfolio, p_strat, p_standalone = _build_valid_portfolio()
        assert (getcontext().prec, getcontext().rounding) == ctx_before

        assert portfolio.ordered_asset_ids == ("asset-nifty", "asset-spy")
        assert portfolio.active_currencies == ("INR", "USD")
        assert portfolio.active_position_count == 3
        assert portfolio.inactive_position_count == 0
        assert portfolio.active_standalone_positions == (p_standalone,)
        assert portfolio.active_strategies == (p_strat,)

        # Cash-only portfolio allowed
        cash_only = Portfolio(
            portfolio_id="port-cash",
            name="USD Treasury Cash",
            base_currency="USD",
            as_of=_TS,
            assets=(),
            cash_balances=(
                PortfolioCashBalance(currency="USD", amount=Decimal("10000"), as_of=_TS),
            ),
        )
        assert cash_only.ordered_asset_ids == ()
        assert cash_only.active_currencies == ("USD",)

    def test_empty_portfolio_and_orphan_assets_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot be empty"):
            Portfolio(
                portfolio_id="port-empty",
                name="Empty Book",
                base_currency="USD",
                as_of=_TS,
                assets=(_asset(),),
            )

    def test_duplicate_identifiers_double_counting_and_ownership_rejections(self) -> None:
        spy = _asset()
        c_100 = _contract()
        c_105 = _contract("c-spy-105", strike="105")
        op0 = _opt_pos("op-1", c_100, PositionDirection.LONG, "1", "6.00")
        op1 = _opt_pos("op-2", c_105, PositionDirection.SHORT, "1", "3.00")
        strat = Strategy(
            strategy_id="strat-1",
            name="Bull Call",
            created_at=_TS_EARLIER,
            legs=(
                StrategyLeg(
                    contract=c_100,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("6.00"),
                    transaction_cost=Decimal("1.50"),
                ),
                StrategyLeg(
                    contract=c_105,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("3.00"),
                    transaction_cost=Decimal("1.50"),
                ),
            ),
        )
        ps = PortfolioStrategy(
            portfolio_strategy_id="ps-1",
            portfolio_id="port-1",
            strategy=strat,
            member_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp-1",
                    portfolio_id="port-1",
                    position=op0,
                    parent_strategy_id="ps-1",
                    opened_at=_TS_EARLIER,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp-2",
                    portfolio_id="port-1",
                    position=op1,
                    parent_strategy_id="ps-1",
                    opened_at=_TS_EARLIER,
                ),
            ),
            opened_at=_TS_EARLIER,
        )

        # Standalone item with parent_strategy_id != None rejected
        illegitimate_standalone = PortfolioPosition(
            portfolio_position_id="pp-standalone",
            portfolio_id="port-1",
            position=_opt_pos("op-extra", c_100),
            parent_strategy_id="ps-1",
            opened_at=_TS_EARLIER,
        )
        with pytest.raises(ValidationError, match="parent_strategy_id"):
            Portfolio(
                portfolio_id="port-1",
                name="Bad Standalone",
                base_currency="USD",
                as_of=_TS,
                assets=(spy,),
                standalone_positions=(illegitimate_standalone,),
            )

        # Same portfolio_position_id in standalone and strategy rejected
        dup_pp = PortfolioPosition(
            portfolio_position_id="pp-1",
            portfolio_id="port-1",
            position=_opt_pos("op-distinct", c_100),
            opened_at=_TS_EARLIER,
        )
        with pytest.raises(ValidationError, match="Duplicate portfolio_position_id"):
            Portfolio(
                portfolio_id="port-1",
                name="Dup PP ID",
                base_currency="USD",
                as_of=_TS,
                assets=(spy,),
                standalone_positions=(dup_pp,),
                strategies=(ps,),
            )

        # Same underlying OptionPosition.position_id double-counted rejected
        dup_opt = PortfolioPosition(
            portfolio_position_id="pp-unique",
            portfolio_id="port-1",
            position=op0,
            opened_at=_TS_EARLIER,
        )
        with pytest.raises(ValidationError, match="double-count"):
            Portfolio(
                portfolio_id="port-1",
                name="Dup Opt Pos",
                base_currency="USD",
                as_of=_TS,
                assets=(spy,),
                standalone_positions=(dup_opt,),
                strategies=(ps,),
            )

        # Wrong portfolio_id on strategy or position rejected
        wrong_port_pos = PortfolioPosition(
            portfolio_position_id="pp-wrong",
            portfolio_id="other-port",
            position=_opt_pos("op-other", c_100),
            opened_at=_TS_EARLIER,
        )
        with pytest.raises(ValidationError, match="portfolio_id"):
            Portfolio(
                portfolio_id="port-1",
                name="Wrong Owner",
                base_currency="USD",
                as_of=_TS,
                assets=(spy,),
                standalone_positions=(wrong_port_pos,),
            )

    def test_strategy_bijection_and_duplicate_strategy_failures(self) -> None:
        spy = _asset()
        c_100 = _contract()
        c_105 = _contract("c-spy-105", strike="105")
        op0 = _opt_pos("op-1", c_100, PositionDirection.LONG, "1", "6.00")
        op1_wrong_qty = _opt_pos("op-2", c_105, PositionDirection.SHORT, "5", "3.00")
        strat = Strategy(
            strategy_id="strat-1",
            name="Bull Call",
            created_at=_TS_EARLIER,
            legs=(
                StrategyLeg(
                    contract=c_100,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("6.00"),
                    transaction_cost=Decimal("1.50"),
                ),
                StrategyLeg(
                    contract=c_105,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("3.00"),
                    transaction_cost=Decimal("1.50"),
                ),
            ),
        )

        # Wrong count of member_positions
        with pytest.raises(ValidationError, match="bijection failed"):
            PortfolioStrategy(
                portfolio_strategy_id="ps-1",
                portfolio_id="port-1",
                strategy=strat,
                member_positions=(
                    PortfolioPosition(
                        portfolio_position_id="pp-1",
                        portfolio_id="port-1",
                        position=op0,
                        parent_strategy_id="ps-1",
                        opened_at=_TS_EARLIER,
                    ),
                ),
                opened_at=_TS_EARLIER,
            )

        # Wrong parent_strategy_id
        with pytest.raises(ValidationError, match="parent_strategy_id"):
            PortfolioStrategy(
                portfolio_strategy_id="ps-1",
                portfolio_id="port-1",
                strategy=strat,
                member_positions=(
                    PortfolioPosition(
                        portfolio_position_id="pp-1",
                        portfolio_id="port-1",
                        position=op0,
                        parent_strategy_id="ps-other",
                        opened_at=_TS_EARLIER,
                    ),
                    PortfolioPosition(
                        portfolio_position_id="pp-2",
                        portfolio_id="port-1",
                        position=_opt_pos("op-2", c_105, PositionDirection.SHORT, "1", "3.00"),
                        parent_strategy_id="ps-1",
                        opened_at=_TS_EARLIER,
                    ),
                ),
                opened_at=_TS_EARLIER,
            )

        # Quantity mismatch between leg and member position
        with pytest.raises(ValidationError, match="Strategy leg 1"):
            PortfolioStrategy(
                portfolio_strategy_id="ps-1",
                portfolio_id="port-1",
                strategy=strat,
                member_positions=(
                    PortfolioPosition(
                        portfolio_position_id="pp-1",
                        portfolio_id="port-1",
                        position=op0,
                        parent_strategy_id="ps-1",
                        opened_at=_TS_EARLIER,
                    ),
                    PortfolioPosition(
                        portfolio_position_id="pp-2",
                        portfolio_id="port-1",
                        position=op1_wrong_qty,
                        parent_strategy_id="ps-1",
                        opened_at=_TS_EARLIER,
                    ),
                ),
                opened_at=_TS_EARLIER,
            )

        # Duplicate Strategy.strategy_id across two PortfolioStrategies
        p_s1 = PortfolioStrategy(
            portfolio_strategy_id="ps-a",
            portfolio_id="port-1",
            strategy=strat,
            member_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp-a1",
                    portfolio_id="port-1",
                    position=op0,
                    parent_strategy_id="ps-a",
                    opened_at=_TS_EARLIER,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp-a2",
                    portfolio_id="port-1",
                    position=_opt_pos("op-a2", c_105, PositionDirection.SHORT, "1", "3.00"),
                    parent_strategy_id="ps-a",
                    opened_at=_TS_EARLIER,
                ),
            ),
            opened_at=_TS_EARLIER,
        )
        p_s2 = PortfolioStrategy(
            portfolio_strategy_id="ps-b",
            portfolio_id="port-1",
            strategy=strat,
            member_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp-b1",
                    portfolio_id="port-1",
                    position=_opt_pos("op-b1", c_100, PositionDirection.LONG, "1", "6.00"),
                    parent_strategy_id="ps-b",
                    opened_at=_TS_EARLIER,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp-b2",
                    portfolio_id="port-1",
                    position=_opt_pos("op-b2", c_105, PositionDirection.SHORT, "1", "3.00"),
                    parent_strategy_id="ps-b",
                    opened_at=_TS_EARLIER,
                ),
            ),
            opened_at=_TS_EARLIER,
        )
        with pytest.raises(ValidationError, match=r"Strategy\.strategy_id"):
            Portfolio(
                portfolio_id="port-1",
                name="Dup Strat",
                base_currency="USD",
                as_of=_TS,
                assets=(spy,),
                strategies=(p_s1, p_s2),
            )

    def test_lifecycle_rules_and_inactive_exclusion(self) -> None:
        spy = _asset()
        c_100 = _contract()
        op_open = _opt_pos("op-open", c_100)
        op_closed = _opt_pos("op-closed", c_100)

        # Active position cannot have closed_at; inactive requires closed_at >= opened_at
        with pytest.raises(ValidationError, match="cannot specify closed_at"):
            PortfolioPosition(
                portfolio_position_id="pp-1",
                portfolio_id="port-1",
                position=op_open,
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=_TS_EARLIER,
                closed_at=_TS,
            )
        with pytest.raises(ValidationError, match="requires an explicit closed_at"):
            PortfolioPosition(
                portfolio_position_id="pp-2",
                portfolio_id="port-1",
                position=op_closed,
                lifecycle_status=PortfolioPositionStatus.EXPIRED,
                opened_at=_TS_EARLIER,
            )
        with pytest.raises(ValidationError, match="cannot precede opened_at"):
            PortfolioPosition(
                portfolio_position_id="pp-3",
                portfolio_id="port-1",
                position=op_closed,
                lifecycle_status=PortfolioPositionStatus.CLOSED,
                opened_at=_TS,
                closed_at=_TS_EARLIER,
            )
        with pytest.raises(ValidationError, match="cannot predate"):
            PortfolioPosition(
                portfolio_position_id="pp-4",
                portfolio_id="port-1",
                position=_opt_pos("op-fut", c_100, created_at=_TS),
                opened_at=_TS_EARLIER,
            )

        p_open = PortfolioPosition(
            portfolio_position_id="pp-open",
            portfolio_id="port-1",
            position=op_open,
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_TS_EARLIER,
        )
        p_expired = PortfolioPosition(
            portfolio_position_id="pp-exp",
            portfolio_id="port-1",
            position=op_closed,
            lifecycle_status=PortfolioPositionStatus.EXPIRED,
            opened_at=_TS_EARLIER,
            closed_at=_TS,
        )
        portfolio = Portfolio(
            portfolio_id="port-1",
            name="Lifecycle Mixed Book",
            base_currency="USD",
            as_of=_TS,
            assets=(spy,),
            standalone_positions=(p_open, p_expired),
        )
        assert portfolio.active_standalone_positions == (p_open,)
        assert portfolio.active_position_count == 1
        assert portfolio.inactive_position_count == 1

        # OPEN PortfolioStrategy cannot wrap an EXPIRED member leg
        strat_single = Strategy(
            strategy_id="s-1",
            name="Single",
            created_at=_TS_EARLIER,
            legs=(
                StrategyLeg(
                    contract=c_100,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("5.00"),
                    transaction_cost=Decimal("1.50"),
                ),
            ),
        )
        with pytest.raises(ValidationError, match="non-OPEN member_positions"):
            PortfolioStrategy(
                portfolio_strategy_id="ps-1",
                portfolio_id="port-1",
                strategy=strat_single,
                member_positions=(
                    PortfolioPosition(
                        portfolio_position_id="pp-exp-leg",
                        portfolio_id="port-1",
                        position=op_closed,
                        parent_strategy_id="ps-1",
                        lifecycle_status=PortfolioPositionStatus.EXPIRED,
                        opened_at=_TS_EARLIER,
                        closed_at=_TS,
                    ),
                ),
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=_TS_EARLIER,
            )

        # Future opened_at relative to portfolio.as_of rejected
        future_pos = PortfolioPosition(
            portfolio_position_id="pp-fut",
            portfolio_id="port-1",
            position=_opt_pos("op-f", c_100),
            opened_at=_TS_LATER,
        )
        with pytest.raises(ValidationError, match="cannot be after portfolio as_of"):
            Portfolio(
                portfolio_id="port-1",
                name="Future Opened",
                base_currency="USD",
                as_of=_TS,
                assets=(spy,),
                standalone_positions=(future_pos,),
            )


class TestCurrencyFxCashAndNumericValidation:
    """Verify asset-currency rules, FX pair invariants, cash isolation & strict Decimal."""

    def test_asset_registration_currency_mismatch_and_cash_isolation(self) -> None:
        spy_usd = _asset("asset-spy", "SPY", "USD")
        c_eur = _contract("c-spy-eur", "asset-spy", "100", "EUR")
        p_eur = PortfolioPosition(
            portfolio_position_id="pp-eur",
            portfolio_id="port-1",
            position=_opt_pos("op-eur", c_eur),
            opened_at=_TS_EARLIER,
        )

        # Missing underlying asset registration
        with pytest.raises(ValidationError, match="unregistered underlying_asset_id"):
            Portfolio(
                portfolio_id="port-1",
                name="Unregistered Asset",
                base_currency="USD",
                as_of=_TS,
                assets=(),
                standalone_positions=(p_eur,),
            )

        # Duplicate asset_id
        with pytest.raises(ValidationError, match="Duplicate UnderlyingAsset"):
            Portfolio(
                portfolio_id="port-1",
                name="Dup Asset",
                base_currency="USD",
                as_of=_TS,
                assets=(spy_usd, spy_usd),
                cash_balances=(
                    PortfolioCashBalance(currency="USD", amount=Decimal("100"), as_of=_TS),
                ),
            )

        # Contract currency != registered asset currency (no quanto contracts)
        with pytest.raises(ValidationError, match="does not match registered asset"):
            Portfolio(
                portfolio_id="port-1",
                name="Currency Mismatch",
                base_currency="USD",
                as_of=_TS,
                assets=(spy_usd,),
                standalone_positions=(p_eur,),
            )

        # Duplicate cash (currency, account_bucket) rejected
        c1 = PortfolioCashBalance(
            currency="USD", amount=Decimal("100"), as_of=_TS, account_bucket="CASH"
        )
        c2 = PortfolioCashBalance(
            currency="USD", amount=Decimal("200"), as_of=_TS, account_bucket="CASH"
        )
        with pytest.raises(ValidationError, match="Duplicate cash_balances"):
            Portfolio(
                portfolio_id="port-1",
                name="Dup Cash",
                base_currency="USD",
                as_of=_TS,
                assets=(),
                cash_balances=(c1, c2),
            )

        # Cash account_bucket colliding with portfolio_position_id rejected (double-count guard)
        p_valid = PortfolioPosition(
            portfolio_position_id="pp-valid",
            portfolio_id="port-1",
            position=_opt_pos("op-valid", _contract()),
            opened_at=_TS_EARLIER,
        )
        c_colliding = PortfolioCashBalance(
            currency="USD",
            amount=Decimal("500"),
            as_of=_TS,
            account_bucket="pp-valid",
        )
        with pytest.raises(ValidationError, match="cash double-count guard"):
            Portfolio(
                portfolio_id="port-1",
                name="Cash Collision",
                base_currency="USD",
                as_of=_TS,
                assets=(spy_usd,),
                standalone_positions=(p_valid,),
                cash_balances=(c_colliding,),
            )

        # Future cash balance rejected
        c_future = PortfolioCashBalance(currency="USD", amount=Decimal("100"), as_of=_TS_LATER)
        with pytest.raises(ValidationError, match="cannot be after portfolio as_of"):
            Portfolio(
                portfolio_id="port-1",
                name="Future Cash",
                base_currency="USD",
                as_of=_TS,
                assets=(),
                cash_balances=(c_future,),
            )

    @pytest.mark.parametrize(
        "bad_rate",
        [
            0,
            -1,
            Decimal("0"),
            Decimal("-1.05"),
            1.08,
            True,
            False,
            Decimal("NaN"),
            Decimal("Infinity"),
            "nan",
            "inf",
        ],
    )
    def test_fx_rate_invalid_values_rejected(self, bad_rate: object) -> None:
        with pytest.raises(ValidationError):
            FxRateQuote(
                base_currency="EUR",
                quote_currency="USD",
                rate=bad_rate,  # type: ignore[arg-type]
                as_of=_TS,
                source="ECB",
            )

    def test_fx_self_pair_identity_and_non_rounding_decimal_preservation(self) -> None:
        with pytest.raises(ValidationError, match="rate == 1"):
            FxRateQuote(
                base_currency="USD",
                quote_currency="USD",
                rate=Decimal("1.0001"),
                as_of=_TS,
                source="MOCK",
            )

        exact_rate = Decimal("1.08374928173645987654321")
        fx = FxRateQuote(
            base_currency="EUR",
            quote_currency="USD",
            rate=exact_rate,
            as_of=_TS,
            source="ECB",
        )
        assert fx.pair_code == "EUR/USD"
        assert fx.rate == exact_rate

        # Non-zero preserves scale; negative zero normalizes cleanly
        cb = PortfolioCashBalance(currency="USD", amount=Decimal("-0.00"), as_of=_TS)
        assert cb.amount == Decimal("0")
        assert not cb.amount.is_signed()

        # Float and NaN rejected in cash amount
        for bad_amt in (10.5, True, Decimal("NaN"), Decimal("-Infinity")):
            with pytest.raises(ValidationError):
                PortfolioCashBalance(currency="USD", amount=bad_amt, as_of=_TS)  # type: ignore[arg-type]


class TestValuationRiskScenarioReportInvariants:
    """Verify invariants on Exposure, Valuation, RiskSummary, Scenario & Report."""

    def _build_valuation(self) -> PortfolioValuation:
        fx_inr = FxRateQuote(
            base_currency="INR",
            quote_currency="USD",
            rate=Decimal("0.012"),
            as_of=_TS,
            source="RBI",
        )
        ae_spy = PortfolioAssetExposure(
            asset_id="asset-spy",
            symbol="SPY",
            local_currency="USD",
            fx_rate_to_base=Decimal("1"),
            spot_price=Decimal("100"),
            active_strategy_count=1,
            active_position_count=2,
            net_contract_quantity_signed=Decimal("0"),
            gross_contract_quantity=Decimal("2"),
            market_value_local=Decimal("300.00"),
            market_value_base=Decimal("300.00"),
            net_initial_cash_flow_local=Decimal("-303.00"),
            unrealized_pnl_base=Decimal("-3.00"),
            net_delta_local=Decimal("15"),
            net_gamma_local=Decimal("2.5"),
            net_theta_local=Decimal("-12"),
            net_vega_local=Decimal("8"),
            net_rho_local=Decimal("4"),
            dollar_delta_base=Decimal("1500"),
            vega_base=Decimal("8"),
            theta_base=Decimal("-12"),
            rho_base=Decimal("4"),
            gross_notional_concentration_share=Decimal("0.75"),
            standalone_var_base=Decimal("50"),
            standalone_es_base=Decimal("70"),
        )
        ae_nifty = PortfolioAssetExposure(
            asset_id="asset-nifty",
            symbol="NIFTY",
            local_currency="INR",
            fx_rate_to_base=Decimal("0.012"),
            spot_price=Decimal("24000"),
            active_strategy_count=0,
            active_position_count=1,
            net_contract_quantity_signed=Decimal("3"),
            gross_contract_quantity=Decimal("3"),
            market_value_local=Decimal("50000"),
            market_value_base=Decimal("600.00"),
            net_initial_cash_flow_local=Decimal("-45000"),
            unrealized_pnl_base=Decimal("60.00"),
            net_delta_local=Decimal("-100"),
            net_gamma_local=Decimal("1.5"),
            net_theta_local=Decimal("-1000"),
            net_vega_local=Decimal("500"),
            net_rho_local=Decimal("-250"),
            dollar_delta_base=Decimal("-28800"),
            vega_base=Decimal("6"),
            theta_base=Decimal("-12"),
            rho_base=Decimal("-3"),
            gross_notional_concentration_share=Decimal("0.25"),
            standalone_var_base=Decimal("120"),
            standalone_es_base=Decimal("160"),
        )
        ce_usd = PortfolioCurrencyExposure(
            currency="USD",
            fx_rate_to_base=Decimal("1"),
            option_market_value_local=Decimal("300"),
            cash_balance_local=Decimal("1000"),
            total_exposure_local=Decimal("1300"),
            option_market_value_base=Decimal("300"),
            cash_balance_base=Decimal("1000"),
            total_exposure_base=Decimal("1300"),
            fx_delta_base_per_unit_fx=Decimal("0"),
            fx_one_percent_sensitivity_base=Decimal("0"),
            vega_base=Decimal("8"),
            theta_base=Decimal("-12"),
            rho_base=Decimal("4"),
        )
        ce_inr = PortfolioCurrencyExposure(
            currency="INR",
            fx_rate_to_base=Decimal("0.012"),
            option_market_value_local=Decimal("50000"),
            cash_balance_local=Decimal("-5000"),
            total_exposure_local=Decimal("45000"),
            option_market_value_base=Decimal("600"),
            cash_balance_base=Decimal("-60"),
            total_exposure_base=Decimal("540"),
            fx_delta_base_per_unit_fx=Decimal("45000"),
            fx_one_percent_sensitivity_base=Decimal("5.40"),
            vega_base=Decimal("6"),
            theta_base=Decimal("-12"),
            rho_base=Decimal("-3"),
        )
        return PortfolioValuation(
            portfolio_id="port-main",
            base_currency="USD",
            valuation_timestamp=_TS,
            active_position_count=3,
            inactive_position_count=0,
            option_market_value_base=Decimal("900.00"),
            cash_balance_base=Decimal("940.00"),
            total_equity_base=Decimal("1840.00"),
            total_net_initial_cash_flow_base=Decimal("-843.00"),
            total_unrealized_pnl_base=Decimal("57.00"),
            asset_exposures=(ae_spy, ae_nifty),
            currency_exposures=(ce_usd, ce_inr),
            total_dollar_delta_base=Decimal("-27300"),
            total_vega_base=Decimal("14"),
            total_theta_base=Decimal("-24"),
            total_rho_base=Decimal("1"),
            fx_quotes_used=(fx_inr,),
            assumptions=_assumptions(),
        )

    def test_valuation_reversed_fx_missing_fx_and_sum_mismatch_rejected(self) -> None:
        val = self._build_valuation()
        assert val.total_equity_base == Decimal("1840.00")

        # Missing FX quote for INR
        with pytest.raises(ValidationError, match="INR/USD"):
            PortfolioValuation(
                **{
                    **val.model_dump(),
                    "fx_quotes_used": (),
                }
            )

        # Reversed FX pair (USD/INR instead of INR/USD) rejected
        reversed_fx = FxRateQuote(
            base_currency="USD",
            quote_currency="INR",
            rate=Decimal("83.33"),
            as_of=_TS,
            source="RBI",
        )
        with pytest.raises(ValidationError, match="USD/INR"):
            PortfolioValuation(
                **{
                    **val.model_dump(),
                    "fx_quotes_used": (reversed_fx,),
                }
            )

        # Base currency claiming non-zero FX sensitivity rejected
        bad_ce_usd = PortfolioCurrencyExposure(
            **{
                **val.currency_exposures[0].model_dump(),
                "fx_delta_base_per_unit_fx": Decimal("1300"),
                "fx_one_percent_sensitivity_base": Decimal("13"),
            }
        )
        with pytest.raises(ValidationError, match="non-zero FX sensitivity"):
            PortfolioValuation(
                **{
                    **val.model_dump(),
                    "currency_exposures": (bad_ce_usd, val.currency_exposures[1]),
                }
            )

        # Broken equity sum rejected
        with pytest.raises(ValidationError, match="total_equity_base"):
            PortfolioValuation(
                **{
                    **val.model_dump(),
                    "total_equity_base": Decimal("9999"),
                }
            )

    def test_risk_summary_negative_hedge_contribution_and_report_validation(self) -> None:
        val = self._build_valuation()

        # Legitimate negative contribution from tail-hedge asset ("asset-nifty" put lowers ES!)
        c_spy = PortfolioRiskContribution(
            component_kind=PortfolioComponentKind.ASSET,
            component_id="asset-spy",
            currency="USD",
            standalone_var=Decimal("50"),
            standalone_es=Decimal("70"),
            component_var=Decimal("85"),
            component_es=Decimal("120"),
            incremental_var=Decimal("60"),
            incremental_es=Decimal("90"),
            diversification_benefit_es=Decimal("-50"),
        )
        c_hedge = PortfolioRiskContribution(
            component_kind=PortfolioComponentKind.ASSET,
            component_id="asset-nifty",
            currency="USD",
            standalone_var=Decimal("120"),
            standalone_es=Decimal("160"),
            component_var=Decimal("-15"),
            component_es=Decimal("-25"),
            incremental_var=Decimal("-40"),
            incremental_es=Decimal("-55"),
            diversification_benefit_es=Decimal("185"),
        )
        summary = PortfolioRiskSummary(
            portfolio_id="port-main",
            base_currency="USD",
            methodology=RiskMethodology.HISTORICAL_SIMULATION,
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
            portfolio_var_loss=Decimal("70"),
            portfolio_es_loss=Decimal("95"),
            undiversified_asset_var_sum=Decimal("170"),
            undiversified_asset_es_sum=Decimal("230"),
            diversification_benefit_var=Decimal("100"),
            diversification_benefit_es=Decimal("135"),
            diversification_ratio=Decimal("0.4117647058823529411764705882"),
            es_allocation_residual=Decimal("0"),
            hhi_risk_concentration=Decimal("0.65"),
            contributions=(c_spy, c_hedge),
            metadata=_risk_metadata(),
        )
        assert summary.contributions[1].component_es == Decimal("-25")

        # Incoherent ES < VaR rejected
        with pytest.raises(ValidationError, match="cannot be strictly below"):
            PortfolioRiskSummary(**{**summary.model_dump(), "portfolio_es_loss": Decimal("60")})

        # Scenario exact local + FX + cross decomposition & non-probabilistic guard
        stress = PortfolioScenarioResult(
            scenario_id="stress-crash-fx",
            portfolio_id="port-main",
            base_currency="USD",
            scenario_kind=PortfolioScenarioKind.HYPOTHETICAL_STRESS,
            has_statistical_probability=False,
            baseline_total_equity_base=Decimal("1840.00"),
            shocked_total_equity_base=Decimal("1400.00"),
            portfolio_mtm_pnl_base=Decimal("-440.00"),
            local_mtm_pnl_in_base=Decimal("-380.00"),
            fx_translation_pnl_base=Decimal("-50.00"),
            fx_mtm_cross_pnl_base=Decimal("-10.00"),
            liquidity_slippage_penalty_base=Decimal("25.00"),
            total_stressed_pnl_base=Decimal("-465.00"),
            assumptions=_assumptions("PORTFOLIO_STRESS"),
        )
        with pytest.raises(ValidationError, match="cannot claim statistical probability"):
            PortfolioScenarioResult(**{**stress.model_dump(), "has_statistical_probability": True})
        with pytest.raises(ValidationError, match="local\\+FX\\+cross"):
            PortfolioScenarioResult(
                **{**stress.model_dump(), "fx_mtm_cross_pnl_base": Decimal("0")}
            )

        report = PortfolioRiskReport(
            report_id="rep-1",
            portfolio_id="port-main",
            base_currency="USD",
            valuation=val,
            risk_summaries=(summary,),
            stress_results=(stress,),
            input_snapshot_hash="sha256:abc123",
            config_hash="sha256:cfg123",
            generated_at=_TS,
            code_version="0.1.0",
            limitations=("Single-horizon European BSM scope; no live execution.",),
        )
        # Round-trip JSON serialization
        json_text = report.model_dump_json()
        rebuilt = PortfolioRiskReport.model_validate_json(json_text)
        assert rebuilt == report


class TestImmutabilityResourceCapsAndAdversarial:
    """Verify nested immutability, resource limits, malformed inputs & JSON round-trips."""

    def test_deep_immutability_and_portfolio_roundtrip(self) -> None:
        caller_meta = {"desk": "alpha"}
        pos = PortfolioPosition(
            portfolio_position_id="pp-1",
            portfolio_id="port-imm",
            position=_opt_pos("op-1", _contract()),
            opened_at=_TS_EARLIER,
            metadata=caller_meta,
        )
        caller_meta["desk"] = "MUTATED_BY_CALLER"
        assert pos.metadata["desk"] == "alpha"
        with pytest.raises(TypeError):
            pos.metadata["desk"] = "illegal"  # type: ignore[index]
        with pytest.raises(ValidationError):
            pos.portfolio_id = "mutated"  # type: ignore[misc]

        portfolio, _, _ = _build_valid_portfolio()
        rebuilt = Portfolio.model_validate_json(portfolio.model_dump_json())
        assert rebuilt == portfolio

    def test_resource_limits_boundary_and_overflow(self) -> None:
        # Exact MAX_PORTFOLIO_ASSETS (50) and MAX_PORTFOLIO_CURRENCIES (20) allowed
        assets_50 = tuple(
            _asset(f"asset-{i}", f"SYM{i}", "USD") for i in range(MAX_PORTFOLIO_ASSETS)
        )
        cash_20 = (
            PortfolioCashBalance(currency="USD", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="EUR", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="GBP", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="INR", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="JPY", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="CHF", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="CAD", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="AUD", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="NZD", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="SGD", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="HKD", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="CNY", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="KRW", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="BRL", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="MXN", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="ZAR", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="SEK", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="NOK", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="DKK", amount=Decimal("10"), as_of=_TS),
            PortfolioCashBalance(currency="PLN", amount=Decimal("10"), as_of=_TS),
        )
        assert len(cash_20) == MAX_PORTFOLIO_CURRENCIES
        ok = Portfolio(
            portfolio_id="port-bound",
            name="Boundary Book",
            base_currency="USD",
            as_of=_TS,
            assets=assets_50,
            cash_balances=cash_20,
        )
        assert len(ok.assets) == MAX_PORTFOLIO_ASSETS

        # 51 assets rejected
        with pytest.raises(PortfolioResourceLimitError, match="Portfolio assets"):
            Portfolio(
                portfolio_id="port-51",
                name="Too Many Assets",
                base_currency="USD",
                as_of=_TS,
                assets=(*assets_50, _asset("asset-50", "SYM50", "USD")),
                cash_balances=(cash_20[0],),
            )

        # 21 currencies rejected
        with pytest.raises(PortfolioResourceLimitError, match="distinct currencies"):
            Portfolio(
                portfolio_id="port-21-ccy",
                name="Too Many Currencies",
                base_currency="USD",
                as_of=_TS,
                assets=(),
                cash_balances=(
                    *cash_20,
                    PortfolioCashBalance(currency="TRY", amount=Decimal("10"), as_of=_TS),
                ),
            )

        # > MAX_PORTFOLIO_POSITIONS (1001) rejected
        c_100 = _contract()
        positions_1001 = tuple(
            PortfolioPosition(
                portfolio_position_id=f"pp-{i}",
                portfolio_id="port-1001",
                position=_opt_pos(f"op-{i}", c_100),
                opened_at=_TS_EARLIER,
            )
            for i in range(MAX_PORTFOLIO_POSITIONS + 1)
        )
        with pytest.raises(PortfolioResourceLimitError, match="Total portfolio positions"):
            Portfolio(
                portfolio_id="port-1001",
                name="Too Many Positions",
                base_currency="USD",
                as_of=_TS,
                assets=(_asset(),),
                standalone_positions=positions_1001,
            )

        # > MAX_PORTFOLIO_STRATEGIES (251) rejected
        strat = Strategy(
            strategy_id="s-0",
            name="S",
            created_at=_TS_EARLIER,
            legs=(
                StrategyLeg(
                    contract=c_100,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5.00"),
                    transaction_cost=Decimal("1.50"),
                ),
            ),
        )
        ps_dummy = PortfolioStrategy(
            portfolio_strategy_id="ps-0",
            portfolio_id="port-251",
            strategy=strat,
            member_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp-s0",
                    portfolio_id="port-251",
                    position=_opt_pos("op-s0", c_100, quantity="1"),
                    parent_strategy_id="ps-0",
                    opened_at=_TS_EARLIER,
                ),
            ),
            opened_at=_TS_EARLIER,
        )
        with pytest.raises(PortfolioResourceLimitError, match="Portfolio strategies"):
            Portfolio(
                portfolio_id="port-251",
                name="Too Many Strategies",
                base_currency="USD",
                as_of=_TS,
                assets=(_asset(),),
                strategies=tuple([ps_dummy] * (MAX_PORTFOLIO_STRATEGIES + 1)),
            )

        # > MAX_PORTFOLIO_SIGNIFICAND_DIGITS rejected
        too_many_digits = Decimal("1." + ("1" * MAX_PORTFOLIO_SIGNIFICAND_DIGITS))
        with pytest.raises(PortfolioResourceLimitError, match="significand length"):
            PortfolioCashBalance(currency="USD", amount=too_many_digits, as_of=_TS)

        # > MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS rejected
        with pytest.raises(PortfolioResourceLimitError, match="contributions"):
            c_item = PortfolioRiskContribution(
                component_kind=PortfolioComponentKind.ASSET,
                component_id="x",
                currency="USD",
                standalone_var=Decimal("1"),
            )
            PortfolioRiskSummary(
                portfolio_id="p",
                base_currency="USD",
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                confidence_level=Decimal("0.95"),
                horizon=RiskHorizon(value=Decimal("1")),
                portfolio_var_loss=Decimal("10"),
                portfolio_es_loss=Decimal("12"),
                contributions=tuple([c_item] * (MAX_PORTFOLIO_RISK_CONTRIBUTION_ITEMS + 1)),
                metadata=_risk_metadata(),
            )

    def test_adversarial_malformed_inputs_and_phase_8_compatibility(self) -> None:
        # Naive timestamp, dict passed as sequence, bool as int, extra fields
        with pytest.raises(ValidationError, match="timezone-aware"):
            PortfolioCashBalance(
                currency="USD",
                amount=Decimal("100"),
                as_of=datetime.fromisoformat("2026-06-18T12:00:00"),
            )
        with pytest.raises(ValidationError, match="ordered sequence"):
            Portfolio(
                portfolio_id="p",
                name="Bad Seq",
                base_currency="USD",
                as_of=_TS,
                assets={"asset-spy": _asset()},  # type: ignore[arg-type]
                cash_balances=(
                    PortfolioCashBalance(currency="USD", amount=Decimal("1"), as_of=_TS),
                ),
            )
        with pytest.raises(ValidationError):
            PortfolioCashBalance(
                currency="USD",
                amount=Decimal("100"),
                as_of=_TS,
                unexpected_extra="nope",  # type: ignore[call-arg]
            )
        with pytest.raises(ValidationError, match="bool"):
            PortfolioCashBalance(
                currency="USD",
                amount=Decimal("100"),
                as_of=_TS,
                is_margin_collateral="yes",  # type: ignore[arg-type]
            )

        # Verify Phase 1-3 OptionPosition & Strategy remain unchanged in behavior
        p_raw = _opt_pos("op-compat", _contract())
        assert p_raw.net_initial_cash_flow == Decimal("-1001.50")

    def test_audit_1_currency_fx_stale_metadata_and_report_negative_paths(self) -> None:
        # Non-base CurrencyExposure validates fx_delta and 1% sensitivity directly
        with pytest.raises(ValidationError, match="fx_delta_base_per_unit_fx"):
            PortfolioCurrencyExposure(
                currency="EUR",
                fx_rate_to_base=Decimal("1.10"),
                option_market_value_local=Decimal("1000"),
                cash_balance_local=Decimal("0"),
                total_exposure_local=Decimal("1000"),
                option_market_value_base=Decimal("1100"),
                cash_balance_base=Decimal("0"),
                total_exposure_base=Decimal("1100"),
                fx_delta_base_per_unit_fx=Decimal("999"),
                fx_one_percent_sensitivity_base=Decimal("11"),
                vega_base=Decimal("0"),
                theta_base=Decimal("0"),
                rho_base=Decimal("0"),
            )

        # AssetExposure checks concentration > 1, gross < |net|, and standalone ES < VaR
        with pytest.raises(ValidationError, match="cannot exceed 1"):
            PortfolioAssetExposure(
                asset_id="asset-spy",
                symbol="SPY",
                local_currency="USD",
                fx_rate_to_base=Decimal("1"),
                spot_price=Decimal("100"),
                active_strategy_count=0,
                active_position_count=1,
                net_contract_quantity_signed=Decimal("1"),
                gross_contract_quantity=Decimal("1"),
                market_value_local=Decimal("100"),
                market_value_base=Decimal("100"),
                net_initial_cash_flow_local=Decimal("-100"),
                unrealized_pnl_base=Decimal("0"),
                net_delta_local=Decimal("1"),
                net_gamma_local=Decimal("0"),
                net_theta_local=Decimal("0"),
                net_vega_local=Decimal("0"),
                net_rho_local=Decimal("0"),
                dollar_delta_base=Decimal("100"),
                vega_base=Decimal("0"),
                theta_base=Decimal("0"),
                rho_base=Decimal("0"),
                gross_notional_concentration_share=Decimal("1.05"),
            )

        # STALE FX quote rejected unless STALE_INPUT_ALLOWED flag is recorded on valuation
        val_helper = TestValuationRiskScenarioReportInvariants()
        val = val_helper._build_valuation()
        stale_fx = FxRateQuote(
            base_currency="INR",
            quote_currency="USD",
            rate=Decimal("0.012"),
            as_of=_TS,
            quality_status=DataQualityStatus.STALE,
            source="RBI",
        )
        with pytest.raises(ValidationError, match="STALE_INPUT_ALLOWED"):
            PortfolioValuation(**{**val.model_dump(), "fx_quotes_used": (stale_fx,)})
        val_stale_ok = PortfolioValuation(
            **{
                **val.model_dump(),
                "fx_quotes_used": (stale_fx,),
                "estimation_flags": (RiskEstimationFlag.STALE_INPUT_ALLOWED,),
            }
        )
        assert RiskEstimationFlag.STALE_INPUT_ALLOWED in val_stale_ok.estimation_flags

        # SUSPECT FX quote rejected unconditionally
        suspect_fx = FxRateQuote(
            base_currency="INR",
            quote_currency="USD",
            rate=Decimal("0.012"),
            as_of=_TS,
            quality_status=DataQualityStatus.SUSPECT,
            source="RBI",
        )
        with pytest.raises(ValidationError, match="SUSPECT"):
            PortfolioValuation(
                **{
                    **val.model_dump(),
                    "fx_quotes_used": (suspect_fx,),
                    "estimation_flags": (RiskEstimationFlag.STALE_INPUT_ALLOWED,),
                }
            )

        # RiskSummary validates metadata confidence_level & diversification_ratio consistency
        base_meta = _risk_metadata()
        bad_conf_meta = RiskResultMetadata(
            result_id="res-port-1",
            currency="USD",
            status=CalculationStatus.SUCCESS,
            calculation=RiskCalculationMetadata(
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                risk_measure=RiskMeasure.EXPECTED_SHORTFALL,
                confidence_level=Decimal("0.99"),
                horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                quantile_method=core.EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                sample_size=250,
                calculated_at=_TS,
                assumptions=_assumptions("PORTFOLIO_HIST_VAR"),
            ),
        )
        with pytest.raises(ValidationError, match="confidence_level"):
            PortfolioRiskSummary(
                portfolio_id="port-main",
                base_currency="USD",
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                confidence_level=Decimal("0.95"),
                horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                portfolio_var_loss=Decimal("70"),
                portfolio_es_loss=Decimal("95"),
                metadata=bad_conf_meta,
            )
        assert base_meta.status == CalculationStatus.SUCCESS

        # Position ID colliding with existing strategy ID is rejected order-independently
        spy = _asset()
        c100 = _contract()
        strat_col = Strategy(
            strategy_id="shared-id",
            name="Col Strat",
            created_at=_TS_EARLIER,
            legs=(
                StrategyLeg(
                    contract=c100,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5.00"),
                    transaction_cost=Decimal("1.50"),
                ),
            ),
        )
        with pytest.raises(ValidationError, match="collides with an existing strategy"):
            Portfolio(
                portfolio_id="port-col",
                name="ID Collision",
                base_currency="USD",
                as_of=_TS,
                assets=(spy,),
                strategies=(
                    PortfolioStrategy(
                        portfolio_strategy_id="ps-col",
                        portfolio_id="port-col",
                        strategy=strat_col,
                        member_positions=(
                            PortfolioPosition(
                                portfolio_position_id="shared-id",
                                portfolio_id="port-col",
                                position=_opt_pos("op-col", c100, quantity="1"),
                                parent_strategy_id="ps-col",
                                opened_at=_TS_EARLIER,
                            ),
                        ),
                        opened_at=_TS_EARLIER,
                    ),
                ),
            )

        # RiskReport requires non-empty limitations and >= 1 summary/stress result
        with pytest.raises(ValidationError, match="at least one explicit model limitation"):
            PortfolioRiskReport(
                report_id="rep-bad",
                portfolio_id="port-main",
                base_currency="USD",
                valuation=val,
                risk_summaries=(),
                stress_results=(
                    PortfolioScenarioResult(
                        scenario_id="s1",
                        portfolio_id="port-main",
                        base_currency="USD",
                        scenario_kind=PortfolioScenarioKind.HYPOTHETICAL_STRESS,
                        baseline_total_equity_base=Decimal("1840"),
                        shocked_total_equity_base=Decimal("1840"),
                        portfolio_mtm_pnl_base=Decimal("0"),
                        local_mtm_pnl_in_base=Decimal("0"),
                        fx_translation_pnl_base=Decimal("0"),
                        fx_mtm_cross_pnl_base=Decimal("0"),
                        total_stressed_pnl_base=Decimal("0"),
                        assumptions=_assumptions(),
                    ),
                ),
                input_snapshot_hash="h1",
                config_hash="h2",
                generated_at=_TS,
                code_version="0.1.0",
                limitations=(),
            )

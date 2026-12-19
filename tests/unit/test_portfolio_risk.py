"""Comprehensive tests for Phase 9.5 Portfolio VaR, Expected Shortfall & Risk Attribution."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_DOWN, Decimal, FloatOperation, Inexact, getcontext, localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

from core import (
    MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS,
    MAX_PORTFOLIO_HISTORICAL_REVAL_OPS,
    MAX_PORTFOLIO_MC_OP_BUDGET,
    MAX_PORTFOLIO_MC_PATHS,
    MAX_PORTFOLIO_MC_REVAL_OPS,
    AlignedFactorReturns,
    AlignmentPolicy,
    AssetCategory,
    CalculationAssumptions,
    CovarianceDiagnostics,
    CovarianceMatrixSpec,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    ExerciseStyle,
    FxRateQuote,
    HistoricalReturnSeriesInput,
    HistoricalVarConfig,
    HorizonDayCount,
    LegMarketContext,
    MissingRiskMarketDataError,
    MonteCarloConfig,
    MultiPeriodReturnMode,
    OptionContract,
    OptionPosition,
    OptionType,
    ParametricVarConfig,
    Portfolio,
    PortfolioAssetMarketInput,
    PortfolioAttributionConfig,
    PortfolioCashBalance,
    PortfolioComponentKind,
    PortfolioFactorDriftOverride,
    PortfolioHistoricalVarConfig,
    PortfolioMarketSnapshot,
    PortfolioMonteCarloConfig,
    PortfolioParametricVarConfig,
    PortfolioPosition,
    PortfolioPositionStatus,
    PortfolioRiskRunResult,
    PortfolioStrategy,
    PositionDirection,
    ProbabilityMeasure,
    RiskCalculationError,
    RiskConsistencyError,
    RiskEstimationFlag,
    RiskFactorKey,
    RiskFactorObservation,
    RiskFactorObservationSeries,
    RiskFactorType,
    RiskHorizon,
    RiskResourceLimitError,
    Strategy,
    StrategyLeg,
    UnderlyingAsset,
    UnsupportedRiskMethodologyError,
    align_risk_factor_observations,
    attribute_portfolio_scenario_losses,
    calculate_historical_var_es,
    calculate_monte_carlo_var_es,
    calculate_parametric_delta_normal_var_es,
    calculate_portfolio_historical_var_es,
    calculate_portfolio_monte_carlo_var_es,
    calculate_portfolio_parametric_delta_normal_var_es,
)

_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
_T_OPEN = datetime(2026, 1, 10, 10, 0, tzinfo=UTC)
_EXP_NEAR = date(2026, 3, 15)
_EXP_MID = date(2026, 6, 30)
_EXP_FAR = date(2026, 9, 30)


def _asset(asset_id: str, symbol: str, ccy: str) -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id=asset_id,
        symbol=symbol,
        display_name=f"{symbol} Underlying",
        category=AssetCategory.INDEX,
        currency=ccy,
    )


def _contract(
    cid: str,
    asset_id: str,
    strike: str,
    ccy: str,
    opt_type: OptionType = OptionType.CALL,
    mult: str = "10",
    exp: date = _EXP_MID,
) -> OptionContract:
    return OptionContract(
        contract_id=cid,
        underlying_asset_id=asset_id,
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal(mult),
        currency=ccy,
    )


def _opt_pos(
    pid: str,
    contract: OptionContract,
    direction: PositionDirection,
    qty: str,
    prem: str = "10",
) -> OptionPosition:
    return OptionPosition(
        position_id=pid,
        contract=contract,
        direction=direction,
        quantity=Decimal(qty),
        entry_premium=Decimal(prem),
        transaction_cost=Decimal("0"),
        currency=contract.currency,
        created_at=_T_OPEN,
    )


def _annualized_cov_spec(
    *,
    factors: tuple[RiskFactorKey, ...],
    means: tuple[Decimal, ...],
    vols: tuple[Decimal, ...],
    corr_rows: tuple[tuple[Decimal | None, ...], ...],
) -> CovarianceMatrixSpec:
    k = len(factors)
    cov_rows: list[tuple[Decimal, ...]] = []
    for i in range(k):
        row: list[Decimal] = []
        for j in range(k):
            c_ij = corr_rows[i][j]
            if c_ij is None:
                row.append(Decimal("0"))
            else:
                row.append(vols[i] * vols[j] * c_ij)
        cov_rows.append(tuple(row))
    variances = [cov_rows[i][i] for i in range(k)]
    return CovarianceMatrixSpec(
        factors=factors,
        mean_vector=means,
        covariance_matrix=tuple(cov_rows),
        correlation_matrix=corr_rows,
        estimator=None,
        diagnostics=CovarianceDiagnostics(
            factor_count=k,
            observation_count=None,
            rank=None,
            min_variance=min(variances),
            max_variance=max(variances),
            zero_variance_factor_count=sum(1 for v in variances if v == Decimal("0")),
            symmetry_max_abs_diff=Decimal("0"),
        ),
        assumptions=CalculationAssumptions(
            model_name="TEST_ANNUALIZED_COVARIANCE",
            day_count_convention="ACT_365",
            compounding_convention="CONTINUOUS",
            volatility_convention="ANNUALIZED",
        ),
    )


def _aligned_returns_from_series(
    *,
    factor_keys: Sequence[RiskFactorKey],
    level_rows: Sequence[Sequence[Decimal]],
    end_ts: datetime = _T0,
) -> AlignedFactorReturns:
    n_obs = len(level_rows)
    start_ts = end_ts - timedelta(days=n_obs - 1)
    obs_series: list[RiskFactorObservationSeries] = []
    for f_idx, fk in enumerate(factor_keys):
        observations = tuple(
            RiskFactorObservation(
                observed_at=start_ts + timedelta(days=t),
                value=level_rows[t][f_idx],
                quality_status=DataQualityStatus.VALID,
            )
            for t in range(n_obs)
        )
        obs_series.append(
            RiskFactorObservationSeries(
                factor_key=fk,
                observations=observations,
                source="test-series",
            )
        )
    return align_risk_factor_observations(
        obs_series,
        policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
    )


class TestPhase95ModelsAndExports:
    """Validate configuration contracts, resource bounds, and package re-exports."""

    def test_config_validation_guards(self) -> None:
        h = RiskHorizon(value=Decimal("10"), day_count=HorizonDayCount.TRADING_252)

        with pytest.raises(ValidationError, match="at least one"):
            PortfolioAttributionConfig(granularities=())
        with pytest.raises(ValidationError, match="duplicate"):
            PortfolioAttributionConfig(
                granularities=(PortfolioComponentKind.ASSET, PortfolioComponentKind.ASSET)
            )
        with pytest.raises(ValidationError, match="include_component_attribution"):
            PortfolioAttributionConfig(
                include_component_attribution=False,
                include_marginal_risk=True,
            )

        with pytest.raises(ValidationError, match="0 < confidence_level < 1"):
            PortfolioHistoricalVarConfig(confidence_level=Decimal("1"), horizon=h)
        with pytest.raises(UnsupportedRiskMethodologyError, match="RISK_FACTOR"):
            PortfolioHistoricalVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=h,
                attribution=PortfolioAttributionConfig(
                    granularities=(PortfolioComponentKind.RISK_FACTOR,)
                ),
            )

        with pytest.raises(ValidationError, match="omitted"):
            PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=h,
                covariance_is_annualized=True,
                bars_per_year=Decimal("252"),
            )
        with pytest.raises(ValidationError, match="strictly required"):
            PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=h,
                covariance_is_annualized=False,
            )

        with pytest.raises(ValidationError, match=">= 100"):
            PortfolioMonteCarloConfig(
                num_paths=50,
                seed=7,
                confidence_level=Decimal("0.95"),
                horizon=h,
            )
        with pytest.raises(RiskResourceLimitError, match="MAX_PORTFOLIO_MC_PATHS"):
            PortfolioMonteCarloConfig(
                num_paths=MAX_PORTFOLIO_MC_PATHS + 2,
                seed=7,
                confidence_level=Decimal("0.95"),
                horizon=h,
            )
        with pytest.raises(ValidationError, match="even num_paths"):
            PortfolioMonteCarloConfig(
                num_paths=101,
                seed=7,
                confidence_level=Decimal("0.95"),
                horizon=h,
                antithetic=True,
            )
        with pytest.raises(ValidationError, match="PHYSICAL"):
            PortfolioMonteCarloConfig(
                num_paths=100,
                seed=7,
                confidence_level=Decimal("0.95"),
                horizon=h,
                probability_measure=ProbabilityMeasure.RISK_NEUTRAL,
            )
        fk_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        with pytest.raises(ValidationError, match="Duplicate"):
            PortfolioMonteCarloConfig(
                num_paths=100,
                seed=7,
                confidence_level=Decimal("0.95"),
                horizon=h,
                physical_drift_overrides=(
                    PortfolioFactorDriftOverride(factor=fk_a, annualized_drift=Decimal("0.05")),
                    PortfolioFactorDriftOverride(factor=fk_a, annualized_drift=Decimal("0.07")),
                ),
            )

    def test_public_exports_presence(self) -> None:
        assert MAX_PORTFOLIO_MC_PATHS == 10_000
        assert MAX_PORTFOLIO_MC_OP_BUDGET == 2_000_000
        assert MAX_PORTFOLIO_MC_REVAL_OPS == 200_000
        assert MAX_PORTFOLIO_HISTORICAL_REVAL_OPS == 500_000
        assert MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS == 500
        assert PortfolioRiskRunResult.__name__ == "PortfolioRiskRunResult"


class TestPortfolioHistoricalVarEs:
    """Verify Historical Simulation portfolio VaR/ES, parity, multi-currency, and bounds."""

    def test_single_asset_exact_parity_with_phase8_historical(self) -> None:
        asset_spx = _asset("asset-spx", "SPX", "USD")
        c_call = _contract("c-spx-100c", "asset-spx", "100", "USD", OptionType.CALL, mult="10")
        op_call = _opt_pos("op-1", c_call, PositionDirection.LONG, "2", "12")
        p_pos = PortfolioPosition(
            portfolio_position_id="pp-1",
            portfolio_id="port-parity",
            position=op_call,
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="port-parity",
            name="Parity Book",
            base_currency="USD",
            as_of=_T0,
            assets=(asset_spx,),
            standalone_positions=(p_pos,),
        )
        l_ctx = LegMarketContext(
            contract_id="c-spx-100c",
            time_to_expiration=Decimal("0.5"),
            risk_free_rate=Decimal("0.05"),
            volatility=Decimal("0.20"),
            data_quality=DataQualityStatus.VALID,
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="asset-spx", spot_price=Decimal("105")),
            ),
            leg_contexts=(l_ctx,),
        )

        # 25 daily spot closes ending cleanly at _T0
        closes = [
            Decimal("100"),
            Decimal("102"),
            Decimal("99"),
            Decimal("97"),
            Decimal("101"),
            Decimal("104"),
            Decimal("98"),
            Decimal("95"),
            Decimal("96"),
            Decimal("100"),
            Decimal("103"),
            Decimal("99"),
            Decimal("94"),
            Decimal("97"),
            Decimal("102"),
            Decimal("106"),
            Decimal("101"),
            Decimal("93"),
            Decimal("98"),
            Decimal("100"),
            Decimal("97"),
            Decimal("95"),
            Decimal("99"),
            Decimal("103"),
            Decimal("101"),
        ]
        fk_spot = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="asset-spx")
        aligned = _aligned_returns_from_series(
            factor_keys=(fk_spot,),
            level_rows=[[p] for p in closes],
            end_ts=_T0,
        )

        horizon = RiskHorizon(
            value=Decimal("5"),
            day_count=HorizonDayCount.ACT_365,
            calendar_days=Decimal("5"),
            include_theta_carry=True,
        )
        port_res = calculate_portfolio_historical_var_es(
            portfolio,
            market_snapshot=snapshot,
            aligned_returns=aligned,
            config=PortfolioHistoricalVarConfig(
                confidence_level=Decimal("0.90"),
                horizon=horizon,
                min_return_observations=10,
                calculated_at=_T0,
            ),
        )

        # Compare against Phase 8 compute using identical log-returns
        p8_returns = HistoricalReturnSeriesInput(
            log_returns=tuple(row[0] for row in aligned.returns_by_period)
        )
        p8_res = calculate_historical_var_es(
            op_call,
            spot_price=Decimal("105"),
            leg_contexts=l_ctx,
            historical_prices_or_returns=p8_returns,
            config=HistoricalVarConfig(
                confidence_level=Decimal("0.90"),
                horizon=horizon,
                min_return_observations=10,
                calculated_at=_T0,
            ),
        )

        assert port_res.summary.portfolio_var_loss == p8_res.var_loss
        assert port_res.summary.portfolio_es_loss == p8_res.expected_shortfall_loss
        assert port_res.summary.es_allocation_residual == Decimal("0")
        assert (
            RiskEstimationFlag.INSUFFICIENT_TAIL_OBSERVATIONS
            in port_res.summary.metadata.calculation.estimation_flags
        )
        # 24 returns, (1-0.90)*24 = 2.4 < 5 triggers INSUFFICIENT_TAIL_OBSERVATIONS

    def test_multi_asset_multi_currency_with_cash_fx_and_expiry_settlement(self) -> None:
        a_eur = _asset("asset-dax", "DAX", "EUR")
        a_usd = _asset("asset-spx", "SPX", "USD")
        c_eur = _contract("c-dax-call", "asset-dax", "100", "EUR", OptionType.CALL, mult="10")
        c_usd = _contract("c-spx-put", "asset-spx", "200", "USD", OptionType.PUT, mult="10")

        p1 = PortfolioPosition(
            portfolio_position_id="pp-dax",
            portfolio_id="port-mc",
            position=_opt_pos("op-dax", c_eur, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        # Closed inactive holding must be completely excluded from forward MTM VaR
        p_closed = PortfolioPosition(
            portfolio_position_id="pp-closed",
            portfolio_id="port-mc",
            position=_opt_pos("op-closed", c_usd, PositionDirection.LONG, "5"),
            lifecycle_status=PortfolioPositionStatus.EXPIRED,
            opened_at=_T_OPEN,
            closed_at=_T0,
        )
        strat_legs = (
            StrategyLeg(
                contract=c_usd,
                direction=PositionDirection.LONG,
                quantity=Decimal("1"),
                entry_premium=Decimal("5"),
            ),
        )
        strat_usd = Strategy(
            strategy_id="st-usd-core",
            name="USD Put",
            legs=strat_legs,
            created_at=_T_OPEN,
        )
        p_strat = PortfolioStrategy(
            portfolio_strategy_id="ps-usd",
            portfolio_id="port-mc",
            strategy=strat_usd,
            member_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp-usd-leg",
                    portfolio_id="port-mc",
                    position=_opt_pos("op-usd-leg", c_usd, PositionDirection.LONG, "1", "5"),
                    parent_strategy_id="ps-usd",
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
            opened_at=_T_OPEN,
        )

        portfolio = Portfolio(
            portfolio_id="port-mc",
            name="EUR+USD Portfolio",
            base_currency="USD",
            as_of=_T0,
            assets=(a_eur, a_usd),
            standalone_positions=(p1, p_closed),
            strategies=(p_strat,),
            cash_balances=(
                PortfolioCashBalance(currency="EUR", amount=Decimal("1000"), as_of=_T0),
            ),
        )

        # Exact terminating ACT/365 expiry boundary: T = 0.2 == 73/365 -> exact Phase 2 settlement
        t_exact = Decimal("0.2")
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="asset-dax", spot_price=Decimal("105")),
                PortfolioAssetMarketInput(asset_id="asset-spx", spot_price=Decimal("195")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c-dax-call",
                    time_to_expiration=t_exact,
                    risk_free_rate=Decimal("0.03"),
                    volatility=Decimal("0.22"),
                ),
                LegMarketContext(
                    contract_id="c-spx-put",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.18"),
                ),
            ),
            fx_quotes=(
                FxRateQuote(
                    base_currency="EUR",
                    quote_currency="USD",
                    rate=Decimal("1.10"),
                    as_of=_T0,
                    quality_status=DataQualityStatus.VALID,
                    source="test-fx",
                ),
            ),
        )

        fk_dax = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="asset-dax")
        fk_spx = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="asset-spx")
        fk_fx = RiskFactorKey(
            factor_type=RiskFactorType.FX_LOG_RETURN, target_id="EUR", quote_currency="USD"
        )
        # 21 levels -> 20 aligned returns
        rows = [
            [
                Decimal("100") * (Decimal("1") + Decimal("0.01") * Decimal((t % 5) - 2)),
                Decimal("200") * (Decimal("1") + Decimal("0.01") * Decimal(((t + 1) % 5) - 2)),
                Decimal("1.10") * (Decimal("1") + Decimal("0.005") * Decimal((t % 4) - 2)),
            ]
            for t in range(21)
        ]
        aligned = _aligned_returns_from_series(
            factor_keys=(fk_dax, fk_spx, fk_fx),
            level_rows=rows,
            end_ts=_T0,
        )

        horizon = RiskHorizon(
            value=Decimal("73"),
            day_count=HorizonDayCount.ACT_365,
            calendar_days=Decimal("73"),
            include_theta_carry=True,
        )
        res_with_cash = calculate_portfolio_historical_var_es(
            portfolio,
            market_snapshot=snapshot,
            aligned_returns=aligned,
            config=PortfolioHistoricalVarConfig(
                confidence_level=Decimal("0.75"),
                horizon=horizon,
                quantile_method=EmpiricalQuantileMethod.LINEAR_TYPE_7,
                include_cash_in_fx_risk=True,
                calculated_at=_T0,
            ),
        )
        res_no_cash = calculate_portfolio_historical_var_es(
            portfolio,
            market_snapshot=snapshot,
            aligned_returns=aligned,
            config=PortfolioHistoricalVarConfig(
                confidence_level=Decimal("0.75"),
                horizon=horizon,
                quantile_method=EmpiricalQuantileMethod.LINEAR_TYPE_7,
                include_cash_in_fx_risk=False,
                calculated_at=_T0,
            ),
        )

        assert res_with_cash.primary_attribution_kind == PortfolioComponentKind.CURRENCY
        assert res_no_cash.primary_attribution_kind == PortfolioComponentKind.ASSET
        assert res_with_cash.summary.es_allocation_residual is not None
        assert res_with_cash.summary.es_allocation_residual <= Decimal("1e-26")
        assert res_no_cash.summary.es_allocation_residual is not None
        assert res_no_cash.summary.es_allocation_residual <= Decimal("1e-26")
        assert res_with_cash.summary.portfolio_es_loss != res_no_cash.summary.portfolio_es_loss
        assert (
            RiskEstimationFlag.AT_EXPIRATION_BOUNDARY
            in res_with_cash.summary.metadata.calculation.estimation_flags
        )
        # Closed position must never show up in contributions
        contrib_ids = {c.component_id for c in res_with_cash.summary.contributions}
        assert "pp-closed" not in contrib_ids
        assert "pp-dax" in contrib_ids
        assert "ps-usd" in contrib_ids

    def test_historical_validation_guards(self) -> None:
        a = _asset("A", "A", "USD")
        c = _contract("cA", "A", "100", "USD")
        p = PortfolioPosition(
            portfolio_position_id="ppA",
            portfolio_id="p1",
            position=_opt_pos("opA", c, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p1",
            name="P1",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(p,),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("100")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="cA",
                    time_to_expiration=Decimal("0.05"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        fk_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        # Future timestamp lookahead rejected
        future_aligned = _aligned_returns_from_series(
            factor_keys=(fk_a,),
            level_rows=[[Decimal("100") + Decimal(i % 3)] for i in range(25)],
            end_ts=_T0 + timedelta(days=1),
        )
        with pytest.raises(RiskConsistencyError, match="valuation_timestamp"):
            calculate_portfolio_historical_var_es(
                portfolio,
                market_snapshot=snapshot,
                aligned_returns=future_aligned,
                config=PortfolioHistoricalVarConfig(
                    confidence_level=Decimal("0.95"),
                    horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                ),
            )

        # Horizon h_cal > T rejected
        ok_aligned = _aligned_returns_from_series(
            factor_keys=(fk_a,),
            level_rows=[[Decimal("100") + Decimal(i % 3)] for i in range(25)],
            end_ts=_T0,
        )
        with pytest.raises(RiskConsistencyError, match="exceeds contract"):
            calculate_portfolio_historical_var_es(
                portfolio,
                market_snapshot=snapshot,
                aligned_returns=ok_aligned,
                config=PortfolioHistoricalVarConfig(
                    confidence_level=Decimal("0.95"),
                    horizon=RiskHorizon(
                        value=Decimal("30"),
                        day_count=HorizonDayCount.ACT_365,
                        calendar_days=Decimal("30"),
                        include_theta_carry=True,
                    ),
                ),
            )

        # Missing required factor
        fk_other = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="OTHER")
        wrong_aligned = _aligned_returns_from_series(
            factor_keys=(fk_other,),
            level_rows=[[Decimal("100") + Decimal(i % 3)] for i in range(25)],
            end_ts=_T0,
        )
        with pytest.raises(MissingRiskMarketDataError, match="SPOT_LOG_RETURN"):
            calculate_portfolio_historical_var_es(
                portfolio,
                market_snapshot=snapshot,
                aligned_returns=wrong_aligned,
                config=PortfolioHistoricalVarConfig(
                    confidence_level=Decimal("0.95"),
                    horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                ),
            )


class TestPortfolioParametricDeltaNormalVarEs:
    """Verify Parametric Delta-Normal VaR/ES, analytical parity, correlations, and PSD checks."""

    def test_single_asset_exact_parity_with_phase8_delta_normal(self) -> None:
        a = _asset("A", "A", "USD")
        c = _contract("cA", "A", "100", "USD", OptionType.CALL, mult="10")
        op = _opt_pos("opA", c, PositionDirection.LONG, "3", "15")
        p_pos = PortfolioPosition(
            portfolio_position_id="ppA",
            portfolio_id="p-dn",
            position=op,
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-dn",
            name="DN Parity",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(p_pos,),
        )
        l_ctx = LegMarketContext(
            contract_id="cA",
            time_to_expiration=Decimal("0.5"),
            risk_free_rate=Decimal("0.04"),
            volatility=Decimal("0.22"),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("108")),),
            leg_contexts=(l_ctx,),
        )
        fk_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        cov_spec = _annualized_cov_spec(
            factors=(fk_a,),
            means=(Decimal("0.08"),),
            vols=(Decimal("0.25"),),
            corr_rows=((Decimal("1"),),),
        )
        horizon = RiskHorizon(
            value=Decimal("10"),
            day_count=HorizonDayCount.TRADING_252,
            calendar_days=Decimal("14"),
            include_theta_carry=True,
        )

        port_dn = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov_spec,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.99"),
                horizon=horizon,
                covariance_is_annualized=True,
                calculated_at=_T0,
            ),
        )
        p8_dn = calculate_parametric_delta_normal_var_es(
            op,
            spot_price=Decimal("108"),
            leg_contexts=l_ctx,
            config=ParametricVarConfig(
                confidence_level=Decimal("0.99"),
                horizon=horizon,
                underlying_volatility=Decimal("0.25"),
                underlying_drift=Decimal("0.08"),
                calculated_at=_T0,
            ),
        )

        assert port_dn.summary.portfolio_var_loss == p8_dn.var_loss
        assert port_dn.summary.portfolio_es_loss == p8_dn.expected_shortfall_loss
        assert port_dn.summary.es_allocation_residual is not None
        assert port_dn.summary.es_allocation_residual <= Decimal("1e-26")
        assert port_dn.summary.var_allocation_residual is not None
        assert port_dn.summary.var_allocation_residual <= Decimal("1e-26")
        assert (
            RiskEstimationFlag.NON_LINEAR_GAMMA_OMITTED
            in port_dn.summary.metadata.calculation.estimation_flags
        )

        # Check periodic scaling gives exact identical result when sigma^2_daily = sigma^2_ann / 252
        cov_daily = CovarianceMatrixSpec(
            factors=(fk_a,),
            mean_vector=(Decimal("0.08") / Decimal("252"),),
            covariance_matrix=((Decimal("0.0625") / Decimal("252"),),),
            correlation_matrix=((Decimal("1"),),),
            diagnostics=cov_spec.diagnostics,
            assumptions=cov_spec.assumptions,
        )
        port_dn_daily = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov_daily,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.99"),
                horizon=horizon,
                covariance_is_annualized=False,
                bars_per_year=Decimal("252"),
                calculated_at=_T0,
            ),
        )
        assert abs(
            port_dn_daily.summary.portfolio_var_loss - port_dn.summary.portfolio_var_loss
        ) <= Decimal("1e-24")
        assert abs(
            port_dn_daily.summary.portfolio_es_loss - port_dn.summary.portfolio_es_loss
        ) <= Decimal("1e-24")

    def test_correlation_sign_rank_deficient_and_indefinite_rejection(self) -> None:
        a1 = _asset("A1", "A1", "USD")
        a2 = _asset("A2", "A2", "USD")
        c1 = _contract("c1", "A1", "100", "USD", OptionType.CALL, mult="10")
        c2 = _contract("c2", "A2", "100", "USD", OptionType.CALL, mult="10")
        p1 = PortfolioPosition(
            portfolio_position_id="pp1",
            portfolio_id="p-corr",
            position=_opt_pos("op1", c1, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        p2 = PortfolioPosition(
            portfolio_position_id="pp2",
            portfolio_id="p-corr",
            position=_opt_pos("op2", c2, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-corr",
            name="2-Asset Book",
            base_currency="USD",
            as_of=_T0,
            assets=(a1, a2),
            standalone_positions=(p1, p2),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="A1", spot_price=Decimal("100")),
                PortfolioAssetMarketInput(asset_id="A2", spot_price=Decimal("100")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c1",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c2",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        f1 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A1")
        f2 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A2")
        horizon = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.TRADING_252)

        def _run_rho(rho: Decimal) -> PortfolioRiskRunResult:
            cov = _annualized_cov_spec(
                factors=(f1, f2),
                means=(Decimal("0"), Decimal("0")),
                vols=(Decimal("0.20"), Decimal("0.20")),
                corr_rows=((Decimal("1"), rho), (rho, Decimal("1"))),
            )
            return calculate_portfolio_parametric_delta_normal_var_es(
                portfolio,
                market_snapshot=snapshot,
                covariance_spec=cov,
                config=PortfolioParametricVarConfig(
                    confidence_level=Decimal("0.95"),
                    horizon=horizon,
                    attribution=PortfolioAttributionConfig(
                        granularities=(
                            PortfolioComponentKind.ASSET,
                            PortfolioComponentKind.RISK_FACTOR,
                        )
                    ),
                    calculated_at=_T0,
                ),
            )

        res_pos = _run_rho(Decimal("0.8"))
        res_zero = _run_rho(Decimal("0"))
        res_neg = _run_rho(Decimal("-0.8"))
        res_singular = _run_rho(Decimal("1"))

        assert res_pos.summary.portfolio_es_loss > res_zero.summary.portfolio_es_loss
        assert res_zero.summary.portfolio_es_loss > res_neg.summary.portfolio_es_loss
        assert res_singular.summary.diversification_benefit_es == Decimal("0")
        assert res_singular.summary.diversification_ratio is not None
        assert abs(res_singular.summary.diversification_ratio - Decimal("1")) <= Decimal("1e-26")
        assert (
            RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX
            in res_singular.summary.metadata.calculation.estimation_flags
        )
        assert (
            RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO
            in res_zero.summary.metadata.calculation.estimation_flags
        )

        # Non-PSD 3x3 covariance (valid pairwise corr [-1,1], negative 3x3 eigenvalue) rejected
        a3 = _asset("A3", "A3", "USD")
        c3 = _contract("c3", "A3", "100", "USD", OptionType.CALL, mult="10")
        p3 = PortfolioPosition(
            portfolio_position_id="pp3",
            portfolio_id="p-indef",
            position=_opt_pos("op3", c3, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        port3 = Portfolio(
            portfolio_id="p-indef",
            name="Indefinite Test",
            base_currency="USD",
            as_of=_T0,
            assets=(a1, a2, a3),
            standalone_positions=(
                PortfolioPosition(**{**p1.model_dump(), "portfolio_id": "p-indef"}),
                PortfolioPosition(**{**p2.model_dump(), "portfolio_id": "p-indef"}),
                p3,
            ),
        )
        snap3 = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="A1", spot_price=Decimal("100")),
                PortfolioAssetMarketInput(asset_id="A2", spot_price=Decimal("100")),
                PortfolioAssetMarketInput(asset_id="A3", spot_price=Decimal("100")),
            ),
            leg_contexts=(
                *snapshot.leg_contexts,
                LegMarketContext(
                    contract_id="c3",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        f3 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A3")
        indef_cov = _annualized_cov_spec(
            factors=(f1, f2, f3),
            means=(Decimal("0"), Decimal("0"), Decimal("0")),
            vols=(Decimal("0.20"), Decimal("0.20"), Decimal("0.20")),
            corr_rows=(
                (Decimal("1"), Decimal("0.9"), Decimal("0.9")),
                (Decimal("0.9"), Decimal("1"), Decimal("-0.9")),
                (Decimal("0.9"), Decimal("-0.9"), Decimal("1")),
            ),
        )
        with pytest.raises(RiskCalculationError, match="indefinite"):
            calculate_portfolio_parametric_delta_normal_var_es(
                port3,
                market_snapshot=snap3,
                covariance_spec=indef_cov,
                config=PortfolioParametricVarConfig(
                    confidence_level=Decimal("0.95"),
                    horizon=horizon,
                ),
            )

    def test_zero_delta_straddle_and_interior_horizon_guard(self) -> None:
        # Synthetic zero-delta position using equal put + call deltas via adjusted spot/strike
        a = _asset("A", "A", "USD")
        c_call = _contract("cC", "A", "100", "USD", OptionType.CALL, mult="10")
        c_put = _contract("cP", "A", "100", "USD", OptionType.PUT, mult="10")
        # Equal long+short offsetting positions on A give exact zero net delta
        p1 = PortfolioPosition(
            portfolio_position_id="pp1",
            portfolio_id="p-z",
            position=_opt_pos("op1", c_call, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        _ = c_put
        p2_short = PortfolioPosition(
            portfolio_position_id="pp2",
            portfolio_id="p-z",
            position=_opt_pos("op2", c_call, PositionDirection.SHORT, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-z",
            name="Zero Sensitivity Book",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(p1, p2_short),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("100")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="cC",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        fk_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        cov = _annualized_cov_spec(
            factors=(fk_a,),
            means=(Decimal("0"),),
            vols=(Decimal("0.25"),),
            corr_rows=((Decimal("1"),),),
        )
        res = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.TRADING_252),
                calculated_at=_T0,
            ),
        )
        assert res.summary.portfolio_var_loss == Decimal("0")
        assert res.summary.portfolio_es_loss == Decimal("0")
        assert (
            RiskEstimationFlag.ZERO_DELTA_GAMMA_WARNING
            in res.summary.metadata.calculation.estimation_flags
        )

        # Horizon == T rejected with RiskConsistencyError (strict inequality required)
        with pytest.raises(RiskConsistencyError, match="strictly less"):
            calculate_portfolio_parametric_delta_normal_var_es(
                portfolio,
                market_snapshot=snapshot,
                covariance_spec=cov,
                config=PortfolioParametricVarConfig(
                    confidence_level=Decimal("0.95"),
                    horizon=RiskHorizon(
                        value=Decimal("126"), day_count=HorizonDayCount.TRADING_252
                    ),
                ),
            )


class TestPortfolioMonteCarloVarEs:
    """Verify Multi-Factor MC reproducibility, Phase 8.5 parity, correlations & caps."""

    def test_single_factor_parity_with_phase85_mc(self) -> None:
        a = _asset("A", "A", "USD")
        c = _contract("cA", "A", "100", "USD", OptionType.CALL, mult="10")
        op = _opt_pos("opA", c, PositionDirection.LONG, "2", "10")
        portfolio = Portfolio(
            portfolio_id="p-mc-par",
            name="MC Parity",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="ppA",
                    portfolio_id="p-mc-par",
                    position=op,
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
        )
        l_ctx = LegMarketContext(
            contract_id="cA",
            time_to_expiration=Decimal("0.5"),
            risk_free_rate=Decimal("0.04"),
            volatility=Decimal("0.22"),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("104")),),
            leg_contexts=(l_ctx,),
        )
        fk_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        cov = _annualized_cov_spec(
            factors=(fk_a,),
            means=(Decimal("0.07"),),
            vols=(Decimal("0.25"),),
            corr_rows=((Decimal("1"),),),
        )
        horizon = RiskHorizon(
            value=Decimal("73"),
            day_count=HorizonDayCount.ACT_365,
            calendar_days=Decimal("73"),
            include_theta_carry=True,
        )

        port_mc = calculate_portfolio_monte_carlo_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioMonteCarloConfig(
                num_paths=120,
                seed=1234,
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                antithetic=True,
                calculated_at=_T0,
            ),
        )
        p8_mc = calculate_monte_carlo_var_es(
            op,
            spot_price=Decimal("104"),
            leg_contexts=l_ctx,
            mc_config=MonteCarloConfig(
                num_paths=120,
                seed=1234,
                probability_measure=ProbabilityMeasure.PHYSICAL,
                antithetic=True,
                annualized_drift=Decimal("0.07"),
                underlying_volatility=Decimal("0.25"),
                horizon=horizon,
                calculated_at=_T0,
            ),
            confidence_levels=(Decimal("0.95"),),
        )

        q95 = p8_mc.var_es_results[0]
        assert abs(port_mc.summary.portfolio_var_loss - q95.var_loss) <= Decimal("1e-24")
        assert abs(port_mc.summary.portfolio_es_loss - q95.expected_shortfall_loss) <= Decimal(
            "1e-24"
        )
        assert port_mc.mc_standard_error_base is not None
        assert abs(port_mc.mc_standard_error_base - p8_mc.standard_error_mean) <= Decimal("1e-24")
        assert port_mc.mc_factor_rank == 1

    def test_multi_asset_multi_expiry_multi_currency_mc_and_determinism(self) -> None:
        a1 = _asset("A1", "A1", "USD")
        a2 = _asset("A2", "A2", "EUR")
        c1_near = _contract(
            "c1-near", "A1", "100", "USD", OptionType.CALL, mult="10", exp=_EXP_NEAR
        )
        c2_far = _contract("c2-far", "A2", "200", "EUR", OptionType.PUT, mult="10", exp=_EXP_FAR)

        p1 = PortfolioPosition(
            portfolio_position_id="pp1",
            portfolio_id="p-multi-mc",
            position=_opt_pos("op1", c1_near, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        p2 = PortfolioPosition(
            portfolio_position_id="pp2",
            portfolio_id="p-multi-mc",
            position=_opt_pos("op2", c2_far, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-multi-mc",
            name="Multi-Expiry Multi-FX MC",
            base_currency="USD",
            as_of=_T0,
            assets=(a1, a2),
            standalone_positions=(p1, p2),
            cash_balances=(PortfolioCashBalance(currency="EUR", amount=Decimal("500"), as_of=_T0),),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="A1", spot_price=Decimal("102")),
                PortfolioAssetMarketInput(asset_id="A2", spot_price=Decimal("198")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c1-near",
                    time_to_expiration=Decimal("5") / Decimal("365"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c2-far",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.03"),
                    volatility=Decimal("0.25"),
                ),
            ),
            fx_quotes=(
                FxRateQuote(
                    base_currency="EUR",
                    quote_currency="USD",
                    rate=Decimal("1.10"),
                    as_of=_T0,
                    source="test-fx",
                ),
            ),
        )
        f_a1 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A1")
        f_a2 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A2")
        f_fx = RiskFactorKey(
            factor_type=RiskFactorType.FX_LOG_RETURN, target_id="EUR", quote_currency="USD"
        )
        factors = tuple(sorted((f_a1, f_a2, f_fx), key=lambda f: f.sort_key))
        # Factor sorted order: FX_LOG_RETURN:EUR:USD, SPOT_LOG_RETURN:A1, SPOT_LOG_RETURN:A2
        cov = _annualized_cov_spec(
            factors=factors,
            means=(Decimal("0"), Decimal("0"), Decimal("0")),
            vols=(Decimal("0.10"), Decimal("0.22"), Decimal("0.24")),
            corr_rows=(
                (Decimal("1"), Decimal("0.2"), Decimal("-0.3")),
                (Decimal("0.2"), Decimal("1"), Decimal("0.6")),
                (Decimal("-0.3"), Decimal("0.6"), Decimal("1")),
            ),
        )
        cfg = PortfolioMonteCarloConfig(
            num_paths=100,
            seed=99,
            confidence_level=Decimal("0.90"),
            horizon=RiskHorizon(
                value=Decimal("10"),
                day_count=HorizonDayCount.ACT_365,
                calendar_days=Decimal("10"),
                include_theta_carry=True,
            ),
            calculated_at=_T0,
        )
        res1 = calculate_portfolio_monte_carlo_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=cfg,
        )
        res2 = calculate_portfolio_monte_carlo_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=cfg,
        )
        assert res1 == res2
        assert len(res1.mc_event_times_years or ()) == 2  # T1=5/365 and h_cal=10/365
        assert res1.summary.es_allocation_residual is not None
        assert res1.summary.es_allocation_residual <= Decimal("1e-26")
        assert (
            RiskEstimationFlag.AT_EXPIRATION_BOUNDARY
            in res1.summary.metadata.calculation.estimation_flags
        )
        assert (
            RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO
            in res1.summary.metadata.calculation.estimation_flags
        )

        # Drift override changes simulated losses & suppresses PHYSICAL_DRIFT_ASSUMED_ZERO
        res_drift = calculate_portfolio_monte_carlo_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioMonteCarloConfig(
                num_paths=100,
                seed=99,
                confidence_level=Decimal("0.90"),
                horizon=cfg.horizon,
                physical_drift_overrides=(
                    PortfolioFactorDriftOverride(factor=f_a1, annualized_drift=Decimal("0.15")),
                ),
                calculated_at=_T0,
            ),
        )
        assert res_drift.summary.portfolio_es_loss != res1.summary.portfolio_es_loss
        assert (
            RiskEstimationFlag.PHYSICAL_DRIFT_ASSUMED_ZERO
            not in res_drift.summary.metadata.calculation.estimation_flags
        )

    def test_mc_factor_rejection_and_resource_budgets(self) -> None:
        a = _asset("A", "A", "USD")
        c = _contract("cA", "A", "100", "USD")
        p = PortfolioPosition(
            portfolio_position_id="ppA",
            portfolio_id="p-cap",
            position=_opt_pos("opA", c, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-cap",
            name="Cap Test",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(p,),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("100")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="cA",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        f_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        f_iv = RiskFactorKey(factor_type=RiskFactorType.IMPLIED_VOL_CHANGE, target_id="A")
        cov_iv = _annualized_cov_spec(
            factors=tuple(sorted((f_a, f_iv), key=lambda f: f.sort_key)),
            means=(Decimal("0"), Decimal("0")),
            vols=(Decimal("0.2"), Decimal("0.05")),
            corr_rows=((Decimal("1"), Decimal("0")), (Decimal("0"), Decimal("1"))),
        )
        with pytest.raises(
            UnsupportedRiskMethodologyError, match="SPOT_LOG_RETURN and FX_LOG_RETURN"
        ):
            calculate_portfolio_monte_carlo_var_es(
                portfolio,
                market_snapshot=snapshot,
                covariance_spec=cov_iv,
                config=PortfolioMonteCarloConfig(
                    num_paths=100,
                    seed=1,
                    confidence_level=Decimal("0.95"),
                    horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                ),
            )

        # Exceed MAX_PORTFOLIO_MC_REVAL_OPS = 200_000 (30 assets/positions * 10_000 paths = 300_000)
        assets_25 = tuple(_asset(f"A{i:02d}", f"S{i:02d}", "USD") for i in range(25))
        positions_25 = tuple(
            PortfolioPosition(
                portfolio_position_id=f"pp-{i:02d}",
                portfolio_id="p-big",
                position=_opt_pos(
                    f"op-{i:02d}",
                    _contract(f"c-{i:02d}", f"A{i:02d}", "100", "USD"),
                    PositionDirection.LONG,
                    "1",
                ),
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=_T_OPEN,
            )
            for i in range(25)
        )
        port_25 = Portfolio(
            portfolio_id="p-big",
            name="Big Cap Book",
            base_currency="USD",
            as_of=_T0,
            assets=assets_25,
            standalone_positions=positions_25,
        )
        snap_25 = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=tuple(
                PortfolioAssetMarketInput(asset_id=f"A{i:02d}", spot_price=Decimal("100"))
                for i in range(25)
            ),
            leg_contexts=tuple(
                LegMarketContext(
                    contract_id=f"c-{i:02d}",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                )
                for i in range(25)
            ),
        )
        fk_25 = tuple(
            RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id=f"A{i:02d}")
            for i in range(25)
        )
        corr_25 = tuple(
            tuple(Decimal("1") if i == j else Decimal("0") for j in range(25)) for i in range(25)
        )
        cov_25 = _annualized_cov_spec(
            factors=fk_25,
            means=tuple(Decimal("0") for _ in range(25)),
            vols=tuple(Decimal("0.2") for _ in range(25)),
            corr_rows=corr_25,
        )
        with pytest.raises(RiskResourceLimitError, match="MAX_PORTFOLIO_MC_REVAL_OPS"):
            calculate_portfolio_monte_carlo_var_es(
                port_25,
                market_snapshot=snap_25,
                covariance_spec=cov_25,
                config=PortfolioMonteCarloConfig(
                    num_paths=9_000,
                    seed=1,
                    confidence_level=Decimal("0.95"),
                    horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                ),
            )


class TestPortfolioAttributionAndInvariants:
    """Verify exact Euler ES, tied permutation invariance, negative hedges, and LOO incremental."""

    def test_tied_scenario_permutation_invariance_and_exact_euler_sum(self) -> None:
        # 6 scenarios where scenario losses tie at alpha=0.50 cutoff!
        comp_a = [
            Decimal("10"),
            Decimal("40"),
            Decimal("20"),
            Decimal("60"),
            Decimal("50"),
            Decimal("-10"),
        ]
        comp_b = [
            Decimal("20"),
            Decimal("-10"),
            Decimal("10"),
            Decimal("40"),
            Decimal("10"),
            Decimal("40"),
        ]
        # Sums = [30, 30, 30, 100, 60, 30] -> 4 scenarios tied at 30!

        perm = [3, 0, 5, 2, 4, 1]
        comp_a_perm = [comp_a[i] for i in perm]
        comp_b_perm = [comp_b[i] for i in perm]

        for method in (
            EmpiricalQuantileMethod.EMPIRICAL_LOWER,
            EmpiricalQuantileMethod.LINEAR_TYPE_7,
        ):
            res1, c1, _, es_res1, var_res1 = attribute_portfolio_scenario_losses(
                portfolio_id="p-tie",
                base_currency="USD",
                confidence_level=Decimal("0.50"),
                component_losses={
                    (PortfolioComponentKind.ASSET, "A"): comp_a,
                    (PortfolioComponentKind.ASSET, "B"): comp_b,
                },
                quantile_method=method,
            )
            res2, c2, _, es_res2, var_res2 = attribute_portfolio_scenario_losses(
                portfolio_id="p-tie",
                base_currency="USD",
                confidence_level=Decimal("0.50"),
                component_losses={
                    (PortfolioComponentKind.ASSET, "A"): comp_a_perm,
                    (PortfolioComponentKind.ASSET, "B"): comp_b_perm,
                },
                quantile_method=method,
            )
            assert res1 == res2
            assert c1 == c2  # Tie-averaged permutation invariance!
            assert es_res1 <= Decimal("1e-26")
            assert es_res2 <= Decimal("1e-26")
            assert var_res1 <= Decimal("1e-26")
            assert var_res2 <= Decimal("1e-26")

    def test_hedge_negative_component_and_exact_leave_one_out_incremental(self) -> None:
        # Long equity call hedged with correlated short call produces negative CES/IES
        a_eq = _asset("EQ", "EQ", "USD")
        a_hg = _asset("HG", "HG", "USD")
        c_eq = _contract("c-eq", "EQ", "100", "USD", OptionType.CALL, mult="10")
        c_hg = _contract("c-hg", "HG", "100", "USD", OptionType.CALL, mult="10")

        p_eq = PortfolioPosition(
            portfolio_position_id="pp-eq",
            portfolio_id="p-hedge",
            position=_opt_pos("op-eq", c_eq, PositionDirection.LONG, "2"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        # Hedge holds short call on HG (+0.95 correlation with EQ -> offsets EQ downside)
        p_hg = PortfolioPosition(
            portfolio_position_id="pp-hg",
            portfolio_id="p-hedge",
            position=_opt_pos("op-hg", c_hg, PositionDirection.SHORT, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-hedge",
            name="Hedge Portfolio",
            base_currency="USD",
            as_of=_T0,
            assets=(a_eq, a_hg),
            standalone_positions=(p_eq, p_hg),
        )
        sub_only_eq = Portfolio(
            portfolio_id="p-eq-only",
            name="Sub EQ",
            base_currency="USD",
            as_of=_T0,
            assets=(a_eq,),
            standalone_positions=(
                PortfolioPosition(**{**p_eq.model_dump(), "portfolio_id": "p-eq-only"}),
            ),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="EQ", spot_price=Decimal("105")),
                PortfolioAssetMarketInput(asset_id="HG", spot_price=Decimal("105")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c-eq",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c-hg",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        f_eq = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="EQ")
        f_hg = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="HG")
        cov = _annualized_cov_spec(
            factors=(f_eq, f_hg),
            means=(Decimal("0"), Decimal("0")),
            vols=(Decimal("0.22"), Decimal("0.22")),
            corr_rows=((Decimal("1"), Decimal("0.95")), (Decimal("0.95"), Decimal("1"))),
        )
        horizon = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.TRADING_252)

        res_dn = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                calculated_at=_T0,
            ),
        )
        sub_snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="EQ", spot_price=Decimal("105")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c-eq",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        res_sub_eq = calculate_portfolio_parametric_delta_normal_var_es(
            sub_only_eq,
            market_snapshot=sub_snapshot,
            covariance_spec=cov,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                calculated_at=_T0,
            ),
        )

        hg_asset_c = next(
            c
            for c in res_dn.summary.contributions
            if c.component_kind == PortfolioComponentKind.ASSET and c.component_id == "HG"
        )
        assert hg_asset_c.standalone_es is not None and hg_asset_c.standalone_es > Decimal("0")
        assert hg_asset_c.component_es is not None and hg_asset_c.component_es < Decimal("0")
        assert hg_asset_c.incremental_es is not None and hg_asset_c.incremental_es < Decimal("0")
        assert hg_asset_c.diversification_benefit_es is not None
        assert hg_asset_c.diversification_benefit_es > hg_asset_c.standalone_es
        # Exact leave-one-out identity: Risk(P) - Risk(P \ {HG}) == Risk(P) - Risk(sub_only_eq)
        assert (
            hg_asset_c.incremental_var
            == res_dn.summary.portfolio_var_loss - res_sub_eq.summary.portfolio_var_loss
        )
        assert (
            hg_asset_c.incremental_es
            == res_dn.summary.portfolio_es_loss - res_sub_eq.summary.portfolio_es_loss
        )
        assert res_dn.summary.hhi_risk_concentration is not None
        assert Decimal("0") <= res_dn.summary.hhi_risk_concentration <= Decimal("1")

    def test_empty_and_base_cash_only_zero_risk_portfolio(self) -> None:
        portfolio = Portfolio(
            portfolio_id="p-cash-base",
            name="Base Cash Only",
            base_currency="USD",
            as_of=_T0,
            assets=(),
            cash_balances=(
                PortfolioCashBalance(currency="USD", amount=Decimal("10000"), as_of=_T0),
            ),
        )
        snapshot = PortfolioMarketSnapshot(valuation_timestamp=_T0)
        f_dummy = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="SPY")
        cov = _annualized_cov_spec(
            factors=(f_dummy,),
            means=(Decimal("0"),),
            vols=(Decimal("0.20"),),
            corr_rows=((Decimal("1"),),),
        )
        horizon = RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252)

        res_dn = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioParametricVarConfig(confidence_level=Decimal("0.95"), horizon=horizon),
        )
        res_mc = calculate_portfolio_monte_carlo_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioMonteCarloConfig(
                num_paths=100, seed=5, confidence_level=Decimal("0.95"), horizon=horizon
            ),
        )
        for res in (res_dn, res_mc):
            assert res.summary.portfolio_var_loss == Decimal("0")
            assert res.summary.portfolio_es_loss == Decimal("0")
            assert res.summary.hhi_risk_concentration == Decimal("0")
            assert res.summary.diversification_ratio is None


class TestPhase95SafetyAndIsolation:
    """AST static purity & caller Decimal context isolation stress tests."""

    def test_no_float_or_forbidden_imports_in_phase95_modules(self) -> None:
        target_files = [
            _ROOT / "core" / "models" / "portfolio_risk.py",
            _ROOT / "core" / "_portfolio_attribution.py",
            _ROOT / "core" / "_portfolio_var_engines.py",
            _ROOT / "core" / "portfolio_risk.py",
        ]
        forbidden_modules = {"numpy", "scipy", "pandas", "math", "market_data", "streamlit"}
        for path in target_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_modules
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert node.module.split(".")[0] not in forbidden_modules
                elif isinstance(node, ast.Name) and node.id == "float":
                    raise AssertionError(f"Forbidden 'float' call/identifier in {path}")

    def test_caller_decimal_context_traps_and_precision_isolated(self) -> None:
        a = _asset("A", "A", "USD")
        c = _contract("cA", "A", "100", "USD", OptionType.CALL, mult="10")
        p = PortfolioPosition(
            portfolio_position_id="ppA",
            portfolio_id="p-iso",
            position=_opt_pos("opA", c, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-iso",
            name="Isolation Test",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(p,),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("105")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="cA",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        f_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        cov = _annualized_cov_spec(
            factors=(f_a,),
            means=(Decimal("0.05"),),
            vols=(Decimal("0.25"),),
            corr_rows=((Decimal("1"),),),
        )
        horizon = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.TRADING_252)

        baseline_dn = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"), horizon=horizon, calculated_at=_T0
            ),
        )

        # Contaminate caller context intentionally
        with localcontext() as caller_ctx:
            caller_ctx.prec = 6
            caller_ctx.rounding = ROUND_DOWN
            caller_ctx.traps[FloatOperation] = True
            caller_ctx.traps[Inexact] = True

            contaminated_dn = calculate_portfolio_parametric_delta_normal_var_es(
                portfolio,
                market_snapshot=snapshot,
                covariance_spec=cov,
                config=PortfolioParametricVarConfig(
                    confidence_level=Decimal("0.95"), horizon=horizon, calculated_at=_T0
                ),
            )
            assert getcontext().prec == 6

        assert contaminated_dn == baseline_dn


class TestPhase95AuditCases:
    """Deep edge-case, multi-factor, cash-only FX, and audit-remediation regressions."""

    def test_foreign_cash_only_portfolio_across_all_three_engines(self) -> None:
        portfolio = Portfolio(
            portfolio_id="p-fx-cash",
            name="Foreign Cash FX Only",
            base_currency="USD",
            as_of=_T0,
            assets=(),
            cash_balances=(
                PortfolioCashBalance(currency="EUR", amount=Decimal("1000"), as_of=_T0),
            ),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            fx_quotes=(
                FxRateQuote(
                    base_currency="EUR",
                    quote_currency="USD",
                    rate=Decimal("1.10"),
                    as_of=_T0,
                    source="test-fx",
                ),
            ),
        )
        fk_fx = RiskFactorKey(
            factor_type=RiskFactorType.FX_LOG_RETURN, target_id="EUR", quote_currency="USD"
        )
        horizon = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.TRADING_252)

        # Parametric Delta-Normal
        cov = _annualized_cov_spec(
            factors=(fk_fx,),
            means=(Decimal("0"),),
            vols=(Decimal("0.12"),),
            corr_rows=((Decimal("1"),),),
        )
        dn_res = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                calculated_at=_T0,
            ),
        )
        assert dn_res.primary_attribution_kind == PortfolioComponentKind.CURRENCY
        assert dn_res.summary.portfolio_var_loss > Decimal("0")
        assert dn_res.summary.portfolio_es_loss > dn_res.summary.portfolio_var_loss
        assert dn_res.summary.es_allocation_residual == Decimal("0")

        # Historical Simulation
        rows = [[Decimal("1.10") + Decimal("0.01") * Decimal((t % 5) - 2)] for t in range(25)]
        aligned = _aligned_returns_from_series(factor_keys=(fk_fx,), level_rows=rows, end_ts=_T0)
        hist_res = calculate_portfolio_historical_var_es(
            portfolio,
            market_snapshot=snapshot,
            aligned_returns=aligned,
            config=PortfolioHistoricalVarConfig(
                confidence_level=Decimal("0.90"),
                horizon=horizon,
                calculated_at=_T0,
            ),
        )
        assert hist_res.primary_attribution_kind == PortfolioComponentKind.CURRENCY
        assert hist_res.summary.portfolio_es_loss >= hist_res.summary.portfolio_var_loss

        # Multi-Factor Monte Carlo
        mc_res = calculate_portfolio_monte_carlo_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioMonteCarloConfig(
                num_paths=100,
                seed=77,
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                calculated_at=_T0,
            ),
        )
        assert mc_res.primary_attribution_kind == PortfolioComponentKind.CURRENCY
        assert mc_res.summary.portfolio_es_loss > Decimal("0")

    def test_overlapping_multibar_historical_and_optional_iv_rate_factors(self) -> None:
        a = _asset("A", "A", "USD")
        c = _contract("cA", "A", "100", "USD", OptionType.CALL, mult="10")
        p = PortfolioPosition(
            portfolio_position_id="ppA",
            portfolio_id="p-ov",
            position=_opt_pos("opA", c, PositionDirection.LONG, "2"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-ov",
            name="Overlapping IV/Rate",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(p,),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("102")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="cA",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.22"),
                ),
            ),
        )
        f_spot = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        f_iv = RiskFactorKey(factor_type=RiskFactorType.IMPLIED_VOL_CHANGE, target_id="A")
        f_ir = RiskFactorKey(factor_type=RiskFactorType.INTEREST_RATE_CHANGE, target_id="USD")
        factors = tuple(sorted((f_spot, f_iv, f_ir), key=lambda f: f.sort_key))

        # Build aligned matrix using canonical factor order
        rows: list[list[Decimal]] = []
        for t in range(25):
            by_fk = {
                f_spot: Decimal("100") + Decimal((t % 5) - 2),
                f_iv: Decimal("0.22") + Decimal("0.005") * Decimal((t % 3) - 1),
                f_ir: Decimal("0.04") + Decimal("0.0005") * Decimal((t % 4) - 1),
            }
            rows.append([by_fk[fk] for fk in factors])
        aligned = _aligned_returns_from_series(factor_keys=factors, level_rows=rows, end_ts=_T0)

        res = calculate_portfolio_historical_var_es(
            portfolio,
            market_snapshot=snapshot,
            aligned_returns=aligned,
            config=PortfolioHistoricalVarConfig(
                confidence_level=Decimal("0.90"),
                horizon=RiskHorizon(value=Decimal("2"), day_count=HorizonDayCount.TRADING_252),
                bar_horizon_steps=2,
                return_mode=MultiPeriodReturnMode.ROLLING_OVERLAPPING,
                min_return_observations=10,
                calculated_at=_T0,
            ),
        )
        assert (
            RiskEstimationFlag.OVERLAPPING_HORIZON_RETURNS
            in res.summary.metadata.calculation.estimation_flags
        )
        assert res.sample_size == 23
        assert res.summary.es_allocation_residual == Decimal("0")

    def test_parametric_vega_rho_partial_granularity_and_zero_weight_factor_marginal(self) -> None:
        a = _asset("A", "A", "USD")
        c1 = _contract("c1", "A", "100", "USD", OptionType.CALL, mult="10")
        c2 = _contract("c2", "A", "110", "USD", OptionType.CALL, mult="10")
        p_standalone = PortfolioPosition(
            portfolio_position_id="pp1",
            portfolio_id="p-m01",
            position=_opt_pos("op1", c1, PositionDirection.LONG, "3"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        p_strat = PortfolioStrategy(
            portfolio_strategy_id="ps1",
            portfolio_id="p-m01",
            strategy=Strategy(
                strategy_id="st1",
                name="Strat 2",
                legs=(
                    StrategyLeg(
                        contract=c2,
                        direction=PositionDirection.LONG,
                        quantity=Decimal("2"),
                        entry_premium=Decimal("5"),
                    ),
                ),
                created_at=_T_OPEN,
            ),
            member_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp2",
                    portfolio_id="p-m01",
                    position=_opt_pos("op2", c2, PositionDirection.LONG, "2", "5"),
                    parent_strategy_id="ps1",
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-m01",
            name="Mixed Book",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(p_standalone,),
            strategies=(p_strat,),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("104")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c1",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c2",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        f_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        f_b = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="B_UNUSED")
        factors = tuple(sorted((f_a, f_b), key=lambda f: f.sort_key))
        cov = _annualized_cov_spec(
            factors=factors,
            means=(Decimal("0"), Decimal("0")),
            vols=(Decimal("0.20"), Decimal("0.20")),
            corr_rows=((Decimal("1"), Decimal("0.5")), (Decimal("0.5"), Decimal("1"))),
        )
        horizon = RiskHorizon(
            value=Decimal("5"),
            day_count=HorizonDayCount.ACT_365,
            calendar_days=Decimal("5"),
            include_theta_carry=True,
        )

        # Verify partial vs full granularity LOO incremental risk matches exact total_theta_base
        res_full = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                attribution=PortfolioAttributionConfig(
                    granularities=(
                        PortfolioComponentKind.STRATEGY,
                        PortfolioComponentKind.POSITION,
                        PortfolioComponentKind.RISK_FACTOR,
                    )
                ),
                calculated_at=_T0,
            ),
        )
        res_partial_strat = calculate_portfolio_parametric_delta_normal_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                attribution=PortfolioAttributionConfig(
                    granularities=(PortfolioComponentKind.STRATEGY,)
                ),
                calculated_at=_T0,
            ),
        )
        strat_full = next(
            c
            for c in res_full.summary.contributions
            if c.component_kind == PortfolioComponentKind.STRATEGY
        )
        strat_part = next(
            c
            for c in res_partial_strat.summary.contributions
            if c.component_kind == PortfolioComponentKind.STRATEGY
        )
        # M-01 verified: partial granularity preserves full total_theta_base in LOO risk!
        assert strat_part.incremental_es == strat_full.incremental_es
        assert strat_part.incremental_var == strat_full.incremental_var

        # Position marginal risk scales by quantity (3 * marginal == component)
        pos_c = next(
            c
            for c in res_full.summary.contributions
            if c.component_kind == PortfolioComponentKind.POSITION
        )
        assert pos_c.marginal_es is not None and pos_c.component_es is not None
        assert abs(pos_c.marginal_es * Decimal("3") - pos_c.component_es) <= Decimal("1e-25")

        # M-02 verified: unused factor B correlated 0.5 with A has g_B == 0 AND non-zero dRisk/dg_B!
        rf_b = next(
            c
            for c in res_full.summary.contributions
            if c.component_kind == PortfolioComponentKind.RISK_FACTOR
            and c.component_id == f_b.label
        )
        assert rf_b.component_es == Decimal("0")
        assert rf_b.marginal_es is not None and rf_b.marginal_es > Decimal("0")

    def test_mc_rank0_and_rank1_singular_psd_portfolios(self) -> None:
        a1 = _asset("A1", "A1", "USD")
        a2 = _asset("A2", "A2", "USD")
        c1 = _contract("c1", "A1", "100", "USD", OptionType.CALL, mult="10")
        c2 = _contract("c2", "A2", "100", "USD", OptionType.CALL, mult="10")
        p1 = PortfolioPosition(
            portfolio_position_id="pp1",
            portfolio_id="p-rank",
            position=_opt_pos("op1", c1, PositionDirection.LONG, "2"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        p2 = PortfolioPosition(
            portfolio_position_id="pp2",
            portfolio_id="p-rank",
            position=_opt_pos("op2", c2, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-rank",
            name="Singular Rank Book",
            base_currency="USD",
            as_of=_T0,
            assets=(a1, a2),
            standalone_positions=(p1, p2),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="A1", spot_price=Decimal("104")),
                PortfolioAssetMarketInput(asset_id="A2", spot_price=Decimal("104")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c1",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c2",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        f1 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A1")
        f2 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A2")
        horizon = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.TRADING_252)

        # Rank 0 deterministic zero-variance covariance
        cov_r0 = _annualized_cov_spec(
            factors=(f1, f2),
            means=(Decimal("0"), Decimal("0")),
            vols=(Decimal("0"), Decimal("0")),
            corr_rows=((None, None), (None, None)),
        )
        res_r0 = calculate_portfolio_monte_carlo_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov_r0,
            config=PortfolioMonteCarloConfig(
                num_paths=100,
                seed=7,
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                calculated_at=_T0,
            ),
        )
        assert res_r0.mc_factor_rank == 0
        assert res_r0.mc_standard_error_base == Decimal("0")
        assert res_r0.summary.portfolio_es_loss == res_r0.summary.portfolio_var_loss

        # Rank 1 singular PSD covariance (rho = 1.0)
        cov_r1 = _annualized_cov_spec(
            factors=(f1, f2),
            means=(Decimal("0"), Decimal("0")),
            vols=(Decimal("0.20"), Decimal("0.20")),
            corr_rows=((Decimal("1"), Decimal("1")), (Decimal("1"), Decimal("1"))),
        )
        res_r1 = calculate_portfolio_monte_carlo_var_es(
            portfolio,
            market_snapshot=snapshot,
            covariance_spec=cov_r1,
            config=PortfolioMonteCarloConfig(
                num_paths=100,
                seed=7,
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                calculated_at=_T0,
            ),
        )
        assert res_r1.mc_factor_rank == 1
        assert (
            RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX
            in res_r1.summary.metadata.calculation.estimation_flags
        )
        assert res_r1.summary.es_allocation_residual == Decimal("0")

    def test_caller_context_isolation_for_mc_historical_and_attribution(self) -> None:
        a = _asset("A", "A", "USD")
        c = _contract("cA", "A", "100", "USD", OptionType.CALL, mult="10")
        p = PortfolioPosition(
            portfolio_position_id="ppA",
            portfolio_id="p-c95",
            position=_opt_pos("opA", c, PositionDirection.LONG, "1"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        portfolio = Portfolio(
            portfolio_id="p-c95",
            name="Isolation Ctx",
            base_currency="USD",
            as_of=_T0,
            assets=(a,),
            standalone_positions=(p,),
        )
        snapshot = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="A", spot_price=Decimal("104")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="cA",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        fk_a = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="A")
        cov = _annualized_cov_spec(
            factors=(fk_a,),
            means=(Decimal("0"),),
            vols=(Decimal("0.20"),),
            corr_rows=((Decimal("1"),),),
        )
        rows = [[Decimal("100") + Decimal(i % 5)] for i in range(25)]
        aligned = _aligned_returns_from_series(factor_keys=(fk_a,), level_rows=rows, end_ts=_T0)
        horizon = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.TRADING_252)

        with localcontext() as caller_ctx:
            caller_ctx.prec = 5
            caller_ctx.rounding = ROUND_DOWN
            caller_ctx.traps[FloatOperation] = True
            caller_ctx.traps[Inexact] = True

            h_res = calculate_portfolio_historical_var_es(
                portfolio,
                market_snapshot=snapshot,
                aligned_returns=aligned,
                config=PortfolioHistoricalVarConfig(
                    confidence_level=Decimal("0.90"), horizon=horizon
                ),
            )
            mc_res = calculate_portfolio_monte_carlo_var_es(
                portfolio,
                market_snapshot=snapshot,
                covariance_spec=cov,
                config=PortfolioMonteCarloConfig(
                    num_paths=100, seed=1, confidence_level=Decimal("0.95"), horizon=horizon
                ),
            )
            _, _, _, es_res, _ = attribute_portfolio_scenario_losses(
                portfolio_id="p-c95",
                base_currency="USD",
                confidence_level=Decimal("0.5"),
                component_losses={
                    (PortfolioComponentKind.ASSET, "A"): ["10.123456789", "20.123456789", "30"],
                },
            )
            assert getcontext().prec == 5

        assert h_res.summary.es_allocation_residual == Decimal("0")
        assert mc_res.summary.es_allocation_residual == Decimal("0")
        assert es_res == Decimal("0")

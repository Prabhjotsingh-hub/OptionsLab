"""Comprehensive tests for Phase 9.4 Portfolio Valuation & Multi-Asset Scenarios."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_DOWN, Decimal, Inexact, getcontext, localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

from core import (
    AssetCategory,
    AssetScenarioShock,
    CurrencyMismatchError,
    CurrencyRateScenarioShock,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    FxRateQuote,
    FxScenarioShock,
    LegMarketContext,
    MarketQuote,
    MissingRiskMarketDataError,
    OptionContract,
    OptionMarkBasis,
    OptionPosition,
    OptionType,
    Portfolio,
    PortfolioAssetMarketInput,
    PortfolioCashBalance,
    PortfolioConsistencyError,
    PortfolioMarketSnapshot,
    PortfolioPosition,
    PortfolioPositionStatus,
    PortfolioResourceLimitError,
    PortfolioScenarioKind,
    PortfolioScenarioSpec,
    PortfolioStrategy,
    PortfolioValuationMethod,
    PositionDirection,
    QuoteConsistencyError,
    RateShockUnit,
    RiskConsistencyError,
    RiskEstimationFlag,
    RiskFactorKey,
    RiskFactorType,
    RiskValidationError,
    ScenarioShockSpec,
    ShockMode,
    Strategy,
    StrategyLeg,
    TradingSessionStatus,
    UnderlyingAsset,
    UnderlyingQuote,
    UnsupportedContractError,
    build_portfolio_scenario_from_factor_shocks,
    calculate_bsm_contract_price,
    calculate_position_greeks,
    calculate_strategy_greeks,
    evaluate_portfolio_scenario,
    evaluate_portfolio_scenario_batch,
    evaluate_strategy_scenario,
    value_portfolio,
)

_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
_T_OPEN = datetime(2026, 1, 15, 10, 0, tzinfo=UTC)
_EXP_1 = date(2026, 6, 30)
_EXP_2 = date(2026, 9, 30)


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
    mult: str = "100",
    exp: date = _EXP_1,
    style: ExerciseStyle = ExerciseStyle.EUROPEAN,
) -> OptionContract:
    return OptionContract(
        contract_id=cid,
        underlying_asset_id=asset_id,
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=style,
        multiplier=Decimal(mult),
        currency=ccy,
    )


def _pos(
    pid: str,
    contract: OptionContract,
    direction: PositionDirection,
    qty: str,
    prem: str,
    cost: str = "0",
) -> OptionPosition:
    return OptionPosition(
        position_id=pid,
        contract=contract,
        direction=direction,
        quantity=Decimal(qty),
        entry_premium=Decimal(prem),
        transaction_cost=Decimal(cost),
        currency=contract.currency,
        created_at=_T_OPEN,
    )


def _build_multi_ccy_book() -> tuple[Portfolio, PortfolioMarketSnapshot, dict[str, OptionContract]]:
    """Construct INR-base multi-asset portfolio with strategy, standalone, and cash."""
    a_nifty = _asset("asset-nifty", "NIFTY", "INR")
    a_spx = _asset("asset-spx", "SPX", "USD")
    a_aapl = _asset("asset-aapl", "AAPL", "USD")

    c_n_24k = _contract("c-n-24k", "asset-nifty", "24000", "INR", OptionType.CALL, mult="50")
    c_n_245k = _contract("c-n-245k", "asset-nifty", "24500", "INR", OptionType.CALL, mult="50")
    c_spx_p = _contract("c-spx-5000p", "asset-spx", "5000", "USD", OptionType.PUT, mult="10")
    c_aapl_c = _contract("c-aapl-200c", "asset-aapl", "200", "USD", OptionType.CALL, mult="100")

    op_n1 = _pos("op-n1", c_n_24k, PositionDirection.LONG, "2", "400", "50")
    op_n2 = _pos("op-n2", c_n_245k, PositionDirection.SHORT, "2", "180", "50")
    strat_nifty = Strategy(
        strategy_id="strat-nifty-bcs",
        name="NIFTY Bull Call",
        created_at=_T_OPEN,
        legs=(
            StrategyLeg.from_position(op_n1),
            StrategyLeg.from_position(op_n2),
        ),
    )
    ps_nifty = PortfolioStrategy(
        portfolio_strategy_id="ps-nifty",
        portfolio_id="port-main",
        strategy=strat_nifty,
        member_positions=(
            PortfolioPosition(
                portfolio_position_id="pp-n1",
                portfolio_id="port-main",
                position=op_n1,
                parent_strategy_id="ps-nifty",
                opened_at=_T_OPEN,
            ),
            PortfolioPosition(
                portfolio_position_id="pp-n2",
                portfolio_id="port-main",
                position=op_n2,
                parent_strategy_id="ps-nifty",
                opened_at=_T_OPEN,
            ),
        ),
        opened_at=_T_OPEN,
    )

    op_spx = _pos("op-spx", c_spx_p, PositionDirection.LONG, "1", "120", "10")
    pp_spx = PortfolioPosition(
        portfolio_position_id="pp-spx",
        portfolio_id="port-main",
        position=op_spx,
        opened_at=_T_OPEN,
    )
    op_aapl = _pos("op-aapl", c_aapl_c, PositionDirection.SHORT, "3", "9", "15")
    pp_aapl = PortfolioPosition(
        portfolio_position_id="pp-aapl",
        portfolio_id="port-main",
        position=op_aapl,
        opened_at=_T_OPEN,
    )

    portfolio = Portfolio(
        portfolio_id="port-main",
        name="Global Multi-Asset Book",
        base_currency="INR",
        as_of=_T0,
        assets=(a_nifty, a_spx, a_aapl),
        standalone_positions=(pp_spx, pp_aapl),
        strategies=(ps_nifty,),
        cash_balances=(
            PortfolioCashBalance(currency="INR", amount=Decimal("250000"), as_of=_T0),
            PortfolioCashBalance(currency="USD", amount=Decimal("10000"), as_of=_T0),
        ),
    )

    snapshot = PortfolioMarketSnapshot(
        valuation_timestamp=_T0,
        asset_inputs=(
            PortfolioAssetMarketInput(asset_id="asset-nifty", spot_price=Decimal("24200")),
            PortfolioAssetMarketInput(asset_id="asset-spx", spot_price=Decimal("5100")),
            PortfolioAssetMarketInput(asset_id="asset-aapl", spot_price=Decimal("195")),
        ),
        leg_contexts=(
            LegMarketContext(
                contract_id="c-n-24k",
                time_to_expiration=Decimal("0.25"),
                risk_free_rate=Decimal("0.065"),
                volatility=Decimal("0.18"),
            ),
            LegMarketContext(
                contract_id="c-n-245k",
                time_to_expiration=Decimal("0.25"),
                risk_free_rate=Decimal("0.065"),
                volatility=Decimal("0.17"),
            ),
            LegMarketContext(
                contract_id="c-spx-5000p",
                time_to_expiration=Decimal("0.50"),
                risk_free_rate=Decimal("0.045"),
                volatility=Decimal("0.20"),
            ),
            LegMarketContext(
                contract_id="c-aapl-200c",
                time_to_expiration=Decimal("0.50"),
                risk_free_rate=Decimal("0.045"),
                volatility=Decimal("0.28"),
            ),
        ),
        fx_quotes=(
            FxRateQuote(
                base_currency="USD",
                quote_currency="INR",
                rate=Decimal("84.00"),
                as_of=_T0,
                source="RBI",
            ),
        ),
    )
    contracts = {
        "c-n-24k": c_n_24k,
        "c-n-245k": c_n_245k,
        "c-spx-5000p": c_spx_p,
        "c-aapl-200c": c_aapl_c,
    }
    return portfolio, snapshot, contracts


class TestPortfolioValuationEngine:
    def test_multi_asset_multi_currency_parity_with_phase4_5_8(self) -> None:
        portfolio, snapshot, contracts = _build_multi_ccy_book()
        res = value_portfolio(portfolio, snapshot)
        val = res.valuation

        assert res.option_mark_basis == OptionMarkBasis.THEORETICAL_BSM
        assert val.active_position_count == 4
        assert val.inactive_position_count == 0
        assert len(res.position_valuations) == 2
        assert len(res.strategy_valuations) == 1
        assert len(val.asset_exposures) == 3
        assert len(val.currency_exposures) == 2

        # Exact Phase 8 StrategyGreeksSummary parity on NIFTY Bull Call Spread
        p_strat = portfolio.active_strategies[0]
        ctx_map = {c.contract_id: c for c in snapshot.leg_contexts}
        p8_greeks = calculate_strategy_greeks(
            p_strat.strategy,
            spot_price=Decimal("24200"),
            leg_contexts={cid: ctx_map[cid] for cid in ("c-n-24k", "c-n-245k")},
        )
        sd = res.strategy_valuations[0]
        assert abs(sd.net_delta_local - p8_greeks.net_delta) < Decimal("1e-26")
        assert abs(sd.net_gamma_local - p8_greeks.net_gamma) < Decimal("1e-26")
        assert abs(sd.net_theta_local - p8_greeks.net_theta) < Decimal("1e-26")
        assert abs(sd.net_vega_local - p8_greeks.net_vega) < Decimal("1e-26")
        assert abs(sd.net_rho_local - p8_greeks.net_rho) < Decimal("1e-26")

        # Exact Phase 4 & Phase 5 parity for short AAPL standalone position
        bsm_aapl = calculate_bsm_contract_price(
            contracts["c-aapl-200c"],
            Decimal("195"),
            Decimal("0.50"),
            Decimal("0.045"),
            Decimal("0.28"),
        )
        grk_aapl = calculate_position_greeks(
            portfolio.active_standalone_positions[0].position
            if portfolio.active_standalone_positions[0].underlying_asset_id == "asset-aapl"
            else portfolio.active_standalone_positions[1].position,
            Decimal("195"),
            Decimal("0.50"),
            Decimal("0.045"),
            Decimal("0.28"),
        )
        pd_aapl = next(p for p in res.position_valuations if p.underlying_asset_id == "asset-aapl")
        # Short 3 contracts * 100 mult -> negative signed value
        expected_mv_loc = Decimal("-300") * bsm_aapl.theoretical_price
        assert abs(pd_aapl.signed_current_market_value_local - expected_mv_loc) < Decimal("1e-24")
        assert pd_aapl.gross_signed_premium_cash_flow_local == Decimal("2700")
        assert pd_aapl.transaction_cost_local == Decimal("15")
        assert pd_aapl.net_initial_cash_flow_local == Decimal("2685")
        assert pd_aapl.delta_local == grk_aapl.delta
        assert pd_aapl.gamma_local == grk_aapl.gamma

        # Multiple assets sharing USD combine cleanly inside PortfolioCurrencyExposure("USD")
        ae_aapl = next(a for a in val.asset_exposures if a.asset_id == "asset-aapl")
        ae_spx = next(a for a in val.asset_exposures if a.asset_id == "asset-spx")
        ce_usd = next(c for c in val.currency_exposures if c.currency == "USD")
        ce_inr = next(c for c in val.currency_exposures if c.currency == "INR")
        assert abs(
            ce_usd.option_market_value_local
            - (ae_aapl.market_value_local + ae_spx.market_value_local)
        ) < Decimal("1e-24")
        assert ce_usd.cash_balance_local == Decimal("10000")
        assert ce_usd.cash_balance_base == Decimal("840000")
        assert ce_usd.fx_delta_base_per_unit_fx == ce_usd.total_exposure_local
        assert ce_inr.fx_delta_base_per_unit_fx == Decimal("0")
        assert ce_inr.fx_one_percent_sensitivity_base == Decimal("0")

        # Concentration shares across active assets sum cleanly to 1
        share_sum = sum(ae.gross_notional_concentration_share for ae in val.asset_exposures)
        assert abs(share_sum - Decimal("1")) < Decimal("1e-25")

    def test_cash_only_observed_quote_expiry_boundary_and_inactive_holdings(self) -> None:
        # 1. Cash-only multi-currency portfolio
        cash_port = Portfolio(
            portfolio_id="p-cash",
            name="Cash Reserve",
            base_currency="USD",
            as_of=_T0,
            assets=(),
            cash_balances=(
                PortfolioCashBalance(currency="USD", amount=Decimal("5000"), as_of=_T0),
                PortfolioCashBalance(currency="EUR", amount=Decimal("2000"), as_of=_T0),
            ),
        )
        snap_cash = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            fx_quotes=(
                FxRateQuote(
                    base_currency="EUR",
                    quote_currency="USD",
                    rate=Decimal("1.10"),
                    as_of=_T0,
                    source="ECB",
                ),
            ),
        )
        val_cash = value_portfolio(cash_port, snap_cash)
        assert val_cash.valuation.option_market_value_base == Decimal("0")
        assert val_cash.valuation.cash_balance_base == Decimal("7200")
        assert val_cash.valuation.total_equity_base == Decimal("7200")

        # Missing FX quote for foreign cash must raise MissingRiskMarketDataError
        snap_no_fx = PortfolioMarketSnapshot(valuation_timestamp=_T0)
        with pytest.raises(MissingRiskMarketDataError, match=r"Missing FxRateQuote"):
            value_portfolio(cash_port, snap_no_fx)

        # 2. Observed market quotes vs theoretical BSM + Inactive settled & active expiry (T == 0)
        spy = _asset("asset-spy", "SPY", "USD")
        c_open = _contract("c-open", "asset-spy", "100", "USD", OptionType.CALL, mult="10")
        c_exp = _contract("c-exp", "asset-spy", "95", "USD", OptionType.CALL, mult="10")
        op_open = _pos("op-open", c_open, PositionDirection.LONG, "2", "4.00", "5.00")
        op_exp = _pos("op-exp", c_exp, PositionDirection.LONG, "1", "3.00", "2.00")
        pp_open = PortfolioPosition(
            portfolio_position_id="pp-open",
            portfolio_id="p-mixed",
            position=op_open,
            opened_at=_T_OPEN,
        )
        pp_exp = PortfolioPosition(
            portfolio_position_id="pp-exp",
            portfolio_id="p-mixed",
            position=op_exp,
            lifecycle_status=PortfolioPositionStatus.EXPIRED,
            opened_at=_T_OPEN,
            closed_at=_T0,
        )
        p_mixed = Portfolio(
            portfolio_id="p-mixed",
            name="Mixed Lifecycle",
            base_currency="USD",
            as_of=_T0,
            assets=(spy,),
            standalone_positions=(pp_open, pp_exp),
        )
        uq_spy = UnderlyingQuote(
            asset=spy,
            quote=MarketQuote(
                instrument_id="asset-spy",
                bid=Decimal("104.5"),
                ask=Decimal("105.5"),
                quote_timestamp=_T0,
                source="CBOE",
                currency="USD",
            ),
            session_status=TradingSessionStatus.REGULAR,
            latency_class=DataLatencyClass.REAL_TIME,
            retrieved_at=_T0,
        )
        mq_opt = MarketQuote(
            instrument_id="c-open",
            bid=Decimal("9.80"),
            ask=Decimal("10.20"),
            quote_timestamp=_T0,
            source="CBOE",
            currency="USD",
        )
        snap_obs = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="asset-spy", underlying_quote=uq_spy),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c-open",
                    time_to_expiration=Decimal("0"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
            option_market_quotes=(mq_opt,),
            settlement_spot_prices=(
                PortfolioAssetMarketInput(asset_id="asset-spy", spot_price=Decimal("102")),
            ),
            use_observed_option_quotes=True,
        )
        res_obs = value_portfolio(p_mixed, snap_obs)
        assert res_obs.option_mark_basis == OptionMarkBasis.OBSERVED_MARKET_QUOTE
        assert res_obs.valuation.active_position_count == 1
        assert res_obs.valuation.inactive_position_count == 1
        pd = res_obs.position_valuations[0]
        # Spot mid = 105 -> expiry intrinsic = 5; option quote mid = 10.00 -> MTM = 20 * 10 = 200
        assert pd.unit_current_mark == Decimal("10.00")
        assert pd.unit_theoretical_value == Decimal("5.00")
        assert pd.signed_current_market_value_local == Decimal("200.00")
        assert pd.signed_expiry_payoff_local == Decimal("100.00")
        assert pd.net_initial_cash_flow_local == Decimal("-85.00")
        assert pd.unrealized_pnl_local == Decimal("115.00")
        # Inactive expired position excluded from active MTM yet settled payoff is audited
        inact = res_obs.inactive_holdings[0]
        assert inact.included_in_active_mtm is False
        assert inact.realized_settlement_payoff_local == Decimal("70.00")
        assert inact.realized_total_pnl_local == Decimal("38.00")

        # Exact T==0 with S == K raises RiskValidationError for undefined expiry ATM Greeks
        snap_atm_kink = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="asset-spy", spot_price=Decimal("100")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c-open",
                    time_to_expiration=Decimal("0"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        with pytest.raises(RiskValidationError, match=r"strike kink"):
            value_portfolio(p_mixed, snap_atm_kink)

    def test_fx_quality_age_reversed_direction_and_contract_rejections(self) -> None:
        portfolio, snapshot, _ = _build_multi_ccy_book()

        # Reversed FX direction (INR/USD when portfolio base is INR)
        snap_rev_fx = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=snapshot.asset_inputs,
            leg_contexts=snapshot.leg_contexts,
            fx_quotes=(
                FxRateQuote(
                    base_currency="INR",
                    quote_currency="USD",
                    rate=Decimal("0.012"),
                    as_of=_T0,
                    source="RBI",
                ),
            ),
        )
        with pytest.raises(CurrencyMismatchError, match=r"inverted FX"):
            value_portfolio(portfolio, snap_rev_fx)

        # Stale FX rejected when allow_stale_inputs=False, accepted with flag when True
        snap_stale_fx = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=snapshot.asset_inputs,
            leg_contexts=snapshot.leg_contexts,
            fx_quotes=(
                FxRateQuote(
                    base_currency="USD",
                    quote_currency="INR",
                    rate=Decimal("84.00"),
                    as_of=_T0 - timedelta(seconds=10),
                    quality_status=DataQualityStatus.STALE,
                    source="RBI",
                ),
            ),
            allow_stale_inputs=False,
        )
        with pytest.raises(QuoteConsistencyError, match=r"STALE"):
            value_portfolio(portfolio, snap_stale_fx)

        snap_stale_ok = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=snapshot.asset_inputs,
            leg_contexts=snapshot.leg_contexts,
            fx_quotes=snap_stale_fx.fx_quotes,
            allow_stale_inputs=True,
            max_quote_age_seconds=Decimal("5"),
        )
        with pytest.raises(QuoteConsistencyError, match=r"max_quote_age_seconds"):
            value_portfolio(portfolio, snap_stale_ok)

        snap_stale_within = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=snapshot.asset_inputs,
            leg_contexts=snapshot.leg_contexts,
            fx_quotes=snap_stale_fx.fx_quotes,
            allow_stale_inputs=True,
            max_quote_age_seconds=Decimal("30"),
        )
        val_ok = value_portfolio(portfolio, snap_stale_within)
        assert RiskEstimationFlag.STALE_INPUT_ALLOWED in val_ok.valuation.estimation_flags

        # American contract in active book rejected cleanly
        spy = _asset("asset-spy", "SPY", "USD")
        c_amer = _contract("c-amer", "asset-spy", "100", "USD", style=ExerciseStyle.AMERICAN)
        p_amer = Portfolio(
            portfolio_id="p-amer",
            name="American Rejection",
            base_currency="USD",
            as_of=_T0,
            assets=(spy,),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp-a",
                    portfolio_id="p-amer",
                    position=_pos("op-a", c_amer, PositionDirection.LONG, "1", "5"),
                    opened_at=_T_OPEN,
                ),
            ),
        )
        snap_amer = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="asset-spy", spot_price=Decimal("100")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c-amer",
                    time_to_expiration=Decimal("0.25"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        with pytest.raises(UnsupportedContractError):
            value_portfolio(p_amer, snap_amer)


class TestPortfolioScenarioAggregation:
    def test_exact_fx_cross_term_and_multi_asset_full_revaluation(self) -> None:
        portfolio, snapshot, _ = _build_multi_ccy_book()
        base_val = value_portfolio(portfolio, snapshot)

        # Opposing shocks + IV spike + USD rate cut bps + INR/USD FX appreciation
        scen = PortfolioScenarioSpec(
            scenario_id="sc-cross-asset",
            scenario_kind=PortfolioScenarioKind.HYPOTHETICAL_STRESS,
            has_statistical_probability=False,
            valuation_method=PortfolioValuationMethod.FULL_REVALUATION,
            horizon_calendar_days=Decimal("5"),
            asset_shocks=(
                AssetScenarioShock(
                    asset_id="asset-nifty",
                    spot_shock_value=Decimal("-0.08"),
                    spot_shock_mode=ShockMode.RELATIVE,
                    vol_shock_value=Decimal("0.05"),
                    vol_shock_mode=ShockMode.ABSOLUTE,
                ),
                AssetScenarioShock(
                    asset_id="asset-spx",
                    spot_shock_value=Decimal("150"),
                    spot_shock_mode=ShockMode.ABSOLUTE,
                    vol_shock_value=Decimal("0.04"),
                    vol_shock_mode=ShockMode.ABSOLUTE,
                ),
                AssetScenarioShock(
                    asset_id="asset-aapl",
                    spot_shock_value=Decimal("0.10"),
                    spot_shock_mode=ShockMode.RELATIVE,
                    vol_shock_value=Decimal("-0.10"),
                    vol_shock_mode=ShockMode.RELATIVE,
                ),
            ),
            rate_shocks=(
                CurrencyRateScenarioShock(
                    currency="USD",
                    rate_shock_value=Decimal("-50"),
                    rate_shock_unit=RateShockUnit.BASIS_POINTS,
                ),
            ),
            fx_shocks=(
                FxScenarioShock(
                    currency="USD",
                    fx_shock_value=Decimal("0.05"),  # 84 -> 88.2 INR/USD
                    fx_shock_mode=ShockMode.RELATIVE,
                ),
            ),
            liquidity_slippage_penalty_base=Decimal("1500"),
        )
        ev = evaluate_portfolio_scenario(portfolio, snapshot, scen, baseline_valuation=base_val)
        sr = ev.scenario_result
        assert ev.valuation_method == PortfolioValuationMethod.FULL_REVALUATION
        assert sr.has_statistical_probability is False
        assert sr.baseline_total_equity_base == base_val.valuation.total_equity_base

        # Exact FX cross term non-zero and satisfies local + fx_trans + fx_cross == portfolio_mtm
        assert sr.fx_mtm_cross_pnl_base != Decimal("0")
        with localcontext() as hi_ctx:
            hi_ctx.prec = 60
            decomp_sum = (
                sr.local_mtm_pnl_in_base + sr.fx_translation_pnl_base + sr.fx_mtm_cross_pnl_base
            )
            assert abs(decomp_sum - sr.portfolio_mtm_pnl_base) < Decimal("1e-22")
        assert sr.total_stressed_pnl_base == sr.portfolio_mtm_pnl_base - Decimal("1500")

        # Verify strategy leg scenario parity against Phase 8 evaluate_strategy_scenario directly!
        p_strat = portfolio.active_strategies[0]
        p8_scen = evaluate_strategy_scenario(
            p_strat.strategy,
            spot_price=Decimal("24200"),
            leg_contexts={
                c.contract_id: c for c in snapshot.leg_contexts if c.contract_id.startswith("c-n-")
            },
            shock=ScenarioShockSpec(
                scenario_id="p8-nifty",
                spot_shock_value=Decimal("-0.08"),
                spot_shock_mode=ShockMode.RELATIVE,
                vol_shock_value=Decimal("0.05"),
                vol_shock_mode=ShockMode.ABSOLUTE,
                horizon_calendar_days=Decimal("5"),
            ),
            include_taylor_attribution=False,
        )
        st_out = ev.strategy_outcomes[0]
        assert abs(st_out.shocked_value_local - p8_scen.shocked_theoretical_value) < Decimal(
            "1e-23"
        )
        assert abs(st_out.local_pnl - p8_scen.mark_to_model_pnl) < Decimal("1e-23")

        # USD Currency outcome includes 10,000 USD cash in FX translation P&L: dFX * (opt0 + 10000)
        usd_out = next(c for c in ev.currency_outcomes if c.currency == "USD")
        expected_usd_fx_tr = Decimal("4.20") * (usd_out.option_baseline_local + Decimal("10000"))
        assert abs(usd_out.fx_translation_pnl_base - expected_usd_fx_tr) < Decimal("1e-22")

    def test_zero_shock_taylor_vs_full_expiry_and_phase93_bridge(self) -> None:
        portfolio, snapshot, _ = _build_multi_ccy_book()

        # 1. Zero shock produces identically 0 P&L
        zero_scen = PortfolioScenarioSpec(scenario_id="zero-shock")
        ev_zero = evaluate_portfolio_scenario(portfolio, snapshot, zero_scen)
        assert ev_zero.scenario_result.portfolio_mtm_pnl_base == Decimal("0")
        assert ev_zero.scenario_result.local_mtm_pnl_in_base == Decimal("0")
        assert ev_zero.scenario_result.fx_translation_pnl_base == Decimal("0")
        assert ev_zero.scenario_result.fx_mtm_cross_pnl_base == Decimal("0")

        # 2. Full Revaluation vs Approximate Taylor distinction
        big_spot = PortfolioScenarioSpec(
            scenario_id="big-full",
            valuation_method=PortfolioValuationMethod.FULL_REVALUATION,
            asset_shocks=(
                AssetScenarioShock(
                    asset_id="asset-nifty",
                    spot_shock_value=Decimal("0.15"),
                    spot_shock_mode=ShockMode.RELATIVE,
                ),
            ),
        )
        big_taylor = PortfolioScenarioSpec(
            scenario_id="big-taylor",
            valuation_method=PortfolioValuationMethod.APPROXIMATE_TAYLOR,
            asset_shocks=big_spot.asset_shocks,
        )
        ev_full = evaluate_portfolio_scenario(portfolio, snapshot, big_spot)
        ev_tay = evaluate_portfolio_scenario(portfolio, snapshot, big_taylor)
        assert ev_tay.valuation_method == PortfolioValuationMethod.APPROXIMATE_TAYLOR
        assert RiskEstimationFlag.TAYLOR_CROSS_TERMS_OMITTED in ev_tay.estimation_flags
        assert ev_tay.omitted_cross_terms
        assert ev_tay.approximation_note is not None
        assert (
            ev_full.scenario_result.portfolio_mtm_pnl_base
            != ev_tay.scenario_result.portfolio_mtm_pnl_base
        )

        # 3. Exact horizon T == 0.25 (91.25 days) settles NIFTY options while SPY continues
        settle_scen = PortfolioScenarioSpec(
            scenario_id="nifty-exp-boundary",
            horizon_calendar_days=Decimal("91.25"),
            asset_shocks=(
                AssetScenarioShock(
                    asset_id="asset-nifty",
                    spot_shock_value=Decimal("100"),
                    spot_shock_mode=ShockMode.ABSOLUTE,
                ),
            ),
        )
        ev_settle = evaluate_portfolio_scenario(portfolio, snapshot, settle_scen)
        assert RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in ev_settle.estimation_flags
        # NIFTY bull spread at S = 24300 has C(24000) intrinsic = 300, C(24500)=0 -> 30000
        assert ev_settle.strategy_outcomes[0].shocked_value_local == Decimal("30000")
        assert all(lo.settled_at_expiry for lo in ev_settle.strategy_outcomes[0].leg_outcomes)

        # Past shortest leg expiry (92 days > 91.25) raises RiskConsistencyError
        with pytest.raises(RiskConsistencyError, match=r"exceeds contract"):
            evaluate_portfolio_scenario(
                portfolio,
                snapshot,
                PortfolioScenarioSpec(scenario_id="past-exp", horizon_calendar_days=Decimal("92")),
            )

        # 4. Phase 9.3 RiskFactorKey shock mapping bridge
        f_shocks = {
            RiskFactorKey(
                factor_type=RiskFactorType.SPOT_LOG_RETURN,
                target_id="asset-nifty",
                quote_currency="INR",
            ): Decimal("0.05"),
            RiskFactorKey(
                factor_type=RiskFactorType.IMPLIED_VOL_CHANGE,
                target_id="asset-nifty",
            ): Decimal("0.03"),
            RiskFactorKey(
                factor_type=RiskFactorType.INTEREST_RATE_CHANGE,
                target_id="USD",
            ): Decimal("-0.0025"),
            RiskFactorKey(
                factor_type=RiskFactorType.FX_LOG_RETURN,
                target_id="USD",
                quote_currency="INR",
            ): Decimal("0.02"),
        }
        bridged_spec = build_portfolio_scenario_from_factor_shocks(
            portfolio, scenario_id="rf-bridge", factor_shocks=f_shocks
        )
        ev_bridge = evaluate_portfolio_scenario(portfolio, snapshot, bridged_spec)
        # Verify shocked spot == S0 * exp(0.05) up to 28-digit rounding
        ae_nifty_out = next(a for a in ev_bridge.asset_outcomes if a.asset_id == "asset-nifty")
        assert abs(ae_nifty_out.shocked_spot - Decimal("24200") * Decimal("0.05").exp()) < Decimal(
            "1e-22"
        )

        # Mismatched FX quote_currency rejected by bridge
        with pytest.raises(CurrencyMismatchError, match=r"does not match portfolio base_currency"):
            build_portfolio_scenario_from_factor_shocks(
                portfolio,
                scenario_id="bad-fx",
                factor_shocks={
                    RiskFactorKey(
                        factor_type=RiskFactorType.FX_LOG_RETURN,
                        target_id="USD",
                        quote_currency="EUR",
                    ): Decimal("0.01")
                },
            )

        # Batch deterministic ordering & resource limit rejection
        batch = evaluate_portfolio_scenario_batch(portfolio, snapshot, [zero_scen, big_spot])
        assert [b.scenario_result.scenario_id for b in batch] == ["zero-shock", "big-full"]
        with pytest.raises(PortfolioResourceLimitError, match=r"MAX_PORTFOLIO_SCENARIO_POINTS"):
            evaluate_portfolio_scenario_batch(portfolio, snapshot, [zero_scen] * 1001)

        # Shocking base_currency FX disallowed
        with pytest.raises(
            PortfolioConsistencyError, match=r"cannot apply FX shock to portfolio base_currency"
        ):
            evaluate_portfolio_scenario(
                portfolio,
                snapshot,
                PortfolioScenarioSpec(
                    scenario_id="shock-base-fx",
                    fx_shocks=(FxScenarioShock(currency="INR", fx_shock_value=Decimal("0.01")),),
                ),
            )


class TestPhase94ArchitectureAndDecimalIsolation:
    def test_pure_decimal_ast_and_zero_float_or_forbidden_imports(self) -> None:
        files = [
            _ROOT / "core" / "models" / "portfolio_valuation.py",
            _ROOT / "core" / "portfolio_risk.py",
        ]
        forbidden = {
            "numpy",
            "scipy",
            "pandas",
            "market_data",
            "config",
            "app",
            "streamlit",
            "sqlalchemy",
        }
        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == "float":
                        pytest.fail(f"Forbidden float() call in {path}")
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "ln":
                        pytest.fail(f"Forbidden .ln() call in {path}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden

    def test_caller_decimal_context_isolated_under_strict_traps(self) -> None:
        portfolio, snapshot, _ = _build_multi_ccy_book()
        with localcontext() as ctx:
            ctx.prec = 9
            ctx.rounding = ROUND_DOWN
            ctx.traps[Inexact] = True

            before = (getcontext().prec, getcontext().rounding, getcontext().traps[Inexact])
            res = value_portfolio(portfolio, snapshot)
            evaluate_portfolio_scenario(
                portfolio,
                snapshot,
                PortfolioScenarioSpec(
                    scenario_id="iso-test",
                    asset_shocks=(
                        AssetScenarioShock(
                            asset_id="asset-nifty", spot_shock_value=Decimal("-0.05")
                        ),
                    ),
                    fx_shocks=(FxScenarioShock(currency="USD", fx_shock_value=Decimal("0.03")),),
                ),
                baseline_valuation=res,
            )
            after = (getcontext().prec, getcontext().rounding, getcontext().traps[Inexact])
            assert after == before

        with pytest.raises(ValidationError):
            PortfolioAssetMarketInput(
                asset_id="asset-nifty",
                spot_price=24200.5,  # type: ignore[arg-type]
            )

    def test_audit_edge_cases_closing_lifecycle_shared_contract_and_negative_shocks(
        self,
    ) -> None:
        # 1. CLOSING parent strategy with OPEN member legs rejected explicitly (no silent omission)
        spy = _asset("asset-spy", "SPY", "USD")
        c100 = _contract("c-100", "asset-spy", "100", "USD", mult="10")
        op1 = _pos("op-1", c100, PositionDirection.LONG, "1", "5")
        strat_closing = Strategy(
            strategy_id="s-closing",
            name="Closing Single",
            created_at=_T_OPEN,
            legs=(StrategyLeg.from_position(op1),),
        )
        ps_closing = PortfolioStrategy(
            portfolio_strategy_id="ps-closing",
            portfolio_id="p-close",
            strategy=strat_closing,
            lifecycle_status=PortfolioPositionStatus.CLOSING,
            member_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp-open-child",
                    portfolio_id="p-close",
                    position=op1,
                    parent_strategy_id="ps-closing",
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
            opened_at=_T_OPEN,
        )
        p_close = Portfolio(
            portfolio_id="p-close",
            name="Ambiguous Closing",
            base_currency="USD",
            as_of=_T0,
            assets=(spy,),
            strategies=(ps_closing,),
        )
        with pytest.raises(PortfolioConsistencyError, match=r"while containing OPEN member"):
            value_portfolio(
                p_close,
                PortfolioMarketSnapshot(valuation_timestamp=_T0),
            )

        # 2. Two independent standalone lots sharing identical contract_id + EXERCISED/ASSIGNED
        op_lot_a = _pos("op-lot-a", c100, PositionDirection.LONG, "2", "4.00", "1.00")
        op_lot_b = _pos("op-lot-b", c100, PositionDirection.LONG, "3", "5.00", "1.50")
        op_assigned = _pos("op-asg", c100, PositionDirection.SHORT, "1", "3.00", "1.00")
        p_lots = Portfolio(
            portfolio_id="p-lots",
            name="Shared Contract Lots",
            base_currency="USD",
            as_of=_T0,
            assets=(spy,),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp-lot-a",
                    portfolio_id="p-lots",
                    position=op_lot_a,
                    opened_at=_T_OPEN,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp-lot-b",
                    portfolio_id="p-lots",
                    position=op_lot_b,
                    opened_at=_T_OPEN,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp-asg",
                    portfolio_id="p-lots",
                    position=op_assigned,
                    lifecycle_status=PortfolioPositionStatus.ASSIGNED,
                    opened_at=_T_OPEN,
                    closed_at=_T0,
                ),
            ),
        )
        snap_lots = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="asset-spy", spot_price=Decimal("105")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c-100",
                    time_to_expiration=Decimal("0.25"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
            settlement_spot_prices=(
                PortfolioAssetMarketInput(asset_id="asset-spy", spot_price=Decimal("104")),
            ),
        )
        val_lots = value_portfolio(p_lots, snap_lots)
        assert val_lots.valuation.active_position_count == 2
        assert val_lots.valuation.inactive_position_count == 1
        assert val_lots.inactive_holdings[0].lifecycle_status == PortfolioPositionStatus.ASSIGNED
        assert val_lots.inactive_holdings[0].realized_settlement_payoff_local == Decimal("-40")

        # 3. Non-positive shocked spot and negative shocked volatility rejected cleanly
        with pytest.raises(RiskValidationError, match=r"non-positive shocked spot"):
            evaluate_portfolio_scenario(
                p_lots,
                snap_lots,
                PortfolioScenarioSpec(
                    scenario_id="neg-spot",
                    asset_shocks=(
                        AssetScenarioShock(
                            asset_id="asset-spy",
                            spot_shock_value=Decimal("-110"),
                            spot_shock_mode=ShockMode.ABSOLUTE,
                        ),
                    ),
                ),
                baseline_valuation=val_lots,
            )
        with pytest.raises(RiskValidationError, match=r"negative volatility"):
            evaluate_portfolio_scenario(
                p_lots,
                snap_lots,
                PortfolioScenarioSpec(
                    scenario_id="neg-vol",
                    asset_shocks=(
                        AssetScenarioShock(
                            asset_id="asset-spy",
                            vol_shock_value=Decimal("-0.25"),
                            vol_shock_mode=ShockMode.ABSOLUTE,
                        ),
                    ),
                ),
                baseline_valuation=val_lots,
            )

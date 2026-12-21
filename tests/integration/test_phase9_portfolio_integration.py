"""End-to-End Integration, Public API Parity & Mathematical Oracle Verification for Phase 9."""

from __future__ import annotations

import ast
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import (
    ROUND_DOWN,
    Context,
    Decimal,
    FloatOperation,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path

import pytest

import core
import core.enums as core_enums
import core.models as core_models
import market_data
from core import (
    AlignedFactorReturns,
    AlignmentDiagnostics,
    AlignmentPolicy,
    AssetCategory,
    BarInterval,
    CalculationAssumptions,
    CovarianceConfig,
    CovarianceDiagnostics,
    CovarianceEstimatorKind,
    CovarianceMatrixSpec,
    CurrencyMismatchError,
    EmpiricalQuantileMethod,
    ExerciseStyle,
    FxRateQuote,
    HistoricalOHLCVSeries,
    HistoricalReplayCoverage,
    HorizonDayCount,
    LegMarketContext,
    OHLCVBar,
    OptionContract,
    OptionPosition,
    OptionType,
    Portfolio,
    PortfolioAssetMarketInput,
    PortfolioAttributionConfig,
    PortfolioCashBalance,
    PortfolioComponentKind,
    PortfolioConsistencyError,
    PortfolioFactorDriftOverride,
    PortfolioHistoricalVarConfig,
    PortfolioMarketSnapshot,
    PortfolioMonteCarloConfig,
    PortfolioParametricVarConfig,
    PortfolioPosition,
    PortfolioPositionStatus,
    PortfolioRiskRunResult,
    PortfolioScenarioEvaluation,
    PortfolioScenarioSpec,
    PortfolioStrategy,
    PortfolioStressScenario,
    PositionDirection,
    ReverseStressStatus,
    RiskConsistencyError,
    RiskFactorKey,
    RiskFactorType,
    RiskHorizon,
    ShockMode,
    Strategy,
    StrategyLeg,
    StressFactorShock,
    StressScenarioAssumptions,
    StressScenarioCategory,
    UnderlyingAsset,
    build_historical_crisis_scenario_from_returns,
    build_portfolio_scenario_from_factor_shocks,
    calculate_portfolio_historical_var_es,
    calculate_portfolio_monte_carlo_var_es,
    calculate_portfolio_parametric_delta_normal_var_es,
    compute_pivoted_cholesky,
    estimate_covariance_matrix,
    evaluate_portfolio_scenario,
    evaluate_portfolio_stress_batch,
    evaluate_portfolio_stress_scenario,
    evaluate_portfolio_stress_sensitivity,
    find_reverse_stress_scenario,
    validate_covariance_matrix,
    value_portfolio,
)
from core.models.portfolio_valuation import FxScenarioShock
from market_data import align_market_data_risk_factors

_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
_T_OPEN = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
_EXP_NEAR = date(2026, 4, 15)  # T = 0.20 yr (73 calendar days)
_EXP_FAR = date(2026, 8, 1)


def _asset(asset_id: str, symbol: str, ccy: str) -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id=asset_id,
        symbol=symbol,
        display_name=f"{symbol} Index",
        category=AssetCategory.INDEX,
        currency=ccy,
    )


def _contract(
    cid: str,
    asset_id: str,
    strike: str,
    ccy: str,
    opt_type: OptionType,
    mult: str,
    exp: date,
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
    prem: str,
    tx_cost: str = "0",
) -> OptionPosition:
    return OptionPosition(
        position_id=pid,
        contract=contract,
        direction=direction,
        quantity=Decimal(qty),
        entry_premium=Decimal(prem),
        transaction_cost=Decimal(tx_cost),
        currency=contract.currency,
        created_at=_T_OPEN,
    )


def _build_full_e2e_artifacts() -> tuple[
    Portfolio,
    PortfolioMarketSnapshot,
    HistoricalOHLCVSeries,
    HistoricalOHLCVSeries,
    tuple[FxRateQuote, ...],
]:
    """Construct multi-asset, multi-currency, mixed-strategy, hedged, expiry-sensitive portfolio."""
    spx = _asset("SPX", "SPX", "USD")
    nifty = _asset("NIFTY", "NIFTY", "INR")

    c_spx_call = _contract("SPX_C_5000", "SPX", "5000", "USD", OptionType.CALL, "10", _EXP_NEAR)
    c_spx_put = _contract("SPX_P_4950", "SPX", "4950", "USD", OptionType.PUT, "10", _EXP_FAR)
    c_nif_long = _contract(
        "NIFTY_C_22000", "NIFTY", "22000", "INR", OptionType.CALL, "25", _EXP_FAR
    )
    c_nif_short = _contract(
        "NIFTY_C_22500", "NIFTY", "22500", "INR", OptionType.CALL, "25", _EXP_FAR
    )
    c_spx_closed = _contract(
        "SPX_C_4800_OLD", "SPX", "4800", "USD", OptionType.CALL, "10", _EXP_NEAR
    )

    p_spx_call = PortfolioPosition(
        portfolio_position_id="pp_spx_call",
        portfolio_id="pf_e2e_phase9",
        position=_opt_pos("op_spx_call", c_spx_call, PositionDirection.LONG, "2", "180.00", "25"),
        lifecycle_status=PortfolioPositionStatus.OPEN,
        opened_at=_T_OPEN,
    )
    # Protective OTM/ATM USD Put acting as downside SPX hedge
    p_spx_hedge = PortfolioPosition(
        portfolio_position_id="pp_spx_hedge_put",
        portfolio_id="pf_e2e_phase9",
        position=_opt_pos("op_spx_put", c_spx_put, PositionDirection.LONG, "2", "140.00", "20"),
        lifecycle_status=PortfolioPositionStatus.OPEN,
        opened_at=_T_OPEN,
    )
    p_closed = PortfolioPosition(
        portfolio_position_id="pp_spx_expired",
        portfolio_id="pf_e2e_phase9",
        position=_opt_pos("op_spx_exp", c_spx_closed, PositionDirection.LONG, "1", "210.00", "10"),
        lifecycle_status=PortfolioPositionStatus.EXPIRED,
        opened_at=_T_OPEN,
        closed_at=_T0 - timedelta(days=1),
    )

    strat = Strategy(
        strategy_id="st_nif_bull",
        name="NIFTY Bull Call Spread",
        legs=(
            StrategyLeg(
                contract=c_nif_long,
                direction=PositionDirection.LONG,
                quantity=Decimal("1"),
                entry_premium=Decimal("520.00"),
                transaction_cost=Decimal("50"),
            ),
            StrategyLeg(
                contract=c_nif_short,
                direction=PositionDirection.SHORT,
                quantity=Decimal("1"),
                entry_premium=Decimal("260.00"),
                transaction_cost=Decimal("50"),
            ),
        ),
        created_at=_T_OPEN,
    )
    p_strat = PortfolioStrategy(
        portfolio_strategy_id="ps_nif_bull",
        portfolio_id="pf_e2e_phase9",
        strategy=strat,
        member_positions=(
            PortfolioPosition(
                portfolio_position_id="pp_nif_l",
                portfolio_id="pf_e2e_phase9",
                position=_opt_pos(
                    "op_nif_l", c_nif_long, PositionDirection.LONG, "1", "520.00", "50"
                ),
                parent_strategy_id="ps_nif_bull",
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=_T_OPEN,
            ),
            PortfolioPosition(
                portfolio_position_id="pp_nif_s",
                portfolio_id="pf_e2e_phase9",
                position=_opt_pos(
                    "op_nif_s", c_nif_short, PositionDirection.SHORT, "1", "260.00", "50"
                ),
                parent_strategy_id="ps_nif_bull",
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=_T_OPEN,
            ),
        ),
        opened_at=_T_OPEN,
    )

    portfolio = Portfolio(
        portfolio_id="pf_e2e_phase9",
        name="Phase 9 Complete Global Book",
        base_currency="INR",
        as_of=_T0,
        assets=(spx, nifty),
        standalone_positions=(p_spx_call, p_spx_hedge, p_closed),
        strategies=(p_strat,),
        cash_balances=(
            PortfolioCashBalance(currency="INR", amount=Decimal("150000.00"), as_of=_T0),
            PortfolioCashBalance(currency="USD", amount=Decimal("3000.00"), as_of=_T0),
        ),
    )

    snapshot = PortfolioMarketSnapshot(
        valuation_timestamp=_T0,
        asset_inputs=(
            PortfolioAssetMarketInput(asset_id="SPX", spot_price=Decimal("5040")),
            PortfolioAssetMarketInput(asset_id="NIFTY", spot_price=Decimal("22150")),
        ),
        leg_contexts=(
            LegMarketContext(
                contract_id="SPX_C_5000",
                time_to_expiration=Decimal("0.20"),  # 73 days
                risk_free_rate=Decimal("0.045"),
                volatility=Decimal("0.20"),
            ),
            LegMarketContext(
                contract_id="SPX_P_4950",
                time_to_expiration=Decimal("0.50"),
                risk_free_rate=Decimal("0.045"),
                volatility=Decimal("0.22"),
            ),
            LegMarketContext(
                contract_id="NIFTY_C_22000",
                time_to_expiration=Decimal("0.50"),
                risk_free_rate=Decimal("0.065"),
                volatility=Decimal("0.17"),
            ),
            LegMarketContext(
                contract_id="NIFTY_C_22500",
                time_to_expiration=Decimal("0.50"),
                risk_free_rate=Decimal("0.065"),
                volatility=Decimal("0.16"),
            ),
        ),
        fx_quotes=(
            FxRateQuote(
                base_currency="USD",
                quote_currency="INR",
                rate=Decimal("84.00"),
                as_of=_T0,
                source="e2e-fx",
            ),
        ),
    )

    # 16 daily observations (15 daily returns >= max(K=3 + 5 = 8, min_observations=12))
    spx_closes = [
        "4920",
        "4960",
        "4890",
        "4840",
        "4910",
        "4980",
        "5020",
        "4950",
        "4880",
        "4940",
        "5010",
        "5060",
        "4990",
        "5030",
        "5005",
        "5040",
    ]
    nif_closes = [
        "21800",
        "21950",
        "21720",
        "21600",
        "21850",
        "22010",
        "22140",
        "21980",
        "21790",
        "21960",
        "22090",
        "22210",
        "22050",
        "22130",
        "22090",
        "22150",
    ]
    fx_rates_hist = [
        "83.40",
        "83.25",
        "83.60",
        "83.85",
        "83.55",
        "83.35",
        "83.45",
        "83.75",
        "84.10",
        "83.90",
        "83.70",
        "83.65",
        "83.95",
        "83.88",
        "84.05",
        "84.00",
    ]
    n_obs = len(spx_closes)
    dates = [_T0 - timedelta(days=n_obs - 1 - i) for i in range(n_obs)]

    def _make_ohlcv(asset: UnderlyingAsset, closes: list[str]) -> HistoricalOHLCVSeries:
        bars = tuple(
            OHLCVBar(
                instrument_id=asset.symbol,
                bar_timestamp=dates[i],
                interval=BarInterval.ONE_DAY,
                open=Decimal(closes[i]),
                high=Decimal(closes[i]),
                low=Decimal(closes[i]),
                close=Decimal(closes[i]),
                adjusted_close=Decimal(closes[i]),
                volume=Decimal("1000"),
                currency=asset.currency,
                source="e2e-hist",
            )
            for i in range(n_obs)
        )
        return HistoricalOHLCVSeries(
            asset=asset,
            interval=BarInterval.ONE_DAY,
            bars=bars,
            source="e2e-hist",
            retrieved_at=_T0,
        )

    fx_quotes_hist = tuple(
        FxRateQuote(
            base_currency="USD",
            quote_currency="INR",
            rate=Decimal(fx_rates_hist[i]),
            as_of=dates[i],
            source="e2e-fx",
        )
        for i in range(n_obs)
    )
    return (
        portfolio,
        snapshot,
        _make_ohlcv(spx, spx_closes),
        _make_ohlcv(nifty, nif_closes),
        fx_quotes_hist,
    )


class TestPhase9EndToEndPipelineAndExports:
    """Full Phase 9.1-9.6 workflow integration, export parity, isolation, and serialization."""

    def test_complete_phase9_workflow_market_data_to_stress(self) -> None:
        pf, snap, ohlcv_spx, ohlcv_nif, fx_hist = _build_full_e2e_artifacts()

        # 1. Market data alignment -> AlignedFactorReturns
        aligned = align_market_data_risk_factors(
            ohlcv_series=(ohlcv_spx, ohlcv_nif),
            fx_quote_series=(fx_hist,),
            portfolio_base_currency="INR",
            use_adjusted_close=True,
            policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
        )
        assert len(aligned.factors) == 3
        assert len(aligned.returns_by_period) == 15

        # 2. Covariance estimation + Jacobi spectral audit + Cholesky factorization
        cov_spec = estimate_covariance_matrix(
            aligned,
            CovarianceConfig(
                estimator=CovarianceEstimatorKind.SAMPLE_UNBIASED,
                min_observations=12,
                validate_spectrum=True,
            ),
        )
        validated_cov = validate_covariance_matrix(cov_spec, validate_spectrum=True)
        chol = compute_pivoted_cholesky(validated_cov)
        assert chol.reconstruction_max_abs_error <= Decimal("1e-24")

        # 3. Baseline portfolio valuation
        base_val = value_portfolio(pf, snap)
        assert base_val.valuation.active_position_count == 4
        assert base_val.valuation.inactive_position_count == 1
        assert len(base_val.inactive_holdings) == 1
        assert base_val.inactive_holdings[0].included_in_active_mtm is False

        # 4. Deterministic scenario via factor shock bridge
        f_spx = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="SPX")
        f_fx = RiskFactorKey(
            factor_type=RiskFactorType.FX_LOG_RETURN, target_id="USD", quote_currency="INR"
        )
        scen_spec = build_portfolio_scenario_from_factor_shocks(
            pf,
            scenario_id="e2e_scen_01",
            factor_shocks={f_spx: Decimal("-0.12"), f_fx: Decimal("0.04")},
            horizon_calendar_days=Decimal("73"),
        )
        scen_eval = evaluate_portfolio_scenario(pf, snap, scen_spec, baseline_valuation=base_val)
        assert isinstance(scen_eval, PortfolioScenarioEvaluation)
        assert scen_eval.position_outcomes[0].settled_at_expiry is True  # SPX_C_5000 at 73d

        # 5. Historical Portfolio VaR/ES (valid short-horizon within min expiry)
        h_short = RiskHorizon(
            value=Decimal("5"),
            day_count=HorizonDayCount.TRADING_252,
            calendar_days=Decimal("5"),
            include_theta_carry=True,
        )
        attr_all = PortfolioAttributionConfig(
            granularities=(
                PortfolioComponentKind.ASSET,
                PortfolioComponentKind.STRATEGY,
                PortfolioComponentKind.POSITION,
                PortfolioComponentKind.CURRENCY,
            )
        )
        hist_res = calculate_portfolio_historical_var_es(
            pf,
            market_snapshot=snap,
            aligned_returns=aligned,
            config=PortfolioHistoricalVarConfig(
                confidence_level=Decimal("0.85"),
                horizon=h_short,
                min_return_observations=10,
                attribution=attr_all,
                calculated_at=_T0,
            ),
        )
        assert isinstance(hist_res, PortfolioRiskRunResult)
        assert hist_res.summary.es_allocation_residual is not None
        assert hist_res.summary.es_allocation_residual <= Decimal("1e-24")

        # 6. Parametric Delta-Normal Portfolio VaR/ES
        dn_res = calculate_portfolio_parametric_delta_normal_var_es(
            pf,
            market_snapshot=snap,
            covariance_spec=validated_cov,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=h_short,
                covariance_is_annualized=False,
                bars_per_year=Decimal("252"),
                attribution=PortfolioAttributionConfig(
                    granularities=(
                        PortfolioComponentKind.ASSET,
                        PortfolioComponentKind.CURRENCY,
                        PortfolioComponentKind.RISK_FACTOR,
                    )
                ),
                calculated_at=_T0,
            ),
        )
        assert dn_res.summary.es_allocation_residual is not None
        assert dn_res.summary.es_allocation_residual <= Decimal("1e-24")

        # 7. Multi-Factor Monte Carlo Portfolio VaR/ES across mixed expiry (90d > 73d near leg!)
        h_multi_exp = RiskHorizon(
            value=Decimal("90"),
            day_count=HorizonDayCount.ACT_365,
            calendar_days=Decimal("90"),
            include_theta_carry=True,
        )
        mc_res = calculate_portfolio_monte_carlo_var_es(
            pf,
            market_snapshot=snap,
            covariance_spec=validated_cov,
            config=PortfolioMonteCarloConfig(
                num_paths=120,
                seed=2026,
                confidence_level=Decimal("0.90"),
                horizon=h_multi_exp,
                covariance_is_annualized=False,
                bars_per_year=Decimal("252"),
                antithetic=True,
                attribution=attr_all,
                calculated_at=_T0,
            ),
        )
        assert len(mc_res.mc_event_times_years or ()) == 2  # T_near=0.20, h_cal=90/365
        assert mc_res.summary.es_allocation_residual is not None
        assert mc_res.summary.es_allocation_residual <= Decimal("1e-24")

        # 8. Stress testing: historical crisis replay + batch + sensitivity + reverse stress
        hist_scen = build_historical_crisis_scenario_from_returns(
            aligned,
            scenario_id="e2e_hist_replay",
            name="Observed Window",
            crisis_name="Test Window",
            source="e2e-hist",
            start_period_index=0,
            end_period_index=4,
        )
        hypo_crash = PortfolioStressScenario(
            scenario_id="e2e_crash",
            name="Equity Crash",
            category=StressScenarioCategory.COMBINED,
            factor_shocks=(
                StressFactorShock(factor=f_spx, shock_value=Decimal("-0.20")),
                StressFactorShock(
                    factor=RiskFactorKey(
                        factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="NIFTY"
                    ),
                    shock_value=Decimal("-0.15"),
                ),
                StressFactorShock(factor=f_fx, shock_value=Decimal("0.06")),
            ),
            assumptions=StressScenarioAssumptions(
                liquidity_slippage_penalty_base=Decimal("500.00")
            ),
        )
        batch = evaluate_portfolio_stress_batch(
            pf,
            market_snapshot=snap,
            scenarios=(hist_scen, hypo_crash),
            covariance_spec=validated_cov,
        )
        assert len(batch.entries) == 2
        ev_replay = next(
            e for e in batch.evaluations if e.scenario.scenario_id == "e2e_hist_replay"
        )
        assert ev_replay.summary.replay_coverage == HistoricalReplayCoverage.FULL_FACTOR_REPLAY
        assert ev_replay.attribution.reconciliation_residual_base <= Decimal("1e-24")

        sens = evaluate_portfolio_stress_sensitivity(
            pf,
            market_snapshot=snap,
            base_scenario=hypo_crash,
            target_factor=f_spx,
            shock_values=(Decimal("-0.25"), Decimal("-0.10"), Decimal("0.00")),
        )
        assert len(sens.points) == 3

        rev = find_reverse_stress_scenario(
            pf,
            market_snapshot=snap,
            scenario_id="e2e_reverse",
            target_loss_base=Decimal("50000"),
            direction_shocks=(
                StressFactorShock(
                    factor=RiskFactorKey(
                        factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="NIFTY"
                    ),
                    shock_value=Decimal("-0.30"),
                ),
            ),
        )
        assert rev.status in (
            ReverseStressStatus.CONVERGED,
            ReverseStressStatus.BOUNDARY_REACHED,
        )

        # 9. Canonical JSON serialization roundtrip on key Phase 9 outputs
        for model_obj in (pf, validated_cov, base_val, scen_eval, mc_res, ev_replay, rev):
            raw = model_obj.model_dump_json()
            rebuilt = type(model_obj).model_validate_json(raw)
            assert rebuilt == model_obj

        # Audit 1 regression check: mismatched active_position_count on stale baseline rejected
        pf_single = pf.model_copy(update={"strategies": ()})
        with pytest.raises(PortfolioConsistencyError, match="active_position_count"):
            evaluate_portfolio_stress_scenario(
                pf_single,
                market_snapshot=snap,
                scenario=hypo_crash,
                baseline_valuation=base_val,
            )

    def test_public_export_parity_and_subprocess_import_independence(self) -> None:
        missing_models = set(core_models.__all__) - set(core.__all__)
        assert not missing_models
        private_leaks = [sym for sym in core.__all__ if sym.startswith("_")]
        assert not private_leaks

        import enum

        enums_defined = {
            k
            for k, v in vars(core_enums).items()
            if isinstance(v, type) and issubclass(v, enum.Enum) and v.__module__ == "core.enums"
        }
        assert not (enums_defined - set(core.__all__))
        assert hasattr(market_data, "align_market_data_risk_factors")

        # Fresh-process import order independence check
        cmd_a = [
            sys.executable,
            "-c",
            (
                "import core, core.models, market_data; "
                "assert hasattr(core, 'value_portfolio') "
                "and hasattr(core, 'find_reverse_stress_scenario')"
            ),
        ]
        cmd_b = [
            sys.executable,
            "-c",
            (
                "import market_data, core.portfolio_risk, core.covariance, core; "
                "assert len(core.__all__) >= 334"
            ),
        ]
        for cmd in (cmd_a, cmd_b):
            proc = subprocess.run(cmd, cwd=_ROOT, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, proc.stderr

    def test_phase9_ast_purity_and_caller_decimal_context_isolation_all_apis(self) -> None:
        forbidden = {
            "numpy",
            "scipy",
            "pandas",
            "streamlit",
            "market_data",
            "requests",
            "httpx",
            "sqlite3",
            "sqlalchemy",
            "math",
            "cmath",
            "statistics",
            "random",
        }
        phase9_core_files = (
            "core/models/portfolio.py",
            "core/models/covariance.py",
            "core/models/portfolio_valuation.py",
            "core/models/portfolio_risk.py",
            "core/models/portfolio_stress.py",
            "core/covariance.py",
            "core/portfolio_risk.py",
            "core/_portfolio_attribution.py",
            "core/_portfolio_var_engines.py",
            "core/_portfolio_stress.py",
        )
        for rel in phase9_core_files:
            src = (_ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden, f"{rel} imports forbidden {top}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden, f"{rel} imports forbidden {top}"
                elif isinstance(node, ast.Constant) and isinstance(node.value, float):
                    raise AssertionError(f"{rel} contains float literal {node.value!r}")
                elif isinstance(node, ast.Name) and node.id == "float":
                    raise AssertionError(f"{rel} references built-in 'float'")

        # Caller contaminated Decimal context across ALL Phase 9 entry points (Audit 1 A1-M01)
        pf, snap, ohlcv_spx, ohlcv_nif, fx_hist = _build_full_e2e_artifacts()
        aligned = align_market_data_risk_factors(
            ohlcv_series=(ohlcv_spx, ohlcv_nif),
            fx_quote_series=(fx_hist,),
            portfolio_base_currency="INR",
            use_adjusted_close=True,
        )
        cov = estimate_covariance_matrix(aligned, CovarianceConfig(min_observations=12))
        clean_val = value_portfolio(pf, snap)
        f_spx = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="SPX")
        scen = build_portfolio_scenario_from_factor_shocks(
            pf, scenario_id="c1", factor_shocks={f_spx: Decimal("-0.10")}
        )
        clean_scen = evaluate_portfolio_scenario(pf, snap, scen, baseline_valuation=clean_val)
        stress = PortfolioStressScenario(
            scenario_id="st1",
            name="Clean Stress",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(StressFactorShock(factor=f_spx, shock_value=Decimal("-0.10")),),
        )
        clean_stress = evaluate_portfolio_stress_scenario(
            pf, market_snapshot=snap, scenario=stress, baseline_valuation=clean_val
        )
        h_short = RiskHorizon(
            value=Decimal("5"),
            day_count=HorizonDayCount.TRADING_252,
            calendar_days=Decimal("5"),
            include_theta_carry=True,
        )
        hist_cfg = PortfolioHistoricalVarConfig(
            confidence_level=Decimal("0.85"),
            horizon=h_short,
            min_return_observations=10,
            calculated_at=_T0,
        )
        dn_cfg = PortfolioParametricVarConfig(
            confidence_level=Decimal("0.95"),
            horizon=h_short,
            covariance_is_annualized=False,
            bars_per_year=Decimal("252"),
            calculated_at=_T0,
        )
        mc_cfg = PortfolioMonteCarloConfig(
            num_paths=100,
            seed=7,
            confidence_level=Decimal("0.90"),
            horizon=h_short,
            covariance_is_annualized=False,
            bars_per_year=Decimal("252"),
            calculated_at=_T0,
        )
        clean_hist = calculate_portfolio_historical_var_es(
            pf, market_snapshot=snap, aligned_returns=aligned, config=hist_cfg
        )
        clean_dn = calculate_portfolio_parametric_delta_normal_var_es(
            pf, market_snapshot=snap, covariance_spec=cov, config=dn_cfg
        )
        clean_mc = calculate_portfolio_monte_carlo_var_es(
            pf, market_snapshot=snap, covariance_spec=cov, config=mc_cfg
        )
        clean_rev = find_reverse_stress_scenario(
            pf,
            market_snapshot=snap,
            scenario_id="rev_iso",
            target_loss_base=Decimal("20000"),
            direction_shocks=(StressFactorShock(factor=f_spx, shock_value=Decimal("-0.20")),),
        )

        before = getcontext().copy()
        with localcontext() as dirty:
            dirty.prec = 5
            dirty.rounding = ROUND_DOWN
            dirty.traps[FloatOperation] = True
            dirty.traps[Inexact] = True

            dirty_cov = estimate_covariance_matrix(aligned, CovarianceConfig(min_observations=12))
            dirty_val = value_portfolio(pf, snap)
            dirty_scen = evaluate_portfolio_scenario(pf, snap, scen, baseline_valuation=dirty_val)
            dirty_stress = evaluate_portfolio_stress_scenario(
                pf, market_snapshot=snap, scenario=stress, baseline_valuation=dirty_val
            )
            dirty_hist = calculate_portfolio_historical_var_es(
                pf, market_snapshot=snap, aligned_returns=aligned, config=hist_cfg
            )
            dirty_dn = calculate_portfolio_parametric_delta_normal_var_es(
                pf, market_snapshot=snap, covariance_spec=dirty_cov, config=dn_cfg
            )
            dirty_mc = calculate_portfolio_monte_carlo_var_es(
                pf, market_snapshot=snap, covariance_spec=dirty_cov, config=mc_cfg
            )
            dirty_rev = find_reverse_stress_scenario(
                pf,
                market_snapshot=snap,
                scenario_id="rev_iso",
                target_loss_base=Decimal("20000"),
                direction_shocks=(StressFactorShock(factor=f_spx, shock_value=Decimal("-0.20")),),
            )
            assert getcontext().prec == 5
            assert getcontext().rounding == ROUND_DOWN

        assert getcontext().prec == before.prec
        assert dirty_cov == cov
        assert dirty_val == clean_val
        assert dirty_scen == clean_scen
        assert dirty_stress == clean_stress
        assert dirty_hist == clean_hist
        assert dirty_dn == clean_dn
        assert dirty_mc == clean_mc
        assert dirty_rev == clean_rev


class TestPhase9IndependentMathVerification:
    """First-principles closed-form numerical verification (Section 7 items 1-12)."""

    def test_independent_fx_decomposition_expiry_cov_delta_normal_and_attribution(self) -> None:
        # 1 & 2 & 10: Exact T=0 expiry settlement + multi-currency FX cross-term identity
        # Portfolio in INR:
        #   - Long 2 USD Call(K=100, mult=10) at S0=110 -> V_local0 = 2*10*10 = 200 USD
        #   - USD cash = 500 USD -> Total USD baseline = 700 USD * 80 INR/USD = 56,000 INR
        # Shock: S1 = 125 -> V_local1 = 2*10*25 = 500 USD (dV_usd = +300 USD)
        #        FX1 = 88 INR/USD (dFX = +8 INR/USD)
        # Exact expected decomposition:
        #   local_mtm_pnl_in_base = 80 * 300 = 24,000 INR
        #   fx_translation_pnl_base = 8 * 700 = 5,600 INR
        #   fx_mtm_cross_pnl_base = 8 * 300 = 2,400 INR
        #   total_mtm_pnl_base = 24,000 + 5,600 + 2,400 = 32,000 INR
        usd_asset = _asset("US_EQ", "US_EQ", "USD")
        c_call = _contract("US_C_100", "US_EQ", "100", "USD", OptionType.CALL, "10", _EXP_NEAR)
        p_pos = PortfolioPosition(
            portfolio_position_id="pp_math",
            portfolio_id="pf_math",
            position=_opt_pos("op_math", c_call, PositionDirection.LONG, "2", "10"),
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        )
        pf = Portfolio(
            portfolio_id="pf_math",
            name="Math Oracle Book",
            base_currency="INR",
            as_of=_T0,
            assets=(usd_asset,),
            standalone_positions=(p_pos,),
            cash_balances=(PortfolioCashBalance(currency="USD", amount=Decimal("500"), as_of=_T0),),
        )
        snap = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="US_EQ", spot_price=Decimal("110")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="US_C_100",
                    time_to_expiration=Decimal("0"),
                    risk_free_rate=Decimal("0.05"),
                    volatility=Decimal("0.20"),
                ),
            ),
            fx_quotes=(
                FxRateQuote(
                    base_currency="USD",
                    quote_currency="INR",
                    rate=Decimal("80"),
                    as_of=_T0,
                    source="m",
                ),
            ),
        )
        val0 = value_portfolio(pf, snap)
        assert val0.valuation.option_market_value_base == Decimal("16000")
        assert val0.valuation.cash_balance_base == Decimal("40000")
        assert val0.valuation.total_equity_base == Decimal("56000")

        scen_res = evaluate_portfolio_scenario(
            pf,
            snap,
            PortfolioScenarioSpec(
                scenario_id="fx_cross_exact",
                asset_shocks=(
                    core.AssetScenarioShock(
                        asset_id="US_EQ",
                        spot_shock_value=Decimal("15"),
                        spot_shock_mode=ShockMode.ABSOLUTE,
                    ),
                ),
                fx_shocks=(
                    FxScenarioShock(
                        currency="USD",
                        fx_shock_value=Decimal("8"),
                        fx_shock_mode=ShockMode.ABSOLUTE,
                    ),
                ),
                liquidity_slippage_penalty_base=Decimal("500"),
            ),
            baseline_valuation=val0,
        )
        sr = scen_res.scenario_result
        assert sr.local_mtm_pnl_in_base == Decimal("24000")
        assert sr.fx_translation_pnl_base == Decimal("5600")
        assert sr.fx_mtm_cross_pnl_base == Decimal("2400")
        assert sr.portfolio_mtm_pnl_base == Decimal("32000")
        assert sr.total_stressed_pnl_base == Decimal("31500")

        # 3 & 4: Closed-form 2-factor sample covariance & analytical Delta-Normal VaR/ES.
        # Verify hand-computed unbiased covariance and Delta-Normal sigma against standard normal.
        a1 = _asset("X1", "X1", "USD")
        a2 = _asset("X2", "X2", "USD")
        c1 = _contract(
            "X1_C", "X1", "50", "USD", OptionType.CALL, "1", _EXP_FAR
        )  # deep ITM -> delta ~ 1
        c2 = _contract("X2_C", "X2", "50", "USD", OptionType.CALL, "1", _EXP_FAR)
        pf_cov = Portfolio(
            portfolio_id="pf_cov",
            name="2-Asset Cov Oracle",
            base_currency="USD",
            as_of=_T0,
            assets=(a1, a2),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp1",
                    portfolio_id="pf_cov",
                    position=_opt_pos("op1", c1, PositionDirection.LONG, "1", "50"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp2",
                    portfolio_id="pf_cov",
                    position=_opt_pos("op2", c2, PositionDirection.LONG, "1", "50"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
        )
        snap_cov = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="X1", spot_price=Decimal("100")),
                PortfolioAssetMarketInput(asset_id="X2", spot_price=Decimal("100")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="X1_C",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0"),
                    volatility=Decimal("0.01"),
                ),
                LegMarketContext(
                    contract_id="X2_C",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0"),
                    volatility=Decimal("0.01"),
                ),
            ),
        )
        # Build exact symmetric 8-bar returns around simple ratios
        fk1 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="X1")
        fk2 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="X2")
        obs_prices = [
            ("100", "100"),
            ("105", "98"),
            ("100", "102"),
            ("95", "100"),
            ("100", "97"),
            ("103", "103"),
            ("97", "100"),
            ("100", "100"),
        ]
        # Construct HistoricalOHLCVSeries for exact unbiased check
        t_dates = [_T0 - timedelta(days=7 - i) for i in range(8)]
        s1_ohlcv = HistoricalOHLCVSeries(
            asset=a1,
            interval=BarInterval.ONE_DAY,
            bars=tuple(
                OHLCVBar(
                    instrument_id="X1",
                    bar_timestamp=t_dates[i],
                    interval=BarInterval.ONE_DAY,
                    open=Decimal(obs_prices[i][0]),
                    high=Decimal(obs_prices[i][0]),
                    low=Decimal(obs_prices[i][0]),
                    close=Decimal(obs_prices[i][0]),
                    adjusted_close=Decimal(obs_prices[i][0]),
                    volume=Decimal("10"),
                    currency="USD",
                    source="m",
                )
                for i in range(8)
            ),
            source="m",
            retrieved_at=_T0,
        )
        s2_ohlcv = HistoricalOHLCVSeries(
            asset=a2,
            interval=BarInterval.ONE_DAY,
            bars=tuple(
                OHLCVBar(
                    instrument_id="X2",
                    bar_timestamp=t_dates[i],
                    interval=BarInterval.ONE_DAY,
                    open=Decimal(obs_prices[i][1]),
                    high=Decimal(obs_prices[i][1]),
                    low=Decimal(obs_prices[i][1]),
                    close=Decimal(obs_prices[i][1]),
                    adjusted_close=Decimal(obs_prices[i][1]),
                    volume=Decimal("10"),
                    currency="USD",
                    source="m",
                )
                for i in range(8)
            ),
            source="m",
            retrieved_at=_T0,
        )
        aligned_2 = align_market_data_risk_factors(
            ohlcv_series=(s1_ohlcv, s2_ohlcv), use_adjusted_close=True
        )
        cov_2 = estimate_covariance_matrix(aligned_2, CovarianceConfig(min_observations=7))
        # Independent unbiased covariance calculation from aligned return rows
        with localcontext(Context(prec=80)):
            n_r = len(aligned_2.returns_by_period)
            c1_vals = [r[0] for r in aligned_2.returns_by_period]
            c2_vals = [r[1] for r in aligned_2.returns_by_period]
            m1 = sum(c1_vals) / Decimal(n_r)
            m2 = sum(c2_vals) / Decimal(n_r)
            v11 = sum((x - m1) ** 2 for x in c1_vals) / Decimal(n_r - 1)
            v22 = sum((x - m2) ** 2 for x in c2_vals) / Decimal(n_r - 1)
            v12 = sum((x - m1) * (y - m2) for x, y in zip(c1_vals, c2_vals, strict=True)) / Decimal(
                n_r - 1
            )
            assert abs(cov_2.covariance_matrix[0][0] - v11) <= Decimal("1e-26")
            assert abs(cov_2.covariance_matrix[1][1] - v22) <= Decimal("1e-26")
            assert abs(cov_2.covariance_matrix[0][1] - v12) <= Decimal("1e-26")

        # Delta-Normal analytical check against closed-form g^T Cov g & z_alpha
        dn = calculate_portfolio_parametric_delta_normal_var_es(
            pf_cov,
            market_snapshot=snap_cov,
            covariance_spec=cov_2,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=RiskHorizon(
                    value=Decimal("1"),
                    day_count=HorizonDayCount.TRADING_252,
                    include_theta_carry=False,
                ),
                covariance_is_annualized=False,
                bars_per_year=Decimal("252"),
                attribution=PortfolioAttributionConfig(
                    granularities=(PortfolioComponentKind.ASSET,),
                ),
                calculated_at=_T0,
            ),
        )
        # Verify Euler sum of Component VaR & Component ES equals Portfolio VaR & ES exactly
        c_var_sum = sum(
            (c.component_var or Decimal("0") for c in dn.summary.contributions), Decimal("0")
        )
        c_es_sum = sum(
            (c.component_es or Decimal("0") for c in dn.summary.contributions), Decimal("0")
        )
        assert abs(c_var_sum - dn.summary.portfolio_var_loss) <= Decimal("1e-24")
        assert abs(c_es_sum - dn.summary.portfolio_es_loss) <= Decimal("1e-24")

        # Verify independent variance formula with g = [100, 100] (deep ITM delta=1)
        with localcontext(Context(prec=80)):
            sigma_indep = (Decimal("10000") * (v11 + v22 + Decimal("2") * v12)).sqrt()
            mu_indep = Decimal("100") * (m1 + m2)
            # Reference quantile: z_0.95 = 1.6448536269514722..., phi(z_0.95)/0.05 = 2.0627128075...
            z95_ref = Decimal("1.644853626951472207512676")
            es95_mult = Decimal("2.0627128075074255449")
            var_expected = -mu_indep + z95_ref * sigma_indep
            es_expected = -mu_indep + es95_mult * sigma_indep
            assert abs(dn.summary.portfolio_var_loss - var_expected) <= Decimal("1e-10")
            assert abs(dn.summary.portfolio_es_loss - es_expected) <= Decimal("1e-10")

        # 5-11: Independent leave-one-out Incremental + Negative Hedge Attribution + Reverse Stress.
        # Short X2 ITM call vs long X1 ITM calls under +0.8 correlation hedges portfolio risk.
        pf_hedge = Portfolio(
            portfolio_id="pf_hedge_oracle",
            name="Hedge Attribution Oracle",
            base_currency="USD",
            as_of=_T0,
            assets=(a1, a2),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="long_x1",
                    portfolio_id="pf_hedge_oracle",
                    position=_opt_pos("op_hx1", c1, PositionDirection.LONG, "2", "50"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
                PortfolioPosition(
                    portfolio_position_id="short_x2_hedge",
                    portfolio_id="pf_hedge_oracle",
                    position=_opt_pos("op_hx2", c2, PositionDirection.SHORT, "1", "50"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
        )
        # Positive correlation matrix so short X2 yields negative Incremental & Component ES.
        cov_pos_corr = core.CovarianceMatrixSpec(
            factors=(fk1, fk2),
            mean_vector=(Decimal("0"), Decimal("0")),
            covariance_matrix=(
                (Decimal("0.04"), Decimal("0.032")),
                (Decimal("0.032"), Decimal("0.04")),
            ),
            correlation_matrix=(
                (Decimal("1"), Decimal("0.8")),
                (Decimal("0.8"), Decimal("1")),
            ),
            estimator=None,
            diagnostics=core.CovarianceDiagnostics(
                factor_count=2,
                observation_count=None,
                rank=2,
                min_variance=Decimal("0.04"),
                max_variance=Decimal("0.04"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=core.CalculationAssumptions(
                model_name="TEST_POS_CORR",
                day_count_convention="ACT_365",
                compounding_convention="CONTINUOUS",
                volatility_convention="ANNUALIZED",
            ),
        )
        hedge_dn = calculate_portfolio_parametric_delta_normal_var_es(
            pf_hedge,
            market_snapshot=snap_cov,
            covariance_spec=cov_pos_corr,
            config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=RiskHorizon(
                    value=Decimal("1"),
                    day_count=HorizonDayCount.TRADING_252,
                    include_theta_carry=False,
                ),
                covariance_is_annualized=True,
                attribution=PortfolioAttributionConfig(
                    granularities=(PortfolioComponentKind.ASSET,),
                ),
                calculated_at=_T0,
            ),
        )
        by_aid = {c.component_id: c for c in hedge_dn.summary.contributions}
        x2_sa = by_aid["X2"].standalone_es
        x2_ce = by_aid["X2"].component_es
        x2_ie = by_aid["X2"].incremental_es
        assert x2_sa is not None and x2_sa > Decimal("0")  # Standalone always positive
        assert x2_ce is not None and x2_ce < Decimal("0")  # Correlated hedge reduces tail ES
        assert x2_ie is not None and x2_ie < Decimal("0")  # Leaving X2 out raises ES

        # 12: Independent Reverse Stress convergence & monotonicity check on single long call
        pf_single = Portfolio(
            portfolio_id="pf_rev_oracle",
            name="Reverse Oracle",
            base_currency="USD",
            as_of=_T0,
            assets=(a1,),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_rev",
                    portfolio_id="pf_rev_oracle",
                    position=_opt_pos("op_rev", c1, PositionDirection.LONG, "1", "50"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
        )
        snap_single = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="X1", spot_price=Decimal("100")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="X1_C",
                    time_to_expiration=Decimal("0"),
                    risk_free_rate=Decimal("0"),
                    volatility=Decimal("0.01"),
                ),
            ),
        )
        # Spot starts at 100 (V0=50); target_loss = 10 -> S1=90 -> lr = ln(0.90).
        rev_oracle = find_reverse_stress_scenario(
            pf_single,
            market_snapshot=snap_single,
            scenario_id="rev_closed_form",
            target_loss_base=Decimal("10"),
            direction_shocks=(StressFactorShock(factor=fk1, shock_value=Decimal("-0.30")),),
            loss_tolerance=Decimal("1e-6"),
            scale_tolerance=Decimal("1e-7"),
        )
        assert rev_oracle.status == ReverseStressStatus.CONVERGED
        assert rev_oracle.solved_scale is not None
        expected_scale = Decimal("0.1053605156578263") / Decimal("0.30")
        assert abs(rev_oracle.solved_scale - expected_scale) <= Decimal("1e-5")

    def test_historical_discrete_order_statistic_es_and_rank0_mc_carry_oracles(self) -> None:
        # 5: Independent Discrete Historical VaR/ES + Tie-Averaged Euler CES Oracle
        # Single long deep-ITM call on X1 (K=10, S0=100, r=0, vol=0.0001, T=1y -> V0=90).
        a1 = _asset("X1", "X1", "USD")
        c_deep = _contract("X1_DEEP", "X1", "10", "USD", OptionType.CALL, "1", _EXP_FAR)
        pf = Portfolio(
            portfolio_id="pf_hist_oracle",
            name="Historical Oracle",
            base_currency="USD",
            as_of=_T0,
            assets=(a1,),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_hist",
                    portfolio_id="pf_hist_oracle",
                    position=_opt_pos("op_hist", c_deep, PositionDirection.LONG, "1", "90"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
        )
        snap = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="X1", spot_price=Decimal("100")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="X1_DEEP",
                    time_to_expiration=Decimal("1.0"),
                    risk_free_rate=Decimal("0"),
                    volatility=Decimal("0.0001"),
                ),
            ),
        )
        fk1 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="X1")
        # 5 exact period log returns yielding losses L_i = 100*(1 - exp(r_i))
        rets = (
            Decimal("0.05"),
            Decimal("0.01"),
            Decimal("-0.02"),
            Decimal("-0.02"),
            Decimal("-0.10"),
        )
        t_axis = tuple(_T0 - timedelta(days=5 - i) for i in range(6))
        aligned_5 = AlignedFactorReturns(
            factors=(fk1,),
            period_start_timestamp=t_axis[0],
            period_end_timestamps=t_axis[1:],
            returns_by_period=tuple((r,) for r in rets),
            diagnostics=AlignmentDiagnostics(
                alignment_policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
                factor_count=1,
                aligned_level_count=6,
                aligned_return_count=5,
                discarded_observations_by_factor=((fk1.label, 0),),
            ),
            assumptions=CalculationAssumptions(
                model_name="TEST_HIST",
                day_count_convention="ACT_365",
                compounding_convention="CONTINUOUS",
                volatility_convention="ANNUALIZED",
            ),
        )
        # alpha = 0.75, N = 5 -> p = 0.25 -> m = 1.25; lower order stat index ceil(0.75*5)-1 = 3
        # Sorted losses ascending: L_0 < L_1 < L_2 == L_3 (tie!) < L_4
        # Acerbi-Tasche ES = (1 * L_4 + 0.25 * L_3) / 1.25 = 0.8 * L_4 + 0.2 * L_3
        hist_o = calculate_portfolio_historical_var_es(
            pf,
            market_snapshot=snap,
            aligned_returns=aligned_5,
            config=PortfolioHistoricalVarConfig(
                confidence_level=Decimal("0.75"),
                horizon=RiskHorizon(
                    value=Decimal("1"),
                    day_count=HorizonDayCount.TRADING_252,
                    include_theta_carry=False,
                ),
                min_return_observations=5,
                quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
                attribution=PortfolioAttributionConfig(
                    granularities=(PortfolioComponentKind.ASSET,),
                ),
                calculated_at=_T0,
            ),
        )
        with localcontext(Context(prec=80)):
            losses_sorted = sorted(Decimal("100") * (Decimal("1") - r.exp()) for r in rets)
            exp_var = losses_sorted[3]
            exp_es = (losses_sorted[4] + Decimal("0.25") * losses_sorted[3]) / Decimal("1.25")
            assert abs(hist_o.summary.portfolio_var_loss - exp_var) <= Decimal("1e-23")
            assert abs(hist_o.summary.portfolio_es_loss - exp_es) <= Decimal("1e-23")
            assert hist_o.summary.es_allocation_residual is not None
            assert hist_o.summary.es_allocation_residual <= Decimal("1e-24")

        # 6 & 7: Deterministic Rank-0 Multi-Factor MC + Multi-Expiry Continuous Carry Oracle
        # Zero covariance -> every path identical -> deterministic multi-expiry forward value!
        a2 = _asset("X2", "X2", "USD")
        c_near = _contract("X1_NEAR", "X1", "50", "USD", OptionType.CALL, "1", _EXP_NEAR)
        c_far = _contract("X2_FAR", "X2", "50", "USD", OptionType.CALL, "1", _EXP_FAR)
        pf_mc = Portfolio(
            portfolio_id="pf_mc_rank0",
            name="Rank-0 MC Oracle",
            base_currency="USD",
            as_of=_T0,
            assets=(a1, a2),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_near",
                    portfolio_id="pf_mc_rank0",
                    position=_opt_pos("op_near", c_near, PositionDirection.LONG, "1", "50"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp_far",
                    portfolio_id="pf_mc_rank0",
                    position=_opt_pos("op_far", c_far, PositionDirection.LONG, "1", "50"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
        )
        # Near expiry T1 = 0.10, Far expiry T2 = 0.50, horizon h = 91.25/365 = 0.25, r = 0.05
        snap_mc = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="X1", spot_price=Decimal("100")),
                PortfolioAssetMarketInput(asset_id="X2", spot_price=Decimal("100")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="X1_NEAR",
                    time_to_expiration=Decimal("0.10"),
                    risk_free_rate=Decimal("0.05"),
                    volatility=Decimal("0.0001"),
                ),
                LegMarketContext(
                    contract_id="X2_FAR",
                    time_to_expiration=Decimal("0.50"),
                    risk_free_rate=Decimal("0.05"),
                    volatility=Decimal("0.0001"),
                ),
            ),
        )
        fk2 = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="X2")
        cov_zero = CovarianceMatrixSpec(
            factors=(fk1, fk2),
            covariance_matrix=(
                (Decimal("0"), Decimal("0")),
                (Decimal("0"), Decimal("0")),
            ),
            correlation_matrix=(
                (None, None),
                (None, None),
            ),
            mean_vector=(Decimal("0"), Decimal("0")),
            estimator=CovarianceEstimatorKind.SAMPLE_UNBIASED,
            diagnostics=CovarianceDiagnostics(
                factor_count=2,
                observation_count=10,
                rank=0,
                min_variance=Decimal("0"),
                max_variance=Decimal("0"),
                zero_variance_factor_count=2,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=CalculationAssumptions(
                model_name="TEST_RANK0",
                day_count_convention="ACT_365",
                compounding_convention="CONTINUOUS",
                volatility_convention="ANNUALIZED",
            ),
        )
        h_q = RiskHorizon(
            value=Decimal("91.25"),
            day_count=HorizonDayCount.ACT_365,
            calendar_days=Decimal("91.25"),
            include_theta_carry=True,
        )
        mc_o = calculate_portfolio_monte_carlo_var_es(
            pf_mc,
            market_snapshot=snap_mc,
            covariance_spec=cov_zero,
            config=PortfolioMonteCarloConfig(
                num_paths=100,
                seed=1,
                confidence_level=Decimal("0.90"),
                horizon=h_q,
                covariance_is_annualized=True,
                antithetic=False,
                physical_drift_overrides=(
                    PortfolioFactorDriftOverride(factor=fk1, annualized_drift=Decimal("-0.10")),
                    PortfolioFactorDriftOverride(factor=fk2, annualized_drift=Decimal("-0.20")),
                ),
                attribution=PortfolioAttributionConfig(
                    granularities=(PortfolioComponentKind.ASSET,),
                ),
                calculated_at=_T0,
            ),
        )
        # Closed-form deep-ITM check under sigma=0 (sigma_i^2 = 0 so GBM drift == mu_i):
        # Baseline value adds the two discounted deep-ITM call legs at T1=0.10 and T2=0.50.
        # At T1=0.10, X1 settles at S1-50 and carries to h=0.25 at exp(r * 0.15).
        # At h=0.25, X2 retains 0.25y maturity and values at S2 - 50 * exp(-r * 0.25).
        with localcontext(Context(prec=80)):
            r = Decimal("0.05")
            v0_det = (Decimal("100") - Decimal("50") * (-r * Decimal("0.10")).exp()) + (
                Decimal("100") - Decimal("50") * (-r * Decimal("0.50")).exp()
            )
            s1_t1 = Decimal("100") * (Decimal("-0.10") * Decimal("0.10")).exp()
            v1_h = (s1_t1 - Decimal("50")) * (r * Decimal("0.15")).exp()
            s2_h = Decimal("100") * (Decimal("-0.20") * Decimal("0.25")).exp()
            v2_h = s2_h - Decimal("50") * (-r * Decimal("0.25")).exp()
            exp_loss = v0_det - (v1_h + v2_h)
            assert mc_o.mc_event_times_years == (Decimal("0.1"), Decimal("0.25"))
            assert abs(mc_o.summary.portfolio_var_loss - exp_loss) <= Decimal("1e-22")
            assert abs(mc_o.summary.portfolio_es_loss - exp_loss) <= Decimal("1e-22")

    def test_audit1_cross_module_spot_factor_validation(self) -> None:
        a1 = _asset("X1", "X1", "USD")
        c1 = _contract("X1_C", "X1", "50", "USD", OptionType.CALL, "1", _EXP_FAR)
        pf = Portfolio(
            portfolio_id="pf_a1",
            name="Audit 1 Factor Validation",
            base_currency="USD",
            as_of=_T0,
            assets=(a1,),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_a1",
                    portfolio_id="pf_a1",
                    position=_opt_pos("op_a1", c1, PositionDirection.LONG, "1", "50"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
        )
        snap = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="X1", spot_price=Decimal("100")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="X1_C",
                    time_to_expiration=Decimal("1.0"),
                    risk_free_rate=Decimal("0"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        fk_unqual = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="X1")
        fk_usd = RiskFactorKey(
            factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="X1", quote_currency="USD"
        )
        fk_eur = RiskFactorKey(
            factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="X1", quote_currency="EUR"
        )

        # 1. Reject wrong quote_currency in factor bridge, stress, Historical & Cov engines
        with pytest.raises(CurrencyMismatchError):
            build_portfolio_scenario_from_factor_shocks(
                pf, scenario_id="bad_ccy", factor_shocks={fk_eur: Decimal("-0.05")}
            )
        with pytest.raises(CurrencyMismatchError):
            evaluate_portfolio_stress_scenario(
                pf,
                market_snapshot=snap,
                scenario=PortfolioStressScenario(
                    scenario_id="bad_stress_ccy",
                    name="Bad CCY",
                    category=StressScenarioCategory.HYPOTHETICAL,
                    factor_shocks=(StressFactorShock(factor=fk_eur, shock_value=Decimal("-0.05")),),
                ),
            )
        t_axis = tuple(_T0 - timedelta(days=5 - i) for i in range(6))
        aligned_eur = AlignedFactorReturns(
            factors=(fk_eur,),
            period_start_timestamp=t_axis[0],
            period_end_timestamps=t_axis[1:],
            returns_by_period=tuple((Decimal("-0.01"),) for _ in range(5)),
            diagnostics=AlignmentDiagnostics(
                alignment_policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
                factor_count=1,
                aligned_level_count=6,
                aligned_return_count=5,
                discarded_observations_by_factor=((fk_eur.label, 0),),
            ),
            assumptions=CalculationAssumptions(
                model_name="TEST_EUR",
                day_count_convention="ACT_365",
                compounding_convention="CONTINUOUS",
                volatility_convention="ANNUALIZED",
            ),
        )
        with pytest.raises(CurrencyMismatchError):
            calculate_portfolio_historical_var_es(
                pf,
                market_snapshot=snap,
                aligned_returns=aligned_eur,
                config=PortfolioHistoricalVarConfig(
                    confidence_level=Decimal("0.80"),
                    horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                    min_return_observations=5,
                    calculated_at=_T0,
                ),
            )

        # 2. Ambiguous duplicate unqualified + currency-qualified SPOT_LOG_RETURN rejected
        cov_dup = CovarianceMatrixSpec(
            factors=(fk_unqual, fk_usd),
            covariance_matrix=(
                (Decimal("0.04"), Decimal("0.04")),
                (Decimal("0.04"), Decimal("0.04")),
            ),
            correlation_matrix=(
                (Decimal("1"), Decimal("1")),
                (Decimal("1"), Decimal("1")),
            ),
            mean_vector=(Decimal("0"), Decimal("0")),
            estimator=CovarianceEstimatorKind.SAMPLE_UNBIASED,
            diagnostics=CovarianceDiagnostics(
                factor_count=2,
                observation_count=10,
                rank=1,
                min_variance=Decimal("0.04"),
                max_variance=Decimal("0.04"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=CalculationAssumptions(
                model_name="TEST_DUP",
                day_count_convention="ACT_365",
                compounding_convention="CONTINUOUS",
                volatility_convention="ANNUALIZED",
            ),
        )
        with pytest.raises(RiskConsistencyError):
            calculate_portfolio_parametric_delta_normal_var_es(
                pf,
                market_snapshot=snap,
                covariance_spec=cov_dup,
                config=PortfolioParametricVarConfig(
                    confidence_level=Decimal("0.95"),
                    horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                    calculated_at=_T0,
                ),
            )
        with pytest.raises(PortfolioConsistencyError):
            evaluate_portfolio_stress_scenario(
                pf,
                market_snapshot=snap,
                scenario=PortfolioStressScenario(
                    scenario_id="dup_stress",
                    name="Dup",
                    category=StressScenarioCategory.HYPOTHETICAL,
                    factor_shocks=(
                        StressFactorShock(factor=fk_unqual, shock_value=Decimal("-0.05")),
                        StressFactorShock(factor=fk_usd, shock_value=Decimal("-0.05")),
                    ),
                ),
            )

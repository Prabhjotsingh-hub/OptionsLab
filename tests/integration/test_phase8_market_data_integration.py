"""Stage 8.6 End-to-End Integration Tests: Public Exports, Historical VaR & Chain Scenarios."""

from __future__ import annotations

import ast
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

import core
import core.enums as core_enums
import core.greeks as core_greeks
import core.models as core_models
import core.payoff as core_payoff
import core.pricing as core_pricing
import core.risk as core_risk
import core.scenario as core_scenario
import core.strategy_payoff as core_strategy_payoff
import core.volatility as core_volatility
import market_data
from core import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    EmpiricalQuantileMethod,
    ExerciseStyle,
    HistoricalOHLCVSeries,
    HistoricalVarConfig,
    LegMarketContext,
    MultiPeriodReturnMode,
    OptionChainSnapshot,
    OptionContract,
    OptionPosition,
    OptionType,
    PositionDirection,
    QuotePriceSource,
    RateShockUnit,
    RiskEstimationFlag,
    RiskHorizon,
    ScenarioGridSpec,
    ScenarioShockSpec,
    SettlementType,
    ShockMode,
    Strategy,
    StrategyLeg,
    TradingSessionStatus,
    calculate_bsm_price,
    calculate_historical_var_es,
    calculate_strategy_greeks,
    evaluate_strategy_scenario,
    evaluate_strategy_scenario_grid,
)
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    MissingRiskMarketDataError,
    QuoteConsistencyError,
    RiskConsistencyError,
    RiskValidationError,
    UnsupportedContractError,
)
from market_data import (
    ChainScenarioAnalysisResult,
    MarketDataService,
    MockMarketDataProvider,
    StalenessPolicy,
)
from market_data.normalization import (
    normalize_historical_ohlcv_series,
    normalize_option_chain_snapshot,
)

_VAL_TS = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)
_RETRIEVED_TS = datetime(2026, 6, 18, 12, 5, tzinfo=UTC)


def _make_asset_dict(
    asset_id: str = "asset-spy-001",
    symbol: str = "SPY",
    currency: str = "USD",
) -> dict[str, object]:
    return {
        "asset_id": asset_id,
        "symbol": symbol,
        "display_name": f"{symbol} Trust",
        "category": AssetCategory.ETF.value,
        "currency": currency,
        "exchange": "ARCX",
    }


def _make_ohlcv_series_from_closes(
    closes: list[str],
    *,
    adjusted_closes: list[str | None] | None = None,
    asset_id: str = "asset-spy-001",
    symbol: str = "SPY",
    currency: str = "USD",
    stale_indices: set[int] | None = None,
    bad_status_at: tuple[int, DataQualityStatus] | None = None,
    irregular_last_gap: bool = False,
) -> HistoricalOHLCVSeries:
    start_dt = datetime(2026, 5, 1, 20, 0, tzinfo=UTC)
    bars: list[dict[str, object]] = []
    for idx, close_str in enumerate(closes):
        close_d = Decimal(close_str)
        offset_days = idx + (2 if irregular_last_gap and idx == len(closes) - 1 else 0)
        ts = start_dt + timedelta(days=offset_days)
        status = DataQualityStatus.VALID
        if stale_indices and idx in stale_indices:
            status = DataQualityStatus.STALE
        if bad_status_at is not None and bad_status_at[0] == idx:
            status = bad_status_at[1]
        bar_dict: dict[str, object] = {
            "instrument_id": asset_id,
            "bar_timestamp": ts.isoformat(),
            "interval": BarInterval.ONE_DAY.value,
            "open": str(close_d),
            "high": str(close_d + Decimal("1")),
            "low": str(max(Decimal("0.01"), close_d - Decimal("1"))),
            "close": close_str,
            "volume": "10000",
            "currency": currency,
            "source": "MOCK",
            "quality_status": status.value,
        }
        if adjusted_closes is not None:
            bar_dict["adjusted_close"] = adjusted_closes[idx]
        bars.append(bar_dict)

    retrieved = start_dt + timedelta(days=len(closes) + 5)
    return normalize_historical_ohlcv_series(
        {
            "asset": _make_asset_dict(asset_id=asset_id, symbol=symbol, currency=currency),
            "interval": BarInterval.ONE_DAY.value,
            "bars": bars,
            "source": "MOCK",
            "retrieved_at": retrieved.isoformat(),
        }
    )


def _make_chain_and_bull_spread(
    *,
    spot_str: str = "100",
    underlying_status: DataQualityStatus = DataQualityStatus.VALID,
    leg0_status: DataQualityStatus = DataQualityStatus.VALID,
    underlying_age_sec: int = 0,
    leg_age_sec: int = 0,
    include_second_expiry: bool = False,
    leg1_multiplier: str = "100",
    leg1_settlement: SettlementType = SettlementType.CASH,
    leg1_exercise: ExerciseStyle = ExerciseStyle.EUROPEAN,
    ask_spread: str = "0.20",
    omit_last: bool = False,
) -> tuple[OptionChainSnapshot, Strategy, date, date]:
    exp_1 = date(2026, 9, 18)
    exp_2 = date(2026, 12, 18)
    t_1 = Decimal("73") / Decimal("365")
    t_2 = Decimal("146") / Decimal("365")
    r_1 = Decimal("0.04")
    r_2 = Decimal("0.045")
    raw_asset = _make_asset_dict()

    p_100 = calculate_bsm_price(
        OptionType.CALL, spot_str, "100", t_1, r_1, "0.22"
    ).theoretical_price
    p_105 = calculate_bsm_price(
        OptionType.CALL, spot_str, "105", t_1, r_1, "0.20"
    ).theoretical_price
    p_105_far = calculate_bsm_price(
        OptionType.CALL, spot_str, "105", t_2, r_2, "0.25"
    ).theoretical_price

    half_spr = Decimal(ask_spread) / Decimal("2")
    leg_q_ts = _VAL_TS - timedelta(seconds=leg_age_sec)
    spot_q_ts = _VAL_TS - timedelta(seconds=underlying_age_sec)

    entries_raw: list[dict[str, object]] = [
        {
            "contract": {
                "contract_id": "spy-2026-09-18-c-100",
                "underlying_asset_id": "asset-spy-001",
                "option_type": OptionType.CALL.value,
                "strike_price": "100",
                "expiration_date": exp_1.isoformat(),
                "exercise_style": ExerciseStyle.EUROPEAN.value,
                "settlement_type": SettlementType.CASH.value,
                "multiplier": "100",
                "currency": "USD",
            },
            "quote": {
                "instrument_id": "spy-2026-09-18-c-100",
                "bid": str(p_100 - half_spr),
                "ask": str(p_100 + half_spr),
                **({} if omit_last else {"last_price": str(p_100)}),
                "quote_timestamp": leg_q_ts.isoformat(),
                "source": "MOCK",
                "currency": "USD",
                "quality_status": leg0_status.value,
            },
            # Intentionally wrong provider metadata to verify isolation
            "provider_implied_volatility": "0.99",
            "provider_delta": "-0.88",
            "provider_gamma": "9.99",
        },
        {
            "contract": {
                "contract_id": "spy-2026-09-18-c-105",
                "underlying_asset_id": "asset-spy-001",
                "option_type": OptionType.CALL.value,
                "strike_price": "105",
                "expiration_date": exp_1.isoformat(),
                "exercise_style": leg1_exercise.value,
                "settlement_type": leg1_settlement.value,
                "multiplier": leg1_multiplier,
                "currency": "USD",
            },
            "quote": {
                "instrument_id": "spy-2026-09-18-c-105",
                "bid": str(p_105 - half_spr),
                "ask": str(p_105 + half_spr),
                **({} if omit_last else {"last_price": str(p_105)}),
                "quote_timestamp": leg_q_ts.isoformat(),
                "source": "MOCK",
                "currency": "USD",
                "quality_status": DataQualityStatus.VALID.value,
            },
            "provider_implied_volatility": "0.77",
            "provider_delta": "0.11",
        },
    ]

    if include_second_expiry:
        entries_raw.append(
            {
                "contract": {
                    "contract_id": "spy-2026-12-18-c-105",
                    "underlying_asset_id": "asset-spy-001",
                    "option_type": OptionType.CALL.value,
                    "strike_price": "105",
                    "expiration_date": exp_2.isoformat(),
                    "exercise_style": ExerciseStyle.EUROPEAN.value,
                    "settlement_type": SettlementType.CASH.value,
                    "multiplier": "100",
                    "currency": "USD",
                },
                "quote": {
                    "instrument_id": "spy-2026-12-18-c-105",
                    "bid": str(p_105_far - half_spr),
                    "ask": str(p_105_far + half_spr),
                    "last_price": str(p_105_far),
                    "quote_timestamp": leg_q_ts.isoformat(),
                    "source": "MOCK",
                    "currency": "USD",
                    "quality_status": DataQualityStatus.VALID.value,
                },
                "provider_implied_volatility": "0.66",
            }
        )

    chain = normalize_option_chain_snapshot(
        {
            "underlying": raw_asset,
            "underlying_quote": {
                "asset": raw_asset,
                "quote": {
                    "instrument_id": "asset-spy-001",
                    "bid": str(Decimal(spot_str) - Decimal("0.05")),
                    "ask": str(Decimal(spot_str) + Decimal("0.05")),
                    "last_price": spot_str,
                    "quote_timestamp": spot_q_ts.isoformat(),
                    "source": "MOCK",
                    "currency": "USD",
                    "quality_status": underlying_status.value,
                },
                "session_status": TradingSessionStatus.REGULAR.value,
                "latency_class": DataLatencyClass.REAL_TIME.value,
                "retrieved_at": _RETRIEVED_TS.isoformat(),
            },
            "valuation_timestamp": _VAL_TS.isoformat(),
            "retrieved_at": _RETRIEVED_TS.isoformat(),
            "entries": entries_raw,
            "source": "MOCK",
            "latency_class": DataLatencyClass.REAL_TIME.value,
            "session_status": TradingSessionStatus.REGULAR.value,
        }
    )

    c_long = OptionContract(
        contract_id="spy-2026-09-18-c-100",
        underlying_asset_id="asset-spy-001",
        option_type=OptionType.CALL,
        strike_price=Decimal("100"),
        expiration_date=exp_1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("100"),
        currency="USD",
    )
    c_short = OptionContract(
        contract_id="spy-2026-09-18-c-105" if not include_second_expiry else "spy-2026-12-18-c-105",
        underlying_asset_id="asset-spy-001",
        option_type=OptionType.CALL,
        strike_price=Decimal("105"),
        expiration_date=exp_1 if not include_second_expiry else exp_2,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("100"),
        currency="USD",
    )
    strategy = Strategy(
        strategy_id="strat-bull-call",
        name="SPY Bull Call Spread",
        created_at=_VAL_TS,
        legs=(
            StrategyLeg(
                contract=c_long,
                direction=PositionDirection.LONG,
                quantity=Decimal("1"),
                entry_premium=p_100,
                transaction_cost=Decimal("1.50"),
            ),
            StrategyLeg(
                contract=c_short,
                direction=PositionDirection.SHORT,
                quantity=Decimal("1"),
                entry_premium=p_105_far if include_second_expiry else p_105,
                transaction_cost=Decimal("1.50"),
            ),
        ),
    )
    return chain, strategy, exp_1, exp_2


class TestPhase8PublicExportsAndBoundaries:
    """Verify full Phase 1-8 public export completeness and architectural purity."""

    def test_complete_phase8_exports_and_no_private_leakage(self) -> None:
        assert len(core.__all__) == len(set(core.__all__))
        for sym in core.__all__:
            assert not sym.startswith("_"), f"Private symbol leaked in core.__all__: {sym}"
            assert hasattr(core, sym)

        # Complete parity across core domain/engine submodules
        for mod in (
            core_models,
            core_payoff,
            core_strategy_payoff,
            core_pricing,
            core_greeks,
            core_volatility,
            core_risk,
            core_scenario,
        ):
            assert set(mod.__all__).issubset(set(core.__all__)), (
                f"{mod.__name__}.__all__ not fully exported in core.__all__"
            )
        for name in dir(core_enums):
            obj = getattr(core_enums, name)
            if isinstance(obj, type) and obj.__module__ == "core.enums":
                assert name in core.__all__, f"Enum {name} missing from core.__all__"

        # Explicit check for all Stage 8.4/8.5 additions + MarketData public bridge exports
        for expected in (
            "MultiPeriodReturnMode",
            "MAX_HISTORICAL_LOSS_OBSERVATIONS",
            "MAX_MC_COMPUTE_OPS",
            "MAX_MC_CONFIDENCE_LEVELS",
            "MAX_MC_EXPIRY_PATHS",
            "MAX_MC_HORIZON_PATHS",
            "MAX_MC_TIME_STEPS",
            "EmpiricalVarEsResult",
            "HistoricalPriceSeriesInput",
            "HistoricalReturnSeriesInput",
            "HistoricalVarConfig",
            "ParametricVarConfig",
            "VarEsResult",
            "MonteCarloConfig",
            "MonteCarloValuationResult",
            "MonteCarloRiskResult",
            "compute_empirical_var_es",
            "calculate_historical_var_es",
            "calculate_parametric_delta_normal_var_es",
            "calculate_parametric_delta_gamma_var_es",
            "calculate_monte_carlo_price",
            "calculate_monte_carlo_var_es",
        ):
            assert expected in core.__all__
            assert hasattr(core, expected)

        assert "ChainScenarioAnalysisResult" in market_data.__all__
        assert "MarketDataService" in market_data.__all__

    def test_fresh_subprocess_imports_and_core_boundary_purity(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import core; "
                    "import market_data; "
                    "assert hasattr(core, 'calculate_monte_carlo_var_es'); "
                    "assert hasattr(market_data, 'ChainScenarioAnalysisResult')"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

        root = Path(__file__).resolve().parents[2]
        forbidden_roots = {
            "market_data",
            "config",
            "app",
            "numpy",
            "scipy",
            "pandas",
            "streamlit",
            "sqlalchemy",
            "psycopg",
        }
        for py_file in (root / "core").rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_roots
                elif isinstance(node, ast.ImportFrom):
                    mod_root = (node.module or "").split(".")[0]
                    assert mod_root not in forbidden_roots


class TestPhase8HistoricalVarMarketDataIntegration:
    """End-to-end Historical OHLCV -> MarketDataService -> Historical Simulation VaR/ES."""

    def test_end_to_end_fetch_and_presupplied_ohlcv_var_parity(self) -> None:
        closes = ["100", "102", "99", "101", "105", "98", "97", "103", "104", "96", "99"]
        series = _make_ohlcv_series_from_closes(closes)
        provider = MockMarketDataProvider(
            assets={"SPY": series.asset},
            ohlcv_series={("SPY", BarInterval.ONE_DAY): series},
        )
        svc = MarketDataService(provider, utc_now_fn=lambda: _RETRIEVED_TS)

        contract = OptionContract(
            contract_id="spy-c-100",
            underlying_asset_id="asset-spy-001",
            option_type=OptionType.CALL,
            strike_price=Decimal("100"),
            expiration_date=date(2026, 9, 18),
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH,
            multiplier=Decimal("100"),
            currency="USD",
        )
        pos = OptionPosition(
            position_id="pos-spy-c-100",
            contract=contract,
            direction=PositionDirection.LONG,
            quantity=Decimal("2"),
            entry_premium=Decimal("5.50"),
            currency="USD",
            created_at=_VAL_TS,
        )
        ctx = LegMarketContext(
            contract_id="spy-c-100",
            time_to_expiration=Decimal("0.25"),
            risk_free_rate=Decimal("0.04"),
            volatility=Decimal("0.22"),
        )
        cfg = HistoricalVarConfig(
            confidence_level=Decimal("0.80"),
            horizon=RiskHorizon(
                value=Decimal("1"),
                day_count=core.HorizonDayCount.TRADING_252,
                calendar_days=Decimal("1"),
                include_theta_carry=True,
            ),
            bar_horizon_steps=1,
            quantile_method=EmpiricalQuantileMethod.EMPIRICAL_LOWER,
            min_return_observations=5,
        )

        res_fetched = svc.evaluate_historical_var_from_ohlcv(
            pos,
            spot_price="100",
            leg_contexts=ctx,
            config=cfg,
            symbol="SPY",
            interval=BarInterval.ONE_DAY,
            start=datetime(2026, 5, 1, 0, 0, tzinfo=UTC),
            end=datetime(2026, 5, 30, 0, 0, tzinfo=UTC),
        )
        res_direct_series = svc.evaluate_historical_var_from_ohlcv(
            pos,
            spot_price="100",
            leg_contexts=ctx,
            config=cfg,
            series=series,
        )
        expected_core = calculate_historical_var_es(
            pos,
            spot_price="100",
            leg_contexts=ctx,
            historical_prices_or_returns=core.HistoricalPriceSeriesInput(
                prices=tuple(Decimal(c) for c in closes),
                equally_spaced_confirmed=True,
            ),
            config=cfg,
        )
        assert res_fetched.var_loss == expected_core.var_loss
        assert res_fetched.expected_shortfall_loss == expected_core.expected_shortfall_loss
        assert res_fetched.expected_shortfall_loss >= res_fetched.var_loss
        assert res_direct_series.var_loss == expected_core.var_loss
        assert res_direct_series.historical_losses == expected_core.historical_losses

    def test_adjusted_close_used_explicitly_and_missing_adjusted_rejected(self) -> None:
        raw_closes = ["200", "100", "200", "100", "200", "100"]
        adj_closes: list[str | None] = ["100", "102", "101", "103", "102", "104"]
        series_adj = _make_ohlcv_series_from_closes(raw_closes, adjusted_closes=adj_closes)
        series_partial_adj = _make_ohlcv_series_from_closes(
            raw_closes, adjusted_closes=["100", None, "101", "103", "102", "104"]
        )
        svc = MarketDataService(MockMarketDataProvider(), utc_now_fn=lambda: _RETRIEVED_TS)

        contract = OptionContract(
            contract_id="spy-c-100",
            underlying_asset_id="asset-spy-001",
            option_type=OptionType.CALL,
            strike_price=Decimal("100"),
            expiration_date=date(2026, 9, 18),
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH,
            multiplier=Decimal("100"),
            currency="USD",
        )
        pos = OptionPosition(
            position_id="pos-spy-c-1",
            contract=contract,
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("5.00"),
            currency="USD",
            created_at=_VAL_TS,
        )
        ctx = LegMarketContext(
            contract_id="spy-c-100",
            time_to_expiration=Decimal("0.25"),
            risk_free_rate=Decimal("0.04"),
            volatility=Decimal("0.20"),
        )
        cfg = HistoricalVarConfig(
            confidence_level=Decimal("0.80"),
            horizon=RiskHorizon(value=Decimal("1"), include_theta_carry=False),
            min_return_observations=3,
        )

        res_adj = svc.evaluate_historical_var_from_ohlcv(
            pos,
            spot_price="100",
            leg_contexts=ctx,
            config=cfg,
            series=series_adj,
            use_adjusted_close=True,
        )
        res_unadj = svc.evaluate_historical_var_from_ohlcv(
            pos,
            spot_price="100",
            leg_contexts=ctx,
            config=cfg,
            series=series_adj,
            use_adjusted_close=False,
        )
        assert res_unadj.var_loss > res_adj.var_loss
        assert res_unadj.expected_shortfall_loss > res_adj.expected_shortfall_loss

        with pytest.raises(DomainValidationError, match="adjusted_close"):
            svc.evaluate_historical_var_from_ohlcv(
                pos,
                spot_price="100",
                leg_contexts=ctx,
                config=cfg,
                series=series_partial_adj,
                use_adjusted_close=True,
            )

    def test_ohlcv_quality_spacing_currency_asset_age_and_horizon_rejections(self) -> None:
        svc = MarketDataService(MockMarketDataProvider(), utc_now_fn=lambda: _RETRIEVED_TS)
        contract = OptionContract(
            contract_id="spy-c-100",
            underlying_asset_id="asset-spy-001",
            option_type=OptionType.CALL,
            strike_price=Decimal("100"),
            expiration_date=date(2026, 9, 18),
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH,
            multiplier=Decimal("100"),
            currency="USD",
        )
        pos = OptionPosition(
            position_id="pos-spy-c-1",
            contract=contract,
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("5.00"),
            currency="USD",
            created_at=_VAL_TS,
        )
        ctx = LegMarketContext(
            contract_id="spy-c-100",
            time_to_expiration=Decimal("0.2"),
            risk_free_rate=Decimal("0.04"),
            volatility=Decimal("0.20"),
        )
        cfg = HistoricalVarConfig(
            confidence_level=Decimal("0.80"),
            horizon=RiskHorizon(value=Decimal("1"), include_theta_carry=False),
            min_return_observations=3,
        )
        closes = ["100", "101", "99", "102", "98", "100"]

        # STALE bar rejected by default, allowed when explicit flag set
        stale_series = _make_ohlcv_series_from_closes(closes, stale_indices={2})
        with pytest.raises(QuoteConsistencyError, match="STALE"):
            svc.evaluate_historical_var_from_ohlcv(
                pos, spot_price="100", leg_contexts=ctx, config=cfg, series=stale_series
            )
        stale_ok = svc.evaluate_historical_var_from_ohlcv(
            pos,
            spot_price="100",
            leg_contexts=ctx,
            config=cfg,
            series=stale_series,
            allow_stale_bars=True,
        )
        assert stale_ok.expected_shortfall_loss >= stale_ok.var_loss

        # SUSPECT/PARTIAL/INDICATIVE rejected unconditionally
        for bad_status in (
            DataQualityStatus.SUSPECT,
            DataQualityStatus.PARTIAL,
            DataQualityStatus.INDICATIVE,
        ):
            bad_series = _make_ohlcv_series_from_closes(closes, bad_status_at=(1, bad_status))
            with pytest.raises(QuoteConsistencyError, match=bad_status.value):
                svc.evaluate_historical_var_from_ohlcv(
                    pos,
                    spot_price="100",
                    leg_contexts=ctx,
                    config=cfg,
                    series=bad_series,
                    allow_stale_bars=True,
                )

        # Irregular bar spacing rejected when require_equal_bar_spacing=True
        irregular_series = _make_ohlcv_series_from_closes(closes, irregular_last_gap=True)
        with pytest.raises(DomainValidationError, match="Irregular OHLCV bar spacing"):
            svc.evaluate_historical_var_from_ohlcv(
                pos, spot_price="100", leg_contexts=ctx, config=cfg, series=irregular_series
            )

        # Currency & asset identity mismatch
        inr_series = _make_ohlcv_series_from_closes(
            closes, asset_id="asset-spy-001", symbol="SPY", currency="INR"
        )
        with pytest.raises(CurrencyMismatchError, match="currency"):
            svc.evaluate_historical_var_from_ohlcv(
                pos, spot_price="100", leg_contexts=ctx, config=cfg, series=inr_series
            )
        other_asset_series = _make_ohlcv_series_from_closes(
            closes, asset_id="asset-qqq-001", symbol="QQQ", currency="USD"
        )
        with pytest.raises(DomainValidationError, match="underlying_asset_id"):
            svc.evaluate_historical_var_from_ohlcv(
                pos, spot_price="100", leg_contexts=ctx, config=cfg, series=other_asset_series
            )

        # Series age limit enforcement + multi-period rolling overlap + horizon expiry boundary
        clean_series = _make_ohlcv_series_from_closes(closes)
        future_ref = clean_series.retrieved_at + timedelta(days=2)
        with pytest.raises(QuoteConsistencyError, match="max_series_age_seconds"):
            svc.evaluate_historical_var_from_ohlcv(
                pos,
                spot_price="100",
                leg_contexts=ctx,
                config=cfg,
                series=clean_series,
                max_series_age_seconds="3600",
                reference_timestamp=future_ref,
            )

        cfg_over = HistoricalVarConfig(
            confidence_level=Decimal("0.80"),
            horizon=RiskHorizon(
                value=Decimal("73"),
                day_count=core.HorizonDayCount.ACT_365,
                calendar_days=Decimal("73"),
                include_theta_carry=True,
            ),
            bar_horizon_steps=2,
            return_mode=MultiPeriodReturnMode.ROLLING_OVERLAPPING,
            min_return_observations=3,
        )
        boundary_res = svc.evaluate_historical_var_from_ohlcv(
            pos, spot_price="100", leg_contexts=ctx, config=cfg_over, series=clean_series
        )
        bound_flags = boundary_res.metadata.calculation.estimation_flags
        assert RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in bound_flags
        assert RiskEstimationFlag.OVERLAPPING_HORIZON_RETURNS in bound_flags

        cfg_past_exp = HistoricalVarConfig(
            confidence_level=Decimal("0.80"),
            horizon=RiskHorizon(
                value=Decimal("74"),
                day_count=core.HorizonDayCount.ACT_365,
                calendar_days=Decimal("74"),
                include_theta_carry=True,
            ),
            min_return_observations=3,
        )
        with pytest.raises(RiskConsistencyError, match="exceeds"):
            svc.evaluate_historical_var_from_ohlcv(
                pos, spot_price="100", leg_contexts=ctx, config=cfg_past_exp, series=clean_series
            )

        # Insufficient observations & invalid argument guard
        cfg_many = HistoricalVarConfig(
            confidence_level=Decimal("0.80"),
            horizon=RiskHorizon(value=Decimal("1"), include_theta_carry=False),
            min_return_observations=10,
        )
        with pytest.raises(RiskValidationError, match="min_return_observations"):
            svc.evaluate_historical_var_from_ohlcv(
                pos, spot_price="100", leg_contexts=ctx, config=cfg_many, series=clean_series
            )

        with pytest.raises(DomainValidationError, match="start or end"):
            svc.evaluate_historical_var_from_ohlcv(
                pos,
                spot_price="100",
                leg_contexts=ctx,
                config=cfg,
                series=clean_series,
                start=_VAL_TS,
            )


class TestPhase8OptionChainStrategyScenarioIntegration:
    """End-to-end OptionChainSnapshot -> IV Inversion -> Strategy Greeks/Scenarios/Grid."""

    def test_bull_call_spread_chain_to_greeks_scenario_taylor_and_grid_parity(self) -> None:
        chain, strategy, exp_1, _ = _make_chain_and_bull_spread()
        t_1 = Decimal("73") / Decimal("365")
        provider = MockMarketDataProvider(
            assets={"SPY": chain.underlying},
            underlying_quotes={"SPY": chain.underlying_quote},
            option_chains={("SPY", None): chain},
        )
        svc = MarketDataService(provider, utc_now_fn=lambda: _RETRIEVED_TS)

        shock = ScenarioShockSpec(
            scenario_id="rally-vol-crush",
            spot_shock_value=Decimal("0.05"),
            spot_shock_mode=ShockMode.RELATIVE,
            vol_shock_value=Decimal("-0.02"),
            vol_shock_mode=ShockMode.ABSOLUTE,
            rate_shock_value=Decimal("25"),
            rate_shock_unit=RateShockUnit.BASIS_POINTS,
            horizon_calendar_days=Decimal("10"),
        )
        grid_spec = ScenarioGridSpec(
            grid_id="bull-spread-grid",
            spot_shocks=(Decimal("-0.10"), Decimal("0"), Decimal("0.10")),
            spot_shock_mode=ShockMode.RELATIVE,
            vol_shocks=(Decimal("-0.03"), Decimal("0.03")),
            vol_shock_mode=ShockMode.ABSOLUTE,
            rate_shocks=(Decimal("0"),),
            horizon_calendar_days_list=(Decimal("0"), Decimal("5")),
        )

        report = svc.evaluate_strategy_scenarios_from_chain(
            strategy,
            symbol="SPY",
            time_to_expirations={exp_1: t_1},
            risk_free_rates={exp_1: "0.04"},
            shock=shock,
            grid_spec=grid_spec,
        )
        assert isinstance(report, ChainScenarioAnalysisResult)
        assert report.spot_price == Decimal("100")
        assert report.price_source == QuotePriceSource.MID

        # IV inversion recovered planted vols, ignoring polluted provider_implied_volatility
        assert report.matched_entries[0].provider_implied_volatility == Decimal("0.99")
        iv0_err = (report.implied_volatilities[0].implied_volatility - Decimal("0.22")).copy_abs()
        iv1_err = (report.implied_volatilities[1].implied_volatility - Decimal("0.20")).copy_abs()
        assert iv0_err <= Decimal("1e-12")
        assert iv1_err <= Decimal("1e-12")

        # Direct core parity on Greeks, scenario, Taylor attribution & grid
        direct_greeks = calculate_strategy_greeks(
            strategy, spot_price=report.spot_price, leg_contexts=report.leg_contexts
        )
        assert report.strategy_greeks.net_delta == direct_greeks.net_delta
        assert report.strategy_greeks.net_gamma == direct_greeks.net_gamma

        assert report.scenario_result is not None
        direct_scen = evaluate_strategy_scenario(
            strategy,
            spot_price=report.spot_price,
            leg_contexts=report.leg_contexts,
            shock=shock,
            include_taylor_attribution=True,
        )
        assert report.scenario_result.mark_to_model_pnl == direct_scen.mark_to_model_pnl
        assert report.scenario_result.inception_net_pnl == direct_scen.inception_net_pnl
        assert report.scenario_result.taylor_attribution is not None
        assert report.scenario_result.higher_order_residual is not None
        assert report.scenario_result.higher_order_residual == direct_scen.higher_order_residual
        taylor = report.scenario_result.taylor_attribution
        assert (
            taylor.total_estimated_pnl
            + report.scenario_result.higher_order_residual
            - report.scenario_result.mark_to_model_pnl
        ).copy_abs() <= Decimal("1e-24")

        assert report.grid_result is not None
        assert len(report.grid_result.points) == grid_spec.total_points == 12
        direct_grid = evaluate_strategy_scenario_grid(
            strategy,
            spot_price=report.spot_price,
            leg_contexts=report.leg_contexts,
            grid_spec=grid_spec,
            include_taylor_attribution=True,
        )
        assert report.grid_result.worst_case_mtm_pnl == direct_grid.worst_case_mtm_pnl
        assert report.grid_result.best_case_mtm_pnl == direct_grid.best_case_mtm_pnl
        assert RiskEstimationFlag.TAYLOR_CROSS_TERMS_OMITTED in report.grid_result.estimation_flags

    def test_calendar_diagonal_expiry_boundary_and_price_source_sensitivity(self) -> None:
        chain, strategy, exp_1, exp_2 = _make_chain_and_bull_spread(include_second_expiry=True)
        t_1 = Decimal("73") / Decimal("365")
        t_2 = Decimal("146") / Decimal("365")
        svc = MarketDataService(MockMarketDataProvider(), utc_now_fn=lambda: _RETRIEVED_TS)

        # Near leg settles at exact horizon_calendar_days == 73; far leg stays active
        res_bid = svc.evaluate_strategy_scenarios_from_chain(
            strategy,
            chain=chain,
            time_to_expirations={exp_1: t_1, exp_2: t_2},
            risk_free_rates={exp_1: "0.04", exp_2: "0.045"},
            price_source=QuotePriceSource.BID,
            shock=ScenarioShockSpec(horizon_calendar_days=Decimal("73")),
        )
        res_ask = svc.evaluate_strategy_scenarios_from_chain(
            strategy,
            chain=chain,
            time_to_expirations={exp_1: t_1, exp_2: t_2},
            risk_free_rates="0.04",
            price_source=QuotePriceSource.ASK,
            shock=ScenarioShockSpec(horizon_calendar_days=Decimal("73")),
        )
        iv_bid = res_bid.implied_volatilities[0].implied_volatility
        iv_ask = res_ask.implied_volatilities[0].implied_volatility
        assert iv_ask > iv_bid
        assert res_bid.scenario_result is not None
        assert res_bid.scenario_result.leg_valuations[0].settled_at_expiry is True
        assert res_bid.scenario_result.leg_valuations[1].settled_at_expiry is False
        assert RiskEstimationFlag.NON_UNIFORM_EXPIRATION in res_bid.strategy_greeks.estimation_flags

        # Horizon past near leg raises RiskConsistencyError
        with pytest.raises(RiskConsistencyError, match="exceeds"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain,
                time_to_expirations={exp_1: t_1, exp_2: t_2},
                risk_free_rates="0.04",
                shock=ScenarioShockSpec(horizon_calendar_days=Decimal("74")),
            )

        # Missing second expiry in mapping rejected without silent fallback
        with pytest.raises(MissingRiskMarketDataError, match=exp_2.isoformat()):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates={exp_1: "0.04", exp_2: "0.045"},
                shock=ScenarioShockSpec(),
            )

    def test_exact_matching_quality_staleness_attribute_and_american_rejections(self) -> None:
        chain, strategy, exp_1, _ = _make_chain_and_bull_spread()
        t_1 = Decimal("73") / Decimal("365")
        svc = MarketDataService(MockMarketDataProvider(), utc_now_fn=lambda: _RETRIEVED_TS)
        shock = ScenarioShockSpec(spot_shock_value=Decimal("2"))

        # 1. Exact strike required (missing 102.5 strike never falls back to 100 or 105)
        bad_strike_strategy = Strategy(
            strategy_id="missing-strike",
            name="Missing Strike Strategy",
            created_at=_VAL_TS,
            legs=(
                StrategyLeg(
                    contract=OptionContract(
                        contract_id="spy-c-102.5",
                        underlying_asset_id="asset-spy-001",
                        option_type=OptionType.CALL,
                        strike_price=Decimal("102.5"),
                        expiration_date=exp_1,
                        exercise_style=ExerciseStyle.EUROPEAN,
                        settlement_type=SettlementType.CASH,
                        multiplier=Decimal("100"),
                        currency="USD",
                    ),
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("3.00"),
                ),
            ),
        )
        with pytest.raises(MissingRiskMarketDataError, match=r"strike=102\.5"):
            svc.evaluate_strategy_scenarios_from_chain(
                bad_strike_strategy,
                chain=chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                shock=shock,
            )

        # 2. American contract rejected
        amer_strategy = Strategy(
            strategy_id="amer-leg",
            name="American Contract Strategy",
            created_at=_VAL_TS,
            legs=(
                StrategyLeg(
                    contract=OptionContract(
                        contract_id="spy-amer",
                        underlying_asset_id="asset-spy-001",
                        option_type=OptionType.CALL,
                        strike_price=Decimal("100"),
                        expiration_date=exp_1,
                        exercise_style=ExerciseStyle.AMERICAN,
                        settlement_type=SettlementType.CASH,
                        multiplier=Decimal("100"),
                        currency="USD",
                    ),
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5.00"),
                ),
            ),
        )
        with pytest.raises(UnsupportedContractError, match="EUROPEAN"):
            svc.evaluate_strategy_scenarios_from_chain(
                amer_strategy,
                chain=chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                shock=shock,
            )

        # 3. Multiplier / settlement contract mismatch between strategy leg and chain entry
        chain_mult, _, _, _ = _make_chain_and_bull_spread(leg1_multiplier="50")
        with pytest.raises(RiskConsistencyError, match="multiplier"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain_mult,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                shock=shock,
            )
        chain_phys, _, _, _ = _make_chain_and_bull_spread(leg1_settlement=SettlementType.PHYSICAL)
        with pytest.raises(RiskConsistencyError, match="settlement_type"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain_phys,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                shock=shock,
            )

        # 4. Stale / Suspect / Age / EXPLICIT / missing LAST quote rejections
        stale_chain, _, _, _ = _make_chain_and_bull_spread(leg0_status=DataQualityStatus.STALE)
        with pytest.raises(QuoteConsistencyError, match="STALE"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=stale_chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                shock=shock,
            )
        allowed_stale = svc.evaluate_strategy_scenarios_from_chain(
            strategy,
            chain=stale_chain,
            time_to_expirations={exp_1: t_1},
            risk_free_rates="0.04",
            allow_stale_quotes=True,
            shock=shock,
        )
        assert (
            RiskEstimationFlag.STALE_INPUT_ALLOWED in allowed_stale.strategy_greeks.estimation_flags
        )

        suspect_chain, _, _, _ = _make_chain_and_bull_spread(
            underlying_status=DataQualityStatus.SUSPECT
        )
        with pytest.raises(QuoteConsistencyError, match="SUSPECT"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=suspect_chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                allow_stale_quotes=True,
                shock=shock,
            )

        aged_chain, _, _, _ = _make_chain_and_bull_spread(leg_age_sec=120)
        with pytest.raises(QuoteConsistencyError, match="exceeds max_quote_age_seconds"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=aged_chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                max_quote_age_seconds="30",
                shock=shock,
            )

        with pytest.raises(QuoteConsistencyError, match="EXPLICIT"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                price_source=QuotePriceSource.EXPLICIT,
                shock=shock,
            )

        no_last_chain, _, _, _ = _make_chain_and_bull_spread(omit_last=True)
        with pytest.raises(QuoteConsistencyError, match="missing required price"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=no_last_chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                price_source=QuotePriceSource.LAST,
                shock=shock,
            )

        # 5. Service StalenessPolicy enforced when fetching by symbol
        strict_svc = MarketDataService(
            MockMarketDataProvider(
                assets={"SPY": chain.underlying},
                underlying_quotes={"SPY": chain.underlying_quote},
                option_chains={("SPY", None): chain},
            ),
            staleness_policy=StalenessPolicy(max_quote_age_seconds=Decimal("10")),
            utc_now_fn=lambda: _RETRIEVED_TS,  # 300s after _VAL_TS
        )
        with pytest.raises(QuoteConsistencyError, match="exceeds max_quote_age_seconds"):
            strict_svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                symbol="SPY",
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                shock=shock,
            )

        # 6. Requiring shock or grid_spec and rejecting invalid shock/grid/source args
        with pytest.raises(DomainValidationError, match="shock or grid_spec"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
            )
        with pytest.raises(DomainValidationError, match=r"symbol does not match|symbol"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain,
                symbol="QQQ",
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                shock=shock,
            )
        with pytest.raises(DomainValidationError, match="expiration_date"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain,
                expiration_date=exp_1,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                shock=shock,
            )
        with pytest.raises(DomainValidationError, match="ImpliedVolatilityConfig"):
            svc.evaluate_strategy_scenarios_from_chain(
                strategy,
                chain=chain,
                time_to_expirations={exp_1: t_1},
                risk_free_rates="0.04",
                iv_config="bad-config",  # type: ignore[arg-type]
                shock=shock,
            )

    def test_strategy_historical_var_negative_tail_gain_and_ohlcv_arg_guards(self) -> None:
        _, strategy, _, _ = _make_chain_and_bull_spread()
        # Monotonically rising prices for a bull call spread -> positive MTM PnL (negative loss!)
        closes = ["100", "105", "110.25", "115.7625", "121.550625", "127.62815625"]
        series = _make_ohlcv_series_from_closes(closes)
        svc = MarketDataService(MockMarketDataProvider(), utc_now_fn=lambda: _RETRIEVED_TS)
        contexts = {
            "spy-2026-09-18-c-100": LegMarketContext(
                contract_id="spy-2026-09-18-c-100",
                time_to_expiration=Decimal("0.2"),
                risk_free_rate=Decimal("0.04"),
                volatility=Decimal("0.22"),
            ),
            "spy-2026-09-18-c-105": LegMarketContext(
                contract_id="spy-2026-09-18-c-105",
                time_to_expiration=Decimal("0.2"),
                risk_free_rate=Decimal("0.04"),
                volatility=Decimal("0.20"),
            ),
        }
        cfg = HistoricalVarConfig(
            confidence_level=Decimal("0.80"),
            horizon=RiskHorizon(value=Decimal("1"), include_theta_carry=False),
            min_return_observations=4,
        )
        res = svc.evaluate_historical_var_from_ohlcv(
            strategy,
            spot_price="100",
            leg_contexts=contexts,
            config=cfg,
            series=series,
        )
        assert res.var_loss < Decimal("0")
        assert res.expected_shortfall_loss < Decimal("0")
        assert res.expected_shortfall_loss >= res.var_loss

        # Conflicting series arguments and missing fetch arguments
        with pytest.raises(DomainValidationError, match=r"series\.asset\.symbol"):
            svc.evaluate_historical_var_from_ohlcv(
                strategy,
                spot_price="100",
                leg_contexts=contexts,
                config=cfg,
                series=series,
                symbol="QQQ",
            )
        with pytest.raises(DomainValidationError, match=r"series\.interval"):
            svc.evaluate_historical_var_from_ohlcv(
                strategy,
                spot_price="100",
                leg_contexts=contexts,
                config=cfg,
                series=series,
                interval=BarInterval.ONE_HOUR,
            )
        with pytest.raises(DomainValidationError, match="required when series is omitted"):
            svc.evaluate_historical_var_from_ohlcv(
                strategy,
                spot_price="100",
                leg_contexts=contexts,
                config=cfg,
                symbol="SPY",
            )
        with pytest.raises(DomainValidationError, match="target must be"):
            svc.evaluate_historical_var_from_ohlcv(
                "not-a-target",  # type: ignore[arg-type]
                spot_price="100",
                leg_contexts=contexts,
                config=cfg,
                series=series,
            )
        with pytest.raises(RiskValidationError, match="HistoricalVarConfig"):
            svc.evaluate_historical_var_from_ohlcv(
                strategy,
                spot_price="100",
                leg_contexts=contexts,
                config="bad-config",  # type: ignore[arg-type]
                series=series,
            )

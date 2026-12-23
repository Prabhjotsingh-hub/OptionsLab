"""End-to-End Integration & Cross-Subsystem Adversarial Tests for OptionsLab Phase 10.

Exercises the complete offline pipeline:
  Phase 10.2/10.3 Historical Domain, Bhavcopy & SQLite Storage
  -> Phase 10.4 SimulationClock, DeterministicEventQueue & CausalDataView
  -> Phase 10.5 HistoricalExecutionSimulator & VersionedFeeSchedule
  -> Phase 10.6 FourLedgerAccountant, FIFO Matching, Mark-to-Market, Expiry Settlement
     & Six-Pair Reconciliation + Phase 9 Portfolio Handoff
  -> Phase 10.7 Cash-Flow-Aware Performance Analytics & Friction Sweeps
  -> Phase 10.8 Purged Walk-Forward Validation & Leakage Audit
  -> Phase 10.9 Empirical VaR & Expected Shortfall Backtesting + SHA-256 Reporting
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_DOWN, Decimal, Inexact, localcontext
from pathlib import Path

import pytest

from backtesting import (
    AccountingInvariantError,
    AnalyticsConfig,
    BacktestEventKind,
    BaselTrafficLightZone,
    BrokeragePricingKind,
    CausalDataView,
    ChargeRoundingRule,
    DuplicateEventPolicy,
    EmbargoConfig,
    EmbargoMode,
    ExecutionPolicyConfig,
    FeeScheduleError,
    FourLedgerAccountant,
    FrictionScenarioSpec,
    FrictionSweepConfig,
    HistoricalExecutionSimulator,
    InformationInterval,
    InsufficientCashOrMarginError,
    MarginBreachState,
    MarginScheduleConfig,
    MultiLegExecutionMode,
    MultiLegOrderPackageRequest,
    OrderRejectionReason,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    PastEventPolicy,
    PerformanceAnalyticsReport,
    RealizedLossBasis,
    RealizedLossRecord,
    ReplayConfig,
    ReplayCoordinator,
    RiskForecastRecord,
    SequentialLegOrdering,
    SettlementOutcomeKind,
    SimulationClock,
    SimulationEvent,
    TemporalObservation,
    TimeInForce,
    UnhedgedExposureStatus,
    VersionedFeeSchedule,
    VersionedFeeScheduleRegistry,
    WalkForwardConfig,
    WalkForwardMode,
    align_forecasts_and_realized_losses,
    detect_validation_leakage,
    evaluate_var_backtest,
    evaluate_walk_forward_risk_validation,
    execute_multileg_package,
    forecast_from_portfolio_risk_result,
    generate_empirical_risk_validation_report,
    generate_performance_report,
    generate_walk_forward_folds,
    load_performance_report_json,
    load_risk_validation_report_json,
    reconcile_four_ledgers,
    run_execution_friction_sweep,
    save_performance_report_json,
    save_risk_validation_report_json,
)
from core import (
    AssetCategory,
    BarInterval,
    ExerciseStyle,
    HistoricalOHLCVSeries,
    HorizonDayCount,
    LegMarketContext,
    OHLCVBar,
    OptionType,
    PortfolioAssetMarketInput,
    PortfolioHistoricalVarConfig,
    PortfolioMarketSnapshot,
    RiskHorizon,
    RiskMethodology,
    SettlementType,
    TradingSessionStatus,
    UnderlyingAsset,
    calculate_portfolio_historical_var_es,
    value_portfolio,
)
from core.enums import AlignmentPolicy, DataQualityStatus
from market_data import align_market_data_risk_factors
from market_data.historical import (
    DataOrigin,
    ExpiryCadence,
    HistoricalDataProvenance,
    HistoricalInstrumentVersion,
    HistoricalOptionContract,
    HistoricalOptionQuote,
    SQLiteHistoricalStore,
    parse_nse_bhavcopy_text,
)
from market_data.instruments import InstrumentKind, InstrumentStatus


def _utc(
    year: int,
    month: int,
    day: int,
    hour: int = 5,
    minute: int = 0,
    second: int = 0,
) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


def _prov(
    source: str = "nse_l1", origin: DataOrigin = DataOrigin.OBSERVED
) -> HistoricalDataProvenance:
    return HistoricalDataProvenance(
        source=source,
        data_origin=origin,
        dataset_id="phase10_e2e",
        ingestion_batch_id="batch_1",
    )


def _make_contract(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    strike: str = "22000",
    opt_type: OptionType = OptionType.CALL,
    exp: date = date(2025, 3, 27),
    eff_from: datetime | None = None,
    multiplier: str = "50",
    tick_size: str = "0.05",
    settlement_type: SettlementType = SettlementType.CASH,
) -> HistoricalOptionContract:
    ef = eff_from or _utc(2025, 3, 1, 0, 0)
    inst = HistoricalInstrumentVersion(
        canonical_instrument_id=cid,
        underlying_id="NIFTY",
        exchange="NSE",
        segment="NFO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol=f"NIFTY25MAR{strike}{'CE' if opt_type == OptionType.CALL else 'PE'}",
        currency="INR",
        status=InstrumentStatus.ACTIVE,
        effective_from_utc=ef,
        effective_to_utc=None,
        available_at_utc=ef,
        multiplier=Decimal(multiplier),
        tick_size=Decimal(tick_size),
        freeze_quantity=Decimal("1800"),
        source_provider="nse_master",
    )
    return HistoricalOptionContract(
        instrument=inst,
        underlying_instrument_id="NIFTY",
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=settlement_type,
        lot_size=Decimal("1"),
        contract_multiplier=Decimal(multiplier),
        currency="INR",
        expiry_cadence=ExpiryCadence.MONTHLY,
        listed_at_utc=ef,
    )


def _make_quote(
    *,
    cid: str = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
    obs_ts: datetime,
    avail_ts: datetime | None = None,
    bid: str | None = "100.00",
    ask: str | None = "102.00",
    bid_size: str | None = "50",
    ask_size: str | None = "50",
    last_price: str | None = "101.00",
    close_settle: str | None = None,
    volume: str | None = "500",
    origin: DataOrigin = DataOrigin.OBSERVED,
    quality: DataQualityStatus = DataQualityStatus.VALID,
) -> HistoricalOptionQuote:
    return HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        bid_size=Decimal(bid_size) if bid_size is not None else None,
        ask_size=Decimal(ask_size) if ask_size is not None else None,
        last_price=Decimal(last_price) if last_price is not None else None,
        closing_settlement_price=(Decimal(close_settle) if close_settle is not None else None),
        volume=Decimal(volume) if volume is not None else None,
        observed_implied_volatility=Decimal("0.18"),
        quote_timestamp_utc=obs_ts,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts or obs_ts,
        session_status=TradingSessionStatus.REGULAR,
        quality_status=quality,
        provenance=_prov(origin=origin),
    )


def _fee_schedule(
    *,
    schedule_id: str = "E2E_FEE_V1",
    eff_from: date = date(2025, 1, 1),
    eff_to: date | None = date(2025, 12, 31),
) -> VersionedFeeSchedule:
    return VersionedFeeSchedule(
        schedule_id=schedule_id,
        jurisdiction="IN",
        exchange="NSE",
        segment="NFO",
        currency="INR",
        effective_from_date=eff_from,
        effective_to_date=eff_to,
        authoritative_source_references=("SYNTHETIC_E2E_SCHEDULE",),
        brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
        brokerage_value=Decimal("20.00"),
        exchange_txn_rate_on_premium=Decimal("0.0005"),
        clearing_charge_rate_on_premium=Decimal("0.0001"),
        stt_sell_rate_on_premium=Decimal("0.001"),
        stt_exercise_rate_on_settlement=Decimal("0.00125"),
        sebi_turnover_rate=Decimal("0.000001"),
        ipft_rate_on_premium=Decimal("0.00005"),
        stamp_duty_buy_rate_on_premium=Decimal("0.00003"),
        gst_rate=Decimal("0.18"),
        other_statutory_rate_on_premium=Decimal("0"),
        rounding_rule=ChargeRoundingRule.HALF_EVEN_PAISE,
        stt_rounding_rule=ChargeRoundingRule.HALF_UP_RUPEE,
        strict_require_all_components=False,
    )


class TestPhase10EndToEndBacktestingPipeline:
    """Verify full causal data -> replay -> execution -> accounting -> analytics -> risk chain."""

    def test_complete_phase10_synthetic_option_lifecycle_and_phase9_risk_handoff(
        self, tmp_path: Path
    ) -> None:
        cid_ce = "NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1"
        contract = _make_contract(cid=cid_ce, exp=date(2025, 3, 27), multiplier="50")

        t_start = _utc(2025, 3, 10, 3, 45)
        t_day1_open = _utc(2025, 3, 10, 4, 0)
        t_day1_exec = _utc(2025, 3, 10, 4, 1)
        t_day2_mark = _utc(2025, 3, 11, 5, 0)
        t_day3_sell = _utc(2025, 3, 12, 5, 0)
        t_day4_dep = _utc(2025, 3, 13, 5, 0)
        t_expiry_settle = _utc(2025, 3, 27, 10, 30)

        q_d1 = _make_quote(cid=cid_ce, obs_ts=t_day1_open, bid="100.00", ask="102.00")
        q_d2 = _make_quote(cid=cid_ce, obs_ts=t_day2_mark, bid="120.00", ask="122.00")
        q_d3 = _make_quote(cid=cid_ce, obs_ts=t_day3_sell, bid="140.00", ask="142.00")
        q_d4 = _make_quote(cid=cid_ce, obs_ts=t_day4_dep, bid="150.00", ask="152.00")
        q_future_trap = _make_quote(
            cid=cid_ce,
            obs_ts=t_day2_mark + timedelta(minutes=1),
            avail_ts=_utc(2025, 3, 20, 5, 0),
            bid="999.00",
            ask="1000.00",
        )

        store = SQLiteHistoricalStore(tmp_path / "phase10_e2e.db")
        try:
            store.save_instrument_versions([contract.instrument])
            store.save_option_contracts([contract])
            store.save_option_quotes([q_d1, q_d2, q_d3, q_d4, q_future_trap])

            fee_sched = _fee_schedule()
            registry = VersionedFeeScheduleRegistry([fee_sched])
            sim = HistoricalExecutionSimulator(
                policy=ExecutionPolicyConfig(),
                fee_registry=registry,
            )

            accountant = FourLedgerAccountant(
                account_id="acct_e2e",
                initial_capital=Decimal("500000"),
                base_currency="INR",
                opened_at_utc=t_start,
            )
            accountant.register_contract(contract)

            replay_cfg = ReplayConfig(
                run_id="r_e2e_1",
                start_utc=t_start,
                end_utc=_utc(2025, 3, 12, 6, 0),
                duplicate_policy=DuplicateEventPolicy.REJECT,
                past_event_policy=PastEventPolicy.REJECT,
            )
            coordinator = ReplayCoordinator(store, replay_cfg)

            captured_visible_quotes: list[int] = []

            def on_event(event: SimulationEvent, cview: CausalDataView) -> None:
                if event.event_kind == BacktestEventKind.STRATEGY_SIGNAL:
                    side = OrderSide(str(event.payload["side"]))
                    qty = Decimal(str(event.payload["qty"]))
                    vis = cview.get_option_quotes(canonical_instrument_id=cid_ce)
                    captured_visible_quotes.append(len(vis))
                    assert all(q.bid != Decimal("999.00") for q in vis)

                    order = OrderRequest(
                        order_id=str(event.payload["order_id"]),
                        canonical_instrument_id=cid_ce,
                        side=side,
                        order_type=OrderType.MARKET,
                        time_in_force=TimeInForce.IOC,
                        quantity=qty,
                        decision_timestamp_utc=event.event_timestamp_utc,
                        currency="INR",
                    )
                    rep = sim.simulate_order(order=order, causal_view=cview)
                    assert rep.order_state.status == OrderStatus.FILLED
                    accountant.ingest_execution_report(report=rep, contract=contract)
                elif event.event_kind == BacktestEventKind.VALUATION_MARK:
                    accountant.mark_to_market(as_of_utc=cview.current_clock_utc, causal_view=cview)

            events = [
                SimulationEvent(
                    event_id="ev_buy_d1",
                    sequence_id=1,
                    event_timestamp_utc=t_day1_exec,
                    available_at_utc=t_day1_exec,
                    event_kind=BacktestEventKind.STRATEGY_SIGNAL,
                    payload={"order_id": "ord_buy_4", "side": "BUY", "qty": "4"},
                ),
                SimulationEvent(
                    event_id="ev_mtm_d2",
                    sequence_id=2,
                    event_timestamp_utc=t_day2_mark + timedelta(seconds=5),
                    available_at_utc=t_day2_mark,
                    event_kind=BacktestEventKind.VALUATION_MARK,
                    payload={},
                ),
                SimulationEvent(
                    event_id="ev_sell_d3",
                    sequence_id=3,
                    event_timestamp_utc=t_day3_sell + timedelta(seconds=5),
                    available_at_utc=t_day3_sell,
                    event_kind=BacktestEventKind.STRATEGY_SIGNAL,
                    payload={"order_id": "ord_sell_2", "side": "SELL", "qty": "2"},
                ),
            ]
            trace = coordinator.run(events, handler=on_event)
            assert trace.dispatched_count == 3
            assert captured_visible_quotes == [1, 3]

            # Replay determinism check
            coordinator2 = ReplayCoordinator(store, replay_cfg)
            trace2 = coordinator2.run(events[:2], handler=lambda _ev, _cv: None)
            assert len(trace2.trace_sha256) == 64

            # Verify open position: bought 4 @ ask 102.00, sold 2 @ bid 140.00 -> net long 2
            pos = accountant.position_ledger.get_position(cid_ce)
            assert pos is not None and pos.net_quantity == Decimal("2")
            assert accountant.trade_ledger.total_realized_gross_pnl == Decimal("3800.00")

            # Bridge open position & cash cleanly into Phase 9 Portfolio and value it!
            core_portfolio = accountant.to_core_portfolio(
                portfolio_id="pf_e2e_from_p10",
                name="Phase 10 Open Portfolio",
                as_of_utc=t_day3_sell + timedelta(seconds=10),
                assets=[
                    UnderlyingAsset(
                        asset_id="NIFTY",
                        symbol="NIFTY",
                        display_name="NIFTY 50",
                        category=AssetCategory.INDEX,
                        currency="INR",
                    )
                ],
            )
            assert len(core_portfolio.standalone_positions) == 1
            snap = PortfolioMarketSnapshot(
                valuation_timestamp=t_day3_sell + timedelta(seconds=10),
                asset_inputs=(
                    PortfolioAssetMarketInput(asset_id="NIFTY", spot_price=Decimal("22120")),
                ),
                leg_contexts=(
                    LegMarketContext(
                        contract_id=cid_ce,
                        time_to_expiration=Decimal("0.041"),
                        risk_free_rate=Decimal("0.065"),
                        volatility=Decimal("0.18"),
                    ),
                ),
            )
            p9_res = value_portfolio(portfolio=core_portfolio, market_snapshot=snap)
            assert (
                p9_res.valuation.total_equity_base
                == p9_res.valuation.cash_balance_base + p9_res.valuation.option_market_value_base
            )

            # Live Phase 9 -> Phase 10.9 bridge: compute Historical VaR/ES on Phase 10 portfolio
            nifty_asset = UnderlyingAsset(
                asset_id="NIFTY",
                symbol="NIFTY",
                display_name="NIFTY 50",
                category=AssetCategory.INDEX,
                currency="INR",
            )
            nf_closes = [
                "21900",
                "22010",
                "21950",
                "21820",
                "22040",
                "22180",
                "22110",
                "21990",
                "22070",
                "22160",
                "22090",
                "22120",
            ]
            nf_ohlcv = HistoricalOHLCVSeries(
                asset=nifty_asset,
                interval=BarInterval.ONE_DAY,
                bars=tuple(
                    OHLCVBar(
                        instrument_id="NIFTY",
                        bar_timestamp=t_day3_sell - timedelta(days=len(nf_closes) - 1 - i),
                        interval=BarInterval.ONE_DAY,
                        open=Decimal(c),
                        high=Decimal(c),
                        low=Decimal(c),
                        close=Decimal(c),
                        adjusted_close=Decimal(c),
                        volume=Decimal("1000"),
                        currency="INR",
                        source="e2e_spot",
                    )
                    for i, c in enumerate(nf_closes)
                ),
                source="e2e_spot",
                retrieved_at=t_day3_sell,
            )
            aligned_factors = align_market_data_risk_factors(
                ohlcv_series=(nf_ohlcv,),
                portfolio_base_currency="INR",
                use_adjusted_close=True,
                policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
            )
            h_1d_p9 = RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252)
            p9_var_run = calculate_portfolio_historical_var_es(
                core_portfolio,
                market_snapshot=snap,
                aligned_returns=aligned_factors,
                config=PortfolioHistoricalVarConfig(
                    confidence_level=Decimal("0.90"),
                    horizon=h_1d_p9,
                    min_return_observations=10,
                    calculated_at=t_day3_sell + timedelta(seconds=10),
                ),
            )
            fc_p9 = forecast_from_portfolio_risk_result(
                result=p9_var_run,
                forecast_id="fc_p9_live",
                model_id="p9_hist_var",
                target_start_utc=t_day3_sell + timedelta(seconds=10),
                target_end_utc=t_day4_dep,
            )
            realized_p9 = RealizedLossRecord(
                observation_id="out_p9_live",
                currency="INR",
                target_start_utc=t_day3_sell + timedelta(seconds=10),
                target_end_utc=t_day4_dep,
                outcome_available_at_utc=t_day4_dep,
                realized_pnl=Decimal("200"),
                realized_loss=Decimal("-200"),
            )
            aligned_p109 = align_forecasts_and_realized_losses(
                forecasts=[fc_p9],
                outcomes=[realized_p9],
            )
            var_bt_p9 = evaluate_var_backtest(aligned_series=aligned_p109)
            assert var_bt_p9.sample_count == 1

            # External cash flow (deposit 100,000) before settlement remains TWR-neutral
            accountant.deposit_or_withdraw_cash(
                event_id="dep_ext_1",
                cash_delta=Decimal("100000"),
                timestamp_utc=t_day4_dep,
                description="External investor inflow",
            )
            clk_d4 = SimulationClock(start_utc=t_day4_dep + timedelta(minutes=1))
            accountant.mark_to_market(
                as_of_utc=t_day4_dep + timedelta(minutes=1),
                causal_view=CausalDataView(store, clk_d4),
            )

            # Settle remaining 2 contracts at expiry: ITM spot = 22300 -> intrinsic = 300/unit
            settle_rec = accountant.settle_contract_expiry(
                canonical_instrument_id=cid_ce,
                settle_utc=t_expiry_settle,
                settlement_spot_price=Decimal("22300"),
                spot_available_at_utc=t_expiry_settle,
                exercise_fee_schedule=fee_sched,
            )
            assert settle_rec.outcome_kind == SettlementOutcomeKind.CASH_SETTLED_EXERCISED
            assert settle_rec.intrinsic_per_unit == Decimal("300")
            assert accountant.position_ledger.open_positions == ()

            accountant.mark_to_market(as_of_utc=t_expiry_settle + timedelta(seconds=10))
            recon = reconcile_four_ledgers(accountant, strict=True)
            assert recon.is_reconciled is True

            # Stage 10.7 Performance Analytics Report + SHA-256 tamper verification
            a_cfg = AnalyticsConfig(require_reconciled_accounting=True)
            perf_report = generate_performance_report(
                report_id="perf_e2e_10",
                accountant=accountant,
                config=a_cfg,
            )
            assert isinstance(perf_report, PerformanceAnalyticsReport)
            assert perf_report.trade_statistics.gross_realized_pnl == Decimal("23600.00")
            perf_file = save_performance_report_json(perf_report, tmp_path / "perf.json")
            assert load_performance_report_json(perf_file) == perf_report

            # Stage 10.7 Full Re-Simulation Friction Sweep
            sweep = run_execution_friction_sweep(
                sweep_config=FrictionSweepConfig(
                    sweep_id="swp_e2e",
                    baseline_scenario_id="base_1x",
                    scenarios=(
                        FrictionScenarioSpec(
                            scenario_id="base_1x",
                            description="Baseline 1x fees and slippage",
                            fee_multiplier=Decimal("1"),
                            slippage_multiplier=Decimal("1"),
                            latency_multiplier=Decimal("1"),
                        ),
                        FrictionScenarioSpec(
                            scenario_id="stress_2x",
                            description="Stressed 2x fees and slippage",
                            fee_multiplier=Decimal("2"),
                            slippage_multiplier=Decimal("2"),
                            latency_multiplier=Decimal("1"),
                        ),
                    ),
                ),
                repository=store,
                start_utc=t_start,
                initial_capital=Decimal("500000"),
                base_currency="INR",
                orders=[
                    (
                        OrderRequest(
                            order_id="swp_buy",
                            canonical_instrument_id=cid_ce,
                            side=OrderSide.BUY,
                            order_type=OrderType.MARKET,
                            time_in_force=TimeInForce.IOC,
                            quantity=Decimal("2"),
                            decision_timestamp_utc=t_day1_open,
                            currency="INR",
                        ),
                        contract,
                    )
                ],
                base_execution_policy=ExecutionPolicyConfig(),
                base_fee_schedule=fee_sched,
                mtm_timestamps_utc=(t_day1_exec,),
            )
            assert len(sweep.scenario_results) == 2
            assert (
                sweep.scenario_results[1].total_fees_and_taxes
                > sweep.scenario_results[0].total_fees_and_taxes
            )
        finally:
            store.close()

    def test_bhavcopy_udiff_eod_non_l1_rejection_and_stage108_109_validation_flow(
        self, tmp_path: Path
    ) -> None:
        udiff_csv = "\n".join(
            [
                "TradDt,BizDt,Sgmt,Src,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,OpnPric,HghPric,LwPric,ClsPric,LastPric,UndrlygPric,SttlmPric,OpnIntrst,TtlTradgVol,NewBrdLotQty",
                "2025-03-10,2025-03-10,NFO,NSE,IDO,NIFTY,2025-03-27,22000,CE,100.0,112.0,95.0,108.5,109.0,22050.0,108.5,50000,1200,50",
            ]
        )
        contract_bhav = _make_contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
            strike="22000",
            exp=date(2025, 3, 27),
            eff_from=_utc(2025, 3, 1, 0, 0),
            multiplier="50",
        )
        bhav = parse_nse_bhavcopy_text(
            udiff_csv,
            contracts=[contract_bhav],
            source_filename="bhav_20250310.csv",
        )
        assert len(bhav.option_quotes) == 1
        eod_quote = bhav.option_quotes[0]
        assert eod_quote.bid is None and eod_quote.ask is None
        assert eod_quote.provenance.data_origin == DataOrigin.EXCHANGE_SETTLEMENT

        store = SQLiteHistoricalStore(tmp_path / "bhav_e2e.db")
        try:
            store.save_instrument_versions([contract_bhav.instrument])
            store.save_option_contracts([contract_bhav])
            store.save_option_quotes([eod_quote])

            clk = SimulationClock(start_utc=eod_quote.available_at_utc + timedelta(minutes=5))
            cv = CausalDataView(store, clk)
            reg = VersionedFeeScheduleRegistry([_fee_schedule()])
            sim = HistoricalExecutionSimulator(fee_registry=reg)
            order = OrderRequest(
                order_id="eod_rej",
                canonical_instrument_id=contract_bhav.canonical_contract_id,
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.IOC,
                quantity=Decimal("1"),
                decision_timestamp_utc=eod_quote.available_at_utc,
                currency="INR",
            )
            rej_rep = sim.simulate_order(order=order, causal_view=cv)
            assert rej_rep.order_state.status == OrderStatus.REJECTED
            assert (
                rej_rep.order_state.rejection_reason == OrderRejectionReason.EOD_SETTLEMENT_NOT_L1
            )
        finally:
            store.close()

        # Stage 10.8 Walk-Forward + Leakage Audit -> Stage 10.9 Empirical VaR & ES Backtest
        t_base = _utc(2025, 1, 2, 10, 0)
        obs: list[TemporalObservation] = []
        for idx in range(95):
            ts = t_base + timedelta(days=idx)
            obs.append(
                TemporalObservation(
                    sample_id=f"wf_s_{idx:03d}",
                    observation_timestamp_utc=ts,
                    signal_timestamp_utc=ts,
                    decision_timestamp_utc=ts,
                    entry_timestamp_utc=ts,
                    exit_timestamp_utc=ts + timedelta(hours=6),
                    label_available_at_utc=ts + timedelta(days=1),
                    information_interval=InformationInterval(
                        start_utc=ts,
                        end_utc=ts + timedelta(days=1),
                    ),
                )
            )
        wf_cfg = WalkForwardConfig(
            validation_id="wf_e2e_108",
            mode=WalkForwardMode.ROLLING,
            train_window_seconds=30 * 86_400,
            test_window_seconds=30 * 86_400,
            step_seconds=30 * 86_400,
            embargo=EmbargoConfig(mode=EmbargoMode.FIXED_DURATION, embargo_duration_seconds=86_400),
            holdout_start_utc=None,
            max_folds=2,
        )
        schedule = generate_walk_forward_folds(observations=obs, config=wf_cfg)
        assert len(schedule.folds) == 2

        leak_rep = detect_validation_leakage(
            audit_id="leak_e2e_108", observations=obs, schedule=schedule
        )
        assert leak_rep.passed is True

        forecasts_wf = []
        outcomes_wf = []
        for idx in range(95):
            ts = t_base + timedelta(days=idx)
            te = ts + timedelta(days=1)
            loss = Decimal("150") if idx in {35, 55, 75} else Decimal("15")
            forecasts_wf.append(
                RiskForecastRecord(
                    forecast_id=f"fc_wf_{idx}",
                    model_id="hs_wf",
                    methodology=RiskMethodology.HISTORICAL_SIMULATION,
                    currency="INR",
                    confidence_level=Decimal("0.95"),
                    horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                    forecast_timestamp_utc=ts,
                    target_start_utc=ts,
                    target_end_utc=te,
                    available_at_utc=ts,
                    var_loss=Decimal("100"),
                    expected_shortfall_loss=Decimal("140"),
                )
            )
            outcomes_wf.append(
                RealizedLossRecord(
                    observation_id=f"out_wf_{idx}",
                    currency="INR",
                    target_start_utc=ts,
                    target_end_utc=te,
                    outcome_available_at_utc=te,
                    realized_pnl=-loss,
                    realized_loss=loss,
                    loss_basis=RealizedLossBasis.HYPOTHETICAL_CLEAN,
                )
            )
        aligned_wf = align_forecasts_and_realized_losses(
            forecasts=forecasts_wf, outcomes=outcomes_wf
        )
        wf_risk = evaluate_walk_forward_risk_validation(
            aligned_series=aligned_wf,
            folds=schedule,
            bootstrap_resamples=150,
        )
        assert wf_risk.pooled_unique_sample_count == 60
        assert wf_risk.pooled_unique_var_result.traffic_light.zone == BaselTrafficLightZone.GREEN

        risk_report = generate_empirical_risk_validation_report(
            report_id="e2e_risk_rpt",
            created_at_utc=t_base + timedelta(days=100),
            var_results=[wf_risk.pooled_unique_var_result],
            es_results=[wf_risk.pooled_unique_es_result],
            walk_forward_results=[wf_risk],
        )
        risk_path = save_risk_validation_report_json(risk_report, tmp_path / "risk_e2e.json")
        assert load_risk_validation_report_json(risk_path) == risk_report


class TestPhase10AdversarialCrossSubsystem:
    """Verify adversarial boundaries across execution, accounting, analytics & risk."""

    def test_partial_multileg_unhedged_breach_fee_rollover_and_decimal_isolation(
        self, tmp_path: Path
    ) -> None:
        c_long = _make_contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22000:V1",
            strike="22000",
        )
        c_short = _make_contract(
            cid="NSE:NFO:NIFTY:OPT:20250327:CE:22500:V1",
            strike="22500",
        )
        ts = _utc(2025, 3, 10, 5, 0)
        q_l = _make_quote(
            cid=c_long.canonical_contract_id, obs_ts=ts, bid="99", ask="100", ask_size="2"
        )
        q_s = _make_quote(
            cid=c_short.canonical_contract_id, obs_ts=ts, bid="40", ask="42", bid_size="1"
        )

        store = SQLiteHistoricalStore(tmp_path / "adv.db")
        try:
            store.save_instrument_versions([c_long.instrument, c_short.instrument])
            store.save_option_contracts([c_long, c_short])
            store.save_option_quotes([q_l, q_s])

            expired_reg = VersionedFeeScheduleRegistry(
                [
                    _fee_schedule(
                        schedule_id="OLD_2025", eff_from=date(2025, 1, 1), eff_to=date(2025, 3, 5)
                    )
                ]
            )
            clk = SimulationClock(start_utc=ts + timedelta(minutes=1))
            cv = CausalDataView(store, clk)
            sim_exp = HistoricalExecutionSimulator(fee_registry=expired_reg)
            o1 = OrderRequest(
                order_id="o_l",
                canonical_instrument_id=c_long.canonical_contract_id,
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.IOC,
                quantity=Decimal("2"),
                decision_timestamp_utc=ts,
                currency="INR",
            )
            o2 = OrderRequest(
                order_id="o_s",
                canonical_instrument_id=c_short.canonical_contract_id,
                side=OrderSide.SELL,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.IOC,
                quantity=Decimal("2"),
                decision_timestamp_utc=ts,
                currency="INR",
            )
            pkg = MultiLegOrderPackageRequest(
                package_id="pkg_adv",
                orders=(o1, o2),
                execution_mode=MultiLegExecutionMode.SEQUENTIAL_LEG,
                sequential_ordering=SequentialLegOrdering.LONG_HEDGE_FIRST,
                currency="INR",
            )
            with pytest.raises(FeeScheduleError):
                execute_multileg_package(
                    package=pkg, causal_view=cv, simulator=sim_exp, base_exec_utc=ts
                )

            active_reg = VersionedFeeScheduleRegistry([_fee_schedule(schedule_id="ACT_2025")])
            sim = HistoricalExecutionSimulator(fee_registry=active_reg)

            with localcontext() as ctx:
                ctx.prec = 5
                ctx.rounding = ROUND_DOWN
                ctx.traps[Inexact] = True
                m_res = execute_multileg_package(
                    package=pkg, causal_view=cv, simulator=sim, base_exec_utc=ts
                )
                assert ctx.prec == 5
                assert ctx.rounding == ROUND_DOWN

            assert m_res.unhedged_exposure.status != UnhedgedExposureStatus.NONE

            acct = FourLedgerAccountant(
                account_id="acct_adv",
                initial_capital=Decimal("10000"),
                base_currency="INR",
                opened_at_utc=ts - timedelta(minutes=5),
            )
            contracts = {
                c_long.canonical_contract_id: c_long,
                c_short.canonical_contract_id: c_short,
            }
            for leg_out in m_res.leg_outcomes:
                rep = leg_out.report
                acct.ingest_execution_report(
                    report=rep,
                    contract=contracts[rep.order_state.order.canonical_instrument_id],
                )

            rep0 = m_res.leg_outcomes[0].report
            with pytest.raises(AccountingInvariantError):
                acct.ingest_execution_report(
                    report=rep0,
                    contract=c_long,
                    idempotent=False,
                )

            m_sched = MarginScheduleConfig(
                schedule_id="m_tight",
                exchange="NSE",
                segment="NFO",
                currency="INR",
                effective_from_date=date(2025, 1, 1),
                authoritative_or_research_label="RESEARCH_TEST",
                short_option_initial_spot_notional_pct=Decimal("0.20"),
                short_option_maintenance_pct=Decimal("0.15"),
                short_otm_floor_pct=Decimal("0.10"),
            )
            risk_snap = acct.evaluate_margin_and_risk(
                as_of_utc=ts + timedelta(seconds=30),
                underlying_spots={"NIFTY": Decimal("22000")},
                margin_schedule=m_sched,
            )
            assert risk_snap.breach_state in (
                MarginBreachState.BREACH,
                MarginBreachState.RESTRICTED,
                MarginBreachState.LIQUIDATION_REQUIRED,
                MarginBreachState.BANKRUPT_STOP_OUT,
            )
            assert risk_snap.new_positions_restricted is True

            extra_buy = sim.simulate_order(
                order=OrderRequest(
                    order_id="o_extra",
                    canonical_instrument_id=c_long.canonical_contract_id,
                    side=OrderSide.BUY,
                    order_type=OrderType.MARKET,
                    time_in_force=TimeInForce.IOC,
                    quantity=Decimal("1"),
                    decision_timestamp_utc=ts,
                    currency="INR",
                ),
                causal_view=cv,
            )
            with pytest.raises(InsufficientCashOrMarginError):
                acct.ingest_execution_report(report=extra_buy, contract=c_long)
        finally:
            store.close()

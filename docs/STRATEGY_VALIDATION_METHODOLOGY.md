# OptionsLab Phase 12 — Strategy Empirical Validation & Research Methodology

**Document Status:** Phase 12.1 Validation & Model-Risk Design — **Synchronized with Phase 12.8 Implementation**

**Phase 12.1 Design Baseline:** `ae610503e611d99f093d3acedb3a47e208117b36`

**Scope:** Causal historical backtesting, multi-day purge/embargo mechanics, statistical hypothesis testing, spread/friction counterfactual sweeps, and empirical validation gates reusing Phases 10 and 11 (`strategy/validation.py`, orchestrated as Stage 8 in `strategy/pipeline.py`).

---

## 1. Epistemic Standard & Repository Baseline Disclosure

Positive backtest Sharpe or theoretical EV **never proves strategy validity** without strict out-of-sample, leakage-free, friction-adjusted, multiple-testing-controlled evidence.
- **Current Repository State:** Zero multi-year historical NSE OHLCV, Bhavcopy, option-chain, or VIX archives exist inside OptionsLab (`tests/fixtures/` holds only `upstox_nse_bod_sample.json`). Therefore, **zero options strategy family is empirically validated today**. All Phase 12.7 tests runnable in-repo use synthetic data and remain stamped `EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY` (`is_synthetic=True`).

---

## 2. Exact Phase 10 & Phase 11 Infrastructure Reuse

| Validation Layer | Exact Reused Phase 10 / 11 Symbols | Role in Strategy Validation |
|---|---|---|
| **Causal Replay** | `HistoricalRepository`, `verify_dataset_snapshot`, `SimulationClock`, `CausalDataView` | Enforces `available_at_utc <= clock_utc` on every bar, chain, quote, and instrument version. |
| **Execution, Liquidity & Fees** | `HistoricalExecutionSimulator`, `evaluate_quote_liquidity`, `price_order_against_quote`, `VersionedFeeScheduleRegistry`, `calculate_transaction_costs`, `run_execution_friction_sweep` | Enforces observed bid/ask fills vs EOD rejection, impact slippage, and versioned charges. |
| **Accounting & Settlement** | `FourLedgerAccountant`, `VersionedMarginScheduleRegistry`, `compute_margin_requirement`, `process_contract_expiry_settlement`, `reconcile_four_ledgers` | FIFO lots, spread-capped & CSP margin tracking, LONG ITM exercise STT on notional, 6-pair ledger reconciliation. |
| **Flow-Neutral Performance** | `generate_performance_report`, `compute_cash_flow_aware_returns`, `compute_drawdown_summary`, `compare_against_benchmark` | Computes TWR/IRR returns, drawdowns, Sharpe, Sortino, and benchmark differentials cleanly. |
| **Purged Walk-Forward & Holdout** | `generate_walk_forward_folds`, `apply_purging_and_embargo`, `detect_validation_leakage`, `HoldoutRegistry`, `run_controlled_parameter_selection`, `compute_deflated_sharpe_ratio`, `compute_benjamini_hochberg_fdr`, `compute_block_bootstrap_ci` | Purges training/calibration samples overlapping multi-day option holding windows, isolates locked holdout, and controls multiple-testing bias. |
| **Risk Calibration & Regime Breakdown** | `evaluate_var_backtest` (`var_tests.py` — Kupiec/Christoffersen/Basel), **`evaluate_es_calibration`** (`es_tests.py` — Acerbi–Székely $Z_1/Z_2$, McNeil–Frey), `evaluate_regime_stratified_validation`, `run_controlled_robustness_analysis` | Validates ex-ante `VaR_95` and `ES_95` predictions against realized losses and decomposes OOS performance across causal regimes. |

---

## 3. Causal Backtest & Multi-Day Purge Mechanics (`InformationInterval` Fix)

1. **Decision Timestamp vs. Execution Latency:**
   - Recommendations execute at $t_{\text{decision}}$ strictly using `CausalDataView` (`available_at_utc <= t_decision`), ensuring previous-day post-close Bhavcopy data (`18:30 IST`) cannot leak into same-day (`15:25 IST`) signals.
   - Entry order pricing occurs at $t_{\text{exec}} = t_{\text{decision}} + \Delta_{\text{latency}}$ (next available quote / bar) rather than simultaneously at the signal bar's closing mid.
2. **Valid `InformationInterval` Boundaries (`backtesting/validation/models.py`):**
   - `TemporalObservation` enforces `information_interval.start_utc <= observation_timestamp_utc`. Therefore, each observation's `InformationInterval` anchors at `start_utc = min(observation_timestamp_utc, t_decision)` and spans through `end_utc = max(t_label_available, t_exit)` (and populates `leg_intervals` up to back-month $T_{\text{back}}$ for multi-expiry spreads via `apply_purging_and_embargo`).
   - Walk-forward splits apply **both** pre-evaluation purging (`pre_eval_purge_gap_seconds`) and post-evaluation embargo (`embargo_seconds >= max_holding_days`) so neither training models nor discrete `RankingWeightSpec` calibration overlaps test evaluation windows.
3. **Locked Holdout Discipline (`HoldoutRegistry`):**
   - At least 20% of multi-year history stays quarantined behind `HoldoutRegistry`. Only frozen finalized parameters & weights evaluate the holdout once (`HoldoutAccessError` blocks tuning reuse).

---

## 4. Standardized Benchmark Hierarchy

Every ML-conditioned strategy & ranking policy MUST outperform non-ML benchmarks out-of-sample on an identical daily capital/opportunity calendar (abstained signal days earn `0` excess return over cash, ensuring no cherry-picking over active days):

- **B0 — Cash / Risk-Free Reserve Benchmark:** Baseline zero-option risk-free allocation.
- **B1 — Fixed Unconditional Option Rule:** Mechanical systematic structure (e.g., fixed weekly 20-delta Iron Condor / Bull Put Spread where applicable) executed with identical fee, margin, and L1 spread constraints.
- **B2 — 3-State Rule-Based Hysteresis Regime Heuristic:** Maps the 3 exact states emitted by `RuleBasedHysteresisClassifier` (`LOW_VOLATILITY`, `NORMAL_VOLATILITY`, `HIGH_VOLATILITY_STRESS`) paired with `RegimeTrendDescriptor` deterministically (e.g., Bull Call Spread on `UPTREND` + `LOW/NORMAL_VOLATILITY`; Iron Condor on `RANGE_BOUND` + `NORMAL_VOLATILITY`; Cash Reserve `ABSTAIN` during `HIGH_VOLATILITY_STRESS`), without complex ML or calibrated ranking weights.
- **B3 — Equal-Weight 5-Objective Pareto Baseline:** Identical Stage 1–3 pipeline using unoptimized equal weights ($w_i = 0.20$ each on $U(c)$) to test whether `WALK_FORWARD_CALIBRATED` weights genuinely improve OOS utility over simple equal weighting.

---

## 5. Statistical Tests, Spread-Widening Counterfactuals & Risk Calibration

1. **Corrected Deflated Sharpe Ratio (`DSR`) Sign Convention (`backtesting/validation/statistics.py`):**
   - `compute_deflated_sharpe_ratio` computes `deflated_sharpe_probability = standard_normal_cdf(z_dsr)` ($\text{DSR} \in (0, 1)$, higher = stronger evidence against selection-bias null $\text{SR}_0^*$).
   - Acceptance threshold requires **`DSR >= 0.95`** (equivalently $1 - \text{DSR} \le 0.05$).
2. **Benjamini–Yekutieli FDR Over Daily Return Differentials:**
   - For each tested `(strategy_family, config, weight_vector)` hypothesis vs `B1` and `B2`, construct a calendar-aligned daily mark-to-market net return differential series $d_t = r_t^{\text{cand}} - r_t^{\text{bench}}$ across ALL OOS evaluation days (scoring abstained days as cash reserve return = `0` excess).
   - Compute a centered block-bootstrap (resampling centered residual blocks around $H_0: \mu_d = 0$, paired with `compute_block_bootstrap_ci` for confidence bounds) or Newey–West HAC one-sided p-value $p_m = \mathbb{P}_{H_0}(\bar{d} \ge \bar{d}_{\text{obs}})$ cleanly accounting for multi-day autocorrelation, and pass all `(hypothesis_id, p_value)` pairs across candidate families to **`compute_benjamini_hochberg_fdr(..., dependence_mode=ARBITRARY_DEPENDENCE)`** (BY harmonic correction).
3. **Genuine L1 Spread-Widening + Execution Friction Sweeps:**
   - Because `backtesting.analytics.run_execution_friction_sweep` scales bps slippage/impact/fees/EOD fallback bps **without** widening observed L1 `(ask - bid)` spreads (`backtesting/execution/pricing.py:216`), `strategy/validation.py` performs a **two-layer friction stress**:
     - Layer A: Dynamically widen observed L1 half-spreads by `1.5x` and `2.0x` inside `ChainContractQuote` counterfactuals *before* Stage 1 generation/evaluation (re-evaluating liquidity, entry debit/credit, and exit friction).
     - Layer B: Execute `run_execution_friction_sweep` on realized backtest order histories (`1.0x`, `1.5x`, `2.0x` slippage/fee multipliers).
4. **VaR & ES Calibration Backtests (`var_tests` + `es_tests`) with Adequate Power:**
   - Verify predicted strategy downside risk using BOTH **`evaluate_var_backtest`** (Kupiec POF, Christoffersen IND/CC, Basel traffic light) and **`evaluate_es_calibration`** (Acerbi–Székely $Z_1/Z_2$, McNeil–Frey bootstrap).
   - **Sample Power Requirement (Resolving 30-DTE Thinning Collapse):** Because `evaluate_var_backtest` / `evaluate_es_calibration` thin overlapping horizons to non-overlapping observations when `thin_overlapping_for_inference=True` (3 years of 30-DTE cycles gives only ~36 points, below the $\ge 60$ threshold and $\approx 1.8 < 5$ expected 95% breaches), empirical tail validation requires **both**:
     - Daily 1-day-ahead portfolio MTM ES calibration across **$\ge 500$ trading days** (yielding $\ge 25$ expected 95% breaches), AND
     - Expiry/horizon-level strategy evaluation over **either $\ge 5$ years of monthly expiries ($\ge 60$ independent cycles) OR $\ge 100$ non-overlapping weekly ($5\text{–}7$ DTE) cycles**.

---

## 6. Mandatory Acceptance Thresholds for `EMPIRICALLY_VALIDATED`

A strategy family reaches `EMPIRICALLY_VALIDATED` status **only when ALL criteria pass simultaneously on `DataOrigin.OBSERVED` historical data**:

| Gate | Minimum Acceptance Criterion | Verdict on Failure |
|---|---|---|
| **Sample, Cycles & Regimes** | $\ge 5$ years (monthly strategies) or $\ge 3$ years / $\ge 500$ trading days + $\ge 100$ non-overlapping weekly trades; covers $\ge 2$ causal regimes and $\ge 4$ purged OOS folds ($\ge 60$ non-overlapping trades) | `INCONCLUSIVE_INSUFFICIENT_DATA` |
| **Net Friction Survival** | Positive pooled OOS net return & Sharpe after L1 spread + latency/impact slippage + full fees + LONG ITM exercise STT; stays positive net EV under **`1.5x` L1 spread-widening + `1.5x` friction sweep** | `FAIL_FRICTION_FRAGILE` |
| **Benchmark & Multiple Testing** | Outperforms B1 & B2 on aligned daily OOS return differentials with **BY FDR $q \le 0.05$** AND **Deflated Sharpe $\text{DSR} \ge 0.95$** | `FAIL_BENCHMARK_NOT_BEATEN` |
| **Stability & Sensitivity** | Positive net OOS return in $\ge 65\%$ of walk-forward folds and stable rank/profitability under $\pm 0.05\Delta$ strike, $\pm 5$-day DTE, $+1$ bar delay, and $\pm 20\%$ weight perturbations (`run_controlled_robustness_analysis`) | `FAIL_INSTABILITY_ACROSS_FOLDS` |
| **Tail Risk & ES Calibration** | Daily 1-day & cycle ES passes `evaluate_var_backtest` (Kupiec/Christoffersen) and `evaluate_es_calibration` (Acerbi–Székely $Z_1/Z_2$) within tolerance; max drawdown within configured ceiling | `FAIL_TAIL_RISK_EXCEEDED` |
| **One-Shot Holdout Check** | Single execution against locked holdout (`HoldoutRegistry`) confirms positive net risk-adjusted return without structural collapse vs OOS folds | `FAIL_HOLDOUT_DEGRADATION` |
| **ML Provenance Gate** | Every ML input carries `ValidationVerdict.PASS`, `EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED`, `is_synthetic_data=False`, and non-`CRITICAL` monitoring health | `FAIL_UNVALIDATED_ML_DEPENDENCY` |

Synthetic runs (`DataOrigin.SYNTHETIC`, `is_synthetic_data=True`) NEVER satisfy `EMPIRICALLY_VALIDATED` regardless of test metrics. Furthermore, inside the unified pipeline (`strategy/pipeline.py`), `StrategyPipelineResult.is_empirically_validated` remains `False` unless a non-synthetic `EMPIRICALLY_VALIDATED` `StrategyValidationReport` matches all recommended strategy families. (See `docs/STRATEGY_VALIDATION_ENGINE.md` for implemented Stage 12.7 APIs: `assess_empirical_data_availability`, `build_spread_widened_chain_universe`, `build_spread_widened_counterfactual`, `compute_centered_block_bootstrap_excess_pvalue`, and `validate_strategy_evidence`.)

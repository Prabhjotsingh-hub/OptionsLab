# OptionsLab — Statistical Performance Evaluation & Model Validation Methodology

**Phase:** 10.1 (Design Only — Zero Production Code)  
**Baseline:** `master` @ `581efd94442d5ae66573fd99e547e1cae129d15c`  
**Scope:** Strategy Performance Metrics, Out-of-Sample Walk-Forward Protocols, Multiple-Testing Controls, Empirical VaR/ES Backtesting & Independent Oracle Plan

---

## 1. Comprehensive Strategy Performance Evaluation Framework

All performance analytics consume immutable `EquityCurvePoint`, `ClosedTradeRecord`, `OrderRecord`, `TransactionCostBreakdown`, and `PortfolioExposureSnapshot` series from the accounting engine. Return calculations use **committed equity capital** $E_0 + \text{NetExternalFlows}$ (never option debit/credit alone) so credit-spread or short-gamma books do not produce division-by-zero or artificially infinite returns.

### 1.1 Portfolio Return, Drawdown & Risk-Adjusted Metrics

| Metric | Mathematical Formula | Explicit Assumptions & When Forbidden / Misleading |
| :--- | :--- | :--- |
| **Total Return ($R_{\text{tot}}$)** | $(E_T - E_0 - F_{\text{net}}) / (E_0 + F_{\text{net,weighted}})$ (Dietz/time-weighted when flows occur) | Requires positive initial & active capital base; sensitive to uninvested idle cash allocation |
| **Annualized Return (CAGR)** | $(1 + R_{\text{tot}})^{N_{\text{yr}} / T_{\text{obs}}} - 1$ ($N_{\text{yr}} = 252$ trading days or ACT/365) | **FORBIDDEN** when sample duration $< 90$ calendar days or $< 30$ periodic equity marks, OR when strategy trades episodically with massive idle periods (`ANNUALIZATION_SUPPRESSED` flag emitted; raw period return shown instead) |
| **Maximum Drawdown ($\text{MDD}$)** | $\max_{0 \le s \le t \le T} \frac{E_s - E_t}{E_s}$ (both `%` and absolute `INR`/`USD`) | Mark-to-market frequency dependent; EOD snapshots understate intraday short-gamma tail spikes (mitigated when intraday 1m/15m marks are available) |
| **Max Drawdown Duration** | $\max_t (t - \arg\max_{s \le t} E_s)$ in calendar days & trading bars | Explicitly notes ongoing unrecovered drawdown at backtest end (`is_recovered = False`) |
| **Excess Sharpe Ratio** | When idle cash earns aligned risk-free carry: $\frac{\bar{r}_p - \bar{r}_f}{s_{r_p - r_f}} \cdot \sqrt{P_{\text{ann}}}$. When `idle_cash_yield == 0` (default): raw Sharpe $\frac{\bar{r}_p}{s_{r_p}} \cdot \sqrt{P_{\text{ann}}}$ flagged `ZERO_CASH_YIELD_ASSUMED` to avoid double-penalizing uninvested cash by `-r_f` | **Severely misleading for asymmetric options returns** (selling OTM puts/strangles exhibits high positive mean and tiny variance before sudden -10$\sigma$ crash!). Must never be reported without Skewness, Kurtosis, Tail ES, and Sortino/Calmar! Halted cleanly (`None`) on `ACCOUNT_RUIN_REACHED` ($E_t \le 0$) to avoid sign-inversion on negative equity; marked `NON_GAUSSIAN_OPTIONS_SKEW` automatically when $|\text{skew}| > 0.5$ or excess kurtosis $> 3$ |
| **Sortino Ratio** | $\frac{\bar{r}_{\text{excess}}}{\sqrt{\frac{1}{T}\sum_t \min(0, r_t - \tau)^2}} \cdot \sqrt{P_{\text{ann}}}$ (MAR $\tau = r_{f,t}$ or $0$) | Requires sufficient negative return observations ($N_{\text{neg}} \ge 10$); returns `None` rather than infinite/unstable ratios when $N_{\text{neg}} < 10$ |
| **Calmar Ratio** | $\text{CAGR} / \text{MDD}_{\%}$ | Requires sample $\ge 1$ year AND $\text{MDD}_{\%} > 0$; suppressed otherwise |
| **Tail Loss / Empirical 95% & 99% Daily ES** | `core.risk.compute_empirical_var_es` on periodic portfolio P&L / returns | Captures left-tail severity missed by variance-based Sharpe |

### 1.2 Trade-Level, Utilization, Friction & Benchmark Metrics
- **Profit Factor:** $\sum \text{WinNetPnL}_i / |\sum \text{LossNetPnL}_j|$ (returns `None` if losses $= 0$). Sensitive to holding overlapping multi-leg strategies; evaluated at **strategy-instance level** cleanly (`PortfolioStrategy`), not artificially counting 4 legs of 1 condor as 4 separate trades!
- **Win Rate, Avg Win, Avg Loss & Expectancy:** Calculated over closed strategy cycles (`win_rate`, `avg_win`, `avg_loss`, $\text{Expectancy} = p_w \cdot \overline{W} - (1 - p_w) \cdot |\overline{L}|$, plus `payoff_ratio = avg_win / |avg_loss|`).
- **Distributional Moments:** Sample skewness & excess kurtosis of daily MTM returns, worst single-day and worst 5-day rolling losses.
- **Turnover & Execution Friction Attribution:**
  - *Premium & Notional Turnover:* $\sum |\text{fill\_notional}| / \overline{\text{Equity}}$ and contract turnover.
  - *Fee & Slippage Drag:* `total_fees_and_taxes / gross_pnl` and `modeled_slippage_drag / gross_pnl` (always reported even when gross P&L is zero or negative!).
- **Capital Utilization, Overlap & Exposure:**
  - *Overlapping Trade Handling:* Periodic mark-to-market equity curve aggregates *all concurrent open positions naturally* without double-counting overlapping trade windows; trade-level stats track concurrency count (`max_concurrent_strategies`, `avg_concurrent_margin_used`).
  - *Idle Cash Treatment:* Idle unencumbered cash earns configured risk-free/sweep benchmark (`0` by default unless explicit `cash_yield_schedule` enabled), preventing artificial zero-beta inflation.
  - *Gross Leverage & Delta Exposure:* Mean and 95th-percentile `margin_utilization = margin_used / equity` and `gross_option_notional / equity`.
- **Benchmark Comparisons:** Compared over identical calendar & cost boundaries against: (a) Underlying Spot Buy-and-Hold (`adjusted_close` total return), (b) Risk-Free Cash Reserve (`T-Bill` / `MIBOR` benchmark), and (c) Optional Simple Systematic Options Baseline (e.g., 1x-notional rolled ATM Covered Call / Straddle Carry with identical execution cost schedule).

---

## 2. Out-of-Sample Validation & Research Integrity Protocol

### 2.1 Why Random Train/Test Splitting Is Invalid
Random shuffling / standard k-fold cross-validation violates two fundamental properties of financial options time series:
1. **Serial Autocorrelation & Overlapping Multi-Day Payoffs:** An option trade held across 14 days overlaps adjacent observations. Random splitting places Tuesday inside the training set and Wednesday's linked MTM decay / spot level inside the test set—leaking exact trajectory information across folds.
2. **Volatility Regime Clustering & Non-Stationarity:** Implied volatility regimes (calm carry vs high-VIX crash crises like Mar 2020) persist across weeks. Random sampling learns regime-specific crisis peaks in-sample and evaluates adjacent rebound days out-of-sample.

### 2.2 Mandatory Chronological Protocol (`WalkForwardValidator`)

```text
|<---------- Full Chronological Dataset [T_start .. T_end] ---------->|
|<----- Train Window ----->|<Purge>|<Embargo>|<-- Validation -->|<Locked Holdout>|
                                                  (Rolling or Expanding Windows)
```

1. **Three-Way Strict Chronological Split:**
   - **Discovery / In-Sample Training Window:** Strategy rule specification & parameter selection.
   - **Out-of-Sample Walk-Forward Validation Windows (Rolling or Expanding):**
     - Supports configurable **Rolling** (`fixed train length + step`) and **Expanding** (`anchored start + step`) splits.
     - **Purging (`purge_duration` $\ge$ max trade holding horizon):** Removes any training trade whose exit/expiry extends past `val_start_utc` so label overlap cannot leak into validation, while enforcing **`NO_NEW_ENTRIES_NEAR_FOLD_END`** (no opening trades inside `train_end - dte_horizon` unless settled causally before purge cutoff)!
     - **Embargo (`embargo_duration`, e.g., 1–5 trading sessions):** Adds a strict post-purge buffer before `val_start_utc` to neutralize short-horizon serial/volatility autocorrelation.
   - **Final Locked Holdout Set (`locked_holdout_pct`, e.g., most recent 20%):**
     - Cryptographically sealed via a **Holdout Evaluation Registry (`holdout_access_log`)**. Tuning parameters against the locked holdout invalidates the holdout certificate (`HOLDOUT_CONTAMINATION_DETECTED`). Only **one** immutable final candidate specification selected from Walk-Forward OOS may ever run on the locked holdout!
2. **Regime Segmentation Matrix:** Automatically segments OOS results across:
   - *Volatility Regimes:* Quantile buckets of lagged trailing realized vol or India VIX (e.g., Low Vol $< P_{33}$, Normal $[P_{33}, P_{67}]$, Crisis Stress $> P_{67}$).
   - *Underlying Trend Regimes:* Trailing return terciles (Bull, Range-Bound, Bear).
   - *Option Expiration Proximity:* Expiry-week (high gamma / pin risk) vs non-expiry weeks.
3. **Multiple-Testing, Selection Bias & Parameter Stability Controls:**
   - Tracks **`N_trials` (total parameter/rule variants evaluated across researcher experiments)** persistently inside the experiment tracker.
   - Computes **Deflated Sharpe Ratio (DSR — Bailey & López de Prado)** adjusting observed Sharpe for `N_trials`, sample non-normality ($\hat{\gamma}_3$ skewness, $\hat{\gamma}_4$ kurtosis), and effective track record length!
   - Applies **Benjamini–Hochberg FDR** (`q <= 0.05` / `0.10`) when screening parameter grids across sensitivity sweeps (`2D parameter plateau check`: fragile sharp needle peaks flagged `OVERFIT_PARAMETER_SPIKE`).
   - Requires minimum observation thresholds (`min_oos_trades >= 30`, `min_oos_trading_days >= 126`, minimum distinct expiry cycles `>= 6`) before generating statistical acceptance pass/fail verdicts.
4. **Uncertainty Estimates:** Reports non-parametric **Stationary / Circular Block Bootstrap** 95% confidence intervals (preserving serial volatility dependence via random geometric block lengths) on OOS mean return, Sharpe, Sortino, and Max Drawdown.

---

## 3. Empirical Risk-Model Validation Framework (Phase 8 & Phase 9 VaR / Expected Shortfall)

> **Critical Engineering Distinction:** Passing unit tests (`pytest`) proves **mathematical/implementation correctness** (given inputs $\Sigma, S_0, \alpha$, BSM/Monte Carlo computes exact values per specification). It **never proves empirical calibration or predictive adequacy** on historical markets. Stage 10.9 tests empirical reliability separately.

### 3.1 Strict Clean-Backtest P&L Alignment Protocol (Basel / FRTB Discipline)
Suppose at end-of-day $t$, the portfolio holds composition $\Pi_t$ and Phase 9 computes $h$-day forecast $(\text{VaR}_{\alpha, t}, \text{ES}_{\alpha, t})$. Comparing $\text{VaR}_{\alpha, t}$ against *actual next-period trading P&L* mixes VaR model error with new trades/intraday turnover executed between $t$ and $t+h$!
Stage 10.9 therefore requires computing:
1. **Frozen-Portfolio Hypothetical Clean Loss ($L^{\text{hypo}}_{t, t+h}$):** Revalues the exact **frozen composition $\Pi_t$** from $t$ to $t+h$ using observed market spot, chain/IV, and FX snapshots at $t+h$ (and Phase 2 expiry payoff if an option in $\Pi_t$ matures at $t+h$, consistent with the horizon model!), excluding new trades, fees from new orders, and intraday balance changes. Missing $t+h$ marks on any leg in $\Pi_t$ **must never** silently substitute `0`: the window is excluded into `unbacktested_window_count` (or explicitly flagged `THEORETICAL_REVAL_FORECAST_AUDIT` if model IV fallback is opted in).
2. **Actual Dirty Loss ($L^{\text{actual}}_{t, t+h}$):** Logged separately for operational reconciliation and cost-impact monitoring (monitoring $\text{HPL}$ vs $\text{APL}$ divergence).
3. **Exact Forecast Horizon & Proxy Alignment:** $h_{\text{forecast}}$ must match observed evaluation window $t \to t+h$ identically, and rolling tests with $h > 1$ day must specify non-overlapping windows or overlapping autocorrelation caveats explicitly!

### 3.2 Statistical VaR & Expected Shortfall Validation Tests

Define binary exception indicator $I_t = \mathbf{1}\{L^{\text{hypo}}_{t, t+h} > \text{VaR}_{\alpha, t}\}$ over $N$ aligned non-overlapping test windows ($p = 1 - \alpha$, expected exceptions $\mathbb{E}[x] = p N$):

| Test / Metric | Null Hypothesis & Statistic | Interpretation, Power & Limitations |
| :--- | :--- | :--- |
| **Kupiec POF (Unconditional Coverage, 1995)** | $H_0: \hat{p} = p = 1-\alpha$. $LR_{\text{uc}} = -2 \ln\left[\frac{(1-p)^{N-x} p^x}{(1-\hat{p})^{N-x}\hat{p}^x}\right] \sim \chi^2(1)$ (edge-guarded when $x=0$ or $x=N$) | Checks overall hit rate only; **blind to exception clustering!** At $99\%$ VaR ($p=0.01$) with $N=250$ days, only $\mathbb{E}[x] = 2.5$ exceptions occur, giving very low statistical power against moderate miscalibration |
| **Christoffersen Markov Independence (1998)** | $H_0: \pi_{01} = \pi_{11}$ (exception probability independent of prior-day hit). $LR_{\text{ind}} = -2 \ln\left[\frac{(1-\hat{\pi})^{n_{00}+n_{10}}\hat{\pi}^{n_{01}+n_{11}}}{(1-\hat{\pi}_{01})^{n_{00}}\hat{\pi}_{01}^{n_{01}}(1-\hat{\pi}_{11})^{n_{10}}\hat{\pi}_{11}^{n_{11}}}\right] \sim \chi^2(1)$ | Explicitly detects **volatility-regime clustering** (failure of parametric/constant covariance models during Indian crisis bursts where 4–5 crashes cluster back-to-back) |
| **Christoffersen Joint Conditional Coverage** | $LR_{\text{cc}} = LR_{\text{uc}} + LR_{\text{ind}} \sim \chi^2(2)$ | Rejects models failing *either* unconditional rate OR temporal independence |
| **Basel Traffic Light Zones** | For 250-day $99\%$ VaR window: `GREEN` ($0\text{–}4$), `YELLOW` ($5\text{–}9$), `RED` ($\ge 10$) | Operational regulatory benchmark; complements formal $p$-values on $N \approx 250$ windows |
| **McNeil–Frey Expected Shortfall Tail Test (2000)** | Standardizes tail residuals on exception days ($I_t = 1$): $Z_t = (L_t - \text{ES}_{\alpha,t}) / \sigma_t$ (or normalized $(L_t - \text{ES}_{\alpha,t}) / \text{ES}_{\alpha,t}$); tests one-sided mean zero via bootstrap ($H_0: \mathbb{E}[L_t - \text{ES}_{\alpha,t} \mid L_t > \text{VaR}_{\alpha,t}] \le 0$) | Only evaluates severity *conditional on VaR hits*; requires sufficient exceptions ($x \ge 10\text{–}15$ or lower $\alpha=0.95$) to achieve non-degenerate power |
| **Acerbi–Szekely Direct ES Tests ($Z_1$ & $Z_2$, 2014)** | Under positive-loss convention ($L_t = V_0 - V_h > 0$, filtered to windows with $\text{ES}_{\alpha,t} > 0$): $Z_2 = 1 - \frac{1}{N(1-\alpha)}\sum_{t=1}^N \frac{L_t I_t}{\text{ES}_{\alpha,t}}$ ($\mathbb{E}[Z_2] = 0$ under exact calibration; negative values $Z_2 < 0$ indicate ES underestimation!); $Z_1 = 1 - \frac{1}{\sum I_t}\sum_{I_t=1}\frac{L_t}{\text{ES}_{\alpha,t}}$ conditions directly on hits (non-positive ES forecasts trigger residual form $L_t - \text{ES}_{\alpha,t}$ without zero/negative division) | Non-parametric, elicitable directly with joint $(\text{VaR}, \text{ES})$ without requiring standalone parametric volatility $\sigma_t$; uses bootstrap critical values |
| **Empirical vs. Model Coverage Breakdown** | Compares Empirical coverage gaps separately across Historical (`calculate_portfolio_historical_var_es`), Parametric Delta-Normal (`calculate_portfolio_parametric_delta_normal_var_es`), and Multi-Factor MC (`calculate_portfolio_monte_carlo_var_es`), flagging unmodeled factor proxies (`missing_risk_factors`) | Explicitly surfaces Delta-Normal under-coverage on short-gamma books and rolling covariance lag drift |

---

## 4. Independent Numerical Verification & Precision Architecture

### 4.1 Decimal vs. Statistical Boundary (`ADR-003` Compliance)
1. **Strict Pure-`Decimal` Accounting & Exception Counting (`backtesting/` Core):**
   - Trade cash flows, multi-leg fills, fee/STT charges, FIFO lot matching, equity curve points, drawdown percentages/durations, dietz returns, VaR exception counts ($x, n_{00}, n_{01}, n_{10}, n_{11}$), and log-likelihood $LR_{\text{uc}}/LR_{\text{ind}}/LR_{\text{cc}}$ / Acerbi–Szekely $Z_1, Z_2$ ratios can all be evaluated deterministically in isolated `Decimal` contexts (`core/covariance.py` already provides pure-`Decimal` `_ln_ratio_working`, and `core/pricing.py` provides pure-`Decimal` CDF).
2. **Optional Vectorized Statistics Boundary (`scipy` / `numpy` Deferred Until Approval):**
   - Currently `pyproject.toml` does **not** depend on `numpy` or `scipy`. Stage 10.1 preserves zero dependency changes.
   - Closed-form pure-Python `Decimal` regularized incomplete gamma (`Q(df/2, x/2)`) handles $\chi^2(1)$ and $\chi^2(2)$ p-values identically without needing external wheels! Should Stage 10.7/10.9 later authorize optional `scipy` / `numpy` for large block bootstraps ($B=10{,}000$), that module must stay isolated outside `core/` and reconcile within $\le 10^{-12}$ against pure-`Decimal` reference fixtures.

### 4.2 Mandatory Oracle & Reconciliation Verification Matrix (Stages 10.2–10.10)
Every Stage 10 implementation milestone must pair module unit tests with independent hand-verified / external numerical oracles:
1. **Cash-Flow & Charge Oracle:** Multi-leg butterfly / condor entry & exit verified penny-for-penny against independent spreadsheet/statutory tax breakdown (confirming `StampDuty` buy-only, `STT` sell/exercise distinction, `GST` on taxable base only).
2. **Short-Option Equity Neutrality Oracle:** Verify Cash $+5{,}000 - c$ paired with MTM $-5{,}000$ holds `Equity_after - Equity_before == -c` identically.
3. **FIFO Partial Close Oracle:** Buy 10 lots @ 100 + Buy 10 lots @ 120, Sell 15 lots @ 130 -> exact FIFO Realized Gross $= 10(30) + 5(10) = 350 \times m$, remaining Unrealized basis $= 5 \times 120 \times m$.
4. **Expiry Cash vs. Physical Settlement Oracle:** Exact parity with `core.payoff.calculate_contract_expiry_payoff` plus Exercise STT deduction & position closure at expiry timestamp.
5. **Corporate Action 2:1 Bonus / Split Oracle:** Open `1` contract $K=2000, m=250$ transitions to `1` contract $K=1000, m=500$ with zero artificial realized/unrealized P&L spike on ex-date!
6. **Drawdown & Annualization Oracle:** Known peak-to-trough deterministic step equity curve matching exact analytical MDD%, recovery duration, and suppression flag when duration $< 90$ days.
7. **Walk-Forward Purge/Embargo Boundary Oracle:** Synthetic 14-day option trade opening 5 days before `val_start` must be purged cleanly and never leak final day spot returns into training metrics.
8. **Event Priority Determinism Oracle:** Randomized shuffle of equal-timestamp events produces bit-identical ledger & equity series.
9. **Kupiec / Christoffersen Exact Oracle:** Known exact Bernoulli stream ($N=250, x=5, p=0.01, n_{11}=2$) verified against closed-form analytical `LR_uc`, `LR_ind`, `LR_cc`, `Z_1`, and `Z_2` formulas to $\le 10^{-18}$.

---

## 5. Phase 10.4 Replay Determinism & Look-Ahead Validation Boundaries

- **Deterministic Replay Trace Verification:** `ReplayCoordinator.run()` produces an immutable `ReplayTrace` whose `trace_sha256` binds `(run_id, start_utc, end_utc, counts, ordered ReplayTraceEntry sequence)`. Across both `SQLiteHistoricalStore` and `JsonlHistoricalStore` and arbitrary seeded random input permutations, identical event streams reproduce identical `ReplayTrace` and `trace_sha256` digests.
- **Look-Ahead Adversarial Matrix:** Phase 10.4 validates strict repository query-boundary enforcement against: `available_at_utc == clock_utc` (visible), `clock_utc + 1 µs` (invisible), past observation with future availability, future option-chain snapshots, pre-effective and expired metadata (`[effective_from_utc, effective_to_utc)`), effective-yet-unpublished metadata (`effective_from_utc <= clock_utc < available_at_utc`), multi-source staggered publication delays, and defense-in-depth `CausalLeakageError` blocks if any store leaks future records.
- **Explicit Validity Boundary:** Structural software causality guarantees prevent accidental consumption of future records relative to recorded timestamps, but **never prove look-ahead bias is impossible**: vendor timestamp errors (`available_at_utc` set too early) or out-of-band future inputs remain methodological risks requiring independent dataset provenance audits. Similarly, deterministic replay tests confirm engineering determinism rather than strategy profitability or predictive calibration.

---

## 6. Phase 10.6 Accounting Conservation, Valuation Non-Fabrication & Research Margin Disclosure

- **Four-Ledger Accounting Conservation:** `reconcile_four_ledgers()` continuously verifies the exact pure-`Decimal` conservation laws linking `OrderFillLedger`, `TradeLedger`, `PositionLedger`, and `CashMarginLedger`:
  1. `CashBalance + MarkedOptionsMarketValue == InitialCapital + NetExternalFlows + FundingNet + RealizedGrossPnL + MarkedUnrealizedGrossPnL - UnvaluedOpenCostBasis - TotalFeesCharged`.
  2. `sum(RealizedOpenFees + RealizedCloseFees) + sum(OpenLotRemainingFees) == CumulativeFeesCharged` (zero sub-paise drift across partial closes, 1/3 tails, and reversals).
- **Explicit Margin Model Boundary:** `MarginScheduleConfig` calculations are parameterized research/stress models (`is_assumed_research_model=True`) and do **not** claim legal equivalence to exchange SPAN + Exposure formulas.
- **Causal Valuation Boundary:** `PositionMarkRecord` never fabricates missing marks (`MISSING` retains `mark_price=None`); empirical mark-to-market coverage depends on historical quote completeness and accurate `available_at_utc` metadata.

---

## 7. Phase 10.7 Performance Analytics, Friction Sensitivity & Statistical Gates

- **Flow-Neutrality & Non-Fabrication:** Time-weighted returns (`TIME_PROPORTIONAL_MODIFIED_DIETZ`, `END_OF_PERIOD`, `START_OF_PERIOD`) and drawdowns operate strictly on external-flow-neutral wealth indices so capital deposits cannot erase drawdowns or create artificial returns. All undefined ratios (`zero_denominator`, `insufficient_sample`, `short_sample`, `irregular_cadence`, `account_ruin`, `convergence_failure`, `missing_data`) emit typed `MetricValue(value=None, status=..., reason=...)` objects rather than substituting `0`.
- **Annualization & Higher-Moment Disclosures:** Annualization is suppressed when `< 90` calendar days, `< 30` observations, irregular spacing exceeds `irregular_spacing_max_ratio`, or account ruin occurs; Sortino requires `>= 10` negative observations relative to `MAR`; Calmar requires `>= 365` calendar days; non-Gaussian option return skew (`|skewness| > 0.5` or `excess_kurtosis > 3`) automatically surfaces `NON_GAUSSIAN_OPTIONS_SKEW`; idle cash assumptions disclose `ZERO_CASH_YIELD_ASSUMED` whenever no positive cash yield is modeled.
- **Full Re-Simulation vs. Cost-Stress Mode Separation:** `FULL_RESIMULATION` replays every scenario cleanly through `HistoricalExecutionSimulator` and `FourLedgerAccountant` (scaling slippage, fees, latency, and policy overrides causally); `COST_STRESS_APPROXIMATION` prohibits order-book overrides, marks drawdowns `UNDEFINED_MISSING_DATA`, and attaches `APPROXIMATE_FRICTION_SCALING` so first-order fee sensitivity is never confused with microstructural queue replay.
- **Causal Benchmark Alignment:** `compare_against_benchmark()` strictly enforces `available_at_utc <= period_boundary_utc`, discards `SUSPECT` / `INDICATIVE` / `PARTIAL` observations under `reject_degraded_quality`, and never forward-fills missing benchmark prints across unaligned dates (`BENCHMARK_PARTIAL_ALIGNMENT`).

---

## 8. Phase 10.8 Purged Walk-Forward, Multiple-Testing & Holdout Limitations

- **Distinct Purging vs. Embargo Mechanics:** Purging removes training samples whose `[info_start, info_end]` or multi-leg `leg_intervals` intersect protected evaluation intervals under explicit `INCLUSIVE_ENDPOINTS` (`a <= d and c <= b`) or `HALF_OPEN` (`a < d and c < b`) boundary semantics; future-label cutoff checks classify post-eval labels separately (`EXCLUDED_FUTURE_LABEL_AVAILABILITY`). Embargo explicitly uses `FIXED_DURATION` or `OBSERVATION_COUNT` post-evaluation buffers without silent percentage heuristics.
- **Process-Level Holdout Security Boundary:** `HoldoutRegistry` detects post-lock parameter tampering and repeated holdout evaluation attempts via process-level state transitions and SHA-256 receipts (`HOLDOUT_PROCESS_LEVEL_LOCK_ONLY`). It does **not** provide cryptographic hardware enforcement or OS-level isolation against direct out-of-band repository inspection.
- **Pure-Decimal Statistical Formulae & Suppression:** `compute_deflated_sharpe_ratio()` implements Bailey–López de Prado (2014) using certified `core.pricing.standard_normal_cdf` (and Newton-bisection inverse $\Phi^{-1}$) with Fisher excess kurtosis $e_4$ converted cleanly via $(e_4 + 2)/4$, suppressing computation cleanly whenever $T < 4$ or variance factor $\le 0$; `compute_benjamini_hochberg_fdr()` supports PRDS BH and arbitrary-dependence Benjamini–Yekutieli step-up $q$-values; `compute_block_bootstrap_ci()` uses SHA-256 counter resampling over `STATIONARY_GEOMETRIC` and `CIRCULAR_FIXED` blocks.
- **Honest Fold Aggregation:** Overlapping outer test windows prohibit OOS return compounding (`UNDEFINED_IRREGULAR_CADENCE`), and non-overlapping folds stitch period returns rather than naively averaging fold Sharpe ratios or CAGR. Statistical significance reflects historical sample properties only and never proves future strategy profitability.

---

## 9. Phase 10.9 Empirical VaR & Expected Shortfall Validation (`backtesting/risk_validation/`)

- **Canonical Sign & Strict Breach Boundary:** Realized horizon loss obeys $L_t = -\text{PnL}_t$ identically to Phase 8/9 (`expected_shortfall_loss >= var_loss`), with breach events strictly defined as $I_t = \mathbf{1}(L_t > \text{VaR}_{\alpha, t})$ and boundary equality `L_t == var_loss` logged separately (`boundary_equality_count`) without silent clamping or basis mixing (`HYPOTHETICAL_CLEAN` vs `ACTUAL_DIRTY`).
- **Exact Pure-Decimal $\chi^2(1)$, $\chi^2(2)$ & Binomial Tail Inference:** Uses exact identities $P(\chi^2_1 \ge x) = 2\Phi(-\sqrt{x})$ via certified `core.pricing.standard_normal_cdf` (avoiding cancellation near 1.0) and $P(\chi^2_2 \ge x) = \exp(-x/2)$ in isolated 64-digit `Decimal`, paired with log-sum-exp cumulative binomial probabilities for generalized Basel zones ($P(\text{Bin}(N, 1-\alpha) \le x) < 0.95 \to \text{GREEN}$, $[0.95, 0.9999) \to \text{YELLOW}$, $\ge 0.9999 \to \text{RED}$).
- **Empty Cell, Undefined Transition & Non-Positive ES Guards:** Zero breaches ($x=0$), saturated breaches ($x=N$), or absent prior transitions ($n_0 = 0$ or $n_1 = 0$) return exact closed-form `LR_uc` and mark `LR_ind` / `LR_cc` as `MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR` with clean unconditional Kupiec fallback instead of dividing zero counts. McNeil–Frey (2000) enforces `M >= min_exceedances` (default `3`), and Acerbi–Székely (2014) $Z_1, Z_2$ use centered studentized SHA-256 empirical bootstrap while marking ratio statistics `UNDEFINED_ZERO_DENOMINATOR` with shift-invariant additive excess fallbacks whenever $\text{ES}_t \le 0$.
- **Fair Model Ranking & Honest Out-of-Sample Fold Pooling:** Walk-forward risk evaluation pools strictly deduplicated, thinned non-overlapping OOS observations and controls fold-level false discovery via `compute_benjamini_hochberg_fdr()`, never naively averaging fold p-values. Competing models are evaluated on identical realized-loss calendars and ranked by calibration pass status, strictly proper quantile tick loss $\rho_\alpha(L_t - \text{VaR}_t)$, $|Z_2|$ ES calibration error, and coverage distance—explicitly flagging and penalizing artificially inflated zero-breach models (`is_overconservative_zero_breach`).

---

## 10. Phase 10.10 Closure & Verification Boundary

- All statistical tests (Kupiec POF, Christoffersen Independence & Conditional Coverage, Basel Traffic Light, McNeil–Frey, Acerbi–Székely $Z_1/Z_2$, DSR, BH/BY FDR, Block Bootstrap) and accounting/execution invariants are verified using pure-`Decimal` arithmetic, independent hand-calculated mathematical oracles, and deterministic offline synthetic fixtures.
- Multi-year empirical market calibration and live paper/production strategy deployment remain gated on ingesting real historical NSE market data (L1 quotes, intraday bars, historical corporate action & holiday feeds) outside the scope of Phase 10.

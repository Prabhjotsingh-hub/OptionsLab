# OptionsLab — Phase 10.7 Architecture & Quantitative Design Report
## Performance Analytics, Execution-Friction Sweeps & Benchmark Engine

**Phase:** 10.7 (`backtesting/analytics/`)  
**Baseline Commit:** `4a8086c73da72f435bf50558d4cac32b38d927ee` (`master` synchronized with `origin/main`)  
**Status:** Design Specification (Pre-Implementation Gate)

---

## 1. Stage 0 Entry Audit Summary

Inspection of the actual repository on `master` confirmed:
- **Git Baseline:** Clean working tree at `4a8086c73da72f435bf50558d4cac32b38d927ee` (`feat(backtesting): implement four-ledger accounting and settlement`), matching `origin/main`.
- **Verification Baseline:** `930 passed` across `core`, `market_data`, `backtesting`, and integration tests (87% combined branch coverage); `ruff check .`, `ruff format --check .`, `mypy --strict .` (177 source files), and `mypy --strict backtesting` (34 source files) all pass with zero issues.
- **Architectural & AST Boundaries:**
  - `core/` remains strictly off-limits for backtesting/execution/accounting/analytics logic.
  - All modules under `backtesting/**/*.py` enforce an AST purity invariant (`test_backtesting_event_engine.py`, `test_backtesting_execution.py`, `test_backtesting_accounting.py`): zero binary `float` constants, zero `datetime.now()` calls, and zero imports of `sqlite3`, `numpy`, `scipy`, `pandas`, `random`, `httpx`, `websockets`, or UI/ORM packages.
  - **Existing Upstream Contracts:**
    - `backtesting/events/`: `SimulationClock`, `CausalDataView`, `ReplayCoordinator`, `ReplayConfig`, `SimulationEvent`.
    - `backtesting/execution/`: `HistoricalExecutionSimulator`, `ExecutionPolicyConfig`, `LatencyModelConfig`, `SlippageAndImpactConfig`, `VersionedFeeSchedule`, `VersionedFeeScheduleRegistry`, `OrderRequest`, `ExecutionReport`, `FillRecord`, `compute_friction_sensitivity`, `summarize_execution_reports`.
    - `backtesting/accounting/`: `FourLedgerAccountant`, `AccountingSnapshot`, `EquityCurvePoint`, `OrderFillLedgerEntry`, `TradeLedgerEntry`, `OpenTradeLot`, `PositionSnapshot`, `CashLedgerEntry`, `ExpirySettlementRecord`, `AccountRiskSnapshot`, `MarginScheduleConfig`, `reconcile_four_ledgers`.
    - `market_data/historical/`: `HistoricalOptionContract`, `HistoricalUnderlyingObservation`, `HistoricalExchangeCalendar`, `canonical_json_dumps`, `validate_safe_file_path`.
    - `core/risk.py`: `compute_empirical_var_es` and `core/models/risk.py` pure-Decimal risk utilities.

---

## 2. Numeric Precision Strategy (Pure `Decimal` 64-Digit Architecture)

To preserve full compatibility with `backtesting/`'s AST purity tests (`0` float literals, `0` external numerical packages) and guarantee deterministic, caller-context-immune results:
- All monetary aggregates, return series, wealth indices, drawdowns, statistical moments, square roots, logarithms, exponentials, OLS regressions, and IRR solvers run inside an isolated 64-digit `Decimal` context (`isolated_analytics_decimal_context()`, `ROUND_HALF_EVEN`, non-fatal traps disabled, `DivisionByZero` / `InvalidOperation` / `Overflow` trapped cleanly).
- Square roots (`value.sqrt()`), logarithms (`value.ln()`), and exponentials (`value.exp()`) use Python `decimal.Decimal`'s native arbitrary-precision transcendental methods inside the isolated 64-digit working context—requiring zero `float` literals and zero `float`/`Decimal` implicit conversions.
- No binary `float` values are accepted into analytics models; inputs undergo strict validation rejecting `bool`, `float`, `NaN`, `Infinity`, and oversized significands.

---

## 3. Proposed Package Layout (`backtesting/analytics/`)

```text
backtesting/analytics/
  __init__.py        # Sorted public exports (re-exported in backtesting/__init__.py)
  _common.py         # Bounds, isolated 64-digit Decimal ctx, math primitives, validators, SHA-256
  enums.py           # Conventions, MetricAvailabilityStatus, warnings, sweep/benchmark enums
  exceptions.py      # AnalyticsError hierarchy under BacktestError
  models.py          # Immutable Pydantic v2 configs, MetricValue, summaries & final report models
  returns.py         # Cash-flow-aware TWR, Dietz, MWR/IRR, periodic & annualized return engine
  drawdown.py        # External-flow-neutral wealth index, HWM, episodes, recovery & rolling DD
  metrics.py         # Trade statistics, P&L attribution, Sharpe/Sortino/Calmar, skewness/kurtosis
  sweeps.py          # Bounded deterministic Phase 10.5/10.6 friction sweeps & cost stress fallback
  benchmark.py       # Timestamp/calendar-aligned benchmark comparison, TE, IR, beta & alpha
  reporting.py       # Unified report builder, Accounting conservation check, JSON serialization
```

---

## 4. Mathematical Formulas, Conventions & Undefined-State Semantics

Every derived metric returns a structured `MetricValue(value, status, reason, unit, formula, annualization)`. Undefined metrics **always** return `value=None` with a specific `MetricAvailabilityStatus` (`UNDEFINED_ZERO_DENOMINATOR`, `UNDEFINED_INSUFFICIENT_SAMPLE`, `UNDEFINED_SHORT_SAMPLE`, `UNDEFINED_IRREGULAR_CADENCE`, `UNDEFINED_ACCOUNT_RUIN`, `UNDEFINED_CONVERGENCE_FAILURE`, `UNDEFINED_CALENDAR_MISMATCH`, `UNDEFINED_MISSING_DATA`), never fabricated zeros.

### 4.1 Cash-Flow-Aware Returns (`returns.py`)

Let ordered equity marks from reconciled accounting be $(t_k, E_k, F_k)_{k=0}^N$, where $E_k$ is `total_equity` and $F_k$ is `cumulative_net_external_flows` (excluding `INITIAL_CAPITAL_DEPOSIT` at initialization, funding interest, and fee accruals, which belong inside investment P&L). External net flow in step $k \ge 1$ is $\Delta F_k = F_k - F_{k-1}$.

1. **Sub-Period Return ($r_k$, Modified Dietz Intra-Step Weighting):**
   When individual external flow timestamps $(t_{k,j}, \Delta f_{k,j})$ from `CashLedgerEntry` are available on $(t_{k-1}, t_k]$, weight $w_{k,j} = \frac{t_k - t_{k,j}}{t_k - t_{k-1}} \in [0, 1]$ (defaulting to end-of-period weight $w=0$ when timestamps are equal or external flows have zero timing spread, unless `flow_timing_assumption=START_OF_PERIOD` sets $w=1$).
   - Adjusted Capital Base: $B_k = E_{k-1} + \sum_j w_{k,j} \Delta f_{k,j}$.
   - Investment Gain in Step $k$: $G_k = E_k - E_{k-1} - \Delta F_k$.
   - Return: $r_k = \frac{G_k}{B_k}$.
   - **External Flow Neutrality Property:** If only an external deposit/withdrawal occurs with zero market/fee change ($E_k = E_{k-1} + \Delta F_k$), $G_k = 0 \implies r_k = 0$ identically!
   - **Account Ruin Guard:** If $E_{k-1} \le 0$ or $B_k \le 0$ or $1 + r_k \le 0$ (`ACCOUNT_RUIN_REACHED`), further geometric TWR linking stops and subsequent return metrics return `UNDEFINED_ACCOUNT_RUIN`.

2. **Cumulative Time-Weighted Return (TWR):**
   $$R_{\text{TWR}} = \left(\prod_{k=1}^{N} (1 + r_k)\right) - 1$$

3. **Money-Weighted Return (MWR / Annualized IRR):**
   Solves $f(r) = \sum_{m=0}^{M} CF_m (1 + r)^{-\tau_m} = 0$ over dated cash flows ($CF_0 = -E_0$, $CF_m = -\Delta f_m$ at deposit/withdrawal timestamps, terminal $CF_M = +E_N$), with $\tau_m = \frac{t_m - t_0}{\text{year\_seconds}}$. Uses bracket scan + safeguarded Newton-Raphson / bisection inside `isolated_analytics_decimal_context()`. Returns `UNDEFINED_CONVERGENCE_FAILURE` if root is absent, non-unique across bracketing failures, or domain boundary ($r \le -1$) is hit.

4. **Annualization Rules & Suppression:**
   - Annual periods factor $P_{\text{ann}}$: `252` (`TRADING_252`), `365` (`ACT_365`), `360` (`CALENDAR_360`), or explicit positive `custom_periods_per_year`.
   - Annualized Return: $(1 + R_{\text{TWR}})^{P_{\text{year}} / D} - 1$ (using exact calendar year fraction or period count matching `AnnualizationConvention`).
   - **Mandatory Suppression:** If elapsed calendar days $< \text{min\_annualization\_calendar\_days}$ (default `90`), or $N < \text{min\_annualization\_observations}$ (default `30`), or step spacing coefficient of variation exceeds threshold / maximum spacing ratio exceeds `irregular_spacing_max_cv_ratio`, annualized return, Sharpe, Sortino, Calmar, and annualized volatility return `value=None` (`UNDEFINED_SHORT_SAMPLE` or `UNDEFINED_IRREGULAR_CADENCE`) with explicit warning flags (`ANNUALIZATION_SUPPRESSED_SHORT_WINDOW` / `ANNUALIZATION_SUPPRESSED_IRREGULAR`). Can only be suppressed via explicit configuration override with explicit audit disclosure.

### 4.2 Drawdown & Recovery (`drawdown.py`)

Drawdowns operate strictly on the **Cash-Flow-Neutral Wealth Index** ($W_0 = 1, W_k = W_{k-1}(1 + r_k)$) and **Cash-Flow-Neutral Monetary Investment P&L** ($P_k = (E_k - F_k) - (E_0 - F_0)$), ensuring deposits and withdrawals never manufacture false drawdowns or recoveries:
- High-Water Mark: $H_k = \max_{0 \le j \le k} W_j$.
- Fractional Drawdown: $dd_k = \max\left(0, \frac{H_k - W_k}{H_k}\right)$ (clamped cleanly on account ruin).
- Episodes track peak timestamp, trough timestamp, recovery timestamp (or `None` when underwater at period end), depth (`pct` and `currency`), duration (`drawdown_duration_days`, `recovery_duration_days`), bar counts, cumulative time under water, and rolling max drawdown across `rolling_drawdown_window_points`.
- Preserves `unvalued_position_count` warnings from `EquityCurvePoint` without interpolating missing marks.

### 4.3 Trade Statistics & Risk-Adjusted Ratios (`metrics.py`)

- **P&L Decomposition:** `gross_realized_pnl`, `net_realized_pnl` (from closed trades + expiry settlements), `unrealized_gross_pnl`, `total_pnl`, `total_fees_and_taxes` (order fees + settlement STT/fees), `financing_net`, plus explicit expiry attribution (`expired_worthless_count`, `exercised_count`, `assigned_count`, `physical_liquidated_count`, `auto_squared_off_count`, `unsettled_expiry_count`).
- **Trade Stats (Configurable `LOT_CLOSE_CYCLE` or `FILL_CLOSE_EVENT` aggregation):**
  - Wins ($>0$), Losses ($<0$), Breakevens ($=0$), Win Rate, Loss Rate, Average Winner, Average Loser, Payoff Ratio ($\bar{W}/|\bar{L}|$), Expectancy ($\frac{1}{K}\sum \text{NetPnL}_i$), Profit Factor ($\sum W / |\sum L|$), streaks, holding duration, notional turnover, fee drag (`fees / |gross_pnl|` when non-zero).
- **Risk-Adjusted Ratios:**
  - Sample/Population Periodic Volatility $s_r$ and Annualized Volatility $s_r \sqrt{P_{\text{ann}}}$.
  - Periodic Downside Deviation relative to MAR $\tau$: $s_{\text{down}} = \sqrt{\frac{1}{N} \sum_{k=1}^N \min(0, r_k - \tau)^2}$ (defined when total periods $\ge 2$ and negative deviation count $\ge \text{min\_downside\_observations\_for\_sortino}$, default `10`).
  - Sharpe Ratio: $\frac{\bar{r}_{\text{excess}}}{s_{\text{excess}}} \sqrt{P_{\text{ann}}}$ (with explicit `ZERO_CASH_YIELD_ASSUMED` warning when idle cash yield is disabled).
  - Sortino Ratio: $\frac{\bar{r}_{\text{excess}}}{s_{\text{down}}} \sqrt{P_{\text{ann}}}$.
  - Calmar Ratio: $\text{Annualized Return} / \text{MaxDrawdown}_{\%}$ (undefined if annualization suppressed or $\text{MDD} = 0$).
  - Higher Moments: Sample Skewness & Excess Kurtosis ($N \ge 4, s_r > 0$), flagging `NON_GAUSSIAN_OPTIONS_SKEW` automatically if $|\text{skew}| > 0.5$ or $\text{excess\_kurtosis} > 3$, plus empirical 95%/99% loss tail VaR/ES via Phase 8 `core.risk.compute_empirical_var_es`.

### 4.4 Execution-Friction Sweeps (`sweeps.py`)

Supports two strictly separated sweep workflows:
1. **Deterministic Full Re-Simulation (`FULL_RESIMULATION`):** For a baseline tuple of causal `(OrderRequest, HistoricalOptionContract)` commands, `HistoricalRepository`, `CausalDataView`/`SimulationClock`, initial capital, `MarginScheduleConfig`, MTM evaluation timestamps, and expiry events, iterates over up to `MAX_FRICTION_SCENARIOS = 64` immutable `FrictionScenarioSpec` overrides (modifying bid/ask fallback spread, latency delays, slippage bps, market impact, participation limit, `DepthOverflowPolicy`, `VersionedFeeSchedule`). Each scenario executes through fresh `HistoricalExecutionSimulator` + fresh `FourLedgerAccountant` + strict `reconcile_four_ledgers(..., strict=True)`, preserving original data untouched and flagging `FRAGILE_TO_EXECUTION_COSTS` whenever profitable baseline strategies turn unprofitable under stressed friction.
2. **Explicitly Labeled Cost-Stress Approximation (`COST_STRESS_APPROXIMATION`):** When re-simulation over historical L1/bar order books is unavailable, stress-scales observed `FillRecord` transaction costs / slippage with explicit `APPROXIMATE_FRICTION_SCALING` provenance (never misrepresented as full execution replay).

### 4.5 Benchmark Comparison Engine (`benchmark.py`)

- Accepts validated `BenchmarkObservation(timestamp_utc, level, currency, return_kind, quality_status, data_origin, source)` sequences (or converts `HistoricalUnderlyingObservation` directly without lookahead), strictly rejecting unsorted, duplicate, non-positive, or future observations, as well as currency or return-kind inconsistencies (`BenchmarkAlignmentError`).
- Aligns strictly via `EXACT_TIMESTAMP`, `EXACT_WITHIN_TOLERANCE` (within backward-only tolerance window — never future forward-fill), or `TRADING_DATE_END_OF_DAY_CLOSE` via `HistoricalExchangeCalendar`.
- Computes matched cumulative return, active return series $a_k = r_{p,k} - r_{b,k}$, annualized Tracking Error, Information Ratio, Beta ($\text{Cov}(r_p, r_b) / \text{Var}(r_b)$) and annualized Alpha ($\bar{r}_{p,\text{ann}} - (r_f + \hat{\beta}(\bar{r}_{b,\text{ann}} - r_f))$ — gated on `aligned_count >= min_benchmark_observations_for_beta_alpha`, default `20`, non-zero benchmark variance, and valid annualization), plus benchmark drawdown and relative wealth drawdown ($\max(0, 1 - (W_p/W_b)/\text{peak}(W_p/W_b))$).

---

## 5. Defensible Resource Limits

- `MAX_ANALYTICS_EQUITY_POINTS = 250_000`
- `MAX_ANALYTICS_TRADES = 250_000`
- `MAX_BENCHMARK_OBSERVATIONS = 250_000`
- `MAX_FRICTION_SCENARIOS = 64`
- `MAX_DRAWDOWN_EPISODES = 50_000`
- `MAX_REPORT_WARNINGS = 1_000`
- `MAX_SERIALIZED_REPORT_BYTES = 10_485_760` (10 MiB)

---

## 6. Design Self-Review (Math & Edge-Case Audit Before Coding)

1. *Zero-equity / ruin edge case:* If equity hits $\le 0$ at step $k$, standard geometric return chaining breaks (`1 + r_k <= 0`). Design stops TWR linking at ruin cleanly, records `ACCOUNT_RUIN_REACHED`, clamps drawdown depth to `100%`, and returns `UNDEFINED_ACCOUNT_RUIN` for compounded/risk-adjusted ratios instead of sign-inverting Sharpe/CAGR!
2. *Short-horizon & irregular spacing protection:* Checks both minimum calendar span (`90d`), minimum sample count (`30`), and irregular step spacing (`CV` / `max/median`), preventing small noisy options spikes from projecting `+5000%` annualized CAGR or spurious Sharpe!
3. *Credit-strategy zero-cost illusion prevented:* Return denominators always use committed account equity + weighted external capital flows (from Phase 10.6 `EquityCurvePoint` / `CashMarginLedger`), never initial credit premium alone.
4. *Zero silent mixing of `Decimal` and `float`:* All computations use isolated 64-digit `Decimal` including `sqrt`, `ln`, `exp`, and root-finding.

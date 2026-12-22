# OptionsLab Phase 10.9 — Empirical VaR & Expected Shortfall Backtesting, Calibration and Statistical Model Validation
## Stage 1 Architecture & Mathematical Design Report

**Baseline Commit:** `6229f7c0161b9dfb631bfdefc57c4d32e8a1f03d` (`feat(backtesting): implement purged walk-forward validation`)  
**Package Target:** `backtesting/risk_validation/`  
**Core Purity Boundary:** Zero modifications to `core/`, zero `float` literals, zero `random`/`numpy`/`scipy`/`pandas`/`sqlite3` imports, zero `datetime.now()` calls, isolated 64-digit Decimal arithmetic (`ROUND_HALF_EVEN`), deterministic SHA-256 checksums and PRNG.

---

## 1. Subsystem Architecture & Module Layout

All Phase 10.9 functionality lives cleanly under `backtesting/risk_validation/` and is re-exported from `backtesting/__init__.py`:

| Module | Responsibility |
|---|---|
| `backtesting/risk_validation/enums.py` | `StrEnum` definitions for confidence tiers, traffic-light zones, VaR/ES calibration verdicts, hypothesis outcomes, exclusion reasons, P&L realization bases, overlapping horizon modes, and diagnostic warning codes. |
| `backtesting/risk_validation/exceptions.py` | Typed exception hierarchy inheriting from `BacktestError` (`RiskBacktestError`, `RiskBacktestValidationError`, `RiskAlignmentError`, `RiskStatisticalError`, `RiskBacktestResourceLimitError`, `RiskBacktestPersistenceError`). |
| `backtesting/risk_validation/_common.py` | Isolated 64-digit Decimal context, resource limits (`MAX_RISK_OBSERVATIONS = 250_000`, `MAX_TAIL_EXCEEDANCES = 50_000`, `MAX_MODEL_COMPARISONS = 64`, `MAX_CONFIDENCE_LEVELS = 16`, `MAX_FOLDS = 500`, `MAX_SERIALIZED_RISK_REPORT_BYTES = 10 MiB`), pure-Decimal `chi2(1)` & `chi2(2)` exact survival functions, Student-t/bootstrap helpers, and strict validators. |
| `backtesting/risk_validation/models.py` | Immutable Pydantic v2 (`frozen=True, extra="forbid"`) domain contracts for `RiskForecastRecord`, `RealizedLossRecord`, `RiskObservationPair`, `ExcludedRiskObservation`, `AlignedRiskSeries`, `KupiecPOFResult`, `ChristoffersenIndependenceResult`, `ConditionalCoverageResult`, `BaselTrafficLightResult`, `BreachClusteringSummary`, `McNeilFreyResult`, `AcerbiSzekelyZ1Result`, `AcerbiSzekelyZ2Result`, `ESCalibrationResult`, `ModelComparisonRow`, `ModelComparisonResult`, `FoldRiskValidationResult`, `WalkForwardRiskEvaluationResult`, and `EmpiricalRiskValidationReport`. |
| `backtesting/risk_validation/alignment.py` | Causal forecast-to-realized-loss alignment, horizon matching, currency matching, overlapping-interval detection (`CausalDataView` audit support, non-overlapping vs explicit overlapping flagging, future-timestamp/stale rejection), and direct adapters from Phase 8 (`VarEsResult`, `MonteCarloRiskResult`) and Phase 9 (`PortfolioRiskRunResult`). |
| `backtesting/risk_validation/var_tests.py` | Kupiec POF ($LR_{uc}$), Christoffersen Markov Independence ($LR_{ind}$), Christoffersen Conditional Coverage ($LR_{cc}$), Wilson & Clopper–Pearson binomial confidence intervals, rolling breach ratios, inter-breach duration diagnostics, and Basel Traffic Light classification. |
| `backtesting/risk_validation/es_tests.py` | McNeil–Frey (2000) standardized tail exceedance residual test, Acerbi–Székely (2014) direct ES tests ($Z_1$ and $Z_2$), tail loss-to-ES / loss-to-VaR severity ratios, and explicit `UNDEFINED_INSUFFICIENT_SAMPLE` gating. |
| `backtesting/risk_validation/evaluation.py` | Multi-confidence & multi-horizon risk evaluation, Phase 10.8 rolling/expanding fold-level OOS VaR/ES evaluation (avoiding overlapping double-counting and naive p-value averaging via pooled hypothesis counts and Binomial-vs-FDR diagnostics), and multi-dimensional competing risk model comparison (`Historical Simulation`, `Delta-Normal`, `Monte Carlo`, `Scenario Revaluation`). |
| `backtesting/risk_validation/reporting.py` | Top-level deterministic `EmpiricalRiskValidationReport` generator, canonical JSON serialization, SHA-256 report integrity hash, and path-safe file persistence/reload verification. |
| `backtesting/risk_validation/__init__.py` | Sorted public exports mirroring `backtesting/` AST export conventions. |

---

## 2. Canonical Sign Convention & Data Contracts

OptionsLab uses positive-loss tail conventions identically across Phase 8 (`core.models.risk`), Phase 9 (`core.models.portfolio_risk`), Phase 10.1 (`MODEL_VALIDATION_METHODOLOGY.md`), and Phase 10.9:

- **Loss Definition:** $L_t = -\text{PnL}_t$. Positive $L_t$ means loss; negative $L_t$ means gain. No silent zero clamping is ever applied.
- **Strict Breach Event Indicator:**
  $$I_t = \mathbf{1}(L_t > \text{VaR}_{\alpha, t})$$
  Strictly greater than (`L_t > var_loss`). Boundary equality `L_t == var_loss` is **not** a breach for continuous loss models (consistent with Basel/Kupiec convention and recorded separately in `boundary_equality_count` diagnostics if observed).
- **Confidence vs Tail Probability:**
  - `confidence_level` $\alpha \in (0, 1)$ (standard presets supported: `0.90`, `0.95`, `0.975`, `0.99`, `0.995`, plus arbitrary valid $\alpha \in (0, 1)$ within strict bounds).
  - Exception probability $p = 1 - \alpha \in (0, 1)$.
- **Horizon Coherence & P&L Basis:**
  - Every `RiskForecastRecord` carries `forecast_id`, `model_id`, `methodology: RiskMethodology`, `confidence_level`, `horizon: RiskHorizon`, `forecast_timestamp_utc`, `target_start_utc`, `target_end_utc`, `var_loss`, `expected_shortfall_loss` (requiring `expected_shortfall_loss >= var_loss`), `currency`, `baseline_portfolio_value`, `predictive_std_dev` (optional scale proxy for McNeil–Frey when available), `horizon_pnl_basis: RealizedLossBasis` (`HYPOTHETICAL_CLEAN` or `ACTUAL_DIRTY`), and provenance (`source_artifact_id`, `available_at_utc <= forecast_timestamp_utc`).
  - Every `RealizedLossRecord` carries `observation_id`, `target_start_utc`, `target_end_utc`, `realized_pnl`, `realized_loss` (enforcing `realized_loss == -realized_pnl`), `currency`, `loss_basis: RealizedLossBasis`, and `outcome_available_at_utc` (enforcing `outcome_available_at_utc >= target_end_utc`).

---

## 3. Causal Alignment & Overlapping-Horizon Rules

`align_forecasts_and_realized_losses(...)`:
1. Enforces resource bounds (`len(forecasts) <= MAX_RISK_OBSERVATIONS`, `len(outcomes) <= MAX_RISK_OBSERVATIONS`).
2. Rejects duplicate `forecast_id`, duplicate `(model_id, confidence_level, target_start_utc, target_end_utc)` forecast keys, and duplicate outcome windows/IDs with `RiskAlignmentError`.
3. Checks `forecast.currency == outcome.currency` and `forecast.horizon_pnl_basis == outcome.loss_basis` (clean hypothetical forecasts are never silently mixed with dirty fee-laden actual losses unless explicitly paired with matching basis; cross-basis mismatches exclude or raise per strict policy).
4. Checks temporal causality (`CausalDataView.clock_utc` when supplied, `forecast.available_at_utc <= forecast.forecast_timestamp_utc <= forecast.target_start_utc < forecast.target_end_utc <= outcome.outcome_available_at_utc`). Any observation where forecast inputs post-date `forecast_timestamp_utc`, forecast post-dates `target_start_utc`, or outcome precedes `target_end_utc` is rejected under `FAIL_STRICT` or recorded with explicit `RiskExclusionReason` under `QUARANTINE_WITH_AUDIT`.
5. **Overlapping Window Detection:** Chronologically sorts paired observations by `(target_start_utc, target_end_utc, forecast_id)`. Two consecutive retained observations overlap if `prev.target_end_utc > curr.target_start_utc`.
   - When `OverlappingHorizonPolicy.REJECT_OVERLAPPING` is selected: raises `RiskAlignmentError`.
   - When `OverlappingHorizonPolicy.DEDUPLICATE_NON_OVERLAPPING` is selected: greedily retains strictly non-overlapping intervals (`curr.target_start_utc >= last_kept.target_end_utc`) and records excluded overlapping entries.
   - When `OverlappingHorizonPolicy.ALLOW_WITH_DEPENDENCE_WARNING` is selected: keeps all aligned observations for raw breach/severity summaries while **suppressing standard i.i.d. Kupiec/Christoffersen/McNeil-Frey inference flags** (`OVERLAPPING_HORIZON_DEPENDENCE` emitted) unless evaluated on thinned non-overlapping subsequences so standard $\chi^2$ independence assumptions are never silently violated.

---

## 4. VaR Statistical Tests & Pure-Decimal Exact P-Values

Let $N$ be sample count, $x = \sum_{t=1}^N I_t$ breaches, $p = 1 - \alpha$ expected breach rate, and $\hat{p} = x / N$.

### 4.1 Pure-Decimal $\chi^2(1)$ and $\chi^2(2)$ Survival Functions (Zero `scipy`)
OptionsLab computes exact 64-digit survival probabilities using existing certified `core.pricing.standard_normal_cdf` and `backtesting.analytics._common.decimal_exp`:
- **For $df = 1$:** $X \sim \chi^2(1) \iff X = Z^2$ with $Z \sim \mathcal{N}(0, 1)$, so for $x \ge 0$:
  $$P(\chi^2_1 \ge x) = 2 \cdot \left(1 - \Phi(\sqrt{x})\right)$$
- **For $df = 2$:** $\chi^2(2) \equiv \text{Exponential}(\text{rate}=1/2)$, exact closed form for $x \ge 0$:
  $$P(\chi^2_2 \ge x) = \exp\!\left(-\frac{x}{2}\right)$$
For negative numerical noise $-\epsilon < x < 0$, statistic is floored to `Decimal("0")` (`p_value = Decimal("1")`).

### 4.2 Kupiec Proportion of Failures (POF, $LR_{uc}$)
$$LR_{uc} = -2 \ln\!\left(\frac{(1-p)^{N-x} p^x}{(1-\hat{p})^{N-x} \hat{p}^x}\right) = 2 \left[ (N-x)\ln\!\left(\frac{1-\hat{p}}{1-p}\right) + x\ln\!\left(\frac{\hat{p}}{p}\right) \right]$$
Boundary conventions (using $0 \ln 0 = 0$ limit):
- $x = 0$: $LR_{uc} = -2 N \ln(1 - p)$ (finite strictly positive when $p \in (0, 1)$).
- $x = N$: $LR_{uc} = -2 N \ln(p)$ (finite strictly positive when $p \in (0, 1)$).
- $N < 1$: `status = UNDEFINED_INSUFFICIENT_SAMPLE`.
- Minimum sample gate for statistical verdict (`min_sample_size`, default `30` or expected breaches $N p \ge 5$ warning): small samples still compute $LR_{uc}$ and $p$-value cleanly while flagging `LOW_STATISTICAL_POWER` when $N p < 5$.

### 4.3 Christoffersen Independence ($LR_{ind}$) & Conditional Coverage ($LR_{cc}$)
Transition counts across $(I_{t-1}, I_t)$ for $t = 2, \dots, N$ (total transitions $T = N - 1$):
- $n_{00}, n_{01}, n_{10}, n_{11}$ with $\pi_0 = \frac{n_{01}}{n_{00}+n_{01}}$, $\pi_1 = \frac{n_{11}}{n_{10}+n_{11}}$, $\pi = \frac{n_{01}+n_{11}}{n_{00}+n_{01}+n_{10}+n_{11}}$.
- Under independence ($H_0: \pi_0 = \pi_1 = \pi$):
  $$LR_{ind} = 2 \sum_{i \in \{0,1\}} \sum_{j \in \{0,1\}} n_{ij} \ln\!\left(\frac{\pi_{ij}}{\pi_j}\right)$$
  with safe limit $0 \ln 0 = 0$ when any cell $n_{ij} = 0$, and **exact undefined behavior** (`MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR`, `status=UNDEFINED`, `p_value=None`) when $n_{0\cdot} = 0$ or $n_{1\cdot} = 0$ (i.e., zero breaches occurred in $I_{1..N-1}$ or zero non-breaches occurred in $I_{1..N-1}$, where only one transition row exists). Note: when $n_{1\cdot} > 0$ and $n_{11} = 0$ (isolated single breaches without consecutive clustering, $\pi_1 = 0$), $\ln(\hat{\pi}_{10}/\hat{\pi}_0)$ terms simplify smoothly via $0 \ln 0 = 0$ to finite $LR_{ind} \ge 0$!
- **Conditional Coverage ($LR_{cc}$):**
  - Only when both $LR_{uc}$ and $LR_{ind}$ are defined: $LR_{cc} = LR_{uc} + LR_{ind} \sim \chi^2(2)$ with exact $p\text{-value} = \exp(-LR_{cc}/2)$.
  - When $LR_{ind}$ is undefined (e.g., $x=0$ or single breach strictly at $t=N$ where $n_{1\cdot}=0$), $LR_{cc}$ explicitly falls back or marks `LR_cc` undefined with clear status/reason and flags `LR_uc` as the active unconditional test rather than fabricating zero transition likelihoods! Specifically: if $x = 0$ or $n_{1\cdot} = 0$, `lr_ind` and `lr_cc` return `MetricValue(value=None, status=UNDEFINED_INSUFFICIENT_TAIL_TRANSITIONS)` with full diagnostic reason, while `lr_uc` reports the exact POF test result.

### 4.4 Additional VaR Diagnostics
- **Binomial Confidence Interval for Empirical Breach Rate $\hat{p}$:** Exact Wilson score 95% interval (pure-Decimal) plus Binomial exact two-sided $p$-value / probability diagnostics for small samples.
- **Breach Durations:** Inter-exceedance gap counts between consecutive breaches (`mean_inter_breach_periods`, `max_consecutive_breaches`, `breach_cluster_ratio = n_11 / max(1, n_1.)`).
- **Rolling Breach Ratios:** Sliding window counts & empirical breach rate trajectory across configurable `rolling_window_size`.
- **Basel Traffic Light Classification:** Standard 250-day 99% zones (`0 <= x <= 4`: `GREEN`; `5 <= x <= 9`: `YELLOW`; `x >= 10`: `RED`), generalized rigorously for non-250 / non-99% horizons using exact cumulative Binomial probability ($P(B(N, p) < x) < 0.95 \to \text{GREEN}$, $[0.95, 0.9999) \to \text{YELLOW}$, $\ge 0.9999 \to \text{RED}$, matching Basel Committee cumulative probability cutoffs: at $N=250, p=0.01$, $P(X \le 4) = 0.8922$, $P(X \le 5) = 0.9588 \ge 0.95$, $P(X \le 9) = 0.99989$, $P(X \le 10) = 0.99997 \ge 0.9999$!).

---

## 5. Expected Shortfall Statistical Tests & Tail Calibration

Given aligned pairs with `expected_shortfall_loss >= var_loss`:

### 5.1 McNeil–Frey (2000) Standardized Exceedance Residual Test
Over the exceedance subset $\mathcal{E} = \{t : L_t > \text{VaR}_{\alpha, t}\}$ with $M = |\mathcal{E}|$ breaches:
- If $M < \text{min\_exceedances}$ (default `3`, configurable $\ge 3$ for sample variance with `M - 1` dof and meaningful mean/std estimation), return `status = UNDEFINED_INSUFFICIENT_SAMPLE` with clear diagnostic reason.
- For each $t \in \mathcal{E}$:
  - Raw exceedance residual: $e_t = L_t - \text{ES}_t$.
  - Standardized exceedance residual: $\tilde{e}_t = \frac{L_t - \text{ES}_t}{\hat{\sigma}_t}$ where $\hat{\sigma}_t = \text{predictive\_std\_dev}_t$ if strictly positive and provided, else normalized fallback scale $\max(|\text{ES}_t - \text{VaR}_t|, |\text{ES}_t|)$ when positive (if zero scale everywhere, returns `UNDEFINED_ZERO_DENOMINATOR` for standardized statistic while still reporting unstandardized exceedance residual stats).
- Sample mean $\bar{r}$, unbiased sample std $s_r$, standard error $s_r / \sqrt{M}$, $t$-statistic $T = \bar{r} / (s_r / \sqrt{M})$.
- Pure-Decimal deterministic one-sample / bootstrap two-sided & one-sided ($H_1: \mathbb{E}[L_t - \text{ES}_t \mid L_t > \text{VaR}_t] > 0$, tail underestimation) $p$-values via SHA-256 deterministic exceedance-centered bootstrap resamples (zero `scipy`, zero `random`) plus normal-approximation large-sample $p$-value diagnostic!

### 5.2 Acerbi–Székely (2014) Direct ES Tests ($Z_1$ and $Z_2$)
Directly uses tail conditional expectation without requiring dynamic scale estimation:
- **$Z_1$ (Conditional on breaches $M = \sum I_t > 0$):**
  $$Z_1 = 1 - \frac{1}{M} \sum_{t=1}^N \frac{L_t \cdot I_t}{\text{ES}_t}$$
  Requires $M \ge 1$ and $\text{ES}_t > 0$ across all breach dates $t \in \mathcal{E}$ (if $M = 0$, returns `UNDEFINED_INSUFFICIENT_SAMPLE`; if any $\text{ES}_t \le 0$ at a breach date, $Z_1$ cannot divide by non-positive ES and returns `UNDEFINED_ZERO_DENOMINATOR` while still computing shift-invariant residual $\frac{1}{M} \sum (L_t - \text{ES}_t) I_t$). Under well-calibrated ES, $\mathbb{E}[Z_1 \mid M > 0] = 0$; $Z_1 < 0$ indicates **underestimated ES** (realized tail losses exceed predicted ES).
- **$Z_2$ (Unconditional over all $N$ observations):**
  $$Z_2 = 1 - \frac{1}{N (1 - \alpha)} \sum_{t=1}^N \frac{L_t \cdot I_t}{\text{ES}_t}$$
  Requires $N \ge 1$ and $\text{ES}_t > 0$ whenever $I_t = 1$ (and check on all ES forecasts so denominators never invert sign silently — we enforce $\text{ES}_t > 0$ on all $t$ for strict Acerbi–Székely ratio validity, returning `UNDEFINED_ZERO_DENOMINATOR` with additive excess-tail diagnostic otherwise). Note: even when $M = 0$, mathematically $\sum L_t I_t / \text{ES}_t = 0 \implies Z_2 = 1$ (maximal conservatism when ES $> 0$ everywhere)! And $\mathbb{E}[Z_2] = 0$; $Z_2 < 0$ indicates tail risk underestimation, whereas $Z_2 \gg 0$ indicates overly conservative risk capital.
- **Exact Severity Diagnostics:**
  - `mean_tail_loss_given_breach`: $\frac{1}{M} \sum_{t \in \mathcal{E}} L_t$
  - `mean_es_given_breach`: $\frac{1}{M} \sum_{t \in \mathcal{E}} \text{ES}_t$
  - `tail_severity_ratio_es`: $\frac{\sum_{t \in \mathcal{E}} L_t}{\sum_{t \in \mathcal{E}} \text{ES}_t}$ (when denominator $> 0$)
  - `tail_severity_ratio_var`: $\frac{\sum_{t \in \mathcal{E}} L_t}{\sum_{t \in \mathcal{E}} \text{VaR}_t}$ (when denominator $> 0$)
  - `mean_tail_excess_over_es`: $\frac{1}{M} \sum_{t \in \mathcal{E}} (L_t - \text{ES}_t)$

---

## 6. Walk-Forward Risk Validation & Competing Model Comparison

1. **Walk-Forward Out-of-Sample Evaluation (`evaluate_walk_forward_risk_validation`):**
   - Consumes `WalkForwardSchedule` (or explicit `FoldBoundary` sequence) from Phase 10.8 and assigns aligned forecast-loss observations strictly to each fold's **out-of-sample test window** `[fold.test_start_utc, fold.test_end_utc)`.
   - Also supports optional out-of-sample rolling subsample checks while tracking fold sample counts and purged observations.
   - **Never averages p-values naively across folds.** Aggregate validation uses **exact pooled counts** ($N_{\text{total}}, x_{\text{total}}, n_{00}, n_{01}, n_{10}, n_{11}$ when folds are non-overlapping; strictly deduplicated unique timestamps if rolling windows overlap) PLUS Fisher-style / per-fold binomial-rejection summary and Benjamini–Hochberg / Benjamini–Yekutieli FDR correction (`compute_benjamini_hochberg_fdr`) across folds!
2. **Competing Model Comparison (`compare_risk_models`):**
   - Evaluates competing methodologies (e.g., `HISTORICAL_SIMULATION`, `PARAMETRIC_DELTA_NORMAL`, `MONTE_CARLO`, `SCENARIO_REVALUATION`) on an **identical aligned realized-loss calendar**.
   - Applies Phase 10.8 `compute_benjamini_hochberg_fdr` across candidate models' Kupiec/CC p-values.
   - **Never ranks models purely by lowest breach count** (since setting $\text{VaR} = \infty$ gives 0 breaches). Instead scores calibration + capital efficiency jointly via:
     1. Statistical Calibration Pass/Fail (`LR_uc`, `LR_cc`, Traffic Light, ES $Z_2$ calibration).
     2. **Pinball / Tick Loss (Quantile Scoring Rule):**
        $$\text{QS}_\alpha(q_t, L_t) = \left(\alpha - \mathbf{1}(L_t > q_t)\right)(q_t - L_t) = (\alpha - I_t)(\text{VaR}_t - L_t) \ge 0$$
        Strictly proper scoring rule for $\alpha$-quantile (VaR)! Penalizes BOTH under-coverage ($L_t > q_t$, weighted by $1-\alpha$ or rather $(1 - I_t)$ vs $\alpha$... Wait: let's verify standard asymmetric pinball loss for upper $\alpha$-quantile of loss $L_t$!! Let's check: when $L_t > q_t$, loss exceeds VaR -> $(L_t - q_t) \alpha$; when $L_t \le q_t$, forecast is conservatively above realized loss -> $(1 - \alpha)(q_t - L_t)$! Note: let's differentiate $\mathbb{E}[\rho_\alpha(L - q)] = \alpha \int_q^\infty (y-q) dF(y) + (1-\alpha)\int_{-\infty}^q (q-y) dF(y)$ w.r.t. $q$: $-\alpha(1 - F(q)) + (1-\alpha)F(q) = 0 \iff F(q) = \alpha$! Exact check: $\rho_\alpha(u) = (\alpha - \mathbf{1}(u < 0)) \cdot u$ where $u = L_t - q_t$! Wait: when $L_t > q_t$, $u > 0 \implies \alpha (L_t - q_t) > 0$. When $L_t \le q_t$, $u \le 0 \implies (\alpha - 1)(L_t - q_t) = (1 - \alpha)(q_t - L_t) \ge 0$! And for Fissler–Ziegel (2016) joint `(VaR, ES)` strictly consistent scoring function, when $\text{ES}_t > 0$ (or positive-loss shifted), joint FZ0 loss cleanly scores `(VaR_t, ES_t)` together! Including BOTH exact Quantile Tick Loss $\rho_\alpha(L_t - \text{VaR}_t)$ AND mean conservatism excess ratio prevents artificially inflated VaR from winning!).
     3. Ranking prioritizes statistically calibrated models ordered by lowest mean quantile tick loss $\bar{\rho}_\alpha$ (tie-broken by ES calibration error $|Z_2|$ and deterministic `model_id`), flagging over-conservative `zero-breach` models explicitly.

---

## 7. Known Methodological Limitations (Disclosed on Reports)

1. Low-breach statistical power: at $\alpha = 99\%$ ($p = 0.01$), $N < 250$ yields $E[x] < 2.5$ breaches, reducing Kupiec/Christoffersen and ES exceedance test power.
2. Small exceedance sample gating: McNeil–Frey and $Z_1$ require tail exceedances ($M \ge 3$ for McNeil–Frey, $M \ge 1$ for $Z_1$); $M = 0$ leaves conditional tail severity unobservable.
3. Overlapping multi-day horizons induce MA($h-1$) serial correlation in breach indicators; standard i.i.d. p-values are suppressed or downgraded unless thinned to non-overlapping intervals.
4. Structural break / regime shifts: unconditional pooling across calm and crisis regimes can mask local miscalibration unless inspected alongside rolling breach windows and walk-forward folds.

# OptionsLab Market-Regime Intelligence Research Design

- **Document Status:** Phase 11.1 Design + Phase 11.3 Causal Regime Engine (`ml/regimes/`) Implemented
- **Baseline Commit:** `21661fd379463a877882bd85f9401588f09e8931`, implemented in Phase 11.3 (`ml/regimes/`).
- **Scope:** Causal market-regime taxonomy, pure-NumPy `float64` R1/R2/R3 engines (`RuleBasedHysteresisClassifier`, `RegularizedGMM`, log-space `CausalFilteredHMM`), canonical ascending-volatility sorting, uncertainty/entropy reporting, regime stability controls, and Phase 10.8 purged walk-forward comparison (`run_purged_walk_forward_regime_evaluation`).

---

## 1. Research Objective & Non-Goals

Market regimes in OptionsLab characterize latent volatility, trend-vs-mean-reversion, and liquidity environments in order to:
1. Condition downstream risk forecasts (widening scenario grids, stressing correlation assumptions, flagging VaR transition periods).
2. Explain model error attribution (diagnosing whether forecast degradation occurs during volatility spikes vs. low-volatility compression).
3. Gate strategy suitability / sizing rules cleanly without hard-coded ad-hoc overrides.

**Explicit Non-Goal:** Regime detection is **NOT** a standalone market-timing oracle guaranteed to predict exact regime turning points without lag. Attempting hyper-responsive 1-day switching generates excessive whipsaw, transaction cost bleed, and label instability.

---

## 2. Observable Causal State Inputs & Transformation Rules

Regime classification uses compact, economically interpretable, **strictly causal** state features (3–5 core observables, avoiding high-dimensional noise dilution):

| State Feature | Formula (Causal at $t_{\text{obs}} \le t_{\text{issue}}$) | Economic Meaning | Availability Today |
| :--- | :--- | :--- | :--- |
| **$z_{\text{vol}, t}$ (Normalized Realized Vol)** | $\ln(\sigma_{\text{EWMA}, t}(\lambda=0.94)) - \text{median}_{252\text{d}}\!\left(\ln\sigma_{\text{EWMA}}\right)$ scaled by trailing 252d IQR | Captures volatility compression vs. stress expansion on a stationary scale | **YES** (from daily/intraday underlying OHLCV) |
| **$z_{\text{vov}, t}$ (Vol-of-Vol / Shock Ratio)** | $\ln\!\left(\frac{\sigma_{5\text{d}, t}}{\sigma_{60\text{d}, t}}\right)$ | Detects acute volatility regime transitions (`Calm -> Shock`) faster than slow 60d RV | **YES** |
| **$z_{\text{trend}, t}$ (Vol-Normalized Trend / Drift)** | $\frac{\sum_{k=0}^{19} r_{t-k}}{\sqrt{20} \cdot \sigma_{20\text{d}, t}}$ | Distinguishes directional trending regimes from choppy mean-reversion | **YES** |
| **$z_{\text{vrp}, t}$ (Optional Trailing VRP State)** | $\ln(\text{IV}_{\text{ATM}, t}) - \ln(\sigma_{20\text{d}, t})$ *(trailing 20d RV only)* | Identifies options fear/complacency premium regimes when historical EOD/live chain data exists | **CONDITIONAL** (requires F3 option IV series) |
| **$z_{\text{dd}, t}$ (Trailing Drawdown Depth)** | $\frac{S_t - \max_{u \in [t-60\text{d}, t]} S_u}{\max_{u \in [t-60\text{d}, t]} S_u \cdot \sigma_{60\text{d}, t}}$ | Distinguishes upside melt-up volatility from drawdown crash stress | **YES** |

All centering/scaling quantiles (`252d` rolling or expanding training fold statistics) MUST be computed strictly causally up to $t_{\text{obs}}$ — never over the whole backtest.

---

## 3. Staged Model Progression (Baseline-First Hierarchy)

Phase 11 evaluates three progressively richer regime paradigms in `ml/regimes/`, requiring each stage to beat simpler predecessors out-of-sample on stability, causal predictive likelihood, and economic utility:

### Stage R1 — Interpretable Rule-Based Regime Baseline (Mandatory Benchmark)
A transparent, deterministic threshold taxonomy defined on trailing causal quantiles (zero black-box fitting):

1. **Volatility Axis (3 tiers via rolling/training percentiles of $\sigma_{20\text{d}}$ & $\sigma_{5\text{d}}/\sigma_{60\text{d}}$):**
   - `LOW_VOL`: $\sigma_{20\text{d}} \le q_{0.30}^{\text{train}}$ and shock ratio $\le 1.25$
   - `NORMAL_VOL`: $q_{0.30}^{\text{train}} < \sigma_{20\text{d}} \le q_{0.80}^{\text{train}}$ and shock ratio $\le 1.50$
   - `HIGH_VOL_STRESS`: $\sigma_{20\text{d}} > q_{0.80}^{\text{train}}$ or shock ratio $> 1.50$
2. **Trend / Drawdown Axis:**
   - `TRENDING_BULL`: $z_{\text{trend}} > +1.0$ and $z_{\text{dd}} > -1.0$
   - `RANGE_BOUND`: $|z_{\text{trend}}| \le 1.0$
   - `STRESS_DRAWDOWN`: $z_{\text{trend}} < -1.0$ or $z_{\text{dd}} \le -2.0$

**Anti-Whipsaw Hysteresis:** Rule transitions apply a symmetric confirmation band requiring **both** threshold clearance and persistence (e.g., enter `HIGH_VOL_STRESS` above $q_{0.80}$, exit back to `NORMAL_VOL` only when $\sigma_{20\text{d}} \le q_{0.72}^{\text{train}}$ AND shock ratio $\le 1.35$ **for** 2 consecutive sessions — never unwinding on duration alone during an ongoing crash).

### Stage R2 — Gaussian Mixture Model (`GMM`, Unconditional Density)
- Models causal vector $y_t \in \mathbb{R}^d$ as $p(y_t) = \sum_{k=1}^{K} \pi_k \mathcal{N}(y_t \mid \mu_k, \Sigma_k)$ with diagonal or regularized full covariance ($\Sigma_k + \epsilon I$, $\epsilon \ge 10^{-4}$ preventing singular covariance collapse).
- Fitted strictly on $\mathcal{D}_{\text{train}}$ inside walk-forward folds; test-set scoring computes static posterior $P(S_t = k \mid y_t)$ using ONLY observation $y_t$.
- Serves as an intermediate ablation isolating emission-density fit from Markov temporal persistence.

### Stage R3 — Strictly Causal Filtered Hidden Markov Model (`CausalFilteredHMM`)
Models discrete latent state $S_t \in \{1, \dots, K\}$ with transition matrix $A_{ij} = P(S_t = j \mid S_{t-1} = i)$, initial distribution $\pi_0$, and multivariate Gaussian emissions $\mathcal{N}(y_t \mid \mu_k, \Sigma_k)$ (with explicit persistence prior/stickiness if needed).

#### CRITICAL MATHEMATICAL DISTINCTION: Filtered vs. Smoothed State Inference
Let $\theta = (\pi_0, A, \{\mu_k, \Sigma_k\}_{k=1}^K)$ be parameters estimated **strictly inside training fold $\mathcal{D}_{\text{train}}$**.

1. **PERMITTED (Causal Forward Filter Recursion ONLY):**
   - **Fold-Boundary Initialization (Zero Label Peeking):** Initialize filter prior $\alpha_{0 \mid -1}$ to the stationary distribution $\pi_{\text{stat}}$ solving $\pi_{\text{stat}} A = \pi_{\text{stat}}$ from frozen $\theta_{\text{train}}$, then warm-step forward monotonically across causal trailing observations up to $t_{\text{test\_start}}$ (passing across training/purge dates using frozen $\theta_{\text{train}}$ ONLY and never peeking past $t$ into labels) so test-fold Day 1 enters steady-state without artificial boundary transients.
   - Prediction step before observing $y_t$:
     $$\alpha_{t \mid t-1}(j) = P(S_t = j \mid y_{1:t-1}; \theta) = \sum_{i=1}^{K} \alpha_{t-1 \mid t-1}(i) \, A_{ij}$$
   - Log-space update upon causally observing $y_t$ at $t_{\text{obs}} \le t_{\text{issue}}$:
     $$\tilde{\alpha}_t(j) = \alpha_{t \mid t-1}(j) \cdot \mathcal{N}(y_t \mid \mu_j, \Sigma_j), \qquad \alpha_{t \mid t}(j) = P(S_t = j \mid y_{1:t}; \theta) = \frac{\tilde{\alpha}_t(j)}{\sum_{m=1}^{K} \tilde{\alpha}_t(m)}$$
   - Computed in log-sum-exp arithmetic to guarantee numerical underflow safety over thousands of sessions.
2. **STRICTLY BANNED (Non-Causal Forward-Backward Smoothing):**
   - Baum-Welch / Viterbi / forward-backward smoothed posteriors $\gamma_t(j) = P(S_t = j \mid y_{1:T}; \theta)$ depend on future observations $y_{t+1:T}$.
   - Using $\gamma_t$ (or global Viterbi paths computed over $1\dots T$) as features, regime labels, or backtest triggers constitutes **severe lookahead leakage** and is explicitly prohibited!
   - *(Note: Parameter estimation via EM/Baum-Welch IS permitted strictly inside $\mathcal{D}_{\text{train}}$ ONLY; evaluation on validation/test/live MUST execute ONLY the causal forward filter $\alpha_{t \mid t}$ starting from prior state without ever reading $y_{t+1}$!)*

### State Label Identifiability (Canonical Sorting Across Folds)
Unsupervised mixture/HMM state indices $\{0, 1, \dots, K-1\}$ suffer **label switching** across random restarts or walk-forward refits (`State 0` in Fold 1 can become `State 2` in Fold 2).
- **Mandatory Solution:** After fitting on $\mathcal{D}_{\text{train}}$, permute state indices deterministically in **ascending order of emission volatility centroid** $\mu_{k, z_{\text{vol}}}$ (tie-breaking on expected trace variance $\text{tr}(\Sigma_k)$ and negative trend centroid):
  - `State 0`: Calm / Low-Volatility
  - `State 1`: Normal / Transition
  - `State 2`: Stress / High-Volatility (for $K=3$)
- Verify semantic alignment assertions in unit tests across multi-seed restarts.

---

## 4. Model-Order Selection ($K$), Stability & Retraining Controls

1. **Candidate Cardinality Range:** Restrict $K \in \{2, 3, 4\}$ (typically $K=3$ matches economic volatility regimes cleanly: Low-Vol, Normal, High-Vol Stress; $K=4$ adds Trending vs. Mean-Reverting splits only if validated out-of-sample). Never fit $K \ge 5$ on $< 2,500$ daily observations.
2. **Selection Criteria (Out-of-Sample First):**
   - Inner walk-forward **out-of-sample causal predictive log-likelihood**: $\sum_{t \in \text{val}} \ln \left(\sum_j \alpha_{t \mid t-1}(j) p(y_t \mid S_t=j)\right)$.
   - Penalized complexity tie-breaker (BIC within training fold only as pre-filter).
   - **Minimum State Occupancy & Dwell Constraint:** Reject any $K$ solution where any regime holds $< 5\%$ of training observations or has expected dwell duration $1 / (1 - A_{kk}) < 3$ trading days (chatter states).
3. **Stability & Parameter Uncertainty:**
   - Run multi-start EM (e.g., 10 deterministic seeds, selecting highest non-degenerate log-likelihood whose minimum variance eigenvalue $\lambda_{\min}(\Sigma_k) \ge 10^{-4}$).
   - Measure **Label Persistence** and **Churn Rate** ($\frac{1}{T}\sum \mathbb{I}(\hat{S}_t \neq \hat{S}_{t-1})$) out-of-sample across folds.
4. **Refit Cadence & Drift Monitoring:**
   - Refit on rolling/expanding walk-forward cadence (e.g., every 63 trading days / quarterly for daily models, never nightly on raw non-stationary shifts without validation).
   - Compute rolling 60-day filtered predictive log-likelihood z-score; if observed state surprise breaches 3-sigma floor for 5 consecutive sessions, emit `REGIME_DRIFT_WARNING` (new unknown structural break) and widen uncertainty intervals.

---

## 5. Regime Uncertainty, Transition Metrics & Downstream Consumption

Every causal regime snapshot emitted by `ml/regimes/` MUST expose full uncertainty diagnostics rather than a bare integer ID:

- **Filtered Posterior Vector:** $p_t = (\alpha_{t \mid t}(0), \dots, \alpha_{t \mid t}(K-1))$ (exact sum $= 1.0$, mapped to bounded `Decimal` probabilities at contract boundary).
- **One-Step Predictive Distribution:** $p_{t+1 \mid t} = p_t A$ (probability of next-session regime occupancy).
- **Normalized Shannon Entropy (Transition Uncertainty):**
  $$H^{\text{norm}}_t = -\frac{1}{\ln K} \sum_{k=0}^{K-1} \alpha_{t \mid t}(k) \ln\!\left(\max(\alpha_{t \mid t}(k), 10^{-15})\right) \in [0, 1]$$
  High entropy ($H^{\text{norm}}_t > 0.70$) explicitly flags an ambiguous boundary / regime transition phase.
- **Hard-Label Policy:** Emit argmax `dominant_regime` alongside `is_uncertain = (max(p_t) < 0.65)`. Consumers MUST NOT treat a 51%/49% posterior as a crisp regime classification.
- **Dwell Counter:** Consecutive sessions $d_t \ge 1$ since last dominant regime change (or high-confidence entry).

### Regime-Conditioned Downstream Evaluation Rules
- Phase 10.9 VaR/ES calibration (`evaluate_var_backtest`) and ML forecasting metrics (QLIKE, Log-Loss, MAE) MUST be reported both **pooled** and **stratified by causal `dominant_regime`** ($t_{\text{issue}}$ state), ensuring performance gains do not come solely from trivial calm-market fit while failing catastrophically during stress regimes.

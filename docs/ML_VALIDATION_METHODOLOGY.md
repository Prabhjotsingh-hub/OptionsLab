# OptionsLab ML Validation Methodology & Statistical Governance

- **Document Status:** Phase 11.1 Validation Specification + Phase 11.3 Regime Walk-Forward (`ml.regimes.pipeline`) + Phase 11.4 Purged Walk-Forward Baseline Comparison (`ml.forecasting.pipeline`) + Phase 11.5 Inner-Fold Hyperparameter Selection, Permutation Importance & Benchmark Comparison (`ml.forecasting.model_selection`, `feature_importance`, `advanced_pipeline`) + Phase 11.6 Probability Calibration & Predictive Uncertainty (`ml.calibration`) Implemented
- **Baseline Commit:** `21661fd379463a877882bd85f9401588f09e8931` (extended through `9c4ae3a` & Phase 11.6)
- **Scope:** End-to-end ML model validation, anti-leakage purging/embargoing, hyperparameter tuning controls, multiple-hypothesis testing, calibration diagnostics, and promotion gates reusing OptionsLab Phase 10.8 & 10.9.

---

## 1. Authoritative Reuse of Phase 10 Validation Infrastructure

Phase 10.8 (`backtesting/validation/`) and Phase 10.9 (`backtesting/risk_validation/`) already provide audited, leakage-resistant temporal validation primitives. Phase 11 `ml/validation/` MUST **wrap and adapt** those primitives rather than reimplementing ad-hoc train/test splitters (such as `sklearn.model_selection.KFold`, which violates temporal causality!).

### Exact Reuse Mapping (`ml/validation/` -> Phase 10 APIs)

| Phase 11 Validation Requirement | Existing Phase 10 API Reused | Adaptation Contract |
| :--- | :--- | :--- |
| Temporal fold generation (expanding & rolling windows) | `backtesting.validation.generate_walk_forward_folds` & `WalkForwardConfig` | Map ML decision timestamps $t_{\text{issue}}$ to fold boundaries; mandate minimum training history $\ge$ max feature warmup + 252 trading sessions (or 120 minimum for shorter intraday/vol experiments). |
| Label overlap purging & post-test embargo | `backtesting.validation.apply_purging_and_embargo`, `TemporalObservation`, `InformationInterval`, `EmbargoConfig` | Represent each sample $i$ as `InformationInterval(start=t_issue, end=t_label)`. Purge every training sample whose interval overlaps the test/validation window, plus append `embargo_duration >= horizon_H`. |
| Controlled hyperparameter selection (inner loop) | `backtesting.validation.run_controlled_parameter_selection`, `run_nested_walk_forward_selection`, `ParameterCandidateSpec`, `SelectionCriterionConfig`, `SelectionTrialRecord`, `PreprocessingFitRecord` | Hyperparameter grids, regularization penalties ($\alpha, \lambda$), tree depth, scalers (`PreprocessingFitRecord`), and probability calibrators are fitted ONLY inside inner folds and logged via `SelectionTrialRecord`; zero tuning against outer test folds or final holdout. |
| Locked out-of-sample holdout registry | `backtesting.validation.HoldoutRegistry` & `create_holdout_specification` | Reserve final $15\%\text{–}20\%$ chronological block (minimum 120 trading days for daily models) locked before model exploration begins. Single evaluation only after candidate passes all walk-forward gates; every touch logs an immutable SHA-256 JSON receipt. |
| Programmatic leakage detection & causal boundary audit | `backtesting.validation.detect_validation_leakage` & `audit_causal_view_boundary` | Run automated fold-overlap, feature-timestamp, and `CausalDataView` violation assertions prior to scoring any outer fold. |
| Multiple-testing correction & statistical significance | `backtesting.validation.compute_deflated_sharpe_ratio`, `compute_benjamini_hochberg_fdr`, `compute_block_bootstrap_ci` | Adjust all candidate p-values across total number of hyperparameter/model trials ($M_{\text{trials}}$); track cumulative search count in registry so silent "trial-reset" cherry picking is blocked. |
| Volatility & tail-risk forecast evaluation | `backtesting.risk_validation.evaluate_var_backtest`, `evaluate_es_calibration`, `compare_risk_models`, `RiskForecastRecord`, `RealizedLossRecord`, `align_forecasts_and_realized_losses` | Map ML quantile / volatility forecasts into `RiskForecastRecord` and verify Kupiec POF, Christoffersen conditional coverage, Basel zones, and Acerbi-Szekely ES calibration alongside economic P&L. |

---

## 2. Purged Walk-Forward & Nested CV Topology

Standard random K-Fold CV leaks future autocorrelation, volatility clustering, and overlapping target labels from $t+1$ into predicting $t$. OptionsLab mandates **Chronological Walk-Forward with Purging, Embargo, and Nested Inner Validation**:

```text
Timeline ──────────────────────────────────────────────────────────────────────────────►
|====================== Fold 1 ======================|
[  Train F1   ][Purge][ Embargo ][   Val F1   ]
                      |========================= Fold 2 =========================|
                      [  Train F2 (Expanding/Rolling)  ][Purge][ Embargo ][ Val F2 ]
                                                                           |== LOCKED HOLDOUT ==|
                                                                           [ Never Touched Till ]
                                                                           [  Final Gate Only   ]
```

### Nested Tuning Discipline (Zero Hyperparameter Peeking)
For every outer split $k$:
1. Outer training window $\mathcal{D}_{\text{train}, k}$ is further subdivided into inner purged walk-forward splits (via `run_nested_walk_forward_selection`).
2. **All data-dependent steps** run strictly inside the inner training subsets:
   - Outlier winsorization bounds
   - Scaling parameters (median/IQR or mean/std)
   - Feature selection (if enabled — discouraged for low-dimensional baselines)
   - Hyperparameter grid evaluation
   - Probability calibration (Platt sigmoid or Isotonic regression — fitted on inner validation out-of-fold predictions ONLY, NEVER on $\mathcal{D}_{\text{train}, k}$ in-sample predictions which suffer overfitting!)
3. Refit selected configuration + inner-calibrated post-processor on $\mathcal{D}_{\text{train}, k}$ (using chronologically split pre-calibrator tail if calibrating probabilities) and score strictly once on purged $\mathcal{D}_{\text{test}, k}$.

---

## 3. Task-Specific Metric Selection & Unsuitable Metric Bans

Using the wrong loss or evaluation metric invalidates quantitative conclusions. Every Phase 11 target family uses strictly matched primary metrics, diagnostic metrics, and banned metrics:

### 3.1 Regression — Forward Returns & IV Changes (`T1`, `T4`)
- **Primary Metrics:**
  - For forward returns (`T1`), Campbell-Thompson / Gu-Kelly-Xiu zero-mean benchmark Out-of-Sample $R^2$:
    $$R^2_{\text{OOS}, 0} = 1 - \frac{\sum_{i} (y_i - \hat{y}_i)^2}{\sum_{i} y_i^2}$$
    *(evaluating strictly against the causal zero-return martingale rather than noisy $\bar{y}_{\text{train}}$)*.
  - For IV changes (`T4`), persistence benchmark $R^2_{\text{OOS}, \text{persist}} = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum y_i^2}$ (since $\Delta\text{IV} = 0$ is persistence), MAE, and Huber loss.
  - Also log expanding-mean $R^2_{\text{OOS}, \bar{y}_{\text{train}}} = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y}_{\text{train}})^2}$ for linear target comparability where unconditional drift is non-zero.
- **Diagnostic Metrics:** Spearman rank IC (Information Coefficient) per period, Hit-Rate weighted by magnitude ($\text{sign}(\hat{y}_i) = \text{sign}(y_i)$ on non-zero thresholds).
- **Banned / Unsuitable Metrics:** In-sample $R^2$ (trivially inflated by complexity); $R^2_{\text{OOS}}$ using full-period mean $\bar{y}_{\text{full}}$ (leaks future sample mean!).

### 3.2 Volatility / Variance Forecasting (`T3`)
- **Primary Metric (Strictly Proper):** **QLIKE** (Quasi-Likelihood loss), robust to multiplicative variance errors and invariant to scale:
  $$\text{QLIKE}(\widehat{RV}_t, RV_t) = \frac{RV_t}{\widehat{RV}_t} - \ln\!\left(\frac{RV_t}{\widehat{RV}_t}\right) - 1, \qquad \widehat{RV}_t = \max(\widehat{RV}^{\text{raw}}_t, \epsilon_{\text{var}})$$
- **Secondary Metrics:** RMSE on $\sigma_t = \sqrt{RV_t}$, MSE on $\ln(RV_t)$, Mincer-Zarnowitz regression ($RV_t = \alpha + \beta \widehat{RV}_t + u_t$, testing $H_0: (\alpha, \beta) = (0, 1)$ via HAC/Newey-West SEs), Diebold-Mariano differential vs. `EWMA(0.94)` baseline.
- **Banned / Unsuitable Metrics:** Plain MSE on raw variance $RV_t$ alone (completely dominated by 2–3 extreme crash days like March 2020), MAPE (blows up near low-volatility regimes).

### 3.3 Probabilistic & Tail-Event Classification (`T2`, `T5`)
- **Primary Metrics:** **Log-Loss** (strictly proper scoring rule penalizing overconfident wrong tail calls) and **Brier Score** ($BS = \frac{1}{N}\sum (\hat{p}_i - y_i)^2$, decomposed into Calibration + Resolution + Uncertainty).
- **Secondary & Tail Metrics:** PR-AUC (Precision-Recall AUC — mandatory for imbalanced tail classes), Expected Calibration Error (`ECE` across 10 reliability bins with minimum sample counts), ROC-AUC.
- **Banned / Unsuitable Metrics:** **Raw Accuracy** (e.g., predicting "no crash" every day achieves $97\%$ accuracy on a $3\%$ tail event while having zero skill!).

### 3.4 Quantile & VaR/ES Risk Forecasting (`T1-Q`, `T5`)
- **Primary Metrics:** Pinball (tick) loss $\rho_\tau(u) = (\tau - \mathbb{I}(u < 0)) u$; Kupiec Proportion of Failures (POF), Christoffersen conditional coverage (independence of exceedances), and Acerbi-Szekely ES calibration executed directly via `backtesting.risk_validation.evaluate_var_backtest` & `evaluate_es_calibration`.
- **Banned / Unsuitable Metrics:** Mean error of quantiles without conditional independence tests (a model that bunches all breaches in one crisis month can have exact 5% unconditional coverage while failing risk control catastrophically).

### 3.5 Market Regimes (Unsupervised / Filtered — `R1`–`R3`)
- **Primary Metrics:** Causal out-of-sample predictive log-likelihood $\sum \ln P(y_t \mid y_{1:t-1})$, empirical regime stability (median dwell duration, daily churn / flip rate, posterior state entropy), out-of-sample separation of conditional forward realized volatility / drawdown across assigned states.
- **Banned / Unsuitable Metrics:** In-sample BIC/AIC alone (favors over-parameterized noise states unless checked on outer folds), smoothed hindsight return separation using $P(S_t \mid y_{1:T})$.

---

## 4. Probability Calibration & Uncertainty Validation (`ml/calibration/`)

Downstream portfolio sizing, fractional bet scaling, and tail-risk controls require **chronologically calibrated probabilities and coverage-audited prediction intervals** (documented in detail in [ML_PROBABILITY_CALIBRATION.md](ML_PROBABILITY_CALIBRATION.md) and [ML_PREDICTIVE_UNCERTAINTY.md](ML_PREDICTIVE_UNCERTAINTY.md)):

1. **Disjoint 5-Stage Chronological Partitions:** Calibration fitting (`CALIBRATION_FIT`) MUST occur chronologically strictly after base-model training (`TRAIN`) using Phase 10.8 purging/embargoing (`label_available_at_utc <= cutoff`), and calibrator method selection (`CALIBRATION_SELECT`: `IDENTITY` vs `SIGMOID_PLATT` vs `ISOTONIC_PAV`) MUST evaluate on a separate post-fit slice—never on `CALIBRATION_FIT`, `TRAIN`, or `LOCKED_HOLDOUT`.
2. **Minimum Calibration Support & Fail-Closed Refusal:** Return explicit `UNAVAILABLE_*` statuses when calibration samples, minority-class counts (`>= 5` Platt, `>= 10` Isotonic), or distinct score counts fail thresholds; retain `IDENTITY` unless a fitted calibrator improves `CALIBRATION_SELECT` `LOG_LOSS` or `BRIER_SCORE` by `>= min_improvement_threshold`.
3. **Subgroup & Regime Conditional Coverage Verification:** Prediction intervals (symmetric/quantile residual & split-conformal variants) MUST report horizon-, forward-filtered regime-, and chronological-window-stratified empirical coverage alongside Winkler Interval Scores, suppressing percentages below `min_subgroup_samples` so marginal averages never conceal stress-regime failures.

---

## 5. Multiple-Hypothesis Control & Statistical Safeguards

Testing 50 feature sets $\times$ 10 hyperparameters $\times$ 4 horizons ($M = 2,000$ trials) on 1,500 daily bars guarantees false discoveries under naive $p < 0.05$ checks. Phase 11 enforces four mandatory defenses:

1. **Trial Ledger Accounting:** Every validation run logs a deterministic trial counter $M_{\text{trials}}$ into `ml/registry/` grouped by experiment hypothesis family (no silent deletion of losing trials).
2. **Deflated Sharpe Ratio (`compute_deflated_sharpe_ratio`):** Economic strategy-linked evaluations MUST report DSR adjusted for $M_{\text{trials}}$, sample length, skewness, and excess kurtosis (requiring $\text{DSR} \ge 0.95$ for candidate promotion when linked to trading rules).
3. **Benjamini-Hochberg FDR (`compute_benjamini_hochberg_fdr`):** Multi-model/multi-horizon comparisons control False Discovery Rate at $q \le 0.05$ using overlapping-horizon-adjusted Newey-West / stationary block bootstrap p-values (`compute_block_bootstrap_ci`, block length $\ge H$).
4. **Minimum Economic Effect Size Gate (Friction-Adjusted):** Statistical significance is insufficient if predicted edge is smaller than Phase 10.5 transaction fees + realistic slippage sweep ($\text{spread} + \text{STT} + \text{exchange/SEBI fees}$). Candidate must retain positive net utility under a **2x friction stress sweep**.

---

## 6. Model Promotion & Retirement Gates (Implemented Checklist)

Within the 9-state governance lifecycle in `ml/registry/` (`REGISTERED -> TRAINED -> VALIDATION_PENDING -> VALIDATED -> CANDIDATE -> PROMOTED <-> SUSPENDED -> RETIRED`, or terminal `REJECTED`), entering `PROMOTED` (research/staging promotion ONLY; `is_live_trading_authorized=False` permanently) requires all implemented gates to pass cleanly:

| Gate | Requirement | Enforced By |
| :--- | :--- | :--- |
| **G1: Causal Audit & Non-Synthetic Evidence** | Zero critical/high findings in `detect_validation_leakage` (`leakage_clean=True`), `holdout_touched=False`, `is_synthetic_data=False`, and `HISTORICAL_MARKET_DATA_EVALUATED` | `ml/validation` + `ml/registry` |
| **G2: Baseline Dominance & Stability** | Beats naive persistence / EWMA / Ridge-Logistic baseline on primary out-of-sample metric across `>= min_fold_dominance_fraction` (default `0.60`) of walk-forward folds & pooled OOS test (`ValidationVerdict.PASS`) | `ml/validation` |
| **G3: Tail & Calibration** | Calibrated `ECE` & interval `coverage_error` verified within `coverage_tolerance`; non-None regression interval coverage summary required | `ml/validation` + `ml/calibration` |
| **G4: Multi-Testing** | Survives Benjamini-Yekutieli / Benjamini-Hochberg FDR control (`rejected_fdr=True` with positive mean loss differential) over Bartlett Newey-West HAC DM + HLN statistics | `ml/validation` |
| **G5: Locked Holdout Quarantine** | Holdout data at or after `holdout_start_utc` stays strictly excluded during fitting, tuning, calibration, and walk-forward comparison (`holdout_touched=False`) | `ml/validation` + `backtesting.validation` |

---

## 7. Phase 11.7 Unified Walk-Forward Execution (`ml/validation/`)

Phase 11.7 operationalizes Sections 1–5 in [ml/validation/](../ml/validation/) and is documented completely in [ML_WALK_FORWARD_VALIDATION.md](ML_WALK_FORWARD_VALIDATION.md):

1. **Unified Pipeline (`run_comprehensive_walk_forward_validation`):** Connects `validate_and_filter_dataset()`, Phase 10.8 `generate_walk_forward_folds()` + `detect_validation_leakage()`, in-fold Phase 11.4 tuning, in-fold Phase 11.3 forward-filtered HMM fitting, Phase 11.6 calibration & conformal uncertainty fitting, `verify_benchmark_sample_equivalence()`, regime/transition stratification, cross-fold slope aggregation, Bartlett Newey-West HAC Diebold-Mariano + Harvey-Leybourne-Newbold tests, and Benjamini-Yekutieli FDR adjustment.
2. **Controlled Robustness (`run_controlled_robustness_analysis`):** Evaluates predeclared window/seed/calibration sensitivity variants strictly with `feeds_back_into_selection=False` so post-hoc robustness checks cannot mutate model selection.
3. **Synthetic vs Historical Boundary:** Reports execution on synthetic storage fixtures under `ValidationVerdict.SYNTHETIC_FIXTURE_ONLY` and `EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY`, never conflating pipeline correctness with live NSE market performance.

---

## 8. Phase 11.8 Registry Governance, Reproducibility & Monitoring Integration

Phase 11.8 binds validated Phase 11.7 outputs into immutable governance & offline diagnostic workflows:

1. **Validation-Gated Registry Promotion ([ML_MODEL_REGISTRY.md](ML_MODEL_REGISTRY.md)):** Entering `VALIDATED`, `CANDIDATE`, or `PROMOTED` requires a verified `ComprehensiveWalkForwardReport` matching model/target/feature identity. Synthetic-fixture evidence (`SYNTHETIC_FIXTURE_ONLY`) is blocked from `PROMOTED`, and `PROMOTED` strictly locks `is_live_trading_authorized=False`.
2. **Reproducibility Audit ([ML_REPRODUCIBILITY.md](ML_REPRODUCIBILITY.md)):** Verifies configuration, data/seed provenance, structural tree/kernel/linear parameter diffs, and numerical prediction tolerance without claiming unsupported cross-platform bitwise identity.
3. **Offline Monitoring Separation ([ML_MODEL_MONITORING.md](ML_MODEL_MONITORING.md)):** Compares batch inputs against versioned `MonitoringBaseline` snapshots strictly after `label_available_at_utc <= evaluation_as_of_utc`; emitted alerts supply evidence only and never alter lifecycle state automatically.

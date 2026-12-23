# OptionsLab Phase 11.6 Design Report — Probability Calibration, Predictive Uncertainty & Reliability Engineering

- **Baseline Commit:** `9c4ae3aff93e6559b7ef012080a789679de69a33` (`feat(ml): implement advanced forecasting models`)
- **Scope:** Phase 11.6 classification probability calibration (`IDENTITY`, `SIGMOID_PLATT`, `ISOTONIC_PAV`), calibration metrics (`Brier`, `Murphy decomposition`, `Log-Loss`, `Reliability Bins`, `ECE`, `MCE`, `Calibration Intercept/Slope`), chronological regression prediction intervals (`CHRONOLOGICAL_RESIDUAL_SYMMETRIC`, `CHRONOLOGICAL_RESIDUAL_QUANTILE`, `SPLIT_CONFORMAL_SYMMETRIC`, `SPLIT_CONFORMAL_LOCALLY_WEIGHTED`), coverage/Winkler/pinball evaluation, ensemble disagreement diagnostics, forward-filtered market-regime stratification/calibration, and integration with Phases 11.4 and 11.5.
- **Architectural & Boundary Guarantees:** Zero modifications to Phases 1–10 (`core/`, `market_data/`, `backtesting/`, `config/`, `app/`), zero alterations to Phase 11.2–11.5 fitting or prediction contracts, zero new runtime dependencies (`ml/` remains pure `numpy>=1.26.0` `float64` + `PCG64`, zero `pickle`, zero `datetime.now()`).

---

## 1. Chronological 5-Stage Partition Architecture

Every calibration workflow explicitly separates non-overlapping chronological role partitions anchored to `label_available_at_utc` cutoffs via Phase 10.8 `apply_purging_and_embargo` and `InformationInterval(start_utc=t_obs, end_utc=t_label)`:

1. **`TRAIN` ($T_{\text{fit}}$):** Base learner training window strictly enforcing `label_available_at_utc <= training_cutoff_utc`.
2. **`VALIDATION_SELECTION` ($V_{\text{sel}}$):** Inner purged walk-forward window inside `TRAIN` used strictly by Phase 11.5 hyperparameter selection.
3. **`CALIBRATION_FIT` ($C_{\text{fit}}$):** Out-of-sample predictions emitted by the frozen $T_{\text{fit}}$ base model over observations whose `issue_timestamp_utc > training_cutoff_utc` and `label_available_at_utc <= cal_fit_cutoff_utc`, purged and embargoed against $T_{\text{fit}}$ and $C_{\text{select}}$.
4. **`CALIBRATION_SELECT` ($C_{\text{select}}$):** Separate chronological post-$C_{\text{fit}}$ partition (`label_available_at_utc <= cal_select_cutoff_utc`) used to compare candidate calibrators (`IDENTITY`, `SIGMOID_PLATT`, `ISOTONIC_PAV`) without fitting-set optimism.
5. **`FINAL_EVALUATION` ($E_{\text{final}}$):** Strictly out-of-sample post-calibration partition (`issue_timestamp_utc > cal_end_utc`) disjoint from **`LOCKED_HOLDOUT`** (`>= holdout_start_utc`).

---

## 2. Classification Probability Calibration & Evaluation

- **Identity Baseline:** Preserves raw classifier probabilities verbatim as an explicit competitor; fitted calibrators replace Identity ONLY when strictly improving the configured selection metric (`LOG_LOSS` or `BRIER_SCORE`) on `CALIBRATION_SELECT` by `>= min_improvement_delta` (default `1e-4`), avoiding complexity overfitting.
- **Sigmoid / Platt Scaling:** Fits $p_{\text{cal}} = \sigma(a \cdot z + b)$ via damped Newton-Raphson (IRLS) with backtracking line search and Lin-Lin-Weng target smoothing ($t_+ = (N_+ + 1)/(N_+ + 2)$, $t_- = 1/(N_- + 2)$) on clipped logits $z = \operatorname{logit}(\operatorname{clip}(p, \epsilon, 1-\epsilon))$, preventing probability divergence under separable scores. Minimum sample and minority-class support enforced (`min_samples >= 20`, `min_minority >= 5`).
- **Isotonic PAV Calibration:** Weighted Pool Adjacent Violators algorithm pooling tied probabilities prior to isotonic merging, strictly preserving non-decreasing probabilities across blocks and clamping within `[clip_eps, 1 - clip_eps]`. Requires larger calibration support (`min_samples >= 60`, `min_minority >= 10`, distinct non-degenerate score count) to prevent step-function overfitting.
- **Metrics & Diagnostics:** Brier Score + exact Murphy decomposition ($\text{BS} = \text{REL} - \text{RES} + \text{UNC}$), Brier Skill Score vs base rate, Log-Loss with explicit clip `prob_clip_eps`, Uniform-Width & Quantile-Mass reliability bins handling empty bins (`None` empirical rates without synthetic zeroing), ECE, MCE, logistic recalibration joint `(intercept, slope)` + Calibration-in-the-Large intercept ($\beta = 1$), and class-wise probability separation diagnostics.

---

## 3. Regression Predictive Uncertainty, Coverage & Disagreement

- **Methods:**
  - `CHRONOLOGICAL_RESIDUAL_SYMMETRIC`: Empirical quantile $q_{1-\alpha}(|y_i - \hat{y}_i|)$ producing $\hat{y} \pm q_{1-\alpha}$ (`requires_central_containment=True`).
  - `CHRONOLOGICAL_RESIDUAL_QUANTILE`: Separate empirical lower/upper signed residual quantiles $q_{\alpha/2}(y_i - \hat{y}_i)$ and $q_{1-\alpha/2}(y_i - \hat{y}_i)$ capturing residual skewness/bias without falsely claiming quantile regression (`lower <= upper` always enforced).
  - `SPLIT_CONFORMAL_SYMMETRIC`: Finite-sample order statistic at index $k = \lceil (n + 1)(1 - \alpha) \rceil$ of nonconformity scores $|y_i - \hat{y}_i|$. Explicitly discloses that finite-sample exchangeability guarantees do NOT hold unconditionally for serially dependent non-stationary financial time series.
  - `SPLIT_CONFORMAL_LOCALLY_WEIGHTED`: Normalized conformal residual $|y_i - \hat{y}_i| / \max(s_i, s_{\text{floor}})$ scaled by strictly positive causal volatility scale $s_t$.
- **Coverage Evaluation:** Reports marginal empirical coverage, signed coverage error, mean/median interval width, exact Winkler Interval Score, exact pinball loss check, and horizon/regime/window subgroup tables suppressing percentages below `min_subgroup_samples`.
- **Model Disagreement & Regime Conditioning:** Computes cross-member `sample_std`, `iqr_spread`, `min_max_range`, and pairwise dispersion separately from calibrated intervals with explicit non-calibration disclosures. Regime calibration accepts strictly causal `is_forward_filtered=True` Phase 11.3 outputs and falls back cleanly to unconditional calibration only when configured and subgroup weights fall below minimum thresholds.

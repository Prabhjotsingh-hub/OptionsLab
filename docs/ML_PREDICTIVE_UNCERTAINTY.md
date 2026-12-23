# OptionsLab ML Predictive Uncertainty & Ensemble Disagreement (`ml/calibration/`)

- **Status:** Phase 11.6 Implemented (`ml/calibration/`)
- **Supported Targets:** Continuous `TargetUnit` targets (`LOG_RETURN`, `ANNUALIZED_VOLATILITY`, `ANNUALIZED_VARIANCE`, `LOG_VARIANCE`). Attaching regression intervals to `BINARY_CLASS` targets fails closed with `CalibrationSchemaMismatchError`.

---

## 1. Predictive Interval Methods & Assumptions

All intervals estimate bounds strictly out-of-sample over a post-training chronological calibration partition (`CALIBRATION_FIT`), preserving model identity, target specification, forecast horizon, and `label_available_at_utc` cutoffs.

### 1.1 Chronological Residual Symmetric (`CHRONOLOGICAL_RESIDUAL_SYMMETRIC`)
Computes empirical quantile $q_{1-\alpha}$ of historical absolute residuals $|y_i - \hat{y}_i|$ over the chronological calibration partition and emits symmetric central bounds $[\hat{y} - q_{1-\alpha},\; \hat{y} + q_{1-\alpha}]$ (`requires_central_containment=True`). Assumes residual scale stability across future windows.

### 1.2 Chronological Residual Quantile (`CHRONOLOGICAL_RESIDUAL_QUANTILE`)
Computes separate lower and upper empirical quantiles $q_{\alpha/2}(r)$ and $q_{1-\alpha/2}(r)$ of signed residuals $r_i = y_i - \hat{y}_i$, emitting $[\hat{y} + q_{\alpha/2},\; \hat{y} + q_{1-\alpha/2}]$.
- Captures asymmetric tail skewness and bias without enforcing `lower <= point_prediction <= upper` (`requires_central_containment=False`), while strictly enforcing `lower_bound <= upper_bound`.
- Explicitly disclosed as **empirical historical residual quantiles**, NOT conditional quantile regression.

### 1.3 Split Conformal Symmetric (`SPLIT_CONFORMAL_SYMMETRIC`)
Uses the finite-sample conformal order statistic at 1-based rank $k = \lceil (n + 1)(1 - \alpha) \rceil$ of nonconformity scores $s_i = |y_i - \hat{y}_i|$. If $k > n$ (insufficient samples for target coverage $1-\alpha$), returns `UNAVAILABLE_INSUFFICIENT_DATA`.
- **Exchangeability Disclosure:** Classical finite-sample coverage guarantees $\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$ assume **exchangeability**, which does **NOT** strictly hold for serially correlated, volatility-clustering financial time series.

### 1.4 Locally-Weighted Split Conformal (`SPLIT_CONFORMAL_LOCALLY_WEIGHTED`)
Scales nonconformity scores by strictly positive causal volatility scale $w_i$ ($\max(w_i, \text{floor})$): $s_i = |y_i - \hat{y}_i| / w_i$, emitting adaptive heteroskedastic bounds $[\hat{y} \pm \hat{q}_{1-\alpha} \cdot w_t]$. Fails closed (`CalibrationValidationError`) if positive causal `local_scale` is omitted at inference time.

---

## 2. Coverage, Interval Score & Subgroup Diagnostics

Evaluated out-of-sample by `evaluate_uncertainty_intervals`:
- **Empirical Coverage & Coverage Error:** $\hat{c} = \frac{1}{N}\sum \mathbf{1}\{y_i \in [L_i, U_i]\}$ and signed error $\hat{c} - (1-\alpha)$.
- **Mean & Median Interval Width:** Sharpness measures $\operatorname{mean}(U_i - L_i)$ and $\operatorname{median}(U_i - L_i)$.
- **Winkler / Interval Score (lower strictly better):**
  $$S_\alpha(L, U; y) = (U - L) + \frac{2}{\alpha}(L - y)\mathbf{1}\{y < L\} + \frac{2}{\alpha}(y - U)\mathbf{1}\{y > U\}$$
- **Pinball Loss:** Verified identically across $\tau_{\text{lo}} = \alpha/2$ and $\tau_{\text{hi}} = 1 - \alpha/2$, satisfying $S_\alpha \equiv \frac{2}{\alpha}(\rho_{\tau_{\text{lo}}} + \rho_{\tau_{\text{hi}}})$.
- **Marginal vs. Conditional Coverage:** Stratifies metrics independently across target horizon, forward-filtered market regime (`CanonicalRegimeLabel`), and chronological evaluation sub-windows. Any subgroup below `min_subgroup_samples` **suppresses** `empirical_coverage` and `coverage_error` to `None` (`is_sufficient_sample=False`) so undersized groups never report misleading percentages.

---

## 3. Ensemble Model Disagreement (`ModelDisagreementEstimate`)

- Aggregates $\ge 2$ distinct valid model forecasts sharing exact instrument, target specification, horizon, and `issue_timestamp_utc`, reporting `sample_std` (`ddof=1`), `iqr_spread`, `min_max_range`, and `mean_prediction`/`median_prediction`.
- Explicitly decoupled from calibrated predictive intervals (`disagreement_interpretation_note`): disagreement measures cross-estimator dispersion across correlated learners trained on shared features and is **not** calibrated coverage or an exact epistemic-vs-aleatoric uncertainty decomposition.

---

## 4. Refusal & Fallback Conditions

1. `CALIBRATION_FIT` sample count below threshold or $\lceil (n+1)(1-\alpha) \rceil > n$ -> `UNAVAILABLE_INSUFFICIENT_DATA` (`lower_bound` / `upper_bound` not manufactured).
2. Raw point forecast abstained/blocked (`status != VALID`) -> `ABSTAINED_RAW_FORECAST` (`prediction_interval=None`).
3. Non-finite residual, invalid coverage outside $(0, 1)$, wrong horizon/target, or backward-smoothed regime -> explicit typed exception (`CalibrationValidationError`, `CalibrationSchemaMismatchError`, `CalibrationCausalityError`).

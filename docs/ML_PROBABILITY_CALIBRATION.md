# OptionsLab ML Probability Calibration (`ml/calibration/`)

- **Status:** Phase 11.6 Implemented (`ml/calibration/`)
- **Supported Targets:** `TargetUnit.BINARY_CLASS` (`fwd_dir_up_1p`, `fwd_dir_up_5p`) across all Phase 11.4 and Phase 11.5 classification models (`CLASSIFICATION_BASE_RATE`, `LOGISTIC_REGRESSION`, `RANDOM_FOREST_CLASSIFIER`, `EXTRA_TREES_CLASSIFIER`, `GRADIENT_BOOSTED_CLASSIFIER`).

---

## 1. Chronological 5-Stage Partition Architecture

Probability calibration requires strictly disjoint out-of-sample partitions anchored to `label_available_at_utc` via Phase 10.8 `apply_purging_and_embargo`:

1. **`TRAIN` ($T_{\text{fit}}$):** Base learner training window (`label_available_at_utc <= training_cutoff_utc`).
2. **`VALIDATION_SELECTION` ($V_{\text{sel}}$):** Inner purged walk-forward window inside `TRAIN` used strictly by Phase 11.5 hyperparameter tuning.
3. **`CALIBRATION_FIT` ($C_{\text{fit}}$):** Out-of-sample scores produced by the frozen $T_{\text{fit}}$ base model over observations starting strictly after `training_cutoff_utc` with labels available by `label_availability_cutoff_utc`, purged/embargoed against $C_{\text{select}}$ and `FINAL_EVALUATION`.
4. **`CALIBRATION_SELECT` ($C_{\text{select}}$):** Separate chronological post-$C_{\text{fit}}$ partition used strictly to compare `IDENTITY`, `SIGMOID_PLATT`, and `ISOTONIC_PAV` out-of-sample without selection optimism.
5. **`FINAL_EVALUATION` & `LOCKED_HOLDOUT`:** Unseen test partitions evaluated after calibrators are frozen; `LOCKED_HOLDOUT` (`HoldoutRegistry`) is strictly prohibited inside calibration fitting or selection.

---

## 2. Calibration Algorithms & Exact Formulas

### 2.1 Identity Baseline (`IDENTITY`)
Preserves raw predicted probabilities $p_{\text{cal}} = p_{\text{raw}} \in [0, 1]$ verbatim. Serves as a mandatory reference baseline: fitted calibrators NEVER replace `IDENTITY` automatically unless out-of-sample proper scoring on `CALIBRATION_SELECT` improves by at least `min_improvement_threshold` (default `1e-3`).

### 2.2 Sigmoid / Platt Scaling (`SIGMOID_PLATT`)
1. Transforms bounded probability predictions into log-odds:
   $$z_i = \ln\!\left(\frac{\tilde{p}_i}{1 - \tilde{p}_i}\right), \qquad \tilde{p}_i = \operatorname{clip}(p_i, \epsilon, 1 - \epsilon)$$
2. Applies Lin–Lin–Weng (2007) Bayesian prior label smoothing to prevent unbounded coefficient separation:
   $$t_+ = \frac{N_+ + 1}{N_+ + 2}, \qquad t_- = \frac{1}{N_- + 2}$$
3. Solves L2-stabilized regularized binary cross-entropy using damped Newton–Raphson with Armijo backtracking line search:
   $$p_{\text{cal}}(z) = \sigma(a z + b), \qquad \hat{p}_{\text{out}} = \operatorname{clip}\bigl(p_{\text{cal}}, \epsilon, 1-\epsilon\bigr)$$
   *(Defaults: `min_samples=20`, `min_minority_class=5`, `clip_eps=1e-6`.)*

### 2.3 Isotonic Regression (`ISOTONIC_PAV`)
1. Groups identical/tied scores (`|p_i - p_j| <= 1e-12`) prior to merging so calibration output is permutation-invariant across ties.
2. Executes weighted Pool Adjacent Violators (PAV), merging contiguous violating blocks until $\hat{v}_0 \le \hat{v}_1 \le \dots \le \hat{v}_{B-1}$.
3. Maps continuous interior query gaps smoothly via monotone linear interpolation between adjacent block boundaries and clamps outputs within `[clip_eps, 1 - clip_eps]`.
   *(Defaults: `min_samples=60`, `min_minority_class=10`, `min_distinct_scores=5` to guard against small-sample staircase overfitting.)*

---

## 3. Calibration Diagnostics & Metrics

- **Brier Score & Murphy (1973) Decomposition (lower Brier/REL better, higher RES better):**
  $$\text{BS} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2, \qquad \text{BS} \approx \text{REL} - \text{RES} + \text{UNC}$$
  reported alongside **Brier Skill Score** $\text{BSS} = 1 - \text{BS} / (\bar{y}(1 - \bar{y}))$.
- **Log-Loss (lower better):** $-\frac{1}{N}\sum [y_i \ln(\tilde{p}_i) + (1 - y_i)\ln(1 - \tilde{p}_i)]$ using explicit `prob_clip_eps = 1e-12`.
- **Reliability Diagrams (`UNIFORM_WIDTH` & `QUANTILE_MASS`):** Computes **ECE** $= \sum_k \frac{n_k}{N}|\bar{p}_k - \bar{y}_k|$ and **MCE** $= \max_k |\bar{p}_k - \bar{y}_k|$. Empty bins set `mean_predicted_prob`, `empirical_positive_rate`, and `abs_calibration_gap` to `None` rather than fabricating zeros. ECE/MCE explicitly warn callers about bin-count sensitivity.
- **Logistic Recalibration Intercept & Slope:** Fits joint $\operatorname{logit}(P(Y=1)) = \alpha + \beta \operatorname{logit}(\tilde{p}_i)$ (ideal $(\alpha, \beta) = (0, 1)$) plus Calibration-in-the-Large ($\alpha$ fixing $\beta = 1$) via numerically stable Newton–Raphson, flagging `recalibration_degenerate=True` on single-class, zero-variance scores, or quasi-separation rather than returning unstable numbers.

---

## 4. Regime-Conditional & Fail-Closed Refusal Behavior

- Accepts strictly causal `is_forward_filtered=True` Phase 11.3 regime vectors; backward-smoothed regimes raise `CalibrationCausalityError`.
- Refuses to manufacture calibrated parameters when `CALIBRATION_FIT` lacks minimum samples (`UNAVAILABLE_INSUFFICIENT_DATA`), contains only one class (`UNAVAILABLE_SINGLE_CLASS`), or has constant predictions (`UNAVAILABLE_DEGENERATE_SCORES`).
- Refuses to fit separate regime-conditional calibrators when a regime subgroup fails minimum support; falls back to unconditional calibration ONLY when `fallback_to_unconditional_allowed=True` and explicitly sets `regime_fallback_used=True`.

---

## 5. Honest Interpretation & Limitations

- A calibrated probability of `0.70` reflects alignment observed under historical calibration regimes and is **not** a guarantee of future empirical frequency during unseen volatility regimes or structural breaks.
- Current integration tests verify exact metric/algorithm correctness and end-to-end causality on **synthetic historical fixtures (`is_synthetic_data=True`)** and do NOT assert empirical calibration accuracy on live NSE market series.

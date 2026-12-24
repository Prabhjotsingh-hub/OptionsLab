# OptionsLab Phase 11.7 — Comprehensive Walk-Forward ML Validation & Statistical Reliability

## 1. Purpose & Design Philosophy

`ml/validation/` (`Phase 11.7`) unifies **point-in-time feature pipelines** (`Phase 11.2`), **causal forward-filtered regime inference** (`Phase 11.3`), **baseline & nonlinear forecasting models** (`Phases 11.4–11.5`), and **chronological probability calibration & split-conformal uncertainty estimation** (`Phase 11.6`) into a single, leakage-audited, statistically rigorous walk-forward validation harness built on `backtesting/validation/` (`Phase 10.8`).

The validation engine is engineered around five non-negotiable guarantees:

1. **Zero Lookahead / Disjoint 5-Partition Discipline:**
   Every outer walk-forward fold splits eligible history strictly into chronologically ordered partitions bounded by label availability cutoffs:
   - `TRAIN` (`[train_start_utc, t_fit_cutoff]`, `label_available_at_utc <= t_fit_cutoff`): base model fitting, preprocessing scaling, in-fold hyperparameter selection (`select_hyperparameters_within_training_fold`), and in-fold forward-filtered HMM fitting.
   - `CALIBRATION_FIT` (strictly post `t_fit_cutoff`): probability calibrator / prediction-interval fitting on genuinely out-of-sample base predictions.
   - `CALIBRATION_SELECT` (optional binary post-fit slice): proper-scoring selection (`LOG_LOSS` / `BRIER_SCORE`) across candidate calibration methods (`IDENTITY`, `SIGMOID_PLATT`, `ISOTONIC_PAV`).
   - `FINAL_EVALUATION` (post-purge, post-embargo outer test window): out-of-fold point predictions, calibrated probabilities, prediction intervals, regime stratification, and regime-transition diagnostics.
   - `LOCKED_HOLDOUT` (`>= holdout_start_utc`): quarantined at sample eligibility audit and untouched (`holdout_touched=False`) throughout all development, tuning, calibration, and robustness sweeps.

2. **Pre-Evaluation Eligibility & Exact Benchmark Equivalence:**
   - `validate_and_filter_dataset()` audits every aligned sample BEFORE any fold or metric is touched, accounting explicitly for missing features, non-valid targets, missing label availability, duplicates, invalid regime alignments, and holdout quarantine via `DataEligibilitySummary` and SHA-256 checksums.
   - Any causal lookahead (`feature_availability > issue_timestamp_utc`) or backward-smoothed regime (`is_forward_filtered=False`) immediately raises `MLValidationCausalityError`.
   - `verify_benchmark_sample_equivalence()` enforces identical timestamps, valid/abstained forecast masks, target IDs, versions, and horizons between candidate models and benchmarks, preventing favorable slice selection. Non-`VALID` abstained points are filtered identically across models rather than silently coerced to `0.0`.

3. **Task-Complete Metrics & Single-Class Integrity:**
   - **Regression & Volatility (`compute_extended_regression_metrics`):** MAE, RMSE, bias, Campbell-Thompson out-of-sample $R^2$ vs zero / vs training mean / vs benchmark, exact QLIKE for variance/volatility targets, and Phase 11.6 prediction-interval coverage, sharpness, Winkler score, and horizon/regime/window conditional coverage breakdowns.
   - **Classification (`compute_extended_classification_metrics`, `compute_roc_auc_tie_aware`):** Accuracy, balanced accuracy, precision, recall, F1, exact Mann-Whitney U ROC AUC with deterministic average midranks for ties, plus raw vs calibrated Log-Loss, Brier Score, ECE, and deltas. On single-class folds, undefined metrics return `None` with explicit explanations in `undefined_metrics_notes` instead of fabricated zeroes.
   - **Regime & Transition Stratification (`compute_regime_and_transition_metrics`):** Evaluates metrics conditioned strictly on forward-filtered `CanonicalRegimeLabel` states and on `transition_occurred=True` vs persistent bars, suppressing subgroup claims below `min_regime_subgroup_samples`.
   - **Cross-Fold Aggregation (`aggregate_cross_fold_metrics`):** Reports pooled sample-weighted metrics separately from cross-fold mean, median, std, min/worst, max/best, OLS chronological slope per fold, and benchmark-beating fold fraction.

4. **Statistical Significance & Multiple-Hypothesis Control (`ml/validation/statistics.py`):**
   - `student_t_two_sided_pvalue()`: Pure-Python Simpson quadrature over the trigonometric Beta representation of Student-$t(\nu)$ with normal fallback for $\nu > 500$ (no `scipy` dependency).
   - `compute_diebold_mariano_test()`: Paired loss differential $d_t = L(\text{benchmark}_t) - L(\text{cand}_t)$ with Newey-West Bartlett HAC long-run variance truncation $L \ge \max(h - 1, \lfloor 4 (n/100)^{2/9} \rfloor)$, Harvey-Leybourne-Newbold (1997) finite-sample $t(n-1)$ adjustment, and Phase 10.8 stationary geometric block bootstrap confidence intervals. Returns explicit invalid statuses (`INSUFFICIENT_SAMPLES`, `INVALID_HLN_HORIZON_RATIO`, `DEGENERATE_ZERO_VARIANCE`) when assumptions fail.
   - `apply_multiple_comparison_control()`: Wraps Phase 10.8 `compute_benjamini_hochberg_fdr()` across all valid candidate hypotheses using `MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE` (Benjamini-Yekutieli) by default, preserving IEEE precision (`:.15e`) for small $p$-values.

5. **Honest Verdicts, Controlled Robustness & Deterministic JSON Provenance:**
   - **Synthetic Epistemic Guard:** Runs on `SYNTHETIC` fixture inputs always receive `ValidationVerdict.SYNTHETIC_FIXTURE_ONLY` and `EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY` — synthetic passes validate causal plumbing and statistical mechanics ONLY, NEVER empirical NSE profitability or edge.
   - **Empirical Verdicts:** Historical market-data runs distinguish `PASS`, `INCONCLUSIVE_INSUFFICIENT_DATA`, `FAIL_BENCHMARK_NOT_BEATEN`, `FAIL_CALIBRATION_OR_COVERAGE` (interval coverage error OR binary probability ECE exceeding `coverage_tolerance`), and leakage rejection (`MLValidationCausalityError`).
   - **Controlled Robustness (`run_controlled_robustness_analysis`):** Sweeps predeclared sensitivity axes (`RobustnessDimension`) with `feeds_back_into_selection=False` enforced by Pydantic validation.
   - **SHA-256 Verified JSON Persistence:** `serialize_walk_forward_report_json()` and `load_walk_forward_report_json()` round-trip frozen reports using canonical sorted JSON (no `pickle`) with digest verification (`MLValidationPersistenceError` on tampering).

---

## 2. Module Layout (`ml/validation/`)

| File | Responsibility | Key Exports |
| :--- | :--- | :--- |
| `enums.py` | Validation status, exclusion, HAC kernel, loss, robustness & verdict enums | `MLExclusionReason`, `ValidationVerdict`, `EmpiricalValidationStatus`, `LossDifferentialFunction` |
| `exceptions.py` | Domain validation error hierarchy | `MLValidationFrameworkError`, `MLValidationConfigError`, `MLValidationCausalityError`, `MLValidationDataQualityError`, `MLValidationStatisticalError`, `MLValidationPersistenceError` |
| `models.py` | Frozen Pydantic v2 evaluation specs, settings bounds & audit reports | `WalkForwardEvaluationSettings`, `DataEligibilitySummary`, `IntegratedFoldSpecification`, `ExtendedClassificationMetrics`, `ExtendedRegressionMetrics`, `DieboldMarianoComparisonResult`, `MultipleComparisonReport`, `RobustnessSweepSummary`, `ComprehensiveWalkForwardReport` |
| `eligibility.py` | Pre-eval sample auditing, exclusion accounting & sample equivalence | `validate_and_filter_dataset`, `verify_benchmark_sample_equivalence` |
| `metrics.py` | Extended regression/classification metrics, tie-aware AUC, regime & cross-fold aggregation | `compute_roc_auc_tie_aware`, `compute_extended_classification_metrics`, `compute_extended_regression_metrics`, `compute_regime_and_transition_metrics`, `aggregate_cross_fold_metrics` |
| `statistics.py` | Student-$t$ quadrature, pointwise losses, Bartlett HAC DM + HLN & BY/BH FDR | `student_t_two_sided_pvalue`, `compute_pointwise_loss_vector`, `compute_diebold_mariano_test`, `apply_multiple_comparison_control` |
| `evaluation.py` | Unified walk-forward loop, robustness sweeps & SHA-256 JSON persistence | `run_comprehensive_walk_forward_validation`, `run_controlled_robustness_analysis`, `serialize_walk_forward_report_json`, `load_walk_forward_report_json` |
| `provenance.py` | Deterministic JSON canonicalization & SHA-256 helpers | `canonical_ml_validation_json_dumps`, `compute_ml_validation_sha256` |

---

## 3. Minimal Usage Pattern

```python
from backtesting.validation.enums import MultipleTestingDependenceMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from ml.validation import (
    WalkForwardEvaluationSettings,
    run_comprehensive_walk_forward_validation,
    serialize_walk_forward_report_json,
)

settings = WalkForwardEvaluationSettings(
    evaluation_id="eval_nifty_rv5",
    benchmark_model_id="ewma_b",
    fdr_dependence_mode=MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE,
)
report = run_comprehensive_walk_forward_validation(
    dataset,
    walk_forward_config=wf_config,
    model_configs=[bench_cfg, candidate_cfg],
    settings=settings,
    in_fold_hmm_config=hmm_cfg,
)
payload_json = serialize_walk_forward_report_json(report)
```

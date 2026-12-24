# OptionsLab Phase 11.7 — Independent Source & Statistical Audit Report

**Scope Audited:** `ml/validation/` (`enums.py`, `exceptions.py`, `models.py`, `provenance.py`, `eligibility.py`, `metrics.py`, `statistics.py`, `evaluation.py`, `__init__.py`), public exports in `ml/__init__.py`, and test suites in `tests/unit/test_ml_validation_*.py` and `tests/integration/test_ml_validation_integration.py`.

**Dependency & AST Boundary:** Pure Python 3.12 stdlib + `numpy>=1.26.0` + Pydantic v2 + existing internal `backtesting/validation/` and `ml/` subsystems. Verified zero imports of `scipy`, `sklearn`, `pandas`, `matplotlib`, `requests`, `urllib`, or `pickle`, and zero wall-clock calls (`datetime.now`, `datetime.utcnow`, `datetime.today`).

---

## 1. Audit 1 Findings & Remediation Ledger

| ID | Severity | Component | Finding Description | Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **H-01** | **HIGH** | `ml/validation/evaluation.py` | Non-`VALID` abstained forecasts (`point_prediction is None`) inside calibration-fit and evaluation folds were susceptible to length mismatches (`cal_fit_samples` unfiltered vs filtered `cf_preds`) and silent `0.0` coercion (`float(o.point_prediction or 0.0)`) in fold and pooled metrics. | Added explicit aligned `cf_valid_idx` and `valid_te_idx` masks after `verify_benchmark_sample_equivalence()`; raises `MLValidationDataQualityError` when zero valid predictions remain; filters targets, intervals, regimes, calibrated probabilities, and raw outputs identically without coercing `None` to `0.0`; uses actual valid observation counts in `fold_cnts`. |
| **H-02** | **HIGH** | `ml/validation/evaluation.py` | `cal_eces` was populated for binary classification models (`p_met_cls.calibrated_calibration.expected_calibration_error`), yet historical verdict synthesis only checked regression `coverage_errs` against `coverage_tolerance` and completely ignored `cal_eces`. | Updated historical verdict check for `FAIL_CALIBRATION_OR_COVERAGE` to check BOTH regression `coverage_errs` AND binary classification `cal_eces` against `settings.coverage_tolerance`. |
| **M-01** | **MEDIUM** | `ml/validation/models.py` | `WalkForwardEvaluationSettings` lacked field and cross-field validators for `train_fit_fraction`, `calibration_fit_fraction`, `nominal_coverage`, `coverage_tolerance`, `fdr_alpha`, `min_fold_dominance_fraction`, `bootstrap_resamples`, `bootstrap_block_length`, and subgroup sample floors. | Added strict `@field_validator` (`evaluation_id`, `benchmark_model_id`) and `@model_validator` enforcing finite bounds and `train_fit_fraction + calibration_fit_fraction <= 0.95` when `use_calibration_selection=True`. Added negative regression tests verifying rejection at config construction. |
| **M-02** | **MEDIUM** | `ml/validation/statistics.py` | During `apply_multiple_comparison_control()`, formatting small one-sided $p$-values with `:.10f` truncated valid values below $5 \times 10^{-11}$ (e.g., $2.22 \times 10^{-15}$) to `Decimal("0.0000000000")`, producing adjusted $q$-values of `0.0 < p_value` and violating $q_i \ge p_i$. | Updated Decimal formatting in `apply_multiple_comparison_control()` to `:.15e`, preserving IEEE float64 precision across Benjamini-Hochberg / Benjamini-Yekutieli step-up adjustment. Verified directly via analytical BY test (`q >= p`). |
| **L-01** | **LOW** | `ml/validation/statistics.py` | Simpson quadrature step count (`400`) in `student_t_two_sided_pvalue()` could leave elevated error for peaked large-`df` / extreme-`|t|` combinations approaching `theta_0 -> pi/2`. | Doubled quadrature grid resolution to `n_steps = 800` panels, reducing integration error uniformly while preserving pure-Python stdlib determinism and $<10^{-10}$ accuracy against exact Cauchy ($t_1$), $t_2$, and high-$\nu$ normal limits. |

---

## 2. Independent Audit 2 Verification Summary

Post-remediation source inspection and execution across the entire `OptionsLab` codebase confirmed:

- **All Audit 1 findings (H-01, H-02, M-01, M-02, L-01) resolved cleanly** with zero regressions across Phases 1–11.6.
- **Targeted Phase 11.7 Unit & Integration Suite:** 15 / 15 tests passed (`tests/unit/test_ml_validation_eligibility_and_metrics.py`, `tests/unit/test_ml_validation_statistics.py`, `tests/unit/test_ml_validation_walk_forward_and_leakage.py`, `tests/integration/test_ml_validation_integration.py`).
- **Static Typing (`mypy --strict ml`):** 65 source files checked cleanly, 0 errors.
- **Lint & Formatting (`ruff check` / `ruff format --check`):** 0 errors across the full repository.
- **Honest Epistemic Disclosure:** All Phase 11.7 integration runs executed strictly against deterministic synthetic fixtures (`EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY`, `ValidationVerdict.SYNTHETIC_FIXTURE_ONLY`). Causality, purging, embargoing, regime filtering, calibration ordering, Diebold-Mariano HAC, FDR adjustments, and SHA-256 serialization are proven; empirical profitability on live NSE datasets remains unverified until real Bhavcopy/historical runs are executed separately.

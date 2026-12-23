# OptionsLab Phase 11.6 Independent Audit Report

- **Scope Audited:** `ml/calibration/{enums,exceptions,provenance,models,classification,metrics,uncertainty,partitions,pipeline,__init__}.py`, `ml/__init__.py`, `tests/unit/test_ml_{calibration_models_and_metrics,classification_calibration,regression_uncertainty_and_partitions}.py`, `tests/integration/test_ml_calibration_and_uncertainty_integration.py`
- **Starting Baseline:** `9c4ae3aff93e6559b7ef012080a789679de69a33`
- **Audit Standards:** Statistical correctness, Murphy/Winkler/pinball mathematical exactness, chronological partition disjointness & label availability, purging/embargo integrity, locked-holdout quarantine, forward-filtered regime causality, schema/provenance invariants, pure-JSON safety (no pickle), dependency & AST purity.

---

## 1. Independent Audit 1 — Findings & Remediations

| ID | Severity | Location | Finding & Reproduction Scenario | Impact | Remediation Implemented | Regression Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A116-H1** | **High** | `ml/calibration/classification.py` (`fit_classification_calibrator`), `ml/calibration/uncertainty.py` (`fit_interval_calibrator`) | Checked target & `base_artifact_id` matching, but did not verify `len(raw_probabilities) == partition_metadata.sample_count` (or `raw_predictions` length). Passing mismatched metadata left contradictory counts on frozen artifacts. | Broken provenance & audit-trail count mismatch on serialized calibrator artifacts. | Added strict `partition_metadata.sample_count != len(...)` equality checks raising `CalibrationValidationError`. | `test_insufficient_single_class_rare_class_and_degenerate_handling` |
| **A116-M1** | **Medium** | `ml/calibration/pipeline.py` (`predict_calibrated_forecast_step`, `run_calibrated_walk_forward_evaluation`) | (1) When `regime_*_calibrator` had `fallback_to_unconditional_allowed=False` and regime was absent, returned fallback status without verifying `base_artifact_id == raw_output.artifact_id`. (2) Walk-forward inside-fold `cs_ser` skipped `hmm_cs_regs`, and sub-splits did not check `observation_timestamp_utc > prev_cutoff`. | Silent artifact mismatch escape & inconsistent inner calibration selection under regime-conditioned models. | Added upfront `base_artifact_id` verification for both regime calibrators, passed `hmm_cs_regs` cleanly to `cs_ser`, enforced `observation_timestamp_utc > cutoff` on `Cal_fit`/`Cal_select`, and wired `samp.regime_result` fallback in `unc_eval`. | `test_integration_phase114_115_backward_compatibility_and_regime_calibration` |
| **A116-M2** | **Medium** | `ml/calibration/pipeline.py` (`run_calibrated_walk_forward_evaluation`) | Intermediate EWMA burn-in vectors (`ewma_burn_cf`, `ewma_burn_cs`) were omitted when predicting `cf_fvs` and `cs_fvs`, whereas outer test `te_fvs` received burn-in carryover. | Subtle volatility-baseline variance trajectory inconsistency across calibration vs evaluation slices. | Computed explicit `ewma_burn_cf` and `ewma_burn_cs` slices strictly bounded `< slice_start` and passed them to `predict_forecast_series`. | Verified cleanly in `run_calibrated_walk_forward_evaluation` integration tests |
| **A116-L1** | **Low** | `ml/calibration/metrics.py` (`evaluate_uncertainty_intervals`) | Used `# type: ignore[assignment]` for `None`-initialized insufficient marginal metrics under strict typing. | Suppressed static type checking unnecessarily. | Declared `float | None = None` explicitly and removed `# type: ignore[assignment]`. | Verified cleanly via `mypy --strict ml` |

*(Also caught & resolved prior to Audit 1: wrapped `ml.features` scalar float exceptions (`FeatureCalculationError` / `MLValidationError`) uniformly into `CalibrationValidationError` / `CalibrationEvaluationError`, raised default `min_improvement_threshold` to `1e-3` in `select_classification_calibrator` to resist finite-sample variance swaps, and checked `regime_results` causality up front in `predict_calibrated_forecast_series`.)*

---

## 2. Independent Audit 2 — Post-Remediation Re-Audit

1. **Mathematical & Statistical Oracles:** Murphy decomposition (`BS == REL - RES + UNC`), Cox/Steyerberg recalibration slope/intercept recovery (`atol` verified), Platt L2 IRLS smoothing, permutation-invariant tie-grouped Isotonic PAV monotonicity, exact finite-sample split conformal rank `ceil((n+1)*(1-alpha))`, Winkler-to-pinball identity oracle ($S_\alpha = \frac{2}{\alpha}(\rho_{\alpha/2} + \rho_{1-\alpha/2})$), and subgroup suppression on undersized regimes/windows all verified passing.
2. **Causality, Holdout & Leakage Enforcement:** Verified `TRAIN` and `LOCKED_HOLDOUT` partition roles rejected, future-unavailable calibration labels (`label_available_at_utc > cutoff`) rejected, backward-smoothed regimes (`is_forward_filtered=False`) rejected, Phase 10.8 purging/embargo enforced across 4-way splits (`holdout_touched=False`), and SHA-256 JSON round-trip integrity verified without `pickle`.
3. **Scope, Prior Phases & AST Boundary:** Zero edits to Phases 1–10 or Phase 11.2–11.5 behavior; pure `numpy>=1.26.0` AST verified across `ml/calibration/*.py` with zero `# type: ignore` suppressions remaining.
4. **Remaining Findings:** Zero Critical, High, Medium, or unresolved Low findings remain.

**Audit Verdict:** **PASS — Phase 11.6 Approved for Final Verification, Commit & Push.**

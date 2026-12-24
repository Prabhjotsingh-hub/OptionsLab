# OptionsLab Phase 11.8 — Reproducibility Contract & Verification (`ml/registry/`)

## 1. Reproducibility Philosophy

OptionsLab enforces **explicit, tiered reproducibility** rather than overclaiming cross-platform bitwise identity across hardware/BLAS implementations. `ReproducibilityMetadata.bitwise_reproducibility_claimed` is permanently fixed to `False` and explicitly rejects `True`.

---

## 2. Five Reproducibility Verification Levels (`ReproducibilityCheckLevel`)

| Level | Verified Invariants | What Passing Guarantees |
| :--- | :--- | :--- |
| `CONFIGURATION_EQUIVALENCE` | Exact SHA-256 equality of `ForecastModelConfig` and extracted hyperparameters | Identical estimator family, target spec, features & regularization settings |
| `PROVENANCE_EQUIVALENCE` | Configuration equivalence + matching `training_data_provenance_sha256`, `feature_versions`, `target_version` & `random_seed` | Identical aligned data snapshot, feature versions & PRNG seed |
| `DETERMINISTIC_TRAINING_REPEATABILITY` | Refits `fit_forecast_model()` strictly up to recorded `training_cutoff_utc` using deterministic PCG64 seeding & compares weights/predictions | Repeating training yields matching predictions within tolerance |
| `NUMERICAL_ARTIFACT_COMPARISON` | Verifies structural parity and maximum absolute parameter discrepancy across linear coefficients, scalar state, regime weights, CART `TreeEnsemblePayload` nodes/splits/values & `KernelRidgePayload` dual weights | Parameter arrays match within explicit tolerance |
| `PREDICTION_EQUIVALENCE` | Evaluates reference and candidate/refitted models on causal feature vectors via `predict_forecast_series()` and enforces `max_prediction_abs_diff <= prediction_tolerance` | Identical out-of-sample forecasts within tolerance without claiming IEEE cross-CPU bit parity |

---

## 3. Captured Runtime & Code Provenance

`capture_reproducibility_environment_dict()` records:
- Python `MAJOR.MINOR.MICRO` runtime version.
- OS system & machine architecture (`platform.system()`, `platform.machine()`).
- Installed versions of core libraries (`numpy`, `pydantic`, `pydantic-settings`).
- Optional Git commit SHA (`code_commit_sha`).
- Deterministic canonical `fingerprint_sha256`.

Historical observation/market timestamps are NEVER substituted with wall-clock execution timestamps. Operational recording timestamps are stored in explicitly separated `*_operational_utc` fields.

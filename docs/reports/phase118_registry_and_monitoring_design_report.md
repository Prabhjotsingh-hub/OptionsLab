# OptionsLab Phase 11.8 — Model Registry, Reproducibility & Monitoring Design Report

**Baseline Commit:** `f53fffe5f6b52f0a00ea614ce809798f0e4a25b7` (`feat(ml): implement comprehensive walk-forward validation`)

## 1. Architectural Overview

Phase 11.8 extends OptionsLab's causal ML framework (`ml/features/`, `ml/regimes/`, `ml/targets/`, `ml/forecasting/`, `ml/calibration/`, `ml/validation/`) with two strictly bounded governance & diagnostics packages:

1. **`ml/registry/`**: Local deterministic Model Identity Registry, Immutable Model Versions, Training-Run Ledger, Typed Artifact Manifests with SHA-256 verification, Pluggable Storage Provider (`RegistryStorageProvider` + `LocalFileRegistryStorage`), DAG Lineage Queries, Validated Lifecycle Transitions, and Reproducibility Verification.
2. **`ml/monitoring/`**: Offline Deterministic Monitoring Baselines, Data-Quality Audits, PSI & Quantile Feature-Drift Diagnostics, Prediction-Distribution Drift, Label-Availability-Gated Performance, Calibration & Uncertainty Monitoring, Threshold-Governed Alerts, and SHA-256 Verified JSON Reports.

Zero external services (`MLflow`, databases, schedulers, network calls, `pickle`) are introduced. Both packages reuse Python 3.12 stdlib, NumPy (`>=1.26.0`), and Pydantic v2 strictly.

## 2. Trust, Storage & Serialization Boundaries

- **Atomic Writes:** Temp file created inside target directory -> `flush()` + `os.fsync()` -> `os.replace()` -> orphan temp cleanup on failure. No partial files pollute the registry index or blob store.
- **Path Traversal Prevention:** Entity identifiers (`model_id`, `version_id`, `run_id`, `artifact_id`, `baseline_id`) are strictly constrained to validated identifier characters without `/`, `\`, `..`, or null bytes. `LocalFileRegistryStorage` resolves every path and verifies strict containment inside `root_dir.resolve()`.
- **Canonical JSON & SHA-256 Integrity:** Every artifact serialized via sorted-key canonical JSON rejects non-finite floats (`NaN`, `±Inf`) and stores exact byte length + SHA-256 digest in `ArtifactManifest`. Loads verify byte length and digest BEFORE `model_validate_json()`.
- **Append-Safe Version & History Governance:** Training runs, artifact blobs, and baseline snapshots disallow silent overwrite. Lifecycle state updates preserve full append-only transition records while immutable model/training provenance stays verified against the original version hash.

## 3. Lifecycle Semantics & Epistemic Boundaries

- **Lifecycle States:** `REGISTERED -> TRAINED -> VALIDATION_PENDING -> VALIDATED -> CANDIDATE -> PROMOTED -> SUSPENDED -> RETIRED`, plus terminal `REJECTED`.
- **Promotion Controls:** Advancing to `PROMOTED` requires a verified, matching `ComprehensiveWalkForwardReport` (`leakage_clean=True`, `holdout_touched=False`, matching `model_id`/`target_spec`/`feature_ids`, `verdict=PASS`, and `is_synthetic_data=False`). Synthetic-fixture evidence cannot be promoted or represented as empirical market proof.
- **`PROMOTED` Meaning:** Indicates offline research/staging registry promotion ONLY (`is_live_trading_authorized=False`). Never authorizes live execution.
- **Monitoring Decoupling:** Monitoring alerts emit severity (`NORMAL`, `WARNING`, `CRITICAL`, `INSUFFICIENT_DATA`, `UNAVAILABLE`) with evidence metadata; alerts never automatically mutate lifecycle states or trigger automated retraining.

## 4. Reproducibility & Monitoring Statistical Contract

- **Reproducibility Tiers:** Separates configuration equivalence, provenance equivalence, deterministic training repeatability, numerical artifact tolerance, and prediction equivalence. Never claims cross-platform bitwise equality where IEEE floating-point order differs.
- **Feature & Prediction Drift:** Computes Population Stability Index (PSI) with epsilon smoothing over zero-count bins using fixed reference quantile edges, plus standardized mean differences, variance ratios, missingness deltas, and quantile shifts. Feature drift never equates to model failure without label-gated performance evidence.
- **Label-Availability Gate:** Performance, calibration (`ECE`/`MCE`, LogLoss, Brier, slope/intercept), and uncertainty (`coverage`, `coverage_error`, interval width, Winkler score) evaluations filter strictly to `target_observation.label_available_at_utc <= evaluate_as_of_utc` and reject incomparable feature/target versions or horizons.

# OptionsLab Phase 11.8 — Independent Source, Governance & Monitoring Audit Report

**Baseline Commit:** `f53fffe5f6b52f0a00ea614ce809798f0e4a25b7`  
**Packages Audited:** `ml/registry/` (`enums.py`, `exceptions.py`, `provenance.py`, `models.py`, `storage.py`, `service.py`, `__init__.py`), `ml/monitoring/` (`enums.py`, `exceptions.py`, `provenance.py`, `models.py`, `drift.py`, `metrics.py`, `pipeline.py`, `__init__.py`), exports in `ml/__init__.py`, and all Phase 11.8 unit, security & integration test suites.

---

## 1. Independent Audit 1 Findings & Remediations

| ID | Severity | Location | Finding Description & Reproduction | Remediation Implemented |
| :--- | :--- | :--- | :--- | :--- |
| **B-01** *(pre-Audit 1 test catch)* | **HIGH** | `ml/registry/provenance.py`, `ml/monitoring/provenance.py` | `_canonicalize_for_hash` and `_hash_norm` routed nested Pydantic `BaseModel` values into `_canonicalize_for_json()` / `_canon()`, hashing nested floats as raw floats before serialization rather than `repr(float)` after `model_dump(mode="python")`, causing deterministic SHA-256 verification failures on `TrainingRunRecord`, `MonitoringBaseline`, and `MonitoringReport` reload. | Added explicit `isinstance(value, BaseModel)` recursive normalization (`_canonicalize_for_hash(value.model_dump(mode="python"))` / `_hash_norm(...)`) so pre-construction and post-load hashes match identically. |
| **H-01** | **HIGH** | `ml/registry/service.py` (`register_model_version`) | Registered versions only verified `model_id`, `target_id`, and `feature_ids`, omitting verification of `artifact_checksum_sha256` against `TrainingRunRecord.output_artifact_hashes`, `training_cutoff_utc`, `random_seed`, and `target_version`, allowing misattributed artifacts under a valid run. | Added strict verification in `register_model_version()` checking cutoff, seed, target version, and `output_artifact_hashes` digest agreement (`MLRegistryLineageError`), plus synthetic consistency on `DataOrigin.SYNTHETIC` (`ml/registry/models.py`). |
| **H-02** | **HIGH** | `ml/registry/service.py` (`verify_version_reproducibility`) | Numeric artifact comparison checked only linear `intercept`, `coefficients`, and `scalar_state`, computing `0.0` discrepancy between structurally different Phase 11.5 `TreeEnsemblePayload` and `KernelRidgePayload` models when feature vectors were omitted. | Added `_compute_artifact_numeric_diff()` comparing payload presence parity, regime weights/intercepts, CART tree nodes (`feature_index`, `threshold`, `value`), and Kernel Ridge dual weights/gamma, returning structural match status cleanly. |
| **M-01** | **MEDIUM** | `ml/registry/service.py` (`associate_validation_report`) | `associate_validation_report()` did not forbid replacing validation reports on `PROMOTED`, `RETIRED`, or `REJECTED` versions or verify `report.target_spec.version == ver.target_version`. | Blocked modifying validation reports once in `PROMOTED`/`RETIRED`/`REJECTED` (`MLRegistryGovernanceError`) and enforced exact `target_version` match. |
| **M-02** | **MEDIUM** | `ml/monitoring/pipeline.py` (`run_offline_monitoring`) | `FEATURE_DRIFT` and `PREDICTION_DRIFT` alerts hardcoded `feature_psi:<fid>` / `prediction_mean_shift_z` even when triggered by `standardized_mean_shift`, `missingness_delta`, or `abstention_rate`, permitting alerts where `observed_value < threshold`. | Dispatched alert metric name, `observed_value`, and matching threshold strictly from the rule that fired so every emitted alert satisfies `observed_value >= threshold`. |
| **L-01** | **LOW** | `ml/monitoring/pipeline.py` (`_check_batch_compatibility`) | Did not cross-check nested `obs.forecast_output` or `obs.target_observation` metadata (`model_id`, `target_id`, `target_version`, `horizon_bars`) against the observation wrapper and baseline. | Added internal consistency verification across `forecast_output` and `target_observation` in `_check_batch_compatibility()`. |

---

## 2. Independent Audit 2 Verification

Post-remediation inspection and test execution confirmed:
- **Zero remaining Critical, High, Medium, or Low findings.**
- All Audit 1 regression tests pass (`tests/unit/test_ml_registry_storage_and_security.py`, `tests/unit/test_ml_registry_lineage_governance_and_repro.py`, `tests/unit/test_ml_monitoring_drift_and_metrics.py`, `tests/integration/test_ml_registry_and_monitoring_integration.py` — 18 / 18 tests passing).
- AST purity confirmed across both `ml/registry/` and `ml/monitoring/` (no `pickle`, `scipy`, `sklearn`, `pandas`, HTTP clients, or `datetime.now()` / `utcnow()`).
- Epistemic boundaries remain intact: `is_live_trading_authorized=False`, `is_offline_batch_only=True`, `automatically_mutates_lifecycle=False`, and `PROMOTED` strictly blocks `SYNTHETIC_FIXTURE_ONLY` runs.

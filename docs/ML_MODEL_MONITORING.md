# OptionsLab Phase 11.8 — Offline Deterministic Model Monitoring (`ml/monitoring/`)

## 1. Scope & Limitations

`ml/monitoring/` provides an **offline, deterministic batch monitoring API** (`run_offline_monitoring()`).
- It is **NOT** an always-running daemon, scheduler, or connected real-time production alerting system.
- Monitoring evaluates external caller-supplied batches against immutable `MonitoringBaseline` snapshots and emits `MonitoringReport` + `MonitoringAlert` artifacts.
- **Strict Governance Decoupling:** Alerts are purely evidentiary (`automatically_mutates_lifecycle=False`). Monitoring NEVER automatically promotes, demotes, suspends, retires, or retrains a model.

---

## 2. Six Separated Monitoring Dimensions

| Category | Metrics & Statistical Rules | Honest Safeguards |
| :--- | :--- | :--- |
| **Data Quality** (`DATA_QUALITY`) | Missing features, invalid statuses, `NaN`/`Inf`, missing timestamps, duplicates, lookahead availability, target delays, invalid predictions, model-version mismatches | Explicit `MonitoringDataQualityIssue` counts; raises `MLMonitoringCausalityError` on causal feature violations |
| **Feature Drift** (`FEATURE_DRIFT`) | Fixed reference quantile/uniform bin PSI ($\sum (q_k - p_k) \ln(q_k / p_k)$ with epsilon smoothing over zero-count bins), z-shift, variance ratio, q10/q50/q90 deltas, missingness delta | Never drops finite outliers silently; returns `INSUFFICIENT_DATA` below `min_drift_samples`; never equates feature drift to model failure |
| **Prediction Drift** (`PREDICTION_DRIFT`) | Unlabeled output mean, std, q10/q50/q90, z-shift, binary positive rate, abstention rate, interval width & ensemble disagreement stats | Separated explicitly from labeled target accuracy drift |
| **Performance** (`PERFORMANCE_DEGRADATION`) | Regression MAE, RMSE, bias; Binary LogLoss, Brier; relative degradation vs baseline; regime & horizon breakdowns | **Label Availability Gate:** strictly excludes observations where `label_available_at_utc > evaluation_as_of_utc` |
| **Calibration** (`CALIBRATION_DEGRADATION`) | Classification Brier, LogLoss, ECE, MCE, logistic calibration slope & intercept, mean bin gap delta | Suppressed with `INSUFFICIENT_DATA` if samples `< min_calibration_samples` or single-class slice |
| **Uncertainty** (`UNCERTAINTY_DEGRADATION`) | Empirical coverage, coverage error vs nominal, mean interval width, Winkler interval score, unavailable interval rate, regime/horizon coverage | Distinguishes interval-width drift from coverage deterioration |

---

## 3. Baseline Comparability & Alert Governance

- **Immutable Versioned Baselines (`create_monitoring_baseline`):** Captures reference sample counts, fixed PSI edges, feature versions, target specification, horizon, threshold configuration, and SHA-256 checksum. Supports explicit replacement via `replaces_baseline_id` without mutating historical baselines.
- **Strict Comparability Guards:** Rejects comparisons across different `model_id`, `model_version_id`, `feature_versions`, `target_id`, `target_version`, or `horizon_bars` (`MLMonitoringCompatibilityError`).
- **Threshold Governance (`MonitoringThresholdConfig`):** Enforces `0 < warning < critical` across PSI, z-shifts, missingness, abstention, relative performance degradation, ECE, and coverage error. Every emitted `MonitoringAlert` reports the exact triggering metric such that `observed_value >= threshold`.
- **SHA-256 JSON Persistence:** `serialize_monitoring_baseline_json()`, `load_monitoring_baseline_json()`, `serialize_monitoring_report_json()`, and `load_monitoring_report_json()` verify integrity before returning deserialized models (`MLMonitoringPersistenceError` on tampering).

---

## 4. Known Limitations

- PSI depends on binning granularity and reference stationarity; extreme non-stationarity across volatility regimes can shift quantile occupancy without degrading calibration if uncertainty adapts.
- Synthetic fixture validation (`is_synthetic_data=True`) validates software plumbing only and MUST NOT be interpreted as empirical NSE monitoring evidence.

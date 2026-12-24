# OptionsLab Phase 11.8 — Model Registry & Artifact Governance (`ml/registry/`)

## 1. Purpose & Security Boundaries

`ml/registry/` provides local, deterministic, tamper-evident lifecycle management for Phase 11 ML models, training runs, fitted artifacts, regime/calibration bundles, walk-forward validation reports, and monitoring baselines.

**Key Boundaries:**
- **Zero External Services:** No MLflow, external databases, message queues, network calls, or `pickle` serialization.
- **Path Safety & Atomic Persistence:** Every identifier is validated via `validate_registry_identifier()` forbidding `/`, `\`, `..`, trailing `.`, and `\x00`. `LocalFileRegistryStorage` confines all writes strictly inside `root_dir`, blocks symlinks, writes canonical sorted UTF-8 JSON to sibling temporary files (`flush()` + `os.fsync()` + `Path.replace()`), and cleans up temporary files on error.
- **SHA-256 Integrity Verification:** `ArtifactManifest` records exact `byte_length`, `content_sha256`, `artifact_schema_version`, and `ArtifactSerializationFormat.CANONICAL_JSON_UTF8`. `load_verified_artifact()` verifies byte length and SHA-256 BEFORE Pydantic `model_validate()`.
- **Database Extensibility:** Any future relational/object backend implements `RegistryStorageProvider` without altering domain contracts in `ml/registry/models.py` or governance logic in `ml/registry/service.py`.

---

## 2. Core Entities & Lineage

| Entity | Role | Immutability & Identity |
| :--- | :--- | :--- |
| `RegisteredModelIdentity` | Stable logical identity (`model_id`, `model_family`, `target_spec`, `horizon_bars`, `feature_ids`) | Idempotent re-registration allowed only when `identity_checksum_sha256` matches; rejects definition collisions |
| `TrainingRunRecord` | Provenance record (`run_id`, hyperparameters, sample & excluded counts, training/label cutoffs, seed, outcome, `output_artifact_hashes`) | Append-only; conflicts rejected |
| `ArtifactManifest` | Content-addressed reference to canonical JSON payloads (`FORECAST_MODEL`, `REGIME_MODEL`, `CLASSIFICATION_CALIBRATOR`, `REGIME_CLASSIFICATION_CALIBRATOR`, `INTERVAL_CALIBRATOR`, `REGIME_INTERVAL_CALIBRATOR`, `FEATURE_PREPROCESSING`, `VALIDATION_REPORT`, `MONITORING_BASELINE`, `MONITORING_REPORT`) | Tampering detected immediately on verify/load |
| `ModelVersionRecord` | Frozen snapshot linking model identity, `TrainingRunRecord`, artifacts, `ReproducibilityMetadata`, governance state & append-only `transition_history` | Core training/artifact/provenance protected by `immutable_core_checksum_sha256` |
| `ModelLineageGraph` | DAG verifying provenance edges (`TRAINED_BY`, `DERIVED_FROM_PARENT`, `USES_TRAINING_DATASET`, `USES_FEATURE_SPEC`, `USES_TARGET_SPEC`, `TUNED_BY_SELECTION`, `CALIBRATED_BY`, `UNCERTAINTY_BY`, `VALIDATED_BY_REPORT`, `MONITORED_AGAINST_BASELINE`) | Cycles & self-loops rejected; persisted with SHA-256 integrity (`MLRegistryLineageError` / `MLRegistryIntegrityError`) |

---

## 3. Lifecycle States & Promotion Safeguards

```text
REGISTERED -> TRAINED -> VALIDATION_PENDING -> VALIDATED -> CANDIDATE -> PROMOTED <-> SUSPENDED -> RETIRED
                                                   |             |           |
                                                   |             |           +-> RETIRED
                                                   +-------------+-> REJECTED (terminal)
```

- **Strict State Machine:** Enforced by `PERMITTED_LIFECYCLE_TRANSITIONS` in `ml/registry/models.py`. Direct shortcuts (e.g., `TRAINED -> PROMOTED`) raise `MLRegistryGovernanceError`.
- **Mandatory Validation Linkage:** Entering `VALIDATED`, `CANDIDATE`, or `PROMOTED` requires a linked, leakage-clean, holdout-untouched Phase 11.7 `ComprehensiveWalkForwardReport` matching the registered `model_id`, `target_spec`, and containing all model `feature_ids` (`validation_report_id` becomes immutable once associated or post-promotion).
- **Synthetic Evidence Block:** Synthetic-fixture runs (`is_synthetic_data=True` or `EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY`) are strictly blocked from entering `PROMOTED`. Only `HISTORICAL_MARKET_DATA_EVALUATED` runs with `ValidationVerdict.PASS` may promote.
- **Exact Meaning of `PROMOTED`:** Indicates internal staging/research registry promotion **only**. `ModelVersionRecord.is_live_trading_authorized` is permanently locked to `False` and NEVER authorizes automated execution or live trading.
- **Traceable Rollback:** `ModelRegistry.rollback_to_version()` suspends any active `PROMOTED` sibling version and reinstates an earlier eligible `VALIDATED`, `CANDIDATE`, or `SUSPENDED` version while recording full audit entries.

---

## 4. Synthetic Example

```python
from ml.registry import ModelLifecycleState, TrainingRunOutcome, open_local_model_registry

# Synthetic example only (demonstrates governance mechanics, NOT empirical edge)
reg = open_local_model_registry("./tmp_registry")
identity = reg.register_model(
    model_id="ridge_demo",
    model_config=model_cfg,
    prediction_task="realized_volatility_regression",
    description="Synthetic example only",
    creation_provenance="docs_example",
)
```

"""High-level ModelRegistry service: registration, artifacts, lineage & governance."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from market_data.historical.enums import DataOrigin
from ml.calibration.enums import RegressionUncertaintyMethod
from ml.calibration.models import (
    FittedClassificationCalibrator,
    FittedIntervalCalibrator,
    RegimeCalibratedClassifierArtifact,
    RegimeIntervalCalibratorArtifact,
)
from ml.features.models import FeatureVector
from ml.forecasting.advanced_models import KernelRidgePayload
from ml.forecasting.models import (
    AlignedTrainingSample,
    FittedForecastArtifact,
    ForecastModelConfig,
)
from ml.forecasting.pipeline import fit_forecast_model, predict_forecast_series
from ml.regimes.models import FittedGMMArtifact, FittedHMMArtifact, FittedPreprocessingArtifact
from ml.registry.enums import (
    ArtifactKind,
    ArtifactSerializationFormat,
    IntegrityVerificationStatus,
    LineageEdgeKind,
    ModelLifecycleState,
    ReproducibilityCheckLevel,
    TrainingRunOutcome,
)
from ml.registry.exceptions import (
    MLRegistryConflictError,
    MLRegistryGovernanceError,
    MLRegistryIntegrityError,
    MLRegistryLineageError,
    MLRegistryNotFoundError,
    MLRegistryValidationError,
)
from ml.registry.models import (
    PERMITTED_LIFECYCLE_TRANSITIONS,
    ArtifactManifest,
    EnvironmentFingerprint,
    LifecycleTransitionRecord,
    LineageEdge,
    ModelLineageGraph,
    ModelVersionRecord,
    RegisteredModelIdentity,
    ReproducibilityMetadata,
    ReproducibilityVerificationReport,
    TrainingRunRecord,
    validate_registry_identifier,
)
from ml.registry.provenance import (
    REGISTRY_SCHEMA_VERSION,
    canonical_registry_json_dumps,
    capture_reproducibility_environment_dict,
    compute_bytes_sha256,
    compute_registry_sha256,
)
from ml.registry.storage import (
    LocalFileRegistryStorage,
    RegistryStorageProvider,
    compute_model_identity_checksum,
    compute_training_run_checksum,
    compute_version_full_checksum,
    compute_version_immutable_core_checksum,
)
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from ml.validation.models import ComprehensiveWalkForwardReport

__all__ = [
    "ModelRegistry",
    "open_local_model_registry",
]

ModelT = TypeVar("ModelT", bound=BaseModel)


def open_local_model_registry(root_dir: str | Path) -> ModelRegistry:
    """Construct a governed ModelRegistry backed by LocalFileRegistryStorage."""
    return ModelRegistry(LocalFileRegistryStorage(root_dir))


def _extract_hyperparameters(config: ForecastModelConfig) -> dict[str, Any]:
    return {
        "ar_vol_feature_id": config.ar_vol_feature_id,
        "early_stopping_patience": config.early_stopping_patience,
        "early_stopping_validation_fraction": config.early_stopping_validation_fraction,
        "ewma_decay_lambda": config.ewma_decay_lambda,
        "ewma_return_feature_id": config.ewma_return_feature_id,
        "fallback_on_uncertain_regime": config.fallback_on_uncertain_regime,
        "kernel_alpha": config.kernel_alpha,
        "kernel_gamma": config.kernel_gamma,
        "l2_leaf_reg": config.l2_leaf_reg,
        "learning_rate": config.learning_rate,
        "logistic_l2_penalty": config.logistic_l2_penalty,
        "logistic_max_iter": config.logistic_max_iter,
        "logistic_tol": config.logistic_tol,
        "max_depth": config.max_depth,
        "max_features_ratio": config.max_features_ratio,
        "min_regime_effective_weight": config.min_regime_effective_weight,
        "min_samples_leaf": config.min_samples_leaf,
        "min_samples_split": config.min_samples_split,
        "min_training_samples": config.min_training_samples,
        "n_estimators": config.n_estimators,
        "persistence_feature_id": config.persistence_feature_id,
        "random_seed": config.random_seed,
        "regime_conditioning_mode": config.regime_conditioning_mode.value,
        "ridge_alpha": config.ridge_alpha,
        "subsample_ratio": config.subsample_ratio,
        "use_feature_scaling": config.use_feature_scaling,
    }


def _artifact_schema_version(artifact: BaseModel) -> str:
    sv = getattr(artifact, "schema_version", None)
    if isinstance(sv, str) and sv:
        return sv
    return REGISTRY_SCHEMA_VERSION


def _append_kernel_diffs(
    diffs: list[float],
    kp1: KernelRidgePayload,
    kp2: KernelRidgePayload,
) -> bool:
    if len(kp1.dual_weights) != len(kp2.dual_weights) or len(kp1.support_vectors_z) != len(
        kp2.support_vectors_z
    ):
        return False
    diffs.append(abs(float(kp2.target_mean) - float(kp1.target_mean)))
    diffs.append(abs(float(kp2.kernel_gamma) - float(kp1.kernel_gamma)))
    diffs.extend(
        abs(float(w2) - float(w1))
        for w1, w2 in zip(kp1.dual_weights, kp2.dual_weights, strict=True)
    )
    for sv1, sv2 in zip(kp1.support_vectors_z, kp2.support_vectors_z, strict=True):
        if len(sv1) != len(sv2):
            return False
        diffs.extend(abs(float(x2) - float(x1)) for x1, x2 in zip(sv1, sv2, strict=True))
    return True


def _compute_artifact_numeric_diff(
    ref_art: FittedForecastArtifact,
    cand_art: FittedForecastArtifact,
) -> tuple[float, bool]:
    """Compare all numeric parameter payloads across linear, tree & kernel artifacts."""
    diffs: list[float] = [abs(float(cand_art.intercept) - float(ref_art.intercept))]
    for k in sorted(set(ref_art.coefficients) | set(cand_art.coefficients)):
        diffs.append(
            abs(float(cand_art.coefficients.get(k, 0.0)) - float(ref_art.coefficients.get(k, 0.0)))
        )
    if (ref_art.scalar_state is None) != (cand_art.scalar_state is None):
        return (1e12, False)
    if ref_art.scalar_state is not None and cand_art.scalar_state is not None:
        diffs.append(abs(float(cand_art.scalar_state) - float(ref_art.scalar_state)))

    if set(ref_art.regime_intercepts) != set(cand_art.regime_intercepts):
        return (1e12, False)
    for rk in ref_art.regime_intercepts:
        diffs.append(
            abs(float(cand_art.regime_intercepts[rk]) - float(ref_art.regime_intercepts[rk]))
        )
    if set(ref_art.regime_coefficients) != set(cand_art.regime_coefficients):
        return (1e12, False)
    for rk in ref_art.regime_coefficients:
        rc1 = ref_art.regime_coefficients[rk]
        rc2 = cand_art.regime_coefficients[rk]
        if set(rc1) != set(rc2):
            return (1e12, False)
        for fk in rc1:
            diffs.append(abs(float(rc2[fk]) - float(rc1[fk])))

    if (ref_art.tree_payload is None) != (cand_art.tree_payload is None):
        return (1e12, False)
    if ref_art.tree_payload is not None and cand_art.tree_payload is not None:
        tp1, tp2 = ref_art.tree_payload, cand_art.tree_payload
        diffs.append(abs(float(tp2.initial_prediction) - float(tp1.initial_prediction)))
        diffs.append(abs(float(tp2.learning_rate) - float(tp1.learning_rate)))
        if len(tp1.trees) != len(tp2.trees):
            return (1e12, False)
        for t1, t2 in zip(tp1.trees, tp2.trees, strict=True):
            if len(t1.nodes) != len(t2.nodes):
                return (1e12, False)
            for n1, n2 in zip(t1.nodes, t2.nodes, strict=True):
                if n1.feature_index != n2.feature_index or (n1.threshold is None) != (
                    n2.threshold is None
                ):
                    return (1e12, False)
                diffs.append(abs(float(n2.value) - float(n1.value)))
                if n1.threshold is not None and n2.threshold is not None:
                    diffs.append(abs(float(n2.threshold) - float(n1.threshold)))

    if (ref_art.preprocessing is None) != (cand_art.preprocessing is None):
        return (1e12, False)
    if ref_art.preprocessing is not None and cand_art.preprocessing is not None:
        p1, p2 = ref_art.preprocessing, cand_art.preprocessing
        if p1.feature_ids != p2.feature_ids or len(p1.centers) != len(p2.centers):
            return (1e12, False)
        diffs.extend(abs(float(b) - float(a)) for a, b in zip(p1.centers, p2.centers, strict=True))
        diffs.extend(abs(float(b) - float(a)) for a, b in zip(p1.scales, p2.scales, strict=True))

    if (ref_art.kernel_payload is None) != (cand_art.kernel_payload is None):
        return (1e12, False)
    if (
        ref_art.kernel_payload is not None
        and cand_art.kernel_payload is not None
        and not _append_kernel_diffs(diffs, ref_art.kernel_payload, cand_art.kernel_payload)
    ):
        return (1e12, False)

    if set(ref_art.regime_tree_payloads) != set(cand_art.regime_tree_payloads):
        return (1e12, False)
    for rk in ref_art.regime_tree_payloads:
        tp1, tp2 = ref_art.regime_tree_payloads[rk], cand_art.regime_tree_payloads[rk]
        diffs.append(abs(float(tp2.initial_prediction) - float(tp1.initial_prediction)))
        diffs.append(abs(float(tp2.learning_rate) - float(tp1.learning_rate)))
        if len(tp1.trees) != len(tp2.trees):
            return (1e12, False)
        for t1, t2 in zip(tp1.trees, tp2.trees, strict=True):
            if len(t1.nodes) != len(t2.nodes):
                return (1e12, False)
            for n1, n2 in zip(t1.nodes, t2.nodes, strict=True):
                if n1.feature_index != n2.feature_index or (n1.threshold is None) != (
                    n2.threshold is None
                ):
                    return (1e12, False)
                diffs.append(abs(float(n2.value) - float(n1.value)))
                if n1.threshold is not None and n2.threshold is not None:
                    diffs.append(abs(float(n2.threshold) - float(n1.threshold)))

    if set(ref_art.regime_kernel_payloads) != set(cand_art.regime_kernel_payloads):
        return (1e12, False)
    for rk in ref_art.regime_kernel_payloads:
        if not _append_kernel_diffs(
            diffs,
            ref_art.regime_kernel_payloads[rk],
            cand_art.regime_kernel_payloads[rk],
        ):
            return (1e12, False)

    return (max(diffs) if diffs else 0.0), True


class ModelRegistry:
    """Deterministic governed ML registry unifying versions, artifacts, lineage & state."""

    def __init__(self, storage: RegistryStorageProvider) -> None:
        self._storage = storage

    @property
    def storage(self) -> RegistryStorageProvider:
        return self._storage

    # ------------------------------------------------------------------
    # 1. Model Identity
    # ------------------------------------------------------------------
    def register_model(
        self,
        *,
        model_id: str,
        model_config: ForecastModelConfig,
        prediction_task: str,
        description: str,
        creation_provenance: str,
        creation_operational_utc: datetime | None = None,
    ) -> RegisteredModelIdentity:
        """Register or idempotently verify stable model identity distinct from versions."""
        validate_registry_identifier(model_id, "model_id")
        if model_config.model_id != model_id:
            raise MLRegistryValidationError(
                f"model_config.model_id '{model_config.model_id}' mismatches model_id '{model_id}'."
            )
        draft: dict[str, Any] = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "model_id": model_id,
            "model_family": model_config.model_family,
            "prediction_task": prediction_task,
            "target_spec": model_config.target_spec,
            "horizon_bars": model_config.target_spec.horizon_bars,
            "feature_ids": model_config.feature_ids,
            "description": description,
            "creation_provenance": creation_provenance,
            "creation_operational_utc": creation_operational_utc,
        }
        chk = compute_model_identity_checksum(
            {
                **draft,
                "target_spec": model_config.target_spec.model_dump(mode="python"),
                "model_family": model_config.model_family,
            }
        )
        identity = RegisteredModelIdentity(**draft, identity_checksum_sha256=chk)
        self._storage.save_model_identity(identity)
        return identity

    def get_model_identity(self, model_id: str) -> RegisteredModelIdentity:
        return self._storage.load_model_identity(model_id)

    def list_model_identities(self) -> tuple[RegisteredModelIdentity, ...]:
        return self._storage.list_model_identities()

    # ------------------------------------------------------------------
    # 2. Artifacts & Integrity Verification
    # ------------------------------------------------------------------
    def register_artifact(
        self,
        *,
        artifact_id: str,
        artifact_kind: ArtifactKind,
        artifact: BaseModel,
        model_id: str | None = None,
        model_version_id: str | None = None,
        is_synthetic_source: bool = True,
        provenance_summary: dict[str, str] | None = None,
    ) -> ArtifactManifest:
        """Persist canonical JSON artifact payload atomically and emit SHA-256 manifest."""
        aid = validate_registry_identifier(artifact_id, "artifact_id")
        storage_key = validate_registry_identifier(f"{artifact_kind.value.lower()}__{aid}", "key")
        payload_bytes = canonical_registry_json_dumps(artifact.model_dump(mode="json")).encode(
            "utf-8"
        )
        digest = compute_bytes_sha256(payload_bytes)
        if self._storage.artifact_bytes_exist(storage_key):
            existing = self._storage.read_artifact_bytes(storage_key)
            if compute_bytes_sha256(existing) != digest:
                raise MLRegistryConflictError(
                    f"Artifact '{aid}' already persisted with different payload digest."
                )
        else:
            self._storage.write_artifact_bytes(storage_key, payload_bytes)

        return ArtifactManifest(
            artifact_id=aid,
            artifact_kind=artifact_kind,
            artifact_schema_version=_artifact_schema_version(artifact),
            content_sha256=digest,
            serialization_format=ArtifactSerializationFormat.CANONICAL_JSON_UTF8,
            byte_length=len(payload_bytes),
            storage_key=storage_key,
            model_id=model_id,
            model_version_id=model_version_id,
            is_synthetic_source=is_synthetic_source,
            provenance_summary=provenance_summary or {},
            integrity_status=IntegrityVerificationStatus.VERIFIED,
        )

    def verify_artifact_manifest(self, manifest: ArtifactManifest) -> IntegrityVerificationStatus:
        """Verify stored artifact byte length, SHA-256 digest & valid UTF-8 JSON object."""
        try:
            raw = self._storage.read_artifact_bytes(manifest.storage_key)
        except MLRegistryNotFoundError:
            return IntegrityVerificationStatus.MISSING_PAYLOAD
        if len(raw) != manifest.byte_length:
            return IntegrityVerificationStatus.HASH_MISMATCH
        if compute_bytes_sha256(raw) != manifest.content_sha256:
            return IntegrityVerificationStatus.HASH_MISMATCH
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return IntegrityVerificationStatus.CORRUPT_PAYLOAD
        if not isinstance(decoded, dict):
            return IntegrityVerificationStatus.CORRUPT_PAYLOAD
        if (
            "schema_version" in decoded
            and decoded.get("schema_version") != manifest.artifact_schema_version
        ):
            return IntegrityVerificationStatus.SCHEMA_MISMATCH
        return IntegrityVerificationStatus.VERIFIED

    def load_verified_artifact(
        self,
        manifest: ArtifactManifest,
        expected_cls: type[ModelT],
    ) -> ModelT:
        """Load typed Pydantic artifact ONLY after passing byte-length & SHA-256 checks."""
        raw = self._storage.read_artifact_bytes(manifest.storage_key)
        if len(raw) != manifest.byte_length:
            raise MLRegistryIntegrityError(
                f"Artifact '{manifest.artifact_id}' byte length {len(raw)} != expected "
                f"{manifest.byte_length}."
            )
        actual_sha = compute_bytes_sha256(raw)
        if actual_sha != manifest.content_sha256:
            raise MLRegistryIntegrityError(
                f"Artifact '{manifest.artifact_id}' SHA-256 mismatch: {actual_sha} != "
                f"{manifest.content_sha256}."
            )
        try:
            parsed = json.loads(raw.decode("utf-8"))
            if (
                isinstance(parsed, dict)
                and "schema_version" in parsed
                and parsed.get("schema_version") != manifest.artifact_schema_version
            ):
                raise MLRegistryIntegrityError(
                    f"Artifact '{manifest.artifact_id}' schema_version mismatch: "
                    f"{parsed.get('schema_version')!r} != {manifest.artifact_schema_version!r}."
                )
            return expected_cls.model_validate(parsed)
        except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
            raise MLRegistryIntegrityError(
                f"Corrupt or schema-mismatched artifact '{manifest.artifact_id}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # 3. Training Runs & Model Versions
    # ------------------------------------------------------------------
    def register_training_run(
        self,
        *,
        run_id: str,
        model_id: str,
        model_config: ForecastModelConfig,
        training_cutoff_utc: datetime,
        label_availability_cutoff_utc: datetime,
        training_observation_count: int,
        training_data_provenance_sha256: str,
        feature_versions: dict[str, str],
        outcome: TrainingRunOutcome,
        output_artifact_hashes: dict[str, str] | None = None,
        training_start_utc: datetime | None = None,
        training_end_utc: datetime | None = None,
        excluded_observation_count: int = 0,
        excluded_counts_by_reason: dict[str, int] | None = None,
        hyperparameter_selected_candidate_id: str | None = None,
        source_data_origins: Sequence[DataOrigin] = (),
        is_synthetic_data: bool = True,
        error_message: str | None = None,
        operational_execution_utc: datetime | None = None,
    ) -> TrainingRunRecord:
        """Record immutable provenance ledger for one model training execution."""
        identity = self.get_model_identity(model_id)
        if model_config.model_family != identity.model_family:
            raise MLRegistryValidationError(
                "TrainingRun model_family mismatches registered identity."
            )
        if model_config.target_spec != identity.target_spec:
            raise MLRegistryValidationError(
                "TrainingRun target_spec mismatches registered identity."
            )

        hp = _extract_hyperparameters(model_config)
        draft: dict[str, Any] = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "run_id": run_id,
            "model_id": model_id,
            "model_config_snapshot": model_config,
            "hyperparameters": hp,
            "hyperparameter_selected_candidate_id": hyperparameter_selected_candidate_id,
            "training_start_utc": training_start_utc,
            "training_end_utc": training_end_utc,
            "training_cutoff_utc": training_cutoff_utc,
            "label_availability_cutoff_utc": label_availability_cutoff_utc,
            "training_observation_count": training_observation_count,
            "excluded_observation_count": excluded_observation_count,
            "excluded_counts_by_reason": excluded_counts_by_reason or {},
            "target_spec": model_config.target_spec,
            "feature_ids": model_config.feature_ids,
            "feature_versions": feature_versions,
            "training_data_provenance_sha256": training_data_provenance_sha256,
            "source_data_origins": tuple(source_data_origins),
            "is_synthetic_data": is_synthetic_data,
            "random_seed": model_config.random_seed,
            "output_artifact_hashes": output_artifact_hashes or {},
            "outcome": outcome,
            "error_message": error_message,
            "operational_execution_utc": operational_execution_utc,
        }
        chk = compute_training_run_checksum(draft)
        record = TrainingRunRecord(**draft, run_checksum_sha256=chk)
        self._storage.save_training_run(record)
        return record

    def get_training_run(self, run_id: str) -> TrainingRunRecord:
        return self._storage.load_training_run(run_id)

    def register_model_version(
        self,
        *,
        model_id: str,
        version_id: str,
        training_run_id: str,
        forecast_artifact: FittedForecastArtifact,
        primary_artifact_id: str | None = None,
        regime_artifact: FittedHMMArtifact | FittedGMMArtifact | None = None,
        regime_artifact_id: str | None = None,
        preprocessing_artifact: FittedPreprocessingArtifact | None = None,
        preprocessing_artifact_id: str | None = None,
        calibration_artifact: (
            FittedClassificationCalibrator | RegimeCalibratedClassifierArtifact | None
        ) = None,
        calibration_artifact_id: str | None = None,
        interval_artifact: (
            FittedIntervalCalibrator | RegimeIntervalCalibratorArtifact | None
        ) = None,
        interval_artifact_id: str | None = None,
        parent_version_id: str | None = None,
        code_commit_sha: str | None = None,
        actor: str = "registry_api",
        creation_reason: str = "Initial immutable registration of trained model version.",
        creation_operational_utc: datetime | None = None,
    ) -> ModelVersionRecord:
        """Persist immutable model version snapshot, typed manifests & validated DAG lineage."""
        mid = validate_registry_identifier(model_id, "model_id")
        vid = validate_registry_identifier(version_id, "version_id")
        identity = self.get_model_identity(mid)
        run = self.get_training_run(training_run_id)
        if run.model_id != mid:
            raise MLRegistryLineageError(
                f"Training run '{training_run_id}' belongs to '{run.model_id}', not '{mid}'."
            )
        if run.outcome != TrainingRunOutcome.SUCCEEDED:
            raise MLRegistryGovernanceError(
                f"Cannot register version from non-succeeded training run ({run.outcome.value})."
            )
        if forecast_artifact.metadata.model_id != mid:
            raise MLRegistryLineageError(
                f"Artifact model_id '{forecast_artifact.metadata.model_id}' mismatches '{mid}'."
            )
        if forecast_artifact.metadata.target_id != identity.target_spec.target_id:
            raise MLRegistryLineageError(
                "Artifact target_id mismatches model identity target_spec."
            )
        if forecast_artifact.metadata.target_version != identity.target_spec.version:
            raise MLRegistryLineageError(
                "Artifact target_version mismatches model identity target_spec."
            )
        if forecast_artifact.metadata.feature_ids != run.feature_ids:
            raise MLRegistryLineageError("Artifact feature_ids mismatch training run feature_ids.")
        if forecast_artifact.metadata.model_family != identity.model_family:
            raise MLRegistryLineageError("Artifact model_family mismatches registered identity.")
        if forecast_artifact.config != run.model_config_snapshot:
            raise MLRegistryLineageError(
                "Artifact config mismatches training run model_config_snapshot."
            )
        if forecast_artifact.metadata.training_cutoff_utc != run.training_cutoff_utc:
            raise MLRegistryLineageError(
                "Artifact training_cutoff_utc mismatches training run cutoff."
            )
        if (
            forecast_artifact.metadata.training_max_label_available_at_utc
            > run.label_availability_cutoff_utc
        ):
            raise MLRegistryLineageError(
                "Artifact training_max_label_available_at_utc exceeds training run cutoff."
            )
        if forecast_artifact.config.random_seed != run.random_seed:
            raise MLRegistryLineageError("Artifact random_seed mismatches training run seed.")
        aid_meta = forecast_artifact.metadata.artifact_id
        if (
            aid_meta in run.output_artifact_hashes
            and run.output_artifact_hashes[aid_meta]
            != forecast_artifact.metadata.artifact_checksum_sha256
        ):
            raise MLRegistryLineageError(
                f"Artifact checksum mismatches TrainingRunRecord output hash for '{aid_meta}'."
            )

        if parent_version_id is not None:
            if parent_version_id == vid:
                raise MLRegistryLineageError("parent_version_id cannot equal version_id.")
            self.get_model_version(mid, parent_version_id)  # verifies parent exists

        # Prevent silent version overwrite unless identical core & state
        existing_versions = self._storage.list_model_versions(mid)
        if any(v.version_id == vid for v in existing_versions):
            raise MLRegistryConflictError(
                f"Version '{mid}:{vid}' already exists; silent overwrite forbidden."
            )

        manifests: list[ArtifactManifest] = []
        edges: list[LineageEdge] = list(self._storage.load_lineage_edges(mid))
        ver_node = f"version:{mid}:{vid}"

        if calibration_artifact is not None:
            self._check_cal_compat(
                calibration_artifact,
                model_id=mid,
                target_id=identity.target_spec.target_id,
                horizon_bars=identity.horizon_bars,
            )
        if interval_artifact is not None:
            self._check_cal_compat(
                interval_artifact,
                model_id=mid,
                target_id=identity.target_spec.target_id,
                horizon_bars=identity.horizon_bars,
            )

        p_aid = primary_artifact_id or forecast_artifact.metadata.artifact_id
        p_man = self.register_artifact(
            artifact_id=p_aid,
            artifact_kind=ArtifactKind.FORECAST_MODEL,
            artifact=forecast_artifact,
            model_id=mid,
            model_version_id=vid,
            is_synthetic_source=run.is_synthetic_data,
            provenance_summary={"checksum": forecast_artifact.metadata.artifact_checksum_sha256},
        )
        manifests.append(p_man)

        edges.extend(
            [
                LineageEdge(
                    edge_id=f"e_{vid}_run",
                    source_node_id=ver_node,
                    target_node_id=f"run:{run.run_id}",
                    edge_kind=LineageEdgeKind.TRAINED_BY,
                ),
                LineageEdge(
                    edge_id=f"e_{vid}_tgt",
                    source_node_id=ver_node,
                    target_node_id=f"target:{identity.target_spec.target_id}:{identity.target_spec.version}",
                    edge_kind=LineageEdgeKind.USES_TARGET_SPEC,
                ),
                LineageEdge(
                    edge_id=f"e_{vid}_ds",
                    source_node_id=ver_node,
                    target_node_id=f"dataset:{run.training_data_provenance_sha256[:16]}",
                    edge_kind=LineageEdgeKind.USES_TRAINING_DATASET,
                ),
            ]
        )
        if parent_version_id is not None:
            edges.append(
                LineageEdge(
                    edge_id=f"e_{vid}_parent_{parent_version_id}",
                    source_node_id=ver_node,
                    target_node_id=f"version:{mid}:{parent_version_id}",
                    edge_kind=LineageEdgeKind.DERIVED_FROM_PARENT,
                )
            )

        reg_id: str | None = None
        if regime_artifact is not None:
            reg_id = regime_artifact_id or regime_artifact.metadata.artifact_id
            manifests.append(
                self.register_artifact(
                    artifact_id=reg_id,
                    artifact_kind=ArtifactKind.REGIME_MODEL,
                    artifact=regime_artifact,
                    model_id=mid,
                    model_version_id=vid,
                    is_synthetic_source=run.is_synthetic_data,
                )
            )

        if preprocessing_artifact is not None:
            pre_id = preprocessing_artifact_id or preprocessing_artifact.artifact_id
            manifests.append(
                self.register_artifact(
                    artifact_id=pre_id,
                    artifact_kind=ArtifactKind.FEATURE_PREPROCESSING,
                    artifact=preprocessing_artifact,
                    model_id=mid,
                    model_version_id=vid,
                    is_synthetic_source=run.is_synthetic_data,
                )
            )

        cal_id: str | None = None
        if calibration_artifact is not None:
            self._check_cal_compat(
                calibration_artifact,
                model_id=mid,
                target_id=identity.target_spec.target_id,
                horizon_bars=identity.horizon_bars,
            )
            cal_kind = (
                ArtifactKind.REGIME_CLASSIFICATION_CALIBRATOR
                if isinstance(calibration_artifact, RegimeCalibratedClassifierArtifact)
                else ArtifactKind.CLASSIFICATION_CALIBRATOR
            )
            cal_id = calibration_artifact_id or calibration_artifact.artifact_id
            manifests.append(
                self.register_artifact(
                    artifact_id=cal_id,
                    artifact_kind=cal_kind,
                    artifact=calibration_artifact,
                    model_id=mid,
                    model_version_id=vid,
                    is_synthetic_source=run.is_synthetic_data,
                )
            )
            edges.append(
                LineageEdge(
                    edge_id=f"e_{vid}_cal_{cal_id}",
                    source_node_id=ver_node,
                    target_node_id=f"artifact:{cal_id}",
                    edge_kind=LineageEdgeKind.CALIBRATED_BY,
                )
            )

        unc_meth: RegressionUncertaintyMethod | None = None
        int_id: str | None = None
        if interval_artifact is not None:
            self._check_cal_compat(
                interval_artifact,
                model_id=mid,
                target_id=identity.target_spec.target_id,
                horizon_bars=identity.horizon_bars,
            )
            int_kind = (
                ArtifactKind.REGIME_INTERVAL_CALIBRATOR
                if isinstance(interval_artifact, RegimeIntervalCalibratorArtifact)
                else ArtifactKind.INTERVAL_CALIBRATOR
            )
            int_id = interval_artifact_id or interval_artifact.artifact_id
            unc_meth = (
                interval_artifact.unconditional_calibrator.method
                if isinstance(interval_artifact, RegimeIntervalCalibratorArtifact)
                else interval_artifact.method
            )
            manifests.append(
                self.register_artifact(
                    artifact_id=int_id,
                    artifact_kind=int_kind,
                    artifact=interval_artifact,
                    model_id=mid,
                    model_version_id=vid,
                    is_synthetic_source=run.is_synthetic_data,
                )
            )
            edges.append(
                LineageEdge(
                    edge_id=f"e_{vid}_unc_{int_id}",
                    source_node_id=ver_node,
                    target_node_id=f"artifact:{int_id}",
                    edge_kind=LineageEdgeKind.UNCERTAINTY_BY,
                )
            )

        env_d = capture_reproducibility_environment_dict(code_commit_sha=code_commit_sha)
        env = EnvironmentFingerprint(**env_d)
        hp = _extract_hyperparameters(forecast_artifact.config)
        repro = ReproducibilityMetadata(
            model_id=mid,
            model_version_id=vid,
            training_run_id=run.run_id,
            model_family=forecast_artifact.config.model_family,
            config_sha256=compute_registry_sha256(forecast_artifact.config.model_dump(mode="json")),
            hyperparameters_sha256=compute_registry_sha256(hp),
            training_data_checksum_sha256=run.training_data_provenance_sha256,
            feature_versions=dict(run.feature_versions),
            target_version=identity.target_spec.version,
            training_cutoff_utc=run.training_cutoff_utc,
            random_seed=run.random_seed,
            environment=env,
        )
        t_payload = {
            "seq": 0,
            "from": None,
            "to": ModelLifecycleState.TRAINED.value,
            "reason": creation_reason,
            "actor": actor,
        }
        t0 = LifecycleTransitionRecord(
            sequence_index=0,
            from_state=None,
            to_state=ModelLifecycleState.TRAINED,
            reason=creation_reason,
            actor=actor,
            recorded_operational_utc=creation_operational_utc,
            transition_checksum_sha256=compute_registry_sha256(t_payload),
        )
        base_fields: dict[str, Any] = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "model_id": mid,
            "version_id": vid,
            "model_family": forecast_artifact.config.model_family,
            "model_config_snapshot": forecast_artifact.config,
            "hyperparameters": hp,
            "training_run_id": run.run_id,
            "training_data_provenance_sha256": run.training_data_provenance_sha256,
            "source_data_origins": run.source_data_origins,
            "is_synthetic_data": run.is_synthetic_data,
            "feature_ids": run.feature_ids,
            "feature_versions": dict(run.feature_versions),
            "target_version": identity.target_spec.version,
            "training_start_utc": forecast_artifact.metadata.training_start_utc,
            "training_cutoff_utc": forecast_artifact.metadata.training_cutoff_utc,
            "label_availability_cutoff_utc": (
                forecast_artifact.metadata.training_max_label_available_at_utc
            ),
            "random_seed": run.random_seed,
            "code_commit_sha": code_commit_sha,
            "environment": env,
            "artifact_manifests": tuple(manifests),
            "primary_artifact_id": p_aid,
            "regime_model_artifact_id": reg_id,
            "calibration_artifact_id": cal_id,
            "uncertainty_method": unc_meth,
            "interval_artifact_id": int_id,
            "validation_report_id": None,
            "validation_verdict": None,
            "empirical_validation_status": EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
            "lifecycle_state": ModelLifecycleState.TRAINED,
            "is_live_trading_authorized": False,
            "parent_version_id": parent_version_id,
            "transition_history": (t0,),
            "reproducibility": repro,
            "creation_operational_utc": creation_operational_utc,
        }
        core_sha = compute_version_immutable_core_checksum(base_fields)
        full_sha = compute_version_full_checksum(
            {**base_fields, "immutable_core_checksum_sha256": core_sha}
        )
        ver = ModelVersionRecord(
            **base_fields,
            immutable_core_checksum_sha256=core_sha,
            version_checksum_sha256=full_sha,
        )
        # Validate DAG acyclicity before saving!
        ModelLineageGraph(model_id=mid, version_id=vid, edges=tuple(edges))
        self._storage.save_model_version(ver, allow_governance_update=False)
        self._storage.save_lineage_edges(mid, edges)
        return ver

    def _check_cal_compat(
        self,
        cal_obj: (
            FittedClassificationCalibrator
            | RegimeCalibratedClassifierArtifact
            | FittedIntervalCalibrator
            | RegimeIntervalCalibratorArtifact
        ),
        *,
        model_id: str,
        target_id: str,
        horizon_bars: int,
    ) -> None:
        if cal_obj.model_id != model_id:
            raise MLRegistryLineageError(
                f"Calibration artifact model_id '{cal_obj.model_id}' mismatches '{model_id}'."
            )
        if cal_obj.target_spec.target_id != target_id or (
            cal_obj.target_spec.horizon_bars != horizon_bars
        ):
            raise MLRegistryLineageError(
                "Calibration/interval artifact target_spec or horizon mismatches model version."
            )

    def get_model_version(self, model_id: str, version_id: str) -> ModelVersionRecord:
        return self._storage.load_model_version(model_id, version_id)

    def list_model_versions(self, model_id: str | None = None) -> tuple[ModelVersionRecord, ...]:
        return self._storage.list_model_versions(model_id)

    # ------------------------------------------------------------------
    # 4. Validation Report & Calibration Associations + Governance Transitions
    # ------------------------------------------------------------------
    def associate_validation_report(
        self,
        *,
        model_id: str,
        version_id: str,
        report: ComprehensiveWalkForwardReport,
    ) -> ModelVersionRecord:
        """Persist verified Phase 11.7 walk-forward report and link it to model version."""
        ver = self.get_model_version(model_id, version_id)
        was_promoted = any(
            t.to_state == ModelLifecycleState.PROMOTED for t in ver.transition_history
        )
        if (
            ver.lifecycle_state
            in (
                ModelLifecycleState.PROMOTED,
                ModelLifecycleState.SUSPENDED,
                ModelLifecycleState.RETIRED,
                ModelLifecycleState.REJECTED,
            )
            or was_promoted
        ):
            raise MLRegistryGovernanceError(
                f"Cannot alter validation report on post-promotion/terminal state "
                f"'{ver.lifecycle_state.value}'."
            )
        if model_id not in report.fold_records_by_model:
            raise MLRegistryLineageError(
                f"Validation report '{report.evaluation_id}' contains no folds for '{model_id}'."
            )
        identity = self.get_model_identity(model_id)
        if (
            report.target_spec.target_id != identity.target_spec.target_id
            or report.target_spec.version != ver.target_version
        ):
            raise MLRegistryLineageError("Validation report target_spec mismatches model identity.")
        if set(ver.feature_ids) - set(report.feature_ids):
            raise MLRegistryLineageError("Validation report feature_ids omit model features.")
        if ver.validation_report_id is not None:
            raise MLRegistryGovernanceError(
                f"Version '{model_id}:{version_id}' already holds immutable validation report "
                f"'{ver.validation_report_id}'."
            )
        if not report.leakage_clean or report.holdout_touched:
            raise MLRegistryGovernanceError(
                "Validation report with active leakage or touched holdout cannot validate a model."
            )

        rep_man = self.register_artifact(
            artifact_id=f"valrep_{report.evaluation_id}_{version_id}",
            artifact_kind=ArtifactKind.VALIDATION_REPORT,
            artifact=report,
            model_id=model_id,
            model_version_id=version_id,
            is_synthetic_source=report.is_synthetic_data,
            provenance_summary={"verdict": report.verdict.value},
        )
        manifests = tuple(
            [m for m in ver.artifact_manifests if m.artifact_id != rep_man.artifact_id] + [rep_man]
        )
        d = ver.model_dump(mode="python")
        d["artifact_manifests"] = manifests
        d["validation_report_id"] = rep_man.artifact_id
        d["validation_verdict"] = report.verdict
        d["empirical_validation_status"] = report.empirical_validation_status
        d["version_checksum_sha256"] = compute_version_full_checksum(d)
        updated = ModelVersionRecord.model_validate(d)

        edges = list(self._storage.load_lineage_edges(model_id))
        edge_id = f"e_{version_id}_valrep_{rep_man.artifact_id}"
        if not any(e.edge_id == edge_id for e in edges):
            edges.append(
                LineageEdge(
                    edge_id=edge_id,
                    source_node_id=f"version:{model_id}:{version_id}",
                    target_node_id=f"artifact:{rep_man.artifact_id}",
                    edge_kind=LineageEdgeKind.VALIDATED_BY_REPORT,
                )
            )
            ModelLineageGraph(model_id=model_id, version_id=version_id, edges=tuple(edges))
            self._storage.save_lineage_edges(model_id, edges)

        self._storage.save_model_version(
            updated,
            allow_governance_update=True,
            expected_previous_version_sha256=ver.version_checksum_sha256,
        )
        return updated

    def transition_lifecycle(
        self,
        *,
        model_id: str,
        version_id: str,
        to_state: ModelLifecycleState,
        reason: str,
        actor: str,
        supporting_validation_report_id: str | None = None,
        supporting_monitoring_report_id: str | None = None,
        rollback_from_version_id: str | None = None,
        recorded_operational_utc: datetime | None = None,
    ) -> ModelVersionRecord:
        """Execute strict validated state transition preserving immutable audit history."""
        ver = self.get_model_version(model_id, version_id)
        permitted = PERMITTED_LIFECYCLE_TRANSITIONS[ver.lifecycle_state]
        if to_state not in permitted:
            raise MLRegistryGovernanceError(
                f"Illegal transition {ver.lifecycle_state.value} -> {to_state.value} on "
                f"'{model_id}:{version_id}'."
            )

        if to_state in (
            ModelLifecycleState.VALIDATED,
            ModelLifecycleState.CANDIDATE,
            ModelLifecycleState.PROMOTED,
        ) and (ver.validation_report_id is None or ver.validation_verdict is None):
            raise MLRegistryGovernanceError(
                f"Transition to {to_state.value} requires associated validation report."
            )

        if to_state == ModelLifecycleState.PROMOTED:
            if ver.is_synthetic_data:
                raise MLRegistryGovernanceError(
                    "Synthetic-fixture-only model cannot enter PROMOTED state."
                )
            if (
                ver.empirical_validation_status
                != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            ):
                raise MLRegistryGovernanceError(
                    "PROMOTED requires HISTORICAL_MARKET_DATA_EVALUATED empirical status."
                )
            if ver.validation_verdict != ValidationVerdict.PASS:
                raise MLRegistryGovernanceError(
                    f"PROMOTED requires ValidationVerdict.PASS, got {ver.validation_verdict}."
                )

        next_seq = len(ver.transition_history)
        eff_val_id = supporting_validation_report_id or ver.validation_report_id
        t_rec = LifecycleTransitionRecord(
            sequence_index=next_seq,
            from_state=ver.lifecycle_state,
            to_state=to_state,
            reason=reason,
            actor=actor,
            supporting_validation_report_id=eff_val_id,
            supporting_monitoring_report_id=supporting_monitoring_report_id,
            rollback_from_version_id=rollback_from_version_id,
            recorded_operational_utc=recorded_operational_utc,
            transition_checksum_sha256=compute_registry_sha256(
                {
                    "seq": next_seq,
                    "from": ver.lifecycle_state.value,
                    "to": to_state.value,
                    "reason": reason,
                    "actor": actor,
                    "val": eff_val_id,
                    "mon": supporting_monitoring_report_id,
                }
            ),
        )
        d = ver.model_dump(mode="python")
        d["lifecycle_state"] = to_state
        d["transition_history"] = (*ver.transition_history, t_rec)
        d["version_checksum_sha256"] = compute_version_full_checksum(d)
        updated = ModelVersionRecord.model_validate(d)

        self._storage.save_model_version(
            updated,
            allow_governance_update=True,
            expected_previous_version_sha256=ver.version_checksum_sha256,
        )
        return updated

    def rollback_to_version(
        self,
        *,
        model_id: str,
        target_version_id: str,
        reason: str,
        actor: str,
        recorded_operational_utc: datetime | None = None,
    ) -> ModelVersionRecord:
        """Traceably suspend any active PROMOTED versions and reinstate an eligible version."""
        versions = self.list_model_versions(model_id)
        target = self.get_model_version(model_id, target_version_id)
        if target.lifecycle_state not in (
            ModelLifecycleState.CANDIDATE,
            ModelLifecycleState.SUSPENDED,
            ModelLifecycleState.VALIDATED,
        ):
            raise MLRegistryGovernanceError(
                f"Target version '{target_version_id}' in state {target.lifecycle_state.value} "
                "cannot be reinstated via rollback."
            )
        if target.validation_report_id is None or target.validation_verdict is None:
            raise MLRegistryGovernanceError(
                f"Rollback target '{target_version_id}' requires associated validation report."
            )
        if target.is_synthetic_data:
            raise MLRegistryGovernanceError(
                "Synthetic-fixture-only model cannot enter PROMOTED state."
            )
        if (
            target.empirical_validation_status
            != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        ):
            raise MLRegistryGovernanceError(
                "PROMOTED requires HISTORICAL_MARKET_DATA_EVALUATED empirical status."
            )
        if target.validation_verdict != ValidationVerdict.PASS:
            raise MLRegistryGovernanceError(
                f"PROMOTED requires ValidationVerdict.PASS, got {target.validation_verdict}."
            )

        for v in versions:
            if (
                v.lifecycle_state == ModelLifecycleState.PROMOTED
                and v.version_id != target_version_id
            ):
                self.transition_lifecycle(
                    model_id=model_id,
                    version_id=v.version_id,
                    to_state=ModelLifecycleState.SUSPENDED,
                    reason=f"Suspended during rollback to '{target_version_id}': {reason}",
                    actor=actor,
                    recorded_operational_utc=recorded_operational_utc,
                )

        if target.lifecycle_state == ModelLifecycleState.VALIDATED:
            target = self.transition_lifecycle(
                model_id=model_id,
                version_id=target_version_id,
                to_state=ModelLifecycleState.CANDIDATE,
                reason=f"Staged during rollback reinstatement: {reason}",
                actor=actor,
                recorded_operational_utc=recorded_operational_utc,
            )

        return self.transition_lifecycle(
            model_id=model_id,
            version_id=target_version_id,
            to_state=ModelLifecycleState.PROMOTED,
            reason=f"Rollback reinstatement: {reason}",
            actor=actor,
            rollback_from_version_id=target_version_id,
            recorded_operational_utc=recorded_operational_utc,
        )

    # ------------------------------------------------------------------
    # 5. Lineage & Traceability Queries
    # ------------------------------------------------------------------
    def find_version_by_training_run(self, run_id: str) -> ModelVersionRecord:
        rid = validate_registry_identifier(run_id, "run_id")
        run = self.get_training_run(rid)
        for v in self.list_model_versions(run.model_id):
            if v.training_run_id == rid:
                return v
        raise MLRegistryNotFoundError(f"No ModelVersionRecord linked to training run '{rid}'.")

    def get_calibration_artifacts_for_version(
        self, model_id: str, version_id: str
    ) -> tuple[ArtifactManifest, ...]:
        ver = self.get_model_version(model_id, version_id)
        cal_kinds = {
            ArtifactKind.CLASSIFICATION_CALIBRATOR,
            ArtifactKind.REGIME_CLASSIFICATION_CALIBRATOR,
            ArtifactKind.INTERVAL_CALIBRATOR,
            ArtifactKind.REGIME_INTERVAL_CALIBRATOR,
        }
        return tuple(m for m in ver.artifact_manifests if m.artifact_kind in cal_kinds)

    def get_validation_report_for_version(
        self, model_id: str, version_id: str
    ) -> ComprehensiveWalkForwardReport:
        ver = self.get_model_version(model_id, version_id)
        if ver.validation_report_id is None:
            raise MLRegistryNotFoundError(
                f"Version '{model_id}:{version_id}' has no associated validation report."
            )
        man = next(m for m in ver.artifact_manifests if m.artifact_id == ver.validation_report_id)
        return self.load_verified_artifact(man, ComprehensiveWalkForwardReport)

    def get_downstream_versions(
        self, model_id: str, parent_version_id: str
    ) -> tuple[ModelVersionRecord, ...]:
        vid = validate_registry_identifier(parent_version_id, "parent_version_id")
        return tuple(v for v in self.list_model_versions(model_id) if v.parent_version_id == vid)

    def query_model_lineage(self, model_id: str, version_id: str) -> ModelLineageGraph:
        ver = self.get_model_version(model_id, version_id)
        edges = self._storage.load_lineage_edges(model_id)
        missing: list[str] = []
        if ver.code_commit_sha is None:
            missing.append("code_commit_sha")
        if ver.validation_report_id is None:
            missing.append("validation_report_id")
        if ver.calibration_artifact_id is None and ver.interval_artifact_id is None:
            missing.append("calibration_or_interval_artifact_id")
        return ModelLineageGraph(
            model_id=ver.model_id,
            version_id=ver.version_id,
            edges=edges,
            missing_provenance_fields=tuple(missing),
            has_cycle=False,
        )

    # ------------------------------------------------------------------
    # 6. Reproducibility Verification
    # ------------------------------------------------------------------
    def verify_version_reproducibility(
        self,
        *,
        reference_model_id: str,
        reference_version_id: str,
        check_level: ReproducibilityCheckLevel,
        candidate_model_id: str | None = None,
        candidate_version_id: str | None = None,
        training_samples: Sequence[AlignedTrainingSample] | None = None,
        evaluation_feature_vectors: Sequence[FeatureVector] | None = None,
        prediction_tolerance: float = 1e-9,
    ) -> ReproducibilityVerificationReport:
        """Check reproducibility across config, provenance, refit repeatability & predictions."""
        ref_ver = self.get_model_version(reference_model_id, reference_version_id)
        ref_man = next(
            m for m in ref_ver.artifact_manifests if m.artifact_id == ref_ver.primary_artifact_id
        )
        ref_art = self.load_verified_artifact(ref_man, FittedForecastArtifact)

        cand_label = candidate_version_id or f"repro_{reference_version_id}"
        disclosure = ref_ver.reproducibility.reproducibility_disclosure

        if candidate_version_id is not None:
            cmid = candidate_model_id or reference_model_id
            cand_ver = self.get_model_version(cmid, candidate_version_id)
            cand_man = next(
                m
                for m in cand_ver.artifact_manifests
                if m.artifact_id == cand_ver.primary_artifact_id
            )
            cand_art = self.load_verified_artifact(cand_man, FittedForecastArtifact)
            cfg_eq = cand_ver.reproducibility.config_sha256 == ref_ver.reproducibility.config_sha256
            prov_eq = (
                cand_ver.reproducibility.training_data_checksum_sha256
                == ref_ver.reproducibility.training_data_checksum_sha256
                and cand_ver.feature_versions == ref_ver.feature_versions
                and cand_ver.random_seed == ref_ver.random_seed
            )
            hash_eq = cand_man.content_sha256 == ref_man.content_sha256
        elif training_samples is not None:
            cand_art = fit_forecast_model(
                training_samples,
                config=ref_ver.model_config_snapshot,
                training_cutoff_utc=ref_ver.training_cutoff_utc,
            )
            cfg_eq = True
            prov_eq = (
                cand_art.metadata.training_sample_count == ref_art.metadata.training_sample_count
                and cand_art.metadata.feature_versions == ref_art.metadata.feature_versions
            )
            hash_eq = (
                cand_art.metadata.artifact_checksum_sha256
                == ref_art.metadata.artifact_checksum_sha256
            )
        else:
            raise MLRegistryValidationError(
                "Supply candidate_version_id or training_samples to verify reproducibility."
            )

        max_coef_diff, struct_match = _compute_artifact_numeric_diff(ref_art, cand_art)

        max_pred_diff: float | None = None
        if evaluation_feature_vectors:
            s_ref = predict_forecast_series(
                ref_art,
                evaluation_feature_vectors,
                enforce_causal_training_boundary=True,
            )
            s_cand = predict_forecast_series(
                cand_art,
                evaluation_feature_vectors,
                enforce_causal_training_boundary=True,
            )
            p_diffs = [
                abs(float(b.point_prediction) - float(a.point_prediction))
                for a, b in zip(s_ref.outputs, s_cand.outputs, strict=True)
                if a.point_prediction is not None and b.point_prediction is not None
            ]
            max_pred_diff = max(p_diffs) if p_diffs else 0.0

        if (
            check_level == ReproducibilityCheckLevel.DETERMINISTIC_TRAINING_REPEATABILITY
            and training_samples is None
        ):
            raise MLRegistryValidationError(
                "DETERMINISTIC_TRAINING_REPEATABILITY requires training_samples to refit."
            )
        if (
            check_level == ReproducibilityCheckLevel.PREDICTION_EQUIVALENCE
            and not evaluation_feature_vectors
        ):
            raise MLRegistryValidationError(
                "PREDICTION_EQUIVALENCE requires non-empty evaluation_feature_vectors."
            )

        if check_level == ReproducibilityCheckLevel.CONFIGURATION_EQUIVALENCE:
            passed = cfg_eq
        elif check_level == ReproducibilityCheckLevel.PROVENANCE_EQUIVALENCE:
            passed = cfg_eq and prov_eq
        elif check_level == ReproducibilityCheckLevel.DETERMINISTIC_TRAINING_REPEATABILITY:
            passed = (
                cfg_eq
                and prov_eq
                and struct_match
                and hash_eq
                and (max_coef_diff <= prediction_tolerance)
            )
        elif check_level == ReproducibilityCheckLevel.NUMERICAL_ARTIFACT_COMPARISON:
            passed = cfg_eq and prov_eq and struct_match and (max_coef_diff <= prediction_tolerance)
        else:
            passed = (
                cfg_eq
                and prov_eq
                and struct_match
                and (max_pred_diff is not None and max_pred_diff <= prediction_tolerance)
            )

        return ReproducibilityVerificationReport(
            check_level=check_level,
            reference_version_id=reference_version_id,
            candidate_version_id=cand_label,
            passed=passed,
            config_equivalent=cfg_eq,
            provenance_equivalent=prov_eq,
            exact_artifact_hash_equal=hash_eq,
            numerical_artifact_max_abs_diff=max_coef_diff,
            max_prediction_abs_diff=max_pred_diff,
            prediction_tolerance=prediction_tolerance,
            details=(
                f"cfg_eq={cfg_eq}, prov_eq={prov_eq}, hash_eq={hash_eq}, "
                f"max_artifact_diff={max_coef_diff:.3e}, max_pred_diff={max_pred_diff}"
            ),
            disclosure=disclosure,
        )

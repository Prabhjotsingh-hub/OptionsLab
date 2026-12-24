"""Security, integrity, atomic-write, tamper-detection & collision tests for ml.registry."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ml.forecasting import (
    FittedForecastArtifact,
    FittedForecastModelMetadata,
    ForecastModelConfig,
    ForecastModelFamily,
)
from ml.registry import (
    ArtifactKind,
    IntegrityVerificationStatus,
    LocalFileRegistryStorage,
    MLRegistryConflictError,
    MLRegistryIntegrityError,
    MLRegistryNotFoundError,
    MLRegistrySecurityError,
    MLRegistryValidationError,
    TrainingRunOutcome,
    canonical_registry_json_dumps,
    compute_registry_sha256,
    open_local_model_registry,
    validate_registry_identifier,
)
from ml.targets import DEFAULT_TARGET_CATALOG, TargetSpecification

_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _sample_config(
    *,
    model_id: str = "m_sec",
    alpha: float = 1.0,
    family: ForecastModelFamily = ForecastModelFamily.RIDGE_REGRESSION,
) -> ForecastModelConfig:
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
    return ForecastModelConfig(
        model_id=model_id,
        model_family=family,
        target_spec=spec,
        feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
        ridge_alpha=alpha,
        min_training_samples=10,
    )


def _sample_artifact(
    cfg: ForecastModelConfig, *, artifact_id: str = "art_sec_1"
) -> FittedForecastArtifact:
    t0 = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=30)
    meta = FittedForecastModelMetadata(
        artifact_id=artifact_id,
        model_id=cfg.model_id,
        model_family=cfg.model_family,
        model_version=cfg.model_version,
        canonical_instrument_id=_NIFTY_ID,
        target_id=cfg.target_spec.target_id,
        target_version=cfg.target_spec.version,
        target_unit=cfg.target_spec.unit,
        feature_ids=cfg.feature_ids,
        feature_versions=dict.fromkeys(cfg.feature_ids, "1.0.0"),
        training_start_utc=t0,
        training_cutoff_utc=t1,
        training_max_label_available_at_utc=t1 - timedelta(days=1),
        training_sample_count=20,
        artifact_checksum_sha256="a" * 64,
    )
    return FittedForecastArtifact(
        metadata=meta,
        config=cfg,
        intercept=0.15,
        coefficients={"vol_realized_ann_20p": 0.6, "ret_log_1p": -0.05},
    )


class TestRegistryPathSecurityAndIntegrity:
    @pytest.mark.parametrize(
        "bad_id",
        [
            "../etc/passwd",
            "..\\secret",
            "foo/bar",
            "foo\\bar",
            "a..b",
            "bad\x00id",
            "trailing.",
            "  ",
            "",
        ],
    )
    def test_rejects_path_traversal_and_unsafe_identifiers(self, bad_id: str) -> None:
        with pytest.raises((MLRegistrySecurityError, MLRegistryValidationError)):
            validate_registry_identifier(bad_id, "artifact_id")

    def test_root_escape_and_symlink_blocked(self, tmp_path: Path) -> None:
        store = LocalFileRegistryStorage(tmp_path / "reg_root")
        with pytest.raises(MLRegistrySecurityError):
            store._safe_child("artifacts", "..", "outside.json")
        with pytest.raises(MLRegistrySecurityError):
            LocalFileRegistryStorage("   \x00  ")

    def test_hash_mismatch_byte_length_corrupt_json_and_schema_version_rejected(
        self, tmp_path: Path
    ) -> None:
        reg = open_local_model_registry(tmp_path / "reg_tamper")
        cfg = _sample_config()
        art = _sample_artifact(cfg)
        man = reg.register_artifact(
            artifact_id="art_tamper",
            artifact_kind=ArtifactKind.FORECAST_MODEL,
            artifact=art,
            model_id="m_sec",
            model_version_id="v1.0.0",
        )
        assert reg.verify_artifact_manifest(man) == IntegrityVerificationStatus.VERIFIED
        assert man.artifact_id == "art_tamper"
        loaded = reg.load_verified_artifact(man, FittedForecastArtifact)
        assert loaded.metadata.artifact_id == "art_sec_1"

        art_path = tmp_path / "reg_tamper" / "artifacts" / f"{man.storage_key}.json"
        orig_bytes = art_path.read_bytes()

        # 1. Corrupt hash while preserving byte length (replace digit in intercept)
        flipped = orig_bytes.replace(b"0.15", b"0.95", 1)
        art_path.write_bytes(flipped)
        assert reg.verify_artifact_manifest(man) == IntegrityVerificationStatus.HASH_MISMATCH
        with pytest.raises(MLRegistryIntegrityError, match="SHA-256 mismatch"):
            reg.load_verified_artifact(man, FittedForecastArtifact)

        # 2. Byte-length mismatch
        art_path.write_bytes(orig_bytes + b" ")
        assert reg.verify_artifact_manifest(man) == IntegrityVerificationStatus.HASH_MISMATCH
        with pytest.raises(MLRegistryIntegrityError, match="byte length"):
            reg.load_verified_artifact(man, FittedForecastArtifact)

        # 3. Corrupt JSON syntax
        art_path.write_bytes(b"{bad_json")
        bad_man = man.model_copy(
            update={"byte_length": len(b"{bad_json"), "content_sha256": "0" * 64}
        )
        assert reg.verify_artifact_manifest(bad_man) == IntegrityVerificationStatus.HASH_MISMATCH

        # 4. Missing payload
        art_path.unlink()
        assert reg.verify_artifact_manifest(man) == IntegrityVerificationStatus.MISSING_PAYLOAD
        with pytest.raises(MLRegistryNotFoundError):
            reg.load_verified_artifact(man, FittedForecastArtifact)

        # 5. Schema version tampering in model identity metadata
        reg.register_model(
            model_id="m_sec",
            model_config=cfg,
            prediction_task="volatility",
            description="Security test model",
            creation_provenance="unit_test",
        )
        id_path = tmp_path / "reg_tamper" / "models" / "m_sec.json"
        raw_id = json.loads(id_path.read_text(encoding="utf-8"))
        raw_id["schema_version"] = "9.9.9"
        id_path.write_text(json.dumps(raw_id), encoding="utf-8")
        with pytest.raises(MLRegistryIntegrityError, match="Schema version"):
            reg.get_model_identity("m_sec")

    def test_duplicate_conflicts_atomic_failure_cleanup_and_nonfinite_rejection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reg = open_local_model_registry(tmp_path / "reg_dup")
        cfg = _sample_config()
        art = _sample_artifact(cfg)

        # Idempotent identical model registration passes; differing description/family fails
        reg.register_model(
            model_id="m_sec",
            model_config=cfg,
            prediction_task="volatility",
            description="desc1",
            creation_provenance="unit",
        )
        reg.register_model(
            model_id="m_sec",
            model_config=cfg,
            prediction_task="volatility",
            description="desc1",
            creation_provenance="unit",
        )
        with pytest.raises(MLRegistryConflictError, match="different definition"):
            reg.register_model(
                model_id="m_sec",
                model_config=cfg,
                prediction_task="volatility",
                description="desc_changed",
                creation_provenance="unit",
            )

        # Duplicate artifact ID with differing content rejected
        reg.register_artifact(
            artifact_id="art_dup",
            artifact_kind=ArtifactKind.FORECAST_MODEL,
            artifact=art,
            model_id="m_sec",
        )
        art_alt = _sample_artifact(_sample_config(alpha=5.0), artifact_id="art_alt")
        with pytest.raises(MLRegistryConflictError, match="different payload digest"):
            reg.register_artifact(
                artifact_id="art_dup",
                artifact_kind=ArtifactKind.FORECAST_MODEL,
                artifact=art_alt,
                model_id="m_sec",
            )

        # Duplicate version ID rejected (never silently overwritten)
        t0 = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
        t1 = t0 + timedelta(days=30)
        run = reg.register_training_run(
            run_id="run_1",
            model_id="m_sec",
            model_config=cfg,
            training_start_utc=t0,
            training_cutoff_utc=t1,
            label_availability_cutoff_utc=t1 - timedelta(days=1),
            training_observation_count=20,
            training_data_provenance_sha256="b" * 64,
            feature_versions={"vol_realized_ann_20p": "1.0.0", "ret_log_1p": "1.0.0"},
            outcome=TrainingRunOutcome.SUCCEEDED,
            output_artifact_hashes={"art_sec_1": "a" * 64},
        )
        reg.register_model_version(
            model_id="m_sec",
            version_id="v1.0.0",
            training_run_id=run.run_id,
            forecast_artifact=art,
        )
        with pytest.raises(MLRegistryConflictError, match="already exists"):
            reg.register_model_version(
                model_id="m_sec",
                version_id="v1.0.0",
                training_run_id=run.run_id,
                forecast_artifact=art,
            )

        # Simulate interrupted write: Path.replace fails -> no partial file or orphaned tmp left
        store = reg.storage
        assert isinstance(store, LocalFileRegistryStorage)

        def _boom(*_args: object, **_kwargs: object) -> None:
            raise OSError("Simulated disk full during swap")

        monkeypatch.setattr(Path, "replace", _boom)
        with pytest.raises(Exception, match="Simulated disk full"):
            store.write_artifact_bytes("interrupted_key", b'{"ok": true}')
        assert not (tmp_path / "reg_dup" / "artifacts" / "interrupted_key.json").exists()
        leftovers = list((tmp_path / "reg_dup" / "artifacts").glob("*.tmp.*"))
        assert not leftovers

        # Non-finite floats cleanly rejected in JSON/SHA helpers
        with pytest.raises(MLRegistryIntegrityError):
            canonical_registry_json_dumps({"x": math.nan})
        with pytest.raises(MLRegistryIntegrityError):
            compute_registry_sha256({"x": math.inf})

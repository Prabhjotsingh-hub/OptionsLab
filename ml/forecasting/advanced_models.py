"""Immutable Pydantic v2 contracts for Phase 11.5 tree ensembles, kernels, & importance."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from core.validators import validate_non_blank_text, validate_utc_timestamp
from ml.features.exceptions import FeatureCalculationError
from ml.features.models import validate_finite_float
from ml.forecasting.enums import FeatureImportanceMethod, ForecastModelFamily
from ml.forecasting.exceptions import ForecastValidationError

__all__ = [
    "MAX_EXACT_KRR_SAMPLES",
    "MAX_TREE_ESTIMATORS",
    "DecisionTreeNodeRecord",
    "DecisionTreeRecord",
    "FeatureImportanceEntry",
    "FeatureImportanceReport",
    "KernelRidgePayload",
    "ModelTimingSummary",
    "TreeEnsemblePayload",
]

MAX_EXACT_KRR_SAMPLES: int = 2_500
MAX_TREE_ESTIMATORS: int = 300


def _adv_text(value: object, field_name: str, *, max_len: int = 256) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise ForecastValidationError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise ForecastValidationError(f"{field_name} exceeds maximum length {max_len}.")
    return cleaned


def _adv_int(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ForecastValidationError(f"{field_name} must be int, not {type(value).__name__}.")
    if value < minimum or value > maximum:
        raise ForecastValidationError(f"{field_name} must lie in [{minimum}, {maximum}].")
    return value


def _adv_float(
    value: object,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    positive: bool = False,
) -> float:
    try:
        out = validate_finite_float(value, field_name, positive=positive)
    except FeatureCalculationError as exc:
        raise ForecastValidationError(str(exc)) from exc
    if min_val is not None and out < min_val:
        raise ForecastValidationError(f"{field_name} ({out}) must be >= {min_val}.")
    if max_val is not None and out > max_val:
        raise ForecastValidationError(f"{field_name} ({out}) must be <= {max_val}.")
    return out


def _adv_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ForecastValidationError(f"{field_name} must be bool.")
    return value


class DecisionTreeNodeRecord(BaseModel):
    """Immutable binary CART node supporting deterministic pure-NumPy inference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_index: int
    feature_index: int | None = None
    threshold: float | None = None
    left_child: int | None = None
    right_child: int | None = None
    value: float
    sample_count: int
    impurity: float = 0.0
    impurity_gain: float = 0.0

    @field_validator("node_index", "left_child", "right_child", mode="before")
    @classmethod
    def _v_idx(cls, value: object, info: Any) -> int | None:
        if value is None:
            return None
        return _adv_int(value, str(info.field_name), minimum=0, maximum=100_000)

    @field_validator("feature_index", mode="before")
    @classmethod
    def _v_fidx(cls, value: object) -> int | None:
        if value is None:
            return None
        return _adv_int(value, "feature_index", minimum=0, maximum=256)

    @field_validator("threshold", "value", mode="before")
    @classmethod
    def _v_vals(cls, value: object, info: Any) -> float | None:
        if value is None:
            return None
        return _adv_float(value, str(info.field_name))

    @field_validator("sample_count", mode="before")
    @classmethod
    def _v_scnt(cls, value: object) -> int:
        return _adv_int(value, "sample_count", minimum=1, maximum=100_000)

    @field_validator("impurity", "impurity_gain", mode="before")
    @classmethod
    def _v_imp(cls, value: object, info: Any) -> float:
        return _adv_float(value, str(info.field_name), min_val=0.0)

    @model_validator(mode="after")
    def _v_node(self) -> DecisionTreeNodeRecord:
        is_leaf = self.left_child is None and self.right_child is None
        if is_leaf:
            if self.feature_index is not None or self.threshold is not None:
                raise ForecastValidationError("Leaf node cannot set feature_index or threshold.")
        else:
            if (
                self.left_child is None
                or self.right_child is None
                or self.feature_index is None
                or self.threshold is None
            ):
                raise ForecastValidationError(
                    "Internal node requires feature_index, threshold, left_child, and right_child."
                )
        return self


class DecisionTreeRecord(BaseModel):
    """Immutable fitted CART tree serialized purely via node records."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nodes: tuple[DecisionTreeNodeRecord, ...]
    feature_importances_raw: tuple[float, ...]
    max_depth_reached: int

    @model_validator(mode="after")
    def _v_tree(self) -> DecisionTreeRecord:
        if not self.nodes:
            raise ForecastValidationError("DecisionTreeRecord requires >= 1 node.")
        for i, node in enumerate(self.nodes):
            if node.node_index != i:
                raise ForecastValidationError("Tree nodes must be indexed sequentially 0..M-1.")
            if node.left_child is not None and (
                node.left_child <= i or node.left_child >= len(self.nodes)
            ):
                raise ForecastValidationError("Invalid left_child topological index.")
            if node.right_child is not None and (
                node.right_child <= i or node.right_child >= len(self.nodes)
            ):
                raise ForecastValidationError("Invalid right_child topological index.")
        return self


class TreeEnsemblePayload(BaseModel):
    """Immutable fitted bagging, ExtraTrees, or GBDT payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trees: tuple[DecisionTreeRecord, ...]
    initial_prediction: float = 0.0
    learning_rate: float = 1.0
    is_additive_boosting: bool = False
    is_binary_classification: bool = False
    effective_n_estimators: int
    early_stopped: bool = False
    oob_or_val_score: float | None = None
    training_impurity_importances: Mapping[str, float] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_validator("training_impurity_importances", mode="before")
    @classmethod
    def _v_imp_map(cls, value: object) -> Mapping[str, float]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise ForecastValidationError("training_impurity_importances must be mapping.")
        return MappingProxyType(
            {
                _adv_text(k, "imp_key", max_len=64): _adv_float(v, f"imp[{k!r}]", min_val=0.0)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )

    @field_serializer("training_impurity_importances")
    def _s_imp_map(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @model_validator(mode="after")
    def _v_ens(self) -> TreeEnsemblePayload:
        if not self.trees or len(self.trees) > MAX_TREE_ESTIMATORS:
            raise ForecastValidationError(f"trees must have 1..{MAX_TREE_ESTIMATORS} estimators.")
        if self.effective_n_estimators != len(self.trees):
            raise ForecastValidationError("effective_n_estimators must equal len(trees).")
        return self


class KernelRidgePayload(BaseModel):
    """Immutable RBF Kernel Ridge dual representation fitted strictly inside training data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    support_vectors_z: tuple[tuple[float, ...], ...]
    dual_weights: tuple[float, ...]
    target_mean: float
    kernel_gamma: float
    ridge_alpha: float
    gram_condition_number: float

    @field_validator("support_vectors_z", mode="before")
    @classmethod
    def _v_sv(cls, value: object) -> tuple[tuple[float, ...], ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise ForecastValidationError("support_vectors_z must be non-empty.")
        if len(value) > MAX_EXACT_KRR_SAMPLES:
            raise ForecastValidationError(
                f"support_vectors_z exceeds MAX_EXACT_KRR_SAMPLES ({MAX_EXACT_KRR_SAMPLES})."
            )
        rows: list[tuple[float, ...]] = []
        for r in value:
            if not isinstance(r, (list, tuple)) or len(r) == 0:
                raise ForecastValidationError("Each support vector row must be non-empty.")
            rows.append(tuple(_adv_float(x, "sv[]") for x in r))
        dim = len(rows[0])
        if any(len(r) != dim for r in rows):
            raise ForecastValidationError("Inconsistent feature dimensions in support_vectors_z.")
        return tuple(rows)

    @field_validator("dual_weights", mode="before")
    @classmethod
    def _v_dw(cls, value: object) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise ForecastValidationError("dual_weights must be non-empty.")
        return tuple(_adv_float(x, "dual_weights[]") for x in value)

    @field_validator("target_mean", mode="before")
    @classmethod
    def _v_tm(cls, value: object) -> float:
        return _adv_float(value, "target_mean")

    @field_validator("kernel_gamma", "ridge_alpha", "gram_condition_number", mode="before")
    @classmethod
    def _v_pos(cls, value: object, info: Any) -> float:
        return _adv_float(value, str(info.field_name), positive=True)

    @model_validator(mode="after")
    def _v_krr_shapes(self) -> KernelRidgePayload:
        if len(self.dual_weights) != len(self.support_vectors_z):
            raise ForecastValidationError("dual_weights length must match support_vectors_z.")
        return self


class FeatureImportanceEntry(BaseModel):
    """Single feature importance row with stability uncertainty and correlation note."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_id: str
    importance_mean: float
    importance_std: float = 0.0
    rank: int

    @field_validator("feature_id", mode="before")
    @classmethod
    def _v_fid(cls, value: object) -> str:
        return _adv_text(value, "feature_id", max_len=64)

    @field_validator("importance_mean", mode="before")
    @classmethod
    def _v_im(cls, value: object) -> float:
        return _adv_float(value, "importance_mean")

    @field_validator("importance_std", mode="before")
    @classmethod
    def _v_is(cls, value: object) -> float:
        return _adv_float(value, "importance_std", min_val=0.0)

    @field_validator("rank", mode="before")
    @classmethod
    def _v_rnk(cls, value: object) -> int:
        return _adv_int(value, "rank", minimum=1, maximum=256)


class FeatureImportanceReport(BaseModel):
    """Provenance-bound importance diagnostics explicitly disclaiming causality."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    artifact_id: str
    method: FeatureImportanceMethod
    fold_index: int | None = None
    evaluation_partition_role: str
    sample_count: int
    n_repeats: int = 1
    metric_name: str
    entries: tuple[FeatureImportanceEntry, ...]
    non_causal_disclosure: str = (
        "Association-based metric sensitivity only; correlated features share importance mass "
        "and rankings MUST NOT be interpreted causally or used to re-tune on the evaluated split."
    )
    computed_at_cutoff_utc: datetime | None = None

    @field_validator(
        "model_id", "artifact_id", "evaluation_partition_role", "metric_name", mode="before"
    )
    @classmethod
    def _v_texts(cls, value: object, info: Any) -> str:
        return _adv_text(value, str(info.field_name), max_len=128)

    @field_validator("method", mode="before")
    @classmethod
    def _v_meth(cls, value: object) -> FeatureImportanceMethod:
        if isinstance(value, FeatureImportanceMethod):
            return value
        cleaned = _adv_text(value, "method", max_len=64).upper()
        try:
            return FeatureImportanceMethod(cleaned)
        except ValueError as exc:
            raise ForecastValidationError(
                f"Unsupported FeatureImportanceMethod: '{value}'."
            ) from exc

    @field_validator("sample_count", "n_repeats", mode="before")
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _adv_int(value, str(info.field_name), minimum=1, maximum=100_000)

    @field_validator("computed_at_cutoff_utc", mode="before")
    @classmethod
    def _v_cut(cls, value: object) -> datetime | None:
        if value is None:
            return None
        try:
            return validate_utc_timestamp(value, "computed_at_cutoff_utc")
        except Exception as exc:
            raise ForecastValidationError(str(exc)) from exc


class ModelTimingSummary(BaseModel):
    """Measured monotonic CPU/wall-clock training and inference latency benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    model_family: ForecastModelFamily
    total_fit_seconds: float
    total_predict_seconds: float
    folds_evaluated: int
    total_oos_predictions: int

    @field_validator("model_id", mode="before")
    @classmethod
    def _v_mid(cls, value: object) -> str:
        return _adv_text(value, "model_id", max_len=128)

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_mf(cls, value: object) -> ForecastModelFamily:
        if isinstance(value, ForecastModelFamily):
            return value
        cleaned = _adv_text(value, "model_family", max_len=64).upper()
        try:
            return ForecastModelFamily(cleaned)
        except ValueError as exc:
            raise ForecastValidationError(f"Unsupported ForecastModelFamily: '{value}'.") from exc

    @field_validator("total_fit_seconds", "total_predict_seconds", mode="before")
    @classmethod
    def _v_secs(cls, value: object, info: Any) -> float:
        return _adv_float(value, str(info.field_name), min_val=0.0)

    @field_validator("folds_evaluated", "total_oos_predictions", mode="before")
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _adv_int(value, str(info.field_name), minimum=0, maximum=1_000_000)

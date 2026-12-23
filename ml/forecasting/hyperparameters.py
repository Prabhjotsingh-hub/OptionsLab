"""Bounded deterministic hyperparameter search spaces and selection schemas."""

from __future__ import annotations

from collections.abc import Mapping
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

from backtesting.validation.models import ParameterCandidateSpec
from ml.forecasting.enums import ForecastModelFamily, HyperparameterMetric
from ml.forecasting.exceptions import ForecastValidationError
from ml.forecasting.models import (
    ForecastModelConfig,
    _freeze_str_map,
    _val_bool,
    _val_enum,
    _val_float,
    _val_int,
    _val_text,
)
from ml.targets.enums import TargetUnit

__all__ = [
    "MAX_HYPERPARAMETER_CANDIDATES",
    "FoldModelSelectionResult",
    "HyperparameterSearchGrid",
    "HyperparameterTrialSummary",
    "build_candidate_complexity_score",
    "default_bounded_search_grid",
    "to_parameter_candidate_spec",
]

MAX_HYPERPARAMETER_CANDIDATES: int = 24


def _metric_higher_is_better(metric: HyperparameterMetric) -> bool:
    return metric == HyperparameterMetric.OOS_R2_VS_ZERO


def _default_metric_for_config(cfg: ForecastModelConfig) -> HyperparameterMetric:
    if cfg.target_spec.unit == TargetUnit.BINARY_CLASS:
        return HyperparameterMetric.LOG_LOSS
    if cfg.target_spec.unit in (
        TargetUnit.ANNUALIZED_VOLATILITY,
        TargetUnit.ANNUALIZED_VARIANCE,
        TargetUnit.LOG_VARIANCE,
    ):
        return HyperparameterMetric.QLIKE
    return HyperparameterMetric.RMSE


def build_candidate_complexity_score(cfg: ForecastModelConfig) -> int:
    """Compute monotonic integer complexity penalty favoring simpler models on ties."""
    fam = cfg.model_family
    if fam in (
        ForecastModelFamily.RIDGE_REGRESSION,
        ForecastModelFamily.REGIME_CONDITIONED_RIDGE,
        ForecastModelFamily.AR1_VOLATILITY,
    ):
        return max(1, round(100.0 / max(cfg.ridge_alpha, 1e-4)))
    if fam == ForecastModelFamily.LOGISTIC_REGRESSION:
        return max(1, round(100.0 / max(cfg.logistic_l2_penalty, 1e-4)))
    if fam == ForecastModelFamily.KERNEL_RIDGE_REGRESSION:
        g_pen = 10 if cfg.kernel_gamma is None else round(min(cfg.kernel_gamma, 100.0) * 10.0)
        a_pen = round(100.0 / max(cfg.kernel_alpha, 1e-4))
        return max(1, a_pen + g_pen)
    if fam in (
        ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
        ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
        ForecastModelFamily.EXTRA_TREES_REGRESSOR,
        ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
        ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
        ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
    ):
        return max(1, cfg.n_estimators * cfg.max_depth + max(0, 20 - cfg.min_samples_leaf))
    return 1


def to_parameter_candidate_spec(
    cfg: ForecastModelConfig,
    *,
    candidate_index: int,
) -> ParameterCandidateSpec:
    """Translate a validated `ForecastModelConfig` into Phase 10.8 `ParameterCandidateSpec`."""
    fam = cfg.model_family
    params: dict[str, str] = {"model_family": fam.value}
    if fam in (
        ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
        ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
        ForecastModelFamily.EXTRA_TREES_REGRESSOR,
        ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
        ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
        ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
    ):
        params.update(
            {
                "n_estimators": str(cfg.n_estimators),
                "max_depth": str(cfg.max_depth),
                "min_samples_leaf": str(cfg.min_samples_leaf),
                "max_features_ratio": repr(cfg.max_features_ratio),
                "learning_rate": repr(cfg.learning_rate),
                "l2_leaf_reg": repr(cfg.l2_leaf_reg),
            }
        )
    elif fam == ForecastModelFamily.KERNEL_RIDGE_REGRESSION:
        params.update(
            {
                "kernel_alpha": repr(cfg.kernel_alpha),
                "kernel_gamma": "median" if cfg.kernel_gamma is None else repr(cfg.kernel_gamma),
            }
        )
    elif fam in (
        ForecastModelFamily.RIDGE_REGRESSION,
        ForecastModelFamily.REGIME_CONDITIONED_RIDGE,
        ForecastModelFamily.AR1_VOLATILITY,
    ):
        params["ridge_alpha"] = repr(cfg.ridge_alpha)
    elif fam == ForecastModelFamily.LOGISTIC_REGRESSION:
        params["logistic_l2_penalty"] = repr(cfg.logistic_l2_penalty)

    return ParameterCandidateSpec(
        candidate_id=f"{cfg.model_id}_cand_{candidate_index:02d}",
        parameters=params,
        complexity_score=build_candidate_complexity_score(cfg),
    )


class HyperparameterSearchGrid(BaseModel):
    """Validated bounded hyperparameter search specification for inner walk-forward selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    search_id: str
    base_config: ForecastModelConfig
    candidates: tuple[ForecastModelConfig, ...]
    selection_metric: HyperparameterMetric
    min_total_samples_for_tuning: int = 50
    max_evaluations_per_validation_window: int = 24

    @field_validator("search_id", mode="before")
    @classmethod
    def _v_sid(cls, value: object) -> str:
        return _val_text(value, "search_id", max_len=128)

    @field_validator("selection_metric", mode="before")
    @classmethod
    def _v_sm(cls, value: object) -> HyperparameterMetric:
        return _val_enum(value, HyperparameterMetric, "selection_metric")

    @field_validator(
        "min_total_samples_for_tuning", "max_evaluations_per_validation_window", mode="before"
    )
    @classmethod
    def _v_ints(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=1, maximum=1_000)

    @model_validator(mode="after")
    def _v_grid(self) -> HyperparameterSearchGrid:
        if not self.candidates:
            raise ForecastValidationError("HyperparameterSearchGrid requires >= 1 candidate.")
        if len(self.candidates) > MAX_HYPERPARAMETER_CANDIDATES:
            raise ForecastValidationError(
                f"Candidate count ({len(self.candidates)}) exceeds "
                f"MAX_HYPERPARAMETER_CANDIDATES ({MAX_HYPERPARAMETER_CANDIDATES})."
            )
        base = self.base_config
        if base.target_spec.unit == TargetUnit.BINARY_CLASS and self.selection_metric not in (
            HyperparameterMetric.LOG_LOSS,
            HyperparameterMetric.BRIER_SCORE,
        ):
            raise ForecastValidationError(
                "Binary classification selection_metric must be LOG_LOSS or BRIER_SCORE."
            )
        if base.target_spec.unit != TargetUnit.BINARY_CLASS and self.selection_metric in (
            HyperparameterMetric.LOG_LOSS,
            HyperparameterMetric.BRIER_SCORE,
        ):
            raise ForecastValidationError(
                f"Regression target cannot use classification metric {self.selection_metric.value}."
            )
        for c in self.candidates:
            if c.model_family != base.model_family:
                raise ForecastValidationError("All grid candidates must share model_family.")
            if (
                c.target_spec.target_id != base.target_spec.target_id
                or c.target_spec.version != base.target_spec.version
            ):
                raise ForecastValidationError("All grid candidates must share target_spec.")
            if c.feature_ids != base.feature_ids:
                raise ForecastValidationError("All grid candidates must share feature_ids.")
            if c.regime_conditioning_mode != base.regime_conditioning_mode:
                raise ForecastValidationError(
                    "All grid candidates must share regime_conditioning_mode."
                )
        return self


class HyperparameterTrialSummary(BaseModel):
    """Recorded trial performance strictly on inner validation folds (never test or holdout)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    complexity_score: int
    mean_validation_score: float
    total_validation_observations: int
    parameters: Mapping[str, str] = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("candidate_id", mode="before")
    @classmethod
    def _v_cid(cls, value: object) -> str:
        return _val_text(value, "candidate_id", max_len=128)

    @field_validator("complexity_score", "total_validation_observations", mode="before")
    @classmethod
    def _v_ints(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=0, maximum=1_000_000)

    @field_validator("mean_validation_score", mode="before")
    @classmethod
    def _v_sc(cls, value: object) -> float:
        return _val_float(value, "mean_validation_score")

    @field_validator("parameters", mode="before")
    @classmethod
    def _v_pm(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "parameters")

    @field_serializer("parameters")
    def _s_pm(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)


class FoldModelSelectionResult(BaseModel):
    """Chronological inner-fold hyperparameter selection audit result for one outer fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_index: int
    model_id: str
    model_family: ForecastModelFamily
    selection_id: str
    selection_metric: HyperparameterMetric
    higher_is_better: bool
    tuning_deferred: bool = False
    deferral_reason: str | None = None
    selected_candidate_id: str
    selected_config: ForecastModelConfig
    inner_fold_count: int
    trials: tuple[HyperparameterTrialSummary, ...] = ()
    selection_sha256: str

    @field_validator("fold_index", "inner_fold_count", mode="before")
    @classmethod
    def _v_ints(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=0, maximum=10_000)

    @field_validator("model_id", "selection_id", "selected_candidate_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("tuning_deferred", mode="before")
    @classmethod
    def _v_td(cls, value: object) -> bool:
        return _val_bool(value, "tuning_deferred")


def default_bounded_search_grid(
    base_config: ForecastModelConfig,
    *,
    search_id: str | None = None,
    selection_metric: HyperparameterMetric | None = None,
) -> HyperparameterSearchGrid:
    """Create a small, defensively regularized hyperparameter grid for a model family."""
    fam = base_config.model_family
    metric = selection_metric or _default_metric_for_config(base_config)
    sid = search_id or f"grid_{base_config.model_id}"
    cands: list[ForecastModelConfig] = []

    if fam in (
        ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
        ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
    ):
        for max_d in (2, 3):
            for lr in (0.05, 0.12):
                for l2 in (1.0, 5.0):
                    cands.append(
                        base_config.model_copy(
                            update={"max_depth": max_d, "learning_rate": lr, "l2_leaf_reg": l2}
                        )
                    )
    elif fam in (
        ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
        ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
        ForecastModelFamily.EXTRA_TREES_REGRESSOR,
        ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
    ):
        for max_d in (3, 5):
            for min_leaf in (3, 6):
                cands.append(
                    base_config.model_copy(
                        update={
                            "max_depth": max_d,
                            "min_samples_leaf": min_leaf,
                            "min_samples_split": max(base_config.min_samples_split, 2 * min_leaf),
                        }
                    )
                )
    elif fam == ForecastModelFamily.KERNEL_RIDGE_REGRESSION:
        for alpha in (0.5, 2.5, 10.0):
            for gamma in (None, 0.25):
                cands.append(
                    base_config.model_copy(update={"kernel_alpha": alpha, "kernel_gamma": gamma})
                )
    elif fam in (
        ForecastModelFamily.RIDGE_REGRESSION,
        ForecastModelFamily.REGIME_CONDITIONED_RIDGE,
        ForecastModelFamily.AR1_VOLATILITY,
    ):
        for alpha in (0.5, 2.0, 10.0):
            cands.append(base_config.model_copy(update={"ridge_alpha": alpha}))
    elif fam == ForecastModelFamily.LOGISTIC_REGRESSION:
        for l2p in (0.5, 2.0, 10.0):
            cands.append(base_config.model_copy(update={"logistic_l2_penalty": l2p}))
    else:
        cands.append(base_config)

    return HyperparameterSearchGrid(
        search_id=sid,
        base_config=base_config,
        candidates=tuple(cands),
        selection_metric=metric,
    )

"""Deterministic pure-NumPy tree ensembles (Random Forest, ExtraTrees, GBDT)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ml.features.models import FeatureVector, validate_finite_float
from ml.forecasting.advanced_models import (
    DecisionTreeNodeRecord,
    DecisionTreeRecord,
    TreeEnsemblePayload,
)
from ml.forecasting.baselines import (
    extract_valid_training_arrays,
    validate_inference_compatibility,
)
from ml.forecasting.enums import (
    ForecastModelFamily,
    ForecastStatus,
    RegimeConditioningMode,
)
from ml.forecasting.exceptions import (
    ForecastCausalityError,
    ForecastFitError,
    ForecastInferenceError,
    ForecastValidationError,
)
from ml.forecasting.models import (
    MAX_FORECAST_FEATURES,
    AlignedTrainingSample,
    FittedForecastArtifact,
    FittedForecastModelMetadata,
    ForecastModelConfig,
    ForecastOutput,
    ForecastProvenance,
    ForecastSeries,
)
from ml.forecasting.provenance import compute_forecast_sha256
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.regimes.exceptions import RegimeCausalityError, RegimeFitError, RegimeValidationError
from ml.regimes.features import apply_preprocessing, fit_preprocessing_artifact
from ml.regimes.models import RegimeInferenceResult
from ml.targets.enums import TargetFamily, TargetUnit

__all__ = [
    "fit_tree_ensemble",
    "predict_tree_ensemble_series",
    "predict_tree_ensemble_step",
]

_TREE_FAMILIES = frozenset(
    {
        ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
        ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
        ForecastModelFamily.EXTRA_TREES_REGRESSOR,
        ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
        ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
        ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
    }
)
_CLASSIFIER_TREE_FAMILIES = frozenset(
    {
        ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
        ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
        ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
    }
)
_BOOSTING_FAMILIES = frozenset(
    {
        ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
        ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
    }
)
_EXTRA_FAMILIES = frozenset(
    {
        ForecastModelFamily.EXTRA_TREES_REGRESSOR,
        ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
    }
)


def _stable_sigmoid_scalar(eta: float) -> float:
    clipped = min(max(eta, -500.0), 500.0)
    if clipped >= 0.0:
        return 1.0 / (1.0 + math.exp(-clipped))
    exp_x = math.exp(clipped)
    return exp_x / (1.0 + exp_x)


def _stable_sigmoid_arr(eta: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(eta, -500.0, 500.0)
    out = np.empty_like(clipped, dtype=np.float64)
    pos = clipped >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-clipped[pos]))
    exp_neg = np.exp(clipped[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _apply_vol_floor_if_needed(
    raw_val: float,
    *,
    target_family: TargetFamily,
    target_unit: TargetUnit,
    variance_floor: float,
) -> float:
    if target_family == TargetFamily.FWD_REALIZED_VOL:
        if target_unit == TargetUnit.ANNUALIZED_VOLATILITY:
            return max(raw_val, math.sqrt(variance_floor))
        if target_unit == TargetUnit.ANNUALIZED_VARIANCE:
            return max(raw_val, variance_floor)
        if target_unit == TargetUnit.LOG_VARIANCE:
            return max(raw_val, math.log(variance_floor))
    return raw_val


def _best_cart_split(
    x_mat: NDArray[np.float64],
    y_target: NDArray[np.float64],
    weights: NDArray[np.float64],
    indices: NDArray[np.int64],
    feat_candidates: NDArray[np.int64],
    *,
    min_samples_leaf: int,
    l2_reg: float,
    extra_random_splits: bool,
    rng: np.random.Generator,
) -> tuple[int, float, float, NDArray[np.int64], NDArray[np.int64]] | None:
    y_sub = y_target[indices]
    w_sub = weights[indices]
    w_tot = float(np.sum(w_sub))
    if w_tot <= 0.0:
        return None
    s_tot = float(np.dot(w_sub, y_sub))
    mean_sub = s_tot / w_tot
    parent_var_energy = float(np.dot(w_sub, (y_sub - mean_sub) ** 2))
    parent_score = (s_tot * s_tot) / (w_tot + l2_reg)

    best_gain = 1e-12 * max(parent_score, parent_var_energy, 1e-18)
    best_feat = -1
    best_thresh = 0.0
    best_left: NDArray[np.int64] = np.empty(0, dtype=np.int64)
    best_right: NDArray[np.int64] = np.empty(0, dtype=np.int64)

    for j_raw in feat_candidates:
        j = int(j_raw)
        col = x_mat[indices, j]
        if extra_random_splits:
            c_min = float(np.min(col))
            c_max = float(np.max(col))
            if c_max <= c_min + 1e-12:
                continue
            thresh = float(rng.uniform(c_min, c_max))
            mask = col <= thresh
            left_cnt = int(np.sum(mask))
            right_cnt = len(indices) - left_cnt
            if left_cnt < min_samples_leaf or right_cnt < min_samples_leaf:
                continue
            w_l = float(np.sum(w_sub[mask]))
            w_r = w_tot - w_l
            if w_l <= 0.0 or w_r <= 0.0:
                continue
            s_l = float(np.dot(w_sub[mask], y_sub[mask]))
            s_r = s_tot - s_l
            gain = 0.5 * (
                (s_l * s_l) / (w_l + l2_reg) + (s_r * s_r) / (w_r + l2_reg) - parent_score
            )
            if gain > best_gain:
                best_gain = gain
                best_feat = j
                best_thresh = thresh
                best_left = indices[mask]
                best_right = indices[~mask]
            continue

        order = np.argsort(col, kind="mergesort")
        c_ord = col[order]
        if c_ord[-1] <= c_ord[0] + 1e-12:
            continue
        w_ord = w_sub[order]
        wy_ord = w_ord * y_sub[order]

        w_cum = np.cumsum(w_ord)
        wy_cum = np.cumsum(wy_ord)

        # Valid cut points k where left size = k+1 >= min_samples_leaf and right >= min_samples_leaf
        lo = min_samples_leaf - 1
        hi = len(indices) - min_samples_leaf
        if hi <= lo:
            continue
        diffs = c_ord[lo + 1 : hi + 1] - c_ord[lo:hi]
        valid_cuts = np.nonzero(diffs > 1e-12)[0]
        if valid_cuts.size == 0:
            continue
        cut_idx = lo + valid_cuts

        w_l_arr = w_cum[cut_idx]
        w_r_arr = w_tot - w_l_arr
        ok_w = (w_l_arr > 0.0) & (w_r_arr > 0.0)
        if not np.any(ok_w):
            continue
        cut_idx = cut_idx[ok_w]
        w_l_arr = w_l_arr[ok_w]
        w_r_arr = w_r_arr[ok_w]

        s_l_arr = wy_cum[cut_idx]
        s_r_arr = s_tot - s_l_arr
        gains = 0.5 * (
            (s_l_arr * s_l_arr) / (w_l_arr + l2_reg)
            + (s_r_arr * s_r_arr) / (w_r_arr + l2_reg)
            - parent_score
        )
        local_best = int(np.argmax(gains))
        max_gain = float(gains[local_best])
        if max_gain > best_gain:
            best_pos = int(cut_idx[local_best])
            best_gain = max_gain
            best_feat = j
            best_thresh = 0.5 * float(c_ord[best_pos] + c_ord[best_pos + 1])
            best_left = indices[order[: best_pos + 1]]
            best_right = indices[order[best_pos + 1 :]]

    if best_feat < 0:
        return None
    return best_feat, best_thresh, best_gain, best_left, best_right


def _fit_single_cart_tree(
    x_mat: NDArray[np.float64],
    y_target: NDArray[np.float64],
    weights: NDArray[np.float64],
    root_indices: NDArray[np.int64],
    *,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features_ratio: float,
    l2_reg: float,
    extra_random_splits: bool,
    rng: np.random.Generator,
    hessian_weights: NDArray[np.float64] | None = None,
) -> DecisionTreeRecord:
    d = x_mat.shape[1]
    m_try = max(1, min(d, math.ceil(max_features_ratio * float(d))))
    all_feats = np.arange(d, dtype=np.int64)
    feat_imps = np.zeros(d, dtype=np.float64)

    # Pre-allocate DFS stack with placeholder slots for exact topological index ordering
    raw_slots: list[dict[str, Any]] = []

    def _leaf_value(node_idx: NDArray[np.int64]) -> float:
        w_n = weights[node_idx]
        if hessian_weights is not None:
            num = float(np.dot(w_n, y_target[node_idx]))
            den = float(np.dot(w_n, hessian_weights[node_idx])) + l2_reg
            step = num / max(den, 1e-12)
            return min(max(step, -10.0), 10.0)
        w_sum = float(np.sum(w_n))
        return float(np.dot(w_n, y_target[node_idx])) / max(w_sum + l2_reg, 1e-12)

    def _node_impurity(node_idx: NDArray[np.int64]) -> float:
        w_n = weights[node_idx]
        w_s = float(np.sum(w_n))
        if w_s <= 0.0:
            return 0.0
        y_n = y_target[node_idx]
        mu = float(np.dot(w_n, y_n)) / w_s
        return max(0.0, float(np.dot(w_n, (y_n - mu) ** 2)) / w_s)

    max_reached = 0

    def _build(node_idx: NDArray[np.int64], depth: int) -> int:
        nonlocal max_reached
        max_reached = max(max_reached, depth)
        slot_id = len(raw_slots)
        raw_slots.append({})

        n_cnt = len(node_idx)
        val = _leaf_value(node_idx)
        imp = _node_impurity(node_idx)

        can_split = (
            depth < max_depth and n_cnt >= min_samples_split and imp > 1e-14 * max(val * val, 1e-18)
        )
        split_res = None
        if can_split:
            cand_feats = (
                all_feats
                if m_try == d
                else np.sort(rng.choice(all_feats, size=m_try, replace=False))
            )
            split_res = _best_cart_split(
                x_mat,
                y_target,
                weights,
                node_idx,
                cand_feats,
                min_samples_leaf=min_samples_leaf,
                l2_reg=l2_reg,
                extra_random_splits=extra_random_splits,
                rng=rng,
            )

        if split_res is None:
            raw_slots[slot_id] = {
                "node_index": slot_id,
                "feature_index": None,
                "threshold": None,
                "left_child": None,
                "right_child": None,
                "value": val,
                "sample_count": n_cnt,
                "impurity": imp,
                "impurity_gain": 0.0,
            }
            return slot_id

        feat_j, thresh, gain, left_idx, right_idx = split_res
        feat_imps[feat_j] += max(0.0, gain)
        left_slot = _build(left_idx, depth + 1)
        right_slot = _build(right_idx, depth + 1)
        raw_slots[slot_id] = {
            "node_index": slot_id,
            "feature_index": feat_j,
            "threshold": thresh,
            "left_child": left_slot,
            "right_child": right_slot,
            "value": val,
            "sample_count": n_cnt,
            "impurity": imp,
            "impurity_gain": gain,
        }
        return slot_id

    _build(root_indices, 0)
    total_imp = float(np.sum(feat_imps))
    norm_imps = (feat_imps / total_imp) if total_imp > 0.0 else feat_imps
    nodes = tuple(DecisionTreeNodeRecord(**slot) for slot in raw_slots)
    return DecisionTreeRecord(
        nodes=nodes,
        feature_importances_raw=tuple(float(v) for v in norm_imps),
        max_depth_reached=max_reached,
    )


def _predict_single_tree_row(tree: DecisionTreeRecord, x_row: NDArray[np.float64]) -> float:
    idx = 0
    nodes = tree.nodes
    while True:
        node = nodes[idx]
        if node.left_child is None or node.right_child is None or node.feature_index is None:
            return node.value
        assert node.threshold is not None
        idx = (
            node.left_child
            if float(x_row[node.feature_index]) <= node.threshold
            else node.right_child
        )


def _predict_tree_matrix(
    tree: DecisionTreeRecord, x_mat: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.asarray(
        [_predict_single_tree_row(tree, x_mat[i]) for i in range(x_mat.shape[0])],
        dtype=np.float64,
    )


def _fit_bagged_or_extra_ensemble(
    x_mat: NDArray[np.float64],
    y_vec: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    feature_ids: Sequence[str],
    n_estimators: int,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features_ratio: float,
    subsample_ratio: float,
    extra_random_splits: bool,
    is_classifier: bool,
    rng: np.random.Generator,
) -> TreeEnsemblePayload:
    n, d = x_mat.shape
    w_clean = weights / max(float(np.sum(weights)), 1e-12) * float(n)
    active_idx = np.nonzero(weights > 0.0)[0].astype(np.int64)
    if active_idx.size < 2:
        raise ForecastFitError("Tree ensemble requires >= 2 active positive-weight training rows.")

    prob_draws = weights[active_idx] / float(np.sum(weights[active_idx]))
    n_draw = max(2, min(int(active_idx.size), math.ceil(subsample_ratio * float(active_idx.size))))

    trees: list[DecisionTreeRecord] = []
    imp_acc = np.zeros(d, dtype=np.float64)

    w_uniform = np.ones_like(w_clean)
    for _ in range(n_estimators):
        if extra_random_splits and subsample_ratio >= 0.999:
            boot_idx = active_idx
            tree_weights = w_clean
        else:
            boot_idx = rng.choice(active_idx, size=n_draw, replace=True, p=prob_draws).astype(
                np.int64
            )
            tree_weights = w_uniform
        tree = _fit_single_cart_tree(
            x_mat,
            y_vec,
            tree_weights,
            boot_idx,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features_ratio=max_features_ratio,
            l2_reg=0.0,
            extra_random_splits=extra_random_splits,
            rng=rng,
        )
        trees.append(tree)
        imp_acc += np.asarray(tree.feature_importances_raw, dtype=np.float64)

    imp_tot = float(np.sum(imp_acc))
    norm_imp = (imp_acc / imp_tot) if imp_tot > 0.0 else imp_acc
    imp_map = {feature_ids[j]: float(norm_imp[j]) for j in range(d)}
    return TreeEnsemblePayload(
        trees=tuple(trees),
        initial_prediction=0.0,
        learning_rate=1.0,
        is_additive_boosting=False,
        is_binary_classification=is_classifier,
        effective_n_estimators=len(trees),
        early_stopped=False,
        oob_or_val_score=None,
        training_impurity_importances=imp_map,
    )


def _fit_gbdt_ensemble(
    x_mat: NDArray[np.float64],
    y_vec: NDArray[np.float64],
    weights: NDArray[np.float64],
    sample_issue_ts: Sequence[datetime],
    sample_label_ts: Sequence[datetime],
    *,
    feature_ids: Sequence[str],
    n_estimators: int,
    max_depth: int,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features_ratio: float,
    learning_rate: float,
    subsample_ratio: float,
    l2_leaf_reg: float,
    early_stopping_val_fraction: float,
    early_stopping_patience: int,
    is_classifier: bool,
    rng: np.random.Generator,
) -> TreeEnsemblePayload:
    n, d = x_mat.shape
    w_pos = weights > 0.0
    if int(np.sum(w_pos)) < 2:
        raise ForecastFitError("GBDT requires >= 2 active positive-weight training rows.")

    # Optional causal chronological trailing-validation split strictly inside D_train
    tr_end = n
    val_start: int | None = None
    if early_stopping_val_fraction > 0.0 and n >= 30:
        n_val = max(6, math.floor(early_stopping_val_fraction * float(n)))
        cand_val_start = n - n_val
        first_val_issue = sample_issue_ts[cand_val_start]
        # Purge overlapping training labels against first_val_issue cleanly inside D_train!
        pure_tr_end = 0
        while pure_tr_end < cand_val_start and sample_label_ts[pure_tr_end] <= first_val_issue:
            pure_tr_end += 1
        if (
            pure_tr_end >= 12
            and (n - cand_val_start) >= 6
            and float(np.sum(weights[:pure_tr_end] > 0.0)) >= 10.0
            and float(np.sum(weights[cand_val_start:] > 0.0)) >= 4.0
        ):
            y_sub_tr = y_vec[:pure_tr_end]
            w_sub_tr = weights[:pure_tr_end]
            pos_cls_ok = not is_classifier or (
                np.any((y_sub_tr == 1.0) & (w_sub_tr > 0.0))
                and np.any((y_sub_tr == 0.0) & (w_sub_tr > 0.0))
            )
            if pos_cls_ok:
                tr_end = pure_tr_end
                val_start = cand_val_start

    x_tr = x_mat[:tr_end]
    y_tr = y_vec[:tr_end]
    w_tr = weights[:tr_end]
    if is_classifier:
        pos_w = float(np.sum(w_tr * y_tr))
        tot_w = max(float(np.sum(w_tr)), 1e-12)
        p0 = min(max(pos_w / tot_w, 1e-6), 1.0 - 1e-6)
        if not np.any(y_tr == 1.0) or not np.any(y_tr == 0.0):
            raise ForecastFitError(
                "GBDT classifier requires both classes 0.0 and 1.0 in training fit."
            )
        f0 = math.log(p0 / (1.0 - p0))
    else:
        tot_w = max(float(np.sum(w_tr)), 1e-12)
        f0 = float(np.dot(w_tr, y_tr)) / tot_w

    f_tr = np.full(tr_end, f0, dtype=np.float64)
    f_val = np.full(n - val_start, f0, dtype=np.float64) if val_start is not None else None
    active_tr = np.nonzero(w_tr > 0.0)[0].astype(np.int64)
    n_sub = max(2, min(int(active_tr.size), math.ceil(subsample_ratio * float(active_tr.size))))

    trees: list[DecisionTreeRecord] = []
    imp_acc = np.zeros(d, dtype=np.float64)
    best_val_loss = math.inf
    best_count = n_estimators
    no_improve = 0
    early_stopped = False

    def _val_metric(
        pred_raw: NDArray[np.float64], y_v: NDArray[np.float64], w_v: NDArray[np.float64]
    ) -> float:
        w_sum = max(float(np.sum(w_v)), 1e-12)
        if is_classifier:
            p_v = np.clip(_stable_sigmoid_arr(pred_raw), 1e-15, 1.0 - 1e-15)
            nll = -(y_v * np.log(p_v) + (1.0 - y_v) * np.log(1.0 - p_v))
            return float(np.dot(w_v, nll)) / w_sum
        err = pred_raw - y_v
        return float(np.dot(w_v, err * err)) / w_sum

    for m in range(n_estimators):
        if is_classifier:
            p_cur = _stable_sigmoid_arr(f_tr)
            pseudo_r = y_tr - p_cur
            hess_tr = np.maximum(p_cur * (1.0 - p_cur), 1e-12)
        else:
            pseudo_r = y_tr - f_tr
            hess_tr = None

        sub_idx = (
            active_tr
            if subsample_ratio >= 0.999
            else np.sort(rng.choice(active_tr, size=n_sub, replace=False)).astype(np.int64)
        )
        tree = _fit_single_cart_tree(
            x_tr,
            pseudo_r,
            w_tr,
            sub_idx,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features_ratio=max_features_ratio,
            l2_reg=l2_leaf_reg,
            extra_random_splits=False,
            rng=rng,
            hessian_weights=hess_tr,
        )
        trees.append(tree)
        imp_acc += np.asarray(tree.feature_importances_raw, dtype=np.float64)
        f_tr += learning_rate * _predict_tree_matrix(tree, x_tr)

        if f_val is not None and val_start is not None:
            f_val += learning_rate * _predict_tree_matrix(tree, x_mat[val_start:])
            v_loss = _val_metric(f_val, y_vec[val_start:], weights[val_start:])
            if v_loss < best_val_loss - 1e-12:
                best_val_loss = v_loss
                best_count = m + 1
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= early_stopping_patience:
                    early_stopped = True
                    trees = trees[:best_count]
                    break

    if val_start is not None and not early_stopped and best_count < len(trees):
        trees = trees[:best_count]
        early_stopped = True

    imp_acc = np.zeros(d, dtype=np.float64)
    for t in trees:
        imp_acc += np.asarray(t.feature_importances_raw, dtype=np.float64)
    imp_tot = float(np.sum(imp_acc))
    norm_imp = (imp_acc / imp_tot) if imp_tot > 0.0 else imp_acc
    imp_map = {feature_ids[j]: float(norm_imp[j]) for j in range(d)}
    return TreeEnsemblePayload(
        trees=tuple(trees),
        initial_prediction=f0,
        learning_rate=learning_rate,
        is_additive_boosting=True,
        is_binary_classification=is_classifier,
        effective_n_estimators=len(trees),
        early_stopped=early_stopped,
        oob_or_val_score=best_val_loss if math.isfinite(best_val_loss) else None,
        training_impurity_importances=imp_map,
    )


def _predict_tree_payload_row(
    payload: TreeEnsemblePayload,
    z_row: NDArray[np.float64],
    *,
    target_family: TargetFamily,
    target_unit: TargetUnit,
    variance_floor: float,
) -> float:
    preds = [_predict_single_tree_row(t, z_row) for t in payload.trees]
    if payload.is_additive_boosting:
        score = payload.initial_prediction + payload.learning_rate * float(sum(preds))
        if payload.is_binary_classification:
            p = _stable_sigmoid_scalar(score)
            return min(max(p, 1e-6), 1.0 - 1e-6)
        return _apply_vol_floor_if_needed(
            score,
            target_family=target_family,
            target_unit=target_unit,
            variance_floor=variance_floor,
        )
    avg = float(sum(preds)) / float(len(preds))
    if payload.is_binary_classification:
        return min(max(avg, 1e-6), 1.0 - 1e-6)
    return _apply_vol_floor_if_needed(
        avg,
        target_family=target_family,
        target_unit=target_unit,
        variance_floor=variance_floor,
    )


def fit_tree_ensemble(
    training_samples: Sequence[AlignedTrainingSample],
    *,
    config: ForecastModelConfig,
    training_cutoff_utc: datetime | None = None,
) -> FittedForecastArtifact:
    """Fit deterministic Random Forest, ExtraTrees, or GBDT strictly inside training split."""
    fam = config.model_family
    if fam not in _TREE_FAMILIES:
        raise ForecastValidationError(f"Unsupported tree ensemble family {fam.value}.")
    is_clf = fam in _CLASSIFIER_TREE_FAMILIES
    if is_clf and config.target_spec.unit != TargetUnit.BINARY_CLASS:
        raise ForecastValidationError(f"{fam.value} requires BINARY_CLASS target.")
    if not is_clf and config.target_spec.unit == TargetUnit.BINARY_CLASS:
        raise ForecastValidationError(f"{fam.value} is regression and rejects BINARY_CLASS.")

    x_mat, y_vec, fvers, t_start, t_cut, max_lbl, fp = extract_valid_training_arrays(
        training_samples,
        feature_ids=config.feature_ids,
        target_unit=config.target_spec.unit,
        target_id=config.target_spec.target_id,
        target_version=config.target_spec.version,
        min_samples=config.min_training_samples,
        training_cutoff_utc=training_cutoff_utc,
    )

    pre_art = None
    if config.use_feature_scaling:
        try:
            pre_art = fit_preprocessing_artifact(
                [s.feature_vector for s in training_samples],
                feature_ids=config.feature_ids,
                training_start_utc=t_start,
                training_end_utc=t_cut,
                max_features=MAX_FORECAST_FEATURES,
            )
            z_mat = apply_preprocessing(x_mat, pre_art)
        except RegimeCausalityError as exc:
            raise ForecastCausalityError(str(exc)) from exc
        except (RegimeFitError, RegimeValidationError) as exc:
            raise ForecastFitError(f"Tree feature preprocessing failed: {exc}") from exc
    else:
        z_mat = x_mat

    if is_clf and (
        not np.all(np.isin(y_vec, [0.0, 1.0]))
        or not np.any(y_vec == 1.0)
        or not np.any(y_vec == 0.0)
    ):
        raise ForecastFitError(
            f"{fam.value} requires both classes 0.0 and 1.0 in training partition."
        )

    rng = np.random.Generator(np.random.PCG64(config.random_seed))
    issue_times = [s.target_observation.issue_timestamp_utc for s in training_samples]
    label_times = [
        s.target_observation.label_available_at_utc or s.target_observation.issue_timestamp_utc
        for s in training_samples
    ]
    n_rows = z_mat.shape[0]
    ones_w = np.ones(n_rows, dtype=np.float64)

    def _fit_for_weights(w_arr: NDArray[np.float64], seed_offset: int) -> TreeEnsemblePayload:
        sub_rng = np.random.Generator(np.random.PCG64(config.random_seed + seed_offset))
        if fam in _BOOSTING_FAMILIES:
            return _fit_gbdt_ensemble(
                z_mat,
                y_vec,
                w_arr,
                issue_times,
                label_times,
                feature_ids=config.feature_ids,
                n_estimators=config.n_estimators,
                max_depth=config.max_depth,
                min_samples_split=config.min_samples_split,
                min_samples_leaf=config.min_samples_leaf,
                max_features_ratio=config.max_features_ratio,
                learning_rate=config.learning_rate,
                subsample_ratio=config.subsample_ratio,
                l2_leaf_reg=config.l2_leaf_reg,
                early_stopping_val_fraction=config.early_stopping_validation_fraction,
                early_stopping_patience=config.early_stopping_patience,
                is_classifier=is_clf,
                rng=sub_rng,
            )
        return _fit_bagged_or_extra_ensemble(
            z_mat,
            y_vec,
            w_arr,
            feature_ids=config.feature_ids,
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            min_samples_split=config.min_samples_split,
            min_samples_leaf=config.min_samples_leaf,
            max_features_ratio=config.max_features_ratio,
            subsample_ratio=config.subsample_ratio,
            extra_random_splits=fam in _EXTRA_FAMILIES,
            is_classifier=is_clf,
            rng=sub_rng,
        )

    base_payload = _fit_for_weights(ones_w, 0)
    del rng  # Deterministic per-fit sub_rng avoids state drift

    # Optional causal regime-conditioned specialized tree ensembles + pooled fallback
    regime_payloads: dict[str, TreeEnsemblePayload] = {}
    regime_fallbacks: dict[str, bool] = {}
    regime_art_id: str | None = None
    if config.regime_conditioning_mode != RegimeConditioningMode.NONE:
        valid_regs: list[tuple[int, RegimeInferenceResult]] = []
        reg_art_ids: set[str] = set()
        for idx, s in enumerate(training_samples):
            rr = s.regime_result
            if rr is None:
                continue
            if not rr.is_forward_filtered:
                raise ForecastCausalityError("Tree regime conditioning forbids smoothed regimes.")
            if rr.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN):
                valid_regs.append((idx, rr))
                reg_art_ids.add(rr.artifact_id)
        if len(reg_art_ids) > 1:
            raise ForecastValidationError(
                f"Inconsistent regime artifacts in tree training: {sorted(reg_art_ids)}."
            )
        regime_art_id = next(iter(reg_art_ids), None)
        all_lbls = sorted(
            {
                lbl
                for _, rr in valid_regs
                if rr.probability_vector is not None
                for lbl in rr.probability_vector.canonical_labels
            },
            key=lambda x: x.value,
        )
        for k_i, lbl in enumerate(all_lbls, start=1):
            w_arr = np.zeros(n_rows, dtype=np.float64)
            for idx, rr in valid_regs:
                pv = rr.probability_vector
                assert pv is not None
                if config.regime_conditioning_mode == RegimeConditioningMode.PROBABILISTIC_MIXTURES:
                    w_arr[idx] = pv.probabilities[pv.canonical_labels.index(lbl)]
                elif rr.canonical_label == lbl and not (
                    config.fallback_on_uncertain_regime and rr.is_uncertain
                ):
                    w_arr[idx] = 1.0
            eff_w = float(np.sum(w_arr))
            pos_cls_ok = not is_clf or (
                np.any((w_arr > 0.0) & (y_vec == 1.0)) and np.any((w_arr > 0.0) & (y_vec == 0.0))
            )
            if eff_w < config.min_regime_effective_weight or not pos_cls_ok:
                regime_payloads[lbl.value] = base_payload
                regime_fallbacks[lbl.value] = True
            else:
                regime_payloads[lbl.value] = _fit_for_weights(w_arr, k_i * 1009)
                regime_fallbacks[lbl.value] = False

    diag: dict[str, float] = {
        "train_target_mean": float(np.mean(y_vec)),
        "effective_n_estimators": float(base_payload.effective_n_estimators),
        "early_stopped": 1.0 if base_payload.early_stopped else 0.0,
    }
    if base_payload.oob_or_val_score is not None:
        diag["internal_val_score"] = base_payload.oob_or_val_score

    chk = compute_forecast_sha256(
        {
            "cfg": config.model_dump(mode="json"),
            "fp": fp,
            "tree_cnt": base_payload.effective_n_estimators,
            "imp": dict(base_payload.training_impurity_importances),
            "reg": {k: v.effective_n_estimators for k, v in regime_payloads.items()},
        }
    )
    art_id = f"fc_{fam.value.lower()}_{chk[:16]}"
    meta = FittedForecastModelMetadata(
        artifact_id=art_id,
        model_id=config.model_id,
        model_family=fam,
        model_version=config.model_version,
        canonical_instrument_id=training_samples[0].feature_vector.canonical_instrument_id,
        target_id=config.target_spec.target_id,
        target_version=config.target_spec.version,
        target_unit=config.target_spec.unit,
        feature_ids=config.feature_ids,
        feature_versions=fvers,
        training_start_utc=t_start,
        training_cutoff_utc=t_cut,
        training_max_label_available_at_utc=max_lbl,
        training_sample_count=int(y_vec.size),
        preprocessing_artifact_id=pre_art.artifact_id if pre_art is not None else None,
        regime_model_artifact_id=regime_art_id,
        training_diagnostics=diag,
        artifact_checksum_sha256=chk,
    )
    return FittedForecastArtifact(
        metadata=meta,
        config=config,
        preprocessing=pre_art,
        intercept=base_payload.initial_prediction,
        coefficients=base_payload.training_impurity_importances,
        regime_fallback_flags=regime_fallbacks,
        tree_payload=base_payload,
        regime_tree_payloads=regime_payloads,
    )


def predict_tree_ensemble_step(
    artifact: FittedForecastArtifact,
    feature_vector: FeatureVector,
    *,
    regime_result: RegimeInferenceResult | None = None,
    issue_timestamp_utc: datetime | None = None,
    enforce_causal_training_boundary: bool = True,
) -> ForecastOutput:
    """Emit causal point-in-time prediction from fitted RF, ExtraTrees, or GBDT artifact."""
    fam = artifact.metadata.model_family
    if fam not in _TREE_FAMILIES or artifact.tree_payload is None:
        raise ForecastValidationError("predict_tree_ensemble_step requires fitted tree artifact.")

    issue_ts, feat_avail, fvers, origins, is_synth, missing_reason = (
        validate_inference_compatibility(
            artifact,
            feature_vector,
            regime_result=regime_result,
            issue_timestamp_utc=issue_timestamp_utc,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
    )
    reg_avail = regime_result.available_at_utc if regime_result is not None else None
    reg_lbl: CanonicalRegimeLabel | None = (
        regime_result.canonical_label if regime_result is not None else None
    )
    reg_st: RegimeInferenceStatus | None = (
        regime_result.status if regime_result is not None else None
    )
    reg_mode_str = artifact.config.regime_conditioning_mode.value

    def _make_prov(*, reg_fallback: bool) -> ForecastProvenance:
        return ForecastProvenance(
            input_feature_versions=fvers,
            source_data_origins=origins,
            is_synthetic_source=is_synth,
            training_start_utc=artifact.metadata.training_start_utc,
            training_cutoff_utc=artifact.metadata.training_cutoff_utc,
            preprocessing_artifact_id=(
                artifact.preprocessing.artifact_id if artifact.preprocessing is not None else None
            ),
            model_artifact_id=artifact.metadata.artifact_id,
            regime_model_artifact_id=artifact.metadata.regime_model_artifact_id,
            regime_input_mode=reg_mode_str,
            regime_input_available_at_utc=reg_avail,
            regime_fallback_used=reg_fallback,
            is_out_of_sample=enforce_causal_training_boundary,
        )

    if missing_reason is not None:
        return ForecastOutput(
            canonical_instrument_id=feature_vector.canonical_instrument_id,
            target_id=artifact.metadata.target_id,
            target_version=artifact.metadata.target_version,
            horizon_bars=artifact.config.target_spec.horizon_bars,
            issue_timestamp_utc=issue_ts,
            feature_availability_cutoff_utc=feat_avail,
            model_id=artifact.metadata.model_id,
            model_family=fam,
            model_version=artifact.metadata.model_version,
            artifact_id=artifact.metadata.artifact_id,
            status=ForecastStatus.ABSTAINED_MISSING_FEATURE,
            point_prediction=None,
            prediction_unit=artifact.metadata.target_unit,
            regime_context_label=reg_lbl,
            regime_inference_status=reg_st,
            reason=missing_reason,
            provenance=_make_prov(reg_fallback=False),
        )

    raw_row = [
        validate_finite_float(feature_vector.get(fid).value, fid)
        for fid in artifact.metadata.feature_ids
    ]
    raw_arr = np.asarray([raw_row], dtype=np.float64)
    if artifact.preprocessing is not None:
        try:
            z_row = apply_preprocessing(raw_arr, artifact.preprocessing)[0]
        except (RegimeFitError, RegimeValidationError) as exc:
            raise ForecastInferenceError(f"Tree feature scaling failed: {exc}") from exc
    else:
        z_row = raw_arr[0]

    tfam = artifact.config.target_spec.family
    tunit = artifact.metadata.target_unit
    vfloor = artifact.config.target_spec.variance_floor
    fallback_used = False

    if artifact.config.regime_conditioning_mode == RegimeConditioningMode.NONE:
        pred_val = _predict_tree_payload_row(
            artifact.tree_payload,
            z_row,
            target_family=tfam,
            target_unit=tunit,
            variance_floor=vfloor,
        )
    else:
        can_reg = (
            regime_result is not None
            and regime_result.status
            in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN)
            and regime_result.probability_vector is not None
            and not (artifact.config.fallback_on_uncertain_regime and regime_result.is_uncertain)
            and bool(artifact.regime_tree_payloads)
        )
        if not can_reg:
            fallback_used = True
            pred_val = _predict_tree_payload_row(
                artifact.tree_payload,
                z_row,
                target_family=tfam,
                target_unit=tunit,
                variance_floor=vfloor,
            )
        elif (
            artifact.config.regime_conditioning_mode
            == RegimeConditioningMode.PROBABILISTIC_MIXTURES
        ):
            assert regime_result is not None and regime_result.probability_vector is not None
            pv = regime_result.probability_vector
            acc = 0.0
            for lbl, prob in zip(pv.canonical_labels, pv.probabilities, strict=True):
                if lbl.value in artifact.regime_tree_payloads:
                    sub_p = artifact.regime_tree_payloads[lbl.value]
                    if artifact.regime_fallback_flags.get(lbl.value, False):
                        fallback_used = True
                else:
                    fallback_used = True
                    sub_p = artifact.tree_payload
                acc += prob * _predict_tree_payload_row(
                    sub_p,
                    z_row,
                    target_family=tfam,
                    target_unit=tunit,
                    variance_floor=vfloor,
                )
            pred_val = acc
        else:
            assert regime_result is not None and regime_result.canonical_label is not None
            lkey = regime_result.canonical_label.value
            if lkey in artifact.regime_tree_payloads:
                sub_p = artifact.regime_tree_payloads[lkey]
                fallback_used = artifact.regime_fallback_flags.get(lkey, False)
            else:
                fallback_used = True
                sub_p = artifact.tree_payload
            pred_val = _predict_tree_payload_row(
                sub_p,
                z_row,
                target_family=tfam,
                target_unit=tunit,
                variance_floor=vfloor,
            )

    if not math.isfinite(pred_val):
        raise ForecastInferenceError("Tree ensemble prediction produced non-finite value.")

    return ForecastOutput(
        canonical_instrument_id=feature_vector.canonical_instrument_id,
        target_id=artifact.metadata.target_id,
        target_version=artifact.metadata.target_version,
        horizon_bars=artifact.config.target_spec.horizon_bars,
        issue_timestamp_utc=issue_ts,
        feature_availability_cutoff_utc=feat_avail,
        model_id=artifact.metadata.model_id,
        model_family=fam,
        model_version=artifact.metadata.model_version,
        artifact_id=artifact.metadata.artifact_id,
        status=ForecastStatus.VALID,
        point_prediction=pred_val,
        prediction_unit=tunit,
        regime_context_label=reg_lbl,
        regime_inference_status=reg_st,
        provenance=_make_prov(reg_fallback=fallback_used),
    )


def predict_tree_ensemble_series(
    artifact: FittedForecastArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    regime_results: Sequence[RegimeInferenceResult | None] | None = None,
    enforce_causal_training_boundary: bool = True,
) -> ForecastSeries:
    """Execute deterministic causal tree ensemble inference over ordered FeatureVectors."""
    if not feature_vectors:
        raise ForecastValidationError("predict_tree_ensemble_series requires >= 1 FeatureVector.")
    if regime_results is not None and len(regime_results) != len(feature_vectors):
        raise ForecastValidationError(
            "regime_results length must match feature_vectors length when supplied."
        )
    outputs = [
        predict_tree_ensemble_step(
            artifact,
            feature_vectors[i],
            regime_result=regime_results[i] if regime_results is not None else None,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
        for i in range(len(feature_vectors))
    ]
    return ForecastSeries.from_outputs(artifact=artifact, outputs=outputs)

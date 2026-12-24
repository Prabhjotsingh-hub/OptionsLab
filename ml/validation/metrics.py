"""Extended regression, classification, regime-transition & cross-fold aggregation metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ml.calibration.enums import BinningStrategy
from ml.calibration.metrics import (
    compute_classification_calibration_metrics,
    evaluate_uncertainty_intervals,
)
from ml.calibration.models import PredictionIntervalOutput
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.regimes.models import RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus, TargetUnit
from ml.targets.models import TargetObservation
from ml.validation.exceptions import (
    MLValidationCausalityError,
    MLValidationConfigError,
)
from ml.validation.models import (
    CrossFoldAggregationSummary,
    ExtendedClassificationMetrics,
    ExtendedRegressionMetrics,
    RegimeSplitMetrics,
    RegimeTransitionMetrics,
    validate_ml_val_float,
)

__all__ = [
    "aggregate_cross_fold_metrics",
    "compute_extended_classification_metrics",
    "compute_extended_regression_metrics",
    "compute_regime_and_transition_metrics",
    "compute_roc_auc_tie_aware",
]

_ZERO_DENOM_TOL: float = 1e-18


def compute_roc_auc_tie_aware(
    probabilities: Sequence[float],
    true_labels: Sequence[float],
) -> float | None:
    """Compute exact Mann-Whitney U ROC AUC with deterministic midranks for tied scores.

    Returns `None` explicitly when only a single binary class exists in the slice.
    """
    if len(probabilities) != len(true_labels) or not probabilities:
        raise MLValidationConfigError(
            "ROC AUC requires non-empty equal-length probabilities and labels."
        )
    p_clean = [validate_ml_val_float(p, "probability") for p in probabilities]
    y_clean = [validate_ml_val_float(y, "label") for y in true_labels]
    n_pos = sum(1 for y in y_clean if y == 1.0)
    n_neg = len(y_clean) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    # Sort ascending by predicted probability
    order = sorted(range(len(p_clean)), key=lambda i: p_clean[i])
    ranks = [0.0] * len(p_clean)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and abs(p_clean[order[j]] - p_clean[order[i]]) <= 1e-12:
            j += 1
        # Average 1-based rank over tied block [i, j)
        avg_rank = 0.5 * float((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j

    sum_pos_ranks = sum(ranks[idx] for idx, y in enumerate(y_clean) if y == 1.0)
    u_stat = sum_pos_ranks - 0.5 * float(n_pos * (n_pos + 1))
    return min(max(u_stat / float(n_pos * n_neg), 0.0), 1.0)


def compute_extended_classification_metrics(
    raw_probabilities: Sequence[float],
    true_labels: Sequence[float],
    *,
    calibrated_probabilities: Sequence[float] | None = None,
    n_bins: int = 10,
    threshold: float = 0.5,
) -> ExtendedClassificationMetrics:
    """Compute binary metrics handling single-class slices safely without 0.0 fabrication."""
    if not raw_probabilities or len(raw_probabilities) != len(true_labels):
        raise MLValidationConfigError("Classification metrics require non-empty aligned inputs.")
    if calibrated_probabilities is not None and len(calibrated_probabilities) != len(
        raw_probabilities
    ):
        raise MLValidationConfigError(
            "calibrated_probabilities length must match raw_probabilities."
        )

    raw_cal = compute_classification_calibration_metrics(
        raw_probabilities,
        true_labels,
        n_bins=n_bins,
        binning_strategy=BinningStrategy.UNIFORM_WIDTH,
    )
    cal_cal = (
        compute_classification_calibration_metrics(
            calibrated_probabilities,
            true_labels,
            n_bins=n_bins,
            binning_strategy=BinningStrategy.UNIFORM_WIDTH,
        )
        if calibrated_probabilities is not None
        else None
    )

    eval_probs = np.asarray(
        calibrated_probabilities if calibrated_probabilities is not None else raw_probabilities,
        dtype=np.float64,
    )
    y_arr = np.asarray(true_labels, dtype=np.float64)
    n = int(y_arr.size)
    pos = int(np.sum(y_arr == 1.0))
    neg = n - pos
    is_single = pos == 0 or neg == 0

    y_hat = (eval_probs >= threshold).astype(np.float64)
    acc = float(np.mean(y_hat == y_arr))
    tp = float(np.sum((y_hat == 1.0) & (y_arr == 1.0)))
    tn = float(np.sum((y_hat == 0.0) & (y_arr == 0.0)))
    fp = float(np.sum((y_hat == 1.0) & (y_arr == 0.0)))
    fn = float(np.sum((y_hat == 0.0) & (y_arr == 1.0)))

    notes: dict[str, str] = {}
    prec: float | None = None
    rec: float | None = None
    f1: float | None = None
    bal_acc: float | None = None

    if (tp + fp) > 0.0:
        prec = tp / (tp + fp)
    else:
        notes["precision"] = "Zero predicted positive cases (TP + FP == 0)."

    if (tp + fn) > 0.0:
        rec = tp / (tp + fn)
    else:
        notes["recall"] = "Zero actual positive cases (TP + FN == 0)."

    if prec is not None and rec is not None and (prec + rec) > 0.0:
        f1 = (2.0 * prec * rec) / (prec + rec)
    else:
        notes["f1_score"] = "Undefined because precision/recall unavailable or both zero."

    if (tp + fn) > 0.0 and (tn + fp) > 0.0:
        bal_acc = 0.5 * ((tp / (tp + fn)) + (tn / (tn + fp)))
    else:
        notes["balanced_accuracy"] = (
            "Single-class slice; recall and specificity cannot both be computed."
        )

    auc = compute_roc_auc_tie_aware(eval_probs.tolist(), true_labels)
    if auc is None:
        notes["roc_auc"] = "Single-class slice; ROC AUC undefined."

    d_ll = (cal_cal.log_loss - raw_cal.log_loss) if cal_cal is not None else None
    d_bs = (cal_cal.brier_score - raw_cal.brier_score) if cal_cal is not None else None
    d_ece = (
        (cal_cal.expected_calibration_error - raw_cal.expected_calibration_error)
        if cal_cal is not None
        else None
    )
    return ExtendedClassificationMetrics(
        sample_count=n,
        positive_count=pos,
        negative_count=neg,
        base_rate=float(pos) / float(n),
        is_single_class=is_single,
        accuracy=acc,
        balanced_accuracy=bal_acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        roc_auc=auc,
        raw_calibration=raw_cal,
        calibrated_calibration=cal_cal,
        delta_log_loss_vs_raw=d_ll,
        delta_brier_vs_raw=d_bs,
        delta_ece_vs_raw=d_ece,
        undefined_metrics_notes=notes,
    )


def compute_extended_regression_metrics(
    predictions: Sequence[float],
    target_observations: Sequence[TargetObservation],
    *,
    benchmark_predictions: Sequence[float] | None = None,
    train_target_mean: float | None = None,
    intervals: Sequence[PredictionIntervalOutput] | None = None,
    regime_results: Sequence[RegimeInferenceResult] | None = None,
    min_marginal_samples: int = 10,
    min_subgroup_samples: int = 10,
) -> ExtendedRegressionMetrics:
    """Compute regression, volatility QLIKE & prediction-interval coverage metrics."""
    if not predictions or len(predictions) != len(target_observations):
        raise MLValidationConfigError("Regression metrics require non-empty aligned predictions.")

    unit = target_observations[0].unit
    if unit == TargetUnit.BINARY_CLASS:
        raise MLValidationConfigError("Cannot compute regression metrics on BINARY_CLASS targets.")

    yp = np.asarray([validate_ml_val_float(p, "prediction") for p in predictions], dtype=np.float64)
    yt = np.asarray(
        [
            validate_ml_val_float(
                t.value if t.status == TargetObservationStatus.VALID else math.nan, "target.value"
            )
            for t in target_observations
        ],
        dtype=np.float64,
    )
    err = yp - yt
    sse = float(np.sum(err * err))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    bias = float(np.mean(err))

    denom_z = float(np.sum(yt * yt))
    r2_zero = float(1.0 - sse / denom_z) if denom_z > _ZERO_DENOM_TOL else None
    r2_train: float | None = None
    if train_target_mean is not None:
        denom_tr = float(np.sum((yt - float(train_target_mean)) ** 2))
        if denom_tr > _ZERO_DENOM_TOL:
            r2_train = float(1.0 - sse / denom_tr)

    r2_bench: float | None = None
    if benchmark_predictions is not None:
        if len(benchmark_predictions) != len(predictions):
            raise MLValidationConfigError("benchmark_predictions length mismatch.")
        yb = np.asarray(
            [validate_ml_val_float(b, "bench") for b in benchmark_predictions], dtype=np.float64
        )
        sse_b = float(np.sum((yb - yt) ** 2))
        if sse_b > _ZERO_DENOM_TOL:
            r2_bench = float(1.0 - sse / sse_b)

    qlike_val: float | None = None
    qlike_invalid = 0
    if unit in (
        TargetUnit.ANNUALIZED_VOLATILITY,
        TargetUnit.ANNUALIZED_VARIANCE,
        TargetUnit.LOG_VARIANCE,
    ):
        if unit == TargetUnit.ANNUALIZED_VOLATILITY:
            rv_t = yt * yt
            rv_p = yp * yp
        elif unit == TargetUnit.ANNUALIZED_VARIANCE:
            rv_t = yt
            rv_p = yp
        else:
            rv_t = np.exp(np.clip(yt, -50.0, 50.0))
            rv_p = np.exp(np.clip(yp, -50.0, 50.0))
        valid_q = (rv_t > 1e-16) & (rv_p > 1e-16)
        qlike_invalid = int(yp.size - int(np.sum(valid_q)))
        if np.any(valid_q):
            ratio = rv_t[valid_q] / rv_p[valid_q]
            qlike_val = float(np.mean(ratio - np.log(ratio) - 1.0))

    unc_sum = (
        evaluate_uncertainty_intervals(
            intervals,
            target_observations,
            regime_results=regime_results,
            min_marginal_samples=min_marginal_samples,
            min_subgroup_samples=min_subgroup_samples,
        )
        if intervals is not None
        else None
    )
    return ExtendedRegressionMetrics(
        sample_count=int(yp.size),
        mae=mae,
        rmse=rmse,
        bias=bias,
        oos_r2_vs_zero=r2_zero,
        oos_r2_vs_train_mean=r2_train,
        oos_r2_vs_benchmark=r2_bench,
        qlike=qlike_val,
        qlike_invalid_count=qlike_invalid,
        uncertainty_summary=unc_sum,
    )


def _require_numeric_target_values(
    target_observations: Sequence[TargetObservation],
    indices: Sequence[int],
) -> list[float]:
    values: list[float] = []
    for idx in indices:
        val = target_observations[idx].value
        if val is None:
            raise MLValidationConfigError(f"TargetObservation at index {idx} lacks numeric value.")
        values.append(float(val))
    return values


def compute_regime_and_transition_metrics(
    *,
    raw_predictions: Sequence[float],
    target_observations: Sequence[TargetObservation],
    regime_results: Sequence[RegimeInferenceResult],
    calibrated_probabilities: Sequence[float] | None = None,
    intervals: Sequence[PredictionIntervalOutput] | None = None,
    min_subgroup_samples: int = 10,
) -> tuple[tuple[RegimeSplitMetrics, ...], RegimeTransitionMetrics | None]:
    """Evaluate strictly forward-filtered per-regime and regime-transition performance."""
    n = len(target_observations)
    if n == 0 or len(raw_predictions) != n or len(regime_results) != n:
        raise MLValidationConfigError("Regime stratification requires aligned non-empty sequences.")
    is_binary = target_observations[0].unit == TargetUnit.BINARY_CLASS

    by_lbl: dict[CanonicalRegimeLabel, list[int]] = {}
    trans_idx: list[int] = []
    nontrans_idx: list[int] = []

    for idx, (tgt, rr) in enumerate(zip(target_observations, regime_results, strict=True)):
        if not rr.is_forward_filtered:
            raise MLValidationCausalityError(
                "Regime-stratified validation forbids backward-smoothed regime inputs."
            )
        if rr.inference_timestamp_utc > tgt.issue_timestamp_utc:
            raise MLValidationCausalityError("Regime timestamp exceeds target issue_timestamp_utc.")
        if rr.available_at_utc is not None and rr.available_at_utc > tgt.issue_timestamp_utc:
            raise MLValidationCausalityError(
                "Regime available_at_utc exceeds target issue_timestamp_utc."
            )
        if (
            rr.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN)
            and rr.canonical_label is not None
        ):
            by_lbl.setdefault(rr.canonical_label, []).append(idx)
            if rr.transition_occurred:
                trans_idx.append(idx)
            else:
                nontrans_idx.append(idx)

    splits: list[RegimeSplitMetrics] = []
    for lbl in sorted(by_lbl.keys(), key=lambda x: x.value):
        idxs = by_lbl[lbl]
        cnt = len(idxs)
        if cnt < min_subgroup_samples:
            splits.append(
                RegimeSplitMetrics(
                    regime_label=lbl,
                    sample_count=cnt,
                    sufficient_sample_threshold=min_subgroup_samples,
                    is_sufficient_sample=False,
                    status_note=f"INSUFFICIENT_SAMPLES ({cnt} < {min_subgroup_samples})",
                )
            )
            continue

        if is_binary:
            sub_raw = [raw_predictions[i] for i in idxs]
            sub_cal = (
                [calibrated_probabilities[i] for i in idxs]
                if calibrated_probabilities is not None
                else None
            )
            sub_y = _require_numeric_target_values(target_observations, idxs)
            splits.append(
                RegimeSplitMetrics(
                    regime_label=lbl,
                    sample_count=cnt,
                    sufficient_sample_threshold=min_subgroup_samples,
                    is_sufficient_sample=True,
                    classification_metrics=compute_extended_classification_metrics(
                        sub_raw, sub_y, calibrated_probabilities=sub_cal
                    ),
                    status_note="SUFFICIENT_SAMPLES",
                )
            )
        else:
            sub_p = [raw_predictions[i] for i in idxs]
            sub_t = [target_observations[i] for i in idxs]
            sub_iv = [intervals[i] for i in idxs] if intervals is not None else None
            sub_r = [regime_results[i] for i in idxs]
            splits.append(
                RegimeSplitMetrics(
                    regime_label=lbl,
                    sample_count=cnt,
                    sufficient_sample_threshold=min_subgroup_samples,
                    is_sufficient_sample=True,
                    regression_metrics=compute_extended_regression_metrics(
                        sub_p,
                        sub_t,
                        intervals=sub_iv,
                        regime_results=sub_r,
                        min_marginal_samples=min_subgroup_samples,
                        min_subgroup_samples=min_subgroup_samples,
                    ),
                    status_note="SUFFICIENT_SAMPLES",
                )
            )

    if not by_lbl:
        return tuple(splits), None

    trans_ok = len(trans_idx) >= min_subgroup_samples and len(nontrans_idx) >= min_subgroup_samples
    if not trans_ok:
        t_met = RegimeTransitionMetrics(
            transition_sample_count=len(trans_idx),
            non_transition_sample_count=len(nontrans_idx),
            sufficient_sample_threshold=min_subgroup_samples,
            is_sufficient_sample=False,
            status_note=(
                f"INSUFFICIENT_TRANSITION_SAMPLES: trans={len(trans_idx)}, "
                f"non_trans={len(nontrans_idx)} < threshold={min_subgroup_samples}."
            ),
        )
    elif is_binary:
        probs_all = (
            calibrated_probabilities if calibrated_probabilities is not None else raw_predictions
        )
        p_t = np.clip(
            np.asarray([probs_all[i] for i in trans_idx], dtype=np.float64), 1e-12, 1.0 - 1e-12
        )
        y_t = np.asarray(
            _require_numeric_target_values(target_observations, trans_idx),
            dtype=np.float64,
        )
        p_nt = np.clip(
            np.asarray([probs_all[i] for i in nontrans_idx], dtype=np.float64), 1e-12, 1.0 - 1e-12
        )
        y_nt = np.asarray(
            _require_numeric_target_values(target_observations, nontrans_idx),
            dtype=np.float64,
        )
        t_ll = float(-np.mean(y_t * np.log(p_t) + (1.0 - y_t) * np.log(1.0 - p_t)))
        nt_ll = float(-np.mean(y_nt * np.log(p_nt) + (1.0 - y_nt) * np.log(1.0 - p_nt)))
        t_met = RegimeTransitionMetrics(
            transition_sample_count=len(trans_idx),
            non_transition_sample_count=len(nontrans_idx),
            sufficient_sample_threshold=min_subgroup_samples,
            is_sufficient_sample=True,
            transition_log_loss=t_ll,
            non_transition_log_loss=nt_ll,
            status_note="SUFFICIENT_SAMPLES",
        )
    else:
        y_t = np.asarray(
            _require_numeric_target_values(target_observations, trans_idx),
            dtype=np.float64,
        )
        p_t = np.asarray([raw_predictions[i] for i in trans_idx], dtype=np.float64)
        y_nt = np.asarray(
            _require_numeric_target_values(target_observations, nontrans_idx),
            dtype=np.float64,
        )
        p_nt = np.asarray([raw_predictions[i] for i in nontrans_idx], dtype=np.float64)
        t_cov: float | None = None
        nt_cov: float | None = None
        if intervals is not None:
            t_cov = float(
                np.mean(
                    [
                        intervals[i].lower_bound <= y_t[k] <= intervals[i].upper_bound
                        for k, i in enumerate(trans_idx)
                    ]
                )
            )
            nt_cov = float(
                np.mean(
                    [
                        intervals[i].lower_bound <= y_nt[k] <= intervals[i].upper_bound
                        for k, i in enumerate(nontrans_idx)
                    ]
                )
            )
        t_met = RegimeTransitionMetrics(
            transition_sample_count=len(trans_idx),
            non_transition_sample_count=len(nontrans_idx),
            sufficient_sample_threshold=min_subgroup_samples,
            is_sufficient_sample=True,
            transition_mae=float(np.mean(np.abs(p_t - y_t))),
            non_transition_mae=float(np.mean(np.abs(p_nt - y_nt))),
            transition_interval_coverage=t_cov,
            non_transition_interval_coverage=nt_cov,
            status_note="SUFFICIENT_SAMPLES",
        )

    return tuple(splits), t_met


def aggregate_cross_fold_metrics(
    *,
    model_id: str,
    metric_name: str,
    higher_is_better: bool,
    fold_values: Sequence[float | None],
    fold_sample_counts: Sequence[int],
    pooled_value: float | None,
    benchmark_fold_values: Sequence[float | None] | None = None,
) -> CrossFoldAggregationSummary:
    """Aggregate fold metrics honestly while separating pooled vs per-fold distributions."""
    valid_pairs = [
        (float(v), idx)
        for idx, v in enumerate(fold_values)
        if v is not None and math.isfinite(float(v))
    ]
    eff_n = sum(fold_sample_counts)
    k_tot = len(fold_values)

    wins = 0
    if benchmark_fold_values is not None and len(benchmark_fold_values) == k_tot:
        for mv, bv in zip(fold_values, benchmark_fold_values, strict=True):
            if mv is None or bv is None:
                continue
            if higher_is_better:
                if mv > bv + 1e-12:
                    wins += 1
            elif mv < bv - 1e-12:
                wins += 1

    if not valid_pairs:
        return CrossFoldAggregationSummary(
            model_id=model_id,
            metric_name=metric_name,
            higher_is_better=higher_is_better,
            fold_count=k_tot,
            valid_fold_count=0,
            effective_total_samples=eff_n,
            pooled_metric_value=pooled_value,
            chronological_trend_note="No valid fold metric observations for trend estimation.",
            beats_benchmark_fold_count=0,
            beats_benchmark_fraction=None,
        )

    vals = np.asarray([p[0] for p in valid_pairs], dtype=np.float64)
    idxs = np.asarray([float(p[1]) for p in valid_pairs], dtype=np.float64)
    f_mean = float(np.mean(vals))
    f_med = float(np.median(vals))
    f_std = float(np.std(vals, ddof=1)) if vals.size >= 2 else 0.0
    f_worst = float(np.min(vals)) if higher_is_better else float(np.max(vals))
    f_best = float(np.max(vals)) if higher_is_better else float(np.min(vals))

    slope: float | None = None
    trend_note = "Fewer than 2 valid folds; chronological slope unavailable."
    if vals.size >= 2:
        x_c = idxs - float(np.mean(idxs))
        denom = float(np.dot(x_c, x_c))
        if denom > 1e-12:
            slope = float(np.dot(x_c, vals - f_mean) / denom)
            improving = (slope > 0.0) if higher_is_better else (slope < 0.0)
            trend_note = (
                f"Chronological fold slope={slope:+.6f}/fold "
                f"({'improving' if improving else 'degrading/flat'} over folds)."
            )

    return CrossFoldAggregationSummary(
        model_id=model_id,
        metric_name=metric_name,
        higher_is_better=higher_is_better,
        fold_count=k_tot,
        valid_fold_count=len(valid_pairs),
        effective_total_samples=eff_n,
        pooled_metric_value=pooled_value,
        fold_mean=f_mean,
        fold_median=f_med,
        fold_std=f_std,
        fold_min_worst=f_worst,
        fold_max_best=f_best,
        chronological_slope_per_fold=slope,
        chronological_trend_note=trend_note,
        beats_benchmark_fold_count=wins,
        beats_benchmark_fraction=(float(wins) / float(len(valid_pairs))) if valid_pairs else None,
    )

"""Classification calibration diagnostics & prediction interval coverage metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ml.calibration.enums import BinningStrategy, CalibrationPartitionRole
from ml.calibration.exceptions import (
    CalibrationCausalityError,
    CalibrationEvaluationError,
    CalibrationValidationError,
)
from ml.calibration.models import (
    DEFAULT_METRIC_PROB_CLIP_EPS,
    MAX_RELIABILITY_BINS,
    ClassificationCalibrationMetrics,
    PredictionIntervalOutput,
    RawVsCalibratedComparison,
    ReliabilityBinRecord,
    SubgroupCoverageMetrics,
    UncertaintyEvaluationSummary,
    validate_calibration_float,
)
from ml.regimes.enums import RegimeInferenceStatus
from ml.regimes.models import RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus
from ml.targets.models import TargetObservation

__all__ = [
    "compare_raw_vs_calibrated",
    "compute_classification_calibration_metrics",
    "evaluate_uncertainty_intervals",
]


def _eval_finite_float(value: object, field_name: str, *, positive: bool = False) -> float:
    try:
        return validate_calibration_float(value, field_name, positive=positive)
    except CalibrationValidationError as exc:
        raise CalibrationEvaluationError(str(exc)) from exc


def _stable_sigmoid(eta: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(eta, -500.0, 500.0)
    out = np.empty_like(clipped, dtype=np.float64)
    pos = clipped >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-clipped[pos]))
    exp_neg = np.exp(clipped[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _fit_calibration_in_the_large(
    logits: NDArray[np.float64], y_true: NDArray[np.float64]
) -> float | None:
    y_mean = float(np.mean(y_true))
    p_safe = min(max(y_mean, 1e-12), 1.0 - 1e-12)
    alpha = math.log(p_safe / (1.0 - p_safe)) - float(np.mean(logits))
    for _ in range(60):
        p = _stable_sigmoid(alpha + logits)
        grad = float(np.mean(p - y_true))
        if abs(grad) <= 1e-10:
            break
        hess = max(float(np.mean(p * (1.0 - p))), 1e-12)
        step = grad / hess
        alpha -= max(min(step, 5.0), -5.0)
    if not math.isfinite(alpha) or abs(alpha) > 50.0:
        return None
    return float(alpha)


def _fit_recalibration_intercept_slope(
    logits: NDArray[np.float64], y_true: NDArray[np.float64]
) -> tuple[float | None, float | None, bool, str | None]:
    n = int(logits.size)
    alpha = 0.0
    beta = 1.0

    def _nll(a_val: float, b_val: float) -> float:
        p = np.clip(_stable_sigmoid(a_val + b_val * logits), 1e-15, 1.0 - 1e-15)
        return -float(np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))

    cur_loss = _nll(alpha, beta)
    converged = False
    for _ in range(120):
        eta = alpha + beta * logits
        p = _stable_sigmoid(eta)
        err = (p - y_true) / float(n)
        g_a = float(np.sum(err))
        g_b = float(np.dot(err, logits))
        if max(abs(g_a), abs(g_b)) <= 1e-9:
            converged = True
            break
        w = np.maximum(p * (1.0 - p), 1e-12) / float(n)
        h00 = float(np.sum(w)) + 1e-12
        h01 = float(np.dot(w, logits))
        h11 = float(np.dot(w, logits * logits)) + 1e-12
        det = h00 * h11 - h01 * h01
        if det <= 1e-24:
            return None, None, True, "Singular Hessian in logistic recalibration."
        da = (h11 * g_a - h01 * g_b) / det
        db = (-h01 * g_a + h00 * g_b) / det
        step = 1.0
        accepted = False
        for _ in range(25):
            ca = alpha - step * da
            cb = beta - step * db
            cl = _nll(ca, cb)
            if math.isfinite(cl) and cl <= cur_loss + 1e-12:
                alpha, beta, cur_loss = ca, cb, cl
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    eta_f = alpha + beta * logits
    p_f = _stable_sigmoid(eta_f)
    err_f = (p_f - y_true) / float(n)
    if max(abs(float(np.sum(err_f))), abs(float(np.dot(err_f, logits)))) <= 1e-6:
        converged = True

    if (
        not converged
        or not math.isfinite(alpha)
        or not math.isfinite(beta)
        or abs(alpha) > 50.0
        or abs(beta) > 50.0
    ):
        return (
            None,
            None,
            True,
            "Logistic recalibration did not converge stably (possible quasi-separation).",
        )
    return float(alpha), float(beta), False, None


def _compute_reliability_bins(
    p_arr: NDArray[np.float64],
    y_arr: NDArray[np.float64],
    *,
    n_bins: int,
    strategy: BinningStrategy,
) -> tuple[ReliabilityBinRecord, ...]:
    n = int(p_arr.size)
    if strategy == BinningStrategy.UNIFORM_WIDTH:
        edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
        bin_indices = np.empty(n, dtype=np.int64)
        for i, p_val in enumerate(p_arr):
            idx = min(math.floor(float(p_val) * n_bins), n_bins - 1)
            # Match exact right-edge closure (k/M) except 0.0 -> bin 0
            if float(p_val) > 0.0 and idx > 0 and abs(float(p_val) - edges[idx]) <= 1e-15:
                idx -= 1
            bin_indices[i] = max(0, min(idx, n_bins - 1))
    else:
        qs = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
        edges = np.clip(np.quantile(p_arr, qs, method="linear"), 0.0, 1.0)
        bin_indices = np.empty(n, dtype=np.int64)
        # Assign each observation deterministically to the last bin covering identical boundaries
        for i, p_val in enumerate(p_arr):
            assigned = n_bins - 1
            for b in range(n_bins):
                lo_e = float(edges[b])
                hi_e = float(edges[b + 1])
                is_first = b == 0
                is_last = b == n_bins - 1
                if is_last:
                    if float(p_val) >= lo_e - 1e-15:
                        assigned = b
                        break
                elif is_first:
                    if float(p_val) <= hi_e + 1e-15:
                        assigned = b
                        break
                elif lo_e < float(p_val) <= hi_e + 1e-15:
                    assigned = b
                    break
            bin_indices[i] = assigned

    records: list[ReliabilityBinRecord] = []
    for b in range(n_bins):
        mask = bin_indices == b
        cnt = int(np.sum(mask))
        lo = min(max(float(edges[b]), 0.0), 1.0)
        hi = min(max(float(edges[b + 1]), lo), 1.0)
        if cnt == 0:
            records.append(
                ReliabilityBinRecord(
                    bin_index=b,
                    lower_bound=lo,
                    upper_bound=hi,
                    sample_count=0,
                    positive_count=0,
                    negative_count=0,
                    mean_predicted_prob=None,
                    empirical_positive_rate=None,
                    abs_calibration_gap=None,
                )
            )
            continue
        pos = int(np.sum(y_arr[mask] == 1.0))
        neg = cnt - pos
        mean_p = min(max(float(np.mean(p_arr[mask])), 0.0), 1.0)
        emp = min(max(float(pos) / float(cnt), 0.0), 1.0)
        records.append(
            ReliabilityBinRecord(
                bin_index=b,
                lower_bound=lo,
                upper_bound=hi,
                sample_count=cnt,
                positive_count=pos,
                negative_count=neg,
                mean_predicted_prob=mean_p,
                empirical_positive_rate=emp,
                abs_calibration_gap=abs(mean_p - emp),
            )
        )
    return tuple(records)


def compute_classification_calibration_metrics(
    predicted_probabilities: Sequence[float],
    true_labels: Sequence[float],
    *,
    n_bins: int = 10,
    binning_strategy: BinningStrategy = BinningStrategy.UNIFORM_WIDTH,
    prob_clip_eps: float = DEFAULT_METRIC_PROB_CLIP_EPS,
) -> ClassificationCalibrationMetrics:
    """Compute proper scoring rules, reliability bins, ECE/MCE & logistic recalibration."""
    if not predicted_probabilities or not true_labels:
        raise CalibrationEvaluationError("Cannot compute calibration metrics on empty sequences.")
    if len(predicted_probabilities) != len(true_labels):
        raise CalibrationEvaluationError(
            "predicted_probabilities length must match true_labels length."
        )
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, int)
        or not (2 <= n_bins <= MAX_RELIABILITY_BINS)
    ):
        raise CalibrationEvaluationError(f"n_bins must be int in [2, {MAX_RELIABILITY_BINS}].")
    eps = _eval_finite_float(prob_clip_eps, "prob_clip_eps", positive=True)
    if eps >= 0.1:
        raise CalibrationEvaluationError("prob_clip_eps must be < 0.1.")

    p_clean = [_eval_finite_float(p, "predicted_probability") for p in predicted_probabilities]
    for idx, p in enumerate(p_clean):
        if not (0.0 <= p <= 1.0):
            raise CalibrationEvaluationError(
                f"predicted_probabilities[{idx}]={p} lies outside [0.0, 1.0]."
            )
    y_clean = [_eval_finite_float(y, "true_label") for y in true_labels]
    for idx, y in enumerate(y_clean):
        if y not in (0.0, 1.0):
            raise CalibrationEvaluationError(
                f"true_labels[{idx}]={y} must be exact binary 0.0 or 1.0."
            )

    p_arr = np.asarray(p_clean, dtype=np.float64)
    y_arr = np.asarray(y_clean, dtype=np.float64)
    n = int(p_arr.size)
    pos_cnt = int(np.sum(y_arr == 1.0))
    neg_cnt = n - pos_cnt
    base_rate = float(pos_cnt) / float(n)

    brier = float(np.mean((p_arr - y_arr) ** 2))
    unc = base_rate * (1.0 - base_rate)
    base_brier = unc
    bss = (1.0 - brier / base_brier) if base_brier > 1e-12 else None

    p_clip = np.clip(p_arr, eps, 1.0 - eps)
    log_loss = float(-np.mean(y_arr * np.log(p_clip) + (1.0 - y_arr) * np.log(1.0 - p_clip)))
    p_base = min(max(base_rate, eps), 1.0 - eps)
    base_ll = float(-(base_rate * math.log(p_base) + (1.0 - base_rate) * math.log(1.0 - p_base)))

    bins = _compute_reliability_bins(p_arr, y_arr, n_bins=n_bins, strategy=binning_strategy)
    non_empty = [b for b in bins if b.sample_count > 0]

    rel = 0.0
    res = 0.0
    ece = 0.0
    mce = 0.0
    for b in non_empty:
        assert b.mean_predicted_prob is not None
        assert b.empirical_positive_rate is not None
        assert b.abs_calibration_gap is not None
        w_k = float(b.sample_count) / float(n)
        rel += w_k * ((b.mean_predicted_prob - b.empirical_positive_rate) ** 2)
        res += w_k * ((b.empirical_positive_rate - base_rate) ** 2)
        ece += w_k * b.abs_calibration_gap
        mce = max(mce, b.abs_calibration_gap)

    pos_mean = float(np.mean(p_arr[y_arr == 1.0])) if pos_cnt > 0 else None
    neg_mean = float(np.mean(p_arr[y_arr == 0.0])) if neg_cnt > 0 else None
    disc_slope = (pos_mean - neg_mean) if (pos_mean is not None and neg_mean is not None) else None

    citl: float | None = None
    cal_int: float | None = None
    cal_slope: float | None = None
    recal_deg = False
    recal_note: str | None = None

    if pos_cnt == 0 or neg_cnt == 0:
        recal_deg = True
        recal_note = (
            "Single-class evaluation sample; logistic calibration intercept/slope undefined."
        )
    else:
        logits = np.log(p_clip / (1.0 - p_clip))
        citl = _fit_calibration_in_the_large(logits, y_arr)
        if float(np.std(logits)) < 1e-12:
            recal_deg = True
            recal_note = (
                "Constant predicted probabilities (zero logit variance); "
                "calibration slope undefined."
            )
        else:
            cal_int, cal_slope, recal_deg, recal_note = _fit_recalibration_intercept_slope(
                logits, y_arr
            )

    return ClassificationCalibrationMetrics(
        sample_count=n,
        positive_count=pos_cnt,
        negative_count=neg_cnt,
        base_rate=base_rate,
        prob_clip_eps=eps,
        binning_strategy=binning_strategy,
        n_bins=n_bins,
        non_empty_bin_count=len(non_empty),
        brier_score=brier,
        brier_reliability=float(rel),
        brier_resolution=float(res),
        brier_uncertainty=float(unc),
        base_rate_brier_score=float(base_brier),
        brier_skill_score=bss,
        log_loss=log_loss,
        base_rate_log_loss=base_ll,
        expected_calibration_error=float(ece),
        maximum_calibration_error=float(mce),
        calibration_in_the_large_intercept=citl,
        calibration_intercept=cal_int,
        calibration_slope=cal_slope,
        recalibration_degenerate=recal_deg,
        recalibration_status_note=recal_note,
        positive_class_mean_prob=pos_mean,
        negative_class_mean_prob=neg_mean,
        discrimination_slope=disc_slope,
        reliability_bins=bins,
        binning_sensitivity_note=(
            f"ECE/MCE depend on n_bins={n_bins} and strategy={binning_strategy.value}; "
            "evaluate alongside strictly proper Log-Loss and Brier Score."
        ),
    )


def compare_raw_vs_calibrated(
    *,
    partition_role: CalibrationPartitionRole,
    raw_probabilities: Sequence[float],
    calibrated_probabilities: Sequence[float],
    true_labels: Sequence[float],
    n_bins: int = 10,
    binning_strategy: BinningStrategy = BinningStrategy.UNIFORM_WIDTH,
    prob_clip_eps: float = DEFAULT_METRIC_PROB_CLIP_EPS,
) -> RawVsCalibratedComparison:
    """Compare uncalibrated versus calibrated probabilities over identical observations."""
    raw_m = compute_classification_calibration_metrics(
        raw_probabilities,
        true_labels,
        n_bins=n_bins,
        binning_strategy=binning_strategy,
        prob_clip_eps=prob_clip_eps,
    )
    cal_m = compute_classification_calibration_metrics(
        calibrated_probabilities,
        true_labels,
        n_bins=n_bins,
        binning_strategy=binning_strategy,
        prob_clip_eps=prob_clip_eps,
    )
    d_ll = cal_m.log_loss - raw_m.log_loss
    d_bs = cal_m.brier_score - raw_m.brier_score
    d_ece = cal_m.expected_calibration_error - raw_m.expected_calibration_error
    return RawVsCalibratedComparison(
        partition_role=partition_role,
        sample_count=raw_m.sample_count,
        raw_metrics=raw_m,
        calibrated_metrics=cal_m,
        delta_log_loss=d_ll,
        delta_brier_score=d_bs,
        delta_ece=d_ece,
        improved_log_loss=(d_ll < -1e-12),
        improved_brier_score=(d_bs < -1e-12),
    )


def _compute_interval_arrays_metrics(
    y_true: NDArray[np.float64],
    lows: NDArray[np.float64],
    highs: NDArray[np.float64],
    *,
    nominal_coverage: float,
) -> tuple[float, float, float, float, float, float]:
    alpha = 1.0 - nominal_coverage
    covered = (y_true >= lows) & (y_true <= highs)
    cov_rate = float(np.mean(covered))
    widths = highs - lows
    mean_w = float(np.mean(widths))
    med_w = float(np.median(widths))

    below = np.maximum(lows - y_true, 0.0)
    above = np.maximum(y_true - highs, 0.0)
    winkler = widths + (2.0 / alpha) * (below + above)
    mean_wink = float(np.mean(winkler))

    tau_lo = alpha / 2.0
    tau_hi = 1.0 - tau_lo
    err_lo = y_true - lows
    err_hi = y_true - highs
    pin_lo = np.maximum(tau_lo * err_lo, (tau_lo - 1.0) * err_lo)
    pin_hi = np.maximum(tau_hi * err_hi, (tau_hi - 1.0) * err_hi)
    return (
        cov_rate,
        mean_w,
        med_w,
        mean_wink,
        float(np.mean(pin_lo)),
        float(np.mean(pin_hi)),
    )


def _build_subgroup_metrics(
    *,
    subgroup_type: str,
    subgroup_label: str,
    indices: Sequence[int],
    y_arr: NDArray[np.float64],
    lo_arr: NDArray[np.float64],
    hi_arr: NDArray[np.float64],
    nominal_coverage: float,
    min_subgroup_samples: int,
) -> SubgroupCoverageMetrics:
    cnt = len(indices)
    if cnt < min_subgroup_samples or cnt == 0:
        return SubgroupCoverageMetrics(
            subgroup_type=subgroup_type,
            subgroup_label=subgroup_label,
            sample_count=cnt,
            sufficient_sample_threshold=min_subgroup_samples,
            is_sufficient_sample=False,
            empirical_coverage=None,
            coverage_error=None,
            mean_interval_width=None,
            median_interval_width=None,
            mean_winkler_score=None,
            mean_pinball_loss_lower=None,
            mean_pinball_loss_upper=None,
            status_note=(
                f"INSUFFICIENT_SAMPLES: count={cnt} < threshold={min_subgroup_samples}; "
                "coverage suppressed to avoid misleading subgroup percentages."
            ),
        )
    idx_np = np.asarray(indices, dtype=np.int64)
    cov, mw, mdw, wink, plo, phi = _compute_interval_arrays_metrics(
        y_arr[idx_np], lo_arr[idx_np], hi_arr[idx_np], nominal_coverage=nominal_coverage
    )
    return SubgroupCoverageMetrics(
        subgroup_type=subgroup_type,
        subgroup_label=subgroup_label,
        sample_count=cnt,
        sufficient_sample_threshold=min_subgroup_samples,
        is_sufficient_sample=True,
        empirical_coverage=cov,
        coverage_error=cov - nominal_coverage,
        mean_interval_width=mw,
        median_interval_width=mdw,
        mean_winkler_score=wink,
        mean_pinball_loss_lower=plo,
        mean_pinball_loss_upper=phi,
        status_note="SUFFICIENT_SAMPLES",
    )


def evaluate_uncertainty_intervals(
    intervals: Sequence[PredictionIntervalOutput],
    target_observations: Sequence[TargetObservation],
    *,
    regime_results: Sequence[RegimeInferenceResult] | None = None,
    window_labels: Sequence[str] | None = None,
    min_marginal_samples: int = 10,
    min_subgroup_samples: int = 10,
) -> UncertaintyEvaluationSummary:
    """Evaluate marginal & horizon/regime/window conditional coverage of prediction intervals."""
    if not intervals or not target_observations:
        raise CalibrationEvaluationError("Cannot evaluate uncertainty on empty sequences.")
    if len(intervals) != len(target_observations):
        raise CalibrationEvaluationError(
            "intervals and target_observations must have matching aligned lengths."
        )
    if regime_results is not None and len(regime_results) != len(intervals):
        raise CalibrationEvaluationError("regime_results length must match intervals length.")
    if window_labels is not None and len(window_labels) != len(intervals):
        raise CalibrationEvaluationError("window_labels length must match intervals length.")

    ref_cov = intervals[0].nominal_coverage
    y_vals: list[float] = []
    lo_vals: list[float] = []
    hi_vals: list[float] = []
    horizons: list[int] = []
    reg_labels: list[str] = []
    win_labels: list[str] = []

    for idx, (iv, tgt) in enumerate(zip(intervals, target_observations, strict=True)):
        if abs(iv.nominal_coverage - ref_cov) > 1e-12:
            raise CalibrationEvaluationError("Mixed nominal_coverage values in interval batch.")
        if iv.target_id != tgt.target_id or iv.target_version != tgt.version:
            raise CalibrationEvaluationError(
                "PredictionInterval target mismatches TargetObservation."
            )
        if iv.prediction_unit != tgt.unit:
            raise CalibrationEvaluationError(
                "PredictionInterval unit mismatches TargetObservation."
            )
        if tgt.status != TargetObservationStatus.VALID or tgt.value is None:
            raise CalibrationEvaluationError(
                f"TargetObservation at index {idx} lacks VALID realized value."
            )
        y_vals.append(_eval_finite_float(tgt.value, f"target[{idx}]"))
        lo_vals.append(iv.lower_bound)
        hi_vals.append(iv.upper_bound)
        horizons.append(iv.horizon_bars)

        if regime_results is not None:
            rr = regime_results[idx]
            if not rr.is_forward_filtered:
                raise CalibrationCausalityError(
                    "Subgroup uncertainty evaluation forbids backward-smoothed regimes."
                )
            if rr.inference_timestamp_utc > tgt.issue_timestamp_utc:
                raise CalibrationCausalityError(
                    "Regime inference timestamp exceeds target issue timestamp."
                )
            if rr.available_at_utc is not None and rr.available_at_utc > tgt.issue_timestamp_utc:
                raise CalibrationCausalityError(
                    "Regime available_at_utc exceeds target issue timestamp."
                )
            if (
                rr.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN)
                and rr.canonical_label is not None
            ):
                reg_labels.append(rr.canonical_label.value)
            else:
                reg_labels.append("UNAVAILABLE")
        else:
            reg_labels.append(iv.calibrator_role_label)

        if window_labels is not None:
            win_labels.append(window_labels[idx])

    n = len(y_vals)
    y_arr = np.asarray(y_vals, dtype=np.float64)
    lo_arr = np.asarray(lo_vals, dtype=np.float64)
    hi_arr = np.asarray(hi_vals, dtype=np.float64)

    if window_labels is None:
        # Chronological halves / terciles for temporal stability inspection
        n_win = 3 if n >= 3 * min_subgroup_samples else (2 if n >= 2 * min_subgroup_samples else 1)
        win_labels = [f"WINDOW_{(i * n_win) // n + 1}_OF_{n_win}" for i in range(n)]

    is_suff = n >= min_marginal_samples
    cov: float | None = None
    cov_err: float | None = None
    mw: float | None = None
    mdw: float | None = None
    wink: float | None = None
    plo: float | None = None
    phi: float | None = None
    m_note: str | None = None
    if is_suff:
        cov, mw, mdw, wink, plo, phi = _compute_interval_arrays_metrics(
            y_arr, lo_arr, hi_arr, nominal_coverage=ref_cov
        )
        cov_err = cov - ref_cov
    else:
        m_note = f"INSUFFICIENT_SAMPLES: n={n} < min_marginal_samples={min_marginal_samples}."

    horizon_groups: dict[int, list[int]] = {}
    regime_groups: dict[str, list[int]] = {}
    window_groups: dict[str, list[int]] = {}
    for i in range(n):
        horizon_groups.setdefault(horizons[i], []).append(i)
        regime_groups.setdefault(reg_labels[i], []).append(i)
        window_groups.setdefault(win_labels[i], []).append(i)

    h_stats = tuple(
        _build_subgroup_metrics(
            subgroup_type="HORIZON",
            subgroup_label=f"horizon_{h}",
            indices=idxs,
            y_arr=y_arr,
            lo_arr=lo_arr,
            hi_arr=hi_arr,
            nominal_coverage=ref_cov,
            min_subgroup_samples=min_subgroup_samples,
        )
        for h, idxs in sorted(horizon_groups.items())
    )
    r_stats = tuple(
        _build_subgroup_metrics(
            subgroup_type="REGIME",
            subgroup_label=lbl,
            indices=idxs,
            y_arr=y_arr,
            lo_arr=lo_arr,
            hi_arr=hi_arr,
            nominal_coverage=ref_cov,
            min_subgroup_samples=min_subgroup_samples,
        )
        for lbl, idxs in sorted(regime_groups.items())
    )
    w_stats = tuple(
        _build_subgroup_metrics(
            subgroup_type="WINDOW",
            subgroup_label=lbl,
            indices=idxs,
            y_arr=y_arr,
            lo_arr=lo_arr,
            hi_arr=hi_arr,
            nominal_coverage=ref_cov,
            min_subgroup_samples=min_subgroup_samples,
        )
        for lbl, idxs in sorted(window_groups.items())
    )

    return UncertaintyEvaluationSummary(
        nominal_coverage=ref_cov,
        sample_count=n,
        sufficient_sample_threshold=min_marginal_samples,
        is_sufficient_sample=is_suff,
        empirical_coverage=cov,
        coverage_error=cov_err,
        mean_interval_width=mw,
        median_interval_width=mdw,
        mean_winkler_score=wink,
        mean_pinball_loss_lower=plo,
        mean_pinball_loss_upper=phi,
        status_note=m_note,
        horizon_stratified=h_stats,
        regime_stratified=r_stats,
        window_stratified=w_stats,
        marginal_vs_conditional_note=(
            "Marginal coverage averages over all regimes/windows and can conceal severe "
            "undercoverage during volatility-stress regimes or chronological shifts."
        ),
    )

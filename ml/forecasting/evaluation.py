"""Forecast evaluation metrics matching Phase 11.1 task-specific statistical rules."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ml.forecasting.enums import ForecastStatus
from ml.forecasting.exceptions import ForecastEvaluationError
from ml.forecasting.models import (
    ForecastMetricsSummary,
    ForecastOutput,
    ForecastSeries,
    RegimeStratifiedMetrics,
)
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.regimes.models import RegimeInferenceResult, RegimeInferenceSeries
from ml.targets.enums import TargetObservationStatus, TargetUnit
from ml.targets.models import TargetObservation, TargetSeries

__all__ = [
    "evaluate_forecast_outputs",
    "evaluate_forecast_series",
]

_ZERO_DENOM_TOL: float = 1e-18


def evaluate_forecast_outputs(
    outputs: Sequence[ForecastOutput],
    target_observations: Sequence[TargetObservation],
    *,
    benchmark_outputs: Sequence[ForecastOutput] | None = None,
    train_target_mean: float | None = None,
    regime_series: RegimeInferenceSeries | None = None,
    regime_results: Sequence[RegimeInferenceResult] | None = None,
) -> ForecastMetricsSummary:
    """Evaluate aligned forecast outputs against realized target observations honestly."""
    if not outputs:
        raise ForecastEvaluationError("Cannot evaluate empty forecast outputs.")
    tgt_map = {t.issue_timestamp_utc: t for t in target_observations}
    bench_map = (
        {b.issue_timestamp_utc: b for b in benchmark_outputs}
        if benchmark_outputs is not None
        else {}
    )
    reg_source: Sequence[RegimeInferenceResult] = (
        regime_series.results
        if regime_series is not None
        else (regime_results if regime_results is not None else ())
    )
    reg_map = {r.inference_timestamp_utc: r for r in reg_source}

    unit = outputs[0].prediction_unit
    y_true: list[float] = []
    y_pred: list[float] = []
    y_bench: list[float] = []
    aligned_regimes: list[CanonicalRegimeLabel | None] = []
    abstained = 0

    for out in outputs:
        if out.prediction_unit != unit:
            raise ForecastEvaluationError("Mixed prediction units in evaluation outputs.")
        tgt = tgt_map.get(out.issue_timestamp_utc)
        if tgt is None or tgt.status != TargetObservationStatus.VALID or tgt.value is None:
            continue
        if tgt.unit != unit:
            raise ForecastEvaluationError("Target unit mismatches prediction unit.")
        if out.status != ForecastStatus.VALID or out.point_prediction is None:
            abstained += 1
            continue

        y_true.append(float(tgt.value))
        y_pred.append(float(out.point_prediction))
        if benchmark_outputs is not None:
            bo = bench_map.get(out.issue_timestamp_utc)
            if bo is None or bo.status != ForecastStatus.VALID or bo.point_prediction is None:
                y_bench.append(math.nan)
            else:
                y_bench.append(float(bo.point_prediction))
        rr = reg_map.get(out.issue_timestamp_utc)
        if (
            rr is not None
            and rr.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN)
            and rr.canonical_label is not None
        ):
            aligned_regimes.append(rr.canonical_label)
        else:
            aligned_regimes.append(out.regime_context_label)

    n = len(y_true)
    if n == 0:
        return ForecastMetricsSummary(
            target_unit=unit,
            sample_count=0,
            abstained_prediction_count=abstained,
        )

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    bias = float(np.mean(err))
    sse = float(np.sum(err * err))

    r2_zero: float | None = None
    denom_zero = float(np.sum(yt * yt))
    if denom_zero > _ZERO_DENOM_TOL:
        r2_zero = float(1.0 - sse / denom_zero)

    r2_train: float | None = None
    if train_target_mean is not None:
        denom_tr = float(np.sum((yt - float(train_target_mean)) ** 2))
        if denom_tr > _ZERO_DENOM_TOL:
            r2_train = float(1.0 - sse / denom_tr)

    r2_bench: float | None = None
    if benchmark_outputs is not None:
        yb = np.asarray(y_bench, dtype=np.float64)
        mask = np.isfinite(yb)
        if int(np.sum(mask)) == n:
            sse_b = float(np.sum((yb - yt) ** 2))
            if sse_b > _ZERO_DENOM_TOL:
                r2_bench = float(1.0 - sse / sse_b)

    dir_acc: float | None = None
    if unit == TargetUnit.LOG_RETURN:
        nonzero = (yt != 0.0) & (yp != 0.0)
        if np.any(nonzero):
            dir_acc = float(np.mean(np.sign(yt[nonzero]) == np.sign(yp[nonzero])))

    qlike_val: float | None = None
    qlike_invalid = 0
    if unit in (
        TargetUnit.ANNUALIZED_VOLATILITY,
        TargetUnit.ANNUALIZED_VARIANCE,
        TargetUnit.LOG_VARIANCE,
    ):
        if unit == TargetUnit.ANNUALIZED_VOLATILITY:
            rv_t = yt * yt
            rv_p = np.where(yp > 1e-8, yp * yp, -1.0)
        elif unit == TargetUnit.ANNUALIZED_VARIANCE:
            rv_t = yt
            rv_p = yp
        else:
            rv_t = np.exp(np.clip(yt, -50.0, 50.0))
            rv_p = np.exp(np.clip(yp, -50.0, 50.0))
        valid_q = (rv_t > 1e-16) & (rv_p > 1e-16)
        qlike_invalid = int(n - int(np.sum(valid_q)))
        if np.any(valid_q):
            ratio = rv_t[valid_q] / rv_p[valid_q]
            qlike_val = float(np.mean(ratio - np.log(ratio) - 1.0))

    cls_acc: float | None = None
    bal_acc: float | None = None
    prec: float | None = None
    rec: float | None = None
    brier: float | None = None
    log_loss: float | None = None

    if unit == TargetUnit.BINARY_CLASS:
        p_clip = np.clip(yp, 1e-15, 1.0 - 1e-15)
        brier = float(np.mean((yp - yt) ** 2))
        log_loss = float(-np.mean(yt * np.log(p_clip) + (1.0 - yt) * np.log(1.0 - p_clip)))
        y_hat_cls = (yp >= 0.5).astype(np.float64)
        cls_acc = float(np.mean(y_hat_cls == yt))
        tp = float(np.sum((y_hat_cls == 1.0) & (yt == 1.0)))
        tn = float(np.sum((y_hat_cls == 0.0) & (yt == 0.0)))
        fp = float(np.sum((y_hat_cls == 1.0) & (yt == 0.0)))
        fn = float(np.sum((y_hat_cls == 0.0) & (yt == 1.0)))
        if (tp + fp) > 0.0:
            prec = tp / (tp + fp)
        if (tp + fn) > 0.0:
            rec = tp / (tp + fn)
        if (tp + fn) > 0.0 and (tn + fp) > 0.0:
            bal_acc = 0.5 * ((tp / (tp + fn)) + (tn / (tn + fp)))

    stratified: list[RegimeStratifiedMetrics] = []
    present_labels = sorted(
        {lbl for lbl in aligned_regimes if lbl is not None}, key=lambda x: x.value
    )
    for lbl in present_labels:
        idx_mask = np.asarray([r == lbl for r in aligned_regimes], dtype=bool)
        cnt_k = int(np.sum(idx_mask))
        if cnt_k == 0:
            continue
        err_k = err[idx_mask]
        q_k: float | None = None
        if unit in (
            TargetUnit.ANNUALIZED_VOLATILITY,
            TargetUnit.ANNUALIZED_VARIANCE,
            TargetUnit.LOG_VARIANCE,
        ):
            yt_k = yt[idx_mask]
            yp_k = yp[idx_mask]
            if unit == TargetUnit.ANNUALIZED_VOLATILITY:
                rv_t_k = yt_k * yt_k
                rv_p_k = np.where(yp_k > 1e-8, yp_k * yp_k, -1.0)
            elif unit == TargetUnit.ANNUALIZED_VARIANCE:
                rv_t_k = yt_k
                rv_p_k = yp_k
            else:
                rv_t_k = np.exp(np.clip(yt_k, -50.0, 50.0))
                rv_p_k = np.exp(np.clip(yp_k, -50.0, 50.0))
            vq = (rv_t_k > 1e-16) & (rv_p_k > 1e-16)
            if np.any(vq):
                rk = rv_t_k[vq] / rv_p_k[vq]
                q_k = float(np.mean(rk - np.log(rk) - 1.0))
        stratified.append(
            RegimeStratifiedMetrics(
                regime_label=lbl,
                sample_count=cnt_k,
                mae=float(np.mean(np.abs(err_k))),
                rmse=float(np.sqrt(np.mean(err_k * err_k))),
                bias=float(np.mean(err_k)),
                qlike=q_k,
            )
        )

    return ForecastMetricsSummary(
        target_unit=unit,
        sample_count=n,
        abstained_prediction_count=abstained,
        mae=mae,
        rmse=rmse,
        bias=bias,
        oos_r2_vs_zero=r2_zero,
        oos_r2_vs_train_mean=r2_train,
        oos_r2_vs_benchmark=r2_bench,
        directional_accuracy_diagnostic=dir_acc,
        qlike=qlike_val,
        qlike_invalid_count=qlike_invalid,
        classification_accuracy=cls_acc,
        balanced_accuracy=bal_acc,
        precision=prec,
        recall=rec,
        brier_score=brier,
        log_loss=log_loss,
        regime_stratified=tuple(stratified),
    )


def evaluate_forecast_series(
    forecast_series: ForecastSeries,
    target_series: TargetSeries,
    *,
    benchmark_series: ForecastSeries | None = None,
    train_target_mean: float | None = None,
    regime_series: RegimeInferenceSeries | None = None,
    regime_results: Sequence[RegimeInferenceResult] | None = None,
) -> ForecastMetricsSummary:
    """Convenience wrapper evaluating `ForecastSeries` against `TargetSeries`."""
    return evaluate_forecast_outputs(
        forecast_series.outputs,
        target_series.observations,
        benchmark_outputs=benchmark_series.outputs if benchmark_series is not None else None,
        train_target_mean=train_target_mean,
        regime_series=regime_series,
        regime_results=regime_results,
    )

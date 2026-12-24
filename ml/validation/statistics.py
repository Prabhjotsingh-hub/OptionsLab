"""Serially dependent Diebold-Mariano HAC testing, block bootstrap CIs & FDR control."""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from backtesting.validation.enums import BootstrapMethod, MultipleTestingDependenceMode
from backtesting.validation.statistics import (
    compute_benjamini_hochberg_fdr,
    compute_block_bootstrap_ci,
)
from core.pricing import standard_normal_cdf
from ml.targets.enums import TargetUnit
from ml.validation.enums import HACWeightingKernel, LossDifferentialFunction
from ml.validation.exceptions import MLValidationStatisticalError
from ml.validation.models import (
    DieboldMarianoComparisonResult,
    MultipleComparisonReport,
    validate_ml_val_float,
)

__all__ = [
    "apply_multiple_comparison_control",
    "compute_diebold_mariano_test",
    "compute_pointwise_loss_vector",
    "student_t_two_sided_pvalue",
]


def student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    """Deterministic pure-Python two-sided p-value for Student-t(df) distribution.

    Uses trigonometric transformation theta in [0, arctan(|t|/sqrt(df))] of the incomplete
    Beta integral with exact normal fallback for very large df (> 500).
    """
    t_abs = abs(validate_ml_val_float(t_stat, "t_stat"))
    if isinstance(df, bool) or not isinstance(df, int) or df < 1:
        raise MLValidationStatisticalError(f"Degrees of freedom df must be >= 1; got {df}.")
    if t_abs == 0.0:
        return 1.0
    if df > 500:
        z_dec = Decimal(f"{t_abs:.12f}")
        cdf_val = float(standard_normal_cdf(z_dec))
        return min(max(2.0 * (1.0 - cdf_val), 0.0), 1.0)

    # Half CDF integral from 0 to |t| via theta = arctan(x / sqrt(df)):
    # Avoid catastrophic cancellation in (1 - 2 * half_tail_mass) when |t| is large
    # by integrating the complementary tail [theta_0, pi/2] directly when theta_0 > pi/4.
    theta_0 = math.atan(t_abs / math.sqrt(float(df)))
    n_steps = 800  # must be even for Simpson quadrature; 800 panels -> < 1e-12 error
    power = float(df - 1)
    log_beta_half = (
        math.lgamma(0.5) + math.lgamma(0.5 * float(df)) - math.lgamma(0.5 * float(df + 1))
    )
    if theta_0 > (0.25 * math.pi):
        half_pi = 0.5 * math.pi
        h = (half_pi - theta_0) / float(n_steps)
        acc = float(math.cos(theta_0) ** power) + float(math.cos(half_pi) ** power)
        for k in range(1, n_steps):
            uk = theta_0 + float(k) * h
            coeff = 4.0 if (k % 2 == 1) else 2.0
            acc += coeff * float(math.cos(uk) ** power)
        tail_integral = (h / 3.0) * acc
        two_sided = 2.0 * tail_integral / math.exp(log_beta_half)
        return float(min(max(two_sided, 0.0), 1.0))

    h = theta_0 / float(n_steps)
    acc = float(math.cos(0.0) ** power) + float(math.cos(theta_0) ** power)
    for k in range(1, n_steps):
        uk = float(k) * h
        coeff = 4.0 if (k % 2 == 1) else 2.0
        acc += coeff * float(math.cos(uk) ** power)
    integral = (h / 3.0) * acc
    half_tail_mass = integral / math.exp(log_beta_half)
    # P(|T| >= |t|) = 1 - 2 * half_tail_mass
    return float(min(max(1.0 - 2.0 * half_tail_mass, 0.0), 1.0))


def compute_pointwise_loss_vector(
    *,
    predictions: Sequence[float],
    targets: Sequence[float],
    loss_function: LossDifferentialFunction,
    target_unit: TargetUnit | None = None,
    interval_lows: Sequence[float] | None = None,
    interval_highs: Sequence[float] | None = None,
    nominal_coverage: float = 0.90,
) -> NDArray[np.float64]:
    """Compute aligned observation-level loss vector matching Phase 11 evaluation definitions."""
    if not predictions or len(predictions) != len(targets):
        raise MLValidationStatisticalError("Loss computation requires non-empty equal sequences.")
    yp = np.asarray([validate_ml_val_float(p, "pred") for p in predictions], dtype=np.float64)
    yt = np.asarray([validate_ml_val_float(y, "target") for y in targets], dtype=np.float64)

    if loss_function == LossDifferentialFunction.SQUARED_ERROR:
        return (yp - yt) ** 2
    if loss_function == LossDifferentialFunction.ABSOLUTE_ERROR:
        return np.abs(yp - yt)
    if loss_function == LossDifferentialFunction.QLIKE:
        if target_unit == TargetUnit.ANNUALIZED_VARIANCE:
            rv_t = np.maximum(yt, 1e-16)
            rv_p = np.maximum(yp, 1e-16)
        elif target_unit == TargetUnit.LOG_VARIANCE:
            rv_t = np.exp(np.clip(yt, -50.0, 50.0))
            rv_p = np.exp(np.clip(yp, -50.0, 50.0))
        else:
            rv_t = np.maximum(yt * yt, 1e-16)
            rv_p = np.where(yp > 1e-8, np.maximum(yp * yp, 1e-16), 1e-16)
        ratio = rv_t / rv_p
        return ratio - np.log(ratio) - 1.0
    if loss_function == LossDifferentialFunction.BRIER_SCORE:
        return (yp - yt) ** 2
    if loss_function == LossDifferentialFunction.LOG_LOSS:
        pc = np.clip(yp, 1e-12, 1.0 - 1e-12)
        return -(yt * np.log(pc) + (1.0 - yt) * np.log(1.0 - pc))

    # WINKLER_SCORE
    if interval_lows is None or interval_highs is None or len(interval_lows) != len(predictions):
        raise MLValidationStatisticalError("WINKLER_SCORE requires aligned interval bounds.")
    lo = np.asarray([validate_ml_val_float(v, "lo") for v in interval_lows], dtype=np.float64)
    hi = np.asarray([validate_ml_val_float(v, "hi") for v in interval_highs], dtype=np.float64)
    alpha = 1.0 - validate_ml_val_float(nominal_coverage, "nominal_coverage", positive=True)
    return (hi - lo) + (2.0 / alpha) * (np.maximum(lo - yt, 0.0) + np.maximum(yt - hi, 0.0))


def compute_diebold_mariano_test(
    *,
    hypothesis_id: str,
    model_id: str,
    benchmark_model_id: str,
    target_id: str,
    horizon_bars: int,
    loss_function: LossDifferentialFunction,
    candidate_losses: Sequence[float],
    benchmark_losses: Sequence[float],
    bootstrap_resamples: int = 200,
    bootstrap_block_length: int | None = None,
    seed: int = 42,
    is_synthetic_data: bool = True,
) -> DieboldMarianoComparisonResult:
    """Compute Bartlett/Newey-West HAC Diebold-Mariano + HLN test & block bootstrap CI.

    Loss differential convention: `d_t = L(benchmark_t) - L(candidate_t)` so positive
    `mean_loss_differential > 0` indicates the candidate achieves lower loss than benchmark.
    """
    if len(candidate_losses) != len(benchmark_losses) or not candidate_losses:
        raise MLValidationStatisticalError(
            "candidate_losses and benchmark_losses must be non-empty and identically aligned."
        )
    lc = np.asarray(
        [validate_ml_val_float(x, "cand_loss") for x in candidate_losses], dtype=np.float64
    )
    lb = np.asarray(
        [validate_ml_val_float(x, "bench_loss") for x in benchmark_losses], dtype=np.float64
    )
    d = lb - lc
    n = int(d.size)
    d_mean = float(np.mean(d))

    # Newey-West truncation lag accounting explicitly for multi-step overlap correlation
    default_lag = max(horizon_bars - 1, math.floor(4.0 * ((float(n) / 100.0) ** (2.0 / 9.0))))
    lag_l = min(default_lag, max(0, n - 2)) if n >= 2 else 0

    dc = d - d_mean
    gamma_0 = float(np.dot(dc, dc)) / float(n)
    hac_var = gamma_0
    for k in range(1, lag_l + 1):
        weight = 1.0 - float(k) / float(lag_l + 1)
        cov_k = float(np.dot(dc[k:], dc[:-k])) / float(n)
        hac_var += 2.0 * weight * cov_k
    # Finite-sample Bartlett numerical safety floor: preserve positive gamma_0 if truncation dips
    if hac_var <= 0.0 and gamma_0 > 0.0:
        hac_var = gamma_0

    eff_blk = bootstrap_block_length if bootstrap_block_length is not None else max(horizon_bars, 2)
    eff_blk = min(eff_blk, max(1, n))

    ci_lo: float | None = None
    ci_hi: float | None = None
    if n >= 4:
        dec_diffs = [Decimal(f"{float(x):.15e}") for x in d]
        boot = compute_block_bootstrap_ci(
            periodic_returns=dec_diffs,
            method=BootstrapMethod.STATIONARY_GEOMETRIC,
            mean_block_length=eff_blk,
            num_resamples=max(10, bootstrap_resamples),
            seed=seed,
        )
        if (
            boot.mean_return_ci.lower_bound.value is not None
            and boot.mean_return_ci.upper_bound.value is not None
        ):
            ci_lo = float(boot.mean_return_ci.lower_bound.value)
            ci_hi = float(boot.mean_return_ci.upper_bound.value)

    assump_txt = (
        f"Bartlett HAC (L={lag_l}, covering h-1={horizon_bars - 1} overlap lags) with HLN (1997) "
        f"t({max(1, n - 1)}) small-sample adjustment and stationary geometric block bootstrap "
        f"(mean_block_length={eff_blk}). Assumes covariance-stationary loss differentials; "
        "non-stationary volatility regimes degrade asymptotic normal/t calibration."
    )
    synth_warn = (
        "COMPUTED ON SYNTHETIC FIXTURE DATA ONLY: validates statistical test mechanics, "
        "NOT empirical NSE significance."
        if is_synthetic_data
        else (
            "Historical market sample statistical comparison; p-values are conditional on "
            "stationarity."
        )
    )

    hln_inside = float(n + 1 - 2 * horizon_bars) + float(horizon_bars * (horizon_bars - 1)) / float(
        max(n, 1)
    )
    hln_factor = math.sqrt(max(hln_inside, 0.0) / float(max(n, 1)))

    loss_def_txt = "d_t = L(benchmark_t) - L(candidate_t) (> 0 favors candidate)"

    if n < 10:
        return DieboldMarianoComparisonResult(
            hypothesis_id=hypothesis_id,
            model_id=model_id,
            benchmark_model_id=benchmark_model_id,
            target_id=target_id,
            horizon_bars=horizon_bars,
            loss_function=loss_function,
            loss_differential_definition=loss_def_txt,
            null_hypothesis="H0: E[d_t] = 0 under covariance-stationary loss differentials",
            hac_kernel=HACWeightingKernel.BARTLETT_NEWEY_WEST,
            hac_lag_truncation=lag_l,
            sample_count=n,
            mean_loss_differential=d_mean,
            hac_long_run_variance=max(0.0, hac_var),
            harvey_small_sample_factor=hln_factor,
            block_bootstrap_ci_lower=ci_lo,
            block_bootstrap_ci_upper=ci_hi,
            is_valid_test=False,
            status_note=f"INSUFFICIENT_SAMPLES: n={n} < 10 for asymptotic HAC DM inference.",
            assumptions_and_limitations=assump_txt,
            synthetic_data_warning=synth_warn,
        )

    if hln_inside <= 0.0:
        return DieboldMarianoComparisonResult(
            hypothesis_id=hypothesis_id,
            model_id=model_id,
            benchmark_model_id=benchmark_model_id,
            target_id=target_id,
            horizon_bars=horizon_bars,
            loss_function=loss_function,
            loss_differential_definition=loss_def_txt,
            null_hypothesis="H0: E[d_t] = 0 under covariance-stationary loss differentials",
            hac_kernel=HACWeightingKernel.BARTLETT_NEWEY_WEST,
            hac_lag_truncation=lag_l,
            sample_count=n,
            mean_loss_differential=d_mean,
            hac_long_run_variance=max(0.0, hac_var),
            harvey_small_sample_factor=hln_factor,
            block_bootstrap_ci_lower=ci_lo,
            block_bootstrap_ci_upper=ci_hi,
            is_valid_test=False,
            status_note=(
                f"INVALID_HLN_HORIZON_RATIO: n={n} too small relative to "
                f"horizon_bars={horizon_bars}."
            ),
            assumptions_and_limitations=assump_txt,
            synthetic_data_warning=synth_warn,
        )

    if hac_var <= 1e-18:
        return DieboldMarianoComparisonResult(
            hypothesis_id=hypothesis_id,
            model_id=model_id,
            benchmark_model_id=benchmark_model_id,
            target_id=target_id,
            horizon_bars=horizon_bars,
            loss_function=loss_function,
            loss_differential_definition=loss_def_txt,
            null_hypothesis="H0: E[d_t] = 0 under covariance-stationary loss differentials",
            hac_kernel=HACWeightingKernel.BARTLETT_NEWEY_WEST,
            hac_lag_truncation=lag_l,
            sample_count=n,
            mean_loss_differential=d_mean,
            hac_long_run_variance=0.0,
            harvey_small_sample_factor=hln_factor,
            block_bootstrap_ci_lower=ci_lo,
            block_bootstrap_ci_upper=ci_hi,
            is_valid_test=False,
            status_note="DEGENERATE_ZERO_VARIANCE: identical or constant loss differentials.",
            assumptions_and_limitations=assump_txt,
            synthetic_data_warning=synth_warn,
        )

    se = math.sqrt(hac_var / float(n))
    dm_stat = hln_factor * (d_mean / se)
    p_two = student_t_two_sided_pvalue(dm_stat, n - 1)
    # One-sided H1: E[d_t] > 0 (candidate loss < benchmark loss)
    p_one = (0.5 * p_two) if dm_stat >= 0.0 else (1.0 - 0.5 * p_two)

    return DieboldMarianoComparisonResult(
        hypothesis_id=hypothesis_id,
        model_id=model_id,
        benchmark_model_id=benchmark_model_id,
        target_id=target_id,
        horizon_bars=horizon_bars,
        loss_function=loss_function,
        loss_differential_definition="d_t = L(benchmark_t) - L(candidate_t) (> 0 favors candidate)",
        null_hypothesis="H0: E[d_t] = 0 under covariance-stationary loss differentials",
        hac_kernel=HACWeightingKernel.BARTLETT_NEWEY_WEST,
        hac_lag_truncation=lag_l,
        sample_count=n,
        mean_loss_differential=d_mean,
        hac_long_run_variance=hac_var,
        harvey_small_sample_factor=hln_factor,
        dm_statistic=dm_stat,
        two_sided_p_value=p_two,
        one_sided_improvement_p_value=p_one,
        block_bootstrap_ci_lower=ci_lo,
        block_bootstrap_ci_upper=ci_hi,
        is_valid_test=True,
        status_note="VALID_TEST",
        assumptions_and_limitations=assump_txt,
        synthetic_data_warning=synth_warn,
    )


def apply_multiple_comparison_control(
    results: Sequence[DieboldMarianoComparisonResult],
    *,
    fdr_alpha: float = 0.05,
    dependence_mode: MultipleTestingDependenceMode = (
        MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE
    ),
) -> tuple[tuple[DieboldMarianoComparisonResult, ...], MultipleComparisonReport | None]:
    """Adjust all valid Diebold-Mariano p-values jointly using Phase 10.8 FDR control."""
    valid = [r for r in results if r.is_valid_test and r.one_sided_improvement_p_value is not None]
    if not valid:
        return tuple(results), None

    pairs = [
        (
            r.hypothesis_id,
            Decimal(
                f"{1.0:.15e}"
                if r.one_sided_improvement_p_value is None
                else f"{min(max(r.one_sided_improvement_p_value, 0.0), 1.0):.15e}"
            ),
        )
        for r in valid
    ]
    summary = compute_benjamini_hochberg_fdr(
        p_values=pairs,
        alpha=Decimal(f"{fdr_alpha:.6f}"),
        dependence_mode=dependence_mode,
    )
    res_map = {r.hypothesis_id: r for r in summary.results}
    updated: list[DieboldMarianoComparisonResult] = []
    q_map: dict[str, float] = {}
    rej_map: dict[str, bool] = {}

    for dm in results:
        fdr_row = res_map.get(dm.hypothesis_id)
        if fdr_row is None:
            updated.append(dm)
            continue
        q_f = float(fdr_row.adjusted_q_value)
        q_map[dm.hypothesis_id] = q_f
        rej_map[dm.hypothesis_id] = fdr_row.rejected_null
        updated.append(
            dm.model_copy(
                update={
                    "adjusted_q_value": q_f,
                    "rejected_fdr": fdr_row.rejected_null,
                }
            )
        )

    rep = MultipleComparisonReport(
        fdr_alpha=fdr_alpha,
        dependence_mode=dependence_mode,
        total_comparisons=summary.total_hypotheses,
        rejected_count=summary.rejected_count,
        q_values_by_hypothesis_id=q_map,
        rejected_by_hypothesis_id=rej_map,
        multiple_testing_disclosure=(
            f"Adjusted {summary.total_hypotheses} correlated one-sided benchmark comparisons "
            f"using {dependence_mode.value} at alpha={fdr_alpha}."
        ),
    )
    return tuple(updated), rep

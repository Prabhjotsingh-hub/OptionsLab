"""Shared Gaussian linear algebra, log-sum-exp, canonicalization & usability diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.regimes.exceptions import RegimeFitError, RegimeValidationError
from ml.regimes.models import (
    GaussianEmissionParams,
    RegimeDiagnostics,
    RegimeInferenceResult,
    canonical_labels_for_k,
)

__all__ = [
    "build_canonical_state_permutation",
    "build_gaussian_emissions_from_standardized",
    "compute_covariance_condition_metrics",
    "compute_gaussian_log_pdf_matrix",
    "compute_regime_diagnostics",
    "compute_regime_distribution_shift",
    "compute_stationary_distribution",
    "logsumexp_1d",
    "logsumexp_rows",
]


def logsumexp_1d(log_vals: NDArray[np.float64]) -> float:
    """Compute numerically stable log(sum(exp(x))) safely handling -inf."""
    arr = np.asarray(log_vals, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise RegimeValidationError("logsumexp_1d requires a non-empty 1D array.")
    m = float(np.max(arr))
    if not math.isfinite(m):
        if m == -math.inf:
            return -math.inf
        raise RegimeFitError("NaN or +Inf encountered inside logsumexp_1d.")
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            res = m + float(np.log(np.sum(np.exp(arr - m))))
        except FloatingPointError as exc:
            raise RegimeFitError(f"Numerical error in logsumexp_1d: {exc}") from exc
    if not math.isfinite(res):
        raise RegimeFitError("logsumexp_1d produced non-finite output.")
    return res


def logsumexp_rows(log_mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute row-wise logsumexp cleanly handling -inf entries."""
    mat = np.asarray(log_mat, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise RegimeValidationError("logsumexp_rows requires a non-empty 2D array.")
    row_max = np.max(mat, axis=1, keepdims=True)
    if np.any(np.isnan(row_max)) or np.any(row_max == math.inf):
        raise RegimeFitError("NaN or +Inf encountered in logsumexp_rows.")
    out = np.full(mat.shape[0], -math.inf, dtype=np.float64)
    finite_mask = np.isfinite(row_max[:, 0])
    if np.any(finite_mask):
        sub = mat[finite_mask]
        sub_max = row_max[finite_mask]
        with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
            try:
                out[finite_mask] = sub_max[:, 0] + np.log(np.sum(np.exp(sub - sub_max), axis=1))
            except FloatingPointError as exc:
                raise RegimeFitError(f"Numerical error in logsumexp_rows: {exc}") from exc
    return out


def compute_covariance_condition_metrics(cov: NDArray[np.float64]) -> tuple[float, float]:
    """Return exact `(min_eigenvalue, condition_number)` for symmetric PD matrix."""
    sym = 0.5 * (cov + cov.T)
    eigs = np.linalg.eigvalsh(sym)
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    if not math.isfinite(min_eig) or not math.isfinite(max_eig) or min_eig <= 0.0:
        raise RegimeFitError(
            f"Non-positive-definite covariance matrix encountered (min_eig={min_eig!r})."
        )
    cond = float(max_eig / min_eig)
    if not math.isfinite(cond):
        raise RegimeFitError("Covariance condition number overflowed float64.")
    return min_eig, cond


def compute_gaussian_log_pdf_matrix(
    x_mat: NDArray[np.float64],
    means: NDArray[np.float64],
    covariances: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute `(N, K)` multivariate Gaussian log-pdf via exact Cholesky solves."""
    n, d = x_mat.shape
    k = means.shape[0]
    log_pdfs = np.empty((n, k), dtype=np.float64)
    const = float(d) * math.log(2.0 * math.pi)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        for c in range(k):
            cov_c = 0.5 * (covariances[c] + covariances[c].T)
            try:
                chol = np.linalg.cholesky(cov_c)
            except np.linalg.LinAlgError as exc:
                raise RegimeFitError(
                    f"Cholesky factorization failed for component {c}: {exc}"
                ) from exc
            diag = np.diag(chol)
            if np.any(diag <= 0.0) or not np.all(np.isfinite(diag)):
                raise RegimeFitError(f"Invalid Cholesky diagonal for component {c}.")
            log_det = 2.0 * float(np.sum(np.log(diag)))
            diff = (x_mat - means[c]).T  # (D, N)
            try:
                solved = np.linalg.solve(chol, diff)
                maha = np.sum(solved * solved, axis=0)
                log_pdfs[:, c] = -0.5 * (const + log_det + maha)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                raise RegimeFitError(f"Log-PDF evaluation failed for component {c}: {exc}") from exc
    if not np.all(np.isfinite(log_pdfs)):
        raise RegimeFitError("Gaussian log-PDF matrix contains non-finite values.")
    return log_pdfs


def build_canonical_state_permutation(
    *,
    means_standardized: NDArray[np.float64],
    covariances_standardized: NDArray[np.float64],
    centers: NDArray[np.float64],
    scales: NDArray[np.float64],
    vol_feature_idx: int,
) -> tuple[int, ...]:
    """Return permutation `perm[canonical_idx] = raw_idx` sorted by ascending vol centroid."""
    k = means_standardized.shape[0]
    if vol_feature_idx < 0 or vol_feature_idx >= means_standardized.shape[1]:
        raise RegimeValidationError("vol_feature_idx out of bounds for canonical sorting.")

    def _sort_key(raw_idx: int) -> tuple[float, float, int]:
        orig_vol_mean = float(
            centers[vol_feature_idx]
            + scales[vol_feature_idx] * means_standardized[raw_idx, vol_feature_idx]
        )
        cov_trace = float(np.trace(covariances_standardized[raw_idx]))
        return (orig_vol_mean, cov_trace, raw_idx)

    ordered_raw = sorted(range(k), key=_sort_key)
    return tuple(ordered_raw)


def build_gaussian_emissions_from_standardized(
    *,
    means_standardized: NDArray[np.float64],
    covariances_standardized: NDArray[np.float64],
    weights: NDArray[np.float64],
    occupancy_counts: NDArray[np.float64],
    canonical_permutation: tuple[int, ...],
) -> tuple[GaussianEmissionParams, ...]:
    """Construct canonically ordered `GaussianEmissionParams` from fitted standardized params."""
    k = len(canonical_permutation)
    labels = canonical_labels_for_k(k)
    out: list[GaussianEmissionParams] = []
    for canon_idx, raw_idx in enumerate(canonical_permutation):
        min_eig, cond = compute_covariance_condition_metrics(covariances_standardized[raw_idx])
        cov_rows = tuple(
            tuple(float(v) for v in covariances_standardized[raw_idx][r])
            for r in range(covariances_standardized.shape[1])
        )
        out.append(
            GaussianEmissionParams(
                raw_index=raw_idx,
                canonical_index=canon_idx,
                canonical_label=labels[canon_idx],
                occupancy_weight=float(weights[raw_idx]),
                mean_vector=tuple(float(v) for v in means_standardized[raw_idx]),
                covariance_matrix=cov_rows,
                min_eigenvalue=min_eig,
                condition_number=cond,
                expected_occupancy_count=float(occupancy_counts[raw_idx]),
            )
        )
    return tuple(out)


def compute_stationary_distribution(
    transition_matrix: NDArray[np.float64],
    *,
    tol: float = 1e-12,
    max_iter: int = 5_000,
) -> NDArray[np.float64]:
    """Compute stationary distribution pi solving pi A = pi (periodicity-safe via lazy A)."""
    k = transition_matrix.shape[0]
    lazy_t = 0.5 * (np.eye(k, dtype=np.float64) + transition_matrix)
    pi = np.full(k, 1.0 / float(k), dtype=np.float64)
    for _ in range(max_iter):
        nxt = pi @ lazy_t
        s = float(np.sum(nxt))
        if s <= 0.0 or not math.isfinite(s):
            break
        nxt = nxt / s
        if float(np.max(np.abs(nxt - pi))) <= tol:
            return nxt
        pi = nxt
    # Fallback via left eigenvector matching eigenvalue nearest 1
    eigvals, eigvecs = np.linalg.eig(transition_matrix.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    vec = np.real(eigvecs[:, idx])
    if float(np.sum(vec)) < 0.0:
        vec = -vec
    vec = np.maximum(vec, 0.0)
    s_vec = float(np.sum(vec))
    if s_vec <= 0.0:
        return np.full(k, 1.0 / float(k), dtype=np.float64)
    return vec / s_vec


def compute_regime_diagnostics(
    results: Sequence[RegimeInferenceResult],
    *,
    canonical_labels: Sequence[CanonicalRegimeLabel] | None = None,
    rare_threshold: float = 0.05,
    max_cov_condition_number: float | None = None,
    min_cov_eigenvalue: float | None = None,
) -> RegimeDiagnostics:
    """Compute occupancy, transition churn, duration, entropy, and collapse diagnostics."""
    total = len(results)
    if total == 0:
        raise RegimeValidationError("Cannot compute RegimeDiagnostics from empty results.")

    valid_results = [
        r
        for r in results
        if r.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN)
        and r.canonical_label is not None
    ]
    valid_count = len(valid_results)
    abstained_count = total - valid_count

    if canonical_labels is not None:
        labels_order = tuple(canonical_labels)
    else:
        canon_rank = {
            CanonicalRegimeLabel.LOW_VOLATILITY: 0,
            CanonicalRegimeLabel.NORMAL_VOLATILITY: 1,
            CanonicalRegimeLabel.ELEVATED_VOLATILITY: 2,
            CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS: 3,
        }
        seen = sorted(
            {r.canonical_label for r in valid_results if r.canonical_label is not None},
            key=lambda lbl: (canon_rank.get(lbl, 99), lbl.value),
        )
        labels_order = tuple(seen) if seen else canonical_labels_for_k(3)

    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels_order)}
    counts: dict[CanonicalRegimeLabel, int] = dict.fromkeys(labels_order, 0)
    for r in valid_results:
        assert r.canonical_label is not None
        counts[r.canonical_label] = counts.get(r.canonical_label, 0) + 1

    occ: dict[CanonicalRegimeLabel, float] = {
        lbl: (float(counts[lbl]) / float(valid_count) if valid_count > 0 else 0.0)
        for lbl in labels_order
    }
    rare = tuple(lbl for lbl in labels_order if valid_count > 0 and occ[lbl] < rare_threshold)

    k = len(labels_order)
    t_counts = [[0 for _ in range(k)] for _ in range(k)]
    transitions = 0
    runs: dict[CanonicalRegimeLabel, list[int]] = {lbl: [] for lbl in labels_order}

    if valid_results:
        cur_lbl = valid_results[0].canonical_label
        assert cur_lbl is not None
        cur_run = 1
        for r in valid_results[1:]:
            nxt_lbl = r.canonical_label
            assert nxt_lbl is not None
            i0 = label_to_idx.get(cur_lbl, 0)
            i1 = label_to_idx.get(nxt_lbl, 0)
            t_counts[i0][i1] += 1
            if nxt_lbl != cur_lbl:
                transitions += 1
                runs[cur_lbl].append(cur_run)
                cur_lbl = nxt_lbl
                cur_run = 1
            else:
                cur_run += 1
        runs[cur_lbl].append(cur_run)

    t_mat: list[tuple[float, ...]] = []
    for row in t_counts:
        row_sum = sum(row)
        if row_sum == 0:
            t_mat.append(tuple(0.0 for _ in row))
        else:
            t_mat.append(tuple(float(c) / float(row_sum) for c in row))

    avg_durations: dict[CanonicalRegimeLabel, float] = {
        lbl: (float(sum(runs[lbl])) / float(len(runs[lbl])) if runs[lbl] else 0.0)
        for lbl in labels_order
    }
    churn = float(transitions) / float(max(valid_count - 1, 1)) if valid_count > 1 else 0.0

    ent_vals = [r.posterior_entropy for r in valid_results if r.posterior_entropy is not None]
    mean_ent = float(sum(ent_vals) / len(ent_vals)) if ent_vals else None
    uncertain_frac = (
        float(sum(1 for r in valid_results if r.is_uncertain)) / float(valid_count)
        if valid_count > 0
        else None
    )

    ll_vals = [
        r.log_predictive_likelihood
        for r in valid_results
        if r.log_predictive_likelihood is not None
    ]
    ll_sum = float(sum(ll_vals)) if ll_vals else None
    ll_mean = float(ll_sum / len(ll_vals)) if (ll_sum is not None and ll_vals) else None

    collapse_reasons: list[str] = []
    if valid_count > 0 and rare:
        collapse_reasons.append(
            f"Rare or empty canonical regimes (< {rare_threshold:.0%}): {[r.value for r in rare]}."
        )
    if max_cov_condition_number is not None and max_cov_condition_number > 1e6:
        collapse_reasons.append(
            f"Ill-conditioned covariance matrix detected (cond={max_cov_condition_number:.2e})."
        )

    return RegimeDiagnostics(
        total_observations=total,
        valid_observations=valid_count,
        abstained_observations=abstained_count,
        regime_counts=counts,
        regime_occupancy=occ,
        rare_regimes=rare,
        transition_count=transitions,
        transition_churn_rate=churn,
        observed_transition_matrix=tuple(t_mat),
        average_durations=avg_durations,
        mean_posterior_entropy=mean_ent,
        uncertain_fraction=uncertain_frac,
        collapse_detected=bool(collapse_reasons),
        collapse_reasons=tuple(collapse_reasons),
        predictive_log_likelihood_sum=ll_sum,
        predictive_log_likelihood_mean=ll_mean,
        max_covariance_condition_number=max_cov_condition_number,
        min_covariance_eigenvalue=min_cov_eigenvalue,
    )


def compute_regime_distribution_shift(
    reference: RegimeDiagnostics,
    evaluation: RegimeDiagnostics,
) -> Mapping[str, float]:
    """Compare out-of-sample regime occupancy shift vs. reference training/baseline distribution."""
    all_labels = sorted(
        set(reference.regime_occupancy.keys()) | set(evaluation.regime_occupancy.keys()),
        key=lambda x: x.value,
    )
    l1 = sum(
        abs(reference.regime_occupancy.get(lbl, 0.0) - evaluation.regime_occupancy.get(lbl, 0.0))
        for lbl in all_labels
    )
    tv = 0.5 * l1
    churn_delta = evaluation.transition_churn_rate - reference.transition_churn_rate
    return {
        "total_variation_distance": float(tv),
        "l1_occupancy_shift": float(l1),
        "churn_rate_delta": float(churn_delta),
    }

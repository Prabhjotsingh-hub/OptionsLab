"""R3: Log-Space Forward-Filtered Gaussian Hidden Markov Model (zero smoothing in production)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from market_data.historical.enums import DataOrigin
from ml.features.enums import FeatureObservationStatus
from ml.features.models import FeatureVector
from ml.regimes.diagnostics import (
    build_canonical_state_permutation,
    build_gaussian_emissions_from_standardized,
    compute_gaussian_log_pdf_matrix,
    compute_regime_diagnostics,
    compute_stationary_distribution,
    logsumexp_1d,
    logsumexp_rows,
)
from ml.regimes.enums import (
    CanonicalizationBasis,
    CovarianceRegularizationMode,
    HMMInitDistributionMode,
    InitializationStrategy,
    RegimeInferenceStatus,
    RegimeModelFamily,
    RegimeSeriesStatus,
)
from ml.regimes.exceptions import (
    RegimeCausalityError,
    RegimeFitError,
    RegimeInferenceError,
    RegimeValidationError,
)
from ml.regimes.features import (
    DEFAULT_REGIME_FEATURE_IDS,
    apply_preprocessing,
    extract_feature_vector_availability_utc,
    extract_regime_feature_matrix,
    fit_preprocessing_artifact,
)
from ml.regimes.gmm import _regularize_cov, initialize_gaussian_centers
from ml.regimes.models import (
    FittedHMMArtifact,
    FittedRegimeModelMetadata,
    HMMRegimeConfig,
    RegimeInferenceResult,
    RegimeInferenceSeries,
    RegimePreprocessingConfig,
    RegimeProbabilityVector,
    RegimeProvenance,
    RegimeStateDefinition,
    RegimeTransitionEvent,
    canonical_labels_for_k,
    compute_series_checksum,
)
from ml.regimes.provenance import compute_regime_sha256

__all__ = [
    "HMMFilterState",
    "fit_hmm_regime_model",
    "forward_filter_step_from_arrays",
    "infer_hmm_series",
    "infer_hmm_step",
    "initial_hmm_filter_state",
]


@dataclass(frozen=True, slots=True)
class HMMFilterState:
    """Immutable causal forward-filter belief state alpha_{t|t} carried step-by-step."""

    prior_log_alpha: tuple[float, ...]
    active_canonical_idx: int | None
    dwell_bars: int
    initialized: bool


def _safe_log_probs(probs: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.full(probs.shape, -math.inf, dtype=np.float64)
    pos = probs > 0.0
    out[pos] = np.log(probs[pos])
    return out


def _sticky_transition_init(k: int, diag_prior: float) -> NDArray[np.float64]:
    off = (1.0 - diag_prior) / float(k - 1)
    mat = np.full((k, k), off, dtype=np.float64)
    np.fill_diagonal(mat, diag_prior)
    return mat


def _baum_welch_training_e_step(
    log_b: NDArray[np.float64],
    log_pi0: NDArray[np.float64],
    log_a: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """PRIVATE TRAINING-ONLY EM E-STEP (Never invoked during causal inference!)."""
    n, k = log_b.shape
    log_alpha = np.empty((n, k), dtype=np.float64)
    log_c = np.empty(n, dtype=np.float64)

    a0_unnorm = log_pi0 + log_b[0]
    c0 = logsumexp_1d(a0_unnorm)
    if not math.isfinite(c0):
        raise RegimeFitError("HMM forward pass underflowed to zero probability during training.")
    log_c[0] = c0
    log_alpha[0] = a0_unnorm - c0

    for t in range(1, n):
        # log_alpha[t-1] (K, 1) + log_a (K, K) -> col-wise logsumexp
        pred = logsumexp_rows((log_alpha[t - 1][:, None] + log_a).T)
        at_unnorm = pred + log_b[t]
        ct = logsumexp_1d(at_unnorm)
        if not math.isfinite(ct):
            raise RegimeFitError(
                f"HMM forward pass underflowed to zero probability at training index {t}."
            )
        log_c[t] = ct
        log_alpha[t] = at_unnorm - ct

    log_beta = np.zeros((n, k), dtype=np.float64)
    for t in range(n - 2, -1, -1):
        # sum_j A_ij * B_{t+1,j} * beta_{t+1,j} / c_{t+1}
        terms = log_a + (log_b[t + 1] + log_beta[t + 1])[None, :]
        log_beta[t] = logsumexp_rows(terms) - log_c[t + 1]

    log_gamma = log_alpha + log_beta
    # Renormalize strictly per row to neutralize minor accumulated float drift
    gamma_norm = logsumexp_rows(log_gamma)
    gamma = np.exp(np.clip(log_gamma - gamma_norm[:, None], -745.0, 0.0))

    xi_sum = np.zeros((k, k), dtype=np.float64)
    for t in range(n - 1):
        log_xi_t = (
            log_alpha[t][:, None] + log_a + (log_b[t + 1] + log_beta[t + 1])[None, :] - log_c[t + 1]
        )
        xi_sum += np.exp(np.clip(log_xi_t, -745.0, 0.0))

    total_ll = float(np.sum(log_c))
    return total_ll, gamma, xi_sum, log_c


def _run_hmm_em_single_seed(
    z_mat: NDArray[np.float64],
    config: HMMRegimeConfig,
    *,
    seed: int,
    vol_feature_idx: int,
) -> (
    tuple[
        bool,
        int,
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None
):
    n, d = z_mat.shape
    k = config.n_states
    min_occ_count = max(2.0, config.min_state_occupancy_ratio * float(n))

    means, raw_covs, _, _ = initialize_gaussian_centers(
        z_mat,
        k,
        strategy=InitializationStrategy.KMEANS_PLUS_PLUS,
        seed=seed,
        vol_feature_idx=vol_feature_idx,
    )
    covs = np.asarray(
        [
            _regularize_cov(
                raw_covs[c],
                mode=config.covariance_mode,
                reg=config.covariance_regularization,
            )
            for c in range(k)
        ],
        dtype=np.float64,
    )
    pi0 = np.full(k, 1.0 / float(k), dtype=np.float64)
    trans = _sticky_transition_init(k, config.sticky_diagonal_prior)

    prev_ll: float | None = None
    converged = False
    n_iter = 0
    ll = -math.inf
    nk = np.full(k, float(n) / float(k), dtype=np.float64)

    for it in range(1, config.max_iter + 1):
        n_iter = it
        log_b = compute_gaussian_log_pdf_matrix(z_mat, means, covs)
        try:
            ll, gamma, xi_sum, _ = _baum_welch_training_e_step(
                log_b, _safe_log_probs(pi0), _safe_log_probs(trans)
            )
        except RegimeFitError:
            return None

        if not math.isfinite(ll):
            return None

        nk = np.sum(gamma, axis=0)
        if np.any(nk < min_occ_count):
            return None

        # M-step
        new_pi0 = gamma[0] / float(np.sum(gamma[0]))
        alpha_sm = config.transition_smoothing_alpha
        numer = xi_sum + alpha_sm
        row_sums = np.sum(numer, axis=1, keepdims=True)
        if np.any(row_sums <= 0.0):
            return None
        new_trans = numer / row_sums
        # Enforce exact stochastic row sums
        new_trans = new_trans / np.sum(new_trans, axis=1, keepdims=True)

        new_means = (gamma.T @ z_mat) / nk[:, None]
        new_covs = np.empty((k, d, d), dtype=np.float64)
        for c in range(k):
            diff = z_mat - new_means[c]
            weighted = diff * gamma[:, c : c + 1]
            emp_cov = (weighted.T @ diff) / float(nk[c])
            new_covs[c] = _regularize_cov(
                emp_cov,
                mode=config.covariance_mode,
                reg=config.covariance_regularization,
            )

        pi0 = new_pi0
        trans = new_trans
        means = new_means
        covs = new_covs

        if prev_ll is not None and abs(ll - prev_ll) <= config.tol:
            converged = True
            break
        prev_ll = ll

    # Re-evaluate final log-likelihood and occupancy on the returned M-step parameters
    final_log_b = compute_gaussian_log_pdf_matrix(z_mat, means, covs)
    try:
        ll, final_gamma, _, _ = _baum_welch_training_e_step(
            final_log_b, _safe_log_probs(pi0), _safe_log_probs(trans)
        )
    except RegimeFitError:
        return None
    if not math.isfinite(ll):
        return None
    nk = np.sum(final_gamma, axis=0)
    if np.any(nk < min_occ_count):
        return None

    return (converged, n_iter, ll, pi0, trans, means, covs, nk)


def fit_hmm_regime_model(
    training_vectors: Sequence[FeatureVector],
    *,
    feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    config: HMMRegimeConfig | None = None,
    preprocessing_config: RegimePreprocessingConfig | None = None,
    training_start_utc: datetime | None = None,
    training_end_utc: datetime | None = None,
) -> FittedHMMArtifact:
    """Fit Gaussian HMM on training partition (forward filter only for downstream inference)."""
    cfg = config or HMMRegimeConfig()
    pre_cfg = preprocessing_config or RegimePreprocessingConfig()
    fids = tuple(feature_ids)
    if cfg.canonical_volatility_feature_id not in fids:
        raise RegimeValidationError(
            f"canonical_volatility_feature_id '{cfg.canonical_volatility_feature_id}' "
            f"must be present in feature_ids {fids}."
        )
    vol_idx = fids.index(cfg.canonical_volatility_feature_id)

    mat, _, _, fvers = extract_regime_feature_matrix(training_vectors, feature_ids=fids)
    n, d = mat.shape
    if n < cfg.min_samples_required:
        raise RegimeFitError(
            f"HMM fitting requires >= {cfg.min_samples_required} training samples; got {n}."
        )

    pre_art = fit_preprocessing_artifact(
        training_vectors,
        feature_ids=fids,
        config=pre_cfg,
        training_start_utc=training_start_utc,
        training_end_utc=training_end_utc,
    )
    z_mat = apply_preprocessing(mat, pre_art)

    best_res = None
    best_ll = -math.inf
    for restart in range(cfg.n_init):
        cand = _run_hmm_em_single_seed(
            z_mat,
            cfg,
            seed=cfg.random_seed + restart * 997,
            vol_feature_idx=vol_idx,
        )
        if cand is None:
            continue
        if cand[2] > best_ll:
            best_ll = cand[2]
            best_res = cand

    if best_res is None:
        raise RegimeFitError(
            f"All {cfg.n_init} HMM EM initializations suffered state collapse or numerical failure "
            f"(K={cfg.n_states}, N={n})."
        )

    converged, n_iter, ll, pi0, trans, means, covs, nk = best_res
    k = cfg.n_states
    centers_np = np.asarray(pre_art.centers, dtype=np.float64)
    scales_np = np.asarray(pre_art.scales, dtype=np.float64)
    perm = build_canonical_state_permutation(
        means_standardized=means,
        covariances_standardized=covs,
        centers=centers_np,
        scales=scales_np,
        vol_feature_idx=vol_idx,
    )
    perm_idx = list(perm)
    pi0_canon = pi0[perm_idx]
    pi0_canon = pi0_canon / float(np.sum(pi0_canon))
    trans_canon = trans[np.ix_(perm_idx, perm_idx)]
    trans_canon = trans_canon / np.sum(trans_canon, axis=1, keepdims=True)
    pi_stat = compute_stationary_distribution(trans_canon)
    weights = nk / float(n)

    emissions = build_gaussian_emissions_from_standardized(
        means_standardized=means,
        covariances_standardized=covs,
        weights=weights,
        occupancy_counts=nk,
        canonical_permutation=perm,
    )
    max_cond = max(em.condition_number for em in emissions)
    min_eig = min(em.min_eigenvalue for em in emissions)

    cov_params = (
        k * d
        if cfg.covariance_mode == CovarianceRegularizationMode.DIAGONAL_SHRINKAGE
        else k * (d * (d + 1) // 2)
    )
    p_free = (k - 1) + k * (k - 1) + k * d + cov_params
    aic = 2.0 * float(p_free) - 2.0 * ll
    bic = float(p_free) * math.log(float(n)) - 2.0 * ll

    state_defs = tuple(
        RegimeStateDefinition(
            raw_state_index=em.raw_index,
            canonical_state_index=em.canonical_index,
            canonical_label=em.canonical_label,
            economic_interpretation=(
                f"Statistical HMM state {em.canonical_index} ordered by ascending "
                f"{cfg.canonical_volatility_feature_id} centroid (descriptive label only)."
            ),
        )
        for em in emissions
    )
    art_payload = {
        "family": RegimeModelFamily.FORWARD_FILTERED_HMM.value,
        "cfg": cfg.model_dump(mode="json"),
        "pre_id": pre_art.artifact_id,
        "ll": round(ll, 10),
        "perm": perm_idx,
    }
    art_chk = compute_regime_sha256(art_payload)
    art_id = f"r3_hmm_{art_chk[:16]}"
    meta = FittedRegimeModelMetadata(
        artifact_id=art_id,
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version=cfg.model_version,
        canonical_instrument_id=pre_art.canonical_instrument_id,
        feature_ids=fids,
        feature_versions=fvers,
        training_start_utc=pre_art.training_start_utc,
        training_end_utc=pre_art.training_end_utc,
        training_max_available_at_utc=pre_art.training_max_available_at_utc,
        training_sample_count=n,
        preprocessing_artifact_id=pre_art.artifact_id,
        canonicalization_basis=CanonicalizationBasis.ASCENDING_VOLATILITY_CENTROID,
        state_definitions=state_defs,
        converged=converged,
        n_iterations_executed=n_iter,
        training_log_likelihood=ll,
        aic=aic,
        bic=bic,
        max_covariance_condition_number=max_cond,
        min_covariance_eigenvalue=min_eig,
        artifact_checksum_sha256=art_chk,
    )
    return FittedHMMArtifact(
        metadata=meta,
        config=cfg,
        preprocessing=pre_art,
        emissions=emissions,
        initial_distribution=tuple(float(x) for x in pi0_canon),
        stationary_distribution=tuple(float(x) for x in pi_stat),
        transition_matrix=tuple(
            tuple(float(trans_canon[r, c]) for c in range(k)) for r in range(k)
        ),
    )


def initial_hmm_filter_state(artifact: FittedHMMArtifact) -> HMMFilterState:
    """Build immutable starting causal forward-filter state from artifact configuration."""
    mode = artifact.config.init_distribution_mode
    k = artifact.config.n_states
    if mode == HMMInitDistributionMode.STATIONARY_DISTRIBUTION:
        dist = np.asarray(artifact.stationary_distribution, dtype=np.float64)
    elif mode == HMMInitDistributionMode.FITTED_INITIAL_PI:
        dist = np.asarray(artifact.initial_distribution, dtype=np.float64)
    else:
        dist = np.full(k, 1.0 / float(k), dtype=np.float64)
    log_dist = _safe_log_probs(dist)
    return HMMFilterState(
        prior_log_alpha=tuple(float(x) for x in log_dist),
        active_canonical_idx=None,
        dwell_bars=0,
        initialized=False,
    )


def forward_filter_step_from_arrays(
    *,
    z_row: NDArray[np.float64],
    prior_log_alpha: NDArray[np.float64],
    initialized: bool,
    transition_matrix: NDArray[np.float64],
    means: NDArray[np.float64],
    covariances: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Execute one strictly causal log-space HMM forward step P(S_t | y_{1:t}).

    Returns `(posterior_probs, next_log_alpha, log_predictive_likelihood)`.
    Uses ONLY prior state `alpha_{t-1|t-1}` and current observation `z_row`.
    """
    log_a = _safe_log_probs(transition_matrix)
    if not initialized:
        log_pred = prior_log_alpha.copy()
    else:
        log_pred = logsumexp_rows((prior_log_alpha[:, None] + log_a).T)
    log_b = compute_gaussian_log_pdf_matrix(z_row, means, covariances)[0]
    log_unnorm = log_pred + log_b
    log_z = logsumexp_1d(log_unnorm)
    if not math.isfinite(log_z):
        raise RegimeInferenceError(
            "HMM forward filter reached zero-probability support (all paths -inf)."
        )
    log_post = log_unnorm - log_z
    post = np.exp(np.clip(log_post, -745.0, 0.0))
    post_sum = float(np.sum(post))
    if not math.isfinite(post_sum) or post_sum <= 0.0:
        raise RegimeInferenceError("HMM forward filter posterior normalization failed.")
    post = post / post_sum
    log_post = _safe_log_probs(post)
    return post, log_post, log_z


def infer_hmm_step(
    artifact: FittedHMMArtifact,
    feature_vector: FeatureVector,
    *,
    prior_state: HMMFilterState | None = None,
    inference_timestamp_utc: datetime | None = None,
    enforce_causal_training_boundary: bool = True,
    is_burn_in: bool = False,
) -> tuple[RegimeInferenceResult, HMMFilterState]:
    """Execute single causal forward-filtered HMM inference step P(S_t | y_{1:t})."""
    state = prior_state if prior_state is not None else initial_hmm_filter_state(artifact)
    inf_ts = inference_timestamp_utc or feature_vector.prediction_timestamp_utc
    if inf_ts < feature_vector.prediction_timestamp_utc:
        raise RegimeCausalityError(
            "inference_timestamp_utc cannot precede feature_vector.prediction_timestamp_utc."
        )
    if feature_vector.canonical_instrument_id != artifact.metadata.canonical_instrument_id:
        raise RegimeValidationError(
            f"Instrument '{feature_vector.canonical_instrument_id}' mismatches artifact "
            f"'{artifact.metadata.canonical_instrument_id}'."
        )
    if (
        enforce_causal_training_boundary
        and not is_burn_in
        and feature_vector.prediction_timestamp_utc <= artifact.metadata.training_end_utc
    ):
        raise RegimeCausalityError(
            f"OOS inference time ({feature_vector.prediction_timestamp_utc.isoformat()}) must "
            f"postdate training_end_utc ({artifact.metadata.training_end_utc.isoformat()})."
        )

    pre = artifact.preprocessing
    fvers: dict[str, str] = {}
    origins: set[DataOrigin] = set()
    is_synth = False
    avail_list: list[datetime] = []
    obs_list: list[datetime] = []
    row: list[float] = []
    abstain_status: RegimeInferenceStatus | None = None
    abstain_reason: str | None = None

    for fid in pre.feature_ids:
        try:
            obs = feature_vector.get(fid)
        except Exception as exc:
            raise RegimeValidationError(f"Feature '{fid}' absent from FeatureVector.") from exc
        if obs.version != pre.feature_versions[fid]:
            raise RegimeValidationError(
                f"Feature '{fid}' version '{obs.version}' mismatches "
                f"artifact '{pre.feature_versions[fid]}'."
            )
        fvers[fid] = obs.version
        origins.update(obs.provenance.source_data_origins)
        is_synth = is_synth or obs.provenance.is_synthetic_source
        if obs.available_at_utc is not None:
            if obs.available_at_utc > inf_ts:
                raise RegimeCausalityError(
                    f"Feature '{fid}' available_at_utc exceeds inference timestamp."
                )
            avail_list.append(obs.available_at_utc)
        if obs.observation_timestamp_utc is not None:
            obs_list.append(obs.observation_timestamp_utc)
        if obs.status != FeatureObservationStatus.VALID or obs.value is None:
            if abstain_status is None:
                abstain_status = (
                    RegimeInferenceStatus.ABSTAINED_WARMUP
                    if obs.status == FeatureObservationStatus.WARMUP_INCOMPLETE
                    else RegimeInferenceStatus.ABSTAINED_MISSING_DATA
                )
                abstain_reason = (
                    f"HMM abstained because feature '{fid}' has status {obs.status.value}."
                )
            continue
        row.append(obs.value)

    prov = RegimeProvenance(
        feature_versions=fvers,
        source_data_origins=tuple(sorted(origins, key=lambda o: o.value)),
        is_synthetic_source=is_synth,
        training_start_utc=artifact.metadata.training_start_utc,
        training_end_utc=artifact.metadata.training_end_utc,
        preprocessing_artifact_id=pre.artifact_id,
        model_artifact_id=artifact.metadata.artifact_id,
        is_out_of_sample=not is_burn_in and enforce_causal_training_boundary,
    )
    if abstain_status is not None:
        # Preserve prior belief vector without corrupting Markov filter clock on gaps
        res = RegimeInferenceResult(
            canonical_instrument_id=feature_vector.canonical_instrument_id,
            observation_timestamp_utc=obs_list[-1] if obs_list else None,
            available_at_utc=avail_list[-1] if avail_list else None,
            inference_timestamp_utc=inf_ts,
            model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
            model_version=artifact.metadata.model_version,
            artifact_id=artifact.metadata.artifact_id,
            status=abstain_status,
            reason=abstain_reason,
            provenance=prov,
        )
        return res, state

    z_row = apply_preprocessing(np.asarray([row], dtype=np.float64), pre)
    means = np.asarray([e.mean_vector for e in artifact.emissions], dtype=np.float64)
    covs = np.asarray([e.covariance_matrix for e in artifact.emissions], dtype=np.float64)
    t_mat = np.asarray(artifact.transition_matrix, dtype=np.float64)

    post, next_log_alpha, log_z = forward_filter_step_from_arrays(
        z_row=z_row,
        prior_log_alpha=np.asarray(state.prior_log_alpha, dtype=np.float64),
        initialized=state.initialized,
        transition_matrix=t_mat,
        means=means,
        covariances=covs,
    )

    k = artifact.config.n_states
    labels = canonical_labels_for_k(k)
    raw_map = {f"hmm_state_{artifact.emissions[i].raw_index}": float(post[i]) for i in range(k)}
    prob_vec = RegimeProbabilityVector(
        canonical_labels=labels,
        probabilities=tuple(float(post[i]) for i in range(k)),
        raw_state_probabilities=raw_map,
        is_hard_rule_indicator=False,
    )
    best_canon = int(np.argmax(post))
    max_prob = float(post[best_canon])
    ent = prob_vec.normalized_entropy()
    is_uncertain = (
        max_prob < artifact.config.uncertainty_max_prob_threshold
        or ent > artifact.config.uncertainty_entropy_threshold
    )
    uncert_reason = f"max_posterior={max_prob:.4f}, entropy={ent:.4f}" if is_uncertain else None
    trans_occurred = (
        state.active_canonical_idx is not None and state.active_canonical_idx != best_canon
    )
    new_dwell = (
        1 if (state.active_canonical_idx is None or trans_occurred) else state.dwell_bars + 1
    )
    next_state = HMMFilterState(
        prior_log_alpha=tuple(float(x) for x in next_log_alpha),
        active_canonical_idx=best_canon,
        dwell_bars=new_dwell,
        initialized=True,
    )
    lbl = labels[best_canon]
    res = RegimeInferenceResult(
        canonical_instrument_id=feature_vector.canonical_instrument_id,
        observation_timestamp_utc=max(obs_list),
        available_at_utc=extract_feature_vector_availability_utc(feature_vector),
        inference_timestamp_utc=inf_ts,
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version=artifact.metadata.model_version,
        artifact_id=artifact.metadata.artifact_id,
        status=RegimeInferenceStatus.VALID_BURN_IN if is_burn_in else RegimeInferenceStatus.VALID,
        raw_state_id=f"hmm_state_{artifact.emissions[best_canon].raw_index}",
        canonical_state_id=best_canon,
        canonical_label=lbl,
        probability_vector=prob_vec,
        most_likely_regime=lbl,
        model_reported_max_probability=max_prob,
        posterior_entropy=ent,
        is_uncertain=is_uncertain,
        uncertainty_reason=uncert_reason,
        transition_occurred=trans_occurred,
        dwell_bars=new_dwell,
        is_forward_filtered=True,
        log_predictive_likelihood=log_z,
        provenance=prov,
    )
    return res, next_state


def infer_hmm_series(
    artifact: FittedHMMArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    burn_in_vectors: Sequence[FeatureVector] = (),
    initial_state: HMMFilterState | None = None,
    enforce_causal_training_boundary: bool = True,
) -> RegimeInferenceSeries:
    """Run causal forward-filtered HMM inference over optional burn-in + evaluation series."""
    if not feature_vectors:
        raise RegimeValidationError(
            "infer_hmm_series requires at least one evaluation FeatureVector."
        )
    state = initial_state if initial_state is not None else initial_hmm_filter_state(artifact)

    if burn_in_vectors:
        first_eval_ts = feature_vectors[0].prediction_timestamp_utc
        prev_b_ts: datetime | None = None
        for b_vec in burn_in_vectors:
            if b_vec.prediction_timestamp_utc >= first_eval_ts:
                raise RegimeCausalityError(
                    "burn_in_vectors must strictly precede evaluation feature_vectors."
                )
            if prev_b_ts is not None and b_vec.prediction_timestamp_utc <= prev_b_ts:
                raise RegimeCausalityError(
                    "burn_in_vectors must be ordered by strictly increasing "
                    "prediction_timestamp_utc."
                )
            prev_b_ts = b_vec.prediction_timestamp_utc
            _, state = infer_hmm_step(
                artifact,
                b_vec,
                prior_state=state,
                enforce_causal_training_boundary=False,
                is_burn_in=True,
            )

    results: list[RegimeInferenceResult] = []
    transitions: list[RegimeTransitionEvent] = []
    last_valid: RegimeInferenceResult | None = None
    prev_eval_ts: datetime | None = None

    for vec in feature_vectors:
        if prev_eval_ts is not None and vec.prediction_timestamp_utc <= prev_eval_ts:
            raise RegimeCausalityError(
                "feature_vectors must be ordered by strictly increasing prediction_timestamp_utc."
            )
        prev_eval_ts = vec.prediction_timestamp_utc
        prev_dwell = state.dwell_bars
        res, state = infer_hmm_step(
            artifact,
            vec,
            prior_state=state,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
            is_burn_in=False,
        )
        results.append(res)
        if res.status == RegimeInferenceStatus.VALID and res.canonical_label is not None:
            if (
                res.transition_occurred
                and last_valid is not None
                and last_valid.canonical_label is not None
                and last_valid.raw_state_id is not None
                and res.raw_state_id is not None
                and res.available_at_utc is not None
                and res.model_reported_max_probability is not None
            ):
                transitions.append(
                    RegimeTransitionEvent(
                        canonical_instrument_id=res.canonical_instrument_id,
                        transition_timestamp_utc=res.inference_timestamp_utc,
                        available_at_utc=res.available_at_utc,
                        from_raw_state_id=last_valid.raw_state_id,
                        to_raw_state_id=res.raw_state_id,
                        from_regime=last_valid.canonical_label,
                        to_regime=res.canonical_label,
                        prior_dwell_bars=max(prev_dwell, 1),
                        post_transition_probability=res.model_reported_max_probability,
                    )
                )
            last_valid = res

    labels = canonical_labels_for_k(artifact.config.n_states)
    diag = compute_regime_diagnostics(
        results,
        canonical_labels=labels,
        max_cov_condition_number=artifact.metadata.max_covariance_condition_number,
        min_cov_eigenvalue=artifact.metadata.min_covariance_eigenvalue,
    )
    if diag.valid_observations == len(results):
        s_status = RegimeSeriesStatus.SUCCESS
    elif diag.valid_observations == 0:
        s_status = RegimeSeriesStatus.FAILED
    else:
        s_status = RegimeSeriesStatus.PARTIAL_ABSTAINED

    return RegimeInferenceSeries(
        canonical_instrument_id=artifact.metadata.canonical_instrument_id,
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version=artifact.metadata.model_version,
        artifact_id=artifact.metadata.artifact_id,
        status=s_status,
        results=tuple(results),
        transitions=tuple(transitions),
        diagnostics=diag,
        series_checksum_sha256=compute_series_checksum(results),
    )

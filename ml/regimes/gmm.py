"""R2: Regularized Gaussian Mixture Model for causal market-regime classification."""

from __future__ import annotations

import math
from collections.abc import Sequence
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
    logsumexp_rows,
)
from ml.regimes.enums import (
    CanonicalizationBasis,
    CovarianceRegularizationMode,
    InitializationStrategy,
    RegimeInferenceStatus,
    RegimeModelFamily,
    RegimeSeriesStatus,
)
from ml.regimes.exceptions import (
    RegimeCausalityError,
    RegimeFitError,
    RegimeInferenceError,
    RegimeModelSelectionError,
    RegimeValidationError,
)
from ml.regimes.features import (
    DEFAULT_REGIME_FEATURE_IDS,
    apply_preprocessing,
    extract_feature_vector_availability_utc,
    extract_regime_feature_matrix,
    fit_preprocessing_artifact,
)
from ml.regimes.models import (
    FittedGMMArtifact,
    FittedRegimeModelMetadata,
    GMMRegimeConfig,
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
    "fit_gmm_regime_model",
    "infer_gmm_series",
    "infer_gmm_step",
    "initialize_gaussian_centers",
    "select_gmm_model_order_within_fold",
]


def initialize_gaussian_centers(
    z_mat: NDArray[np.float64],
    k: int,
    *,
    strategy: InitializationStrategy,
    seed: int,
    vol_feature_idx: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Deterministically initialize K means, covariances, and mixing weights on `(N, D)` data."""
    n, d = z_mat.shape
    if n < k:
        raise RegimeFitError(f"Cannot initialize {k} components from only {n} observations.")

    if strategy == InitializationStrategy.VOLATILITY_QUANTILES:
        vol_col = z_mat[:, vol_feature_idx]
        order = np.argsort(vol_col, kind="mergesort")
        splits = np.array_split(order, k)
        means = np.empty((k, d), dtype=np.float64)
        covs = np.empty((k, d, d), dtype=np.float64)
        weights = np.empty(k, dtype=np.float64)
        global_cov = np.cov(z_mat, rowvar=False, ddof=0)
        if global_cov.ndim == 0:
            global_cov = np.asarray([[float(global_cov)]], dtype=np.float64)
        for c, idx_arr in enumerate(splits):
            sub = z_mat[idx_arr]
            means[c] = np.mean(sub, axis=0)
            weights[c] = float(len(idx_arr)) / float(n)
            covs[c] = np.cov(sub, rowvar=False, ddof=0) if len(idx_arr) > 1 else global_cov.copy()
        return means, covs, weights, global_cov

    rng = np.random.Generator(np.random.PCG64(seed))
    first_idx = int(rng.integers(0, n))
    centers = [z_mat[first_idx].copy()]
    min_dist_sq = np.sum((z_mat - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        total = float(np.sum(min_dist_sq))
        if not math.isfinite(total) or total <= 1e-15:
            next_idx = int(rng.integers(0, n))
        else:
            probs = min_dist_sq / total
            next_idx = int(rng.choice(n, p=probs))
        centers.append(z_mat[next_idx].copy())
        dist_sq = np.sum((z_mat - centers[-1]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    means = np.asarray(centers, dtype=np.float64)
    dists = np.sum((z_mat[:, None, :] - means[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dists, axis=1)
    global_cov = np.cov(z_mat, rowvar=False, ddof=0)
    if global_cov.ndim == 0:
        global_cov = np.asarray([[float(global_cov)]], dtype=np.float64)

    covs = np.empty((k, d, d), dtype=np.float64)
    weights = np.empty(k, dtype=np.float64)
    for c in range(k):
        mask = labels == c
        cnt = int(np.sum(mask))
        if cnt > 1:
            sub = z_mat[mask]
            means[c] = np.mean(sub, axis=0)
            covs[c] = np.cov(sub, rowvar=False, ddof=0)
            weights[c] = float(cnt) / float(n)
        else:
            covs[c] = global_cov.copy()
            weights[c] = 1.0 / float(k)
    weights = weights / float(np.sum(weights))
    return means, covs, weights, global_cov


def _regularize_cov(
    cov: NDArray[np.float64],
    *,
    mode: CovarianceRegularizationMode,
    reg: float,
) -> NDArray[np.float64]:
    d = cov.shape[0]
    sym = 0.5 * (cov + cov.T)
    if mode == CovarianceRegularizationMode.DIAGONAL_SHRINKAGE:
        diag = np.diag(np.maximum(np.diag(sym), 0.0))
        return diag + reg * np.eye(d, dtype=np.float64)
    return sym + reg * np.eye(d, dtype=np.float64)


def _run_gmm_em_single_seed(
    z_mat: NDArray[np.float64],
    config: GMMRegimeConfig,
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
    ]
    | None
):
    n, d = z_mat.shape
    k = config.n_components
    min_occ_count = max(2.0, config.min_component_occupancy_ratio * float(n))

    means, raw_covs, weights, _ = initialize_gaussian_centers(
        z_mat,
        k,
        strategy=config.init_strategy,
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
    prev_ll: float | None = None
    converged = False
    n_iter = 0
    nk = weights * float(n)
    ll = -math.inf

    for it in range(1, config.max_iter + 1):
        n_iter = it
        log_pdfs = compute_gaussian_log_pdf_matrix(z_mat, means, covs)
        log_weighted = log_pdfs + np.log(np.maximum(weights, 1e-300))[None, :]
        log_norm = logsumexp_rows(log_weighted)
        ll = float(np.sum(log_norm))
        if not math.isfinite(ll):
            return None

        resp = np.exp(np.clip(log_weighted - log_norm[:, None], -745.0, 0.0))
        nk = np.sum(resp, axis=0)
        if np.any(nk < min_occ_count):
            return None

        # M-step
        new_weights = nk / float(n)
        new_means = (resp.T @ z_mat) / nk[:, None]
        new_covs = np.empty((k, d, d), dtype=np.float64)
        for c in range(k):
            diff = z_mat - new_means[c]
            weighted_diff = diff * resp[:, c : c + 1]
            emp_cov = (weighted_diff.T @ diff) / float(nk[c])
            new_covs[c] = _regularize_cov(
                emp_cov,
                mode=config.covariance_mode,
                reg=config.covariance_regularization,
            )

        weights = new_weights / float(np.sum(new_weights))
        means = new_means
        covs = new_covs

        if prev_ll is not None and abs(ll - prev_ll) <= config.tol:
            converged = True
            break
        prev_ll = ll

    # Re-evaluate final log-likelihood and occupancy on the returned M-step parameters
    try:
        final_log_pdfs = compute_gaussian_log_pdf_matrix(z_mat, means, covs)
    except RegimeFitError:
        return None
    final_log_w = final_log_pdfs + np.log(np.maximum(weights, 1e-300))[None, :]
    final_log_norm = logsumexp_rows(final_log_w)
    ll = float(np.sum(final_log_norm))
    if not math.isfinite(ll):
        return None
    final_resp = np.exp(np.clip(final_log_w - final_log_norm[:, None], -745.0, 0.0))
    nk = np.sum(final_resp, axis=0)
    if np.any(nk < min_occ_count):
        return None

    return (converged, n_iter, ll, weights, means, covs, nk)


def fit_gmm_regime_model(
    training_vectors: Sequence[FeatureVector],
    *,
    feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    config: GMMRegimeConfig | None = None,
    preprocessing_config: RegimePreprocessingConfig | None = None,
    training_start_utc: datetime | None = None,
    training_end_utc: datetime | None = None,
) -> FittedGMMArtifact:
    """Fit a regularized Gaussian Mixture Model strictly inside the training partition."""
    cfg = config or GMMRegimeConfig()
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
            f"GMM fitting requires >= {cfg.min_samples_required} training samples; got {n}."
        )

    pre_art = fit_preprocessing_artifact(
        training_vectors,
        feature_ids=fids,
        config=pre_cfg,
        training_start_utc=training_start_utc,
        training_end_utc=training_end_utc,
    )
    z_mat = apply_preprocessing(mat, pre_art)

    best_result = None
    best_ll = -math.inf
    for restart in range(cfg.n_init):
        candidate = _run_gmm_em_single_seed(
            z_mat,
            cfg,
            seed=cfg.random_seed + restart * 997,
            vol_feature_idx=vol_idx,
        )
        if candidate is None:
            continue
        if candidate[2] > best_ll:
            best_ll = candidate[2]
            best_result = candidate

    if best_result is None:
        raise RegimeFitError(
            f"All {cfg.n_init} GMM initializations failed or collapsed "
            f"(K={cfg.n_components}, N={n}, min_occupancy={cfg.min_component_occupancy_ratio})."
        )

    converged, n_iter, ll, weights, means, covs, nk = best_result
    k = cfg.n_components
    centers_np = np.asarray(pre_art.centers, dtype=np.float64)
    scales_np = np.asarray(pre_art.scales, dtype=np.float64)
    perm = build_canonical_state_permutation(
        means_standardized=means,
        covariances_standardized=covs,
        centers=centers_np,
        scales=scales_np,
        vol_feature_idx=vol_idx,
    )
    emissions = build_gaussian_emissions_from_standardized(
        means_standardized=means,
        covariances_standardized=covs,
        weights=weights,
        occupancy_counts=nk,
        canonical_permutation=perm,
    )
    max_cond = max(em.condition_number for em in emissions)
    min_eig = min(em.min_eigenvalue for em in emissions)

    if cfg.covariance_mode == CovarianceRegularizationMode.DIAGONAL_SHRINKAGE:
        cov_params = k * d
    else:
        cov_params = k * (d * (d + 1) // 2)
    p_free = (k - 1) + k * d + cov_params
    aic = 2.0 * float(p_free) - 2.0 * ll
    bic = float(p_free) * math.log(float(n)) - 2.0 * ll

    state_defs = tuple(
        RegimeStateDefinition(
            raw_state_index=em.raw_index,
            canonical_state_index=em.canonical_index,
            canonical_label=em.canonical_label,
            economic_interpretation=(
                f"Statistical GMM cluster {em.canonical_index} ordered by ascending "
                f"{cfg.canonical_volatility_feature_id} centroid (descriptive label only)."
            ),
        )
        for em in emissions
    )
    art_payload = {
        "family": RegimeModelFamily.REGULARIZED_GMM.value,
        "cfg": cfg.model_dump(mode="json"),
        "pre_id": pre_art.artifact_id,
        "ll": round(ll, 10),
        "perm": list(perm),
    }
    art_chk = compute_regime_sha256(art_payload)
    art_id = f"r2_gmm_{art_chk[:16]}"
    meta = FittedRegimeModelMetadata(
        artifact_id=art_id,
        model_family=RegimeModelFamily.REGULARIZED_GMM,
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
    return FittedGMMArtifact(
        metadata=meta,
        config=cfg,
        preprocessing=pre_art,
        emissions=emissions,
    )


def infer_gmm_step(
    artifact: FittedGMMArtifact,
    feature_vector: FeatureVector,
    *,
    prior_dominant_regime: str | None = None,
    prior_dwell_bars: int = 0,
    inference_timestamp_utc: datetime | None = None,
    enforce_causal_training_boundary: bool = True,
    is_burn_in: bool = False,
) -> RegimeInferenceResult:
    """Evaluate single causal point-in-time observation using a frozen GMM artifact."""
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
            f"OOS inference time ({feature_vector.prediction_timestamp_utc.isoformat()}) "
            f"must postdate training_end_utc ({artifact.metadata.training_end_utc.isoformat()})."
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
                    f"GMM abstained because feature '{fid}' has status {obs.status.value}."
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
        return RegimeInferenceResult(
            canonical_instrument_id=feature_vector.canonical_instrument_id,
            observation_timestamp_utc=obs_list[-1] if obs_list else None,
            available_at_utc=avail_list[-1] if avail_list else None,
            inference_timestamp_utc=inf_ts,
            model_family=RegimeModelFamily.REGULARIZED_GMM,
            model_version=artifact.metadata.model_version,
            artifact_id=artifact.metadata.artifact_id,
            status=abstain_status,
            reason=abstain_reason,
            provenance=prov,
        )

    z_row = apply_preprocessing(np.asarray([row], dtype=np.float64), pre)
    means = np.asarray([e.mean_vector for e in artifact.emissions], dtype=np.float64)
    covs = np.asarray([e.covariance_matrix for e in artifact.emissions], dtype=np.float64)
    weights = np.asarray([e.occupancy_weight for e in artifact.emissions], dtype=np.float64)

    log_pdfs = compute_gaussian_log_pdf_matrix(z_row, means, covs)
    log_joint = log_pdfs[0] + np.log(np.maximum(weights, 1e-300))
    log_z = float(logsumexp_rows(log_joint[None, :])[0])
    if not math.isfinite(log_z):
        raise RegimeInferenceError("GMM log marginal density underflowed / non-finite.")
    post = np.exp(log_joint - log_z)
    post = post / float(np.sum(post))

    k = artifact.config.n_components
    labels = canonical_labels_for_k(k)
    raw_map = {f"gmm_comp_{artifact.emissions[i].raw_index}": float(post[i]) for i in range(k)}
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
    raw_id = f"gmm_comp_{artifact.emissions[best_canon].raw_index}"
    lbl = labels[best_canon]
    trans = prior_dominant_regime is not None and prior_dominant_regime != lbl.value
    dwell = 1 if (prior_dominant_regime is None or trans) else prior_dwell_bars + 1

    return RegimeInferenceResult(
        canonical_instrument_id=feature_vector.canonical_instrument_id,
        observation_timestamp_utc=max(obs_list),
        available_at_utc=extract_feature_vector_availability_utc(feature_vector),
        inference_timestamp_utc=inf_ts,
        model_family=RegimeModelFamily.REGULARIZED_GMM,
        model_version=artifact.metadata.model_version,
        artifact_id=artifact.metadata.artifact_id,
        status=RegimeInferenceStatus.VALID_BURN_IN if is_burn_in else RegimeInferenceStatus.VALID,
        raw_state_id=raw_id,
        canonical_state_id=best_canon,
        canonical_label=lbl,
        probability_vector=prob_vec,
        most_likely_regime=lbl,
        model_reported_max_probability=max_prob,
        posterior_entropy=ent,
        is_uncertain=is_uncertain,
        uncertainty_reason=uncert_reason,
        transition_occurred=trans,
        dwell_bars=dwell,
        is_forward_filtered=True,
        log_predictive_likelihood=log_z,
        provenance=prov,
    )


def infer_gmm_series(
    artifact: FittedGMMArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    enforce_causal_training_boundary: bool = True,
) -> RegimeInferenceSeries:
    """Execute sequential deterministic causal inference over ordered observations."""
    if not feature_vectors:
        raise RegimeValidationError("infer_gmm_series requires at least one FeatureVector.")
    results: list[RegimeInferenceResult] = []
    transitions: list[RegimeTransitionEvent] = []
    prev_lbl: str | None = None
    prev_raw: str | None = None
    prev_canon_lbl = None
    prev_dwell = 0

    for vec in feature_vectors:
        res = infer_gmm_step(
            artifact,
            vec,
            prior_dominant_regime=prev_lbl,
            prior_dwell_bars=prev_dwell,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
        results.append(res)
        if res.status == RegimeInferenceStatus.VALID and res.canonical_label is not None:
            if (
                res.transition_occurred
                and prev_canon_lbl is not None
                and prev_raw is not None
                and res.raw_state_id is not None
                and res.available_at_utc is not None
                and res.model_reported_max_probability is not None
            ):
                transitions.append(
                    RegimeTransitionEvent(
                        canonical_instrument_id=res.canonical_instrument_id,
                        transition_timestamp_utc=res.inference_timestamp_utc,
                        available_at_utc=res.available_at_utc,
                        from_raw_state_id=prev_raw,
                        to_raw_state_id=res.raw_state_id,
                        from_regime=prev_canon_lbl,
                        to_regime=res.canonical_label,
                        prior_dwell_bars=max(prev_dwell, 1),
                        post_transition_probability=res.model_reported_max_probability,
                    )
                )
            prev_lbl = res.canonical_label.value
            prev_canon_lbl = res.canonical_label
            prev_raw = res.raw_state_id
            prev_dwell = res.dwell_bars

    labels = canonical_labels_for_k(artifact.config.n_components)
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
        model_family=RegimeModelFamily.REGULARIZED_GMM,
        model_version=artifact.metadata.model_version,
        artifact_id=artifact.metadata.artifact_id,
        status=s_status,
        results=tuple(results),
        transitions=tuple(transitions),
        diagnostics=diag,
        series_checksum_sha256=compute_series_checksum(results),
    )


def select_gmm_model_order_within_fold(
    training_vectors: Sequence[FeatureVector],
    *,
    validation_vectors: Sequence[FeatureVector] | None = None,
    candidate_k: Sequence[int] = (2, 3, 4),
    feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    base_config: GMMRegimeConfig | None = None,
    preprocessing_config: RegimePreprocessingConfig | None = None,
    fold_end_cutoff_utc: datetime | None = None,
) -> tuple[FittedGMMArtifact, dict[int, float]]:
    """Select GMM component count K strictly inside training/inner-validation fold boundaries.

    If `validation_vectors` is provided (from inner walk-forward split), scores K by held-in
    validation log-likelihood after fitting ONLY on `training_vectors`. Otherwise scores K by
    lowest BIC computed solely on `training_vectors` (never touching future test partitions).
    """
    if not training_vectors:
        raise RegimeModelSelectionError("training_vectors cannot be empty.")
    if not candidate_k:
        raise RegimeModelSelectionError("candidate_k cannot be empty.")
    cutoff = fold_end_cutoff_utc or training_vectors[-1].prediction_timestamp_utc
    if training_vectors[-1].prediction_timestamp_utc > cutoff:
        raise RegimeCausalityError("training_vectors exceed fold_end_cutoff_utc.")
    if validation_vectors is not None:
        if not validation_vectors:
            raise RegimeModelSelectionError("validation_vectors cannot be empty when supplied.")
        if (
            validation_vectors[0].prediction_timestamp_utc
            <= training_vectors[-1].prediction_timestamp_utc
        ):
            raise RegimeCausalityError(
                "Inner validation vectors must strictly follow training_vectors."
            )
        if validation_vectors[-1].prediction_timestamp_utc > cutoff:
            raise RegimeCausalityError(
                "Inner validation vectors exceed fold_end_cutoff_utc; leakage prevented."
            )

    cfg0 = base_config or GMMRegimeConfig()
    artifacts: dict[int, FittedGMMArtifact] = {}
    scores: dict[int, float] = {}

    for k in candidate_k:
        try:
            k_cfg = GMMRegimeConfig.model_validate(
                {**cfg0.model_dump(mode="python"), "n_components": k}
            )
            art = fit_gmm_regime_model(
                training_vectors,
                feature_ids=feature_ids,
                config=k_cfg,
                preprocessing_config=preprocessing_config,
                training_start_utc=training_vectors[0].prediction_timestamp_utc,
                training_end_utc=training_vectors[-1].prediction_timestamp_utc,
            )
        except RegimeFitError:
            continue
        if validation_vectors is not None:
            val_series = infer_gmm_series(
                art, validation_vectors, enforce_causal_training_boundary=True
            )
            ll_val = val_series.diagnostics.predictive_log_likelihood_sum
            if ll_val is not None:
                artifacts[k] = art
                scores[k] = ll_val
        else:
            if art.metadata.bic is not None:
                artifacts[k] = art
                # Store negated BIC so higher score wins uniformly
                scores[k] = -art.metadata.bic

    if not artifacts:
        raise RegimeModelSelectionError(
            f"All candidate K values {list(candidate_k)} failed non-degenerate fitting inside fold."
        )
    best_k = max(sorted(scores.keys()), key=lambda k_val: scores[k_val])
    return artifacts[best_k], scores

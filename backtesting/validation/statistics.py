"""Pure-Decimal multiple-testing controls, Deflated Sharpe Ratio & block bootstrap."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from backtesting.analytics.enums import MetricAvailabilityStatus
from backtesting.analytics.models import MetricValue
from backtesting.validation._common import (
    MAX_BOOTSTRAP_RESAMPLES,
    MAX_VALIDATION_OBSERVATIONS,
    deterministic_u01_sequence,
    isolated_validation_decimal_context,
    pure_decimal_sqrt,
    validate_validation_decimal,
    validate_validation_id,
    validate_validation_int,
    validate_validation_non_negative_decimal,
    validate_validation_positive_decimal,
)
from backtesting.validation.enums import BootstrapMethod, MultipleTestingDependenceMode
from backtesting.validation.exceptions import (
    ValidationResourceLimitError,
    ValidationStatisticalError,
)
from backtesting.validation.models import (
    BlockBootstrapInterval,
    BlockBootstrapSummary,
    DeflatedSharpeResult,
    FDRHypothesisResult,
    MultipleTestingSummary,
)
from core.greeks import standard_normal_pdf
from core.pricing import standard_normal_cdf

__all__ = [
    "compute_benjamini_hochberg_fdr",
    "compute_block_bootstrap_ci",
    "compute_deflated_sharpe_ratio",
    "inverse_standard_normal_cdf",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_THREE = Decimal("3")
_FOUR = Decimal("4")
_HALF = Decimal("0.5")
# Euler-Mascheroni constant gamma (60 digits) and e^-1 (60 digits) for B&LdP 2014 DSR
_EULER_GAMMA = Decimal("0.577215664901532860606512090082402431042159335939923598805767")
_EXP_MINUS_1 = Decimal("0.367879441171442321595523770161460867445811131031767834507837")


def _computed(name: str, value: Decimal, *, unit: str, formula: str) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=value,
        status=MetricAvailabilityStatus.COMPUTED,
        reason=None,
        unit=unit,
        formula=formula,
    )


def _undefined(
    name: str, status: MetricAvailabilityStatus, reason: str, *, unit: str, formula: str
) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=None,
        status=status,
        reason=reason,
        unit=unit,
        formula=formula,
    )


def inverse_standard_normal_cdf(prob: Decimal) -> Decimal:
    """Safeguarded Newton-bisection inverse of certified `core.pricing.standard_normal_cdf`."""
    p = validate_validation_decimal(prob, "prob")
    if p <= _ZERO or p >= _ONE:
        raise ValidationStatisticalError(
            f"Probability for inverse normal CDF must lie strictly in (0, 1); got {p}."
        )
    if p == _HALF:
        return _ZERO
    with isolated_validation_decimal_context():
        lo = Decimal("-12")
        hi = Decimal("12")
        # Expand bracket only for extreme tail probabilities below ~1e-32
        while standard_normal_cdf(lo) > p:
            lo *= _TWO
        while standard_normal_cdf(hi) < p:
            hi *= _TWO
        z = _ZERO
        for _ in range(120):
            cdf_z = standard_normal_cdf(z)
            err = cdf_z - p
            if abs(err) <= Decimal("1e-26") or (hi - lo) <= Decimal("1e-25"):
                break
            if err < _ZERO:
                lo = z
            else:
                hi = z
            pdf_z = standard_normal_pdf(z)
            cand = z - (err / pdf_z) if pdf_z > Decimal("1e-300") else (lo + hi) * _HALF
            z = cand if lo < cand < hi else (lo + hi) * _HALF
        return z


def compute_deflated_sharpe_ratio(
    *,
    observed_periodic_sharpe: Decimal,
    sample_size: int,
    num_trials: int,
    trial_sharpe_variance: Decimal,
    sample_skewness: Decimal = Decimal("0"),
    sample_excess_kurtosis: Decimal = Decimal("0"),
    average_trial_correlation: Decimal | None = None,
) -> DeflatedSharpeResult:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio strictly in pure Decimal.

    Notes on conventions:
      - `observed_periodic_sharpe` and `trial_sharpe_variance` are non-annualized periodic
        Sharpe quantities matching sample returns.
      - `sample_excess_kurtosis` is Fisher excess kurtosis (`kurtosis - 3`), so the B&LdP
        raw-kurtosis term `(kappa - 1) / 4` equals `(excess_kurtosis + 2) / 4`.
      - When `average_trial_correlation` in `[0, 1]` is provided, reports effective independent
        trials `N_eff = 1 + (N - 1) * (1 - rho_avg)` alongside raw `num_trials`.
    """
    sr_hat = validate_validation_decimal(observed_periodic_sharpe, "observed_periodic_sharpe")
    n_obs = validate_validation_int(
        sample_size, "sample_size", minimum=1, maximum=MAX_VALIDATION_OBSERVATIONS
    )
    n_trials = validate_validation_int(num_trials, "num_trials", minimum=1)
    var_sr = validate_validation_non_negative_decimal(
        trial_sharpe_variance, "trial_sharpe_variance"
    )
    skew = validate_validation_decimal(sample_skewness, "sample_skewness")
    ex_kurt = validate_validation_decimal(sample_excess_kurtosis, "sample_excess_kurtosis")

    n_eff: Decimal | None = None
    dep_desc = (
        "Assumes weakly stationary non-normal return innovations with Bailey-Lopez de Prado (2014) "
        "extreme-value null hurdle across tested trial Sharpe variance."
    )
    limits: list[str] = [
        "DSR evaluates statistical selection-bias odds only and does not prove future alpha."
    ]
    if average_trial_correlation is not None:
        rho = validate_validation_decimal(average_trial_correlation, "average_trial_correlation")
        if rho < Decimal("-1") or rho > _ONE:
            raise ValidationStatisticalError("average_trial_correlation must lie in [-1, 1].")
        with isolated_validation_decimal_context():
            rho_pos = max(_ZERO, rho)
            n_eff = _ONE + Decimal(n_trials - 1) * (_ONE - rho_pos)
            limits.append(
                f"Estimated N_eff = {n_eff} under average positive trial correlation rho={rho}."
            )

    with isolated_validation_decimal_context():
        if n_trials > 1:
            p1 = _ONE - (_ONE / Decimal(n_trials))
            p2 = _ONE - (_EXP_MINUS_1 / Decimal(n_trials))
            z1 = inverse_standard_normal_cdf(p1)
            z2 = inverse_standard_normal_cdf(p2)
            sr0_star = pure_decimal_sqrt(var_sr, field_name="trial_sharpe_variance") * (
                (_ONE - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2
            )
        else:
            sr0_star = _ZERO

        sr0_m = _computed(
            "expected_max_null_sharpe",
            sr0_star,
            unit="ratio",
            formula="sqrt(V[SR_k]) * ((1 - gamma)*Phi^-1(1 - 1/N) + gamma*Phi^-1(1 - 1/(N*e)))",
        )

        if n_obs < 4:
            dsr_m = _undefined(
                "deflated_sharpe_probability",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                f"DSR requires >= 4 observations (T - 1 moment stability); got {n_obs}.",
                unit="probability",
                formula="Phi((SR - SR0*) * sqrt(T - 1) / sqrt(1 - g3*SR + ((e4+2)/4)*SR^2))",
            )
            return DeflatedSharpeResult(
                deflated_sharpe_probability=dsr_m,
                expected_max_null_sharpe=sr0_m,
                observed_periodic_sharpe=sr_hat,
                sample_size=n_obs,
                num_trials=n_trials,
                effective_num_trials=n_eff,
                trial_sharpe_variance=var_sr,
                sample_skewness=skew,
                sample_excess_kurtosis=ex_kurt,
                dependence_assumption=dep_desc,
                statistical_limitations=tuple(limits),
            )

        if n_trials > 1 and var_sr == _ZERO:
            limits.append(
                "trial_sharpe_variance == 0 across >1 trials collapses null hurdle SR0* to 0."
            )

        denom_inside = _ONE - (skew * sr_hat) + (((ex_kurt + _TWO) / _FOUR) * sr_hat * sr_hat)
        if denom_inside <= _ZERO:
            dsr_m = _undefined(
                "deflated_sharpe_probability",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                f"Non-positive DSR variance adjustment factor ({denom_inside}).",
                unit="probability",
                formula="Phi((SR - SR0*) * sqrt(T - 1) / sqrt(1 - g3*SR + ((e4+2)/4)*SR^2))",
            )
            return DeflatedSharpeResult(
                deflated_sharpe_probability=dsr_m,
                expected_max_null_sharpe=sr0_m,
                observed_periodic_sharpe=sr_hat,
                sample_size=n_obs,
                num_trials=n_trials,
                effective_num_trials=n_eff,
                trial_sharpe_variance=var_sr,
                sample_skewness=skew,
                sample_excess_kurtosis=ex_kurt,
                dependence_assumption=dep_desc,
                statistical_limitations=tuple(limits),
            )

        z_dsr = ((sr_hat - sr0_star) * pure_decimal_sqrt(Decimal(n_obs - 1))) / pure_decimal_sqrt(
            denom_inside
        )
        dsr_prob = standard_normal_cdf(z_dsr)
        dsr_m = _computed(
            "deflated_sharpe_probability",
            dsr_prob,
            unit="probability",
            formula="Phi((SR - SR0*) * sqrt(T - 1) / sqrt(1 - g3*SR + ((e4+2)/4)*SR^2))",
        )

    return DeflatedSharpeResult(
        deflated_sharpe_probability=dsr_m,
        expected_max_null_sharpe=sr0_m,
        observed_periodic_sharpe=sr_hat,
        sample_size=n_obs,
        num_trials=n_trials,
        effective_num_trials=n_eff,
        trial_sharpe_variance=var_sr,
        sample_skewness=skew,
        sample_excess_kurtosis=ex_kurt,
        dependence_assumption=dep_desc,
        statistical_limitations=tuple(limits),
    )


def compute_benjamini_hochberg_fdr(
    *,
    p_values: Sequence[tuple[str, Decimal]],
    alpha: Decimal = Decimal("0.05"),
    dependence_mode: MultipleTestingDependenceMode = (
        MultipleTestingDependenceMode.INDEPENDENT_OR_PRDS
    ),
) -> MultipleTestingSummary:
    """Compute Benjamini-Hochberg / Benjamini-Yekutieli adjusted q-values cleanly in Decimal."""
    if isinstance(p_values, (str, bytes)) or not isinstance(p_values, Sequence):
        raise ValidationStatisticalError("p_values must be a sequence of (hypothesis_id, p_value).")
    if not p_values:
        raise ValidationStatisticalError("FDR control requires at least 1 hypothesis.")
    clean_alpha = validate_validation_positive_decimal(alpha, "alpha")
    if clean_alpha > _ONE:
        raise ValidationStatisticalError("alpha cannot exceed 1.")

    seen: set[str] = set()
    cleaned: list[tuple[str, Decimal]] = []
    for idx, pair in enumerate(p_values):
        hid = validate_validation_id(pair[0], f"p_values[{idx}].id")
        if hid in seen:
            raise ValidationStatisticalError(f"Duplicate hypothesis_id '{hid}' in p_values.")
        seen.add(hid)
        pv = validate_validation_non_negative_decimal(pair[1], f"p_values[{idx}].p_value")
        if pv > _ONE:
            raise ValidationStatisticalError(f"p_value for '{hid}' exceeds 1: {pv}.")
        cleaned.append((hid, pv))

    m = len(cleaned)
    indexed = sorted(enumerate(cleaned), key=lambda item: (item[1][1], item[1][0]))

    with isolated_validation_decimal_context():
        c_m = (
            _ONE
            if dependence_mode == MultipleTestingDependenceMode.INDEPENDENT_OR_PRDS
            else sum((_ONE / Decimal(k) for k in range(1, m + 1)), _ZERO)
        )
        m_scaled = Decimal(m) * c_m
        adj_sorted = [_ZERO] * m
        running_min = _ONE
        for rank_idx in range(m - 1, -1, -1):
            _, (_, pv) = indexed[rank_idx]
            rank = Decimal(rank_idx + 1)
            raw_adj = min(_ONE, (m_scaled * pv) / rank)
            if raw_adj < running_min:
                running_min = raw_adj
            adj_sorted[rank_idx] = running_min

    out_by_orig_idx: dict[int, FDRHypothesisResult] = {}
    rej_cnt = 0
    for rank_idx, (orig_idx, (hid, pv)) in enumerate(indexed):
        q_val = adj_sorted[rank_idx]
        rej = q_val <= clean_alpha
        if rej:
            rej_cnt += 1
        out_by_orig_idx[orig_idx] = FDRHypothesisResult(
            hypothesis_id=hid,
            raw_p_value=pv,
            adjusted_q_value=q_val,
            rank=rank_idx + 1,
            rejected_null=rej,
        )

    lim = (
        "Assumes independent or PRDS test statistics across strategy parameter configurations."
        if dependence_mode == MultipleTestingDependenceMode.INDEPENDENT_OR_PRDS
        else "Applies Benjamini-Yekutieli harmonic adjustment for arbitrary dependence."
    )
    return MultipleTestingSummary(
        alpha=clean_alpha,
        dependence_mode=dependence_mode,
        total_hypotheses=m,
        rejected_count=rej_cnt,
        results=tuple(out_by_orig_idx[i] for i in range(m)),
        limitations=(
            lim,
            "FDR rejection reflects in-sample hypothesis ranking only, not forward profitability.",
        ),
    )


def _empirical_quantile(sorted_vals: Sequence[Decimal], q: Decimal) -> Decimal:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * Decimal(n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - Decimal(lo)
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _series_metrics(rets: Sequence[Decimal]) -> tuple[Decimal, Decimal | None, Decimal]:
    n = len(rets)
    mean_r = sum(rets, _ZERO) / Decimal(n)
    var_r = sum(((r - mean_r) * (r - mean_r) for r in rets), _ZERO) / Decimal(n - 1)
    std_r = pure_decimal_sqrt(var_r, field_name="boot_var")
    sharpe_p: Decimal | None = (mean_r / std_r) if std_r > _ZERO else None
    wealth = _ONE
    hwm = _ONE
    mdd = _ZERO
    for r in rets:
        wealth = max(_ZERO, wealth * (_ONE + r))
        if wealth > hwm:
            hwm = wealth
        if hwm > _ZERO:
            dd = max(_ZERO, (hwm - wealth) / hwm)
            if dd > mdd:
                mdd = dd
    return mean_r, sharpe_p, mdd


def compute_block_bootstrap_ci(
    *,
    periodic_returns: Sequence[Decimal],
    method: BootstrapMethod = BootstrapMethod.STATIONARY_GEOMETRIC,
    mean_block_length: int = 5,
    num_resamples: int = 200,
    confidence_level: Decimal = Decimal("0.95"),
    seed: int = 42,
) -> BlockBootstrapSummary:
    """Compute deterministic stationary/circular block bootstrap confidence intervals."""
    if isinstance(periodic_returns, (str, bytes)) or not isinstance(periodic_returns, Sequence):
        raise ValidationStatisticalError("periodic_returns must be a sequence.")
    n = len(periodic_returns)
    if n < 4:
        raise ValidationStatisticalError("Block bootstrap requires >= 4 periodic returns.")
    if n > MAX_VALIDATION_OBSERVATIONS:
        raise ValidationResourceLimitError("periodic_returns exceeds MAX_VALIDATION_OBSERVATIONS.")
    b_len = validate_validation_int(mean_block_length, "mean_block_length", minimum=1, maximum=n)
    n_rep = validate_validation_int(
        num_resamples, "num_resamples", minimum=10, maximum=MAX_BOOTSTRAP_RESAMPLES
    )
    conf = validate_validation_positive_decimal(confidence_level, "confidence_level")
    if conf >= _ONE:
        raise ValidationStatisticalError("confidence_level must be < 1.")
    clean_seed = validate_validation_int(seed, "seed", minimum=0)

    cleaned = [
        validate_validation_decimal(r, f"periodic_returns[{i}]")
        for i, r in enumerate(periodic_returns)
    ]

    # Pre-draw deterministic U[0, 1) draws sufficient for all resamples (2 draws per step max)
    u_draws = deterministic_u01_sequence(seed=clean_seed, count=n_rep * n * 2 + 4)
    u_idx = 0

    with isolated_validation_decimal_context():
        p_new_block = _ONE / Decimal(b_len)
        pt_mean, pt_sharpe, pt_mdd = _series_metrics(cleaned)

        boot_means: list[Decimal] = []
        boot_sharpes: list[Decimal] = []
        boot_mdds: list[Decimal] = []

        for _ in range(n_rep):
            sample: list[Decimal] = []
            if method == BootstrapMethod.STATIONARY_GEOMETRIC:
                idx_pos = int((u_draws[u_idx] * Decimal(n)).to_integral_value()) % n
                u_idx += 1
                while len(sample) < n:
                    sample.append(cleaned[idx_pos])
                    if len(sample) >= n:
                        break
                    if u_draws[u_idx] < p_new_block:
                        u_idx += 1
                        idx_pos = int((u_draws[u_idx] * Decimal(n)).to_integral_value()) % n
                        u_idx += 1
                    else:
                        u_idx += 1
                        idx_pos = (idx_pos + 1) % n
            else:
                while len(sample) < n:
                    start_pos = int((u_draws[u_idx] * Decimal(n)).to_integral_value()) % n
                    u_idx += 1
                    for step in range(b_len):
                        if len(sample) >= n:
                            break
                        sample.append(cleaned[(start_pos + step) % n])

            bm, bs, bd = _series_metrics(sample)
            boot_means.append(bm)
            if bs is not None:
                boot_sharpes.append(bs)
            boot_mdds.append(bd)

        boot_means.sort()
        boot_mdds.sort()
        alpha_half = (_ONE - conf) * _HALF
        q_lo = alpha_half
        q_hi = _ONE - alpha_half

        mean_ci = BlockBootstrapInterval(
            metric_name="mean_periodic_return",
            point_estimate=_computed(
                "mean_periodic_return", pt_mean, unit="ratio", formula="mean(r)"
            ),
            lower_bound=_computed(
                "mean_periodic_return_ci_lo",
                _empirical_quantile(boot_means, q_lo),
                unit="ratio",
                formula="bootstrap_quantile_lo",
            ),
            upper_bound=_computed(
                "mean_periodic_return_ci_hi",
                _empirical_quantile(boot_means, q_hi),
                unit="ratio",
                formula="bootstrap_quantile_hi",
            ),
            confidence_level=conf,
        )
        mdd_ci = BlockBootstrapInterval(
            metric_name="max_drawdown_fraction",
            point_estimate=_computed(
                "max_drawdown_fraction", pt_mdd, unit="ratio", formula="max((H - W)/H)"
            ),
            lower_bound=_computed(
                "max_drawdown_ci_lo",
                _empirical_quantile(boot_mdds, q_lo),
                unit="ratio",
                formula="bootstrap_quantile_lo",
            ),
            upper_bound=_computed(
                "max_drawdown_ci_hi",
                _empirical_quantile(boot_mdds, q_hi),
                unit="ratio",
                formula="bootstrap_quantile_hi",
            ),
            confidence_level=conf,
        )

        if pt_sharpe is not None and len(boot_sharpes) == n_rep:
            boot_sharpes.sort()
            sh_ci = BlockBootstrapInterval(
                metric_name="periodic_sharpe",
                point_estimate=_computed(
                    "periodic_sharpe", pt_sharpe, unit="ratio", formula="mean(r)/std(r)"
                ),
                lower_bound=_computed(
                    "periodic_sharpe_ci_lo",
                    _empirical_quantile(boot_sharpes, q_lo),
                    unit="ratio",
                    formula="bootstrap_quantile_lo",
                ),
                upper_bound=_computed(
                    "periodic_sharpe_ci_hi",
                    _empirical_quantile(boot_sharpes, q_hi),
                    unit="ratio",
                    formula="bootstrap_quantile_hi",
                ),
                confidence_level=conf,
            )
        else:
            reason_sh = "Zero variance in observed or bootstrap sample prevents finite Sharpe CI."
            sh_ci = BlockBootstrapInterval(
                metric_name="periodic_sharpe",
                point_estimate=(
                    _computed("periodic_sharpe", pt_sharpe, unit="ratio", formula="mean(r)/std(r)")
                    if pt_sharpe is not None
                    else _undefined(
                        "periodic_sharpe",
                        MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                        reason_sh,
                        unit="ratio",
                        formula="mean(r)/std(r)",
                    )
                ),
                lower_bound=_undefined(
                    "periodic_sharpe_ci_lo",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason_sh,
                    unit="ratio",
                    formula="bootstrap_quantile_lo",
                ),
                upper_bound=_undefined(
                    "periodic_sharpe_ci_hi",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason_sh,
                    unit="ratio",
                    formula="bootstrap_quantile_hi",
                ),
                confidence_level=conf,
            )

    dep_msg = (
        f"Assumes short-range weak serial dependence captured over mean block length L={b_len} "
        f"({method.value}); deterministic SHA-256 counter resampling with seed={clean_seed}."
    )
    return BlockBootstrapSummary(
        method=method,
        seed=clean_seed,
        num_resamples=n_rep,
        mean_block_length=b_len,
        sample_size=n,
        mean_return_ci=mean_ci,
        periodic_sharpe_ci=sh_ci,
        max_drawdown_ci=mdd_ci,
        dependence_assumption=dep_msg,
    )

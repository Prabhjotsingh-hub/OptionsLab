"""Pure-Decimal Expected Shortfall tests: McNeil-Frey, Acerbi-Szekely Z1/Z2 & severity."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from backtesting.analytics.enums import MetricAvailabilityStatus
from backtesting.analytics.models import MetricValue
from backtesting.risk_validation._common import (
    MAX_RISK_BOOTSTRAP_RESAMPLES,
    MAX_TAIL_EXCEEDANCES,
    isolated_risk_backtest_decimal_context,
    pure_decimal_sqrt,
    standard_normal_two_sided_pvalue,
    validate_risk_confidence,
    validate_risk_int,
)
from backtesting.risk_validation.enums import CalibrationVerdict, RiskBacktestWarningCode
from backtesting.risk_validation.exceptions import (
    RiskBacktestResourceLimitError,
    RiskStatisticalError,
)
from backtesting.risk_validation.models import (
    AcerbiSzekelyZ1Result,
    AcerbiSzekelyZ2Result,
    AlignedRiskSeries,
    ESCalibrationResult,
    McNeilFreyResult,
    RiskObservationPair,
)
from backtesting.validation._common import deterministic_u01_sequence
from core.pricing import standard_normal_cdf

__all__ = [
    "evaluate_es_calibration",
    "run_acerbi_szekely_z1_test",
    "run_acerbi_szekely_z2_test",
    "run_mcneil_frey_test",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_DEFAULT_SIG = Decimal("0.05")
_DEFAULT_RESAMPLES = 1_000
_DEFAULT_SEED = 109_001
_MAX_U01_CHUNK = 2_000_000


def _computed(name: str, val: Decimal, *, unit: str, formula: str) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=val,
        status=MetricAvailabilityStatus.COMPUTED,
        reason=None,
        unit=unit,
        formula=formula,
    )


def _undefined(
    name: str,
    status: MetricAvailabilityStatus,
    reason: str,
    *,
    unit: str,
    formula: str,
) -> MetricValue:
    return MetricValue(
        metric_name=name,
        value=None,
        status=status,
        reason=reason,
        unit=unit,
        formula=formula,
    )


def _deterministic_centered_one_sample_bootstrap(
    *,
    centered_values: Sequence[Decimal],
    observed_stat: Decimal,
    observed_mean: Decimal,
    use_studentized: bool,
    bootstrap_resamples: int,
    seed: int,
    tail: str,
) -> tuple[Decimal, Decimal]:
    """Run deterministic SHA-256 empirical bootstrap p-values (`two_sided`, `upper`, or `lower`).

    Returns `(two_sided_pvalue, one_sided_pvalue)` in pure 64-digit Decimal.
    """
    m = len(centered_values)
    m_dec = Decimal(m)
    m_minus_1 = Decimal(m - 1)
    sqrt_m = pure_decimal_sqrt(m_dec, field_name="m")

    draws_per_chunk = max(1, _MAX_U01_CHUNK // m)
    two_hits = 0
    one_hits = 0
    done = 0
    chunk_idx = 0

    while done < bootstrap_resamples:
        batch = min(draws_per_chunk, bootstrap_resamples - done)
        u01 = deterministic_u01_sequence(seed=seed + chunk_idx, count=batch * m)
        chunk_idx += 1
        pos = 0
        for _ in range(batch):
            sample_vals: list[Decimal] = []
            s_sum = _ZERO
            for _j in range(m):
                idx = int((u01[pos] * m_dec).to_integral_value(rounding="ROUND_FLOOR"))
                if idx >= m:
                    idx = m - 1
                v = centered_values[idx]
                sample_vals.append(v)
                s_sum += v
                pos += 1

            b_mean = s_sum / m_dec
            if use_studentized:
                ssq = _ZERO
                for v in sample_vals:
                    d = v - b_mean
                    ssq += d * d
                if ssq > _ZERO:
                    b_se = pure_decimal_sqrt(ssq / m_minus_1, field_name="boot_sd") / sqrt_m
                    stat_b = b_mean / b_se
                    if abs(stat_b) >= abs(observed_stat):
                        two_hits += 1
                    if tail == "upper":
                        if stat_b >= observed_stat:
                            one_hits += 1
                    elif stat_b <= observed_stat:
                        one_hits += 1
                    continue

            if abs(b_mean) >= abs(observed_mean):
                two_hits += 1
            if tail == "upper":
                if b_mean >= observed_mean:
                    one_hits += 1
            elif b_mean <= observed_mean:
                one_hits += 1
        done += batch

    denom = Decimal(bootstrap_resamples)
    return Decimal(two_hits) / denom, Decimal(one_hits) / denom


def run_mcneil_frey_test(
    *,
    exceedance_pairs: Sequence[RiskObservationPair],
    min_exceedances: int = 3,
    bootstrap_resamples: int = _DEFAULT_RESAMPLES,
    seed: int = _DEFAULT_SEED,
    significance_level: Decimal = _DEFAULT_SIG,
) -> McNeilFreyResult:
    """Evaluate McNeil & Frey (2000) standardized tail exceedance residual test."""
    min_exc = validate_risk_int(min_exceedances, "min_exceedances", minimum=2, maximum=1_000)
    resamples = validate_risk_int(
        bootstrap_resamples,
        "bootstrap_resamples",
        minimum=50,
        maximum=MAX_RISK_BOOTSTRAP_RESAMPLES,
    )
    clean_seed = validate_risk_int(seed, "seed", minimum=0)
    sig = validate_risk_confidence(significance_level, "significance_level")

    exc_list = list(exceedance_pairs)
    m = len(exc_list)
    if m > MAX_TAIL_EXCEEDANCES:
        raise RiskBacktestResourceLimitError(
            f"Exceedance count ({m}) exceeds maximum ({MAX_TAIL_EXCEEDANCES})."
        )

    if m < min_exc:
        reason = f"McNeil-Frey test requires at least {min_exc} VaR exceedances; observed {m}."
        return McNeilFreyResult(
            exceedance_count=m,
            min_exceedances_required=min_exc,
            used_fallback_scale=False,
            mean_raw_residual=_undefined(
                "mean_raw_residual",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="currency",
                formula="mean(L_t - ES_t | L_t > VaR_t)",
            ),
            mean_standardized_residual=_undefined(
                "mean_standardized_residual",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="dimensionless",
                formula="mean((L_t - ES_t) / sigma_t)",
            ),
            std_standardized_residual=_undefined(
                "std_standardized_residual",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="dimensionless",
                formula="std((L_t - ES_t) / sigma_t)",
            ),
            t_statistic=_undefined(
                "mcneil_frey_t_statistic",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="t_statistic",
                formula="sqrt(M) * mean_r / std_r",
            ),
            two_sided_normal_pvalue=_undefined(
                "mcneil_frey_two_sided_normal_pvalue",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="probability",
                formula="2 * Phi(-|T|)",
            ),
            one_sided_underestimation_pvalue=_undefined(
                "mcneil_frey_one_sided_pvalue",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="probability",
                formula="1 - Phi(T)",
            ),
            bootstrap_two_sided_pvalue=_undefined(
                "mcneil_frey_bootstrap_two_sided_pvalue",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="probability",
                formula="Centered exceedance bootstrap P(|T*| >= |T|)",
            ),
            bootstrap_one_sided_pvalue=_undefined(
                "mcneil_frey_bootstrap_one_sided_pvalue",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="probability",
                formula="Centered exceedance bootstrap P(T* >= T)",
            ),
            bootstrap_resamples=resamples,
            significance_level=sig,
            rejected_null=None,
        )

    use_fallback = any(p.forecast.predictive_std_dev is None for p in exc_list)
    with isolated_risk_backtest_decimal_context():
        m_dec = Decimal(m)
        raw_res = [p.outcome.realized_loss - p.forecast.expected_shortfall_loss for p in exc_list]
        mean_raw = sum(raw_res, _ZERO) / m_dec

        scales: list[Decimal] = []
        zero_scale = False
        for pair in exc_list:
            if not use_fallback and pair.forecast.predictive_std_dev is not None:
                scales.append(pair.forecast.predictive_std_dev)
            else:
                spread = abs(pair.forecast.expected_shortfall_loss - pair.forecast.var_loss)
                alt = abs(pair.forecast.expected_shortfall_loss)
                scale = spread if spread > _ZERO else alt
                if scale <= _ZERO:
                    zero_scale = True
                    break
                scales.append(scale)

        if zero_scale:
            reason = "Zero residual scale denominator across one or more VaR exceedances."
            return McNeilFreyResult(
                exceedance_count=m,
                min_exceedances_required=min_exc,
                used_fallback_scale=True,
                mean_raw_residual=_computed(
                    "mean_raw_residual",
                    mean_raw,
                    unit="currency",
                    formula="mean(L_t - ES_t | L_t > VaR_t)",
                ),
                mean_standardized_residual=_undefined(
                    "mean_standardized_residual",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="dimensionless",
                    formula="mean((L_t - ES_t) / sigma_t)",
                ),
                std_standardized_residual=_undefined(
                    "std_standardized_residual",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="dimensionless",
                    formula="std((L_t - ES_t) / sigma_t)",
                ),
                t_statistic=_undefined(
                    "mcneil_frey_t_statistic",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="t_statistic",
                    formula="sqrt(M) * mean_r / std_r",
                ),
                two_sided_normal_pvalue=_undefined(
                    "mcneil_frey_two_sided_normal_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="2 * Phi(-|T|)",
                ),
                one_sided_underestimation_pvalue=_undefined(
                    "mcneil_frey_one_sided_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="1 - Phi(T)",
                ),
                bootstrap_two_sided_pvalue=_undefined(
                    "mcneil_frey_bootstrap_two_sided_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="Centered exceedance bootstrap P(|T*| >= |T|)",
                ),
                bootstrap_one_sided_pvalue=_undefined(
                    "mcneil_frey_bootstrap_one_sided_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="Centered exceedance bootstrap P(T* >= T)",
                ),
                bootstrap_resamples=resamples,
                significance_level=sig,
                rejected_null=None,
            )

        std_res = [r / sc for r, sc in zip(raw_res, scales, strict=True)]
        mean_r = sum(std_res, _ZERO) / m_dec
        ssq = sum(((r - mean_r) * (r - mean_r) for r in std_res), _ZERO)
        sd_r = pure_decimal_sqrt(ssq / Decimal(m - 1), field_name="mcneil_frey_sd")

        if sd_r == _ZERO:
            reason = "Standardized exceedance residuals have zero sample dispersion."
            return McNeilFreyResult(
                exceedance_count=m,
                min_exceedances_required=min_exc,
                used_fallback_scale=use_fallback,
                mean_raw_residual=_computed(
                    "mean_raw_residual",
                    mean_raw,
                    unit="currency",
                    formula="mean(L_t - ES_t | L_t > VaR_t)",
                ),
                mean_standardized_residual=_computed(
                    "mean_standardized_residual",
                    mean_r,
                    unit="dimensionless",
                    formula="mean((L_t - ES_t) / sigma_t)",
                ),
                std_standardized_residual=_computed(
                    "std_standardized_residual",
                    _ZERO,
                    unit="dimensionless",
                    formula="std((L_t - ES_t) / sigma_t)",
                ),
                t_statistic=_undefined(
                    "mcneil_frey_t_statistic",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="t_statistic",
                    formula="sqrt(M) * mean_r / std_r",
                ),
                two_sided_normal_pvalue=_undefined(
                    "mcneil_frey_two_sided_normal_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="2 * Phi(-|T|)",
                ),
                one_sided_underestimation_pvalue=_undefined(
                    "mcneil_frey_one_sided_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="1 - Phi(T)",
                ),
                bootstrap_two_sided_pvalue=_undefined(
                    "mcneil_frey_bootstrap_two_sided_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="Centered exceedance bootstrap P(|T*| >= |T|)",
                ),
                bootstrap_one_sided_pvalue=_undefined(
                    "mcneil_frey_bootstrap_one_sided_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="Centered exceedance bootstrap P(T* >= T)",
                ),
                bootstrap_resamples=resamples,
                significance_level=sig,
                rejected_null=None,
            )

        t_stat = (mean_r * pure_decimal_sqrt(m_dec, field_name="m")) / sd_r
        p_two = standard_normal_two_sided_pvalue(t_stat)
        p_one = min(_ONE, max(_ZERO, standard_normal_cdf(-t_stat)))

        centered = [r - mean_r for r in std_res]
        boot_two, boot_one = _deterministic_centered_one_sample_bootstrap(
            centered_values=centered,
            observed_stat=t_stat,
            observed_mean=mean_r,
            use_studentized=True,
            bootstrap_resamples=resamples,
            seed=clean_seed,
            tail="upper",
        )
        rejected = boot_one < sig and mean_r > _ZERO

        return McNeilFreyResult(
            exceedance_count=m,
            min_exceedances_required=min_exc,
            used_fallback_scale=use_fallback,
            mean_raw_residual=_computed(
                "mean_raw_residual",
                mean_raw,
                unit="currency",
                formula="mean(L_t - ES_t | L_t > VaR_t)",
            ),
            mean_standardized_residual=_computed(
                "mean_standardized_residual",
                mean_r,
                unit="dimensionless",
                formula="mean((L_t - ES_t) / sigma_t)",
            ),
            std_standardized_residual=_computed(
                "std_standardized_residual",
                sd_r,
                unit="dimensionless",
                formula="std((L_t - ES_t) / sigma_t)",
            ),
            t_statistic=_computed(
                "mcneil_frey_t_statistic",
                t_stat,
                unit="t_statistic",
                formula="sqrt(M) * mean_r / std_r",
            ),
            two_sided_normal_pvalue=_computed(
                "mcneil_frey_two_sided_normal_pvalue",
                p_two,
                unit="probability",
                formula="2 * Phi(-|T|)",
            ),
            one_sided_underestimation_pvalue=_computed(
                "mcneil_frey_one_sided_pvalue",
                p_one,
                unit="probability",
                formula="1 - Phi(T)",
            ),
            bootstrap_two_sided_pvalue=_computed(
                "mcneil_frey_bootstrap_two_sided_pvalue",
                boot_two,
                unit="probability",
                formula="Centered exceedance bootstrap P(|T*| >= |T|)",
            ),
            bootstrap_one_sided_pvalue=_computed(
                "mcneil_frey_bootstrap_one_sided_pvalue",
                boot_one,
                unit="probability",
                formula="Centered exceedance bootstrap P(T* >= T)",
            ),
            bootstrap_resamples=resamples,
            significance_level=sig,
            rejected_null=rejected,
        )


def run_acerbi_szekely_z1_test(
    *,
    exceedance_pairs: Sequence[RiskObservationPair],
    bootstrap_resamples: int = _DEFAULT_RESAMPLES,
    seed: int = _DEFAULT_SEED + 100,
    significance_level: Decimal = _DEFAULT_SIG,
) -> AcerbiSzekelyZ1Result:
    """Evaluate Acerbi-Szekely (2014) conditional ES test `Z_1`."""
    resamples = validate_risk_int(
        bootstrap_resamples,
        "bootstrap_resamples",
        minimum=50,
        maximum=MAX_RISK_BOOTSTRAP_RESAMPLES,
    )
    clean_seed = validate_risk_int(seed, "seed", minimum=0)
    sig = validate_risk_confidence(significance_level, "significance_level")
    exc_list = list(exceedance_pairs)
    m = len(exc_list)
    if m == 0:
        reason = "Acerbi-Szekely Z_1 undefined with zero VaR exceedances."
        return AcerbiSzekelyZ1Result(
            exceedance_count=0,
            z1_statistic=_undefined(
                "acerbi_szekely_z1",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="dimensionless",
                formula="1 - (1/M) * sum(L_t / ES_t | L_t > VaR_t)",
            ),
            bootstrap_one_sided_pvalue=_undefined(
                "z1_bootstrap_one_sided_pvalue",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="probability",
                formula="Bootstrap P(Z1* <= Z1)",
            ),
            significance_level=sig,
            non_positive_es_exceedances=0,
            mean_residual_fallback=_undefined(
                "z1_residual_fallback",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                reason,
                unit="currency",
                formula="mean(L_t - ES_t | L_t > VaR_t)",
            ),
            rejected_null=None,
        )

    non_pos = sum(1 for p in exc_list if p.forecast.expected_shortfall_loss <= _ZERO)
    with isolated_risk_backtest_decimal_context():
        m_dec = Decimal(m)
        mean_res = (
            sum(
                (p.outcome.realized_loss - p.forecast.expected_shortfall_loss for p in exc_list),
                _ZERO,
            )
            / m_dec
        )
        fallback_metric = _computed(
            "z1_residual_fallback",
            mean_res,
            unit="currency",
            formula="mean(L_t - ES_t | L_t > VaR_t)",
        )
        if non_pos > 0:
            reason = (
                f"Acerbi-Szekely Z_1 undefined when {non_pos} exceedance(s) have ES <= 0; "
                "use shift-invariant residual fallback."
            )
            return AcerbiSzekelyZ1Result(
                exceedance_count=m,
                z1_statistic=_undefined(
                    "acerbi_szekely_z1",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="dimensionless",
                    formula="1 - (1/M) * sum(L_t / ES_t | L_t > VaR_t)",
                ),
                bootstrap_one_sided_pvalue=_undefined(
                    "z1_bootstrap_one_sided_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="Bootstrap P(Z1* <= Z1)",
                ),
                significance_level=sig,
                non_positive_es_exceedances=non_pos,
                mean_residual_fallback=fallback_metric,
                rejected_null=None,
            )

        ratios = [p.outcome.realized_loss / p.forecast.expected_shortfall_loss for p in exc_list]
        terms = [_ONE - r for r in ratios]
        z1 = _ONE - (sum(ratios, _ZERO) / m_dec)
        if m < 3:
            boot_p = _undefined(
                "z1_bootstrap_one_sided_pvalue",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "At least 3 exceedances required for bootstrap Z_1 p-value.",
                unit="probability",
                formula="Bootstrap P(Z1* <= Z1)",
            )
            rejected = None
        else:
            centered = [t - z1 for t in terms]
            ssq_z1 = sum((c * c for c in centered), _ZERO)
            use_stud_z1 = ssq_z1 > _ZERO
            obs_stat_z1 = (
                (z1 * pure_decimal_sqrt(m_dec, field_name="m"))
                / pure_decimal_sqrt(ssq_z1 / Decimal(m - 1), field_name="z1_sd")
                if use_stud_z1
                else z1
            )
            _, boot_one = _deterministic_centered_one_sample_bootstrap(
                centered_values=centered,
                observed_stat=obs_stat_z1,
                observed_mean=z1,
                use_studentized=use_stud_z1,
                bootstrap_resamples=resamples,
                seed=clean_seed,
                tail="lower",
            )
            boot_p = _computed(
                "z1_bootstrap_one_sided_pvalue",
                boot_one,
                unit="probability",
                formula="Centered studentized bootstrap P(Z1* <= Z1)",
            )
            rejected = boot_one < sig and z1 < _ZERO

        return AcerbiSzekelyZ1Result(
            exceedance_count=m,
            z1_statistic=_computed(
                "acerbi_szekely_z1",
                z1,
                unit="dimensionless",
                formula="1 - (1/M) * sum(L_t / ES_t | L_t > VaR_t)",
            ),
            bootstrap_one_sided_pvalue=boot_p,
            significance_level=sig,
            non_positive_es_exceedances=0,
            mean_residual_fallback=fallback_metric,
            rejected_null=rejected,
        )


def run_acerbi_szekely_z2_test(
    *,
    pairs: Sequence[RiskObservationPair],
    confidence_level: Decimal,
    bootstrap_resamples: int = _DEFAULT_RESAMPLES,
    seed: int = _DEFAULT_SEED + 200,
    significance_level: Decimal = _DEFAULT_SIG,
) -> AcerbiSzekelyZ2Result:
    """Evaluate Acerbi-Szekely (2014) unconditional ES test `Z_2`."""
    alpha = validate_risk_confidence(confidence_level, "confidence_level")
    resamples = validate_risk_int(
        bootstrap_resamples,
        "bootstrap_resamples",
        minimum=50,
        maximum=MAX_RISK_BOOTSTRAP_RESAMPLES,
    )
    clean_seed = validate_risk_int(seed, "seed", minimum=0)
    sig = validate_risk_confidence(significance_level, "significance_level")

    pair_list = list(pairs)
    n = len(pair_list)
    if n == 0:
        raise RiskStatisticalError("pairs cannot be empty for Acerbi-Szekely Z_2 test.")
    m = sum(1 for p in pair_list if p.is_breach)
    non_pos = sum(1 for p in pair_list if p.forecast.expected_shortfall_loss <= _ZERO)

    with isolated_risk_backtest_decimal_context():
        p_exp = _ONE - alpha
        n_dec = Decimal(n)
        unc_res = (
            sum(
                (
                    (p.outcome.realized_loss - p.forecast.expected_shortfall_loss) / p_exp
                    if p.is_breach
                    else _ZERO
                    for p in pair_list
                ),
                _ZERO,
            )
            / n_dec
        )
        fallback_metric = _computed(
            "z2_unconditional_residual_fallback",
            unc_res,
            unit="currency",
            formula="mean((L_t - ES_t) * I_t / (1 - alpha))",
        )
        if non_pos > 0:
            reason = (
                f"Acerbi-Szekely Z_2 undefined when {non_pos} observation(s) have ES <= 0; "
                "use unconditional residual fallback."
            )
            return AcerbiSzekelyZ2Result(
                sample_count=n,
                exceedance_count=m,
                z2_statistic=_undefined(
                    "acerbi_szekely_z2",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="dimensionless",
                    formula="1 - (1 / (N*(1-alpha))) * sum(L_t * I_t / ES_t)",
                ),
                bootstrap_one_sided_pvalue=_undefined(
                    "z2_bootstrap_one_sided_pvalue",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="Bootstrap P(Z2* <= Z2)",
                ),
                significance_level=sig,
                non_positive_es_forecasts=non_pos,
                unconditional_residual_fallback=fallback_metric,
                rejected_null=None,
            )

        scaled_losses = [
            p.outcome.realized_loss / (p_exp * p.forecast.expected_shortfall_loss)
            if p.is_breach
            else _ZERO
            for p in pair_list
        ]
        terms = [_ONE - r for r in scaled_losses]
        z2 = _ONE - (sum(scaled_losses, _ZERO) / n_dec)
        if n < 10:
            boot_p = _undefined(
                "z2_bootstrap_one_sided_pvalue",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "At least 10 observations required for Z_2 bootstrap p-value.",
                unit="probability",
                formula="Bootstrap P(Z2* <= Z2)",
            )
            rejected = None
        else:
            centered = [t - z2 for t in terms]
            ssq_z2 = sum((c * c for c in centered), _ZERO)
            use_stud_z2 = ssq_z2 > _ZERO
            obs_stat_z2 = (
                (z2 * pure_decimal_sqrt(n_dec, field_name="n"))
                / pure_decimal_sqrt(ssq_z2 / Decimal(n - 1), field_name="z2_sd")
                if use_stud_z2
                else z2
            )
            _, boot_one = _deterministic_centered_one_sample_bootstrap(
                centered_values=centered,
                observed_stat=obs_stat_z2,
                observed_mean=z2,
                use_studentized=use_stud_z2,
                bootstrap_resamples=resamples,
                seed=clean_seed,
                tail="lower",
            )
            boot_p = _computed(
                "z2_bootstrap_one_sided_pvalue",
                boot_one,
                unit="probability",
                formula="Centered studentized bootstrap P(Z2* <= Z2)",
            )
            rejected = boot_one < sig and z2 < _ZERO

        return AcerbiSzekelyZ2Result(
            sample_count=n,
            exceedance_count=m,
            z2_statistic=_computed(
                "acerbi_szekely_z2",
                z2,
                unit="dimensionless",
                formula="1 - (1 / (N*(1-alpha))) * sum(L_t * I_t / ES_t)",
            ),
            bootstrap_one_sided_pvalue=boot_p,
            significance_level=sig,
            non_positive_es_forecasts=0,
            unconditional_residual_fallback=fallback_metric,
            rejected_null=rejected,
        )


def evaluate_es_calibration(
    *,
    aligned_series: AlignedRiskSeries,
    min_exceedances: int = 3,
    bootstrap_resamples: int = _DEFAULT_RESAMPLES,
    seed: int = _DEFAULT_SEED,
    significance_level: Decimal = _DEFAULT_SIG,
    thin_overlapping_for_inference: bool = True,
) -> ESCalibrationResult:
    """Run full Expected Shortfall statistical tests and tail severity diagnostics."""
    if not isinstance(aligned_series, AlignedRiskSeries):
        raise RiskStatisticalError("aligned_series must be AlignedRiskSeries.")
    sig = validate_risk_confidence(significance_level, "significance_level")

    all_pairs = aligned_series.retained_pairs
    if aligned_series.has_overlapping_horizons and thin_overlapping_for_inference:
        infer_pairs: list[RiskObservationPair] = []
        last_end = None
        for pair in all_pairs:
            if last_end is None or pair.forecast.target_start_utc >= last_end:
                infer_pairs.append(pair)
                last_end = pair.forecast.target_end_utc
        suppressed = False
    else:
        infer_pairs = list(all_pairs)
        suppressed = aligned_series.has_overlapping_horizons

    exc_pairs = [p for p in infer_pairs if p.is_breach]
    m = len(exc_pairs)

    with isolated_risk_backtest_decimal_context():
        mean_es = sum((p.forecast.expected_shortfall_loss for p in all_pairs), _ZERO) / Decimal(
            len(all_pairs)
        )
        if m > 0:
            m_dec = Decimal(m)
            sum_l = sum((p.outcome.realized_loss for p in exc_pairs), _ZERO)
            sum_es = sum((p.forecast.expected_shortfall_loss for p in exc_pairs), _ZERO)
            sum_var = sum((p.forecast.var_loss for p in exc_pairs), _ZERO)
            mean_tl = _computed(
                "mean_tail_loss_given_breach",
                sum_l / m_dec,
                unit="currency",
                formula="mean(L_t | L_t > VaR_t)",
            )
            mean_eb = _computed(
                "mean_es_given_breach",
                sum_es / m_dec,
                unit="currency",
                formula="mean(ES_t | L_t > VaR_t)",
            )
            mean_ex = _computed(
                "mean_tail_excess_over_es",
                (sum_l - sum_es) / m_dec,
                unit="currency",
                formula="mean(L_t - ES_t | L_t > VaR_t)",
            )
            sev_es = (
                _computed(
                    "tail_severity_ratio_es",
                    sum_l / sum_es,
                    unit="ratio",
                    formula="sum(L_t | breach) / sum(ES_t | breach)",
                )
                if sum_es > _ZERO
                else _undefined(
                    "tail_severity_ratio_es",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Sum of predicted ES across exceedances must be > 0 for ratio.",
                    unit="ratio",
                    formula="sum(L_t | breach) / sum(ES_t | breach)",
                )
            )
            sev_var = (
                _computed(
                    "tail_severity_ratio_var",
                    sum_l / sum_var,
                    unit="ratio",
                    formula="sum(L_t | breach) / sum(VaR_t | breach)",
                )
                if sum_var > _ZERO
                else _undefined(
                    "tail_severity_ratio_var",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    "Sum of predicted VaR across exceedances must be > 0 for ratio.",
                    unit="ratio",
                    formula="sum(L_t | breach) / sum(VaR_t | breach)",
                )
            )
        else:
            no_exc = "Zero VaR exceedances observed."
            mean_tl = _undefined(
                "mean_tail_loss_given_breach",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                no_exc,
                unit="currency",
                formula="mean(L_t | L_t > VaR_t)",
            )
            mean_eb = _undefined(
                "mean_es_given_breach",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                no_exc,
                unit="currency",
                formula="mean(ES_t | L_t > VaR_t)",
            )
            mean_ex = _undefined(
                "mean_tail_excess_over_es",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                no_exc,
                unit="currency",
                formula="mean(L_t - ES_t | L_t > VaR_t)",
            )
            sev_es = _undefined(
                "tail_severity_ratio_es",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                no_exc,
                unit="ratio",
                formula="sum(L_t | breach) / sum(ES_t | breach)",
            )
            sev_var = _undefined(
                "tail_severity_ratio_var",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                no_exc,
                unit="ratio",
                formula="sum(L_t | breach) / sum(VaR_t | breach)",
            )

    mcneil = run_mcneil_frey_test(
        exceedance_pairs=exc_pairs,
        min_exceedances=min_exceedances,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        significance_level=sig,
    )
    z1 = run_acerbi_szekely_z1_test(
        exceedance_pairs=exc_pairs,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed + 100,
        significance_level=sig,
    )
    z2 = run_acerbi_szekely_z2_test(
        pairs=infer_pairs,
        confidence_level=aligned_series.confidence_level,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed + 200,
        significance_level=sig,
    )

    warnings: list[RiskBacktestWarningCode] = list(aligned_series.warnings)
    if m < min_exceedances:
        warnings.append(RiskBacktestWarningCode.INSUFFICIENT_TAIL_EXCEEDANCES)
    if z1.non_positive_es_exceedances > 0 or z2.non_positive_es_forecasts > 0:
        warnings.append(RiskBacktestWarningCode.NON_POSITIVE_ES_RESIDUAL_FALLBACK)

    with isolated_risk_backtest_decimal_context():
        expected_exceedances = Decimal(len(infer_pairs)) * (_ONE - aligned_series.confidence_level)

    if suppressed:
        verdict = CalibrationVerdict.INCONCLUSIVE
    elif mcneil.rejected_null or z1.rejected_null or z2.rejected_null:
        verdict = CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED
    elif (
        m == 0
        and expected_exceedances >= Decimal("5")
        and z2.z2_statistic.value is not None
        and z2.z2_statistic.value > Decimal("0.5")
    ):
        verdict = CalibrationVerdict.MISCALIBRATED_OVERCONSERVATIVE
    elif m < min_exceedances:
        verdict = CalibrationVerdict.INCONCLUSIVE
    else:
        verdict = CalibrationVerdict.CALIBRATED

    return ESCalibrationResult(
        model_id=aligned_series.model_id,
        methodology=aligned_series.methodology,
        currency=aligned_series.currency,
        confidence_level=aligned_series.confidence_level,
        horizon=aligned_series.horizon,
        sample_count=len(all_pairs),
        exceedance_count=m,
        mean_es_loss=mean_es,
        mean_tail_loss_given_breach=mean_tl,
        mean_es_given_breach=mean_eb,
        mean_tail_excess_over_es=mean_ex,
        tail_severity_ratio_es=sev_es,
        tail_severity_ratio_var=sev_var,
        mcneil_frey=mcneil,
        acerbi_szekely_z1=z1,
        acerbi_szekely_z2=z2,
        verdict=verdict,
        warnings=tuple(dict.fromkeys(warnings)),
    )

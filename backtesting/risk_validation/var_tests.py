"""Pure-Decimal VaR backtesting suite: Kupiec POF, Christoffersen, Basel & clustering."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from backtesting.analytics.enums import MetricAvailabilityStatus
from backtesting.analytics.models import MetricValue
from backtesting.risk_validation._common import (
    MAX_BINOMIAL_EXACT_N,
    MAX_RISK_OBSERVATIONS,
    binomial_cdf_le,
    chi2_df1_survival,
    chi2_df2_survival,
    isolated_risk_backtest_decimal_context,
    pure_decimal_exp,
    pure_decimal_ln,
    pure_decimal_sqrt,
    standard_normal_two_sided_pvalue,
    validate_risk_confidence,
    validate_risk_int,
)
from backtesting.risk_validation.enums import (
    BaselTrafficLightZone,
    CalibrationVerdict,
    RiskBacktestWarningCode,
)
from backtesting.risk_validation.exceptions import RiskStatisticalError
from backtesting.risk_validation.models import (
    AlignedRiskSeries,
    BaselTrafficLightResult,
    BreachClusteringSummary,
    ChristoffersenIndependenceResult,
    ConditionalCoverageResult,
    KupiecPOFResult,
    RollingBreachWindowPoint,
    VaRBacktestResult,
)
from backtesting.validation.statistics import inverse_standard_normal_cdf

__all__ = [
    "classify_basel_traffic_light",
    "compute_breach_clustering",
    "compute_rolling_breach_windows",
    "evaluate_var_backtest",
    "run_christoffersen_independence_test",
    "run_conditional_coverage_test",
    "run_kupiec_pof_test",
]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_FOUR = Decimal("4")
_FIVE = Decimal("5")
_DEFAULT_SIG = Decimal("0.05")
_GREEN_CUTOFF = Decimal("0.95")
_RED_CUTOFF = Decimal("0.9999")
_BASEL_N = 250
_BASEL_ALPHA = Decimal("0.99")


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


def run_kupiec_pof_test(
    *,
    sample_count: int,
    breach_count: int,
    confidence_level: Decimal,
    significance_level: Decimal = _DEFAULT_SIG,
) -> KupiecPOFResult:
    """Evaluate Kupiec (1995) Proportion of Failures unconditional coverage test."""
    n = validate_risk_int(sample_count, "sample_count", minimum=1, maximum=MAX_RISK_OBSERVATIONS)
    x = validate_risk_int(breach_count, "breach_count", minimum=0, maximum=n)
    alpha = validate_risk_confidence(confidence_level, "confidence_level")
    sig = validate_risk_confidence(significance_level, "significance_level")

    with isolated_risk_backtest_decimal_context():
        p_exp = _ONE - alpha
        n_dec = Decimal(n)
        x_dec = Decimal(x)
        p_hat = x_dec / n_dec
        expected_breaches = n_dec * p_exp

        # Wilson score confidence interval at (1 - sig)
        z_crit = inverse_standard_normal_cdf(_ONE - sig / _TWO)
        z2 = z_crit * z_crit
        denom = _ONE + z2 / n_dec
        center = (p_hat + z2 / (_TWO * n_dec)) / denom
        inside = (p_hat * (_ONE - p_hat) / n_dec) + (z2 / (_FOUR * n_dec * n_dec))
        half_w = (z_crit * pure_decimal_sqrt(inside, field_name="wilson_radicand")) / denom
        ci_low = max(_ZERO, center - half_w)
        ci_high = min(_ONE, center + half_w)

        # Binomial exact two-sided p-value (exact up to MAX_BINOMIAL_EXACT_N)
        if n <= MAX_BINOMIAL_EXACT_N:
            cdf_le = binomial_cdf_le(n=n, k=x, p=p_exp)
            cdf_lt = _ZERO if x == 0 else binomial_cdf_le(n=n, k=x - 1, p=p_exp)
            sf_ge = max(_ZERO, _ONE - cdf_lt)
            binom_p = min(_ONE, _TWO * min(cdf_le, sf_ge))
        else:
            se_bin = pure_decimal_sqrt((p_exp * (_ONE - p_exp)) / n_dec, field_name="binomial_se")
            z_bin = (p_hat - p_exp) / se_bin
            binom_p = standard_normal_two_sided_pvalue(z_bin)

        # Kupiec LR_uc with exact boundary handling (0*ln(0) = 0)
        if x == 0:
            lr_val = -_TWO * n_dec * pure_decimal_ln(_ONE - p_exp, field_name="1 - p")
        elif x == n:
            lr_val = -_TWO * n_dec * pure_decimal_ln(p_exp, field_name="p")
        else:
            lr_val = _TWO * (
                Decimal(n - x)
                * pure_decimal_ln((_ONE - p_hat) / (_ONE - p_exp), field_name="lr_uc_non_breach")
                + x_dec * pure_decimal_ln(p_hat / p_exp, field_name="lr_uc_breach")
            )
        if lr_val < _ZERO:
            lr_val = _ZERO
        p_val = chi2_df1_survival(lr_val)
        rejected = p_val < sig
        low_power = expected_breaches < _FIVE

        return KupiecPOFResult(
            sample_count=n,
            breach_count=x,
            expected_breach_count=expected_breaches,
            expected_breach_rate=p_exp,
            empirical_breach_rate=p_hat,
            wilson_ci_low=ci_low,
            wilson_ci_high=ci_high,
            binomial_two_sided_pvalue=_computed(
                "binomial_two_sided_pvalue",
                binom_p,
                unit="probability",
                formula="2 * min(P(X <= x), P(X >= x)) under Bin(N, 1 - alpha)",
            ),
            lr_uc=_computed(
                "lr_uc",
                lr_val,
                unit="chi2_statistic",
                formula="2 * [(N-x)*ln((1-p_hat)/(1-p)) + x*ln(p_hat/p)]",
            ),
            p_value=_computed(
                "kupiec_p_value",
                p_val,
                unit="probability",
                formula="P(Chi2(1) >= LR_uc)",
            ),
            significance_level=sig,
            rejected_null=rejected,
            low_power_warning=low_power,
        )


def run_christoffersen_independence_test(
    *,
    breaches: Sequence[bool],
    significance_level: Decimal = _DEFAULT_SIG,
) -> ChristoffersenIndependenceResult:
    """Evaluate Christoffersen (1998) first-order Markov breach independence test."""
    if isinstance(breaches, (str, bytes)) or not isinstance(breaches, Sequence):
        raise RiskStatisticalError("breaches must be a sequence of bool.")
    if len(breaches) == 0:
        raise RiskStatisticalError("breaches cannot be empty.")
    if len(breaches) > MAX_RISK_OBSERVATIONS:
        raise RiskStatisticalError(f"breaches length exceeds {MAX_RISK_OBSERVATIONS}.")
    flags = tuple(
        int(b) if isinstance(b, bool) else _raise_bad_bool(idx) for idx, b in enumerate(breaches)
    )
    sig = validate_risk_confidence(significance_level, "significance_level")

    n00 = 0
    n01 = 0
    n10 = 0
    n11 = 0
    for idx in range(1, len(flags)):
        prev_b = flags[idx - 1]
        curr_b = flags[idx]
        if prev_b == 0 and curr_b == 0:
            n00 += 1
        elif prev_b == 0 and curr_b == 1:
            n01 += 1
        elif prev_b == 1 and curr_b == 0:
            n10 += 1
        else:
            n11 += 1

    transitions = len(flags) - 1
    n0 = n00 + n01
    n1 = n10 + n11
    m0 = n00 + n10
    m1 = n01 + n11

    with isolated_risk_backtest_decimal_context():
        pi_0 = (
            _computed("pi_0", Decimal(n01) / Decimal(n0), unit="ratio", formula="n01 / (n00 + n01)")
            if n0 > 0
            else _undefined(
                "pi_0",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                "No transitions originating from non-breach state (n00 + n01 == 0).",
                unit="ratio",
                formula="n01 / (n00 + n01)",
            )
        )
        pi_1 = (
            _computed("pi_1", Decimal(n11) / Decimal(n1), unit="ratio", formula="n11 / (n10 + n11)")
            if n1 > 0
            else _undefined(
                "pi_1",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                "No transitions originating from breach state (n10 + n11 == 0).",
                unit="ratio",
                formula="n11 / (n10 + n11)",
            )
        )
        pi_unc = (
            _computed(
                "pi_unconditional",
                Decimal(m1) / Decimal(transitions),
                unit="ratio",
                formula="(n01 + n11) / T",
            )
            if transitions > 0
            else _undefined(
                "pi_unconditional",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "At least 2 observations required for transition probability.",
                unit="ratio",
                formula="(n01 + n11) / T",
            )
        )

        if transitions < 2:
            reason = "At least 3 observations (2 transitions) required for LR_ind."
            return ChristoffersenIndependenceResult(
                transition_count=transitions,
                n00=n00,
                n01=n01,
                n10=n10,
                n11=n11,
                pi_0=pi_0,
                pi_1=pi_1,
                pi_unconditional=pi_unc,
                lr_ind=_undefined(
                    "lr_ind",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    reason,
                    unit="chi2_statistic",
                    formula="2 * (ll_markov - ll_iid)",
                ),
                p_value=_undefined(
                    "christoffersen_ind_p_value",
                    MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                    reason,
                    unit="probability",
                    formula="P(Chi2(1) >= LR_ind)",
                ),
                significance_level=sig,
                rejected_null=None,
            )

        if n0 == 0 or n1 == 0:
            reason = (
                "Christoffersen independence undefined when prior state has zero transitions "
                f"(n0={n0}, n1={n1})."
            )
            return ChristoffersenIndependenceResult(
                transition_count=transitions,
                n00=n00,
                n01=n01,
                n10=n10,
                n11=n11,
                pi_0=pi_0,
                pi_1=pi_1,
                pi_unconditional=pi_unc,
                lr_ind=_undefined(
                    "lr_ind",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="chi2_statistic",
                    formula="2 * (ll_markov - ll_iid)",
                ),
                p_value=_undefined(
                    "christoffersen_ind_p_value",
                    MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                    reason,
                    unit="probability",
                    formula="P(Chi2(1) >= LR_ind)",
                ),
                significance_level=sig,
                rejected_null=None,
            )

        t_dec = Decimal(transitions)
        ll_iid = _ZERO
        for count in (m0, m1):
            if count > 0:
                c_dec = Decimal(count)
                ll_iid += c_dec * pure_decimal_ln(c_dec / t_dec, field_name="pi_iid")

        ll_markov = _ZERO
        for row_total, cells in ((n0, (n00, n01)), (n1, (n10, n11))):
            row_dec = Decimal(row_total)
            for cell in cells:
                if cell > 0:
                    cell_dec = Decimal(cell)
                    ll_markov += cell_dec * pure_decimal_ln(
                        cell_dec / row_dec, field_name="pi_markov"
                    )

        lr_ind = max(_ZERO, _TWO * (ll_markov - ll_iid))
        p_val = chi2_df1_survival(lr_ind)
        return ChristoffersenIndependenceResult(
            transition_count=transitions,
            n00=n00,
            n01=n01,
            n10=n10,
            n11=n11,
            pi_0=pi_0,
            pi_1=pi_1,
            pi_unconditional=pi_unc,
            lr_ind=_computed(
                "lr_ind",
                lr_ind,
                unit="chi2_statistic",
                formula="2 * (ll_markov - ll_iid)",
            ),
            p_value=_computed(
                "christoffersen_ind_p_value",
                p_val,
                unit="probability",
                formula="P(Chi2(1) >= LR_ind)",
            ),
            significance_level=sig,
            rejected_null=p_val < sig,
        )


def _raise_bad_bool(index: int) -> int:
    raise RiskStatisticalError(f"breaches[{index}] must be bool.")


def run_conditional_coverage_test(
    *,
    kupiec: KupiecPOFResult,
    christoffersen_ind: ChristoffersenIndependenceResult,
) -> ConditionalCoverageResult:
    """Combine Kupiec POF and Christoffersen independence into `LR_cc = LR_uc + LR_ind`."""
    sig = kupiec.significance_level
    if (
        kupiec.lr_uc.value is not None
        and christoffersen_ind.lr_ind.value is not None
        and kupiec.lr_uc.status == MetricAvailabilityStatus.COMPUTED
        and christoffersen_ind.lr_ind.status == MetricAvailabilityStatus.COMPUTED
    ):
        with isolated_risk_backtest_decimal_context():
            lr_cc = max(_ZERO, kupiec.lr_uc.value + christoffersen_ind.lr_ind.value)
            p_val = chi2_df2_survival(lr_cc)
            return ConditionalCoverageResult(
                lr_cc=_computed(
                    "lr_cc",
                    lr_cc,
                    unit="chi2_statistic",
                    formula="LR_uc + LR_ind",
                ),
                p_value=_computed(
                    "conditional_coverage_p_value",
                    p_val,
                    unit="probability",
                    formula="P(Chi2(2) >= LR_cc) = exp(-LR_cc / 2)",
                ),
                significance_level=sig,
                rejected_null=p_val < sig,
                used_unconditional_fallback=False,
                active_p_value=p_val,
            )

    reason = (
        christoffersen_ind.lr_ind.reason
        or "LR_ind unavailable; falling back to Kupiec unconditional coverage."
    )
    status = christoffersen_ind.lr_ind.status
    return ConditionalCoverageResult(
        lr_cc=_undefined("lr_cc", status, reason, unit="chi2_statistic", formula="LR_uc + LR_ind"),
        p_value=_undefined(
            "conditional_coverage_p_value",
            status,
            reason,
            unit="probability",
            formula="P(Chi2(2) >= LR_cc)",
        ),
        significance_level=sig,
        rejected_null=kupiec.rejected_null,
        used_unconditional_fallback=True,
        active_p_value=kupiec.p_value.value,
    )


def classify_basel_traffic_light(
    *,
    sample_count: int,
    breach_count: int,
    confidence_level: Decimal,
) -> BaselTrafficLightResult:
    """Classify VaR breach count into Basel GREEN / YELLOW / RED zones using exact binomial."""
    n = validate_risk_int(sample_count, "sample_count", minimum=1, maximum=MAX_RISK_OBSERVATIONS)
    x = validate_risk_int(breach_count, "breach_count", minimum=0, maximum=n)
    alpha = validate_risk_confidence(confidence_level, "confidence_level")

    with isolated_risk_backtest_decimal_context():
        p_exp = _ONE - alpha
        p_lt = _ZERO if x == 0 else binomial_cdf_le(n=n, k=x - 1, p=p_exp)
        p_le = binomial_cdf_le(n=n, k=x, p=p_exp)

        is_std = n == _BASEL_N and alpha == _BASEL_ALPHA
        if is_std:
            green_max, yellow_max = 4, 9
            if x <= 4:
                zone = BaselTrafficLightZone.GREEN
            elif x <= 9:
                zone = BaselTrafficLightZone.YELLOW
            else:
                zone = BaselTrafficLightZone.RED
        else:
            green_max, yellow_max = _compute_basel_cutoffs(n=n, p=p_exp)
            if p_le < _GREEN_CUTOFF:
                zone = BaselTrafficLightZone.GREEN
            elif p_le < _RED_CUTOFF:
                zone = BaselTrafficLightZone.YELLOW
            else:
                zone = BaselTrafficLightZone.RED

        return BaselTrafficLightResult(
            sample_count=n,
            breach_count=x,
            confidence_level=alpha,
            zone=zone,
            cumulative_probability_lt_breach=p_lt,
            cumulative_probability_le_breach=p_le,
            is_standard_250_99_rule=is_std,
            green_max_breaches=green_max,
            yellow_max_breaches=yellow_max,
        )


def _compute_basel_cutoffs(*, n: int, p: Decimal) -> tuple[int, int]:
    if n > MAX_BINOMIAL_EXACT_N:
        mean = Decimal(n) * p
        sd = pure_decimal_sqrt(mean * (_ONE - p), field_name="basel_sd")
        z_95 = inverse_standard_normal_cdf(_GREEN_CUTOFF)
        z_9999 = inverse_standard_normal_cdf(_RED_CUTOFF)
        g = max(0, int((mean + z_95 * sd).to_integral_value()))
        y = max(g, int((mean + z_9999 * sd).to_integral_value()))
        return g, y

    q = _ONE - p
    ln_p = pure_decimal_ln(p, field_name="p")
    ln_q = pure_decimal_ln(q, field_name="1 - p")
    ln_odds = ln_p - ln_q
    ln_pmf = Decimal(n) * ln_q
    log_probs: list[Decimal] = [ln_pmf]
    max_lp = ln_pmf
    max_step = min(n, max(50, int((Decimal(n) * p * Decimal("12")).to_integral_value()) + 20))
    for i in range(max_step):
        ln_pmf = (
            ln_pmf
            + pure_decimal_ln(Decimal(n - i), field_name="n_minus_i")
            - pure_decimal_ln(Decimal(i + 1), field_name="i_plus_1")
            + ln_odds
        )
        log_probs.append(ln_pmf)
        if ln_pmf > max_lp:
            max_lp = ln_pmf

    scale = pure_decimal_exp(max_lp)
    cum = _ZERO
    green_max = -1
    yellow_max = -1
    for k, lp in enumerate(log_probs):
        cum += pure_decimal_exp(lp - max_lp) * scale
        if cum < _GREEN_CUTOFF:
            green_max = k
        if cum < _RED_CUTOFF:
            yellow_max = k
        else:
            break
    if green_max < 0:
        green_max = 0
    if yellow_max < green_max:
        yellow_max = green_max
    return green_max, yellow_max


def compute_breach_clustering(*, breaches: Sequence[bool]) -> BreachClusteringSummary:
    """Compute inter-breach gap durations and consecutive breach clustering diagnostics."""
    flags = tuple(
        bool(b) if isinstance(b, bool) else bool(_raise_bad_bool(idx))
        for idx, b in enumerate(breaches)
    )
    breach_indices = [idx for idx, b in enumerate(flags) if b]
    breach_count = len(breach_indices)
    consecutive_pairs = sum(1 for idx in range(1, len(flags)) if flags[idx - 1] and flags[idx])
    max_run = 0
    curr_run = 0
    for flag in flags:
        if flag:
            curr_run += 1
            if curr_run > max_run:
                max_run = curr_run
        else:
            curr_run = 0

    durations = tuple(breach_indices[i] - breach_indices[i - 1] for i in range(1, breach_count))
    prior_breaches = sum(1 for flag in flags[:-1] if flag)

    with isolated_risk_backtest_decimal_context():
        mean_dur = (
            _computed(
                "mean_inter_breach_duration",
                Decimal(sum(durations)) / Decimal(len(durations)),
                unit="observations",
                formula="mean(t_i - t_{i-1})",
            )
            if durations
            else _undefined(
                "mean_inter_breach_duration",
                MetricAvailabilityStatus.UNDEFINED_INSUFFICIENT_SAMPLE,
                "At least 2 breaches required for inter-breach duration.",
                unit="observations",
                formula="mean(t_i - t_{i-1})",
            )
        )
        cluster_ratio = (
            _computed(
                "breach_cluster_ratio",
                Decimal(consecutive_pairs) / Decimal(prior_breaches),
                unit="ratio",
                formula="n_11 / (n_10 + n_11)",
            )
            if prior_breaches > 0
            else _undefined(
                "breach_cluster_ratio",
                MetricAvailabilityStatus.UNDEFINED_ZERO_DENOMINATOR,
                "No transitions originate from breach state prior to final observation.",
                unit="ratio",
                formula="n_11 / (n_10 + n_11)",
            )
        )
        return BreachClusteringSummary(
            breach_count=breach_count,
            consecutive_breach_pairs=consecutive_pairs,
            max_consecutive_breaches=max_run,
            inter_breach_durations=durations,
            mean_inter_breach_duration=mean_dur,
            min_inter_breach_duration=min(durations) if durations else None,
            max_inter_breach_duration=max(durations) if durations else None,
            breach_cluster_ratio=cluster_ratio,
        )


def compute_rolling_breach_windows(
    *,
    aligned_series: AlignedRiskSeries,
    window_size: int = 60,
) -> tuple[RollingBreachWindowPoint, ...]:
    """Compute rolling window breach-rate trajectory across an aligned evaluation series."""
    w = validate_risk_int(window_size, "window_size", minimum=2, maximum=MAX_RISK_OBSERVATIONS)
    pairs = aligned_series.retained_pairs
    if len(pairs) < w:
        return ()
    exp_rate = _ONE - aligned_series.confidence_level
    out: list[RollingBreachWindowPoint] = []
    running = sum(1 for p in pairs[:w] if p.is_breach)
    with isolated_risk_backtest_decimal_context():
        w_dec = Decimal(w)
        out.append(
            RollingBreachWindowPoint(
                window_end_utc=pairs[w - 1].forecast.target_end_utc,
                window_observations=w,
                window_breaches=running,
                rolling_breach_rate=Decimal(running) / w_dec,
                expected_breach_rate=exp_rate,
            )
        )
        for idx in range(w, len(pairs)):
            if pairs[idx].is_breach:
                running += 1
            if pairs[idx - w].is_breach:
                running -= 1
            out.append(
                RollingBreachWindowPoint(
                    window_end_utc=pairs[idx].forecast.target_end_utc,
                    window_observations=w,
                    window_breaches=running,
                    rolling_breach_rate=Decimal(running) / w_dec,
                    expected_breach_rate=exp_rate,
                )
            )
    return tuple(out)


def evaluate_var_backtest(
    *,
    aligned_series: AlignedRiskSeries,
    significance_level: Decimal = _DEFAULT_SIG,
    rolling_window_size: int = 60,
    thin_overlapping_for_inference: bool = True,
) -> VaRBacktestResult:
    """Run complete VaR backtesting suite on an `AlignedRiskSeries`."""
    if not isinstance(aligned_series, AlignedRiskSeries):
        raise RiskStatisticalError("aligned_series must be AlignedRiskSeries.")
    sig = validate_risk_confidence(significance_level, "significance_level")

    all_pairs = aligned_series.retained_pairs
    alpha = aligned_series.confidence_level

    # Thin overlapping horizons for formal statistical tests when enabled
    if aligned_series.has_overlapping_horizons and thin_overlapping_for_inference:
        infer_pairs = []
        last_end = None
        for pair in all_pairs:
            if last_end is None or pair.forecast.target_start_utc >= last_end:
                infer_pairs.append(pair)
                last_end = pair.forecast.target_end_utc
        suppressed = False
    else:
        infer_pairs = list(all_pairs)
        suppressed = aligned_series.has_overlapping_horizons

    breach_flags = [p.is_breach for p in infer_pairs]
    n_eff = len(infer_pairs)
    x_eff = sum(1 for b in breach_flags if b)
    eq_count = sum(1 for p in all_pairs if p.is_boundary_equality)

    with isolated_risk_backtest_decimal_context():
        mean_var = sum((p.forecast.var_loss for p in all_pairs), _ZERO) / Decimal(len(all_pairs))
        mean_loss = sum((p.outcome.realized_loss for p in all_pairs), _ZERO) / Decimal(
            len(all_pairs)
        )
        # Strictly proper asymmetric quantile tick (pinball) loss for alpha-quantile:
        # rho_alpha(L - q) = alpha*(L - q) if L > q else (1 - alpha)*(q - L)
        tick_sum = _ZERO
        one_minus_alpha = _ONE - alpha
        for pair in all_pairs:
            diff = pair.outcome.realized_loss - pair.forecast.var_loss
            if diff > _ZERO:
                tick_sum += alpha * diff
            else:
                tick_sum += one_minus_alpha * (-diff)
        mean_tick = tick_sum / Decimal(len(all_pairs))

    kupiec = run_kupiec_pof_test(
        sample_count=n_eff,
        breach_count=x_eff,
        confidence_level=alpha,
        significance_level=sig,
    )
    christoffersen = run_christoffersen_independence_test(
        breaches=breach_flags,
        significance_level=sig,
    )
    cond_cov = run_conditional_coverage_test(
        kupiec=kupiec,
        christoffersen_ind=christoffersen,
    )
    traffic = classify_basel_traffic_light(
        sample_count=n_eff,
        breach_count=x_eff,
        confidence_level=alpha,
    )
    clustering = compute_breach_clustering(breaches=breach_flags)
    rolling = compute_rolling_breach_windows(
        aligned_series=aligned_series,
        window_size=rolling_window_size,
    )

    warnings: list[RiskBacktestWarningCode] = list(aligned_series.warnings)
    if kupiec.low_power_warning:
        warnings.append(RiskBacktestWarningCode.LOW_STATISTICAL_POWER)
    if x_eff == 0:
        warnings.append(RiskBacktestWarningCode.ALL_ZERO_BREACHES)
        if kupiec.rejected_null:
            warnings.append(RiskBacktestWarningCode.OVERCONSERVATIVE_ZERO_BREACH_RISK)
    if x_eff == n_eff:
        warnings.append(RiskBacktestWarningCode.ALL_BREACHES_SATURATED)
    if christoffersen.lr_ind.status != MetricAvailabilityStatus.COMPUTED:
        warnings.append(RiskBacktestWarningCode.UNDEFINED_TRANSITION_CELLS)

    verdict = _derive_var_verdict(
        kupiec=kupiec,
        christoffersen=christoffersen,
        cond_cov=cond_cov,
        traffic=traffic,
        suppressed=suppressed,
    )

    return VaRBacktestResult(
        model_id=aligned_series.model_id,
        methodology=aligned_series.methodology,
        currency=aligned_series.currency,
        confidence_level=alpha,
        horizon=aligned_series.horizon,
        horizon_pnl_basis=aligned_series.horizon_pnl_basis,
        sample_count=len(all_pairs),
        non_overlapping_sample_count=n_eff,
        breach_count=x_eff,
        boundary_equality_count=eq_count,
        mean_var_loss=mean_var,
        mean_realized_loss=mean_loss,
        mean_quantile_tick_loss=mean_tick,
        kupiec=kupiec,
        christoffersen_ind=christoffersen,
        conditional_coverage=cond_cov,
        traffic_light=traffic,
        clustering=clustering,
        rolling_windows=rolling,
        inference_suppressed_due_to_overlap=suppressed,
        verdict=verdict,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _derive_var_verdict(
    *,
    kupiec: KupiecPOFResult,
    christoffersen: ChristoffersenIndependenceResult,
    cond_cov: ConditionalCoverageResult,
    traffic: BaselTrafficLightZone | BaselTrafficLightResult,
    suppressed: bool,
) -> CalibrationVerdict:
    if suppressed:
        return CalibrationVerdict.INCONCLUSIVE
    zone = traffic.zone if isinstance(traffic, BaselTrafficLightResult) else traffic
    if kupiec.rejected_null and kupiec.empirical_breach_rate > kupiec.expected_breach_rate:
        return CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED
    if christoffersen.rejected_null:
        return CalibrationVerdict.CLUSTERED_EXCEPTIONS
    if kupiec.rejected_null and kupiec.empirical_breach_rate < kupiec.expected_breach_rate:
        return CalibrationVerdict.MISCALIBRATED_OVERCONSERVATIVE
    if cond_cov.rejected_null:
        return (
            CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED
            if kupiec.empirical_breach_rate > kupiec.expected_breach_rate
            else CalibrationVerdict.CLUSTERED_EXCEPTIONS
        )
    if zone == BaselTrafficLightZone.RED:
        return CalibrationVerdict.MISCALIBRATED_UNDERESTIMATED
    if zone == BaselTrafficLightZone.YELLOW or kupiec.low_power_warning:
        return (
            CalibrationVerdict.MARGINAL_WARNING
            if zone == BaselTrafficLightZone.YELLOW
            else (
                CalibrationVerdict.INCONCLUSIVE
                if kupiec.sample_count < 30
                else CalibrationVerdict.CALIBRATED
            )
        )
    return CalibrationVerdict.CALIBRATED

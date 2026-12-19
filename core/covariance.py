"""Pure-Decimal Multi-Asset Risk-Factor Alignment, Covariance & Factorization Engine (Phase 9.3).

Implements deterministic, pure-Decimal multi-asset risk-factor analytics without binary
floating-point arithmetic, `Decimal.ln()`, or external numerical/dataframe libraries:
- Canonical `RiskFactorKey` ordering.
- Zero-lookahead multi-asset observation alignment (`EXACT_UTC_TIMESTAMP_INTERSECTION` and
  timezone-aware `TRADING_DATE_CUTOFF`), strict quality gating, calendar-gap bounds, and
  explicit discarded-observation accounting.
- Log-return (`SPOT_LOG_RETURN`, `FX_LOG_RETURN`) and difference (`IMPLIED_VOL_CHANGE`,
  `INTEREST_RATE_CHANGE`) transformations using `core.volatility._ln_ratio_working`.
- Finite-sample `SAMPLE_UNBIASED`, `SAMPLE_MLE`, and normalized `EWMA` covariance/correlation
  estimation with exact sample-sufficiency gates (`T_obs >= max(K + 5, min_observations)`),
  exact constant-series zero-variance detection, and honest `None` correlation reporting.
- Complete-Pivoted Cholesky (`B @ B^T == Sigma`, shape K x r, zero jitter) with indefinite
  Schur-residual detection and optional Symmetric Jacobi Eigendecomposition (`K <= 60`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from decimal import (
    ROUND_HALF_EVEN,
    Clamped,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    FloatOperation,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from zoneinfo import ZoneInfo

from core.enums import (
    AlignmentPolicy,
    CovarianceEstimatorKind,
    DataQualityStatus,
    RiskEstimationFlag,
    RiskFactorType,
)
from core.exceptions import (
    MissingRiskMarketDataError,
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
)
from core.models.covariance import (
    MAX_ALIGNED_OBSERVATIONS,
    MAX_COVARIANCE_SIGNIFICAND_DIGITS,
    MAX_JACOBI_SWEEPS,
    MAX_RISK_FACTORS,
    MAX_SPECTRAL_DIAG_FACTORS,
    AlignedFactorReturns,
    AlignmentDiagnostics,
    CholeskyFactorResult,
    CovarianceConfig,
    CovarianceDiagnostics,
    CovarianceMatrixSpec,
    JacobiEigenResult,
    RiskFactorKey,
    RiskFactorObservation,
    RiskFactorObservationSeries,
)
from core.models.portfolio import _validate_strict_bool, _validate_strict_int
from core.models.result import CalculationAssumptions
from core.validators import CALCULATION_DECIMAL_PRECISION, coerce_strict_decimal
from core.volatility import _ln_ratio_working

__all__ = [
    "align_risk_factor_observations",
    "canonical_sort_risk_factors",
    "compute_factor_changes",
    "compute_jacobi_eigendecomposition",
    "compute_pivoted_cholesky",
    "estimate_covariance_matrix",
    "validate_covariance_matrix",
]

_PUBLIC_PRECISION: int = CALCULATION_DECIMAL_PRECISION
_DECIMAL_EMIN: int = -999_999
_DECIMAL_EMAX: int = 999_999
_COV_WORK_PRECISION: int = 80
_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_COND_WARN_THRESHOLD = Decimal("1e8")

_WORKING_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: True,
    DivisionByZero: True,
    Overflow: True,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}


def _ctx(prec: int, rounding: str = ROUND_HALF_EVEN) -> Context:
    """Create a fresh isolated Decimal context ignoring all caller flags and traps."""
    return Context(
        prec=prec,
        rounding=rounding,
        Emin=_DECIMAL_EMIN,
        Emax=_DECIMAL_EMAX,
        traps=_WORKING_TRAPS,
    )


@contextmanager
def _isolated_ctx(
    prec: int,
    *,
    operation: str = "Covariance engine calculation",
) -> Iterator[Context]:
    """Enter an isolated Decimal context and translate arithmetic faults to RiskCalculationError."""
    ctx = _ctx(prec)
    try:
        with localcontext(ctx):
            yield ctx
    except DecimalException as exc:
        raise RiskCalculationError(f"{operation} numerical failure: {exc}") from exc


def _round_public(value: Decimal) -> Decimal:
    """Round a finite working Decimal once to 28-digit ROUND_HALF_EVEN public precision."""
    try:
        rounded = _ctx(_PUBLIC_PRECISION).plus(value)
    except (Overflow, InvalidOperation) as exc:
        raise RiskCalculationError(
            "Calculated covariance or factor value overflows supported public Decimal range."
        ) from exc
    if not rounded.is_finite():
        raise RiskCalculationError("Calculated covariance or factor value is not finite.")
    return _ZERO if rounded == _ZERO else rounded


def _work_precision_for(*values: Decimal, floor: int = _COV_WORK_PRECISION) -> int:
    """Compute a dynamic working Decimal precision exceeding all input significands."""
    max_digits = 0
    for val in values:
        digits = len(val.as_tuple().digits)
        if digits > max_digits:
            max_digits = digits
    return max(floor, max_digits + 50)


def _work_precision_for_matrix(rows: Sequence[Sequence[Decimal]]) -> int:
    """Compute dynamic working precision covering all matrix entries."""
    max_digits = 0
    for row in rows:
        for val in row:
            digits = len(val.as_tuple().digits)
            if digits > max_digits:
                max_digits = digits
    return max(_COV_WORK_PRECISION, max_digits + 50)


def _validate_sequence(value: object, name: str) -> tuple[object, ...]:
    """Validate non-string Sequence inputs for engine APIs."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise RiskValidationError(f"{name} must be a non-string sequence.")
    return tuple(value)


def canonical_sort_risk_factors(
    factors: Sequence[RiskFactorKey],
) -> tuple[RiskFactorKey, ...]:
    """Validate and return risk factors sorted in canonical RiskFactorKey order.

    Sort order: `(factor_type.value, target_id, quote_currency or "", tenor_bucket or "")`.
    """
    items = _validate_sequence(factors, "factors")
    if not items:
        raise RiskValidationError("factors must contain at least one RiskFactorKey.")
    if len(items) > MAX_RISK_FACTORS:
        raise RiskResourceLimitError(
            f"Factor count ({len(items)}) exceeds MAX_RISK_FACTORS ({MAX_RISK_FACTORS})."
        )
    typed: list[RiskFactorKey] = []
    seen: set[RiskFactorKey] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, RiskFactorKey):
            raise RiskValidationError(
                f"factors[{idx}] must be a RiskFactorKey; received {type(item).__name__}."
            )
        if item in seen:
            raise RiskConsistencyError(f"Duplicate RiskFactorKey '{item.label}' at factors[{idx}].")
        seen.add(item)
        typed.append(item)
    return tuple(sorted(typed, key=lambda fk: fk.sort_key))


def _check_aligned_observation_quality(
    obs: RiskFactorObservation,
    *,
    factor_label: str,
    allow_stale_quotes: bool,
) -> bool:
    """Enforce Phase 9.3 observation quality rules; returns True if a STALE quote was allowed."""
    if obs.quality_status == DataQualityStatus.STALE:
        if not allow_stale_quotes:
            raise QuoteConsistencyError(
                f"Observation at {obs.observed_at.isoformat()} for factor '{factor_label}' "
                "has quality_status=STALE, which is disallowed when allow_stale_quotes=False."
            )
        return True
    if obs.quality_status != DataQualityStatus.VALID:
        raise QuoteConsistencyError(
            f"Observation at {obs.observed_at.isoformat()} for factor '{factor_label}' "
            f"has disallowed quality_status='{obs.quality_status.value}'."
        )
    return False


def _normalize_cutoff_time_utc(cutoff_time_utc: time | None) -> time:
    """Validate and normalize cutoff_time_utc to naive UTC time-of-day."""
    if cutoff_time_utc is None or not isinstance(cutoff_time_utc, time):
        raise RiskValidationError(
            "AlignmentPolicy.TRADING_DATE_CUTOFF requires an explicit cutoff_time_utc."
        )
    if cutoff_time_utc.tzinfo is not None:
        offset = cutoff_time_utc.utcoffset()
        if offset != timedelta(0):
            raise RiskValidationError(
                "cutoff_time_utc must represent UTC time-of-day (tzinfo=None or UTC)."
            )
        return cutoff_time_utc.replace(tzinfo=None)
    return cutoff_time_utc


def _align_exact_utc(
    sorted_series: Sequence[RiskFactorObservationSeries],
    *,
    cutoff_time_utc: time | None,
) -> tuple[
    tuple[datetime, ...],
    list[list[RiskFactorObservation]],
    dict[str, int],
    bool,
]:
    """Align series by exact UTC timestamp intersection across all factors."""
    if cutoff_time_utc is not None:
        raise RiskConsistencyError(
            "cutoff_time_utc is only valid with AlignmentPolicy.TRADING_DATE_CUTOFF."
        )
    obs_maps: list[dict[datetime, RiskFactorObservation]] = []
    common_timestamps: set[datetime] | None = None
    for s in sorted_series:
        ts_map = {obs.observed_at: obs for obs in s.observations}
        obs_maps.append(ts_map)
        ts_set = set(ts_map.keys())
        common_timestamps = ts_set if common_timestamps is None else (common_timestamps & ts_set)

    assert common_timestamps is not None
    ordered_ts = tuple(sorted(common_timestamps))
    if len(ordered_ts) < 2:
        raise RiskValidationError(
            f"Exact UTC alignment produced {len(ordered_ts)} common level timestamp(s); "
            "at least 2 aligned timestamps are required to form returns."
        )
    if len(ordered_ts) - 1 > MAX_ALIGNED_OBSERVATIONS:
        raise RiskResourceLimitError(
            f"Aligned return count ({len(ordered_ts) - 1}) exceeds MAX_ALIGNED_OBSERVATIONS "
            f"({MAX_ALIGNED_OBSERVATIONS})."
        )

    aligned_per_factor: list[list[RiskFactorObservation]] = []
    discarded: dict[str, int] = {}
    for s, ts_map in zip(sorted_series, obs_maps, strict=True):
        aligned_per_factor.append([ts_map[ts] for ts in ordered_ts])
        discarded[s.factor_key.label] = len(s.observations) - len(ordered_ts)

    return ordered_ts, aligned_per_factor, discarded, False


def _align_trading_date_cutoff(
    sorted_series: Sequence[RiskFactorObservationSeries],
    *,
    cutoff_time_utc: time | None,
) -> tuple[
    tuple[datetime, ...],
    list[list[RiskFactorObservation]],
    dict[str, int],
    bool,
]:
    """Align series by local trading date subject to strict zero-lookahead UTC cutoff."""
    cutoff_naive = _normalize_cutoff_time_utc(cutoff_time_utc)

    zones: list[ZoneInfo] = []
    tz_names: set[str] = set()
    for s in sorted_series:
        if s.trading_timezone is None:
            raise MissingRiskMarketDataError(
                f"RiskFactorObservationSeries '{s.factor_key.label}' lacks explicit "
                "trading_timezone required by AlignmentPolicy.TRADING_DATE_CUTOFF."
            )
        tz_names.add(s.trading_timezone)
        zones.append(ZoneInfo(s.trading_timezone))

    # Map local trading dates -> eligible pre-cutoff observation; reject duplicate trading dates.
    date_maps: list[dict[date, RiskFactorObservation]] = []
    common_dates: set[date] | None = None
    for s, zone in zip(sorted_series, zones, strict=True):
        all_dates_seen: set[date] = set()
        eligible_by_date: dict[date, RiskFactorObservation] = {}
        for obs in s.observations:
            local_date = obs.observed_at.astimezone(zone).date()
            if local_date in all_dates_seen:
                raise RiskConsistencyError(
                    f"Duplicate local trading date {local_date.isoformat()} in series "
                    f"'{s.factor_key.label}' (timezone '{s.trading_timezone}')."
                )
            all_dates_seen.add(local_date)
            cutoff_dt = datetime.combine(local_date, cutoff_naive, tzinfo=UTC)
            if obs.observed_at <= cutoff_dt:
                eligible_by_date[local_date] = obs
        date_maps.append(eligible_by_date)
        d_set = set(eligible_by_date.keys())
        common_dates = d_set if common_dates is None else (common_dates & d_set)

    assert common_dates is not None
    ordered_dates = tuple(sorted(common_dates))
    if len(ordered_dates) < 2:
        raise RiskValidationError(
            f"Trading-date cutoff alignment produced {len(ordered_dates)} common trading date(s); "
            "at least 2 aligned dates are required to form returns."
        )
    if len(ordered_dates) - 1 > MAX_ALIGNED_OBSERVATIONS:
        raise RiskResourceLimitError(
            f"Aligned return count ({len(ordered_dates) - 1}) exceeds MAX_ALIGNED_OBSERVATIONS "
            f"({MAX_ALIGNED_OBSERVATIONS})."
        )

    cutoff_timestamps = tuple(datetime.combine(d, cutoff_naive, tzinfo=UTC) for d in ordered_dates)

    # Zero-lookahead causal verification: every aligned observation at d_t must strictly follow
    # the preceding period cutoff C_{t-1} (no time-zone wraparound overlap across aligned dates).
    aligned_per_factor: list[list[RiskFactorObservation]] = [[] for _ in sorted_series]
    for date_idx, (_d, cutoff_dt) in enumerate(zip(ordered_dates, cutoff_timestamps, strict=True)):
        prev_cutoff = cutoff_timestamps[date_idx - 1] if date_idx > 0 else None
        for f_idx, (s, d_map) in enumerate(zip(sorted_series, date_maps, strict=True)):
            obs = d_map[ordered_dates[date_idx]]
            if prev_cutoff is not None and obs.observed_at <= prev_cutoff:
                raise RiskConsistencyError(
                    f"Causal alignment violation for '{s.factor_key.label}' on trading date "
                    f"{ordered_dates[date_idx].isoformat()}: observation "
                    f"{obs.observed_at.isoformat()} precedes or equals prior period cutoff "
                    f"{prev_cutoff.isoformat()}."
                )
            if obs.observed_at > cutoff_dt:
                raise RiskConsistencyError(
                    f"Lookahead violation for '{s.factor_key.label}' on trading date "
                    f"{ordered_dates[date_idx].isoformat()}: observation "
                    f"{obs.observed_at.isoformat()} exceeds UTC cutoff "
                    f"{cutoff_dt.isoformat()}."
                )
            aligned_per_factor[f_idx].append(obs)

    discarded = {
        s.factor_key.label: len(s.observations) - len(ordered_dates) for s in sorted_series
    }
    return cutoff_timestamps, aligned_per_factor, discarded, len(tz_names) > 1


def compute_factor_changes(
    factor_key: RiskFactorKey,
    levels: Sequence[Decimal | str | int],
) -> tuple[Decimal, ...]:
    """Transform strictly ordered factor level observations into period changes.

    - `SPOT_LOG_RETURN` / `FX_LOG_RETURN`: `ln(x_t / x_{t-1})` via `_ln_ratio_working`.
    - `IMPLIED_VOL_CHANGE` / `INTEREST_RATE_CHANGE`: additive differences `x_t - x_{t-1}`.
    """
    if not isinstance(factor_key, RiskFactorKey):
        raise RiskValidationError("factor_key must be a RiskFactorKey.")
    raw_levels = _validate_sequence(levels, "levels")
    if len(raw_levels) < 2:
        raise RiskValidationError(
            f"compute_factor_changes requires >= 2 levels; received {len(raw_levels)}."
        )
    if len(raw_levels) > MAX_ALIGNED_OBSERVATIONS + 1:
        raise RiskResourceLimitError(
            f"levels length ({len(raw_levels)}) exceeds MAX_ALIGNED_OBSERVATIONS + 1 "
            f"({MAX_ALIGNED_OBSERVATIONS + 1})."
        )

    parsed: list[Decimal] = []
    for idx, val in enumerate(raw_levels):
        try:
            dec = coerce_strict_decimal(val, f"levels[{idx}]")
        except ValueError as exc:
            raise RiskValidationError(str(exc)) from exc
        if len(dec.as_tuple().digits) > MAX_COVARIANCE_SIGNIFICAND_DIGITS:
            raise RiskResourceLimitError(
                f"levels[{idx}] significand exceeds MAX_COVARIANCE_SIGNIFICAND_DIGITS."
            )
        if factor_key.factor_type in (
            RiskFactorType.SPOT_LOG_RETURN,
            RiskFactorType.FX_LOG_RETURN,
        ):
            if dec <= _ZERO:
                raise RiskValidationError(
                    f"{factor_key.factor_type.value} requires positive levels; levels[{idx}]={dec}."
                )
        elif factor_key.factor_type == RiskFactorType.IMPLIED_VOL_CHANGE and dec < _ZERO:
            raise RiskValidationError(
                f"IMPLIED_VOL_CHANGE requires non-negative levels; levels[{idx}]={dec}."
            )
        parsed.append(dec)

    prec = _work_precision_for(*parsed)
    is_log_return = factor_key.factor_type in (
        RiskFactorType.SPOT_LOG_RETURN,
        RiskFactorType.FX_LOG_RETURN,
    )

    out: list[Decimal] = []
    if is_log_return:
        first_curr, first_prev = parsed[1], parsed[0]
        cached_first_log: Decimal | None = None
        for t in range(1, len(parsed)):
            prev_val = parsed[t - 1]
            curr_val = parsed[t]
            if curr_val == prev_val:
                out.append(_ZERO)
                continue
            # Detect exact constant consecutive ratios via cross-multiplication (no div rounding)
            try:
                if t == 1:
                    val_w = _ln_ratio_working(curr_val, prev_val, prec)
                    cached_first_log = val_w
                elif cached_first_log is not None and _ctx(prec + 40).multiply(
                    curr_val, first_prev
                ) == _ctx(prec + 40).multiply(first_curr, prev_val):
                    val_w = cached_first_log
                else:
                    val_w = _ln_ratio_working(curr_val, prev_val, prec)
            except (DecimalException, ValueError) as exc:
                raise RiskCalculationError(
                    f"Log-return calculation failed for factor '{factor_key.label}' at "
                    f"index {t}: {exc}"
                ) from exc
            out.append(_round_public(val_w))
    else:
        with _isolated_ctx(prec, operation=f"Factor difference '{factor_key.label}'") as ctx:
            for t in range(1, len(parsed)):
                diff_w = ctx.subtract(parsed[t], parsed[t - 1])
                out.append(_round_public(diff_w))

    return tuple(out)


def align_risk_factor_observations(
    series_list: Sequence[RiskFactorObservationSeries],
    *,
    policy: AlignmentPolicy = AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
    cutoff_time_utc: time | None = None,
    allow_stale_quotes: bool = False,
    max_calendar_gap_days: int | None = None,
) -> AlignedFactorReturns:
    """Align multi-asset risk-factor level series and transform them into synchronized returns.

    Canonical factor ordering is enforced prior to alignment, observations with `SUSPECT`,
    `PARTIAL`, or `INDICATIVE` quality status are rejected, `STALE` is gated by
    `allow_stale_quotes`, and no forward-fill, interpolation, or zero-fill is performed.
    """
    raw_series = _validate_sequence(series_list, "series_list")
    if not raw_series:
        raise RiskValidationError(
            "series_list must contain at least one RiskFactorObservationSeries."
        )
    if len(raw_series) > MAX_RISK_FACTORS:
        raise RiskResourceLimitError(
            f"series_list count ({len(raw_series)}) exceeds MAX_RISK_FACTORS ({MAX_RISK_FACTORS})."
        )
    if not isinstance(policy, AlignmentPolicy):
        raise RiskValidationError("policy must be an AlignmentPolicy enum member.")
    allow_stale = _validate_strict_bool(allow_stale_quotes, "allow_stale_quotes")
    gap_limit: int | None = None
    if max_calendar_gap_days is not None:
        gap_limit = _validate_strict_int(
            max_calendar_gap_days,
            "max_calendar_gap_days",
            minimum=1,
        )

    validated_series: list[RiskFactorObservationSeries] = []
    for idx, item in enumerate(raw_series):
        if not isinstance(item, RiskFactorObservationSeries):
            raise RiskValidationError(
                f"series_list[{idx}] must be RiskFactorObservationSeries; "
                f"received {type(item).__name__}."
            )
        validated_series.append(item)

    canonical_keys = canonical_sort_risk_factors([s.factor_key for s in validated_series])
    by_key = {s.factor_key: s for s in validated_series}
    sorted_series = [by_key[key] for key in canonical_keys]

    if policy == AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION:
        aligned_ts, aligned_obs_per_factor, discarded, cross_tz = _align_exact_utc(
            sorted_series,
            cutoff_time_utc=cutoff_time_utc,
        )
        normalized_cutoff: time | None = None
    else:
        aligned_ts, aligned_obs_per_factor, discarded, cross_tz = _align_trading_date_cutoff(
            sorted_series,
            cutoff_time_utc=cutoff_time_utc,
        )
        normalized_cutoff = _normalize_cutoff_time_utc(cutoff_time_utc)

    if gap_limit is not None:
        max_delta = timedelta(days=gap_limit)
        for idx in range(1, len(aligned_ts)):
            gap = aligned_ts[idx] - aligned_ts[idx - 1]
            if gap > max_delta:
                raise MissingRiskMarketDataError(
                    f"Aligned observation gap {gap} between {aligned_ts[idx - 1].isoformat()} "
                    f"and {aligned_ts[idx].isoformat()} exceeds max_calendar_gap_days={gap_limit}."
                )

    saw_stale = False
    columns_returns: list[tuple[Decimal, ...]] = []
    for s, obs_list in zip(sorted_series, aligned_obs_per_factor, strict=True):
        for obs in obs_list:
            if _check_aligned_observation_quality(
                obs,
                factor_label=s.factor_key.label,
                allow_stale_quotes=allow_stale,
            ):
                saw_stale = True
        levels = [obs.value for obs in obs_list]
        columns_returns.append(compute_factor_changes(s.factor_key, levels))

    t_obs = len(aligned_ts) - 1
    k_cnt = len(sorted_series)
    returns_by_period = tuple(
        tuple(columns_returns[col_idx][row_idx] for col_idx in range(k_cnt))
        for row_idx in range(t_obs)
    )

    flags: list[RiskEstimationFlag] = []
    if cross_tz:
        flags.append(RiskEstimationFlag.CROSS_TIMEZONE_ALIGNMENT)
    if saw_stale:
        flags.append(RiskEstimationFlag.STALE_INPUT_ALLOWED)

    diagnostics = AlignmentDiagnostics(
        alignment_policy=policy,
        factor_count=k_cnt,
        aligned_level_count=len(aligned_ts),
        aligned_return_count=t_obs,
        discarded_observations_by_factor=tuple(
            (s.factor_key.label, discarded[s.factor_key.label]) for s in sorted_series
        ),
        cutoff_time_utc=normalized_cutoff,
        estimation_flags=tuple(flags),
    )
    assumptions = CalculationAssumptions(
        model_name="MULTI_ASSET_RISK_FACTOR_ALIGNMENT",
        day_count_convention="ACTUAL_UTC_TIMESTAMPS",
        compounding_convention="CONTINUOUS_LOG_RETURN_AND_ADDITIVE_DIFF",
        volatility_convention="FACTOR_PERIOD_CHANGES",
        notes=(
            f"policy={policy.value}",
            f"aligned_levels={len(aligned_ts)}",
            f"aligned_returns={t_obs}",
        ),
    )
    return AlignedFactorReturns(
        factors=canonical_keys,
        period_start_timestamp=aligned_ts[0],
        period_end_timestamps=aligned_ts[1:],
        returns_by_period=returns_by_period,
        diagnostics=diagnostics,
        assumptions=assumptions,
    )


def _compute_pivoted_cholesky_internal(
    factors: tuple[RiskFactorKey, ...],
    cov_matrix: Sequence[Sequence[Decimal]],
    work_prec: int,
    assumptions: CalculationAssumptions,
    base_flags: Sequence[RiskEstimationFlag] = (),
) -> CholeskyFactorResult:
    """Execute Complete-Pivoted Cholesky (`B @ B^T == Sigma`) at high working precision."""
    k = len(factors)
    if k == 0:
        raise RiskValidationError("Cholesky factorization requires dimension >= 1.")

    scale_ref = _ZERO
    for i in range(k):
        for j in range(k):
            abs_val = cov_matrix[i][j].copy_abs()
            if abs_val > scale_ref:
                scale_ref = abs_val

    if scale_ref == _ZERO:
        flags = list(dict.fromkeys([*base_flags, RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX]))
        return CholeskyFactorResult(
            factors=factors,
            dimension=k,
            rank=0,
            factor_matrix=tuple(() for _ in range(k)),
            pivot_order=tuple(range(k)),
            reconstruction_max_abs_error=_ZERO,
            is_singular_psd=True,
            estimation_flags=tuple(flags),
            assumptions=assumptions,
        )

    with _isolated_ctx(work_prec, operation="Pivoted Cholesky") as ctx:
        k_dec = Decimal(k)
        tau_rank = ctx.multiply(k_dec, ctx.multiply(scale_ref, Decimal("1e-22")))
        tau_indef = ctx.multiply(k_dec, ctx.multiply(scale_ref, Decimal("1e-20")))

        diag_rem: list[Decimal] = []
        for i in range(k):
            d_i = cov_matrix[i][i]
            if d_i < ctx.minus(tau_indef):
                raise RiskCalculationError(
                    f"Matrix is indefinite: diagonal entry ({i}, {i}) = {d_i} < -{tau_indef}."
                )
            diag_rem.append(_ZERO if d_i < _ZERO else d_i)

        unpivoted: list[int] = list(range(k))
        chosen_pivots: list[int] = []
        # Build factor rows in canonical 0..k-1 order while appending pivot columns 0..r-1
        factor_cols: list[list[Decimal]] = [[] for _ in range(k)]

        for m in range(k):
            best_pos = 0
            best_idx = unpivoted[0]
            best_val = diag_rem[best_idx]
            for pos in range(1, len(unpivoted)):
                idx = unpivoted[pos]
                if diag_rem[idx] > best_val:
                    best_val = diag_rem[idx]
                    best_idx = idx
                    best_pos = pos

            if best_val < ctx.minus(tau_indef):
                raise RiskCalculationError(
                    f"Matrix is indefinite: Schur diagonal {best_val} < -{tau_indef} at step {m}."
                )
            if best_val <= tau_rank:
                break

            pivot_diag_sqrt = ctx.sqrt(best_val)
            chosen_pivots.append(best_idx)
            unpivoted.pop(best_pos)

            # Set pivot row entry and zero prior-pivoted entries in this new column
            for c_idx in chosen_pivots[:-1]:
                factor_cols[c_idx].append(_ZERO)
            factor_cols[best_idx].append(pivot_diag_sqrt)

            for u in unpivoted:
                dot = _ZERO
                for s in range(m):
                    dot = ctx.add(dot, ctx.multiply(factor_cols[u][s], factor_cols[best_idx][s]))
                schur_u_p = ctx.subtract(cov_matrix[u][best_idx], dot)
                factor_cols[u].append(ctx.divide(schur_u_p, pivot_diag_sqrt))

                sq_sum = _ZERO
                for s in range(m + 1):
                    val_us = factor_cols[u][s]
                    sq_sum = ctx.add(sq_sum, ctx.multiply(val_us, val_us))
                d_new = ctx.subtract(cov_matrix[u][u], sq_sum)
                if d_new < ctx.minus(tau_indef):
                    raise RiskCalculationError(
                        f"Matrix is indefinite: residual variance at index {u} ({d_new}) < "
                        f"-{tau_indef} after pivot step {m}."
                    )
                diag_rem[u] = _ZERO if d_new < _ZERO else d_new

        rank = len(chosen_pivots)

        # Critical check: inspect remaining unpivoted Schur residuals so zero-diagonal
        # indefinite submatrices (e.g. [[0, c], [c, 0]]) are never silently truncated.
        for pos_a in range(len(unpivoted)):
            u = unpivoted[pos_a]
            for pos_b in range(pos_a, len(unpivoted)):
                v = unpivoted[pos_b]
                dot_uv = _ZERO
                for s in range(rank):
                    dot_uv = ctx.add(dot_uv, ctx.multiply(factor_cols[u][s], factor_cols[v][s]))
                res_uv = ctx.subtract(cov_matrix[u][v], dot_uv)
                if res_uv.copy_abs() > tau_indef:
                    raise RiskCalculationError(
                        f"Matrix is indefinite or violates PSD consistency: unpivoted Schur "
                        f"residual at ({u}, {v}) is {res_uv} (limit {tau_indef})."
                    )

        pivot_order = tuple(chosen_pivots + unpivoted)
        factor_matrix_pub = tuple(
            tuple(_round_public(val) for val in factor_cols[i]) for i in range(k)
        )

        # Compute public reconstruction error max_{i,j} |(B_pub @ B_pub^T)_{ij} - Sigma_{ij}|
        max_recon_err = _ZERO
        for i in range(k):
            row_i = factor_matrix_pub[i]
            for j in range(i, k):
                row_j = factor_matrix_pub[j]
                recon = _ZERO
                for s in range(rank):
                    recon = ctx.add(recon, ctx.multiply(row_i[s], row_j[s]))
                err = ctx.subtract(recon, cov_matrix[i][j]).copy_abs()
                if err > max_recon_err:
                    max_recon_err = err

        recon_tol = ctx.multiply(k_dec, ctx.multiply(scale_ref, Decimal("1e-18"))) + Decimal(
            "1e-22"
        )
        if max_recon_err > recon_tol:
            raise RiskCalculationError(
                f"Pivoted Cholesky reconstruction error {max_recon_err} exceeds tolerance "
                f"{recon_tol}."
            )

    is_singular = rank < k
    flags_out = list(base_flags)
    if is_singular and RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX not in flags_out:
        flags_out.append(RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX)

    return CholeskyFactorResult(
        factors=factors,
        dimension=k,
        rank=rank,
        factor_matrix=factor_matrix_pub,
        pivot_order=pivot_order,
        reconstruction_max_abs_error=_round_public(max_recon_err),
        is_singular_psd=is_singular,
        estimation_flags=tuple(flags_out),
        assumptions=assumptions,
    )


def compute_pivoted_cholesky(spec: CovarianceMatrixSpec) -> CholeskyFactorResult:
    """Compute Complete-Pivoted Cholesky PSD factor `B` (`B @ B^T == Sigma`, shape K x r).

    Uses pure-Decimal working precision, never adds artificial diagonal jitter, distinguishes
    true rank-deficient PSD matrices from indefinite matrices, and preserves canonical row order.
    """
    if not isinstance(spec, CovarianceMatrixSpec):
        raise RiskValidationError("spec must be a CovarianceMatrixSpec instance.")

    work_prec = _work_precision_for_matrix(spec.covariance_matrix)
    assumptions = CalculationAssumptions(
        model_name="COMPLETE_PIVOTED_CHOLESKY_PSD",
        day_count_convention=spec.assumptions.day_count_convention,
        compounding_convention=spec.assumptions.compounding_convention,
        volatility_convention=spec.assumptions.volatility_convention,
        notes=(f"dimension={len(spec.factors)}", "jitter=NONE"),
    )
    return _compute_pivoted_cholesky_internal(
        factors=spec.factors,
        cov_matrix=spec.covariance_matrix,
        work_prec=work_prec,
        assumptions=assumptions,
    )


def compute_jacobi_eigendecomposition(
    spec: CovarianceMatrixSpec,
    *,
    max_sweeps: int = MAX_JACOBI_SWEEPS,
) -> JacobiEigenResult:
    """Compute pure-Decimal Symmetric Jacobi eigendecomposition (`Q @ diag(lambda) @ Q^T == Sigma`).

    Requires `K <= MAX_SPECTRAL_DIAG_FACTORS` (60). Uses exact algebraic Givens formulas (`t`, `c`,
    `s`) without trigonometric functions, rejects indefinite matrices, orders eigenpairs
    descending, normalizes eigenvector signs deterministically, and checks reconstruction.
    """
    if not isinstance(spec, CovarianceMatrixSpec):
        raise RiskValidationError("spec must be a CovarianceMatrixSpec instance.")
    sweeps_cap = _validate_strict_int(max_sweeps, "max_sweeps", minimum=1)
    if sweeps_cap > MAX_JACOBI_SWEEPS:
        raise RiskResourceLimitError(
            f"max_sweeps ({sweeps_cap}) exceeds MAX_JACOBI_SWEEPS ({MAX_JACOBI_SWEEPS})."
        )

    k = len(spec.factors)
    if k > MAX_SPECTRAL_DIAG_FACTORS:
        raise RiskResourceLimitError(
            f"Jacobi eigendecomposition dimension ({k}) exceeds MAX_SPECTRAL_DIAG_FACTORS "
            f"({MAX_SPECTRAL_DIAG_FACTORS})."
        )

    work_prec = _work_precision_for_matrix(spec.covariance_matrix)
    assumptions = CalculationAssumptions(
        model_name="PURE_DECIMAL_SYMMETRIC_JACOBI",
        day_count_convention=spec.assumptions.day_count_convention,
        compounding_convention=spec.assumptions.compounding_convention,
        volatility_convention=spec.assumptions.volatility_convention,
        notes=(f"dimension={k}", f"max_sweeps={sweeps_cap}", "algebraic_givens=True"),
    )

    scale_ref = _ZERO
    for i in range(k):
        for j in range(k):
            abs_val = spec.covariance_matrix[i][j].copy_abs()
            if abs_val > scale_ref:
                scale_ref = abs_val

    if scale_ref == _ZERO:
        ident = tuple(tuple(_ONE if i == j else _ZERO for j in range(k)) for i in range(k))
        return JacobiEigenResult(
            factors=spec.factors,
            dimension=k,
            eigenvalues=tuple(_ZERO for _ in range(k)),
            eigenvectors=ident,
            effective_rank=0,
            condition_number=None,
            sweeps_completed=0,
            orthogonality_max_abs_error=_ZERO,
            reconstruction_max_abs_error=_ZERO,
            estimation_flags=(RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX,),
            assumptions=assumptions,
        )

    with _isolated_ctx(work_prec, operation="Jacobi eigendecomposition") as ctx:
        a_mat: list[list[Decimal]] = [list(row) for row in spec.covariance_matrix]
        # Exact symmetrization of initial working copy using midpoint (a_ij + a_ji) / 2
        for i in range(k):
            for j in range(i + 1, k):
                mid = ctx.divide(ctx.add(a_mat[i][j], a_mat[j][i]), _TWO)
                a_mat[i][j] = mid
                a_mat[j][i] = mid

        v_mat: list[list[Decimal]] = [
            [_ONE if i == j else _ZERO for j in range(k)] for i in range(k)
        ]

        offdiag_tol = ctx.multiply(scale_ref, Decimal("1e-34"))
        sweeps_completed = 0
        converged = False

        for sweep in range(1, sweeps_cap + 1):
            max_off = _ZERO
            for p in range(k - 1):
                for q in range(p + 1, k):
                    off = a_mat[p][q].copy_abs()
                    if off > max_off:
                        max_off = off
            if max_off <= offdiag_tol:
                converged = True
                break

            sweeps_completed = sweep
            for p in range(k - 1):
                for q in range(p + 1, k):
                    a_pq = a_mat[p][q]
                    if a_pq.copy_abs() <= offdiag_tol:
                        continue
                    a_pp = a_mat[p][p]
                    a_qq = a_mat[q][q]
                    tau = ctx.divide(ctx.subtract(a_qq, a_pp), ctx.multiply(_TWO, a_pq))
                    denom_t = ctx.add(
                        tau.copy_abs(), ctx.sqrt(ctx.add(_ONE, ctx.multiply(tau, tau)))
                    )
                    t_rot = (
                        ctx.divide(_ONE, denom_t)
                        if tau >= _ZERO
                        else ctx.minus(ctx.divide(_ONE, denom_t))
                    )
                    c_rot = ctx.divide(_ONE, ctx.sqrt(ctx.add(_ONE, ctx.multiply(t_rot, t_rot))))
                    s_rot = ctx.multiply(t_rot, c_rot)

                    t_apq = ctx.multiply(t_rot, a_pq)
                    a_mat[p][p] = ctx.subtract(a_pp, t_apq)
                    a_mat[q][q] = ctx.add(a_qq, t_apq)
                    a_mat[p][q] = _ZERO
                    a_mat[q][p] = _ZERO

                    for r in range(k):
                        if r in (p, q):
                            continue
                        g_val = a_mat[r][p]
                        h_val = a_mat[r][q]
                        new_rp = ctx.subtract(
                            ctx.multiply(c_rot, g_val), ctx.multiply(s_rot, h_val)
                        )
                        new_rq = ctx.add(ctx.multiply(s_rot, g_val), ctx.multiply(c_rot, h_val))
                        a_mat[r][p] = new_rp
                        a_mat[p][r] = new_rp
                        a_mat[r][q] = new_rq
                        a_mat[q][r] = new_rq

                    for r in range(k):
                        v_rp = v_mat[r][p]
                        v_rq = v_mat[r][q]
                        v_mat[r][p] = ctx.subtract(
                            ctx.multiply(c_rot, v_rp), ctx.multiply(s_rot, v_rq)
                        )
                        v_mat[r][q] = ctx.add(ctx.multiply(s_rot, v_rp), ctx.multiply(c_rot, v_rq))

            post_off = _ZERO
            for p in range(k - 1):
                for q in range(p + 1, k):
                    off = a_mat[p][q].copy_abs()
                    if off > post_off:
                        post_off = off
            if post_off <= offdiag_tol:
                converged = True
                break

        if not converged:
            raise RiskCalculationError(
                f"Jacobi eigendecomposition did not converge within {sweeps_cap} sweeps."
            )

        k_dec = Decimal(k)
        tau_rank = ctx.multiply(k_dec, ctx.multiply(scale_ref, Decimal("1e-22")))
        tau_indef = ctx.multiply(k_dec, ctx.multiply(scale_ref, Decimal("1e-20")))

        raw_pairs: list[tuple[Decimal, list[Decimal]]] = []
        for j in range(k):
            eig_j = a_mat[j][j]
            if eig_j < ctx.minus(tau_indef):
                raise RiskCalculationError(
                    f"Matrix is indefinite: Jacobi eigenvalue {eig_j} < -{tau_indef}."
                )
            clamped_eig = _ZERO if eig_j < _ZERO else eig_j
            col_j = [v_mat[i][j] for i in range(k)]

            # Deterministic sign normalization: first non-negligible entry positive
            sign_flip = False
            found_sig = False
            for comp in col_j:
                if comp.copy_abs() > Decimal("1e-24"):
                    sign_flip = comp < _ZERO
                    found_sig = True
                    break
            if not found_sig:
                max_idx = max(range(k), key=lambda idx: col_j[idx].copy_abs())
                sign_flip = col_j[max_idx] < _ZERO
            if sign_flip:
                col_j = [ctx.minus(comp) for comp in col_j]

            raw_pairs.append((clamped_eig, col_j))

        raw_pairs.sort(key=lambda pair: pair[0], reverse=True)
        eigs_work = [p[0] for p in raw_pairs]
        eigs_pub_list = [_round_public(e) for e in eigs_work]
        # Ensure non-increasing ordering is preserved after 28-digit rounding
        for idx in range(1, k):
            if eigs_pub_list[idx] > eigs_pub_list[idx - 1]:
                eigs_pub_list[idx] = eigs_pub_list[idx - 1]

        q_pub = tuple(tuple(_round_public(raw_pairs[j][1][i]) for j in range(k)) for i in range(k))

        # Public orthogonality error: max_{i,j} |(Q^T Q)_{ij} - I_{ij}|
        orth_err = _ZERO
        for i in range(k):
            for j in range(i, k):
                dot_q = _ZERO
                for r in range(k):
                    dot_q = ctx.add(dot_q, ctx.multiply(q_pub[r][i], q_pub[r][j]))
                target = _ONE if i == j else _ZERO
                err = ctx.subtract(dot_q, target).copy_abs()
                if err > orth_err:
                    orth_err = err

        # Public spectral reconstruction error: max_{i,j} |(Q diag(lambda) Q^T)_{ij} - Sigma_{ij}|
        recon_err = _ZERO
        for i in range(k):
            for j in range(i, k):
                recon = _ZERO
                for r in range(k):
                    recon = ctx.add(
                        recon,
                        ctx.multiply(eigs_pub_list[r], ctx.multiply(q_pub[i][r], q_pub[j][r])),
                    )
                err = ctx.subtract(recon, spec.covariance_matrix[i][j]).copy_abs()
                if err > recon_err:
                    recon_err = err

        effective_rank = sum(1 for lam in eigs_work if lam > tau_rank)
        cond_num: Decimal | None = None
        if effective_rank == k and eigs_work[-1] > _ZERO:
            cond_w = ctx.divide(eigs_work[0], eigs_work[-1])
            cond_num = max(_ONE, _round_public(cond_w))

    flags: list[RiskEstimationFlag] = []
    if effective_rank < k:
        flags.append(RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX)
    if cond_num is not None and cond_num > _COND_WARN_THRESHOLD:
        flags.append(RiskEstimationFlag.HIGH_CONDITION_NUMBER_COVARIANCE)

    return JacobiEigenResult(
        factors=spec.factors,
        dimension=k,
        eigenvalues=tuple(eigs_pub_list),
        eigenvectors=q_pub,
        effective_rank=effective_rank,
        condition_number=cond_num,
        sweeps_completed=sweeps_completed,
        orthogonality_max_abs_error=_round_public(orth_err),
        reconstruction_max_abs_error=_round_public(recon_err),
        estimation_flags=tuple(flags),
        assumptions=assumptions,
    )


def estimate_covariance_matrix(
    aligned_returns: AlignedFactorReturns,
    config: CovarianceConfig | None = None,
) -> CovarianceMatrixSpec:
    """Estimate pure-Decimal K x K covariance & correlation matrices from synchronized returns.

    Enforces `T_obs >= max(K + 5, config.min_observations)`, rejects disallowed stale histories,
    computes exact zero variances for constant factors with honest `None` correlations, avoids
    silent covariance jitter, and verifies positive-semidefiniteness via Complete-Pivoted Cholesky.
    """
    if not isinstance(aligned_returns, AlignedFactorReturns):
        raise RiskValidationError("aligned_returns must be an AlignedFactorReturns instance.")
    if config is not None and not isinstance(config, CovarianceConfig):
        raise RiskValidationError("config must be a CovarianceConfig instance or None.")
    cfg = config or CovarianceConfig()

    factors = aligned_returns.factors
    k = len(factors)
    t_obs = len(aligned_returns.returns_by_period)
    required_obs = max(k + 5, cfg.min_observations)
    if t_obs < required_obs:
        raise RiskValidationError(
            f"Aligned return count ({t_obs}) is below required minimum "
            f"max(K + 5 = {k + 5}, min_observations = {cfg.min_observations}) = {required_obs}."
        )

    align_flags = set(aligned_returns.diagnostics.estimation_flags)
    if RiskEstimationFlag.STALE_INPUT_ALLOWED in align_flags and not cfg.allow_stale_quotes:
        raise QuoteConsistencyError(
            "aligned_returns contains STALE_INPUT_ALLOWED while "
            "CovarianceConfig.allow_stale_quotes=False."
        )

    if cfg.validate_spectrum and k > MAX_SPECTRAL_DIAG_FACTORS:
        raise RiskResourceLimitError(
            f"validate_spectrum=True requires factor count <= MAX_SPECTRAL_DIAG_FACTORS "
            f"({MAX_SPECTRAL_DIAG_FACTORS}); received {k}."
        )

    work_prec = _work_precision_for_matrix(aligned_returns.returns_by_period)
    cols: list[list[Decimal]] = [
        [aligned_returns.returns_by_period[t][i] for t in range(t_obs)] for i in range(k)
    ]

    try:
        with _isolated_ctx(work_prec, operation="Covariance estimation") as ctx:
            weights: list[Decimal]
            if cfg.estimator == CovarianceEstimatorKind.EWMA:
                assert cfg.ewma_lambda is not None
                lam = cfg.ewma_lambda
                raw_powers: list[Decimal] = [_ZERO] * t_obs
                pw = _ONE
                w_sum = _ZERO
                for t in range(t_obs - 1, -1, -1):
                    raw_powers[t] = pw
                    w_sum = ctx.add(w_sum, pw)
                    pw = ctx.multiply(pw, lam)
                weights = [ctx.divide(p, w_sum) for p in raw_powers]
                demean = cfg.demean_ewma
                t_denom = _ONE
            else:
                equal_w = ctx.divide(_ONE, Decimal(t_obs))
                weights = [equal_w] * t_obs
                demean = True
                t_denom = (
                    Decimal(t_obs - 1)
                    if cfg.estimator == CovarianceEstimatorKind.SAMPLE_UNBIASED
                    else Decimal(t_obs)
                )

            mean_w: list[Decimal] = [_ZERO] * k
            devs: list[list[Decimal]] = []
            is_zero_dev_col: list[bool] = [False] * k

            for i in range(k):
                col = cols[i]
                all_equal = all(val == col[0] for val in col)
                if cfg.estimator == CovarianceEstimatorKind.EWMA:
                    if all_equal:
                        mu_i = col[0]
                    else:
                        mu_i = _ZERO
                        for t in range(t_obs):
                            mu_i = ctx.add(mu_i, ctx.multiply(weights[t], col[t]))
                    mean_w[i] = mu_i
                    if demean:
                        if all_equal:
                            is_zero_dev_col[i] = True
                            devs.append([_ZERO] * t_obs)
                        else:
                            devs.append([ctx.subtract(col[t], mu_i) for t in range(t_obs)])
                    else:
                        if all_equal and col[0] == _ZERO:
                            is_zero_dev_col[i] = True
                            devs.append([_ZERO] * t_obs)
                        else:
                            devs.append(list(col))
                else:
                    if all_equal:
                        mean_w[i] = col[0]
                        is_zero_dev_col[i] = True
                        devs.append([_ZERO] * t_obs)
                    else:
                        total = _ZERO
                        for val in col:
                            total = ctx.add(total, val)
                        mu_i = ctx.divide(total, Decimal(t_obs))
                        mean_w[i] = mu_i
                        devs.append([ctx.subtract(col[t], mu_i) for t in range(t_obs)])

            cov_w: list[list[Decimal]] = [[_ZERO] * k for _ in range(k)]
            for i in range(k):
                if is_zero_dev_col[i]:
                    continue
                d_i = devs[i]
                for j in range(i, k):
                    if is_zero_dev_col[j]:
                        continue
                    d_j = devs[j]
                    acc = _ZERO
                    if cfg.estimator == CovarianceEstimatorKind.EWMA:
                        for t in range(t_obs):
                            acc = ctx.add(
                                acc, ctx.multiply(weights[t], ctx.multiply(d_i[t], d_j[t]))
                            )
                        val_w = acc
                    else:
                        for t in range(t_obs):
                            acc = ctx.add(acc, ctx.multiply(d_i[t], d_j[t]))
                        val_w = ctx.divide(acc, t_denom)
                    if i == j and val_w < _ZERO:
                        raise RiskCalculationError(
                            f"Computed negative variance ({val_w}) for factor '{factors[i].label}'."
                        )
                    cov_w[i][j] = val_w
                    cov_w[j][i] = val_w

            mean_pub = tuple(_round_public(mu) for mu in mean_w)
            cov_pub: list[list[Decimal]] = [[_ZERO] * k for _ in range(k)]
            for i in range(k):
                for j in range(i, k):
                    rounded_cov = _round_public(cov_w[i][j])
                    cov_pub[i][j] = rounded_cov
                    cov_pub[j][i] = rounded_cov

            # Zero any off-diagonal for factors whose public variance rounded to exact zero
            zero_var_indices = {i for i in range(k) if cov_pub[i][i] == _ZERO}
            for i in zero_var_indices:
                for j in range(k):
                    cov_pub[i][j] = _ZERO
                    cov_pub[j][i] = _ZERO

            corr_pub: list[list[Decimal | None]] = [[None] * k for _ in range(k)]
            for i in range(k):
                if cov_pub[i][i] == _ZERO:
                    continue
                corr_pub[i][i] = _ONE
                for j in range(i + 1, k):
                    if cov_pub[j][j] == _ZERO:
                        continue
                    denom = ctx.sqrt(ctx.multiply(cov_w[i][i], cov_w[j][j]))
                    if denom == _ZERO:
                        continue
                    corr_w = ctx.divide(cov_w[i][j], denom)
                    abs_corr = corr_w.copy_abs()
                    if abs_corr > _ONE:
                        if ctx.subtract(abs_corr, _ONE) <= Decimal("1e-50"):
                            corr_w = _ONE if corr_w > _ZERO else ctx.minus(_ONE)
                        else:
                            raise RiskCalculationError(
                                f"Cauchy-Schwarz violation in correlation[{i}][{j}] = {corr_w}."
                            )
                    c_pub = _round_public(corr_w)
                    corr_pub[i][j] = c_pub
                    corr_pub[j][i] = c_pub
    except DecimalException as exc:
        raise RiskCalculationError(f"Covariance estimation numerical failure: {exc}") from exc

    diag_vars = [cov_pub[i][i] for i in range(k)]
    min_var = min(diag_vars)
    max_var = max(diag_vars)
    zero_var_cnt = sum(1 for v in diag_vars if v == _ZERO)

    base_flags: list[RiskEstimationFlag] = []
    if RiskEstimationFlag.CROSS_TIMEZONE_ALIGNMENT in align_flags:
        base_flags.append(RiskEstimationFlag.CROSS_TIMEZONE_ALIGNMENT)
    if RiskEstimationFlag.STALE_INPUT_ALLOWED in align_flags:
        base_flags.append(RiskEstimationFlag.STALE_INPUT_ALLOWED)
    if zero_var_cnt > 0:
        base_flags.append(RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX)

    assumptions = CalculationAssumptions(
        model_name="MULTI_ASSET_COVARIANCE_MATRIX",
        day_count_convention=aligned_returns.assumptions.day_count_convention,
        compounding_convention=aligned_returns.assumptions.compounding_convention,
        volatility_convention="FACTOR_COVARIANCE",
        notes=tuple(
            note
            for note in (
                f"estimator={cfg.estimator.value}",
                f"observations={t_obs}",
                f"factors={k}",
                f"ewma_lambda={cfg.ewma_lambda}" if cfg.ewma_lambda is not None else "",
            )
            if note
        ),
    )

    chol = _compute_pivoted_cholesky_internal(
        factors=factors,
        cov_matrix=cov_pub,
        work_prec=work_prec,
        assumptions=assumptions,
        base_flags=base_flags,
    )

    spec_min_eig: Decimal | None = None
    spec_max_eig: Decimal | None = None
    cond_num: Decimal | None = None
    merged_flags = list(dict.fromkeys([*base_flags, *chol.estimation_flags]))

    if cfg.validate_spectrum:
        prelim_spec = CovarianceMatrixSpec(
            factors=factors,
            mean_vector=mean_pub,
            covariance_matrix=tuple(tuple(row) for row in cov_pub),
            correlation_matrix=tuple(tuple(row) for row in corr_pub),
            estimator=cfg.estimator,
            diagnostics=CovarianceDiagnostics(
                factor_count=k,
                observation_count=t_obs,
                rank=chol.rank,
                min_variance=min_var,
                max_variance=max_var,
                zero_variance_factor_count=zero_var_cnt,
                symmetry_max_abs_diff=_ZERO,
                estimation_flags=tuple(merged_flags),
            ),
            warnings=(),
            assumptions=assumptions,
        )
        jacobi = compute_jacobi_eigendecomposition(prelim_spec)
        spec_max_eig = jacobi.eigenvalues[0]
        spec_min_eig = jacobi.eigenvalues[-1]
        cond_num = jacobi.condition_number
        merged_flags = list(dict.fromkeys([*merged_flags, *jacobi.estimation_flags]))

    return CovarianceMatrixSpec(
        factors=factors,
        mean_vector=mean_pub,
        covariance_matrix=tuple(tuple(row) for row in cov_pub),
        correlation_matrix=tuple(tuple(row) for row in corr_pub),
        estimator=cfg.estimator,
        diagnostics=CovarianceDiagnostics(
            factor_count=k,
            observation_count=t_obs,
            rank=chol.rank,
            min_variance=min_var,
            max_variance=max_var,
            zero_variance_factor_count=zero_var_cnt,
            symmetry_max_abs_diff=_ZERO,
            spectral_min_eigenvalue=spec_min_eig,
            spectral_max_eigenvalue=spec_max_eig,
            condition_number=cond_num,
            estimation_flags=tuple(merged_flags),
        ),
        warnings=(),
        assumptions=assumptions,
    )


def validate_covariance_matrix(
    spec: CovarianceMatrixSpec,
    *,
    validate_spectrum: bool = False,
) -> CovarianceMatrixSpec:
    """Validate PSD consistency, rank, and optional Jacobi spectrum of a `CovarianceMatrixSpec`.

    Rejects indefinite matrices (including multi-asset inconsistent correlation triples and
    zero-diagonal indefinite Schur complements) with `RiskCalculationError`, without adding jitter.
    """
    if not isinstance(spec, CovarianceMatrixSpec):
        raise RiskValidationError("spec must be a CovarianceMatrixSpec instance.")
    use_spectrum = _validate_strict_bool(validate_spectrum, "validate_spectrum")

    k = len(spec.factors)
    if use_spectrum and k > MAX_SPECTRAL_DIAG_FACTORS:
        raise RiskResourceLimitError(
            f"validate_spectrum=True requires factor count <= MAX_SPECTRAL_DIAG_FACTORS "
            f"({MAX_SPECTRAL_DIAG_FACTORS}); received {k}."
        )

    work_prec = _work_precision_for_matrix(spec.covariance_matrix)
    with _isolated_ctx(work_prec, operation="Covariance symmetry check") as ctx:
        max_sym_diff = _ZERO
        for i in range(k):
            for j in range(i + 1, k):
                diff = ctx.subtract(
                    spec.covariance_matrix[i][j], spec.covariance_matrix[j][i]
                ).copy_abs()
                if diff > max_sym_diff:
                    max_sym_diff = diff

    chol = _compute_pivoted_cholesky_internal(
        factors=spec.factors,
        cov_matrix=spec.covariance_matrix,
        work_prec=work_prec,
        assumptions=spec.assumptions,
        base_flags=spec.diagnostics.estimation_flags,
    )

    spec_min_eig = spec.diagnostics.spectral_min_eigenvalue
    spec_max_eig = spec.diagnostics.spectral_max_eigenvalue
    cond_num = spec.diagnostics.condition_number
    flags = list(dict.fromkeys([*spec.diagnostics.estimation_flags, *chol.estimation_flags]))

    if use_spectrum:
        jacobi = compute_jacobi_eigendecomposition(spec)
        spec_max_eig = jacobi.eigenvalues[0]
        spec_min_eig = jacobi.eigenvalues[-1]
        cond_num = jacobi.condition_number
        flags = list(dict.fromkeys([*flags, *jacobi.estimation_flags]))

    diag_vars = [spec.covariance_matrix[i][i] for i in range(k)]
    updated_diagnostics = CovarianceDiagnostics(
        factor_count=k,
        observation_count=spec.diagnostics.observation_count,
        rank=chol.rank,
        min_variance=min(diag_vars),
        max_variance=max(diag_vars),
        zero_variance_factor_count=sum(1 for v in diag_vars if v == _ZERO),
        symmetry_max_abs_diff=_round_public(max_sym_diff),
        spectral_min_eigenvalue=spec_min_eig,
        spectral_max_eigenvalue=spec_max_eig,
        condition_number=cond_num,
        estimation_flags=tuple(flags),
    )
    return CovarianceMatrixSpec(
        factors=spec.factors,
        mean_vector=spec.mean_vector,
        covariance_matrix=spec.covariance_matrix,
        correlation_matrix=spec.correlation_matrix,
        estimator=spec.estimator,
        diagnostics=updated_diagnostics,
        warnings=spec.warnings,
        assumptions=spec.assumptions,
    )

"""Comprehensive unit, numerical, and architectural tests for Phase 9.3 Covariance Engine."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, time, timedelta
from decimal import (
    ROUND_DOWN,
    Decimal,
    Inexact,
    getcontext,
    localcontext,
)
from pathlib import Path

import pytest
from pydantic import ValidationError

import core
from core import (
    MAX_RISK_FACTORS,
    MAX_SPECTRAL_DIAG_FACTORS,
    AlignmentPolicy,
    AssetCategory,
    BarInterval,
    CovarianceConfig,
    CovarianceEstimatorKind,
    CovarianceMatrixSpec,
    CurrencyMismatchError,
    DataQualityStatus,
    DomainValidationError,
    FxRateQuote,
    HistoricalOHLCVSeries,
    MissingRiskMarketDataError,
    OHLCVBar,
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskEstimationFlag,
    RiskFactorKey,
    RiskFactorObservation,
    RiskFactorObservationSeries,
    RiskFactorType,
    RiskResourceLimitError,
    RiskValidationError,
    UnderlyingAsset,
    align_risk_factor_observations,
    canonical_sort_risk_factors,
    compute_factor_changes,
    compute_jacobi_eigendecomposition,
    compute_pivoted_cholesky,
    estimate_covariance_matrix,
    validate_covariance_matrix,
)
from core.covariance import _compute_pivoted_cholesky_internal
from core.models.result import CalculationAssumptions
from market_data import (
    align_market_data_risk_factors,
    fx_quotes_to_risk_factor_series,
    ohlcv_series_to_risk_factor_series,
)

_ROOT = Path(__file__).resolve().parents[2]
_BASE_TS = datetime(2026, 1, 2, 10, 0, tzinfo=UTC)


def _assumptions(name: str = "TEST_COV") -> CalculationAssumptions:
    return CalculationAssumptions(model_name=name)


def _spot_key(symbol: str, ccy: str = "INR") -> RiskFactorKey:
    return RiskFactorKey(
        factor_type=RiskFactorType.SPOT_LOG_RETURN,
        target_id=symbol,
        quote_currency=ccy,
    )


def _fx_key(base: str = "USD", quote: str = "INR") -> RiskFactorKey:
    return RiskFactorKey(
        factor_type=RiskFactorType.FX_LOG_RETURN,
        target_id=base,
        quote_currency=quote,
    )


def _iv_key(target: str = "NIFTY", tenor: str = "30D") -> RiskFactorKey:
    return RiskFactorKey(
        factor_type=RiskFactorType.IMPLIED_VOL_CHANGE,
        target_id=target,
        tenor_bucket=tenor,
    )


def _rate_key(ccy: str = "INR", tenor: str = "30D") -> RiskFactorKey:
    return RiskFactorKey(
        factor_type=RiskFactorType.INTEREST_RATE_CHANGE,
        target_id=ccy,
        tenor_bucket=tenor,
    )


def _make_obs_series(
    key: RiskFactorKey,
    values: list[str],
    *,
    timestamps: list[datetime] | None = None,
    tz: str | None = None,
    statuses: list[DataQualityStatus] | None = None,
) -> RiskFactorObservationSeries:
    ts_list = timestamps or [_BASE_TS + timedelta(days=i) for i in range(len(values))]
    st_list = statuses or [DataQualityStatus.VALID] * len(values)
    obs = tuple(
        RiskFactorObservation(observed_at=t, value=Decimal(v), quality_status=q)
        for t, v, q in zip(ts_list, values, st_list, strict=True)
    )
    return RiskFactorObservationSeries(
        factor_key=key,
        observations=obs,
        trading_timezone=tz,
        source="TEST_FEED",
    )


class TestRiskFactorKeyAndModels:
    def test_canonical_sorting_and_key_semantics(self) -> None:
        k_spot_b = _spot_key("TCS")
        k_spot_a = _spot_key("INFY")
        k_fx = _fx_key("USD", "INR")
        k_iv = _iv_key("NIFTY", "30D")
        k_rate = _rate_key("INR", "30D")

        sorted_keys = canonical_sort_risk_factors([k_spot_b, k_rate, k_fx, k_iv, k_spot_a])
        assert sorted_keys == (k_fx, k_iv, k_rate, k_spot_a, k_spot_b)
        assert k_fx.canonical_unit == "LOG_RETURN"
        assert k_iv.canonical_unit == "DECIMAL_VOL_DIFF"
        assert k_rate.canonical_unit == "DECIMAL_RATE_DIFF"

        with pytest.raises(RiskConsistencyError, match=r"Duplicate RiskFactorKey"):
            canonical_sort_risk_factors([k_spot_a, k_spot_a])
        with pytest.raises(RiskValidationError, match=r"at least one"):
            canonical_sort_risk_factors([])

    def test_factor_key_domain_rejections(self) -> None:
        with pytest.raises(ValidationError, match=r"requires explicit quote_currency"):
            RiskFactorKey(factor_type=RiskFactorType.FX_LOG_RETURN, target_id="USD")
        with pytest.raises(ValidationError, match=r"Self-currency"):
            RiskFactorKey(
                factor_type=RiskFactorType.FX_LOG_RETURN,
                target_id="INR",
                quote_currency="INR",
            )
        with pytest.raises(ValidationError, match=r"cannot specify tenor_bucket"):
            RiskFactorKey(
                factor_type=RiskFactorType.SPOT_LOG_RETURN,
                target_id="INFY",
                tenor_bucket="30D",
            )
        with pytest.raises(ValidationError, match=r"cannot specify quote_currency"):
            RiskFactorKey(
                factor_type=RiskFactorType.INTEREST_RATE_CHANGE,
                target_id="INR",
                quote_currency="USD",
            )
        with pytest.raises(ValidationError, match=r"cannot specify quote_currency"):
            RiskFactorKey(
                factor_type=RiskFactorType.IMPLIED_VOL_CHANGE,
                target_id="NIFTY",
                quote_currency="INR",
            )

    def test_series_order_and_domain_invariants(self) -> None:
        k_spot = _spot_key("INFY")
        with pytest.raises(ValidationError, match=r"requires >= 2 observations"):
            _make_obs_series(k_spot, ["100"])
        with pytest.raises(ValidationError, match=r"Duplicate observed_at"):
            _make_obs_series(k_spot, ["100", "101"], timestamps=[_BASE_TS, _BASE_TS])
        with pytest.raises(ValidationError, match=r"chronological order"):
            _make_obs_series(
                k_spot,
                ["100", "101"],
                timestamps=[_BASE_TS + timedelta(days=1), _BASE_TS],
            )
        with pytest.raises(ValidationError, match=r"strictly positive"):
            _make_obs_series(k_spot, ["100", "0"])
        with pytest.raises(ValidationError, match=r"not a valid IANA timezone"):
            _make_obs_series(k_spot, ["100", "101"], tz="Invalid/Nowhere_TZ")
        with pytest.raises(ValidationError, match=r"non-negative"):
            _make_obs_series(_iv_key(), ["0.20", "-0.01"])

    def test_covariance_config_and_matrix_spec_invariants(self) -> None:
        cfg_ewma = CovarianceConfig(estimator=CovarianceEstimatorKind.EWMA)
        assert cfg_ewma.ewma_lambda == Decimal("0.94")

        with pytest.raises(ValidationError, match=r"strictly in \(0, 1\)"):
            CovarianceConfig(estimator=CovarianceEstimatorKind.EWMA, ewma_lambda=Decimal("1"))
        with pytest.raises(ValidationError, match=r"cannot be supplied"):
            CovarianceConfig(
                estimator=CovarianceEstimatorKind.SAMPLE_UNBIASED,
                ewma_lambda=Decimal("0.94"),
            )

        k1 = _spot_key("AAA")
        k2 = _spot_key("BBB")
        from core import CovarianceDiagnostics

        diag2 = CovarianceDiagnostics(
            factor_count=2,
            observation_count=10,
            rank=2,
            min_variance=Decimal("0"),
            max_variance=Decimal("1"),
            zero_variance_factor_count=1,
            symmetry_max_abs_diff=Decimal("0"),
        )
        # Missing covariance entry disallowed
        with pytest.raises(ValidationError, match=r"Missing covariance_matrix"):
            CovarianceMatrixSpec(
                factors=(k1, k2),
                mean_vector=(Decimal("0"), Decimal("0")),
                covariance_matrix=((Decimal("1"), None), (Decimal("0"), Decimal("1"))),  # type: ignore[arg-type]
                correlation_matrix=((Decimal("1"), Decimal("0")), (Decimal("0"), Decimal("1"))),
                diagnostics=diag2,
                assumptions=_assumptions(),
            )
        # Zero variance cannot fabricate numerical correlation
        with pytest.raises(ValidationError, match=r"must be None"):
            CovarianceMatrixSpec(
                factors=(k1, k2),
                mean_vector=(Decimal("0"), Decimal("0")),
                covariance_matrix=((Decimal("0"), Decimal("0")), (Decimal("0"), Decimal("1"))),
                correlation_matrix=((Decimal("0"), Decimal("0")), (Decimal("0"), Decimal("1"))),
                diagnostics=diag2,
                assumptions=_assumptions(),
            )
        # Positive variance cannot omit correlation
        with pytest.raises(ValidationError, match=r"Missing correlation_matrix"):
            CovarianceMatrixSpec(
                factors=(k1, k2),
                mean_vector=(Decimal("0"), Decimal("0")),
                covariance_matrix=((Decimal("1"), Decimal("0")), (Decimal("0"), Decimal("1"))),
                correlation_matrix=((Decimal("1"), None), (None, Decimal("1"))),
                diagnostics=CovarianceDiagnostics(
                    factor_count=2,
                    observation_count=10,
                    rank=2,
                    min_variance=Decimal("1"),
                    max_variance=Decimal("1"),
                    zero_variance_factor_count=0,
                    symmetry_max_abs_diff=Decimal("0"),
                ),
                assumptions=_assumptions(),
            )


class TestAlignmentAndFactorChanges:
    def test_exact_utc_alignment_ragged_counts_and_discarded_tracking(self) -> None:
        k_a = _spot_key("AAA")
        k_b = _spot_key("BBB")
        t = [_BASE_TS + timedelta(days=i) for i in range(5)]
        s_b = _make_obs_series(
            k_b, ["200", "202", "204", "206"], timestamps=[t[0], t[1], t[2], t[4]]
        )
        s_a = _make_obs_series(k_a, ["100", "105", "110"], timestamps=[t[0], t[2], t[4]])

        # Intentionally pass [k_b, k_a] unsorted to verify canonical reordering
        aligned = align_risk_factor_observations([s_b, s_a])
        assert aligned.factors == (k_a, k_b)
        assert aligned.period_start_timestamp == t[0]
        assert aligned.period_end_timestamps == (t[2], t[4])
        assert aligned.diagnostics.aligned_level_count == 3
        assert aligned.diagnostics.aligned_return_count == 2
        assert aligned.diagnostics.discarded_observations_by_factor == (
            (k_a.label, 0),
            (k_b.label, 1),
        )

        # Contradictory cutoff_time_utc under EXACT_UTC_TIMESTAMP_INTERSECTION
        with pytest.raises(RiskConsistencyError, match=r"only valid with"):
            align_risk_factor_observations([s_a, s_b], cutoff_time_utc=time(21, 0))

        # Gap bound check
        with pytest.raises(MissingRiskMarketDataError, match=r"exceeds max_calendar_gap_days"):
            align_risk_factor_observations([s_a, s_b], max_calendar_gap_days=1)

    def test_trading_date_cutoff_cross_timezone_and_lookahead_prevention(self) -> None:
        k_in = _spot_key("NIFTY", "INR")
        k_us = _spot_key("SPX", "USD")

        # Day 1, Day 2, Day 3:
        # NSE closes at 15:30 IST = 10:00 UTC.
        # US closes at 16:00 EST = 21:00 UTC.
        # Also test a post-cutoff observation on Day 4 for US at 22:00 UTC (> cutoff 21:30 UTC).
        nse_ts = [
            datetime(2026, 1, 5, 10, 0, tzinfo=UTC),
            datetime(2026, 1, 6, 10, 0, tzinfo=UTC),
            datetime(2026, 1, 7, 10, 0, tzinfo=UTC),
            datetime(2026, 1, 8, 10, 0, tzinfo=UTC),
        ]
        us_ts = [
            datetime(2026, 1, 5, 21, 0, tzinfo=UTC),
            datetime(2026, 1, 6, 21, 0, tzinfo=UTC),
            datetime(2026, 1, 7, 21, 0, tzinfo=UTC),
            datetime(2026, 1, 8, 22, 0, tzinfo=UTC),  # After 21:30 UTC cutoff -> excluded!
        ]
        s_in = _make_obs_series(
            k_in, ["100", "102", "104", "106"], timestamps=nse_ts, tz="Asia/Kolkata"
        )
        s_us = _make_obs_series(
            k_us, ["500", "505", "510", "999"], timestamps=us_ts, tz="America/New_York"
        )

        aligned = align_risk_factor_observations(
            [s_in, s_us],
            policy=AlignmentPolicy.TRADING_DATE_CUTOFF,
            cutoff_time_utc=time(21, 30),
        )
        assert RiskEstimationFlag.CROSS_TIMEZONE_ALIGNMENT in aligned.diagnostics.estimation_flags
        assert aligned.diagnostics.aligned_level_count == 3
        assert aligned.diagnostics.aligned_return_count == 2
        assert aligned.diagnostics.discarded_observations_by_factor == (
            (k_in.label, 1),
            (k_us.label, 1),
        )
        # Ensure Jan 8 spike "999" was NOT leaked
        assert aligned.period_end_timestamps[-1] == datetime(2026, 1, 7, 21, 30, tzinfo=UTC)

        # Duplicate local trading date rejection (even if distinct UTC timestamps)
        dup_ts = [
            datetime(2026, 1, 5, 9, 0, tzinfo=UTC),
            datetime(2026, 1, 5, 10, 0, tzinfo=UTC),
            datetime(2026, 1, 6, 10, 0, tzinfo=UTC),
        ]
        s_dup = _make_obs_series(k_in, ["100", "101", "102"], timestamps=dup_ts, tz="Asia/Kolkata")
        with pytest.raises(RiskConsistencyError, match=r"Duplicate local trading date"):
            align_risk_factor_observations(
                [s_dup],
                policy=AlignmentPolicy.TRADING_DATE_CUTOFF,
                cutoff_time_utc=time(21, 30),
            )

        # Missing trading_timezone rejection
        s_no_tz = _make_obs_series(k_in, ["100", "101", "102"], timestamps=nse_ts[:3], tz=None)
        with pytest.raises(MissingRiskMarketDataError, match=r"lacks explicit trading_timezone"):
            align_risk_factor_observations(
                [s_no_tz],
                policy=AlignmentPolicy.TRADING_DATE_CUTOFF,
                cutoff_time_utc=time(21, 30),
            )

    def test_quality_gating_and_compute_factor_changes(self) -> None:
        k_s = _spot_key("INFY")
        s_suspect = _make_obs_series(
            k_s,
            ["100", "110", "121"],
            statuses=[DataQualityStatus.VALID, DataQualityStatus.SUSPECT, DataQualityStatus.VALID],
        )
        with pytest.raises(QuoteConsistencyError, match=r"disallowed quality_status"):
            align_risk_factor_observations([s_suspect])

        s_stale = _make_obs_series(
            k_s,
            ["100", "110", "121"],
            statuses=[DataQualityStatus.VALID, DataQualityStatus.STALE, DataQualityStatus.VALID],
        )
        with pytest.raises(QuoteConsistencyError, match=r"allow_stale_quotes=False"):
            align_risk_factor_observations([s_stale], allow_stale_quotes=False)

        aligned_stale = align_risk_factor_observations([s_stale], allow_stale_quotes=True)
        assert RiskEstimationFlag.STALE_INPUT_ALLOWED in aligned_stale.diagnostics.estimation_flags

        # Exact geometric ratio gives bit-for-bit identical log returns
        changes = compute_factor_changes(k_s, [Decimal("100"), Decimal("110"), Decimal("121")])
        assert changes[0] == changes[1]
        expected_ln_1_1 = Decimal("0.09531017980432486004395212328")
        assert abs(changes[0] - expected_ln_1_1) < Decimal("1e-26")

        # Exact additive differences for IV & rate changes
        iv_diff = compute_factor_changes(
            _iv_key(), [Decimal("0.20"), Decimal("0.22"), Decimal("0.19")]
        )
        assert iv_diff == (Decimal("0.02"), Decimal("-0.03"))


class TestCovarianceEstimation:
    def _build_two_factor_returns(self, count: int) -> object:
        # Construct deterministic alternating pattern so analytical covariance is exact:
        # r1 alternates (+0.02, -0.02), r2 alternates (+0.01, -0.01) or orthogonal.
        k1 = _spot_key("AAA")
        k2 = _iv_key("NIFTY", "30D")
        ts = [_BASE_TS + timedelta(days=i) for i in range(count + 1)]
        rows = tuple(
            (
                Decimal("0.02") if t % 2 == 0 else Decimal("-0.02"),
                Decimal("0.03") if (t // 2) % 2 == 0 else Decimal("-0.03"),
            )
            for t in range(count)
        )
        return core.AlignedFactorReturns(
            factors=(k2, k1) if k2.sort_key < k1.sort_key else (k1, k2),
            period_start_timestamp=ts[0],
            period_end_timestamps=tuple(ts[1:]),
            returns_by_period=rows,
            diagnostics=core.AlignmentDiagnostics(
                alignment_policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
                factor_count=2,
                aligned_level_count=count + 1,
                aligned_return_count=count,
                discarded_observations_by_factor=((k2.label, 0), (k1.label, 0)),
            ),
            assumptions=_assumptions(),
        )

    def test_sample_sufficiency_and_exact_estimators(self) -> None:
        # K=2, min_observations=12 -> requires 12; count=11 must fail
        ret_short = self._build_two_factor_returns(11)
        with pytest.raises(RiskValidationError, match=r"below required minimum"):
            estimate_covariance_matrix(ret_short, CovarianceConfig(min_observations=12))  # type: ignore[arg-type]

        # Test K=8 with min_observations=10 -> max(8+5, 10) = 13 rule
        keys8 = tuple(_spot_key(f"A{i:02d}") for i in range(8))
        ts13 = [_BASE_TS + timedelta(days=i) for i in range(13)]
        ret8_short = core.AlignedFactorReturns(
            factors=keys8,
            period_start_timestamp=ts13[0],
            period_end_timestamps=tuple(ts13[1:]),
            returns_by_period=tuple(tuple(Decimal("0.01") for _ in range(8)) for _ in range(12)),
            diagnostics=core.AlignmentDiagnostics(
                alignment_policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
                factor_count=8,
                aligned_level_count=13,
                aligned_return_count=12,
                discarded_observations_by_factor=tuple((k.label, 0) for k in keys8),
            ),
            assumptions=_assumptions(),
        )
        with pytest.raises(
            RiskValidationError, match=r"max\(K \+ 5 = 13, min_observations = 10\) = 13"
        ):
            estimate_covariance_matrix(ret8_short, CovarianceConfig(min_observations=10))

        # Analytical 8-period sample MLE & Unbiased check (n=8 -> 4 cycles of 2,2)
        ret8 = self._build_two_factor_returns(8)
        spec_mle = estimate_covariance_matrix(
            ret8,  # type: ignore[arg-type]
            CovarianceConfig(
                estimator=CovarianceEstimatorKind.SAMPLE_MLE,
                min_observations=8,
                validate_spectrum=True,
            ),
        )
        # col0 has values (+0.02, -0.02) -> mean 0, MLE var = 0.0004
        # col1 has values (+0.03, +0.03, -0.03, -0.03) -> mean 0, MLE var = 0.0009, cov = 0
        assert spec_mle.mean_vector == (Decimal("0"), Decimal("0"))
        assert spec_mle.covariance_matrix[0][0] == Decimal("0.0004")
        assert spec_mle.covariance_matrix[1][1] == Decimal("0.0009")
        assert spec_mle.covariance_matrix[0][1] == Decimal("0")
        assert spec_mle.correlation_matrix[0][0] == Decimal("1")
        assert spec_mle.correlation_matrix[0][1] == Decimal("0")
        assert spec_mle.diagnostics.spectral_max_eigenvalue == Decimal("0.0009")
        assert spec_mle.diagnostics.spectral_min_eigenvalue == Decimal("0.0004")
        assert spec_mle.diagnostics.condition_number == Decimal("2.25")

        spec_unb = estimate_covariance_matrix(
            ret8,  # type: ignore[arg-type]
            CovarianceConfig(estimator=CovarianceEstimatorKind.SAMPLE_UNBIASED, min_observations=8),
        )
        assert abs(spec_unb.covariance_matrix[0][0] - Decimal("0.0032") / Decimal("7")) < Decimal(
            "1e-26"
        )

    def test_ewma_finite_sample_weights_and_demeaning_toggle(self) -> None:
        # K=1, T=7 (so T >= max(6, 7)): r = [1, 2, 3, 4, 5, 6, 7] * 0.01, lambda = 0.5
        k1 = _spot_key("AAA")
        ts = [_BASE_TS + timedelta(days=i) for i in range(8)]
        r_vals = [Decimal("0.01") * Decimal(i) for i in range(1, 8)]
        ret = core.AlignedFactorReturns(
            factors=(k1,),
            period_start_timestamp=ts[0],
            period_end_timestamps=tuple(ts[1:]),
            returns_by_period=tuple((v,) for v in r_vals),
            diagnostics=core.AlignmentDiagnostics(
                alignment_policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
                factor_count=1,
                aligned_level_count=8,
                aligned_return_count=7,
                discarded_observations_by_factor=((k1.label, 0),),
            ),
            assumptions=_assumptions(),
        )
        lam = Decimal("0.5")
        weights_raw = [lam ** (6 - t) for t in range(7)]  # [1/64, 1/32, ..., 1]
        w_sum = sum(weights_raw)
        w_norm = [w / w_sum for w in weights_raw]
        expected_mu = sum(w * r for w, r in zip(w_norm, r_vals, strict=True))
        expected_dem_var = sum(
            w * (r - expected_mu) ** 2 for w, r in zip(w_norm, r_vals, strict=True)
        )
        expected_undem_var = sum(w * r**2 for w, r in zip(w_norm, r_vals, strict=True))

        spec_dem = estimate_covariance_matrix(
            ret,
            CovarianceConfig(
                estimator=CovarianceEstimatorKind.EWMA,
                ewma_lambda=lam,
                demean_ewma=True,
                min_observations=7,
            ),
        )
        spec_undem = estimate_covariance_matrix(
            ret,
            CovarianceConfig(
                estimator=CovarianceEstimatorKind.EWMA,
                ewma_lambda=lam,
                demean_ewma=False,
                min_observations=7,
            ),
        )
        assert abs(spec_dem.mean_vector[0] - expected_mu) < Decimal("1e-26")
        assert abs(spec_dem.covariance_matrix[0][0] - expected_dem_var) < Decimal("1e-26")
        assert abs(spec_undem.covariance_matrix[0][0] - expected_undem_var) < Decimal("1e-26")
        assert spec_undem.covariance_matrix[0][0] > spec_dem.covariance_matrix[0][0]

    def test_zero_variance_constant_ratio_over_prime_period_count(self) -> None:
        # 7 returns (8 levels), exact 10% growth -> sample variance must be EXACT zero for T=7
        k_const = _spot_key("CONST")
        k_var = _spot_key("MOVE")
        ts = [_BASE_TS + timedelta(days=i) for i in range(8)]
        const_prices = [str(Decimal("100") * (Decimal("1.1") ** i)) for i in range(8)]
        var_prices = ["100", "105", "102", "108", "104", "111", "109", "115"]
        s_const = _make_obs_series(k_const, const_prices, timestamps=ts)
        s_var = _make_obs_series(k_var, var_prices, timestamps=ts)

        aligned = align_risk_factor_observations([s_var, s_const])
        spec = estimate_covariance_matrix(aligned, CovarianceConfig(min_observations=7))
        assert spec.factors == (k_const, k_var)
        assert spec.covariance_matrix[0][0] == Decimal("0")
        assert spec.covariance_matrix[0][1] == Decimal("0")
        assert spec.correlation_matrix[0][0] is None
        assert spec.correlation_matrix[0][1] is None
        assert spec.correlation_matrix[1][1] == Decimal("1")
        assert spec.diagnostics.zero_variance_factor_count == 1
        assert RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX in spec.diagnostics.estimation_flags


class TestCholeskyAndJacobiFactorizations:
    def test_pivoted_cholesky_pivoting_and_singular_ranks(self) -> None:
        k0, k1, k2 = _spot_key("A"), _spot_key("B"), _spot_key("C")
        # Full-rank 3x3 diagonal with reversed variances [1, 9, 4] -> pivots must pick [1, 2, 0]
        from core import CovarianceDiagnostics

        spec_pd = CovarianceMatrixSpec(
            factors=(k0, k1, k2),
            mean_vector=(Decimal("0"),) * 3,
            covariance_matrix=(
                (Decimal("1"), Decimal("0"), Decimal("0")),
                (Decimal("0"), Decimal("9"), Decimal("0")),
                (Decimal("0"), Decimal("0"), Decimal("4")),
            ),
            correlation_matrix=(
                (Decimal("1"), Decimal("0"), Decimal("0")),
                (Decimal("0"), Decimal("1"), Decimal("0")),
                (Decimal("0"), Decimal("0"), Decimal("1")),
            ),
            diagnostics=CovarianceDiagnostics(
                factor_count=3,
                min_variance=Decimal("1"),
                max_variance=Decimal("9"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        chol = compute_pivoted_cholesky(spec_pd)
        assert chol.rank == 3
        assert chol.pivot_order == (1, 2, 0)
        assert chol.is_singular_psd is False
        assert chol.factor_matrix == (
            (Decimal("0"), Decimal("0"), Decimal("1")),
            (Decimal("3"), Decimal("0"), Decimal("0")),
            (Decimal("0"), Decimal("2"), Decimal("0")),
        )

        # Rank-1 outer product v = [2, -3, 1], Sigma = v * v^T -> rank=1
        v = [Decimal("2"), Decimal("-3"), Decimal("1")]
        mat_r1 = tuple(tuple(v[i] * v[j] for j in range(3)) for i in range(3))
        corr_r1 = tuple(
            tuple(Decimal("1") if v[i] * v[j] > 0 else Decimal("-1") for j in range(3))
            for i in range(3)
        )
        spec_r1 = CovarianceMatrixSpec(
            factors=(k0, k1, k2),
            mean_vector=(Decimal("0"),) * 3,
            covariance_matrix=mat_r1,
            correlation_matrix=corr_r1,
            diagnostics=CovarianceDiagnostics(
                factor_count=3,
                min_variance=Decimal("1"),
                max_variance=Decimal("9"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        chol_r1 = compute_pivoted_cholesky(spec_r1)
        assert chol_r1.rank == 1
        assert chol_r1.pivot_order[0] == 1
        assert chol_r1.is_singular_psd is True
        assert RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX in chol_r1.estimation_flags
        assert chol_r1.reconstruction_max_abs_error == Decimal("0")

        # Exact zero matrix -> rank=0
        spec_zero = CovarianceMatrixSpec(
            factors=(k0, k1),
            mean_vector=(Decimal("0"), Decimal("0")),
            covariance_matrix=((Decimal("0"), Decimal("0")), (Decimal("0"), Decimal("0"))),
            correlation_matrix=((None, None), (None, None)),
            diagnostics=CovarianceDiagnostics(
                factor_count=2,
                min_variance=Decimal("0"),
                max_variance=Decimal("0"),
                zero_variance_factor_count=2,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        chol_z = compute_pivoted_cholesky(spec_zero)
        assert chol_z.rank == 0
        assert chol_z.factor_matrix == ((), ())
        assert chol_z.is_singular_psd is True

    def test_indefinite_and_zero_diagonal_schur_traps_rejected(self) -> None:
        from core import CovarianceDiagnostics

        k0, k1, k2 = _spot_key("A"), _spot_key("B"), _spot_key("C")
        # Pairwise valid 3x3 correlation triple (0.9, 0.9, -0.9) is INDEFINITE
        spec_bad_triple = CovarianceMatrixSpec(
            factors=(k0, k1, k2),
            mean_vector=(Decimal("0"),) * 3,
            covariance_matrix=(
                (Decimal("1"), Decimal("0.9"), Decimal("0.9")),
                (Decimal("0.9"), Decimal("1"), Decimal("-0.9")),
                (Decimal("0.9"), Decimal("-0.9"), Decimal("1")),
            ),
            correlation_matrix=(
                (Decimal("1"), Decimal("0.9"), Decimal("0.9")),
                (Decimal("0.9"), Decimal("1"), Decimal("-0.9")),
                (Decimal("0.9"), Decimal("-0.9"), Decimal("1")),
            ),
            diagnostics=CovarianceDiagnostics(
                factor_count=3,
                min_variance=Decimal("1"),
                max_variance=Decimal("1"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        with pytest.raises(RiskCalculationError, match=r"indefinite"):
            compute_pivoted_cholesky(spec_bad_triple)
        with pytest.raises(RiskCalculationError, match=r"indefinite"):
            compute_jacobi_eigendecomposition(spec_bad_triple)
        with pytest.raises(RiskCalculationError, match=r"indefinite"):
            validate_covariance_matrix(spec_bad_triple)

        # Schur complement trap: [[1, 1, 1], [1, 1, 0], [1, 0, 1]] has zero remaining diagonals
        # after pivot 0, yet off-diagonal Schur residual R_{12} = -1 != 0 (indefinite, det = -1).
        spec_schur_trap = CovarianceMatrixSpec(
            factors=(k0, k1, k2),
            mean_vector=(Decimal("0"),) * 3,
            covariance_matrix=(
                (Decimal("1"), Decimal("1"), Decimal("1")),
                (Decimal("1"), Decimal("1"), Decimal("0")),
                (Decimal("1"), Decimal("0"), Decimal("1")),
            ),
            correlation_matrix=(
                (Decimal("1"), Decimal("1"), Decimal("1")),
                (Decimal("1"), Decimal("1"), Decimal("0")),
                (Decimal("1"), Decimal("0"), Decimal("1")),
            ),
            diagnostics=CovarianceDiagnostics(
                factor_count=3,
                min_variance=Decimal("1"),
                max_variance=Decimal("1"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        with pytest.raises(RiskCalculationError, match=r"unpivoted Schur residual"):
            compute_pivoted_cholesky(spec_schur_trap)

        # Direct internal zero-diagonal indefinite check [[0, 1], [1, 0]]
        with pytest.raises(RiskCalculationError, match=r"unpivoted Schur residual"):
            _compute_pivoted_cholesky_internal(
                factors=(k0, k1),
                cov_matrix=((Decimal("0"), Decimal("1")), (Decimal("1"), Decimal("0"))),
                work_prec=80,
                assumptions=_assumptions(),
            )

    def test_jacobi_analytical_eigenpairs_conditioning_and_caps(self) -> None:
        from core import CovarianceDiagnostics

        k0, k1, k2 = _spot_key("A"), _spot_key("B"), _spot_key("C")
        # [[2, 1], [1, 2]] -> eigenvalues (3, 1), cond = 3
        spec2 = CovarianceMatrixSpec(
            factors=(k0, k1),
            mean_vector=(Decimal("0"), Decimal("0")),
            covariance_matrix=((Decimal("2"), Decimal("1")), (Decimal("1"), Decimal("2"))),
            correlation_matrix=((Decimal("1"), Decimal("0.5")), (Decimal("0.5"), Decimal("1"))),
            diagnostics=CovarianceDiagnostics(
                factor_count=2,
                min_variance=Decimal("2"),
                max_variance=Decimal("2"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        jac = compute_jacobi_eigendecomposition(spec2)
        assert jac.eigenvalues == (Decimal("3"), Decimal("1"))
        assert jac.condition_number == Decimal("3")
        assert jac.orthogonality_max_abs_error < Decimal("1e-26")
        assert jac.reconstruction_max_abs_error < Decimal("1e-25")
        assert jac.eigenvectors[0][0] > Decimal("0")

        # Repeated eigenvalue matrix: rank-2 symmetric (eigenvalues 5, 5, 0)
        # V = [[3, 0, 4], [0, 5, 0], [4, 0, -3]]/5 columns 0, 1 give diag(5,5,0) in rotated basis
        # Specifically Sigma = 5 * (e0 e0^T + e_mix e_mix^T) = [[5,0,0],[0, 3.2, 2.4],[0, 2.4, 1.8]]
        spec_rep = CovarianceMatrixSpec(
            factors=(k0, k1, k2),
            mean_vector=(Decimal("0"),) * 3,
            covariance_matrix=(
                (Decimal("5"), Decimal("0"), Decimal("0")),
                (Decimal("0"), Decimal("3.2"), Decimal("2.4")),
                (Decimal("0"), Decimal("2.4"), Decimal("1.8")),
            ),
            correlation_matrix=(
                (Decimal("1"), Decimal("0"), Decimal("0")),
                (Decimal("0"), Decimal("1"), Decimal("1")),
                (Decimal("0"), Decimal("1"), Decimal("1")),
            ),
            diagnostics=CovarianceDiagnostics(
                factor_count=3,
                min_variance=Decimal("1.8"),
                max_variance=Decimal("5"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        # Note: 3.2*1.8 = 5.76, sqrt = 2.4 -> exact rank 2 (5, 5, 0)
        jac_rep = compute_jacobi_eigendecomposition(spec_rep)
        assert jac_rep.eigenvalues == (Decimal("5"), Decimal("5"), Decimal("0"))
        assert jac_rep.effective_rank == 2
        assert jac_rep.condition_number is None
        assert RiskEstimationFlag.SINGULAR_COVARIANCE_MATRIX in jac_rep.estimation_flags

        # High condition number flag (> 1e8)
        spec_cond = CovarianceMatrixSpec(
            factors=(k0, k1),
            mean_vector=(Decimal("0"), Decimal("0")),
            covariance_matrix=((Decimal("1e9"), Decimal("0")), (Decimal("0"), Decimal("1"))),
            correlation_matrix=((Decimal("1"), Decimal("0")), (Decimal("0"), Decimal("1"))),
            diagnostics=CovarianceDiagnostics(
                factor_count=2,
                min_variance=Decimal("1"),
                max_variance=Decimal("1e9"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        jac_cond = compute_jacobi_eigendecomposition(spec_cond)
        assert jac_cond.condition_number == Decimal("1000000000")
        assert RiskEstimationFlag.HIGH_CONDITION_NUMBER_COVARIANCE in jac_cond.estimation_flags

        # Boundary K=60 succeeds, K=61 raises RiskResourceLimitError
        keys60 = tuple(_spot_key(f"F{i:03d}") for i in range(MAX_SPECTRAL_DIAG_FACTORS))
        eye60 = tuple(
            tuple(Decimal("1") if i == j else Decimal("0") for j in range(60)) for i in range(60)
        )
        spec60 = CovarianceMatrixSpec(
            factors=keys60,
            mean_vector=(Decimal("0"),) * 60,
            covariance_matrix=eye60,
            correlation_matrix=eye60,
            diagnostics=CovarianceDiagnostics(
                factor_count=60,
                min_variance=Decimal("1"),
                max_variance=Decimal("1"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        jac60 = compute_jacobi_eigendecomposition(spec60)
        assert jac60.dimension == 60
        assert jac60.effective_rank == 60

        keys61 = tuple(_spot_key(f"G{i:03d}") for i in range(MAX_SPECTRAL_DIAG_FACTORS + 1))
        eye61 = tuple(
            tuple(Decimal("1") if i == j else Decimal("0") for j in range(61)) for i in range(61)
        )
        spec61 = CovarianceMatrixSpec(
            factors=keys61,
            mean_vector=(Decimal("0"),) * 61,
            covariance_matrix=eye61,
            correlation_matrix=eye61,
            diagnostics=CovarianceDiagnostics(
                factor_count=61,
                min_variance=Decimal("1"),
                max_variance=Decimal("1"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        with pytest.raises(RiskResourceLimitError, match=r"MAX_SPECTRAL_DIAG_FACTORS"):
            compute_jacobi_eigendecomposition(spec61)

        assert MAX_RISK_FACTORS == 100


class TestMarketDataAlignmentAdapter:
    def test_ohlcv_adjusted_close_and_fx_direction_enforcement(self) -> None:
        asset = UnderlyingAsset(
            asset_id="RELIANCE",
            symbol="RELIANCE",
            display_name="Reliance Industries",
            category=AssetCategory.EQUITY,
            currency="INR",
        )
        bars_no_adj = tuple(
            OHLCVBar(
                instrument_id="RELIANCE",
                bar_timestamp=_BASE_TS + timedelta(days=i),
                interval=BarInterval.ONE_DAY,
                open=Decimal("100"),
                high=Decimal("110"),
                low=Decimal("99"),
                close=Decimal(str(100 + i)),
                adjusted_close=None,
                volume=Decimal("1000"),
                currency="INR",
                source="NSE",
                quality_status=DataQualityStatus.STALE if i == 1 else DataQualityStatus.VALID,
            )
            for i in range(9)
        )
        series_raw = HistoricalOHLCVSeries(
            asset=asset,
            interval=BarInterval.ONE_DAY,
            bars=bars_no_adj,
            source="NSE",
            retrieved_at=_BASE_TS + timedelta(days=10),
        )
        # Missing adjusted_close must not silently fall back to close
        with pytest.raises(DomainValidationError, match=r"adjusted_close=None"):
            ohlcv_series_to_risk_factor_series(series_raw, use_adjusted_close=True)

        # Quality status from OHLCVBar must be preserved
        converted = ohlcv_series_to_risk_factor_series(series_raw, use_adjusted_close=False)
        assert converted.observations[1].quality_status == DataQualityStatus.STALE

        # FX quotes: USD/INR into portfolio_base_currency="INR"
        fx_good = [
            FxRateQuote(
                base_currency="USD",
                quote_currency="INR",
                rate=Decimal("83.0") + Decimal("0.1") * Decimal((i * 3) % 5),
                as_of=_BASE_TS + timedelta(days=i),
                source="FX_FEED",
            )
            for i in range(9)
        ]
        # Inverted direction INR/USD rejected without silent inversion
        fx_inverted = [
            FxRateQuote(
                base_currency="INR",
                quote_currency="USD",
                rate=Decimal("0.012"),
                as_of=_BASE_TS + timedelta(days=i),
                source="FX_FEED",
            )
            for i in range(3)
        ]
        with pytest.raises(CurrencyMismatchError, match=r"inverted FX quotes"):
            fx_quotes_to_risk_factor_series(fx_inverted, portfolio_base_currency="INR")

        # End-to-end integration from market_data adapters to CovarianceMatrixSpec & Jacobi
        aligned = align_market_data_risk_factors(
            ohlcv_series=[series_raw],
            fx_quote_series=[fx_good],
            portfolio_base_currency="INR",
            allow_stale_quotes=True,
        )
        cov = estimate_covariance_matrix(
            aligned,
            CovarianceConfig(min_observations=8, allow_stale_quotes=True, validate_spectrum=True),
        )
        assert cov.diagnostics.factor_count == 2
        assert cov.diagnostics.rank == 2
        assert RiskEstimationFlag.STALE_INPUT_ALLOWED in cov.diagnostics.estimation_flags
        chol = compute_pivoted_cholesky(cov)
        assert chol.rank == 2

        # Additional edge checks for FX validation and non-sequence guards
        fx_mixed_src = [
            fx_good[0],
            FxRateQuote(
                base_currency="USD",
                quote_currency="INR",
                rate=Decimal("83.5"),
                as_of=_BASE_TS + timedelta(days=1),
                source="OTHER_FEED",
            ),
        ]
        with pytest.raises(RiskConsistencyError, match=r"mixed quote sources"):
            fx_quotes_to_risk_factor_series(fx_mixed_src, portfolio_base_currency="INR")
        with pytest.raises(RiskValidationError, match=r"non-string sequence"):
            align_market_data_risk_factors(ohlcv_series="bad")  # type: ignore[arg-type]

    def test_audit_edge_cases_scale_sweeps_overflow_and_causal_overlap(self) -> None:
        from core import CovarianceDiagnostics

        # 1. Tiny scale matrix 1e-40 * I_2 maintains full rank and cond=1
        k0, k1 = _spot_key("A"), _spot_key("B")
        eps = Decimal("1e-40")
        spec_tiny = CovarianceMatrixSpec(
            factors=(k0, k1),
            mean_vector=(Decimal("0"), Decimal("0")),
            covariance_matrix=((eps, Decimal("0")), (Decimal("0"), eps)),
            correlation_matrix=((Decimal("1"), Decimal("0")), (Decimal("0"), Decimal("1"))),
            diagnostics=CovarianceDiagnostics(
                factor_count=2,
                min_variance=eps,
                max_variance=eps,
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        chol_tiny = compute_pivoted_cholesky(spec_tiny)
        jac_tiny = compute_jacobi_eigendecomposition(spec_tiny)
        assert chol_tiny.rank == 2
        assert jac_tiny.effective_rank == 2
        assert jac_tiny.condition_number == Decimal("1")

        # 2. Jacobi non-convergence when max_sweeps=1 on non-trivial symmetric PD 4x4 matrix
        keys4 = tuple(_spot_key(f"J{i}") for i in range(4))
        dense4 = (
            (Decimal("5"), Decimal("1"), Decimal("2"), Decimal("0.5")),
            (Decimal("1"), Decimal("5"), Decimal("0.5"), Decimal("1.5")),
            (Decimal("2"), Decimal("0.5"), Decimal("5"), Decimal("1")),
            (Decimal("0.5"), Decimal("1.5"), Decimal("1"), Decimal("5")),
        )
        corr4 = tuple(tuple(val / Decimal("5") for val in row) for row in dense4)
        spec4 = CovarianceMatrixSpec(
            factors=keys4,
            mean_vector=(Decimal("0"),) * 4,
            covariance_matrix=dense4,
            correlation_matrix=corr4,
            diagnostics=CovarianceDiagnostics(
                factor_count=4,
                min_variance=Decimal("5"),
                max_variance=Decimal("5"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=_assumptions(),
        )
        with pytest.raises(RiskCalculationError, match=r"did not converge within 1 sweeps"):
            compute_jacobi_eigendecomposition(spec4, max_sweeps=1)
        assert compute_jacobi_eigendecomposition(spec4).effective_rank == 4

        # 3. Cross-timezone causal overlap rejection in TRADING_DATE_CUTOFF
        k_ki = _spot_key("KIRI", "NZD")
        k_in = _spot_key("NIFTY", "INR")
        s_ki = _make_obs_series(
            k_ki,
            ["100", "101", "102"],
            timestamps=[
                datetime(2026, 1, 4, 10, 30, tzinfo=UTC),
                datetime(2026, 1, 5, 10, 30, tzinfo=UTC),
                datetime(2026, 1, 6, 10, 30, tzinfo=UTC),
            ],
            tz="Pacific/Kiritimati",
        )
        s_in = _make_obs_series(
            k_in,
            ["200", "202", "204"],
            timestamps=[
                datetime(2026, 1, 5, 10, 0, tzinfo=UTC),
                datetime(2026, 1, 6, 10, 0, tzinfo=UTC),
                datetime(2026, 1, 7, 10, 0, tzinfo=UTC),
            ],
            tz="Asia/Kolkata",
        )
        with pytest.raises(RiskConsistencyError, match=r"Causal alignment violation"):
            align_risk_factor_observations(
                [s_ki, s_in],
                policy=AlignmentPolicy.TRADING_DATE_CUTOFF,
                cutoff_time_utc=time(21, 0),
            )

        # 4. Extreme arithmetic overflow in covariance estimation raises RiskCalculationError
        huge_r = Decimal("1e600000")
        ts_huge = [_BASE_TS + timedelta(days=i) for i in range(9)]
        ret_huge = core.AlignedFactorReturns(
            factors=(k0, k1),
            period_start_timestamp=ts_huge[0],
            period_end_timestamps=tuple(ts_huge[1:]),
            returns_by_period=tuple(
                (
                    huge_r if i % 2 == 0 else -huge_r,
                    Decimal("0.01") if i % 2 == 0 else Decimal("-0.01"),
                )
                for i in range(8)
            ),
            diagnostics=core.AlignmentDiagnostics(
                alignment_policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
                factor_count=2,
                aligned_level_count=9,
                aligned_return_count=8,
                discarded_observations_by_factor=((k0.label, 0), (k1.label, 0)),
            ),
            assumptions=_assumptions(),
        )
        with pytest.raises(RiskCalculationError, match=r"numerical failure|overflows"):
            estimate_covariance_matrix(ret_huge, CovarianceConfig(min_observations=8))


class TestArchitectureAndContextIsolation:
    def test_pure_decimal_ast_and_no_float_or_forbidden_imports(self) -> None:
        modules = [
            _ROOT / "core" / "models" / "covariance.py",
            _ROOT / "core" / "covariance.py",
            _ROOT / "market_data" / "alignment.py",
        ]
        forbidden_pkgs = {"numpy", "scipy", "pandas", "streamlit", "sqlalchemy"}
        for path in modules:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == "float":
                        pytest.fail(f"Forbidden float() call in {path}")
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "ln":
                        pytest.fail(f"Forbidden .ln() call in {path}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0]
                        assert root_pkg not in forbidden_pkgs
                        if "core" in path.parts:
                            assert root_pkg != "market_data"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0]
                    assert root_pkg not in forbidden_pkgs
                    if "core" in path.parts:
                        assert root_pkg != "market_data"

    def test_caller_decimal_context_preserved(self) -> None:
        with localcontext() as ctx:
            ctx.prec = 9
            ctx.rounding = ROUND_DOWN
            ctx.traps[Inexact] = True

            before = (getcontext().prec, getcontext().rounding, getcontext().traps[Inexact])
            k0, k1 = _spot_key("AAA"), _spot_key("BBB")
            s0 = _make_obs_series(k0, ["100", "102", "101", "104", "103", "106", "108", "107"])
            s1 = _make_obs_series(k1, ["200", "201", "204", "203", "206", "205", "209", "211"])
            aligned = align_risk_factor_observations([s0, s1])
            spec = estimate_covariance_matrix(
                aligned,
                CovarianceConfig(min_observations=7, validate_spectrum=True),
            )
            compute_pivoted_cholesky(spec)
            after = (getcontext().prec, getcontext().rounding, getcontext().traps[Inexact])
            assert after == before

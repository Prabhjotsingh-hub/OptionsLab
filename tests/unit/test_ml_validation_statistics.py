"""Unit tests for Phase 11.7 statistical inference, Student-t quadrature, DM & FDR."""

from __future__ import annotations

import math

import pytest

from backtesting.validation.enums import MultipleTestingDependenceMode
from ml.validation import (
    LossDifferentialFunction,
    MLValidationStatisticalError,
    apply_multiple_comparison_control,
    compute_diebold_mariano_test,
    compute_pointwise_loss_vector,
    student_t_two_sided_pvalue,
)


class TestStudentTQuadratureOracles:
    def test_exact_analytical_cauchy_t1_and_t2_distributions(self) -> None:
        assert student_t_two_sided_pvalue(0.0, 5) == 1.0
        # For df=1 (Cauchy): P(|T| >= t) = 1 - (2/pi) * arctan(|t|)
        for t_val in (0.5, 1.0, 2.5, 5.0):
            expected_t1 = 1.0 - (2.0 / math.pi) * math.atan(abs(t_val))
            got_t1 = student_t_two_sided_pvalue(t_val, 1)
            assert math.isclose(got_t1, expected_t1, abs_tol=1e-10)

        # For df=2: P(|T| >= t) = 1 - |t| / sqrt(t^2 + 2)
        for t_val in (0.7, 1.5, 3.0):
            expected_t2 = 1.0 - abs(t_val) / math.sqrt(t_val * t_val + 2.0)
            got_t2 = student_t_two_sided_pvalue(t_val, 2)
            assert math.isclose(got_t2, expected_t2, abs_tol=1e-10)

        # Symmetry & large df normal convergence (t=1.9599639845 -> ~0.05)
        assert math.isclose(
            student_t_two_sided_pvalue(-2.1, 15),
            student_t_two_sided_pvalue(2.1, 15),
            abs_tol=1e-14,
        )
        assert math.isclose(student_t_two_sided_pvalue(1.9599639845, 600), 0.05, abs_tol=1e-5)

        with pytest.raises(MLValidationStatisticalError):
            student_t_two_sided_pvalue(1.0, 0)


class TestPointwiseLossesDieboldMarianoAndFDR:
    def test_pointwise_loss_vectors_match_analytical_formulas(self) -> None:
        mse = compute_pointwise_loss_vector(
            predictions=[0.2, 0.4],
            targets=[0.5, 0.4],
            loss_function=LossDifferentialFunction.SQUARED_ERROR,
        )
        assert math.isclose(float(mse[0]), 0.09, abs_tol=1e-14)
        assert math.isclose(float(mse[1]), 0.0, abs_tol=1e-14)

        winkler = compute_pointwise_loss_vector(
            predictions=[0.5, 0.5],
            targets=[0.5, 0.8],
            loss_function=LossDifferentialFunction.WINKLER_SCORE,
            interval_lows=[0.4, 0.4],
            interval_highs=[0.6, 0.6],
            nominal_coverage=0.90,
        )
        # First point inside [0.4, 0.6]: width = 0.2
        # Second point y=0.8 > 0.6 with alpha=0.10: width 0.2 + (2/0.10)*(0.2) = 4.2
        assert math.isclose(float(winkler[0]), 0.2, abs_tol=1e-12)
        assert math.isclose(float(winkler[1]), 4.2, abs_tol=1e-12)

    def test_diebold_mariano_edge_cases_and_hac_hln_oracle(self) -> None:
        # 1. Sample size < 10 -> explicit invalid flag
        res_small = compute_diebold_mariano_test(
            hypothesis_id="h_small",
            model_id="c1",
            benchmark_model_id="b1",
            target_id="t1",
            horizon_bars=1,
            loss_function=LossDifferentialFunction.SQUARED_ERROR,
            candidate_losses=[0.1] * 8,
            benchmark_losses=[0.2] * 8,
        )
        assert res_small.is_valid_test is False
        assert "INSUFFICIENT_SAMPLES" in res_small.status_note

        # 2. Invalid HLN horizon ratio (n=12, horizon_bars=12 -> n+1-2h+h(h-1)/n = 12+1-24+11 = 0)
        res_hln = compute_diebold_mariano_test(
            hypothesis_id="h_hln",
            model_id="c1",
            benchmark_model_id="b1",
            target_id="t1",
            horizon_bars=12,
            loss_function=LossDifferentialFunction.SQUARED_ERROR,
            candidate_losses=[0.1 + 0.01 * i for i in range(12)],
            benchmark_losses=[0.2 + 0.01 * i for i in range(12)],
        )
        assert res_hln.is_valid_test is False
        assert "INVALID_HLN_HORIZON_RATIO" in res_hln.status_note

        # 3. Identical zero variance differential -> explicit degenerate invalid flag
        res_deg = compute_diebold_mariano_test(
            hypothesis_id="h_deg",
            model_id="c1",
            benchmark_model_id="b1",
            target_id="t1",
            horizon_bars=1,
            loss_function=LossDifferentialFunction.SQUARED_ERROR,
            candidate_losses=[0.25] * 25,
            benchmark_losses=[0.25] * 25,
        )
        assert res_deg.is_valid_test is False
        assert "DEGENERATE_ZERO_VARIANCE" in res_deg.status_note

        # 4. Known non-degenerate improvement series favoring candidate (L_bench > L_cand)
        bench = [1.0 + 0.05 * ((i % 3) - 1) for i in range(40)]
        cand = [0.2 + 0.05 * (((i + 1) % 3) - 1) for i in range(40)]
        res_ok = compute_diebold_mariano_test(
            hypothesis_id="h_ok",
            model_id="c1",
            benchmark_model_id="b1",
            target_id="t1",
            horizon_bars=5,
            loss_function=LossDifferentialFunction.SQUARED_ERROR,
            candidate_losses=cand,
            benchmark_losses=bench,
            bootstrap_resamples=60,
            seed=42,
        )
        assert res_ok.is_valid_test is True
        assert res_ok.hac_lag_truncation >= 4  # covers >= h-1 overlap lags
        assert res_ok.mean_loss_differential > 0.7
        assert (res_ok.one_sided_improvement_p_value or 1.0) < 0.001
        assert res_ok.block_bootstrap_ci_lower is not None
        assert res_ok.block_bootstrap_ci_lower > 0.0

    def test_benjamini_yekutieli_fdr_control_across_multiple_hypotheses(self) -> None:
        bench = [0.5 + 0.02 * (i % 4) for i in range(40)]
        cand_good = [0.1 + 0.01 * ((i + 1) % 3) for i in range(40)]
        cand_tie = [0.5 + 0.02 * ((i + 1) % 4) for i in range(40)]

        dm1 = compute_diebold_mariano_test(
            hypothesis_id="h_good",
            model_id="good",
            benchmark_model_id="bench",
            target_id="t",
            horizon_bars=1,
            loss_function=LossDifferentialFunction.SQUARED_ERROR,
            candidate_losses=cand_good,
            benchmark_losses=bench,
            bootstrap_resamples=40,
        )
        dm2 = compute_diebold_mariano_test(
            hypothesis_id="h_tie",
            model_id="tie",
            benchmark_model_id="bench",
            target_id="t",
            horizon_bars=1,
            loss_function=LossDifferentialFunction.SQUARED_ERROR,
            candidate_losses=cand_tie,
            benchmark_losses=bench,
            bootstrap_resamples=40,
        )
        adj, rep = apply_multiple_comparison_control(
            [dm1, dm2],
            fdr_alpha=0.05,
            dependence_mode=MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE,
        )
        assert rep is not None
        assert rep.total_comparisons == 2
        assert rep.rejected_by_hypothesis_id["h_good"] is True
        assert rep.rejected_by_hypothesis_id["h_tie"] is False
        assert adj[0].adjusted_q_value is not None
        assert adj[0].adjusted_q_value >= (dm1.one_sided_improvement_p_value or 0.0)

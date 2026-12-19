# OptionsLab — Phase 9.3 Completion Report: Multi-Asset Risk-Factor & Covariance Engine

## 1. Summary

Phase 9.3 implements the multi-asset risk-factor alignment, pure-`Decimal` sample/EWMA covariance & correlation estimator, Complete-Pivoted Cholesky PSD factorization, Symmetric Jacobi eigendecomposition, and market-data historical/FX alignment adapters strictly within the Phase 9.1 architecture (`docs/reports/phase91_portfolio_architecture_report.md`) and Phase 9.2 portfolio domain layer (`docs/reports/phase92_portfolio_domain_report.md`).

All downstream Phase 9.4–9.7 capabilities (portfolio valuation, portfolio parametric/historical/MC VaR/ES, component risk attribution, stress testing, persistence, UI, and trading) remain deferred.

## 2. Implemented Deliverables

| Artifact | Purpose |
| :--- | :--- |
| `core/enums.py` | Added `AlignmentPolicy` (`EXACT_UTC_TIMESTAMP_INTERSECTION`, `TRADING_DATE_CUTOFF`) and `CovarianceEstimatorKind` (`SAMPLE_UNBIASED`, `SAMPLE_MLE`, `EWMA`). |
| `core/models/covariance.py` | Immutable Pydantic v2 pure-`Decimal` contracts & caps (`MAX_RISK_FACTORS = 100`, `MAX_SPECTRAL_DIAG_FACTORS = 60`, `MAX_ALIGNED_OBSERVATIONS = 25_000`, `MAX_JACOBI_SWEEPS = 100`, `MAX_COVARIANCE_SIGNIFICAND_DIGITS = 1_000`, `DEFAULT_EWMA_LAMBDA = 0.94`, `DEFAULT_MIN_COVARIANCE_OBSERVATIONS = 60`), including `RiskFactorKey`, `RiskFactorObservation`, `RiskFactorObservationSeries`, `AlignmentDiagnostics`, `AlignedFactorReturns`, `CovarianceConfig`, `CovarianceDiagnostics`, `CovarianceMatrixSpec`, `CholeskyFactorResult`, and `JacobiEigenResult`. |
| `core/covariance.py` | Canonical risk-factor ordering (`canonical_sort_risk_factors`), zero-lookahead multi-asset alignment (`align_risk_factor_observations`), return/difference transformations (`compute_factor_changes`), finite-sample/EWMA covariance & correlation estimation (`estimate_covariance_matrix`), Complete-Pivoted Cholesky (`compute_pivoted_cholesky`), Symmetric Jacobi eigendecomposition (`compute_jacobi_eigendecomposition`), and deep PSD matrix validation (`validate_covariance_matrix`). |
| `market_data/alignment.py` | Provider-agnostic conversion adapters (`ohlcv_series_to_risk_factor_series`, `fx_quotes_to_risk_factor_series`, `align_market_data_risk_factors`) preserving `OHLCVBar.quality_status`, enforcing `use_adjusted_close` without fallback, and enforcing exact FX quote pair direction without silent inversion. |
| `core/models/__init__.py`, `core/__init__.py`, `market_data/__init__.py` | Updated public package exports cleanly without circular imports or private helper leakage. |
| `tests/unit/test_covariance_engine.py` | Analytical, edge-case, indefinite-trap, context-isolation, and AST architecture boundary tests covering Phase 9.3 contracts and algorithms. |
| `docs/ARCHITECTURE.md`, `docs/DOMAIN_MODEL.md`, `docs/FINANCIAL_ASSUMPTIONS.md` | Updated architecture, domain contracts, and mathematical conventions documentation. |

## 3. Audits & Remediations

1. **Independent Audit #1:**
   - Caught caller `Decimal` context `Inexact` leak in `CovarianceMatrixSpec._validate_matrix_structure` when comparing symmetry tolerances and covariance-correlation coherence outside `_invariant_validation_context(...)`; fixed by moving all arithmetic inside isolated validation contexts.
   - Standardized `_isolated_ctx` arithmetic trap translation (`DecimalException -> RiskCalculationError`) across `compute_factor_changes`, `compute_pivoted_cholesky`, `compute_jacobi_eigendecomposition`, `estimate_covariance_matrix`, and `validate_covariance_matrix`.
   - Added explicit non-string sequence and mapping input validation in `market_data/alignment.py`.
2. **Independent Audit #2:**
   - Verified zero `float`, zero `Decimal.ln()`, zero forbidden imports across `core/models/covariance.py`, `core/covariance.py`, and `market_data/alignment.py`.
   - Verified Complete-Pivoted Cholesky unpivoted Schur residual checking rejects indefinite zero-diagonal submatrices (`[[0, 1], [1, 0]]` and $3\times 3$ Schur traps) cleanly with zero diagonal jitter.
   - Verified `TRADING_DATE_CUTOFF` lookahead and cross-timezone causal overlap prevention (`Pacific/Kiritimati` vs `Asia/Kolkata`).

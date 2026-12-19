# OptionsLab Phase 9.5 — Portfolio VaR, Expected Shortfall & Risk Attribution Completion Report

**Project:** OptionsLab (`C:\Users\Hp\OptionsLab`)  
**Branch:** `master` (tracking `origin/main`)  
**Baseline Commit:** `485deff954e0241bbf14e55e95962cf96ebc5975`  
**Python Environment:** Python `3.12.10` (`.venv`), Pydantic v2, strict `Decimal` (`float`-free in `core/`)

---

## 1. Executive Summary

Phase 9.5 completes the multi-asset, multi-currency **Portfolio VaR, Expected Shortfall, and Risk Attribution** engine built cleanly on top of Phases 1–9.4:

1. **Historical Simulation Portfolio VaR & ES (`calculate_portfolio_historical_var_es`)** over synchronized `AlignedFactorReturns` with exact `bar_horizon_steps` compounding, `NON_OVERLAPPING` vs flagged `ROLLING_OVERLAPPING` return sampling, local-before-FX revaluation via Phase 4 BSM or Phase 2 expiry settlement (`h_cal == T_i`), zero-lookahead validation against `market_snapshot.valuation_timestamp`, `EMPIRICAL_LOWER` & `LINEAR_TYPE_7` quantiles, and `INSUFFICIENT_TAIL_OBSERVATIONS` gating (`(1 - alpha) N < 5`).
2. **Parametric Portfolio Delta-Normal VaR & ES (`calculate_portfolio_parametric_delta_normal_var_es`)** constructing canonical base-currency factor sensitivity vectors $g \in \mathbb{R}^K$ (`SPOT_LOG_RETURN`, `FX_LOG_RETURN`, optional cash FX exposure, plus `IMPLIED_VOL_CHANGE` & `INTEREST_RATE_CHANGE` when present in `CovarianceMatrixSpec`), verifying global PSD consistency via Phase 9.3 `compute_pivoted_cholesky`, enforcing interior horizon bounds ($h < \min_i T_i$), handling rank-deficient PSD and zero-variance books, and emitting `NON_LINEAR_GAMMA_OMITTED` and multi-currency `FX_CROSS_TERM_OMITTED`.
3. **Multi-Factor Correlated Portfolio Monte Carlo (`calculate_portfolio_monte_carlo_var_es`)** generalizing Phase 8.5 dyadic PRNG (`rng.getrandbits(64)`), antithetic pairs, pure-`Decimal` `_inv_norm_cdf_mc` / `_exp_working`, and chronological multi-expiry settlement stepping ($0 < t_1 < \dots < t_M = h_{\text{cal}}$) across correlated spot and FX GBM dynamics driven by Phase 9.3 Complete-Pivoted Cholesky factor $B$ ($B B^T = \Sigma$), subject to strict pre-execution path, compute-op, and BSM-revaluation resource limits.
4. **Exact Risk Attribution & Diversification Analytics (`attribute_portfolio_scenario_losses`, `PortfolioRiskSummary`)**:
   - **Component ES & VaR (Historical & MC):** Permutation-invariant tie-group-averaged discrete Euler weights for both `EMPIRICAL_LOWER` and linear-knot `LINEAR_TYPE_7`, yielding zero forced scaling and exact $\sum_i \text{CES}_i = \text{ES}_\alpha$ on exhaustive partitions.
   - **Component ES & VaR (Parametric Delta-Normal):** Exact analytical Euler identities $\text{CVaR}_i = \mu_{L,i} + z_\alpha \frac{\text{Cov}(L_i, L_p)}{\sigma_p}$ and $\text{CES}_i = \mu_{L,i} + \frac{\phi(z_\alpha)}{1-\alpha} \frac{\text{Cov}(L_i, L_p)}{\sigma_p}$.
   - **Marginal, Incremental & Standalone Attribution:** Per-contract `marginal_es` for `POSITION` ($q_i > 0$), $1\times$ sleeve scaling for `STRATEGY`/`ASSET`/`CURRENCY`, exact sensitivity derivative $\partial \text{Risk} / \partial g_k$ for `RISK_FACTOR`, exact leave-one-out `Incremental VaR / ES = Risk(P) - Risk(P \ {i})` on identical scenario/covariance geometry, authentic negative hedge contributions, standalone vs diversified comparison, and bounded `[0, 1]` absolute-ES HHI concentration.

---

## 2. Deliverables

### New Files
- `core/models/portfolio_risk.py` — Immutable Phase 9.5 configs (`PortfolioAttributionConfig`, `PortfolioFactorDriftOverride`, `PortfolioHistoricalVarConfig`, `PortfolioParametricVarConfig`, `PortfolioMonteCarloConfig`), diagnostics (`PortfolioFactorSensitivity`, `PartitionAllocationResidual`, `PortfolioRiskRunResult`), and resource limits (`MAX_PORTFOLIO_MC_PATHS = 10_000`, `MAX_PORTFOLIO_MC_OP_BUDGET = 2_000_000`, `MAX_PORTFOLIO_MC_REVAL_OPS = 200_000`, `MAX_PORTFOLIO_MC_TIME_STEPS = 1_000`, `MAX_PORTFOLIO_HISTORICAL_REVAL_OPS = 500_000`, `MAX_PORTFOLIO_ATTRIBUTION_COMPONENTS = 500`).
- `core/_portfolio_attribution.py` — Isolated pure-`Decimal` tie-averaged empirical and analytical Euler attribution engine plus standalone `attribute_portfolio_scenario_losses`.
- `core/_portfolio_var_engines.py` — Multi-asset Historical Simulation, Parametric Delta-Normal, and correlated Multi-Factor Monte Carlo portfolio engines.
- `tests/unit/test_portfolio_risk.py` — 21 comprehensive unit, parity, multi-currency, hedge-offset, permutation-invariance, resource-cap, AST-purity, and Decimal-context-isolation tests.
- `docs/reports/phase95_portfolio_risk_attribution_report.md` — This completion & audit report.

### Modified Files
- `core/portfolio_risk.py` — Exposes and validates `calculate_portfolio_historical_var_es`, `calculate_portfolio_parametric_delta_normal_var_es`, `calculate_portfolio_monte_carlo_var_es`, and `attribute_portfolio_scenario_losses` inside isolated high-precision `Decimal` contexts.
- `core/models/__init__.py` & `core/__init__.py` — Public package re-exports (`set(core.models.__all__) <= set(core.__all__)` verified).
- `docs/ARCHITECTURE.md`, `docs/DOMAIN_MODEL.md`, `docs/FINANCIAL_ASSUMPTIONS.md` — Documented Phase 9.5 architecture, models, and mathematical/attribution conventions.

---

## 3. Dual Independent Audits & Remediations

### Audit #1 — Mathematical, Financial & Invariant Audit
1. **M-01 (Medium) — Parametric Leave-One-Out Theta Carry Under Partial Granularity:**  
   `_compute_parametric_attribution_outputs` originally inferred `total_theta_base` from the first exhaustive partition in `component_specs`. When a caller requested only a partial subset (e.g., `granularities=(STRATEGY,)` on a mixed Strategy+Position book or `ASSET` on a portfolio with foreign cash), `total_theta_base` could be understated or zero, corrupting `theta_loo = total_theta_base - theta_b` in Incremental VaR/ES.  
   **Fix:** Passed exact portfolio `total_theta_base` explicitly from `run_portfolio_parametric_delta_normal_var_es`.
2. **M-02 (Medium) — Zero-Weight `RISK_FACTOR` Marginal Sensitivity Derivative:**  
   `PortfolioComponentKind.RISK_FACTOR` entries previously looked up `factor_index` via the first non-zero sensitivity entry in `g_vec`, returning `marginal = 0` on factors with `g_k == 0` even when correlated with active portfolio factors.  
   **Fix:** Carried explicit `factor_index: int | None` in `component_specs` so `marginal_var` and `marginal_es` compute exact analytical $\partial \text{Risk} / \partial g_k$ consistently with `PortfolioFactorSensitivity`.
3. **L-01 (Low) — Partial Holding-Partition Exhaustiveness Flag:**  
   Requesting only `STRATEGY` (without `POSITION`) on a portfolio containing both active strategies and active standalone positions previously tagged `STRATEGY` as an exhaustive partition.  
   **Fix:** Computed `holding_group_exhaustive` strictly as requiring absence of foreign cash FX *and* inclusion of every active holding kind (`STRATEGY` / `POSITION`).

### Audit #2 — Numerical Boundary, Context Isolation & Coverage Audit
1. **M-01 (Medium) — Caller `Inexact` Trap Leakage Through Pydantic Model Validators:**  
   Testing with contaminated caller `decimal.localcontext()` (`prec=5/6`, `ROUND_DOWN`, `FloatOperation=True`, `Inexact=True`) exposed an unisolated subtraction inside `PortfolioRiskContribution` invariant checks (`standalone_var - tol`).  
   **Fix:** Wrapped all Phase 9.5 entry points (`calculate_portfolio_historical_var_es`, `calculate_portfolio_parametric_delta_normal_var_es`, `calculate_portfolio_monte_carlo_var_es`, and `attribute_portfolio_scenario_losses`) in isolated `prec >= 80` contexts (`Inexact=False`, `ROUND_HALF_EVEN`).
2. **Targeted Audit Test Expansion:** Added 5 deep audit test cases covering foreign-cash-only FX portfolios across all 3 engines, rolling overlapping multi-bar historical returns with IV/rate factors, M-01 partial-granularity LOO invariance + M-02 zero-weight factor marginals + quantity marginal scaling, rank-0/rank-1 singular PSD Monte Carlo portfolios, and caller Decimal context contamination across Historical, MC, and standalone attribution.

---

## 4. Final Verification Evidence

Executed post-final-edit in `.venv` (Python `3.12.10`):
- **Ruff Lint (`ruff check .`):** `All checks passed!`
- **Ruff Format (`ruff format --check .`):** `134 files already formatted`
- **MyPy Strict (`mypy --strict .`):** `Success: no issues found in 116 source files`
- **Full Pytest Suite (`pytest -q --cov=core --cov=market_data --cov-branch --cov-report=term-missing`):** `839 passed in 298.22s (0:04:58)`, `88%` combined branch coverage (`core/_portfolio_attribution.py` 85%, `core/_portfolio_var_engines.py` 89%).
- **Focused Phase 9.5 Suite (`tests/unit/test_portfolio_risk.py`):** `21 passed in 9.89s`.
- **Git Whitespace Check (`git diff --check`):** Passed cleanly.
- **Architectural & Mathematical Scope Limits Verified:** `core/` remains 100% pure `Decimal`/stdlib/Pydantic v2 (`float`-free), completed Phases 1–9.4 computation semantics remain unchanged, and Phase 9.6 stress-testing/market-data orchestration was not started.

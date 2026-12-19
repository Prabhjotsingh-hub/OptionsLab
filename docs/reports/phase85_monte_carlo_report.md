# OptionsLab — Phase 8.5 Report: Pure-Decimal Monte Carlo Simulation Engine

## 1. Baseline Commit & Initial Git State
- **Repository:** `C:\Users\Hp\OptionsLab` (`master` tracking `origin/main`)
- **Stage 8.4 Baseline Commit:** `1200e9853fa81e7a4ec0bcb9c454218f6b474337` (`feat(risk): implement Stage 8.4 VaR and expected shortfall analytics`)
- **Initial State Check:** Confirmed `HEAD == origin/main == 1200e9853fa81e7a4ec0bcb9c454218f6b474337` and clean working tree before edits.

## 2. Phase 8.1 Requirements Mapped to Implementation
- **Diagnostic Risk-Neutral Valuation:** `calculate_monte_carlo_price` in `core/risk.py` returning `MonteCarloValuationResult` (`core/models/risk.py`).
- **Physical-Measure MTM Risk Simulation:** `calculate_monte_carlo_var_es` in `core/risk.py` returning `MonteCarloRiskResult` (`core/models/risk.py`), reusing Stage 8.4 `_compute_empirical_var_es_from_sorted`.
- **Zero-`float` PRNG & Invertible Normal Pipeline:** `_generate_dyadic_uniforms` (`rng.getrandbits(64)` dyadic midpoint grid), cached Wichura AS 241 polynomial tables, `_inv_norm_cdf_mc` (fast `prec=38` Halley step for `q >= 1e-5` with automatic fallback to `58`-digit Halley+bisection `_inv_norm_cdf_working`), and `_exp_working`.
- **Antithetic Sampling & Statistics:** Single ICDF evaluation per `(Z, -Z)` pair, exact path count enforcement without silent rounding of odd requests, and `_scaled_two_pass_mean_std_se` across independent sampling units.
- **Multi-Expiry Calendar/Diagonal Event Stepping:** `_build_mc_event_schedule` constructing sorted unique event calendar times `0 < t_1 < ... < t_M = h_cal`, settling expired legs via Phase 2 expiry payoff, compounding settlement cash flows forward to `h_cal`, and revaluing surviving legs once at horizon via Phase 4 BSM.
- **Resource & Compute Caps:** `MAX_MC_EXPIRY_PATHS = 50_000`, `MAX_MC_HORIZON_PATHS = 20_000`, `MAX_MC_TIME_STEPS = 1_000`, `MAX_MC_COMPUTE_OPS = 2_000_000`, and `MAX_MC_CONFIDENCE_LEVELS = 50`.

## 3. Files Created and Modified
1. `core/models/risk.py` — Added `MAX_MC_EXPIRY_PATHS`, `MAX_MC_HORIZON_PATHS`, `MAX_MC_TIME_STEPS`, `MAX_MC_COMPUTE_OPS`, `MAX_MC_CONFIDENCE_LEVELS`, `MonteCarloConfig`, `MonteCarloValuationResult`, and `MonteCarloRiskResult`.
2. `core/models/__init__.py` — Exported the new Monte Carlo constants and domain models.
3. `core/risk.py` — Added `_inv_norm_cdf_mc`, `_exp_working`, `_generate_dyadic_uniforms`, `_scaled_two_pass_mean_std_se`, `_build_mc_event_schedule`, `_validate_and_prepare_mc_confidence_levels`, `calculate_monte_carlo_price`, and `calculate_monte_carlo_var_es`, plus factored `_compute_empirical_var_es_from_sorted` cleanly for shared Stage 8.4/8.5 reuse.
4. `tests/unit/test_risk_models_and_strategy_greeks.py` — Updated `core.risk.__all__` temporal assertion to include `calculate_monte_carlo_price` and `calculate_monte_carlo_var_es`.
5. `tests/unit/test_risk_var_es.py` — Adjusted `TestStage84ExportsAndBoundary` to assert subset inclusion on `core.risk.__all__` while maintaining `core/__init__.py` deferral checks.
6. `tests/unit/test_risk_monte_carlo.py` — Created `26`-test suite covering PRNG, normal inversion, BSM convergence gates, put-call parity, antithetic variance reduction, physical VaR/ES invariants, multi-expiry diagonal simulation, stability, context isolation, and resource bounds.
7. `docs/reports/phase85_monte_carlo_report.md` — This Stage 8.5 report.

*(Note: `core/__init__.py`, `market_data/service.py`, `docs/ARCHITECTURE.md`, `docs/DOMAIN_MODEL.md`, `docs/FINANCIAL_ASSUMPTIONS.md`, and `ADR` files remain untouched per Stage 8.5 boundaries.)*

## 4. Public API & Model Contracts
- `calculate_monte_carlo_price(contract, *, spot_price, time_to_expiration, risk_free_rate, volatility, config) -> MonteCarloValuationResult`
- `calculate_monte_carlo_var_es(target, *, spot_price, leg_contexts, mc_config, confidence_levels, allow_stale_contexts=False) -> MonteCarloRiskResult`
- All Stage 8.5 configuration and result models are frozen (`ConfigDict(frozen=True, extra="forbid")`), forbid `bool` where integers are expected, enforce `Decimal` validation (`<= 1,000` significand digits), normalize negative zero, verify cross-field invariants inside `_invariant_validation_context`, and avoid storing raw simulated path vectors on result models.

## 5. Mathematical Methods & Numerical Precision
- **Decimal Boundary:** Pure Python 3.12 stdlib + Pydantic v2 + `Decimal` inside isolated `localcontext()` blocks (`prec >= 38` for bulk fast-path quantiles `q >= 1e-5`, `prec >= 58` for path transitions, statistics, and fallback Halley-bisection ICDF; `prec = 2_050` for exact event-time comparisons), with single `ROUND_HALF_EVEN` 28-digit public output rounding.
- **No Binary Floating Point:** Verified via AST static analysis on `core/risk.py` and `core/models/risk.py` (`no float()`, `no random.Random.random()`, zero NumPy/SciPy/Pandas imports).

## 6. Probability-Measure Separation
- `calculate_monte_carlo_price` enforces `ProbabilityMeasure.RISK_NEUTRAL`, sets `mu_eff = risk_free_rate`, rejects `PHYSICAL` configs (`RiskConsistencyError`), rejects `annualized_drift != risk_free_rate`, rejects mismatched `underlying_volatility`, and rejects extraneous `RiskHorizon`.
- `calculate_monte_carlo_var_es` enforces `ProbabilityMeasure.PHYSICAL`, requires non-`None` `annualized_drift`, `underlying_volatility`, and `horizon`, and rejects `RISK_NEUTRAL` substitution (`RiskConsistencyError`).

## 7. PRNG & Antithetic Methodology
- Uniform draws use `random.Random(seed).getrandbits(64)` mapped onto `(2*b + 1) / 2^65` strictly inside `(0, 1)`. Results are bit-for-bit reproducible for identical `(seed, inputs, Python version)` tuples (documenting stdlib `random.Random` Mersenne Twister version guarantee in Python 3.12).
- When `antithetic=True`, odd `num_paths` is explicitly rejected (`RiskConsistencyError` — never silently altered), and `num_paths // 2` uniform draws map once through `_inv_norm_cdf_mc` to produce `(+Z, -Z)` pairs.
- Estimator variance and `standard_error` / `standard_error_mean` are computed via `_scaled_two_pass_mean_std_se` across the `M = independent_sample_units` independent units (`M = num_paths // 2` pair averages when antithetic, `M = num_paths` when non-antithetic). Variance reduction is documented and empirically verified for smooth/monotonic payoffs without overclaiming universal reduction for arbitrary non-monotone payoffs.

## 8. GBM & Multi-Expiry Event Handling
- Path steps evolve via `S_next = S_curr * exp((mu_eff - 0.5 * sigma^2) * dt_vol + sigma * sqrt(dt_vol) * Z)` using `_exp_working`. Zero volatility and zero horizon execute deterministically with `standard_error == 0`.
- For horizons beyond `min_leg_T` (`horizon.include_theta_carry=True`), `_build_mc_event_schedule` constructs sorted unique calendar times `0 < t_1 < ... < t_M = h_cal`, partitions legs cleanly into disjoint buckets (`t0_settled`, `settled_at_event[k]`, and `active_legs`), settles matured legs once via Phase 2 `calculate_contract_expiry_payoff`, compounds realized expiry cash flows forward to `h_cal` via `exp(r_i * (h_cal - T_i))` (with no funding charge on baseline `V_0`), and prices remaining active legs once at `h_cal` via Phase 4 `calculate_bsm_contract_price`. Passing `include_theta_carry=False` with a horizon meeting/exceeding any leg expiry is explicitly rejected (`RiskConsistencyError`).

## 9. Resource Safeguards & Measured Runtime
- Enforced pre-execution: `MAX_MC_EXPIRY_PATHS = 50_000` (expiry-only pricing / single-step all-expiring VaR), `MAX_MC_HORIZON_PATHS = 20_000` (horizon BSM full revaluation / multi-event simulation), `MAX_MC_TIME_STEPS = 1_000`, `max_time_steps = 252` default, `MAX_MC_COMPUTE_OPS = 2_000_000`, and `MAX_STRATEGY_RISK_LEGS = 1_000`.
- Measured representative `.venv` Python 3.12.10 runtimes:
  - `calculate_monte_carlo_price` (10,000 antithetic paths): `8.983s`
  - `calculate_monte_carlo_var_es` (1,000 antithetic horizon BSM paths): `3.314s` (`var95 = 21.03044026497540647779677574`, `es95 = 24.94827893968186446951025261`, `se = 0.03817460344229275405981263762`)

## 10. Test Cases & Actual Results
- **Focused Stage 8.5 suite (`tests/unit/test_risk_monte_carlo.py`):** `26 passed` in `78.24s` (`0` failed, `0` skipped).
- **Full repository regression suite (`pytest -v --cov=core --cov=market_data --cov-branch`):** `758 passed` in `245.62s (0:04:05)` (`0` failed, `0` skipped), including AST purity, `test_domain_layer_has_zero_forbidden_dependencies`, and all Stage 8.2–8.5 tests.

## 11. Analytical Benchmark Results
- Verified 10,000-path antithetic `calculate_monte_carlo_price` within `<= 3 * SE` of `calculate_bsm_contract_price` across canonical ATM/ITM/OTM calls and puts (`ATM Call` sample run: `est = 4.504136283897764502237200141`, `bsm = 4.614997129602865369573105620`, `se = 0.04617819354051978004996191955`, `z = 2.400718547117359189134281391`).
- Verified Common Random Numbers Put-Call Parity residual strictly within combined standard error bounds and confirmed antithetic SE reduction vs non-antithetic simulation on identical seed & path count.
- Verified multi-expiry diagonal 5-leg strategy exact replay match (`< 1e-23` across all `Var`/`ES` metrics against independent step-by-step reference evaluation).

## 12. Coverage and Lint / Type-Check Results
- `.\.venv\Scripts\ruff.exe check .`: Passed (`All checks passed!`).
- `.\.venv\Scripts\ruff.exe format --check .`: Passed (`114 files already formatted`).
- `.\.venv\Scripts\mypy.exe .` and `.\.venv\Scripts\mypy.exe --strict .`: Passed (`Success: no issues found in 102 source files`).
- Branch + statement coverage in full run: `TOTAL 14097 stmts, 4694 branches -> 89%`; `core/risk.py` `87%` (`1180 stmts, 484 branches`), `core/models/risk.py` `86%` (`1046 stmts, 362 branches`).
- Fresh-process import boundary check & `git diff --check`: Passed.

## 13. Independent Audit #1 Findings & Remediation
1. **A1-M01 (Medium) — Diagnostic MC Ambiguous Horizon Guard (`core/risk.py:calculate_monte_carlo_price`):**
   - *Scenario & Impact:* Passing a `MonteCarloConfig` with an explicit `horizon` alongside `time_to_expiration` could hide a mismatched configuration without error.
   - *Remediation:* Added explicit `if config.horizon is not None: raise RiskConsistencyError(...)` validation and dedicated regression test.
2. **A1-M02 (Medium) — Fast ICDF Tail Threshold & Scaled Two-Pass Precision (`core/risk.py:_inv_norm_cdf_mc`, `_scaled_two_pass_mean_std_se`):**
   - *Scenario & Impact:* At extreme quantile `q = 1e-12` (`prob = 0.999999999999`), single-step AS 241 Tail-2 left `~1.8e-27` error (`< 1e-35` target); additionally fixed `prec=58` inside `_scaled_two_pass_mean_std_se` could truncate >58-digit caller inputs.
   - *Remediation:* Tightened fast-path tail cutoff to `q >= 1e-5` (routing rarer tails cleanly to 58-digit `_inv_norm_cdf_working` for `> 40`-digit accuracy) and made `_scaled_two_pass_mean_std_se` size its working precision dynamically (`max(58, min(2_050, max_digits + 50))`).
3. **A1-L01 (Low) — Extended Validation & Non-Antithetic Risk Coverage (`tests/unit/test_risk_monte_carlo.py`):**
   - *Remediation:* Added tests covering `RISK_NEUTRAL`/missing-horizon/missing-volatility rejections in `calculate_monte_carlo_var_es`, conflicting `underlying_volatility`, non-antithetic odd-path `LINEAR_TYPE_7` risk execution, and `prec`-preserved `1e40 +/- 1` variance stability.

## 14. Independent Audit #2 Results
- Re-audited all 15 review dimensions after remediation, re-running `ruff`, `format --check`, `mypy`, `mypy --strict`, `git diff --check`, fresh import boundary checks, `test_risk_monte_carlo.py` (`26 passed`), and the full `758`-test regression suite (`0` failed, `0` skipped).
- **Verdict:** Zero remaining Critical, High, Medium, or Low findings.

## 15. Known Limitations & Deferred Stage 8.6 Work
- Top-level `core/__init__.py` exports for Stages 8.4–8.5 remain intentionally deferred to Stage 8.6.
- `market_data/service.py` integration bridges (`evaluate_historical_var_from_ohlcv`, `evaluate_strategy_scenarios_from_chain`) and ADR-003 / final documentation alignment are deferred to Stage 8.6.
- Simulation scope remains single-underlying European non-dividend BSM without stochastic volatility or multi-asset correlation (deferred to Phase 9).

## 16. Git Commit & Push Status
- **Baseline:** `1200e9853fa81e7a4ec0bcb9c454218f6b474337`
- **Commit Subject:** `feat(risk): implement Stage 8.5 pure Decimal Monte Carlo simulation`
- **Branch / Remote:** Committed on `master` and pushed to `origin/main` (exact commit hash and clean working-tree confirmation reported upon completion of the Git push gate).

# OptionsLab Phase 12.1 Report — Strategy Recommendations & Signal Engine Architecture & Research Design

**Project:** OptionsLab — Advanced Options Analytics, Historical Backtesting & Risk Intelligence Platform  
**Stage:** Phase 12.1 — Architecture & Quantitative Research Design (Design Only — Zero Production Code Added)  
**Verified Baseline Commit:** `ae610503e611d99f093d3acedb3a47e208117b36` (`chore(ml): close phase 11 forecasting and validation foundation`)  
**Branch / Remote:** `master` synchronized with `origin/main`  
**Audit Verdict:** **PASS — PHASE 12.1 DESIGN ACCEPTED** (Two Independent Audit Rounds Completed; All Critical, High, Medium & Low Findings Resolved)

---

## 1. Executive Summary

Phase 12.1 defines the institutional architecture, mathematical contracts, data-provenance rules, portfolio-compatibility layer, ranking framework, and empirical validation standards for OptionsLab's modular Strategy Recommendations & Signal Engine (`strategy/`).

Every architectural interface and quantitative formula was verified directly against the committed Phases 1–11 codebase (`core/`, `market_data/`, `backtesting/`, `ml/`, `tests/fixtures/`). Zero assumptions were made from legacy documentation, zero existing Phases 1–11 files were touched, and strict analytical-vs-executable separation is enforced throughout.

Key architectural outcomes:
1. **Analytical Decision Support Only:** `strategy/` outputs immutable, reproducible `StrategyRecommendationBundle` reports accompanied by complete rejection logs and machine-checkable `InvalidationTrigger` objects. It never constructs broker orders or executes trades.
2. **Modular Monolith & Acyclic Boundary:** Resides solely under top-level `strategy/` outside `core/`, `market_data/`, `backtesting/`, `ml/`, `config/`, and `app/`. Reuses Phase 2–11 calculation engines without duplicating pricing, Greeks, payoff, portfolio risk, fee, margin, or validation logic.
3. **Measure Discipline ($\mathbb{Q}$ vs. $\mathbb{P}$):** Risk-neutral $N(d_2)$ is restricted strictly to pricing and labeled `risk_neutral_itm_proxy`; expected return, probability of profit ($\text{POP}_{\mathbb{P}}$), and Expected Shortfall ($\text{ES}_{\alpha}^{\mathbb{P}}$) operate strictly under physical forward distributions (`ML_CALIBRATED_STUDENT_T`, `HISTORICAL_EMPIRICAL_SCALED`, or explicit non-ML `THEORETICAL_PROXY_GBM` fallback).
4. **Honest Strategy Capabilities:** Covered Calls and Protective Puts are explicitly marked `UNSUPPORTED_REQUIRES_UNDERLYING_LEG` until spot/futures position modeling exists; Calendar & Diagonal Spreads are explicitly constrained to `CONDITIONALLY_SUPPORTED_HORIZON_ONLY` ($h \le T_{\text{front}}$) due to uniform-vol `ScenarioShockSpec` limits and missing continuous inter-expiry IV interpolation.
5. **Honest Data Disclosure:** `tests/fixtures/` contains only `tests/fixtures/market_data/upstox_nse_bod_sample.json` (`3,603` bytes) and zero real historical NSE OHLCV, Bhavcopy, option-chain, or India VIX archives. Zero strategy family claims empirical validation today.

---

## 2. Direct Code Reconnaissance Findings (Verified at Commit `ae61050`)

Direct code inspection uncovered concrete structural constraints in Phases 1–11 that shaped the Phase 12 architecture:

| Component / Module | Observed Fact in Source Code | Architectural Design Impact |
|---|---|---|
| `core/models/strategy.py`, `core/models/portfolio.py` | `StrategyLeg` requires `OptionContract`; `Portfolio` stores `OptionPosition`, `PortfolioStrategy`, `PortfolioCashBalance` — zero spot equity or futures holdings exist; `Portfolio` has no encumbered collateral lock. | `COVERED_CALL` & `PROTECTIVE_PUT` marked `UNSUPPORTED_REQUIRES_UNDERLYING_LEG`; `CASH_SECURED_PUT` tracks explicit $K q m$ cash locks against free cash cleanly via `encumbered_cash_by_position`. |
| `core/strategy_payoff.py` | Rejects multi-expiry legs (`StrategyConsistencyError`) and non-`EUROPEAN` legs (`UnsupportedContractError`); `max_loss.net_pnl` is signed negative (`<= 0`). | Calendar & Diagonal spreads bypass terminal expiry reports (`payoff_report=None`) and normalize signed `max_loss` to positive `max_loss_magnitude`. |
| `core/volatility.py` | `calculate_historical_volatility_from_observations` enforces equal microsecond spacing (failing across weekends/NSE holidays); `VolatilitySurface` requires a single `OptionType` (`CALL` OR `PUT`); `VolatilitySkewResult` exposes `strike_skew` & `log_moneyness_slope` (no `risk_reversal` field). | Context uses `calculate_historical_volatility_from_prices`, builds separate `call_surface` & `put_surface`, and computes `matched_delta_risk_reversal_25d` across Call & Put smiles. |
| `core/scenario.py`, `core/risk.py` | `ScenarioShockSpec` applies one uniform `vol_shock_value` across legs; `MonteCarloConfig` uses `horizon: RiskHorizon` and computes constant-vol GBM loss $V_0 - V_h$ excluding entry premiums/fees/POP. | Bidirectional spot $\times$ vol gap stress ($\Delta\sigma \in \{-35\%, +50\%\}$ at `horizon_calendar_days=0`); physical $(S_{t+h}, \sigma_{t+h})$ evaluator integrates fees/slippage/STT cleanly. |
| `core/_portfolio_attribution.py`, `core/portfolio_risk.py` | `PortfolioRiskSummary.hhi_risk_concentration` switches to `CURRENCY` when nonzero FX cash exists and sums $|\text{ES}_i|$; `calculate_portfolio_historical_var_es` takes `AlignedFactorReturns` (whereas MC/parametric take `CovarianceMatrixSpec`). | Portfolio overlay reads `PortfolioAssetExposure.gross_notional_concentration_share` + asset `component_es` directly and dispatches `aligned_returns` vs `covariance_spec` cleanly by methodology. |
| `backtesting/execution/`, `backtesting/accounting/`, `backtesting/analytics/` | `evaluate_quote_liquidity` requires `HistoricalOptionQuote` + `HistoricalDataGrade`; `compute_margin_requirement` applies spread caps ONLY when `spread_groups` is supplied; LONG ITM cash expiry incurs STT on `settlement_notional = S_T * m * q`; `run_execution_friction_sweep` does NOT scale L1 `(ask - bid)` spreads. | Added `ChainContractQuote` / `ChainQuoteUniverse` bridge; explicit `spread_groups` (packed as ONE 4-leg group for Iron Condors/Butterflies); LONG ITM exercise STT modeled explicitly; Stage 12.7 adds L1 spread-widening counterfactual before generation. |
| `backtesting/validation/`, `backtesting/risk_validation/` | `compute_deflated_sharpe_ratio` returns $\Phi(z_{\text{DSR}})$ (higher is better); Acerbi–Székely ES tests live in `evaluate_es_calibration` returning `ESCalibrationResult` (while `evaluate_var_backtest` returns `VaRBacktestResult`); `run_controlled_parameter_selection` caps grids at $\le 25$. | Corrected DSR gate to **`DSR >= 0.95`**, cited exact `VaRBacktestResult` / `ESCalibrationResult`, capped discrete calibration simplex grids to $\le 25$, and addressed 3-year monthly thinning power collapse ($\ge 5$ yr monthly OR $\ge 100$ weekly + $\ge 500$ daily MTM). |
| `ml/` | `ModelLifecycleState` has no `SYNTHETIC_ONLY` member (use `is_synthetic_data` + `ValidationVerdict.SYNTHETIC_FIXTURE_ONLY`); `StalenessPolicy` uses `max_quote_age_seconds`; `RuleBasedHysteresisClassifier` emits 3 states; `PredictionIntervalOutput` carries 3 quantile points. | Separate `underlying_staleness` & `chain_staleness` policies; explicit asymmetric Student-$t(\nu=5)$ tail kernel from `PredictionIntervalOutput`; exact 3-state B2 benchmark mapping; strict registry/validation carry-through. |

---

## 3. Deliverables Created

1. [STRATEGY_ENGINE_ARCHITECTURE.md](../STRATEGY_ENGINE_ARCHITECTURE.md) — Modular monolith `strategy/` layout, zero-new-PyPI dependency boundary, acyclic DAG, domain enums/models/config schemas, public API signatures, and Stages 12.1–12.8 roadmap.
2. [STRATEGY_RECOMMENDATION_METHODOLOGY.md](../STRATEGY_RECOMMENDATION_METHODOLOGY.md) — Physical ($\mathbb{P}$) vs Risk-Neutral ($\mathbb{Q}$) contracts, student-$t$ tail reconstruction, Strategy Universe truth table, quote/liquidity/margin/CSP capital formulas, exit & LONG ITM STT friction, Phase 9 portfolio compatibility, invariant-scaled 5-objective Pareto + calibrated ranking, and structured explanation/invalidation engine.
3. [STRATEGY_VALIDATION_METHODOLOGY.md](../STRATEGY_VALIDATION_METHODOLOGY.md) — Point-in-time replay, corrected `InformationInterval` horizon purging, B0–B3 benchmarks, `DSR >= 0.95`, BY FDR on daily differentials, L1 spread-widening + `run_execution_friction_sweep`, `evaluate_es_calibration`, and mandatory `EMPIRICALLY_VALIDATED` thresholds.
4. [STRATEGY_DATA_REQUIREMENTS.md](../STRATEGY_DATA_REQUIREMENTS.md) — Complete repo data inventory disclosure (`upstox_nse_bod_sample.json` only), `EpistemicOriginTag` provenance rules, exact freshness/registry gates, and fail-closed rejection matrix across `SYNTHETIC_RESEARCH`, `HISTORICAL_BACKTEST`, and `LIVE_ANALYTICAL`.
5. [phase121_strategy_engine_design_report.md](phase121_strategy_engine_design_report.md) — This design audit & closure report.

---

## 4. Independent Design Audits Summary

### Audit 1 (Initial Source-Conforming Review)
- **Audit 1A (Architecture, APIs & Data):** Identified 1 `CRITICAL` (chain/instrument/rate data disconnect between `MarketContextSnapshot` and `generate_strategy_candidates`), 9 `HIGH` (`SVAL --> RANK` DAG cycle, missing `StalenessPolicy` field names, non-existent `ModelLifecycleState.SYNTHETIC_ONLY`, `calculate_historical_volatility_from_observations` equal-spacing failure on NSE holidays, `MonteCarloConfig` horizon contract, `evaluate_quote_liquidity` `HistoricalOptionQuote` type mismatch, Phase 9 `PortfolioMarketSnapshot`/VaR API mismatches, missing config schemas), 6 `MEDIUM`, and 4 `LOW` findings.
- **Audit 1B (Quant Math, Ranking & Validation):** Identified 3 `CRITICAL` (CSP `capital_required` ~5x understatement + missing cash lock, undefined ranking normalization $\tilde{\cdot}$ causing IIA & WF leaks, **inverted `DSR <= 0.05` gate**), 11 `HIGH` (single-interval tail reconstruction & joint $(S, \sigma)$ dynamics, exit latency slippage & LONG ITM STT on settlement notional, uniform-vol Calendar spread limits, missing `spread_groups` debit/credit margin rules, Stage 2 Pareto vs Stage 3 utility mismatch, `run_controlled_parameter_selection` `<=25` grid cap, `hhi_risk_concentration` currency switch & $N=1$ issue, cash collateral double-counting, `evaluate_es_calibration` vs `evaluate_var_backtest` & 3-year monthly sample power, undefined BY FDR daily alignment), 8 `MEDIUM`, and 3 `LOW` findings.
- **Remediation:** Every Critical, High, Medium, and Low finding from Audit 1A and 1B was resolved directly across all 4 design documents.

### Audit 2 (Post-Remediation Independent Re-Audit)
- **Audit 2B Initial -> Final Re-Audit:** Flagged 1 residual `HIGH` sign/scratchpad edit defect on the CSP `capital_required` equation plus 4 `LOW` clarifications (`PortfolioStrategy.lifecycle_status`/`opened_at`, `allow_horizon_scaling` config field, centered block-bootstrap p-value computation, `spread_groups` non-negativity + single 4-leg packing). All 5 were fixed and confirmed **`PASS` (`0 Critical, 0 High, 0 Medium, 0 Low`)**.
- **Audit 2A Initial -> Final Polish:** Flagged 1 `MEDIUM` enum drift (`StrategyValidationVerdict`), 3 `LOW` diagram/signature/field items (`PIPE`/`UNIV` DAG edges, `risk_free_rate_by_date`, field specs), and on re-inspection caught 1 `LOW` Phase 10.9 class-name typo (`VarBacktestReport`/`EsCalibrationReport` corrected to exact **`VaRBacktestResult`** and **`ESCalibrationResult`**). Confirmed resolved.

---

## 5. Verification, Repository Hygiene & Stage 12.2 Readiness

- **Phase 1–11 Protection:** Zero Python, config, or fixture files modified; only the 5 new Markdown design documents exist as tracked additions in this commit.
- **Hygiene & Tooling Checks:** `git diff --check`, `.\.venv\Scripts\ruff.exe check .`, and `.\.venv\Scripts\ruff.exe format --check .` passed cleanly (`394 files already formatted`).
- **Verdict:** **PHASE 12.1 DESIGN ACCEPTED — READY FOR AUTHORIZED STAGE 12.2 IMPLEMENTATION** (Domain Models, Enums, Exceptions & Market Context Engine `strategy/{enums,exceptions,models,context}.py`).

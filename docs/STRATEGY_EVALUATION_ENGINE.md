# OptionsLab Phase 12 — Quantitative Strategy Evaluation Engine (`strategy/evaluator.py`)

**Entry Points:**
- `strategy.evaluator.evaluate_strategy_candidate(candidate, context, chain_universe, *, evaluation_config, fee_registry, historical_bars=None, calendar=None) -> StrategyEvaluationMetrics`
- `strategy.evaluator.evaluate_strategy_candidates(candidates_or_result, context, chain_universe, *, evaluation_config, fee_registry, historical_bars=None, calendar=None) -> StrategyEvaluationBatchResult`

**Purpose:** Evaluate validated Stage 12.3 `StrategyCandidateSpec` strategies using strict Physical ($\mathbb{P}$) vs Risk-Neutral ($\mathbb{Q}$) probability measure separation, Phase 2–8 pure-Decimal pricing/Greeks/payoff/scenario/VaR-ES engines, Phase 10 versioned statutory fees & slippage, and deterministic SHA-256 provenance tracking.

---

## 1. Non-Negotiable Epistemic & Probability Separation Rules

1. **Physical ($\mathbb{P}$) vs Risk-Neutral ($\mathbb{Q}$) Separation:**
   - All expected net P&L, return on capital (`physical_return_on_capital`), probability of profit (`physical_probability_of_profit`), tail VaR/ES (`physical_var_95`, `physical_es_95`, `physical_var_99`, `physical_es_99`), and `1.5x` friction stress EV (`net_ev_under_15x_friction`) are strictly computed under physical $\mathbb{P}$ scenarios (`ProbabilityMeasure.PHYSICAL`).
   - `risk_neutral_itm_proxy` (`RiskNeutralBenchmarkProxy`, `ProbabilityMeasure.RISK_NEUTRAL`, `metric_tag="RISK_NEUTRAL_ITM_PROXY"`) reports BSM $N(d_2)$ (CALL) or $N(-d_2)$ (PUT) ONLY for single-leg strategies (`LONG_CALL`, `LONG_PUT`, `CASH_SECURED_PUT`) as an isolated reference proxy, NEVER entering $\mathbb{P}$-measure EV or POP calculations. Multi-leg structures emit `EvaluationMetricStatus.UNSUPPORTED` with `proxy_probability=None`.
2. **Never Substitute Zero for Unavailable Metrics:**
   - `MeasuredMetricValue` strictly forbids `0` when `status in (UNAVAILABLE, UNSUPPORTED, DEGRADED_PROXY? -> only AVAILABLE/DEGRADED_PROXY may carry non-None value; UNAVAILABLE/UNSUPPORTED/FAILED must carry value=None)`.
   - When Mode 4 (`DEGRADED_UNAVAILABLE`) activates, all physical P&L, ROC, POP, VaR, ES, uncertainty bands, disagreement impact, `theoretical_mid_ev`, `net_ev_under_15x_friction`, and exit cost expectations remain `None`.
3. **Decimal Isolation & Pure Stdlib Numerics:**
   - All public entry points wrap execution inside `localcontext(DefaultContext)` (`prec = CALCULATION_DECIMAL_PRECISION = 28`, `ROUND_HALF_EVEN`), shielding evaluation from caller thread-local traps (`Inexact`/`Rounded`).
   - Zero `numpy`, `scipy`, `pandas`, `sklearn`, network HTTP clients, or wall-clock calls (`datetime.now`, `date.today`, `time.time`) are used anywhere inside `strategy/`. Student-$t_\nu$ CDF/inverse-CDF use bounded-domain $\tan\theta$ Gauss–Legendre 8-point quadrature (`_student_t_cdf_pos`) + bracketed bisection (`_student_t_inv_cdf_float`); normal tail CDF uses `math.erfc(-x / sqrt(2))` on the left tail; volatility dispersion noise uses Halton base-2 low-discrepancy samples (`_van_der_corput`).

---

## 2. Four Physical ($\mathbb{P}$) Distribution Reconstruction Modes

1. **Mode 1 (`ML_CALIBRATED_STUDENT_T`, Primary):**
   - Requires a valid, causal, mode-eligible Phase 11 `return_forecast` (`VALID`, `PredictionIntervalOutput` `AVAILABLE`).
   - In `LIVE_ANALYTICAL`, requires `DataOrigin.OBSERVED`, matching `ModelProvenanceSummary`, `lifecycle_state == PROMOTED`, `validation_verdict == PASS`, `empirical_status == HISTORICAL_MARKET_DATA_EVALUATED`, non-synthetic origin, and `monitoring_status not in (CRITICAL, UNAVAILABLE)`.
   - When `horizon_bars != horizon_days`: rejected unless `allow_horizon_scaling=True`, in which case mean & disagreement scale linearly by $h/H$ while interval dispersion parameters `(s_lo, s_hi)` scale by $\sqrt{h/H}$ (`HORIZON_SCALED_PROXY`, status `DEGRADED_PROXY`).
   - Stratified midpoint quantiles $u_j = (j + 0.5)/M$ map through asymmetric Student-$t_\nu$ (`df = physical_tail_student_t_df`, default `5`) with leverage-coupled per-leg IV $\sigma_{i,j} = \text{clamp}(\sigma_i + (\bar{\sigma}_{\text{fwd}} - \sigma_{\text{ATM}}) + \beta_{\text{lev}} r_j + \varepsilon_{\sigma,j},\; \sigma_{\text{floor}}, \sigma_{\text{cap}})$.
   - If `model_disagreement` is attached on `return_forecast`, evaluates `model_disagreement_pnl_impact` using deterministic cross-member return revaluation including full exit friction.
2. **Mode 2 (`HISTORICAL_EMPIRICAL_SCALED`):**
   - Consumes causal `HistoricalOHLCVSeries` or `Sequence[HistoricalPriceBar]` (`BarInterval.ONE_DAY`, strictly `<= as_of_utc`, rejecting mixed `adjusted_close` vs `close` with `StrategyContextError`, filtering `VALID`, sorting chronologically, rejecting synthetic data in `LIVE_ANALYTICAL`).
   - Requires `len(daily_rets) > h_bars` and at least `5` rolling $h_{\text{bars}}$ return blocks; scales empirical blocks to forward annualized volatility over `1/252` yr (`horizon_days == 1 and h_bars == 1`) or `horizon_days / 365` yr (`horizon_days >= 2`).
3. **Mode 3 (`THEORETICAL_PROXY_GBM`):**
   - Explicitly blocked in `LIVE_ANALYTICAL`; activates ONLY when `allow_theoretical_gbm_fallback=True` and `trailing_hv_20d > 0`, using pure BSM drift $r$ and `trailing_hv_20d` with zero ML inputs (`sigma_fwd_mean=None`, `sigma_band_half=0.0`, status `DEGRADED_PROXY`, origin `THEORETICAL_BSM`).
4. **Mode 4 (`DEGRADED_UNAVAILABLE`):**
   - Safe null fallback preserving structural Greeks, same-expiry `payoff_report`, and gap stress loss while returning `None` for all physical metrics.

---

## 3. Core Engine Reuse, Execution Friction, Terminal STT & Gap Stress

- **Payoff, Greeks & Baseline Valuation:**
  - `analyze_strategy_payoff` runs cleanly for all `FULLY_SUPPORTED_SAME_EXPIRY` strategies; `payoff_report=None` for `CONDITIONALLY_SUPPORTED_HORIZON_ONLY` (`CALENDAR_SPREAD`, `DIAGONAL_SPREAD`); `UNSUPPORTED_REQUIRES_UNDERLYING_LEG` raises `StrategyEligibilityError`.
  - `calculate_strategy_greeks` executes directly on `Strategy` + `LegMarketContext` with per-leg `t_exp` from NSE session calendar expiry target timestamps (`10:00 UTC`), applying quantity & multiplier strictly once.
  - `CapitalAndRiskSummary` guarantees unsigned magnitudes (`max_loss_magnitude >= 0`, clamping any positive-minimum arbitrage bound at `0`) alongside `csp_gross_collateral` and `capital_required`.
- **Entry vs Exit Friction & Terminal Exercise Settlement:**
  - `theoretical_mid_ev` adds back `estimated_entry_slippage_cost` onto `entry_gross_premium_cash_flow` (since Stage 12.3 already embeds entry half-spread/slippage inside `executable_entry_price`), enforcing:
    $$\text{theoretical\_mid\_ev} - \text{physical\_expected\_net\_pnl} = \text{expected\_total\_round\_trip\_cost}$$
    $$\text{net\_ev\_under\_15x\_friction} = \text{physical\_expected\_net\_pnl} - 0.5 \cdot \text{expected\_total\_round\_trip\_cost}$$
  - When `is_terminal_expiry_evaluation=True`:
    - `LONG` ITM `CASH` options accrue exact Phase 10 `OPTION_EXERCISE_SETTLEMENT` statutory fees (brokerage + exchange + clearing + SEBI + IPFT + GST on intrinsic turnover, stamp duty exempt, plus `stt_exercise_rate_on_settlement` on $S_T \cdot q \cdot m$); `SHORT` ITM `CASH` legs incur zero exercise fee.
    - Both `LONG` and `SHORT` ITM `PHYSICAL` equity options accrue `physical_delivery_fee_rate` on $S_T \cdot q \cdot m$ (`settlement.py` parity); `require_dividend_free_window` + `has_known_ex_dividend_in_window` blocks `PHYSICAL` options (`StrategyEligibilityError`, `EX_DIVIDEND_CARRY_BLOCKED`).
  - When `is_terminal_expiry_evaluation=False`:
    - Exit half-spread scales with $\max(1, V_j / \text{mid}_0)$ (capped for `LONG` at $V_j$; $0$ when worthless), and `_compute_order_fee_fast` honors `exit_freeze_policy` (`SLICE_INTO_CHILD_ORDERS` up to `50` slices, raising `StrategyResourceLimitError` if exceeded) and `VersionedFeeSchedule.strict_require_all_components`.
- **Bidirectional Gap Stress & Calendar Term Twist:**
  - Uses Phase 8 `evaluate_strategy_scenario_grid` across `gap_spot_shocks_pct` $\times$ `gap_vol_shocks_rel` at `horizon_calendar_days=0` plus closing friction (`pt.inception_net_pnl - pt_fric`).
  - For `CALENDAR_SPREAD` and `DIAGONAL_SPREAD`, adds non-uniform term-twist repricing (`+50%` front / `-35%` back and inverse) across `{0%}` $\cup$ `gap_spot_shocks_pct` with full closing friction, emitting `CALENDAR_TERM_TWIST_PROXY`.

---

## 4. Batch Isolation, Checksums & Failure Classification

- `evaluate_strategy_candidates` accepts either `CandidateGenerationResult` (validating context checksum, chain checksum, `operating_mode`, and `as_of_utc`) or `Sequence[StrategyCandidateSpec]`, enforces `max_candidates_per_batch`, caches `_PhysicalDistribution` per `horizon_days`, isolates non-fatal per-candidate `OptionsLabError` failures into sorted `StrategyRejectionRecord` items (unless `fail_on_invalid_candidate=True` or `LIVE_ANALYTICAL` `StrategyDataProvenanceError`), rejects duplicate IDs (`DUPLICATE_CANDIDATE`), and emits order-invariant `batch_checksum_sha256`.
- `StrategyEvaluationMetrics.metric_records` supports lossless both `model_dump(mode="python")` (`Decimal`/`StrEnum`) and `model_dump_json()` -> `model_validate_json()` round-trips restored as immutable `MappingProxyType`.

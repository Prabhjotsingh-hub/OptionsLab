# OptionsLab Phase 12 — Strategy Recommendation Methodology & Financial Contracts

**Document Status:** Phase 12.1 Research & Quantitative Design (Synchronized through Phase 12.8)

**Baseline Commit (Phase 12.1):** `ae610503e611d99f093d3acedb3a47e208117b36`

**Integration Synchronization Baseline (Phase 12.8):** `d7604fab6994b575dfe8eefef94ba5cb92366daf`

**Scope:** Exact mathematical, financial, risk, ranking, explanation, and portfolio-compatibility contracts for Components A–G, orchestrated via `strategy/pipeline.py` (`StrategyPipelineRequest` -> `StrategyPipelineResult`).

---

## 1. Epistemic Probability Convention: Physical ($\mathbb{P}$) vs. Risk-Neutral ($\mathbb{Q}$)

Option pricing uses the **risk-neutral measure ($\mathbb{Q}$)** for arbitrage-consistent valuation, whereas expected strategy P&L, probability of profit ($\text{POP}_{\mathbb{P}}$), Expected Shortfall ($\text{ES}_{\alpha}^{\mathbb{P}}$), and capital allocation operate under the **physical measure ($\mathbb{P}$)** over holding horizon $h$.

| Concept | Measure | Exact Formula / Source in Phase 12 | Prohibited Approximation |
|---|---|---|---|
| Entry/Exit MTM Option Price $V_t(S, \sigma, r, T-t)$ | $\mathbb{Q}$ (Pricing) | Reused from `core.pricing.calculate_bsm_contract_price` or observed two-sided option quotes | Never value options under physical drift $\mu$ instead of risk-free $r$. |
| Risk-Neutral ITM Proxy | $\mathbb{Q}$ | $N(d_2)$ or $N(-d_2)$ from `calculate_d1_d2` | **Labeled `risk_neutral_itm_proxy` ONLY; NEVER presented as real-world POP.** |
| Physical Spot/Vol Distribution $f_{\mathbb{P}}(S_{t+h}, \sigma_{t+h})$ | $\mathbb{P}$ (Forecast / Empirical) | Constructed explicitly per Section 1.1 below (`ML_CALIBRATED_STUDENT_T`, `HISTORICAL_EMPIRICAL_SCALED`, or `THEORETICAL_PROXY_GBM` baseline when forecasts abstain) | Never assume implied volatility equals physical volatility ($\sigma_{\text{IV}} \equiv \sigma_{\mathbb{P}}$) silently without `THEORETICAL_PROXY_GBM` flag. |
| Physical Expected Net P&L | $\mathbb{P}$ | $E_{\mathbb{P}}[\Pi_{\text{net}}^{\text{exec}}(h)] = \frac{1}{M}\sum_{j=1}^{M} \Pi_{\text{net}}^{\text{exec}}(S^{(j)}_{t+h}, \sigma^{(j)}_{t+h})$ across deterministic quadrature or seeded paths | Never conflate theoretical mid EV with executable net EV after costs. |
| Physical Probability of Profit ($\text{POP}_{\mathbb{P}}$) | $\mathbb{P}$ | $\mathbb{P}\left(\Pi_{\text{net}}^{\text{exec}}(h) > 0\right)$ | Never conflate high $\text{POP}_{\mathbb{P}}$ with positive $E_{\mathbb{P}}[\Pi_{\text{net}}^{\text{exec}}]$ (short vol has high POP paired with left-tail negative EV). |

### 1.1 Explicit Physical Density $f_{\mathbb{P}}(S_{t+h}, \sigma_{t+h})$ Reconstruction Rules

Because `PredictionIntervalOutput` (`ml/calibration/models.py`) provides three quantile scalars — `(point_prediction, lower_bound, upper_bound)` at a single `nominal_coverage` $\alpha_{\text{cal}}$ (e.g., `0.90`) — and `CalibratedForecastOutput` provides one target per artifact, Phase 12 prevents underdetermined 1%–5% tail fabrication via strict construction modes:

1. **Mode 1 — `ML_CALIBRATED_STUDENT_T` (when return forecast + calibrated interval exist):**
   - Require `PredictionIntervalOutput.status == AVAILABLE` and exact/explicitly-matched horizon $h$ (if `h != horizon_bars`, scale mean linearly by $h/H$ and scale scale parameter by $\sqrt{h/H}$ **only** when `allow_horizon_scaling=True` and record `HORIZON_SCALED_PROXY` in warnings).
   - Map empirical quantile points $\left(q_{(1-\alpha_{\text{cal}})/2} = \text{lower\_bound}, \; q_{0.50} = \text{point\_prediction}, \; q_{(1+\alpha_{\text{cal}})/2} = \text{upper\_bound}\right)$ into an asymmetric Student-$t$ with fixed conservative tail index $\nu = \text{physical\_tail\_student\_t\_df}$ (default $\nu = 5$, $\text{loc} = q_{0.50}$, $\text{scale\_lo} = (q_{0.50} - \text{lower\_bound}) / t_{\nu, (1+\alpha_{\text{cal}})/2}^{-1}$, $\text{scale\_hi} = (\text{upper\_bound} - q_{0.50}) / t_{\nu, (1+\alpha_{\text{cal}})/2}^{-1}$), giving well-defined finite 95%/99% outer tails without pretending a Gaussian tail.
   - If a calibrated **volatility forecast** (`TargetUnit` in `ANNUALIZED_VOLATILITY`, `LOG_VARIANCE`, `ANNUALIZED_VARIANCE`) is also supplied, convert it strictly to horizon return scale $\sigma_h = \sigma_{\text{ann}}\sqrt{h/365}$ (using `exp(0.5 * y)` for `LOG_VARIANCE` and `sqrt(y)` for variance) and cross-check dispersion against interval width.
2. **Mode 2 — `HISTORICAL_EMPIRICAL_SCALED` (when empirical historical returns + calibrated volatility forecast exist):**
   - Resample normalized observed $h$-day log returns $z_j = r_{j,h} / \hat{\sigma}_{j,h}$ from historical bars, scaled by the calibrated forward volatility distribution $\sigma^{(j)}_{t+h}$ preserving empirical skewness, crash clusters, and kurtosis.
3. **Mode 3 — `THEORETICAL_PROXY_GBM` (explicit non-ML baseline fallback only):**
   - Uses historical realized volatility $\hat{\sigma}_{\text{RV}}$ (never raw IV blindly) and risk-free rate drift ($\mu = r$) only when explicitly enabled in research/baseline mode (`fallback_allowed=True`), tagging outputs `PhysicalDistributionSource.THEORETICAL_PROXY_GBM`.
4. **Joint $(S_{t+h}, \sigma_{t+h})$ Coupling for Early MTM Exit ($h < \min(T_{\text{leg}})$):**
   - For MTM scenarios prior to expiry, implied volatility moves inversely with spot returns (leverage effect) and regresses toward forecast vol:
     $$\sigma_i(S^{(j)}_{t+h}, T_i - h) = \text{clip}\!\left(\sigma_{i,0} + \Delta\hat{\sigma}_{\text{forecast}} + \beta_{\text{lev}} \ln\!\frac{S^{(j)}_{t+h}}{S_t} + \epsilon^{(j)}_{\sigma}, \; \sigma_{\min}, \; \sigma_{\max}\right)$$
     where $\beta_{\text{lev}} \le 0$ and residual vol dispersion $\epsilon^{(j)}_{\sigma}$ reflect forecast volatility interval uncertainty (never freezing $\sigma_{t+h} \equiv \sigma_0$ under crash shocks). Note that `core.risk.calculate_monte_carlo_var_es` computes constant-vol GBM loss $V_0 - V_h$ excluding entry premiums/fees/POP, so `strategy/evaluator.py` generates physical $(S_{t+h}, \sigma_{t+h})$ states, prices legs via `core.pricing.calculate_bsm_contract_price`, applies execution/settlement friction, and calls `compute_empirical_var_es` on signed loss $L = -\Pi_{\text{net}}^{\text{exec}}$.

---

## 2. Component A: Market Context Engine

`build_market_context` transforms verified market, analytics, and ML inputs into `(MarketContextSnapshot, ChainQuoteUniverse | None)`:
1. **Underlying & Irregular-Calendar Volatility:** Extracts `spot_price`, `session_status`, and computes trailing realized volatility via **`core.volatility.calculate_historical_volatility_from_prices`** (never `calculate_historical_volatility_from_observations`, which fails across weekends/holidays due to exact microsecond spacing checks).
2. **Separate Call & Put Volatility Analytics:** Because `VolatilitySurface` permits strictly one `OptionType`, builds `call_surface` and `put_surface` **independently** via `build_volatility_smile`, `calculate_volatility_skew` (`strike_skew`, `log_moneyness_slope`), and `build_volatility_surface`, computing `matched_delta_risk_reversal_25d` across corresponding Call and Put 25-delta smile points.
3. **Causal Regime State (Phase 11.3):** Accepts only `is_forward_filtered=True` `RegimeInferenceResult` (`CanonicalRegimeLabel`, `RegimeTrendDescriptor`), entropy, and dwell duration. Rejects backward-smoothed inputs (`StrategyContextError`).
4. **Target-Routed ML Forecasts (Phase 11.4–11.6):** Routes supplied `CalibratedForecastOutput` items unambiguously into `ForecastDistributionInput` by `(TargetUnit, horizon_bars)`, rejecting duplicate conflicting entries.
5. **Provenance, Validation & Freshness Enforcement:** Verifies separate `StalenessPolicy` objects for underlying quotes and option chains (`freshness_config.underlying_staleness`, `freshness_config.chain_staleness`), `max_forecast_age_seconds` against `ForecastOutput.issue_timestamp_utc` and `RegimeInferenceResult.inference_timestamp_utc`, `ModelVersionRecord.is_synthetic_data`, `ComprehensiveWalkForwardReport.verdict` (`ValidationVerdict`), `EmpiricalValidationStatus`, and `MonitoringReport.overall_status` (`CRITICAL` monitoring status blocks live reliance).

---

## 3. Component B: Strategy Universe & Structural Capability Matrix

Verified directly against `core/models/strategy.py`, `core/strategy_payoff.py`, `core/models/portfolio.py`, `core/scenario.py`, and `core/risk.py`:

| Strategy Family | Legs & Structure | Verified `StrategySupportLevel` | `PayoffRiskProfile` | Primary Regime / Vol Fit | Explicit Structural Constraints & Exclusions |
|---|---|---|---|---|---|
| **Long Call** | `+1 C(K, T)` | `FULLY_SUPPORTED_SAME_EXPIRY` | `ASYMMETRIC_LONG_OPTIONALITY` | Bullish + low/normal IV | Defined max loss (`P_gross + c`). |
| **Long Put** | `+1 P(K, T)` | `FULLY_SUPPORTED_SAME_EXPIRY` | `ASYMMETRIC_LONG_OPTIONALITY` | Bearish / tail hedge + low IV | Defined max loss (`P_gross + c`). |
| **Cash-Secured Put** | `-1 P(K, T)` + locked cash `>= K q m` | `FULLY_SUPPORTED_SAME_EXPIRY` | `CASH_SECURED_DOWNSIDE` | Mildly bullish/neutral + positive VRP | Requires full cash reserve `K q m - credit + c_open` deducted from portfolio free cash (`Capital_required`, never ~20% naked option margin). |
| **Bull Call Spread** | `+1 C(K1, T), -1 C(K2, T)` ($K_1 < K_2$) | `FULLY_SUPPORTED_SAME_EXPIRY` | `DEFINED_RISK_DEBIT` | Moderate uptrend + moderate/high IV | Same expiry `EUROPEAN`; explicit `spread_groups` caps extra margin to `0` once debit paid. |
| **Bear Put Spread** | `+1 P(K2, T), -1 P(K1, T)` ($K_1 < K_2$) | `FULLY_SUPPORTED_SAME_EXPIRY` | `DEFINED_RISK_DEBIT` | Moderate downtrend + elevated put skew | Same expiry `EUROPEAN`; explicit `spread_groups` caps extra margin to `0` once debit paid. |
| **Bull Put Spread** | `-1 P(K2, T), +1 P(K1, T)` ($K_1 < K_2$) | `FULLY_SUPPORTED_SAME_EXPIRY` | `DEFINED_RISK_CREDIT` | Range/uptrend + positive VRP | Defined risk `(K2 - K1)qm - credit + c`; `spread_groups` mandatory in `compute_margin_requirement`. |
| **Bear Call Spread** | `-1 C(K1, T), +1 C(K2, T)` ($K_1 < K_2$) | `FULLY_SUPPORTED_SAME_EXPIRY` | `DEFINED_RISK_CREDIT` | Range/downtrend + positive VRP | Defined risk `(K2 - K1)qm - credit + c`; `spread_groups` mandatory. |
| **Long Straddle** | `+1 C(K, T), +1 P(K, T)` | `FULLY_SUPPORTED_SAME_EXPIRY` | `ASYMMETRIC_LONG_OPTIONALITY` | Low IV + vol breakout forecast | Dual-leg spread/slippage cost; fails if move $\le \text{debits} + c$. |
| **Long Strangle** | `+1 P(K1, T), +1 C(K2, T)` ($K_1 < S < K_2$) | `FULLY_SUPPORTED_SAME_EXPIRY` | `ASYMMETRIC_LONG_OPTIONALITY` | Low IV + large tail move forecast | Lower debit, wider break-even band than straddle. |
| **Short Straddle** | `-1 C(K, T), -1 P(K, T)` | `FULLY_SUPPORTED_SAME_EXPIRY` | `UNDEFINED_TWO_SIDED_TAIL_EXPOSED` | Range-bound + high VRP | Call upside is `BoundStatus.UNLIMITED`; downside bounded only at `S_T = 0` (`K q m`); disabled unless `allow_undefined_risk=True` + strict gap/margin/tail caps. |
| **Short Strangle** | `-1 P(K1, T), -1 C(K2, T)` ($K_1 < S < K_2$) | `FULLY_SUPPORTED_SAME_EXPIRY` | `UNDEFINED_TWO_SIDED_TAIL_EXPOSED` | Range-bound + high VRP | Same unlimited call upside & extreme put tail; requires `allow_undefined_risk=True`. |
| **Iron Condor** | `+1 P(K1), -1 P(K2), -1 C(K3), +1 C(K4)` | `FULLY_SUPPORTED_SAME_EXPIRY` | `DEFINED_RISK_CREDIT` | Range-bound + elevated wing IV | 4-leg L1 liquidity & fees; pass as ONE 4-leg `spread_groups` entry capped at `max(Decimal("0"), max_wing_width - net_credit)`. |
| **Iron Butterfly** | `+1 P(K1), -1 P(K2), -1 C(K2), +1 C(K3)` | `FULLY_SUPPORTED_SAME_EXPIRY` | `DEFINED_RISK_CREDIT` | Pinning + elevated ATM IV | Sharp ATM gamma risk; pass as ONE 4-leg `spread_groups` entry capped at `max(Decimal("0"), max_wing_width - net_credit)`. |
| **Calendar Spread** | `-1 O(K, T1), +1 O(K, T2)` ($T_1 < T_2$) | `CONDITIONALLY_SUPPORTED_HORIZON_ONLY` | `DEFINED_RISK_DEBIT` (horizon MTM only) | Term contango / back-month IV rise | `core/strategy_payoff.py` rejects mixed expiries; `core/scenario.py` applies only ONE uniform `vol_shock_value` across legs; `core/volatility.py` lacks continuous inter-expiry IV interpolation. Evaluated ONLY at $h \le T_1$ via per-leg BSM repricing; terminal expiry payoff = `None` (cannot use `calculate_parametric_*` past $T_1$; roll mechanics unmodeled). |
| **Diagonal Spread** | `-1 O(K1, T1), +1 O(K2, T2)` ($T_1 < T_2, K_1 \ne K_2$) | `CONDITIONALLY_SUPPORTED_HORIZON_ONLY` | `DEFINED_RISK_DEBIT` (horizon MTM only) | Directional + term-structure play | Same mixed-expiry & term-IV limitations as Calendar Spread; horizon $h \le T_1$ only. |
| **Covered Call** | `+1 Spot/Future, -1 C(K, T)` | `UNSUPPORTED_REQUIRES_UNDERLYING_LEG` | Unmodeled | Deferred pending spot/future domain model | **Excluded cleanly:** `core.models.strategy.Strategy` (`StrategyLeg`) & `Portfolio` contain zero spot equity or futures holdings. |
| **Protective Put** | `+1 Spot/Future, +1 P(K, T)` | `UNSUPPORTED_REQUIRES_UNDERLYING_LEG` | Unmodeled | Deferred pending spot/future domain model | **Excluded cleanly:** Must NEVER be substituted by a Long Call proxy without genuine spot/futures support. |

---

## 4. Component C: Candidate Generation, Quote Adapter, Liquidity & Margin

1. **Structural & Contract Completeness:** Enforce `ExerciseStyle.EUROPEAN`, single underlying & currency, valid `multiplier > 0`, and non-`None` `SettlementType` resolved from `CanonicalInstrumentRecord` (`MISSING_SETTLEMENT_TYPE` rejection otherwise). Single-stock `SettlementType.PHYSICAL` options inside `physical_expiry_week_min_dte` (default 5 trading days before expiry) are rejected (`PHYSICAL_EXPIRY_WEEK_BLOCKED`) unless explicitly overridden with 2x–4x margin stress.
2. **Option Quote Bridge -> `backtesting.execution`:** Adapt each `OptionChainEntry` + `CanonicalInstrumentRecord` into `(HistoricalOptionQuote, HistoricalDataGrade)` inside `ChainContractQuote` so Phase 12 reuses **`evaluate_quote_liquidity`** and **`price_order_against_quote`** verbatim (`max_relative_bid_ask_spread`, whole-contract floor, L1 size/volume participation caps, and NSE `freeze_quantity` compliance). Zero-quote / EOD-only chains fail L1 gates cleanly (`ZERO_LIQUIDITY_OR_EOD_ONLY` / `MISSING_OR_ONE_SIDED_QUOTE`).
3. **Conservative Executable Entry & Explicit Defined-Risk Margin (`spread_groups`):**
   - `LONG` leg entry = `ask + latency_slippage + depth_impact`; `SHORT` leg entry = `bid - latency_slippage - depth_impact`. Entry fees computed explicitly via `VersionedFeeScheduleRegistry` + `calculate_transaction_costs` (missing schedules hard-reject via `MISSING_FEE_OR_MARGIN_SCHEDULE`).
   - Call `compute_margin_requirement(..., spread_groups=...)` constructing explicit `spread_groups` for every defined-risk spread (`BULL_CALL_SPREAD` and `BEAR_PUT_SPREAD` with `max_loss_cap = Decimal("0")` on fully paid debit spreads; `BULL_PUT_SPREAD` and `BEAR_CALL_SPREAD` with `max(Decimal("0"), width - net_credit)`; and 4-leg `IRON_CONDOR` / `IRON_BUTTERFLY` packed as ONE single 4-leg group with `max(Decimal("0"), max_wing_width - net_credit)` so contract IDs never duplicate or double-charge wing margin).
4. **Canonical `capital_required` Contract by Family:**
   - **Cash-Secured Put:** $\text{Capital}_{\text{required}} = \max(K \cdot q \cdot m - \text{CF}_0^{\text{exec}}, \; \text{initial\_margin} + C_{\text{open}})$ (full strike cash collateral net of executable net initial cash inflow, where $\text{CF}_0^{\text{exec}} = \text{signed\_premium\_cash\_flow} - C_{\text{open}}$, so $K q m - \text{CF}_0^{\text{exec}} = K q m - \text{signed\_premium\_cash\_flow} + C_{\text{open}}$; e.g., for $K=100, m=50, q=1$, gross credit `200`, open fee `10`, $\text{CF}_0^{\text{exec}} = +190$, reserved capital equals `5000 - 190 = 4810`).
   - **Long Calls / Puts / Straddles / Strangles & Paid Debit Spreads:** $\text{Capital}_{\text{required}} = |\text{net\_initial\_cash\_flow}|$ (`P_gross + C_open`, noting any extra `initial_margin` from unnetted spreads is additive only if nonzero).
   - **Defined-Risk Credit Spreads / Condors / Butterflies:** $\text{Capital}_{\text{required}} = \max(\text{initial\_margin}, \; \text{max\_loss\_magnitude})$.
   - **Undefined-Risk (`SHORT_STRADDLE`, `SHORT_STRANGLE`):** Since `StrategyPayoffReport.max_loss.net_pnl is None`, sizing & denominator use $\text{Capital}_{\text{required}} = \max(\text{initial\_margin} + C_{\text{open}}, \; \text{practical\_gap\_loss\_magnitude})$.

---

## 5. Component D: Strategy Evaluation & Execution Friction Contracts

1. **Executable Round-Trip Friction (`entry` + `exit` / `settlement`):**
   - **Early Horizon Close ($h < T_i$):** Each leg is closed via inverse `OrderSide` around shocked BSM price $V_i(S_{t+h}, \sigma_{t+h}, r, T_i - h)$, incurring BOTH exit half-spread $\frac{1}{2} s^{\text{exit}}_i$ (conservatively bounded $\ge \frac{1}{2} s^{\text{entry}}_i \cdot \max(1, V_i / p_i^{\text{mid}})$ or full entry half-spread floor) AND **exit latency slippage + depth impact** AND closing transaction costs (`calculate_transaction_costs`).
   - **Cash Expiry Settlement ($t + h = T_i$, `CASH`):** Mirrors `backtesting/accounting/settlement.py:143-166` and `fees.py:717-731`:
     - OTM contracts and **SHORT ITM** contracts incur **zero** exercise STT.
     - **LONG ITM** cash-settled contracts incur exercise STT on **`settlement_notional = S_T * multiplier * quantity`** when `include_long_itm_exercise_stt=True`. Evaluation explicitly integrates the near-strike pin zone $0 < S_T - K < \text{STT\_rate} \cdot S_T$ (calls) where long ITM exercise turns net P&L negative.
   - **Physical Stock Expiry ($t + h = T_i$, `PHYSICAL`):** Applies `physical_delivery_fee_rate * delivery_notional` if held ITM through expiry and flags delivery risk explicitly (`PHYSICAL_DELIVERY_EXPOSURE`).
2. **Consistent Sign Convention:**
   - `StrategyPayoffReport.max_loss.net_pnl` is signed negative for losses (`<= 0` for loss).
   - Phase 12 evaluation exposes **positive loss magnitudes** everywhere risk is compared: `max_loss_magnitude = -payoff_report.max_loss.net_pnl` (or `None` if `BoundStatus.UNLIMITED`), `physical_var_95 >= 0`, `physical_es_95 >= physical_var_95 >= 0`, and `practical_gap_loss_magnitude >= 0`.
3. **Bidirectional Gap Stress Loss (`practical_gap_loss_magnitude`):**
   - Evaluates a full 2D spot $\times$ volatility stress matrix crossing adverse spot shocks (`gap_spot_shocks_pct`, e.g., $\pm 10\%, \pm 15\%, \pm 20\%$) with **BOTH negative IV crush ($\Delta\sigma_{\text{rel}} = -35\%$) AND positive IV spike ($\Delta\sigma_{\text{rel}} = +50\%$)**, plus exit friction. This captures both short-vol crash risk (`+50% IV`) and long-option / debit-spread / calendar crush risk (`-35% IV`). Uses `horizon_calendar_days = 0` for instantaneous overnight gaps so `< 1 DTE` weekly options never raise `RiskConsistencyError`.
   - For multi-expiry Calendar/Diagonal spreads (`horizon <= T_front`), front and back legs are stressed using per-leg BSM repricing when evaluating term-twist scenarios ($\Delta\sigma_{\text{front}} \ne \Delta\sigma_{\text{back}}$), explicitly flagging `CALENDAR_TERM_TWIST_PROXY` due to missing Phase 6 inter-expiry IV interpolation.
4. **No-Dividend BSM Safeguard:** Discloses `q=0` BSM limitation cleanly; `StrategyEvaluationConfig.require_dividend_free_window` rejects or flags `EX_DIVIDEND_CARRY_WARNING` for physical single-stock options crossing known ex-dividend dates.

---

## 6. Component G: Portfolio Compatibility Engine (Phase 9 Integration)

Evaluates each candidate $S_{\text{cand}}$ incrementally against $\mathcal{P}_0$ (`portfolio: Portfolio | None`):
1. **Valid Pro-Forma Construction ($\mathcal{P}'$):** When adding $S_{\text{cand}}$ to $\mathcal{P}_0$:
   - Append $S_{\text{cand}}$'s `UnderlyingAsset` to `portfolio.assets` if not already present (preserving uniqueness per `core/models/portfolio.py:798`).
   - Add unique non-colliding `PortfolioStrategy` (`lifecycle_status=PortfolioPositionStatus.OPEN`, `opened_at=as_of_utc` respecting `strategy.created_at <= opened_at <= portfolio.as_of <= market_snapshot.valuation_timestamp`).
   - Adjust currency cash balance explicitly by $\text{CF}_0^{\text{exec}}(S_{\text{cand}})$ and merge `candidate.leg_market_contexts` into `PortfolioMarketSnapshot` (`core/portfolio_risk.py:831-839`).
2. **Portfolio Collateral Netting & Free-Cash Verification (No Double Counting):**
   - Compute baseline total portfolio margin across existing open positions + existing encumbered cash reserves (`encumbered_cash_by_position`) using `compute_margin_requirement`.
   - Compute pro-forma portfolio margin with `S_cand` included (allowing exchange margin offsets where `S_cand` hedges an existing leg on the same underlying) plus any CSP strike cash lock (`K * q * m` only, NOT `K * q * m - CF_0^{exec}`, because `CF_0^{exec}` was already added to `cash_balance_total` in Step 1): `pro_forma_free_cash = cash_balance_total - pro_forma_margin_and_reserves`. Reject with `PORTFOLIO_CASH_SHORTFALL` if `pro_forma_free_cash < min_free_cash_buffer`.
3. **Asset Concentration Without `hhi_risk_concentration` Currency Distortion:**
   - Read underlying asset gross notional share directly from `PortfolioAssetExposure.gross_notional_concentration_share` (avoiding `PortfolioRiskSummary.hhi_risk_concentration`, which switches to currency HHI when foreign cash exists) AND asset-level `component_es` contribution.
   - Controlled by `PortfolioOverlayConfig.exempt_single_asset_hhi_when_hedging`, if a candidate *reduces* portfolio ES ($\Delta \text{ES}_{0.95} < 0$), exempt it from naive $N=1$ asset HHI veto unless it breaches gross notional/Greek ceilings.
4. **Incremental VaR, ES & Stress Loss:**
   - Route `HISTORICAL_SIMULATION` via `calculate_portfolio_historical_var_es(aligned_returns=...)` and `MONTE_CARLO` / `PARAMETRIC_DELTA_NORMAL` via `covariance_spec=...`.
   - Compute worst incremental scenario loss across `stress_scenarios` using `evaluate_portfolio_stress_batch` (`stress_loss_delta = worst(P0_stressed_pnl - P_prime_stressed_pnl)`). Veto breaches with `PORTFOLIO_VAR_ES_BREACH`, `PORTFOLIO_GREEK_BREACH`, or `PORTFOLIO_STRESS_BREACH`. Missing optional `aligned_returns`, `covariance_spec`, or `stress_scenarios` degrade gracefully into `unavailable_checks` and surface `PARTIAL` on Stage 5 (`PORTFOLIO_OVERLAY`) when `Stage 5` produces partial assessments.

---

## 7. Component E: Invariant-Scaled, Non-Arbitrary Ranking Framework

Ranking eliminates cross-candidate scaling leaks (IIA violations), Pareto/utility contradictions, and uncalibrated magic weights:

1. **Stage 1 — Hard Feasibility & Epistemic Gates:** Reject failures across context freshness/validation, L1 liquidity/spread/freeze, fee/margin availability, net EV (`physical_return_on_capital >= min_expected_roc`), `1.5x` friction survival, optional minimum `physical_probability_of_profit >= min_pop_p`, and portfolio limits.
2. **Stage 2 — Invariant Candidate-Independent Dimensionless Normalization:**
   Compute all 5 criteria strictly from candidate $c$'s own scale (ZERO cross-pool $\min/\max$ or $z$-score normalization):
   - $\tilde{R}_{\text{net}}(c) = \text{clip}\!\left(\text{physical\_return\_on\_capital}(c), -1, 2\right)$
   - $\tilde{L}_{\text{ES}, 95}(c) = \text{clip}\!\left(\text{physical\_es\_95}(c) / \text{capital\_required}(c), 0, 5\right)$
   - $\tilde{\sigma}_{\text{model}}(c) = \text{clip}\!\left(\text{forecast\_uncertainty\_pnl\_band}(c) / \text{capital\_required}(c), 0, 5\right)$
   - $\tilde{D}_{\text{liq}}(c) = \text{clip}\!\left((\text{entry\_slippage\_cost} + \text{estimated\_exit\_friction} + \text{open\_fees}) / \text{capital\_required}(c), 0, 2\right)$
   - $\Delta \tilde{\text{ES}}_{\mathcal{P}}(c) = \text{clip}\!\left(\Delta \text{ES}_{0.95}^{\mathcal{P}}(c) / \max(\text{capital\_required}(c), \; \text{baseline\_equity} \cdot 0.01), -2, 5\right)$ (`0` when `portfolio is None`)
3. **Stage 3 — Unified 5-Objective Pareto Frontier & Calibrated Utility (Zero Stage 2/3 Mismatch):**
   - Identify Pareto-efficient candidates over the **exact same 5 candidate-independent objectives**:
     $$\mathbf{z}(c) = \left(+\tilde{R}_{\text{net}}(c), \; -\tilde{L}_{\text{ES},95}(c), \; -\tilde{\sigma}_{\text{model}}(c), \; -\tilde{D}_{\text{liq}}(c), \; -\Delta \tilde{\text{ES}}_{\mathcal{P}}(c)\right)$$
     Because $\Delta \tilde{\text{ES}}_{\mathcal{P}}(c)$ is directly inside the Pareto vector, a portfolio-hedging trade ($\Delta \tilde{\text{ES}}_{\mathcal{P}} < 0$) is **preserved**, never wrongly eliminated before utility scoring!
   - Rank non-dominated candidates by:
     $$U(c) = w_{\text{net}} \tilde{R}_{\text{net}}(c) - w_{\text{es}} \tilde{L}_{\text{ES},95}(c) - w_{\text{unc}} \tilde{\sigma}_{\text{model}}(c) - w_{\text{liq}} \tilde{D}_{\text{liq}}(c) - w_{\text{port}} \Delta\tilde{\text{ES}}_{\mathcal{P}}(c)$$
   - **Deterministic Tie-Breaking:** If $|U(c_1) - U(c_2)| \le 10^{-12}$, break ties strictly by: (1) higher $\tilde{R}_{\text{net}}$, (2) lower $\tilde{L}_{\text{ES},95}$, (3) lower $\tilde{D}_{\text{liq}}$, (4) lexicographical `candidate_id`.
   - **Calibration Discipline:** Uncalibrated default uses **equal simplex weights** ($w_i = 0.20$ each, matching Benchmark **B3** and tagged `EQUAL_WEIGHT_UNOPTIMIZED`). Optimized weights MUST come from a **pre-registered discrete simplex grid of $\le 25$ candidates** inside **`run_controlled_parameter_selection`** (respecting `max_evaluations_per_validation_window = 25`), tagged `WALK_FORWARD_CALIBRATED`, with +/-20% weight-perturbation sensitivity reported (`LOW_RANK_SEPARATION` flag on rank flips).

---

## 8. Component F: Explanation Engine & Phase 12.8 Unified Orchestration

Every recommendation & rejection in `strategy/explainer.py` emits deterministic structured evidence:
- Selection summary, exact metric edge over rejected alternatives, and full `StrategyRejectionRecord` ledger.
- Supporting `MarketContextSnapshot` readings (`CanonicalRegimeLabel`, posterior confidence, calibrated return/vol forecasts, RV vs IV comparison, skew).
- Key model assumptions (`q=0` BSM, physical density mode & $\nu$, friction schedules, horizon bounds).
- Primary risk factors & structured machine-checkable **`InvalidationTrigger`** list (e.g., `OUTSIDE_RANGE [lower_be, upper_be]` for defined-risk range credits; `INSIDE_RANGE [lower_be, upper_be]` + `theta_decay` horizon trigger for long straddles/strangles; explicit spot/regime/spread triggers for calendar spreads where `break_even = None`).
- Data origin, monitoring health, and synthetic banner warnings (`ProvenanceAttestation`).

At the unified pipeline layer (`strategy/pipeline.py`), `run_strategy_pipeline` and `generate_strategy_recommendations` enforce weakest-link integrity across all stages (`StrategyPipelineResult`):
- Ranking never overrides portfolio-risk blocks (`not rec.portfolio_impact.is_blocking`).
- Provisional ranking (`PROVISIONAL_EQUAL_WEIGHT`) cannot masquerade as calibrated ranking.
- Incomplete explanations (`EXPLANATION == FAILED`) downgrade `PipelineOutcomeStatus` to `PARTIAL_RECOMMENDATIONS_PRODUCED`.
- Successful pipeline execution alone never sets `is_empirically_validated = True`; empirical validation requires a `StrategyValidationRequest`, Stage 8 execution (`validate_strategy_evidence`), non-synthetic market/chain/aligned-return inputs, and `EmpiricalValidationStatus.VALIDATED`.
